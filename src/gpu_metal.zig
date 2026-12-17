//! macOS Apple Silicon Metal Runtime Host Driver (`gpu_metal.zig`).
//!
//! Comptime-gated on macOS non-wasm (`builtin.target`), so Linux
//! and WASM builds compile cleanly with zero ObjC/Metal framework dependencies. On macOS
//! with `src/metal_host.m` linked, compiles emitted MSL 3.1 kernels at runtime via
//! `newLibraryWithSource` and drives zero-copy unified-memory frontier ping-pong BFS waves.

const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const assert = std.debug.assert;
const gpu_ir = @import("gpu_ir.zig");
const gpu_msl = @import("gpu_msl.zig");
const gpu_sim = @import("gpu_sim.zig");
const types = @import("types.zig");

const Allocator = std.mem.Allocator;
const WordKind = gpu_ir.WordKind;
const WordVal = gpu_ir.WordVal;
const GpuProgram = gpu_ir.GpuProgram;
const VisitedMode = gpu_ir.VisitedMode;
const GpuRunConfig = gpu_sim.GpuRunConfig;
const GpuRunResult = gpu_sim.GpuRunResult;

pub const is_supported_platform: bool = build_options.enable_metal and
    builtin.target.os.tag == .macos and builtin.target.cpu.arch != .wasm32;

pub const MetalError = error{
    MetalUnavailable,
    MetalCompileFailed,
    MetalDispatchFailed,
    OutOfMemory,
};

const MetalCtx = opaque {};
const MetalBuf = opaque {};

const BfsParamsC = extern struct {
    frontier_in_len: u32,
    frontier_out_cap: u32,
    table_mask: u32,
    check_deadlock: u32,
    max_probe: u32,
    _pad0: u32 = 0,
};

const WaveArgsC = extern struct {
    params: BfsParamsC,
    frontier_in: *MetalBuf,
    frontier_out: *MetalBuf,
    out_count: *MetalBuf,
    generated_count: *MetalBuf,
    violation_flag: *MetalBuf,
    violation_out: *MetalBuf,
    visited_primary: *MetalBuf,
    visited_slots: *MetalBuf,
    threadgroup_size: u32 = 0,
    frontier_in_offset: u64 = 0,
};

const CommitParamsC = extern struct {
    active_len: u32,
    frontier_out_cap: u32,
    table_mask: u32,
    max_probe: u32,
    use_active: u32,
    _pad0: u32 = 0,
};

const CommitArgsC = extern struct {
    params: CommitParamsC,
    cand: *MetalBuf,
    cand_slot: *MetalBuf,
    active_in: *MetalBuf,
    active_out: *MetalBuf,
    residual_count: *MetalBuf,
    frontier_out: *MetalBuf,
    out_count: *MetalBuf,
    violation_flag: *MetalBuf,
    violation_out: *MetalBuf,
    visited_primary: *MetalBuf,
    visited_slots: *MetalBuf,
    threadgroup_size: u32 = 0,
};

const CommitIndirectStateC = extern struct {
    tg_x: u32,
    tg_y: u32,
    tg_z: u32,
    active_len: u32,
    use_active: u32,
    rounds_done: u32,
    tg_size: u32,
    _pad0: u32 = 0,
};

const BfsIndirectStateC = extern struct {
    tg_x: u32,
    tg_y: u32,
    tg_z: u32,
    frontier_in_len: u32,
    waves_done: u32,
    peak_frontier: u32,
    tg_size: u32,
    grow_thresh: u32,
    table_grow_lo: u32,
    table_grow_hi: u32,
    distinct_lo: u32,
    distinct_hi: u32,
};

const RehashParamsC = extern struct {
    old_cap: u32,
    new_mask: u32,
    max_probe: u32,
    _pad0: u32 = 0,
};

const RehashArgsC = extern struct {
    params: RehashParamsC,
    old_primary: *MetalBuf,
    old_slots: *MetalBuf,
    new_primary: *MetalBuf,
    new_slots: *MetalBuf,
    counters: *MetalBuf,
    empty_byte: u32,
};

/// Mirrors `ttla_metal_cache_status_t` in `include/ttla_metal.h`.
pub const CacheStatus = enum(c_int) {
    disabled = 0,
    hit = 1,
    written = 2,
    rebuilt = 3,
    write_failed = 4,
    _,
};

const MetalBridge = if (is_supported_platform) struct {
    extern fn ttla_metal_is_available() c_int;
    extern fn ttla_metal_device_name(buf: [*]u8, cap: usize) c_int;
    extern fn ttla_metal_create(
        msl_source: [*]const u8,
        msl_len: usize,
        kernel_name: [*:0]const u8,
        archive_path: ?[*:0]const u8,
        err_buf: [*]u8,
        err_cap: usize,
        out_ctx: *?*MetalCtx,
    ) c_int;
    extern fn ttla_metal_cache_status(ctx: *const MetalCtx) c_int;
    extern fn ttla_metal_destroy(ctx: *MetalCtx) void;
    extern fn ttla_metal_alloc_shared(
        ctx: *MetalCtx,
        byte_len: usize,
        out_buf: *?*MetalBuf,
    ) c_int;
    extern fn ttla_metal_buf_contents(buf: *MetalBuf) ?*anyopaque;
    extern fn ttla_metal_buf_free(buf: *MetalBuf) void;
    extern fn ttla_metal_dispatch_wave(ctx: *MetalCtx, args: *const WaveArgsC) c_int;
    extern fn ttla_metal_bfs_batch(
        ctx: *MetalCtx,
        args: *const WaveArgsC,
        indirect_buf: *MetalBuf,
        max_waves: u32,
    ) c_int;
    extern fn ttla_metal_commit_batch(
        ctx: *MetalCtx,
        args: *const CommitArgsC,
        indirect_buf: *MetalBuf,
        max_rounds: u32,
    ) c_int;
    extern fn ttla_metal_fill(ctx: *MetalCtx, buf: *MetalBuf, byte: u32) c_int;
    extern fn ttla_metal_rehash(ctx: *MetalCtx, args: *const RehashArgsC) c_int;
} else struct {
    fn ttla_metal_is_available() c_int {
        assert(!is_supported_platform);
        assert(!build_options.enable_metal or builtin.target.os.tag != .macos);
        return 0;
    }
    fn ttla_metal_device_name(_: [*]u8, _: usize) c_int {
        assert(!is_supported_platform);
        assert(!build_options.enable_metal or builtin.target.os.tag != .macos);
        return 1;
    }
    fn ttla_metal_create(
        _: [*]const u8,
        _: usize,
        _: [*:0]const u8,
        _: ?[*:0]const u8,
        _: [*]u8,
        _: usize,
        _: *?*MetalCtx,
    ) c_int {
        assert(!is_supported_platform);
        assert(!build_options.enable_metal or builtin.target.os.tag != .macos);
        return 1;
    }
    fn ttla_metal_cache_status(_: *const MetalCtx) c_int {
        assert(!is_supported_platform);
        assert(!build_options.enable_metal or builtin.target.os.tag != .macos);
        return 0;
    }
    fn ttla_metal_destroy(_: *MetalCtx) void {
        assert(!is_supported_platform);
        assert(!build_options.enable_metal or builtin.target.os.tag != .macos);
    }
    fn ttla_metal_alloc_shared(_: *MetalCtx, _: usize, _: *?*MetalBuf) c_int {
        assert(!is_supported_platform);
        assert(!build_options.enable_metal or builtin.target.os.tag != .macos);
        return 1;
    }
    fn ttla_metal_buf_contents(_: *MetalBuf) ?*anyopaque {
        assert(!is_supported_platform);
        assert(!build_options.enable_metal or builtin.target.os.tag != .macos);
        return null;
    }
    fn ttla_metal_buf_free(_: *MetalBuf) void {
        assert(!is_supported_platform);
        assert(!build_options.enable_metal or builtin.target.os.tag != .macos);
    }
    fn ttla_metal_dispatch_wave(_: *MetalCtx, _: *const WaveArgsC) c_int {
        assert(!is_supported_platform);
        assert(!build_options.enable_metal or builtin.target.os.tag != .macos);
        return 1;
    }
    fn ttla_metal_bfs_batch(
        _: *MetalCtx,
        _: *const WaveArgsC,
        _: *MetalBuf,
        _: u32,
    ) c_int {
        assert(!is_supported_platform);
        assert(!build_options.enable_metal or builtin.target.os.tag != .macos);
        return 1;
    }
    fn ttla_metal_commit_batch(
        _: *MetalCtx,
        _: *const CommitArgsC,
        _: *MetalBuf,
        _: u32,
    ) c_int {
        assert(!is_supported_platform);
        assert(!build_options.enable_metal or builtin.target.os.tag != .macos);
        return 1;
    }
    fn ttla_metal_fill(_: *MetalCtx, _: *MetalBuf, _: u32) c_int {
        assert(!is_supported_platform);
        assert(!build_options.enable_metal or builtin.target.os.tag != .macos);
        return 1;
    }
    fn ttla_metal_rehash(_: *MetalCtx, _: *const RehashArgsC) c_int {
        assert(!is_supported_platform);
        assert(!build_options.enable_metal or builtin.target.os.tag != .macos);
        return 1;
    }
};

pub fn is_available() bool {
    const plat_ok = build_options.enable_metal and builtin.target.os.tag == .macos and
        builtin.target.cpu.arch != .wasm32;
    assert(is_supported_platform == plat_ok);
    if (comptime !is_supported_platform) {
        assert(!is_supported_platform);
        return false;
    }
    return MetalBridge.ttla_metal_is_available() != 0;
}

pub fn device_name(buf: []u8) ?[]const u8 {
    assert(buf.len > 0);
    if (comptime !is_supported_platform) {
        assert(!is_supported_platform);
        return null;
    }
    if (MetalBridge.ttla_metal_device_name(buf.ptr, buf.len) != 0) return null;
    const len = std.mem.indexOfScalar(u8, buf, 0) orelse buf.len;
    return buf[0..len];
}

fn word_bytes(kind: WordKind) usize {
    assert(@backingInt(kind) <= @backingInt(WordKind.w512));
    const b: usize = gpu_ir.kind_bits(kind) / 8;
    assert(b == 4 or b == 8 or b == 16 or b == 32 or b == 64);
    return b;
}

fn store_word_at(kind: WordKind, dst: [*]u8, index: usize, w: WordVal) void {
    const stride = word_bytes(kind);
    assert(stride >= 4 and stride <= 64);
    assert(@backingInt(kind) <= @backingInt(WordKind.w512));
    const ptr = dst + index * stride;
    switch (kind) {
        .w32 => {
            const v: u32 = @truncate(w[0]);
            @memcpy(ptr[0..4], std.mem.asBytes(&v));
        },
        .w64 => @memcpy(ptr[0..8], std.mem.asBytes(&w[0])),
        .w128 => @memcpy(ptr[0..16], std.mem.sliceAsBytes(w[0..2])),
        .w256 => @memcpy(ptr[0..32], std.mem.sliceAsBytes(w[0..4])),
        .w512 => @memcpy(ptr[0..64], std.mem.sliceAsBytes(w[0..8])),
    }
}

fn load_word_at(kind: WordKind, src: [*]const u8, index: usize) WordVal {
    const stride = word_bytes(kind);
    assert(stride >= 4 and stride <= 64);
    assert(@backingInt(kind) <= @backingInt(WordKind.w512));
    const ptr = src + index * stride;
    var w = gpu_ir.word_zero;
    switch (kind) {
        .w32 => {
            var v: u32 = 0;
            @memcpy(std.mem.asBytes(&v), ptr[0..4]);
            w[0] = v;
        },
        .w64 => @memcpy(std.mem.asBytes(&w[0]), ptr[0..8]),
        .w128 => @memcpy(std.mem.sliceAsBytes(w[0..2]), ptr[0..16]),
        .w256 => @memcpy(std.mem.sliceAsBytes(w[0..4]), ptr[0..32]),
        .w512 => @memcpy(std.mem.sliceAsBytes(w[0..8]), ptr[0..64]),
    }
    return w;
}

pub const max_metal_table_pow2: u6 = 27;
pub const max_metal_frontier_cap: u32 = 1 << 25;
pub const initial_metal_frontier_cap: u32 = 1 << 16;
pub const initial_metal_commit_cap: u32 = 1 << 16;
const commit_batch_rounds: u32 = 6;
const bfs_batch_waves: u32 = 16;

const MetalBuffers = struct {
    frontier_a: *MetalBuf,
    frontier_b: *MetalBuf,
    out_count: *MetalBuf,
    gen_count: *MetalBuf,
    viol_flag: *MetalBuf,
    viol_out: *MetalBuf,
    vis_primary: *MetalBuf,
    vis_slots: *MetalBuf,
    rehash_ctr: *MetalBuf,
    bfs_indirect: *MetalBuf,
    frontier_cap: u32,
    table_pow2: u6,
    mode: VisitedMode,

    fn alloc_one(ctx: *MetalCtx, bytes: usize) MetalError!*MetalBuf {
        assert(bytes > 0);
        var buf: ?*MetalBuf = null;
        if (MetalBridge.ttla_metal_alloc_shared(ctx, bytes, &buf) != 0 or buf == null) {
            return error.OutOfMemory;
        }
        assert(MetalBridge.ttla_metal_buf_contents(buf.?) != null);
        return buf.?;
    }

    /// Byte size of the visited "primary" buffer: dense bitmap words or hash tags/keys.
    fn primary_bytes(prog: *const GpuProgram, mode: VisitedMode, table_pow2: u6) usize {
        assert(table_pow2 >= 8 and table_pow2 <= max_metal_table_pow2);
        assert(mode == .hash or gpu_ir.dense_visited_eligible(prog));
        if (mode == .dense_bitmap) return gpu_ir.dense_visited_words(prog.total_bits) * 4;
        return (@as(usize, 1) << table_pow2) * 4;
    }

    /// Empty-slot fill byte: dense bitmap 0, exact_u32 sentinel 0xFF, wide tags 0.
    fn empty_byte(prog: *const GpuProgram, mode: VisitedMode) u32 {
        assert(@backingInt(mode) <= @backingInt(VisitedMode.dense_bitmap));
        assert(prog.hash_layout.word_kind == prog.word_kind);
        if (mode == .hash and prog.hash_layout.strategy == .exact_u32) return 0xFF;
        return 0x00;
    }

    fn visited_bytes(self: *const MetalBuffers, prog: *const GpuProgram) u64 {
        assert(self.table_pow2 >= 8 and self.table_pow2 <= max_metal_table_pow2);
        const wb = word_bytes(prog.word_kind);
        const tcap: usize = @as(usize, 1) << self.table_pow2;
        const exact_slots = prog.hash_layout.strategy == .exact_u32;
        const slots_bytes: usize = if (exact_slots or self.mode == .dense_bitmap)
            wb
        else
            tcap * wb;
        const pbytes = primary_bytes(prog, self.mode, self.table_pow2);
        assert(pbytes > 0 and slots_bytes > 0);
        return @intCast(pbytes + slots_bytes);
    }

    fn init(
        ctx: *MetalCtx,
        prog: *const GpuProgram,
        mode: VisitedMode,
        table_pow2: u6,
        frontier_cap: u32,
    ) MetalError!MetalBuffers {
        assert(table_pow2 >= 8 and table_pow2 <= max_metal_table_pow2);
        assert(frontier_cap >= 1024 and frontier_cap <= max_metal_frontier_cap);
        const wb = word_bytes(prog.word_kind);
        const tcap: usize = @as(usize, 1) << table_pow2;
        const exact_slots = prog.hash_layout.strategy == .exact_u32;
        const slots_bytes: usize = if (exact_slots or mode == .dense_bitmap) wb else tcap * wb;
        const fa = try alloc_one(ctx, @as(usize, frontier_cap) * wb);
        errdefer MetalBridge.ttla_metal_buf_free(fa);
        const fb = try alloc_one(ctx, @as(usize, frontier_cap) * wb);
        errdefer MetalBridge.ttla_metal_buf_free(fb);
        const oc = try alloc_one(ctx, 4);
        errdefer MetalBridge.ttla_metal_buf_free(oc);
        const gc = try alloc_one(ctx, 8);
        errdefer MetalBridge.ttla_metal_buf_free(gc);
        const vf = try alloc_one(ctx, 4);
        errdefer MetalBridge.ttla_metal_buf_free(vf);
        const vo = try alloc_one(ctx, 2 * wb + 8);
        errdefer MetalBridge.ttla_metal_buf_free(vo);
        const pbytes = primary_bytes(prog, mode, table_pow2);
        const vp = try alloc_one(ctx, pbytes);
        errdefer MetalBridge.ttla_metal_buf_free(vp);
        const vs = try alloc_one(ctx, slots_bytes);
        errdefer MetalBridge.ttla_metal_buf_free(vs);
        const rc = try alloc_one(ctx, 8);
        errdefer MetalBridge.ttla_metal_buf_free(rc);
        const bi = try alloc_one(ctx, @sizeOf(BfsIndirectStateC));
        errdefer MetalBridge.ttla_metal_buf_free(bi);
        const fill_byte = empty_byte(prog, mode);
        if (pbytes <= 64 * 1024) {
            @memset(buf_as([*]u8, vp)[0..pbytes], @intCast(fill_byte));
        } else if (MetalBridge.ttla_metal_fill(ctx, vp, fill_byte) != 0) {
            return error.MetalDispatchFailed;
        }
        return .{
            .frontier_a = fa,
            .frontier_b = fb,
            .out_count = oc,
            .gen_count = gc,
            .viol_flag = vf,
            .viol_out = vo,
            .vis_primary = vp,
            .vis_slots = vs,
            .rehash_ctr = rc,
            .bfs_indirect = bi,
            .frontier_cap = frontier_cap,
            .table_pow2 = table_pow2,
            .mode = mode,
        };
    }

    fn deinit(self: *MetalBuffers) void {
        assert(self.frontier_cap >= 1024);
        assert(self.table_pow2 >= 8);
        MetalBridge.ttla_metal_buf_free(self.bfs_indirect);
        MetalBridge.ttla_metal_buf_free(self.rehash_ctr);
        MetalBridge.ttla_metal_buf_free(self.vis_slots);
        MetalBridge.ttla_metal_buf_free(self.vis_primary);
        MetalBridge.ttla_metal_buf_free(self.viol_out);
        MetalBridge.ttla_metal_buf_free(self.viol_flag);
        MetalBridge.ttla_metal_buf_free(self.gen_count);
        MetalBridge.ttla_metal_buf_free(self.out_count);
        MetalBridge.ttla_metal_buf_free(self.frontier_b);
        MetalBridge.ttla_metal_buf_free(self.frontier_a);
    }

    /// Grows the hash table to `2^new_pow2` with the parallel `rehash_table` GPU kernel and
    /// verifies that exactly `expected_keys` keys moved with zero probe exhaustion.
    fn grow_table(
        self: *MetalBuffers,
        ctx: *MetalCtx,
        prog: *const GpuProgram,
        new_pow2: u6,
        expected_keys: u64,
    ) MetalError!void {
        assert(new_pow2 > self.table_pow2 and new_pow2 <= max_metal_table_pow2);
        assert(self.mode == .hash);
        const wb = word_bytes(prog.word_kind);
        const is_exact_u32 = prog.hash_layout.strategy == .exact_u32;
        const old_cap: usize = @as(usize, 1) << self.table_pow2;
        const new_cap: usize = @as(usize, 1) << new_pow2;
        assert(expected_keys <= old_cap);
        const new_vp = try alloc_one(ctx, new_cap * 4);
        errdefer MetalBridge.ttla_metal_buf_free(new_vp);
        const new_vs = if (is_exact_u32) self.vis_slots else try alloc_one(ctx, new_cap * wb);
        errdefer if (!is_exact_u32) MetalBridge.ttla_metal_buf_free(new_vs);
        const args: RehashArgsC = .{
            .params = .{
                .old_cap = @intCast(old_cap),
                .new_mask = @intCast(new_cap - 1),
                .max_probe = @intCast(new_cap),
            },
            .old_primary = self.vis_primary,
            .old_slots = self.vis_slots,
            .new_primary = new_vp,
            .new_slots = new_vs,
            .counters = self.rehash_ctr,
            .empty_byte = empty_byte(prog, .hash),
        };
        if (MetalBridge.ttla_metal_rehash(ctx, &args) != 0) return error.MetalDispatchFailed;
        const ctr = buf_as(*const [2]u32, self.rehash_ctr);
        if (ctr[1] != 0 or ctr[0] != expected_keys) {
            std.debug.print(
                "ttla-metal: GPU rehash 2^{d}->2^{d} moved {d}/{d} keys ({d} failed)\n",
                .{ self.table_pow2, new_pow2, ctr[0], expected_keys, ctr[1] },
            );
            return error.MetalDispatchFailed;
        }
        MetalBridge.ttla_metal_buf_free(self.vis_primary);
        self.vis_primary = new_vp;
        if (!is_exact_u32) {
            MetalBridge.ttla_metal_buf_free(self.vis_slots);
            self.vis_slots = new_vs;
        }
        self.table_pow2 = new_pow2;
    }

    /// Grows once, straight to the smallest power of two keeping `keys / cap < num / 10`.
    fn grow_for_load(
        self: *MetalBuffers,
        ctx: *MetalCtx,
        prog: *const GpuProgram,
        occupied: u64,
        projected: u64,
        load_num: u64,
        max_pow: u6,
    ) MetalError!bool {
        assert(load_num >= 1 and load_num < 10);
        assert(self.table_pow2 <= max_pow and occupied <= projected);
        if (self.mode == .dense_bitmap) return false;
        var target = self.table_pow2;
        while (projected * 10 >= (@as(u64, 1) << target) * load_num and target < max_pow) {
            target += 1;
        }
        if (target == self.table_pow2) return false;
        try self.grow_table(ctx, prog, target, occupied);
        return true;
    }

    fn grow_frontiers(
        self: *MetalBuffers,
        ctx: *MetalCtx,
        prog: *const GpuProgram,
        cur_in: **MetalBuf,
        cur_out: **MetalBuf,
        in_len: u32,
        out_len: u32,
        new_cap: u32,
    ) MetalError!void {
        assert(new_cap > self.frontier_cap and new_cap <= max_metal_frontier_cap);
        assert(in_len <= self.frontier_cap and out_len <= self.frontier_cap);
        const wb = word_bytes(prog.word_kind);
        const new_fa = try alloc_one(ctx, @as(usize, new_cap) * wb);
        errdefer MetalBridge.ttla_metal_buf_free(new_fa);
        const new_fb = try alloc_one(ctx, @as(usize, new_cap) * wb);
        errdefer MetalBridge.ttla_metal_buf_free(new_fb);

        const pairs = [_]struct { src: *MetalBuf, dst: *MetalBuf, len: u32 }{
            .{ .src = cur_in.*, .dst = new_fa, .len = in_len },
            .{ .src = cur_out.*, .dst = new_fb, .len = out_len },
        };
        for (pairs) |pc| {
            if (pc.len == 0) continue;
            const n = @as(usize, pc.len) * wb;
            const src: [*]const u8 = @ptrCast(MetalBridge.ttla_metal_buf_contents(pc.src).?);
            const dst: [*]u8 = @ptrCast(MetalBridge.ttla_metal_buf_contents(pc.dst).?);
            @memcpy(dst[0..n], src[0..n]);
        }
        MetalBridge.ttla_metal_buf_free(self.frontier_a);
        MetalBridge.ttla_metal_buf_free(self.frontier_b);
        self.frontier_a = new_fa;
        self.frontier_b = new_fb;
        self.frontier_cap = new_cap;
        cur_in.* = new_fa;
        cur_out.* = new_fb;
    }
};

const WideCommitBufs = struct {
    cand: *MetalBuf,
    cand_slot: *MetalBuf,
    active_a: *MetalBuf,
    active_b: *MetalBuf,
    cand_count: *MetalBuf,
    residual_count: *MetalBuf,
    indirect: *MetalBuf,
    cap: u32,
    /// Frontier states expanded per `bfs_step` dispatch; halved whenever the candidate
    /// staging buffer overflows (wide `bfs_step` never mutates the visited table).
    chunk: u32 = max_metal_frontier_cap,

    fn init(ctx: *MetalCtx, prog: *const GpuProgram, cap: u32) MetalError!WideCommitBufs {
        assert(cap >= 1024 and cap <= max_metal_frontier_cap);
        assert(prog.hash_layout.strategy != .exact_u32);
        const wb = word_bytes(prog.word_kind);
        const cand = try MetalBuffers.alloc_one(ctx, @as(usize, cap) * wb);
        errdefer MetalBridge.ttla_metal_buf_free(cand);
        const cslot = try MetalBuffers.alloc_one(ctx, @as(usize, cap) * 4);
        errdefer MetalBridge.ttla_metal_buf_free(cslot);
        const act_a = try MetalBuffers.alloc_one(ctx, @as(usize, cap) * 4);
        errdefer MetalBridge.ttla_metal_buf_free(act_a);
        const act_b = try MetalBuffers.alloc_one(ctx, @as(usize, cap) * 4);
        errdefer MetalBridge.ttla_metal_buf_free(act_b);
        const ccnt = try MetalBuffers.alloc_one(ctx, 4);
        errdefer MetalBridge.ttla_metal_buf_free(ccnt);
        const rcnt = try MetalBuffers.alloc_one(ctx, 4);
        errdefer MetalBridge.ttla_metal_buf_free(rcnt);
        const ind = try MetalBuffers.alloc_one(ctx, @sizeOf(CommitIndirectStateC));
        errdefer MetalBridge.ttla_metal_buf_free(ind);
        return .{
            .cand = cand,
            .cand_slot = cslot,
            .active_a = act_a,
            .active_b = act_b,
            .cand_count = ccnt,
            .residual_count = rcnt,
            .indirect = ind,
            .cap = cap,
        };
    }

    fn deinit(self: *WideCommitBufs) void {
        assert(self.cap >= 1024 and self.cap <= max_metal_frontier_cap);
        assert(MetalBridge.ttla_metal_buf_contents(self.cand) != null);
        MetalBridge.ttla_metal_buf_free(self.indirect);
        MetalBridge.ttla_metal_buf_free(self.residual_count);
        MetalBridge.ttla_metal_buf_free(self.cand_count);
        MetalBridge.ttla_metal_buf_free(self.active_b);
        MetalBridge.ttla_metal_buf_free(self.active_a);
        MetalBridge.ttla_metal_buf_free(self.cand_slot);
        MetalBridge.ttla_metal_buf_free(self.cand);
    }

    fn grow(
        self: *WideCommitBufs,
        ctx: *MetalCtx,
        prog: *const GpuProgram,
        new_cap: u32,
    ) MetalError!void {
        assert(new_cap > self.cap and new_cap <= max_metal_frontier_cap);
        assert(prog.hash_layout.strategy != .exact_u32);
        const wb = word_bytes(prog.word_kind);
        const cand = try MetalBuffers.alloc_one(ctx, @as(usize, new_cap) * wb);
        errdefer MetalBridge.ttla_metal_buf_free(cand);
        const cslot = try MetalBuffers.alloc_one(ctx, @as(usize, new_cap) * 4);
        errdefer MetalBridge.ttla_metal_buf_free(cslot);
        const act_a = try MetalBuffers.alloc_one(ctx, @as(usize, new_cap) * 4);
        errdefer MetalBridge.ttla_metal_buf_free(act_a);
        const act_b = try MetalBuffers.alloc_one(ctx, @as(usize, new_cap) * 4);
        errdefer MetalBridge.ttla_metal_buf_free(act_b);
        MetalBridge.ttla_metal_buf_free(self.active_b);
        MetalBridge.ttla_metal_buf_free(self.active_a);
        MetalBridge.ttla_metal_buf_free(self.cand_slot);
        MetalBridge.ttla_metal_buf_free(self.cand);
        self.cand = cand;
        self.cand_slot = cslot;
        self.active_a = act_a;
        self.active_b = act_b;
        self.cap = new_cap;
    }
};

/// Returns `true` if freshly inserted, `false` if already present, `null` if probe limit hit.
fn insert_visited_slot(
    kind: WordKind,
    strategy: gpu_ir.HashStrategy,
    p_ptr: [*]u8,
    s_ptr: [*]u8,
    mask: usize,
    st: WordVal,
) ?bool {
    assert(mask > 0 and (mask & (mask + 1)) == 0);
    assert(@backingInt(kind) <= @backingInt(WordKind.w512));
    const mix = gpu_ir.word_mix64(kind, st);
    var slot: usize = @as(usize, @truncate(mix ^ (mix >> 32))) & mask;
    for (0..4096) |_| {
        if (strategy == .exact_u32) {
            const arr: [*]u32 = @ptrCast(@alignCast(p_ptr));
            const k: u32 = @truncate(st[0]);
            if (arr[slot] == k) return false;
            if (arr[slot] == std.math.maxInt(u32)) {
                arr[slot] = k;
                return true;
            }
        } else {
            const tags: [*]u32 = @ptrCast(@alignCast(p_ptr));
            const h32: u32 = @truncate(mix ^ (mix >> 32));
            const fp = h32 & ~@as(u32, 3);
            const ready = (if (fp == 0) @as(u32, 4) else fp) | 2;
            if (tags[slot] == ready) {
                const existing = load_word_at(kind, s_ptr, slot);
                if (gpu_ir.word_eql(kind, existing, st)) return false;
            } else if (tags[slot] == 0) {
                store_word_at(kind, s_ptr, slot, st);
                tags[slot] = ready;
                return true;
            }
        }
        slot = (slot + 1) & mask;
    }
    return null;
}

fn rehash_visited_entries(
    kind: WordKind,
    strategy: gpu_ir.HashStrategy,
    old_p: [*]const u8,
    old_s: [*]const u8,
    old_cap: usize,
    new_p: [*]u8,
    new_s: [*]u8,
    new_cap: usize,
) void {
    assert(new_cap > old_cap and (new_cap & (new_cap - 1)) == 0);
    assert(old_cap > 0 and (old_cap & (old_cap - 1)) == 0);
    const mask = new_cap - 1;
    if (strategy == .exact_u32) {
        const old_arr: [*]const u32 = @ptrCast(@alignCast(old_p));
        for (0..old_cap) |i| {
            const k = old_arr[i];
            if (k == std.math.maxInt(u32)) continue;
            var st = gpu_ir.word_zero;
            st[0] = k;
            const placed = insert_visited_slot(kind, strategy, new_p, new_s, mask, st);
            assert(placed == true);
        }
    } else {
        const old_tags: [*]const u32 = @ptrCast(@alignCast(old_p));
        for (0..old_cap) |i| {
            const tag = old_tags[i];
            if (tag == 0) continue;
            assert((tag & 3) == 2);
            const st = load_word_at(kind, old_s, i);
            const placed = insert_visited_slot(kind, strategy, new_p, new_s, mask, st);
            assert(placed == true);
        }
    }
}

/// Host-side dense bitmap claim, bit-identical to the emitted `atomic_fetch_or` kernel path.
/// Returns null for an out-of-range key (the kernel reports that as table-full).
fn dense_bitmap_claim(words: []u32, total_bits: u32, key: u32) ?bool {
    assert(total_bits >= 1 and total_bits <= gpu_ir.dense_visited_max_bits);
    assert(words.len == gpu_ir.dense_visited_words(total_bits));
    if ((key >> @intCast(total_bits)) != 0) return null;
    const idx: usize = key >> 5;
    assert(idx < words.len);
    const bit: u32 = @as(u32, 1) << @intCast(key & 31);
    const fresh = (words[idx] & bit) == 0;
    words[idx] |= bit;
    return fresh;
}

fn record_init_violation(
    prog: *const GpuProgram,
    res: *GpuRunResult,
    kind: gpu_sim.GpuViolationKind,
    status: types.CheckStatus,
    state: WordVal,
    inv_idx: ?u32,
) void {
    assert(status != .ok);
    assert(kind != .none);
    res.status = status;
    res.violation = kind;
    res.violation_state = state;
    res.violation_inv_idx = inv_idx;
    if (inv_idx) |idx| {
        if (idx < prog.invariants.len) res.violated_name = prog.invariants[idx].name;
    }
}

fn seed_dense_u32_fast(
    prog: *const GpuProgram,
    bufs: *MetalBuffers,
    res: *GpuRunResult,
) u32 {
    assert(bufs.mode == .dense_bitmap and prog.word_kind == .w32);
    assert(prog.constraints == null and prog.constraints_fast == null and prog.view == null);
    const f_u32 = buf_as([*]u32, bufs.frontier_a);
    const words = buf_as([*]u32, bufs.vis_primary)[0..gpu_ir.dense_visited_words(prog.total_bits)];
    const shift: u5 = @intCast(prog.total_bits);
    var count: u32 = 0;
    for (prog.init_states) |st| {
        res.generated += 1;
        const k: u32 = @truncate(st[0]);
        if ((k >> shift) != 0) {
            record_init_violation(prog, res, .table_full, .runtime_error, st, null);
            return count;
        }
        const idx: usize = k >> 5;
        const bit: u32 = @as(u32, 1) << @intCast(k & 31);
        if ((words[idx] & bit) == 0) {
            words[idx] |= bit;
            res.distinct += 1;
            f_u32[count] = k;
            count += 1;
        }
    }
    return count;
}

fn seed_check_invs(prog: *const GpuProgram, st: WordVal, res: *GpuRunResult) bool {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(res.status == .ok);
    const inv = gpu_sim.check_init_invariants(prog, st) catch {
        record_init_violation(prog, res, .runtime_bail, .runtime_error, st, null);
        return false;
    };
    if (inv) |idx| {
        record_init_violation(prog, res, .invariant, .invariant, st, idx);
        return false;
    }
    return true;
}

/// Seeds initial states identically to `gpu_sim`: checks `CONSTRAINT`, canonicalizes visited
/// keys (`VIEW`), inserts into `vis_primary`/`vis_slots`, and checks all invariants before BFS.
fn seed_init_into_metal(
    prog: *const GpuProgram,
    bufs: *MetalBuffers,
    res: *GpuRunResult,
) u32 {
    assert(prog.init_states.len <= bufs.frontier_cap);
    assert(bufs.table_pow2 >= 8);
    defer {
        res.init_generated = res.generated;
        res.init_distinct = res.distinct;
    }
    if (bufs.mode == .dense_bitmap and prog.word_kind == .w32 and
        prog.constraints == null and prog.constraints_fast == null and
        prog.view == null and prog.invariants.len == 0)
    {
        return seed_dense_u32_fast(prog, bufs, res);
    }
    const kind = prog.word_kind;
    const f_ptr = buf_as([*]u8, bufs.frontier_a);
    const p_ptr = buf_as([*]u8, bufs.vis_primary);
    const s_ptr = buf_as([*]u8, bufs.vis_slots);
    const mask: usize = (@as(usize, 1) << bufs.table_pow2) - 1;
    const dense_words: []u32 = if (bufs.mode == .dense_bitmap)
        buf_as([*]u32, bufs.vis_primary)[0..gpu_ir.dense_visited_words(prog.total_bits)]
    else
        &.{};
    var count: u32 = 0;
    for (prog.init_states) |st| {
        res.generated += 1;
        const allowed = gpu_sim.check_constraints(prog, st) catch {
            record_init_violation(prog, res, .runtime_bail, .runtime_error, st, null);
            return count;
        };
        if (!allowed) {
            if (!seed_check_invs(prog, st, res)) return count;
            continue;
        }
        const key = gpu_sim.canonicalize_key(prog, st) catch {
            record_init_violation(prog, res, .runtime_bail, .runtime_error, st, null);
            return count;
        };
        const ins = if (bufs.mode == .dense_bitmap)
            dense_bitmap_claim(dense_words, prog.total_bits, @truncate(key[0]))
        else
            insert_visited_slot(kind, prog.hash_layout.strategy, p_ptr, s_ptr, mask, key);
        const fresh = ins orelse {
            record_init_violation(prog, res, .table_full, .runtime_error, st, null);
            return count;
        };
        if (!fresh) continue;
        res.distinct += 1;
        if (!seed_check_invs(prog, st, res)) return count;
        store_word_at(kind, f_ptr, count, st);
        count += 1;
    }
    return count;
}

// =========================================================================
// MTLBinaryArchive Pipeline Cache Keying (compiled shader binaries ONLY)
// =========================================================================

/// Bumped whenever the archive contents or host ABI change incompatibly.
pub const cache_version_tag = "ttla-metal-v3";

/// Environment inputs for the archive location (injected so tests stay hermetic).
pub const CacheEnv = struct {
    xdg_cache_home: ?[]const u8 = null,
    home: ?[]const u8 = null,
    no_cache: ?[]const u8 = null,
};

/// Reads process environment variables; compiled to `null` off the Metal platform.
const EnvBridge = if (is_supported_platform) struct {
    fn get(name: [*:0]const u8) ?[]const u8 {
        assert(is_supported_platform);
        const raw = std.c.getenv(name) orelse return null;
        const val = std.mem.span(raw);
        assert(val.len < std.math.maxInt(u32));
        return val;
    }
} else struct {
    fn get(name: [*:0]const u8) ?[]const u8 {
        assert(!is_supported_platform);
        assert(std.mem.span(name).len > 0);
        return null;
    }
};

fn env_flag_set(val: ?[]const u8) bool {
    const v = val orelse return false;
    assert(v.len < std.math.maxInt(u32));
    return v.len > 0 and !std.mem.eql(u8, v, "0");
}

/// `BLAKE3(msl_source || 0 || device_name || 0 || cache_version_tag)` as lowercase hex.
pub fn cache_key_hex(msl_source: []const u8, dev_name: []const u8) [64]u8 {
    assert(msl_source.len > 0);
    assert(dev_name.len < 4096);
    var hasher = std.crypto.hash.Blake3.init(.{});
    hasher.update(msl_source);
    hasher.update(&.{0});
    hasher.update(dev_name);
    hasher.update(&.{0});
    hasher.update(cache_version_tag);
    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    return std.fmt.bytesToHex(digest, .lower);
}

/// Resolves `$XDG_CACHE_HOME/ttla/metal/<key>.metalarchive` (fallback `$HOME/.cache/...`).
/// Returns null when `TTLA_NO_GPU_CACHE` is set or no cache base directory exists.
pub fn resolve_archive_path(
    buf: []u8,
    env: CacheEnv,
    key_hex: []const u8,
) error{NameTooLong}!?[:0]const u8 {
    assert(buf.len >= 128);
    assert(key_hex.len == 64);
    if (env_flag_set(env.no_cache)) return null;
    const xdg = env.xdg_cache_home orelse "";
    const home = env.home orelse "";
    const base, const sub = if (xdg.len > 0 and xdg[0] == '/')
        .{ xdg, "ttla/metal" }
    else if (home.len > 0)
        .{ home, ".cache/ttla/metal" }
    else
        return null;
    return std.fmt.bufPrintSentinel(
        buf,
        "{s}/{s}/{s}.metalarchive",
        .{ base, sub, key_hex },
        0,
    ) catch
        error.NameTooLong;
}

fn archive_path_for(buf: []u8, msl_source: []const u8) ?[:0]const u8 {
    assert(buf.len >= 128);
    assert(msl_source.len > 0);
    const env: CacheEnv = .{
        .xdg_cache_home = EnvBridge.get("XDG_CACHE_HOME"),
        .home = EnvBridge.get("HOME"),
        .no_cache = EnvBridge.get("TTLA_NO_GPU_CACHE"),
    };
    var name_buf: [256]u8 = @splat(0);
    const dev = device_name(&name_buf) orelse "unknown-metal-device";
    const key = cache_key_hex(msl_source, dev);
    return resolve_archive_path(buf, env, &key) catch {
        std.debug.print("ttla-metal: warning: GPU cache path too long; cache disabled\n", .{});
        return null;
    };
}

fn cache_status_of(ctx: *const MetalCtx) CacheStatus {
    const raw = MetalBridge.ttla_metal_cache_status(ctx);
    assert(raw >= 0 and raw <= @backingInt(CacheStatus.write_failed));
    return @fromBackingInt(@intCast(raw));
}

/// Where the MTLBinaryArchive lives: resolved from the environment, disabled, or explicit.
pub const ArchiveSel = union(enum) {
    from_env,
    none,
    path: [:0]const u8,
};

fn create_metal_ctx(
    gpa: Allocator,
    msl_src: []const u8,
    sel: ArchiveSel,
    err_out: ?*[]u8,
) MetalError!*MetalCtx {
    assert(msl_src.len > 0);
    assert(is_supported_platform);
    var path_buf: [4096]u8 = undefined;
    const archive: ?[:0]const u8 = switch (sel) {
        .from_env => archive_path_for(&path_buf, msl_src),
        .none => null,
        .path => |p| p,
    };
    var err_buf: [512]u8 = @splat(0);
    var ctx_opt: ?*MetalCtx = null;
    const rc = MetalBridge.ttla_metal_create(
        msl_src.ptr,
        msl_src.len,
        "bfs_step",
        if (archive) |a| a.ptr else null,
        &err_buf,
        err_buf.len,
        &ctx_opt,
    );
    if (rc != 0 or ctx_opt == null) {
        const len = std.mem.indexOfScalar(u8, &err_buf, 0) orelse err_buf.len;
        if (err_out) |eo| {
            eo.* = try gpa.dupe(u8, err_buf[0..len]);
        } else {
            const stage = if (rc == -4) "pipeline creation" else "MSL compile";
            std.debug.print("ttla-metal: {s} failed (rc={d}): {s}\n", .{
                stage,
                rc,
                err_buf[0..len],
            });
        }
        return error.MetalCompileFailed;
    }
    const status = cache_status_of(ctx_opt.?);
    if (status == .write_failed) {
        std.debug.print("ttla-metal: warning: could not write MTLBinaryArchive {s}\n", .{
            archive orelse "",
        });
    }
    if (env_flag_set(EnvBridge.get("TTLA_METAL_VERBOSE"))) {
        std.debug.print("ttla-metal: cache={s}\n", .{@tagName(status)});
    }
    return ctx_opt.?;
}

/// Runs `prog` on the Apple Silicon Metal GPU (macOS only).
/// Returns `error.MetalUnavailable` cleanly on non-macOS hosts so callers fall back to CPU JIT.
/// `TTLA_GPU_VISITED=hash` forces the hash-table visited set (A/B testing the dense bitmap).
pub fn run_metal(
    gpa: Allocator,
    prog: *const GpuProgram,
    cfg: GpuRunConfig,
    err_out: ?*[]u8,
) MetalError!GpuRunResult {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(cfg.initial_table_pow2 >= 4 and cfg.initial_table_pow2 <= cfg.max_table_pow2);
    return run_metal_archive(gpa, prog, cfg, .from_env, err_out);
}

/// `run_metal` with an explicit MTLBinaryArchive location (tests pass `.none` or a temp path).
pub fn run_metal_archive(
    gpa: Allocator,
    prog: *const GpuProgram,
    cfg: GpuRunConfig,
    archive: ArchiveSel,
    err_out: ?*[]u8,
) MetalError!GpuRunResult {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(cfg.initial_table_pow2 >= 4 and cfg.initial_table_pow2 <= cfg.max_table_pow2);
    if (comptime !is_supported_platform) return error.MetalUnavailable;
    if (!is_available()) return error.MetalUnavailable;
    if (prog.symmetry != null or
        (prog.view != null and prog.view.? == .parts) or
        prog.state_domain != null or
        prog.implied_inits.len > 0)
    {
        return error.MetalUnavailable;
    }

    const force_hash = cfg.visited_mode == .hash or
        std.mem.eql(u8, EnvBridge.get("TTLA_GPU_VISITED") orelse "", "hash");
    const mode = gpu_ir.select_visited_mode(prog, force_hash);
    const io = std.Io.Threaded.global_single_threaded.io();
    const t_compile = std.Io.Timestamp.now(io, .awake);
    const msl_src = try gpu_msl.emit_kernel_mode(gpa, prog, .msl, mode);
    defer gpa.free(msl_src);
    const ctx = try create_metal_ctx(gpa, msl_src, archive, err_out);
    defer MetalBridge.ttla_metal_destroy(ctx);
    const t_exec = std.Io.Timestamp.now(io, .awake);
    var res = try run_metal_attempts(ctx, prog, cfg, mode);
    const t_done = std.Io.Timestamp.now(io, .awake);
    res.compile_ms = @intCast(@max(t_compile.durationTo(t_exec).toMilliseconds(), 0));
    res.exec_ms = @intCast(@max(t_exec.durationTo(t_done).toMilliseconds(), 0));
    const cstat = MetalBridge.ttla_metal_cache_status(ctx);
    res.cache_status = if (cstat >= 0 and cstat <= 255) @intCast(cstat) else 0;
    res.used_metal = true;
    res.dense_visited = mode == .dense_bitmap;
    if (res.status == .runtime_error) {
        std.debug.print("ttla-metal: GPU run ended in runtime error ({s})\n", .{
            @tagName(res.violation),
        });
    } else if (env_flag_set(EnvBridge.get("TTLA_METAL_VERBOSE"))) {
        std.debug.print(
            "ttla-metal: mode={s} compile={d}ms exec={d}ms waves={d} peak_tab={d}MB grows={d}\n",
            .{
                @tagName(mode),
                res.compile_ms,
                res.exec_ms,
                res.waves,
                res.peak_table_bytes / (1024 * 1024),
                res.table_resizes,
            },
        );
    }
    return res;
}

fn run_metal_attempts(
    ctx: *MetalCtx,
    prog: *const GpuProgram,
    cfg: GpuRunConfig,
    mode: VisitedMode,
) MetalError!GpuRunResult {
    assert(cfg.initial_table_pow2 <= cfg.max_table_pow2);
    assert(mode == .hash or gpu_ir.dense_visited_eligible(prog));
    const max_pow: u6 = @min(cfg.max_table_pow2, max_metal_table_pow2);
    var tpow: u6 = @min(max_pow, @max(cfg.initial_table_pow2, 8));
    const init_need: u32 = @intCast(
        @min(@as(usize, max_metal_frontier_cap), prog.init_states.len * 2),
    );
    var fcap: u32 = @min(max_metal_frontier_cap, @max(init_need, initial_metal_frontier_cap));
    var ccap: u32 = @min(max_metal_frontier_cap, @max(fcap, initial_metal_commit_cap));
    const is_wide = prog.hash_layout.strategy != .exact_u32;
    var attempt: u8 = 0;
    while (attempt < 8) : (attempt += 1) {
        var bufs = try MetalBuffers.init(ctx, prog, mode, tpow, fcap);
        defer bufs.deinit();
        var wide_opt: ?WideCommitBufs = if (is_wide)
            try WideCommitBufs.init(ctx, prog, ccap)
        else
            null;
        defer if (wide_opt) |*w| w.deinit();
        const wide_ptr: ?*WideCommitBufs = if (wide_opt != null) &wide_opt.? else null;
        const res = try run_metal_waves(ctx, prog, &bufs, wide_ptr, cfg, max_pow);
        if (res.violation == .table_full and mode == .hash and bufs.table_pow2 < max_pow) {
            tpow = @min(max_pow, bufs.table_pow2 + 2);
            continue;
        }
        if (res.violation == .frontier_overflow and
            (bufs.frontier_cap < max_metal_frontier_cap or
                (wide_ptr != null and wide_ptr.?.cap < max_metal_frontier_cap)))
        {
            fcap = @min(max_metal_frontier_cap, bufs.frontier_cap * 4);
            ccap = @min(max_metal_frontier_cap, if (wide_ptr) |w| w.cap * 4 else ccap * 4);
            continue;
        }
        return res;
    }
    return error.MetalDispatchFailed;
}

fn table_load_num(table_pow2: u6) u64 {
    assert(table_pow2 >= 8 and table_pow2 <= max_metal_table_pow2);
    const num: u64 = if (table_pow2 >= 23) 7 else 5;
    assert(num == 5 or num == 7);
    return num;
}

fn maybe_grow_buffers(
    ctx: *MetalCtx,
    prog: *const GpuProgram,
    bufs: *MetalBuffers,
    wide: ?*WideCommitBufs,
    cur_in: **MetalBuf,
    cur_out: **MetalBuf,
    flen: u32,
    distinct: u64,
    max_pow: u6,
    table_resizes: *u32,
) MetalError!void {
    assert(bufs.table_pow2 >= 8 and bufs.table_pow2 <= max_pow);
    assert(flen <= bufs.frontier_cap);
    const load_num = table_load_num(bufs.table_pow2);
    if (try bufs.grow_for_load(ctx, prog, distinct, distinct, load_num, max_pow)) {
        table_resizes.* += 1;
    }
    if (flen >= bufs.frontier_cap / 4 and bufs.frontier_cap < max_metal_frontier_cap) {
        var next_cap = bufs.frontier_cap;
        while (flen >= next_cap / 4 and next_cap < max_metal_frontier_cap) {
            next_cap = @min(max_metal_frontier_cap, next_cap * 4);
        }
        try bufs.grow_frontiers(ctx, prog, cur_in, cur_out, flen, 0, next_cap);
    }
    if (wide) |w| {
        if (flen >= w.cap / 8 and w.cap < max_metal_frontier_cap) {
            var next_cap = w.cap;
            while (flen >= next_cap / 8 and next_cap < max_metal_frontier_cap) {
                next_cap = @min(max_metal_frontier_cap, next_cap * 4);
            }
            try w.grow(ctx, prog, next_cap);
        }
    }
}

fn buf_as(comptime T: type, b: *MetalBuf) T {
    const raw = MetalBridge.ttla_metal_buf_contents(b);
    assert(raw != null);
    assert(@typeInfo(T) == .pointer);
    return @ptrCast(@alignCast(raw.?));
}

fn build_wave_args(
    bufs: *const MetalBuffers,
    cur_in: *MetalBuf,
    out_buf: *MetalBuf,
    out_cap: u32,
    out_count: *MetalBuf,
    flen: u32,
    chk_dl: u32,
    cfg: GpuRunConfig,
) WaveArgsC {
    assert(bufs.table_pow2 >= 8 and bufs.table_pow2 <= max_metal_table_pow2);
    assert(flen > 0 and flen <= bufs.frontier_cap);
    return .{
        .params = .{
            .frontier_in_len = flen,
            .frontier_out_cap = out_cap,
            .table_mask = (@as(u32, 1) << @intCast(bufs.table_pow2)) - 1,
            .check_deadlock = chk_dl,
            .max_probe = cfg.max_probe,
        },
        .frontier_in = cur_in,
        .frontier_out = out_buf,
        .out_count = out_count,
        .generated_count = bufs.gen_count,
        .violation_flag = bufs.viol_flag,
        .violation_out = bufs.viol_out,
        .visited_primary = bufs.vis_primary,
        .visited_slots = bufs.vis_slots,
    };
}

fn run_commit_rounds(
    ctx: *MetalCtx,
    bufs: *MetalBuffers,
    wide: *WideCommitBufs,
    frontier_out: *MetalBuf,
    cand_len: u32,
    cfg: GpuRunConfig,
) MetalError!void {
    assert(cand_len > 0 and cand_len <= wide.cap);
    assert(bufs.mode == .hash);
    const vflag = buf_as(*u32, bufs.viol_flag);
    const ind = buf_as(*const CommitIndirectStateC, wide.indirect);
    const tmask: u32 = (@as(u32, 1) << @intCast(bufs.table_pow2)) - 1;
    var active_len: u32 = cand_len;
    var use_active: u32 = 0;
    var act_in = wide.active_a;
    var act_out = wide.active_b;
    var round: u32 = 0;
    while (active_len > 0 and round < cfg.max_probe) {
        const batch = @min(commit_batch_rounds, cfg.max_probe - round);
        const cargs: CommitArgsC = .{
            .params = .{
                .active_len = active_len,
                .frontier_out_cap = bufs.frontier_cap,
                .table_mask = tmask,
                .max_probe = cfg.max_probe,
                .use_active = use_active,
            },
            .cand = wide.cand,
            .cand_slot = wide.cand_slot,
            .active_in = act_in,
            .active_out = act_out,
            .residual_count = wide.residual_count,
            .frontier_out = frontier_out,
            .out_count = bufs.out_count,
            .violation_flag = bufs.viol_flag,
            .violation_out = bufs.viol_out,
            .visited_primary = bufs.vis_primary,
            .visited_slots = bufs.vis_slots,
        };
        if (MetalBridge.ttla_metal_commit_batch(ctx, &cargs, wide.indirect, batch) != 0) {
            return error.MetalDispatchFailed;
        }
        if (vflag.* != 0) break;
        round += ind.rounds_done;
        active_len = ind.active_len;
        if (active_len > 0) {
            assert(ind.rounds_done == batch);
            if ((batch & 1) != 0) {
                const tmp = act_in;
                act_in = act_out;
                act_out = tmp;
            }
            use_active = 1;
        }
    }
    if (active_len > 0 and vflag.* == 0) {
        vflag.* = @backingInt(gpu_sim.GpuViolationKind.table_full);
    }
}

/// Commits `cand_len` staged candidates, appending unique states to `cur_out` at `out_base`.
/// Returns the new output length (may exceed capacity only alongside a recorded violation).
fn commit_wide_candidates(
    ctx: *MetalCtx,
    prog: *const GpuProgram,
    bufs: *MetalBuffers,
    wide: *WideCommitBufs,
    cur_in: **MetalBuf,
    cur_out: **MetalBuf,
    in_len: u32,
    out_base: u32,
    cand_len: u32,
    cfg: GpuRunConfig,
    max_pow: u6,
    res: *GpuRunResult,
) MetalError!u32 {
    assert(cand_len <= wide.cap);
    assert(prog.hash_layout.strategy != .exact_u32);
    assert(in_len <= bufs.frontier_cap and out_base <= bufs.frontier_cap);
    if (cand_len == 0) return out_base;
    const occupied = res.distinct + out_base;
    const grew = if (bufs.table_pow2 >= 23)
        try bufs.grow_for_load(ctx, prog, occupied, occupied, 7, max_pow)
    else
        try bufs.grow_for_load(ctx, prog, occupied, occupied + cand_len, 6, max_pow);
    if (grew) res.table_resizes += 1;
    const need: u64 = @as(u64, out_base) + cand_len;
    if (need > bufs.frontier_cap and bufs.frontier_cap < max_metal_frontier_cap) {
        var new_cap = bufs.frontier_cap;
        while (new_cap < need and new_cap < max_metal_frontier_cap) {
            new_cap = @min(max_metal_frontier_cap, new_cap * 2);
        }
        try bufs.grow_frontiers(ctx, prog, cur_in, cur_out, in_len, out_base, new_cap);
    }
    const out_cnt = buf_as(*u32, bufs.out_count);
    out_cnt.* = out_base;
    try run_commit_rounds(ctx, bufs, wide, cur_out.*, cand_len, cfg);
    return out_cnt.*;
}

const viol_frontier_overflow: u32 = @backingInt(gpu_sim.GpuViolationKind.frontier_overflow);

/// Wide-state wave: expands `cur_in` in chunks so the candidate staging buffer never
/// overflows. An overflowing chunk is retried at half size; this is exact because the wide
/// `bfs_step` only probes the visited table and its `generated` count is discarded.
fn dispatch_wide_wave(
    ctx: *MetalCtx,
    prog: *const GpuProgram,
    bufs: *MetalBuffers,
    w: *WideCommitBufs,
    cur_in: **MetalBuf,
    cur_out: **MetalBuf,
    flen: u32,
    chk_dl: u32,
    cfg: GpuRunConfig,
    max_pow: u6,
    res: *GpuRunResult,
) MetalError!u32 {
    assert(flen > 0 and flen <= bufs.frontier_cap);
    assert(w.chunk >= 1);
    const vflag = buf_as(*u32, bufs.viol_flag);
    const wb = word_bytes(prog.word_kind);
    var out_total: u32 = 0;
    var start: u32 = 0;
    while (start < flen) {
        const len = @min(w.chunk, flen - start);
        buf_as(*u64, bufs.gen_count).* = 0;
        buf_as(*u32, w.cand_count).* = 0;
        var args = build_wave_args(bufs, cur_in.*, w.cand, w.cap, w.cand_count, len, chk_dl, cfg);
        args.frontier_in_offset = @as(u64, start) * wb;
        if (MetalBridge.ttla_metal_dispatch_wave(ctx, &args) != 0) return error.MetalDispatchFailed;
        const clen = buf_as(*u32, w.cand_count).*;
        if (vflag.* == viol_frontier_overflow and clen > w.cap) {
            if (w.cap < max_metal_frontier_cap) {
                vflag.* = 0;
                var next_cap = w.cap;
                while (next_cap < clen and next_cap < max_metal_frontier_cap) {
                    next_cap = @min(max_metal_frontier_cap, next_cap * 2);
                }
                try w.grow(ctx, prog, next_cap);
                continue;
            }
            if (len > 1) {
                vflag.* = 0;
                w.chunk = len / 2;
                continue;
            }
        }
        res.generated += buf_as(*u64, bufs.gen_count).*;
        if (vflag.* != 0) return out_total;
        out_total = try commit_wide_candidates(
            ctx,
            prog,
            bufs,
            w,
            cur_in,
            cur_out,
            flen,
            out_total,
            clen,
            cfg,
            max_pow,
            res,
        );
        if (vflag.* != 0) return out_total;
        start += len;
        if (clen <= w.cap / 4 and w.chunk <= max_metal_frontier_cap / 2) w.chunk *= 2;
    }
    return out_total;
}

fn dispatch_bfs_batch(
    ctx: *MetalCtx,
    prog: *const GpuProgram,
    bufs: *MetalBuffers,
    cur_in: **MetalBuf,
    cur_out: **MetalBuf,
    flen: u32,
    chk_dl: u32,
    cfg: GpuRunConfig,
    max_pow: u6,
    res: *GpuRunResult,
) MetalError!u32 {
    assert(flen > 0 and flen <= bufs.frontier_cap);
    assert(bufs.table_pow2 >= 8 and bufs.table_pow2 <= max_pow);
    const ind = buf_as(*BfsIndirectStateC, bufs.bfs_indirect);
    const cap_u64: u64 = @as(u64, 1) << bufs.table_pow2;
    const load_num = table_load_num(bufs.table_pow2);
    const tgrow: u64 = if (bufs.mode == .hash and bufs.table_pow2 < max_pow)
        (cap_u64 * load_num + 9) / 10
    else
        std.math.maxInt(u64);
    ind.grow_thresh = if (bufs.frontier_cap < max_metal_frontier_cap)
        bufs.frontier_cap / 4
    else
        std.math.maxInt(u32);
    ind.table_grow_lo = @truncate(tgrow);
    ind.table_grow_hi = @truncate(tgrow >> 32);
    ind.distinct_lo = @truncate(res.distinct);
    ind.distinct_hi = @truncate(res.distinct >> 32);
    const gen_cnt = buf_as(*u64, bufs.gen_count);
    gen_cnt.* = 0;
    const args = build_wave_args(
        bufs,
        cur_in.*,
        cur_out.*,
        bufs.frontier_cap,
        bufs.out_count,
        flen,
        chk_dl,
        cfg,
    );
    if (MetalBridge.ttla_metal_bfs_batch(ctx, &args, bufs.bfs_indirect, bfs_batch_waves) != 0) {
        return error.MetalDispatchFailed;
    }
    res.waves += ind.waves_done;
    res.depth += ind.waves_done;
    res.peak_frontier = @max(res.peak_frontier, ind.peak_frontier);
    res.distinct = (@as(u64, ind.distinct_hi) << 32) | ind.distinct_lo;
    res.generated += gen_cnt.*;
    const vflag = buf_as(*const u32, bufs.viol_flag).*;
    if (vflag != 0) {
        decode_metal_violation(prog, vflag, buf_as([*]const u8, bufs.viol_out), res);
        return 0;
    }
    if ((ind.waves_done & 1) != 0) {
        const tmp = cur_in.*;
        cur_in.* = cur_out.*;
        cur_out.* = tmp;
    }
    return ind.frontier_in_len;
}

fn step_wide_wave(
    ctx: *MetalCtx,
    prog: *const GpuProgram,
    bufs: *MetalBuffers,
    wide: *WideCommitBufs,
    cur_in: **MetalBuf,
    cur_out: **MetalBuf,
    flen: u32,
    chk_dl: u32,
    cfg: GpuRunConfig,
    max_pow: u6,
    res: *GpuRunResult,
) MetalError!u32 {
    assert(flen > 0 and flen <= bufs.frontier_cap);
    assert(bufs.table_pow2 >= 8 and bufs.table_pow2 <= max_pow);
    res.depth += 1;
    res.waves += 1;
    res.peak_frontier = @max(res.peak_frontier, flen);
    buf_as(*u64, bufs.gen_count).* = 0;
    const next_len = try dispatch_wide_wave(
        ctx,
        prog,
        bufs,
        wide,
        cur_in,
        cur_out,
        flen,
        chk_dl,
        cfg,
        max_pow,
        res,
    );
    res.distinct += @min(next_len, bufs.frontier_cap);
    const vflag = buf_as(*const u32, bufs.viol_flag).*;
    if (vflag != 0) {
        decode_metal_violation(prog, vflag, buf_as([*]const u8, bufs.viol_out), res);
        return 0;
    }
    const tmp = cur_in.*;
    cur_in.* = cur_out.*;
    cur_out.* = tmp;
    return next_len;
}

fn run_metal_waves(
    ctx: *MetalCtx,
    prog: *const GpuProgram,
    bufs: *MetalBuffers,
    wide: ?*WideCommitBufs,
    cfg: GpuRunConfig,
    max_pow: u6,
) MetalError!GpuRunResult {
    assert(prog.init_states.len <= bufs.frontier_cap);
    assert(bufs.table_pow2 >= 8 and bufs.table_pow2 <= max_pow);
    var res: GpuRunResult = .{};
    var flen = seed_init_into_metal(prog, bufs, &res);
    if (res.status != .ok) {
        res.depth = 1;
        return res;
    }
    if (flen == 0 and res.generated > 0) res.depth = 1;

    buf_as(*u32, bufs.viol_flag).* = 0;
    var cur_in = bufs.frontier_a;
    var cur_out = bufs.frontier_b;
    const chk_dl: u32 = @intFromBool(cfg.check_deadlock and prog.check_deadlock);

    while (flen > 0) {
        try maybe_grow_buffers(
            ctx,
            prog,
            bufs,
            wide,
            &cur_in,
            &cur_out,
            flen,
            res.distinct,
            max_pow,
            &res.table_resizes,
        );
        flen = if (wide) |w|
            try step_wide_wave(
                ctx,
                prog,
                bufs,
                w,
                &cur_in,
                &cur_out,
                flen,
                chk_dl,
                cfg,
                max_pow,
                &res,
            )
        else
            try dispatch_bfs_batch(
                ctx,
                prog,
                bufs,
                &cur_in,
                &cur_out,
                flen,
                chk_dl,
                cfg,
                max_pow,
                &res,
            );
    }
    res.peak_table_bytes = bufs.visited_bytes(prog);
    return res;
}

fn decode_metal_violation(
    prog: *const GpuProgram,
    flag: u32,
    vout: [*]const u8,
    res: *GpuRunResult,
) void {
    assert(flag != 0);
    const kind = prog.word_kind;
    const wb = word_bytes(kind);
    assert(wb >= 4 and wb <= 64);
    res.violation_state = load_word_at(kind, vout, 0);
    res.violation_parent = load_word_at(kind, vout, 1);
    var inv_idx: u32 = 0;
    @memcpy(std.mem.asBytes(&inv_idx), vout[2 * wb ..][0..4]);
    switch (flag) {
        1 => {
            res.status = .invariant;
            res.violation = .invariant;
            res.violation_inv_idx = inv_idx;
            if (inv_idx < prog.invariants.len) res.violated_name = prog.invariants[inv_idx].name;
        },
        2 => {
            res.status = .deadlock;
            res.violation = .deadlock;
        },
        6 => {
            res.status = .action_property;
            res.violation = .implied_action;
        },
        else => {
            res.status = .runtime_error;
            res.violation = switch (flag) {
                3 => .table_full,
                4 => .frontier_overflow,
                else => .runtime_bail,
            };
        },
    }
}

test "gpu_metal: platform gate and word serialization roundtrip on non-macOS" {
    const testing = std.testing;
    if (comptime !is_supported_platform) {
        try testing.expect(!is_available());
    }
    var raw_buf: [128]u8 = @splat(0);
    inline for (.{ WordKind.w32, WordKind.w64, WordKind.w128, WordKind.w256, WordKind.w512 }) |k| {
        var w = gpu_ir.word_zero;
        w[0] = 0x1234_5678;
        if (gpu_ir.kind_lanes(k) >= 2) w[1] = 0xDEAD_BEEF_CAFE_BABE;
        if (gpu_ir.kind_lanes(k) >= 4) w[3] = 0x0123_4567_89AB_CDEF;
        store_word_at(k, &raw_buf, 1, w);
        const back = load_word_at(k, &raw_buf, 1);
        try testing.expect(gpu_ir.word_eql(k, w, back));
    }
}

test "gpu_metal: visited table rehash preserves exact_u32 and wide fp30 entries" {
    const testing = std.testing;
    const old_cap: usize = 256;
    const new_cap: usize = 512;
    var old_u32: [old_cap]u32 = @splat(std.math.maxInt(u32));
    var new_u32: [new_cap]u32 = @splat(std.math.maxInt(u32));
    var dummy: [64]u8 = @splat(0);
    for (0..150) |i| {
        var st = gpu_ir.word_zero;
        st[0] = @intCast(i * 17 + 3);
        try testing.expectEqual(@as(?bool, true), insert_visited_slot(
            .w32,
            .exact_u32,
            std.mem.sliceAsBytes(&old_u32).ptr,
            &dummy,
            old_cap - 1,
            st,
        ));
    }
    rehash_visited_entries(
        .w32,
        .exact_u32,
        std.mem.sliceAsBytes(&old_u32).ptr,
        &dummy,
        old_cap,
        std.mem.sliceAsBytes(&new_u32).ptr,
        &dummy,
        new_cap,
    );
    for (0..150) |i| {
        var st = gpu_ir.word_zero;
        st[0] = @intCast(i * 17 + 3);
        try testing.expectEqual(@as(?bool, false), insert_visited_slot(
            .w32,
            .exact_u32,
            std.mem.sliceAsBytes(&new_u32).ptr,
            &dummy,
            new_cap - 1,
            st,
        ));
    }
    var old_tags: [old_cap]u32 = @splat(0);
    var old_slots: [old_cap * 16]u8 = @splat(0);
    var new_tags: [new_cap]u32 = @splat(0);
    var new_slots: [new_cap * 16]u8 = @splat(0);
    for (0..120) |i| {
        var st = gpu_ir.word_zero;
        st[0] = @as(u64, i) *% 0x9E37_79B9_7F4A_7C15 +% 1;
        st[1] = @as(u64, i) ^ 0xCAFE_BABE;
        try testing.expectEqual(@as(?bool, true), insert_visited_slot(
            .w128,
            .fp64_verify_slot,
            std.mem.sliceAsBytes(&old_tags).ptr,
            &old_slots,
            old_cap - 1,
            st,
        ));
    }
    rehash_visited_entries(
        .w128,
        .fp64_verify_slot,
        std.mem.sliceAsBytes(&old_tags).ptr,
        &old_slots,
        old_cap,
        std.mem.sliceAsBytes(&new_tags).ptr,
        &new_slots,
        new_cap,
    );
    for (0..120) |i| {
        var st = gpu_ir.word_zero;
        st[0] = @as(u64, i) *% 0x9E37_79B9_7F4A_7C15 +% 1;
        st[1] = @as(u64, i) ^ 0xCAFE_BABE;
        try testing.expectEqual(@as(?bool, false), insert_visited_slot(
            .w128,
            .fp64_verify_slot,
            std.mem.sliceAsBytes(&new_tags).ptr,
            &new_slots,
            new_cap - 1,
            st,
        ));
    }
}

test "gpu_metal: archive cache key and path honor XDG_CACHE_HOME, HOME, TTLA_NO_GPU_CACHE" {
    const testing = std.testing;
    const k1 = cache_key_hex("kernel void a() {}", "Apple M4 Max");
    const k2 = cache_key_hex("kernel void a() {}", "Apple M4 Max");
    const k_dev = cache_key_hex("kernel void a() {}", "Apple M3");
    const k_src = cache_key_hex("kernel void b() {}", "Apple M4 Max");
    try testing.expectEqualSlices(u8, &k1, &k2);
    try testing.expect(!std.mem.eql(u8, &k1, &k_dev));
    try testing.expect(!std.mem.eql(u8, &k1, &k_src));
    var buf: [512]u8 = undefined;
    const xdg = (try resolve_archive_path(&buf, .{ .xdg_cache_home = "/x", .home = "/h" }, &k1)).?;
    try testing.expect(std.mem.startsWith(u8, xdg, "/x/ttla/metal/"));
    try testing.expect(std.mem.endsWith(u8, xdg, ".metalarchive"));
    try testing.expect(std.mem.indexOf(u8, xdg, &k1) != null);
    const home = (try resolve_archive_path(&buf, .{ .home = "/h" }, &k1)).?;
    try testing.expect(std.mem.startsWith(u8, home, "/h/.cache/ttla/metal/"));
    const rel = (try resolve_archive_path(&buf, .{ .xdg_cache_home = "r", .home = "/h" }, &k1)).?;
    try testing.expect(std.mem.startsWith(u8, rel, "/h/.cache/ttla/metal/"));
    const off_env: CacheEnv = .{ .home = "/h", .no_cache = "1" };
    const zero_env: CacheEnv = .{ .home = "/h", .no_cache = "0" };
    try testing.expect((try resolve_archive_path(&buf, off_env, &k1)) == null);
    try testing.expect((try resolve_archive_path(&buf, zero_env, &k1)) != null);
    try testing.expect((try resolve_archive_path(&buf, .{}, &k1)) == null);
    var small: [128]u8 = undefined;
    const long_home = "/" ++ @as([120]u8, @splat('a'));
    const long_env: CacheEnv = .{ .home = long_home };
    try testing.expectError(error.NameTooLong, resolve_archive_path(&small, long_env, &k1));
}

test "gpu_metal: host dense bitmap claim is exact and rejects out-of-range keys" {
    const testing = std.testing;
    var words: [32]u32 = @splat(0);
    try testing.expectEqual(@as(usize, 32), gpu_ir.dense_visited_words(10));
    for (0..1024) |k| {
        try testing.expectEqual(@as(?bool, true), dense_bitmap_claim(&words, 10, @intCast(k)));
    }
    for (0..1024) |k| {
        try testing.expectEqual(@as(?bool, false), dense_bitmap_claim(&words, 10, @intCast(k)));
    }
    try testing.expectEqual(@as(?bool, null), dense_bitmap_claim(&words, 10, 1024));
    for (words) |w| try testing.expectEqual(std.math.maxInt(u32), w);
    var one: [1]u32 = @splat(0);
    try testing.expectEqual(@as(?bool, true), dense_bitmap_claim(&one, 3, 7));
    try testing.expectEqual(@as(?bool, null), dense_bitmap_claim(&one, 3, 8));
}

const test_grid3_tla =
    \\---- MODULE Grid3 ----
    \\EXTENDS Naturals
    \\VARIABLES a, b, c
    \\TypeOK == a \in 0..63 /\ b \in 0..63 /\ c \in 0..63
    \\Init == a = 0 /\ b = 0 /\ c = 0
    \\Next ==
    \\  \/ (a < 63 /\ a' = a + 1 /\ UNCHANGED <<b, c>>)
    \\  \/ (b < 63 /\ b' = b + 1 /\ UNCHANGED <<a, c>>)
    \\  \/ (c < 63 /\ c' = c + 1 /\ UNCHANGED <<a, b>>)
    \\====
;
const test_grid3_cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nCHECK_DEADLOCK FALSE\n";

const test_wide50_tla =
    \\---- MODULE Wide50 ----
    \\EXTENDS Naturals
    \\VARIABLES a, b, c, d, e
    \\TypeOK == /\ a \in 0..1023 /\ b \in 0..1023 /\ c \in 0..1023
    \\          /\ d \in 0..1023 /\ e \in 0..1023
    \\Init == a = 0 /\ b = 0 /\ c = 0 /\ d = 0 /\ e = 0
    \\Next ==
    \\  \/ (a < 299 /\ a' = a + 1 /\ UNCHANGED <<b, c, d, e>>)
    \\  \/ (b < 299 /\ b' = b + 1 /\ UNCHANGED <<a, c, d, e>>)
    \\====
;
const test_wide50_cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nCHECK_DEADLOCK FALSE\n";

const test_diehard_tla =
    \\---- MODULE DieHard ----
    \\EXTENDS Naturals
    \\VARIABLES small, big
    \\TypeOK == small \in 0..3 /\ big \in 0..5
    \\Init == small = 0 /\ big = 0
    \\FillSmall == small' = 3 /\ big' = big
    \\FillBig == big' = 5 /\ small' = small
    \\EmptySmall == small' = 0 /\ big' = big
    \\EmptyBig == big' = 0 /\ small' = small
    \\SmallToBig ==
    \\    IF big + small <= 5
    \\    THEN /\ big' = big + small /\ small' = 0
    \\    ELSE /\ big' = 5 /\ small' = small - (5 - big)
    \\BigToSmall ==
    \\    IF small + big <= 3
    \\    THEN /\ small' = small + big /\ big' = 0
    \\    ELSE /\ small' = 3 /\ big' = big - (3 - small)
    \\Next == FillSmall \/ FillBig \/ EmptySmall \/ EmptyBig \/ SmallToBig \/ BigToSmall
    \\NotSolved == big /= 4
    \\====
;
const test_diehard_cfg = "INIT Init\nNEXT Next\nINVARIANTS TypeOK NotSolved\n";

const test_deadlock_tla =
    \\---- MODULE DeadlockSpec ----
    \\EXTENDS Naturals
    \\VARIABLE x
    \\TypeOK == x \in 0..3
    \\Init == x = 0
    \\Next == x < 3 /\ x' = x + 1
    \\====
;
const test_deadlock_cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";

/// Re-inserts `n` synthetic keys through repeated GPU `rehash_table` growth and verifies
/// that the final table holds exactly those keys (CPU probe oracle) with no duplicates.
fn expect_gpu_rehash_preserves(ctx: *MetalCtx, prog: *const GpuProgram, n: u32) !void {
    const testing = std.testing;
    assert(n > 0 and n < (1 << 20));
    var bufs = try MetalBuffers.init(ctx, prog, .hash, 8, 1024);
    defer bufs.deinit();
    const kind = prog.word_kind;
    const strat = prog.hash_layout.strategy;
    // Distinct keys that stay below the exact_u32 empty sentinel (0xFFFFFFFF).
    const mul: u64 = if (kind == .w32) 7919 else 1_000_003;
    var grows: u32 = 0;
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        const cap: u64 = @as(u64, 1) << bufs.table_pow2;
        if ((@as(u64, i) + 1) * 2 > cap) {
            const step: u6 = if (grows % 2 == 0) 1 else 3;
            try bufs.grow_table(ctx, prog, bufs.table_pow2 + step, i);
            grows += 1;
        }
        var st = gpu_ir.word_zero;
        st[0] = @as(u64, i) * mul + 17;
        const p_ptr = buf_as([*]u8, bufs.vis_primary);
        const s_ptr = buf_as([*]u8, bufs.vis_slots);
        const mask: usize = (@as(usize, 1) << bufs.table_pow2) - 1;
        try testing.expectEqual(
            @as(?bool, true),
            insert_visited_slot(kind, strat, p_ptr, s_ptr, mask, st),
        );
    }
    try testing.expect(grows >= 4);
    const mask: usize = (@as(usize, 1) << bufs.table_pow2) - 1;
    const p_ptr = buf_as([*]u8, bufs.vis_primary);
    const s_ptr = buf_as([*]u8, bufs.vis_slots);
    for (0..n) |k| {
        var st = gpu_ir.word_zero;
        st[0] = @as(u64, k) * mul + 17;
        try testing.expectEqual(
            @as(?bool, false),
            insert_visited_slot(kind, strat, p_ptr, s_ptr, mask, st),
        );
    }
    const empty: u32 = if (strat == .exact_u32) std.math.maxInt(u32) else 0;
    var occupied: u32 = 0;
    for (buf_as([*]const u32, bufs.vis_primary)[0 .. mask + 1]) |v| {
        occupied += @intFromBool(v != empty);
    }
    try testing.expectEqual(n, occupied);
}

test "gpu_metal: parallel GPU rehash_table preserves every exact_u32 and wide key" {
    if (comptime !is_supported_platform) return error.SkipZigTest;
    if (!is_available()) return error.SkipZigTest;
    const testing = std.testing;
    const gpa = testing.allocator;
    const specs = [_][2][]const u8{
        .{ test_grid3_tla, test_grid3_cfg },
        .{ test_wide50_tla, test_wide50_cfg },
    };
    for (specs) |spec| {
        var loaded: gpu_ir.LoadedEnv = undefined;
        try loaded.load_buffers(gpa, testing.io, spec[0], spec[1]);
        defer loaded.deinit(gpa);
        var diag: gpu_ir.LowerDiag = .{};
        var prog = try gpu_ir.lower_env(gpa, &loaded.env, .{}, &diag);
        defer prog.deinit(gpa);
        const msl = try gpu_msl.emit_kernel_mode(gpa, &prog, .msl, .hash);
        defer gpa.free(msl);
        try testing.expect(std.mem.indexOf(u8, msl, "kernel void rehash_table(") != null);
        const ctx = try create_metal_ctx(gpa, msl, .none, null);
        defer MetalBridge.ttla_metal_destroy(ctx);
        try expect_gpu_rehash_preserves(ctx, &prog, 70_000);
    }
}

fn expect_metal_matches_sim(
    tla: []const u8,
    cfg_text: []const u8,
    pref: gpu_sim.VisitedPref,
) !void {
    const testing = std.testing;
    const gpa = testing.allocator;
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, testing.io, tla, cfg_text);
    defer loaded.deinit(gpa);
    var diag: gpu_ir.LowerDiag = .{};
    var prog = try gpu_ir.lower_env(gpa, &loaded.env, .{}, &diag);
    defer prog.deinit(gpa);
    const sim = try gpu_sim.run_sim(gpa, &prog, .{ .visited_mode = pref });
    const gpu = try run_metal_archive(gpa, &prog, .{
        .initial_table_pow2 = 8,
        .max_table_pow2 = max_metal_table_pow2,
        .visited_mode = pref,
    }, .none, null);
    try testing.expectEqual(sim.status, gpu.status);
    try testing.expectEqual(sim.violation, gpu.violation);
    try testing.expectEqual(sim.depth, gpu.depth);
    try testing.expectEqual(sim.init_distinct, gpu.init_distinct);
    const mode = gpu_ir.select_visited_mode(&prog, pref == .hash);
    if (sim.status == .ok) {
        try testing.expectEqual(sim.distinct, gpu.distinct);
        try testing.expectEqual(sim.generated, gpu.generated);
        if (mode == .dense_bitmap) try testing.expectEqual(@as(u32, 0), gpu.table_resizes);
        if (mode == .hash and gpu.distinct > 1024) try testing.expect(gpu.table_resizes > 0);
        return;
    }
    try testing.expect(gpu.violation_state != null);
    if (sim.violated_name) |name| try testing.expectEqualStrings(name, gpu.violated_name.?);
    if (sim.status == .deadlock) try testing.expectEqual(sim.distinct, gpu.distinct);
}

test "gpu_metal: dense bitmap and hash table Metal runs match gpu_sim (pass, invariant, deadlock)" {
    if (comptime !is_supported_platform) return error.SkipZigTest;
    if (!is_available()) return error.SkipZigTest;
    const specs = [_][2][]const u8{
        .{ test_grid3_tla, test_grid3_cfg },
        .{ test_wide50_tla, test_wide50_cfg },
        .{ test_diehard_tla, test_diehard_cfg },
        .{ test_deadlock_tla, test_deadlock_cfg },
    };
    for (specs) |spec| {
        try expect_metal_matches_sim(spec[0], spec[1], .auto);
        try expect_metal_matches_sim(spec[0], spec[1], .hash);
    }
}

test "gpu_metal: MTLBinaryArchive cache writes on miss, hits on reuse, rebuilds when corrupt" {
    if (comptime !is_supported_platform) return error.SkipZigTest;
    if (!is_available()) return error.SkipZigTest;
    const testing = std.testing;
    const gpa = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrintSentinel(
        &path_buf,
        ".zig-cache/tmp/{s}/m/k.metalarchive",
        .{&tmp.sub_path},
        0,
    );
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, testing.io, test_wide50_tla, test_wide50_cfg);
    defer loaded.deinit(gpa);
    var diag: gpu_ir.LowerDiag = .{};
    var prog = try gpu_ir.lower_env(gpa, &loaded.env, .{}, &diag);
    defer prog.deinit(gpa);
    const msl = try gpu_msl.emit_kernel(gpa, &prog, .msl);
    defer gpa.free(msl);
    const expect = [_]CacheStatus{ .written, .hit };
    for (expect) |want| {
        const ctx = try create_metal_ctx(gpa, msl, .{ .path = path }, null);
        defer MetalBridge.ttla_metal_destroy(ctx);
        try testing.expectEqual(want, cache_status_of(ctx));
    }
    const garbage: std.Io.Dir.WriteFileOptions = .{
        .sub_path = "m/k.metalarchive",
        .data = "not an archive",
    };
    try tmp.dir.writeFile(testing.io, garbage);
    const ctx_bad = try create_metal_ctx(gpa, msl, .{ .path = path }, null);
    const bad = cache_status_of(ctx_bad);
    MetalBridge.ttla_metal_destroy(ctx_bad);
    try testing.expect(bad == .rebuilt or bad == .written);
    const ctx_again = try create_metal_ctx(gpa, msl, .{ .path = path }, null);
    defer MetalBridge.ttla_metal_destroy(ctx_again);
    try testing.expectEqual(CacheStatus.hit, cache_status_of(ctx_again));
    const off = try create_metal_ctx(gpa, msl, .none, null);
    defer MetalBridge.ttla_metal_destroy(off);
    try testing.expectEqual(CacheStatus.disabled, cache_status_of(off));
}

test "gpu_metal: initial-state invariant violation is caught on both dense and hash paths" {
    if (comptime !is_supported_platform) return error.SkipZigTest;
    if (!is_available()) return error.SkipZigTest;
    const init_viol_tla =
        \\---- MODULE InitViol ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\TypeOK == x \in 0..2
        \\Init == x = 0
        \\Next == x' = 1
        \\Inv == x > 0
        \\====
    ;
    const init_viol_cfg = "INIT Init\nNEXT Next\nINVARIANTS TypeOK Inv\nCHECK_DEADLOCK FALSE\n";
    try expect_metal_matches_sim(init_viol_tla, init_viol_cfg, .auto);
    try expect_metal_matches_sim(init_viol_tla, init_viol_cfg, .hash);
}

test "gpu_metal: initial staging caps start at 64k and CommitIndirectStateC ABI is 32 bytes" {
    const testing = std.testing;
    try testing.expectEqual(@as(u32, 1 << 16), initial_metal_frontier_cap);
    try testing.expectEqual(@as(u32, 1 << 16), initial_metal_commit_cap);
    try testing.expectEqual(@as(usize, 32), @sizeOf(CommitIndirectStateC));
    try testing.expectEqual(@as(usize, 0), @offsetOf(CommitIndirectStateC, "tg_x"));
    try testing.expectEqual(@as(usize, 12), @offsetOf(CommitIndirectStateC, "active_len"));
    try testing.expectEqual(@as(usize, 20), @offsetOf(CommitIndirectStateC, "rounds_done"));
    try testing.expectEqual(@as(usize, 48), @sizeOf(BfsIndirectStateC));
    try testing.expectEqual(@as(usize, 0), @offsetOf(BfsIndirectStateC, "tg_x"));
    try testing.expectEqual(@as(usize, 12), @offsetOf(BfsIndirectStateC, "frontier_in_len"));
    try testing.expectEqual(@as(usize, 16), @offsetOf(BfsIndirectStateC, "waves_done"));
    try testing.expectEqual(@as(usize, 40), @offsetOf(BfsIndirectStateC, "distinct_lo"));
    try testing.expectEqual(@as(usize, 44), @offsetOf(BfsIndirectStateC, "distinct_hi"));
}

test "gpu_metal: div-by-zero in invariant reports runtime_bail (not invariant) matching gpu_sim" {
    if (comptime !is_supported_platform) return error.SkipZigTest;
    if (!is_available()) return error.SkipZigTest;
    const div0_tla =
        \\---- MODULE DivZeroMetal ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\TypeOK == x \in 0..2
        \\Init == x = 1
        \\Next == x' = (x + 1) % 3
        \\Inv == (1 \div x) >= 0
        \\====
    ;
    const div0_cfg = "INIT Init\nNEXT Next\nINVARIANTS TypeOK Inv\nCHECK_DEADLOCK FALSE\n";
    try expect_metal_matches_sim(div0_tla, div0_cfg, .auto);
    try expect_metal_matches_sim(div0_tla, div0_cfg, .hash);
}

test "gpu_metal: OP_SEQ_* bounded queue with Len, Head, index, Tail, Append, Copy matches gpu_sim" {
    if (comptime !is_supported_platform) return error.SkipZigTest;
    if (!is_available()) return error.SkipZigTest;
    const seq_tla =
        \\---- MODULE SeqOpsParity ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLES q, q2, last
        \\TypeOK == /\ q \in Seq(1..3) /\ Len(q) <= 4
        \\          /\ q2 \in Seq(1..3) /\ Len(q2) <= 4
        \\          /\ last \in 0..3
        \\Init == q = <<>> /\ q2 = <<>> /\ last = 0
        \\Enq == \E v \in 1..3 : /\ Len(q) < 4
        \\                       /\ ~(\E i \in 1..Len(q) : q[i] = v)
        \\                       /\ q' = Append(q, v)
        \\                       /\ q2' = q2
        \\                       /\ last' = last
        \\Deq == /\ Len(q) > 0
        \\       /\ last' = Head(q)
        \\       /\ q' = Tail(q)
        \\       /\ q2' = q2
        \\Snap == q' = q /\ q2' = q /\ last' = last
        \\Next == Enq \/ Deq \/ Snap
        \\Inv == Len(q) <= 4 /\ Len(q2) <= 4
        \\====
    ;
    const seq_cfg = "INIT Init\nNEXT Next\nINVARIANTS TypeOK Inv\nCHECK_DEADLOCK FALSE\n";
    try expect_metal_matches_sim(seq_tla, seq_cfg, .auto);
    try expect_metal_matches_sim(seq_tla, seq_cfg, .hash);
}

test "gpu_metal: OP_SEQ_* capacity overflow, empty Head/Tail, and OOB index bail matching gpu_sim" {
    if (comptime !is_supported_platform) return error.SkipZigTest;
    if (!is_available()) return error.SkipZigTest;
    const cap_ovf_tla =
        \\---- MODULE SeqCapOvf ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLE q
        \\TypeOK == q \in Seq(1..2) /\ Len(q) <= 2
        \\Init == q = <<1, 2>>
        \\Next == q' = Append(q, 1)
        \\====
    ;
    const empty_head_tla =
        \\---- MODULE SeqEmptyHead ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLES q, x
        \\TypeOK == q \in Seq(1..2) /\ Len(q) <= 2 /\ x \in 0..2
        \\Init == q = <<>> /\ x = 0
        \\Next == x' = Head(q) /\ q' = q
        \\====
    ;
    const empty_tail_tla =
        \\---- MODULE SeqEmptyTail ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLE q
        \\TypeOK == q \in Seq(1..2) /\ Len(q) <= 2
        \\Init == q = <<>>
        \\Next == q' = Tail(q)
        \\====
    ;
    const oob_idx_tla =
        \\---- MODULE SeqOobIdx ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLES q, x
        \\TypeOK == q \in Seq(1..2) /\ Len(q) <= 2 /\ x \in 0..2
        \\Init == q = <<1>> /\ x = 0
        \\Next == x' = q[Len(q) + 1] /\ q' = q
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nCHECK_DEADLOCK FALSE\n";
    for ([_][]const u8{ cap_ovf_tla, empty_head_tla, empty_tail_tla, oob_idx_tla }) |spec| {
        try expect_metal_matches_sim(spec, cfg, .auto);
        try expect_metal_matches_sim(spec, cfg, .hash);
    }
}

test "gpu_metal: OP_SEQ_* multi-word boundary crossing (w128) matches gpu_sim" {
    if (comptime !is_supported_platform) return error.SkipZigTest;
    if (!is_available()) return error.SkipZigTest;
    const wide_seq_tla =
        \\---- MODULE SeqWideWord ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLES p1, p2, p3, p4, p5, p6, q, out
        \\TypeOK == /\ p1 \in 0..1023 /\ p2 \in 0..1023 /\ p3 \in 0..1023
        \\          /\ p4 \in 0..1023 /\ p5 \in 0..1023 /\ p6 \in 0..1023
        \\          /\ q \in Seq(1..7) /\ Len(q) <= 4 /\ out \in 0..7
        \\Init == p1 = 0 /\ p2 = 0 /\ p3 = 0 /\ p4 = 0 /\ p5 = 0 /\ p6 = 0
        \\        /\ q = <<>> /\ out = 0
        \\Enq == \E v \in 1..3 : /\ Len(q) < 4
        \\                       /\ ~(\E i \in 1..Len(q) : q[i] = v)
        \\                       /\ q' = Append(q, v)
        \\                       /\ p1' = (p1 + 1) % 3
        \\                       /\ UNCHANGED <<p2, p3, p4, p5, p6, out>>
        \\Deq == /\ Len(q) > 0
        \\       /\ out' = Head(q)
        \\       /\ q' = Tail(q)
        \\       /\ UNCHANGED <<p1, p2, p3, p4, p5, p6>>
        \\Next == Enq \/ Deq
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nCHECK_DEADLOCK FALSE\n";
    try expect_metal_matches_sim(wide_seq_tla, cfg, .hash);
}

test "gpu_metal: bipartite SWAR invariant catches real violations matching gpu_sim" {
    if (comptime !is_supported_platform) return error.SkipZigTest;
    if (!is_available()) return error.SkipZigTest;
    const buggy_tc_tla =
        \\---- MODULE BuggyTCommit ----
        \\EXTENDS Naturals
        \\VARIABLES r1, r2, r3, r4
        \\S == {"working", "prepared", "committed", "aborted"}
        \\TypeOK == r1 \in S /\ r2 \in S /\ r3 \in S /\ r4 \in S
        \\Init == r1 = "working" /\ r2 = "working" /\ r3 = "working" /\ r4 = "working"
        \\Consistent == /\ ~(r1 = "aborted" /\ r2 = "committed")
        \\              /\ ~(r1 = "aborted" /\ r3 = "committed")
        \\              /\ ~(r1 = "aborted" /\ r4 = "committed")
        \\              /\ ~(r2 = "aborted" /\ r1 = "committed")
        \\              /\ ~(r2 = "aborted" /\ r3 = "committed")
        \\              /\ ~(r2 = "aborted" /\ r4 = "committed")
        \\              /\ ~(r3 = "aborted" /\ r1 = "committed")
        \\              /\ ~(r3 = "aborted" /\ r2 = "committed")
        \\              /\ ~(r3 = "aborted" /\ r4 = "committed")
        \\              /\ ~(r4 = "aborted" /\ r1 = "committed")
        \\              /\ ~(r4 = "aborted" /\ r2 = "committed")
        \\              /\ ~(r4 = "aborted" /\ r3 = "committed")
        \\Next ==
        \\  \/ (r1 = "working" /\ r1' = "prepared" /\ UNCHANGED <<r2, r3, r4>>)
        \\  \/ (r2 = "working" /\ r2' = "prepared" /\ UNCHANGED <<r1, r3, r4>>)
        \\  \/ (r1 = "prepared" /\ r1' = "committed" /\ UNCHANGED <<r2, r3, r4>>)
        \\  \/ (r2 = "working" /\ r2' = "aborted" /\ UNCHANGED <<r1, r3, r4>>)
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANTS TypeOK Consistent\nCHECK_DEADLOCK FALSE\n";
    try expect_metal_matches_sim(buggy_tc_tla, cfg, .auto);
    try expect_metal_matches_sim(buggy_tc_tla, cfg, .hash);
}

test "gpu_metal: Critical #2 conflicting writes and unassigned next-reads bail matching gpu_sim" {
    if (comptime !is_supported_platform) return error.SkipZigTest;
    if (!is_available()) return error.SkipZigTest;
    const testing = std.testing;
    const gpa = testing.allocator;

    const repro1_tla =
        \\---- MODULE Crit2Repro1 ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\TypeOK == x \in 0..2 /\ y \in 0..2
        \\Init == x = 0 /\ y = 0
        \\Next == (x' = 1 /\ UNCHANGED x /\ y' = 1) \/ (x' = 0 /\ y' = 0)
        \\NoY1 == y /= 1
        \\====
    ;
    const repro1_cfg = "INIT Init\nNEXT Next\nINVARIANTS TypeOK NoY1\nCHECK_DEADLOCK FALSE\n";

    const repro2_tla =
        \\---- MODULE Crit2Repro2 ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\TypeOK == x \in 0..2 /\ y \in 0..2
        \\Init == x = 0 /\ y = 0
        \\Next == (x' = 1 /\ x' = 2 /\ y' = y)
        \\     \/ (x' = 1 /\ UNCHANGED x /\ y' = y)
        \\     \/ (x < 2 /\ x' = x + 1 /\ y' = y)
        \\====
    ;
    const repro2_cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nCHECK_DEADLOCK FALSE\n";

    const repro3_tla =
        \\---- MODULE Crit2Repro3 ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\TypeOK == x \in 0..2 /\ y \in 0..2
        \\Init == x = 0 /\ y = 0
        \\Next == (y' = x' /\ x' = 1) \/ (x' = 0 /\ y' = 0)
        \\Inv == (x = 1 => y = 1)
        \\====
    ;
    const repro3_cfg = "INIT Init\nNEXT Next\nINVARIANTS TypeOK Inv\nCHECK_DEADLOCK FALSE\n";

    // VM interpreter (`vm_exec_action`) versions: dynamic loop + jump forces VM path.
    const vm_repro1_tla =
        \\---- MODULE Crit2VmRepro1 ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\TypeOK == x \in 0..2 /\ y \in 0..2
        \\Init == x = 0 /\ y = 1
        \\Next == ((\A i \in 0..y : i >= 0) /\ x' = (IF y = 1 THEN 1 ELSE 0)
        \\          /\ UNCHANGED x /\ y' = 2)
        \\     \/ (x' = 0 /\ y' = 1)
        \\NoY2 == y /= 2
        \\====
    ;
    const vm_repro1_cfg = "INIT Init\nNEXT Next\nINVARIANTS TypeOK NoY2\nCHECK_DEADLOCK FALSE\n";
    const vm_repro3_tla =
        \\---- MODULE Crit2VmRepro3 ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\TypeOK == x \in 0..2 /\ y \in 0..2
        \\Init == x = 0 /\ y = 1
        \\Next == ((\A i \in 0..y : i >= 0) /\ y' = (IF y = 1 THEN x' ELSE 1) /\ x' = 1)
        \\     \/ (x' = 0 /\ y' = 1)
        \\Inv == (x = 1 => y = 1)
        \\====
    ;

    // Function `.next` read before assignment must bail (both direct and VM).
    const fcn_next_tla =
        \\---- MODULE Crit2FcnNext ----
        \\EXTENDS Naturals
        \\VARIABLES f, y
        \\TypeOK == f \in [1..2 -> 0..2] /\ y \in 0..2
        \\Init == f = [i \in 1..2 |-> 0] /\ y = 0
        \\Next == (y' = f'[1] /\ f' = [i \in 1..2 |-> 1]) \/ (f' = f /\ y' = y)
        \\Inv == (f[1] = 1 => y = 1)
        \\====
    ;

    // Wide-word (`w128`) conflicting write must also bail cleanly.
    const wide_conflict_tla =
        \\---- MODULE Crit2Wide ----
        \\EXTENDS Naturals
        \\VARIABLES a, b, c, d, e, f, g
        \\TypeOK == /\ a \in 0..1023 /\ b \in 0..1023 /\ c \in 0..1023
        \\          /\ d \in 0..1023 /\ e \in 0..1023 /\ f \in 0..1023 /\ g \in 0..1023
        \\Init == a = 0 /\ b = 0 /\ c = 0 /\ d = 0 /\ e = 0 /\ f = 0 /\ g = 0
        \\Next == (a' = 1 /\ UNCHANGED a /\ UNCHANGED <<b, c, d, e, f, g>>)
        \\     \/ UNCHANGED <<a, b, c, d, e, f, g>>
        \\====
    ;
    const wide_cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nCHECK_DEADLOCK FALSE\n";

    const bail_specs = [_][2][]const u8{
        .{ repro1_tla, repro1_cfg },
        .{ repro2_tla, repro2_cfg },
        .{ repro3_tla, repro3_cfg },
        .{ vm_repro1_tla, vm_repro1_cfg },
        .{ vm_repro3_tla, repro3_cfg },
        .{ fcn_next_tla, repro3_cfg },
    };
    for (bail_specs, 0..) |spec, si| {
        for ([_]gpu_sim.VisitedPref{ .auto, .hash }) |pref| {
            var loaded: gpu_ir.LoadedEnv = undefined;
            try loaded.load_buffers(gpa, testing.io, spec[0], spec[1]);
            defer loaded.deinit(gpa);
            var diag: gpu_ir.LowerDiag = .{};
            var prog = try gpu_ir.lower_env(gpa, &loaded.env, .{}, &diag);
            defer prog.deinit(gpa);
            if (si == 3 or si == 4) {
                const src = try gpu_msl.emit_kernel_mode(gpa, &prog, .msl, .hash);
                defer gpa.free(src);
                try testing.expect(std.mem.indexOf(u8, src, "void vm_exec_action(") != null);
            }
            const sim = try gpu_sim.run_sim(gpa, &prog, .{ .visited_mode = pref });
            const gpu = try run_metal_archive(gpa, &prog, .{
                .initial_table_pow2 = 8,
                .max_table_pow2 = max_metal_table_pow2,
                .visited_mode = pref,
            }, .none, null);
            try testing.expectEqual(types.CheckStatus.runtime_error, sim.status);
            try testing.expectEqual(gpu_sim.GpuViolationKind.runtime_bail, sim.violation);
            try testing.expectEqual(sim.status, gpu.status);
            try testing.expectEqual(sim.violation, gpu.violation);
        }
    }
    try expect_metal_matches_sim(wide_conflict_tla, wide_cfg, .hash);

    // Consistent re-assignment (`x' = 1 /\ x' = 1` and `x = 1 /\ x' = 1 /\ UNCHANGED x`) must
    // still succeed cleanly on Metal without false bails.
    const consistent_tla =
        \\---- MODULE Crit2Consistent ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\TypeOK == x \in 0..2 /\ y \in 0..2
        \\Init == x = 0 /\ y = 0
        \\Next == (x = 0 /\ x' = 1 /\ x' = 1 /\ y' = 1)
        \\     \/ (x = 1 /\ x' = 1 /\ UNCHANGED x /\ y' = 2)
        \\     \/ (x = 1 /\ y = 2 /\ UNCHANGED <<x, y>>)
        \\====
    ;
    try expect_metal_matches_sim(consistent_tla, repro2_cfg, .auto);
    try expect_metal_matches_sim(consistent_tla, repro2_cfg, .hash);
}

test "gpu_metal: Moderate #2 indirect BFS counts final-wave distinct states on violation exit" {
    if (comptime !is_supported_platform) return error.SkipZigTest;
    if (!is_available()) return error.SkipZigTest;
    const testing = std.testing;
    const gpa = testing.allocator;
    const mod2_tla =
        \\---- MODULE Mod2ViolTest ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\TypeOK == x \in 0..2 /\ y \in 0..10
        \\Init == x = 0 /\ y = 0
        \\Next ==
        \\  \/ (x = 0 /\ x' = 1 /\ y' = 0)
        \\  \/ (x = 0 /\ x' = 2 /\ y' = 0)
        \\  \/ (x = 1 /\ y < 5 /\ x' = 1 /\ y' = y + 1)
        \\====
    ;
    const mod2_cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    for ([_]gpu_sim.VisitedPref{ .auto, .hash }) |pref| {
        var loaded: gpu_ir.LoadedEnv = undefined;
        try loaded.load_buffers(gpa, testing.io, mod2_tla, mod2_cfg);
        defer loaded.deinit(gpa);
        var diag: gpu_ir.LowerDiag = .{};
        var prog = try gpu_ir.lower_env(gpa, &loaded.env, .{}, &diag);
        defer prog.deinit(gpa);
        const sim = try gpu_sim.run_sim(gpa, &prog, .{ .visited_mode = pref });
        const gpu = try run_metal_archive(gpa, &prog, .{
            .initial_table_pow2 = 8,
            .max_table_pow2 = max_metal_table_pow2,
            .visited_mode = pref,
        }, .none, null);
        try testing.expectEqual(types.CheckStatus.deadlock, sim.status);
        try testing.expectEqual(@as(u64, 4), sim.distinct);
        try testing.expectEqual(sim.status, gpu.status);
        try testing.expectEqual(sim.distinct, gpu.distinct);
        try testing.expectEqual(sim.depth, gpu.depth);
    }
}
