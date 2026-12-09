//! macOS Apple Silicon Metal Runtime Host Driver (`gpu_metal.zig`).
//!
//! Comptime-gated on `builtin.os.tag == .macos and builtin.cpu.arch != .wasm32`, so Linux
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
const GpuRunConfig = gpu_sim.GpuRunConfig;
const GpuRunResult = gpu_sim.GpuRunResult;

pub const is_supported_platform: bool =
    build_options.enable_metal and builtin.os.tag == .macos and builtin.cpu.arch != .wasm32;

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

const MetalBridge = if (is_supported_platform) struct {
    extern fn ttla_metal_is_available() c_int;
    extern fn ttla_metal_device_name(buf: [*]u8, cap: usize) c_int;
    extern fn ttla_metal_create(
        msl_source: [*]const u8,
        msl_len: usize,
        kernel_name: [*:0]const u8,
        err_buf: [*]u8,
        err_cap: usize,
        out_ctx: *?*MetalCtx,
    ) c_int;
    extern fn ttla_metal_destroy(ctx: *MetalCtx) void;
    extern fn ttla_metal_alloc_shared(
        ctx: *MetalCtx,
        byte_len: usize,
        out_buf: *?*MetalBuf,
    ) c_int;
    extern fn ttla_metal_buf_contents(buf: *MetalBuf) ?*anyopaque;
    extern fn ttla_metal_buf_free(buf: *MetalBuf) void;
    extern fn ttla_metal_dispatch_wave(ctx: *MetalCtx, args: *const WaveArgsC) c_int;
    extern fn ttla_metal_commit_round(ctx: *MetalCtx, args: *const CommitArgsC) c_int;
} else struct {
    fn ttla_metal_is_available() c_int {
        assert(!is_supported_platform);
        assert(!build_options.enable_metal or builtin.os.tag != .macos);
        return 0;
    }
    fn ttla_metal_device_name(_: [*]u8, _: usize) c_int {
        assert(!is_supported_platform);
        assert(!build_options.enable_metal or builtin.os.tag != .macos);
        return 1;
    }
    fn ttla_metal_create(
        _: [*]const u8,
        _: usize,
        _: [*:0]const u8,
        _: [*]u8,
        _: usize,
        _: *?*MetalCtx,
    ) c_int {
        assert(!is_supported_platform);
        assert(!build_options.enable_metal or builtin.os.tag != .macos);
        return 1;
    }
    fn ttla_metal_destroy(_: *MetalCtx) void {
        assert(!is_supported_platform);
        assert(!build_options.enable_metal or builtin.os.tag != .macos);
    }
    fn ttla_metal_alloc_shared(_: *MetalCtx, _: usize, _: *?*MetalBuf) c_int {
        assert(!is_supported_platform);
        assert(!build_options.enable_metal or builtin.os.tag != .macos);
        return 1;
    }
    fn ttla_metal_buf_contents(_: *MetalBuf) ?*anyopaque {
        assert(!is_supported_platform);
        assert(!build_options.enable_metal or builtin.os.tag != .macos);
        return null;
    }
    fn ttla_metal_buf_free(_: *MetalBuf) void {
        assert(!is_supported_platform);
        assert(!build_options.enable_metal or builtin.os.tag != .macos);
    }
    fn ttla_metal_dispatch_wave(_: *MetalCtx, _: *const WaveArgsC) c_int {
        assert(!is_supported_platform);
        assert(!build_options.enable_metal or builtin.os.tag != .macos);
        return 1;
    }
    fn ttla_metal_commit_round(_: *MetalCtx, _: *const CommitArgsC) c_int {
        assert(!is_supported_platform);
        assert(!build_options.enable_metal or builtin.os.tag != .macos);
        return 1;
    }
};

pub fn is_available() bool {
    assert(is_supported_platform ==
        (build_options.enable_metal and builtin.os.tag == .macos and builtin.cpu.arch != .wasm32));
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
    assert(@intFromEnum(kind) <= @intFromEnum(WordKind.w512));
    const b: usize = gpu_ir.kind_bits(kind) / 8;
    assert(b == 4 or b == 8 or b == 16 or b == 32 or b == 64);
    return b;
}

fn store_word_at(kind: WordKind, dst: [*]u8, index: usize, w: WordVal) void {
    const stride = word_bytes(kind);
    assert(stride >= 4 and stride <= 64);
    assert(@intFromEnum(kind) <= @intFromEnum(WordKind.w512));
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
    assert(@intFromEnum(kind) <= @intFromEnum(WordKind.w512));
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

const MetalBuffers = struct {
    frontier_a: *MetalBuf,
    frontier_b: *MetalBuf,
    out_count: *MetalBuf,
    gen_count: *MetalBuf,
    viol_flag: *MetalBuf,
    viol_out: *MetalBuf,
    vis_primary: *MetalBuf,
    vis_slots: *MetalBuf,
    frontier_cap: u32,
    table_pow2: u6,

    fn alloc_one(ctx: *MetalCtx, bytes: usize) MetalError!*MetalBuf {
        assert(bytes > 0);
        var buf: ?*MetalBuf = null;
        if (MetalBridge.ttla_metal_alloc_shared(ctx, bytes, &buf) != 0 or buf == null) {
            return error.OutOfMemory;
        }
        assert(MetalBridge.ttla_metal_buf_contents(buf.?) != null);
        return buf.?;
    }

    fn init(
        ctx: *MetalCtx,
        prog: *const GpuProgram,
        table_pow2: u6,
        frontier_cap: u32,
    ) MetalError!MetalBuffers {
        assert(table_pow2 >= 8 and table_pow2 <= max_metal_table_pow2);
        assert(frontier_cap >= 1024 and frontier_cap <= max_metal_frontier_cap);
        const wb = word_bytes(prog.word_kind);
        const tcap: usize = @as(usize, 1) << table_pow2;
        const primary_elem: usize = 4;
        const is_exact_u32 = prog.hash_layout.strategy == .exact_u32;
        const slots_bytes: usize = if (is_exact_u32) wb else tcap * wb;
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
        const vp = try alloc_one(ctx, tcap * primary_elem);
        errdefer MetalBridge.ttla_metal_buf_free(vp);
        const vs = try alloc_one(ctx, slots_bytes);
        errdefer MetalBridge.ttla_metal_buf_free(vs);

        const p_ptr: [*]u8 = @ptrCast(MetalBridge.ttla_metal_buf_contents(vp).?);
        const fill: u8 = if (is_exact_u32) 0xFF else 0x00;
        @memset(p_ptr[0 .. tcap * primary_elem], fill);
        return .{
            .frontier_a = fa,
            .frontier_b = fb,
            .out_count = oc,
            .gen_count = gc,
            .viol_flag = vf,
            .viol_out = vo,
            .vis_primary = vp,
            .vis_slots = vs,
            .frontier_cap = frontier_cap,
            .table_pow2 = table_pow2,
        };
    }

    fn deinit(self: *MetalBuffers) void {
        assert(self.frontier_cap >= 1024);
        assert(self.table_pow2 >= 8);
        MetalBridge.ttla_metal_buf_free(self.vis_slots);
        MetalBridge.ttla_metal_buf_free(self.vis_primary);
        MetalBridge.ttla_metal_buf_free(self.viol_out);
        MetalBridge.ttla_metal_buf_free(self.viol_flag);
        MetalBridge.ttla_metal_buf_free(self.gen_count);
        MetalBridge.ttla_metal_buf_free(self.out_count);
        MetalBridge.ttla_metal_buf_free(self.frontier_b);
        MetalBridge.ttla_metal_buf_free(self.frontier_a);
    }

    fn grow_table(
        self: *MetalBuffers,
        ctx: *MetalCtx,
        prog: *const GpuProgram,
        new_pow2: u6,
    ) MetalError!void {
        assert(new_pow2 > self.table_pow2 and new_pow2 <= max_metal_table_pow2);
        assert(self.table_pow2 >= 8);
        const kind = prog.word_kind;
        const wb = word_bytes(kind);
        const is_exact_u32 = prog.hash_layout.strategy == .exact_u32;
        const old_cap: usize = @as(usize, 1) << self.table_pow2;
        const new_cap: usize = @as(usize, 1) << new_pow2;
        const new_vp = try alloc_one(ctx, new_cap * 4);
        errdefer MetalBridge.ttla_metal_buf_free(new_vp);
        const new_vs = if (is_exact_u32) self.vis_slots else try alloc_one(ctx, new_cap * wb);
        errdefer if (!is_exact_u32) MetalBridge.ttla_metal_buf_free(new_vs);

        const new_p: [*]u8 = @ptrCast(MetalBridge.ttla_metal_buf_contents(new_vp).?);
        const new_s: [*]u8 = @ptrCast(MetalBridge.ttla_metal_buf_contents(new_vs).?);
        @memset(new_p[0 .. new_cap * 4], if (is_exact_u32) @as(u8, 0xFF) else @as(u8, 0x00));

        const old_p_raw = MetalBridge.ttla_metal_buf_contents(self.vis_primary).?;
        const old_p: [*]const u8 = @ptrCast(old_p_raw);
        const old_s: [*]const u8 = @ptrCast(MetalBridge.ttla_metal_buf_contents(self.vis_slots).?);
        rehash_visited_entries(
            kind,
            prog.hash_layout.strategy,
            old_p,
            old_s,
            old_cap,
            new_p,
            new_s,
            new_cap,
        );

        MetalBridge.ttla_metal_buf_free(self.vis_primary);
        self.vis_primary = new_vp;
        if (!is_exact_u32) {
            MetalBridge.ttla_metal_buf_free(self.vis_slots);
            self.vis_slots = new_vs;
        }
        self.table_pow2 = new_pow2;
    }

    fn grow_frontiers(
        self: *MetalBuffers,
        ctx: *MetalCtx,
        prog: *const GpuProgram,
        cur_in: **MetalBuf,
        cur_out: **MetalBuf,
        flen: u32,
        new_cap: u32,
    ) MetalError!void {
        assert(new_cap > self.frontier_cap and new_cap <= max_metal_frontier_cap);
        assert(flen <= self.frontier_cap);
        const wb = word_bytes(prog.word_kind);
        const new_fa = try alloc_one(ctx, @as(usize, new_cap) * wb);
        errdefer MetalBridge.ttla_metal_buf_free(new_fa);
        const new_fb = try alloc_one(ctx, @as(usize, new_cap) * wb);
        errdefer MetalBridge.ttla_metal_buf_free(new_fb);

        if (flen > 0) {
            const src: [*]const u8 = @ptrCast(MetalBridge.ttla_metal_buf_contents(cur_in.*).?);
            const dst: [*]u8 = @ptrCast(MetalBridge.ttla_metal_buf_contents(new_fa).?);
            @memcpy(dst[0 .. @as(usize, flen) * wb], src[0 .. @as(usize, flen) * wb]);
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
    cap: u32,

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
        return .{
            .cand = cand,
            .cand_slot = cslot,
            .active_a = act_a,
            .active_b = act_b,
            .cand_count = ccnt,
            .residual_count = rcnt,
            .cap = cap,
        };
    }

    fn deinit(self: *WideCommitBufs) void {
        assert(self.cap >= 1024 and self.cap <= max_metal_frontier_cap);
        assert(MetalBridge.ttla_metal_buf_contents(self.cand) != null);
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

fn insert_visited_slot(
    kind: WordKind,
    strategy: gpu_ir.HashStrategy,
    p_ptr: [*]u8,
    s_ptr: [*]u8,
    mask: usize,
    st: WordVal,
) bool {
    assert(mask > 0 and (mask & (mask + 1)) == 0);
    assert(@intFromEnum(kind) <= @intFromEnum(WordKind.w512));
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
    return false;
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
            assert(placed);
        }
    } else {
        const old_tags: [*]const u32 = @ptrCast(@alignCast(old_p));
        for (0..old_cap) |i| {
            const tag = old_tags[i];
            if (tag == 0) continue;
            assert((tag & 3) == 2);
            const st = load_word_at(kind, old_s, i);
            const placed = insert_visited_slot(kind, strategy, new_p, new_s, mask, st);
            assert(placed);
        }
    }
}

fn seed_init_into_metal(
    prog: *const GpuProgram,
    bufs: *MetalBuffers,
    out_init_distinct: *u64,
) void {
    assert(prog.init_states.len <= bufs.frontier_cap);
    assert(bufs.table_pow2 >= 8);
    const kind = prog.word_kind;
    const f_ptr: [*]u8 = @ptrCast(MetalBridge.ttla_metal_buf_contents(bufs.frontier_a).?);
    const p_ptr: [*]u8 = @ptrCast(MetalBridge.ttla_metal_buf_contents(bufs.vis_primary).?);
    const s_ptr: [*]u8 = @ptrCast(MetalBridge.ttla_metal_buf_contents(bufs.vis_slots).?);
    const mask: usize = (@as(usize, 1) << bufs.table_pow2) - 1;
    var count: u64 = 0;
    for (prog.init_states) |st| {
        if (insert_visited_slot(kind, prog.hash_layout.strategy, p_ptr, s_ptr, mask, st)) {
            store_word_at(kind, f_ptr, @intCast(count), st);
            count += 1;
        }
    }
    out_init_distinct.* = count;
}

/// Runs `prog` on the Apple Silicon Metal GPU (macOS only).
/// Returns `error.MetalUnavailable` cleanly on non-macOS hosts so callers fall back to CPU JIT.
pub fn run_metal(
    gpa: Allocator,
    prog: *const GpuProgram,
    cfg: GpuRunConfig,
    err_out: ?*[]u8,
) MetalError!GpuRunResult {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(cfg.initial_table_pow2 >= 4 and cfg.initial_table_pow2 <= cfg.max_table_pow2);
    if (comptime !is_supported_platform) return error.MetalUnavailable;
    if (!is_available()) return error.MetalUnavailable;

    const msl_src = try gpu_msl.emit_kernel(gpa, prog, .msl);
    defer gpa.free(msl_src);

    var err_buf: [512]u8 = @splat(0);
    var ctx_opt: ?*MetalCtx = null;
    const rc = MetalBridge.ttla_metal_create(
        msl_src.ptr,
        msl_src.len,
        "bfs_step",
        &err_buf,
        err_buf.len,
        &ctx_opt,
    );
    if (rc != 0 or ctx_opt == null) {
        if (err_out) |eo| {
            const len = std.mem.indexOfScalar(u8, &err_buf, 0) orelse err_buf.len;
            eo.* = try gpa.dupe(u8, err_buf[0..len]);
        }
        return error.MetalCompileFailed;
    }
    const ctx = ctx_opt.?;
    defer MetalBridge.ttla_metal_destroy(ctx);

    const max_pow: u6 = @min(cfg.max_table_pow2, max_metal_table_pow2);
    var tpow: u6 = @min(max_pow, @max(cfg.initial_table_pow2, 8));
    const init_need: u32 = @intCast(
        @min(@as(usize, max_metal_frontier_cap), prog.init_states.len * 2),
    );
    var fcap: u32 = @min(max_metal_frontier_cap, @max(init_need, 1 << 20));
    var ccap: u32 = @min(max_metal_frontier_cap, @max(fcap * 2, 1 << 21));
    const is_wide = prog.hash_layout.strategy != .exact_u32;
    var attempt: u8 = 0;
    while (attempt < 5) : (attempt += 1) {
        var bufs = try MetalBuffers.init(ctx, prog, tpow, fcap);
        defer bufs.deinit();
        var wide_opt: ?WideCommitBufs = if (is_wide)
            try WideCommitBufs.init(ctx, prog, ccap)
        else
            null;
        defer if (wide_opt) |*w| w.deinit();
        const wide_ptr: ?*WideCommitBufs = if (wide_opt != null) &wide_opt.? else null;
        const res = try run_metal_waves(ctx, prog, &bufs, wide_ptr, cfg, max_pow);
        if (res.violation == .table_full and bufs.table_pow2 < max_pow) {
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
    while (distinct * 10 >= (@as(u64, 1) << bufs.table_pow2) * 5 and bufs.table_pow2 < max_pow) {
        try bufs.grow_table(ctx, prog, bufs.table_pow2 + 1);
        table_resizes.* += 1;
    }
    if (flen >= bufs.frontier_cap / 4 and bufs.frontier_cap < max_metal_frontier_cap) {
        const next_cap = @min(max_metal_frontier_cap, bufs.frontier_cap * 2);
        try bufs.grow_frontiers(ctx, prog, cur_in, cur_out, flen, next_cap);
    }
    if (wide) |w| {
        if (flen >= w.cap / 8 and w.cap < max_metal_frontier_cap) {
            try w.grow(ctx, prog, @min(max_metal_frontier_cap, w.cap * 2));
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
    max_probe: u32,
) WaveArgsC {
    assert(bufs.table_pow2 >= 8 and bufs.table_pow2 <= max_metal_table_pow2);
    assert(flen > 0 and flen <= bufs.frontier_cap);
    return .{
        .params = .{
            .frontier_in_len = flen,
            .frontier_out_cap = out_cap,
            .table_mask = (@as(u32, 1) << @intCast(bufs.table_pow2)) - 1,
            .check_deadlock = chk_dl,
            .max_probe = max_probe,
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

fn commit_wide_candidates(
    ctx: *MetalCtx,
    prog: *const GpuProgram,
    bufs: *MetalBuffers,
    wide: *WideCommitBufs,
    cur_in: **MetalBuf,
    cur_out: **MetalBuf,
    cand_len: u32,
    cfg: GpuRunConfig,
    max_pow: u6,
    res: *GpuRunResult,
) MetalError!u32 {
    assert(cand_len <= wide.cap);
    assert(prog.hash_layout.strategy != .exact_u32);
    if (cand_len == 0) return 0;
    const est = res.distinct + cand_len;
    while (est * 10 >= (@as(u64, 1) << bufs.table_pow2) * 6 and bufs.table_pow2 < max_pow) {
        try bufs.grow_table(ctx, prog, bufs.table_pow2 + 1);
        res.table_resizes += 1;
    }
    if (cand_len > bufs.frontier_cap and bufs.frontier_cap < max_metal_frontier_cap) {
        var new_cap = bufs.frontier_cap;
        while (new_cap < cand_len and new_cap < max_metal_frontier_cap) {
            new_cap = @min(max_metal_frontier_cap, new_cap * 2);
        }
        try bufs.grow_frontiers(ctx, prog, cur_in, cur_out, 0, new_cap);
    }
    const out_cnt = buf_as(*u32, bufs.out_count);
    const res_cnt = buf_as(*u32, wide.residual_count);
    const vflag = buf_as(*u32, bufs.viol_flag);
    out_cnt.* = 0;
    const tmask: u32 = (@as(u32, 1) << @intCast(bufs.table_pow2)) - 1;
    var active_len: u32 = cand_len;
    var use_active: u32 = 0;
    var act_in = wide.active_a;
    var act_out = wide.active_b;
    var round: u32 = 0;
    while (active_len > 0 and round < cfg.max_probe) : (round += 1) {
        res_cnt.* = 0;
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
            .frontier_out = cur_out.*,
            .out_count = bufs.out_count,
            .violation_flag = bufs.viol_flag,
            .violation_out = bufs.viol_out,
            .visited_primary = bufs.vis_primary,
            .visited_slots = bufs.vis_slots,
        };
        if (MetalBridge.ttla_metal_commit_round(ctx, &cargs) != 0) return error.MetalDispatchFailed;
        if (vflag.* != 0) break;
        active_len = res_cnt.*;
        const tmp = act_in;
        act_in = act_out;
        act_out = tmp;
        use_active = 1;
    }
    return out_cnt.*;
}

fn dispatch_one_wave(
    ctx: *MetalCtx,
    prog: *const GpuProgram,
    bufs: *MetalBuffers,
    wide: ?*WideCommitBufs,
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
    const out_buf = if (wide) |w| w.cand else cur_out.*;
    const out_cap = if (wide) |w| w.cap else bufs.frontier_cap;
    const out_c_buf = if (wide) |w| w.cand_count else bufs.out_count;
    buf_as(*u32, out_c_buf).* = 0;
    const args = build_wave_args(
        bufs,
        cur_in.*,
        out_buf,
        out_cap,
        out_c_buf,
        flen,
        chk_dl,
        cfg.max_probe,
    );
    if (MetalBridge.ttla_metal_dispatch_wave(ctx, &args) != 0) return error.MetalDispatchFailed;
    res.generated += buf_as(*u64, bufs.gen_count).*;
    if (buf_as(*u32, bufs.viol_flag).* != 0) return 0;
    if (wide) |w| {
        const clen = buf_as(*u32, w.cand_count).*;
        return commit_wide_candidates(ctx, prog, bufs, w, cur_in, cur_out, clen, cfg, max_pow, res);
    }
    return buf_as(*u32, bufs.out_count).*;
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
    var res: GpuRunResult = .{
        .init_generated = prog.init_states.len,
        .generated = prog.init_states.len,
    };
    seed_init_into_metal(prog, bufs, &res.init_distinct);
    res.distinct = res.init_distinct;

    const gen_cnt = buf_as(*u64, bufs.gen_count);
    const vflag = buf_as(*u32, bufs.viol_flag);
    const vout = buf_as([*]const u8, bufs.viol_out);
    vflag.* = 0;

    var cur_in = bufs.frontier_a;
    var cur_out = bufs.frontier_b;
    var flen: u32 = @intCast(res.init_distinct);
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
        res.depth += 1;
        res.waves += 1;
        res.peak_frontier = @max(res.peak_frontier, flen);
        gen_cnt.* = 0;
        const next_len = try dispatch_one_wave(
            ctx,
            prog,
            bufs,
            wide,
            &cur_in,
            &cur_out,
            flen,
            chk_dl,
            cfg,
            max_pow,
            &res,
        );
        res.distinct += @min(next_len, bufs.frontier_cap);
        if (vflag.* != 0) {
            decode_metal_violation(prog, vflag.*, vout, &res);
            break;
        }
        const tmp = cur_in;
        cur_in = cur_out;
        cur_out = tmp;
        flen = next_len;
    }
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
        try testing.expect(insert_visited_slot(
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
        try testing.expect(!insert_visited_slot(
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
        try testing.expect(insert_visited_slot(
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
        try testing.expect(!insert_visited_slot(
            .w128,
            .fp64_verify_slot,
            std.mem.sliceAsBytes(&new_tags).ptr,
            &new_slots,
            new_cap - 1,
            st,
        ));
    }
}
