//! Device-memory HIP buffer sets (`HipBuffers`), table/frontier growth, and init seeding.

const std = @import("std");
const assert = std.debug.assert;
const gpu_ir = @import("gpu_ir.zig");
const gpu_sim = @import("gpu_sim.zig");
const mbufs = @import("gpu_metal_bufs.zig");
const mseed = @import("gpu_metal_seed.zig");
const mwords = @import("gpu_metal_words.zig");
const habi = @import("gpu_hip_abi.zig");

const Allocator = std.mem.Allocator;
const GpuProgram = gpu_ir.GpuProgram;
const GpuRunConfig = gpu_sim.GpuRunConfig;
const GpuRunResult = gpu_sim.GpuRunResult;
const HipBuf = habi.HipBuf;
const HipCtx = habi.HipCtx;
const HipError = habi.HipError;
const RehashArgs = habi.RehashArgs;
const SeedArgs = habi.SeedArgs;
const VisitedMode = gpu_ir.VisitedMode;
const WordVal = gpu_ir.WordVal;
const store_word_at = mwords.store_word_at;
const word_bytes = mwords.word_bytes;

pub const max_hip_table_pow2: u6 = 30;
pub const max_hip_frontier_cap: u32 = 1 << 26;
pub const initial_hip_frontier_cap: u32 = 1 << 16;

pub fn primary_elem_bytes(prog: *const GpuProgram, mode: VisitedMode) usize {
    assert(@backingInt(mode) <= @backingInt(VisitedMode.quotient_u32));
    assert(prog.hash_layout.word_kind == prog.word_kind);
    if (mode == .dense_bitmap or mode == .quotient_u32) return 4;
    return switch (prog.hash_layout.strategy) {
        .exact_u32 => 4,
        .exact_u64, .fp64_verify_slot => 8,
    };
}

pub fn needs_slots_table(prog: *const GpuProgram, mode: VisitedMode) bool {
    assert(@backingInt(mode) <= @backingInt(VisitedMode.quotient_u32));
    assert(prog.hash_layout.word_kind == prog.word_kind);
    return mode == .hash and prog.hash_layout.strategy == .fp64_verify_slot;
}

pub fn table_load_num(mode: VisitedMode, table_pow2: u6) u64 {
    assert(table_pow2 >= 8);
    assert(table_pow2 <= max_hip_table_pow2);
    if (mode == .quotient_u32) return 5;
    return if (table_pow2 >= 24) 7 else 6;
}

pub const HipBuffers = struct {
    frontier_a: HipBuf,
    frontier_b: HipBuf,
    out_count: HipBuf,
    gen_count: HipBuf,
    viol_flag: HipBuf,
    viol_out: HipBuf,
    vis_primary: HipBuf,
    vis_slots: HipBuf,
    rehash_ctr: HipBuf,
    frontier_cap: u32,
    table_pow2: u6,
    mode: VisitedMode,
    pair_stride: u32 = 1,

    pub fn primary_bytes(prog: *const GpuProgram, mode: VisitedMode, table_pow2: u6) usize {
        assert(table_pow2 >= 8);
        assert(table_pow2 <= max_hip_table_pow2);
        if (mode == .dense_bitmap) return gpu_ir.dense_visited_words(prog.total_bits) * 4;
        return (@as(usize, 1) << table_pow2) * primary_elem_bytes(prog, mode);
    }

    pub fn empty_byte(prog: *const GpuProgram, mode: VisitedMode) u8 {
        assert(@backingInt(mode) <= @backingInt(VisitedMode.quotient_u32));
        assert(prog.hash_layout.word_kind == prog.word_kind);
        if (mode == .hash and prog.hash_layout.strategy != .fp64_verify_slot) return 0xFF;
        return 0x00;
    }

    pub fn visited_bytes(self: *const HipBuffers, prog: *const GpuProgram) u64 {
        assert(self.table_pow2 >= 8);
        assert(self.table_pow2 <= max_hip_table_pow2);
        const wb = word_bytes(prog.word_kind);
        const tcap: usize = @as(usize, 1) << self.table_pow2;
        const slots_bytes: usize = if (needs_slots_table(prog, self.mode)) tcap * wb else wb;
        return @intCast(primary_bytes(prog, self.mode, self.table_pow2) + slots_bytes);
    }

    pub fn init_stride(
        ctx: *HipCtx,
        prog: *const GpuProgram,
        mode: VisitedMode,
        table_pow2: u6,
        frontier_cap: u32,
        pair_stride: u32,
    ) HipError!HipBuffers {
        assert(table_pow2 >= 8);
        assert(table_pow2 <= max_hip_table_pow2);
        assert(frontier_cap >= 1024);
        assert(pair_stride == 1 or pair_stride == 2);
        const wb = word_bytes(prog.word_kind);
        const tcap: usize = @as(usize, 1) << table_pow2;
        const slots_bytes: usize = if (needs_slots_table(prog, mode)) tcap * wb else wb;
        const fa = try habi.buf_alloc(@as(usize, frontier_cap) * wb);
        errdefer habi.buf_free(fa);
        const fb = try habi.buf_alloc(@as(usize, frontier_cap) * pair_stride * wb);
        errdefer habi.buf_free(fb);
        const oc = try habi.buf_alloc(4);
        errdefer habi.buf_free(oc);
        const gc = try habi.buf_alloc(8);
        errdefer habi.buf_free(gc);
        const vf = try habi.buf_alloc(4);
        errdefer habi.buf_free(vf);
        const vo = try habi.buf_alloc(2 * wb + 8);
        errdefer habi.buf_free(vo);
        const vp = try habi.buf_alloc(primary_bytes(prog, mode, table_pow2));
        errdefer habi.buf_free(vp);
        const vs = try habi.buf_alloc(slots_bytes);
        errdefer habi.buf_free(vs);
        const rc = try habi.buf_alloc(8);
        errdefer habi.buf_free(rc);
        try habi.buf_fill(ctx, vp, empty_byte(prog, mode));
        try habi.buf_fill(ctx, vf, 0);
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
            .frontier_cap = frontier_cap,
            .table_pow2 = table_pow2,
            .mode = mode,
            .pair_stride = pair_stride,
        };
    }

    pub fn deinit(self: *HipBuffers) void {
        assert(self.frontier_cap >= 1024);
        assert(self.table_pow2 >= 8);
        const all = [_]HipBuf{
            self.rehash_ctr, self.vis_slots, self.vis_primary, self.viol_out,
            self.viol_flag,  self.gen_count, self.out_count,   self.frontier_b,
            self.frontier_a,
        };
        for (all) |b| habi.buf_free(b);
    }

    pub fn grow_table(
        self: *HipBuffers,
        ctx: *HipCtx,
        prog: *const GpuProgram,
        new_pow2: u6,
        expected_keys: u64,
    ) HipError!void {
        assert(new_pow2 > self.table_pow2);
        assert(new_pow2 <= max_hip_table_pow2);
        const wb = word_bytes(prog.word_kind);
        const has_slots = needs_slots_table(prog, self.mode);
        const old_cap: usize = @as(usize, 1) << self.table_pow2;
        const new_cap: usize = @as(usize, 1) << new_pow2;
        assert(expected_keys <= old_cap);
        const new_vp = try habi.buf_alloc(primary_bytes(prog, self.mode, new_pow2));
        errdefer habi.buf_free(new_vp);
        const new_vs = if (has_slots) try habi.buf_alloc(new_cap * wb) else self.vis_slots;
        errdefer if (has_slots) habi.buf_free(new_vs);
        var args: RehashArgs = .{
            .params = .{
                .old_cap = @intCast(old_cap),
                .new_mask = @intCast(new_cap - 1),
                .max_probe = @intCast(@min(new_cap, @as(usize, std.math.maxInt(u32)))),
            },
            .old_primary = self.vis_primary,
            .old_slots = self.vis_slots,
            .new_primary = new_vp,
            .new_slots = new_vs,
            .counters = self.rehash_ctr,
            .empty_byte = empty_byte(prog, self.mode),
        };
        try habi.dispatch_rehash(ctx, &args);
        if (args.failed_out != 0 or args.moved_out != expected_keys) {
            std.debug.print(
                "ttla-hip: GPU rehash 2^{d}->2^{d} moved {d}/{d} keys ({d} failed)\n",
                .{ self.table_pow2, new_pow2, args.moved_out, expected_keys, args.failed_out },
            );
            return error.HipDispatchFailed;
        }
        habi.buf_free(self.vis_primary);
        self.vis_primary = new_vp;
        if (has_slots) {
            habi.buf_free(self.vis_slots);
            self.vis_slots = new_vs;
        }
        self.table_pow2 = new_pow2;
    }

    pub fn grow_for_load(
        self: *HipBuffers,
        ctx: *HipCtx,
        prog: *const GpuProgram,
        occupied: u64,
        projected: u64,
        load_num: u64,
        max_pow: u6,
    ) HipError!bool {
        assert(occupied <= projected);
        if (self.mode == .dense_bitmap) return false;
        const target = mbufs.MetalBuffers.next_table_pow2(
            self.table_pow2,
            max_pow,
            projected,
            load_num,
        );
        if (target == self.table_pow2) return false;
        try self.grow_table(ctx, prog, target, occupied);
        return true;
    }

    pub fn grow_frontiers(
        self: *HipBuffers,
        ctx: *HipCtx,
        prog: *const GpuProgram,
        cur_in: *HipBuf,
        cur_out: *HipBuf,
        in_len: u32,
        new_cap: u32,
    ) HipError!void {
        assert(new_cap > self.frontier_cap);
        assert(new_cap <= max_hip_frontier_cap);
        assert(in_len <= self.frontier_cap);
        const wb = word_bytes(prog.word_kind);
        const new_a = try habi.buf_alloc(@as(usize, new_cap) * wb);
        errdefer habi.buf_free(new_a);
        const new_b = try habi.buf_alloc(@as(usize, new_cap) * self.pair_stride * wb);
        errdefer habi.buf_free(new_b);
        if (in_len > 0) try habi.buf_copy_d2d(ctx, new_a, cur_in.*, @as(usize, in_len) * wb);
        habi.buf_free(self.frontier_a);
        habi.buf_free(self.frontier_b);
        self.frontier_a = new_a;
        self.frontier_b = new_b;
        self.frontier_cap = new_cap;
        cur_in.* = new_a;
        cur_out.* = new_b;
    }
};

/// Deduplicates `prog.init_states` on CPU (exact `gpu_sim` semantics), uploads unique states
/// to `bufs.frontier_a`, and runs `seed_visited` to populate the GPU visited table.
pub fn seed_init_into_hip(
    gpa: Allocator,
    ctx: *HipCtx,
    prog: *const GpuProgram,
    bufs: *HipBuffers,
    cfg: GpuRunConfig,
    res: *GpuRunResult,
) HipError!u32 {
    assert(mseed.get_handoff_seed() != null or prog.init_states.len <= bufs.frontier_cap);
    assert(bufs.table_pow2 >= 8);
    if (mseed.get_handoff_seed()) |hs| {
        return seed_handoff_into_hip(gpa, ctx, prog, bufs, cfg, hs, res);
    }
    defer {
        res.init_generated = res.generated;
        res.init_distinct = res.distinct;
    }
    var seen: std.AutoHashMapUnmanaged(WordVal, void) = .empty;
    defer seen.deinit(gpa);
    try seen.ensureTotalCapacity(gpa, @intCast(@min(prog.init_states.len, 1 << 24)));
    const wb = word_bytes(prog.word_kind);
    const host_buf = try gpa.alloc(u8, @max(prog.init_states.len, 1) * wb);
    defer gpa.free(host_buf);
    var count: u32 = 0;
    for (prog.init_states) |st| {
        var key: WordVal = undefined;
        switch (mseed.filter_init_state(prog, st, res, &key)) {
            .emit => {},
            .skip => continue,
            .abort => return count,
        }
        const gop = try seen.getOrPut(gpa, key);
        if (gop.found_existing) continue;
        res.distinct += 1;
        if (!mseed.seed_check_invs(prog, st, res)) return count;
        store_word_at(prog.word_kind, host_buf.ptr, count, st);
        count += 1;
    }
    if (count == 0) return 0;
    try habi.buf_upload(bufs.frontier_a, 0, host_buf[0 .. @as(usize, count) * wb]);
    _ = try dispatch_seed_frontier_a(ctx, prog, bufs, cfg, count, prog.init_states[0], res);
    return count;
}

fn dispatch_seed_frontier_a(
    ctx: *HipCtx,
    prog: *const GpuProgram,
    bufs: *HipBuffers,
    cfg: GpuRunConfig,
    len: u32,
    sample_word: WordVal,
    res: *GpuRunResult,
) HipError!bool {
    assert(len > 0);
    assert(len <= bufs.frontier_cap);
    var sargs: SeedArgs = .{
        .params = .{
            .frontier_in_len = len,
            .frontier_out_cap = bufs.frontier_cap,
            .table_mask = (@as(u32, 1) << @intCast(bufs.table_pow2)) - 1,
            .check_deadlock = 0,
            .max_probe = cfg.max_probe,
        },
        .frontier_in = bufs.frontier_a,
        .visited_primary = bufs.vis_primary,
        .visited_slots = bufs.vis_slots,
        .violation_flag = bufs.viol_flag,
    };
    try habi.dispatch_seed(ctx, &sargs);
    if (sargs.failed_out != 0) {
        mseed.record_init_violation(prog, res, .table_full, .runtime_error, sample_word, null);
        return false;
    }
    return true;
}

fn validate_hip_handoff_sets(
    gpa: Allocator,
    prog: *const GpuProgram,
    hs: *const mseed.HandoffSeed,
    res: *GpuRunResult,
) HipError!bool {
    assert(hs.visited_words.len > 0);
    assert(hs.frontier_words.len > 0);
    var seen: std.AutoHashMapUnmanaged(WordVal, void) = .empty;
    defer seen.deinit(gpa);
    try seen.ensureTotalCapacity(gpa, @intCast(@min(hs.visited_words.len, 1 << 24)));
    for (hs.visited_words) |st| {
        const key = if (hs.visited_already_canonical)
            st
        else
            gpu_sim.canonicalize_key(prog, st) catch {
                mseed.record_init_violation(prog, res, .runtime_bail, .runtime_error, st, null);
                return false;
            };
        const gop = try seen.getOrPut(gpa, key);
        if (gop.found_existing and hs.expect_unique_visited) {
            mseed.record_init_violation(prog, res, .runtime_bail, .runtime_error, st, null);
            return false;
        }
    }
    for (hs.frontier_words) |fst| {
        const fkey = gpu_sim.canonicalize_key(prog, fst) catch {
            mseed.record_init_violation(prog, res, .runtime_bail, .runtime_error, fst, null);
            return false;
        };
        if (!seen.contains(fkey)) {
            mseed.record_init_violation(prog, res, .runtime_bail, .runtime_error, fst, null);
            return false;
        }
    }
    return true;
}

fn upload_hip_words(
    prog: *const GpuProgram,
    dst: HipBuf,
    host_buf: []u8,
    words: []const WordVal,
) HipError!void {
    assert(words.len > 0);
    const wb = word_bytes(prog.word_kind);
    assert(host_buf.len >= words.len * wb);
    for (words, 0..) |st, i| store_word_at(prog.word_kind, host_buf.ptr, i, st);
    try habi.buf_upload(dst, 0, host_buf[0 .. words.len * wb]);
}

fn dispatch_hip_seed_chunk(
    ctx: *HipCtx,
    prog: *const GpuProgram,
    bufs: *HipBuffers,
    cfg: GpuRunConfig,
    host_buf: []u8,
    chunk: []const WordVal,
    res: *GpuRunResult,
) HipError!bool {
    assert(chunk.len > 0);
    assert(chunk.len <= bufs.frontier_cap);
    try upload_hip_words(prog, bufs.frontier_a, host_buf, chunk);
    return dispatch_seed_frontier_a(
        ctx,
        prog,
        bufs,
        cfg,
        @intCast(chunk.len),
        chunk[0],
        res,
    );
}

/// Seeds a complete-level CPU snapshot into HIP visited memory via chunked `seed_visited`
/// dispatches, then uploads `hs.frontier_words` into `bufs.frontier_a`.
fn seed_handoff_into_hip(
    gpa: Allocator,
    ctx: *HipCtx,
    prog: *const GpuProgram,
    bufs: *HipBuffers,
    cfg: GpuRunConfig,
    hs: *const mseed.HandoffSeed,
    res: *GpuRunResult,
) HipError!u32 {
    assert(bufs.table_pow2 >= 8);
    assert(res.status == .ok);
    if (!mseed.validate_handoff_seed(hs)) {
        const z = gpu_ir.word_zero;
        mseed.record_init_violation(prog, res, .runtime_bail, .runtime_error, z, null);
        return 0;
    }
    if (hs.frontier_words.len > bufs.frontier_cap) {
        const f0 = hs.frontier_words[0];
        mseed.record_init_violation(prog, res, .frontier_overflow, .runtime_error, f0, null);
        return 0;
    }
    if (!try validate_hip_handoff_sets(gpa, prog, hs, res)) return 0;
    const wb = word_bytes(prog.word_kind);
    const chunk_max: usize = @min(hs.visited_words.len, @as(usize, bufs.frontier_cap));
    const host_buf = try gpa.alloc(u8, @max(chunk_max, hs.frontier_words.len) * wb);
    defer gpa.free(host_buf);
    var at: usize = 0;
    while (at < hs.visited_words.len) {
        const take: usize = @min(chunk_max, hs.visited_words.len - at);
        const ok = try dispatch_hip_seed_chunk(
            ctx,
            prog,
            bufs,
            cfg,
            host_buf,
            hs.visited_words[at .. at + take],
            res,
        );
        if (!ok) return 0;
        at += take;
    }
    try upload_hip_words(prog, bufs.frontier_a, host_buf, hs.frontier_words);
    res.generated = hs.prior_generated;
    res.distinct = hs.prior_distinct;
    res.init_generated = hs.init_generated;
    res.init_distinct = hs.init_distinct;
    res.depth = hs.prior_depth;
    res.peak_frontier = @max(hs.prior_peak_frontier, @as(u32, @intCast(hs.frontier_words.len)));
    return @intCast(hs.frontier_words.len);
}
