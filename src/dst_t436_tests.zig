//! Multi-seed deterministic concurrency DST stress tests for Track 1B `ShardedLeafPool`.
//! Exercises all 6 `leaf_*` yield/stale-read hooks: claim, spin, abort, slab publish,
//! cross-worker dedup, `IndexFull` grow retry, scratch deep-copy + promote, and zero leaks.
const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const testing = std.testing;
const dst_yield = @import("dst_yield.zig");
const intern = @import("intern.zig");
const packed_row = @import("packed_row.zig");
const pr_shard = @import("packed_row_leaf_shard.zig");
const value = @import("value.zig");

const is_free = builtin.target.cpu.arch == .wasm32 or builtin.target.os.tag == .freestanding;
const seeds = [_]u64{ 0x243F_6A88, 0x85A3_08D3, 0x1319_8A2E, 0x0370_7344 };
const LeafId = packed_row.LeafId;
const PackedLeafPool = packed_row.PackedLeafPool;
const ShardedLeafPool = pr_shard.ShardedLeafPool;
const ValuePool = value.ValuePool;
const ValueId = value.ValueId;
const Fp128 = value.Fp128;

fn test_fp(id: u64) Fp128 {
    assert(id < std.math.maxInt(u64));
    const lo = (id *% 0x9E37_79B9_7F4A_7C15) +% 3;
    const hi = ((id ^ (lo >> 19)) *% 0xBF58_476D_1CE4_E5B9) +% 11;
    assert(lo != 0 or hi != 0);
    return .{ .lo = lo, .hi = hi };
}

fn require_leaf_hooks(want_stale: bool) !void {
    assert(dst_yield.enabled);
    const st = dst_yield.stats();
    try testing.expect(st.yields > 0);
    if (want_stale) {
        try testing.expect(st.stale_reads > 0);
        try testing.expect(st.stale_returned > 0);
    }
}

const EnvFixture = struct {
    strs: intern.StringPool = undefined,
    master: ValuePool = undefined,
    leaves: PackedLeafPool = .empty,

    fn init(self: *EnvFixture, n_workers: usize, n_keys: usize) !void {
        try self.strs.init_in_place(testing.allocator);
        errdefer self.strs.deinit(testing.allocator);
        try self.master.init_in_place(testing.allocator, &self.strs);
        errdefer self.master.deinit();
        self.leaves = .empty;
        try self.leaves.ensure_sharded(testing.allocator, @intCast(n_workers), n_keys * 2);
    }

    fn deinit(self: *EnvFixture) void {
        self.leaves.deinit(testing.allocator);
        self.master.deinit();
        self.strs.deinit(testing.allocator);
    }
};

const SharedRun = struct {
    fix: *EnvFixture,
    wcount: usize,
    n_keys: usize,
    vids: []const ValueId,
    fps: []const Fp128,
    all_out: []LeafId,
    err_flag: std.atomic.Value(u8) = .init(0),
    abort_per_w: u32 = 0,
    scratch_mode: bool = false,
};

const AbortCtx = struct {
    leaves: *const PackedLeafPool,
    sh: *ShardedLeafPool,
    remaining_aborts: u32,

    pub inline fn fp_of(c: *AbortCtx, lid: LeafId) Fp128 {
        return c.leaves.fp_of(lid);
    }
    pub inline fn eql(c: *AbortCtx, p: *ValuePool, v: ValueId, lid: LeafId) value.Error!bool {
        return c.leaves.value_eq_any(p, v, lid);
    }
    pub inline fn append(
        c: *AbortCtx,
        a: std.mem.Allocator,
        p: *ValuePool,
        v: ValueId,
        fp: Fp128,
        sid: u6,
    ) packed_row.PackError!LeafId {
        if (c.remaining_aborts > 0) {
            c.remaining_aborts -= 1;
            return error.LeafTableFull;
        }
        return c.sh.shards[sid].append_value(a, p, v, fp, sid, &c.sh.total_rss_bytes);
    }
};

fn run_worker_item(
    run: *SharedRun,
    pool: *ValuePool,
    tid: u6,
    local_ins: *u32,
    actx: *AbortCtx,
    k: usize,
) u8 {
    const idx = if (run.scratch_mode) k else (k + @as(usize, tid) * 7) % run.n_keys;
    var vid: ValueId = undefined;
    var fp: Fp128 = undefined;
    if (run.scratch_mode) {
        pool.reset_scratch();
        const a = pool.mk_int(@intCast(idx)) catch return 2;
        const b = pool.mk_int(@intCast(idx * 3 + 1)) catch return 2;
        vid = pool.mk_tuple_flags(.scratch, &.{ a, b }, 0) catch return 2;
        fp = pool.value_fp(vid) catch return 3;
    } else {
        vid = run.vids[idx];
        fp = run.fps[idx];
    }
    var tries: u32 = 0;
    const lid = while (tries < 64) : (tries += 1) {
        const res = run.fix.leaves.sharded.?.index.get_or_insert(
            testing.allocator,
            pool,
            vid,
            fp,
            tid,
            @intCast(run.wcount),
            local_ins,
            actx,
        ) catch |err| switch (err) {
            error.LeafTableFull => continue,
            else => return 4,
        };
        break res;
    } else return 5;
    if (!run.fix.leaves.fp_of(lid).eql(fp)) return 6;
    if (!run.scratch_mode) run.fix.leaves.mark_var_atomic(lid, @intCast(tid));
    run.all_out[@as(usize, tid) * run.n_keys + idx] = lid;
    return 0;
}

fn leaf_worker_main(run: *SharedRun, tid: u6) void {
    dst_yield.init_thread(@as(u32, tid) + 1);
    var pool: ValuePool = undefined;
    ValuePool.init_worker(&pool, testing.allocator, &run.fix.master) catch {
        run.err_flag.store(1, .release);
        return;
    };
    defer pool.deinit_worker();
    var local_ins: u32 = 0;
    defer run.fix.leaves.flush_worker_leaf_ins(&local_ins);
    var actx: AbortCtx = .{
        .leaves = &run.fix.leaves,
        .sh = run.fix.leaves.sharded.?,
        .remaining_aborts = run.abort_per_w,
    };
    for (0..run.n_keys) |k| {
        const rc = run_worker_item(run, &pool, tid, &local_ins, &actx, k);
        if (rc != 0) {
            run.err_flag.store(rc, .release);
            return;
        }
    }
}

fn exec_shared_case(
    seed: u64,
    n_workers: usize,
    n_keys: usize,
    abort_per_w: u32,
    scratch_mode: bool,
) !void {
    dst_yield.init_run(seed);
    var fix: EnvFixture = .{};
    try fix.init(n_workers, n_keys);
    defer fix.deinit();
    const vids = try testing.allocator.alloc(ValueId, if (scratch_mode) 0 else n_keys);
    defer testing.allocator.free(vids);
    const fps = try testing.allocator.alloc(Fp128, if (scratch_mode) 0 else n_keys);
    defer testing.allocator.free(fps);
    if (!scratch_mode) {
        for (0..n_keys) |i| {
            vids[i] = try fix.master.promote(try fix.master.mk_int(@intCast(i + 5000)));
            fps[i] = try fix.master.value_fp(vids[i]);
        }
    }
    const all_out = try testing.allocator.alloc(LeafId, n_workers * n_keys);
    defer testing.allocator.free(all_out);
    var run: SharedRun = .{
        .fix = &fix,
        .wcount = n_workers,
        .n_keys = n_keys,
        .vids = vids,
        .fps = fps,
        .all_out = all_out,
        .abort_per_w = abort_per_w,
        .scratch_mode = scratch_mode,
    };
    var threads: [8]std.Thread = undefined;
    for (0..n_workers) |i| {
        threads[i] = try std.Thread.spawn(.{}, leaf_worker_main, .{ &run, @as(u6, @intCast(i)) });
    }
    for (0..n_workers) |i| threads[i].join();
    try testing.expectEqual(@as(u8, 0), run.err_flag.load(.acquire));
    if (scratch_mode) try fix.leaves.promote_new_shard_leaves(testing.allocator, &fix.master);
    const expected_mask: u64 = (@as(u64, 1) << @intCast(n_workers)) - 1;
    for (0..n_keys) |k| {
        const lid0 = all_out[k];
        try testing.expect(packed_row.is_shard_leaf(lid0));
        for (1..n_workers) |w| try testing.expectEqual(lid0, all_out[w * n_keys + k]);
        if (scratch_mode) {
            const exp = try fix.master.mk_tuple_flags(
                .scratch,
                &.{
                    try fix.master.mk_int(@intCast(k)),
                    try fix.master.mk_int(@intCast(k * 3 + 1)),
                },
                0,
            );
            try testing.expect(try fix.master.value_eq(exp, fix.leaves.val_of(lid0)));
        } else {
            try testing.expectEqual(vids[k], fix.leaves.val_of(lid0));
            try testing.expectEqual(expected_mask, fix.leaves.var_mask_of(lid0));
        }
    }
    fix.leaves.finish_sharded_parallel();
    try testing.expectEqual(@as(u64, n_keys), fix.leaves.sharded.?.total_shard_leaves());
    try testing.expectEqual(@as(u32, @intCast(n_keys)), fix.leaves.sharded.?.index.size);
    try require_leaf_hooks(false);
}

const CapWorkerCtx = struct {
    tid: u6,
    wcount: u32,
    sh: *ShardedLeafPool,
    base_key: u64,
    n_keys: u32,
    inserted: *std.atomic.Value(u32),
    saw_full: *std.atomic.Value(bool),
};

const FakeCapCtx = struct {
    pub fn fp_of(_: FakeCapCtx, _: LeafId) Fp128 {
        return .{ .lo = 1, .hi = 1 };
    }
    pub fn eql(_: FakeCapCtx, _: *ValuePool, _: ValueId, _: LeafId) value.Error!bool {
        return false;
    }
    pub fn append(
        _: FakeCapCtx,
        _: std.mem.Allocator,
        _: *ValuePool,
        _: ValueId,
        _: Fp128,
        sid: u6,
    ) packed_row.PackError!LeafId {
        return packed_row.make_shard_leaf(sid, 0);
    }
};

fn cap_worker(ctx: CapWorkerCtx) void {
    dst_yield.init_thread(@as(u32, ctx.tid) + 1);
    var local_ins: u32 = 0;
    defer ctx.sh.index.flush_local_ins(&local_ins);
    var i: u32 = 0;
    while (i < ctx.n_keys) : (i += 1) {
        _ = ctx.sh.index.get_or_insert(
            testing.allocator,
            undefined,
            0,
            test_fp(ctx.base_key + i),
            ctx.tid,
            ctx.wcount,
            &local_ins,
            FakeCapCtx{},
        ) catch |err| switch (err) {
            error.IndexFull => {
                ctx.saw_full.store(true, .release);
                return;
            },
            else => unreachable,
        };
        _ = ctx.inserted.fetchAdd(1, .monotonic);
    }
}

fn run_cap_guard_case(seed: u64) !void {
    dst_yield.init_run_opts(seed, 35, 30, 65);
    const wcount: u32 = 4;
    const sh = try ShardedLeafPool.create(testing.allocator);
    defer sh.deinit(testing.allocator);
    sh.index = try pr_shard.ShardedLeafIndex.alloc_buckets(1024, testing.allocator);
    const guard: u32 = wcount * (pr_shard.atomic_batch_sz + 1);
    const init_sz: u32 = sh.index.max_load() - guard - 1;
    sh.index.size = init_sz;
    sh.index.atomic_size.store(init_sz, .monotonic);
    dst_yield.record_u32(&sh.index.atomic_size.raw, init_sz);
    var inserted: std.atomic.Value(u32) = .init(0);
    var saw_full: std.atomic.Value(bool) = .init(false);
    var threads: [4]std.Thread = undefined;
    for (0..wcount) |i| {
        threads[i] = try std.Thread.spawn(.{}, cap_worker, .{CapWorkerCtx{
            .tid = @intCast(i),
            .wcount = wcount,
            .sh = sh,
            .base_key = @as(u64, i) * 1000 + 1,
            .n_keys = 400,
            .inserted = &inserted,
            .saw_full = &saw_full,
        }});
    }
    for (0..wcount) |i| threads[i].join();
    try testing.expect(saw_full.load(.acquire));
    const total = init_sz + inserted.load(.acquire);
    try testing.expectEqual(total, sh.index.atomic_size.load(.acquire));
    try testing.expect(total <= sh.index.max_load());
    try require_leaf_hooks(true);
}

test "dst: ShardedLeafPool claim/spin/abort dedup and atomic var_masks" {
    if (comptime is_free or !dst_yield.enabled) return;
    defer dst_yield.reset();
    for (seeds) |seed| try exec_shared_case(seed, 8, 48, 3, false);
}

test "dst: ShardedLeafPool concurrent scratch deep-copy, dedup, and promote" {
    if (comptime is_free or !dst_yield.enabled) return;
    defer dst_yield.reset();
    for (seeds) |seed| try exec_shared_case(seed, 8, 32, 0, true);
}

test "dst: ShardedLeafPool scratch append_value aborts recover cleanly" {
    if (comptime is_free or !dst_yield.enabled) return;
    defer dst_yield.reset();
    for (seeds) |seed| try exec_shared_case(seed, 8, 32, 3, true);
}

test "dst: ShardedLeafIndex monotonic capacity guard prevents overflow" {
    if (comptime is_free or !dst_yield.enabled) return;
    defer dst_yield.reset();
    for (seeds) |seed| try run_cap_guard_case(seed);
}

test "dst: ShardedLeafPool enforces pool-wide RSS ceiling across shards" {
    if (comptime is_free) return;
    const gpa = testing.allocator;
    var fix: EnvFixture = .{};
    try fix.init(2, 8);
    defer fix.deinit();
    const sh = fix.leaves.sharded.?;
    const v0 = try fix.master.promote(try fix.master.mk_int(42));
    const fp0 = try fix.master.value_fp(v0);
    const limit = pr_shard.pool_rss_limit_bytes;
    sh.total_rss_bytes.store(limit - 1, .monotonic);
    try testing.expectError(
        error.LeafTableFull,
        sh.shards[0].append_value(gpa, &fix.master, v0, fp0, 0, &sh.total_rss_bytes),
    );
    try testing.expectEqual(limit - 1, sh.total_rss_bytes.load(.monotonic));
    try testing.expectError(
        error.LeafTableFull,
        sh.shards[63].append_value(gpa, &fix.master, v0, fp0, 63, &sh.total_rss_bytes),
    );
    try testing.expectEqual(limit - 1, sh.total_rss_bytes.load(.monotonic));
    sh.total_rss_bytes.store(0, .monotonic);
}
