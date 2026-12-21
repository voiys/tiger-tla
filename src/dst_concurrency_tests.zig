//! Multi-seed deterministic concurrency DST stress tests for T432 Phase 2.
//!
//! Built and run via `zig build test-dst-concurrency` with `-Ddst_yield=true`.
//! Exercises all five protocols modeled in `proofs/tla/` under seeded yields and
//! bounded coherent stale reads, asserting hook fire counters are non-zero.
const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const testing = std.testing;
const dst_yield = @import("dst_yield.zig");
const fpset_mod = @import("general_bfs_fpset.zig");
const compact_mod = @import("general_bfs_compact_tbl.zig");
const pool_mod = @import("general_bfs_pool.zig");
const coord_mod = @import("portfolio_coord.zig");
const pt = @import("portfolio_types.zig");
const barrier_mod = @import("spin_barrier.zig");
const types = @import("types.zig");
const value = @import("value.zig");
const th = @import("general_bfs_test_helpers.zig");

const is_free = builtin.target.cpu.arch == .wasm32 or builtin.target.os.tag == .freestanding;
const seeds = [_]u64{ 0x1A2B_3C4D, 0x5E6F_7081, 0x92A3_B4C5, 0xD6E7_F809 };
const CompactIdTable = compact_mod.CompactIdTable;
const FpSet128 = fpset_mod.FpSet128;
const SpinBarrier = barrier_mod.SpinBarrier;
const ThreadGate = barrier_mod.ThreadGate;
const RaceCoord = coord_mod.RaceCoord;
const RaceState = coord_mod.RaceState;
const max_workers: usize = 8;

fn test_fp(id: u64) value.Fp128 {
    assert(id < std.math.maxInt(u64));
    const lo = id *% 0x9E37_79B9_7F4A_7C15 +% 1;
    const hi = (id ^ (lo >> 17)) *% 0xBF58_476D_1CE4_E5B9 +% 7;
    assert(lo != 0 or hi != 0);
    return .{ .lo = lo, .hi = hi };
}

fn require_active_hooks(want_stale: bool) !void {
    assert(dst_yield.enabled);
    const st = dst_yield.stats();
    assert(st.stale_returned <= st.stale_reads);
    try testing.expect(st.yields > 0);
    if (want_stale) {
        try testing.expect(st.stale_reads > 0);
        try testing.expect(st.stale_returned > 0);
    }
}

fn flush_atomic_size(atom: *std.atomic.Value(u32), local_ins: *u32) void {
    assert(local_ins.* > 0);
    const batch = local_ins.*;
    const old = atom.fetchAdd(batch, .monotonic);
    dst_yield.record_u32(&atom.raw, old +% batch);
    local_ins.* = 0;
    assert(local_ins.* == 0);
}

// ---- 1. SpinBarrier (proofs/tla/SpinBarrier.tla) ----

const BarrierWorkerCtx = struct {
    tid: u32,
    rounds: u32,
    barrier: *SpinBarrier,
    slots: []std.atomic.Value(u32),
    mismatch: *std.atomic.Value(u32),
};

fn barrier_worker(ctx: BarrierWorkerCtx) void {
    assert(ctx.rounds > 0);
    assert(ctx.tid < ctx.slots.len);
    dst_yield.init_thread(ctx.tid + 1);
    var r: u32 = 1;
    while (r <= ctx.rounds) : (r += 1) {
        ctx.slots[ctx.tid].store(r, .release);
        ctx.barrier.wait();
        for (ctx.slots) |*s| {
            if (s.load(.acquire) != r) _ = ctx.mismatch.fetchAdd(1, .acq_rel);
        }
        ctx.barrier.wait();
    }
}

fn run_barrier_case(seed: u64, n_threads: usize, spin_limit: u32, rounds: u32) !void {
    assert(n_threads >= 2);
    assert(n_threads <= max_workers);
    assert(rounds > 0);
    dst_yield.init_run(seed);
    var io_t: std.Io.Threaded = .init(testing.allocator, .{});
    defer io_t.deinit();
    var barrier = SpinBarrier.init(@intCast(n_threads), io_t.io());
    barrier.spin_limit = spin_limit;
    var slots: [max_workers]std.atomic.Value(u32) = @splat(.init(0));
    var mismatch: std.atomic.Value(u32) = .init(0);
    var threads: [max_workers]std.Thread = undefined;
    for (0..n_threads) |i| {
        threads[i] = try std.Thread.spawn(.{}, barrier_worker, .{BarrierWorkerCtx{
            .tid = @intCast(i),
            .rounds = rounds,
            .barrier = &barrier,
            .slots = slots[0..n_threads],
            .mismatch = &mismatch,
        }});
    }
    for (threads[0..n_threads]) |*t| t.join();
    try testing.expectEqual(@as(u32, 0), mismatch.load(.seq_cst));
    try testing.expectEqual(rounds * 2, barrier.generation.load(.seq_cst));
    try testing.expectEqual(@as(u32, 0), barrier.waiters.load(.seq_cst));
    try testing.expectEqual(@as(u32, 0), barrier.arrived.load(.seq_cst));
    try require_active_hooks(false);
}

test "dst: SpinBarrier multi-seed spin and forced-futex zero lost wakeups" {
    if (comptime is_free or !dst_yield.enabled) return;
    defer dst_yield.reset();
    for (seeds) |seed| {
        for ([_]usize{ 2, 4, 6 }) |n| {
            try run_barrier_case(seed ^ n, n, 64, 24);
            try run_barrier_case(seed ^ (n * 17), n, 0, 16);
        }
    }
}

// ---- 2 & 3. CompactIdTable & FpSet128 (proofs/tla/CompactTableGuard.tla) ----

const TableAdapter = struct {
    pub fn compact_insert(t: *CompactIdTable, id: u64, sid: u32, loc: *u32) TableRes {
        assert(id > 0);
        assert(sid < 1024);
        return switch (t.atomic_insert_level(@intCast(id), sid, loc)) {
            .inserted => |slot| .{ .inserted = slot },
            .cur_level => |cl| .{ .cur = .{ .slot = cl.slot, .need = cl.need_stage } },
            .old_level => .old,
            .table_full => .full,
        };
    }

    pub fn compact_commit(t: *CompactIdTable, slot: u32, key_idx: usize, sid: u32) bool {
        assert(key_idx < 256);
        assert(sid > 0);
        return t.commit_slot_parallel(slot, @intCast(key_idx + 1), sid);
    }

    pub fn fpset_insert(s: *FpSet128, id: u64, sid: u32, loc: *u32) TableRes {
        assert(id > 0);
        assert(sid < 1024);
        return switch (s.atomic_insert_level(test_fp(id), sid, loc)) {
            .inserted => |slot| .{ .inserted = slot },
            .cur_level => |cl| .{ .cur = .{ .slot = cl.slot, .need = cl.need_stage } },
            .old_level => .old,
            .table_full => .full,
        };
    }

    pub fn fpset_commit(s: *FpSet128, slot: u32, _: usize, sid: u32) bool {
        assert(slot < s.capacity());
        assert(sid > 0);
        return s.commit_slot_parallel(slot, sid);
    }
};

const TableRes = union(enum) {
    inserted: u32,
    cur: struct { slot: u32, need: bool },
    old,
    full,
};

const WinRec = struct { slot: u32, key_idx: usize, sid: u32 };

fn GuardRunner(T: type, comptime insert_fn: anytype) type {
    return struct {
        const Ctx = struct {
            tid: u32,
            base: u64,
            n_keys: u64,
            tbl: *T,
            inserted: *std.atomic.Value(u32),
        };

        fn worker(ctx: Ctx) void {
            assert(ctx.n_keys > 0);
            assert(ctx.base > 0);
            dst_yield.init_thread(ctx.tid + 1);
            var local_ins: u32 = 0;
            var my_ins: u32 = 0;
            var k: u64 = 0;
            while (k < ctx.n_keys) : (k += 1) {
                const res = insert_fn(ctx.tbl, ctx.base + k, ctx.tid, &local_ins);
                if (res == .inserted) {
                    my_ins += 1;
                } else if (res == .full) {
                    break;
                }
            }
            if (local_ins > 0) flush_atomic_size(&ctx.tbl.atomic_size, &local_ins);
            _ = ctx.inserted.fetchAdd(my_ins, .acq_rel);
        }

        fn run(tbl: *T, prefill: u32, n_threads: usize) !void {
            assert(n_threads >= 2);
            assert(n_threads <= max_workers);
            const limit = tbl.max_load();
            var inserted: std.atomic.Value(u32) = .init(0);
            var threads: [max_workers]std.Thread = undefined;
            for (0..n_threads) |t| {
                threads[t] = try std.Thread.spawn(.{}, worker, .{Ctx{
                    .tid = @intCast(t),
                    .base = 100_000 + @as(u64, t) * 2048,
                    .n_keys = 1024,
                    .tbl = tbl,
                    .inserted = &inserted,
                }});
            }
            for (threads[0..n_threads]) |*th_h| th_h.join();
            const total = prefill + inserted.load(.seq_cst);
            try testing.expect(total <= limit);
            try testing.expectEqual(total, tbl.atomic_size.load(.seq_cst));
            try require_active_hooks(true);
        }
    };
}

fn WinRunner(T: type, comptime ins: anytype, comptime com: anytype, comptime chk: bool) type {
    return struct {
        const n_keys: usize = 64;
        const Ctx = struct {
            tid: u32,
            sid: u32,
            tbl: *T,
            barrier: *SpinBarrier,
            staged: []WinRec,
            winners: []std.atomic.Value(u32),
            win_sid: []std.atomic.Value(u32),
            bad_lookup: *std.atomic.Value(u32),
        };

        fn worker(ctx: Ctx) void {
            assert(ctx.staged.len == n_keys);
            assert(ctx.sid > 0);
            dst_yield.init_thread(ctx.tid + 1);
            var local_ins: u32 = 0;
            var n_staged: usize = 0;
            var k: usize = 0;
            while (k < n_keys) : (k += 1) {
                const ki = (k + ctx.tid) % n_keys;
                switch (ins(ctx.tbl, ki + 1, ctx.sid, &local_ins)) {
                    .inserted => |slot| {
                        ctx.staged[n_staged] = .{ .slot = slot, .key_idx = ki, .sid = ctx.sid };
                        n_staged += 1;
                    },
                    .cur => |cl| if (cl.need) {
                        ctx.staged[n_staged] = .{ .slot = cl.slot, .key_idx = ki, .sid = ctx.sid };
                        n_staged += 1;
                    },
                    .old, .full => unreachable,
                }
                if (comptime chk) {
                    if (ctx.tbl.atomic_lookup(test_fp(ki + 1), ctx.sid) != .cur_level) {
                        _ = ctx.bad_lookup.fetchAdd(1, .acq_rel);
                    }
                }
            }
            if (local_ins > 0) flush_atomic_size(&ctx.tbl.atomic_size, &local_ins);
            ctx.barrier.wait();
            for (ctx.staged[0..n_staged]) |rec| {
                if (com(ctx.tbl, rec.slot, rec.key_idx, rec.sid)) {
                    _ = ctx.winners[rec.key_idx].fetchAdd(1, .acq_rel);
                    ctx.win_sid[rec.key_idx].store(rec.sid, .release);
                }
            }
        }

        fn run(tbl: *T, n_threads: usize) !void {
            assert(n_threads >= 2);
            assert(n_threads <= max_workers);
            var barrier = SpinBarrier.init(@intCast(n_threads), null);
            var staged_buf: [max_workers * n_keys]WinRec = undefined;
            var winners: [n_keys]std.atomic.Value(u32) = @splat(.init(0));
            var win_sid: [n_keys]std.atomic.Value(u32) = @splat(.init(0xFFFF_FFFF));
            var bad_lookup: std.atomic.Value(u32) = .init(0);
            var threads: [max_workers]std.Thread = undefined;
            for (0..n_threads) |t| {
                const sid: u32 = @intCast((n_threads - t) * 10);
                threads[t] = try std.Thread.spawn(.{}, worker, .{Ctx{
                    .tid = @intCast(t),
                    .sid = sid,
                    .tbl = tbl,
                    .barrier = &barrier,
                    .staged = staged_buf[t * n_keys ..][0..n_keys],
                    .winners = &winners,
                    .win_sid = &win_sid,
                    .bad_lookup = &bad_lookup,
                }});
            }
            for (threads[0..n_threads]) |*th_h| th_h.join();
            try testing.expectEqual(@as(u32, 0), bad_lookup.load(.seq_cst));
            for (0..n_keys) |k| {
                try testing.expectEqual(@as(u32, 1), winners[k].load(.seq_cst));
                try testing.expectEqual(@as(u32, 10), win_sid[k].load(.seq_cst));
            }
            try require_active_hooks(false);
        }
    };
}

const CompactGuard = GuardRunner(CompactIdTable, TableAdapter.compact_insert);
const CompactWin = WinRunner(
    CompactIdTable,
    TableAdapter.compact_insert,
    TableAdapter.compact_commit,
    false,
);
const FpGuard = GuardRunner(FpSet128, TableAdapter.fpset_insert);
const FpWin = WinRunner(FpSet128, TableAdapter.fpset_insert, TableAdapter.fpset_commit, true);

test "dst: CompactIdTable guard overflow and min-sid winner election" {
    if (comptime is_free or !dst_yield.enabled) return;
    defer dst_yield.reset();
    const gpa = testing.allocator;
    const guard: usize = fpset_mod.max_general_workers * (compact_mod.atomic_batch_sz + 1);
    for (seeds) |seed| {
        for ([_]usize{ 2, 4, 8 }) |n| {
            dst_yield.init_run(seed ^ n);
            var tbl = (try CompactIdTable.init_for_inits(gpa, 1, true, 1000, 1024)).?;
            defer tbl.deinit(gpa);
            try tbl.prepare_atomic(gpa, 1024);
            const prefill: u32 = @intCast(tbl.max_load() - guard - 320);
            var i: u32 = 0;
            while (i < prefill) : (i += 1) {
                assert((try tbl.put_serial(gpa, i + 1, i)) == .inserted);
            }
            try tbl.prepare_atomic(gpa, 512);
            try CompactGuard.run(&tbl, prefill, n);

            inline for (.{ false, true }) |direct_mode| {
                dst_yield.init_run(seed ^ (n * (if (direct_mode) 53 else 31)));
                const n_inits: u32 = if (direct_mode) 4096 else 1024;
                const max_v: u32 = if (direct_mode) 255 else 1000;
                var wt = (try CompactIdTable.init_for_inits(
                    gpa,
                    1,
                    !direct_mode,
                    max_v,
                    n_inits,
                )).?;
                defer wt.deinit(gpa);
                try wt.prepare_atomic(gpa, 1024);
                try CompactWin.run(&wt, n);
            }
        }
    }
}

test "dst: FpSet128 guard overflow, claiming visibility, and min-sid winner" {
    if (comptime is_free or !dst_yield.enabled) return;
    defer dst_yield.reset();
    const gpa = testing.allocator;
    const guard: usize = fpset_mod.max_general_workers * (128 + 1);
    for (seeds) |seed| {
        for ([_]usize{ 2, 4, 8 }) |n| {
            dst_yield.init_run(seed ^ n);
            var set = try FpSet128.init_mode(gpa, 8192, false);
            defer set.deinit(gpa);
            const prefill: u32 = @intCast(set.max_load() - guard - 320);
            var i: u32 = 0;
            while (i < prefill) : (i += 1) {
                try testing.expect((try set.put(gpa, test_fp(i + 1), 0)) == null);
            }
            try set.prepare_atomic(gpa, 512);
            try FpGuard.run(&set, prefill, n);

            dst_yield.init_run(seed ^ (n * 43));
            var ws = try FpSet128.init_mode(gpa, 8192, false);
            defer ws.deinit(gpa);
            try ws.prepare_atomic(gpa, 1024);
            try FpWin.run(&ws, n);
        }
    }
}

// ---- 4. GeneralWorkerPool (WorkerPoolChaseLev.tla: gate + next_chunk dispatch) ----
// Note: general_bfs_pool.zig uses SpinBarrier + next_chunk.fetchAdd, not a Chase-Lev deque.

const ChunkCtx = struct {
    tid: u32,
    num_chunks: u32,
    next_chunk: *std.atomic.Value(u32),
    counts: []std.atomic.Value(u32),
};

fn chunk_dispatch_worker(ctx: ChunkCtx) void {
    assert(ctx.num_chunks == ctx.counts.len);
    assert(ctx.num_chunks > 0);
    dst_yield.init_thread(ctx.tid + 1);
    while (true) {
        dst_yield.yield_point(.pool_before_chunk_fetch);
        const cid = ctx.next_chunk.fetchAdd(1, .monotonic);
        if (cid >= ctx.num_chunks) break;
        _ = ctx.counts[cid].fetchAdd(1, .acq_rel);
    }
}

const GateCancelCtx = struct {
    tid: u32,
    gate: *std.atomic.Value(ThreadGate),
    ran_active: *std.atomic.Value(u32),
};

fn gate_cancel_worker(ctx: GateCancelCtx) void {
    assert(ctx.tid > 0);
    assert(ctx.tid <= max_workers);
    dst_yield.init_thread(ctx.tid);
    while (ctx.gate.load(.acquire) == .pending) std.atomic.spinLoopHint();
    dst_yield.yield_point(.pool_worker_after_gate);
    if (ctx.gate.load(.acquire) == .cancelled) return;
    _ = ctx.ran_active.fetchAdd(1, .acq_rel);
}

fn run_pool_dispatch_case(seed: u64, n_threads: usize) !void {
    assert(n_threads >= 2);
    assert(n_threads <= max_workers);
    const num_chunks: usize = 256;
    dst_yield.init_run(seed);
    var next_chunk: std.atomic.Value(u32) = .init(0);
    var counts: [num_chunks]std.atomic.Value(u32) = @splat(.init(0));
    var threads: [max_workers]std.Thread = undefined;
    for (0..n_threads) |t| {
        threads[t] = try std.Thread.spawn(.{}, chunk_dispatch_worker, .{ChunkCtx{
            .tid = @intCast(t),
            .num_chunks = num_chunks,
            .next_chunk = &next_chunk,
            .counts = &counts,
        }});
    }
    for (threads[0..n_threads]) |*th_h| th_h.join();
    for (counts) |c| try testing.expectEqual(@as(u32, 1), c.load(.seq_cst));

    var gate: std.atomic.Value(ThreadGate) = .init(.pending);
    var ran_active: std.atomic.Value(u32) = .init(0);
    for (0..n_threads) |t| {
        threads[t] = try std.Thread.spawn(.{}, gate_cancel_worker, .{GateCancelCtx{
            .tid = @intCast(t + 1),
            .gate = &gate,
            .ran_active = &ran_active,
        }});
    }
    dst_yield.yield_point(.pool_before_gate_cancel);
    gate.store(.cancelled, .release);
    for (threads[0..n_threads]) |*th_h| th_h.join();
    try testing.expectEqual(@as(u32, 0), ran_active.load(.seq_cst));
    try require_active_hooks(false);
}

test "dst: GeneralWorkerPool gate cancel, chunk dispatch, and parallel BFS parity" {
    if (comptime is_free or !dst_yield.enabled) return;
    defer dst_yield.reset();
    for (seeds) |seed| {
        for ([_]usize{ 2, 4, 8 }) |n| try run_pool_dispatch_case(seed ^ n, n);
    }
    var m: th.Model = undefined;
    try th.open_model(
        &m,
        th.parallel_wide_spec,
        "INIT Init\nNEXT Next\nINVARIANT InvOk\nCHECK_DEADLOCK FALSE\n",
    );
    defer m.deinit();
    var r1 = try m.check(.{ .workers = 1 });
    defer r1.deinit(testing.allocator);
    for (seeds[0..2]) |seed| {
        dst_yield.init_run(seed);
        var rw = try th.run_checker(&m, .{ .workers = 4 }, 4);
        defer rw.deinit(testing.allocator);
        try th.expect_results_exact(&r1, &rw);
        try require_active_hooks(false);
    }
    _ = pool_mod.GeneralWorkerPool;
}

// ---- 5. PortfolioCoord (proofs/tla/PortfolioCoord.tla) ----

const RacerKind = enum { hunter, bfs, ic3, ic3_bad_cov, ic3_err };

const CoordRacerCtx = struct {
    tid: u32,
    kind: RacerKind,
    has_bug: bool,
    coord: *RaceCoord,
    claims: *std.atomic.Value(u32),
};

fn coord_racer(ctx: CoordRacerCtx) void {
    assert(ctx.tid > 0);
    assert(ctx.tid <= max_workers);
    dst_yield.init_thread(ctx.tid);
    const gpa = testing.allocator;
    var res: types.CheckResult = .{};
    const won = switch (ctx.kind) {
        .hunter => blk: {
            res.status = .invariant;
            break :blk ctx.coord.try_claim_bug(gpa, .hunter_walk, ctx.tid, &res);
        },
        .bfs => blk: {
            res.status = if (ctx.has_bug) .invariant else .ok;
            break :blk ctx.coord.try_claim_bfs(gpa, &res);
        },
        .ic3 => blk: {
            res.status = if (ctx.has_bug) .invariant else .ok;
            res.symbolic_proved = !ctx.has_bug;
            const cov: coord_mod.WorkerCoverage = .{ .invariants = !ctx.has_bug };
            break :blk ctx.coord.try_claim_ic3(gpa, &res, cov);
        },
        .ic3_bad_cov => blk: {
            res.status = .ok;
            res.symbolic_proved = true;
            break :blk ctx.coord.try_claim_ic3(gpa, &res, .{});
        },
        .ic3_err => blk: {
            res.status = .runtime_error;
            break :blk ctx.coord.try_claim_ic3(gpa, &res, .{});
        },
    };
    if (won) _ = ctx.claims.fetchAdd(1, .acq_rel);
}

fn check_coord_post(coord: *const RaceCoord, stop_bfs: bool, claims: u32) !void {
    assert(claims <= 1);
    assert(coord.done.load(.seq_cst) <= @backingInt(RaceState.ic3_done));
    const st: RaceState = @fromBackingInt(@intCast(coord.done.load(.seq_cst)));
    try testing.expectEqual(@as(u32, 1), claims);
    switch (st) {
        .running => unreachable,
        .hunter_bug => {
            try testing.expectEqual(pt.WinnerKind.hunter_walk, coord.winner);
            try testing.expect(stop_bfs);
        },
        .bfs_done => try testing.expectEqual(pt.WinnerKind.bfs, coord.winner),
        .ic3_done => {
            try testing.expectEqual(pt.WinnerKind.ic3, coord.winner);
            try testing.expect(stop_bfs);
            if (coord.winner_result.?.status == .ok) {
                try testing.expect(coord.winner_result.?.symbolic_proved);
            }
            try testing.expect(coord.winner_result.?.status != .runtime_error);
        },
    }
}

fn run_coord_case(seed: u64, has_bug: bool) !u64 {
    dst_yield.init_run(seed);
    assert(dst_yield.enabled);
    var stop_bfs = false;
    var coord: RaceCoord = .{
        .stop_bfs = &stop_bfs,
        .manifest = .{ .invariants = true },
    };
    assert(coord.manifest.invariants);
    defer if (coord.winner_result) |*wr| wr.deinit(testing.allocator);
    var claims: std.atomic.Value(u32) = .init(0);
    const kinds = if (has_bug)
        [_]RacerKind{ .hunter, .bfs, .ic3, .ic3_bad_cov, .ic3_err }
    else
        [_]RacerKind{ .bfs, .ic3, .ic3_bad_cov, .ic3_err, .ic3_err };
    var threads: [kinds.len]std.Thread = undefined;
    for (kinds, 0..) |kind, i| {
        threads[i] = try std.Thread.spawn(.{}, coord_racer, .{CoordRacerCtx{
            .tid = @intCast(i + 1),
            .kind = kind,
            .has_bug = has_bug,
            .coord = &coord,
            .claims = &claims,
        }});
    }
    for (&threads) |*t| t.join();
    try check_coord_post(&coord, @atomicLoad(bool, &stop_bfs, .acquire), claims.load(.seq_cst));
    return dst_yield.stats().yields;
}

test "dst: PortfolioCoord single winner, cancellation, and coverage soundness" {
    if (comptime is_free or !dst_yield.enabled) return;
    defer dst_yield.reset();
    var total_yields: u64 = 0;
    for (seeds) |seed| {
        var rep: u32 = 0;
        while (rep < 8) : (rep += 1) {
            total_yields += try run_coord_case(seed +% rep, true);
            total_yields += try run_coord_case(seed +% rep +% 100, false);
        }
    }
    try testing.expect(total_yields > 0);
    var ext_stop = true;
    var ext_coord: RaceCoord = .{ .stop_bfs = &ext_stop };
    var res: types.CheckResult = .{ .status = .ok };
    try testing.expect(!ext_coord.try_claim_bfs(testing.allocator, &res));
    try testing.expect(!ext_coord.is_done());
}
