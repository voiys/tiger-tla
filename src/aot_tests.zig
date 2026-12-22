//! Unit tests for `aot.zig` and `aot_frontier_bag.zig`.
const std = @import("std");
const assert = std.debug.assert;
const aot = @import("aot.zig");
const bag = @import("aot_frontier_bag.zig");
const gpu_ir = @import("gpu_ir.zig");
const gpu_jit_a64 = @import("gpu_jit_a64.zig");
const gpu_jit_x64 = @import("gpu_jit_x64.zig");

const testing = std.testing;
const Shared = aot.Shared;
const Worker = aot.Worker;
const Library = aot.Library;
const Engine = aot.Engine;

const MockLib = struct {
    var rehash_slots: std.atomic.Value(u64) = .init(0);

    fn work(sh: *Shared, w: *Worker) callconv(.c) c_int {
        assert(sh.tab_mask > 0);
        assert(w.worker_id < aot.workers_max);
        return aot.status_done;
    }

    fn seed(sh: *Shared, w: *Worker, _: [*]const u64, _: u64, _: u64) callconv(.c) c_int {
        assert(sh.tab_mask > 0);
        assert(w.worker_id < aot.workers_max);
        return aot.status_done;
    }

    fn rehash(sh: *Shared, _: [*]const u64, lo: u64, hi: u64) callconv(.c) c_int {
        assert(sh.tab_mask > 0);
        assert(lo <= hi);
        _ = rehash_slots.fetchAdd(hi - lo, .monotonic);
        return 0;
    }

    fn lib(lanes: u32) Library {
        return .{ .work = work, .seed = seed, .rehash = rehash, .lanes = lanes };
    }
};

test "aot outdegree statistics follow the general-tier histogram rule" {
    var hist: [aot.deg_cap]u64 = @splat(0);
    hist[0] = 10;
    hist[1] = 80;
    hist[3] = 9;
    hist[7] = 1;
    const s = aot.outdegree_stats(&hist, 100, 80 + 27 + 7);
    try testing.expectEqual(@as(u32, 0), s.min);
    try testing.expectEqual(@as(u32, 7), s.max);
    try testing.expectEqual(@as(u32, 3), s.p95);
    try testing.expectEqual(@as(u32, 1), s.avg);
    const empty = aot.outdegree_stats(&hist, 0, 0);
    try testing.expectEqual(@as(u32, 0), empty.max);
}

test "aot table sizing, 62.5% load factor, byte-capped growth, and seg_cap invariant" {
    const s1 = aot.table_slots(1, 0);
    const s4 = aot.table_slots(4, 1000);
    try testing.expect(std.math.isPowerOfTwo(s1) and s1 >= 1 << 16);
    try testing.expect(s4 >= @as(u64, 1) << 16);
    try testing.expectEqual(@as(u64, 1 << 16), aot.table_slots(4, 1000));
    try testing.expect(aot.table_slots(16, 1000) >= 16 * aot.reserve_block * 2);
    try testing.expect(aot.table_slots(1, 1 << 20) >= 4 << 20);
    try testing.expectEqual(@as(u64, 32768), aot.grow_limit(1 << 16, 1));
    try testing.expectEqual(@as(u64, 10485760), aot.grow_limit(1 << 24, 1));
    try testing.expectEqual(@as(u64, 10485760), aot.grow_limit(1 << 24, 2));
    try testing.expectEqual(@as(u64, 4), aot.grow_factor(8 * 1024 * 1024));
    try testing.expectEqual(@as(u64, 2), aot.grow_factor(16 * 1024 * 1024));
    try testing.expectEqual(@as(u64, 2), aot.grow_factor(256 * 1024 * 1024));
    try testing.expect(std.math.isPowerOfTwo(aot.seg_cap));
    try testing.expect(aot.seg_cap >= aot.max_fresh * 2);
}

test "aot zero-copy gather splices segments and recycles across levels" {
    const lib = MockLib.lib(2);
    var eng: Engine = undefined;
    try eng.init(testing.allocator, &lib, 2, false, 2);
    defer eng.deinit();
    try eng.ensure_worker_seg(0);
    try eng.ensure_worker_seg(1);
    const seg0_ptr = eng.ws[0].out;
    const seg1_ptr = eng.ws[1].out;
    eng.ws[0].out[0] = 11;
    eng.ws[0].out[1] = 22;
    eng.ws[0].out_len = 1;
    eng.ws[1].out[0] = 33;
    eng.ws[1].out[1] = 44;
    eng.ws[1].out_len = 1;
    const f1 = try eng.gather();
    try testing.expectEqual(seg0_ptr, f1.ptr);
    try testing.expectEqual(@as(usize, 2), f1.len);
    try testing.expectEqual(@as(usize, 2), eng.bags.curr_segs.items.len);
    try testing.expectEqual(seg0_ptr, eng.bags.seg_ptrs.items[0]);
    try testing.expectEqual(seg1_ptr, eng.bags.seg_ptrs.items[1]);
    try testing.expectEqual(@as(u64, 0), eng.ws[0].out_len);
    try testing.expectEqual(@as(u64, 0), eng.ws[1].out_cap);
    // Empty gather recycles both segments into the free pool.
    const f2 = try eng.gather();
    try testing.expectEqual(@as(usize, 0), f2.len);
    try testing.expectEqual(2 * bag.seg_bytes(2), eng.bags.free_pool_bytes());
    try eng.ensure_worker_seg(0);
    try testing.expect(eng.ws[0].out == seg0_ptr or eng.ws[0].out == seg1_ptr);
    try testing.expectEqual(bag.seg_bytes(2), eng.bags.free_pool_bytes());
}

test "aot lazy worker seg reservation and streaming 8 MiB chunked rehash" {
    const lib = MockLib.lib(4);
    var eng: Engine = undefined;
    try eng.init(testing.allocator, &lib, 4, false, 1);
    defer eng.deinit();
    const tiny_front = [_]u64{ 1, 0, 0, 0 };
    try eng.bags.load_flat(&tiny_front);
    try eng.bags.build_morsels(1);
    const active = eng.active_workers(1);
    try testing.expectEqual(@as(usize, 1), active);
    try eng.prepare_round(active);
    try testing.expect(eng.bags.active_segs[0] != null);
    for (eng.bags.active_segs[1..]) |s| try testing.expect(s == null);
    MockLib.rehash_slots.store(0, .monotonic);
    const s0 = eng.slots();
    try eng.grow();
    try testing.expectEqual(s0, MockLib.rehash_slots.load(.monotonic));
    try testing.expectEqual(s0 * 4, eng.slots());
    try testing.expectEqual(aot.grow_limit(eng.slots(), eng.lanes), eng.shared.grow_at);
    MockLib.rehash_slots.store(0, .monotonic);
    const s1 = eng.slots();
    try eng.grow();
    try testing.expectEqual(s1, MockLib.rehash_slots.load(.monotonic));
    try testing.expectEqual(s1 * 4, eng.slots());
    const s2 = eng.slots();
    try eng.grow();
    try testing.expectEqual(s2 * 2, eng.slots());
}

test "aot parallel morsel seed parity, rollover, and smallest failing index determinism" {
    const gpa = testing.allocator;
    const n_inits: usize = aot.seg_cap + 1808;
    const inits = try gpa.alloc(gpu_ir.WordVal, n_inits);
    defer gpa.free(inits);
    for (inits, 0..) |*s, i| s.* = .{ @intCast(i + 1), 0, 0, 0, 0, 0, 0, 0 };

    const ParitySeed = struct {
        var seen: []std.atomic.Value(u32) = &.{};
        var fail_idx_a: u64 = std.math.maxInt(u64);
        var fail_idx_b: u64 = std.math.maxInt(u64);
        var fail_idx_c: u64 = std.math.maxInt(u64);
        var late_failed: std.atomic.Value(u32) = .init(0);

        fn seed_ok(
            sh: *Shared,
            w: *Worker,
            states: [*]const u64,
            n: u64,
            stride: u64,
        ) callconv(.c) c_int {
            const single = sh.single_worker != 0;
            const morsel = sh.chunk;
            var lo: u64 = if (single) 0 else @as(u64, w.worker_id) * morsel;
            while (lo < n) {
                const hi = if (single) n else @min(lo + morsel, n);
                var i: u64 = lo;
                while (i < hi) : (i += 1) {
                    const v = states[@intCast(i * stride)];
                    if (w.out_len >= w.out_cap) {
                        const rf = sh.roll_out orelse return aot.status_out_full;
                        const rr = rf(sh, w);
                        if (rr != 0) return rr;
                    }
                    w.out[@intCast(w.out_len)] = v;
                    w.out_len += 1;
                    w.generated += 1;
                    w.distinct += 1;
                    _ = seen[@intCast(v - 1)].fetchAdd(1, .monotonic);
                }
                if (single) break;
                lo = @atomicRmw(u64, sh.cursor, .Add, morsel, .acq_rel);
            }
            w.status = aot.status_done;
            return 0;
        }

        fn seed_fail(
            sh: *Shared,
            w: *Worker,
            states: [*]const u64,
            n: u64,
            stride: u64,
        ) callconv(.c) c_int {
            _ = states;
            assert(stride == 8);
            const single = sh.single_worker != 0;
            const morsel = sh.chunk;
            const mp = sh.seed_min_fail;
            var lo: u64 = if (single) 0 else @as(u64, w.worker_id) * morsel;
            while (lo < n) {
                if (!single and mp != null and lo >= @atomicLoad(u64, mp.?, .acquire)) break;
                const hi = if (single) n else @min(lo + morsel, n);
                var i: u64 = lo;
                while (i < hi) : (i += 1) {
                    if (!single and i == fail_idx_a) {
                        var spins: usize = 0;
                        const lim: usize = 1_000_000;
                        while (late_failed.load(.acquire) == 0 and spins < lim) : (spins += 1) {
                            std.atomic.spinLoopHint();
                        }
                    }
                    if (!single and ((i - lo) & 63) == 0 and mp != null and
                        i >= @atomicLoad(u64, mp.?, .acquire))
                    {
                        w.status = aot.status_done;
                        return 0;
                    }
                    const rc: c_int = if (i == fail_idx_a) blk: {
                        w.viol_kind = aot.viol_invariant;
                        break :blk aot.status_violation;
                    } else if (i == fail_idx_b) blk: {
                        w.viol_kind = aot.viol_deadlock;
                        break :blk aot.status_violation;
                    } else if (i == fail_idx_c) blk: {
                        break :blk aot.status_bail;
                    } else 0;
                    if (rc != 0) {
                        w.seed_fail_idx = i;
                        if (!single and mp != null) _ = @atomicRmw(u64, mp.?, .Min, i, .acq_rel);
                        if (i == fail_idx_c) late_failed.store(1, .release);
                        w.status = @intCast(rc);
                        return rc;
                    }
                    w.generated += 1;
                    w.distinct += 1;
                }
                if (single) break;
                lo = @atomicRmw(u64, sh.cursor, .Add, morsel, .acq_rel);
            }
            w.status = aot.status_done;
            return 0;
        }
    };

    const seen_buf = try gpa.alloc(std.atomic.Value(u32), n_inits);
    defer gpa.free(seen_buf);
    for (seen_buf) |*s| s.* = .init(0);
    ParitySeed.seen = seen_buf;

    // 1w rolls over (n_inits > seg_cap) across 2 segments.
    const lib1: Library = .{
        .work = MockLib.work,
        .seed = ParitySeed.seed_ok,
        .rehash = MockLib.rehash,
        .lanes = 1,
    };
    var eng1: Engine = undefined;
    try eng1.init(gpa, &lib1, 1, false, n_inits);
    defer eng1.deinit();
    try testing.expect((try eng1.seed(inits)) == .ok);
    try testing.expect((try eng1.gather()).len > 0);
    try testing.expectEqual(@as(usize, 2), eng1.bags.curr_segs.items.len);
    try testing.expectEqual(@as(u64, n_inits), eng1.bags.curr_bag.len);
    for (seen_buf) |*s| {
        try testing.expectEqual(@as(u32, 1), s.load(.monotonic));
        s.* = .init(0);
    }

    // 4w parity: exact same total distinct/generated and every index seeded once.
    var eng4: Engine = undefined;
    try eng4.init(gpa, &lib1, 4, false, n_inits);
    defer eng4.deinit();
    try testing.expect((try eng4.seed(inits)) == .ok);
    var gen4: u64 = 0;
    for (eng4.ws) |w| gen4 += w.generated;
    try testing.expectEqual(@as(u64, n_inits), gen4);
    try testing.expect((try eng4.gather()).len > 0);
    try testing.expectEqual(@as(u64, n_inits), eng4.bags.curr_bag.len);
    for (seen_buf) |*s| try testing.expectEqual(@as(u32, 1), s.load(.monotonic));

    // Smallest failing index wins even when index 7000 fails before index 1234.
    const lib_fail: Library = .{
        .work = MockLib.work,
        .seed = ParitySeed.seed_fail,
        .rehash = MockLib.rehash,
        .lanes = 1,
    };
    ParitySeed.fail_idx_a = 1234;
    ParitySeed.fail_idx_b = 3100;
    ParitySeed.fail_idx_c = 7000;
    ParitySeed.late_failed.store(0, .release);
    var ef1: Engine = undefined;
    try ef1.init(gpa, &lib_fail, 1, false, n_inits);
    defer ef1.deinit();
    const r1 = try ef1.seed(inits);
    var ef4: Engine = undefined;
    try ef4.init(gpa, &lib_fail, 4, false, n_inits);
    defer ef4.deinit();
    const r4 = try ef4.seed(inits);
    try testing.expect(r1 == .declined and r4 == .declined);
    try testing.expectEqualStrings(r1.declined, r4.declined);
    try testing.expect(std.mem.indexOf(u8, r4.declined, "invariant violation") != null);
}

test "aot mid-morsel status_grow zero-copy leftovers expand every state exactly once" {
    const gpa = testing.allocator;
    const total: usize = aot.seg_cap + 1234;
    const GrowMock = struct {
        var expanded: []std.atomic.Value(u32) = &.{};
        var grow_once: std.atomic.Value(u32) = .init(0);

        fn work(sh: *Shared, w: *Worker) callconv(.c) c_int {
            const morsels = sh.morsels.?;
            const segs = sh.segs.?;
            while (true) {
                const mid = @atomicRmw(u64, sh.cursor, .Add, 1, .monotonic);
                if (mid >= sh.morsel_count) {
                    w.status = aot.status_done;
                    return aot.status_done;
                }
                const m = morsels[@intCast(mid)];
                const seg_ptr = segs[m.seg_id];
                var i: u32 = m.lo;
                while (i < m.hi) : (i += 1) {
                    if (i == m.lo + 5 and grow_once.fetchAdd(1, .acq_rel) < 2) {
                        w.left_seg = m.seg_id;
                        w.left_lo = i;
                        w.left_hi = m.hi;
                        w.status = aot.status_grow;
                        return aot.status_grow;
                    }
                    const id = seg_ptr[i];
                    if (w.out_len >= w.out_cap) {
                        if (sh.roll_out.?(sh, w) != 0) return aot.status_bail;
                    }
                    w.out[@intCast(w.out_len)] = id;
                    w.out_len += 1;
                    _ = expanded[@intCast(id)].fetchAdd(1, .monotonic);
                }
            }
        }
    };

    const exp_buf = try gpa.alloc(std.atomic.Value(u32), total);
    defer gpa.free(exp_buf);
    for (exp_buf) |*e| e.* = .init(0);
    GrowMock.expanded = exp_buf;
    GrowMock.grow_once.store(0, .release);

    const flat = try gpa.alloc(u64, total);
    defer gpa.free(flat);
    for (flat, 0..) |*v, i| v.* = @intCast(i);

    const lib: Library = .{
        .work = GrowMock.work,
        .seed = MockLib.seed,
        .rehash = MockLib.rehash,
        .lanes = 1,
    };
    var eng: Engine = undefined;
    try eng.init(gpa, &lib, 4, false, total);
    defer eng.deinit();
    try eng.bags.load_flat(flat);
    const seg0_before = eng.bags.seg_ptrs.items[0];
    const seg1_before = eng.bags.seg_ptrs.items[1];
    try testing.expect((try eng.run_bag_level()) == .ok);
    try testing.expectEqual(seg0_before, eng.bags.seg_ptrs.items[0]);
    try testing.expectEqual(seg1_before, eng.bags.seg_ptrs.items[1]);
    for (exp_buf) |*e| try testing.expectEqual(@as(u32, 1), e.load(.monotonic));
    try testing.expect((try eng.gather()).len > 0);
    try testing.expectEqual(@as(u64, total), eng.bags.curr_bag.len);
}

test "aot free pool obeys free_pool_max_bytes cap and roll_out OOM propagates without leaks" {
    const seg_n = (bag.free_pool_max_bytes / bag.seg_bytes(8)) + 8;
    var pool = try bag.BagPool.init(testing.allocator, 1, 8);
    defer pool.deinit();
    for (0..seg_n) |_| {
        const s = try pool.roll_worker_out(0, 0);
        s.data[0] = 1;
        try testing.expect(pool.seal_worker(0, 1));
    }
    try testing.expectEqual(@as(u64, seg_n), try pool.splice_out_bags());
    pool.recycle_curr();
    try testing.expect(pool.free_pool_bytes() <= bag.free_pool_max_bytes);

    // Trigger OOM inside roll_out_cb during Engine.seed and verify clean error + zero leak.
    var fail_alloc = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 10_000 });
    const fa = fail_alloc.allocator();
    const OomSeed = struct {
        var fail_ptr: *testing.FailingAllocator = undefined;
        fn seed(sh: *Shared, w: *Worker, _: [*]const u64, _: u64, _: u64) callconv(.c) c_int {
            fail_ptr.fail_index = fail_ptr.alloc_index;
            w.out_len = 1;
            return sh.roll_out.?(sh, w);
        }
    };
    OomSeed.fail_ptr = &fail_alloc;
    const lib: Library = .{
        .work = MockLib.work,
        .seed = OomSeed.seed,
        .rehash = MockLib.rehash,
        .lanes = 1,
    };
    var eng: Engine = undefined;
    try eng.init(fa, &lib, 1, false, 4);
    defer eng.deinit();
    const one = [_]gpu_ir.WordVal{.{ 1, 0, 0, 0, 0, 0, 0, 0 }};
    try testing.expectError(error.OutOfMemory, eng.seed(&one));
}

test "aot roll_out_cb returns status_out_full when roll_ctx is null" {
    var tab: [16]u64 = @splat(0);
    var reserved: u64 = 0;
    var stop: u32 = 0;
    var cursor: u64 = 0;
    var sh: Shared = .{
        .tab = &tab,
        .tab_mask = 15,
        .grow_at = 8,
        .reserved = &reserved,
        .stop = &stop,
        .front = &tab,
        .front_len = 0,
        .cursor = &cursor,
        .chunk = 1,
        .roll_ctx = null,
        .roll_out = aot.roll_out_cb,
    };
    var w: Worker = std.mem.zeroes(Worker);
    w.sh = &sh;
    try testing.expectEqual(aot.status_out_full, aot.roll_out_cb(&sh, &w));
}

test "aot declines options it does not reproduce" {
    try testing.expect(aot.options_decline(.{}) == null);
    try testing.expect(aot.options_decline(.{ .simulate = true }) != null);
    try testing.expect(aot.options_decline(.{ .tier_mode = .force_general }) != null);
    try testing.expect(aot.options_decline(.{ .por = true }) != null);
}

fn expect_jit_decline(io: std.Io, tla: []const u8, cfg_text: []const u8, needle: []const u8) !void {
    assert(needle.len > 0);
    assert(tla.len > 0);
    assert(cfg_text.len > 0);
    const gpa = testing.allocator;
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, io, tla, cfg_text);
    defer loaded.deinit(gpa);
    const out = try aot.try_run_jit(gpa, &loaded.env, .{ .workers = 2 });
    try testing.expect(out == .declined);
    if (std.mem.indexOf(u8, out.declined, needle) == null) {
        std.debug.print("decline reason '{s}' lacks '{s}'\n", .{ out.declined, needle });
        return error.TestUnexpectedResult;
    }
}

const test_diehard_tla =
    \\---- MODULE S ----
    \\EXTENDS Naturals
    \\VARIABLES small, big
    \\TypeOK == small \in 0..3 /\ big \in 0..5
    \\Init == small = 0 /\ big = 0
    \\FillSmall == small' = 3 /\ big' = big
    \\FillBig == big' = 5 /\ small' = small
    \\EmptySmall == small' = 0 /\ big' = big
    \\EmptyBig == big' = 0 /\ small' = small
    \\SmallToBig == IF big + small <= 5 THEN /\ big' = big + small /\ small' = 0
    \\              ELSE /\ big' = 5 /\ small' = small - (5 - big)
    \\BigToSmall == IF small + big <= 3 THEN /\ small' = small + big /\ big' = 0
    \\              ELSE /\ small' = 3 /\ big' = big - (3 - small)
    \\Next == FillSmall \/ FillBig \/ EmptySmall \/ EmptyBig \/ SmallToBig \/ BigToSmall
    \\NotSolved == big /= 4
    \\====
;
const test_diehard_cfg = "INIT Init\nNEXT Next\nINVARIANTS TypeOK NotSolved\n";

const test_deadlock_tla =
    \\---- MODULE S ----
    \\EXTENDS Naturals
    \\VARIABLE x
    \\TypeOK == x \in 0..3
    \\Init == x = 0
    \\Next == x < 3 /\ x' = x + 1
    \\====
;
const test_deadlock_cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";

const test_live_tla =
    \\---- MODULE S ----
    \\EXTENDS Naturals
    \\VARIABLE x
    \\TypeOK == x \in 0..2
    \\Init == x = 0
    \\Next == x' = (x + 1) % 3
    \\Spec == Init /\ [][Next]_x
    \\Never == <>(x = 7)
    \\====
;
const test_live_cfg = "SPECIFICATION Spec\nINVARIANT TypeOK\nPROPERTY Never\n";

test "jit: violations and liveness decline to the default engine" {
    if (comptime !(gpu_jit_a64.supported or gpu_jit_x64.supported)) return error.SkipZigTest;
    const io = testing.io;
    try expect_jit_decline(io, test_diehard_tla, test_diehard_cfg, "invariant violation");
    try expect_jit_decline(io, test_deadlock_tla, test_deadlock_cfg, "deadlock");
    try expect_jit_decline(io, test_live_tla, test_live_cfg, "temporal");
}

test "t436-1a: parallel seed matches 1w on duplicate and symmetric init states" {
    if (comptime !(gpu_jit_a64.supported or gpu_jit_x64.supported)) return error.SkipZigTest;
    const gpa = testing.allocator;
    const io = testing.io;

    const dup_tla =
        \\---- MODULE DupInit ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\TypeOK == x \in 0..4095
        \\Init == (x \in 0..255) \/ (x = 100) \/ (x \in 256..4095)
        \\Next == x' = x
        \\Inv == (x /= 100) /\ (x = 200 => (1 \div (x - 200) = 0))
        \\====
    ;
    var dup_env: gpu_ir.LoadedEnv = undefined;
    try dup_env.load_buffers(
        gpa,
        io,
        dup_tla,
        "INIT Init\nNEXT Next\nINVARIANT TypeOK\nINVARIANT Inv\n",
    );
    defer dup_env.deinit(gpa);
    for (0..5) |_| {
        for ([_]u32{ 1, 4 }) |workers| {
            const out = try aot.try_run_jit(gpa, &dup_env.env, .{ .workers = workers });
            try testing.expect(out == .declined);
            try testing.expect(std.mem.indexOf(u8, out.declined, "invariant violation") != null);
        }
    }

    const sym_cfg =
        "INIT Init\nNEXT Next\nSYMMETRY Sym\nINVARIANT TypeOK\nINVARIANT Bad\n" ++
        "CONSTANTS P = {p1, p2}\np1 = p1\np2 = p2\n";
    const sym_fmt =
        \\---- MODULE {s} ----
        \\EXTENDS Naturals, TLC
        \\CONSTANTS P, p1, p2
        \\VARIABLES y, p
        \\TypeOK == y \in 0..2500 /\ p \in P
        \\Sym == Permutations(P)
        \\Init == \/ (y \in 0..255 /\ p = p1)
        \\        \/ (y = 250 /\ p = p2)
        \\        \/ (y \in 256..2500 /\ p \in P)
        \\Next == UNCHANGED <<y, p>>
        \\Bad == ~(p = {s} /\ y = 250)
        \\====
    ;
    const sym_a_tla = try std.fmt.allocPrint(gpa, sym_fmt, .{ "SymInitA", "p1" });
    defer gpa.free(sym_a_tla);
    var sym_a: gpu_ir.LoadedEnv = undefined;
    try sym_a.load_buffers(gpa, io, sym_a_tla, sym_cfg);
    defer sym_a.deinit(gpa);
    for (0..5) |_| {
        for ([_]u32{ 1, 4 }) |workers| {
            const out = try aot.try_run_jit(gpa, &sym_a.env, .{ .workers = workers });
            try testing.expect(out == .declined);
            try testing.expect(std.mem.indexOf(u8, out.declined, "invariant violation") != null);
        }
    }

    const sym_b_tla = try std.fmt.allocPrint(gpa, sym_fmt, .{ "SymInitB", "p2" });
    defer gpa.free(sym_b_tla);
    var sym_b: gpu_ir.LoadedEnv = undefined;
    try sym_b.load_buffers(gpa, io, sym_b_tla, sym_cfg);
    defer sym_b.deinit(gpa);
    const out1 = try aot.try_run_jit(gpa, &sym_b.env, .{ .workers = 1 });
    const out4 = try aot.try_run_jit(gpa, &sym_b.env, .{ .workers = 4 });
    try testing.expect(out1 == .checked and out4 == .checked);
    try testing.expectEqual(out1.checked.status, out4.checked.status);
    try testing.expectEqual(out1.checked.distinct, out4.checked.distinct);
    try testing.expectEqual(out1.checked.generated, out4.checked.generated);
}

test "t436-1a: ensure_worker_seg clears out_len and out_cap on OOM" {
    var fail_alloc = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 10_000 });
    const fa = fail_alloc.allocator();
    const lib = MockLib.lib(1);
    var eng: Engine = undefined;
    try eng.init(fa, &lib, 1, false, 4);
    defer eng.deinit();
    try eng.ensure_worker_seg(0);
    eng.ws[0].out_len = bag.seg_cap - aot.max_fresh + 1;
    fail_alloc.fail_index = fail_alloc.alloc_index;
    try testing.expectError(error.OutOfMemory, eng.ensure_worker_seg(0));
    try testing.expectEqual(@as(u64, 0), eng.ws[0].out_len);
    try testing.expectEqual(@as(u64, 0), eng.ws[0].out_cap);
}
