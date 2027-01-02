//! Regression tests for Wave 2C Lane 1 (T1618, T1619, T1626, T1627, T1629, T1658, T1671).
const std = @import("std");
const assert = std.debug.assert;
const testing = std.testing;
const fast_fpset_mod = @import("general_bfs_fast_fpset.zig");
const fpset_mod = @import("general_bfs_fpset.zig");
const gb_common = @import("general_bfs_common.zig");
const gb_par_ovf = @import("general_bfs_par_overflow.zig");
const gb_pool = @import("general_bfs_pool.zig");
const gb_pure_con = @import("general_bfs_packed_pure_con.zig");
const gb_rej_cache = @import("general_bfs_rej_cache.zig");
const gb_stage_pages = @import("general_bfs_stage_pages.zig");
const plan = @import("plan.zig");
const th = @import("general_bfs_test_helpers.zig");
const types = @import("types.zig");
const value = @import("value.zig");

const Fp128 = value.Fp128;
const FpSet128 = fpset_mod.FpSet128;
const FastFpSet128 = fast_fpset_mod.FastFpSet128;
const StageSlot = gb_common.StageSlot;

fn colliding_fp(group_count: u64, seq: u64) Fp128 {
    assert(group_count > 0);
    assert(std.math.isPowerOfTwo(group_count));
    // All keys land on group 0 (fp.lo & (group_count - 1) == 0) with distinct tags/values.
    return .{
        .lo = (seq + 1) * group_count,
        .hi = ((seq *% 0x9E37_79B9_7F4A_7C15) ^ 0x517C_C1B7_2722_0A95) | 1,
    };
}

test "T1618: FpSet128 in-place undo preserves collided committed chains and buffers" {
    var set = try FpSet128.init_mode(testing.allocator, 1024, true);
    defer set.deinit(testing.allocator);
    const num_groups: u64 = set.groups.len;
    // Fill all 16 lanes of group 0 and spill 4 committed keys into group 1.
    for (0..20) |i| {
        const fp = colliding_fp(num_groups, i);
        try testing.expectEqual(@as(?u32, null), try set.put(testing.allocator, fp, @intCast(i)));
    }
    try set.prepare_atomic(testing.allocator, 8, 2);
    const groups_ptr = set.groups.ptr;
    const ids_ptr = set.ids.ptr;
    const owners_ptr = set.owner_sids.ptr;
    try testing.expect(set.provisional_epoch_open);
    var claimed: [8]u32 = undefined;
    var n_claimed: usize = 0;
    var local_ins: u32 = 0;
    for (20..28) |i| {
        const fp = colliding_fp(num_groups, i);
        const res = set.atomic_insert_level(fp, 0, 2, &local_ins);
        switch (res) {
            .inserted => |slot| {
                claimed[n_claimed] = slot;
                n_claimed += 1;
            },
            else => return error.TestUnexpectedResult,
        }
    }
    try testing.expectEqual(@as(usize, 8), n_claimed);
    set.undo_claimed_slots(claimed[0..n_claimed]);
    set.finish_undo_provisional();
    try testing.expect(!set.provisional_epoch_open);
    try testing.expectEqual(groups_ptr, set.groups.ptr);
    try testing.expectEqual(ids_ptr, set.ids.ptr);
    try testing.expectEqual(owners_ptr, set.owner_sids.ptr);
    try testing.expectEqual(@as(u32, 20), set.size);
    try testing.expectEqual(@as(u32, 20), set.atomic_size.load(.monotonic));
    for (0..20) |i| {
        try testing.expectEqual(@as(?u32, @intCast(i)), set.get(colliding_fp(num_groups, i)));
    }
    for (20..28) |i| {
        try testing.expectEqual(@as(?u32, null), set.get(colliding_fp(num_groups, i)));
    }
}

test "T1618: FpSet128 strip_uncommitted uses in-place SIMD path on open epoch" {
    var set = try FpSet128.init_mode(testing.allocator, 1024, true);
    defer set.deinit(testing.allocator);
    const num_groups: u64 = set.groups.len;
    for (0..18) |i| {
        try testing.expectEqual(
            @as(?u32, null),
            try set.put(testing.allocator, colliding_fp(num_groups, i), @intCast(i + 100)),
        );
    }
    try set.prepare_atomic(testing.allocator, 8, 2);
    const groups_ptr = set.groups.ptr;
    const owners_ptr = set.owner_sids.ptr;
    var local_ins: u32 = 0;
    for (18..26) |i| {
        _ = set.atomic_insert_level(colliding_fp(num_groups, i), 1, 2, &local_ins);
    }
    try set.strip_uncommitted(testing.allocator);
    try testing.expect(!set.provisional_epoch_open);
    try testing.expectEqual(groups_ptr, set.groups.ptr);
    try testing.expectEqual(owners_ptr, set.owner_sids.ptr);
    for (0..18) |i| {
        try testing.expectEqual(
            @as(?u32, @intCast(i + 100)),
            set.get(colliding_fp(num_groups, i)),
        );
    }
    for (18..26) |i| {
        try testing.expectEqual(@as(?u32, null), set.get(colliding_fp(num_groups, i)));
    }
}

test "T1618: packed record rollback matches serial across 1w 2w 4w" {
    const spec =
        \\---- MODULE RecordRollback ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\Init == x = 0 /\ y \in 0..7
        \\Next == (x < 4 /\ x' = x + 1 /\ y' \in 0..7) \/ (x = 4 /\ x' = 4 /\ y' = y)
        \\Safe == ~(x = 3 /\ y = 5)
        \\Live == <>(x = 4)
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Safe\nPROPERTY Live\n";
    var m: th.Model = undefined;
    try th.open_model(&m, spec, cfg);
    defer m.deinit();
    const Checker = @import("general_bfs.zig").Checker;
    var ck1 = try Checker.init(
        testing.allocator,
        &m.env,
        .{ .workers = 1, .check_deadlock = false },
        true,
        false,
        null,
    );
    defer ck1.deinit();
    ck1.allow_packed_record = true;
    var ref = try ck1.result(try ck1.run());
    defer ref.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, ref.status);
    for ([_]u32{ 2, 4 }) |w| {
        var ck = try Checker.init(
            testing.allocator,
            &m.env,
            .{ .workers = w, .check_deadlock = false },
            true,
            false,
            null,
        );
        defer ck.deinit();
        ck.allow_packed_record = true;
        ck.parallel_min_frontier = 2;
        var res = try ck.result(try ck.run());
        defer res.deinit(testing.allocator);
        try testing.expect(ck.packed_active);
        try testing.expect(ck.record);
        try th.expect_results_exact(&ref, &res);
    }
}

test "T1619: lazy paged stage remap bounds huge curr_entries and spills cleanly" {
    var curr_stage: std.ArrayList(StageSlot) = .empty;
    defer curr_stage.deinit(testing.allocator);
    var remap: value.EpochMap(u32, value.ValueId) = .{};
    defer remap.deinit(testing.allocator);
    const curr_entries: u32 = 4_000_000;
    const wcount: u32 = 4;
    const epoch: u32 = 1;
    const slots = [_]u32{ 0, 511, 512, 3_999_999 };
    for (slots, 0..) |sl, i| {
        try gb_stage_pages.put_paged(
            testing.allocator,
            &curr_stage,
            &remap,
            epoch,
            curr_entries,
            wcount,
            sl,
            @intCast(100 + i),
        );
    }
    for (slots, 0..) |sl, i| {
        const got = gb_stage_pages.resolve_paged(
            curr_stage.items,
            &remap,
            epoch,
            curr_entries,
            wcount,
            sl,
        );
        try testing.expectEqual(@as(value.ValueId, @intCast(100 + i)), got);
    }
    for ([_]u32{ 1, 510, 513, 3_999_998 }) |miss| {
        try testing.expectEqual(
            value.none,
            gb_stage_pages.resolve_paged(
                curr_stage.items,
                &remap,
                epoch,
                curr_entries,
                wcount,
                miss,
            ),
        );
    }
    const alloc_b = curr_stage.capacity * @sizeOf(StageSlot) + remap.allocated_bytes();
    try testing.expect(alloc_b < 256 * 1024);
    // Epoch bump invalidates prior entries in O(1).
    try testing.expectEqual(
        value.none,
        gb_stage_pages.resolve_paged(
            curr_stage.items,
            &remap,
            epoch + 1,
            curr_entries,
            wcount,
            3_999_999,
        ),
    );
}

fn expect_workers_match(
    m: *th.Model,
    want_status: types.CheckStatus,
    workers: []const u32,
    min_f: u32,
    expect_packed: ?bool,
) !void {
    assert(workers.len > 0);
    assert(min_f >= 1);
    var ref = try th.run_checker(m, .{ .workers = 1, .check_deadlock = false }, 0);
    defer ref.deinit(testing.allocator);
    try testing.expectEqual(want_status, ref.status);
    for (workers) |w| {
        var ck = try th.init_checker(m, .{ .workers = w, .check_deadlock = false });
        defer ck.deinit();
        ck.parallel_min_frontier = min_f;
        var res = try ck.result(try ck.run());
        defer res.deinit(testing.allocator);
        if (expect_packed) |ep| try testing.expectEqual(ep, ck.packed_active);
        try th.expect_results_exact(&ref, &res);
    }
}

test "T1619: unpacked parallel parity with shared nested structures" {
    const spec =
        \\---- MODULE UnpackedShared ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLES x, d, s
        \\Init == x \in 0..7 /\ d = 0 /\ s = <<1, 2>>
        \\Next ==
        \\  /\ d < 4
        \\  /\ d' = d + 1
        \\  /\ x' = (x + 1) % 8
        \\  /\ (s' = Append(s, x) \/ s' = <<s, x>>)
        \\====
    ;
    var m: th.Model = undefined;
    try th.open_model(&m, spec, "INIT Init\nNEXT Next\n");
    defer m.deinit();
    try expect_workers_match(&m, .ok, &.{4}, 2, false);
}

fn make_ovf_succ(ord: u32, fp: Fp128) gb_common.PackedPendingSucc {
    assert(ord < 1024);
    assert(fp.hi != 0 or fp.lo != 0);
    return .{
        .ordinal = ord,
        .ai = 0,
        .fp_slot = fpset_mod.no_parent,
        .row_start = 0,
        .has_local_leaf = false,
        .fp = fp,
        .acc = .zero,
    };
}

test "T1626: packed FIFO parallel overflow and special fp.lo<=1 keys match serial" {
    const spec =
        \\---- MODULE FifoOvf ----
        \\EXTENDS Naturals
        \\VARIABLES a, b
        \\Init == a = 0 /\ b = 0
        \\Next == a < 4 /\ a' = a + 1 /\ b' \in 0..9
        \\====
    ;
    var m: th.Model = undefined;
    try th.open_model(&m, spec, "INIT Init\nNEXT Next\n");
    defer m.deinit();
    var ck = try th.init_checker(&m, .{ .workers = 4, .check_deadlock = false });
    defer ck.deinit();
    _ = try ck.run();
    try testing.expect(ck.packed_active);
    try ck.ensure_fast_fps_mode(true);
    const pool = try gb_pool.GeneralWorkerPool.create(
        testing.allocator,
        &ck,
        2,
    );
    ck.worker_pool = pool;
    pool.fast_fps = &ck.fast_fps;
    try pool.level_set.prepare(testing.allocator, 4, true);
    const fp_ord = Fp128{ .lo = 0x1234_5678, .hi = 0x9999 };
    const fp_sp0 = Fp128{ .lo = 0, .hi = 0xABCD };
    const fp_sp1 = Fp128{ .lo = 1, .hi = 0xEF01 };
    const w0 = &pool.workers[0];
    const w1 = &pool.workers[1];
    w0.had_table_full = true;
    w1.had_table_full = true;
    try w0.parents.append(w0.gpa, .{ .sid = 0, .gen_count = 3, .succ_start = 0, .succ_len = 3 });
    try w0.packed_succs.appendSlice(w0.gpa, &.{
        make_ovf_succ(0, fp_ord),
        make_ovf_succ(1, fp_ord),
        make_ovf_succ(2, fp_sp0),
    });
    try w1.parents.append(w1.gpa, .{ .sid = 1, .gen_count = 2, .succ_start = 0, .succ_len = 2 });
    try w1.packed_succs.appendSlice(w1.gpa, &.{
        make_ovf_succ(0, fp_sp0),
        make_ovf_succ(1, fp_sp1),
    });
    try pool.chunks.appendSlice(testing.allocator, &.{
        .{ .worker_id = 0, .parent_start = 0, .parent_count = 1 },
        .{ .worker_id = 1, .parent_start = 0, .parent_count = 1 },
    });
    pool.num_chunks = 2;
    const ovf = try gb_par_ovf.resolve_fast_fp_overflows(&ck, pool);
    try testing.expect(ovf.ok);
    try testing.expectEqual(@as(u32, 2), ovf.special_won);
    try testing.expectEqual(@as(u32, 3), ovf.overflow_unique);
    try testing.expectEqual(gb_common.ovf_winner_slot, w0.packed_succs.items[0].fp_slot);
    try testing.expectEqual(fpset_mod.no_parent, w0.packed_succs.items[1].fp_slot);
    try testing.expectEqual(gb_common.special_winner_slot, w0.packed_succs.items[2].fp_slot);
    try testing.expectEqual(fpset_mod.no_parent, w1.packed_succs.items[0].fp_slot);
    try testing.expectEqual(gb_common.special_winner_slot, w1.packed_succs.items[1].fp_slot);
    try testing.expect(ck.fast_fps.contains(fp_sp0));
    try testing.expect(ck.fast_fps.contains(fp_sp1));
    pool.packed_growth = .{
        .end = 2,
        .parents = 2,
        .fresh = 3,
        .had_overflow = true,
        .overflow_unique = ovf.overflow_unique,
    };
    const next_hint = gb_par_ovf.compute_level_set_hint(&ck, pool, 16);
    try testing.expect(next_hint >= pool.level_set.slots.len / 2);
}

test "T1627: FastFpSet128 parallel team rehash preserves ordinary and special keys" {
    const spec =
        \\---- MODULE RehashDummy ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = x
        \\====
    ;
    var m: th.Model = undefined;
    try th.open_model(&m, spec, "INIT Init\nNEXT Next\n");
    defer m.deinit();
    var ck = try th.init_checker(&m, .{ .workers = 4, .check_deadlock = false });
    defer ck.deinit();
    _ = try ck.run();
    try testing.expect(ck.packed_active);
    const pool = try gb_pool.GeneralWorkerPool.create(
        testing.allocator,
        &ck,
        4,
    );
    ck.worker_pool = pool;
    try pool.ensure_threads();
    var fps: FastFpSet128 = .{};
    defer fps.deinit(testing.allocator);
    const min_b = plan.GeneralThresholds.parallel_fast_fp_rehash_min_buckets;
    try fps.ensureTotalCapacity(testing.allocator, min_b * 3);
    try testing.expect(fps.buckets.len >= min_b);
    const n_ord: usize = 60_000;
    for (0..n_ord) |i| {
        const fp = fast_fpset_mod.mix128(.{ .lo = i + 2, .hi = i *% 7 + 11 });
        _ = try fps.put(testing.allocator, .{ .lo = @max(fp.lo, 2), .hi = fp.hi });
    }
    const specials = [_]Fp128{
        .{ .lo = 0, .hi = 1 },
        .{ .lo = 0, .hi = 999 },
        .{ .lo = 1, .hi = 2 },
        .{ .lo = 1, .hi = 888 },
    };
    for (specials) |sp| _ = try fps.put(testing.allocator, sp);
    const old_buckets = fps.buckets.len;
    const old_count = fps.count();
    try gb_par_ovf.ensure_fast_fps_capacity_parallel(
        &ck,
        pool,
        &fps,
        @as(u64, fps.max_load()) + 1024,
    );
    try testing.expect(fps.buckets.len > old_buckets);
    try testing.expectEqual(old_count, fps.count());
    try testing.expectEqual(@as(u32, 0), fps.table_grows);
    for (0..n_ord) |i| {
        const fp = fast_fpset_mod.mix128(.{ .lo = i + 2, .hi = i *% 7 + 11 });
        try testing.expect(fps.contains(.{ .lo = @max(fp.lo, 2), .hi = fp.hi }));
    }
    for (specials) |sp| try testing.expect(fps.contains(sp));
}

test "T1629: cost-gated narrow corridor avoids waking workers on cheap 8-lane BFS" {
    const base: plan.ParallelReadyCtx = .{
        .spawned = false,
        .packed_active = true,
        .packed_jit = true,
        .record = false,
        .has_sym = false,
        .spilled_disk = false,
        .has_implied_actions = false,
        .parallel_min_frontier = plan.GeneralThresholds.parallel_frontier_min_default,
        .frontier_len = 8,
        .head = 1000,
        .generated = 1000,
        .n_actions = 2,
        .eval_fallbacks = 0,
        .workers = 4,
        .narrow_eligible = true,
        .steps_per_parent = 40,
    };
    try testing.expect(!plan.parallel_work_ready(base));
    var heavy = base;
    heavy.steps_per_parent = plan.GeneralThresholds.narrow_min_level_steps / 8;
    try testing.expect(plan.parallel_work_ready(heavy));
    var fb = base;
    fb.eval_fallbacks = 16;
    try testing.expect(plan.parallel_work_ready(fb));
    var wide_gen = base;
    wide_gen.generated = 16_000;
    try testing.expect(plan.parallel_work_ready(wide_gen));
    var med_heavy = base;
    med_heavy.narrow_eligible = false;
    med_heavy.frontier_len = 250;
    med_heavy.steps_per_parent = 8000;
    try testing.expect(plan.parallel_work_ready(med_heavy));
    const spec =
        \\---- MODULE CheapCorridor ----
        \\EXTENDS Naturals
        \\VARIABLES lane, step
        \\Init == lane \in 0..7 /\ step = 0
        \\Next == step < 60 /\ step' = step + 1 /\ lane' = lane
        \\====
    ;
    var m: th.Model = undefined;
    try th.open_model(&m, spec, "INIT Init\nNEXT Next\n");
    defer m.deinit();
    var ref = try th.run_checker(&m, .{ .workers = 1, .check_deadlock = false }, 0);
    defer ref.deinit(testing.allocator);
    var ck = try th.init_checker(&m, .{ .workers = 4, .check_deadlock = false });
    defer ck.deinit();
    var res = try ck.result(try ck.run());
    defer res.deinit(testing.allocator);
    try testing.expect(ck.worker_pool == null);
    try th.expect_results_exact(&ref, &res);
}

test "T1658: VIEW disables rejected inv cache and implied actions still fire on rejected states" {
    const spec =
        \\---- MODULE RejViewImp ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 0
        \\Next ==
        \\  \/ (x < 2 /\ x' = x + 1 /\ y' = y)
        \\  \/ (x = 1 /\ x' = 1 /\ y' = 1)
        \\  \/ (x = 2 /\ x' = 3 /\ y' = 0)
        \\Con == x <= 2
        \\View == x
        \\Inv == x <= 3
        \\Mono == [][x' <= 2]_<<x, y>>
        \\====
    ;
    var mv: th.Model = undefined;
    try th.open_model(
        &mv,
        spec,
        "INIT Init\nNEXT Next\nCONSTRAINT Con\nVIEW View\nINVARIANT Inv\n",
    );
    defer mv.deinit();
    var ckv = try th.init_checker(&mv, .{ .workers = 1, .check_deadlock = false });
    defer ckv.deinit();
    var resv = try ckv.result(try ckv.run());
    defer resv.deinit(testing.allocator);
    try testing.expectEqual(@as(u64, 3), resv.distinct);
    try testing.expect(!gb_pure_con.can_cache_rejected_invs(&ckv));
    var mi: th.Model = undefined;
    try th.open_model(
        &mi,
        spec,
        "INIT Init\nNEXT Next\nCONSTRAINT Con\nINVARIANT Inv\nPROPERTY Mono\n",
    );
    defer mi.deinit();
    try expect_workers_match(&mi, .action_property, &.{4}, 1, null);
}

test "T1658: rejected invariant cache and narrow pred masks preserve violation parity" {
    const spec =
        \\---- MODULE RejInvSym ----
        \\EXTENDS Naturals, TLC
        \\CONSTANT Nodes
        \\VARIABLES a, b, c
        \\Sym == Permutations(Nodes)
        \\Init == a = 0 /\ b \in Nodes /\ c = [x |-> 0, y |-> 0]
        \\Next ==
        \\  \/ (a < 4 /\ a' = a + 1 /\ b' \in Nodes /\ c' = [c EXCEPT !.x = a'])
        \\  \/ (a' = 5 /\ b' \in Nodes /\ c' = [c EXCEPT !.x = 5, !.y = c.y])
        \\Con == c.x <= 3
        \\InvPass == c.y = 0
        \\InvFailRej == ~(c.x = 5 /\ c.y = 0)
        \\====
    ;
    const cfg_pass = "CONSTANT Nodes = {n1, n2}\nSYMMETRY Sym\nINIT Init\nNEXT Next\n" ++
        "CONSTRAINT Con\nINVARIANT InvPass\n";
    var mp: th.Model = undefined;
    try th.open_model(&mp, spec, cfg_pass);
    defer mp.deinit();
    var ref_p = try th.run_checker(&mp, .{ .workers = 1, .check_deadlock = false }, 0);
    defer ref_p.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, ref_p.status);
    for ([_]u32{ 1, 2, 4 }) |w| {
        var ck = try th.init_checker(&mp, .{ .workers = w, .check_deadlock = false });
        defer ck.deinit();
        if (w > 1) ck.parallel_min_frontier = 2;
        var res = try ck.result(try ck.run());
        defer res.deinit(testing.allocator);
        try testing.expect(ck.packed_active);
        try testing.expect(ck.packed_code.has_narrow_clause_slots);
        try testing.expect(gb_pure_con.can_cache_rejected_invs(&ck));
        try th.expect_results_exact(&ref_p, &res);
    }
    const cfg_fail = "CONSTANT Nodes = {n1, n2}\nSYMMETRY Sym\nINIT Init\nNEXT Next\n" ++
        "CONSTRAINT Con\nINVARIANT InvFailRej\n";
    var mf: th.Model = undefined;
    try th.open_model(&mf, spec, cfg_fail);
    defer mf.deinit();
    var ref_f = try th.run_checker(&mf, .{ .workers = 1, .check_deadlock = false }, 0);
    defer ref_f.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, ref_f.status);
    for ([_]u32{ 2, 4 }) |w| {
        var ck = try th.init_checker(&mf, .{ .workers = w, .check_deadlock = false });
        defer ck.deinit();
        ck.parallel_min_frontier = 2;
        var res = try ck.result(try ck.run());
        defer res.deinit(testing.allocator);
        try th.expect_results_exact(&ref_f, &res);
    }
}

test "T1671: forall_set_grow allows other_mask==0 with memo and rejects self-reading body" {
    const spec =
        \\---- MODULE SetGrowZero ----
        \\EXTENDS Naturals
        \\VARIABLES msgs, step
        \\Init == msgs = {} /\ step = 0
        \\Next ==
        \\  \/ (step < 5 /\ step' = step + 1 /\ \E v \in 0..3 :
        \\      msgs' = msgs \union {[k |-> step, v |-> v]})
        \\  \/ (step = 5 /\ step' = 6 /\ msgs' = {})
        \\PureOk == \A m \in msgs : m.v <= 3
        \\PureFail == \A m \in msgs : ~(m.k = 3 /\ m.v = 2)
        \\SelfRead == \A m \in msgs : \A m2 \in msgs : m.v <= m2.v + 3
        \\====
    ;
    var m1: th.Model = undefined;
    try th.open_model(&m1, spec, "INIT Init\nNEXT Next\nINVARIANT PureOk\n");
    defer m1.deinit();
    const cl1 = m1.env.compiled.inv_clauses;
    try testing.expectEqual(@as(usize, 1), cl1.len);
    try testing.expectEqual(@as(@TypeOf(cl1[0].kind), .forall_set_grow), cl1[0].kind);
    try testing.expectEqual(@as(u64, 0), cl1[0].other_read_mask);
    var ref1 = try th.run_checker(&m1, .{ .workers = 1, .check_deadlock = false }, 0);
    defer ref1.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, ref1.status);
    var ck4 = try th.init_checker(&m1, .{ .workers = 4, .check_deadlock = false });
    defer ck4.deinit();
    ck4.parallel_min_frontier = 2;
    var res4 = try ck4.result(try ck4.run());
    defer res4.deinit(testing.allocator);
    const memo_len = ck4.leaf_pred_cache.set_grow_memo.slots.len;
    try testing.expectEqual(gb_rej_cache.SetGrowElemMemo.default_cap, memo_len);
    try th.expect_results_exact(&ref1, &res4);
    var m2: th.Model = undefined;
    try th.open_model(&m2, spec, "INIT Init\nNEXT Next\nINVARIANT PureFail\n");
    defer m2.deinit();
    try expect_workers_match(&m2, .invariant, &.{4}, 2, null);
    var m3: th.Model = undefined;
    try th.open_model(&m3, spec, "INIT Init\nNEXT Next\nINVARIANT SelfRead\n");
    defer m3.deinit();
    const cl3 = m3.env.compiled.inv_clauses;
    try testing.expect(cl3.len == 0 or cl3[0].kind != .forall_set_grow);
}
