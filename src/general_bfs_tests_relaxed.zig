//! Unit tests for Stage 2 of T436: auto relaxed-level BFS, strict shortest-CE drain,
//! deadlock-vs-invariant priority, grow retries, parallel init/pack parity, and gating.
const build_options = @import("build_options");
const builtin = @import("builtin");
const std = @import("std");
const testing = std.testing;
const general_bfs = @import("general_bfs.zig");
const gb_ck_par_init = @import("general_bfs_ck_par_init.zig");
const gb_ck_relaxed = @import("general_bfs_ck_relaxed.zig");
const gb_common = @import("general_bfs_common.zig");
const pr_shard = @import("packed_row_leaf_shard.zig");
const th = @import("general_bfs_test_helpers.zig");
const types = @import("types.zig");
const Checker = general_bfs.Checker;

const is_free = builtin.target.cpu.arch == .wasm32 or builtin.target.os.tag == .freestanding;

fn run_relaxed_direct(
    m: *th.Model,
    opts: types.CheckOptions,
) !types.CheckResult {
    var ck = try Checker.init(testing.allocator, &m.env, opts, false, false, null);
    defer ck.deinit();
    if (try ck.validate_checkpoint_config()) |f| return ck.result(f);
    if (try ck.assumptions()) |f| return ck.result(f);
    if (try ck.run_initial_phase()) |f| return ck.result(f);
    try testing.expect(ck.packed_active);
    const lvl = ck.frontier.?.level;
    const end = ck.current_level_end(lvl);
    const f_opt = try gb_ck_relaxed.run_relaxed_bfs(&ck, end, lvl, ck.effective_deadlock_check());
    try testing.expect(!ck.need_restart_unpacked);
    return ck.result(f_opt orelse try ck.finish_ok());
}

const PairRes = struct { r1: types.CheckResult, r4: types.CheckResult };

fn run_pair_opts(spec: []const u8, cfg: []const u8, direct: bool, dl: bool) !PairRes {
    var m: th.Model = undefined;
    try th.open_model(&m, spec, cfg);
    defer m.deinit();
    var r1 = try m.check(.{ .workers = 1, .check_deadlock = dl });
    errdefer r1.deinit(testing.allocator);
    const o4: types.CheckOptions = .{ .workers = 4, .check_deadlock = dl };
    const r4 = if (direct) try run_relaxed_direct(&m, o4) else try m.check(o4);
    return .{ .r1 = r1, .r4 = r4 };
}

fn run_pair(spec: []const u8, cfg: []const u8) !PairRes {
    return run_pair_opts(spec, cfg, true, false);
}

fn expect_violation_match(p: *const PairRes, want: types.CheckStatus, want_depth: ?u32) !void {
    try testing.expectEqual(want, p.r1.status);
    try testing.expectEqual(want, p.r4.status);
    if (want_depth) |d| try testing.expectEqual(d, p.r1.depth);
    try testing.expectEqual(p.r1.depth, p.r4.depth);
    try testing.expectEqualStrings(p.r1.violated_name.?, p.r4.violated_name.?);
}

fn run_grow_case(min_keys: ?u64, force_leaf_grow: bool) !void {
    var m: th.Model = undefined;
    const cfg = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    try th.open_model(&m, grow_spec, cfg);
    defer m.deinit();
    var r1 = try m.check(.{ .workers = 1, .check_deadlock = false });
    defer r1.deinit(testing.allocator);
    const o4: types.CheckOptions = .{ .workers = 4, .check_deadlock = false };
    var ck4 = try Checker.init(testing.allocator, &m.env, o4, false, false, null);
    defer ck4.deinit();
    if (try ck4.run_initial_phase()) |_| return error.TestUnexpectedResult;
    var old_buckets: usize = 0;
    if (force_leaf_grow) {
        try ck4.packed_leaves.ensure_sharded(testing.allocator, 4, 4096);
        const sh = ck4.packed_leaves.sharded.?;
        old_buckets = sh.index.buckets.len;
        const guard: u32 = 4 * (pr_shard.atomic_batch_sz + 1);
        sh.index.atomic_size.store(sh.index.max_load() - guard - 1, .monotonic);
    }
    try testing.expect(ck4.packed_active);
    const lvl = ck4.frontier.?.level;
    const f_opt = try gb_ck_relaxed.run_relaxed_bfs_opts(
        &ck4,
        ck4.current_level_end(lvl),
        lvl,
        false,
        min_keys,
    );
    try testing.expect(!ck4.need_restart_unpacked);
    try testing.expect(ck4.packed_active);
    if (force_leaf_grow) {
        try testing.expect(ck4.packed_leaves.sharded.?.index.buckets.len > old_buckets);
    }
    var r4 = try ck4.result(f_opt orelse try ck4.finish_ok());
    defer r4.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r4.status);
    if (min_keys != null) try testing.expect(r4.perf.table_grows >= 1);
    try testing.expectEqual(r1.distinct, r4.distinct);
    try testing.expectEqual(r1.generated, r4.generated);
    try testing.expectEqual(r1.depth, r4.depth);
    try testing.expectEqual(r1.outdegree.avg, r4.outdegree.avg);
}

const diamond_spec =
    \\---- MODULE RelaxedDiamond ----
    \\EXTENDS Naturals
    \\VARIABLES branch, step
    \\Init == branch = 0 /\ step = 0
    \\Start == branch = 0 /\ branch' \in {1, 2} /\ step' = 1
    \\Fast == branch = 1 /\ step < 4 /\ step' = step + 1 /\ UNCHANGED branch
    \\Slow == branch = 2 /\ step < 2 /\ step' = step + 1 /\ UNCHANGED branch
    \\Next == Start \/ Fast \/ Slow
    \\Inv == ~(branch = 1 /\ step = 4) /\ ~(branch = 2 /\ step = 2)
    \\====
;

test "relaxed BFS: diamond shortest-CE drain picks slow shorter path" {
    if (comptime is_free or !build_options.enable_threads) return;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var p = try run_pair(diamond_spec, cfg);
    defer p.r1.deinit(testing.allocator);
    defer p.r4.deinit(testing.allocator);
    try expect_violation_match(&p, .invariant, 3);
    try testing.expectEqual(@as(usize, 2), std.mem.count(u8, p.r4.trace_text.?, "\nState "));
}

const rediscover_spec =
    \\---- MODULE RelaxedRediscover ----
    \\EXTENDS Naturals
    \\VARIABLES x, y
    \\Init == x = 0 /\ y = 0
    \\HopLong == x = 0 /\ y < 3 /\ y' = y + 1 /\ UNCHANGED x
    \\JoinLong == x = 0 /\ y = 3 /\ x' = 10 /\ y' = 0
    \\HopShort == x = 0 /\ y = 0 /\ x' = 10 /\ y' = 0
    \\Tail == x >= 10 /\ x < 16 /\ x' = x + 1 /\ UNCHANGED y
    \\Next == HopLong \/ JoinLong \/ HopShort \/ Tail
    \\====
;

fn expect_ok_matches_1w(spec: []const u8, min_depth: u32) !void {
    const cfg = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    var pair = try run_pair(spec, cfg);
    defer pair.r1.deinit(testing.allocator);
    defer pair.r4.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, pair.r1.status);
    try testing.expectEqual(types.CheckStatus.ok, pair.r4.status);
    try testing.expect(pair.r1.depth >= min_depth);
    try testing.expectEqual(pair.r1.distinct, pair.r4.distinct);
    try testing.expectEqual(pair.r1.generated, pair.r4.generated);
    try testing.expectEqual(pair.r1.depth, pair.r4.depth);
    try testing.expectEqual(pair.r1.outdegree.avg, pair.r4.outdegree.avg);
}

test "relaxed BFS: exhaustive ok matches 1w on distinct, generated, depth, outdegree" {
    if (comptime is_free or !build_options.enable_threads) return;
    try expect_ok_matches_1w(rediscover_spec, 0);
}

const dl_vs_inv_spec =
    \\---- MODULE RelaxedDlVsInv ----
    \\EXTENDS Naturals
    \\VARIABLES b, s
    \\Init == b = 0 /\ s = 0
    \\Pick == b = 0 /\ b' \in {1, 2} /\ s' = 1
    \\InvPath == b = 1 /\ s = 1 /\ s' = 2 /\ UNCHANGED b
    \\Next == Pick \/ InvPath
    \\Inv == ~(b = 1 /\ s = 2)
    \\====
;

test "relaxed BFS: depth-d deadlock beats depth-(d+1) invariant violation" {
    if (comptime is_free or !build_options.enable_threads) return;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK TRUE\n";
    var p = try run_pair_opts(dl_vs_inv_spec, cfg, true, true);
    defer p.r1.deinit(testing.allocator);
    defer p.r4.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, p.r1.status);
    try testing.expectEqual(@as(u32, 3), p.r1.depth);
    try testing.expectEqual(types.CheckStatus.deadlock, p.r4.status);
    try testing.expectEqual(@as(u32, 2), p.r4.depth);
    try testing.expectEqual(@as(usize, 1), std.mem.count(u8, p.r4.trace_text.?, "\nState "));
}

const grow_spec =
    \\---- MODULE RelaxedGrow ----
    \\EXTENDS Naturals
    \\VARIABLES a, b, s
    \\Init == a = 0 /\ b = 0 /\ s = {}
    \\StepA == a < 45 /\ a' = a + 1 /\ s' = s \cup {a} /\ UNCHANGED b
    \\StepB == b < 25 /\ b' = b + 1 /\ UNCHANGED <<a, s>>
    \\Next == StepA \/ StepB
    \\====
;

test "relaxed BFS: mid-search visited table and sharded leaf index grow retry" {
    if (comptime is_free or !build_options.enable_threads) return;
    try run_grow_case(1024, false);
}

const par_init_ok_spec =
    \\---- MODULE ParInitOk ----
    \\EXTENDS Naturals
    \\VARIABLES x, y
    \\Init == x \in 0..99 /\ y \in 0..49
    \\Next == x' = x /\ y' = y
    \\Inv == x + y < 200
    \\====
;

const par_init_fail_spec =
    \\---- MODULE ParInitFail ----
    \\EXTENDS Naturals
    \\VARIABLES x, y
    \\Init == x \in 0..99 /\ y \in 0..49
    \\Next == x' = x /\ y' = y
    \\Inv == x < 60
    \\====
;

test "parallel init and pack_init_rows match 1w on ok and smallest failing index" {
    if (comptime is_free or !build_options.enable_threads) return;
    {
        var m: th.Model = undefined;
        const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
        try th.open_model(&m, par_init_ok_spec, cfg);
        defer m.deinit();
        const o1: types.CheckOptions = .{ .workers = 1 };
        var ck1 = try Checker.init(testing.allocator, &m.env, o1, false, false, null);
        defer ck1.deinit();
        var r1 = try ck1.result(try ck1.run());
        defer r1.deinit(testing.allocator);
        try testing.expectEqual(@as(u64, 5000), r1.init_distinct);
        try testing.expect(!gb_ck_par_init.can_parallel_init(&ck1, 5000));
        const o4: types.CheckOptions = .{ .workers = 4 };
        var ck4 = try Checker.init(testing.allocator, &m.env, o4, false, false, null);
        defer ck4.deinit();
        try testing.expect(gb_ck_par_init.can_parallel_init(&ck4, 5000));
        var r4 = try ck4.result(try ck4.run());
        defer r4.deinit(testing.allocator);
        try th.expect_results_exact(&r1, &r4);
        try testing.expect(ck4.packed_active);
    }
    {
        const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
        var p = try run_pair_opts(par_init_fail_spec, cfg, false, false);
        defer p.r1.deinit(testing.allocator);
        defer p.r4.deinit(testing.allocator);
        try testing.expectEqual(types.CheckStatus.invariant, p.r1.status);
        try th.expect_results_exact(&p.r1, &p.r4);
    }
}

test "relaxed BFS gating disables tiny, record, SYMMETRY, and wide specs" {
    if (comptime is_free or !build_options.enable_threads) return;
    {
        var m: th.Model = undefined;
        const cfg = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
        try th.open_model(&m, rediscover_spec, cfg);
        defer m.deinit();
        var ck = try Checker.init(testing.allocator, &m.env, .{ .workers = 4 }, false, false, null);
        defer ck.deinit();
        _ = try ck.run_initial_phase();
        ck.narrow_streak = 4;
        try testing.expect(!ck.can_relaxed_level(4));
        const saved_dist = ck.total_distinct;
        const saved_parent = ck.parent.items.len;
        const saved_step = ck.step.items.len;
        const saved_packed = ck.packed_active;
        try ck.parent.appendNTimes(testing.allocator, 0, 2000 - saved_dist);
        try ck.step.appendNTimes(testing.allocator, 0, 2000 - saved_dist);
        ck.total_distinct = 2000;
        ck.record = true;
        try testing.expect(!ck.can_relaxed_level(4));
        ck.record = false;
        try testing.expect(!ck.can_relaxed_level(200));
        try testing.expect(ck.can_relaxed_level(16));
        ck.total_distinct = saved_dist;
        ck.parent.shrinkRetainingCapacity(saved_parent);
        ck.step.shrinkRetainingCapacity(saved_step);
        ck.packed_active = saved_packed;
    }
    {
        var m: th.Model = undefined;
        const b = try m.init();
        defer m.deinit();
        const root = try th.build_sym(b, &m);
        m.cfg.symmetry = b.s("Perms");
        try m.start(root);
        var ck = try Checker.init(testing.allocator, &m.env, .{ .workers = 4 }, false, false, null);
        defer ck.deinit();
        try ck.load_symmetry();
        ck.narrow_streak = 4;
        ck.packed_active = true;
        try ck.parent.appendNTimes(testing.allocator, 0, 2000);
        try ck.step.appendNTimes(testing.allocator, 0, 2000);
        ck.total_distinct = 2000;
        try testing.expect(!ck.can_relaxed_level(4));
        ck.total_distinct = 0;
        ck.parent.clearRetainingCapacity();
        ck.step.clearRetainingCapacity();
        ck.packed_active = false;
    }
}

const implied_visited_spec =
    \\---- MODULE RelaxedImpliedVisited ----
    \\EXTENDS Naturals
    \\VARIABLES x, y
    \\Init == x = 0 /\ y = 0
    \\Advance == x < 3 /\ x' = x + 1 /\ y' = 0
    \\Side == x = 1 /\ y = 0 /\ y' = 1 /\ UNCHANGED x
    \\BackBad == x = 3 /\ y = 0 /\ x' = 1 /\ y' = 0
    \\Next == Advance \/ Side \/ BackBad
    \\NoJumpBack == [][~(x = 3 /\ x' = 1)]_<<x, y>>
    \\====
;

test "relaxed BFS: implied_actions violation on edge to visited state matches 1w" {
    if (comptime is_free or !build_options.enable_threads) return;
    const cfg = "INIT Init\nNEXT Next\nPROPERTY NoJumpBack\nCHECK_DEADLOCK FALSE\n";
    var pair = try run_pair(implied_visited_spec, cfg);
    defer pair.r1.deinit(testing.allocator);
    defer pair.r4.deinit(testing.allocator);
    try expect_violation_match(&pair, .action_property, null);
    try testing.expectEqual(
        std.mem.count(u8, pair.r1.trace_text.?, "\nState "),
        std.mem.count(u8, pair.r4.trace_text.?, "\nState "),
    );
}

const corridor_spec =
    \\---- MODULE RelaxedCorridor ----
    \\EXTENDS Naturals
    \\VARIABLES pos, lane
    \\Init == pos = 0 /\ lane = 0
    \\Fwd == pos < 24 /\ pos' = pos + 1 /\ UNCHANGED lane
    \\Back == pos > 0 /\ pos' = pos - 1 /\ UNCHANGED lane
    \\Flip == lane' = 1 - lane /\ UNCHANGED pos
    \\Next == Fwd \/ Back \/ Flip
    \\====
;

test "relaxed BFS: reversible narrow corridor depth >= 20 matches 1w" {
    if (comptime is_free or !build_options.enable_threads) return;
    try expect_ok_matches_1w(corridor_spec, 20);
}

const mid_level_spec =
    \\---- MODULE RelaxedMidLevel ----
    \\EXTENDS Naturals
    \\VARIABLES x, y
    \\Init == x \in 0..2047 /\ y = 0
    \\Step == x = 0 /\ y = 0 /\ x' = 1 /\ y' = 1
    \\Next == Step
    \\====
;

const mid_level_drop_spec =
    \\---- MODULE RelaxedMidLevelDrop ----
    \\EXTENDS Naturals
    \\VARIABLES x, y
    \\Init == x = 0 /\ y = 0
    \\Step ==
    \\    \/ (x = 0 /\ y = 0 /\ x' \in 1..50 /\ y' = 0)
    \\    \/ (x \in 1..50 /\ y < 22 /\ x' = x /\ y' = y + 1)
    \\    \/ (x = 1 /\ y = 22 /\ x' = 99 /\ y' = 22)
    \\Next == Step
    \\Inv == x # 99
    \\====
;

test "relaxed BFS: mid-level entry guard blocks non-empty next_packed or head > first" {
    if (comptime is_free or !build_options.enable_threads) return;
    {
        var m: th.Model = undefined;
        const cfg = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
        try th.open_model(&m, mid_level_spec, cfg);
        defer m.deinit();
        var ck = try Checker.init(testing.allocator, &m.env, .{ .workers = 4 }, false, false, null);
        defer ck.deinit();
        if (try ck.run_initial_phase()) |_| return error.TestUnexpectedResult;
        try testing.expect(ck.packed_active);
        ck.narrow_streak = 4;
        ck.head = 2040;
        try testing.expect(!ck.can_relaxed_level(8));
        ck.head = ck.frontier.?.first;
        try ck.frontier.?.next_packed.append(testing.allocator, 0);
        try testing.expect(!ck.can_relaxed_level(8));
        ck.frontier.?.next_packed.clearRetainingCapacity();
        try testing.expect(ck.can_relaxed_level(8));
        const over = gb_common.relaxed_max_entry_states + 1;
        const add = over - ck.total_distinct;
        try ck.parent.appendNTimes(testing.allocator, 0, add);
        try ck.step.appendNTimes(testing.allocator, 0, add);
        ck.total_distinct = over;
        try testing.expect(!ck.can_relaxed_level(8));
        ck.head = 0;
    }
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var p = try run_pair_opts(mid_level_drop_spec, cfg, false, false);
    defer p.r1.deinit(testing.allocator);
    defer p.r4.deinit(testing.allocator);
    try expect_violation_match(&p, .invariant, null);
}

const dist_gt_gen_spec =
    \\---- MODULE RelaxedDistGtGen ----
    \\EXTENDS Naturals
    \\VARIABLES x, y
    \\Init == x \in 0..7 /\ y = 0
    \\Step ==
    \\    \/ (x < 7 /\ y < 3 /\ y' = y + 1 /\ UNCHANGED x)
    \\    \/ (x = 7 /\ y = 0 /\ y' = 1 /\ UNCHANGED x)
    \\Next == Step
    \\Inv == ~(x = 7 /\ y = 1)
    \\====
;

const last_child_fail_spec =
    \\---- MODULE RelaxedLastChildFail ----
    \\EXTENDS Naturals
    \\VARIABLES x
    \\Init == x = 0
    \\Next == x = 0 /\ x' = 1
    \\Inv == x = 0
    \\====
;

test "relaxed BFS: distinct <= generated on early stop and queue > 0 on last-child fail" {
    if (comptime is_free or !build_options.enable_threads) return;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    inline for (.{ dist_gt_gen_spec, last_child_fail_spec }) |spec| {
        var pair = try run_pair(spec, cfg);
        defer pair.r1.deinit(testing.allocator);
        defer pair.r4.deinit(testing.allocator);
        try testing.expectEqual(types.CheckStatus.invariant, pair.r4.status);
        try testing.expect(pair.r4.distinct <= pair.r4.generated);
        try testing.expect(pair.r4.queue > 0);
    }
}

const par_init_impure_prop_spec =
    \\---- MODULE ParInitImpureProp ----
    \\EXTENDS Naturals, TLC
    \\VARIABLES x
    \\Init == x \in 0..4200
    \\Next == FALSE
    \\InitProp == TLCGet("distinct") < 2
    \\====
;

test "relaxed BFS: impure implied_inits marks parallel_safe false and matches 1w" {
    if (comptime is_free or !build_options.enable_threads) return;
    var m: th.Model = undefined;
    const cfg = "INIT Init\nNEXT Next\nPROPERTY InitProp\nCHECK_DEADLOCK FALSE\n";
    try th.open_model(&m, par_init_impure_prop_spec, cfg);
    defer m.deinit();
    try testing.expect(!m.env.compiled.parallel_safe);
    var ck4 = try Checker.init(testing.allocator, &m.env, .{ .workers = 4 }, false, false, null);
    defer ck4.deinit();
    try testing.expect(!gb_ck_par_init.can_parallel_init(&ck4, 4201));
    var p = try run_pair_opts(par_init_impure_prop_spec, cfg, false, false);
    defer p.r1.deinit(testing.allocator);
    defer p.r4.deinit(testing.allocator);
    try testing.expectEqual(p.r1.status, p.r4.status);
    try testing.expectEqual(p.r1.distinct, p.r4.distinct);
    try testing.expectEqual(p.r1.generated, p.r4.generated);
}

const need_serial_pred_spec =
    \\---- MODULE RelaxedNeedSerialPred ----
    \\EXTENDS Naturals, TLC
    \\VARIABLES x
    \\Init == x = 0
    \\Next == x < 10 /\ x' = x + 1
    \\Inv == ToString(x + 9191) # ""
    \\====
;

test "relaxed BFS: worker-only need_serial predicate falls back cleanly to ok" {
    if (comptime is_free or !build_options.enable_threads) return;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var p = try run_pair_opts(need_serial_pred_spec, cfg, false, false);
    defer p.r1.deinit(testing.allocator);
    defer p.r4.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, p.r1.status);
    try testing.expectEqual(types.CheckStatus.ok, p.r4.status);
    try testing.expectEqual(p.r1.distinct, p.r4.distinct);
    try testing.expectEqual(p.r1.generated, p.r4.generated);
}

test "relaxed BFS: leaf grow inside expand_actions_packed clears synthetic shape mismatch" {
    if (comptime is_free or !build_options.enable_threads) return;
    try run_grow_case(null, true);
}

const inv_eval_in_model_spec =
    \\---- MODULE RelaxedInvEvalIn ----
    \\EXTENDS Naturals
    \\VARIABLES x
    \\Init == x = 0
    \\Next == x = 0 /\ x' = 1
    \\Inv == (x = 1) => (1 \div 0 = 0)
    \\====
;

const inv_eval_out_model_spec =
    \\---- MODULE RelaxedInvEvalOut ----
    \\EXTENDS Naturals
    \\VARIABLES x
    \\Init == x = 0
    \\Next == x = 0 /\ x' = 1
    \\Con == x < 1
    \\Inv == (x = 1) => (1 \div 0 = 0)
    \\====
;

fn check_inv_eval_nested(spec: []const u8, cfg: []const u8, want_nested: bool) !void {
    var pair = try run_pair(spec, cfg);
    defer pair.r1.deinit(testing.allocator);
    defer pair.r4.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.runtime_error, pair.r4.status);
    try testing.expectEqual(types.eval_code_invariant, pair.r4.eval_code);
    try testing.expectEqual(want_nested, pair.r4.eval_nested);
    if (!want_nested) try testing.expect(pair.r4.queue > 0);
}

test "relaxed BFS: invariant eval error preserves eval_nested for in-model vs out-of-model" {
    if (comptime is_free or !build_options.enable_threads) return;
    const cfg_in = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    const cfg_out = "INIT Init\nNEXT Next\nCONSTRAINT Con\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    try check_inv_eval_nested(inv_eval_in_model_spec, cfg_in, false);
    try check_inv_eval_nested(inv_eval_out_model_spec, cfg_out, true);
}

const act_prop_depth_spec =
    \\---- MODULE RelaxedActPropDepth ----
    \\EXTENDS Naturals
    \\VARIABLES x, y
    \\Init == x = 0 /\ y = 0
    \\Split == x = 0 /\ y = 0 /\ x' \in {1, 2} /\ y' = 1
    \\Merge1 == x = 1 /\ y = 1 /\ x' = 3 /\ y' = 2
    \\Merge2 == x = 2 /\ y = 1 /\ x' = 3 /\ y' = 2
    \\Next == Split \/ Merge1 \/ Merge2
    \\NoMerge2 == [][~(x = 2 /\ x' = 3)]_<<x, y>>
    \\====
;

test "relaxed BFS: converging same-level implied_actions keeps deterministic depth" {
    if (comptime is_free or !build_options.enable_threads) return;
    var m: th.Model = undefined;
    const cfg = "INIT Init\nNEXT Next\nPROPERTY NoMerge2\nCHECK_DEADLOCK FALSE\n";
    try th.open_model(&m, act_prop_depth_spec, cfg);
    defer m.deinit();
    var r1 = try m.check(.{ .workers = 1, .check_deadlock = false });
    defer r1.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.action_property, r1.status);
    try testing.expectEqual(@as(u32, 3), r1.depth);
    for (0..20) |_| {
        var r4 = try run_relaxed_direct(&m, .{ .workers = 4, .check_deadlock = false });
        defer r4.deinit(testing.allocator);
        try testing.expectEqual(types.CheckStatus.action_property, r4.status);
        try testing.expectEqual(r1.depth, r4.depth);
    }
}

const nested_set_spec =
    \\---- MODULE RelaxedNestedSets ----
    \\EXTENDS Naturals
    \\VARIABLES board
    \\Init == board = {{<<0, 0>>, <<0, 1>>}, {<<1, 0>>}, {<<2, 0>>, <<2, 1>>, <<2, 2>>}}
    \\Shift ==
    \\  \E p \in board :
    \\    \E q \in { { <<t[1], (t[2] + 1) % 4>> : t \in p } } :
    \\      /\ q \notin board
    \\      /\ board' = (board \ {p}) \cup {q}
    \\Next == Shift
    \\====
;

test "relaxed BFS: multi-level nested set leaves promote and free shard arenas per level" {
    if (comptime is_free or !build_options.enable_threads) return;
    var m: th.Model = undefined;
    const cfg = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    try th.open_model(&m, nested_set_spec, cfg);
    defer m.deinit();
    var r1 = try m.check(.{ .workers = 1, .check_deadlock = false });
    defer r1.deinit(testing.allocator);
    var ck = try Checker.init(
        testing.allocator,
        &m.env,
        .{ .workers = 2, .check_deadlock = false },
        false,
        false,
        null,
    );
    defer ck.deinit();
    if (try ck.run_initial_phase()) |_| return error.TestUnexpectedResult;
    try testing.expect(ck.packed_active);
    const lvl = ck.frontier.?.level;
    const f_opt = try gb_ck_relaxed.run_relaxed_bfs(&ck, ck.current_level_end(lvl), lvl, false);
    try testing.expect(!ck.need_restart_unpacked);
    try testing.expect(!ck.packed_leaves.has_unpromoted_shards());
    if (ck.packed_leaves.sharded) |sh| {
        for (&sh.shards) |*s| try testing.expectEqual(@as(u32, 0), s.nodes.entry_len);
    }
    var r2 = try ck.result(f_opt orelse try ck.finish_ok());
    defer r2.deinit(testing.allocator);
    try testing.expectEqual(r1.status, r2.status);
    try testing.expectEqual(r1.distinct, r2.distinct);
    try testing.expectEqual(r1.generated, r2.generated);
    try testing.expectEqual(r1.depth, r2.depth);
}
