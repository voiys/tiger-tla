//! Fairness, Streett pruning, quotient self-loop, and SCC tests for `liveness.zig`.
const std = @import("std");
const assert = std.debug.assert;
const core = @import("liveness_tests_core.zig");
const liveness = @import("liveness.zig");
const types = @import("types.zig");

const testing = std.testing;
const TempExprPool = liveness.TempExprPool;
const TempId = liveness.TempId;
const LiveGraph = liveness.LiveGraph;
const normalize_temporal = liveness.normalize_temporal;
const check_liveness = liveness.check_liveness;
const test_graph = core.test_graph;
const TestModel = core.TestModel;
const expect_violation = core.expect_violation;

/// States 0, 1, 2 (x = 1 only in state 1). A: 0 -> 1 (enabled in 0). B: 0 -> 2 -> 0.
/// The cycle 0 -> 2 -> 0 is weakly fair to A (A is disabled in 2) but not strongly fair.
fn sf_wf_fixture(gpa: std.mem.Allocator) !types.CsrGraph {
    const graph = try test_graph(gpa, 3, &.{0}, &.{
        .{ .src = 0, .dst = 1, .act = 0 },
        .{ .src = 0, .dst = 2, .act = 1 },
        .{ .src = 2, .dst = 0, .act = 1 },
    });
    assert(graph.state_count == 3);
    assert(graph.edges.len == 3);
    return graph;
}

const sf_wf_model: TestModel = .{
    .state_truth = &.{0b010},
    .enabled_truth = &.{ 0b001, 0b101 },
    .angle_act = &.{ 0, 1 },
};

test "check: SF passes where WF leaves a fair lasso violation" {
    const gpa = testing.allocator;
    var pool = try TempExprPool.init(gpa);
    defer pool.deinit(gpa);
    const x1 = try pool.add_atom(gpa, .state_pred, 0);
    const en_a = try pool.add_atom(gpa, .enabled_angle, 0);
    const en_b = try pool.add_atom(gpa, .enabled_angle, 1);
    const ang_a = try pool.add_atom(gpa, .action_pred, 0);
    const ang_b = try pool.add_atom(gpa, .action_pred, 1);
    const wf_b = try pool.weak_fair(gpa, en_b, ang_b);
    const prop = try pool.always(gpa, try pool.eventually(gpa, x1));
    var graph = try sf_wf_fixture(gpa);
    defer graph.deinit(gpa);
    const ev = sf_wf_model.evaluator();

    const sf_a = try pool.strong_fair(gpa, en_a, ang_a);
    var strong = try normalize_temporal(gpa, &pool, &.{ sf_a, wf_b }, &.{prop});
    defer strong.deinit(gpa);
    try testing.expect(try check_liveness(gpa, &pool, &strong, &graph, ev) == .satisfied);

    const wf_a = try pool.weak_fair(gpa, en_a, ang_a);
    var weak = try normalize_temporal(gpa, &pool, &.{ wf_a, wf_b }, &.{prop});
    defer weak.deinit(gpa);
    var cx = try expect_violation(try check_liveness(gpa, &pool, &weak, &graph, ev));
    defer cx.deinit(gpa);
    // A valid lasso alternates 0 and 2 via B and never visits state 1 (x = 1).
    try testing.expect(cx.states.len >= 3);
    for (cx.states, 0..) |s, i| try testing.expectEqual(@as(u32, if (i % 2 == 0) 0 else 2), s);
    try testing.expectEqual(@as(i32, -1), cx.actions[0]);
    for (cx.actions[1..]) |a| try testing.expectEqual(@as(i32, 1), a);
    try testing.expectEqual(@as(i64, 1), cx.loop_to);
    try testing.expectEqual(@as(i32, 1), cx.loop_action);
}

test "check: WF on B alone lets the 0-2 cycle violate []<>x" {
    const gpa = testing.allocator;
    var pool = try TempExprPool.init(gpa);
    defer pool.deinit(gpa);
    const x1 = try pool.add_atom(gpa, .state_pred, 0);
    const en_b = try pool.add_atom(gpa, .enabled_angle, 1);
    const ang_b = try pool.add_atom(gpa, .action_pred, 1);
    const prop = try pool.always(gpa, try pool.eventually(gpa, x1));
    var graph = try sf_wf_fixture(gpa);
    defer graph.deinit(gpa);
    const wf_b = try pool.weak_fair(gpa, en_b, ang_b);
    var norm = try normalize_temporal(gpa, &pool, &.{wf_b}, &.{prop});
    defer norm.deinit(gpa);
    const ev = sf_wf_model.evaluator();
    var cx = try expect_violation(try check_liveness(gpa, &pool, &norm, &graph, ev));
    defer cx.deinit(gpa);
    try testing.expectEqual(@as(u32, 0), cx.states[0]);
    try testing.expect(cx.loop_to >= 0);
    for (cx.states) |s| try testing.expect(s != 1);
}

test "wave18: Streett SCC pruning finds fair sub-SCC lasso across multi-SF pairs without 2^k DNF" {
    const gpa = testing.allocator;
    var pool = try TempExprPool.init(gpa);
    defer pool.deinit(gpa);
    // Single SCC {0, 1, 2, 3}: 0 <-> 1 (act 0), 1 <-> 2 (act 1), 2 <-> 3 (act 2).
    // Action 3 (never taken) is enabled at state 0 only; action 4 (never taken) at state 1 only.
    // Property []<>goal (goal holds nowhere). Pruning removes state 0 (SF_3), then state 1 (SF_4),
    // leaving fair sub-SCC {2, 3} with cycle 2 <-> 3 (act 2)!
    var fix = try core.build_streett_prune_fixture(gpa, &pool);
    defer fix.graph.deinit(gpa);
    defer fix.norm.deinit(gpa);
    try testing.expectEqual(@as(usize, 1), fix.norm.pems.items.len);
    try testing.expectEqual(@as(u32, 3), fix.norm.pems.items[0].streett.len);
    const model: TestModel = .{
        .state_truth = &.{0b0000},
        .enabled_truth = &.{ 0b0001, 0b0010 },
        .angle_act = &.{ 3, 4, 2 },
    };
    var cx = try expect_violation(
        try check_liveness(gpa, &pool, &fix.norm, &fix.graph, model.evaluator()),
    );
    defer cx.deinit(gpa);
    try testing.expectEqual(@as(u32, 0), cx.states[0]);
    try testing.expect(cx.loop_to >= 0);
    try testing.expectEqual(@as(i32, 2), cx.loop_action);
}

test "wave30: 2-particle transient-init live_view matches full lasso prefix when s0 != t0" {
    const gpa = testing.allocator;
    var pool = try TempExprPool.init(gpa);
    defer pool.deinit(gpa);
    // Negated `a0 => <>a1` is `a0 /\ []~a1`: 2-particle transient-init tableau `p0 -> p1 -> p1`.
    const a0 = try pool.add_atom(gpa, .state_pred, 0);
    const a1 = try pool.add_atom(gpa, .state_pred, 1);
    const prop = try pool.implies(gpa, a0, try pool.eventually(gpa, a1));
    var graph = try test_graph(gpa, 2, &.{0}, &.{
        .{ .src = 0, .dst = 1, .act = 0 },
        .{ .src = 1, .dst = 1, .act = 1 },
    });
    defer graph.deinit(gpa);
    var norm = try normalize_temporal(gpa, &pool, &.{}, &.{prop});
    defer norm.deinit(gpa);
    const model: TestModel = .{
        .state_truth = &.{ 0b01, 0b00 },
        .enabled_truth = &.{},
        .angle_act = &.{},
    };
    var cx = try expect_violation(try check_liveness(gpa, &pool, &norm, &graph, model.evaluator()));
    defer cx.deinit(gpa);
    try testing.expectEqual(@as(u32, 0), cx.states[0]);
}

test "wave30: sparse tableau product (>8 particles) and precomputed state_bits" {
    const gpa = testing.allocator;
    var pool = try TempExprPool.init(gpa);
    defer pool.deinit(gpa);
    // 2 states: 0 -> 1, 1 -> 1. Disjunction of 4 leads-to negates to 4 promises -> > 8 particles.
    var graph = try test_graph(gpa, 2, &.{0}, &.{
        .{ .src = 0, .dst = 1, .act = 0 },
        .{ .src = 1, .dst = 1, .act = 0 },
    });
    defer graph.deinit(gpa);
    var props: [4]TempId = undefined;
    for (0..4) |i| {
        const p = try pool.add_atom(gpa, .state_pred, @intCast(i * 2));
        const q = try pool.add_atom(gpa, .state_pred, @intCast(i * 2 + 1));
        props[i] = try pool.leads_to(gpa, p, q);
    }
    const disj = try pool.junction(gpa, false, &props);
    var norm = try normalize_temporal(gpa, &pool, &.{}, &.{disj});
    defer norm.deinit(gpa);
    try testing.expect(norm.groups.items[0].tableau.particle_count() > 8);
    // Case A: P0..P3 and Q3 hold at state 1 -> satisfied via precomputed state_bits (even with
    // state_truth all-zero, proving the bitset fast path is actually used).
    var bits: [8][1]u64 = undefined;
    var slices: [8][]const u64 = undefined;
    for (0..4) |i| {
        bits[i * 2] = .{0b10};
        bits[i * 2 + 1] = .{0b00};
        slices[i * 2] = &bits[i * 2];
        slices[i * 2 + 1] = &bits[i * 2 + 1];
    }
    bits[7] = .{0b10};
    const truth: [8]u32 = @splat(0);
    const model: TestModel = .{ .state_truth = &truth, .enabled_truth = &.{}, .angle_act = &.{} };
    var ev = model.evaluator();
    ev.state_bits = .{ .slices = &slices };
    const res_ok = try check_liveness(gpa, &pool, &norm, &graph, ev);
    try testing.expect(res_ok == .satisfied);
    // Case B: Q3 cleared -> 0 -> 1 -> 1... violates all 4 leads-to; tests lazy BFS prev path.
    bits[7] = .{0b00};
    var cx = try expect_violation(try check_liveness(gpa, &pool, &norm, &graph, ev));
    defer cx.deinit(gpa);
    try testing.expectEqual(@as(u32, 0), cx.states[0]);
    try testing.expectEqual(@as(usize, 2), cx.states.len);
    try testing.expectEqual(@as(u32, 1), cx.states[1]);
}

test "fairness cache and precomputed bits do not alias state_pred with enabled_angle on ext_id" {
    const gpa = testing.allocator;
    var pool = try TempExprPool.init(gpa);
    defer pool.deinit(gpa);

    // State atom P and ENABLED atom both share ext_id == 0!
    // P is TRUE only at state 1; ENABLED(A) is TRUE at state 0; A transitions 0 -> 1.
    // Property `<>P` holds iff ENABLED(A) is recognized as TRUE (not aliased onto P=FALSE).
    const p = try pool.add_atom(gpa, .state_pred, 0);
    const en_a = try pool.add_atom(gpa, .enabled_angle, 0);
    const act_a = try pool.add_atom(gpa, .action_pred, 0);
    const wf_a = try pool.weak_fair(gpa, en_a, act_a);
    const prop = try pool.eventually(gpa, p);

    var graph = try test_graph(gpa, 2, &.{0}, &.{.{ .src = 0, .dst = 1, .act = 0 }});
    defer graph.deinit(gpa);

    const state_bit0 = [_]u64{0b10};
    const state_slices = [_][]const u64{&state_bit0};
    const model: TestModel = .{
        .state_truth = &.{0b00},
        .enabled_truth = &.{0b01},
        .angle_act = &.{0},
    };
    var ev = model.evaluator();
    ev.state_bits = .{ .slices = &state_slices };

    var norm = try normalize_temporal(gpa, &pool, &.{wf_a}, &.{prop});
    defer norm.deinit(gpa);
    try testing.expect(try check_liveness(gpa, &pool, &norm, &graph, ev) == .satisfied);

    // Now test explicit enabled_bits overriding enabled_truth independently of state_bits[0].
    const en_bit0 = [_]u64{0b01};
    const en_slices = [_][]const u64{&en_bit0};
    const model_en_bits: TestModel = .{
        .state_truth = &.{0b00},
        .enabled_truth = &.{0b00},
        .angle_act = &.{0},
    };
    var ev2 = model_en_bits.evaluator();
    ev2.state_bits = .{ .slices = &state_slices };
    ev2.enabled_bits = .{ .slices = &en_slices };
    try testing.expect(try check_liveness(gpa, &pool, &norm, &graph, ev2) == .satisfied);
}

test "symmetry quotient self-loops under WF preserve alternating steps without stuttering" {
    const gpa = testing.allocator;
    for ([_]bool{ false, true }) |with_sym_rows| {
        var pool = try TempExprPool.init(gpa);
        defer pool.deinit(gpa);

        // Two interchangeable processes step on the single quotient representative state 0:
        // act 0 (P1) and act 1 (P2), both self-loops 0 -> 0. Both have WF(<Pi>_v).
        // Under []<>goal with goal FALSE at 0, the fair alternating lasso 0 -> 0 -> 0
        // violates []<>goal and must project as a real cycle (loop_to >= 0), not stuttering.
        const goal = try pool.add_atom(gpa, .state_pred, 0);
        const en1 = try pool.add_atom(gpa, .enabled_angle, 0);
        const en2 = try pool.add_atom(gpa, .enabled_angle, 1);
        const a1 = try pool.add_atom(gpa, .action_pred, 0);
        const a2 = try pool.add_atom(gpa, .action_pred, 1);
        const wf1 = try pool.weak_fair(gpa, en1, a1);
        const wf2 = try pool.weak_fair(gpa, en2, a2);
        const prop = try pool.always(gpa, try pool.eventually(gpa, goal));

        var graph = try test_graph(gpa, 1, &.{0}, &.{
            .{ .src = 0, .dst = 0, .act = 0 },
            .{ .src = 0, .dst = 0, .act = 1 },
        });
        defer graph.deinit(gpa);
        if (with_sym_rows) {
            const sym = try gpa.alloc(u32, 2);
            sym[0] = 0;
            sym[1] = 1;
            graph.sym_succ_rows = sym;
        }

        const qm: TestModel = .{
            .state_truth = &.{0b0},
            .enabled_truth = &.{ 0b1, 0b1 },
            .angle_act = &.{ 0, 1 },
            .allow_self_loop = true,
        };
        var norm = try normalize_temporal(gpa, &pool, &.{ wf1, wf2 }, &.{prop});
        defer norm.deinit(gpa);

        var cx = try expect_violation(
            try check_liveness(gpa, &pool, &norm, &graph, qm.evaluator()),
        );
        defer cx.deinit(gpa);
        try testing.expect(cx.loop_to >= 0);
        const ls: usize = @intCast(cx.loop_to);
        try testing.expect(ls < cx.states.len);
        var saw_a0 = cx.loop_action == 0;
        var saw_a1 = cx.loop_action == 1;
        for (cx.actions[ls + 1 ..]) |a| {
            if (a == 0) saw_a0 = true;
            if (a == 1) saw_a1 = true;
        }
        try testing.expect(saw_a0 and saw_a1);
    }

    // Explicit same-state non-distinguishable self-loop without sym_succ_rows still stutters.
    var pool = try TempExprPool.init(gpa);
    defer pool.deinit(gpa);
    const goal = try pool.add_atom(gpa, .state_pred, 0);
    const prop = try pool.eventually(gpa, goal);
    var graph = try test_graph(gpa, 1, &.{0}, &.{.{ .src = 0, .dst = 0, .act = 2 }});
    defer graph.deinit(gpa);
    const model: TestModel = .{ .state_truth = &.{0b0}, .enabled_truth = &.{}, .angle_act = &.{} };
    var norm = try normalize_temporal(gpa, &pool, &.{}, &.{prop});
    defer norm.deinit(gpa);
    var cx = try expect_violation(
        try check_liveness(gpa, &pool, &norm, &graph, model.evaluator()),
    );
    defer cx.deinit(gpa);
    try testing.expectEqual(@as(i64, -1), cx.loop_to);
}

test "track2: LiveGraph O(1) edge dedup preserves distinct actions and drops exact duplicates" {
    const gpa = testing.allocator;
    // State 0 has duplicate (0->1, act=0), multiple distinct actions to 1 (acts 0, 1, 2, 3)
    // interleaved with duplicates, plus edge (0->2, act=0) duplicated.
    var graph = try test_graph(gpa, 3, &.{0}, &.{
        .{ .src = 0, .dst = 1, .act = 0 },
        .{ .src = 0, .dst = 1, .act = 0 },
        .{ .src = 0, .dst = 1, .act = 1 },
        .{ .src = 0, .dst = 1, .act = 0 },
        .{ .src = 0, .dst = 1, .act = 2 },
        .{ .src = 0, .dst = 1, .act = 1 },
        .{ .src = 0, .dst = 1, .act = 3 },
        .{ .src = 0, .dst = 1, .act = 2 },
        .{ .src = 0, .dst = 2, .act = 0 },
        .{ .src = 0, .dst = 2, .act = 0 },
        .{ .src = 1, .dst = 2, .act = 0 },
        .{ .src = 2, .dst = 0, .act = 0 },
    });
    defer graph.deinit(gpa);

    var live = try LiveGraph.build(gpa, &graph);
    defer live.deinit(gpa);
    // State 0: 4 distinct actions to 1 + 1 to 2 + 1 stutter self-loop = 6 edges.
    try testing.expectEqual(@as(u32, 6), live.edge_start[1] - live.edge_start[0]);
    try testing.expectEqualSlices(u32, &.{ 1, 1, 1, 1, 2, 0 }, live.edge_to[0..6]);
    try testing.expectEqualSlices(i32, &.{ 0, 1, 2, 3, 0, -1 }, live.edge_act[0..6]);
    // States 1 and 2 have degree 1 + stutter = 2 edges each.
    try testing.expectEqual(@as(u32, 2), live.edge_start[2] - live.edge_start[1]);
    try testing.expectEqual(@as(u32, 2), live.edge_start[3] - live.edge_start[2]);
}

test "track2: SCC witness-mask aggregation matches multi-WF and multi-SF semantics" {
    const gpa = testing.allocator;
    // 4-state cycle 0 -> 1 -> 2 -> 3 -> 0 with 4 distinct actions (acts 0..3) and a shortcut
    // 0 -> 2 (act 4) creating an unfair sub-SCC {0, 2, 3} that omits act 0 & act 1.
    // Under WF(act 0..2) + SF(act 3) and property []<>(state 1):
    // - Full SCC {0,1,2,3} visits state 1 (so []<>s1 holds there).
    // - With []<>(~s1), sub-SCC {0,2,3} has act 0 enabled at 0 (not taken), so WF(act 0) rejects it
    //   and property <>s1 holds!
    var pool = try TempExprPool.init(gpa);
    defer pool.deinit(gpa);
    const s1 = try pool.add_atom(gpa, .state_pred, 0);
    const s3 = try pool.add_atom(gpa, .state_pred, 1);
    const en0 = try pool.add_atom(gpa, .enabled_angle, 0);
    const en1 = try pool.add_atom(gpa, .enabled_angle, 1);
    const en2 = try pool.add_atom(gpa, .enabled_angle, 2);
    const en3 = try pool.add_atom(gpa, .enabled_angle, 3);
    const a0 = try pool.add_atom(gpa, .action_pred, 0);
    const a1 = try pool.add_atom(gpa, .action_pred, 1);
    const a2 = try pool.add_atom(gpa, .action_pred, 2);
    const a3 = try pool.add_atom(gpa, .action_pred, 3);
    const wf0 = try pool.weak_fair(gpa, en0, a0);
    const wf1 = try pool.weak_fair(gpa, en1, a1);
    const sf2 = try pool.strong_fair(gpa, en2, a2);
    const sf3 = try pool.strong_fair(gpa, en3, a3);

    var graph = try test_graph(gpa, 4, &.{0}, &.{
        .{ .src = 0, .dst = 1, .act = 0 },
        .{ .src = 1, .dst = 2, .act = 1 },
        .{ .src = 2, .dst = 3, .act = 2 },
        .{ .src = 3, .dst = 0, .act = 3 },
        .{ .src = 0, .dst = 2, .act = 4 },
        .{ .src = 0, .dst = 0, .act = 5 },
    });
    defer graph.deinit(gpa);

    const model: TestModel = .{
        .state_truth = &.{ 0b0010, 0b1000 },
        .enabled_truth = &.{ 0b0001, 0b0010, 0b0100, 0b1000 },
        .angle_act = &.{ 0, 1, 2, 3 },
    };

    // Case 1: Under SF(a0) + WF(a1) + SF(a2) + SF(a3), []<>(s1) AND []<>(s3) BOTH hold.
    const sf0 = try pool.strong_fair(gpa, en0, a0);
    const prop_ok = try pool.conj2(
        gpa,
        try pool.always(gpa, try pool.eventually(gpa, s1)),
        try pool.always(gpa, try pool.eventually(gpa, s3)),
    );
    var norm_ok = try normalize_temporal(gpa, &pool, &.{ sf0, wf1, sf2, sf3 }, &.{prop_ok});
    defer norm_ok.deinit(gpa);
    try testing.expect(
        try check_liveness(gpa, &pool, &norm_ok, &graph, model.evaluator()) == .satisfied,
    );

    // Case 2: Under WF(a0) (weak, NOT strong!), the cycle 0 -> 2 -> 3 -> 0 disables a0 at 2,3
    // and never visits state 1, so []<>(s1) is VIOLATED via a valid lasso over {0, 2, 3}!
    const prop_bad = try pool.always(gpa, try pool.eventually(gpa, s1));
    var norm_bad = try normalize_temporal(gpa, &pool, &.{ wf0, wf1, sf2, sf3 }, &.{prop_bad});
    defer norm_bad.deinit(gpa);
    var cx = try expect_violation(
        try check_liveness(gpa, &pool, &norm_bad, &graph, model.evaluator()),
    );
    defer cx.deinit(gpa);
    try testing.expect(cx.loop_to >= 0);
    for (cx.states) |st| try testing.expect(st != 1);
}

test "T1620: empty Streett refinement skips SubTarjan alloc and nested frames reclaim work stack" {
    const gpa = testing.allocator;
    const Search = @import("liveness_search.zig").Search;
    const Checker = liveness.Checker;

    // Part A: Rejected singleton & empty-filtered multi-node SCC must NOT allocate SubTarjan.
    {
        var pool = try TempExprPool.init(gpa);
        defer pool.deinit(gpa);
        const goal = try pool.add_atom(gpa, .state_pred, 0);
        const en0 = try pool.add_atom(gpa, .enabled_angle, 0);
        const a0 = try pool.add_atom(gpa, .action_pred, 0);
        const sf0 = try pool.strong_fair(gpa, en0, a0);
        const prop = try pool.always(gpa, try pool.eventually(gpa, goal));
        var norm = try normalize_temporal(gpa, &pool, &.{sf0}, &.{prop});
        defer norm.deinit(gpa);

        // 2-state SCC 0 <-> 1 where en0 holds at BOTH states and a0 is never taken -> all filtered.
        var graph = try test_graph(gpa, 2, &.{0}, &.{
            .{ .src = 0, .dst = 1, .act = 1 },
            .{ .src = 1, .dst = 0, .act = 1 },
        });
        defer graph.deinit(gpa);
        const m: TestModel = .{
            .state_truth = &.{0b00},
            .enabled_truth = &.{0b11},
            .angle_act = &.{0},
        };
        var live = try LiveGraph.build(gpa, &graph);
        defer live.deinit(gpa);
        var chk = try Checker.init(gpa, &pool, &graph, &live, m.evaluator());
        defer chk.deinit();
        var prod = try liveness.build_product(&chk, &norm.groups.items[0].tableau);
        defer prod.deinit(gpa);
        var search = try Search.init(&chk, &norm, &norm.groups.items[0].tableau, &prod);
        defer search.deinit();
        try search.reset(norm.range_lits(norm.pems.items[0].ea), &.{0});
        try testing.expect((try search.run()) == null);
        try testing.expectEqual(@as(usize, 0), search.sub.index.len);
    }

    // Part B: Action-only singleton refinement keeps fair self-loop when parallel edge violates.
    {
        var pool = try TempExprPool.init(gpa);
        defer pool.deinit(gpa);
        const goal = try pool.add_atom(gpa, .state_pred, 0);
        const act_keep = try pool.add_atom(gpa, .action_pred, 0);
        const act_never = try pool.add_atom(gpa, .action_pred, 1);
        const sp_act = try pool.disj2(
            gpa,
            try pool.eventually(gpa, try pool.always(gpa, act_keep)),
            try pool.always(gpa, try pool.eventually(gpa, act_never)),
        );
        const prop = try pool.always(gpa, try pool.eventually(gpa, goal));
        var norm = try normalize_temporal(gpa, &pool, &.{sp_act}, &.{prop});
        defer norm.deinit(gpa);

        var graph = try test_graph(gpa, 1, &.{0}, &.{
            .{ .src = 0, .dst = 0, .act = 0 },
            .{ .src = 0, .dst = 0, .act = 2 },
        });
        defer graph.deinit(gpa);
        const m: TestModel = .{
            .state_truth = &.{0b0},
            .enabled_truth = &.{},
            .angle_act = &.{ 0, 1 },
            .allow_self_loop = true,
        };
        var cx = try expect_violation(try check_liveness(gpa, &pool, &norm, &graph, m.evaluator()));
        defer cx.deinit(gpa);
        try testing.expectEqual(@as(i32, 0), cx.loop_action);
    }

    // Part C: Deep nested SF chain reclaims popped frames (work_nodes empty at end, <= P live).
    {
        var pool = try TempExprPool.init(gpa);
        defer pool.deinit(gpa);
        var fix = try core.build_streett_prune_fixture(gpa, &pool);
        defer fix.graph.deinit(gpa);
        defer fix.norm.deinit(gpa);
        const m: TestModel = .{
            .state_truth = &.{0b0000},
            .enabled_truth = &.{ 0b0001, 0b0010 },
            .angle_act = &.{ 3, 4, 2 },
        };
        var live = try LiveGraph.build(gpa, &fix.graph);
        defer live.deinit(gpa);
        var chk = try Checker.init(gpa, &pool, &fix.graph, &live, m.evaluator());
        defer chk.deinit();
        var prod = try liveness.build_product(&chk, &fix.norm.groups.items[0].tableau);
        defer prod.deinit(gpa);
        var search = try Search.init(&chk, &fix.norm, &fix.norm.groups.items[0].tableau, &prod);
        defer search.deinit();
        try search.reset(fix.norm.range_lits(fix.norm.pems.items[0].ea), &.{0});
        var cx = (try search.run()).?;
        defer cx.deinit(gpa);
        try testing.expectEqual(@as(i32, 2), cx.loop_action);
        try testing.expect(search.sub.work_nodes.items.len <= prod.node_count());
    }
}

test "T1616: shared ENABLED precheck copies valid words, shares 1-bit rows, and discards on error" {
    const Ctx = struct {
        calls: u32 = 0,
        last_s: u32 = 0,
        fail_at: u32 = liveness.invalid_id,
        fn enabled_cb(raw: *const anyopaque, s: u32, id: u32) liveness.EvalError!bool {
            assert(id == 0);
            const self: *@This() = @ptrCast(@alignCast(@constCast(raw)));
            if (self.calls > 0) assert(s > self.last_s);
            self.last_s = s;
            self.calls += 1;
            if (s == self.fail_at) return error.EvalFailed;
            return (s % 2) == 1;
        }
    };
    const gpa = testing.allocator;
    const Checker = liveness.Checker;
    var pool = try TempExprPool.init(gpa);
    defer pool.deinit(gpa);
    const p = try pool.add_atom(gpa, .state_pred, 0);
    const en = try pool.add_atom(gpa, .enabled_angle, 0);
    const act = try pool.add_atom(gpa, .action_pred, 0);
    const wf = try pool.weak_fair(gpa, en, act);
    const prop = try pool.eventually(gpa, p);
    var norm = try normalize_temporal(gpa, &pool, &.{wf}, &.{prop});
    defer norm.deinit(gpa);

    var graph = try test_graph(gpa, 130, &.{0}, &.{.{ .src = 0, .dst = 1, .act = 0 }});
    defer graph.deinit(gpa);
    var live = try LiveGraph.build(gpa, &graph);
    defer live.deinit(gpa);

    // Partial: words 0 and 2 valid (valid FALSE at state 0), word 1 (states 64..127) missing.
    const p_bits = [_]u64{ 0b1010, 0, 0b01 };
    const p_valid = [_]u64{0b101};
    const empty_slices = [_][]const u64{&.{}};
    const partials = [_]liveness.BitTable.Partial{.{ .bits = &p_bits, .valid = &p_valid }};
    var ctx: Ctx = .{};
    const dummy: TestModel = .{ .state_truth = &.{0}, .enabled_truth = &.{}, .angle_act = &.{0} };
    var ev = dummy.evaluator();
    ev.ctx = &ctx;
    ev.enabled_angle_fn = Ctx.enabled_cb;
    ev.enabled_bits = .{ .slices = &empty_slices, .partial = &partials };

    var chk = try Checker.init(gpa, &pool, &graph, &live, ev);
    defer chk.deinit();
    var shared: liveness.SharedEnabledBits = .{};
    defer shared.deinit(gpa);
    const elig = [_]bool{true};
    try chk.precheck_enabled_shared(&elig, &shared);
    try testing.expectEqual(@as(u32, 64), ctx.calls);
    try testing.expectEqual(@as(usize, 1), shared.owned.len);
    const view = shared.view();
    try testing.expect(view.all_valid(0));
    try testing.expectEqual(@as(?bool, false), view.lookup(0, 0));
    try testing.expectEqual(@as(?bool, true), view.lookup(0, 1));
    try testing.expectEqual(@as(?bool, false), view.lookup(0, 64));
    try testing.expectEqual(@as(?bool, true), view.lookup(0, 65));
    try testing.expectEqual(@as(?bool, true), view.lookup(0, 128));

    // Fresh worker checker using published view makes 0 callbacks & allocates 0 state_cache.
    var worker_ev = ev;
    worker_ev.enabled_bits = view;
    var wchk = try Checker.init(gpa, &pool, &graph, &live, worker_ev);
    defer wchk.deinit();
    for (0..130) |s| _ = try wchk.eval_pred(en, @intCast(s), null);
    try testing.expectEqual(@as(u32, 64), ctx.calls);
    try testing.expectEqual(@as(usize, 0), wchk.state_cache[1].items.len);

    // Fully valid input allocates zero extra rows.
    var shared_noop: liveness.SharedEnabledBits = .{};
    defer shared_noop.deinit(gpa);
    try wchk.precheck_enabled_shared(&elig, &shared_noop);
    try testing.expectEqual(@as(usize, 0), shared_noop.owned.len);

    // Ineligible (impure) atom is not published.
    const inelig = [_]bool{false};
    var ctx_imp: Ctx = .{};
    var ev_imp = ev;
    ev_imp.ctx = &ctx_imp;
    var chk_imp = try Checker.init(gpa, &pool, &graph, &live, ev_imp);
    defer chk_imp.deinit();
    var shared_imp: liveness.SharedEnabledBits = .{};
    defer shared_imp.deinit(gpa);
    try chk_imp.precheck_enabled_shared(&inelig, &shared_imp);
    try testing.expectEqual(@as(usize, 0), shared_imp.owned.len);

    // Failure discards partial work and preserves first fault state.
    var ctx_err: Ctx = .{ .fail_at = 70 };
    var ev_err = ev;
    ev_err.ctx = &ctx_err;
    var chk_err = try Checker.init(gpa, &pool, &graph, &live, ev_err);
    defer chk_err.deinit();
    var shared_err: liveness.SharedEnabledBits = .{};
    defer shared_err.deinit(gpa);
    try testing.expectError(error.EvalFailed, chk_err.precheck_enabled_shared(&elig, &shared_err));
    try testing.expectEqual(@as(u32, 70), ctx_err.last_s);
    try testing.expectEqual(@as(usize, 0), shared_err.owned.len);
}
