//! Core unit tests and shared synthetic fixtures for `liveness.zig`.
const std = @import("std");
const assert = std.debug.assert;
const liveness = @import("liveness.zig");
const types = @import("types.zig");

const testing = std.testing;
const TempExprPool = liveness.TempExprPool;
const TempKind = liveness.TempKind;
const FormKind = liveness.FormKind;
const GraphEvaluator = liveness.GraphEvaluator;
const EvalError = liveness.EvalError;
const Verdict = liveness.Verdict;
const Counterexample = liveness.Counterexample;
const LiveGraph = liveness.LiveGraph;
const Checker = liveness.Checker;
const invalid_id = liveness.invalid_id;
const level_action = liveness.level_action;
const level_temporal = liveness.level_temporal;
const normalize_temporal = liveness.normalize_temporal;
const check_liveness = liveness.check_liveness;

pub const TestEdge = struct {
    src: u32,
    dst: u32,
    act: i32,
};

pub fn test_graph(
    gpa: std.mem.Allocator,
    state_count: u32,
    inits: []const u32,
    edges: []const TestEdge,
) !types.CsrGraph {
    assert(state_count > 0);
    assert(inits.len > 0);
    const offsets = try gpa.alloc(u32, state_count + 1);
    @memset(offsets, 0);
    for (edges) |e| offsets[e.src + 1] += 1;
    var s: u32 = 0;
    while (s < state_count) : (s += 1) offsets[s + 1] += offsets[s];
    const dst = try gpa.alloc(u32, edges.len);
    const acts = try gpa.alloc(i32, edges.len);
    const fill = try gpa.alloc(u32, state_count);
    defer gpa.free(fill);
    @memcpy(fill, offsets[0..state_count]);
    for (edges) |e| {
        dst[fill[e.src]] = e.dst;
        acts[fill[e.src]] = e.act;
        fill[e.src] += 1;
    }
    const level = try gpa.alloc(u32, state_count);
    @memset(level, 0);
    const parent = try gpa.alloc(u32, state_count);
    @memset(parent, invalid_id);
    const in_act = try gpa.alloc(i32, state_count);
    @memset(in_act, -1);
    const graph: types.CsrGraph = .{
        .state_count = state_count,
        .init_indices = try gpa.dupe(u32, inits),
        .offsets = offsets,
        .edges = dst,
        .edge_acts = acts,
        .parent = parent,
        .level = level,
        .in_act = in_act,
    };
    graph.validate();
    return graph;
}

/// Synthetic model: state predicates and ENABLED atoms are bitmasks over state indices; an action
/// atom `<<A>>` holds on an edge labelled with its action (requiring `src != dst` unless
/// `allow_self_loop` is set).
pub const TestModel = struct {
    state_truth: []const u32,
    enabled_truth: []const u32,
    angle_act: []const i32,
    allow_self_loop: bool = false,

    pub fn evaluator(self: *const TestModel) GraphEvaluator {
        assert(self.state_truth.len < 32);
        assert(self.angle_act.len < 32);
        return .{
            .ctx = self,
            .state_atom_fn = state_atom,
            .action_atom_fn = action_atom,
            .enabled_angle_fn = enabled_angle,
        };
    }

    fn bit_atom(table: []const u32, state_idx: u32, atom_id: u32) bool {
        assert(atom_id < table.len);
        assert(state_idx < 32);
        return (table[atom_id] >> @intCast(state_idx)) & 1 == 1;
    }

    fn state_atom(ctx: *const anyopaque, state_idx: u32, atom_id: u32) EvalError!bool {
        const self: *const TestModel = @ptrCast(@alignCast(ctx));
        assert(atom_id < self.state_truth.len);
        assert(state_idx < 32);
        return bit_atom(self.state_truth, state_idx, atom_id);
    }

    fn enabled_angle(ctx: *const anyopaque, state_idx: u32, atom_id: u32) EvalError!bool {
        const self: *const TestModel = @ptrCast(@alignCast(ctx));
        assert(atom_id < self.enabled_truth.len);
        assert(state_idx < 32);
        return bit_atom(self.enabled_truth, state_idx, atom_id);
    }

    fn action_atom(
        ctx: *const anyopaque,
        src: u32,
        dst: u32,
        act_id: i32,
        _: u32,
        atom_id: u32,
    ) EvalError!bool {
        const self: *const TestModel = @ptrCast(@alignCast(ctx));
        assert(atom_id < self.angle_act.len);
        assert(src < 32);
        return act_id == self.angle_act[atom_id] and (self.allow_self_loop or src != dst);
    }
};

pub fn expect_violation(verdict: Verdict) !Counterexample {
    switch (verdict) {
        .violated => |cx| {
            assert(cx.states.len == cx.actions.len);
            assert(cx.states.len > 0);
            return cx;
        },
        .satisfied => return error.TestExpectedViolation,
    }
}

pub const StreettPruneFixture = struct {
    graph: types.CsrGraph,
    norm: liveness.Normalized,
};

/// Shared multi-SF SCC pruning fixture: `{0,1,2,3}` with unfair `0<->1`, `1<->2` and fair `2<->3`.
pub fn build_streett_prune_fixture(
    gpa: std.mem.Allocator,
    pool: *TempExprPool,
) !StreettPruneFixture {
    assert(pool.nodes.items.len < invalid_id);
    var graph = try test_graph(gpa, 4, &.{0}, &.{
        .{ .src = 0, .dst = 1, .act = 0 },
        .{ .src = 1, .dst = 0, .act = 0 },
        .{ .src = 1, .dst = 2, .act = 1 },
        .{ .src = 2, .dst = 1, .act = 1 },
        .{ .src = 2, .dst = 3, .act = 2 },
        .{ .src = 3, .dst = 2, .act = 2 },
    });
    errdefer graph.deinit(gpa);
    const goal = try pool.add_atom(gpa, .state_pred, 0);
    const en3 = try pool.add_atom(gpa, .enabled_angle, 0);
    const en4 = try pool.add_atom(gpa, .enabled_angle, 1);
    const act3 = try pool.add_atom(gpa, .action_pred, 0);
    const act4 = try pool.add_atom(gpa, .action_pred, 1);
    const act2 = try pool.add_atom(gpa, .action_pred, 2);
    const sf3 = try pool.strong_fair(gpa, en3, act3);
    const sf4 = try pool.strong_fair(gpa, en4, act4);
    const act_ea_pair = try pool.disj2(
        gpa,
        try pool.eventually(gpa, try pool.always(gpa, act2)),
        try pool.always(gpa, try pool.eventually(gpa, act3)),
    );
    const prop = try pool.always(gpa, try pool.eventually(gpa, goal));
    const norm = try normalize_temporal(gpa, pool, &.{ sf3, sf4, act_ea_pair }, &.{prop});
    assert(norm.pems.items.len == 1);
    return .{ .graph = graph, .norm = norm };
}

test "pool hash-conses, folds constants and flattens junctions" {
    const gpa = testing.allocator;
    var pool = try TempExprPool.init(gpa);
    defer pool.deinit(gpa);
    const p = try pool.add_atom(gpa, .state_pred, 7);
    const q = try pool.add_atom(gpa, .state_pred, 8);
    const p_again = try pool.add_atom(gpa, .state_pred, 7);
    try testing.expectEqual(p, p_again);
    try testing.expectEqual(p, try pool.negate(gpa, try pool.negate(gpa, p)));
    const t = try pool.bool_const(gpa, true);
    try testing.expectEqual(t, try pool.disj2(gpa, p, t));
    try testing.expectEqual(p, try pool.conj2(gpa, p, t));
    const pq = try pool.conj2(gpa, p, q);
    const pq_again = try pool.conj2(gpa, p, q);
    try testing.expectEqual(pq, pq_again);
    const nested = try pool.conj2(gpa, pq, try pool.add_atom(gpa, .state_pred, 9));
    try testing.expectEqual(@as(usize, 3), pool.kids_of(nested).len);
    try testing.expectEqual(TempKind.always, pool.node(try pool.always(gpa, t)).kind);
    const act = try pool.add_atom(gpa, .action_pred, 1);
    try testing.expectEqual(level_action, pool.level(try pool.disj2(gpa, p, act)));
    try testing.expectEqual(level_temporal, pool.level(try pool.eventually(gpa, p)));
    for (0..600) |i| _ = try pool.add_atom(gpa, .state_pred, @intCast(100 + i));
    try testing.expectEqual(p, try pool.add_atom(gpa, .state_pred, 7));
}

test "normalize: []<> and <>[] become PEM constraints" {
    const gpa = testing.allocator;
    var pool = try TempExprPool.init(gpa);
    defer pool.deinit(gpa);
    const p = try pool.add_atom(gpa, .state_pred, 0);
    const q = try pool.add_atom(gpa, .state_pred, 1);
    const ae = try pool.always(gpa, try pool.eventually(gpa, p));
    const ea = try pool.eventually(gpa, try pool.always(gpa, q));
    var norm = try normalize_temporal(gpa, &pool, &.{}, &.{ ae, ea });
    defer norm.deinit(gpa);
    // ~([]<>p /\ <>[]q) = <>[]~p \/ []<>~q: two PEMs sharing the trivial tableau.
    try testing.expectEqual(@as(usize, 2), norm.pems.items.len);
    try testing.expectEqual(@as(u32, 1), norm.branch_count());
    const first = norm.pems.items[0];
    try testing.expectEqual(@as(u32, 1), first.ea.len);
    try testing.expectEqual(try pool.negate(gpa, p), norm.range_lits(first.ea)[0]);
    const second = norm.pems.items[1];
    try testing.expectEqual(@as(u32, 1), second.ae_state.len);
    try testing.expectEqual(try pool.negate(gpa, q), norm.range_lits(second.ae_state)[0]);
    try testing.expectEqual(try pool.bool_const(gpa, true), norm.groups.items[0].tf);
}

test "normalize: WF and SF fairness split into action constraints" {
    const gpa = testing.allocator;
    var pool = try TempExprPool.init(gpa);
    defer pool.deinit(gpa);
    const en = try pool.add_atom(gpa, .enabled_angle, 0);
    const ang = try pool.add_atom(gpa, .action_pred, 0);
    const p = try pool.add_atom(gpa, .state_pred, 0);
    const wf = try pool.weak_fair(gpa, en, ang);
    const sf = try pool.strong_fair(gpa, en, ang);
    const prop = try pool.always(gpa, try pool.eventually(gpa, p));
    var weak = try normalize_temporal(gpa, &pool, &.{wf}, &.{prop});
    defer weak.deinit(gpa);
    try testing.expectEqual(@as(usize, 1), weak.pems.items.len);
    try testing.expectEqual(@as(u32, 1), weak.pems.items[0].ae_action.len);
    try testing.expectEqual(@as(u32, 1), weak.pems.items[0].ea.len);
    var strong = try normalize_temporal(gpa, &pool, &.{sf}, &.{prop});
    defer strong.deinit(gpa);
    // SF = <>[]~en \/ []<>ang: kept as a single Streett pair on 1 PEM instead of 2^k DNF split.
    try testing.expectEqual(@as(usize, 1), strong.pems.items.len);
    try testing.expectEqual(@as(u32, 1), strong.branch_count());
    try testing.expectEqual(@as(u32, 1), strong.pems.items[0].ea.len);
    try testing.expectEqual(@as(u32, 1), strong.pems.items[0].streett.len);
    const bare = try pool.always(gpa, ang);
    const outcome = normalize_temporal(gpa, &pool, &.{}, &.{bare});
    try testing.expectError(error.ActionOutsideFairness, outcome);
}

test "normalize: ~> builds a tableau with a promise" {
    const gpa = testing.allocator;
    var pool = try TempExprPool.init(gpa);
    defer pool.deinit(gpa);
    const p = try pool.add_atom(gpa, .state_pred, 0);
    const q = try pool.add_atom(gpa, .state_pred, 1);
    const lt = try pool.leads_to(gpa, p, q);
    var norm = try normalize_temporal(gpa, &pool, &.{}, &.{lt});
    defer norm.deinit(gpa);
    try testing.expectEqual(@as(u32, 1), norm.branch_count());
    const tab = &norm.groups.items[0].tableau;
    try testing.expectEqual(@as(usize, 1), tab.promises.items.len);
    try testing.expectEqual(@as(usize, 2), tab.init.items.len);
    try testing.expectEqual(@as(u32, 3), tab.particle_count());
    try testing.expectEqual(FormKind.eventually, tab.form_kinds.items[0]);
    var empty = try normalize_temporal(gpa, &pool, &.{}, &.{});
    defer empty.deinit(gpa);
    try testing.expectEqual(@as(u32, 0), empty.branch_count());
}

test "check: stuttering violation of <>Q without fairness" {
    const gpa = testing.allocator;
    var pool = try TempExprPool.init(gpa);
    defer pool.deinit(gpa);
    const q = try pool.add_atom(gpa, .state_pred, 0);
    var norm = try normalize_temporal(gpa, &pool, &.{}, &.{try pool.eventually(gpa, q)});
    defer norm.deinit(gpa);
    var graph = try test_graph(gpa, 2, &.{0}, &.{.{ .src = 0, .dst = 1, .act = 0 }});
    defer graph.deinit(gpa);
    const model: TestModel = .{ .state_truth = &.{0b10}, .enabled_truth = &.{}, .angle_act = &.{} };
    var cx = try expect_violation(try check_liveness(gpa, &pool, &norm, &graph, model.evaluator()));
    defer cx.deinit(gpa);
    try testing.expectEqualSlices(u32, &.{0}, cx.states);
    try testing.expectEqual(@as(i64, -1), cx.loop_to);
}

test "check: P ~> Q holds under WF and fails by stuttering without it" {
    const gpa = testing.allocator;
    var pool = try TempExprPool.init(gpa);
    defer pool.deinit(gpa);
    const p = try pool.add_atom(gpa, .state_pred, 0);
    const q = try pool.add_atom(gpa, .state_pred, 1);
    const en = try pool.add_atom(gpa, .enabled_angle, 0);
    const wf = try pool.weak_fair(gpa, en, try pool.add_atom(gpa, .action_pred, 0));
    const lt = try pool.leads_to(gpa, p, q);
    var graph = try test_graph(gpa, 2, &.{0}, &.{.{ .src = 0, .dst = 1, .act = 0 }});
    defer graph.deinit(gpa);
    const model: TestModel = .{
        .state_truth = &.{ 0b01, 0b10 },
        .enabled_truth = &.{0b01},
        .angle_act = &.{0},
    };
    const ev = model.evaluator();
    var fair = try normalize_temporal(gpa, &pool, &.{wf}, &.{lt});
    defer fair.deinit(gpa);
    try testing.expect(try check_liveness(gpa, &pool, &fair, &graph, ev) == .satisfied);
    var unfair = try normalize_temporal(gpa, &pool, &.{}, &.{lt});
    defer unfair.deinit(gpa);
    var cx = try expect_violation(try check_liveness(gpa, &pool, &unfair, &graph, ev));
    defer cx.deinit(gpa);
    try testing.expectEqualSlices(u32, &.{0}, cx.states);
    try testing.expectEqual(@as(i64, -1), cx.loop_to);
}

test "check: action atom in state position fails loudly" {
    const gpa = testing.allocator;
    var pool = try TempExprPool.init(gpa);
    defer pool.deinit(gpa);
    var graph = try test_graph(gpa, 1, &.{0}, &.{});
    defer graph.deinit(gpa);
    const model: TestModel = .{ .state_truth = &.{}, .enabled_truth = &.{}, .angle_act = &.{0} };
    _ = try pool.add_atom(gpa, .action_pred, 0);
    var live = try LiveGraph.build(gpa, &graph);
    defer live.deinit(gpa);
    var chk = try Checker.init(gpa, &pool, &graph, &live, model.evaluator());
    defer chk.deinit();
    const act = try pool.atom(gpa, 0, level_action);
    try testing.expectError(error.ActionInStatePosition, chk.eval_pred(act, 0, null));
    try testing.expectEqual(false, try chk.eval_pred(act, 0, 0));
    try testing.expectEqual(@as(u32, 1), chk.live.edge_count());
    try testing.expectEqual(@as(i32, -1), chk.live.edge_act_at(0, 0));
}

test "liveness 2-bit packed state and edge caches pack 4 entries per byte across boundaries" {
    const gpa = testing.allocator;
    var pool = try TempExprPool.init(gpa);
    defer pool.deinit(gpa);
    const s_atom = try pool.add_atom(gpa, .state_pred, 0);
    const e_atom = try pool.add_atom(gpa, .action_pred, 0);
    _ = s_atom;
    _ = e_atom;
    var edges: [13]TestEdge = undefined;
    for (&edges, 0..) |*e, i| {
        e.* = .{ .src = @intCast(i), .dst = @intCast((i + 1) % 13), .act = @intCast(i & 1) };
    }
    var graph = try test_graph(gpa, 13, &.{0}, &edges);
    defer graph.deinit(gpa);
    const model: TestModel = .{
        .state_truth = &.{0b1_0110_1001_0101},
        .enabled_truth = &.{},
        .angle_act = &.{1},
    };
    var live = try LiveGraph.build(gpa, &graph);
    defer live.deinit(gpa);
    var chk = try Checker.init(gpa, &pool, &graph, &live, model.evaluator());
    defer chk.deinit();
    for (0..13) |s| {
        const exp = ((model.state_truth[0] >> @intCast(s)) & 1) != 0;
        try testing.expectEqual(exp, try chk.eval_atom(0, @intCast(s), null));
        try testing.expectEqual(exp, try chk.eval_atom(0, @intCast(s), null));
        const e0 = chk.live.edge_begin(@intCast(s));
        const act_exp = chk.live.edge_act_at(@intCast(s), e0) == 1;
        try testing.expectEqual(act_exp, try chk.eval_atom(1, @intCast(s), e0));
        try testing.expectEqual(act_exp, try chk.eval_atom(1, @intCast(s), e0));
    }
    try testing.expectEqual(@as(usize, 4), chk.state_cache[0].items.len);
    try testing.expectEqual(
        (@as(usize, chk.live.edge_count()) + 3) / 4,
        chk.edge_cache[1].items.len,
    );
}

test "borrowed CSR preserves owned action ordering and stuttering lasso" {
    const gpa = testing.allocator;
    var graph = try test_graph(gpa, 3, &.{0}, &.{
        .{ .src = 0, .dst = 1, .act = 7 },
        .{ .src = 0, .dst = 1, .act = 8 },
        .{ .src = 1, .dst = 1, .act = 9 },
        .{ .src = 1, .dst = 2, .act = 10 },
    });
    defer graph.deinit(gpa);
    var empty = std.heap.FixedBufferAllocator.init(&.{});
    var view = try LiveGraph.build(empty.allocator(), &graph);
    defer view.deinit(empty.allocator());
    try testing.expect(view.borrowed);
    var owned = try LiveGraph.build_owned(gpa, &graph);
    defer owned.deinit(gpa);
    try testing.expectEqual(owned.edge_count(), view.edge_count());
    for (0..graph.state_count) |i| {
        const s: u32 = @intCast(i);
        try testing.expectEqual(owned.edge_begin(s), view.edge_begin(s));
        var e = owned.edge_begin(s);
        while (e < owned.edge_begin(s + 1)) : (e += 1) {
            try testing.expectEqual(owned.edge_dst(s, e), view.edge_dst(s, e));
            try testing.expectEqual(owned.edge_act_at(s, e), view.edge_act_at(s, e));
        }
    }
    var pool = try TempExprPool.init(gpa);
    defer pool.deinit(gpa);
    const p = try pool.add_atom(gpa, .state_pred, 0);
    const prop = try pool.always(gpa, try pool.eventually(gpa, p));
    var norm = try normalize_temporal(gpa, &pool, &.{}, &.{prop});
    defer norm.deinit(gpa);
    const model: TestModel = .{ .state_truth = &.{3}, .enabled_truth = &.{}, .angle_act = &.{} };
    const ev = model.evaluator();
    var runner = try liveness.GroupRunner.init(gpa, &pool, &graph, &owned, ev);
    defer runner.deinit();
    try runner.precheck_atoms(&norm);
    var expected = (try runner.check_group(&norm, 0)).?;
    defer expected.deinit(gpa);
    var actual = try expect_violation(try check_liveness(gpa, &pool, &norm, &graph, ev));
    defer actual.deinit(gpa);
    try testing.expectEqualSlices(u32, expected.states, actual.states);
    try testing.expectEqualSlices(i32, expected.actions, actual.actions);
    try testing.expectEqual(expected.loop_action, actual.loop_action);
    try testing.expectEqual(expected.loop_to, actual.loop_to);
    try testing.expectEqual(-1, actual.loop_to);
    graph.edge_acts[1] = 7;
    var dedup = try LiveGraph.build(gpa, &graph);
    defer dedup.deinit(gpa);
    try testing.expect(!dedup.borrowed);
    try testing.expectEqual(owned.edge_count() - 1, dedup.edge_count());
}

test "wide CSR distinguishes parallel actions and detects a duplicate across blocks" {
    const gpa = testing.allocator;
    var edges: [1030]TestEdge = undefined;
    for (&edges, 0..) |*e, i| e.* = .{ .src = 0, .dst = 0, .act = @intCast(i) };
    var graph = try test_graph(gpa, 1, &.{0}, &edges);
    defer graph.deinit(gpa);
    var view = try LiveGraph.build(gpa, &graph);
    try testing.expect(view.borrowed);
    try testing.expectEqual(edges.len + 1, view.edge_count());
    view.deinit(gpa);
    graph.edge_acts[1029] = 0;
    var owned = try LiveGraph.build(gpa, &graph);
    defer owned.deinit(gpa);
    try testing.expect(!owned.borrowed);
    try testing.expectEqual(edges.len, owned.edge_count());
}

test "T1631: unconditional live_view skips serial product BFS when all_reachable is certified" {
    const gpa = testing.allocator;
    var pool = try TempExprPool.init(gpa);
    defer pool.deinit(gpa);
    const p = try pool.add_atom(gpa, .state_pred, 0);
    const a0 = try pool.add_atom(gpa, .state_pred, 1);
    const prop = try pool.always(gpa, try pool.eventually(gpa, p));
    var norm = try normalize_temporal(gpa, &pool, &.{}, &.{prop});
    defer norm.deinit(gpa);

    // Reachable graph with multiple inits (0, 2) and accepting cycle at 1 <-> 3.
    var graph = try test_graph(gpa, 4, &.{ 0, 2 }, &.{
        .{ .src = 0, .dst = 1, .act = 0 },
        .{ .src = 1, .dst = 3, .act = 1 },
        .{ .src = 3, .dst = 1, .act = 2 },
        .{ .src = 2, .dst = 3, .act = 3 },
    });
    defer graph.deinit(gpa);
    const model: TestModel = .{
        .state_truth = &.{ 0b0101, 0b0001 },
        .enabled_truth = &.{},
        .angle_act = &.{},
    };
    const ev = model.evaluator();

    var live = try LiveGraph.build(gpa, &graph);
    defer live.deinit(gpa);
    var chk = try Checker.init(gpa, &pool, &graph, &live, ev);
    defer chk.deinit();
    chk.all_reachable = true;
    var prod = try liveness.build_product(&chk, &norm.groups.items[0].tableau);
    defer prod.deinit(gpa);
    try testing.expect(prod.live_view);
    try testing.expect(prod.all_active);
    try testing.expectEqual(@as(usize, 0), prod.active_2bit.len);

    var ref_cx = try expect_violation(
        try liveness.check_liveness_certified(gpa, &pool, &norm, &graph, ev, false),
    );
    defer ref_cx.deinit(gpa);
    var opt_cx = try expect_violation(
        try liveness.check_liveness_certified(gpa, &pool, &norm, &graph, ev, true),
    );
    defer opt_cx.deinit(gpa);
    try testing.expectEqualSlices(u32, ref_cx.states, opt_cx.states);
    try testing.expectEqualSlices(i32, ref_cx.actions, opt_cx.actions);
    try testing.expectEqual(ref_cx.loop_to, opt_cx.loop_to);
    try testing.expectEqual(ref_cx.loop_action, opt_cx.loop_action);

    // Disconnected graph: state 1 is unreachable from init 0 and violates []<>p.
    // Uncertified check_liveness MUST NOT treat state 1 as active.
    var disc = try test_graph(gpa, 2, &.{0}, &.{.{ .src = 1, .dst = 1, .act = 0 }});
    defer disc.deinit(gpa);
    const m_disc: TestModel = .{
        .state_truth = &.{0b01},
        .enabled_truth = &.{},
        .angle_act = &.{},
    };
    const disc_res = try check_liveness(gpa, &pool, &norm, &disc, m_disc.evaluator());
    try testing.expect(disc_res == .satisfied);

    // Gated init tableau (`a0 => <>p`) must keep active_2bit even when all_reachable is true.
    const gated = try pool.implies(gpa, a0, try pool.eventually(gpa, p));
    var gnorm = try normalize_temporal(gpa, &pool, &.{}, &.{gated});
    defer gnorm.deinit(gpa);
    var gprod = try liveness.build_product(&chk, &gnorm.groups.items[0].tableau);
    defer gprod.deinit(gpa);
    try testing.expect(gprod.live_view);
    try testing.expect(!gprod.all_active);
    try testing.expect(gprod.active_2bit.len > 0);

    // Unconditional 2-particle transient-init tableau (`p0 -> p1 -> p1`, empty preds):
    // verify `all_active` skips active_2bit and produces identical lasso prefix via bfs_from_inits.
    const t_const = try pool.bool_const(gpa, true);
    var tab2: liveness.Tableau = .{};
    defer tab2.deinit(gpa);
    try tab2.form_ids.append(gpa, t_const);
    try tab2.form_kinds.append(gpa, .pred);
    try tab2.form_kid_ranges.append(gpa, .{});
    try tab2.init.append(gpa, 0);
    try tab2.succ_ids.appendSlice(gpa, &.{ 1, 1 });
    try tab2.bits.appendSlice(gpa, &.{ 0, 0, 0, 0 });
    tab2.words = 1;
    try tab2.particles.appendSlice(gpa, &.{
        .{ .preds = .{}, .next = .{}, .succ = .{ .start = 0, .len = 1 }, .bits = 0 },
        .{ .preds = .{}, .next = .{}, .succ = .{ .start = 1, .len = 1 }, .bits = 2 },
    });
    var prod2_opt = try liveness.build_product(&chk, &tab2);
    defer prod2_opt.deinit(gpa);
    try testing.expect(prod2_opt.live_view);
    try testing.expect(prod2_opt.all_active);
    try testing.expectEqual(@as(usize, 0), prod2_opt.active_2bit.len);
    chk.all_reachable = false;
    var prod2_ref = try liveness.build_product(&chk, &tab2);
    defer prod2_ref.deinit(gpa);
    try testing.expect(!prod2_ref.all_active);
    const Search = @import("liveness_search.zig").Search;
    const pem = norm.pems.items[0];
    var s_ref = try Search.init(&chk, &norm, &tab2, &prod2_ref);
    defer s_ref.deinit();
    try s_ref.reset(norm.range_lits(pem.ea), &.{0});
    var cx2_ref = (try s_ref.run()).?;
    defer cx2_ref.deinit(gpa);
    var s_opt = try Search.init(&chk, &norm, &tab2, &prod2_opt);
    defer s_opt.deinit();
    try s_opt.reset(norm.range_lits(pem.ea), &.{0});
    var cx2_opt = (try s_opt.run()).?;
    defer cx2_opt.deinit(gpa);
    try testing.expectEqualSlices(u32, cx2_ref.states, cx2_opt.states);
    try testing.expectEqualSlices(i32, cx2_ref.actions, cx2_opt.actions);
    try testing.expectEqual(cx2_ref.loop_to, cx2_opt.loop_to);
    try testing.expectEqual(cx2_ref.loop_action, cx2_opt.loop_action);
}
