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
    try testing.expectEqual(@as(i32, -1), chk.live.edge_act[0]);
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
        const e0 = chk.live.edge_start[s];
        const act_exp = chk.live.edge_act[e0] == 1;
        try testing.expectEqual(act_exp, try chk.eval_atom(1, @intCast(s), e0));
        try testing.expectEqual(act_exp, try chk.eval_atom(1, @intCast(s), e0));
    }
    try testing.expectEqual(@as(usize, 4), chk.state_cache[0].items.len);
    try testing.expectEqual(
        (@as(usize, chk.live.edge_count()) + 3) / 4,
        chk.edge_cache[1].items.len,
    );
}
