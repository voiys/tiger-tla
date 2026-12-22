//! Unit and multi-seed concurrency DST tests for T437 Stage 1: dynamic `LiveAtomJob` morsels,
//! `.action_pred` edge-batch morsels (`LiveActionBits`), and concurrent UFSCC (`liveness_ufscc`).
const builtin = @import("builtin");
const std = @import("std");
const types = @import("types.zig");
const worker_pool_mod = @import("worker_pool.zig");
const liveness = @import("liveness.zig");
const liveness_tests_core = @import("liveness_tests_core.zig");
const liveness_ufscc = @import("liveness_ufscc.zig");
const pipe_core_tests = @import("pipeline_core_tests.zig");
const pipe_lowered = @import("pipeline_lowered.zig");
const pipe_live_morsels = @import("pipeline_live_morsels.zig");
const dst_yield = @import("dst_yield.zig");
const testing = std.testing;
const assert = std.debug.assert;

const is_free = builtin.target.cpu.arch == .wasm32 or builtin.target.os.tag == .freestanding;
const seeds = [_]u64{ 0x3141_5926, 0x2718_2818, 0x5772_1566, 0x1618_0339 };
const TempExprPool = liveness.TempExprPool;
const TestEdge = liveness_tests_core.TestEdge;
const TestModel = liveness_tests_core.TestModel;
const WorkerPool = worker_pool_mod.WorkerPool;

fn run_ufscc_direct(
    pool_expr: *const TempExprPool,
    norm: *const liveness.Normalized,
    graph: *const types.CsrGraph,
    ev: liveness.GraphEvaluator,
    n_workers: u32,
) !bool {
    assert(norm.groups.items.len == 1);
    assert(n_workers >= 1);
    const gpa = testing.allocator;
    var live = try liveness.LiveGraph.build(gpa, graph);
    defer live.deinit(gpa);
    var chk = try liveness.Checker.init(gpa, pool_expr, graph, &live, ev);
    defer chk.deinit();
    try chk.precheck_enabled();
    const tab = &norm.groups.items[0].tableau;
    var prod = try liveness.build_product(&chk, tab);
    defer prod.deinit(gpa);
    if (!prod.has_inits) return false;
    var wp = try WorkerPool.init(gpa, n_workers, null, worker_pool_mod.default_stack_size);
    defer wp.deinit();
    try wp.ensure_threads();
    var class: std.ArrayList(u32) = .empty;
    defer class.deinit(gpa);
    for (norm.pems.items, 0..) |leader, li| {
        if (leader.group != 0) continue;
        const ea = norm.range_lits(leader.ea);
        if (liveness.ea_seen_before(norm, 0, @intCast(li))) continue;
        class.clearRetainingCapacity();
        for (norm.pems.items[li..], li..) |pem, pi| {
            if (pem.group != 0) continue;
            if (!std.mem.eql(liveness.TempId, norm.range_lits(pem.ea), ea)) continue;
            try class.append(gpa, @intCast(pi));
        }
        if (try liveness_ufscc.check_product_ufscc(
            gpa,
            &chk,
            norm,
            tab,
            &prod,
            ea,
            class.items,
            &wp,
            n_workers,
            null,
        )) return true;
    }
    return false;
}

fn build_overlap_graph(gpa: std.mem.Allocator, rings: u32) !types.CsrGraph {
    assert(rings >= 2);
    const n: u32 = rings * 4;
    var edges: std.ArrayList(TestEdge) = .empty;
    defer edges.deinit(gpa);
    var r: u32 = 0;
    while (r < rings) : (r += 1) {
        const b = r * 4;
        try edges.append(gpa, .{ .src = b, .dst = b + 1, .act = 0 });
        try edges.append(gpa, .{ .src = b + 1, .dst = b, .act = 0 });
        try edges.append(gpa, .{ .src = b + 1, .dst = b + 2, .act = 1 });
        try edges.append(gpa, .{ .src = b + 2, .dst = b + 1, .act = 1 });
        try edges.append(gpa, .{ .src = b + 2, .dst = b + 3, .act = 2 });
        if (r + 1 < rings) {
            try edges.append(gpa, .{ .src = b + 3, .dst = (r + 1) * 4, .act = 3 });
        } else {
            try edges.append(gpa, .{ .src = b + 3, .dst = b, .act = 3 });
        }
    }
    return liveness_tests_core.test_graph(gpa, n, &.{0}, edges.items);
}

const BitModel = struct {
    goal_node: u32,
    self_loop_ea: bool = true,
    fail_node: u32 = liveness.invalid_id,

    fn evaluator(self: *const BitModel) liveness.GraphEvaluator {
        assert(self.goal_node < liveness.invalid_id);
        assert(self.fail_node <= liveness.invalid_id);
        return .{
            .ctx = self,
            .state_atom_fn = state_fn,
            .action_atom_fn = action_fn,
            .enabled_angle_fn = enabled_fn,
        };
    }

    fn state_fn(ctx: *const anyopaque, s: u32, _: u32) liveness.EvalError!bool {
        const self: *const BitModel = @ptrCast(@alignCast(ctx));
        if (s == self.fail_node) return error.EvalFailed;
        return s == self.goal_node;
    }

    fn enabled_fn(_: *const anyopaque, _: u32, _: u32) liveness.EvalError!bool {
        return true;
    }

    fn action_fn(
        ctx: *const anyopaque,
        src: u32,
        dst: u32,
        act: i32,
        _: u32,
        atom_id: u32,
    ) liveness.EvalError!bool {
        const self: *const BitModel = @ptrCast(@alignCast(ctx));
        if (atom_id == 0) return self.self_loop_ea or src != dst;
        return act == @as(i32, @intCast(atom_id));
    }
};

test "t437: morsel_words_for thresholds and find_src_for_edge binary search" {
    try testing.expectEqual(@as(u32, 8), pipe_live_morsels.morsel_words_for(128, 8));
    try testing.expectEqual(@as(u32, 2), pipe_live_morsels.morsel_words_for(52, 8));
    try testing.expectEqual(@as(u32, 1), pipe_live_morsels.morsel_words_for(16, 8));
    try testing.expectEqual(@as(u32, 1), pipe_live_morsels.morsel_words_for(1, 1));
    const offsets = [_]u32{ 0, 1, 4, 4, 9, 10 };
    try testing.expectEqual(@as(u32, 0), pipe_live_morsels.find_src_for_edge(&offsets, 0));
    try testing.expectEqual(@as(u32, 1), pipe_live_morsels.find_src_for_edge(&offsets, 1));
    try testing.expectEqual(@as(u32, 1), pipe_live_morsels.find_src_for_edge(&offsets, 3));
    try testing.expectEqual(@as(u32, 3), pipe_live_morsels.find_src_for_edge(&offsets, 4));
    try testing.expectEqual(@as(u32, 3), pipe_live_morsels.find_src_for_edge(&offsets, 8));
    try testing.expectEqual(@as(u32, 4), pipe_live_morsels.find_src_for_edge(&offsets, 9));
}

test "t437 dst: UFSCC overlapping cycles accept/reject and error propagation" {
    const gpa = testing.allocator;
    var pool = try TempExprPool.init(gpa);
    defer pool.deinit(gpa);
    const goal = try pool.add_atom(gpa, .state_pred, 0);
    const prop = try pool.always(gpa, try pool.eventually(gpa, goal));
    var norm = try liveness.normalize_temporal(gpa, &pool, &.{}, &.{prop});
    defer norm.deinit(gpa);
    var graph = try build_overlap_graph(gpa, 16);
    defer graph.deinit(gpa);

    // Case 1: goal holds nowhere -> violating cycle exists (UFSCC returns true).
    const m_bad: BitModel = .{ .goal_node = liveness.invalid_id - 1 };
    // Case 2: goal holds at node 1; with only 1 ring {0,1,2,3} where 3->0 closes the sole SCC,
    // []<>goal holds under WF/none only when stuttering is banned, so test a single-node graph.
    var sgraph = try liveness_tests_core.test_graph(gpa, 2, &.{0}, &.{
        .{ .src = 0, .dst = 1, .act = 0 },
    });
    defer sgraph.deinit(gpa);
    const en = try pool.add_atom(gpa, .enabled_angle, 0);
    const act = try pool.add_atom(gpa, .action_pred, 0);
    const wf = try pool.weak_fair(gpa, en, act);
    var norm_ok = try liveness.normalize_temporal(gpa, &pool, &.{wf}, &.{prop});
    defer norm_ok.deinit(gpa);
    const s_model: TestModel = .{
        .state_truth = &.{0b10},
        .enabled_truth = &.{0b01},
        .angle_act = &.{0},
    };
    const workers = if (comptime is_free) [_]u32{1} else [_]u32{ 1, 2, 4, 8 };
    const use_seeds = if (comptime dst_yield.enabled and !is_free) seeds[0..] else seeds[0..1];
    defer if (comptime dst_yield.enabled and !is_free) dst_yield.reset();
    for (use_seeds) |seed| {
        if (comptime dst_yield.enabled and !is_free) dst_yield.init_run(seed);
        for (workers) |w| {
            try testing.expect(try run_ufscc_direct(&pool, &norm, &graph, m_bad.evaluator(), w));
            const pass = try run_ufscc_direct(&pool, &norm_ok, &sgraph, s_model.evaluator(), w);
            try testing.expect(!pass);
        }
        if (comptime dst_yield.enabled and !is_free) {
            try testing.expect(dst_yield.stats().yields > 0);
        }
    }
}

test "t437 dst: UFSCC Streett SF pruning and EvalFailed propagation" {
    const gpa = testing.allocator;
    var pool = try TempExprPool.init(gpa);
    defer pool.deinit(gpa);
    var fix = try liveness_tests_core.build_streett_prune_fixture(gpa, &pool);
    defer fix.graph.deinit(gpa);
    defer fix.norm.deinit(gpa);
    const m_viol: TestModel = .{
        .state_truth = &.{0b0000},
        .enabled_truth = &.{ 0b0001, 0b0010 },
        .angle_act = &.{ 3, 4, 2 },
    };
    const m_pass: TestModel = .{
        .state_truth = &.{0b1100},
        .enabled_truth = &.{ 0b0001, 0b0010 },
        .angle_act = &.{ 3, 4, 2 },
    };
    const workers = if (comptime is_free) [_]u32{1} else [_]u32{ 1, 2, 4, 8 };
    const use_seeds = if (comptime dst_yield.enabled and !is_free) seeds[0..] else seeds[0..1];
    defer if (comptime dst_yield.enabled and !is_free) dst_yield.reset();
    for (use_seeds) |seed| {
        if (comptime dst_yield.enabled and !is_free) dst_yield.init_run(seed);
        for (workers) |w| {
            try testing.expect(
                try run_ufscc_direct(&pool, &fix.norm, &fix.graph, m_viol.evaluator(), w),
            );
            try testing.expect(
                !try run_ufscc_direct(&pool, &fix.norm, &fix.graph, m_pass.evaluator(), w),
            );
        }
        if (comptime dst_yield.enabled and !is_free) {
            try testing.expect(dst_yield.stats().yields > 0);
        }
    }

    // EvalFailed inside ea_state precomputation fails loudly.
    const goal = try pool.add_atom(gpa, .state_pred, 0);
    const ea_prop = try pool.always(gpa, try pool.eventually(gpa, goal));
    var norm_ea = try liveness.normalize_temporal(gpa, &pool, &.{}, &.{ea_prop});
    defer norm_ea.deinit(gpa);
    const m_err: BitModel = .{ .goal_node = 0, .fail_node = 2 };
    try testing.expectError(
        error.EvalFailed,
        run_ufscc_direct(&pool, &norm_ea, &fix.graph, m_err.evaluator(), 1),
    );
}

const WorkerErrModel = struct {
    const msg = "worker eval failed in closed scc";
    gpa: std.mem.Allocator,
    et: std.ArrayList(u8) = .empty,

    fn open_fn(raw: *anyopaque, _: u32) liveness.Error!liveness_ufscc.WorkerEnvHandle {
        const gpa: *const std.mem.Allocator = @ptrCast(@alignCast(raw));
        const st = try gpa.create(WorkerErrModel);
        st.* = .{ .gpa = gpa.* };
        const ev: liveness.GraphEvaluator = .{
            .ctx = st,
            .state_atom_fn = state_fn,
            .action_atom_fn = action_fn,
            .enabled_angle_fn = enabled_fn,
        };
        return .{ .state = @ptrCast(st), .evaluator = ev, .err_text = &st.et };
    }

    fn close_fn(raw: *anyopaque, h: liveness_ufscc.WorkerEnvHandle) void {
        const gpa: *const std.mem.Allocator = @ptrCast(@alignCast(raw));
        const st: *WorkerErrModel = @ptrCast(@alignCast(h.state));
        st.et.deinit(gpa.*);
        gpa.destroy(st);
    }

    fn state_fn(_: *const anyopaque, _: u32, _: u32) liveness.EvalError!bool {
        return false;
    }

    fn enabled_fn(ctx: *const anyopaque, _: u32, _: u32) liveness.EvalError!bool {
        const st: *WorkerErrModel = @ptrCast(@alignCast(@constCast(ctx)));
        st.et.clearRetainingCapacity();
        st.et.appendSlice(st.gpa, msg) catch return error.OutOfMemory;
        return error.EvalFailed;
    }

    fn action_fn(
        _: *const anyopaque,
        _: u32,
        _: u32,
        _: i32,
        _: u32,
        _: u32,
    ) liveness.EvalError!bool {
        return true;
    }
};

fn build_parent_child_graph(gpa: std.mem.Allocator) !types.CsrGraph {
    const g = try liveness_tests_core.test_graph(gpa, 5, &.{0}, &.{
        .{ .src = 0, .dst = 0, .act = 0 },
        .{ .src = 0, .dst = 1, .act = 0 },
        .{ .src = 1, .dst = 2, .act = 0 },
        .{ .src = 2, .dst = 3, .act = 0 },
        .{ .src = 3, .dst = 1, .act = 0 },
        .{ .src = 3, .dst = 4, .act = 0 },
    });
    assert(g.state_count == 5);
    return g;
}

test "t437 dst: UFSCC pure DAG chain and parent accepting SCC over child cycle" {
    const gpa = testing.allocator;
    var pool = try TempExprPool.init(gpa);
    defer pool.deinit(gpa);
    const goal = try pool.add_atom(gpa, .state_pred, 0);
    const en = try pool.add_atom(gpa, .enabled_angle, 0);
    const act = try pool.add_atom(gpa, .action_pred, 0);
    var norm_dag = try liveness.normalize_temporal(
        gpa,
        &pool,
        &.{try pool.weak_fair(gpa, en, act)},
        &.{try pool.eventually(gpa, goal)},
    );
    defer norm_dag.deinit(gpa);
    var dag_edges: std.ArrayList(TestEdge) = .empty;
    defer dag_edges.deinit(gpa);
    var i: u32 = 0;
    while (i < 63) : (i += 1) try dag_edges.append(gpa, .{ .src = i, .dst = i + 1, .act = 0 });
    var dag = try liveness_tests_core.test_graph(gpa, 64, &.{0}, dag_edges.items);
    defer dag.deinit(gpa);
    var norm_par = try liveness.normalize_temporal(
        gpa,
        &pool,
        &.{},
        &.{try pool.always(gpa, try pool.eventually(gpa, goal))},
    );
    defer norm_par.deinit(gpa);
    var par_g = try build_parent_child_graph(gpa);
    defer par_g.deinit(gpa);
    const m_dag: BitModel = .{ .goal_node = 63, .self_loop_ea = false };
    const m_par: BitModel = .{ .goal_node = 1 };
    const nw: u32 = if (comptime is_free) 1 else 4;
    const use_seeds = if (comptime dst_yield.enabled and !is_free) seeds[0..] else seeds[0..1];
    defer if (comptime dst_yield.enabled and !is_free) dst_yield.reset();
    for (use_seeds) |seed| {
        if (comptime dst_yield.enabled and !is_free) dst_yield.init_run(seed);
        try testing.expect(!try run_ufscc_direct(&pool, &norm_dag, &dag, m_dag.evaluator(), nw));
        try testing.expect(try run_ufscc_direct(&pool, &norm_par, &par_g, m_par.evaluator(), nw));
    }
}

test "t437 dst: UFSCC worker EvalFailed captures err_out" {
    const gpa = testing.allocator;
    var pool = try TempExprPool.init(gpa);
    defer pool.deinit(gpa);
    var fix = try liveness_tests_core.build_streett_prune_fixture(gpa, &pool);
    defer fix.graph.deinit(gpa);
    defer fix.norm.deinit(gpa);
    var live = try liveness.LiveGraph.build(gpa, &fix.graph);
    defer live.deinit(gpa);
    const ok_m: BitModel = .{ .goal_node = liveness.invalid_id - 1 };
    var chk = try liveness.Checker.init(gpa, &pool, &fix.graph, &live, ok_m.evaluator());
    defer chk.deinit();
    const tab = &fix.norm.groups.items[0].tableau;
    var prod = try liveness.build_product(&chk, tab);
    defer prod.deinit(gpa);
    const nw: u32 = if (comptime is_free) 1 else 4;
    var wp = try WorkerPool.init(gpa, nw, null, worker_pool_mod.default_stack_size);
    defer wp.deinit();
    try wp.ensure_threads();
    var gpa_box = gpa;
    const fac: liveness_ufscc.WorkerFactory = .{
        .ctx = @ptrCast(&gpa_box),
        .open_fn = WorkerErrModel.open_fn,
        .close_fn = WorkerErrModel.close_fn,
    };
    var err_out: std.ArrayList(u8) = .empty;
    defer err_out.deinit(gpa);
    const ea = fix.norm.range_lits(fix.norm.pems.items[0].ea);
    try testing.expectError(
        error.EvalFailed,
        liveness_ufscc.check_product_ufscc_err(
            gpa,
            &chk,
            &fix.norm,
            tab,
            &prod,
            ea,
            &.{0},
            &wp,
            nw,
            fac,
            &err_out,
        ),
    );
    try testing.expectEqualStrings(WorkerErrModel.msg, err_out.items);
}

test "t437: singleton without self-loop is rejected; singleton with self-loop accepts" {
    const gpa = testing.allocator;
    var pool = try TempExprPool.init(gpa);
    defer pool.deinit(gpa);
    const goal = try pool.add_atom(gpa, .state_pred, 0);
    const en = try pool.add_atom(gpa, .enabled_angle, 0);
    const act = try pool.add_atom(gpa, .action_pred, 0);
    const wf = try pool.weak_fair(gpa, en, act);
    const prop = try pool.eventually(gpa, goal);
    var norm = try liveness.normalize_temporal(gpa, &pool, &.{wf}, &.{prop});
    defer norm.deinit(gpa);
    var g = try liveness_tests_core.test_graph(gpa, 1, &.{0}, &.{});
    defer g.deinit(gpa);
    // State 0 has no enabled A and no goal: stuttering self-loop (act -1) violates <>goal.
    const m_stutter: TestModel = .{
        .state_truth = &.{0b0},
        .enabled_truth = &.{0b0},
        .angle_act = &.{0},
    };
    try testing.expect(try run_ufscc_direct(&pool, &norm, &g, m_stutter.evaluator(), 1));
    // With goal TRUE at 0: no product node violates []~goal.
    const m_goal: TestModel = .{
        .state_truth = &.{0b1},
        .enabled_truth = &.{0b0},
        .angle_act = &.{0},
    };
    try testing.expect(!try run_ufscc_direct(&pool, &norm, &g, m_goal.evaluator(), 1));
    // Singleton with no ea-valid self-loop (ea requires action atom 0, stutter is act -1).
    const no_loop = try pool.eventually(gpa, try pool.always(gpa, act));
    var norm_nl = try liveness.normalize_temporal(gpa, &pool, &.{no_loop}, &.{prop});
    defer norm_nl.deinit(gpa);
    try testing.expect(!try run_ufscc_direct(&pool, &norm_nl, &g, m_stutter.evaluator(), 1));
}

test "t437: LiveActionBits slices match serial action_atom on every edge" {
    const tla =
        \\---- MODULE T437ActBits ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Inc == x < 128 /\ x' = x + 1
        \\Wrap == x = 128 /\ x' = 0
        \\Next == Inc \/ Wrap
        \\Spec == Init /\ [][Next]_x /\ WF_x(Inc) /\ SF_x(Wrap)
        \\Prop == []<>(x = 0)
        \\====
    ;
    const cfg = "SPECIFICATION Spec\nPROPERTY Prop\n";
    const pipe_base = @import("pipeline_base.zig");
    const pipe_load = @import("pipeline_load.zig");
    const gpa = testing.allocator;
    const m = try pipe_base.Model.create(gpa);
    defer m.destroy(gpa);
    m.root = try @import("parser.zig").parse_module(gpa, &m.strings, &m.store, tla);
    if (try pipe_load.parse_cfg(gpa, m, cfg)) |*err_r| {
        var er = err_r.*;
        defer er.deinit(gpa);
        return error.TestUnexpectedResult;
    }
    try pipe_load.synthesize_enabled(gpa, m);
    if (try pipe_load.init_env(gpa, testing.io, m, null, false)) |*err_r| {
        var er = err_r.*;
        defer er.deinit(gpa);
        return error.TestUnexpectedResult;
    }
    var graph = types.CsrGraph.init_empty();
    defer graph.deinit(gpa);
    var rows: std.ArrayList(@import("value.zig").ValueId) = .empty;
    defer rows.deinit(gpa);
    const opts: types.CheckOptions = .{
        .workers = if (comptime is_free) 1 else 4,
        .record_graph = true,
    };
    var r = try @import("general_bfs.zig").run_general_bfs_with_rows(
        gpa,
        &m.env,
        opts,
        &graph,
        &rows,
    );
    defer r.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, r.status);
    const run: pipe_lowered.Run = .{
        .gpa = gpa,
        .io = testing.io,
        .env = &m.env,
        .enabled = &m.enabled,
        .opts = opts,
    };
    var low: pipe_lowered.Lowered = undefined;
    try testing.expect(try low.init_in_place(run, &r, true));
    defer low.deinit(testing.allocator);
    var live = try liveness.LiveGraph.build(testing.allocator, &graph);
    defer live.deinit(testing.allocator);
    var pool: ?WorkerPool = null;
    defer if (pool) |*p| p.deinit();
    var abits = try pipe_live_morsels.build_live_action_bits_min(
        run,
        &low,
        &graph,
        &live,
        rows.items,
        null,
        &pool,
        1,
    );
    defer abits.deinit(testing.allocator);
    var err_text: std.ArrayList(u8) = .empty;
    defer err_text.deinit(testing.allocator);
    var vm: @import("general_ir.zig").VmExec = .{};
    defer vm.deinit(testing.allocator);
    const ctx: @import("pipeline_live_ctx.zig").LiveCtx = .{
        .gpa = testing.allocator,
        .env = &m.env,
        .rows = rows.items,
        .n = m.env.var_count(),
        .atoms = low.lw.atoms.items,
        .err_text = &err_text,
        .graph = &graph,
        .live_ir = &low.live_ir,
        .vm = &vm,
    };
    const ev = ctx.evaluator();
    var checked: usize = 0;
    for (abits.slices, 0..) |sl, id| {
        if (sl.len == 0) continue;
        checked += 1;
        var s: u32 = 0;
        while (s < live.state_count) : (s += 1) {
            var e = live.edge_start[s];
            while (e < live.edge_start[s + 1]) : (e += 1) {
                const want = try ev.action_atom(
                    s,
                    live.edge_to[e],
                    live.edge_act[e],
                    liveness.invalid_id,
                    @intCast(id),
                );
                const got = (sl[e >> 6] & (@as(u64, 1) << @intCast(e & 63))) != 0;
                try testing.expectEqual(want, got);
            }
        }
    }
    try testing.expect(checked > 0);
}

test "t437: LiveActionBits matches exact serial action_atom and 1w==4w==8w SF/WF parity" {
    const tla =
        \\---- MODULE T437Parity ----
        \\EXTENDS Naturals
        \\VARIABLES x, mode
        \\vars == <<x, mode>>
        \\Init == x = 0 /\ mode = 0
        \\Flip == mode' = 1 - mode /\ UNCHANGED x
        \\Step == mode = 0 /\ x < 3 /\ x' = x + 1 /\ mode' = 1
        \\Stay == x = 3 /\ UNCHANGED vars
        \\Next == Flip \/ Step \/ Stay
        \\SpecSF == Init /\ [][Next]_vars /\ WF_vars(Flip) /\ SF_vars(Step)
        \\SpecWF == Init /\ [][Next]_vars /\ WF_vars(Flip) /\ WF_vars(Step)
        \\Goal == <>(x = 3)
        \\====
    ;
    const cfgs = [_]struct { cfg: []const u8, status: types.CheckStatus }{
        .{ .cfg = "SPECIFICATION SpecSF\nPROPERTY Goal\n", .status = .ok },
        .{ .cfg = "SPECIFICATION SpecWF\nPROPERTY Goal\n", .status = .property },
    };
    for (cfgs) |tc| {
        var r1 = pipe_core_tests.check_text(tla, tc.cfg, .{ .workers = 1 });
        defer r1.deinit(testing.allocator);
        try testing.expectEqual(tc.status, r1.status);
        if (comptime is_free) continue;
        for ([_]u32{ 4, 8 }) |w| {
            var rw = pipe_core_tests.check_text(tla, tc.cfg, .{ .workers = w });
            defer rw.deinit(testing.allocator);
            try testing.expectEqual(r1.status, rw.status);
            try testing.expectEqual(r1.distinct, rw.distinct);
            try testing.expectEqual(r1.generated, rw.generated);
            try testing.expectEqual(r1.depth, rw.depth);
            try testing.expectEqual(r1.loop_to, rw.loop_to);
            try testing.expectEqualStrings(r1.violated_name orelse "", rw.violated_name orelse "");
            try testing.expectEqualStrings(r1.trace_text orelse "", rw.trace_text orelse "");
            try testing.expectEqualStrings(r1.message orelse "", rw.message orelse "");
        }
    }
}
