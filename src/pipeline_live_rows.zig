//! The final liveness check over a recorded state graph: per-atom bitsets (optionally
//! computed by worker threads), action-edge morsels, and per-group SCC / UFSCC checks.
//!
//! Extracted from `pipeline.zig` as a lower-level sibling module (never imports `pipeline.zig`).
//! No function here calls itself.
const std = @import("std");
const assert = std.debug.assert;
const eval = @import("eval.zig");
const fpset_mod = @import("general_bfs_fpset.zig");
const general_bfs = @import("general_bfs.zig");
const general_ir = @import("general_ir.zig");
const liveness = @import("liveness.zig");
const liveness_ufscc = @import("liveness_ufscc.zig");
const pipe_base = @import("pipeline_base.zig");
const pipe_live_ctx = @import("pipeline_live_ctx.zig");
const pipe_live_disk = @import("pipeline_live_disk.zig");
const pipe_live_morsels = @import("pipeline_live_morsels.zig");
const pipe_live_report = @import("pipeline_live_report.zig");
const pipe_lowered = @import("pipeline_lowered.zig");
const types = @import("types.zig");
const value = @import("value.zig");
const worker_pool_mod = @import("worker_pool.zig");

const Allocator = std.mem.Allocator;
const ValueId = value.ValueId;
const WorkerPool = worker_pool_mod.WorkerPool;
const OomError = pipe_base.OomError;
const set_failure = pipe_base.set_failure;
const live_failure = pipe_base.live_failure;
const Run = pipe_lowered.Run;
const Lowered = pipe_lowered.Lowered;
const UnchFpCache = pipe_live_ctx.UnchFpCache;
const LiveCtx = pipe_live_ctx.LiveCtx;
const ViewSteps = pipe_live_ctx.ViewSteps;
const use_online_safety_mon = pipe_live_report.use_online_safety_mon;
const check_safety_graph = pipe_live_report.check_safety_graph;
const check_safety_graph_ext = pipe_live_report.check_safety_graph_ext;
const report_violation = pipe_live_report.report_violation;

pub fn check_temporal_graph(
    run: Run,
    low: *Lowered,
    graph: *const types.CsrGraph,
    rows: []const ValueId,
    packed_graph: ?*const general_bfs.PackedGraph,
    r: *types.CheckResult,
) OomError!void {
    return check_temporal_graph_certified(run, low, graph, rows, packed_graph, false, false, r);
}

pub fn check_temporal_graph_ext(
    run: Run,
    low: *Lowered,
    graph: *const types.CsrGraph,
    rows: []const ValueId,
    packed_graph: ?*const general_bfs.PackedGraph,
    safety_done: bool,
    r: *types.CheckResult,
) OomError!void {
    const all_reachable = r.status == .ok and r.queue == 0 and graph.state_count > 0 and
        graph.init_indices.len > 0 and graph.state_count == r.distinct;
    return check_temporal_graph_certified(
        run,
        low,
        graph,
        rows,
        packed_graph,
        safety_done,
        all_reachable,
        r,
    );
}

pub fn check_temporal_graph_certified(
    run: Run,
    low: *Lowered,
    graph: *const types.CsrGraph,
    rows: []const ValueId,
    packed_graph: ?*const general_bfs.PackedGraph,
    safety_done: bool,
    all_reachable: bool,
    r: *types.CheckResult,
) OomError!void {
    assert(r.status == .ok);
    assert(packed_graph != null or rows.len == @as(usize, run.env.var_count()) * graph.state_count);
    if (graph.state_count == 0) return;
    if (graph.state_count >= 512 or low.live_ir.packed_schema_hash != 0) {
        try low.live_ir.ensure_jit(
            run.gpa,
            &run.env.pool,
            if (packed_graph) |pg| if (pg.has_packed()) &pg.schema else null else null,
        );
    }
    var pool: ?WorkerPool = null;
    defer if (pool) |*p| p.deinit();
    var atom_bits = try pipe_live_morsels.build_live_atom_bits(
        run,
        low,
        graph,
        rows,
        packed_graph,
        &pool,
    );
    defer if (!run.opts.skip_teardown) atom_bits.deinit(run.gpa);
    if (!safety_done and !run.opts.continue_on_error and
        low.safety_mon != null and !use_online_safety_mon(run, low))
    {
        try check_safety_graph_ext(run, low, graph, rows, packed_graph, atom_bits.view(), r);
        if (r.status != .ok) return;
    }
    if (low.norm.branch_count() > 0) {
        try check_rows_with_bits(
            run,
            low,
            graph,
            rows,
            packed_graph,
            atom_bits.view(),
            all_reachable,
            &pool,
            r,
        );
    }
}

/// Checks the temporal properties over `graph` (whose states have `rows`); fills `r` on failure.
pub fn check_live(
    run: Run,
    graph: *const types.CsrGraph,
    rows: []const ValueId,
    r: *types.CheckResult,
) OomError!void {
    assert(r.status == .ok);
    assert(rows.len == @as(usize, run.env.var_count()) * graph.state_count);
    var low: Lowered = undefined;
    if (!try low.init_in_place(run, r, true)) return;
    defer low.deinit(run.gpa);
    if (low.is_tautology()) {
        return set_failure(run.gpa, r, .tautology, "The temporal property is a tautology.", .{});
    }
    try check_safety_graph(run, &low, graph, rows, r);
    if (r.status != .ok or low.norm.branch_count() == 0) return;
    const all_reachable = r.status == .ok and r.queue == 0 and graph.state_count > 0 and
        graph.init_indices.len > 0 and graph.state_count == r.distinct;
    try check_rows_certified(run, &low, graph, rows, all_reachable, r);
}

/// Checks the lowered formulas with the evaluator over the permanent state rows.
pub fn check_rows(
    run: Run,
    low: *Lowered,
    graph: *const types.CsrGraph,
    rows: []const ValueId,
    r: *types.CheckResult,
) OomError!void {
    return check_rows_certified(run, low, graph, rows, false, r);
}

fn check_rows_certified(
    run: Run,
    low: *Lowered,
    graph: *const types.CsrGraph,
    rows: []const ValueId,
    all_reachable: bool,
    r: *types.CheckResult,
) OomError!void {
    assert(r.status == .ok);
    assert(rows.len == @as(usize, run.env.var_count()) * graph.state_count);
    if (graph.state_count >= 512 or low.live_ir.packed_schema_hash != 0) {
        try low.live_ir.ensure_jit(run.gpa, &run.env.pool, null);
    }
    var pool: ?WorkerPool = null;
    defer if (pool) |*p| p.deinit();
    var atom_bits = try pipe_live_morsels.build_live_atom_bits(run, low, graph, rows, null, &pool);
    defer if (!run.opts.skip_teardown) atom_bits.deinit(run.gpa);
    try check_rows_with_bits(
        run,
        low,
        graph,
        rows,
        null,
        atom_bits.view(),
        all_reachable,
        &pool,
        r,
    );
}

fn init_live_vm(opts: types.CheckOptions) general_ir.VmExec {
    assert(opts.fp_mem_mib <= std.math.maxInt(u32));
    const ms = general_ir.VmExec.memo_shift_for_workers(@max(opts.workers, 1), opts.fp_mem_mib > 0);
    assert(ms <= 7);
    return .{ .memo_scale_shift = ms };
}

fn can_check_rows_parallel(run: Run, low: *const Lowered, has_view: bool) bool {
    assert(run.env.frozen);
    assert(run.opts.workers >= 1);
    if (comptime pipe_live_morsels.is_wasm_target) return false;
    return run.opts.workers > 1 and low.norm.groups.items.len > 1 and !run.env.is_worker and
        run.env.compiled.parallel_safe and !has_view;
}

pub fn can_build_action_bits(
    run: Run,
    low: *const Lowered,
    g: *const types.CsrGraph,
    view: bool,
) bool {
    assert(run.env.frozen);
    assert(run.opts.workers >= 1);
    if (comptime pipe_live_morsels.is_wasm_target) return false;
    if (!(run.opts.workers > 1 and low.norm.branch_count() > 0 and !view and
        g.sym_succ_rows.len == 0 and !run.env.is_worker and
        run.env.var_count() <= general_ir.max_mask_vars and low.live_ir.atoms.len > 0))
    {
        return false;
    }
    var act_atoms: u64 = 0;
    for (low.lw.atoms.items) |a| {
        if (a.what == .pred and a.kind == .action_pred) act_atoms += 1;
    }
    return act_atoms > 0 and @as(u64, g.edges.len) *| act_atoms <= 1_000_000;
}

const min_action_edges: u32 = 4096;
const min_ufscc_states: u32 = 16_384;

fn can_check_single_group_ufscc(
    run: Run,
    low: *const Lowered,
    graph: *const types.CsrGraph,
    has_view: bool,
) bool {
    assert(run.env.frozen);
    assert(run.opts.workers >= 1);
    if (comptime pipe_live_morsels.is_wasm_target) return false;
    return run.opts.workers > 1 and low.norm.groups.items.len == 1 and
        graph.state_count >= min_ufscc_states and !run.env.is_worker and
        run.env.compiled.parallel_safe and !has_view;
}

const UfsccFactoryCtx = struct {
    gpa: Allocator,
    master_env: *const eval.ModelEnv,
    low: *const Lowered,
    graph: *const types.CsrGraph,
    rows: []const ValueId,
    packed_graph: ?*const general_bfs.PackedGraph,
    atom_bits: liveness.BitTable,
    enabled_bits: liveness.BitTable,
    action_bits: liveness.BitTable,
    n_vars: u32,
    memo_shift: u3,
    diameter: i64,
};

const UfsccWorkerState = struct {
    w_env: eval.ModelEnv,
    vm: general_ir.VmExec,
    err_text: std.ArrayList(u8),
    unch_cache: UnchFpCache,
    disk_ring: @import("disk_store_rows.zig").DiskPageRing,
    ctx: LiveCtx,
};

fn ufscc_open_cb(raw: *anyopaque, tid: u32) liveness.Error!liveness_ufscc.WorkerEnvHandle {
    _ = tid;
    const fc: *const UfsccFactoryCtx = @ptrCast(@alignCast(raw));
    assert(fc.n_vars == fc.master_env.var_count());
    const st = try fc.gpa.create(UfsccWorkerState);
    errdefer fc.gpa.destroy(st);
    try eval.ModelEnv.init_worker(&st.w_env, fc.gpa, fc.master_env);
    st.vm = .{ .memo_scale_shift = fc.memo_shift };
    st.err_text = .empty;
    st.unch_cache = .{};
    st.disk_ring = .{};
    st.ctx = .{
        .gpa = fc.gpa,
        .env = &st.w_env,
        .rows = fc.rows,
        .n = fc.n_vars,
        .atoms = fc.low.lw.atoms.items,
        .err_text = &st.err_text,
        .graph = fc.graph,
        .diameter = fc.diameter,
        .live_ir = &fc.low.live_ir,
        .vm = &st.vm,
        .atom_bits = fc.atom_bits,
        .enabled_bits = fc.enabled_bits,
        .action_bits = fc.action_bits,
        .packed_graph = fc.packed_graph,
        .disk_ring = &st.disk_ring,
        .unch_cache = &st.unch_cache,
    };
    return .{ .state = @ptrCast(st), .evaluator = st.ctx.evaluator(), .err_text = &st.err_text };
}

fn ufscc_close_cb(raw: *anyopaque, handle: liveness_ufscc.WorkerEnvHandle) void {
    const fc: *const UfsccFactoryCtx = @ptrCast(@alignCast(raw));
    const st: *UfsccWorkerState = @ptrCast(@alignCast(handle.state));
    assert(fc.n_vars == st.ctx.n);
    st.disk_ring.deinit(fc.gpa);
    st.unch_cache.deinit(fc.gpa);
    st.err_text.deinit(fc.gpa);
    st.vm.deinit(fc.gpa);
    st.w_env.deinit_worker();
    fc.gpa.destroy(st);
}

fn run_ufscc_group(
    run: Run,
    low: *const Lowered,
    graph: *const types.CsrGraph,
    rows: []const ValueId,
    packed_graph: ?*const general_bfs.PackedGraph,
    atom_bits: liveness.BitTable,
    enabled_bits: liveness.BitTable,
    action_bits: liveness.BitTable,
    main_ctx: *const LiveCtx,
    main_chk: *liveness.Checker,
    pool: *WorkerPool,
    nt: u32,
) liveness.Error!?liveness.Counterexample {
    assert(low.norm.groups.items.len == 1);
    assert(nt >= 1);
    var fc: UfsccFactoryCtx = .{
        .gpa = run.gpa,
        .master_env = run.env,
        .low = low,
        .graph = graph,
        .rows = rows,
        .packed_graph = packed_graph,
        .atom_bits = atom_bits,
        .enabled_bits = enabled_bits,
        .action_bits = action_bits,
        .n_vars = run.env.var_count(),
        .memo_shift = general_ir.VmExec.memo_shift_for_workers(nt, run.opts.fp_mem_mib > 0),
        .diameter = main_ctx.diameter,
    };
    const factory: liveness_ufscc.WorkerFactory = .{
        .ctx = @ptrCast(&fc),
        .open_fn = ufscc_open_cb,
        .close_fn = ufscc_close_cb,
    };
    return liveness_ufscc.check_group_ufscc(run.gpa, main_chk, &low.norm, 0, pool, nt, factory);
}

fn check_single_group_ufscc(
    run: Run,
    low: *const Lowered,
    graph: *const types.CsrGraph,
    live: *const liveness.LiveGraph,
    rows: []const ValueId,
    packed_graph: ?*const general_bfs.PackedGraph,
    atom_bits: liveness.BitTable,
    action_bits: liveness.BitTable,
    main_ctx: *const LiveCtx,
    all_reachable: bool,
    err_text: *std.ArrayList(u8),
    pool_opt: *?WorkerPool,
    r: *types.CheckResult,
) OomError!bool {
    assert(r.status == .ok);
    assert(low.norm.groups.items.len == 1);
    const gpa = run.gpa;
    const nt: u32 = @intCast(@min(@as(u32, run.opts.workers), fpset_mod.max_general_workers));
    if (!try pipe_live_morsels.ensure_live_pool(gpa, run.env.ctx.io, pool_opt, nt)) return false;
    const ev = main_ctx.evaluator();
    var shared_en: liveness.SharedEnabledBits = .{ .base = ev.enabled_bits };
    defer shared_en.deinit(gpa);
    var main_chk = liveness.Checker.init(gpa, &low.pool, graph, live, ev) catch |err| {
        try live_failure(gpa, err, err_text.items, r, run.env.pool.fault(.final_liveness));
        return true;
    };
    defer main_chk.deinit();
    main_chk.all_reachable = all_reachable;
    pipe_live_ctx.precheck_with_shared_enabled(
        gpa,
        run.env,
        low.pool.atoms.items,
        low.lw.atoms.items,
        &low.norm,
        &main_chk,
        &shared_en,
    ) catch |err| {
        try live_failure(gpa, err, err_text.items, r, run.env.pool.fault(.final_liveness));
        return true;
    };
    run.env.reset_scratch();
    const pool = &(pool_opt.*.?);
    const maybe_cx = run_ufscc_group(
        run,
        low,
        graph,
        rows,
        packed_graph,
        atom_bits,
        shared_en.view(),
        action_bits,
        main_ctx,
        &main_chk,
        pool,
        nt,
    ) catch |err| {
        try live_failure(gpa, err, err_text.items, r, run.env.pool.fault(.final_liveness));
        return true;
    };
    if (maybe_cx) |cx_in| {
        var cx = cx_in;
        defer cx.deinit(gpa);
        try report_violation(run, main_ctx, &cx, r);
    }
    return true;
}

fn check_rows_serial_live(
    run: Run,
    low: *const Lowered,
    graph: *const types.CsrGraph,
    live: *const liveness.LiveGraph,
    ctx: *const LiveCtx,
    all_reachable: bool,
    err_text: *std.ArrayList(u8),
    r: *types.CheckResult,
) OomError!void {
    assert(r.status == .ok);
    assert(live.state_count == graph.state_count);
    const gpa = run.gpa;
    var runner = liveness.GroupRunner.init(gpa, &low.pool, graph, live, ctx.evaluator()) catch |err|
        return live_failure(gpa, err, err_text.items, r, run.env.pool.fault(.final_liveness));
    defer runner.deinit();
    runner.chk.all_reachable = all_reachable;
    runner.precheck_atoms(&low.norm) catch |err|
        return live_failure(gpa, err, err_text.items, r, run.env.pool.fault(.final_liveness));
    var group: u32 = 0;
    while (group < low.norm.groups.items.len) : (group += 1) {
        const maybe_cx = runner.check_group(&low.norm, group) catch |err|
            return live_failure(gpa, err, err_text.items, r, run.env.pool.fault(.final_liveness));
        if (maybe_cx) |cx_in| {
            var cx = cx_in;
            defer cx.deinit(gpa);
            return report_violation(run, ctx, &cx, r);
        }
    }
}

fn build_live_and_action_bits(
    run: Run,
    low: *const Lowered,
    graph: *const types.CsrGraph,
    rows: []const ValueId,
    packed_graph: ?*const general_bfs.PackedGraph,
    d: *RowsDispatch,
    r: *types.CheckResult,
) OomError!bool {
    assert(r.status == .ok);
    assert(d.live_opt.* == null);
    if (!(d.want_par or d.want_ufscc or d.want_act)) return true;
    d.live_opt.* = liveness.LiveGraph.build(run.gpa, graph) catch |err| {
        try live_failure(run.gpa, err, d.err_text.items, r, run.env.pool.fault(.final_liveness));
        return false;
    };
    if (!d.want_act) return true;
    d.action_bits.* = if (packed_graph != null and packed_graph.?.has_disk())
        try pipe_live_disk.build_disk_action_bits(
            run,
            low,
            graph,
            &(d.live_opt.*.?),
            packed_graph.?,
            d.pool_opt,
        )
    else
        try pipe_live_morsels.build_live_action_bits_min(
            run,
            low,
            graph,
            &(d.live_opt.*.?),
            rows,
            packed_graph,
            d.pool_opt,
            min_action_edges,
        );
    return true;
}

fn check_rows_with_bits(
    run: Run,
    low: *const Lowered,
    graph: *const types.CsrGraph,
    rows: []const ValueId,
    packed_graph: ?*const general_bfs.PackedGraph,
    atom_bits: liveness.BitTable,
    all_reachable: bool,
    pool_opt: *?WorkerPool,
    r: *types.CheckResult,
) OomError!void {
    assert(r.status == .ok);
    assert(packed_graph != null or rows.len == @as(usize, run.env.var_count()) * graph.state_count);
    const gpa = run.gpa;
    var err_text: std.ArrayList(u8) = .empty;
    defer if (!run.opts.skip_teardown) err_text.deinit(gpa);
    var steps: ViewSteps = undefined;
    const has_view = run.env.view != null;
    if (has_view) try steps.init(gpa, run.env, graph, rows);
    defer if (has_view and !run.opts.skip_teardown) steps.deinit();
    var max_lvl: u32 = 0;
    for (graph.level) |lv| max_lvl = @max(max_lvl, lv);
    var vm = init_live_vm(run.opts);
    defer if (!run.opts.skip_teardown) vm.deinit(gpa);
    var unch_cache: UnchFpCache = .{};
    defer if (!run.opts.skip_teardown) unch_cache.deinit(gpa);
    var ctx: LiveCtx = .{
        .gpa = gpa,
        .env = run.env,
        .rows = rows,
        .n = run.env.var_count(),
        .atoms = low.lw.atoms.items,
        .err_text = &err_text,
        .steps = if (has_view) &steps else null,
        .graph = graph,
        .diameter = @intCast(max_lvl),
        .live_ir = &low.live_ir,
        .vm = &vm,
        .atom_bits = atom_bits,
        .packed_graph = packed_graph,
        .unch_cache = &unch_cache,
    };
    const is_disk = packed_graph != null and packed_graph.?.has_disk();
    const want_par = can_check_rows_parallel(run, low, has_view);
    const want_ufscc = can_check_single_group_ufscc(run, low, graph, has_view);
    const want_act = if (is_disk)
        pipe_live_disk.can_build_disk_action_bits(run, low, graph, has_view)
    else
        can_build_action_bits(run, low, graph, has_view);
    var live_opt: ?liveness.LiveGraph = null;
    defer if (live_opt) |*lv| if (!run.opts.skip_teardown) lv.deinit(gpa);
    var action_bits: pipe_live_morsels.LiveBits = .{};
    defer if (!run.opts.skip_teardown) action_bits.deinit(gpa);
    var d: RowsDispatch = .{
        .want_par = want_par,
        .want_ufscc = want_ufscc,
        .want_act = want_act,
        .all_reachable = all_reachable,
        .live_opt = &live_opt,
        .action_bits = &action_bits,
        .ctx = &ctx,
        .err_text = &err_text,
        .pool_opt = pool_opt,
    };
    return dispatch_rows(run, low, graph, rows, packed_graph, atom_bits, &d, r);
}

const RowsDispatch = struct {
    want_par: bool,
    want_ufscc: bool,
    want_act: bool,
    all_reachable: bool,
    live_opt: *?liveness.LiveGraph,
    action_bits: *pipe_live_morsels.LiveBits,
    ctx: *LiveCtx,
    err_text: *std.ArrayList(u8),
    pool_opt: *?WorkerPool,
};

fn dispatch_rows(
    run: Run,
    low: *const Lowered,
    graph: *const types.CsrGraph,
    rows: []const ValueId,
    packed_graph: ?*const general_bfs.PackedGraph,
    atom_bits: liveness.BitTable,
    d: *RowsDispatch,
    r: *types.CheckResult,
) OomError!void {
    assert(r.status == .ok);
    assert(!(d.want_par and d.want_ufscc));
    if (!try build_live_and_action_bits(run, low, graph, rows, packed_graph, d, r)) return;
    const act_v = d.action_bits.view();
    d.ctx.action_bits = act_v;
    const lv_p: ?*const liveness.LiveGraph = if (d.live_opt.*) |*lv| lv else null;
    const is_disk = packed_graph != null and packed_graph.?.has_disk();
    const ufscc_ok = d.want_ufscc and
        (!is_disk or pipe_live_disk.all_action_atoms_cached(low, act_v));
    if (d.want_par) {
        return pipe_live_morsels.check_rows_parallel(
            run,
            low,
            graph,
            lv_p.?,
            rows,
            packed_graph,
            atom_bits,
            act_v,
            d.ctx,
            d.all_reachable,
            d.err_text,
            d.pool_opt,
            r,
        );
    }
    if (ufscc_ok and try check_single_group_ufscc(
        run,
        low,
        graph,
        lv_p.?,
        rows,
        packed_graph,
        atom_bits,
        act_v,
        d.ctx,
        d.all_reachable,
        d.err_text,
        d.pool_opt,
        r,
    )) return;
    if (lv_p) |lv| {
        return check_rows_serial_live(run, low, graph, lv, d.ctx, d.all_reachable, d.err_text, r);
    }
    const verdict = liveness.check_liveness_certified(
        run.gpa,
        &low.pool,
        &low.norm,
        graph,
        d.ctx.evaluator(),
        d.all_reachable,
    ) catch |err|
        return live_failure(run.gpa, err, d.err_text.items, r, run.env.pool.fault(.final_liveness));
    if (verdict == .violated) {
        var cx = verdict.violated;
        defer cx.deinit(run.gpa);
        try report_violation(run, d.ctx, &cx, r);
    }
}

test {
    _ = @import("pipeline_live_disk_tests.zig");
}
