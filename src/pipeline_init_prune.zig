//! Initial-state tableau pruning for the general tier: when every liveness group is dead at
//! `Init` or gated on a small `Init` subset, verifies the gated groups by seeded sub-BFS
//! runs instead of recording the full state graph.
//!
//! Extracted from `pipeline.zig` as a lower-level sibling module (never imports `pipeline.zig`).
//! No function here calls itself.
const std = @import("std");
const assert = std.debug.assert;
const aot = @import("aot.zig");
const aot_handoff = @import("aot_handoff.zig");
const auto_symmetry = @import("auto_symmetry.zig");
const general_bfs = @import("general_bfs.zig");
const general_ir = @import("general_ir.zig");
const liveness = @import("liveness.zig");
const pipe_base = @import("pipeline_base.zig");
const pipe_live_report = @import("pipeline_live_report.zig");
const pipe_finish = @import("pipeline_finish.zig");
const pipe_lowered = @import("pipeline_lowered.zig");
const types = @import("types.zig");
const value = @import("value.zig");

const ValueId = value.ValueId;
const TempId = liveness.TempId;
const OomError = pipe_base.OomError;
const assumption_failure = pipe_base.assumption_failure;
const Run = pipe_lowered.Run;
const Lowered = pipe_lowered.Lowered;
const SafetyAtomCtx = pipe_live_report.SafetyAtomCtx;
const finish_general_post = pipe_finish.finish_general_post;

const InitSafetyTask = struct {
    seed_start: u32,
    seed_len: u32,
    bad_state: TempId,
};

const init_prune_max_inits: usize = 4096;
const init_prune_step_budget: u64 = 500_000;

fn can_try_init_prune(run: Run, low: *const Lowered) bool {
    assert(run.env.frozen);
    assert(run.opts.workers >= 1);
    if (low.safety_mon != null or low.norm.groups.items.len == 0) return false;
    if (run.opts.wants_exact_graph()) return false;
    if (run.opts.recover_dir != null or run.opts.store_dir != null) return false;
    if (run.opts.checkpoint_mins > 0 or run.opts.checkpoint_levels > 0) return false;
    if (run.opts.dfid_depth > 0 or run.opts.continue_on_error) return false;
    if (run.env.view != null or run.env.symmetry != null) return false;
    if (run.env.drivers.items.len > 0 or run.env.possible.items.len > 0) return false;
    if (run.env.init_preds.items.len == 0 or run.env.actions.items.len == 0) return false;
    if (run.env.var_count() == 0 or run.env.ctx.reg_keys.items.len > 0) return false;
    if (low.live_ir.atoms.len != low.lw.atoms.items.len) return false;
    for (low.live_ir.atoms) |ap| {
        if (ap.may_error) return false;
    }
    return true;
}

fn eval_init_atoms_ok(
    run: Run,
    low: *const Lowered,
    vm: *general_ir.VmExec,
    row: []const ValueId,
    err_text: *std.ArrayList(u8),
) OomError!bool {
    assert(run.env.frozen);
    assert(row.len == run.env.var_count());
    const actx: SafetyAtomCtx = .{
        .env = run.env,
        .atoms = low.lw.atoms.items,
        .all_rows = &.{},
        .extra_row = row,
        .n = run.env.var_count(),
        .err_text = err_text,
        .gpa = run.gpa,
        .live_ir = &low.live_ir,
        .vm = vm,
    };
    for (low.lw.atoms.items, 0..) |a, ai| {
        if (a.kind == .action_pred) continue;
        _ = SafetyAtomCtx.eval_atom(&actx, liveness.invalid_id, @intCast(ai)) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            return false;
        };
    }
    return true;
}

fn eval_init_bounded(run: Run, raw: *std.ArrayList(ValueId)) OomError!bool {
    assert(run.env.frozen);
    assert(raw.items.len == 0);
    if (run.opts.load_trace_path != null) return false;
    if (!(run.env.init_probe_safe() catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        return false;
    })) return false;
    const saved_budget = run.env.step_budget;
    run.env.step_budget = init_prune_step_budget;
    defer run.env.step_budget = saved_budget;
    const exceeded = run.env.eval_init_limit(raw, init_prune_max_inits) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        run.env.pool.msg_reset();
        return false;
    };
    return !exceeded;
}

fn collect_init_prune_rows(
    run: Run,
    low: *const Lowered,
    in_model_rows: *std.ArrayList(ValueId),
) OomError!bool {
    assert(run.env.frozen);
    assert(in_model_rows.items.len == 0);
    const n = run.env.var_count();
    assert(n > 0);
    const saved_echo = run.env.ctx.echo;
    const saved_print = run.env.ctx.print_log.items.len;
    const saved_regs = run.env.ctx.reg_keys.items.len;
    run.env.ctx.echo = false;
    defer {
        run.env.ctx.echo = saved_echo;
        run.env.ctx.print_log.shrinkRetainingCapacity(saved_print);
        run.env.reset_scratch();
    }
    if (try assumption_failure(run.gpa, run.env)) |af_in| {
        var af = af_in;
        af.deinit(run.gpa);
        return false;
    }
    var raw: std.ArrayList(ValueId) = .empty;
    defer raw.deinit(run.gpa);
    if (!try eval_init_bounded(run, &raw)) return false;
    if (run.env.ctx.reg_keys.items.len != saved_regs or run.env.ctx.stop_requested) {
        return false;
    }
    const total = raw.items.len / n;
    if (total == 0 or total > init_prune_max_inits) return false;
    var vm: general_ir.VmExec = .{};
    defer vm.deinit(run.gpa);
    var err_text: std.ArrayList(u8) = .empty;
    defer err_text.deinit(run.gpa);
    var k: usize = 0;
    while (k < total) : (k += 1) {
        const row = raw.items[k * n ..][0..n];
        if (!try eval_init_atoms_ok(run, low, &vm, row, &err_text)) return false;
        var in_model = true;
        for (run.env.constraints.items) |c| {
            const ok = run.env.eval_pred(c, row, null) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                run.env.pool.msg_reset();
                return false;
            };
            if (!ok) {
                in_model = false;
                break;
            }
        }
        if (!in_model) continue;
        for (row) |v| {
            const p = run.env.pool.promote(v) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                run.env.pool.msg_reset();
                return false;
            };
            try in_model_rows.append(run.gpa, p);
        }
    }
    return in_model_rows.items.len > 0 and run.env.ctx.reg_keys.items.len == saved_regs;
}

fn plan_init_prune_tasks(
    run: Run,
    low: *const Lowered,
    in_model_rows: []const ValueId,
    tasks: *std.ArrayList(InitSafetyTask),
    task_seeds: *std.ArrayList(ValueId),
) OomError!bool {
    assert(run.env.frozen);
    assert(in_model_rows.len > 0);
    const n = run.env.var_count();
    const n_inits: u32 = @intCast(in_model_rows.len / n);
    assert(n_inits > 0);
    var vm: general_ir.VmExec = .{};
    defer vm.deinit(run.gpa);
    var err_text: std.ArrayList(u8) = .empty;
    defer err_text.deinit(run.gpa);
    const actx: SafetyAtomCtx = .{
        .env = run.env,
        .atoms = low.lw.atoms.items,
        .all_rows = in_model_rows,
        .n = n,
        .err_text = &err_text,
        .gpa = run.gpa,
        .live_ir = &low.live_ir,
        .vm = &vm,
    };
    const ev = actx.safety_eval();
    var matched: std.ArrayList(u32) = .empty;
    defer matched.deinit(run.gpa);
    for (low.norm.groups.items) |*g| {
        matched.clearRetainingCapacity();
        var si: u32 = 0;
        while (si < n_inits) : (si += 1) {
            const hit = liveness.tableau_matches_state(
                &low.pool,
                &g.tableau,
                si,
                ev,
            ) catch |e| {
                if (e == error.OutOfMemory) return error.OutOfMemory;
                return false;
            };
            if (hit) try matched.append(run.gpa, si);
        }
        if (matched.items.len == 0) continue;
        const bad = liveness.match_init_safety_tf(&low.pool, g.tf) orelse return false;
        if (matched.items.len * 2 > n_inits) return false;
        const start: u32 = @intCast(task_seeds.items.len);
        for (matched.items) |ms| {
            try task_seeds.appendSlice(run.gpa, in_model_rows[@as(usize, ms) * n ..][0..n]);
        }
        try tasks.append(run.gpa, .{
            .seed_start = start,
            .seed_len = @intCast(task_seeds.items.len - start),
            .bad_state = bad,
        });
    }
    return true;
}

fn verify_init_safety_task(
    run: Run,
    low: *Lowered,
    seeds: []const ValueId,
    bad_state: TempId,
    sub_cap: u32,
) OomError!bool {
    assert(run.env.frozen);
    assert(seeds.len > 0);
    assert(sub_cap >= 1);
    var sub_opts = run.opts;
    sub_opts.record_graph = true;
    sub_opts.check_deadlock = false;
    sub_opts.dump_path = null;
    sub_opts.capture_graph_max = 0;
    sub_opts.skip_teardown = false;
    var sub_graph = types.CsrGraph.init_empty();
    defer sub_graph.deinit(run.gpa);
    var sub_rows: std.ArrayList(ValueId) = .empty;
    defer sub_rows.deinit(run.gpa);
    var sub_pg: general_bfs.PackedGraph = .empty;
    defer sub_pg.deinit(run.gpa);
    defer low.live_ir.invalidate_packed(run.gpa);
    var hit_cap = false;
    var sub_r = try general_bfs.run_general_bfs_seeds(
        run.gpa,
        run.env,
        sub_opts,
        &sub_graph,
        &sub_rows,
        &sub_pg,
        seeds,
        sub_cap,
        &hit_cap,
    );
    defer sub_r.deinit(run.gpa);
    if (hit_cap or sub_r.status != .ok) return false;
    const pg_opt: ?*const general_bfs.PackedGraph = if (sub_pg.active()) &sub_pg else null;
    return scan_sub_graph_bad_state(run, low, &sub_graph, sub_rows.items, pg_opt, bad_state);
}

fn scan_sub_graph_bad_state(
    run: Run,
    low: *Lowered,
    sub_graph: *const types.CsrGraph,
    sub_rows: []const ValueId,
    pg_opt: ?*const general_bfs.PackedGraph,
    bad_state: TempId,
) OomError!bool {
    assert(run.env.frozen);
    assert(bad_state < low.pool.nodes.items.len);
    if (sub_graph.state_count >= 512 or low.live_ir.packed_schema_hash != 0) {
        try low.live_ir.ensure_jit(
            run.gpa,
            &run.env.pool,
            if (pg_opt) |pg| &pg.schema else null,
        );
    }
    var vm: general_ir.VmExec = .{};
    defer vm.deinit(run.gpa);
    var err_text: std.ArrayList(u8) = .empty;
    defer err_text.deinit(run.gpa);
    const actx: SafetyAtomCtx = .{
        .env = run.env,
        .atoms = low.lw.atoms.items,
        .all_rows = sub_rows,
        .n = run.env.var_count(),
        .err_text = &err_text,
        .gpa = run.gpa,
        .live_ir = &low.live_ir,
        .vm = &vm,
        .packed_graph = pg_opt,
        .graph = sub_graph,
    };
    const ev = actx.safety_eval();
    var s: u32 = 0;
    while (s < sub_graph.state_count) : (s += 1) {
        const bad_hit = liveness.eval_state_temp(&low.pool, bad_state, s, ev) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            return false;
        };
        if (bad_hit) return false;
    }
    return true;
}

const PrunedJitOutcome = union(enum) {
    checked: types.CheckResult,
    violation,
    fallback,
};

fn try_init_pruned_jit(run: Run, main_opts: types.CheckOptions) OomError!PrunedJitOutcome {
    if (comptime !pipe_base.allow_jit) return .fallback;
    assert(run.env.frozen);
    assert(!main_opts.record_graph);
    if (!run.allow_jit_run or run.opts.tier_mode != .auto) return .fallback;
    if (run.stage2_out != null or run.opts.cancel_flag != null or run.opts.por) return .fallback;
    if (main_opts.max_states != 0) return .fallback;
    var jit_opts = main_opts;
    jit_opts.tier_mode = .auto;
    jit_opts.por = false;
    jit_opts.skip_teardown = false;
    const saved_live = run.env.live_props.items.len;
    run.env.live_props.items.len = 0;
    defer run.env.live_props.items.len = saved_live;
    if (aot.jit_pre_decline(run.env, jit_opts) != null) return .fallback;
    switch (try aot_handoff.try_run_static(run.gpa, run.env, jit_opts, true)) {
        .checked => |r_in| {
            var res = r_in;
            if (res.status != .ok or res.hit_state_limit) {
                res.deinit(run.gpa);
                return .fallback;
            }
            res.used_jit = true;
            return .{ .checked = res };
        },
        .needs_obs => |pl| {
            var pm = pl;
            pm.deinit(run.gpa);
            return .fallback;
        },
        .declined => |why| {
            if (std.mem.startsWith(u8, why, "AOT found ")) return .violation;
            return .fallback;
        },
        .skip_to_general => return .fallback,
    }
}

/// Initial-state tableau pruning + `P => []Q` initial-gated safety decomposition (W23-4B).
/// When every liveness group is either dead at `Init` or `P /\ <>R` over a small subset of
/// `Init`, runs the main BFS without recording the state graph (`record_graph = false`,
/// preferring Pure-JIT when eligible) and verifies each `P /\ <>R` by a tiny seeded sub-BFS.
/// On any hit, cap, or error, returns null so the caller falls back to full recorded liveness
/// with 100% exact parity.
pub fn try_init_pruned_general(run: Run, low: *Lowered) OomError!?types.CheckResult {
    assert(run.env.frozen);
    assert(!low.is_tautology());
    if (!can_try_init_prune(run, low)) return null;
    var in_model_rows: std.ArrayList(ValueId) = .empty;
    defer in_model_rows.deinit(run.gpa);
    if (!try collect_init_prune_rows(run, low, &in_model_rows)) return null;
    var tasks: std.ArrayList(InitSafetyTask) = .empty;
    defer tasks.deinit(run.gpa);
    var task_seeds: std.ArrayList(ValueId) = .empty;
    defer task_seeds.deinit(run.gpa);
    if (!try plan_init_prune_tasks(run, low, in_model_rows.items, &tasks, &task_seeds)) {
        return null;
    }
    var main_opts = run.opts;
    main_opts.record_graph = false;
    var r = switch (try try_init_pruned_jit(run, main_opts)) {
        .checked => |jr| jr,
        .violation => return null,
        .fallback => try general_bfs.run_general_bfs(run.gpa, run.env, main_opts, null),
    };
    errdefer r.deinit(run.gpa);
    try auto_symmetry.refine_invariant_eval_nested(run.gpa, run.env, &r);
    var empty_graph = types.CsrGraph.init_empty();
    if (r.status != .ok) {
        r.deinit(run.gpa);
        return null;
    }
    const cap_u64 = @max(@as(u64, 4096), r.distinct / 2);
    const sub_cap: u32 = @intCast(@min(cap_u64, std.math.maxInt(u32) - 1));
    for (tasks.items) |t| {
        const seeds = task_seeds.items[t.seed_start..][0..t.seed_len];
        if (!try verify_init_safety_task(run, low, seeds, t.bad_state, sub_cap)) {
            r.deinit(run.gpa);
            return null;
        }
    }
    return try finish_general_post(run, &empty_graph, &.{}, r);
}
