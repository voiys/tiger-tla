//! Tier selection and the general-tier search over a `Run`: forced/auto JIT, POR fallback,
//! the general BFS with temporal hooks and final liveness, and the compare tier.
//!
//! Extracted from `pipeline.zig` as a lower-level sibling module (never imports `pipeline.zig`).
//! No function here calls itself.
const std = @import("std");
const assert = std.debug.assert;
const aot = @import("aot.zig");
const aot_handoff = @import("aot_handoff.zig");
const auto_symmetry = @import("auto_symmetry.zig");
const general_bfs = @import("general_bfs.zig");
const pipe_base = @import("pipeline_base.zig");
const pipe_lowered = @import("pipeline_lowered.zig");
const por = @import("por.zig");
const types = @import("types.zig");
const pipe_live_report = @import("pipeline_live_report.zig");
const value = @import("value.zig");
const pipe_live_rows = @import("pipeline_live_rows.zig");
const pipe_live_hooks = @import("pipeline_live_hooks.zig");
const pipe_finish = @import("pipeline_finish.zig");
const pipe_init_prune = @import("pipeline_init_prune.zig");

const Allocator = std.mem.Allocator;
const ValueId = value.ValueId;
const Outcome = pipe_base.Outcome;
const OomError = pipe_base.OomError;
const Run = pipe_lowered.Run;
const Lowered = pipe_lowered.Lowered;
const prepare_lowered = pipe_lowered.prepare_lowered;
const use_online_safety_mon = pipe_live_report.use_online_safety_mon;
const check_safety_graph_ext = pipe_live_report.check_safety_graph_ext;
const report_safety_hit = pipe_live_report.report_safety_hit;
const check_temporal_graph = pipe_live_rows.check_temporal_graph;
const check_live = pipe_live_rows.check_live;
const LiveHooksCtx = pipe_live_hooks.LiveHooksCtx;
const finish_general_post = pipe_finish.finish_general_post;
const capture_graph_export = pipe_finish.capture_graph_export;
const write_dump = pipe_finish.write_dump;
const report_tier_mismatch = pipe_finish.report_tier_mismatch;
const tiers_agree = pipe_finish.tiers_agree;
const try_init_pruned_general = pipe_init_prune.try_init_pruned_general;

pub fn search(run: Run) OomError!Outcome {
    assert(run.env.frozen);
    return search_with_wasm_jit(run, null);
}

pub fn search_with_wasm_jit(run: Run, wasm_jit: ?*pipe_base.WasmJitCache) OomError!Outcome {
    assert(run.env.frozen);
    assert(run.opts.record_graph ==
        (run.env.live_props.items.len > 0 or run.opts.wants_exact_graph()));
    switch (run.opts.tier_mode) {
        .force_general => return .{ .result = try general(run) },
        .auto => return .{ .result = try search_auto_wasm(run, wasm_jit) },
        .force_bitpack => return .{ .result = try search_forced_jit(run) },
        .compare_tiers => return compare(run),
    }
}

/// `--tier bitpack`: static-first, then bounded live-obs flying start; every decline errors.
fn search_forced_jit(run: Run) OomError!types.CheckResult {
    assert(run.opts.tier_mode == .force_bitpack);
    assert(run.env.frozen);
    var cur = run;
    if (comptime !pipe_base.allow_jit) {
        return try bitpack_err(run.gpa, "the native JIT is not in this build");
    }
    var jit_opts = run.opts;
    jit_opts.tier_mode = .auto;
    jit_opts.por = false;
    if (try jit_caller_decline(&cur, jit_opts)) |why| return try bitpack_err(run.gpa, why);
    if (!cur.assumptions_verified) {
        if (try pipe_base.assumption_failure(cur.gpa, cur.env)) |af| return af;
        cur.assumptions_verified = true;
    }
    switch (try aot_handoff.try_run_static(cur.gpa, cur.env, jit_opts, false)) {
        .checked => |r| {
            var res = r;
            res.used_jit = true;
            if (run.opts.por) res.por_fallback_reason = "bitpack tier forced";
            return res;
        },
        .declined => |why| return try bitpack_err(run.gpa, why),
        .needs_obs => |plan| return try forced_jit_with_obs(&cur, jit_opts, plan),
        .skip_to_general => unreachable,
    }
}

fn bitpack_err(gpa: Allocator, why: []const u8) OomError!types.CheckResult {
    return pipe_base.failure(
        gpa,
        .runtime_error,
        "The bitpack tier declined this model ({s}) (--tier bitpack); " ++
            "use --tier auto or general.",
        .{why},
    );
}

fn forced_jit_with_obs(
    run: *Run,
    jit_opts: types.CheckOptions,
    plan: aot_handoff.StaticDomPlan,
) OomError!types.CheckResult {
    var hctx: aot_handoff.HandoffCtx = .{ .gpa = run.gpa, .env = run.env, .opts = jit_opts };
    var obs = try aot_handoff.LiveObs.init(run.gpa, run.env, plan, .{
        .promote_ctx = &hctx,
        .promote_fn = aot_handoff.promote_callback,
    });
    defer obs.deinit();
    var res = try general_bfs.run_general_bfs_with_obs(
        run.gpa,
        run.env,
        jit_opts,
        null,
        null,
        &obs,
    );
    if (res.used_jit) {
        if (run.opts.por) res.por_fallback_reason = "bitpack tier forced";
        return res;
    }
    res.deinit(run.gpa);
    const why = obs.promoted_declined orelse
        "model finished before live-obs promotion or handoff declined";
    return try bitpack_err(run.gpa, why);
}

fn jit_caller_decline(run: *const Run, jit_opts: types.CheckOptions) OomError!?[]const u8 {
    if (!run.allow_jit_run) return null;
    if (run.stage2_out != null) return "stage2 cache needs the default engine";
    if (run.env.live_props.items.len > 0) return "temporal properties need the default engine";
    if (run.opts.record_graph) return "state-graph recording needs the default engine";
    if (run.opts.max_states > 0 or run.opts.cancel_flag != null) {
        return "-maxStates/cancellation need the default engine";
    }
    return aot.jit_pre_decline(run.env, jit_opts);
}

fn search_auto_native(run: *Run) OomError!types.CheckResult {
    assert(run.env.frozen);
    var jit_opts = run.opts;
    jit_opts.tier_mode = .auto;
    jit_opts.por = false;
    if (!run.allow_jit_run) return general(run.*);
    if (try jit_caller_decline(run, jit_opts)) |why| {
        var res = try general(run.*);
        res.jit_decline_reason = why;
        return res;
    }
    if (!run.assumptions_verified) {
        if (try pipe_base.assumption_failure(run.gpa, run.env)) |af| return af;
        run.assumptions_verified = true;
    }
    switch (try aot_handoff.try_run_static(run.gpa, run.env, jit_opts, true)) {
        .checked => |r| {
            var res = r;
            res.used_jit = true;
            return res;
        },
        .skip_to_general => return general(run.*),
        .declined => |why| {
            var res = try general(run.*);
            res.jit_decline_reason = why;
            return res;
        },
        .needs_obs => |plan| return try auto_run_with_obs(run, jit_opts, plan),
    }
}

fn auto_run_with_obs(
    run: *Run,
    jit_opts: types.CheckOptions,
    plan: aot_handoff.StaticDomPlan,
) OomError!types.CheckResult {
    if (run.skip_live_obs) {
        var pm = plan;
        pm.deinit(run.gpa);
        return general(run.*);
    }
    var hctx: aot_handoff.HandoffCtx = .{ .gpa = run.gpa, .env = run.env, .opts = jit_opts };
    var obs = try aot_handoff.LiveObs.init(run.gpa, run.env, plan, .{
        .promote_ctx = &hctx,
        .promote_fn = aot_handoff.promote_callback,
    });
    defer obs.deinit();
    var res = try general_with_obs(run.*, &obs);
    if (obs.promoted_declined) |why| {
        res.deinit(run.gpa);
        var retry = run.*;
        retry.skip_live_obs = true;
        retry.allow_jit_run = false;
        var r2 = try general(retry);
        r2.jit_decline_reason = why;
        return r2;
    }
    return res;
}

fn wasm_jit_step(run: *Run, wj: *pipe_base.WasmJitCache) OomError!pipe_base.JitStep {
    assert(run.env.frozen);
    assert(wj.attached);
    assert(!wj.declined);
    assert(wj.jp != null);
    assert(wj.prog != null);
    if (!run.assumptions_verified) {
        if (try pipe_base.assumption_failure(run.gpa, run.env)) |af| return .{ .done = af };
        run.assumptions_verified = true;
    }
    var jit_opts = run.opts;
    jit_opts.tier_mode = .auto;
    jit_opts.por = false;
    jit_opts.workers = 1;
    const sym_ptr = if (wj.jp.?.sym) |*s| s else null;
    const r_opt = try aot.run_prepared_jit(
        run.gpa,
        run.env,
        &wj.prog.?,
        sym_ptr,
        &wj.jp.?,
        jit_opts,
    );
    if (r_opt) |r| {
        var res = r;
        res.used_jit = true;
        return .{ .done = res };
    }
    return .{ .declined = "the dynamic WASM JIT module bailed" };
}

fn search_auto_wasm(run: Run, wasm_jit: ?*pipe_base.WasmJitCache) OomError!types.CheckResult {
    assert(run.opts.tier_mode == .auto);
    assert(run.env.frozen);
    if (run.opts.max_states > 0 or run.opts.cancel_flag != null) return general(run);
    if (run.opts.por) return search_auto_por(run);
    var cur = run;
    var jit_decline: ?[]const u8 = null;
    if (comptime pipe_base.is_wasm_or_freestanding) {
        if (wasm_jit) |wj| {
            if (wj.attached and !wj.declined and wj.jp != null and wj.prog != null and
                wj.compiled_for_deadlock == cur.opts.check_deadlock and
                aot.options_decline(cur.opts) == null and
                !cur.opts.record_graph and cur.env.live_props.items.len == 0 and
                cur.stage2_out == null)
            {
                switch (try wasm_jit_step(&cur, wj)) {
                    .done => |r| return r,
                    .declined => |why| jit_decline = why,
                }
            }
        }
    }
    if (comptime pipe_base.allow_jit) return search_auto_native(&cur);
    var res = try general(cur);
    res.jit_decline_reason = jit_decline;
    return res;
}

fn search_auto_por(run: Run) OomError!types.CheckResult {
    assert(run.opts.por);
    assert(run.opts.tier_mode == .auto);
    var plan = try por.PorPlan.build(run.gpa, run.env, run.opts);
    const eligible = plan.active();
    const reason = plan.fallback_reason;
    plan.deinit(run.gpa);
    if (eligible) return general(run);
    var fallback_run = run;
    fallback_run.opts.por = false;
    var res = if (comptime pipe_base.allow_jit)
        try search_auto_native(&fallback_run)
    else
        try general(fallback_run);
    res.por_fallback_reason = reason;
    return res;
}

fn general_with_obs(run: Run, live_obs: *aot_handoff.LiveObs) OomError!types.CheckResult {
    assert(run.env.frozen);
    assert(run.env.live_props.items.len == 0);
    assert(!run.opts.record_graph);
    assert(run.stage2_out == null);
    var r = try general_bfs.run_general_bfs_with_obs(
        run.gpa,
        run.env,
        run.opts,
        null,
        null,
        live_obs,
    );
    errdefer r.deinit(run.gpa);
    if (live_obs.promoted_declined != null) return r;
    try auto_symmetry.refine_invariant_eval_nested(run.gpa, run.env, &r);
    var graph = types.CsrGraph.init_empty();
    return finish_general_post(run, &graph, &.{}, r);
}

/// The general tier: pre-BFS temporal lowering, safety search (+ on-the-fly monitors &
/// periodic liveness), optional state-graph dump, final liveness, and postconditions.
fn general(run: Run) OomError!types.CheckResult {
    assert(run.env.frozen);
    assert(run.opts.workers >= 1);
    var owned_low: Lowered = undefined;
    var has_owned_low = false;
    defer if (has_owned_low and !run.opts.skip_teardown) owned_low.deinit(run.gpa);
    const low_ptr: ?*Lowered = if (run.pre_low) |p| p else blk: {
        if (try prepare_lowered(run, &owned_low, &has_owned_low)) |pre| return pre;
        break :blk if (has_owned_low) &owned_low else null;
    };
    if (low_ptr) |lp| {
        if (try try_init_pruned_general(run, lp)) |pruned| return pruned;
    }
    var graph = types.CsrGraph.init_empty();
    defer if (!run.opts.skip_teardown) graph.deinit(run.gpa);
    var rows: std.ArrayList(ValueId) = .empty;
    defer if (!run.opts.skip_teardown) rows.deinit(run.gpa);
    var packed_graph: general_bfs.PackedGraph = .empty;
    defer if (!run.opts.skip_teardown) packed_graph.deinit(run.gpa);
    var hooks_ctx: LiveHooksCtx = .{ .run = run, .low = low_ptr orelse &owned_low };
    defer if (!run.opts.skip_teardown) hooks_ctx.deinit();
    const hooks: ?general_bfs.TemporalHooks = if (low_ptr != null) hooks_ctx.hooks() else null;
    const want_packed = run.opts.record_graph and !run.opts.wants_exact_graph();
    var r = try general_search_packed(
        run,
        &graph,
        &rows,
        if (want_packed) &packed_graph else null,
        hooks,
    );
    errdefer r.deinit(run.gpa);
    try auto_symmetry.refine_invariant_eval_nested(run.gpa, run.env, &r);
    const pg_opt: ?*const general_bfs.PackedGraph = if (packed_graph.active())
        &packed_graph
    else
        null;
    if (run.opts.dump_path) |path| try write_dump(run, path, &graph, rows.items, &r);
    if (r.hit_state_limit or r.cancelled) return r;
    const completed_states: u64 = r.completed_expands;
    const pending_ok = r.status == .ok or
        (r.status == .runtime_error and hooks_ctx.pending_state < completed_states);
    if (pending_ok and hooks_ctx.pending_hit != null) {
        const hit = hooks_ctx.pending_hit.?;
        hooks_ctx.pending_hit = null;
        if (r.status == .runtime_error) reset_err_for_safety_hit(run.gpa, &r);
        try report_safety_hit(run, rows.items, pg_opt, run.env.var_count(), hit, &r);
    }
    if (r.status == .runtime_error) {
        if (low_ptr) |lp| {
            if (lp.safety_mon != null and !use_online_safety_mon(run, lp)) {
                try check_deferred_safety_on_err(run, lp, &graph, rows.items, pg_opt, &r);
            }
        }
    }
    if (r.status == .ok) {
        if (low_ptr) |lp| {
            if ((lp.safety_mon != null and !use_online_safety_mon(run, lp)) or
                lp.norm.branch_count() > 0)
            {
                try check_temporal_graph(run, lp, &graph, rows.items, pg_opt, &r);
            }
        }
    }
    return finish_general_post(run, &graph, rows.items, r);
}

fn check_deferred_safety_on_err(
    run: Run,
    low: *Lowered,
    graph: *const types.CsrGraph,
    rows: []const ValueId,
    pg_opt: ?*const general_bfs.PackedGraph,
    r: *types.CheckResult,
) OomError!void {
    assert(r.status == .runtime_error);
    assert(low.safety_mon != null);
    if (graph.state_count == 0) return;
    const completed_states: u64 = r.completed_expands;
    if (completed_states == 0) return;
    if (r.depth <= 1 and r.eval_code == types.eval_code_invariant) return;
    var probe: types.CheckResult = .{};
    try check_safety_graph_ext(run, low, graph, rows, pg_opt, &.{}, &probe);
    if (probe.status == .ok) {
        probe.deinit(run.gpa);
        return;
    }
    reset_err_for_safety_hit(run.gpa, r);
    r.status = probe.status;
    r.violated_name = probe.violated_name;
    r.message = probe.message;
    r.trace_text = probe.trace_text;
    r.loop_to = probe.loop_to;
    r.initial_violation = probe.initial_violation;
    r.safety_temporal = probe.safety_temporal;
    r.eval_code = probe.eval_code;
    r.eval_nested = probe.eval_nested;
}

fn reset_err_for_safety_hit(gpa: Allocator, r: *types.CheckResult) void {
    assert(r.status == .runtime_error);
    const saved = r.*;
    r.deinit(gpa);
    r.* = .{
        .status = .ok,
        .generated = saved.generated,
        .distinct = saved.distinct,
        .queue = saved.queue,
        .completed_expands = saved.completed_expands,
        .depth = saved.depth,
        .init_generated = saved.init_generated,
        .init_distinct = saved.init_distinct,
        .outdegree = saved.outdegree,
    };
    assert(r.status == .ok);
}

/// The general safety search; with temporal properties it also fills `graph` and `rows`.
fn general_search(
    run: Run,
    graph: *types.CsrGraph,
    rows: *std.ArrayList(ValueId),
) OomError!types.CheckResult {
    assert(graph.state_count == 0);
    assert(rows.items.len == 0);
    return general_search_ext(run, graph, rows, null);
}

fn general_search_packed(
    run: Run,
    graph: *types.CsrGraph,
    rows: *std.ArrayList(ValueId),
    packed_graph: ?*general_bfs.PackedGraph,
    hooks: ?general_bfs.TemporalHooks,
) OomError!types.CheckResult {
    assert(graph.state_count == 0);
    assert(rows.items.len == 0);
    const capture_s2 = run.stage2_out != null and !run.opts.record_graph;
    const want: ?*types.CsrGraph = if (run.opts.record_graph) graph else null;
    const want_rows: ?*std.ArrayList(ValueId) =
        if (run.opts.record_graph or capture_s2) rows else null;
    return general_bfs.run_general_bfs_packed(
        run.gpa,
        run.env,
        run.opts,
        want,
        want_rows,
        packed_graph,
        hooks,
    );
}

fn general_search_ext(
    run: Run,
    graph: *types.CsrGraph,
    rows: *std.ArrayList(ValueId),
    hooks: ?general_bfs.TemporalHooks,
) OomError!types.CheckResult {
    assert(graph.state_count == 0);
    assert(rows.items.len == 0);
    const want: ?*types.CsrGraph = if (run.opts.record_graph) graph else null;
    const want_rows: ?*std.ArrayList(ValueId) = if (run.opts.record_graph) rows else null;
    return general_bfs.run_general_bfs_ext(
        run.gpa,
        run.env,
        run.opts,
        want,
        want_rows,
        hooks,
    );
}

fn general_live(
    run: Run,
    graph: *const types.CsrGraph,
    rows: []const ValueId,
    r: *types.CheckResult,
) OomError!void {
    assert(r.status == .ok);
    assert(graph.state_count == r.distinct);
    try check_live(run, graph, rows, r);
}

fn compare_jit_step(
    run: *Run,
    jit_opts: types.CheckOptions,
    obs: ?*const aot_handoff.LiveObs,
) OomError!pipe_base.JitStep {
    if (comptime !pipe_base.allow_jit) {
        return .{ .declined = "the native JIT is not in this build" };
    }
    if (try jit_caller_decline(run, jit_opts)) |why| return .{ .declined = why };
    if (obs) |o| {
        if (o.disabled) return .{ .declined = "live observation disabled during general search" };
    }
    if (!run.assumptions_verified) {
        if (try pipe_base.assumption_failure(run.gpa, run.env)) |af| return .{ .done = af };
        run.assumptions_verified = true;
    }
    const outcome: aot.Outcome = if (obs) |o|
        try aot_handoff.try_run_jit_with_obs(run.gpa, run.env, jit_opts, o)
    else switch (try aot_handoff.try_run_static(run.gpa, run.env, jit_opts, false)) {
        .checked => |r| .{ .checked = r },
        .declined => |why| .{ .declined = why },
        .needs_obs => |pl| blk: {
            var pm = pl;
            pm.deinit(run.gpa);
            break :blk .{ .declined = "the spec does not lower to the bit-packed transition IR" };
        },
        .skip_to_general => unreachable,
    };
    switch (outcome) {
        .checked => |p| {
            var res = p;
            res.used_jit = true;
            return .{ .done = res };
        },
        .declined => |why| return .{ .declined = why },
    }
}

fn prepare_compare_obs(
    run: *const Run,
    gen_run: *const Run,
    packed_opts: types.CheckOptions,
) OomError!?aot_handoff.LiveObs {
    if (comptime !pipe_base.allow_jit) return null;
    if ((try jit_caller_decline(gen_run, packed_opts)) != null) return null;
    return try aot_handoff.prepare_compare_obs(run.gpa, run.env, packed_opts);
}

/// Runs both tiers and requires identical safety results before checking liveness.
fn compare(run: Run) OomError!Outcome {
    assert(run.opts.tier_mode == .compare_tiers);
    assert(run.env.frozen);
    var graph = types.CsrGraph.init_empty();
    defer graph.deinit(run.gpa);
    var rows: std.ArrayList(ValueId) = .empty;
    defer rows.deinit(run.gpa);
    var gen_run = run;
    gen_run.opts.por = false;
    gen_run.opts.skip_teardown = false;
    var packed_opts = run.opts;
    packed_opts.record_graph = false;
    packed_opts.skip_teardown = false;
    packed_opts.tier_mode = .auto;
    packed_opts.por = false;
    var cmp_obs = try prepare_compare_obs(&run, &gen_run, packed_opts);
    defer if (cmp_obs) |*o| o.deinit();
    var r = if (cmp_obs) |*o|
        try general_bfs.run_general_bfs_with_obs(
            gen_run.gpa,
            gen_run.env,
            gen_run.opts,
            if (gen_run.opts.record_graph) &graph else null,
            if (gen_run.opts.record_graph) &rows else null,
            o,
        )
    else
        try general_search(gen_run, &graph, &rows);
    errdefer r.deinit(run.gpa);
    var packed_run = run;
    packed_run.opts.record_graph = false;
    packed_run.opts.skip_teardown = false;
    packed_run.assumptions_verified = run.env.assumptions_checked;
    const jit_res = if (cmp_obs) |*o|
        if (o.disabled)
            pipe_base.JitStep{ .declined = "live observation disabled during general search" }
        else
            try compare_jit_step(&packed_run, packed_opts, o)
    else
        try compare_jit_step(&packed_run, packed_opts, null);
    switch (jit_res) {
        .declined => {},
        .done => |p| {
            var packed_result = p;
            defer packed_result.deinit(run.gpa);
            r.used_bitpack = true;
            if (!tiers_agree(&r, &packed_result)) {
                try report_tier_mismatch(run.gpa, &r, &packed_result);
                return .{ .result = r, .tier_mismatch = true };
            }
        },
    }
    if (run.opts.dump_path) |path| try write_dump(run, path, &graph, rows.items, &r);
    if (r.status == .ok and run.env.live_props.items.len > 0) {
        try general_live(run, &graph, rows.items, &r);
    }
    if (run.opts.capture_graph_max > 0 and graph.state_count > 0) {
        r.graph_export = try capture_graph_export(
            run.gpa,
            run.env,
            &graph,
            rows.items,
            run.opts.capture_graph_max,
        );
    }
    return .{ .result = r };
}
