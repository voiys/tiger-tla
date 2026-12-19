//! Safety-tableau evaluation (`SafetyAtomCtx`) over stored graphs and the reporting of
//! safety hits and liveness lassos as TLC-style counterexample traces.
//!
//! Extracted from `pipeline.zig` as a lower-level sibling module (never imports `pipeline.zig`).
//! No function here calls itself.
const std = @import("std");
const assert = std.debug.assert;
const types = @import("types.zig");
const intern = @import("intern.zig");
const value = @import("value.zig");
const eval = @import("eval.zig");
const general_ir = @import("general_ir.zig");
const general_bfs = @import("general_bfs.zig");
const packed_row = @import("packed_row.zig");
const liveness = @import("liveness.zig");
const simulate = @import("simulate.zig");
const live_lower = @import("pipeline_live_lower.zig");
const pipe_base = @import("pipeline_base.zig");
const pipe_lowered = @import("pipeline_lowered.zig");
const pipe_live_ctx = @import("pipeline_live_ctx.zig");

const Allocator = std.mem.Allocator;
const ValueId = value.ValueId;
const StrId = intern.StrId;
const invalid = intern.invalid_id;
const Atom = live_lower.Atom;
const record_eval_error = live_lower.record_eval_error;
const OomError = pipe_base.OomError;
const set_failure = pipe_base.set_failure;
const live_failure = pipe_base.live_failure;
const write_state = pipe_base.write_state;
const Run = pipe_lowered.Run;
const Lowered = pipe_lowered.Lowered;
const live_atom_plan = pipe_live_ctx.live_atom_plan;
const eval_live_plan_bool_packed = pipe_live_ctx.eval_live_plan_bool_packed;
const exec_live_plan_row = pipe_live_ctx.exec_live_plan_row;
const materialize_state_or_row = pipe_live_ctx.materialize_state_or_row;
const LiveCtx = pipe_live_ctx.LiveCtx;

pub const SafetyAtomCtx = struct {
    env: *eval.ModelEnv,
    atoms: []const Atom,
    all_rows: []const ValueId,
    extra_row: []const ValueId = &.{},
    n: u32,
    err_text: *std.ArrayList(u8),
    gpa: Allocator,
    live_ir: ?*const general_ir.LiveCompiled = null,
    vm: ?*general_ir.VmExec = null,
    packed_graph: ?*const general_bfs.PackedGraph = null,
    atom_bits: []const []const u64 = &.{},
    graph: ?*const types.CsrGraph = null,

    pub fn safety_eval(self: *const SafetyAtomCtx) liveness.SafetyEval {
        assert(self.env.frozen);
        assert(self.n == self.env.var_count());
        return .{ .ctx = self, .eval_atom_fn = eval_atom };
    }

    pub fn eval_atom(raw: *const anyopaque, state_id: u32, atom_id: u32) liveness.EvalError!bool {
        const self: *const SafetyAtomCtx = @ptrCast(@alignCast(raw));
        assert(atom_id < self.atoms.len);
        if (state_id != liveness.invalid_id and
            atom_id < self.atom_bits.len and self.atom_bits[atom_id].len > 0)
        {
            const w = state_id >> 6;
            assert(w < self.atom_bits[atom_id].len);
            return (self.atom_bits[atom_id][w] & (@as(u64, 1) << @intCast(state_id & 63))) != 0;
        }
        if (state_id != liveness.invalid_id) {
            if (self.graph) |g| {
                if (state_id < g.level.len) self.env.ctx.stats.level = g.level[state_id];
                self.env.ctx.stats.distinct = @as(i64, state_id) + 1;
            }
            if (self.packed_graph) |pg| {
                return self.eval_atom_packed(pg, state_id, atom_id);
            }
        }
        const r = if (state_id == liveness.invalid_id)
            self.extra_row
        else
            self.all_rows[@as(usize, state_id) * self.n ..][0..self.n];
        return self.eval_atom_row(r, atom_id, false);
    }

    fn eval_atom_packed(
        self: *const SafetyAtomCtx,
        pg: *const general_bfs.PackedGraph,
        state_id: u32,
        atom_id: u32,
    ) liveness.EvalError!bool {
        assert(pg.active());
        assert(atom_id < self.atoms.len);
        if (live_atom_plan(self.live_ir, self.vm, atom_id)) |lp| {
            if (!lp.plan.is_enabled) {
                if (try eval_live_plan_bool_packed(
                    self.env,
                    lp.lc,
                    lp.vm,
                    pg,
                    lp.plan.entry,
                    state_id,
                    null,
                    true,
                )) |ok| return ok;
            }
        }
        var buf: [packed_row.max_vars]ValueId = undefined;
        const r = pg.materialize_state(&self.env.pool, state_id, &buf) catch |err|
            return self.fail_eval(err);
        return self.eval_atom_row(r, atom_id, true);
    }

    fn eval_atom_row(
        self: *const SafetyAtomCtx,
        r: []const ValueId,
        atom_id: u32,
        reset_after: bool,
    ) liveness.EvalError!bool {
        assert(atom_id < self.atoms.len);
        assert(r.len == self.n);
        if (live_atom_plan(self.live_ir, self.vm, atom_id)) |lp| {
            if (try exec_live_plan_row(lp.vm, lp.lc, lp.plan, self.env, r, self.n, null)) |ok| {
                if (reset_after) self.env.reset_scratch();
                return ok;
            }
        }
        const a = self.atoms[atom_id];
        const p: eval.Pred = .{ .name = a.name, .node = a.node, .env = a.env };
        const ok = self.env.eval_pred(p, r, null) catch |err| return self.fail_eval(err);
        if (reset_after) self.env.reset_scratch();
        return ok;
    }

    fn fail_eval(self: *const SafetyAtomCtx, err: eval.Error) liveness.EvalError {
        assert(self.env.frozen);
        assert(self.n == self.env.var_count());
        return record_eval_error(self.gpa, self.env, self.err_text, err);
    }
};

pub fn use_online_safety_mon(run: Run, low: *const Lowered) bool {
    assert(run.env.frozen);
    assert(run.opts.workers >= 1);
    if (low.safety_mon == null) return false;
    return run.opts.workers == 1 or !run.opts.record_graph or !run.env.compiled.parallel_safe;
}

pub fn check_safety_graph(
    run: Run,
    low: *Lowered,
    graph: *const types.CsrGraph,
    rows: []const ValueId,
    r: *types.CheckResult,
) OomError!void {
    assert(r.status == .ok);
    assert(run.env.frozen);
    try check_safety_graph_ext(run, low, graph, rows, null, &.{}, r);
}

pub fn check_safety_graph_ext(
    run: Run,
    low: *Lowered,
    graph: *const types.CsrGraph,
    rows: []const ValueId,
    packed_graph: ?*const general_bfs.PackedGraph,
    atom_bits: []const []const u64,
    r: *types.CheckResult,
) OomError!void {
    assert(r.status == .ok);
    assert(run.env.frozen);
    const mon = &(low.safety_mon orelse return);
    const n = run.env.var_count();
    var err_text: std.ArrayList(u8) = .empty;
    defer if (!run.opts.skip_teardown) err_text.deinit(run.gpa);
    var vm: general_ir.VmExec = .{};
    defer if (!run.opts.skip_teardown) vm.deinit(run.gpa);
    const actx: SafetyAtomCtx = .{
        .env = run.env,
        .atoms = low.lw.atoms.items,
        .all_rows = rows,
        .n = n,
        .err_text = &err_text,
        .gpa = run.gpa,
        .live_ir = &low.live_ir,
        .vm = &vm,
        .packed_graph = packed_graph,
        .atom_bits = atom_bits,
        .graph = graph,
    };
    const ev = actx.safety_eval();
    var all_cached = atom_bits.len >= low.lw.atoms.items.len and atom_bits.len > 0;
    if (all_cached) {
        for (low.lw.atoms.items, 0..) |a, ai| {
            if (a.kind != .action_pred and atom_bits[ai].len == 0) {
                all_cached = false;
                break;
            }
        }
    }
    const hit = mon.check_graph(graph, ev, all_cached) catch |err| {
        return live_failure(run.gpa, err, err_text.items, r);
    };
    if (hit) |h| return report_safety_hit(run, rows, packed_graph, n, h, r);
}

fn hit_row(
    run: Run,
    rows: []const ValueId,
    packed_graph: ?*const general_bfs.PackedGraph,
    n: u32,
    state_id: u32,
    buf: *[packed_row.max_vars]ValueId,
    r: *types.CheckResult,
) (OomError || error{MaterializeFailed})![]const ValueId {
    assert(r.status == .ok);
    assert(n == run.env.var_count());
    return materialize_state_or_row(run.env, rows, packed_graph, n, state_id, buf) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        try set_failure(run.gpa, r, .runtime_error, "{s}", .{run.env.error_text()});
        return error.MaterializeFailed;
    };
}

pub fn report_safety_hit(
    run: Run,
    rows: []const ValueId,
    packed_graph: ?*const general_bfs.PackedGraph,
    n: u32,
    hit_in: liveness.SafetyHit,
    r: *types.CheckResult,
) OomError!void {
    assert(n == run.env.var_count());
    assert(hit_in.states.len == hit_in.actions.len);
    assert(hit_in.prop_idx < run.env.live_props.items.len);
    var hit = hit_in;
    defer hit.deinit(run.gpa);
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(run.gpa);
    var cur_buf: [packed_row.max_vars]ValueId = undefined;
    var prev_buf: [packed_row.max_vars]ValueId = undefined;
    var nxt_buf: [packed_row.max_vars]ValueId = undefined;
    for (hit.states, hit.actions, 0..) |st, act, i| {
        const cur = hit_row(run, rows, packed_graph, n, st, &cur_buf, r) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            error.MaterializeFailed => return,
        };
        const prev = if (run.opts.diff_trace and i > 0)
            hit_row(run, rows, packed_graph, n, hit.states[i - 1], &prev_buf, r) catch |e|
                switch (e) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.MaterializeFailed => return,
                }
        else
            null;
        const nxt = if (i + 1 < hit.states.len)
            hit_row(run, rows, packed_graph, n, hit.states[i + 1], &nxt_buf, r) catch |e|
                switch (e) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.MaterializeFailed => return,
                }
        else
            null;
        write_state(run.gpa, run.env, &out, i + 1, act, cur, nxt, prev) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            return set_failure(run.gpa, r, .runtime_error, "{s}", .{run.env.error_text()});
        };
        if (packed_graph != null) run.env.reset_scratch();
    }
    const pname = run.env.name_text(run.env.live_props.items[hit.prop_idx].name);
    try set_failure(run.gpa, r, .invariant, "Temporal property {s} was violated.", .{pname});
    r.violated_name = try run.gpa.dupe(u8, pname);
    r.safety_temporal = true;
    r.initial_violation = hit.states.len == 1;
    r.trace_text = try out.toOwnedSlice(run.gpa);
}

/// Fills `r` with the liveness violation: status, the lasso trace and `loop_to`.
pub fn report_violation(
    run: Run,
    ctx: *const LiveCtx,
    cx: *const liveness.Counterexample,
    r: *types.CheckResult,
) OomError!void {
    assert(cx.states.len > 0);
    assert(cx.states.len == cx.actions.len);
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(run.gpa);
    write_lasso(run, ctx, cx, &out) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        const why = "Printing the counterexample failed:\n{s}";
        return set_failure(run.gpa, r, .runtime_error, why, .{run.env.error_text()});
    };
    run.env.reset_scratch();
    const name = common_property_name(run.env);
    if (name != invalid) {
        const nm = run.env.name_text(name);
        try set_failure(run.gpa, r, .property, "Temporal property {s} was violated.", .{nm});
        r.violated_name = try run.gpa.dupe(u8, nm);
    } else {
        try set_failure(run.gpa, r, .property, "Temporal properties were violated.", .{});
    }
    r.trace_text = try out.toOwnedSlice(run.gpa);
    r.loop_to = cx.loop_to;
}

/// The property name when every temporal property comes from one PROPERTY entry, else invalid.
fn common_property_name(env: *const eval.ModelEnv) StrId {
    assert(env.live_props.items.len > 0);
    const first = env.live_props.items[0].name;
    for (env.live_props.items) |p| {
        if (p.name != first) return invalid;
    }
    assert(first == env.live_props.items[env.live_props.items.len - 1].name);
    return first;
}

/// TLC's counterexample: `State N:` blocks, then `Back to state K: <action>` or `Stuttering`.
fn write_lasso(
    run: Run,
    ctx: *const LiveCtx,
    cx: *const liveness.Counterexample,
    out: *std.ArrayList(u8),
) eval.Error!void {
    assert(cx.states.len > 0);
    assert(cx.loop_to < @as(i64, @intCast(cx.states.len)));
    const gpa = run.gpa;
    const len = cx.states.len;
    var cur_buf: [packed_row.max_vars]ValueId = undefined;
    var prev_buf: [packed_row.max_vars]ValueId = undefined;
    var nxt_buf: [packed_row.max_vars]ValueId = undefined;
    for (cx.states, cx.actions, 0..) |s, act, i| {
        const prev: ?[]const ValueId = if (run.opts.diff_trace and i > 0)
            try materialize_state_or_row(
                run.env,
                ctx.rows,
                ctx.packed_graph,
                ctx.n,
                cx.states[i - 1],
                &prev_buf,
            )
        else
            null;
        const next_state: ?u32 = if (i + 1 < len)
            cx.states[i + 1]
        else if (cx.loop_to >= 0) cx.states[@intCast(cx.loop_to)] else null;
        const nxt: ?[]const ValueId = if (next_state) |t|
            try materialize_state_or_row(run.env, ctx.rows, ctx.packed_graph, ctx.n, t, &nxt_buf)
        else
            null;
        const cur = try materialize_state_or_row(
            run.env,
            ctx.rows,
            ctx.packed_graph,
            ctx.n,
            s,
            &cur_buf,
        );
        try write_state(gpa, run.env, out, i + 1, act, cur, nxt, prev);
        if (ctx.packed_graph != null) run.env.reset_scratch();
    }
    if (cx.loop_to >= 0) {
        try out.print(gpa, "\nBack to state {d}: ", .{cx.loop_to + 1});
        try simulate.write_label(gpa, run.env, out, cx.loop_action);
        try out.appendSlice(gpa, "\n\n");
    } else {
        try out.print(gpa, "\nState {d}: Stuttering\n", .{len + 1});
    }
}
