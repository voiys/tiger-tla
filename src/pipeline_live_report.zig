//! Safety-tableau evaluation (`SafetyAtomCtx`) over stored graphs and the reporting of
//! safety hits and liveness lassos as TLC-style counterexample traces.
//!
//! Extracted from `pipeline.zig` as a lower-level sibling module (never imports `pipeline.zig`).
//! No function here calls itself.
const std = @import("std");
const assert = std.debug.assert;
const eval = @import("eval.zig");
const general_bfs = @import("general_bfs.zig");
const general_ir = @import("general_ir.zig");
const ir_mask = @import("general_ir_mask.zig");
const intern = @import("intern.zig");
const liveness = @import("liveness.zig");
const packed_row = @import("packed_row.zig");
const simulate = @import("simulate.zig");
const live_lower = @import("pipeline_live_lower.zig");
const types = @import("types.zig");
const value = @import("value.zig");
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
    extra_state_id: u32 = liveness.invalid_id,
    n: u32,
    err_text: *std.ArrayList(u8),
    gpa: Allocator,
    live_ir: ?*const general_ir.LiveCompiled = null,
    vm: ?*general_ir.VmExec = null,
    packed_graph: ?*const general_bfs.PackedGraph = null,
    atom_bits: liveness.BitTable = .{},
    graph: ?*const types.CsrGraph = null,

    pub fn safety_eval(self: *const SafetyAtomCtx) liveness.SafetyEval {
        assert(self.env.frozen);
        assert(self.n == self.env.var_count());
        return .{ .ctx = self, .eval_atom_fn = eval_atom };
    }

    pub fn eval_atom(raw: *const anyopaque, state_id: u32, atom_id: u32) liveness.EvalError!bool {
        const self: *const SafetyAtomCtx = @ptrCast(@alignCast(raw));
        assert(atom_id < self.atoms.len);
        if (state_id != liveness.invalid_id and state_id != self.extra_state_id) {
            if (self.atom_bits.lookup(atom_id, state_id)) |hit| return hit;
            if (self.graph) |g| {
                if (state_id < g.level.len) self.env.ctx.stats.level = g.level[state_id];
                self.env.ctx.stats.distinct = @as(i64, state_id) + 1;
            }
            if (self.packed_graph) |pg| {
                return self.eval_atom_packed(pg, state_id, atom_id);
            }
        }
        const r = if (state_id == liveness.invalid_id or state_id == self.extra_state_id)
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
        if (pg.has_packed()) {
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

pub fn format_eval_err(gpa: Allocator, text: []const u8) OomError![]u8 {
    assert(text.len < std.math.maxInt(u32));
    if (std.mem.indexOf(u8, text, "is either undefined or not an operator.") != null) {
        return gpa.dupe(u8, text);
    }
    return std.fmt.allocPrint(gpa, "Evaluating a temporal property failed:\n{s}", .{text});
}

pub const PrefixReplay = union(enum) {
    none,
    eval_error: []u8,
    violated: liveness.SafetyHit,
};

pub const SafetyProbe = union(enum) {
    none,
    hit: liveness.SafetyHit,
    err: types.CheckResult,
};

fn remember_first(gpa: Allocator, first: *?liveness.SafetyHit, hit: ?liveness.SafetyHit) void {
    var candidate = hit orelse return;
    assert(candidate.states.len != 0);
    assert(candidate.states.len == candidate.actions.len);
    if (first.* == null) {
        first.* = candidate;
    } else candidate.deinit(gpa);
}

// Reproduce the online monitor's source order after speculative parallel evaluation
// fails. An error on an inactive particle or beyond a committed hit is irrelevant.
fn scan_prefix_trackers(
    gpa: Allocator,
    mon: *liveness.SafetyMonitor,
    prefix: *const types.CsrGraph,
    completed: u32,
    ev: liveness.SafetyEval,
) liveness.Error!?liveness.SafetyHit {
    assert(completed <= prefix.state_count);
    assert(prefix.offsets.len == prefix.state_count + 1);
    mon.reset();
    const prev_skip = mon.skip_atom_cache;
    mon.skip_atom_cache = false;
    defer mon.skip_atom_cache = prev_skip;
    var first: ?liveness.SafetyHit = null;
    errdefer if (first) |*hit| hit.deinit(gpa);
    for (prefix.init_indices) |id| remember_first(gpa, &first, try mon.on_init(id, ev));
    for (0..completed) |i| {
        const src: u32 = @intCast(i);
        var stutter = false;
        for (prefix.offsets[i]..prefix.offsets[i + 1]) |e| {
            const dst = prefix.edges[e];
            if (dst == src and stutter) continue;
            stutter = stutter or dst == src;
            const hit = try mon.on_step(src, dst, prefix.edge_acts[e], ev);
            remember_first(gpa, &first, hit);
        }
        if (!stutter) remember_first(gpa, &first, try mon.on_step(src, src, -1, ev));
        if (first) |hit| if (src >= hit.states[hit.states.len - 1]) break;
    }
    return first;
}

/// Cold-path serial replay of the committed BFS prefix after an atom evaluation fault.
pub fn replay_safety_prefix_eval_err(
    run: Run,
    low: *Lowered,
    view: general_bfs.LevelView,
    edge_offsets: []const u32,
    init_count: u32,
) OomError!PrefixReplay {
    assert(low.safety_mon != null);
    assert(init_count <= view.lvl_end);
    const offsets = try run.gpa.alloc(u32, @as(usize, view.state_count) + 1);
    defer run.gpa.free(offsets);
    const off_copy = @as(usize, view.lvl_end) + 1;
    @memcpy(offsets[0..off_copy], edge_offsets[0..off_copy]);
    @memset(offsets[off_copy..], @intCast(view.edge_count));
    const inits: []u32 = if (init_count > 0) try run.gpa.alloc(u32, init_count) else &.{};
    defer if (inits.len > 0) run.gpa.free(inits);
    for (inits, 0..) |*slot, i| slot.* = @intCast(i);
    const prefix: types.CsrGraph = .{
        .state_count = view.state_count,
        .init_indices = inits,
        .offsets = offsets,
        .edges = @constCast(view.edge_to[0..view.edge_count]),
        .edge_acts = @constCast(view.edge_act[0..view.edge_count]),
        .parent = &.{},
        .level = &.{},
        .in_act = &.{},
    };
    var err_text: std.ArrayList(u8) = .empty;
    defer err_text.deinit(run.gpa);
    var vm: general_ir.VmExec = .{};
    defer vm.deinit(run.gpa);
    run.env.reset_scratch();
    defer run.env.reset_scratch();
    const actx: SafetyAtomCtx = .{
        .env = run.env,
        .atoms = low.lw.atoms.items,
        .all_rows = view.all_rows,
        .n = view.n,
        .err_text = &err_text,
        .gpa = run.gpa,
        .live_ir = &low.live_ir,
        .vm = &vm,
        .packed_graph = view.packed_graph,
        .graph = &prefix,
    };
    const hit = scan_prefix_trackers(
        run.gpa,
        &low.safety_mon.?,
        &prefix,
        view.lvl_end,
        actx.safety_eval(),
    ) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return .{ .eval_error = try format_eval_err(run.gpa, err_text.items) },
        else => return .none,
    };
    return if (hit) |h| .{ .violated = h } else .none;
}

fn temp_expr_atoms_pure(run: Run, low: *const Lowered, root: liveness.TempId) bool {
    var stk: [64]liveness.TempId = undefined;
    var sp: usize = 1;
    stk[0] = root;
    while (sp > 0) {
        sp -= 1;
        const nd = low.pool.node(stk[sp]);
        switch (nd.kind) {
            .bool_const => {},
            .atom => {
                const eid = low.pool.atoms.items[nd.a].ext_id;
                if (eid >= low.lw.atoms.items.len) return false;
                const a = low.lw.atoms.items[eid];
                const mi = ir_mask.MaskAnalyzer.analyze(run.env, a.node, a.env, false);
                if (a.what == .unchanged or a.kind == .action_pred or
                    !mi.parallel_safe or !mi.closed)
                {
                    return false;
                }
            },
            .not_op, .eventually, .always => {
                if (sp >= stk.len) return false;
                stk[sp] = nd.a;
                sp += 1;
            },
            .and_op, .or_op => {
                const kids = low.pool.kids_of(stk[sp]);
                if (sp + kids.len > stk.len) return false;
                @memcpy(stk[sp .. sp + kids.len], kids);
                sp += kids.len;
            },
        }
    }
    return true;
}

fn mon_atoms_pure(run: Run, low: *const Lowered, mon: *const liveness.SafetyMonitor) bool {
    for (mon.trackers.items) |*tr| {
        for (0..tr.tab.particles.items.len) |pi| {
            for (tr.tab.preds_of(@intCast(pi))) |root| {
                if (!temp_expr_atoms_pure(run, low, root)) return false;
            }
        }
    }
    return true;
}

pub fn use_online_safety_mon(run: Run, low: *const Lowered) bool {
    assert(run.env.frozen);
    assert(run.opts.workers >= 1);
    const mon = &(low.safety_mon orelse return false);
    if (run.opts.workers == 1 or !run.opts.record_graph or !run.env.compiled.parallel_safe) {
        return true;
    }
    return !mon_atoms_pure(run, low, mon);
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
    try check_safety_graph_ext(run, low, graph, rows, null, .{}, r);
}

pub fn probe_safety_graph(
    run: Run,
    low: *Lowered,
    graph: *const types.CsrGraph,
    rows: []const ValueId,
    packed_graph: ?*const general_bfs.PackedGraph,
    atom_bits: liveness.BitTable,
) OomError!SafetyProbe {
    assert(run.env.frozen);
    assert(low.lw.pool == &low.pool);
    const mon = &(low.safety_mon orelse return .none);
    if (graph.state_count >= 512 or low.live_ir.packed_schema_hash != 0) {
        try low.live_ir.ensure_jit(
            run.gpa,
            &run.env.pool,
            if (packed_graph) |pg| if (pg.has_packed()) &pg.schema else null else null,
        );
    }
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
    var all_cached = atom_bits.slices.len >= low.lw.atoms.items.len;
    if (all_cached) {
        for (low.lw.atoms.items, 0..) |a, ai| {
            if (a.kind != .action_pred and !atom_bits.all_valid(@intCast(ai))) {
                all_cached = false;
                break;
            }
        }
    }
    const hit = mon.check_graph(graph, ev, all_cached) catch |err| {
        var er: types.CheckResult = .{};
        if (err == error.EvalFailed) {
            try set_safety_eval_failure(run.gpa, err_text.items, &run.env.pool, &er);
        } else {
            try live_failure(run.gpa, err, err_text.items, &er, .{});
        }
        return .{ .err = er };
    };
    if (hit) |h| return .{ .hit = h };
    return .none;
}

pub fn copy_failure_fields(dst: *types.CheckResult, src: types.CheckResult) void {
    assert(dst.status == .ok);
    assert(dst.violated_name == null);
    assert(dst.message == null);
    assert(dst.trace_text == null);
    assert(src.status != .ok);
    dst.status = src.status;
    dst.violated_name = src.violated_name;
    dst.message = src.message;
    dst.trace_text = src.trace_text;
    dst.loop_to = src.loop_to;
    dst.initial_violation = src.initial_violation;
    dst.safety_temporal = src.safety_temporal;
    dst.eval_code = src.eval_code;
    dst.fault = src.fault;
    dst.eval_nested = src.eval_nested;
}

pub fn check_safety_graph_ext(
    run: Run,
    low: *Lowered,
    graph: *const types.CsrGraph,
    rows: []const ValueId,
    packed_graph: ?*const general_bfs.PackedGraph,
    atom_bits: liveness.BitTable,
    r: *types.CheckResult,
) OomError!void {
    assert(r.status == .ok);
    assert(run.env.frozen);
    switch (try probe_safety_graph(run, low, graph, rows, packed_graph, atom_bits)) {
        .none => {},
        .hit => |h| try report_safety_hit(
            run,
            rows,
            packed_graph,
            run.env.var_count(),
            h,
            r,
            false,
        ),
        .err => |er| copy_failure_fields(r, er),
    }
}

pub fn set_safety_eval_failure(
    gpa: Allocator,
    text: []const u8,
    pool: *const value.ValuePool,
    r: *types.CheckResult,
) OomError!void {
    assert(r.status == .ok);
    assert(text.len <= std.math.maxInt(u32));
    r.fault = pool.fault(.succ_monitor);
    const origin = r.fault.origin;
    if (origin == .undefined_ident) {
        try set_failure(gpa, r, .config_error, "{s}", .{text});
        r.eval_code = 0;
        return;
    }
    try set_failure(gpa, r, .runtime_error, "Evaluating a temporal property failed:\n{s}", .{text});
    r.eval_code = if (origin == .overflow) 0 else types.eval_code_spec;
}

fn eval_tableau_preds(
    pool: *const liveness.TempExprPool,
    preds: []const liveness.TempId,
    state_id: u32,
    ev: liveness.SafetyEval,
) OomError!enum { hold, skip, err } {
    for (preds) |pred| {
        const v = liveness.eval_state_temp(pool, pred, state_id, ev) catch |e| {
            return if (e == error.OutOfMemory) error.OutOfMemory else .err;
        };
        if (!v) return .skip;
    }
    return .hold;
}

const ProbePair = struct { s: u32, p: u32 };

fn probe_enqueue(
    gpa: Allocator,
    pool: *const liveness.TempExprPool,
    tab: *const liveness.Tableau,
    s: u32,
    nodes: []const u32,
    ev: liveness.SafetyEval,
    seen: *std.AutoHashMapUnmanaged(u64, void),
    work: *std.ArrayList(ProbePair),
) OomError!bool {
    assert(pool.nodes.items.len > 0);
    assert(tab.particles.items.len > 0);
    for (nodes) |p| {
        switch (try eval_tableau_preds(pool, tab.preds_of(p), s, ev)) {
            .err => return true,
            .skip => continue,
            .hold => {},
        }
        const key = (@as(u64, s) << 32) | p;
        if (!(try seen.getOrPut(gpa, key)).found_existing) {
            try work.append(gpa, .{ .s = s, .p = p });
        }
    }
    return false;
}

fn probe_one_live_tableau(
    gpa: Allocator,
    pool: *const liveness.TempExprPool,
    tab: *const liveness.Tableau,
    graph: *const types.CsrGraph,
    ev: liveness.SafetyEval,
) OomError!bool {
    assert(graph.offsets.len == graph.state_count + 1);
    assert(tab.particles.items.len > 0);
    var seen: std.AutoHashMapUnmanaged(u64, void) = .empty;
    defer seen.deinit(gpa);
    var work: std.ArrayList(ProbePair) = .empty;
    defer work.deinit(gpa);
    for (graph.init_indices) |s| {
        if (try probe_enqueue(gpa, pool, tab, s, tab.init.items, ev, &seen, &work)) return true;
    }
    var head: usize = 0;
    while (head < work.items.len) : (head += 1) {
        const cur = work.items[head];
        for (graph.edges[graph.offsets[cur.s]..graph.offsets[cur.s + 1]]) |dst| {
            const succs = tab.succ_of(cur.p);
            if (try probe_enqueue(gpa, pool, tab, dst, succs, ev, &seen, &work)) return true;
        }
    }
    return false;
}

/// Checks reachable tableau state predicates of `low.norm` on `graph`; returns an eval-error
/// `CheckResult` when any reachable state triggers a temporal predicate error, else null.
pub fn probe_live_tableau_graph(
    run: Run,
    low: *Lowered,
    graph: *const types.CsrGraph,
    rows: []const ValueId,
    pg_opt: ?*const general_bfs.PackedGraph,
) OomError!?types.CheckResult {
    assert(run.env.frozen);
    assert(low.lw.pool == &low.pool);
    var err_text: std.ArrayList(u8) = .empty;
    defer err_text.deinit(run.gpa);
    var vm: general_ir.VmExec = .{};
    defer vm.deinit(run.gpa);
    const actx: SafetyAtomCtx = .{
        .env = run.env,
        .atoms = low.lw.atoms.items,
        .all_rows = rows,
        .packed_graph = pg_opt,
        .n = run.env.var_count(),
        .err_text = &err_text,
        .gpa = run.gpa,
        .live_ir = &low.live_ir,
        .vm = &vm,
    };
    const ev = actx.safety_eval();
    for (low.norm.groups.items) |*grp| {
        if (grp.tableau.pred_ids.items.len == 0) continue;
        if (try probe_one_live_tableau(run.gpa, &low.pool, &grp.tableau, graph, ev)) {
            var er: types.CheckResult = .{ .status = .ok };
            try set_safety_eval_failure(run.gpa, err_text.items, &run.env.pool, &er);
            return er;
        }
    }
    return null;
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
    is_deferred: bool,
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
    r.initial_violation = !is_deferred and hit.states.len == 1;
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

/// A worker still adds the partial successor set (including stuttering) after Next throws.
/// A second graph fault suppresses outer call-stack recovery, not the primary diagnostic.
pub fn recover_next(
    run: Run,
    low: *const Lowered,
    graph: *const types.CsrGraph,
    rows: []const ValueId,
    pg: ?*const general_bfs.PackedGraph,
    r: *types.CheckResult,
) OomError!void {
    assert(r.fault.phase == .next_eval);
    assert(run.env.frozen);
    if (r.status != .runtime_error or r.completed_expands >= graph.state_count) return;
    if (r.fault.origin == .module or run.opts.continue_on_error) return;
    const saved = run.env.step_budget;
    run.env.step_budget = 1 << 16;
    defer run.env.step_budget = saved;
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(run.gpa);
    const ctx: LiveCtx = .{
        .gpa = run.gpa,
        .env = run.env,
        .rows = rows,
        .packed_graph = pg,
        .force_stutter_subscript = true,
        .atoms = low.lw.atoms.items,
        .err_text = &text,
        .n = run.env.var_count(),
    };
    const failed = partial_source(&ctx, low, graph, @intCast(r.completed_expands)) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        if (err == error.EvalFailed and run.env.step_budget != 0) {
            switch (run.env.pool.fault_origin) {
                .module, .runtime, .undefined_ident => r.fault.recovery = .graph,
                else => {},
            }
        }
        return;
    };
    if (failed) r.fault.recovery = .graph;
}

fn partial_source(
    ctx: *const LiveCtx,
    low: *const Lowered,
    graph: *const types.CsrGraph,
    src: u32,
) liveness.Error!bool {
    assert(src < graph.state_count);
    assert(graph.offsets.len == graph.state_count + 1);
    var live = try liveness.LiveGraph.build(ctx.gpa, graph);
    defer live.deinit(ctx.gpa);
    var check = try liveness.Checker.init(ctx.gpa, &low.pool, graph, &live, ctx.evaluator());
    defer check.deinit();
    // TLC checks action obligations before state obligations. In particular SF has
    // separate action and state roots, whereas WF short-circuits inside one root.
    for (low.norm.lits.items) |lit| {
        if (low.pool.level(lit) != liveness.level_action) continue;
        for (live.edge_begin(src)..live.edge_begin(src + 1)) |e| {
            _ = try check.eval_pred(lit, src, @intCast(e));
        }
    }
    for (low.norm.lits.items) |lit| {
        if (low.pool.level(lit) < liveness.level_action) _ = try check.eval_pred(lit, src, null);
    }
    // At the first source the known pairs are exactly the consistent initial ones.
    // The diagnostic pass sees the pairs inserted by the worker before Next threw.
    if (src != 0 or graph.init_indices.len == 0) return false;
    for (low.norm.groups.items) |*group| {
        if (low.pool.node(group.tf).kind == .bool_const) return false;
        const twice = try repeats_next(ctx.gpa, &check, &group.tableau);
        if (twice) |result| return result;
    }
    return false;
}

/// A newly met particle expands its first unseen consistent successor before it
/// requests Next. That request throws, so its siblings remain for the diagnostic pass.
/// A fully written source or a finite counterexample ends replay without another throw.
fn repeats_next(
    gpa: Allocator,
    check: *liveness.Checker,
    tab: *const liveness.Tableau,
) liveness.Error!?bool {
    assert(check.live.state_count > 0);
    assert(tab.init.items.len <= tab.particles.items.len);
    const met = try gpa.alloc(bool, tab.particles.items.len);
    defer gpa.free(met);
    @memset(met, false);
    var order: std.ArrayList(u32) = .empty;
    defer order.deinit(gpa);
    for (tab.init.items) |p| {
        if (met[p] or !try liveness.state_sat_particle(check, tab, 0, p)) continue;
        met[p] = true;
        try order.append(gpa, p);
    }
    var pass: u32 = 0;
    while (pass < 2) : (pass += 1) {
        const before = order.items.len;
        for (0..before) |i| {
            var p = order.items[i];
            var had_edge = false;
            while (true) {
                for (tab.succ_of(p)) |q| {
                    if (!met[q] and !try liveness.state_sat_particle(check, tab, 0, q)) continue;
                    had_edge = true;
                    if (met[q]) continue;
                    if (tab.particles.items[q].next.len == 0) return false;
                    met[q] = true;
                    try order.append(gpa, q);
                    p = q;
                    break;
                } else break;
            }
            if (order.items.len > before) break;
            if (had_edge and pass == 0) return false;
        }
        if (order.items.len == before) return null;
    }
    return true;
}
