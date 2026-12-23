//! The per-search `Run` request and its pre-lowered temporal formulas (`Lowered`): the
//! tableau pool, the normalized liveness groups, the online safety monitor, and the
//! compiled liveness IR.
//!
//! Extracted from `pipeline.zig` as a lower-level sibling module (never imports `pipeline.zig`).
//! No function here calls itself: formula scans use explicit work stacks.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const cache = @import("cache.zig");
const eval = @import("eval.zig");
const general_ir = @import("general_ir.zig");
const intern = @import("intern.zig");
const live_lower = @import("pipeline_live_lower.zig");
const liveness = @import("liveness.zig");
const types = @import("types.zig");
const value = @import("value.zig");
const pipe_base = @import("pipeline_base.zig");

const Allocator = std.mem.Allocator;
const NodeId = ast.NodeId;
const TempId = liveness.TempId;
const invalid = intern.invalid_id;
const EnabledMap = live_lower.EnabledMap;
const LowerError = live_lower.LowerError;
const Lowerer = live_lower.Lowerer;
const OomError = pipe_base.OomError;
const set_failure = pipe_base.set_failure;
const live_failure = pipe_base.live_failure;

/// Initializes `low` in place when `run` has temporal properties and checks for tautologies.
/// Returns a terminal pre-search result on lowering error or tautology, or null on success.
pub fn prepare_lowered(
    run: Run,
    low: *Lowered,
    has_low: *bool,
) OomError!?types.CheckResult {
    assert(run.env.frozen);
    assert(!has_low.*);
    if (run.env.live_props.items.len == 0) return null;
    var pre: types.CheckResult = .{ .status = .ok };
    if (!try low.init_in_place(run, &pre, true)) return pre;
    has_low.* = true;
    if (low.is_tautology()) {
        try set_failure(run.gpa, &pre, .tautology, "The temporal property is a tautology.", .{});
        return pre;
    }
    return null;
}

/// One search request: the model environment, options, and pre-lowered temporal formulas.
/// Plain data: the tier functions over it live in `pipeline_search.zig` and its siblings.
pub const Run = struct {
    gpa: Allocator,
    io: std.Io,
    env: *eval.ModelEnv,
    enabled: *const EnabledMap,
    opts: types.CheckOptions,
    stage2_out: ?*?cache.Stage2Entry = null,
    assumptions_verified: bool = false,
    skip_live_obs: bool = false,
    allow_jit_run: bool = true,
    pre_low: ?*Lowered = null,
};

/// The fairness conditions and temporal properties lowered and normalized once, for whichever
/// atom evaluator checks them. `lw` points into `pool`, so a `Lowered` never moves.
pub const Lowered = struct {
    pool: liveness.TempExprPool,
    lw: Lowerer,
    norm: liveness.Normalized,
    live_ir: general_ir.LiveCompiled = .empty,
    safety_mon: ?liveness.SafetyMonitor = null,
    tautology_hit: bool = false,

    /// False (with `r` filled, nothing left to free) when the formulas cannot be lowered.
    pub fn init_in_place(
        self: *Lowered,
        run: Run,
        r: *types.CheckResult,
        split_safety: bool,
    ) OomError!bool {
        assert(r.status == .ok);
        assert(run.env.frozen);
        const gpa = run.gpa;
        self.pool = liveness.TempExprPool.init(gpa) catch return error.OutOfMemory;
        self.lw = .{ .gpa = gpa, .env = run.env, .pool = &self.pool, .enabled = run.enabled };
        self.norm = .{};
        self.live_ir = .empty;
        self.safety_mon = null;
        self.tautology_hit = false;
        var ready = false;
        defer if (!ready) self.deinit(gpa);
        var fair: std.ArrayList(TempId) = .empty;
        defer fair.deinit(gpa);
        var props: std.ArrayList(TempId) = .empty;
        defer props.deinit(gpa);
        lower_all(&self.lw, &fair, &props) catch |err| {
            try lower_failure(run, &self.lw, err, r);
            return false;
        };
        var live_props: std.ArrayList(TempId) = .empty;
        defer live_props.deinit(gpa);
        const can_split = split_safety and fair.items.len == 0;
        if (!try self.split_props(gpa, can_split, props.items, &live_props, r)) return false;
        if (live_props.items.len > 0) {
            self.norm = liveness.normalize_temporal(
                gpa,
                &self.pool,
                fair.items,
                live_props.items,
            ) catch |err| {
                try live_failure(gpa, err, "", r);
                return false;
            };
            self.tautology_hit = self.safety_mon == null and
                self.norm.is_tautology(&self.pool) and
                try is_direct_prop_tautology(run.env);
        }
        try self.build_live_ir(gpa, run.env);
        ready = true;
        return true;
    }

    fn split_props(
        self: *Lowered,
        gpa: Allocator,
        can_split: bool,
        props: []const TempId,
        live_props: *std.ArrayList(TempId),
        r: *types.CheckResult,
    ) OomError!bool {
        assert(r.status == .ok);
        assert(live_props.items.len == 0);
        for (props, 0..) |pt, pi| {
            const is_live_form = prop_has_liveness(
                self.lw.env,
                self.lw.env.live_props.items[pi].node,
            );
            if (can_split and !is_live_form) {
                const tab = liveness.build_safety_tableau(gpa, &self.pool, pt) catch |err| {
                    try live_failure(gpa, err, "", r);
                    return false;
                };
                if (tab) |t| {
                    if (self.safety_mon == null) {
                        self.safety_mon = liveness.SafetyMonitor.init(gpa, &self.pool);
                    }
                    self.safety_mon.?.add_tracker(@intCast(pi), t) catch |err| {
                        var t_mut = t;
                        t_mut.deinit(gpa);
                        try live_failure(gpa, err, "", r);
                        return false;
                    };
                    continue;
                }
            }
            try live_props.append(gpa, pt);
        }
        return true;
    }

    const LiveScanItem = struct { n: NodeId, neg: bool };

    fn prop_has_liveness(env: *const eval.ModelEnv, root: NodeId) bool {
        assert(root != invalid);
        assert(env.frozen);
        var stack: [128]LiveScanItem = undefined;
        var sp: usize = 1;
        stack[0] = .{ .n = root, .neg = false };
        var steps: u32 = 0;
        while (sp > 0 and steps < 2048) : (steps += 1) {
            sp -= 1;
            const cur = stack[sp];
            if (cur.n == invalid or cur.n >= env.store.nodes.items.len) continue;
            switch (env.store.nodes.items[cur.n]) {
                .op => |o| {
                    if (op_is_live_pol(o.kind, cur.neg)) return true;
                    push_live_op_kids(env, o, cur.neg, &stack, &sp);
                },
                .ident => |i| push_live_ident(env, i, cur.neg, &stack, &sp),
                .quant => |q| push_live_item(&stack, &sp, q.body, cur.neg),
                .if_expr => |ie| {
                    push_live_item(&stack, &sp, ie.then_br, cur.neg);
                    push_live_item(&stack, &sp, ie.else_br, cur.neg);
                },
                .let_in => |l| push_live_item(&stack, &sp, l.body, cur.neg),
                .label => |lb| push_live_item(&stack, &sp, lb.body, cur.neg),
                else => {},
            }
        }
        return false;
    }

    fn op_is_live_pol(kind: ast.OpKind, neg: bool) bool {
        assert(@backingInt(kind) <= 255);
        assert(@sizeOf(ast.OpKind) == 1);
        return switch (kind) {
            .eventually => !neg,
            .always => neg,
            .leads_to, .wf, .sf => true,
            else => false,
        };
    }

    fn push_live_item(stk: *[128]LiveScanItem, sp: *usize, n: NodeId, neg: bool) void {
        assert(sp.* <= stk.len);
        if (sp.* < stk.len) {
            stk[sp.*] = .{ .n = n, .neg = neg };
            sp.* += 1;
        }
        assert(sp.* <= stk.len);
    }

    fn push_live_op_kids(
        env: *const eval.ModelEnv,
        o: @FieldType(ast.Expr, "op"),
        neg: bool,
        stk: *[128]LiveScanItem,
        sp: *usize,
    ) void {
        assert(sp.* <= stk.len);
        const args = ast.AstStore.get_slice(NodeId, &env.store.node_ids, o.args);
        assert(args.len <= std.math.maxInt(u32));
        if (o.kind == .not_op and args.len == 1) {
            push_live_item(stk, sp, args[0], !neg);
        } else if (o.kind == .imp and args.len == 2) {
            push_live_item(stk, sp, args[0], !neg);
            push_live_item(stk, sp, args[1], neg);
        } else if (o.kind == .eqv and args.len == 2) {
            push_live_item(stk, sp, args[0], false);
            push_live_item(stk, sp, args[0], true);
            push_live_item(stk, sp, args[1], false);
            push_live_item(stk, sp, args[1], true);
        } else {
            for (args) |a| push_live_item(stk, sp, a, neg);
        }
    }

    fn push_live_ident(
        env: *const eval.ModelEnv,
        i: @FieldType(ast.Expr, "ident"),
        neg: bool,
        stk: *[128]LiveScanItem,
        sp: *usize,
    ) void {
        assert(sp.* <= stk.len);
        assert(env.frozen);
        if (i.module_alias != invalid) return;
        const s = env.scope_sym(env.root_scope, i.name) orelse return;
        if (s.kind != .def) return;
        const d = if (env.def_over.get(s.id)) |ov| ov.def else s.id;
        const b = if (d == invalid) invalid else env.store.defs.items[d].body;
        if (b != invalid) push_live_item(stk, sp, b, neg);
    }

    fn build_live_ir(self: *Lowered, gpa: Allocator, env: *eval.ModelEnv) OomError!void {
        assert(env.frozen);
        assert(self.live_ir.atoms.len == 0);
        const atoms = self.lw.atoms.items;
        if (atoms.len == 0) return;
        const specs = try gpa.alloc(general_ir.LiveAtomSpec, atoms.len);
        defer gpa.free(specs);
        for (atoms, 0..) |a, k| {
            const kind: general_ir.LiveAtomKind = switch (a.what) {
                .unchanged => if (a.has_unchanged_vars) .skip else .value_expr,
                .enabled => .enabled,
                .pred => if (a.kind == .action_pred) .action_pred else .state_pred,
            };
            specs[k] = .{ .kind = kind, .node = a.node, .env = a.env };
        }
        self.live_ir = try general_ir.LiveCompiled.build(gpa, env, specs);
        env.reset_scratch();
    }

    fn is_direct_prop_tautology(env: *eval.ModelEnv) OomError!bool {
        assert(env.frozen);
        if (env.live_props.items.len == 0) return false;
        for (env.live_props.items) |p| {
            if (try prop_bool_val(env, p.node, p.env) != .t) return false;
        }
        assert(env.live_props.items.len > 0);
        return true;
    }

    const Tri = enum { f, t, u };
    const PropFrame = struct { n: NodeId, e: u32, st: u8, acc: Tri };

    /// Purely propositional evaluation of a temporal formula without folding `[]`/`<>` over bools.
    /// Matches Java TLC's empty-`OrderOfSolution` tautology check (`EmptyOrderOfSolutions` = 77,
    /// while `<>TRUE => <>[]TRUE` in `Github790` keeps 1 branch and exits 0).
    fn prop_bool_val(env: *eval.ModelEnv, root: NodeId, env0: u32) OomError!Tri {
        assert(root != invalid);
        assert(env.frozen);
        var stk: [64]PropFrame = undefined;
        var sp: usize = 1;
        stk[0] = .{ .n = root, .e = env0, .st = 0, .acc = .u };
        var res: Tri = .u;
        var steps: u32 = 0;
        while (sp > 0 and steps < 512) : (steps += 1) {
            const top = &stk[sp - 1];
            if (top.st == 0) {
                try prop_bool_enter(env, &stk, &sp, &res);
            } else {
                prop_bool_finish(env, &stk, &sp, &res);
            }
        }
        return if (sp == 0) res else .u;
    }

    fn prop_const_tri(env: *eval.ModelEnv, n: NodeId, e: u32) OomError!Tri {
        assert(n != invalid);
        assert(env.frozen);
        const lvl = env.node_level_in_env(n, e) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return .u,
        };
        if (lvl != liveness.level_constant) return .u;
        const saved = env.pool.err_msg.items.len;
        const v = env.eval(n, e) catch |err| {
            env.abort();
            env.pool.restore_err_len(saved);
            env.reset_scratch();
            switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return .u,
            }
        };
        const out: Tri = if (v == value.true_id) .t else if (v == value.false_id) .f else .u;
        env.reset_scratch();
        return out;
    }

    fn prop_quant_empty_tri(
        env: *eval.ModelEnv,
        q: @FieldType(ast.Expr, "quant"),
        e: u32,
    ) OomError!Tri {
        assert(q.body != invalid);
        assert(env.frozen);
        for (ast.AstStore.get_slice(ast.Bound, &env.store.bounds, q.bounds)) |b| {
            if (b.set_node == invalid) return .u;
            const lvl = env.node_level_in_env(b.set_node, e) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return .u,
            };
            if (lvl != liveness.level_constant) return .u;
            const saved = env.pool.err_msg.items.len;
            const sv = env.eval(b.set_node, e) catch |err| {
                env.abort();
                env.pool.restore_err_len(saved);
                env.reset_scratch();
                switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => return .u,
                }
            };
            if (!env.pool.is_set(sv)) {
                env.reset_scratch();
                return .u;
            }
            const ks = env.pool.known_size(sv);
            const elem_empty = if (ks >= 0) ks == 0 else blk: {
                const es = env.pool.elems(sv) catch |err| {
                    env.pool.restore_err_len(saved);
                    env.reset_scratch();
                    switch (err) {
                        error.OutOfMemory => return error.OutOfMemory,
                        error.EvalFailed => return .u,
                    }
                };
                break :blk env.pool.get(es).n == 0;
            };
            env.reset_scratch();
            if (elem_empty) return if (q.is_forall) .t else .f;
        }
        return .u;
    }

    fn prop_bool_enter(
        env: *eval.ModelEnv,
        stk: *[64]PropFrame,
        sp: *usize,
        res: *Tri,
    ) OomError!void {
        assert(sp.* > 0);
        const top = &stk[sp.* - 1];
        assert(top.st == 0);
        switch (env.store.nodes.items[top.n]) {
            .bool_lit => |b| {
                res.* = if (b) .t else .f;
                sp.* -= 1;
            },
            .label => |lb| {
                top.n = lb.body;
            },
            .if_expr => |ie| {
                const cond = try prop_const_tri(env, ie.cond, top.e);
                switch (cond) {
                    .t => top.n = ie.then_br,
                    .f => top.n = ie.else_br,
                    .u => {
                        res.* = .u;
                        sp.* -= 1;
                    },
                }
            },
            .ident => {
                const expanded = env.expand_goal(top.n, top.e) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => null,
                };
                if (expanded) |exp| {
                    top.n = exp.node;
                    top.e = exp.env;
                } else {
                    res.* = try prop_const_tri(env, top.n, top.e);
                    sp.* -= 1;
                }
            },
            .quant => |q| {
                res.* = try prop_quant_empty_tri(env, q, top.e);
                sp.* -= 1;
            },
            .op => |o| {
                const args = ast.AstStore.get_slice(NodeId, &env.store.node_ids, o.args);
                const is_prop = o.kind == .not_op or o.kind == .always or
                    o.kind == .eventually or o.kind == .imp or o.kind == .and_op or
                    o.kind == .or_op or o.kind == .conj_list or o.kind == .disj_list;
                if (is_prop and args.len > 0 and sp.* < stk.len) {
                    top.st = 1;
                    top.acc = if (o.kind == .and_op or o.kind == .conj_list) .t else .f;
                    stk[sp.*] = .{ .n = args[0], .e = top.e, .st = 0, .acc = .u };
                    sp.* += 1;
                } else {
                    res.* = try prop_const_tri(env, top.n, top.e);
                    sp.* -= 1;
                }
            },
            else => {
                res.* = try prop_const_tri(env, top.n, top.e);
                sp.* -= 1;
            },
        }
    }

    fn prop_bool_finish(env: *eval.ModelEnv, stk: *[64]PropFrame, sp: *usize, res: *Tri) void {
        assert(sp.* > 0);
        const top = &stk[sp.* - 1];
        assert(top.st > 0);
        const o = env.store.nodes.items[top.n].op;
        const args = ast.AstStore.get_slice(NodeId, &env.store.node_ids, o.args);
        if (o.kind == .not_op) {
            res.* = switch (res.*) {
                .t => .f,
                .f => .t,
                .u => .u,
            };
            sp.* -= 1;
        } else if (o.kind == .always or o.kind == .eventually) {
            sp.* -= 1;
        } else if (o.kind == .imp) {
            if (top.st == 1) {
                if (res.* == .f) {
                    res.* = .t;
                    sp.* -= 1;
                } else if (sp.* < stk.len) {
                    top.acc = res.*;
                    top.st = 2;
                    stk[sp.*] = .{ .n = args[1], .e = top.e, .st = 0, .acc = .u };
                    sp.* += 1;
                } else {
                    res.* = .u;
                    sp.* -= 1;
                }
            } else {
                res.* = if (res.* == .t) .t else if (top.acc == .t and res.* == .f) .f else .u;
                sp.* -= 1;
            }
        } else {
            const is_and = o.kind == .and_op or o.kind == .conj_list;
            if ((is_and and res.* == .f) or (!is_and and res.* == .t)) {
                sp.* -= 1;
            } else {
                if (res.* == .u) top.acc = .u;
                if (top.st < args.len and sp.* < stk.len) {
                    const nxt_arg = args[top.st];
                    top.st += 1;
                    stk[sp.*] = .{ .n = nxt_arg, .e = top.e, .st = 0, .acc = .u };
                    sp.* += 1;
                } else {
                    res.* = top.acc;
                    sp.* -= 1;
                }
            }
        }
    }

    pub fn is_tautology(self: *const Lowered) bool {
        assert(self.lw.pool == &self.pool);
        assert(self.lw.atoms.items.len < invalid);
        return self.tautology_hit;
    }

    pub fn deinit(self: *Lowered, gpa: Allocator) void {
        assert(self.lw.pool == &self.pool);
        assert(self.lw.atoms.items.len < invalid);
        self.live_ir.deinit(gpa);
        if (self.safety_mon) |*mon| mon.deinit();
        self.norm.deinit(gpa);
        self.lw.deinit();
        self.pool.deinit(gpa);
    }
};

fn lower_all(
    lw: *Lowerer,
    fair: *std.ArrayList(TempId),
    props: *std.ArrayList(TempId),
) LowerError!void {
    assert(fair.items.len == 0);
    assert(props.items.len == 0);
    lw.in_fairness = true;
    for (lw.env.fairness.items) |p| try fair.append(lw.gpa, try lw.lower(p));
    lw.in_fairness = false;
    for (lw.env.live_props.items) |p| try props.append(lw.gpa, try lw.lower(p));
    assert(props.items.len == lw.env.live_props.items.len);
}

fn lower_failure(
    run: Run,
    lw: *const Lowerer,
    err: LowerError,
    r: *types.CheckResult,
) OomError!void {
    assert(r.status == .ok);
    assert(run.env.frozen);
    const live_err: liveness.Error = switch (err) {
        error.Unsupported => return unsupported_failure(run, lw, r),
        else => |e| e,
    };
    return live_failure(run.gpa, live_err, lw.err_text.items, r);
}

fn unsupported_failure(run: Run, lw: *const Lowerer, r: *types.CheckResult) OomError!void {
    assert(lw.why.len > 0);
    assert(lw.why_node != invalid);
    var at: std.ArrayList(u8) = .empty;
    defer at.deinit(run.gpa);
    run.env.loc_text(lw.why_node, &at) catch return error.OutOfMemory;
    return set_failure(run.gpa, r, .runtime_error, "TLC cannot handle the temporal formula at " ++
        "{s}: {s} is not supported by tiger-tla yet.", .{ at.items, lw.why });
}
