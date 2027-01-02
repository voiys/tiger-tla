//! Static sequence-length bound inference and lane-boundary-aware sequence headroom tightening.
//!
//! Zero recursion; every AST and domain traversal uses explicit bounded work stacks.
//! Any inferred sequence capacity stays speculative (`trusted_domains = false`) so unexpected
//! runtime growth triggers clean `status_bail` -> fallback rather than truncation.

const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const intern = @import("intern.zig");
const lower = @import("gpu_lower.zig");
const lower_types = @import("gpu_lower_types.zig");
const obs_mod = @import("gpu_dom_infer_obs.zig");
const scan = @import("gpu_dom_infer_scan.zig");
const value = @import("value.zig");

const none = intern.invalid_id;
const Id = value.ValueId;
const Err = lower.Err;
const Term = lower.Term;
const DomId = lower.DomId;
const DomPool = lower.DomPool;
const ExtCtx = lower.ExtCtx;
const VarLayoutInfo = lower.VarLayoutInfo;

const SeqInferState = struct {
    ctx: ExtCtx,
    pool: *const DomPool,
    vars: []const VarLayoutInfo,
    is_target: [64]bool = @splat(false),
    opaque_var: [64]bool = @splat(false),
    bound: [64]u16 = @splat(0),
    has_bound: [64]bool = @splat(false),

    fn mark_all_opaque(self: *SeqInferState) void {
        assert(self.vars.len <= 64);
        assert(self.vars.len > 0);
        for (0..self.vars.len) |i| {
            if (self.is_target[i]) self.opaque_var[i] = true;
        }
    }

    fn expand_step(self: *SeqInferState, raw: Term) Err!?Term {
        assert(raw.node < self.ctx.node_count());
        assert(raw.env < self.ctx.cell_count());
        return self.ctx.expand(raw) catch |e| {
            try oom_only(e);
            self.mark_all_opaque();
            return null;
        };
    }
};

fn oom_only(err: Err) error{OutOfMemory}!void {
    return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.Bail => {},
    };
}

/// Statically bounds uncapped `Seq(...)` state variables from Init lengths and non-growing
/// action constructors (`[i \in 1..K |-> ...]`, `SubSeq`, `Tail`, `SelectSeq`, and prefix
/// splices `SubSeq(a, 1, c-1) \o SubSeq(b, c, Len(b))`). Marks inferred caps speculative.
pub fn infer_static_seq_caps(
    ctx: ExtCtx,
    pool: *const DomPool,
    vars: []VarLayoutInfo,
    init_rows: []const Id,
) Err!void {
    const nvars = vars.len;
    assert(nvars > 0);
    assert(nvars <= 64);
    assert(init_rows.len % nvars == 0);

    var st: SeqInferState = .{ .ctx = ctx, .pool = pool, .vars = vars };
    var any_target = false;
    for (vars, 0..) |v, vi| {
        if (scan.var_needs_seq_cap(pool, v)) {
            st.is_target[vi] = true;
            st.has_bound[vi] = true;
            any_target = true;
        } else if (v.dom != none and v.seq_cap > 0) {
            st.bound[vi] = v.seq_cap;
            st.has_bound[vi] = true;
        }
    }
    if (!any_target) return;

    const n_init = init_rows.len / nvars;
    for (0..n_init) |ri| {
        for (0..nvars) |vi| {
            if (!st.is_target[vi] or st.opaque_var[vi]) continue;
            _ = obs_mod.observe_seq_len_into(
                ctx.pool,
                pool,
                vars[vi].dom,
                init_rows[ri * nvars + vi],
                &st.bound[vi],
            ) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.Bail => st.opaque_var[vi] = true,
            };
        }
    }
    try run_seq_bound_fixpoint(&st);
    for (0..nvars) |vi| {
        if (st.is_target[vi] and !st.opaque_var[vi] and st.bound[vi] > 0 and st.bound[vi] <= 64) {
            vars[vi].seq_cap = st.bound[vi];
            vars[vi].speculative = true;
        }
    }
}

fn run_seq_bound_fixpoint(st: *SeqInferState) Err!void {
    assert(st.vars.len > 0);
    assert(st.vars.len <= 64);
    var converged = false;
    for (0..4) |_| {
        const before: [64]u16 = st.bound;
        for (st.ctx.model.groups) |g| {
            if (g.kind == .action) try walk_action_seq_writes(st, .{ .node = g.root, .env = 0 });
        }
        var changed = false;
        for (0..st.vars.len) |i| {
            if (st.is_target[i] and !st.opaque_var[i] and st.bound[i] != before[i]) {
                changed = true;
            }
        }
        if (!changed) {
            converged = true;
            break;
        }
    }
    if (!converged) st.mark_all_opaque();
}

fn walk_action_seq_writes(st: *SeqInferState, root: Term) Err!void {
    assert(root.node < st.ctx.node_count());
    assert(root.env < st.ctx.cell_count());
    var work: std.ArrayList(Term) = .empty;
    defer work.deinit(st.ctx.gpa);
    try work.append(st.ctx.gpa, root);
    for (0..lower.max_work) |_| {
        const raw = work.pop() orelse return;
        const t = (try st.expand_step(raw)) orelse return;
        const n = st.ctx.expr(t);
        switch (n) {
            .op => |o| {
                if (o.kind == .and_ or o.kind == .or_) {
                    for (o.args) |a| try work.append(st.ctx.gpa, t.with(a));
                } else if (o.kind == .eq) {
                    try analyze_eq_seq_write(st, t, o.args);
                } else {
                    try mark_primed_targets_opaque(st, t);
                }
            },
            .if_expr => |ie| {
                try work.append(st.ctx.gpa, t.with(ie.then_br));
                try work.append(st.ctx.gpa, t.with(ie.else_br));
            },
            .let_bind => |lb| {
                const le = st.ctx.emit_cell(t.env, lb.sym, .thunk, lb.val, t.env) catch |e| {
                    try oom_only(e);
                    return st.mark_all_opaque();
                };
                try work.append(st.ctx.gpa, .{ .node = lb.body, .env = le });
            },
            .quant => |q| {
                if (!q.is_forall) {
                    try work.append(st.ctx.gpa, t.with(q.body));
                } else {
                    try mark_primed_targets_opaque(st, t);
                }
            },
            else => try mark_primed_targets_opaque(st, t),
        }
    }
    st.mark_all_opaque();
}

fn mark_primed_targets_opaque(st: *SeqInferState, root: Term) Err!void {
    assert(root.node < st.ctx.node_count());
    assert(root.env < st.ctx.cell_count());
    var work: std.ArrayList(Term) = .empty;
    defer work.deinit(st.ctx.gpa);
    try work.append(st.ctx.gpa, root);
    for (0..512) |_| {
        const raw = work.pop() orelse return;
        if (work.items.len >= 512) return st.mark_all_opaque();
        const cur = (try st.expand_step(raw)) orelse return;
        const n = st.ctx.expr(cur);
        switch (n) {
            .state_var => |sv| if (sv.primed and st.is_target[sv.idx]) {
                st.opaque_var[sv.idx] = true;
            },
            .op_call, .apply_expr => return st.mark_all_opaque(),
            .let_bind => {
                const le = lower.walk_scope(st.ctx, cur) catch |e| {
                    try oom_only(e);
                    return st.mark_all_opaque();
                };
                try work.append(st.ctx.gpa, .{ .node = n.let_bind.body, .env = le });
            },
            else => try lower.push_term_kids(st.ctx, cur.node, cur.env, &work),
        }
    }
    st.mark_all_opaque();
}

pub fn is_unchanged_tuple_eq(ctx: ExtCtx, lhs: Term, rhs: Term) Err!bool {
    assert(lhs.node < ctx.node_count());
    assert(rhs.node < ctx.node_count());
    const ln = ctx.expr(lhs);
    const rn = ctx.expr(rhs);
    if (ln != .op or ln.op.kind != .tuple or rn != .op or rn.op.kind != .tuple) return false;
    if (ln.op.args.len != rn.op.args.len) return false;
    for (ln.op.args, rn.op.args) |la, ra| {
        const le = ctx.expand_lhs(lhs.with(la)) catch |e| {
            try oom_only(e);
            return false;
        };
        const re = ctx.expand_lhs(rhs.with(ra)) catch |e| {
            try oom_only(e);
            return false;
        };
        const lne = ctx.expr(le);
        const rne = ctx.expr(re);
        if (lne != .state_var or rne != .state_var) return false;
        if (!lne.state_var.primed or rne.state_var.primed) return false;
        if (lne.state_var.idx != rne.state_var.idx) return false;
    }
    return true;
}

fn analyze_eq_seq_write(st: *SeqInferState, t: Term, xs: []const core_ir.ExprId) Err!void {
    assert(t.node < st.ctx.node_count());
    if (xs.len != 2) return mark_primed_targets_opaque(st, t);
    const lhs = st.ctx.expand_lhs(t.with(xs[0])) catch |e| {
        try oom_only(e);
        return mark_primed_targets_opaque(st, t);
    };
    const ln = st.ctx.expr(lhs);
    if (ln != .state_var or !ln.state_var.primed) {
        const rhs_l = st.ctx.expand_lhs(t.with(xs[1])) catch |e| {
            try oom_only(e);
            return mark_primed_targets_opaque(st, t);
        };
        if (try is_unchanged_tuple_eq(st.ctx, lhs, rhs_l)) return;
        return mark_primed_targets_opaque(st, t);
    }
    const vi = ln.state_var.idx;
    assert(vi < st.vars.len);
    if (!st.is_target[vi] or st.opaque_var[vi]) return;
    if (!try analyze_var_rhs(st, vi, st.vars[vi].dom, t.with(xs[1]))) {
        st.opaque_var[vi] = true;
    }
}

const RhsTask = struct { dom: DomId, term: Term };

fn analyze_var_rhs(st: *SeqInferState, vi: u32, dom: DomId, root_rhs: Term) Err!bool {
    assert(vi < st.vars.len);
    assert(dom < st.pool.nodes.items.len);
    var work: std.ArrayList(RhsTask) = .empty;
    defer work.deinit(st.ctx.gpa);
    try work.append(st.ctx.gpa, .{ .dom = dom, .term = root_rhs });
    var steps: u32 = 0;
    while (work.pop()) |item| {
        steps += 1;
        if (steps > 128) return false;
        const cur = st.ctx.expand(item.term) catch |e| {
            try oom_only(e);
            return false;
        };
        const n = st.ctx.expr(cur);
        if (n == .if_expr) {
            try work.append(st.ctx.gpa, .{ .dom = item.dom, .term = cur.with(n.if_expr.then_br) });
            try work.append(st.ctx.gpa, .{ .dom = item.dom, .term = cur.with(n.if_expr.else_br) });
            continue;
        }
        if (n == .let_bind) {
            const lb = n.let_bind;
            const le = st.ctx.emit_cell(cur.env, lb.sym, .thunk, lb.val, cur.env) catch |e| {
                try oom_only(e);
                return false;
            };
            try work.append(st.ctx.gpa, .{
                .dom = item.dom,
                .term = .{ .node = lb.body, .env = le },
            });
            continue;
        }
        if (n == .local_ref and st.ctx.sym_info(n.local_ref).kind == .at_val) continue;
        const dkind = st.pool.nodes.items[item.dom].kind;
        if (dkind == .sequence) {
            const b = (try expr_seq_len_bound(st, vi, cur)) orelse return false;
            if (b > 64) return false;
            if (b > st.bound[vi]) st.bound[vi] = b;
            continue;
        }
        if (st.ctx.variable_of(cur)) |src_vi| {
            if (src_vi == vi) continue;
            if (!st.has_bound[src_vi] or st.opaque_var[src_vi]) return false;
            if (st.bound[src_vi] > st.bound[vi]) st.bound[vi] = st.bound[src_vi];
            continue;
        }
        if (!try step_composite_seq_rhs(st, &work, item.dom, dkind, cur, n)) return false;
    }
    return true;
}

fn step_composite_seq_rhs(
    st: *SeqInferState,
    work: *std.ArrayList(RhsTask),
    dom: DomId,
    dkind: lower_types.DomKind,
    cur: Term,
    n: lower_types.CoreExpr,
) Err!bool {
    assert(cur.node < st.ctx.node_count());
    assert(dom < st.pool.nodes.items.len);
    switch (dkind) {
        .function => |f| {
            if (n == .fcn_def and n.fcn_def.rec_sym == none) {
                try work.append(st.ctx.gpa, .{ .dom = f.elem, .term = cur.with(n.fcn_def.body) });
                return true;
            }
            if (n == .except_one and !n.except_one.is_field) {
                const es = n.except_one;
                try work.append(st.ctx.gpa, .{ .dom = f.elem, .term = cur.with(es.val_expr) });
                try work.append(st.ctx.gpa, .{ .dom = dom, .term = cur.with(es.base) });
                return true;
            }
            return false;
        },
        .record => |fields| {
            if (n == .record) {
                for (fields) |rf| {
                    if (!st.pool.has_uncapped_seq(rf.dom)) continue;
                    var found = false;
                    for (n.record) |cf| {
                        if (cf.name == rf.name) {
                            try work.append(st.ctx.gpa, .{
                                .dom = rf.dom,
                                .term = cur.with(cf.expr),
                            });
                            found = true;
                            break;
                        }
                    }
                    if (!found) return false;
                }
                return true;
            }
            if (n == .except_one and n.except_one.is_field) {
                const es = n.except_one;
                for (fields) |rf| {
                    if (rf.name == es.key_or_field and st.pool.has_uncapped_seq(rf.dom)) {
                        try work.append(st.ctx.gpa, .{
                            .dom = rf.dom,
                            .term = cur.with(es.val_expr),
                        });
                        break;
                    }
                }
                try work.append(st.ctx.gpa, .{ .dom = dom, .term = cur.with(es.base) });
                return true;
            }
            return false;
        },
        else => return false,
    }
}

fn root_var_of_term(ctx: ExtCtx, term0: Term) Err!?u32 {
    assert(term0.node < ctx.node_count());
    assert(term0.env < ctx.cell_count());
    var t = term0;
    for (0..16) |_| {
        t = ctx.expand(t) catch |e| {
            try oom_only(e);
            return null;
        };
        if (ctx.variable_of(t)) |vi| return vi;
        switch (ctx.expr(t)) {
            .fcn_apply => |fa| t = t.with(fa.fcn),
            .field_get => |fg| t = t.with(fg.rec),
            else => return null,
        }
    }
    return null;
}

fn same_expr_path(ctx: ExtCtx, a0: Term, b0: Term) Err!bool {
    assert(a0.node < ctx.node_count());
    assert(b0.node < ctx.node_count());
    var a = a0;
    var b = b0;
    for (0..16) |_| {
        a = ctx.expand(a) catch |e| {
            try oom_only(e);
            return false;
        };
        b = ctx.expand(b) catch |e| {
            try oom_only(e);
            return false;
        };
        const na = ctx.expr(a);
        const nb = ctx.expr(b);
        if (@as(std.meta.Tag(lower_types.CoreExpr), na) != nb) return false;
        switch (na) {
            .state_var => |sa| {
                const sb = nb.state_var;
                return sa.idx == sb.idx and sa.primed == sb.primed;
            },
            .local_ref => |la| return la == nb.local_ref,
            .field_get => |fa| {
                if (fa.field != nb.field_get.field) return false;
                a = a.with(fa.rec);
                b = b.with(nb.field_get.rec);
            },
            .fcn_apply => |fa| {
                if (fa.args.len != 1 or nb.fcn_apply.args.len != 1) return false;
                if (ctx.expr(a.with(fa.args[0])) != .local_ref) return false;
                const ra = ctx.expr(a.with(fa.args[0])).local_ref;
                const rb_n = ctx.expr(b.with(nb.fcn_apply.args[0]));
                if (rb_n != .local_ref or ra != rb_n.local_ref) return false;
                a = a.with(fa.fcn);
                b = b.with(nb.fcn_apply.fcn);
            },
            else => return false,
        }
    }
    return false;
}

const SplicePair = struct { a: Term, b: Term };

fn match_prefix_splice(ctx: ExtCtx, left0: Term, right0: Term) Err!?SplicePair {
    assert(left0.node < ctx.node_count());
    assert(right0.node < ctx.node_count());
    const left = ctx.expand(left0) catch |e| {
        try oom_only(e);
        return null;
    };
    const right = ctx.expand(right0) catch |e| {
        try oom_only(e);
        return null;
    };
    const ln = ctx.expr(left);
    const rn = ctx.expr(right);
    if (ln != .builtin_call or !ctx.is_builtin_named(ln.builtin_call.bi, "SubSeq")) return null;
    if (rn != .builtin_call or !ctx.is_builtin_named(rn.builtin_call.bi, "SubSeq")) return null;
    if (ln.builtin_call.args.len != 3 or rn.builtin_call.args.len != 3) return null;
    const lo1 = (ctx.eval_const(left.with(ln.builtin_call.args[1])) catch |e| blk: {
        try oom_only(e);
        break :blk null;
    }) orelse return null;
    if (ctx.pool.tag(lo1) != .int_v or ctx.pool.int_of(lo1) != 1) return null;
    const hi1 = ctx.expand(left.with(ln.builtin_call.args[2])) catch |e| {
        try oom_only(e);
        return null;
    };
    const hi1_n = ctx.expr(hi1);
    if (hi1_n != .op or hi1_n.op.kind != .sub or hi1_n.op.args.len != 2) return null;
    const one = (ctx.eval_const(hi1.with(hi1_n.op.args[1])) catch |e| blk: {
        try oom_only(e);
        break :blk null;
    }) orelse return null;
    if (ctx.pool.tag(one) != .int_v or ctx.pool.int_of(one) != 1) return null;
    const c_term = hi1.with(hi1_n.op.args[0]);
    if (!try same_expr_path(ctx, c_term, right.with(rn.builtin_call.args[1]))) return null;
    const hi2 = ctx.expand(right.with(rn.builtin_call.args[2])) catch |e| {
        try oom_only(e);
        return null;
    };
    const hi2_n = ctx.expr(hi2);
    if (hi2_n != .builtin_call or !ctx.is_builtin_named(hi2_n.builtin_call.bi, "Len")) return null;
    if (hi2_n.builtin_call.args.len != 1) return null;
    const s2 = right.with(rn.builtin_call.args[0]);
    if (!try same_expr_path(ctx, s2, hi2.with(hi2_n.builtin_call.args[0]))) return null;
    return .{ .a = left.with(ln.builtin_call.args[0]), .b = s2 };
}

fn step_seq_bound_op(
    st: *const SeqInferState,
    cur: Term,
    kind: core_ir.CoreOp,
    args: []const core_ir.ExprId,
    work: *std.ArrayList(Term),
    max_b: *u16,
) Err!bool {
    assert(cur.node < st.ctx.node_count());
    assert(max_b.* <= 64);
    if (kind == .tuple) {
        if (args.len > 64) return false;
        max_b.* = @max(max_b.*, @as(u16, @intCast(args.len)));
        return true;
    }
    if (kind == .seq_cat and args.len == 2) {
        const sp = (try match_prefix_splice(
            st.ctx,
            cur.with(args[0]),
            cur.with(args[1]),
        )) orelse return false;
        try work.append(st.ctx.gpa, sp.a);
        try work.append(st.ctx.gpa, sp.b);
        return true;
    }
    return false;
}

fn step_seq_bound_builtin(
    ctx: ExtCtx,
    cur: Term,
    bi: u32,
    args: []const core_ir.ExprId,
    work: *std.ArrayList(Term),
) Err!bool {
    assert(cur.node < ctx.node_count());
    assert(args.len <= lower.max_items);
    if ((ctx.is_builtin_named(bi, "SubSeq") and args.len == 3) or
        (ctx.is_builtin_named(bi, "Tail") and args.len == 1) or
        (ctx.is_builtin_named(bi, "SelectSeq") and args.len == 2))
    {
        try work.append(ctx.gpa, cur.with(args[0]));
        return true;
    }
    return false;
}

fn step_seq_bound_term(
    st: *const SeqInferState,
    self_vi: u32,
    cur: Term,
    work: *std.ArrayList(Term),
    max_b: *u16,
) Err!bool {
    assert(self_vi < st.vars.len);
    assert(cur.node < st.ctx.node_count());
    if (st.ctx.eval_const(cur) catch |e| blk: {
        try oom_only(e);
        break :blk null;
    }) |cv| {
        if (st.ctx.pool.tag(cv) != .tuple) return false;
        const n = st.ctx.pool.get(cv).n;
        if (n > 64) return false;
        max_b.* = @max(max_b.*, @as(u16, @intCast(n)));
        return true;
    }
    const n = st.ctx.expr(cur);
    switch (n) {
        .if_expr => |ie| {
            try work.append(st.ctx.gpa, cur.with(ie.then_br));
            try work.append(st.ctx.gpa, cur.with(ie.else_br));
            return true;
        },
        .let_bind => |lb| {
            const le = st.ctx.emit_cell(cur.env, lb.sym, .thunk, lb.val, cur.env) catch |e| {
                try oom_only(e);
                return false;
            };
            try work.append(st.ctx.gpa, .{ .node = lb.body, .env = le });
            return true;
        },
        .except_one => |es| {
            try work.append(st.ctx.gpa, cur.with(es.base));
            return true;
        },
        .fcn_def => |fd| {
            if (fd.rec_sym != none or fd.set_expr == none) return false;
            const dv = (st.ctx.eval_const(cur.with(fd.set_expr)) catch |e| blk: {
                try oom_only(e);
                break :blk null;
            }) orelse return false;
            const len = (try DomPool.fcn_set_seq_len(st.ctx, dv)) orelse return false;
            max_b.* = @max(max_b.*, len);
            return true;
        },
        .local_ref => |sym| {
            if (st.ctx.sym_info(sym).kind != .at_val) return false;
            max_b.* = @max(max_b.*, st.bound[self_vi]);
            return true;
        },
        .op => |o| return step_seq_bound_op(st, cur, o.kind, o.args, work, max_b),
        .builtin_call => |bc| return step_seq_bound_builtin(st.ctx, cur, bc.bi, bc.args, work),
        .state_var, .fcn_apply, .field_get => {
            const src_vi = (try root_var_of_term(st.ctx, cur)) orelse return false;
            if (!st.has_bound[src_vi] or st.opaque_var[src_vi]) return false;
            max_b.* = @max(max_b.*, st.bound[src_vi]);
            return true;
        },
        else => return false,
    }
}

fn expr_seq_len_bound(st: *const SeqInferState, self_vi: u32, root: Term) Err!?u16 {
    assert(self_vi < st.vars.len);
    assert(root.node < st.ctx.node_count());
    var work: std.ArrayList(Term) = .empty;
    defer work.deinit(st.ctx.gpa);
    try work.append(st.ctx.gpa, root);
    var max_b: u16 = 0;
    var steps: u32 = 0;
    while (work.pop()) |raw| {
        steps += 1;
        if (steps > 128) return null;
        const cur = st.ctx.expand(raw) catch |e| {
            try oom_only(e);
            return null;
        };
        if (!try step_seq_bound_term(st, self_vi, cur, &work, &max_b)) return null;
    }
    return max_b;
}

/// Returns the maximum observed sequence length within `root`, or `null` if it contains none.
pub fn obs_max_seq_len(root: *const obs_mod.ObsShape) ?u16 {
    var stack: [64]*const obs_mod.ObsShape = undefined;
    stack[0] = root;
    var sp: usize = 1;
    var found = false;
    var max_len: u16 = 0;
    while (sp > 0) {
        sp -= 1;
        switch (stack[sp].*) {
            .sequence => |s| {
                found = true;
                max_len = @max(max_len, s.max_len);
                if (sp < stack.len) {
                    stack[sp] = s.elem;
                    sp += 1;
                }
            },
            .function => |f| if (sp < stack.len) {
                stack[sp] = f.elem;
                sp += 1;
            },
            .record => |fs| for (fs) |rf| if (sp < stack.len) {
                stack[sp] = rf.shape;
                sp += 1;
            },
            else => {},
        }
    }
    assert(max_len <= 64);
    assert(sp == 0);
    return if (found) max_len else null;
}

fn lane_ceil(bits: u32) u32 {
    assert(bits < 65536);
    const c: u32 = if (bits <= 63)
        63
    else if (bits <= 127)
        127
    else if (bits <= 255)
        255
    else if (bits <= 511)
        511
    else
        std.math.maxInt(u32);
    assert(c >= 63);
    return c;
}

/// When default observed `seq_headroom` crosses a packed-word lane boundary (`63/127/255/511`),
/// selects the largest headroom in `{4, 3, 2, 1}` that fits a strictly narrower lane.
pub fn tighten_obs_seq_headroom(
    pool: *DomPool,
    vars: []VarLayoutInfo,
    obs_seq_flag: *const [64]bool,
    obs_seq_len: *const [64]u16,
) Err!void {
    assert(vars.len > 0);
    assert(vars.len <= 64);
    var any = false;
    for (0..vars.len) |vi| if (obs_seq_flag[vi]) {
        any = true;
    };
    if (!any) return;
    const default_bits = scan.known_static_bits(pool, vars);
    if (default_bits <= 63) return;
    const cur_ceil = lane_ceil(default_bits);
    const ceilings = [4]u32{ 63, 127, 255, 511 };
    const headrooms = [4]u16{ 4, 3, 2, 1 };
    for (ceilings) |ceil| {
        if (ceil >= cur_ceil) break;
        for (headrooms) |h| {
            var cand_bits: u32 = 0;
            for (vars, 0..) |v, vi| {
                if (obs_seq_flag[vi]) {
                    const cap: u16 = @min(@as(u16, 64), @max(obs_seq_len[vi] + h, 2));
                    cand_bits +|= pool.min_dom_bits_with_cap(v.dom, cap, true);
                } else {
                    cand_bits +|= pool.min_dom_bits(v.dom, v.seq_cap);
                }
            }
            if (cand_bits <= ceil) {
                for (vars, 0..) |*v, vi| {
                    if (!obs_seq_flag[vi]) continue;
                    const cap: u16 = @min(@as(u16, 64), @max(obs_seq_len[vi] + h, 2));
                    v.seq_cap = cap;
                    try pool.apply_seq_cap(v.dom, cap);
                }
                return;
            }
        }
    }
}
