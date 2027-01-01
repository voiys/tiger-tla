//! Per-action value-disjoint invisibility certification over CoreIR for POR.
//!
//! For each non-inductive invariant conjunct, collects the finite set of constant values
//! `Watch[v]` that each state variable `v` (or `v[k]`) is tested against via `=`, `#`, `\in`,
//! `\notin`. If `v` appears in any other context, `Watch[v].all` is set.
//! An action writing `v` is provably invisible w.r.t. `v` if on every branch either `v' = v`
//! or `v` transitions from a guarded constant `c_old \notin Watch[v]` to `c_new \notin Watch[v]`
//! (on the same key `k` for `EXCEPT`). Zero recursion.

const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const por_domains = @import("por_domains.zig");
const por_types = @import("por_types.zig");
const value = @import("value.zig");

const CoreIr = core_ir.CoreIr;
const CoreOp = core_ir.CoreOp;
const EvalCtx = por_domains.EvalCtx;
const ExprId = core_ir.ExprId;
const PinsGroup = core_ir.PinsGroup;
const SlotTable = por_types.SlotTable;
const SymId = core_ir.SymId;
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const eval_const_pure = por_domains.eval_const_pure;
const eval_const_set = por_domains.eval_const_set;
const invalid = core_ir.invalid_id;
const max_inline_depth = por_types.max_inline_depth;
const max_por_vars = por_types.max_por_vars;
const none = value.none;
const state_var_with_phase = por_domains.state_var_with_phase;

const Oom = error{OutOfMemory};
pub const max_watch_vals: usize = 16;

pub const VarWatch = struct {
    all: bool = false,
    count: u8 = 0,
    vals: [max_watch_vals]ValueId = undefined,

    pub fn add_val(self: *VarWatch, pool: *ValuePool, v: ValueId) Oom!void {
        assert(v != none);
        assert(pool.consistent());
        if (self.all) return;
        const err_len = pool.err_msg.items.len;
        defer pool.restore_err_len(err_len);
        for (0..self.count) |i| {
            const eq = pool.value_eq(self.vals[i], v) catch |err|
                return if (err == error.OutOfMemory) error.OutOfMemory else {
                    self.all = true;
                };
            if (eq) return;
        }
        if (self.count >= max_watch_vals) {
            self.all = true;
            return;
        }
        self.vals[self.count] = v;
        self.count += 1;
    }

    pub fn add_set_vals(self: *VarWatch, pool: *ValuePool, sv: ValueId) Oom!void {
        assert(sv != none);
        assert(pool.consistent());
        if (self.all) return;
        const st = pool.tag(sv);
        if (st == .fcn_set or st == .subset or st == .rec_set or st == .cross) {
            self.all = true;
            return;
        }
        const err_len = pool.err_msg.items.len;
        defer pool.restore_err_len(err_len);
        const es = pool.elems(sv) catch |err|
            return if (err == error.OutOfMemory) error.OutOfMemory else {
                self.all = true;
            };
        const cnt = pool.elem_count(es);
        if (cnt > max_watch_vals) {
            self.all = true;
            return;
        }
        for (0..cnt) |i| {
            try self.add_val(pool, pool.elem_at(es, @intCast(i)));
            if (self.all) return;
        }
    }

    pub fn contains(self: *const VarWatch, pool: *ValuePool, v: ValueId) Oom!bool {
        assert(v != none);
        assert(pool.consistent());
        if (self.all) return true;
        const err_len = pool.err_msg.items.len;
        defer pool.restore_err_len(err_len);
        for (0..self.count) |i| {
            const eq = pool.value_eq(self.vals[i], v) catch |err|
                return if (err == error.OutOfMemory) error.OutOfMemory else true;
            if (eq) return true;
        }
        return false;
    }
};

fn mark_all_vars_in_expr(
    model: *const core_ir.CoreModel,
    root: ExprId,
    watch: *[max_por_vars]VarWatch,
) void {
    const ir = &model.ir;
    assert(root < ir.tags.len);
    assert(watch.len == max_por_vars);
    var stack: [64]ExprId = undefined;
    var sp: usize = 1;
    stack[0] = root;
    var steps: u32 = 0;
    while (sp > 0 and steps < 256) : (steps += 1) {
        sp -= 1;
        const id = stack[sp];
        switch (ir.tags[id]) {
            .bool_lit, .int_lit, .str_lit, .const_val, .local_ref => {},
            .state_var => if (ir.a[id] < max_por_vars) {
                watch[ir.a[id]].all = true;
            },
            .op => push_slice_watch(&stack, &sp, ir.ids_slice(ir.b[id], ir.c[id]), watch),
            .op_call => {
                const sinfo = ir.syms[ir.a[id]];
                if (sinfo.def_idx == invalid or sinfo.def_idx >= model.defs.len) {
                    for (watch) |*w| w.all = true;
                    return;
                }
                const def = model.defs[sinfo.def_idx];
                if (def.is_recursive or def.impure) {
                    for (watch) |*w| w.all = true;
                    return;
                }
                push_one_watch(&stack, &sp, def.body, watch);
                push_slice_watch(&stack, &sp, ir.ids_slice(ir.b[id], ir.c[id]), watch);
            },
            .fcn_apply => {
                push_one_watch(&stack, &sp, ir.a[id], watch);
                push_slice_watch(&stack, &sp, ir.ids_slice(ir.b[id], ir.c[id]), watch);
            },
            .if_expr => {
                push_one_watch(&stack, &sp, ir.a[id], watch);
                push_one_watch(&stack, &sp, ir.b[id], watch);
                push_one_watch(&stack, &sp, ir.c[id], watch);
            },
            .quant_all, .quant_ex, .set_filter, .set_map, .choose, .let_bind => {
                push_one_watch(&stack, &sp, ir.b[id], watch);
                push_one_watch(&stack, &sp, ir.c[id], watch);
            },
            .field_get, .tuple_proj => push_one_watch(&stack, &sp, ir.a[id], watch),
            else => {
                for (watch) |*w| w.all = true;
                return;
            },
        }
    }
    if (sp > 0) for (watch) |*w| {
        w.all = true;
    };
}

fn push_one_watch(
    stack: *[64]ExprId,
    sp: *usize,
    id: ExprId,
    watch: *[max_por_vars]VarWatch,
) void {
    assert(sp.* <= stack.len);
    assert(watch.len == max_por_vars);
    if (sp.* >= stack.len) {
        for (watch) |*w| w.all = true;
        return;
    }
    stack[sp.*] = id;
    sp.* += 1;
}

fn push_slice_watch(
    stack: *[64]ExprId,
    sp: *usize,
    ids: []const ExprId,
    watch: *[max_por_vars]VarWatch,
) void {
    assert(sp.* <= stack.len);
    assert(watch.len == max_por_vars);
    for (ids) |id| push_one_watch(stack, sp, id, watch);
}

fn var_or_fcn_app_var(ir: *const CoreIr, id: ExprId) ?struct { vi: u32, idx_expr: ?ExprId } {
    assert(id < ir.tags.len);
    assert(ir.tags.len == ir.meta.len);
    if (state_var_with_phase(ir, id, .cur)) |vi| return .{ .vi = vi, .idx_expr = null };
    if (ir.tags[id] == .fcn_apply and ir.c[id] == 1) {
        if (state_var_with_phase(ir, ir.a[id], .cur)) |vi| {
            const args = ir.ids_slice(ir.b[id], ir.c[id]);
            return .{ .vi = vi, .idx_expr = args[0] };
        }
    }
    return null;
}

const WatchItem = struct { expr: ExprId, depth: u8 };

/// Walks a non-inductive invariant conjunct and records watched constant values per variable.
/// Any variable used in a non-constant comparison or complex construct is marked `all = true`.
pub fn collect_invariant_watches(
    ec: EvalCtx,
    root: ExprId,
    watch: *[max_por_vars]VarWatch,
) Oom!void {
    const ir = &ec.model.ir;
    assert(root < ir.tags.len);
    assert(watch.len == max_por_vars);
    var work: [128]WatchItem = undefined;
    var wsp: usize = 1;
    work[0] = .{ .expr = root, .depth = 0 };
    var steps: u32 = 0;
    while (wsp > 0 and steps < 512) : (steps += 1) {
        wsp -= 1;
        const it = work[wsp];
        if (!try step_watch_expr(ec, it.expr, it.depth, &work, &wsp, watch)) {
            for (watch) |*w| w.all = true;
            return;
        }
    }
    if (wsp > 0) for (watch) |*w| {
        w.all = true;
    };
}

fn step_watch_expr(
    ec: EvalCtx,
    id: ExprId,
    depth: u8,
    work: *[128]WatchItem,
    wsp: *usize,
    watch: *[max_por_vars]VarWatch,
) Oom!bool {
    const ir = &ec.model.ir;
    assert(id < ir.tags.len);
    assert(wsp.* <= work.len);
    switch (ir.tags[id]) {
        .bool_lit, .int_lit, .str_lit, .const_val, .local_ref => return true,
        .state_var => {
            if (ir.a[id] < max_por_vars) watch[ir.a[id]].all = true;
            return true;
        },
        .op_call => {
            if (depth >= max_inline_depth) return false;
            const sinfo = ir.syms[ir.a[id]];
            if (sinfo.def_idx == invalid or sinfo.def_idx >= ec.model.defs.len) return false;
            const def = ec.model.defs[sinfo.def_idx];
            if (def.is_recursive or def.impure) return false;
            const args = ir.ids_slice(ir.b[id], ir.c[id]);
            if (wsp.* + 1 + args.len > work.len) return false;
            work[wsp.*] = .{ .expr = def.body, .depth = depth + 1 };
            wsp.* += 1;
            for (args) |arg| {
                work[wsp.*] = .{ .expr = arg, .depth = depth };
                wsp.* += 1;
            }
            return true;
        },
        .quant_all, .quant_ex => {
            if (wsp.* + 2 > work.len) return false;
            work[wsp.*] = .{ .expr = ir.b[id], .depth = depth };
            work[wsp.* + 1] = .{ .expr = ir.c[id], .depth = depth };
            wsp.* += 2;
            return true;
        },
        .if_expr => {
            if (wsp.* + 3 > work.len) return false;
            work[wsp.*] = .{ .expr = ir.a[id], .depth = depth };
            work[wsp.* + 1] = .{ .expr = ir.b[id], .depth = depth };
            work[wsp.* + 2] = .{ .expr = ir.c[id], .depth = depth };
            wsp.* += 3;
            return true;
        },
        .op => return try step_watch_op(ec, id, depth, work, wsp, watch),
        else => {
            mark_all_vars_in_expr(ec.model, id, watch);
            return true;
        },
    }
}

fn step_watch_op(
    ec: EvalCtx,
    id: ExprId,
    depth: u8,
    work: *[128]WatchItem,
    wsp: *usize,
    watch: *[max_por_vars]VarWatch,
) Oom!bool {
    const ir = &ec.model.ir;
    assert(ir.tags[id] == .op);
    assert(wsp.* <= work.len);
    const op = ir.op_of(id);
    const args = ir.ids_slice(ir.b[id], ir.c[id]);
    switch (op) {
        .and_, .or_, .not_op, .imp, .eqv => {
            if (wsp.* + args.len > work.len) return false;
            for (args) |a| {
                work[wsp.*] = .{ .expr = a, .depth = depth };
                wsp.* += 1;
            }
            return true;
        },
        .eq, .ne => if (args.len == 2) {
            if (try match_watch_eq(ec, args[0], args[1], depth, work, wsp, watch)) return true;
            if (try match_watch_eq(ec, args[1], args[0], depth, work, wsp, watch)) return true;
        },
        .in_set, .not_in_set => if (args.len == 2) {
            if (try match_watch_in(ec, args[0], args[1], depth, work, wsp, watch)) return true;
        },
        else => {},
    }
    mark_all_vars_in_expr(ec.model, id, watch);
    return true;
}

fn match_watch_in(
    ec: EvalCtx,
    lhs: ExprId,
    rhs: ExprId,
    depth: u8,
    work: *[128]WatchItem,
    wsp: *usize,
    watch: *[max_por_vars]VarWatch,
) Oom!bool {
    const ir = &ec.model.ir;
    assert(lhs < ir.tags.len);
    assert(rhs < ir.tags.len);
    const vf = var_or_fcn_app_var(ir, lhs) orelse return false;
    const sv = (try eval_const_set(ec, rhs)) orelse return false;
    try watch[vf.vi].add_set_vals(ec.pool, sv);
    if (vf.idx_expr) |ie| {
        if (wsp.* >= work.len) {
            watch[vf.vi].all = true;
            return true;
        }
        work[wsp.*] = .{ .expr = ie, .depth = depth };
        wsp.* += 1;
    }
    return true;
}

fn match_watch_eq(
    ec: EvalCtx,
    lhs: ExprId,
    rhs: ExprId,
    depth: u8,
    work: *[128]WatchItem,
    wsp: *usize,
    watch: *[max_por_vars]VarWatch,
) Oom!bool {
    const ir = &ec.model.ir;
    assert(lhs < ir.tags.len);
    assert(rhs < ir.tags.len);
    const vf = var_or_fcn_app_var(ir, lhs) orelse return false;
    const cv = (try eval_const_pure(ec, rhs)) orelse return false;
    try watch[vf.vi].add_val(ec.pool, cv);
    if (vf.idx_expr) |ie| {
        if (wsp.* >= work.len) {
            watch[vf.vi].all = true;
            return true;
        }
        work[wsp.*] = .{ .expr = ie, .depth = depth };
        wsp.* += 1;
    }
    return true;
}

// =========================================================== action value-disjointness check

pub const ConstBind = struct { sym: SymId, val: ValueId };

const GuardEqFact = struct {
    has_key: bool,
    key_val: ValueId = none,
    old_val: ValueId,
};

pub fn eval_with_binds(ec: EvalCtx, id: ExprId, binds: []const ConstBind) Oom!?ValueId {
    const ir = &ec.model.ir;
    assert(id < ir.tags.len);
    assert(binds.len <= 16);
    if (ir.tags[id] == .local_ref) {
        const s = ir.a[id];
        var k = binds.len;
        while (k > 0) {
            k -= 1;
            if (binds[k].sym == s) return binds[k].val;
        }
        return null;
    }
    return try eval_const_pure(ec, id);
}

fn collect_var_eq_facts(
    ec: EvalCtx,
    vi: u32,
    args: []const ExprId,
    binds: []const ConstBind,
    out: *[8]GuardEqFact,
    n_out: *usize,
) Oom!void {
    const ir = &ec.model.ir;
    assert(vi < ec.model.var_count);
    assert(n_out.* <= out.len);
    for (args) |c| {
        if (n_out.* >= out.len or ir.tags[c] != .op or ir.op_of(c) != .eq) continue;
        const ea = ir.ids_slice(ir.b[c], ir.c[c]);
        if (ea.len != 2) continue;
        try record_one_eq_fact(ec, vi, ea[0], ea[1], binds, out, n_out);
        if (n_out.* < out.len) try record_one_eq_fact(ec, vi, ea[1], ea[0], binds, out, n_out);
    }
}

fn record_one_eq_fact(
    ec: EvalCtx,
    vi: u32,
    lhs: ExprId,
    rhs: ExprId,
    binds: []const ConstBind,
    out: *[8]GuardEqFact,
    n_out: *usize,
) Oom!void {
    const ir = &ec.model.ir;
    assert(vi < ec.model.var_count);
    assert(n_out.* < out.len);
    const vf = var_or_fcn_app_var(ir, lhs) orelse return;
    if (vf.vi != vi) return;
    const old_v = (try eval_with_binds(ec, rhs, binds)) orelse return;
    if (vf.idx_expr) |ie| {
        const kv = (try eval_with_binds(ec, ie, binds)) orelse return;
        out[n_out.*] = .{ .has_key = true, .key_val = kv, .old_val = old_v };
        n_out.* += 1;
    } else {
        out[n_out.*] = .{ .has_key = false, .old_val = old_v };
        n_out.* += 1;
    }
}

fn has_guarded_disjoint_old(
    pool: *ValuePool,
    facts: []const GuardEqFact,
    has_key: bool,
    key_val: ValueId,
    w: *const VarWatch,
) Oom!bool {
    assert(pool.consistent());
    assert(!w.all);
    const err_len = pool.err_msg.items.len;
    defer pool.restore_err_len(err_len);
    for (facts) |f| {
        if (f.has_key != has_key) continue;
        if (has_key) {
            const keq = pool.value_eq(f.key_val, key_val) catch |err|
                return if (err == error.OutOfMemory) error.OutOfMemory else false;
            if (!keq) continue;
        }
        if (!try w.contains(pool, f.old_val)) return true;
    }
    return false;
}

fn write_leaf_disjoint(
    ec: EvalCtx,
    vi: u32,
    op: CoreOp,
    args: []const ExprId,
    binds: []const ConstBind,
    facts: []const GuardEqFact,
    w: *const VarWatch,
) Oom!bool {
    const ir = &ec.model.ir;
    assert(vi < ec.model.var_count);
    assert(!w.all);
    if (op != .eq or args.len != 2) return false;
    const rhs: ExprId = if (state_var_with_phase(ir, args[0], .nxt) == vi)
        args[1]
    else if (state_var_with_phase(ir, args[1], .nxt) == vi)
        args[0]
    else
        return false;
    if (state_var_with_phase(ir, rhs, .cur) == vi) return true;
    if (try eval_with_binds(ec, rhs, binds)) |new_v| {
        if (try w.contains(ec.pool, new_v)) return false;
        return try has_guarded_disjoint_old(ec.pool, facts, false, none, w);
    }
    if (ir.tags[rhs] == .except_one) {
        const es = ir.except_steps[ir.a[rhs]];
        if (es.is_field or state_var_with_phase(ir, es.base, .cur) != vi) return false;
        const kv = (try eval_with_binds(ec, es.key_or_field, binds)) orelse return false;
        const new_v = (try eval_with_binds(ec, es.val_expr, binds)) orelse return false;
        if (try w.contains(ec.pool, new_v)) return false;
        return try has_guarded_disjoint_old(ec.pool, facts, true, kv, w);
    }
    return false;
}

const DisjFrame = struct {
    expr: ExprId,
    depth: u8,
    step: u8 = 0,
    is_and: bool = false,
    n_kids: u8 = 0,
    saved_nf: usize = 0,
    saved_nb: usize = 0,
};

fn step_disj_op_call(
    ec: EvalCtx,
    f: *DisjFrame,
    work: *[64]DisjFrame,
    wsp: *usize,
    binds: *[16]ConstBind,
    nb: *usize,
    nf: usize,
) Oom!bool {
    const ir = &ec.model.ir;
    assert(ir.tags[f.expr] == .op_call);
    assert(wsp.* > 0);
    if (f.depth >= max_inline_depth or wsp.* >= work.len) return false;
    const sinfo = ir.syms[ir.a[f.expr]];
    if (sinfo.def_idx == invalid or sinfo.def_idx >= ec.model.defs.len) return false;
    const def = ec.model.defs[sinfo.def_idx];
    const prms = ir.syms_slice(def.params.start, def.params.len);
    const args = ir.ids_slice(ir.b[f.expr], ir.c[f.expr]);
    if (def.is_recursive or def.impure or prms.len != args.len or nb.* + prms.len > binds.len) {
        return false;
    }
    const saved_nb = nb.*;
    for (prms, args) |prm, arg| {
        const cv = (try eval_with_binds(ec, arg, binds[0..saved_nb])) orelse {
            nb.* = saved_nb;
            return false;
        };
        binds[nb.*] = .{ .sym = prm, .val = cv };
        nb.* += 1;
    }
    f.step = 1;
    f.is_and = true;
    f.n_kids = 1;
    f.saved_nf = nf;
    f.saved_nb = saved_nb;
    work[wsp.*] = .{ .expr = def.body, .depth = f.depth + 1 };
    wsp.* += 1;
    return true;
}

fn step_disj_op(
    ec: EvalCtx,
    vi: u32,
    w: *const VarWatch,
    f: *DisjFrame,
    work: *[64]DisjFrame,
    wsp: *usize,
    res: *[64]bool,
    rsp: *usize,
    binds: []const ConstBind,
    facts: *[8]GuardEqFact,
    nf: *usize,
) Oom!void {
    const ir = &ec.model.ir;
    assert(ir.tags[f.expr] == .op);
    assert(wsp.* > 0);
    const op = ir.op_of(f.expr);
    const args = ir.ids_slice(ir.b[f.expr], ir.c[f.expr]);
    if ((op == .and_ or op == .or_) and args.len > 0 and wsp.* + args.len <= work.len) {
        const saved_nf = nf.*;
        if (op == .and_) try collect_var_eq_facts(ec, vi, args, binds, facts, nf);
        f.* = .{
            .expr = f.expr,
            .depth = f.depth,
            .step = 1,
            .is_and = op == .and_,
            .n_kids = @intCast(args.len),
            .saved_nf = saved_nf,
            .saved_nb = binds.len,
        };
        var k = args.len;
        while (k > 0) {
            k -= 1;
            work[wsp.*] = .{ .expr = args[k], .depth = f.depth };
            wsp.* += 1;
        }
        return;
    }
    wsp.* -= 1;
    res[rsp.*] = try write_leaf_disjoint(ec, vi, op, args, binds, facts[0..nf.*], w);
    rsp.* += 1;
}

fn action_var_value_disjoint(
    ec: EvalCtx,
    act_root: ExprId,
    vi: u32,
    w: *const VarWatch,
) Oom!bool {
    const ir = &ec.model.ir;
    assert(act_root < ir.tags.len);
    assert(!w.all);
    var work: [64]DisjFrame = undefined;
    var res: [64]bool = undefined;
    var facts: [8]GuardEqFact = undefined;
    var binds: [16]ConstBind = undefined;
    var nf: usize = 0;
    var nb: usize = 0;
    var wsp: usize = 1;
    var rsp: usize = 0;
    work[0] = .{ .expr = act_root, .depth = 0 };
    var steps: u32 = 0;
    while (wsp > 0 and steps < 256) : (steps += 1) {
        const f = &work[wsp - 1];
        if (f.step == 1) {
            wsp -= 1;
            nf = f.saved_nf;
            nb = f.saved_nb;
            var acc = !f.is_and;
            var i: u8 = 0;
            while (i < f.n_kids) : (i += 1) {
                rsp -= 1;
                acc = if (f.is_and) (acc or res[rsp]) else (acc and res[rsp]);
            }
            res[rsp] = acc;
            rsp += 1;
            continue;
        }
        if (rsp >= res.len) return false;
        if (ir.tags[f.expr] == .op_call) {
            if (!try step_disj_op_call(ec, f, &work, &wsp, &binds, &nb, nf)) return false;
        } else if (ir.tags[f.expr] == .op) {
            try step_disj_op(ec, vi, w, f, &work, &wsp, &res, &rsp, binds[0..nb], &facts, &nf);
        } else {
            wsp -= 1;
            res[rsp] = false;
            rsp += 1;
        }
    }
    return wsp == 0 and rsp == 1 and res[0];
}

/// Computes `out[a] = true` iff closed non-stutter action `a` is provably invisible to every
/// non-inductive invariant conjunct (either slot-disjoint or value-disjoint on watched vars).
pub fn compute_action_invisibility(
    ec: EvalCtx,
    slots: *const SlotTable,
    act_groups: []const PinsGroup,
    masks: []const por_types.ActionMask,
    non_ind_inv_read: u128,
    watch: *const [max_por_vars]VarWatch,
    out: []bool,
) Oom!void {
    assert(act_groups.len == masks.len);
    assert(out.len == masks.len);
    for (act_groups, masks, 0..) |ag, m, i| {
        if (!m.closed or m.pure_stutter or m.write == 0) {
            out[i] = false;
            continue;
        }
        const overlap = m.write & non_ind_inv_read;
        if (overlap == 0) {
            out[i] = true;
            continue;
        }
        var ok = true;
        var vi: u32 = 0;
        while (vi < slots.n_vars) : (vi += 1) {
            if ((overlap & slots.var_all_mask[vi]) == 0) continue;
            if (watch[vi].all) {
                ok = false;
                break;
            }
            if (!try action_var_value_disjoint(ec, ag.root, vi, &watch[vi])) {
                ok = false;
                break;
            }
        }
        out[i] = ok;
    }
}
