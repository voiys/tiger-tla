//! AST node dispatch and operator lowering for `ExtCompiler`.

const std = @import("std");
const assert = std.debug.assert;
const bitset_mod = @import("gpu_lower_bitset.zig");
const core_ir = @import("core_ir.zig");
const ctx_mod = @import("gpu_lower_ctx.zig");
const dompool_mod = @import("gpu_lower_dompool.zig");
const gpu_ir = @import("gpu_ir.zig");
const intern = @import("intern.zig");
const ir = @import("bitpack_ir.zig");
const layout_mod = @import("gpu_lower_layout.zig");
const lower = @import("gpu_lower.zig");
const lower_types = @import("gpu_lower_types.zig");
const opt_expr_mod = @import("gpu_lower_opt_expr.zig");
const setmap_mod = @import("gpu_lower_setmap.zig");
const tailrec_mod = @import("gpu_lower_tailrec.zig");

const ExprWork = std.ArrayList(ExprTask);
const none = intern.invalid_id;
const UnwrappedTerm = ctx_mod.UnwrappedTerm;
const map_eval_err = dompool_mod.map_eval_err;
const GpuOp = gpu_ir.GpuOp;
const choose_branch_hint = layout_mod.choose_branch_hint;
const ExtCompiler = lower.ExtCompiler;
const max_items = lower.max_items;
const CoreExpr = lower_types.CoreExpr;
const DynRecState = lower_types.DynRecState;
const Err = lower_types.Err;
const ExprTask = lower_types.ExprTask;
const JuncState = lower_types.JuncState;
const Place = lower_types.Place;
const Term = lower_types.Term;
const ValKind = lower_types.ValKind;
const value = @import("value.zig");
const ExprId = core_ir.ExprId;
const Id = value.ValueId;

pub fn compile_node(
    self: *ExtCompiler,
    work: *ExprWork,
    root: Term,
    hint: ?ValKind,
    last_kind: *ValKind,
) Err!void {
    assert(root.node < self.ctx.node_count());
    assert(root.env < self.ctx.cell_count());
    if (try self.try_emit_bound_sym(work, self.ctx.expr(root), hint, last_kind)) return;
    if (try opt_expr_mod.try_compile_narrow_op_lut_root(self, work, root, last_kind)) return;
    const t = try self.ctx.expand(root);
    const n = self.ctx.expr(t);
    if (n == .local_ref and self.ctx.sym_info(n.local_ref).kind == .at_val and
        self.at_val_kind != null)
    {
        try self.emit(.at);
        last_kind.* = self.at_val_kind.?;
        return;
    }
    if (try self.try_emit_bound_sym(work, n, hint, last_kind)) return;
    if (n != .quant) {
        if (try self.ctx.eval_const(t)) |cv| {
            const vk = hint orelse try self.infer_const_val_kind(cv);
            try self.emit(.{ .push = try self.encode_const_for_kind(cv, vk) });
            last_kind.* = if (vk == .int and self.ctx.pool.tag(cv) == .int_v) blk: {
                const iv: i32 = @intCast(self.ctx.pool.int_of(cv));
                break :blk .{ .int = .{ .lo = iv, .hi = iv } };
            } else vk;
            return;
        }
    }
    if (try self.resolve_place(t)) |pl| {
        const field = self.pool.scalar_field(pl.dom, pl.off, null) orelse return error.Bail;
        if (field.width == 0 and pl.source != .current) return error.Bail;
        try self.emit(.{ .read_field = .{ .field = field, .source = pl.source } });
        last_kind.* = try self.val_kind_of_dom(pl.dom);
        return;
    }
    try self.compile_compound_node(work, t, n, hint, last_kind);
}

pub fn compile_compound_node(
    self: *ExtCompiler,
    work: *ExprWork,
    t: Term,
    n: CoreExpr,
    hint: ?ValKind,
    last_kind: *ValKind,
) Err!void {
    assert(t.node < self.ctx.node_count());
    assert(t.env < self.ctx.cell_count());
    switch (n) {
        .op => |op| try self.compile_op_node(work, t, op.kind, op.args, hint, last_kind),
        .if_expr => |ie| try compile_if_expr_node(
            self,
            work,
            t,
            ie.cond,
            ie.then_br,
            ie.else_br,
            hint,
        ),
        .builtin_call, .op_call => try self.compile_apply_node(work, t, n, hint, last_kind),
        .field_get => |fg| try self.compile_field_access(
            work,
            t,
            fg.rec,
            fg.field,
            hint,
            last_kind,
        ),
        .quant => |q| {
            if (try opt_expr_mod.try_compile_filtered_quant_layer(
                self,
                work,
                t,
                q.is_forall,
                q.bound,
                q.body,
                last_kind,
            )) return;
            try self.compile_quant_node(work, t, q.is_forall, q.bound, q.body, last_kind);
        },
        .set_filter => |sf| try compile_set_filter_dispatch(
            self,
            work,
            t,
            sf.bound,
            sf.pred,
            last_kind,
        ),
        .set_map => |sm| try self.compile_set_map_node(work, t, sm.bound, sm.elem, hint, last_kind),
        .choose => |ch| try self.compile_choose_or_minmax(
            work,
            t,
            ch.bound,
            ch.body,
            hint,
            last_kind,
        ),
        .let_bind, .record, .tuple_proj, .fcn_apply, .trap => try compile_compound_node_ext(
            self,
            work,
            t,
            n,
            hint,
            last_kind,
        ),
        else => return error.Bail,
    }
}

fn compile_compound_node_ext(
    self: *ExtCompiler,
    work: *ExprWork,
    t: Term,
    n: CoreExpr,
    hint: ?ValKind,
    last_kind: *ValKind,
) Err!void {
    assert(t.node < self.ctx.node_count());
    assert(t.env < self.ctx.cell_count());
    switch (n) {
        .let_bind => |lb| try self.compile_let_expr(work, t, lb.sym, lb.val, lb.body, hint),
        .record => |fs| try self.compile_dyn_record(work, t, fs, hint),
        .tuple_proj => |tp| try tailrec_mod.compile_tuple_proj_node(
            self,
            work,
            t,
            tp.tuple,
            tp.idx,
            last_kind,
        ),
        .fcn_apply => |fa| try compile_fcn_apply_dispatch(
            self,
            work,
            t,
            fa.fcn,
            fa.args,
            hint,
            last_kind,
        ),
        .trap => {
            try self.emit(.bail);
            last_kind.* = hint orelse .boolean;
        },
        else => unreachable,
    }
}

fn compile_if_expr_node(
    self: *ExtCompiler,
    work: *ExprWork,
    t: Term,
    cond: ExprId,
    then_br: ExprId,
    else_br: ExprId,
    hint: ?ValKind,
) Err!void {
    assert(cond < self.ctx.node_count());
    assert(t.env < self.ctx.cell_count());
    if (try self.eval_static_filter(t.with(cond))) |cv| {
        const chosen = if (cv) then_br else else_br;
        try self.push_eval(work, t.with(chosen), hint);
        return;
    }
    const inferred = try self.infer_if_hint(t.with(then_br), t.with(else_br));
    const eff_hint = choose_branch_hint(hint, inferred);
    try work.append(self.ctx.gpa, .{ .after_if = .{
        .yes = t.with(then_br),
        .no = t.with(else_br),
        .hint = eff_hint,
    } });
    try self.push_eval(work, t.with(cond), .boolean);
}

fn compile_set_filter_dispatch(
    self: *ExtCompiler,
    work: *ExprWork,
    t: Term,
    bound: lower_types.CoreBound,
    pred: ExprId,
    last_kind: *ValKind,
) Err!void {
    assert(pred < self.ctx.node_count());
    assert(t.env < self.ctx.cell_count());
    if (bound.set_node != none and
        try self.resolve_const_set_elems(t.with(bound.set_node), 64) == null and
        try self.resolve_bit_set(t.with(bound.set_node)) == null)
    {
        if (try setmap_mod.try_compile_narrow_set_filter(
            self,
            work,
            t,
            bound,
            pred,
            last_kind,
        )) return;
    }
    try self.compile_set_filter_node(work, t, bound, pred, last_kind);
}

fn compile_fcn_apply_dispatch(
    self: *ExtCompiler,
    work: *ExprWork,
    t: Term,
    fcn: ExprId,
    fargs: []const ExprId,
    hint: ?ValKind,
    last_kind: *ValKind,
) Err!void {
    assert(fcn < self.ctx.node_count());
    assert(t.env < self.ctx.cell_count());
    if (fargs.len == 1) {
        if (try self.ctx.eval_const(t.with(fargs[0]))) |kv| {
            if (try tailrec_mod.try_compile_partial_enum_index(
                self,
                work,
                t.with(fcn),
                kv,
                last_kind,
            )) return;
        }
    } else if (fargs.len == 2) {
        if (try opt_expr_mod.try_compile_2d_fcn_index(
            self,
            work,
            t,
            fcn,
            fargs,
            last_kind,
        )) return;
    }
    try self.compile_dyn_fcn_apply(work, t, fcn, fargs, hint);
}

pub fn compile_imp_op(
    self: *ExtCompiler,
    work: *ExprWork,
    t: Term,
    xs: []const ExprId,
    last_kind: *ValKind,
) Err!void {
    assert(xs.len == 2);
    last_kind.* = .boolean;
    if (try self.eval_static_filter(t.with(xs[0]))) |av| {
        if (!av) {
            try self.emit(.{ .push = 1 });
            return;
        }
        try work.append(self.ctx.gpa, .{ .coerce = .boolean });
        try self.push_eval(work, t.with(xs[1]), .boolean);
        return;
    }
    try work.append(self.ctx.gpa, .{ .imp_after_lhs = t.with(xs[1]) });
    try self.push_eval(work, t.with(xs[0]), .boolean);
}

pub fn compile_op_node(
    self: *ExtCompiler,
    work: *ExprWork,
    t: Term,
    kind: core_ir.CoreOp,
    xs: []const ExprId,
    hint: ?ValKind,
    last_kind: *ValKind,
) Err!void {
    assert(xs.len > 0);
    assert(t.env < self.ctx.cell_count());
    switch (kind) {
        .not_op => {
            try work.append(self.ctx.gpa, .{ .emit_op = .bool_not });
            try work.append(self.ctx.gpa, .{ .coerce = .boolean });
            const eval_t: ExprTask = .{ .eval = .{ .term = t.with(xs[0]), .hint = .boolean } };
            try work.append(self.ctx.gpa, eval_t);
            last_kind.* = .boolean;
        },
        .and_, .or_ => {
            const is_all = kind == .and_;
            const terms = try self.ctx.gpa.alloc(Term, xs.len);
            for (xs, terms) |x, *dst| dst.* = t.with(x);
            const js = try self.ctx.gpa.create(JuncState);
            js.* = .{ .terms = terms, .is_all = is_all };
            try work.append(self.ctx.gpa, .{ .junc = js });
        },
        .imp => try self.compile_imp_op(work, t, xs, last_kind),
        .eqv => {
            assert(xs.len == 2);
            const e1: ExprTask = .{ .eval = .{ .term = t.with(xs[1]), .hint = .boolean } };
            const e0: ExprTask = .{ .eval = .{ .term = t.with(xs[0]), .hint = .boolean } };
            try work.append(self.ctx.gpa, .{ .emit_op = .eq });
            try work.append(self.ctx.gpa, .{ .coerce = .boolean });
            try work.append(self.ctx.gpa, e1);
            try work.append(self.ctx.gpa, .{ .coerce = .boolean });
            try work.append(self.ctx.gpa, e0);
            last_kind.* = .boolean;
        },
        .eq, .ne => try self.compile_eq_node(work, t, kind == .ne, xs, last_kind),
        .lt, .le, .gt, .ge => try self.compile_int_cmp_op(work, t, kind, xs, last_kind),
        .add, .sub, .mul, .div_floor, .mod_op, .neg => {
            try self.compile_int_arith_op(work, t, kind, xs, last_kind);
        },
        else => try self.compile_op_node_ext(work, t, kind, xs, hint, last_kind),
    }
}

pub fn compile_int_cmp_op(
    self: *ExtCompiler,
    work: *ExprWork,
    t: Term,
    kind: core_ir.CoreOp,
    xs: []const ExprId,
    last_kind: *ValKind,
) Err!void {
    assert(xs.len == 2);
    assert(t.env < self.ctx.cell_count());
    const cmp: ir.IntCmp = switch (kind) {
        .lt => .lt,
        .le => .le,
        .gt => .gt,
        .ge => .ge,
        else => unreachable,
    };
    const ih: ValKind = .{ .int = .{ .lo = std.math.minInt(i32), .hi = std.math.maxInt(i32) } };
    try work.append(self.ctx.gpa, .{ .bin_int = .{
        .rhs = t.with(xs[1]),
        .op = .{ .int_cmp = cmp },
    } });
    try work.append(self.ctx.gpa, .{ .eval = .{ .term = t.with(xs[0]), .hint = ih } });
    last_kind.* = .boolean;
}

pub fn compile_int_arith_op(
    self: *ExtCompiler,
    work: *ExprWork,
    t: Term,
    kind: core_ir.CoreOp,
    xs: []const ExprId,
    last_kind: *ValKind,
) Err!void {
    assert(xs.len >= 1);
    assert(t.env < self.ctx.cell_count());
    const ih: ValKind = .{ .int = .{ .lo = std.math.minInt(i32), .hi = std.math.maxInt(i32) } };
    if (kind == .neg) {
        try work.append(self.ctx.gpa, .{ .emit_op = .int_neg });
        try work.append(self.ctx.gpa, .{ .coerce = ih });
        try work.append(self.ctx.gpa, .{ .eval = .{ .term = t.with(xs[0]), .hint = ih } });
        last_kind.* = ih;
        return;
    }
    const bop: GpuOp = switch (kind) {
        .add => .int_add,
        .sub => .int_sub,
        .mul => .int_mul,
        .div_floor => .int_div_floor,
        .mod_op => .int_mod,
        else => unreachable,
    };
    try work.append(self.ctx.gpa, .{ .bin_int = .{ .rhs = t.with(xs[1]), .op = bop } });
    try work.append(self.ctx.gpa, .{ .eval = .{ .term = t.with(xs[0]), .hint = ih } });
    last_kind.* = ih;
}

pub fn compile_op_node_ext(
    self: *ExtCompiler,
    work: *ExprWork,
    t: Term,
    kind: core_ir.CoreOp,
    xs: []const ExprId,
    hint: ?ValKind,
    last_kind: *ValKind,
) Err!void {
    assert(xs.len > 0);
    assert(t.env < self.ctx.cell_count());
    switch (kind) {
        .cup, .cap, .set_diff => {
            const sop: GpuOp = switch (kind) {
                .cup => .set_union,
                .cap => .set_inter,
                .set_diff => .set_diff,
                else => unreachable,
            };
            try work.append(self.ctx.gpa, .{ .set_bin = .{ .rhs = t.with(xs[1]), .op = sop } });
            const ev: ExprTask = .{ .eval = .{ .term = t.with(xs[0]), .hint = hint } };
            try work.append(self.ctx.gpa, ev);
        },
        .in_set, .not_in_set => {
            try self.compile_in_set(work, t, kind == .not_in_set, xs, last_kind);
        },
        .subseteq => {
            if (try self.try_compile_const_subseteq_bitset(
                t.with(xs[0]),
                t.with(xs[1]),
                last_kind,
            )) return;
            if (try bitset_mod.try_compile_bitset_subseteq(
                self,
                t.with(xs[0]),
                t.with(xs[1]),
                last_kind,
            )) return;
            try work.append(self.ctx.gpa, .{ .set_bin = .{
                .rhs = t.with(xs[1]),
                .op = .set_subseteq,
            } });
            const ev: ExprTask = .{ .eval = .{ .term = t.with(xs[0]), .hint = null } };
            try work.append(self.ctx.gpa, ev);
            last_kind.* = .boolean;
        },
        .box_act => {
            try work.append(self.ctx.gpa, .{ .box_after_a = t.with(xs[1]) });
            const eval_t: ExprTask = .{ .eval = .{ .term = t.with(xs[0]), .hint = .boolean } };
            try work.append(self.ctx.gpa, eval_t);
        },
        .set_enum => try self.compile_set_enum_node(work, t, xs, hint, last_kind),
        .big_union => try compile_big_union_node(self, work, t, xs, hint, last_kind),
        .tuple => try self.compile_dyn_tuple(work, t, xs, hint),
        else => return error.Bail,
    }
}

pub fn compile_dyn_tuple(
    self: *ExtCompiler,
    work: *ExprWork,
    t: Term,
    xs: []const ExprId,
    hint: ?ValKind,
) Err!void {
    if (hint == null or hint.? != .enum_vals or xs.len == 0) return error.Bail;
    const target = hint.?.enum_vals;
    assert(target.len > 0);
    const dr = try self.ctx.gpa.create(DynRecState);
    dr.* = .{
        .term = t,
        .tuple_nodes = xs,
        .is_tuple = true,
        .target_elems = target,
        .target_base_off = 0,
        .is_wide_bitset = false,
        .const_vals = try self.ctx.gpa.alloc(?Id, xs.len),
    };
    try work.append(self.ctx.gpa, .{ .dyn_rec_idx = dr });
    assert(work.items.len > 0);
}

fn compile_big_union_node(
    self: *ExtCompiler,
    work: *ExprWork,
    t: Term,
    xs: []const ExprId,
    hint: ?ValKind,
    last_kind: *ValKind,
) Err!void {
    assert(xs.len == 1);
    assert(t.env < self.ctx.cell_count());
    const arg = try self.ctx.expand(t.with(xs[0]));
    const an = self.ctx.expr(arg);
    if (an == .set_map and an.set_map.bound.set_node != none) {
        const sm = an.set_map;
        const elems = (try self.resolve_const_set_elems(
            arg.with(sm.bound.set_node),
            max_items,
        )) orelse return error.Bail;
        if (elems.len == 0) {
            try self.emit(.{ .push = 0 });
            last_kind.* = if (hint != null and hint.? == .narrow_set)
                hint.?
            else
                .{ .narrow_set = &.{} };
            return;
        }
        if (hint == null or hint.? != .narrow_set) return error.Bail;
        const want = hint.?;
        try self.emit(.{ .push = 0 });
        var prog = try self.new_prog();
        for (elems) |el| {
            const bt = try self.ctx.bind_bound(arg, sm.bound, el);
            try prog.sub(bt.with(sm.elem), want, want);
            try prog.op(.set_union);
        }
        try prog.add(.{ .set_kind = want });
        last_kind.* = want;
        try self.push_prog(work, &prog);
        return;
    }
    if (an == .op and an.op.kind == .set_enum) {
        if (an.op.args.len == 0) {
            try self.emit(.{ .push = 0 });
            last_kind.* = if (hint != null and hint.? == .narrow_set)
                hint.?
            else
                .{ .narrow_set = &.{} };
            return;
        }
        if (an.op.args.len > max_items or hint == null or hint.? != .narrow_set) {
            return error.Bail;
        }
        const want = hint.?;
        try self.emit(.{ .push = 0 });
        var prog = try self.new_prog();
        for (an.op.args) |el_node| {
            try prog.sub(arg.with(el_node), want, want);
            try prog.op(.set_union);
        }
        try prog.add(.{ .set_kind = want });
        last_kind.* = want;
        try self.push_prog(work, &prog);
        return;
    }
    return error.Bail;
}

pub fn compile_set_enum_node(
    self: *ExtCompiler,
    work: *ExprWork,
    t: Term,
    xs: []const ExprId,
    hint: ?ValKind,
    last_kind: *ValKind,
) Err!void {
    if (hint == null or hint.? != .narrow_set) return error.Bail;
    const univ = hint.?.narrow_set;
    assert(univ.len <= 64);
    assert(xs.len > 0);
    try self.emit(.{ .push = 0 });
    var prog = try self.new_prog();
    for (xs) |x| {
        if (try self.ctx.eval_const(t.with(x))) |xv| {
            const idx = (try self.ctx.find_val(univ, xv)) orelse return error.Bail;
            try prog.op(.{ .push = @as(u64, 1) << @intCast(idx) });
            try prog.op(.set_union);
        } else {
            if (univ.len == 0) return error.Bail;
            const want: ValKind = .{ .enum_vals = univ };
            try prog.sub(t.with(x), want, want);
            try prog.op(.{ .set_add_int = .{ .lo = 0, .hi = @intCast(univ.len - 1) } });
        }
    }
    try prog.add(.{ .set_kind = hint.? });
    last_kind.* = hint.?;
    try self.push_prog(work, &prog);
}

pub fn try_compile_seq_empty_eq(
    self: *ExtCompiler,
    lhs: Term,
    rhs: Term,
    neg: bool,
    last_kind: *ValKind,
) Err!bool {
    const pl = (try self.resolve_place(lhs)) orelse return false;
    if (self.pool.nodes.items[pl.dom].kind != .sequence) return false;
    const rv = (try self.ctx.eval_const(rhs)) orelse return false;
    if (self.ctx.pool.tag(rv) != .tuple or self.ctx.pool.get(rv).n != 0) return false;
    const lid = self.tables.find_seq(pl.off) orelse return error.Bail;
    try self.emit(.{ .seq_len = .{ .layout = lid, .source = pl.source } });
    try self.emit_push_cmp(0, if (neg) .ne else .eq);
    last_kind.* = .boolean;
    return true;
}

pub fn compile_eq_node(
    self: *ExtCompiler,
    work: *ExprWork,
    t: Term,
    neg: bool,
    xs: []const ExprId,
    last_kind: *ValKind,
) Err!void {
    assert(xs.len == 2);
    const lhs = try self.ctx.expand(t.with(xs[0]));
    const rhs = try self.ctx.expand(t.with(xs[1]));
    const lp_base = self.prime_depth > 0;
    const l_un = self.unwrap_prime_term(lhs, lp_base);
    const r_un = self.unwrap_prime_term(rhs, lp_base);
    if (try self.try_compile_composite_eq(
        work,
        l_un.term,
        r_un.term,
        l_un.primed,
        r_un.primed,
        neg,
        last_kind,
    )) return;
    if (try self.try_compile_seq_empty_eq(lhs, rhs, neg, last_kind)) return;
    if (try self.ctx.eval_const(lhs) != null) {
        try work.append(self.ctx.gpa, if (neg)
            .{ .ne_cmp = .{ .rhs = lhs } }
        else
            .{ .eq_cmp = .{ .rhs = lhs } });
        try work.append(self.ctx.gpa, .{ .eval = .{ .term = rhs, .hint = null } });
        return;
    }
    var lhs_hint: ?ValKind = null;
    const ln = self.ctx.expr(lhs);
    if (ln == .op and ln.op.kind == .big_union) {
        if (try self.resolve_place(rhs)) |rpl| {
            const rd = self.pool.nodes.items[rpl.dom];
            if (rd.kind == .subset and rd.kind.subset.len <= 64) {
                lhs_hint = .{ .narrow_set = rd.kind.subset };
            }
        }
    }
    try work.append(self.ctx.gpa, if (neg)
        .{ .ne_cmp = .{ .rhs = rhs } }
    else
        .{ .eq_cmp = .{ .rhs = rhs } });
    try work.append(self.ctx.gpa, .{ .eval = .{ .term = lhs, .hint = lhs_hint } });
    assert(work.items.len >= 2);
}

pub fn unwrap_prime_term(self: *const ExtCompiler, raw: Term, base_primed: bool) UnwrappedTerm {
    assert(raw.node < self.ctx.node_count());
    assert(raw.env < self.ctx.cell_count());
    const n = self.ctx.expr(raw);
    if (n == .state_var and n.state_var.primed) {
        return .{ .term = raw, .primed = true };
    }
    return .{ .term = raw, .primed = base_primed };
}

pub fn resolve_place_at(self: *ExtCompiler, raw: Term, primed: bool) Err!?Place {
    assert(raw.node < self.ctx.node_count());
    const saved = self.prime_depth;
    self.prime_depth = @intFromBool(primed);
    defer self.prime_depth = saved;
    const pl = try self.resolve_place(raw);
    assert(self.prime_depth == @intFromBool(primed));
    return pl;
}

pub fn resolve_static_domain(self: *ExtCompiler, raw: Term, check_vals: bool) Err!?[]const Id {
    assert(raw.node < self.ctx.node_count());
    if (check_vals and self.prime_depth > 0) return null;
    var cur = raw;
    for (0..16) |_| {
        cur = try self.ctx.expand(cur);
        if (try self.resolve_place(cur)) |pl| {
            if (check_vals and pl.source != .current) return null;
            const dnode = self.pool.nodes.items[pl.dom];
            if (dnode.kind == .function) return dnode.kind.function.keys;
            if (dnode.kind == .record) {
                const out = try self.ctx.gpa.alloc(Id, dnode.kind.record.len);
                for (dnode.kind.record, out) |rf, *dst| {
                    dst.* = self.ctx.pool.mk_str(rf.name) catch |err|
                        return map_eval_err(err);
                }
                return out;
            }
            return null;
        }
        const n = self.ctx.expr(cur);
        if (n == .except_one) {
            const es = n.except_one;
            if (!try term_is_total_ext(self, cur.with(es.val_expr), 8)) return null;
            if (!es.is_field and !try term_is_total_ext(self, cur.with(es.key_or_field), 8)) {
                return null;
            }
            cur = cur.with(es.base);
            continue;
        }
        if (n == .fcn_def and n.fcn_def.rec_sym == none) {
            const fd = n.fcn_def;
            if (fd.set_expr == none) return null;
            const dv = (try self.ctx.eval_const(cur.with(fd.set_expr))) orelse return null;
            const keys = try self.ctx.enumerate_set(dv, max_items);
            if (check_vals) {
                for (keys) |k| {
                    const bt = try self.ctx.bind_bound(
                        cur,
                        .{ .sym = fd.sym, .set_node = fd.set_expr },
                        k,
                    );
                    if (!try term_is_total_ext(self, bt.with(fd.body), 8)) return null;
                }
            }
            return keys;
        }
        if (n == .record) {
            const out = try self.ctx.gpa.alloc(Id, n.record.len);
            for (n.record, out) |fn_n, *dst| {
                if (check_vals and !try self.ctx.term_is_total(cur.with(fn_n.expr), 8)) {
                    return null;
                }
                dst.* = self.ctx.pool.mk_str(fn_n.name) catch |err|
                    return map_eval_err(err);
            }
            return out;
        }
        return null;
    }
    assert(cur.env < self.ctx.cell_count());
    return null;
}

pub fn resolve_const_set_elems(self: *ExtCompiler, raw: Term, limit: u32) Err!?[]const Id {
    assert(raw.node < self.ctx.node_count());
    assert(limit > 0);
    assert(limit <= max_items);
    if (try self.ctx.eval_const(raw)) |sv| {
        return try self.ctx.enumerate_set(sv, limit);
    }
    const t = try self.ctx.expand(raw);
    const n = self.ctx.expr(t);
    if (n == .op and n.op.kind == .domain and n.op.args.len == 1) {
        if (try self.resolve_static_domain(t.with(n.op.args[0]), true)) |keys| {
            if (keys.len <= limit) return keys;
        }
    }
    return null;
}

pub fn enum_vals_equal(self: *const ExtCompiler, a: []const Id, b: []const Id) Err!bool {
    assert(a.len <= max_items);
    assert(b.len <= max_items);
    if (a.len != b.len) return false;
    for (a, b) |x, y| {
        const eq = try self.ctx.same(x, y);
        if (!eq) return false;
    }
    assert(a.len == b.len);
    return true;
}

const TotalExtItem = struct { term: Term, must_be_set: bool, depth: u8 };

fn bitems_all_current(items: []const lower_types.BitItem) bool {
    assert(items.len <= lower.max_subset_elems);
    for (items) |bi| if (bi.source != .current) return false;
    assert(items.len == 0 or items[0].source == .current);
    return true;
}

/// Compiler-aware totality proof extending `ExtCtx.term_is_total` with packed current-state
/// places, `resolve_bit_set` derived sets, and set algebra (`\cup`, `\cap`, `\`, `{x}`).
pub fn term_is_total_ext(self: *ExtCompiler, root: Term, depth: u8) Err!bool {
    assert(root.node < self.ctx.node_count());
    assert(root.env < self.ctx.cell_count());
    var work: std.ArrayList(TotalExtItem) = .empty;
    defer work.deinit(self.ctx.gpa);
    try work.append(self.ctx.gpa, .{ .term = root, .must_be_set = false, .depth = depth });
    var steps: u32 = 0;
    while (work.pop()) |it| {
        steps += 1;
        if (steps > max_items) return false;
        if (!try step_total_ext(self, it, &work)) return false;
    }
    assert(steps > 0);
    return true;
}

fn step_total_ext(
    self: *ExtCompiler,
    it: TotalExtItem,
    work: *std.ArrayList(TotalExtItem),
) Err!bool {
    assert(it.term.node < self.ctx.node_count());
    if (it.depth == 0) return false;
    const t = self.ctx.expand(it.term) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Bail => return false,
    };
    if (!it.must_be_set) {
        if (try self.ctx.term_is_total(t, it.depth)) return true;
        if (try self.resolve_place(t)) |pl| {
            if (pl.source == .current and self.prime_depth == 0) return true;
        }
    }
    if (try self.ctx.eval_const(t)) |cv| {
        return !it.must_be_set or self.ctx.pool.is_set(cv);
    }
    if (try self.resolve_bit_set(t)) |items| {
        if (self.prime_depth == 0 and bitems_all_current(items)) return true;
    }
    if (try self.resolve_place(t)) |pl| {
        if (pl.source == .current and self.prime_depth == 0 and
            self.pool.nodes.items[pl.dom].kind == .subset) return true;
    }
    return step_total_ext_compound(self, t, it, work);
}

fn step_total_ext_compound(
    self: *ExtCompiler,
    t: Term,
    it: TotalExtItem,
    work: *std.ArrayList(TotalExtItem),
) Err!bool {
    assert(it.depth > 0);
    assert(t.node < self.ctx.node_count());
    switch (self.ctx.expr(t)) {
        .op => |o| {
            if (o.kind == .cup or o.kind == .cap or o.kind == .set_diff) {
                if (o.args.len != 2) return false;
                for (o.args) |a| try work.append(self.ctx.gpa, .{
                    .term = t.with(a),
                    .must_be_set = true,
                    .depth = it.depth - 1,
                });
                return true;
            }
            if (o.kind == .set_enum and o.args.len <= 1) {
                for (o.args) |a| try work.append(self.ctx.gpa, .{
                    .term = t.with(a),
                    .must_be_set = false,
                    .depth = it.depth - 1,
                });
                return true;
            }
            if (!it.must_be_set and o.kind == .tuple) {
                for (o.args) |a| try work.append(self.ctx.gpa, .{
                    .term = t.with(a),
                    .must_be_set = false,
                    .depth = it.depth - 1,
                });
                return true;
            }
        },
        .record => |fs| if (!it.must_be_set) {
            for (fs) |f| try work.append(self.ctx.gpa, .{
                .term = t.with(f.expr),
                .must_be_set = false,
                .depth = it.depth - 1,
            });
            return true;
        },
        else => {},
    }
    return false;
}

test "gpu_lower_node: derived-fcn EXCEPT eq, named _vars, wide subseteq, and colliding set_map" {
    const testing = std.testing;
    const gpu_sim = @import("gpu_sim.zig");
    const gpa = testing.allocator;
    const io = testing.io;
    // (1) Derived fcn EXCEPT eq + named _vars + wide bitset S \subseteq S' + colliding set_map.
    const tla =
        \\---- MODULE RefinementOps ----
        \\EXTENDS Integers
        \\VARIABLES msgs, x
        \\vars == <<msgs, x>>
        \\M == [k : 1..2, v : 1..2, pad : 1..18]
        \\votes == [k \in 1..2 |-> {m.v : m \in {mm \in msgs : mm.k = k /\ mm.pad = 1}}]
        \\bals == {m.k : m \in msgs}
        \\Init == msgs = {} /\ x = 0
        \\Next ==
        \\  \/ \E k \in 1..2, v \in 1..2 :
        \\       /\ [k |-> k, v |-> v, pad |-> 1] \notin msgs
        \\       /\ msgs' = msgs \cup {[k |-> k, v |-> v, pad |-> 1]}
        \\       /\ x' = x
        \\  \/ (1 \in bals /\ x = 0 /\ x' = 1 /\ UNCHANGED msgs)
        \\TypeOK == msgs \subseteq M /\ x \in 0..1
        \\PropOk ==
        \\  /\ [][msgs \subseteq msgs']_vars
        \\  /\ [][\E k \in 1..2, v \in 1..2 :
        \\         votes' = [votes EXCEPT ![k] = votes[k] \cup {v}]]_<<votes, x>>
        \\PropBad == [][x = 0 => x' = 0]_vars
        \\====
    ;
    var ok_env: gpu_ir.LoadedEnv = undefined;
    const ok_cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nPROPERTY PropOk\n";
    try ok_env.load_buffers(gpa, io, tla, ok_cfg);
    defer ok_env.deinit(gpa);
    var diag: gpu_ir.LowerDiag = .{};
    var prog = try lower.try_lower_extended(gpa, &ok_env.env, .{}, &diag);
    defer prog.deinit(gpa);
    try testing.expectEqual(@as(usize, 0), prog.host_regions.len);
    const res = try gpu_sim.run_sim(gpa, &prog, .{ .check_deadlock = false });
    try testing.expectEqual(gpu_sim.GpuViolationKind.none, res.violation);
    try testing.expectEqual(@as(u64, 28), res.distinct);

    // (2) Negative refinement mutant reports action_property violation.
    var bad_env: gpu_ir.LoadedEnv = undefined;
    const bad_cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nPROPERTY PropBad\n";
    try bad_env.load_buffers(gpa, io, tla, bad_cfg);
    defer bad_env.deinit(gpa);
    var bad_prog = try lower.try_lower_extended(gpa, &bad_env.env, .{}, &diag);
    defer bad_prog.deinit(gpa);
    const bad_res = try gpu_sim.run_sim(gpa, &bad_prog, .{ .check_deadlock = false });
    try testing.expectEqual(gpu_sim.GpuViolationKind.implied_action, bad_res.violation);

    // (3) Non-total EXCEPT val_expr (1 \div 0) must not be masked by pure EXCEPT lowering.
    const err_tla =
        \\---- MODULE ExceptDivZero ----
        \\EXTENDS Integers
        \\VARIABLE f
        \\Init == f = [k \in 1..2 |-> 0]
        \\Next == f' = [f EXCEPT ![1] = 1]
        \\TypeOK == f \in [1..2 -> 0..1]
        \\PropErr == [][f' = [f EXCEPT ![2] = 1 \div 0]]_f
        \\====
    ;
    var err_env: gpu_ir.LoadedEnv = undefined;
    const err_cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nPROPERTY PropErr\n";
    try err_env.load_buffers(gpa, io, err_tla, err_cfg);
    defer err_env.deinit(gpa);
    var err_diag: gpu_ir.LowerDiag = .{};
    const err_low = lower.try_lower_extended_mode(gpa, &err_env.env, .{}, &err_diag, .{
        .allow_host_regions = false,
    });
    if (err_low) |out| switch (out) {
        .ok => |p_in| {
            var p = p_in;
            defer p.deinit(gpa);
            const r = try gpu_sim.run_sim(gpa, &p, .{ .check_deadlock = false });
            try testing.expectEqual(gpu_sim.GpuViolationKind.runtime_bail, r.violation);
        },
        .needs_obs => {},
    } else |e| {
        try testing.expectEqual(gpu_ir.LowerError.GpuUnsupported, e);
    }
}
