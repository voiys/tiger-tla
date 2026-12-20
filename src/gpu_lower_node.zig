//! AST node dispatch and operator lowering for `ExtCompiler`.

const std = @import("std");
const assert = std.debug.assert;
const ExprWork = std.ArrayList(ExprTask);
const ast = @import("ast.zig");
const none = ast.invalid_id;
const ctx_mod = @import("gpu_lower_ctx.zig");
const UnwrappedTerm = ctx_mod.UnwrappedTerm;
const dompool_mod = @import("gpu_lower_dompool.zig");
const map_eval_err = dompool_mod.map_eval_err;
const gpu_ir = @import("gpu_ir.zig");
const GpuOp = gpu_ir.GpuOp;
const ir = @import("bitpack_ir.zig");
const layout_mod = @import("gpu_lower_layout.zig");
const choose_branch_hint = layout_mod.choose_branch_hint;
const lower = @import("gpu_lower.zig");
const ExtCompiler = lower.ExtCompiler;
const max_items = lower.max_items;
const lower_types = @import("gpu_lower_types.zig");
const DynRecState = lower_types.DynRecState;
const Err = lower_types.Err;
const ExprTask = lower_types.ExprTask;
const JuncState = lower_types.JuncState;
const Place = lower_types.Place;
const Term = lower_types.Term;
const ValKind = lower_types.ValKind;
const value = @import("value.zig");
const Id = value.ValueId;

pub fn compile_node(
    self: *ExtCompiler,
    work: *ExprWork,
    root: Term,
    hint: ?ValKind,
    last_kind: *ValKind,
) Err!void {
    assert(root.node < self.ctx.store.nodes.items.len);
    assert(root.env < self.ctx.env.cells.items.len);
    if (try self.try_emit_bound_sym(work, self.ctx.expr(root), hint, last_kind)) return;
    const t = try self.ctx.expand(root);
    const n = self.ctx.expr(t);
    if (n == .at_val and self.at_val_kind != null) {
        try self.emit(.at);
        last_kind.* = self.at_val_kind.?;
        return;
    }
    if (try self.try_emit_bound_sym(work, n, hint, last_kind)) return;
    if (try self.ctx.eval_const(t)) |cv| {
        const vk = hint orelse try self.infer_const_val_kind(cv);
        try self.emit(.{ .push = try self.encode_const_for_kind(cv, vk) });
        last_kind.* = if (vk == .int and self.ctx.env.pool.tag(cv) == .int_v) blk: {
            const iv: i32 = @intCast(self.ctx.env.pool.int_of(cv));
            break :blk .{ .int = .{ .lo = iv, .hi = iv } };
        } else vk;
        return;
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
    n: ast.Expr,
    hint: ?ValKind,
    last_kind: *ValKind,
) Err!void {
    assert(t.node < self.ctx.store.nodes.items.len);
    assert(t.env < self.ctx.env.cells.items.len);
    switch (n) {
        .op => |op| try self.compile_op_node(work, t, op.kind, op.args, hint, last_kind),
        .if_expr => |ie| {
            if (try self.eval_static_filter(t.with(ie.cond))) |cv| {
                const chosen = if (cv) ie.then_br else ie.else_br;
                try self.push_eval(work, t.with(chosen), hint);
                return;
            }
            const inferred = try self.infer_if_hint(t.with(ie.then_br), t.with(ie.else_br));
            const eff_hint = choose_branch_hint(hint, inferred);
            try work.append(self.ctx.gpa, .{ .after_if = .{
                .yes = t.with(ie.then_br),
                .no = t.with(ie.else_br),
                .hint = eff_hint,
            } });
            try self.push_eval(work, t.with(ie.cond), .boolean);
        },
        .case_expr => |ce| try self.compile_case_expr(work, t, ce, hint),
        .apply => |ap| try self.compile_apply_node(work, t, ap, hint, last_kind),
        .field_access => |fa| try self.compile_field_access(work, t, fa, hint, last_kind),
        .quant => |q| try self.compile_quant_node(work, t, q, last_kind),
        .set_filter => |sf| try self.compile_set_filter_node(work, t, sf, last_kind),
        .set_map => |sm| try self.compile_set_map_node(work, t, sm, hint, last_kind),
        .choose => |ch| try self.compile_choose_or_minmax(work, t, ch, hint, last_kind),
        .let_in => |li| try self.compile_let_expr(work, t, li, hint),
        .record => |fields_r| try self.compile_dyn_record(work, t, fields_r, hint),
        .fcn_apply => |fa| try self.compile_dyn_fcn_apply(work, t, fa, hint),
        else => return error.Bail,
    }
}

pub fn compile_imp_op(
    self: *ExtCompiler,
    work: *ExprWork,
    t: Term,
    xs: []const ast.NodeId,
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
    kind: ast.OpKind,
    args_r: ast.RangeSlice,
    hint: ?ValKind,
    last_kind: *ValKind,
) Err!void {
    const xs = self.ctx.args(args_r);
    assert(xs.len > 0);
    assert(t.env < self.ctx.env.cells.items.len);
    switch (kind) {
        .not_op => {
            try work.append(self.ctx.gpa, .{ .emit_op = .bool_not });
            try work.append(self.ctx.gpa, .{ .coerce = .boolean });
            const eval_t: ExprTask = .{ .eval = .{ .term = t.with(xs[0]), .hint = .boolean } };
            try work.append(self.ctx.gpa, eval_t);
            last_kind.* = .boolean;
        },
        .and_op, .conj_list, .or_op, .disj_list => {
            const is_all = kind == .and_op or kind == .conj_list;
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
    kind: ast.OpKind,
    xs: []const ast.NodeId,
    last_kind: *ValKind,
) Err!void {
    assert(xs.len == 2);
    assert(t.env < self.ctx.env.cells.items.len);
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
    kind: ast.OpKind,
    xs: []const ast.NodeId,
    last_kind: *ValKind,
) Err!void {
    assert(xs.len >= 1);
    assert(t.env < self.ctx.env.cells.items.len);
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
    kind: ast.OpKind,
    xs: []const ast.NodeId,
    hint: ?ValKind,
    last_kind: *ValKind,
) Err!void {
    assert(xs.len > 0);
    assert(t.env < self.ctx.env.cells.items.len);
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
            const sub_ok = try self.try_compile_const_subseteq_bitset(
                t.with(xs[0]),
                t.with(xs[1]),
                last_kind,
            );
            if (sub_ok) {
                return;
            }
            try work.append(self.ctx.gpa, .{ .set_bin = .{
                .rhs = t.with(xs[1]),
                .op = .set_subseteq,
            } });
            const ev: ExprTask = .{ .eval = .{ .term = t.with(xs[0]), .hint = null } };
            try work.append(self.ctx.gpa, ev);
            last_kind.* = .boolean;
        },
        .prime => {
            self.prime_depth += 1;
            try work.append(self.ctx.gpa, .prime_pop);
            const ev: ExprTask = .{ .eval = .{ .term = t.with(xs[0]), .hint = hint } };
            try work.append(self.ctx.gpa, ev);
        },
        .box_act => {
            try work.append(self.ctx.gpa, .{ .box_after_a = t.with(xs[1]) });
            const eval_t: ExprTask = .{ .eval = .{ .term = t.with(xs[0]), .hint = .boolean } };
            try work.append(self.ctx.gpa, eval_t);
        },
        .unchanged => try self.push_unchanged_check(work, t.with(xs[0]), last_kind),
        .set_enum => try self.compile_set_enum_node(work, t, xs, hint, last_kind),
        .tuple => try self.compile_dyn_tuple(work, t, xs, hint),
        else => return error.Bail,
    }
}

pub fn compile_dyn_tuple(
    self: *ExtCompiler,
    work: *ExprWork,
    t: Term,
    xs: []const ast.NodeId,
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

pub fn compile_set_enum_node(
    self: *ExtCompiler,
    work: *ExprWork,
    t: Term,
    xs: []const ast.NodeId,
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
    if (self.ctx.env.pool.tag(rv) != .tuple or self.ctx.env.pool.get(rv).n != 0) return false;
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
    xs: []const ast.NodeId,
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
    try work.append(self.ctx.gpa, if (neg)
        .{ .ne_cmp = .{ .rhs = rhs } }
    else
        .{ .eq_cmp = .{ .rhs = rhs } });
    try work.append(self.ctx.gpa, .{ .eval = .{ .term = lhs, .hint = null } });
    assert(work.items.len >= 2);
}

pub fn unwrap_prime_term(self: *const ExtCompiler, raw: Term, base_primed: bool) UnwrappedTerm {
    assert(raw.node < self.ctx.store.nodes.items.len);
    assert(raw.env < self.ctx.env.cells.items.len);
    const n = self.ctx.expr(raw);
    if (n == .op and n.op.kind == .prime) {
        const pxs = self.ctx.args(n.op.args);
        if (pxs.len == 1) {
            const inner = self.ctx.expand(raw.with(pxs[0])) catch raw.with(pxs[0]);
            return .{ .term = inner, .primed = true };
        }
    }
    return .{ .term = raw, .primed = base_primed };
}

pub fn resolve_place_at(self: *ExtCompiler, raw: Term, primed: bool) Err!?Place {
    assert(raw.node < self.ctx.store.nodes.items.len);
    const saved = self.prime_depth;
    self.prime_depth = @intFromBool(primed);
    defer self.prime_depth = saved;
    const pl = try self.resolve_place(raw);
    assert(self.prime_depth == @intFromBool(primed));
    return pl;
}

pub fn resolve_static_domain(self: *ExtCompiler, raw: Term, check_vals: bool) Err!?[]const Id {
    assert(raw.node < self.ctx.store.nodes.items.len);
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
                    dst.* = self.ctx.env.pool.mk_str(rf.name) catch |err|
                        return map_eval_err(err);
                }
                return out;
            }
            return null;
        }
        const n = self.ctx.expr(cur);
        if (n == .except) {
            const ups = self.ctx.ex_upds(n.except.updates);
            for (ups) |up| {
                if (!try self.ctx.term_is_total(cur.with(up.value), 8)) return null;
                const path = self.ctx.ex_paths(up.path);
                if (path.len != 1) return null;
                if (!path[0].is_field and
                    !try self.ctx.term_is_total(cur.with(path[0].key_node), 8))
                {
                    return null;
                }
            }
            cur = cur.with(n.except.base);
            continue;
        }
        if (n == .fcn_def and n.fcn_def.rec_name == none) {
            const bs = self.ctx.bounds(n.fcn_def.bounds);
            if (bs.len != 1 or bs[0].set_node == none) return null;
            const dv = (try self.ctx.eval_const(cur.with(bs[0].set_node))) orelse return null;
            const keys = try self.ctx.enumerate_set(dv, max_items);
            if (check_vals) {
                for (keys) |k| {
                    const bt = try self.ctx.bind_bound(cur, bs[0], k);
                    if (!try self.ctx.term_is_total(bt.with(n.fcn_def.body), 8)) return null;
                }
            }
            return keys;
        }
        if (n == .record) {
            const fns = self.ctx.field_nodes(n.record);
            const out = try self.ctx.gpa.alloc(Id, fns.len);
            for (fns, out) |fn_n, *dst| {
                if (check_vals and !try self.ctx.term_is_total(cur.with(fn_n.node), 8)) {
                    return null;
                }
                dst.* = self.ctx.env.pool.mk_str(fn_n.name) catch |err|
                    return map_eval_err(err);
            }
            return out;
        }
        return null;
    }
    assert(cur.env < self.ctx.env.cells.items.len);
    return null;
}

pub fn resolve_const_set_elems(self: *ExtCompiler, raw: Term, limit: u32) Err!?[]const Id {
    assert(raw.node < self.ctx.store.nodes.items.len);
    assert(limit > 0);
    assert(limit <= max_items);
    if (try self.ctx.eval_const(raw)) |sv| {
        return try self.ctx.enumerate_set(sv, limit);
    }
    const t = try self.ctx.expand(raw);
    const n = self.ctx.expr(t);
    if (n == .op and n.op.kind == .domain) {
        const xs = self.ctx.args(n.op.args);
        if (xs.len == 1) {
            if (try self.resolve_static_domain(t.with(xs[0]), true)) |keys| {
                if (keys.len <= limit) return keys;
            }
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
