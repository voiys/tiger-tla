//! Membership emission, function application, CASE, `Len` and min/max matching for `ExtCompiler`.

const std = @import("std");
const assert = std.debug.assert;
const ExprWork = std.ArrayList(lower_types.ExprTask);
const core_ir = @import("core_ir.zig");
const intern = @import("intern.zig");
const none = intern.invalid_id;
const ctx_mod = @import("gpu_lower_ctx.zig");
const dompool_mod = @import("gpu_lower_dompool.zig");
const range_of_ints = dompool_mod.range_of_ints;
const ir = @import("bitpack_ir.zig");
const layout_mod = @import("gpu_lower_layout.zig");
const any_int_kind = layout_mod.any_int_kind;
const lower = @import("gpu_lower.zig");
const ExtCompiler = lower.ExtCompiler;
const max_items = lower.max_items;
const lower_types = @import("gpu_lower_types.zig");
const rules = @import("gpu_lower_rules.zig");
const opt_expr_mod = @import("gpu_lower_opt_expr.zig");
const static_mod = @import("gpu_lower_static.zig");
const tailrec_mod = @import("gpu_lower_tailrec.zig");
const value = @import("value.zig");
const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;
const Id = value.ValueId;

pub fn expr_mentions_syms(
    ctx: ctx_mod.ExtCtx,
    root: ExprId,
    targets: []const SymId,
) lower_types.Err!bool {
    assert(root < ctx.node_count());
    assert(targets.len > 0);
    var work: std.ArrayList(ExprId) = .empty;
    defer work.deinit(ctx.gpa);
    try work.append(ctx.gpa, root);
    var steps: u32 = 0;
    while (work.pop()) |id| {
        steps += 1;
        if (steps > lower_types.max_work) return true;
        const n = ctx.expr_id(id);
        if (n == .local_ref) {
            for (targets) |tg| if (n.local_ref == tg) return true;
            continue;
        }
        try static_mod.push_expr_kids(ctx, n, &work);
    }
    return false;
}

pub fn member_elem_code(
    self: *ExtCompiler,
    el: Id,
    kind: lower_types.ValKind,
) lower_types.Err!?u64 {
    assert(el != none);
    assert(@sizeOf(lower_types.ValKind) <= 32);
    const p = self.ctx.pool;
    const etag = p.tag(el);
    const is_untyped_mv = etag == .model_v and p.get(el).b == 0;
    switch (kind) {
        .boolean => {
            if (etag == .bool_v) return @intFromBool(p.get(el).i != 0);
            if (is_untyped_mv) return null;
            return error.Bail;
        },
        .int => |r| {
            if (etag == .int_v) {
                const iv = std.math.cast(i32, p.int_of(el)) orelse return null;
                if (iv < r.lo or iv > r.hi) return null;
                return ir.int_value(iv);
            }
            if (is_untyped_mv) return null;
            return error.Bail;
        },
        .enum_vals => |xs| {
            const idx = (try self.ctx.find_val(xs, el)) orelse return null;
            return idx;
        },
        .narrow_set => |xs| {
            if (is_untyped_mv) return null;
            if (!value.ValuePool.is_set_tag(etag) or xs.len > 31) return error.Bail;
            const es = try self.ctx.enumerate_set(el, max_items);
            var mask: u64 = 0;
            var all_in = true;
            for (es) |item| {
                if (try self.ctx.find_val(xs, item)) |idx| {
                    mask |= @as(u64, 1) << @intCast(idx);
                } else {
                    all_in = false;
                }
            }
            return if (all_in) mask else null;
        },
    }
}

pub fn emit_member_in_elems(
    self: *ExtCompiler,
    elems: []const Id,
    last_kind: *lower_types.ValKind,
) lower_types.Err!void {
    assert(elems.len <= max_items);
    if (last_kind.* == .int) {
        if (range_of_ints(self.ctx.pool, elems)) |r| {
            try self.emit(.{ .int_in_range = r });
            last_kind.* = .boolean;
            return;
        }
    }
    const start: u32 = @intCast(self.tables.values.items.len);
    for (elems) |el| {
        if (try self.member_elem_code(el, last_kind.*)) |enc| {
            try self.tables.values.append(self.ctx.gpa, enc);
        }
    }
    const count = self.tables.values.items.len - start;
    if (count == 0) {
        try self.emit(.drop);
        try self.emit(.{ .push = 0 });
    } else {
        try self.emit(.{ .int_in_slice = .{ .start = start, .len = @intCast(count) } });
    }
    last_kind.* = .boolean;
    assert(last_kind.* == .boolean);
}

pub fn compile_apply_node(
    self: *ExtCompiler,
    work: *ExprWork,
    t: lower_types.Term,
    n: lower_types.CoreExpr,
    hint: ?lower_types.ValKind,
    last_kind: *lower_types.ValKind,
) lower_types.Err!void {
    switch (n) {
        .builtin_call => |bc| {
            const xs = bc.args;
            if (xs.len == 1 and self.ctx.is_builtin_named(bc.bi, "Len")) {
                return self.compile_len_apply(t.with(xs[0]), last_kind);
            }
            if (xs.len == 1 and self.ctx.is_builtin_named(bc.bi, "Head")) {
                const pl = (try self.resolve_place(t.with(xs[0]))) orelse return error.Bail;
                const lid = self.tables.find_seq(pl.off) orelse return error.Bail;
                const seq_dom = self.pool.nodes.items[pl.dom].kind.sequence;
                try self.emit(.{ .seq_head = .{ .layout = lid, .source = pl.source } });
                last_kind.* = try self.val_kind_of_dom(seq_dom.elem);
                return;
            }
            if (xs.len == 1 and self.ctx.is_builtin_named(bc.bi, "Cardinality")) {
                try work.append(self.ctx.gpa, .{ .emit_op = .set_card });
                const elem_t = t.with(xs[0]);
                try work.append(self.ctx.gpa, .{ .eval = .{ .term = elem_t, .hint = null } });
                last_kind.* = .{ .int = .{ .lo = 0, .hi = 64 } };
                return;
            }
            if (xs.len == 4 and self.ctx.is_builtin_named(bc.bi, "FoldFunctionOnSet")) {
                return self.compile_fold_fcn_on_set(work, t, xs, last_kind);
            }
            return error.Bail;
        },
        .op_call => |oc| {
            if (oc.args.len == 2 and try rules.try_sum_pop_count(self, t, last_kind)) return;
            if (oc.args.len == 2 and
                try tailrec_mod.try_compile_tailrec_2arg(self, work, t, oc.sym, oc.args, hint))
            {
                return;
            }
            if (oc.args.len == 1) {
                const si = self.ctx.sym_info(oc.sym);
                if (si.kind == .user_def and si.def_idx != none) {
                    try work.append(self.ctx.gpa, .{ .fold_lut = .{
                        .def_idx = si.def_idx,
                        .def_env = 0,
                    } });
                    try work.append(self.ctx.gpa, .{
                        .eval = .{ .term = t.with(oc.args[0]), .hint = null },
                    });
                    assert(work.items.len >= 2);
                    return;
                }
            }
            return error.Bail;
        },
        else => unreachable,
    }
}

pub fn compile_field_access(
    self: *ExtCompiler,
    work: *ExprWork,
    t: lower_types.Term,
    rec: ExprId,
    field: intern.StrId,
    hint: ?lower_types.ValKind,
    last_kind: *lower_types.ValKind,
) lower_types.Err!void {
    assert(rec < self.ctx.node_count());
    const rec_t = try self.ctx.expand(t.with(rec));
    const rn = self.ctx.expr(rec_t);
    if (rn == .choose) {
        if (try tailrec_mod.try_compile_const_choose(
            self,
            work,
            rec_t,
            rn.choose.bound,
            rn.choose.body,
            field,
            hint,
            last_kind,
        )) return;
        try self.compile_choose_node(
            work,
            rec_t,
            rn.choose.bound,
            rn.choose.body,
            field,
            hint,
            last_kind,
        );
        return;
    }
    if (rn == .fcn_apply) {
        const fa = rn.fcn_apply;
        if (try self.try_compile_fcn_rec_field(work, rec_t, fa.fcn, fa.args, field)) return;
    }
    try work.append(self.ctx.gpa, .{ .field_proj = field });
    try work.append(self.ctx.gpa, .{ .eval = .{ .term = rec_t, .hint = null } });
    assert(work.items.len >= 2);
}

pub fn try_compile_fcn_rec_field(
    self: *ExtCompiler,
    work: *ExprWork,
    t: lower_types.Term,
    fcn: ExprId,
    fargs: []const ExprId,
    fname: intern.StrId,
) lower_types.Err!bool {
    assert(fname < self.ctx.strings.count());
    if (fargs.len != 1) return false;
    const pl = (try self.resolve_place(t.with(fcn))) orelse return false;
    const dnode = self.pool.nodes.items[pl.dom];
    if (dnode.kind != .function) return false;
    const fdom = dnode.kind.function;
    const enode = self.pool.nodes.items[fdom.elem];
    if (enode.kind != .record) return false;
    var found: ?lower_types.RecFieldDom = null;
    for (enode.kind.record) |rf| if (rf.name == fname) {
        found = rf;
        break;
    };
    const rf = found orelse return error.Bail;
    const sf = self.pool.scalar_field(rf.dom, pl.off + rf.rel_off, null) orelse return false;
    if (sf.width == 0 and (pl.source != .current or self.prime_depth > 0)) return error.Bail;
    const reg = try self.tables.register_fcn_layout(
        self.ctx.gpa,
        self.ctx.pool,
        sf,
        fdom.keys,
        fdom.elem_bits,
    );
    const out_kind = try self.val_kind_of_dom(rf.dom);
    try work.append(self.ctx.gpa, .{ .fcn_idx_after = .{
        .layout = reg.id,
        .source = pl.source,
        .key_kind = reg.key_kind,
        .out_kind = out_kind,
    } });
    try self.push_eval(work, t.with(fargs[0]), reg.key_kind);
    assert(reg.id < self.tables.functions.items.len);
    return true;
}

pub fn compile_choose_or_minmax(
    self: *ExtCompiler,
    work: *ExprWork,
    t: lower_types.Term,
    bound: lower_types.CoreBound,
    body: ExprId,
    hint: ?lower_types.ValKind,
    last_kind: *lower_types.ValKind,
) lower_types.Err!void {
    assert(body < self.ctx.node_count());
    assert(t.env < self.ctx.cell_count());
    if (try self.try_compile_minmax_choose(work, t, bound, body, last_kind)) return;
    if (try opt_expr_mod.try_compile_next_gt_choose(self, work, t, bound, body, hint, last_kind)) {
        return;
    }
    if (try opt_expr_mod.try_compile_const_choose_ne_hoist(
        self,
        work,
        t,
        bound,
        body,
        hint,
        last_kind,
    )) return;
    if (try tailrec_mod.try_compile_const_choose(
        self,
        work,
        t,
        bound,
        body,
        null,
        hint,
        last_kind,
    )) return;
    try self.compile_choose_node(work, t, bound, body, null, hint, last_kind);
}

pub fn compile_len_apply(
    self: *ExtCompiler,
    raw_arg: lower_types.Term,
    last_kind: *lower_types.ValKind,
) lower_types.Err!void {
    assert(raw_arg.node < self.ctx.node_count());
    const arg = try self.ctx.expand(raw_arg);
    if (try self.resolve_place(arg)) |pl| {
        const dnode = self.pool.nodes.items[pl.dom];
        if (dnode.kind == .sequence) {
            const lid = self.tables.find_seq(pl.off) orelse return error.Bail;
            try self.emit(.{ .seq_len = .{ .layout = lid, .source = pl.source } });
            const cap = self.tables.sequences.items[lid].capacity;
            last_kind.* = .{ .int = .{ .lo = 0, .hi = cap } };
            return;
        }
        if (dnode.kind == .function) {
            const f = dnode.kind.function;
            const p = self.ctx.pool;
            for (f.keys, 0..) |k, ki| {
                if (p.tag(k) != .int_v or p.int_of(k) != @as(i64, @intCast(ki + 1))) {
                    return error.Bail;
                }
            }
            const n: i32 = @intCast(f.keys.len);
            try self.emit(.{ .push = ir.int_value(n) });
            last_kind.* = .{ .int = .{ .lo = n, .hi = n } };
            return;
        }
    }
    const n = self.ctx.expr(arg);
    if (n == .op and n.op.kind == .tuple) {
        for (n.op.args) |el| {
            if (!try self.ctx.term_is_total(arg.with(el), 8)) return error.Bail;
        }
        const k: i32 = @intCast(n.op.args.len);
        try self.emit(.{ .push = ir.int_value(k) });
        last_kind.* = .{ .int = .{ .lo = k, .hi = k } };
        return;
    }
    if (n == .builtin_call) {
        const ax = n.builtin_call.args;
        if (ax.len == 2 and self.ctx.is_builtin_named(n.builtin_call.bi, "Append")) {
            if (!try self.ctx.term_is_total(arg.with(ax[1]), 8)) return error.Bail;
            const pl = (try self.resolve_place(arg.with(ax[0]))) orelse return error.Bail;
            const lid = self.tables.find_seq(pl.off) orelse return error.Bail;
            try self.emit(.{ .seq_len = .{ .layout = lid, .source = pl.source } });
            try self.emit(.{ .push = 1 });
            try self.emit(.int_add);
            last_kind.* = any_int_kind;
            return;
        }
        if (ax.len == 1 and self.ctx.is_builtin_named(n.builtin_call.bi, "Tail")) {
            const pl = (try self.resolve_place(arg.with(ax[0]))) orelse return error.Bail;
            const lid = self.tables.find_seq(pl.off) orelse return error.Bail;
            try self.emit(.{ .seq_len = .{ .layout = lid, .source = pl.source } });
            try self.emit(.dup);
            try self.emit_push_cmp(1, .ge);
            try self.emit_bail_unless();
            try self.emit(.{ .push = 1 });
            try self.emit(.int_sub);
            last_kind.* = any_int_kind;
            return;
        }
    }
    assert(arg.env < self.ctx.cell_count());
    return error.Bail;
}

pub fn try_compile_minmax_choose(
    self: *ExtCompiler,
    work: *ExprWork,
    t: lower_types.Term,
    bound: lower_types.CoreBound,
    body: ExprId,
    last_kind: *lower_types.ValKind,
) lower_types.Err!bool {
    assert(body < self.ctx.node_count());
    if (bound.set_node == none) return false;
    const set_t = try self.ctx.expand(t.with(bound.set_node));
    var cands: [32]lower_types.Term = undefined;
    const n_cands = (try self.collect_minmax_cands(set_t, &cands)) orelse return false;
    const want_min = (try self.match_minmax_cmp(t, bound, body, set_t)) orelse return false;
    var prog = try self.new_prog();
    last_kind.* = any_int_kind;
    try prog.sub(cands[0], any_int_kind, any_int_kind);
    if (n_cands == 1) {
        try self.push_prog(work, &prog);
        return true;
    }
    if (self.next_local >= 14) return error.Bail;
    const best_slot = self.next_local;
    const cur_slot = self.next_local + 1;
    try prog.op(.{ .store_local = best_slot });
    for (cands[1..n_cands]) |cand| {
        try prog.sub(cand, any_int_kind, any_int_kind);
        try prog.op(.{ .store_local = cur_slot });
        try prog.op(.{ .load_local = cur_slot });
        try prog.op(.{ .load_local = best_slot });
        try prog.op(.{ .int_cmp = if (want_min) .lt else .gt });
        try prog.jump(0, .if_false);
        try prog.op(.{ .load_local = cur_slot });
        try prog.op(.{ .store_local = best_slot });
        try prog.patch(0);
    }
    try prog.op(.{ .load_local = best_slot });
    try prog.add(.{ .set_kind = any_int_kind });
    try prog.free_locals(self.binds.items.len, best_slot);
    assert(n_cands <= cands.len);
    try self.push_prog(work, &prog);
    self.next_local += 2;
    return true;
}

pub fn collect_minmax_cands(
    self: *ExtCompiler,
    set_t: lower_types.Term,
    out: *[32]lower_types.Term,
) lower_types.Err!?usize {
    assert(set_t.node < self.ctx.node_count());
    assert(out.len == 32);
    const sn = self.ctx.expr(set_t);
    if (sn == .op and sn.op.kind == .set_enum) {
        if (sn.op.args.len == 0 or sn.op.args.len > out.len) return null;
        for (sn.op.args, 0..) |it, i| out[i] = set_t.with(it);
        return sn.op.args.len;
    }
    if (sn == .set_map) {
        if (sn.set_map.bound.set_node == none) return null;
        const elems = (try self.resolve_const_set_elems(
            set_t.with(sn.set_map.bound.set_node),
            32,
        )) orelse return null;
        if (elems.len == 0 or elems.len > out.len) return null;
        for (elems, 0..) |el, i| {
            const bt = try self.ctx.bind_bound(set_t, sn.set_map.bound, el);
            out[i] = bt.with(sn.set_map.elem);
        }
        return elems.len;
    }
    return null;
}

pub fn match_minmax_cmp(
    self: *ExtCompiler,
    t: lower_types.Term,
    bound: lower_types.CoreBound,
    body: ExprId,
    set_t: lower_types.Term,
) lower_types.Err!?bool {
    assert(body < self.ctx.node_count());
    const body_t = t.with(body);
    const bn = self.ctx.expr(body_t);
    if (bn != .quant or !bn.quant.is_forall) return null;
    const qb = bn.quant.bound;
    if (bound.set_node == none or qb.set_node == none or bound.sym == qb.sym) return null;
    const qbn = self.ctx.expr(body_t.with(bn.quant.body));
    if (qbn != .op or (qbn.op.kind != .le and qbn.op.kind != .ge)) return null;
    if (qbn.op.args.len != 2) return null;
    if (try expr_mentions_syms(self.ctx, qb.set_node, &.{bound.sym})) return null;
    const l0 = self.ctx.expr(body_t.with(qbn.op.args[0]));
    const r0 = self.ctx.expr(body_t.with(qbn.op.args[1]));
    const x_is_lhs = l0 == .local_ref and l0.local_ref == bound.sym;
    const x_is_rhs = r0 == .local_ref and r0.local_ref == bound.sym;
    if (!x_is_lhs and !x_is_rhs) return null;
    const other_node = if (x_is_lhs) qbn.op.args[1] else qbn.op.args[0];
    const other_e = self.ctx.expr(body_t.with(other_node));
    var matched = other_e == .local_ref and other_e.local_ref == qb.sym;
    if (matched) {
        const qset_t = try self.ctx.expand(body_t.with(qb.set_node));
        matched = try minmax_sets_match(self, set_t, qset_t);
    } else {
        matched = try self.match_range_minmax_other(
            set_t,
            body_t,
            qb,
            other_node,
            bound.sym,
            qb.sym,
        );
    }
    if (!matched) return null;
    const is_min = (qbn.op.kind == .le and x_is_lhs) or (qbn.op.kind == .ge and x_is_rhs);
    assert(x_is_lhs != x_is_rhs);
    return is_min;
}

fn minmax_sets_match(
    self: *ExtCompiler,
    set_t: lower_types.Term,
    qset_t: lower_types.Term,
) lower_types.Err!bool {
    assert(set_t.node < self.ctx.node_count());
    assert(qset_t.node < self.ctx.node_count());
    if (set_t.node == qset_t.node and set_t.env == qset_t.env) return true;
    const sv = (try self.ctx.eval_const(set_t)) orelse return false;
    const qv = (try self.ctx.eval_const(qset_t)) orelse return false;
    return self.ctx.same(sv, qv);
}

pub fn match_range_minmax_other(
    self: *ExtCompiler,
    set_t: lower_types.Term,
    body_t: lower_types.Term,
    qb: lower_types.CoreBound,
    other_node: ExprId,
    x_sym: SymId,
    y_sym: SymId,
) lower_types.Err!bool {
    assert(other_node < self.ctx.node_count());
    const sn = self.ctx.expr(set_t);
    if (sn != .set_map) return false;
    const mb = sn.set_map.bound;
    if (mb.set_node == none or qb.set_node == none) return false;
    const m_elems = (try self.resolve_const_set_elems(
        set_t.with(mb.set_node),
        32,
    )) orelse return false;
    const q_elems = (try self.resolve_const_set_elems(
        body_t.with(qb.set_node),
        32,
    )) orelse return false;
    if (m_elems.len != q_elems.len) return false;
    for (m_elems) |el| if ((try self.ctx.find_val(q_elems, el)) == null) return false;
    const me = self.ctx.expr(set_t.with(sn.set_map.elem));
    const oe = self.ctx.expr(body_t.with(other_node));
    if (me != .fcn_apply or oe != .fcn_apply) return false;
    if (me.fcn_apply.args.len != 1 or oe.fcn_apply.args.len != 1) return false;
    const ma = self.ctx.expr(set_t.with(me.fcn_apply.args[0]));
    const oa = self.ctx.expr(body_t.with(oe.fcn_apply.args[0]));
    if (ma != .local_ref or ma.local_ref != mb.sym) return false;
    if (oa != .local_ref or oa.local_ref != qb.sym) return false;
    if (try expr_mentions_syms(self.ctx, me.fcn_apply.fcn, &.{mb.sym})) return false;
    if (try expr_mentions_syms(self.ctx, oe.fcn_apply.fcn, &.{ x_sym, y_sym })) return false;
    const mpl = (try self.resolve_place(set_t.with(me.fcn_apply.fcn))) orelse return false;
    const opl = (try self.resolve_place(body_t.with(oe.fcn_apply.fcn))) orelse return false;
    assert(mpl.dom < self.pool.nodes.items.len);
    return mpl.dom == opl.dom and mpl.off == opl.off and mpl.source == opl.source;
}

test {
    _ = tailrec_mod;
    _ = opt_expr_mod;
}
