//! Membership emission, function application, CASE, `Len` and min/max matching for `ExtCompiler`.

const std = @import("std");
const assert = std.debug.assert;
const ExprWork = std.ArrayList(ExprTask);
const ast = @import("ast.zig");
const none = ast.invalid_id;
const expr_mentions_any = @import("general_ir_match.zig").expr_mentions_any;
const dompool_mod = @import("gpu_lower_dompool.zig");
const map_eval_err = dompool_mod.map_eval_err;
const range_of_ints = dompool_mod.range_of_ints;
const ir = @import("bitpack_ir.zig");
const layout_mod = @import("gpu_lower_layout.zig");
const any_int_kind = layout_mod.any_int_kind;
const branch_eval_hint = layout_mod.branch_eval_hint;
const choose_branch_hint = layout_mod.choose_branch_hint;
const lower = @import("gpu_lower.zig");
const ExtCompiler = lower.ExtCompiler;
const max_items = lower.max_items;
const lower_types = @import("gpu_lower_types.zig");
const CaseState = lower_types.CaseState;
const Err = lower_types.Err;
const ExprTask = lower_types.ExprTask;
const RecFieldDom = lower_types.RecFieldDom;
const Term = lower_types.Term;
const ValKind = lower_types.ValKind;
const rules = @import("gpu_lower_rules.zig");
const value = @import("value.zig");
const Id = value.ValueId;

pub fn member_elem_code(self: *ExtCompiler, el: Id, kind: ValKind) Err!?u64 {
    assert(el != none);
    assert(@sizeOf(ValKind) <= 32);
    const p = &self.ctx.env.pool;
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

pub fn emit_member_in_elems(self: *ExtCompiler, elems: []const Id, last_kind: *ValKind) Err!void {
    assert(elems.len <= max_items);
    if (last_kind.* == .int) {
        if (range_of_ints(&self.ctx.env.pool, elems)) |r| {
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
    t: Term,
    ap: @FieldType(ast.Expr, "apply"),
    hint: ?ValKind,
    last_kind: *ValKind,
) Err!void {
    const xs = self.ctx.args(ap.args);
    assert(self.ctx.str(ap.op_name).len > 0);
    if (ap.module_alias == none) {
        if (xs.len == 1 and try self.ctx.is_builtin_named(t, ap, "Len")) {
            try self.compile_len_apply(t.with(xs[0]), last_kind);
            return;
        }
        if (xs.len == 1 and try self.ctx.is_builtin_named(t, ap, "Head")) {
            const pl = (try self.resolve_place(t.with(xs[0]))) orelse return error.Bail;
            const lid = self.tables.find_seq(pl.off) orelse return error.Bail;
            const seq_dom = self.pool.nodes.items[pl.dom].kind.sequence;
            try self.emit(.{ .seq_head = .{ .layout = lid, .source = pl.source } });
            last_kind.* = try self.val_kind_of_dom(seq_dom.elem);
            return;
        }
        if (xs.len == 1 and try self.ctx.is_builtin_named(t, ap, "Cardinality")) {
            try work.append(self.ctx.gpa, .{ .emit_op = .set_card });
            const ev: ExprTask = .{ .eval = .{ .term = t.with(xs[0]), .hint = null } };
            try work.append(self.ctx.gpa, ev);
            last_kind.* = .{ .int = .{ .lo = 0, .hi = 64 } };
            return;
        }
        if (xs.len == 4 and try self.ctx.is_builtin_named(t, ap, "FoldFunctionOnSet")) {
            return self.compile_fold_fcn_on_set(work, t, xs, last_kind);
        }
        if (xs.len == 2 and try rules.try_sum_pop_count(self, t, last_kind)) return;
    }
    // Finite-subset recursive operator fold (e.g. `Maximum(S)` over small universe).
    if (xs.len == 1) {
        const res = self.ctx.env.resolve_ref(
            ap.op_name,
            ap.module_alias,
            t.env,
            xs,
        ) catch |err| return map_eval_err(err);
        if (res.kind == .sym and res.sym.kind == .def) {
            try work.append(self.ctx.gpa, .{ .fold_lut = .{
                .def_id = res.sym.id,
                .def_scope = res.scope,
            } });
            const ev: ExprTask = .{ .eval = .{ .term = t.with(xs[0]), .hint = null } };
            try work.append(self.ctx.gpa, ev);
            assert(work.items.len >= 2);
            return;
        }
    }
    _ = hint;
    return error.Bail;
}

pub fn compile_field_access(
    self: *ExtCompiler,
    work: *ExprWork,
    t: Term,
    fa: @FieldType(ast.Expr, "field_access"),
    hint: ?ValKind,
    last_kind: *ValKind,
) Err!void {
    assert(fa.rec < self.ctx.store.nodes.items.len);
    const rec_t = try self.ctx.expand(t.with(fa.rec));
    const rn = self.ctx.expr(rec_t);
    if (rn == .choose) {
        try self.compile_choose_node(work, rec_t, rn.choose, fa.field, hint, last_kind);
        return;
    }
    if (rn == .fcn_apply) {
        if (try self.try_compile_fcn_rec_field(work, rec_t, rn.fcn_apply, fa.field)) {
            return;
        }
    }
    try work.append(self.ctx.gpa, .{ .field_proj = fa.field });
    try work.append(self.ctx.gpa, .{ .eval = .{ .term = rec_t, .hint = null } });
    assert(work.items.len >= 2);
}

pub fn try_compile_fcn_rec_field(
    self: *ExtCompiler,
    work: *ExprWork,
    t: Term,
    fa: @FieldType(ast.Expr, "fcn_apply"),
    fname: ast.StrId,
) Err!bool {
    assert(fname < self.ctx.env.strings.count());
    const fargs = self.ctx.args(fa.args);
    if (fargs.len != 1) return false;
    const pl = (try self.resolve_place(t.with(fa.fcn))) orelse return false;
    const dnode = self.pool.nodes.items[pl.dom];
    if (dnode.kind != .function) return false;
    const fdom = dnode.kind.function;
    const enode = self.pool.nodes.items[fdom.elem];
    if (enode.kind != .record) return false;
    var found: ?RecFieldDom = null;
    for (enode.kind.record) |rf| if (rf.name == fname) {
        found = rf;
        break;
    };
    const rf = found orelse return error.Bail;
    const sf = self.pool.scalar_field(rf.dom, pl.off + rf.rel_off, null) orelse return false;
    if (sf.width == 0 and (pl.source != .current or self.prime_depth > 0)) return error.Bail;
    const reg = try self.tables.register_fcn_layout(
        self.ctx.gpa,
        &self.ctx.env.pool,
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
    t: Term,
    ch: @FieldType(ast.Expr, "choose"),
    hint: ?ValKind,
    last_kind: *ValKind,
) Err!void {
    assert(ch.body < self.ctx.store.nodes.items.len);
    assert(t.env < self.ctx.env.cells.items.len);
    if (try self.try_compile_minmax_choose(work, t, ch, last_kind)) return;
    try self.compile_choose_node(work, t, ch, null, hint, last_kind);
}

pub fn compile_case_expr(
    self: *ExtCompiler,
    work: *ExprWork,
    t: Term,
    ce: @FieldType(ast.Expr, "case_expr"),
    hint: ?ValKind,
) Err!void {
    const arms = self.ctx.arms(ce.arms);
    assert(arms.len > 0);
    const inferred = try self.infer_case_hint(t, arms, ce.other);
    const eff_hint = choose_branch_hint(hint, inferred);
    const cs = try self.ctx.gpa.create(CaseState);
    cs.* = .{ .term = t, .arms = arms, .other = ce.other, .hint = eff_hint };
    try work.append(self.ctx.gpa, .{ .case_step = cs });
    assert(work.items.len > 0);
}

pub fn infer_case_hint(
    self: *ExtCompiler,
    t: Term,
    arms: []const ast.CaseArm,
    other: ast.NodeId,
) Err!?ValKind {
    assert(arms.len > 0);
    var consts: std.ArrayList(Id) = .empty;
    defer consts.deinit(self.ctx.gpa);
    var dyn_kind: ?ValKind = null;
    var dyn_conflict = false;
    for (arms) |arm| {
        const bt = t.with(arm.body);
        if (try self.ctx.eval_const(bt)) |cv| {
            try consts.append(self.ctx.gpa, cv);
        } else if (try self.peek_kind_or_null(bt)) |pk| {
            try self.accum_hint_kind(&dyn_kind, &dyn_conflict, pk);
        }
    }
    if (other != none) {
        const ot = t.with(other);
        if (try self.ctx.eval_const(ot)) |cv| {
            try consts.append(self.ctx.gpa, cv);
        } else if (try self.peek_kind_or_null(ot)) |pk| {
            try self.accum_hint_kind(&dyn_kind, &dyn_conflict, pk);
        }
    }
    assert(consts.items.len <= arms.len + 1);
    if (dyn_conflict) return null;
    return self.finalize_inferred_hint(dyn_kind, consts.items);
}

pub fn step_expr_case(
    self: *ExtCompiler,
    work: *ExprWork,
    cs: *CaseState,
    last_kind: *ValKind,
) Err!void {
    assert(cs.idx <= cs.arms.len);
    while (cs.idx < cs.arms.len) {
        const arm = cs.arms[cs.idx];
        cs.idx += 1;
        if (try self.eval_static_filter(cs.term.with(arm.guard))) |cv| {
            if (!cv) continue;
            try work.append(self.ctx.gpa, .{ .case_after_tail = cs });
            const h = branch_eval_hint(cs.out_kind orelse cs.hint);
            try self.push_eval(work, cs.term.with(arm.body), h);
            return;
        }
        try work.append(self.ctx.gpa, .{ .case_after_guard = cs });
        try self.push_eval(work, cs.term.with(arm.guard), .boolean);
        return;
    }
    if (cs.other != none) {
        try work.append(self.ctx.gpa, .{ .case_after_tail = cs });
        const h = branch_eval_hint(cs.out_kind orelse cs.hint);
        try self.push_eval(work, cs.term.with(cs.other), h);
        return;
    }
    try self.emit(.bail);
    self.patch_all(cs.end_jumps.items);
    last_kind.* = cs.out_kind orelse cs.hint orelse any_int_kind;
    assert(cs.idx == cs.arms.len);
}

pub fn compile_len_apply(self: *ExtCompiler, raw_arg: Term, last_kind: *ValKind) Err!void {
    assert(raw_arg.node < self.ctx.store.nodes.items.len);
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
            const p = &self.ctx.env.pool;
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
        const k: i32 = @intCast(self.ctx.args(n.op.args).len);
        try self.emit(.{ .push = ir.int_value(k) });
        last_kind.* = .{ .int = .{ .lo = k, .hi = k } };
        return;
    }
    if (n == .apply and n.apply.module_alias == none) {
        const ax = self.ctx.args(n.apply.args);
        if (ax.len == 2 and try self.ctx.is_builtin_named(arg, n.apply, "Append")) {
            const pl = (try self.resolve_place(arg.with(ax[0]))) orelse return error.Bail;
            const lid = self.tables.find_seq(pl.off) orelse return error.Bail;
            try self.emit(.{ .seq_len = .{ .layout = lid, .source = pl.source } });
            try self.emit(.{ .push = 1 });
            try self.emit(.int_add);
            last_kind.* = any_int_kind;
            return;
        }
        if (ax.len == 1 and try self.ctx.is_builtin_named(arg, n.apply, "Tail")) {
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
    assert(arg.env < self.ctx.env.cells.items.len);
    return error.Bail;
}

pub fn try_compile_minmax_choose(
    self: *ExtCompiler,
    work: *ExprWork,
    t: Term,
    ch: @FieldType(ast.Expr, "choose"),
    last_kind: *ValKind,
) Err!bool {
    assert(ch.body < self.ctx.store.nodes.items.len);
    if (ch.bound.is_tuple or ch.bound.set_node == none) return false;
    const set_t = try self.ctx.expand(t.with(ch.bound.set_node));
    var cands: [32]Term = undefined;
    const n_cands = (try self.collect_minmax_cands(set_t, &cands)) orelse return false;
    const want_min = (try self.match_minmax_cmp(t, ch, set_t)) orelse return false;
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

pub fn collect_minmax_cands(self: *ExtCompiler, set_t: Term, out: *[32]Term) Err!?usize {
    assert(set_t.node < self.ctx.store.nodes.items.len);
    assert(out.len == 32);
    const sn = self.ctx.expr(set_t);
    if (sn == .op and sn.op.kind == .set_enum) {
        const items = self.ctx.args(sn.op.args);
        if (items.len == 0 or items.len > out.len) return null;
        for (items, 0..) |it, i| out[i] = set_t.with(it);
        return items.len;
    }
    if (sn == .set_map) {
        const bs = self.ctx.bounds(sn.set_map.bounds);
        if (bs.len != 1 or bs[0].set_node == none) return null;
        const elems = (try self.resolve_const_set_elems(
            set_t.with(bs[0].set_node),
            32,
        )) orelse return null;
        if (elems.len == 0 or elems.len > out.len) return null;
        for (elems, 0..) |el, i| {
            const bt = try self.ctx.bind_bound(set_t, bs[0], el);
            out[i] = bt.with(sn.set_map.elem);
        }
        return elems.len;
    }
    return null;
}

pub fn match_minmax_cmp(
    self: *ExtCompiler,
    t: Term,
    ch: @FieldType(ast.Expr, "choose"),
    set_t: Term,
) Err!?bool {
    assert(ch.body < self.ctx.store.nodes.items.len);
    const body_t = try self.ctx.strip_labels(t.with(ch.body));
    assert(body_t.env == t.env);
    const bn = self.ctx.expr(body_t);
    if (bn != .quant or !bn.quant.is_forall) return null;
    const qbs = self.ctx.bounds(bn.quant.bounds);
    if (qbs.len != 1 or qbs[0].is_tuple or qbs[0].names.len != 1) return null;
    if (ch.bound.set_node == none or qbs[0].set_node == none) return null;
    const qbn = self.ctx.expr(body_t.with(bn.quant.body));
    if (qbn != .op or (qbn.op.kind != .le and qbn.op.kind != .ge)) return null;
    const cxs = self.ctx.args(qbn.op.args);
    if (cxs.len != 2) return null;
    const xns = ast.AstStore.get_slice(ast.StrId, &self.ctx.store.str_ids, ch.bound.names);
    const yns = ast.AstStore.get_slice(ast.StrId, &self.ctx.store.str_ids, qbs[0].names);
    if (xns.len != 1 or yns.len != 1 or xns[0] == yns[0]) return null;
    if (expr_mentions_any(self.ctx.env, qbs[0].set_node, &.{xns[0]})) return null;
    const l0 = self.ctx.expr(body_t.with(cxs[0]));
    const r0 = self.ctx.expr(body_t.with(cxs[1]));
    const x_is_lhs = l0 == .ident and l0.ident.module_alias == none and l0.ident.name == xns[0];
    const x_is_rhs = r0 == .ident and r0.ident.module_alias == none and r0.ident.name == xns[0];
    if (!x_is_lhs and !x_is_rhs) return null;
    const other_node = if (x_is_lhs) cxs[1] else cxs[0];
    const other_e = self.ctx.expr(body_t.with(other_node));
    var matched = other_e == .ident and other_e.ident.module_alias == none and
        other_e.ident.name == yns[0];
    if (matched) {
        const qset_t = try self.ctx.expand(body_t.with(qbs[0].set_node));
        matched = try minmax_sets_match(self, set_t, qset_t);
    } else {
        matched = try self.match_range_minmax_other(
            set_t,
            body_t,
            qbs[0],
            other_node,
            xns[0],
            yns[0],
        );
    }
    if (!matched) return null;
    const is_min = (qbn.op.kind == .le and x_is_lhs) or (qbn.op.kind == .ge and x_is_rhs);
    assert(x_is_lhs != x_is_rhs);
    return is_min;
}

fn minmax_sets_match(self: *ExtCompiler, set_t: Term, qset_t: Term) Err!bool {
    assert(set_t.node < self.ctx.store.nodes.items.len);
    assert(qset_t.node < self.ctx.store.nodes.items.len);
    if (set_t.node == qset_t.node and set_t.env == qset_t.env) return true;
    const sv = (try self.ctx.eval_const(set_t)) orelse return false;
    const qv = (try self.ctx.eval_const(qset_t)) orelse return false;
    return self.ctx.same(sv, qv);
}

pub fn match_range_minmax_other(
    self: *ExtCompiler,
    set_t: Term,
    body_t: Term,
    qb: ast.Bound,
    other_node: ast.NodeId,
    x_name: ast.StrId,
    y_name: ast.StrId,
) Err!bool {
    assert(other_node < self.ctx.store.nodes.items.len);
    const sn = self.ctx.expr(set_t);
    if (sn != .set_map) return false;
    const mbs = self.ctx.bounds(sn.set_map.bounds);
    if (mbs.len != 1 or mbs[0].is_tuple or mbs[0].names.len != 1) return false;
    if (mbs[0].set_node == none or qb.set_node == none) return false;
    const v_name = ast.AstStore.get_slice(ast.StrId, &self.ctx.store.str_ids, mbs[0].names)[0];
    const m_elems = (try self.resolve_const_set_elems(
        set_t.with(mbs[0].set_node),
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
    const margs = self.ctx.args(me.fcn_apply.args);
    const oargs = self.ctx.args(oe.fcn_apply.args);
    if (margs.len != 1 or oargs.len != 1) return false;
    const ma = self.ctx.expr(set_t.with(margs[0]));
    const oa = self.ctx.expr(body_t.with(oargs[0]));
    if (ma != .ident or ma.ident.module_alias != none or ma.ident.name != v_name) return false;
    if (oa != .ident or oa.ident.module_alias != none or oa.ident.name != y_name) return false;
    if (expr_mentions_any(self.ctx.env, me.fcn_apply.fcn, &.{v_name})) return false;
    if (expr_mentions_any(self.ctx.env, oe.fcn_apply.fcn, &.{ x_name, y_name })) return false;
    const mpl = (try self.resolve_place(set_t.with(me.fcn_apply.fcn))) orelse return false;
    const opl = (try self.resolve_place(body_t.with(oe.fcn_apply.fcn))) orelse return false;
    assert(mpl.dom < self.pool.nodes.items.len);
    return mpl.dom == opl.dom and mpl.off == opl.off and mpl.source == opl.source;
}
