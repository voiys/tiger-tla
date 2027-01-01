//! Point equality, narrow membership and set-inclusion proofs for `ExtCompiler`.

const std = @import("std");
const assert = std.debug.assert;
const ExprWork = std.ArrayList(lower_types.ExprTask);
const core_ir = @import("core_ir.zig");
const intern = @import("intern.zig");
const none = intern.invalid_id;
const ExprId = core_ir.ExprId;
const ctx_mod = @import("gpu_lower_ctx.zig");
const DomSetPair = ctx_mod.DomSetPair;
const dompool_mod = @import("gpu_lower_dompool.zig");
const range_of_ints = dompool_mod.range_of_ints;
const gpu_ir = @import("gpu_ir.zig");
const GpuOp = gpu_ir.GpuOp;
const ir = @import("bitpack_ir.zig");
const layout_mod = @import("gpu_lower_layout.zig");
const any_int_kind = layout_mod.any_int_kind;
const branch_eval_hint = layout_mod.branch_eval_hint;
const val_kind_card = layout_mod.val_kind_card;
const lower = @import("gpu_lower.zig");
const ExtCompiler = lower.ExtCompiler;
const max_items = lower.max_items;
const lower_types = @import("gpu_lower_types.zig");
const bitset_mod = @import("gpu_lower_bitset.zig");
const value = @import("value.zig");
const Id = value.ValueId;

fn try_step_point_eq_fast(
    self: *ExtCompiler,
    pair: lower_types.PointEqPair,
) lower_types.Err!bool {
    assert(self.tape_start <= self.ops.items.len);
    assert(pair.lhs.node < self.ctx.node_count());
    if (pair.lhs_pl != null and pair.rhs_pl != null) {
        const lpl = pair.lhs_pl.?;
        const rpl = pair.rhs_pl.?;
        if (try self.dom_exact_equal(lpl.dom, rpl.dom)) {
            const ld = self.pool.nodes.items[lpl.dom];
            try self.emit_word_chunks_eq(
                lpl.off,
                lpl.source,
                rpl.off,
                rpl.source,
                ld.bits,
                false,
            );
            return true;
        }
    }
    if (pair.lhs_pl == null and pair.rhs_pl == null and
        pair.lhs_at == null and pair.rhs_at == null)
    {
        return bitset_mod.try_compile_bit_items_eq(
            self,
            pair.lhs,
            pair.lhs_prime,
            pair.rhs,
            pair.rhs_prime,
        );
    }
    return false;
}

pub fn step_point_eq(
    self: *ExtCompiler,
    work: *ExprWork,
    st: *lower_types.PointEqState,
    last_kind: *lower_types.ValKind,
) lower_types.Err!void {
    assert(st.idx <= st.pairs.len);
    assert(self.tape_start <= self.ops.items.len);
    if (st.idx == st.pairs.len) {
        try self.emit(.{ .push = @intFromBool(!st.neg) });
        if (st.exits.items.len > 0) {
            const end_j = try self.emit_jump(.{ .jump = 0 });
            self.patch_all(st.exits.items);
            try self.emit(.{ .push = @intFromBool(st.neg) });
            self.patch_jump(end_j);
        }
        last_kind.* = .boolean;
        return;
    }
    const pair = st.pairs[st.idx];
    st.idx += 1;
    try work.append(self.ctx.gpa, .{ .point_eq_check = st });
    if (try try_step_point_eq_fast(self, pair)) {
        last_kind.* = .boolean;
        return;
    }
    try work.append(self.ctx.gpa, .{ .point_eq_rhs = .{
        .st = st,
        .rhs = pair.rhs,
        .rhs_prime = pair.rhs_prime,
        .rhs_pl = pair.rhs_pl,
        .rhs_at = pair.rhs_at,
    } });
    if (pair.lhs_pl) |lpl| {
        if (self.pool.scalar_field(lpl.dom, lpl.off, null)) |lf| {
            if (lf.width == 0 and lpl.source != .current) return error.Bail;
            try self.emit(.{ .read_field = .{ .field = lf, .source = lpl.source } });
            last_kind.* = try self.val_kind_of_dom(lpl.dom);
            return;
        }
        return error.Bail;
    }
    try work.append(self.ctx.gpa, .{ .ctx_restore = .{
        .prime_depth = self.prime_depth,
        .at_place = self.at_place,
    } });
    self.prime_depth = @intFromBool(pair.lhs_prime);
    self.at_place = pair.lhs_at;
    try work.append(self.ctx.gpa, .{ .eval = .{ .term = pair.lhs, .hint = null } });
}

pub fn step_point_eq_rhs(
    self: *ExtCompiler,
    work: *ExprWork,
    rhs: lower_types.Term,
    rhs_prime: bool,
    rhs_pl: ?lower_types.Place,
    rhs_at: ?lower_types.Place,
    last_kind: *lower_types.ValKind,
) lower_types.Err!void {
    assert(rhs.node < self.ctx.node_count());
    const h = last_kind.*;
    if (rhs_pl) |rpl| {
        const rf = self.pool.scalar_field(rpl.dom, rpl.off, null) orelse return error.Bail;
        if (rf.width == 0 and rpl.source != .current) return error.Bail;
        try self.emit(.{ .read_field = .{ .field = rf, .source = rpl.source } });
        const rk = try self.val_kind_of_dom(rpl.dom);
        try self.emit_eq_kinds(h, rk, false, last_kind);
        return;
    }
    if (try self.ctx.eval_const(rhs)) |cv| {
        try self.emit_eq_const(h, cv, false, last_kind);
        return;
    }
    try work.append(self.ctx.gpa, .{ .eq_finish = .{ .lhs_kind = h, .neg = false } });
    try work.append(self.ctx.gpa, .{ .ctx_restore = .{
        .prime_depth = self.prime_depth,
        .at_place = self.at_place,
    } });
    self.prime_depth = @intFromBool(rhs_prime);
    self.at_place = rhs_at;
    try work.append(self.ctx.gpa, .{ .eval = .{ .term = rhs, .hint = branch_eval_hint(h) } });
    last_kind.* = .boolean;
    assert(work.items.len >= 3);
}

pub fn emit_member_in_narrow_test(
    self: *ExtCompiler,
    univ: []const Id,
    last_kind: *lower_types.ValKind,
) lower_types.Err!void {
    assert(univ.len > 0);
    assert(univ.len <= 64);
    assert(self.tape_start <= self.ops.items.len);
    const p = self.ctx.pool;
    switch (last_kind.*) {
        .int => {
            for (univ) |u| {
                if (p.tag(u) != .int_v and !(p.tag(u) == .model_v and p.get(u).b == 0)) {
                    return error.Bail;
                }
            }
            if (range_of_ints(p, univ)) |r| {
                try self.emit(.{ .set_bit_test = r });
            } else if (val_kind_card(last_kind.*) != null) {
                try self.emit_coerce_to_enum(last_kind.*, univ);
                try self.emit(.{ .set_bit_test = .{ .lo = 0, .hi = @intCast(univ.len - 1) } });
            } else {
                return error.Bail;
            }
        },
        .boolean, .enum_vals => {
            try self.emit_coerce_to_enum(last_kind.*, univ);
            try self.emit(.{ .set_bit_test = .{ .lo = 0, .hi = @intCast(univ.len - 1) } });
        },
        .narrow_set => return error.Bail,
    }
    last_kind.* = .boolean;
}

pub fn step_member_in_narrow(
    self: *ExtCompiler,
    work: *ExprWork,
    elem_t: lower_types.Term,
    last_kind: *lower_types.ValKind,
) lower_types.Err!void {
    assert(elem_t.node < self.ctx.node_count());
    if (last_kind.* != .narrow_set) return error.Bail;
    const univ = last_kind.narrow_set;
    assert(univ.len <= 64);
    if (univ.len == 0) {
        try self.emit(.drop);
        try self.emit(.{ .push = 0 });
        last_kind.* = .boolean;
        return;
    }
    if (try self.ctx.eval_const(elem_t)) |ev| {
        if (try self.ctx.find_val(univ, ev)) |idx| {
            try self.emit(.{ .push = @as(u64, 1) << @intCast(idx) });
            try self.emit(.set_inter);
            try self.emit_push_cmp(0, .ne);
        } else {
            try self.emit(.drop);
            try self.emit(.{ .push = 0 });
        }
        last_kind.* = .boolean;
        return;
    }
    try work.append(self.ctx.gpa, .{ .member_in_narrow_test = univ });
    try self.push_eval(work, elem_t, .{ .enum_vals = univ });
}

pub fn step_narrow_quant_after(
    self: *ExtCompiler,
    work: *ExprWork,
    nq: *lower_types.NarrowQuantState,
    last_kind: *lower_types.ValKind,
) lower_types.Err!void {
    assert(nq.body.node < self.ctx.node_count());
    if (last_kind.* != .narrow_set) return error.Bail;
    if (self.next_local >= 15) return error.Bail;
    nq.slot = self.next_local;
    self.next_local += 1;
    nq.items = last_kind.narrow_set;
    try self.emit(.{ .store_local = nq.slot });
    try work.append(self.ctx.gpa, .{ .narrow_quant_step = nq });
    assert(nq.items.len <= 64);
}

pub fn step_narrow_quant_item(
    self: *ExtCompiler,
    work: *ExprWork,
    nq: *lower_types.NarrowQuantState,
    last_kind: *lower_types.ValKind,
) lower_types.Err!void {
    assert(nq.idx <= nq.items.len);
    if (nq.idx == nq.items.len) {
        self.next_local -= 1;
        try self.emit_quant_finish(nq.is_forall, nq.exits.items);
        last_kind.* = .boolean;
        return;
    }
    const i = nq.idx;
    nq.idx += 1;
    try self.emit_local_bit_test(nq.slot, @as(u64, 1) << @intCast(i));
    nq.skip_jump = try self.emit_jump(.{ .jump_if_false = 0 });
    const bt = try self.ctx.bind_bound(nq.body, nq.bound, nq.items[i]);
    try work.append(self.ctx.gpa, .{ .narrow_quant_body_after = nq });
    try work.append(self.ctx.gpa, .{ .eval = .{ .term = bt, .hint = .boolean } });
    assert(nq.skip_jump != null);
}

pub fn step_narrow_quant_body_after(
    self: *ExtCompiler,
    work: *ExprWork,
    nq: *lower_types.NarrowQuantState,
    last_kind: *lower_types.ValKind,
) lower_types.Err!void {
    assert(nq.idx <= nq.items.len);
    try self.quant_body_after(nq.is_forall, &nq.exits, &nq.skip_jump, last_kind);
    try work.append(self.ctx.gpa, .{ .narrow_quant_step = nq });
    assert(nq.exits.items.len > 0);
}

pub fn compile_in_set(
    self: *ExtCompiler,
    work: *ExprWork,
    t: lower_types.Term,
    neg: bool,
    xs: []const ExprId,
    last_kind: *lower_types.ValKind,
) lower_types.Err!void {
    assert(xs.len == 2);
    const elem_t = try self.ctx.expand(t.with(xs[0]));
    const set_t = try self.ctx.expand(t.with(xs[1]));
    if (neg) try work.append(self.ctx.gpa, .{ .emit_op = .bool_not });
    if (try self.try_compile_in_seq_domain(work, elem_t, set_t, last_kind)) return;
    if (try self.ctx.eval_const(elem_t)) |ev| {
        if (try self.compile_in_set_filter(work, ev, set_t, last_kind)) return;
        if (try self.resolve_bit_set(set_t)) |items| {
            if (try self.find_bit_item(items, ev)) |it| {
                try self.emit(self.read_bit_item_op(it));
            } else {
                if (self.prime_depth > 0 or bitems_have_next(items)) return error.Bail;
                try self.emit(.{ .push = 0 });
            }
            last_kind.* = .boolean;
            return;
        }
        if (try bitset_mod.try_compile_in_bit_set_map(self, ev, set_t, last_kind)) return;
        if (try bitset_mod.try_compile_const_in_set_bin(self, ev, set_t, last_kind)) return;
    }
    if (try bitset_mod.try_compile_dyn_in_set_bin(self, work, elem_t, set_t)) return;
    if (self.prime_depth == 0) {
        if (try self.resolve_place(elem_t)) |pl| {
            if (pl.source == .current) {
                if (try self.ctx.eval_const(set_t)) |sv| {
                    if (try self.try_compile_place_in_const_set(pl, sv, last_kind)) return;
                }
            }
        }
    }
    // Dynamic narrow set membership (`elem \in set_expr` where set_expr is non-const)!
    if (try self.ctx.eval_const(set_t) == null and
        try self.resolve_const_set_elems(set_t, max_items) == null)
    {
        try work.append(self.ctx.gpa, .{ .member_in_narrow_after = .{ .elem_term = elem_t } });
        try work.append(self.ctx.gpa, .{ .eval = .{ .term = set_t, .hint = null } });
        return;
    }
    // State element in constant set (`x \in 0..5`) or static `DOMAIN f`!
    try work.append(self.ctx.gpa, .{ .member_in_set = .{ .set_term = set_t } });
    try work.append(self.ctx.gpa, .{ .eval = .{ .term = elem_t, .hint = null } });
    assert(work.items.len >= 2);
}

/// True iff every value representable by `root_dom` is guaranteed to belong to `root_set`.
/// Uses an explicit bounded worklist (zero recursion) over `(DomId, ValueId)` pairs.
pub fn dom_contained_in_const_set(
    self: *ExtCompiler,
    root_dom: lower_types.DomId,
    root_set: Id,
) lower_types.Err!bool {
    assert(root_dom < self.pool.nodes.items.len);
    assert(root_set != none);
    var stack: [64]DomSetPair = undefined;
    var sp: usize = 1;
    stack[0] = .{ .dom = root_dom, .set_v = root_set };
    var steps: u32 = 0;
    while (sp > 0) {
        steps += 1;
        if (steps > 256) return false;
        sp -= 1;
        if (!try self.step_dom_contained(stack[sp], &stack, &sp)) return false;
    }
    assert(steps > 0);
    return true;
}

pub fn step_dom_contained(
    self: *ExtCompiler,
    cur: DomSetPair,
    stack: *[64]DomSetPair,
    sp: *usize,
) lower_types.Err!bool {
    assert(cur.dom < self.pool.nodes.items.len);
    assert(cur.set_v != none);
    assert(sp.* <= stack.len);
    const p = self.ctx.pool;
    var set_v = cur.set_v;
    for (0..4) |_| {
        const ue = p.get(set_v);
        if (ue.tag == .union_set and ue.n == 1) {
            set_v = p.kid(set_v, 0);
            continue;
        }
        break;
    }
    const se = p.get(set_v);
    switch (self.pool.nodes.items[cur.dom].kind) {
        .function => |f| {
            if (se.tag != .fcn_set) return false;
            const dom_es = (try self.enumerate_or_bail(se.a, max_items)) orelse return false;
            if (dom_es.len != f.keys.len) return false;
            for (f.keys) |k| if ((try self.ctx.find_val(dom_es, k)) == null) return false;
            if (sp.* >= stack.len) return false;
            stack[sp.*] = .{ .dom = f.elem, .set_v = se.b };
            sp.* += 1;
            return true;
        },
        .record => |fs| {
            if (se.tag != .rec_set or se.n != fs.len) return false;
            for (fs) |fd| {
                var found: ?Id = null;
                for (0..se.n) |j| {
                    if (p.kid(set_v, @intCast(j)) == fd.name) {
                        found = p.kid(set_v, @intCast(se.n + j));
                        break;
                    }
                }
                const sv = found orelse return false;
                if (sp.* >= stack.len) return false;
                stack[sp.*] = .{ .dom = fd.dom, .set_v = sv };
                sp.* += 1;
            }
            return true;
        },
        .sequence => |sq| {
            if (se.tag != .seq_set or sp.* >= stack.len) return false;
            stack[sp.*] = .{ .dom = sq.elem, .set_v = se.a };
            sp.* += 1;
            return true;
        },
        .subset => |univ| {
            if (se.tag != .subset) return false;
            const u_es = (try self.enumerate_or_bail(se.a, max_items)) orelse return false;
            for (univ) |el| if ((try self.ctx.find_val(u_es, el)) == null) return false;
            return true;
        },
        else => return self.scalar_dom_contained(cur.dom, set_v),
    }
}

pub fn val_in_const_set(self: *ExtCompiler, val: Id, root_set: Id) lower_types.Err!bool {
    assert(val != none);
    assert(root_set != none);
    const p = self.ctx.pool;
    var stack: [16]Id = undefined;
    var sp: usize = 1;
    stack[0] = root_set;
    while (sp > 0) {
        sp -= 1;
        const sv = stack[sp];
        const se = p.get(sv);
        switch (se.tag) {
            .inf_int => if (p.tag(val) == .int_v) return true,
            .inf_nat => if (p.tag(val) == .int_v and p.int_of(val) >= 0) return true,
            .interval => if (p.tag(val) == .int_v) {
                const iv = p.int_of(val);
                if (iv >= se.i and iv <= p.interval_hi(sv)) return true;
            },
            .cup => {
                if (sp + 2 > stack.len) return false;
                stack[sp] = se.a;
                stack[sp + 1] = se.b;
                sp += 2;
            },
            else => {
                const es = (try self.enumerate_or_bail(sv, max_items)) orelse continue;
                if ((try self.ctx.find_val(es, val)) != null) return true;
            },
        }
    }
    assert(sp == 0);
    return false;
}

pub fn scalar_dom_contained(
    self: *ExtCompiler,
    dom: lower_types.DomId,
    set_v: Id,
) lower_types.Err!bool {
    assert(dom < self.pool.nodes.items.len);
    assert(set_v != none);
    const p = self.ctx.pool;
    const se = p.get(set_v);
    switch (self.pool.nodes.items[dom].kind) {
        .boolean => {
            const es = (try self.enumerate_or_bail(set_v, max_items)) orelse return false;
            return (try self.ctx.find_val(es, value.true_id)) != null and
                (try self.ctx.find_val(es, value.false_id)) != null;
        },
        .integer => |r| {
            if (se.tag == .inf_int) return true;
            if (se.tag == .inf_nat) return r.lo >= 0;
            const es = (try self.enumerate_or_bail(set_v, max_items)) orelse return false;
            if (range_of_ints(p, es)) |iv_r| return r.lo >= iv_r.lo and r.hi <= iv_r.hi;
            var iv: i64 = r.lo;
            while (iv <= r.hi) : (iv += 1) {
                const vid = try self.ctx.mk_int(iv);
                if ((try self.ctx.find_val(es, vid)) == null) return false;
            }
            return true;
        },
        .enumeration => |vals| {
            for (vals) |v| if (!try self.val_in_const_set(v, set_v)) return false;
            return true;
        },
        else => return false,
    }
}

pub fn try_compile_place_in_const_set(
    self: *ExtCompiler,
    pl: lower_types.Place,
    sv: Id,
    last_kind: *lower_types.ValKind,
) lower_types.Err!bool {
    assert(pl.dom < self.pool.nodes.items.len);
    assert(sv != none);
    const dnode = self.pool.nodes.items[pl.dom];
    if (dnode.kind != .function and dnode.kind != .record and
        dnode.kind != .subset and dnode.kind != .sequence)
    {
        return false;
    }
    if (try self.dom_contained_in_const_set(pl.dom, sv)) {
        try self.emit(.{ .push = 1 });
        last_kind.* = .boolean;
        return true;
    }
    return false;
}

pub fn step_set_bin(
    self: *ExtCompiler,
    work: *ExprWork,
    rhs: lower_types.Term,
    op: GpuOp,
    last_kind: *lower_types.ValKind,
) lower_types.Err!void {
    assert(rhs.node < self.ctx.node_count());
    if (last_kind.* != .narrow_set) return error.Bail;
    if (try self.ctx.eval_const(rhs)) |rv| {
        const re = try self.ctx.enumerate_set(rv, 64);
        var univ: std.ArrayList(Id) = .empty;
        try univ.appendSlice(self.ctx.gpa, last_kind.narrow_set);
        var rmask: u64 = 0;
        for (re) |el| {
            if (try self.ctx.find_val(univ.items, el)) |pos| {
                rmask |= @as(u64, 1) << @intCast(pos);
            } else if (op == .set_union or op == .set_subseteq) {
                if (univ.items.len >= 64) return error.Bail;
                const pos = univ.items.len;
                try univ.append(self.ctx.gpa, el);
                rmask |= @as(u64, 1) << @intCast(pos);
            }
        }
        try self.emit(.{ .push = rmask });
        try self.emit(op);
        last_kind.* = if (op == .set_subseteq) .boolean else .{ .narrow_set = univ.items };
        return;
    }
    const h = last_kind.*;
    try work.append(self.ctx.gpa, .{ .emit_op = op });
    try work.append(self.ctx.gpa, .{ .coerce = h });
    try work.append(self.ctx.gpa, .{ .eval = .{ .term = rhs, .hint = h } });
    assert(work.items.len >= 3);
}

fn bitems_have_next(items: []const lower_types.BitItem) bool {
    for (items) |bi| if (bi.source != .current) return true;
    return false;
}

pub fn try_compile_const_subseteq_bitset(
    self: *ExtCompiler,
    lhs: lower_types.Term,
    rhs: lower_types.Term,
    last_kind: *lower_types.ValKind,
) lower_types.Err!bool {
    assert(lhs.node < self.ctx.node_count());
    const lv = (try self.ctx.eval_const(lhs)) orelse return false;
    const bitems = (try self.resolve_bit_set(rhs)) orelse return false;
    const any_next = self.prime_depth > 0 or bitems_have_next(bitems);
    const elems = try self.ctx.enumerate_set(lv, max_items);
    if (elems.len == 0) {
        if (any_next) return error.Bail;
        try self.emit(.{ .push = 1 });
        last_kind.* = .boolean;
        return true;
    }
    var first = true;
    for (elems) |el| {
        const bi = (try self.find_bit_item(bitems, el)) orelse {
            if (any_next) return error.Bail;
            if (!first) try self.emit(.drop);
            try self.emit(.{ .push = 0 });
            last_kind.* = .boolean;
            return true;
        };
        try self.emit(self.read_bit_item_op(bi));
        if (!first) try self.emit(.set_inter);
        first = false;
    }
    last_kind.* = .boolean;
    assert(!first);
    return true;
}

pub fn try_compile_in_seq_domain(
    self: *ExtCompiler,
    work: *ExprWork,
    elem_t: lower_types.Term,
    set_t: lower_types.Term,
    last_kind: *lower_types.ValKind,
) lower_types.Err!bool {
    assert(elem_t.node < self.ctx.node_count());
    assert(set_t.node < self.ctx.node_count());
    const sn = self.ctx.expr(set_t);
    if (sn != .op or sn.op.kind != .domain) return false;
    const dxs = sn.op.args;
    if (dxs.len != 1) return false;
    const pl = (try self.resolve_place(set_t.with(dxs[0]))) orelse return false;
    if (self.pool.nodes.items[pl.dom].kind != .sequence) return false;
    const lid = self.tables.find_seq(pl.off) orelse return false;
    if (try self.ctx.eval_const(elem_t)) |ev| {
        if (self.ctx.pool.tag(ev) != .int_v) {
            try self.emit(.{ .seq_len = .{ .layout = lid, .source = pl.source } });
            try self.emit(.{ .push = 0 });
            try self.emit(.eq);
            try self.emit_bail_unless();
            try self.emit(.{ .push = 0 });
            last_kind.* = .boolean;
            return true;
        }
        const kv = self.ctx.pool.int_of(ev);
        if (kv < 1 or kv > 64) {
            try self.emit(.{ .push = 0 });
        } else {
            try self.emit(.{ .seq_len = .{ .layout = lid, .source = pl.source } });
            try self.emit_push_cmp(ir.int_value(@intCast(kv)), .ge);
        }
        last_kind.* = .boolean;
        return true;
    }
    if (self.next_local >= 15) return error.Bail;
    const slot = self.next_local;
    var prog = try self.new_prog();
    try prog.sub(elem_t, any_int_kind, any_int_kind);
    try prog.op(.{ .store_local = slot });
    try prog.op(.{ .load_local = slot });
    try prog.op(.{ .push = ir.int_value(1) });
    try prog.op(.{ .int_cmp = .ge });
    try prog.jump(0, .if_false);
    try prog.op(.{ .load_local = slot });
    try prog.op(.{ .seq_len = .{ .layout = lid, .source = pl.source } });
    try prog.op(.{ .int_cmp = .le });
    try prog.add(.{ .lbl_else_push = .{ .at = prog.ref(0), .val = 0 } });
    try prog.add(.{ .set_kind = .boolean });
    try prog.free_locals(self.binds.items.len, slot);
    try self.push_prog(work, &prog);
    self.next_local = slot + 1;
    last_kind.* = .boolean;
    return true;
}

pub fn compile_in_set_filter(
    self: *ExtCompiler,
    work: *ExprWork,
    ev: Id,
    set_t: lower_types.Term,
    last_kind: *lower_types.ValKind,
) lower_types.Err!bool {
    assert(ev != none);
    const sn = self.ctx.expr(set_t);
    if (sn != .set_filter) return false;
    const sf = sn.set_filter;
    if (sf.bound.set_node == none) return false;
    const base_t = set_t.with(sf.bound.set_node);
    const bitems = (try self.resolve_bit_set(base_t)) orelse return false;
    const any_next = self.prime_depth > 0 or bitems_have_next(bitems);
    const it = (try self.find_bit_item(bitems, ev)) orelse {
        if (any_next) return error.Bail;
        try self.emit(.{ .push = 0 });
        last_kind.* = .boolean;
        return true;
    };
    const bit = it.bit_off;
    try self.emit(self.read_bit_item_op(it));
    var prog = try self.new_prog();
    try prog.lbls.l[0].append(self.ctx.gpa, try self.emit_jump(.{ .jump_if_false = 0 }));
    const bt = try self.ctx.bind_bound(set_t, sf.bound, ev);
    try prog.sub(bt.with(sf.pred), .boolean, .boolean);
    try prog.add(.{ .lbl_else_push = .{ .at = prog.ref(0), .val = 0 } });
    try prog.add(.{ .set_kind = .boolean });
    try self.push_prog(work, &prog);
    last_kind.* = .boolean;
    assert(bit < 512);
    return true;
}

pub fn finish_member_in_set(
    self: *ExtCompiler,
    work: *ExprWork,
    set_t: lower_types.Term,
    last_kind: *lower_types.ValKind,
) lower_types.Err!void {
    assert(set_t.node < self.ctx.node_count());
    assert(set_t.env < self.ctx.cell_count());
    _ = work;
    if (try self.ctx.eval_const(set_t)) |sv| {
        const stag = self.ctx.pool.tag(sv);
        if (stag == .inf_int and last_kind.* == .int) {
            try self.emit(.drop);
            try self.emit(.{ .push = 1 });
            last_kind.* = .boolean;
            return;
        }
        if (stag == .inf_nat and last_kind.* == .int) {
            if (last_kind.int.lo >= 0) {
                try self.emit(.drop);
                try self.emit(.{ .push = 1 });
            } else {
                try self.emit_push_cmp(0, .ge);
            }
            last_kind.* = .boolean;
            return;
        }
        const elems = try self.ctx.enumerate_set(sv, max_items);
        try self.emit_member_in_elems(elems, last_kind);
        return;
    }
    if (try self.resolve_const_set_elems(set_t, max_items)) |elems| {
        try self.emit_member_in_elems(elems, last_kind);
        return;
    }
    return error.Bail;
}
