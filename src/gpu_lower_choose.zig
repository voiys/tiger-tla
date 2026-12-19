//! CHOOSE, narrow min/max and bounded quantifier lowering for `ExtCompiler`.

const std = @import("std");
const assert = std.debug.assert;
const ExprWork = std.ArrayList(ExprTask);
const ast = @import("ast.zig");
const none = ast.invalid_id;
const gpu_ir = @import("gpu_ir.zig");
const GpuOp = gpu_ir.GpuOp;
const layout_mod = @import("gpu_lower_layout.zig");
const any_int_kind = layout_mod.any_int_kind;
const extract_record_field = layout_mod.extract_record_field;
const infer_slice_val_kind = layout_mod.infer_slice_val_kind;
const lower = @import("gpu_lower.zig");
const ExtCompiler = lower.ExtCompiler;
const max_items = lower.max_items;
const max_subset_elems = lower.max_subset_elems;
const lower_types = @import("gpu_lower_types.zig");
const BitItem = lower_types.BitItem;
const BoundedQuant = lower_types.BoundedQuant;
const ChooseNarrowState = lower_types.ChooseNarrowState;
const ChooseState = lower_types.ChooseState;
const Err = lower_types.Err;
const ExprProg = lower_types.ExprProg;
const ExprTask = lower_types.ExprTask;
const JumpOp = lower_types.JumpOp;
const NarrowQuantState = lower_types.NarrowQuantState;
const QuantState = lower_types.QuantState;
const Term = lower_types.Term;
const ValKind = lower_types.ValKind;
const value = @import("value.zig");
const Id = value.ValueId;

pub fn compile_choose_node(
    self: *ExtCompiler,
    work: *ExprWork,
    t: Term,
    ch: @FieldType(ast.Expr, "choose"),
    proj_field: ?ast.StrId,
    hint: ?ValKind,
    last_kind: *ValKind,
) Err!void {
    assert(ch.body < self.ctx.store.nodes.items.len);
    const items = (try self.resolve_bit_set(t.with(ch.bound.set_node))) orelse {
        return self.compile_choose_narrow(work, t, ch, proj_field, hint);
    };
    if (items.len == 0) return error.Bail;
    const p = &self.ctx.env.pool;
    const sample = try self.ctx.gpa.alloc(Id, items.len);
    for (items, sample) |it, *dst| {
        dst.* = if (proj_field) |fnm| try extract_record_field(p, it.val, fnm) else it.val;
    }
    const out_kind = hint orelse try infer_slice_val_kind(self.ctx.gpa, p, sample);
    const cs = try self.ctx.gpa.create(ChooseState);
    cs.* = .{
        .items = items,
        .bound = ch.bound,
        .pred = t.with(ch.body),
        .proj_field = proj_field,
        .out_kind = out_kind,
    };
    last_kind.* = out_kind;
    try work.append(self.ctx.gpa, .{ .choose_item = cs });
    assert(cs.items.len == items.len);
}

pub fn match_narrow_minmax(
    self: *ExtCompiler,
    t: Term,
    ch: @FieldType(ast.Expr, "choose"),
) Err!?bool {
    assert(ch.body < self.ctx.store.nodes.items.len);
    assert(ch.bound.set_node < self.ctx.store.nodes.items.len);
    if (ch.bound.is_tuple) return null;
    const xns = ast.AstStore.get_slice(ast.StrId, &self.ctx.store.str_ids, ch.bound.names);
    if (xns.len != 1) return null;
    const body_t = try self.ctx.expand(t.with(ch.body));
    const bn = self.ctx.expr(body_t);
    if (bn != .quant or !bn.quant.is_forall) return null;
    const qbs = self.ctx.bounds(bn.quant.bounds);
    if (qbs.len != 1 or qbs[0].is_tuple or qbs[0].names.len != 1) return null;
    const set_t = try self.ctx.expand(t.with(ch.bound.set_node));
    const qset_t = try self.ctx.expand(body_t.with(qbs[0].set_node));
    if (set_t.node != qset_t.node or set_t.env != qset_t.env) return null;
    const qbn = self.ctx.expr(body_t.with(bn.quant.body));
    if (qbn != .op or (qbn.op.kind != .le and qbn.op.kind != .ge)) return null;
    const cxs = self.ctx.args(qbn.op.args);
    if (cxs.len != 2) return null;
    const yns = ast.AstStore.get_slice(ast.StrId, &self.ctx.store.str_ids, qbs[0].names);
    const l0 = self.ctx.expr(body_t.with(cxs[0]));
    const r0 = self.ctx.expr(body_t.with(cxs[1]));
    const x_lhs = l0 == .ident and l0.ident.name == xns[0] and
        r0 == .ident and r0.ident.name == yns[0];
    const x_rhs = r0 == .ident and r0.ident.name == xns[0] and
        l0 == .ident and l0.ident.name == yns[0];
    if (!x_lhs and !x_rhs) return null;
    return (qbn.op.kind == .le and x_lhs) or (qbn.op.kind == .ge and x_rhs);
}

pub fn emit_narrow_minmax_select(
    self: *ExtCompiler,
    slot: u4,
    elems: []const Id,
    out_kind: ValKind,
    want_min: bool,
) Err!bool {
    assert(elems.len > 0);
    assert(elems.len <= 64);
    assert(slot < 16);
    const p = &self.ctx.env.pool;
    var vals: [64]i64 = undefined;
    var order: [64]u8 = undefined;
    for (elems, 0..) |ev, i| {
        if (p.tag(ev) != .int_v) return false;
        vals[i] = p.get(ev).i;
        order[i] = @intCast(i);
    }
    for (1..elems.len) |i| {
        const key = order[i];
        const kv = vals[key];
        var j = i;
        while (j > 0) : (j -= 1) {
            const pv = vals[order[j - 1]];
            const swap = if (want_min) kv < pv else kv > pv;
            if (!swap) break;
            order[j] = order[j - 1];
        }
        order[j] = key;
    }
    var done_jmps: [64]u32 = undefined;
    for (order[0..elems.len], 0..) |idx, k| {
        try self.emit(.{ .load_local = slot });
        try self.emit(.{ .push = @as(u64, 1) << @intCast(idx) });
        try self.emit(.set_inter);
        try self.emit_push_cmp(0, .ne);
        const skip = try self.emit_jump(.{ .jump_if_false = 0 });
        try self.emit(.{ .push = try self.encode_const_for_kind(elems[idx], out_kind) });
        done_jmps[k] = try self.emit_jump(.{ .jump = 0 });
        self.patch_jump(skip);
    }
    try self.emit(.bail);
    self.patch_all(done_jmps[0..elems.len]);
    return true;
}

pub fn compile_choose_narrow(
    self: *ExtCompiler,
    work: *ExprWork,
    t: Term,
    ch: @FieldType(ast.Expr, "choose"),
    proj_field: ?ast.StrId,
    hint: ?ValKind,
) Err!void {
    assert(ch.body < self.ctx.store.nodes.items.len);
    assert(ch.bound.set_node < self.ctx.store.nodes.items.len);
    if (self.next_local >= 15) return error.Bail;
    const cn = try self.ctx.gpa.create(ChooseNarrowState);
    cn.* = .{ .t = t, .ch = ch, .proj_field = proj_field, .hint = hint };
    var prog = try self.new_prog();
    try prog.sub(t.with(ch.bound.set_node), null, null);
    try prog.add(.{ .choose_narrow_after = cn });
    try self.push_prog(work, &prog);
}

/// Resumes `compile_choose_narrow` once the candidate set sits on the stack.
pub fn step_choose_narrow_after(
    self: *ExtCompiler,
    work: *ExprWork,
    cn: *const ChooseNarrowState,
    last_kind: *ValKind,
) Err!void {
    assert(cn.ch.body < self.ctx.store.nodes.items.len);
    assert(cn.ch.bound.set_node < self.ctx.store.nodes.items.len);
    const set_kind = last_kind.*;
    if (set_kind != .narrow_set or set_kind.narrow_set.len == 0) return error.Bail;
    const elems = set_kind.narrow_set;
    if (elems.len > 64 or self.next_local >= 15) return error.Bail;
    const p = &self.ctx.env.pool;
    const sample = try self.ctx.gpa.alloc(Id, elems.len);
    for (elems, sample) |ev, *dst| {
        dst.* = if (cn.proj_field) |fnm| try extract_record_field(p, ev, fnm) else ev;
    }
    const out_kind = cn.hint orelse try infer_slice_val_kind(self.ctx.gpa, p, sample);
    const slot = self.next_local;
    try self.emit(.{ .store_local = slot });
    last_kind.* = out_kind;
    if (cn.proj_field == null) {
        if (try self.match_narrow_minmax(cn.t, cn.ch)) |want_min| {
            if (try self.emit_narrow_minmax_select(slot, elems, out_kind, want_min)) return;
        }
    }
    var prog = try self.new_prog();
    for (elems, sample, 0..) |ev, sv, idx| {
        try self.prog_choose_item(&prog, cn, slot, .{ ev, sv }, out_kind, idx);
    }
    try prog.op(.bail);
    try prog.patch(2);
    try prog.add(.{ .set_kind = out_kind });
    try prog.free_locals(self.binds.items.len, slot);
    try self.push_prog(work, &prog);
    self.next_local = slot + 1;
}

pub fn prog_choose_item(
    self: *ExtCompiler,
    prog: *ExprProg,
    cn: *const ChooseNarrowState,
    slot: u4,
    ev_sv: [2]Id,
    out_kind: ValKind,
    idx: usize,
) Err!void {
    assert(idx < 64);
    assert(slot < 15);
    const bt = try self.ctx.bind_bound(cn.t, cn.ch.bound, ev_sv[0]);
    const static = try self.eval_static_filter(bt.with(cn.ch.body));
    if (static) |ok| {
        if (!ok) return;
    }
    try prog.local_bit_test(slot, @as(u64, 1) << @intCast(idx));
    try prog.jump(0, .if_false);
    if (static == null) {
        try prog.sub(bt.with(cn.ch.body), .boolean, .boolean);
        try prog.jump(1, .if_false);
    }
    try prog.op(.{ .push = try self.encode_const_for_kind(ev_sv[1], out_kind) });
    try prog.jump(2, .always);
    if (static == null) try prog.patch(1);
    try prog.patch(0);
}

pub fn flatten_bounds(
    self: *ExtCompiler,
    raw: []const ast.Bound,
    max_bounds: usize,
) Err![]const ast.Bound {
    assert(raw.len > 0);
    assert(max_bounds > 0);
    var total: usize = 0;
    for (raw) |b| total += if (b.is_tuple) 1 else b.names.len;
    if (total > max_bounds) return error.Bail;
    if (total == raw.len) return raw;
    const out = try self.ctx.gpa.alloc(ast.Bound, total);
    var idx: usize = 0;
    for (raw) |b| {
        if (b.is_tuple or b.names.len == 1) {
            out[idx] = b;
            idx += 1;
        } else {
            var k: u32 = 0;
            while (k < b.names.len) : (k += 1) {
                out[idx] = .{
                    .names = .{ .start = b.names.start + k, .len = 1 },
                    .is_tuple = false,
                    .set_node = b.set_node,
                };
                idx += 1;
            }
        }
    }
    assert(idx == total);
    return out;
}

pub fn compile_quant_node(
    self: *ExtCompiler,
    work: *ExprWork,
    t: Term,
    q: @FieldType(ast.Expr, "quant"),
    last_kind: *ValKind,
) Err!void {
    const raw_bounds = self.ctx.bounds(q.bounds);
    const bounds = try self.flatten_bounds(raw_bounds, 8);
    assert(bounds.len > 0);
    if (bounds.len > 1) {
        return self.compile_multi_quant(work, t, q.is_forall, bounds, q.body, last_kind);
    }
    const b0 = bounds[0];
    const inner_body = t.with(q.body);
    if (try self.resolve_bit_set(t.with(b0.set_node))) |items| {
        return self.compile_bitset_quant(
            work,
            t,
            q.is_forall,
            b0,
            items,
            inner_body,
            last_kind,
        );
    }
    if (try self.resolve_diff_quant_set(t.with(b0.set_node))) |dq| {
        const qs = try self.ctx.gpa.create(QuantState);
        qs.* = .{
            .is_forall = q.is_forall,
            .items = dq.items,
            .bit_offs = dq.bit_offs,
            .negate_bits = true,
            .bound = b0,
            .body = inner_body,
        };
        last_kind.* = .boolean;
        try work.append(self.ctx.gpa, .{ .quant_item = qs });
        assert(qs.items.len == dq.bit_offs.len);
        return;
    }
    if (try self.resolve_const_set_elems(t.with(b0.set_node), max_items)) |elems| {
        const qs = try self.ctx.gpa.create(QuantState);
        qs.* = .{
            .is_forall = q.is_forall,
            .items = elems,
            .bit_offs = null,
            .bound = b0,
            .body = inner_body,
        };
        last_kind.* = .boolean;
        try work.append(self.ctx.gpa, .{ .quant_item = qs });
        assert(qs.items.len == elems.len);
        return;
    }
    if (try self.try_compile_seq_dom_quant(work, t, q.is_forall, b0, inner_body)) {
        last_kind.* = .boolean;
        return;
    }
    const set_exp = try self.ctx.expand(t.with(b0.set_node));
    if (self.ctx.expr(set_exp) == .set_filter) {
        return self.compile_filtered_const_quant(work, t, q.is_forall, b0, inner_body);
    }
    const nq = try self.ctx.gpa.create(NarrowQuantState);
    nq.* = .{ .is_forall = q.is_forall, .bound = b0, .body = inner_body };
    try work.append(self.ctx.gpa, .{ .narrow_quant_after = nq });
    try work.append(self.ctx.gpa, .{ .eval = .{ .term = set_exp, .hint = null } });
    last_kind.* = .boolean;
}

pub fn try_compile_seq_dom_quant(
    self: *ExtCompiler,
    work: *ExprWork,
    t: Term,
    is_forall: bool,
    b0: ast.Bound,
    body: Term,
) Err!bool {
    assert(b0.set_node < self.ctx.store.nodes.items.len);
    const set_t = try self.ctx.expand(t.with(b0.set_node));
    const sn = self.ctx.expr(set_t);
    const q: BoundedQuant = .{ .is_forall = is_forall, .b0 = b0, .body = body };
    if (sn == .op and sn.op.kind == .domain) {
        const xs = self.ctx.args(sn.op.args);
        if (xs.len != 1) return false;
        const pl = (try self.resolve_place(set_t.with(xs[0]))) orelse return false;
        const node = self.pool.nodes.items[pl.dom];
        if (node.kind != .sequence) return false;
        const lid = self.tables.find_seq(pl.off) orelse return false;
        const cap = node.kind.sequence.capacity;
        const len_op: GpuOp = .{ .seq_len = .{ .layout = lid, .source = pl.source } };
        try self.emit_bounded_int_quant(work, q, 1, cap, len_op, null);
        return true;
    }
    if (sn == .op and sn.op.kind == .dot_dot) {
        const xs = self.ctx.args(sn.op.args);
        if (xs.len != 2) return false;
        const lo_v = (try self.ctx.eval_const(set_t.with(xs[0]))) orelse return false;
        if (self.ctx.env.pool.tag(lo_v) != .int_v) return false;
        const lo = std.math.cast(i32, self.ctx.env.pool.int_of(lo_v)) orelse return false;
        const hi_t = set_t.with(xs[1]);
        const max_hi = (try self.infer_seq_hi_cap(hi_t)) orelse return false;
        if (max_hi < lo or max_hi - lo > 32) return false;
        try self.emit_bounded_int_quant(work, q, lo, max_hi, null, hi_t);
        return true;
    }
    assert(body.node < self.ctx.store.nodes.items.len);
    return false;
}

/// Upper bound of `Len(seq)` or `CHOOSE` over a literal set of such bounds, from an explicit
/// bounded stack (32 pending terms, `max_items` steps; overflow means "unknown", i.e. null).
pub fn infer_seq_hi_cap(self: *ExtCompiler, hi_raw: Term) Err!?i32 {
    assert(hi_raw.node < self.ctx.store.nodes.items.len);
    var stack: [32]Term = undefined;
    var sp: usize = 1;
    stack[0] = hi_raw;
    var cap: i32 = 0;
    var steps: u32 = 0;
    while (sp > 0) {
        sp -= 1;
        steps += 1;
        if (steps > max_items) return null;
        const leaf = (try self.seq_hi_cap_step(stack[sp], &stack, &sp)) orelse return null;
        cap = @max(cap, leaf);
    }
    assert(sp == 0);
    return if (cap > 0) cap else null;
}

/// One `infer_seq_hi_cap` node: a `Len(seq)` capacity, or 0 after queueing the candidates
/// of a `CHOOSE` over a set literal; null when the bound is unknown.
pub fn seq_hi_cap_step(self: *ExtCompiler, raw: Term, stack: *[32]Term, sp: *usize) Err!?i32 {
    assert(sp.* < stack.len);
    const hi_t = try self.ctx.expand(raw);
    const n = self.ctx.expr(hi_t);
    if (n == .apply and n.apply.module_alias == none) {
        const nm = self.ctx.str(n.apply.op_name);
        const xs = self.ctx.args(n.apply.args);
        if (std.mem.eql(u8, nm, "Len") and xs.len == 1) {
            const pl = (try self.resolve_place(hi_t.with(xs[0]))) orelse return null;
            const d = self.pool.nodes.items[pl.dom];
            if (d.kind == .sequence) return @intCast(d.kind.sequence.capacity);
        }
    }
    if (n != .choose) return null;
    const s_t = try self.ctx.expand(hi_t.with(n.choose.bound.set_node));
    const sn = self.ctx.expr(s_t);
    if (sn != .op or sn.op.kind != .set_enum) return null;
    const xs = self.ctx.args(sn.op.args);
    if (xs.len == 0 or sp.* + xs.len > stack.len) return null;
    for (xs) |a| {
        stack[sp.*] = s_t.with(a);
        sp.* += 1;
    }
    assert(sp.* <= stack.len);
    return 0;
}

pub fn emit_bounded_int_quant(
    self: *ExtCompiler,
    work: *ExprWork,
    q: BoundedQuant,
    lo: i32,
    max_hi: i32,
    len_op: ?GpuOp,
    hi_term: ?Term,
) Err!void {
    assert(max_hi >= lo);
    assert(max_hi - lo <= 64);
    if (self.next_local >= 15) return error.Bail;
    const hi_slot = self.next_local;
    if (len_op) |op| try self.emit(op);
    var prog = try self.new_prog();
    if (len_op == null) try prog.sub(hi_term.?, any_int_kind, any_int_kind);
    try prog.op(.{ .store_local = hi_slot });
    const exit_op: JumpOp = if (q.is_forall) .if_false else .if_true;
    var iv: i32 = lo;
    while (iv <= max_hi) : (iv += 1) {
        try prog.op(.{ .push = @bitCast(@as(i64, iv)) });
        try prog.op(.{ .load_local = hi_slot });
        try prog.op(.{ .int_cmp = .le });
        try prog.jump(0, .if_false);
        const val_id = try self.ctx.mk_int(iv);
        try prog.sub(try self.ctx.bind_bound(q.body, q.b0, val_id), .boolean, .boolean);
        try prog.jump(1, exit_op);
        try prog.patch(0);
    }
    try prog.quant_end(1, q.is_forall);
    try prog.free_locals(self.binds.items.len, hi_slot);
    try self.push_prog(work, &prog);
    self.next_local = hi_slot + 1;
}

pub fn compile_filtered_const_quant(
    self: *ExtCompiler,
    work: *ExprWork,
    t: Term,
    is_forall: bool,
    b0: ast.Bound,
    body: Term,
) Err!void {
    assert(b0.set_node < self.ctx.store.nodes.items.len);
    const set_t = try self.ctx.expand(t.with(b0.set_node));
    const sn = self.ctx.expr(set_t);
    if (sn != .set_filter) return error.Bail;
    const sf = sn.set_filter;
    const q: BoundedQuant = .{ .is_forall = is_forall, .b0 = b0, .body = body };
    if (try self.resolve_bit_set(set_t.with(sf.bound.set_node))) |bitems| {
        return self.compile_filtered_bitset_quant(work, set_t, sf, q, bitems);
    }
    const csv = (try self.ctx.eval_const(set_t.with(sf.bound.set_node))) orelse
        return error.Bail;
    const elems = try self.ctx.enumerate_set(csv, 64);
    var prog = try self.new_prog();
    const exit_op: JumpOp = if (is_forall) .if_false else .if_true;
    for (elems) |el| {
        const ft = try self.ctx.bind_bound(set_t, sf.bound, el);
        const bt = try self.ctx.bind_bound(body, b0, el);
        try prog.sub(ft.with(sf.pred), .boolean, .boolean);
        try prog.jump(0, .if_false);
        try prog.sub(bt, .boolean, .boolean);
        try prog.jump(1, exit_op);
        try prog.patch(0);
    }
    try prog.quant_end(1, is_forall);
    assert(elems.len <= 64);
    try self.push_prog(work, &prog);
}

pub fn compile_filtered_bitset_quant(
    self: *ExtCompiler,
    work: *ExprWork,
    set_t: Term,
    sf: @FieldType(ast.Expr, "set_filter"),
    q: BoundedQuant,
    bitems: []const BitItem,
) Err!void {
    assert(bitems.len <= max_subset_elems);
    assert(sf.pred < self.ctx.store.nodes.items.len);
    var prog = try self.new_prog();
    const exit_op: JumpOp = if (q.is_forall) .if_false else .if_true;
    for (bitems) |bi| {
        const ft = try self.ctx.bind_bound(set_t, sf.bound, bi.val);
        const bt = try self.ctx.bind_bound(q.body, q.b0, bi.val);
        if (try self.eval_static_filter(ft.with(sf.pred))) |ok| {
            if (!ok) continue;
        }
        if (try self.eval_static_filter(bt)) |bok| {
            if (q.is_forall and bok) continue;
            if (!q.is_forall and !bok) continue;
        }
        try prog.op(self.read_bit_item_op(bi));
        try prog.jump(0, .if_false);
        try prog.sub(ft.with(sf.pred), .boolean, .boolean);
        try prog.jump(1, .if_false);
        try prog.sub(bt, .boolean, .boolean);
        try prog.jump(2, exit_op);
        try prog.patch(1);
        try prog.patch(0);
    }
    try prog.quant_end(2, q.is_forall);
    try self.push_prog(work, &prog);
}

pub fn resolve_fold_binop(self: *const ExtCompiler, op_t: Term) ?GpuOp {
    assert(op_t.node < self.ctx.store.nodes.items.len);
    const op_n = self.ctx.expr(op_t);
    switch (op_n) {
        .op => |o| return switch (o.kind) {
            .add => .int_add,
            .mul => .int_mul,
            else => null,
        },
        .lambda => |lam| {
            const prms = ast.AstStore.get_slice(ast.Param, &self.ctx.store.params, lam.params);
            if (prms.len != 2) return null;
            const bn = self.ctx.store.node(lam.body);
            if (bn != .op) return null;
            const bargs = self.ctx.args(bn.op.args);
            if (bargs.len != 2) return null;
            const a0 = self.ctx.store.node(bargs[0]);
            const a1 = self.ctx.store.node(bargs[1]);
            if (a0 != .ident or a1 != .ident) return null;
            const match = (a0.ident.name == prms[0].name and a1.ident.name == prms[1].name) or
                (a0.ident.name == prms[1].name and a1.ident.name == prms[0].name);
            if (!match) return null;
            return switch (bn.op.kind) {
                .add => .int_add,
                .mul => .int_mul,
                else => null,
            };
        },
        .ident => |id| {
            if (id.module_alias != none) return null;
            const op_str = self.ctx.str(id.name);
            if (std.mem.eql(u8, op_str, "+")) return .int_add;
            if (std.mem.eql(u8, op_str, "*")) return .int_mul;
            return null;
        },
        else => return null,
    }
}

pub fn compile_fold_fcn_on_set(
    self: *ExtCompiler,
    work: *ExprWork,
    t: Term,
    xs: []const ast.NodeId,
    last_kind: *ValKind,
) Err!void {
    assert(xs.len == 4);
    const op_t = try self.ctx.expand(t.with(xs[0]));
    const fold_op = self.resolve_fold_binop(op_t) orelse return error.Bail;
    const f_pl = (try self.resolve_place(t.with(xs[2]))) orelse return error.Bail;
    const f_node = self.pool.nodes.items[f_pl.dom];
    if (f_node.kind != .function) return error.Bail;
    const fdom = f_node.kind.function;
    const set_t = try self.ctx.expand(t.with(xs[3]));
    const sn = self.ctx.expr(set_t);
    var elems: []const Id = &.{};
    var filt: ?@FieldType(ast.Expr, "set_filter") = null;
    if (try self.ctx.eval_const(set_t)) |sv| {
        elems = try self.ctx.enumerate_set(sv, 64);
    } else if (sn == .set_filter) {
        const csv = (try self.ctx.eval_const(set_t.with(sn.set_filter.bound.set_node))) orelse
            return error.Bail;
        elems = try self.ctx.enumerate_set(csv, 64);
        filt = sn.set_filter;
    } else {
        return error.Bail;
    }
    var prog = try self.new_prog();
    try prog.sub(t.with(xs[1]), any_int_kind, any_int_kind);
    const elem_kind = try self.val_kind_of_dom(fdom.elem);
    for (elems) |el| {
        const ki = (try self.ctx.find_val(fdom.keys, el)) orelse return error.Bail;
        const eoff: u16 = f_pl.off + @as(u16, @intCast(ki)) * fdom.elem_bits;
        const ef = self.pool.scalar_field(fdom.elem, eoff, null) orelse return error.Bail;
        if (filt) |sf| {
            const ft = try self.ctx.bind_bound(set_t, sf.bound, el);
            try prog.sub(ft.with(sf.pred), .boolean, .boolean);
            try prog.jump(0, .if_false);
        }
        try prog.op(.{ .read_field = .{ .field = ef, .source = f_pl.source } });
        try prog.add(.{ .set_kind = elem_kind });
        try prog.add(.{ .coerce = any_int_kind });
        try prog.op(fold_op);
        if (filt != null) try prog.patch(0);
    }
    try prog.add(.{ .set_kind = any_int_kind });
    last_kind.* = any_int_kind;
    assert(elems.len <= 64);
    try self.push_prog(work, &prog);
}
