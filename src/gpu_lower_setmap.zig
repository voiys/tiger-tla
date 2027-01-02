//! Sequence-to-set, narrow set-map, LET and hint inference for `ExtCompiler`.

const std = @import("std");
const assert = std.debug.assert;
const ExprWork = std.ArrayList(lower_types.ExprTask);
const apply_mod = @import("gpu_lower_apply.zig");
const core_ir = @import("core_ir.zig");
const intern = @import("intern.zig");
const none = intern.invalid_id;
const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;
const ctx_mod = @import("gpu_lower_ctx.zig");
const max_lut_prod = ctx_mod.max_lut_prod;
const ir = @import("bitpack_ir.zig");
const layout_mod = @import("gpu_lower_layout.zig");
const extract_record_field = layout_mod.extract_record_field;
const infer_slice_val_kind = layout_mod.infer_slice_val_kind;
const union_int_range = layout_mod.union_int_range;
const val_kind_card = layout_mod.val_kind_card;
const lower = @import("gpu_lower.zig");
const ExtCompiler = lower.ExtCompiler;
const max_items = lower.max_items;
const lower_types = @import("gpu_lower_types.zig");
const value = @import("value.zig");
const Id = value.ValueId;

const seq_set_srcs_equal = ExtCompiler.seq_set_srcs_equal;

/// Lowers `{ s[i] : i \in DOMAIN s }` and `{ s[i] : i \in 1..Len(s) }` for both sequence
/// places and `SelectSeq(seq, pred)` onto existing `seq_len` / `seq_index` / `set_add_int`.
pub fn try_compile_seq_to_set(
    self: *ExtCompiler,
    t: lower_types.Term,
    b0: lower_types.CoreBound,
    elem_node: ExprId,
    last_kind: *lower_types.ValKind,
) lower_types.Err!bool {
    assert(elem_node < self.ctx.node_count());
    if (b0.set_node == none) return false;
    const dom_src = (try self.resolve_seq_dom_src(t.with(b0.set_node))) orelse return false;
    const elem_t = t.with(elem_node);
    const en = self.ctx.expr(elem_t);
    if (en != .fcn_apply) return false;
    if (en.fcn_apply.args.len != 1) return false;
    const arg_n = self.ctx.expr(elem_t.with(en.fcn_apply.args[0]));
    if (arg_n != .local_ref or arg_n.local_ref != b0.sym) return false;
    if (try apply_mod.expr_mentions_syms(self.ctx, en.fcn_apply.fcn, &.{b0.sym})) return false;
    const elem_src = (try self.resolve_seq_set_src(elem_t.with(en.fcn_apply.fcn))) orelse
        return false;
    if (!seq_set_srcs_equal(dom_src, elem_src)) return false;
    const info = (try self.seq_elem_univ(dom_src.elem_dom)) orelse return false;
    const keep_mask: ?u64 = if (dom_src.test_op) |top|
        (try self.eval_select_seq_mask(top, info.univ)) orelse return false
    else
        null;
    if (keep_mask != null and keep_mask.? == 0) {
        try self.emit(.{ .push = 0 });
        last_kind.* = .{ .narrow_set = info.univ };
        return true;
    }
    if (self.next_local >= 15) return error.Bail;
    const len_slot = self.next_local;
    self.next_local += 1;
    defer self.next_local -= 1;
    try self.emit(.{ .seq_len = .{ .layout = dom_src.lid, .source = dom_src.pl.source } });
    try self.emit(.{ .store_local = len_slot });
    try self.emit(.{ .push = 0 });
    var done_jumps: [64]u32 = undefined;
    if (dom_src.cap > done_jumps.len) return error.Bail;
    for (0..dom_src.cap) |k| {
        const idx_v = ir.int_value(@intCast(k + 1));
        try self.emit(.{ .push = idx_v });
        try self.emit(.{ .load_local = len_slot });
        try self.emit(.{ .int_cmp = .le });
        done_jumps[k] = try self.emit_jump(.{ .jump_if_false = 0 });
        try self.emit(.{ .push = idx_v });
        const rd: ir.SequenceRead = .{ .layout = dom_src.lid, .source = dom_src.pl.source };
        try self.emit(.{ .seq_index = rd });
        try self.emit(.{ .set_add_int = .{ .lo = info.lo, .hi = info.hi } });
    }
    self.patch_all(done_jumps[0..dom_src.cap]);
    if (keep_mask) |km| {
        try self.emit(.{ .push = km });
        try self.emit(.set_inter);
    }
    last_kind.* = .{ .narrow_set = info.univ };
    assert(last_kind.* == .narrow_set);
    return true;
}

pub fn emit_local_bit_test(self: *ExtCompiler, slot: u4, mask: u64) lower_types.Err!void {
    assert(slot < 15);
    try self.emit(.{ .load_local = slot });
    try self.emit(.{ .push = mask });
    try self.emit(.set_inter);
    try self.emit_push_cmp(0, .ne);
}

pub fn compile_set_map_bitems_dyn(
    self: *ExtCompiler,
    work: *ExprWork,
    sm: lower_types.SetMapNarrowState,
    items: []const lower_types.BitItem,
    last_kind: *lower_types.ValKind,
) lower_types.Err!void {
    if (sm.hint == null or sm.hint.? != .narrow_set) return error.Bail;
    const target = sm.hint.?.narrow_set;
    assert(target.len <= 64);
    if (target.len == 0) return error.Bail;
    const want: lower_types.ValKind = .{ .enum_vals = target };
    try self.emit(.{ .push = 0 });
    var prog = try self.new_prog();
    for (items) |it| {
        try prog.op(self.read_bit_item_op(it));
        try prog.jump(0, .if_false);
        const bt = try self.ctx.bind_bound(sm.t, sm.b0, it.val);
        try prog.sub(bt.with(sm.elem_node), want, want);
        try prog.op(.{ .set_add_int = .{ .lo = 0, .hi = @intCast(target.len - 1) } });
        try prog.patch(0);
    }
    try prog.add(.{ .set_kind = sm.hint.? });
    last_kind.* = sm.hint.?;
    assert(last_kind.* == .narrow_set);
    try self.push_prog(work, &prog);
}

pub fn compile_set_map_narrow(
    self: *ExtCompiler,
    work: *ExprWork,
    sm: *lower_types.SetMapNarrowState,
) lower_types.Err!void {
    assert(sm.elem_node < self.ctx.node_count());
    assert(sm.b0.set_node < self.ctx.node_count());
    var prog = try self.new_prog();
    try prog.sub(sm.t.with(sm.b0.set_node), null, null);
    try prog.add(.{ .set_map_narrow_after = sm });
    try self.push_prog(work, &prog);
}

/// Resumes `compile_set_map_narrow` once the source narrow set sits on the stack.
pub fn step_set_map_narrow_after(
    self: *ExtCompiler,
    work: *ExprWork,
    sm: *const lower_types.SetMapNarrowState,
    last_kind: *lower_types.ValKind,
) lower_types.Err!void {
    assert(sm.elem_node < self.ctx.node_count());
    const src_kind = last_kind.*;
    if (src_kind != .narrow_set) return error.Bail;
    const elems = src_kind.narrow_set;
    if (self.next_local >= 15) return error.Bail;
    const slot = self.next_local;
    try self.emit(.{ .store_local = slot });
    var univ: std.ArrayList(Id) = .empty;
    var src_masks: [64]u64 = @splat(0);
    for (elems, 0..) |el, idx| {
        const bt = try self.ctx.bind_bound(sm.t, sm.b0, el);
        const mv = (try self.ctx.eval_const(bt.with(sm.elem_node))) orelse {
            return self.compile_set_map_narrow_dyn(work, sm, slot, elems, last_kind);
        };
        const ui: usize = if (try self.ctx.find_val(univ.items, mv)) |pos| pos else blk: {
            if (univ.items.len >= 64) return error.Bail;
            const pos = univ.items.len;
            try univ.append(self.ctx.gpa, mv);
            break :blk pos;
        };
        src_masks[ui] |= @as(u64, 1) << @intCast(idx);
    }
    try self.emit(.{ .push = 0 });
    for (0..univ.items.len) |ui| {
        try self.emit_local_bit_test(slot, src_masks[ui]);
        const skip = try self.emit_jump(.{ .jump_if_false = 0 });
        try self.emit(.{ .push = @as(u64, 1) << @intCast(ui) });
        try self.emit(.set_union);
        self.patch_jump(skip);
    }
    last_kind.* = .{ .narrow_set = univ.items };
    assert(univ.items.len <= 64);
}

pub fn compile_set_map_narrow_dyn(
    self: *ExtCompiler,
    work: *ExprWork,
    sm: *const lower_types.SetMapNarrowState,
    slot: u4,
    elems: []const Id,
    last_kind: *lower_types.ValKind,
) lower_types.Err!void {
    if (sm.hint == null or sm.hint.? != .narrow_set) return error.Bail;
    const target = sm.hint.?.narrow_set;
    assert(target.len <= 64);
    assert(slot < 15);
    if (target.len == 0) return error.Bail;
    const want: lower_types.ValKind = .{ .enum_vals = target };
    try self.emit(.{ .push = 0 });
    var prog = try self.new_prog();
    for (elems, 0..) |el, idx| {
        try prog.local_bit_test(slot, @as(u64, 1) << @intCast(idx));
        try prog.jump(0, .if_false);
        const bt = try self.ctx.bind_bound(sm.t, sm.b0, el);
        try prog.sub(bt.with(sm.elem_node), want, want);
        try prog.op(.{ .set_add_int = .{ .lo = 0, .hi = @intCast(target.len - 1) } });
        try prog.patch(0);
    }
    try prog.add(.{ .set_kind = sm.hint.? });
    try prog.free_locals(self.binds.items.len, slot);
    last_kind.* = sm.hint.?;
    try self.push_prog(work, &prog);
    self.next_local = slot + 1;
}

/// Binds a single `LET` binding as a filtered bit-set or inline alias when possible;
/// returns its term only when it still needs a local slot.
pub fn bind_let_val(
    self: *ExtCompiler,
    sym: SymId,
    val: ExprId,
    val_env: u32,
) lower_types.Err!?lower_types.Term {
    assert(val < self.ctx.node_count());
    assert(val_env < self.ctx.cell_count());
    const si = self.ctx.sym_info(sym);
    if (si.arity != 0) return null;
    const dt: lower_types.Term = .{ .node = val, .env = val_env };
    if (try self.resolve_bit_set(dt)) |bitems| {
        try self.binds.append(self.ctx.gpa, .{
            .sym = sym,
            .name = si.name,
            .kind = .{ .filtered_set = bitems },
        });
        return null;
    }
    if (try self.let_def_should_inline(dt)) {
        try self.binds.append(self.ctx.gpa, .{
            .sym = sym,
            .name = si.name,
            .kind = .{ .term_alias = dt },
        });
        return null;
    }
    return dt;
}

pub fn compile_let_expr(
    self: *ExtCompiler,
    work: *ExprWork,
    t: lower_types.Term,
    sym: SymId,
    val: ExprId,
    body: ExprId,
    hint: ?lower_types.ValKind,
) lower_types.Err!void {
    assert(body < self.ctx.node_count());
    assert(val < self.ctx.node_count());
    const save_binds = self.binds.items.len;
    const save_loc = self.next_local;
    try work.append(self.ctx.gpa, .{ .let_pop = .{
        .bind_len = save_binds,
        .next_loc = save_loc,
    } });
    const let_env = try self.ctx.emit_cell(t.env, sym, .thunk, val, t.env);
    const body_t: lower_types.Term = .{ .node = body, .env = let_env };
    try work.append(self.ctx.gpa, .{ .eval = .{ .term = body_t, .hint = hint } });
    // Preserve TLC laziness: never eagerly evaluate a LET binding whose symbol is unused.
    if (!try apply_mod.expr_mentions_syms(self.ctx, body, &.{sym})) {
        try self.binds.append(self.ctx.gpa, .{
            .sym = sym,
            .name = self.ctx.sym_name(sym),
            .kind = .{ .term_alias = .{ .node = val, .env = t.env } },
        });
        assert(self.next_local == save_loc);
        return;
    }
    if (try self.bind_let_val(sym, val, t.env)) |dt| {
        if (self.next_local >= 15) return error.Bail;
        const slot = self.next_local;
        self.next_local += 1;
        try work.append(self.ctx.gpa, .{ .store_let = .{
            .sym = sym,
            .name = self.ctx.sym_name(sym),
            .slot = slot,
        } });
        try work.append(self.ctx.gpa, .{ .eval = .{ .term = dt, .hint = null } });
    }
    assert(self.next_local >= save_loc);
}

pub fn peek_narrow_set_univ(
    self: *ExtCompiler,
    raw: lower_types.Term,
) lower_types.Err!?[]const Id {
    assert(raw.node < self.ctx.node_count());
    assert(raw.env < self.ctx.cell_count());
    var cur = raw;
    for (0..16) |_| {
        const t = try self.ctx.expand(cur);
        const n = self.ctx.expr(t);
        if (n == .local_ref) {
            if (self.lookup_sym_id(n.local_ref)) |sb| {
                switch (sb.kind) {
                    .local_val => |lv| return if (lv.vk == .narrow_set)
                        lv.vk.narrow_set
                    else
                        null,
                    .term_alias => |al| {
                        cur = al;
                        continue;
                    },
                    .filtered_set => return null,
                }
            }
        }
        if (try self.resolve_place(t)) |pl| {
            const dn = self.pool.nodes.items[pl.dom];
            return if (dn.kind == .subset and dn.kind.subset.len <= 64)
                dn.kind.subset
            else
                null;
        }
        if (n == .fcn_apply) {
            if (try self.resolve_place(t.with(n.fcn_apply.fcn))) |pl| {
                const dn = self.pool.nodes.items[pl.dom];
                if (dn.kind == .function) {
                    const en = self.pool.nodes.items[dn.kind.function.elem];
                    if (en.kind == .subset and en.kind.subset.len <= 64) return en.kind.subset;
                }
            }
            return null;
        }
        if (n == .set_filter and n.set_filter.bound.set_node != none) {
            cur = t.with(n.set_filter.bound.set_node);
            continue;
        }
        if (n == .op and n.op.args.len == 2 and
            (n.op.kind == .cup or n.op.kind == .cap or n.op.kind == .set_diff))
        {
            cur = t.with(n.op.args[0]);
            continue;
        }
        return null;
    }
    return null;
}

fn narrow_filter_is_safe_eager(
    self: *ExtCompiler,
    exp: lower_types.Term,
    bound: lower_types.CoreBound,
    pred: ExprId,
) lower_types.Err!bool {
    assert(pred < self.ctx.node_count());
    if (bound.set_node == none) return false;
    const univ = (try peek_narrow_set_univ(self, exp.with(bound.set_node))) orelse return false;
    if (univ.len == 0 or univ.len > 64) return false;
    const set_t = try self.ctx.expand(exp.with(bound.set_node));
    const sn = self.ctx.expr(set_t);
    const set_total = (sn == .local_ref and self.lookup_sym_id(sn.local_ref) != null) or
        (try self.ctx.term_is_total(set_t, 6));
    if (!set_total) return false;
    for (univ) |el| {
        const bt = try self.ctx.bind_bound(exp, bound, el);
        if ((try self.eval_static_filter(bt.with(pred))) == null) return false;
    }
    return true;
}

const InvariantIntCmp = struct {
    cmp: ir.IntCmp,
    rhs: lower_types.Term,
};

fn match_invariant_int_cmp(
    self: *ExtCompiler,
    t: lower_types.Term,
    sym: SymId,
    pred: ExprId,
) lower_types.Err!?InvariantIntCmp {
    assert(pred < self.ctx.node_count());
    assert(sym < self.ctx.model.ir.syms.len);
    const pt = try self.ctx.expand(t.with(pred));
    const pn = self.ctx.expr(pt);
    if (pn != .op or pn.op.args.len != 2) return null;
    const raw_cmp: ir.IntCmp = switch (pn.op.kind) {
        .lt => .lt,
        .le => .le,
        .gt => .gt,
        .ge => .ge,
        else => return null,
    };
    const l = self.ctx.expr(pt.with(pn.op.args[0]));
    const r = self.ctx.expr(pt.with(pn.op.args[1]));
    if (l == .local_ref and l.local_ref == sym and
        !try apply_mod.expr_mentions_syms(self.ctx, pn.op.args[1], &.{sym}))
    {
        return .{ .cmp = raw_cmp, .rhs = pt.with(pn.op.args[1]) };
    }
    if (r == .local_ref and r.local_ref == sym and
        !try apply_mod.expr_mentions_syms(self.ctx, pn.op.args[0], &.{sym}))
    {
        const flipped: ir.IntCmp = switch (raw_cmp) {
            .lt => .gt,
            .le => .ge,
            .gt => .lt,
            .ge => .le,
            else => unreachable,
        };
        return .{ .cmp = flipped, .rhs = pt.with(pn.op.args[0]) };
    }
    return null;
}

/// Lowers `{x \in S : P(x)}` when `S` is a dynamic `<=64`-bit `narrow_set` (e.g. `keysOf[n]`
/// or a `local_val` narrow bitset): static mask `&` when `P` is constant per element, hoisted
/// single-RHS compare when `P` is `x <op> invariant_rhs` (guarded by `S # {}`), or per-bit loop.
pub fn try_compile_narrow_set_filter(
    self: *ExtCompiler,
    work: *ExprWork,
    t: lower_types.Term,
    bound: lower_types.CoreBound,
    pred: ExprId,
    last_kind: *lower_types.ValKind,
) lower_types.Err!bool {
    assert(pred < self.ctx.node_count());
    if (bound.set_node == none) return false;
    const set_t = t.with(bound.set_node);
    const univ = (try peek_narrow_set_univ(self, set_t)) orelse return false;
    assert(univ.len <= 64);
    const nk: lower_types.ValKind = .{ .narrow_set = univ };
    var keep_mask: u64 = 0;
    var all_static = true;
    for (univ, 0..) |el, idx| {
        const bt = try self.ctx.bind_bound(t, bound, el);
        const sv = (try self.eval_static_filter(bt.with(pred))) orelse {
            all_static = false;
            break;
        };
        if (sv) keep_mask |= @as(u64, 1) << @intCast(idx);
    }
    if (all_static) {
        var prog = try self.new_prog();
        try prog.sub(set_t, nk, nk);
        try prog.op(.{ .push = keep_mask });
        try prog.op(.set_inter);
        try prog.add(.{ .set_kind = nk });
        try self.push_prog(work, &prog);
        last_kind.* = nk;
        return true;
    }
    if (try try_compile_hoisted_narrow_filter(self, work, t, set_t, bound, pred, univ, last_kind)) {
        return true;
    }
    if (self.next_local >= 15) return false;
    const slot = self.next_local;
    var prog = try self.new_prog();
    try prog.sub(set_t, nk, nk);
    try prog.op(.{ .store_local = slot });
    try prog.op(.{ .push = 0 });
    for (univ, 0..) |el, idx| {
        try prog.local_bit_test(slot, @as(u64, 1) << @intCast(idx));
        try prog.jump(0, .if_false);
        const bt = try self.ctx.bind_bound(t, bound, el);
        try prog.sub(bt.with(pred), .boolean, .boolean);
        try prog.jump(0, .if_false);
        try prog.op(.{ .push = @as(u64, 1) << @intCast(idx) });
        try prog.op(.set_union);
        try prog.patch(0);
    }
    try prog.add(.{ .set_kind = nk });
    try prog.free_locals(self.binds.items.len, slot);
    try self.push_prog(work, &prog);
    self.next_local = slot + 1;
    last_kind.* = nk;
    return true;
}

fn try_compile_hoisted_narrow_filter(
    self: *ExtCompiler,
    work: *ExprWork,
    t: lower_types.Term,
    set_t: lower_types.Term,
    bound: lower_types.CoreBound,
    pred: ExprId,
    univ: []const Id,
    last_kind: *lower_types.ValKind,
) lower_types.Err!bool {
    assert(univ.len <= 64);
    if (self.next_local >= 14 or univ.len == 0) return false;
    const ic = (try match_invariant_int_cmp(self, t, bound.sym, pred)) orelse return false;
    const p = self.ctx.pool;
    var ivals: [64]i32 = undefined;
    for (univ, 0..) |el, idx| {
        if (p.tag(el) != .int_v) return false;
        ivals[idx] = std.math.cast(i32, p.int_of(el)) orelse return false;
    }
    const nk: lower_types.ValKind = .{ .narrow_set = univ };
    const s_slot = self.next_local;
    const rhs_slot = self.next_local + 1;
    var prog = try self.new_prog();
    try prog.sub(set_t, nk, nk);
    try prog.op(.{ .store_local = s_slot });
    try prog.op(.{ .load_local = s_slot });
    try prog.op(.{ .push = 0 });
    try prog.op(.eq);
    try prog.jump(0, .if_false);
    try prog.op(.{ .push = 0 });
    try prog.jump(1, .always);
    try prog.patch(0);
    try prog.sub(ic.rhs, layout_mod.any_int_kind, layout_mod.any_int_kind);
    try prog.op(.{ .store_local = rhs_slot });
    try prog.op(.{ .push = 0 });
    for (0..univ.len) |idx| {
        try prog.local_bit_test(s_slot, @as(u64, 1) << @intCast(idx));
        try prog.jump(2, .if_false);
        try prog.op(.{ .push = ir.int_value(ivals[idx]) });
        try prog.op(.{ .load_local = rhs_slot });
        try prog.op(.{ .int_cmp = ic.cmp });
        try prog.jump(2, .if_false);
        try prog.op(.{ .push = @as(u64, 1) << @intCast(idx) });
        try prog.op(.set_union);
        try prog.patch(2);
    }
    try prog.patch(1);
    try prog.add(.{ .set_kind = nk });
    try prog.free_locals(self.binds.items.len, s_slot);
    try self.push_prog(work, &prog);
    self.next_local = s_slot + 2;
    last_kind.* = nk;
    return true;
}

pub fn let_def_should_inline(self: *ExtCompiler, dt: lower_types.Term) lower_types.Err!bool {
    assert(dt.node < self.ctx.node_count());
    if (try self.ctx.eval_const(dt) != null) return true;
    if (try self.resolve_place(dt)) |pl| {
        const dk = self.pool.nodes.items[pl.dom].kind;
        if (dk == .subset) return dk.subset.len > 64 or self.next_local >= 13;
        return dk == .function or dk == .record or dk == .sequence;
    }
    const exp = try self.ctx.expand(dt);
    const en = self.ctx.expr(exp);
    assert(exp.env < self.ctx.cell_count());
    return switch (en) {
        .fcn_def, .record, .except_one, .set_map, .choose, .trap => true,
        .set_filter => |sf| !(self.next_local < 13 and
            try narrow_filter_is_safe_eager(self, exp, sf.bound, sf.pred)),
        .op => |o| switch (o.kind) {
            .set_enum, .cup, .cap, .set_diff, .domain, .tuple => true,
            else => false,
        },
        else => false,
    };
}

pub fn append_unique_vals(
    self: *ExtCompiler,
    dst: *std.ArrayList(Id),
    src: []const Id,
) lower_types.Err!bool {
    assert(dst.items.len <= max_items);
    assert(src.len <= max_items);
    for (src) |v| {
        const hit = self.ctx.find_val(dst.items, v) catch |err| switch (err) {
            error.Bail => return false,
            error.OutOfMemory => return error.OutOfMemory,
        };
        if (hit == null) {
            if (dst.items.len >= max_items) return false;
            try dst.append(self.ctx.gpa, v);
        }
    }
    return true;
}

pub fn append_kind_vals(
    self: *ExtCompiler,
    dst: *std.ArrayList(Id),
    vk: lower_types.ValKind,
) lower_types.Err!bool {
    assert(dst.items.len <= max_items);
    switch (vk) {
        .enum_vals => |xs| return self.append_unique_vals(dst, xs),
        .boolean => {
            const bs = [_]Id{ value.false_id, value.true_id };
            return self.append_unique_vals(dst, &bs);
        },
        .int => |r| {
            const card = val_kind_card(vk) orelse return false;
            assert(card <= max_lut_prod);
            for (0..card) |i| {
                const iv = try self.ctx.mk_int(@as(i64, r.lo) + @as(i64, @intCast(i)));
                const one = [_]Id{iv};
                if (!try self.append_unique_vals(dst, &one)) return false;
            }
            return true;
        },
        .narrow_set => return false,
    }
}

pub fn merge_hint_kinds(
    self: *ExtCompiler,
    a: lower_types.ValKind,
    b: lower_types.ValKind,
) lower_types.Err!?lower_types.ValKind {
    assert(@sizeOf(lower_types.ValKind) <= 32);
    assert(self.pool.nodes.items.len > 0);
    if (a == .boolean and b == .boolean) return .boolean;
    if (a == .int and b == .int) return .{ .int = union_int_range(a.int, b.int) };
    if (a == .narrow_set and b == .narrow_set) {
        const eq = self.enum_vals_equal(a.narrow_set, b.narrow_set) catch |err| switch (err) {
            error.Bail => return null,
            error.OutOfMemory => return error.OutOfMemory,
        };
        return if (eq) a else null;
    }
    if (a == .enum_vals or b == .enum_vals) {
        var merged: std.ArrayList(Id) = .empty;
        if (!try self.append_kind_vals(&merged, a)) return null;
        if (!try self.append_kind_vals(&merged, b)) return null;
        return .{ .enum_vals = merged.items };
    }
    return null;
}

pub fn accum_hint_kind(
    self: *ExtCompiler,
    dyn_kind: *?lower_types.ValKind,
    conflict: *bool,
    pk: lower_types.ValKind,
) lower_types.Err!void {
    assert(@sizeOf(lower_types.ValKind) <= 32);
    assert(!conflict.* or dyn_kind.* != null);
    if (conflict.*) return;
    if (dyn_kind.*) |prev| {
        if (try self.merge_hint_kinds(prev, pk)) |m| {
            dyn_kind.* = m;
        } else {
            conflict.* = true;
        }
    } else {
        dyn_kind.* = pk;
    }
}

pub fn finalize_inferred_hint(
    self: *ExtCompiler,
    dyn_kind: ?lower_types.ValKind,
    consts: []const Id,
) lower_types.Err!?lower_types.ValKind {
    assert(consts.len <= max_items);
    const p = self.ctx.pool;
    if (dyn_kind) |dk| {
        if (consts.len == 0) return dk;
        if (dk == .int) {
            var all_int = true;
            var lo = dk.int.lo;
            var hi = dk.int.hi;
            for (consts) |cv| {
                if (p.tag(cv) != .int_v) {
                    all_int = false;
                    break;
                }
                const iv = std.math.cast(i32, p.int_of(cv)) orelse return dk;
                lo = @min(lo, iv);
                hi = @max(hi, iv);
            }
            if (all_int) return .{ .int = .{ .lo = lo, .hi = hi } };
        }
        if (dk == .boolean) {
            var all_bool = true;
            for (consts) |cv| if (p.tag(cv) != .bool_v) {
                all_bool = false;
                break;
            };
            if (all_bool) return .boolean;
        }
        if (dk == .enum_vals or dk == .int or dk == .boolean) {
            var merged: std.ArrayList(Id) = .empty;
            if (try self.append_kind_vals(&merged, dk) and
                try self.append_unique_vals(&merged, consts))
            {
                return .{ .enum_vals = merged.items };
            }
            return null;
        }
        return dk;
    }
    if (consts.len == 0) return null;
    const dup = try self.ctx.gpa.dupe(Id, consts);
    assert(dup.len == consts.len);
    return infer_slice_val_kind(self.ctx.gpa, p, dup) catch |err| switch (err) {
        error.Bail => null,
        error.OutOfMemory => error.OutOfMemory,
    };
}

pub fn infer_if_hint(
    self: *ExtCompiler,
    yes_t: lower_types.Term,
    no_t: lower_types.Term,
) lower_types.Err!?lower_types.ValKind {
    assert(yes_t.node < self.ctx.node_count());
    assert(no_t.node < self.ctx.node_count());
    var stack: [32]lower_types.Term = undefined;
    stack[0] = no_t;
    stack[1] = yes_t;
    var sp: usize = 2;
    var consts: [32]Id = undefined;
    var n_consts: usize = 0;
    var dyn_kind: ?lower_types.ValKind = null;
    var dyn_conflict = false;
    var steps: u32 = 0;
    while (sp > 0 and steps < 64) {
        steps += 1;
        sp -= 1;
        const cur = try self.ctx.expand(stack[sp]);
        if (try self.ctx.eval_const(cur)) |cv| {
            if (n_consts < consts.len) {
                consts[n_consts] = cv;
                n_consts += 1;
            }
            continue;
        }
        const cn = self.ctx.expr(cur);
        if (cn == .if_expr and sp + 2 <= stack.len) {
            stack[sp] = cur.with(cn.if_expr.else_br);
            stack[sp + 1] = cur.with(cn.if_expr.then_br);
            sp += 2;
            continue;
        }
        if (cn == .trap) continue;
        if (try self.peek_kind_or_null(cur)) |pk| {
            try self.accum_hint_kind(&dyn_kind, &dyn_conflict, pk);
        }
    }
    if (dyn_conflict) return null;
    return self.finalize_inferred_hint(dyn_kind, consts[0..n_consts]);
}

pub fn peek_kind_or_null(
    self: *ExtCompiler,
    root: lower_types.Term,
) error{OutOfMemory}!?lower_types.ValKind {
    assert(root.node < self.ctx.node_count());
    assert(root.env < self.ctx.cell_count());
    return self.peek_expr_kind(root) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Bail => return null,
    };
}

pub fn peek_expr_kind(
    self: *ExtCompiler,
    root: lower_types.Term,
) lower_types.Err!?lower_types.ValKind {
    assert(root.node < self.ctx.node_count());
    const t = try self.ctx.expand(root);
    if (try self.resolve_place(t)) |pl| return try self.val_kind_of_dom(pl.dom);
    const n = self.ctx.expr(t);
    if (n == .local_ref) {
        if (self.lookup_sym_id(n.local_ref)) |sb| {
            if (sb.kind == .local_val) return sb.kind.local_val.vk;
        }
    }
    if (n == .field_get) {
        const rec_t = try self.ctx.expand(t.with(n.field_get.rec));
        const rn = self.ctx.expr(rec_t);
        if (rn == .choose and rn.choose.bound.set_node != none) {
            const sn = rec_t.with(rn.choose.bound.set_node);
            const items = (try self.resolve_bit_set(sn)) orelse return null;
            if (items.len == 0) return null;
            const sample = try self.ctx.gpa.alloc(Id, items.len);
            for (items, sample) |it, *dst| {
                dst.* = try extract_record_field(
                    self.ctx.pool,
                    it.val,
                    n.field_get.field,
                );
            }
            return try infer_slice_val_kind(self.ctx.gpa, self.ctx.pool, sample);
        }
    }
    assert(t.env < self.ctx.cell_count());
    return null;
}
