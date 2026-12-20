//! Sequence-to-set, narrow set-map, LET and hint inference for `ExtCompiler`.

const std = @import("std");
const assert = std.debug.assert;
const ExprWork = std.ArrayList(ExprTask);
const ast = @import("ast.zig");
const none = ast.invalid_id;
const expr_mentions_any = @import("general_ir_match.zig").expr_mentions_any;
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
const BitItem = lower_types.BitItem;
const Err = lower_types.Err;
const ExprTask = lower_types.ExprTask;
const SetMapNarrowState = lower_types.SetMapNarrowState;
const Term = lower_types.Term;
const ValKind = lower_types.ValKind;
const value = @import("value.zig");
const Id = value.ValueId;

const seq_set_srcs_equal = ExtCompiler.seq_set_srcs_equal;

/// Lowers `{ s[i] : i \in DOMAIN s }` and `{ s[i] : i \in 1..Len(s) }` for both sequence
/// places and `SelectSeq(seq, pred)` onto existing `seq_len` / `seq_index` / `set_add_int`.
pub fn try_compile_seq_to_set(
    self: *ExtCompiler,
    t: Term,
    b0: ast.Bound,
    elem_node: ast.NodeId,
    last_kind: *ValKind,
) Err!bool {
    assert(elem_node < self.ctx.store.nodes.items.len);
    if (b0.is_tuple or b0.names.len != 1 or b0.set_node == none) return false;
    const dom_src = (try self.resolve_seq_dom_src(t.with(b0.set_node))) orelse return false;
    const elem_t = try self.ctx.strip_labels(t.with(elem_node));
    assert(elem_t.env == t.env);
    const en = self.ctx.expr(elem_t);
    if (en != .fcn_apply) return false;
    const fargs = self.ctx.args(en.fcn_apply.args);
    if (fargs.len != 1) return false;
    const arg_n = self.ctx.expr(elem_t.with(fargs[0]));
    const bname = ast.AstStore.get_slice(ast.StrId, &self.ctx.store.str_ids, b0.names)[0];
    if (arg_n != .ident or arg_n.ident.module_alias != none or arg_n.ident.name != bname) {
        return false;
    }
    if (expr_mentions_any(self.ctx.env, en.fcn_apply.fcn, &.{bname})) return false;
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

pub fn emit_local_bit_test(self: *ExtCompiler, slot: u4, mask: u64) Err!void {
    assert(slot < 15);
    try self.emit(.{ .load_local = slot });
    try self.emit(.{ .push = mask });
    try self.emit(.set_inter);
    try self.emit_push_cmp(0, .ne);
}

pub fn compile_set_map_bitems_dyn(
    self: *ExtCompiler,
    work: *ExprWork,
    sm: SetMapNarrowState,
    items: []const BitItem,
    last_kind: *ValKind,
) Err!void {
    if (sm.hint == null or sm.hint.? != .narrow_set) return error.Bail;
    const target = sm.hint.?.narrow_set;
    assert(target.len <= 64);
    if (target.len == 0) return error.Bail;
    const want: ValKind = .{ .enum_vals = target };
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
    sm: *SetMapNarrowState,
) Err!void {
    assert(sm.elem_node < self.ctx.store.nodes.items.len);
    assert(sm.b0.set_node < self.ctx.store.nodes.items.len);
    var prog = try self.new_prog();
    try prog.sub(sm.t.with(sm.b0.set_node), null, null);
    try prog.add(.{ .set_map_narrow_after = sm });
    try self.push_prog(work, &prog);
}

/// Resumes `compile_set_map_narrow` once the source narrow set sits on the stack.
pub fn step_set_map_narrow_after(
    self: *ExtCompiler,
    work: *ExprWork,
    sm: *const SetMapNarrowState,
    last_kind: *ValKind,
) Err!void {
    assert(sm.elem_node < self.ctx.store.nodes.items.len);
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
    sm: *const SetMapNarrowState,
    slot: u4,
    elems: []const Id,
    last_kind: *ValKind,
) Err!void {
    if (sm.hint == null or sm.hint.? != .narrow_set) return error.Bail;
    const target = sm.hint.?.narrow_set;
    assert(target.len <= 64);
    assert(slot < 15);
    if (target.len == 0) return error.Bail;
    const want: ValKind = .{ .enum_vals = target };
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

/// Binds a plain (non-parametric, non-recursive) `LET` def as a filtered bit-set or an
/// inline alias when it can be; returns its term only when it still needs a local slot.
pub fn bind_let_def(self: *ExtCompiler, did: ast.DefId, let_env: u32) Err!?Term {
    assert(did < self.ctx.store.defs.items.len);
    assert(let_env < self.ctx.env.cells.items.len);
    const d = self.ctx.store.defs.items[did];
    if (d.params.len != 0 or d.is_recursive) return null;
    const dt: Term = .{ .node = d.body, .env = let_env };
    if (try self.resolve_bit_set(dt)) |bitems| {
        try self.binds.append(self.ctx.gpa, .{
            .name = d.name,
            .kind = .{ .filtered_set = bitems },
        });
        return null;
    }
    if (try self.let_def_should_inline(dt)) {
        try self.binds.append(self.ctx.gpa, .{
            .name = d.name,
            .kind = .{ .term_alias = dt },
        });
        return null;
    }
    return dt;
}

pub fn compile_let_expr(
    self: *ExtCompiler,
    work: *ExprWork,
    t: Term,
    li: @FieldType(ast.Expr, "let_in"),
    hint: ?ValKind,
) Err!void {
    assert(li.body < self.ctx.store.nodes.items.len);
    const save_binds = self.binds.items.len;
    const save_loc = self.next_local;
    try work.append(self.ctx.gpa, .{ .let_pop = .{
        .bind_len = save_binds,
        .next_loc = save_loc,
    } });
    const let_env = try self.ctx.let_scope(t.env, li);
    const body_t: Term = .{ .node = li.body, .env = let_env };
    try work.append(self.ctx.gpa, .{ .eval = .{ .term = body_t, .hint = hint } });
    const defs = self.ctx.defs(li.defs);
    const Pending = struct { name: ast.StrId, slot: u4, term: Term };
    var pending: [16]Pending = undefined;
    var plen: usize = 0;
    for (defs) |did| {
        const dt = (try self.bind_let_def(did, let_env)) orelse continue;
        const d = self.ctx.store.defs.items[did];
        if (self.next_local >= 15 or plen >= pending.len) return error.Bail;
        const slot = self.next_local;
        self.next_local += 1;
        pending[plen] = .{ .name = d.name, .slot = slot, .term = dt };
        plen += 1;
    }
    var i = plen;
    while (i > 0) {
        i -= 1;
        const p = pending[i];
        try work.append(self.ctx.gpa, .{ .store_let = .{ .name = p.name, .slot = p.slot } });
        try work.append(self.ctx.gpa, .{ .eval = .{ .term = p.term, .hint = null } });
    }
    assert(self.next_local >= save_loc);
}

pub fn let_def_should_inline(self: *ExtCompiler, dt: Term) Err!bool {
    assert(dt.node < self.ctx.store.nodes.items.len);
    if (try self.ctx.eval_const(dt) != null) return true;
    if (try self.resolve_place(dt)) |pl| {
        const dk = self.pool.nodes.items[pl.dom].kind;
        return dk == .function or dk == .record or dk == .sequence or dk == .subset;
    }
    const exp = try self.ctx.expand(dt);
    const en = self.ctx.expr(exp);
    assert(exp.env < self.ctx.env.cells.items.len);
    return switch (en) {
        .fcn_def, .record, .except, .set_map, .set_filter => true,
        .op => |o| switch (o.kind) {
            .set_enum, .cup, .cap, .set_diff, .domain, .tuple => true,
            else => false,
        },
        else => false,
    };
}

pub fn append_unique_vals(self: *ExtCompiler, dst: *std.ArrayList(Id), src: []const Id) Err!bool {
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

pub fn append_kind_vals(self: *ExtCompiler, dst: *std.ArrayList(Id), vk: ValKind) Err!bool {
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

pub fn merge_hint_kinds(self: *ExtCompiler, a: ValKind, b: ValKind) Err!?ValKind {
    assert(@sizeOf(ValKind) <= 32);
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
    dyn_kind: *?ValKind,
    conflict: *bool,
    pk: ValKind,
) Err!void {
    assert(@sizeOf(ValKind) <= 32);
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
    dyn_kind: ?ValKind,
    consts: []const Id,
) Err!?ValKind {
    assert(consts.len <= max_items);
    const p = &self.ctx.env.pool;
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

pub fn infer_if_hint(self: *ExtCompiler, yes_t: Term, no_t: Term) Err!?ValKind {
    assert(yes_t.node < self.ctx.store.nodes.items.len);
    assert(no_t.node < self.ctx.store.nodes.items.len);
    var stack: [32]Term = undefined;
    stack[0] = no_t;
    stack[1] = yes_t;
    var sp: usize = 2;
    var consts: [32]Id = undefined;
    var n_consts: usize = 0;
    var dyn_kind: ?ValKind = null;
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
        if (cn == .case_expr) {
            if (cn.case_expr.other != none and sp < stack.len) {
                stack[sp] = cur.with(cn.case_expr.other);
                sp += 1;
            }
            for (self.ctx.arms(cn.case_expr.arms)) |arm| {
                if (sp < stack.len) {
                    stack[sp] = cur.with(arm.body);
                    sp += 1;
                }
            }
            continue;
        }
        if (try self.peek_kind_or_null(cur)) |pk| {
            try self.accum_hint_kind(&dyn_kind, &dyn_conflict, pk);
        }
    }
    if (dyn_conflict) return null;
    return self.finalize_inferred_hint(dyn_kind, consts[0..n_consts]);
}

pub fn peek_kind_or_null(self: *ExtCompiler, root: Term) error{OutOfMemory}!?ValKind {
    assert(root.node < self.ctx.store.nodes.items.len);
    assert(root.env < self.ctx.env.cells.items.len);
    return self.peek_expr_kind(root) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Bail => return null,
    };
}

pub fn peek_expr_kind(self: *ExtCompiler, root: Term) Err!?ValKind {
    assert(root.node < self.ctx.store.nodes.items.len);
    const t = try self.ctx.expand(root);
    if (try self.resolve_place(t)) |pl| return try self.val_kind_of_dom(pl.dom);
    const n = self.ctx.expr(t);
    if (n == .ident and n.ident.module_alias == none) {
        if (self.lookup_sym(n.ident.name)) |sb| {
            if (sb.kind == .local_val) return sb.kind.local_val.vk;
        }
    }
    if (n == .field_access) {
        const rec_t = try self.ctx.expand(t.with(n.field_access.rec));
        const rn = self.ctx.expr(rec_t);
        if (rn == .choose and rn.choose.bound.set_node != none) {
            const sn = rec_t.with(rn.choose.bound.set_node);
            const items = (try self.resolve_bit_set(sn)) orelse return null;
            if (items.len == 0) return null;
            const sample = try self.ctx.gpa.alloc(Id, items.len);
            for (items, sample) |it, *dst| {
                dst.* = try extract_record_field(
                    &self.ctx.env.pool,
                    it.val,
                    n.field_access.field,
                );
            }
            return try infer_slice_val_kind(self.ctx.gpa, &self.ctx.env.pool, sample);
        }
    }
    assert(t.env < self.ctx.env.cells.items.len);
    return null;
}
