//! Bit-set, multi-variable quantifiers and set filter/map lowering for `ExtCompiler`.

const std = @import("std");
const assert = std.debug.assert;
const ExprWork = std.ArrayList(ExprTask);
const ast = @import("ast.zig");
const none = ast.invalid_id;
const ctx_mod = @import("gpu_lower_ctx.zig");
const DiffQuantSet = ctx_mod.DiffQuantSet;
const ExtCtx = ctx_mod.ExtCtx;
const SeqSetSrc = ctx_mod.SeqSetSrc;
const no_quant_bit = ctx_mod.no_quant_bit;
const dompool_mod = @import("gpu_lower_dompool.zig");
const map_eval_err = dompool_mod.map_eval_err;
const gpu_ir = @import("gpu_ir.zig");
const GpuOp = gpu_ir.GpuOp;
const WordVal = gpu_ir.WordVal;
const lower = @import("gpu_lower.zig");
const ExtCompiler = lower.ExtCompiler;
const max_items = lower.max_items;
const lower_types = @import("gpu_lower_types.zig");
const BitItem = lower_types.BitItem;
const DomId = lower_types.DomId;
const Err = lower_types.Err;
const ExprTask = lower_types.ExprTask;
const MultiQuantState = lower_types.MultiQuantState;
const QuantFrame = lower_types.QuantFrame;
const QuantState = lower_types.QuantState;
const SetMapNarrowState = lower_types.SetMapNarrowState;
const SetMaskState = lower_types.SetMaskState;
const Term = lower_types.Term;
const ValKind = lower_types.ValKind;
const max_work = lower_types.max_work;
const value = @import("value.zig");
const Id = value.ValueId;

pub fn compile_bitset_quant(
    self: *ExtCompiler,
    work: *ExprWork,
    t: Term,
    is_forall: bool,
    b0: ast.Bound,
    items: []const BitItem,
    body: Term,
    last_kind: *ValKind,
) Err!void {
    assert(body.node < self.ctx.store.nodes.items.len);
    if (self.prime_depth > 0) return error.Bail;
    for (items) |it| if (it.source != .current) return error.Bail;
    // Static-fold check: emit one word-mask test when all elements are constant.
    var all_static = true;
    var active_mask = gpu_ir.word_zero;
    var any_active = false;
    var dyn_vals: std.ArrayList(Id) = .empty;
    var dyn_offs: std.ArrayList(u16) = .empty;
    for (items) |it| {
        const bt = try self.ctx.bind_bound(t, b0, it.val);
        if (try self.eval_static_filter(bt.with(body.node))) |res| {
            if ((!is_forall and res) or (is_forall and !res)) {
                if (self.prime_depth == 0) {
                    active_mask = gpu_ir.word_set_bit(self.word_kind, active_mask, it.bit_off);
                    any_active = true;
                } else {
                    all_static = false;
                    try dyn_vals.append(self.ctx.gpa, it.val);
                    try dyn_offs.append(self.ctx.gpa, it.bit_off);
                }
            }
        } else {
            all_static = false;
            try dyn_vals.append(self.ctx.gpa, it.val);
            try dyn_offs.append(self.ctx.gpa, it.bit_off);
        }
    }
    if (all_static and self.prime_depth == 0) {
        if (!any_active) {
            try self.emit(.{ .push = @intFromBool(is_forall) });
        } else if (is_forall) {
            try self.emit(.{ .test_mask_none = active_mask });
        } else {
            try self.emit(.{ .test_mask_any = active_mask });
        }
        last_kind.* = .boolean;
        return;
    }
    const qs = try self.ctx.gpa.create(QuantState);
    qs.* = .{
        .is_forall = is_forall,
        .items = dyn_vals.items,
        .bit_offs = dyn_offs.items,
        .bound = b0,
        .body = body,
    };
    if (any_active and self.prime_depth == 0) {
        try self.emit(.{ .test_mask_any = active_mask });
        try qs.exits.append(self.ctx.gpa, try self.emit_jump(.{ .jump_if_true = 0 }));
    }
    last_kind.* = .boolean;
    try work.append(self.ctx.gpa, .{ .quant_item = qs });
    assert(dyn_vals.items.len == dyn_offs.items.len);
}

/// Resolves `(ConstSet \ BitSet) \ C1 \ ... \ Ck` to enumerated elements minus every constant
/// diff layer, paired with negated bit offsets (`no_quant_bit` when absent from `BitSet`).
pub fn resolve_diff_quant_set(self: *ExtCompiler, root: Term) Err!?DiffQuantSet {
    assert(root.node < self.ctx.store.nodes.items.len);
    assert(root.env < self.ctx.env.cells.items.len);
    var diffs: [16][]const Id = undefined;
    var depth: usize = 0;
    var cur = root;
    var base_lv: Id = none;
    var bitems: []const BitItem = &.{};
    for (0..32) |_| {
        const t = try self.ctx.expand(cur);
        const n = self.ctx.expr(t);
        if (n != .op or n.op.kind != .set_diff) return null;
        const xs = self.ctx.args(n.op.args);
        if (xs.len != 2) return null;
        if (try self.ctx.eval_const(t.with(xs[0]))) |lv| {
            base_lv = lv;
            bitems = (try self.resolve_bit_set(t.with(xs[1]))) orelse return null;
            break;
        }
        if (depth >= diffs.len) return null;
        const rv = (try self.ctx.eval_const(t.with(xs[1]))) orelse return null;
        diffs[depth] = try self.ctx.enumerate_set(rv, max_items);
        depth += 1;
        cur = t.with(xs[0]);
    }
    if (base_lv == none) return null;
    if (self.prime_depth > 0) return null;
    for (bitems) |bi| if (bi.source != .current) return null;
    const raw_elems = try self.ctx.enumerate_set(base_lv, max_items);
    const elems = try filter_diff_elems(self, raw_elems, diffs[0..depth]);
    const offs = try self.ctx.gpa.alloc(u16, elems.len);
    for (elems, offs) |el, *dst| {
        if (try self.find_bit_item(bitems, el)) |bi| {
            dst.* = bi.bit_off;
        } else {
            dst.* = no_quant_bit;
        }
    }
    assert(offs.len == elems.len);
    return .{ .items = elems, .bit_offs = offs };
}

fn filter_diff_elems(
    self: *ExtCompiler,
    raw: []const Id,
    diffs: []const []const Id,
) Err![]const Id {
    assert(raw.len <= max_items);
    assert(diffs.len <= 16);
    if (diffs.len == 0 or raw.len == 0) return raw;
    var out: std.ArrayList(Id) = .empty;
    for (raw) |el| {
        var drop = false;
        for (diffs) |rem| {
            if ((try self.ctx.find_val(rem, el)) != null) {
                drop = true;
                break;
            }
        }
        if (!drop) try out.append(self.ctx.gpa, el);
    }
    assert(out.items.len <= raw.len);
    return out.items;
}

pub fn compile_multi_quant(
    self: *ExtCompiler,
    work: *ExprWork,
    t: Term,
    is_forall: bool,
    bounds: []const ast.Bound,
    body_node: ast.NodeId,
    last_kind: *ValKind,
) Err!void {
    assert(bounds.len >= 2);
    assert(bounds.len <= 8);
    assert(body_node < self.ctx.store.nodes.items.len);
    if (self.prime_depth > 0) return error.Bail;
    const mq = try self.ctx.gpa.create(MultiQuantState);
    mq.* = .{ .is_forall = is_forall, .bounds = bounds, .body_node = body_node };
    var pre_sp: usize = 0;
    for (bounds, 0..) |b, bi| {
        try self.push_quant_frame(&mq.pre_frames, &pre_sp, t, t, b, bi);
    }
    assert(pre_sp == bounds.len);
    mq.frames[0] = mq.pre_frames[0];
    mq.sp = 1;
    last_kind.* = .boolean;
    try work.append(self.ctx.gpa, .{ .mquant_item = mq });
}

pub fn step_mquant_item(
    self: *ExtCompiler,
    work: *ExprWork,
    mq: *MultiQuantState,
    last_kind: *ValKind,
) Err!void {
    assert(mq.sp <= 8);
    assert(mq.bounds.len >= 2);
    while (mq.sp > 0) {
        const top = &mq.frames[mq.sp - 1];
        if (mq.bit_skips[mq.sp - 1]) |sk| {
            self.patch_jump(sk);
            mq.bit_skips[mq.sp - 1] = null;
        }
        if (top.e_idx >= top.items.len) {
            mq.sp -= 1;
            continue;
        }
        const ei = top.e_idx;
        top.e_idx += 1;
        const bt = try self.ctx.bind_bound(top.term, mq.bounds[top.b_idx], top.items[ei]);
        if (top.bit_offs) |offs| {
            if (offs[ei] != no_quant_bit) {
                try self.emit(self.read_bit_op(offs[ei]));
                mq.bit_skips[mq.sp - 1] = try self.emit_jump(
                    if (top.negate_bits) .{ .jump_if_true = 0 } else .{ .jump_if_false = 0 },
                );
            }
        }
        if (top.b_idx + 1 < mq.bounds.len) {
            const nb = top.b_idx + 1;
            var next_f = mq.pre_frames[nb];
            next_f.term = bt;
            next_f.e_idx = 0;
            mq.frames[mq.sp] = next_f;
            mq.sp += 1;
            continue;
        }
        const body_t = bt.with(mq.body_node);
        if (try self.eval_static_filter(body_t)) |sv| {
            if (sv == mq.is_forall) continue;
        }
        try work.append(self.ctx.gpa, .{ .mquant_step = mq });
        try work.append(self.ctx.gpa, .{ .eval = .{ .term = body_t, .hint = .boolean } });
        return;
    }
    try self.emit_quant_finish(mq.is_forall, mq.exits.items);
    last_kind.* = .boolean;
}

pub fn step_mquant_after(
    self: *ExtCompiler,
    work: *ExprWork,
    mq: *MultiQuantState,
    last_kind: *ValKind,
) Err!void {
    assert(mq.sp > 0);
    assert(mq.sp <= 8);
    try self.emit_coerce_kind(last_kind.*, .boolean);
    const jop: GpuOp = if (mq.is_forall) .{ .jump_if_false = 0 } else .{ .jump_if_true = 0 };
    try mq.exits.append(self.ctx.gpa, try self.emit_jump(jop));
    last_kind.* = .boolean;
    try work.append(self.ctx.gpa, .{ .mquant_item = mq });
    assert(mq.exits.items.len > 0);
}

pub fn push_quant_frame(
    self: *ExtCompiler,
    frames: *[8]QuantFrame,
    sp: *usize,
    t: Term,
    set_t: Term,
    b: ast.Bound,
    b_idx: usize,
) Err!void {
    assert(sp.* < 8);
    assert(set_t.env < self.ctx.env.cells.items.len);
    if (b.set_node == none) return error.Bail;
    if (try self.resolve_bit_set(set_t.with(b.set_node))) |bitems| {
        for (bitems) |bi| if (bi.source != .current) return error.Bail;
        const vals = try self.ctx.gpa.alloc(Id, bitems.len);
        const offs = try self.ctx.gpa.alloc(u16, bitems.len);
        for (bitems, vals, offs) |bi, *v, *o| {
            v.* = bi.val;
            o.* = bi.bit_off;
        }
        frames[sp.*] = .{
            .term = t,
            .b_idx = b_idx,
            .e_idx = 0,
            .items = vals,
            .bit_offs = offs,
        };
        sp.* += 1;
        return;
    }
    if (try self.resolve_diff_quant_set(set_t.with(b.set_node))) |dq| {
        frames[sp.*] = .{
            .term = t,
            .b_idx = b_idx,
            .e_idx = 0,
            .items = dq.items,
            .bit_offs = dq.bit_offs,
            .negate_bits = true,
        };
        sp.* += 1;
        return;
    }
    const elems = (try self.resolve_const_set_elems(set_t.with(b.set_node), max_items)) orelse
        return error.Bail;
    frames[sp.*] = .{ .term = t, .b_idx = b_idx, .e_idx = 0, .items = elems, .bit_offs = null };
    sp.* += 1;
    assert(sp.* <= 8);
}

pub fn compile_set_filter_node(
    self: *ExtCompiler,
    work: *ExprWork,
    t: Term,
    sf: @FieldType(ast.Expr, "set_filter"),
    last_kind: *ValKind,
) Err!void {
    assert(sf.pred < self.ctx.store.nodes.items.len);
    if (sf.bound.set_node == none) return error.Bail;
    if (try self.resolve_const_set_elems(t.with(sf.bound.set_node), 64)) |elems| {
        try self.emit(.{ .push = 0 });
        const sm = try self.ctx.gpa.create(SetMaskState);
        sm.* = .{
            .items = elems,
            .bound = sf.bound,
            .pred = t.with(sf.pred),
            .out_kind = .{ .narrow_set = elems },
        };
        last_kind.* = sm.out_kind;
        try work.append(self.ctx.gpa, .{ .set_mask_item = sm });
        assert(elems.len <= 64);
        return;
    }
    const bitems = (try self.resolve_bit_set(t.with(sf.bound.set_node))) orelse
        return error.Bail;
    if (bitems.len > 64) return error.Bail;
    const elems = try self.ctx.gpa.alloc(Id, bitems.len);
    for (bitems, elems) |bi, *dst| dst.* = bi.val;
    try self.emit(.{ .push = 0 });
    var prog = try self.new_prog();
    for (bitems, 0..) |bi, i| {
        try prog.op(self.read_bit_item_op(bi));
        try prog.jump(0, .if_false);
        const bt = try self.ctx.bind_bound(t, sf.bound, bi.val);
        try prog.sub(bt.with(sf.pred), .boolean, .boolean);
        try prog.jump(1, .if_false);
        try prog.op(.{ .push = @as(u64, 1) << @intCast(i) });
        try prog.op(.set_union);
        try prog.patch(1);
        try prog.patch(0);
    }
    last_kind.* = .{ .narrow_set = elems };
    try prog.add(.{ .set_kind = last_kind.* });
    assert(bitems.len <= 64);
    try self.push_prog(work, &prog);
}

pub fn compile_set_map_node(
    self: *ExtCompiler,
    work: *ExprWork,
    t: Term,
    sm: @FieldType(ast.Expr, "set_map"),
    hint: ?ValKind,
    last_kind: *ValKind,
) Err!void {
    const bounds = self.ctx.bounds(sm.bounds);
    if (bounds.len != 1 or bounds[0].set_node == none) return error.Bail;
    assert(sm.elem < self.ctx.store.nodes.items.len);
    const items = (try self.resolve_bit_set(t.with(bounds[0].set_node))) orelse
        return self.compile_set_map_non_bitems(work, t, bounds[0], sm.elem, hint, last_kind);
    var any_next = self.prime_depth > 0;
    for (items) |it| if (it.source == .next) {
        any_next = true;
    };
    var univ: std.ArrayList(Id) = .empty;
    if (hint != null and hint.? == .narrow_set) {
        try univ.appendSlice(self.ctx.gpa, hint.?.narrow_set);
    }
    var masks: [64]WordVal = @splat(gpu_ir.word_zero);
    var mapped_ui: []u8 = &.{};
    var all_const = true;
    if (any_next) mapped_ui = try self.ctx.gpa.alloc(u8, items.len);
    for (items, 0..) |it, ii| {
        const bt = try self.ctx.bind_bound(t, bounds[0], it.val);
        const mv = (try self.ctx.eval_const(bt.with(sm.elem))) orelse {
            all_const = false;
            break;
        };
        const ui: usize = if (try self.ctx.find_val(univ.items, mv)) |pos| pos else blk: {
            if (hint != null and hint.? == .narrow_set) return error.Bail;
            if (univ.items.len >= 64) return error.Bail;
            const pos = univ.items.len;
            try univ.append(self.ctx.gpa, mv);
            break :blk pos;
        };
        if (any_next) {
            mapped_ui[ii] = @intCast(ui);
        } else {
            masks[ui] = gpu_ir.word_set_bit(self.word_kind, masks[ui], it.bit_off);
        }
    }
    if (!all_const) {
        const sms: SetMapNarrowState = .{
            .t = t,
            .b0 = bounds[0],
            .elem_node = sm.elem,
            .hint = hint,
        };
        return self.compile_set_map_bitems_dyn(work, sms, items, last_kind);
    }
    try self.emit_set_map_const_bits(items, any_next, &masks, mapped_ui, univ.items.len);
    last_kind.* = .{ .narrow_set = univ.items };
    assert(univ.items.len <= 64);
}

pub fn emit_union_bit_if(self: *ExtCompiler, ui: usize) Err!void {
    assert(ui < 64);
    const skip = try self.emit_jump(.{ .jump_if_false = 0 });
    try self.emit(.{ .push = @as(u64, 1) << @intCast(ui) });
    try self.emit(.set_union);
    self.patch_jump(skip);
}

pub fn emit_set_map_const_bits(
    self: *ExtCompiler,
    items: []const BitItem,
    any_next: bool,
    masks: *const [64]WordVal,
    mapped_ui: []const u8,
    univ_len: usize,
) Err!void {
    assert(univ_len <= 64);
    assert(!any_next or mapped_ui.len == items.len);
    try self.emit(.{ .push = 0 });
    if (any_next) {
        for (items, mapped_ui) |it, ui| {
            try self.emit(self.read_bit_item_op(it));
            try self.emit_union_bit_if(ui);
        }
        return;
    }
    for (0..univ_len) |ui| {
        if (gpu_ir.word_eql(self.word_kind, masks[ui], gpu_ir.word_zero)) continue;
        try self.emit(.{ .test_mask_any = masks[ui] });
        try self.emit_union_bit_if(ui);
    }
}

pub fn compile_set_map_non_bitems(
    self: *ExtCompiler,
    work: *ExprWork,
    t: Term,
    b0: ast.Bound,
    elem_node: ast.NodeId,
    hint: ?ValKind,
    last_kind: *ValKind,
) Err!void {
    assert(elem_node < self.ctx.store.nodes.items.len);
    if (b0.set_node == none) return error.Bail;
    if (hint != null and hint.? == .narrow_set and hint.?.narrow_set.len > 0) {
        if (try self.resolve_const_set_elems(t.with(b0.set_node), 64)) |elems| {
            const target = hint.?.narrow_set;
            const want: ValKind = .{ .enum_vals = target };
            try self.emit(.{ .push = 0 });
            var prog = try self.new_prog();
            for (elems) |el| {
                const bt = try self.ctx.bind_bound(t, b0, el);
                try prog.sub(bt.with(elem_node), want, want);
                try prog.op(.{ .set_add_int = .{ .lo = 0, .hi = @intCast(target.len - 1) } });
            }
            try prog.add(.{ .set_kind = hint.? });
            last_kind.* = hint.?;
            assert(last_kind.* == .narrow_set);
            return self.push_prog(work, &prog);
        }
    }
    if (try self.try_compile_seq_to_set(t, b0, elem_node, last_kind)) return;
    const sm = try self.ctx.gpa.create(SetMapNarrowState);
    sm.* = .{ .t = t, .b0 = b0, .elem_node = elem_node, .hint = hint };
    return self.compile_set_map_narrow(work, sm);
}

pub fn resolve_seq_set_src(self: *ExtCompiler, raw: Term) Err!?SeqSetSrc {
    assert(raw.node < self.ctx.store.nodes.items.len);
    assert(raw.env < self.ctx.env.cells.items.len);
    const t = try self.ctx.expand(raw);
    if (try self.resolve_place(t)) |pl| {
        const dn = self.pool.nodes.items[pl.dom];
        if (dn.kind != .sequence) return null;
        const lid = self.tables.find_seq(pl.off) orelse return null;
        return .{
            .pl = pl,
            .lid = lid,
            .cap = dn.kind.sequence.capacity,
            .elem_dom = dn.kind.sequence.elem,
        };
    }
    const n = self.ctx.expr(t);
    if (n == .apply and try self.ctx.is_builtin_named(t, n.apply, "SelectSeq")) {
        const xs = self.ctx.args(n.apply.args);
        if (xs.len != 2) return null;
        const pl = (try self.resolve_place(t.with(xs[0]))) orelse return null;
        const dn = self.pool.nodes.items[pl.dom];
        if (dn.kind != .sequence) return null;
        const lid = self.tables.find_seq(pl.off) orelse return null;
        return .{
            .pl = pl,
            .lid = lid,
            .cap = dn.kind.sequence.capacity,
            .elem_dom = dn.kind.sequence.elem,
            .test_op = t.with(xs[1]),
        };
    }
    return null;
}

pub fn resolve_seq_dom_src(self: *ExtCompiler, raw: Term) Err!?SeqSetSrc {
    assert(raw.node < self.ctx.store.nodes.items.len);
    assert(raw.env < self.ctx.env.cells.items.len);
    const st = try self.ctx.expand(raw);
    const sn = self.ctx.expr(st);
    if (sn == .op and sn.op.kind == .domain) {
        const xs = self.ctx.args(sn.op.args);
        if (xs.len == 1) return self.resolve_seq_set_src(st.with(xs[0]));
    }
    if (sn == .op and sn.op.kind == .dot_dot) {
        const xs = self.ctx.args(sn.op.args);
        if (xs.len == 2) {
            const lv = (try self.ctx.eval_const(st.with(xs[0]))) orelse return null;
            if (self.ctx.env.pool.tag(lv) != .int_v or self.ctx.env.pool.int_of(lv) != 1) {
                return null;
            }
            const ht = try self.ctx.expand(st.with(xs[1]));
            const hn = self.ctx.expr(ht);
            if (hn == .apply and try self.ctx.is_builtin_named(ht, hn.apply, "Len")) {
                const la = self.ctx.args(hn.apply.args);
                if (la.len == 1) return self.resolve_seq_set_src(ht.with(la[0]));
            }
        }
    }
    return null;
}

pub fn unwrap_op_term(ctx: ExtCtx, raw: Term) Err!Term {
    assert(raw.node < ctx.store.nodes.items.len);
    assert(raw.env < ctx.env.cells.items.len);
    var cur = raw;
    for (0..32) |_| {
        const n = ctx.expr(cur);
        if (n != .ident) return cur;
        const nxt = ctx.expand_name(cur, n.ident.name, n.ident.module_alias, .{}) catch |err|
            switch (err) {
                error.Bail => return cur,
                error.OutOfMemory => return error.OutOfMemory,
            };
        cur = nxt orelse return cur;
    }
    return cur;
}

pub fn eval_select_seq_mask(self: *ExtCompiler, test_raw: Term, univ: []const Id) Err!?u64 {
    assert(univ.len > 0);
    assert(univ.len <= 64);
    assert(test_raw.node < self.ctx.store.nodes.items.len);
    const tt = try unwrap_op_term(self.ctx, test_raw);
    const tn = self.ctx.expr(tt);
    var param_name: ast.StrId = none;
    var body_node: ast.NodeId = none;
    var base_env: u32 = tt.env;
    if (tn == .lambda) {
        const ps = ast.AstStore.get_slice(ast.Param, &self.ctx.store.params, tn.lambda.params);
        if (ps.len != 1 or ps[0].arity != 0) return null;
        param_name = ps[0].name;
        body_node = tn.lambda.body;
    } else if (tn == .ident) {
        const r = self.ctx.env.resolve_ref(
            tn.ident.name,
            tn.ident.module_alias,
            tt.env,
            &.{},
        ) catch |err| return map_eval_err(err);
        const resolved = try self.resolve_unary_op_ref(r);
        if (resolved == null) return null;
        param_name = resolved.?.param;
        body_node = resolved.?.body;
        base_env = resolved.?.env;
    } else return null;
    var mask: u64 = 0;
    for (univ, 0..) |el, idx| {
        const e2 = try self.ctx.emit_cell(base_env, param_name, .val, el, 0);
        const ok = (try self.eval_static_filter(.{ .node = body_node, .env = e2 })) orelse
            return null;
        if (ok) mask |= @as(u64, 1) << @intCast(idx);
    }
    return mask;
}

pub fn resolve_unary_op_ref(
    self: *ExtCompiler,
    r: anytype,
) Err!?struct { param: ast.StrId, body: ast.NodeId, env: u32 } {
    assert(self.ctx.env.frozen);
    assert(self.ctx.store.defs.items.len < max_work);
    var did: ast.DefId = none;
    var base_env: u32 = 0;
    switch (r.kind) {
        .sym => if (r.sym.kind == .def) {
            const td = (try self.ctx.resolve_override_def(
                r.sym.id,
                r.scope,
            )) orelse return null;
            did = td.def;
            base_env = self.ctx.env.scopes.items[td.scope].root;
        } else return null,
        .local => {
            const c = self.ctx.env.cells.items[r.cell];
            if (c.kind == .op_let or c.kind == .op_def) {
                did = c.a;
                base_env = c.b;
            } else return null;
        },
        else => return null,
    }
    const d = self.ctx.store.defs.items[did];
    if (d.body == none or d.is_recursive or d.inst_id != none) return null;
    const ps = ast.AstStore.get_slice(ast.Param, &self.ctx.store.params, d.params);
    if (ps.len != 1 or ps[0].arity != 0) return null;
    return .{ .param = ps[0].name, .body = d.body, .env = base_env };
}

pub fn seq_elem_univ(self: *ExtCompiler, dom: DomId) Err!?struct {
    univ: []const Id,
    lo: i32,
    hi: i32,
} {
    assert(dom < self.pool.nodes.items.len);
    const dn = self.pool.nodes.items[dom];
    assert(dn.bits < 512);
    switch (dn.kind) {
        .enumeration => |xs| {
            if (xs.len == 0 or xs.len > 64) return null;
            return .{ .univ = xs, .lo = 0, .hi = @intCast(xs.len - 1) };
        },
        .boolean => {
            const bs = try self.ctx.gpa.alloc(Id, 2);
            bs[0] = value.false_id;
            bs[1] = value.true_id;
            return .{ .univ = bs, .lo = 0, .hi = 1 };
        },
        .integer => |r| {
            const span = @as(i64, r.hi) - @as(i64, r.lo) + 1;
            if (span <= 0 or span > 64) return null;
            const ivs = try self.ctx.gpa.alloc(Id, @intCast(span));
            for (ivs, 0..) |*dst, k| {
                const iv: i64 = @as(i64, r.lo) + @as(i64, @intCast(k));
                dst.* = try self.ctx.mk_int(iv);
            }
            return .{ .univ = ivs, .lo = r.lo, .hi = r.hi };
        },
        else => return null,
    }
}

pub fn seq_set_srcs_equal(a: SeqSetSrc, b: SeqSetSrc) bool {
    assert(a.cap > 0);
    assert(b.cap > 0);
    if (a.pl.off != b.pl.off or a.pl.source != b.pl.source or a.lid != b.lid) return false;
    if (a.test_op == null and b.test_op == null) return true;
    const ta = a.test_op orelse return false;
    const tb = b.test_op orelse return false;
    assert(a.lid == b.lid);
    return ta.node == tb.node and ta.env == tb.env;
}
