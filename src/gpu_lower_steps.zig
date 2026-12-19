//! Continuation steps of the iterative expression driver for `ExtCompiler`.

const std = @import("std");
const assert = std.debug.assert;
const ExprWork = std.ArrayList(ExprTask);
const ast = @import("ast.zig");
const none = ast.invalid_id;
const ctx_mod = @import("gpu_lower_ctx.zig");
const max_fold_univ = ctx_mod.max_fold_univ;
const max_lut_prod = ctx_mod.max_lut_prod;
const no_quant_bit = ctx_mod.no_quant_bit;
const dompool_mod = @import("gpu_lower_dompool.zig");
const map_eval_err = dompool_mod.map_eval_err;
const gpu_ir = @import("gpu_ir.zig");
const GpuOp = gpu_ir.GpuOp;
const ir = @import("bitpack_ir.zig");
const layout_mod = @import("gpu_lower_layout.zig");
const any_int_kind = layout_mod.any_int_kind;
const branch_eval_hint = layout_mod.branch_eval_hint;
const extract_record_field = layout_mod.extract_record_field;
const infer_slice_val_kind = layout_mod.infer_slice_val_kind;
const union_int_range = layout_mod.union_int_range;
const val_kind_card = layout_mod.val_kind_card;
const lower = @import("gpu_lower.zig");
const ExtCompiler = lower.ExtCompiler;
const lower_types = @import("gpu_lower_types.zig");
const CaseState = lower_types.CaseState;
const ChooseState = lower_types.ChooseState;
const DynRecState = lower_types.DynRecState;
const Err = lower_types.Err;
const ExprTask = lower_types.ExprTask;
const JuncState = lower_types.JuncState;
const LblJump = lower_types.LblJump;
const LblRef = lower_types.LblRef;
const QuantState = lower_types.QuantState;
const SetMaskState = lower_types.SetMaskState;
const Term = lower_types.Term;
const ValKind = lower_types.ValKind;
const value = @import("value.zig");
const Id = value.ValueId;

pub fn emit_lbl_jump(self: *ExtCompiler, lj: LblJump) Err!void {
    assert(self.tape_start <= self.ops.items.len);
    const jop: GpuOp = switch (lj.op) {
        .always => .{ .jump = 0 },
        .if_false => .{ .jump_if_false = 0 },
        .if_true => .{ .jump_if_true = 0 },
    };
    const at = try self.emit_jump(jop);
    try lj.at.list().append(self.ctx.gpa, at);
    assert(at < self.pc());
}

pub fn emit_lbl_else_push(self: *ExtCompiler, at: LblRef, val: u64) Err!void {
    const l = at.list();
    assert(l.items.len == 1);
    assert(l.items[0] < self.pc());
    try self.emit_else_push(l.items[0], val);
    l.clearRetainingCapacity();
}

pub fn emit_expr_op(self: *ExtCompiler, op: GpuOp, last_kind: *ValKind) Err!void {
    assert(self.tape_start <= self.ops.items.len);
    if (op == .set_card and last_kind.* != .narrow_set) return error.Bail;
    try self.emit(op);
    switch (op) {
        .eq, .bool_not, .int_cmp, .set_subseteq, .set_bit_test, .int_in_range => {
            last_kind.* = .boolean;
        },
        .int_add, .int_sub, .int_mul, .int_div_floor, .int_mod, .int_neg => {
            last_kind.* = any_int_kind;
        },
        .set_card => {
            last_kind.* = .{ .int = .{ .lo = 0, .hi = 64 } };
        },
        else => {},
    }
    assert(self.ops.items.len > self.tape_start);
}

pub fn step_case_after_guard(
    self: *ExtCompiler,
    work: *ExprWork,
    cs: *CaseState,
    guard_kind: ValKind,
) Err!void {
    assert(cs.idx > 0);
    assert(cs.idx <= cs.arms.len);
    assert(self.tape_start <= self.ops.items.len);
    try self.emit_coerce_kind(guard_kind, .boolean);
    cs.skip_jump = try self.emit_jump(.{ .jump_if_false = 0 });
    try work.append(self.ctx.gpa, .{ .case_after_body = cs });
    const h = branch_eval_hint(cs.out_kind orelse cs.hint);
    try self.push_eval(work, cs.term.with(cs.arms[cs.idx - 1].body), h);
}

pub fn merge_case_branch_kind(self: *ExtCompiler, cs: *CaseState, body_kind: ValKind) Err!void {
    assert(cs.idx <= cs.arms.len);
    assert(self.tape_start <= self.ops.items.len);
    if (cs.out_kind) |target| {
        try self.emit_coerce_lossless(body_kind, target);
        if (target == .int and body_kind == .int) {
            cs.out_kind = .{ .int = union_int_range(target.int, body_kind.int) };
        }
        return;
    }
    var out_k = body_kind;
    if (cs.hint) |h| {
        if (h != .int and try self.can_coerce_lossless(body_kind, h)) {
            try self.emit_coerce_lossless(body_kind, h);
            out_k = h;
        }
    }
    cs.out_kind = out_k;
}

pub fn step_case_after_body(
    self: *ExtCompiler,
    work: *ExprWork,
    cs: *CaseState,
    body_kind: ValKind,
) Err!void {
    assert(cs.idx <= cs.arms.len);
    assert(self.tape_start <= self.ops.items.len);
    try self.merge_case_branch_kind(cs, body_kind);
    try cs.end_jumps.append(self.ctx.gpa, try self.emit_jump(.{ .jump = 0 }));
    if (cs.skip_jump) |sj| {
        self.patch_jump(sj);
        cs.skip_jump = null;
    }
    try work.append(self.ctx.gpa, .{ .case_step = cs });
}

pub fn step_case_after_tail(self: *ExtCompiler, cs: *CaseState, last_kind: *ValKind) Err!void {
    assert(cs.idx <= cs.arms.len);
    assert(self.tape_start <= self.ops.items.len);
    try self.merge_case_branch_kind(cs, last_kind.*);
    self.patch_all(cs.end_jumps.items);
    last_kind.* = cs.out_kind.?;
}

pub fn step_junc(
    self: *ExtCompiler,
    work: *ExprWork,
    j: *JuncState,
    last_kind: *ValKind,
) Err!void {
    assert(j.idx <= j.terms.len);
    assert(self.tape_start <= self.ops.items.len);
    if (j.idx == j.terms.len) {
        try self.emit_quant_finish(j.is_all, j.exits.items);
        last_kind.* = .boolean;
        return;
    }
    const term = j.terms[j.idx];
    j.idx += 1;
    try work.append(self.ctx.gpa, .{ .junc_step = j });
    if (j.is_unchanged) {
        try work.append(self.ctx.gpa, .{ .unch_check = term });
    } else {
        try work.append(self.ctx.gpa, .{ .eval = .{ .term = term, .hint = .boolean } });
    }
}

pub fn step_quant_item(
    self: *ExtCompiler,
    work: *ExprWork,
    qs: *QuantState,
    last_kind: *ValKind,
) Err!void {
    assert(qs.idx <= qs.items.len);
    assert(self.tape_start <= self.ops.items.len);
    if (qs.idx == qs.items.len) {
        try self.emit_quant_finish(qs.is_forall, qs.exits.items);
        last_kind.* = .boolean;
        return;
    }
    const i = qs.idx;
    qs.idx += 1;
    const bt = try self.ctx.bind_bound(qs.body, qs.bound, qs.items[i]);
    if (qs.bit_offs) |offs| {
        const bit = offs[i];
        if (bit != no_quant_bit) {
            try self.emit(self.read_bit_op(bit));
            qs.skip_jump = try self.emit_jump(
                if (qs.negate_bits) .{ .jump_if_true = 0 } else .{ .jump_if_false = 0 },
            );
        }
    }
    try work.append(self.ctx.gpa, .{ .quant_step = qs });
    try work.append(self.ctx.gpa, .{ .eval = .{ .term = bt, .hint = .boolean } });
}

pub fn step_quant_after(
    self: *ExtCompiler,
    work: *ExprWork,
    qs: *QuantState,
    last_kind: *ValKind,
) Err!void {
    assert(qs.idx <= qs.items.len);
    try self.quant_body_after(qs.is_forall, &qs.exits, &qs.skip_jump, last_kind);
    try work.append(self.ctx.gpa, .{ .quant_item = qs });
    assert(qs.exits.items.len > 0);
}

/// Coerce a quantifier body to boolean and emit its short-circuit exit jump.
pub fn quant_body_after(
    self: *ExtCompiler,
    is_forall: bool,
    exits: *std.ArrayList(u32),
    skip_jump: *?u32,
    last_kind: *ValKind,
) Err!void {
    try self.emit_coerce_kind(last_kind.*, .boolean);
    const jop: GpuOp = if (is_forall) .{ .jump_if_false = 0 } else .{ .jump_if_true = 0 };
    try exits.append(self.ctx.gpa, try self.emit_jump(jop));
    if (skip_jump.*) |sk| {
        self.patch_jump(sk);
        skip_jump.* = null;
    }
    last_kind.* = .boolean;
    assert(exits.items.len > 0);
}

pub fn step_choose_item(
    self: *ExtCompiler,
    work: *ExprWork,
    cs: *ChooseState,
    last_kind: *ValKind,
) Err!void {
    assert(cs.idx <= cs.items.len);
    if (cs.idx == cs.items.len) {
        try self.emit(.bail);
        self.patch_all(cs.end_jumps.items);
        last_kind.* = cs.out_kind;
        return;
    }
    const it = cs.items[cs.idx];
    try self.emit(self.read_bit_item_op(it));
    const j_absent = try self.emit_jump(.{ .jump_if_false = 0 });
    try work.append(self.ctx.gpa, .{ .patch = j_absent });
    try work.append(self.ctx.gpa, .{ .choose_check = cs });
    const bt = try self.ctx.bind_bound(cs.pred, cs.bound, it.val);
    try work.append(self.ctx.gpa, .{ .eval = .{ .term = bt, .hint = .boolean } });
    assert(cs.idx < cs.items.len);
}

pub fn step_choose_check(
    self: *ExtCompiler,
    work: *ExprWork,
    cs: *ChooseState,
    last_kind: *ValKind,
) Err!void {
    assert(cs.idx < cs.items.len);
    try self.emit_coerce_kind(last_kind.*, .boolean);
    const it = cs.items[cs.idx];
    cs.idx += 1;
    const j_no = try self.emit_jump(.{ .jump_if_false = 0 });
    const out_val = if (cs.proj_field) |fnm|
        try extract_record_field(&self.ctx.env.pool, it.val, fnm)
    else
        it.val;
    const code = try self.encode_const_for_kind(out_val, cs.out_kind);
    try self.emit(.{ .push = code });
    try cs.end_jumps.append(self.ctx.gpa, try self.emit_jump(.{ .jump = 0 }));
    self.patch_jump(j_no);
    last_kind.* = cs.out_kind;
    // Patch the outer `j_absent` before continuing to next item
    if (work.items.len > 0 and work.items[work.items.len - 1] == .patch) {
        const p_task = work.pop().?;
        self.patch_jump(p_task.patch);
    }
    try work.append(self.ctx.gpa, .{ .choose_item = cs });
    assert(cs.idx <= cs.items.len);
}

pub fn step_set_mask(
    self: *ExtCompiler,
    work: *ExprWork,
    sm: *SetMaskState,
    last_kind: *ValKind,
) Err!void {
    assert(sm.idx <= sm.items.len);
    if (sm.idx == sm.items.len) {
        last_kind.* = sm.out_kind;
        return;
    }
    const bt = try self.ctx.bind_bound(sm.pred, sm.bound, sm.items[sm.idx]);
    try work.append(self.ctx.gpa, .{ .set_mask_or = sm });
    try work.append(self.ctx.gpa, .{ .eval = .{ .term = bt, .hint = .boolean } });
    assert(sm.idx < sm.items.len);
}

pub fn step_set_mask_or(
    self: *ExtCompiler,
    work: *ExprWork,
    sm: *SetMaskState,
    last_kind: *ValKind,
) Err!void {
    assert(sm.idx < sm.items.len);
    try self.emit_coerce_kind(last_kind.*, .boolean);
    sm.idx += 1;
    try self.emit_union_bit_if(sm.idx - 1);
    last_kind.* = sm.out_kind;
    try work.append(self.ctx.gpa, .{ .set_mask_item = sm });
    assert(sm.idx <= sm.items.len);
}

pub fn begin_box_unchanged(
    self: *ExtCompiler,
    work: *ExprWork,
    vterm: Term,
    last_kind: *ValKind,
) Err!void {
    assert(vterm.node < self.ctx.store.nodes.items.len);
    assert(self.prime_depth <= 8);
    try self.emit_coerce_kind(last_kind.*, .boolean);
    const hit = try self.emit_jump(.{ .jump_if_true = 0 });
    try work.append(self.ctx.gpa, .{ .box_after_unch = hit });
    try self.push_unchanged_check(work, vterm, last_kind);
}

pub fn push_unchanged_check(
    self: *ExtCompiler,
    work: *ExprWork,
    raw_v: Term,
    last_kind: *ValKind,
) Err!void {
    assert(raw_v.node < self.ctx.store.nodes.items.len);
    assert(self.prime_depth < 8);
    const vt = try self.ctx.expand(raw_v);
    const n = self.ctx.expr(vt);
    if (n == .op and n.op.kind == .tuple) {
        const xs = self.ctx.args(n.op.args);
        const terms = try self.ctx.gpa.alloc(Term, xs.len);
        for (xs, terms) |x, *dst| dst.* = vt.with(x);
        const js = try self.ctx.gpa.create(JuncState);
        js.* = .{ .terms = terms, .is_all = true, .is_unchanged = true };
        try work.append(self.ctx.gpa, .{ .junc = js });
        return;
    }
    if (try self.try_compile_composite_eq(work, vt, vt, true, false, false, last_kind)) return;
    self.prime_depth += 1;
    try work.append(self.ctx.gpa, .{ .eq_cmp = .{ .rhs = vt } });
    try work.append(self.ctx.gpa, .prime_pop);
    try work.append(self.ctx.gpa, .{ .eval = .{ .term = vt, .hint = null } });
}

pub fn emit_enum_field_proj(self: *ExtCompiler, fname: ast.StrId, last_kind: *ValKind) Err!void {
    assert(fname < self.ctx.env.strings.count());
    if (last_kind.* != .enum_vals) return error.Bail;
    const recs = last_kind.enum_vals;
    assert(recs.len > 0);
    const p = &self.ctx.env.pool;
    const field_vals = try self.ctx.gpa.alloc(?Id, recs.len);
    var valid: std.ArrayList(Id) = .empty;
    var valid_mask: u64 = 0;
    for (recs, field_vals, 0..) |rv, *dst, idx| {
        if (extract_record_field(p, rv, fname)) |fv| {
            dst.* = fv;
            try valid.append(self.ctx.gpa, fv);
            if (idx < 64) valid_mask |= @as(u64, 1) << @intCast(idx);
        } else |_| {
            dst.* = null;
        }
    }
    if (valid.items.len == 0) return error.Bail;
    if (valid.items.len < recs.len) {
        try self.emit(.dup);
        if (recs.len <= 64) {
            try self.emit(.{ .int_in_bit_mask = .{ .base = 0, .mask = valid_mask } });
        } else {
            const ok_start: u32 = @intCast(self.tables.values.items.len);
            for (field_vals) |fv| {
                try self.tables.values.append(self.ctx.gpa, @intFromBool(fv != null));
            }
            try self.emit(.{ .lut_lookup = .{ .start = ok_start, .len = @intCast(recs.len) } });
        }
        try self.emit_bail_unless();
    }
    const out_kind = try infer_slice_val_kind(self.ctx.gpa, p, valid.items);
    const start: u32 = @intCast(self.tables.values.items.len);
    for (field_vals) |fv| {
        const enc: u64 = if (fv) |v| try self.encode_const_for_kind(v, out_kind) else 0;
        try self.tables.values.append(self.ctx.gpa, enc);
    }
    try self.emit(.{ .lut_lookup = .{ .start = start, .len = @intCast(recs.len) } });
    last_kind.* = out_kind;
}

pub fn emit_fold_lut(
    self: *ExtCompiler,
    univ: []const Id,
    def_id: ast.DefId,
    def_scope: u32,
    last_kind: *ValKind,
) Err!void {
    assert(univ.len <= max_fold_univ);
    const count: usize = @as(usize, 1) << @intCast(univ.len);
    const d = self.ctx.store.defs.items[def_id];
    const params = ast.AstStore.get_slice(ast.Param, &self.ctx.store.params, d.params);
    if (params.len != 1) return error.Bail;
    const base_env = self.ctx.env.scopes.items[def_scope].root;
    const results = try self.ctx.gpa.alloc(Id, count);
    var buf: [max_fold_univ]Id = undefined;
    for (0..count) |mask| {
        var n: usize = 0;
        for (univ, 0..) |u_id, bi| {
            if ((mask & (@as(usize, 1) << @intCast(bi))) != 0) {
                buf[n] = u_id;
                n += 1;
            }
        }
        const set_id = try self.ctx.mk_set(buf[0..n]);
        const pname = params[0].name;
        const cell = try self.ctx.emit_cell(base_env, pname, .val, set_id, 0);
        const val = (try self.ctx.eval_const(.{ .node = d.body, .env = cell })) orelse
            return error.Bail;
        results[mask] = val;
    }
    const out_kind = try infer_slice_val_kind(self.ctx.gpa, &self.ctx.env.pool, results);
    const start: u32 = @intCast(self.tables.values.items.len);
    for (results) |rv| {
        try self.tables.values.append(
            self.ctx.gpa,
            try self.encode_const_for_kind(rv, out_kind),
        );
    }
    try self.emit(.{ .lut_lookup = .{ .start = start, .len = @intCast(count) } });
    last_kind.* = out_kind;
    assert(count == @as(usize, 1) << @intCast(univ.len));
}

pub fn step_dyn_rec(
    self: *ExtCompiler,
    work: *ExprWork,
    dr: *DynRecState,
    last_kind: *ValKind,
) Err!void {
    const count = if (dr.is_tuple) dr.tuple_nodes.len else dr.field_nodes.len;
    assert(dr.idx <= count);
    assert(dr.target_elems.len > 0);
    while (dr.idx < count) {
        const fi = dr.idx;
        dr.idx += 1;
        const node_id = if (dr.is_tuple) dr.tuple_nodes[fi] else blk: {
            dr.field_names[fi] = dr.field_nodes[fi].name;
            break :blk dr.field_nodes[fi].node;
        };
        const ft = dr.term.with(node_id);
        if (try self.ctx.eval_const(ft)) |cv| {
            dr.const_vals[fi] = cv;
            continue;
        }
        dr.const_vals[fi] = null;
        dr.cur_field_idx = fi;
        try work.append(self.ctx.gpa, .{ .dyn_rec_after = dr });
        try work.append(self.ctx.gpa, .{ .eval = .{ .term = ft, .hint = null } });
        return;
    }
    try self.finish_dyn_rec(dr, last_kind);
    if (dr.patch_bit_after) try self.emit(.patch_bit_set_dyn);
}

pub fn step_dyn_rec_after(
    self: *ExtCompiler,
    work: *ExprWork,
    dr: *DynRecState,
    vk: ValKind,
) Err!void {
    const count = if (dr.is_tuple) dr.tuple_nodes.len else dr.field_nodes.len;
    assert(dr.cur_field_idx < count);
    const card = val_kind_card(vk) orelse return error.Bail;
    dr.prod *= card;
    if (dr.prod > max_lut_prod) return error.Bail;
    if (vk == .int and vk.int.lo != 0) {
        try self.emit(.{ .push = ir.int_value(vk.int.lo) });
        try self.emit(.int_sub);
    }
    if (dr.dyn_indices.items.len > 0) {
        if (self.next_local >= 15) return error.Bail;
        const tmp = self.next_local;
        try self.emit(.{ .store_local = tmp });
        try self.emit(.{ .push = ir.int_value(@intCast(card)) });
        try self.emit(.int_mul);
        try self.emit(.{ .load_local = tmp });
        try self.emit(.int_add);
    }
    try dr.dyn_indices.append(self.ctx.gpa, dr.cur_field_idx);
    try dr.dyn_kinds.append(self.ctx.gpa, vk);
    try dr.dyn_cards.append(self.ctx.gpa, card);
    try work.append(self.ctx.gpa, .{ .dyn_rec_idx = dr });
    assert(dr.dyn_indices.items.len == dr.dyn_cards.items.len);
}

pub fn finish_dyn_rec(self: *ExtCompiler, dr: *const DynRecState, last_kind: *ValKind) Err!void {
    if (dr.dyn_indices.items.len == 0) return error.Bail;
    assert(dr.prod <= max_lut_prod);
    assert(dr.dyn_indices.items.len == dr.dyn_cards.items.len);
    const p = &self.ctx.env.pool;
    const count = if (dr.is_tuple) dr.tuple_nodes.len else dr.field_names.len;
    const fvals = try self.ctx.gpa.alloc(Id, count);
    const start: u32 = @intCast(self.tables.values.items.len);
    for (0..dr.prod) |flat| {
        for (dr.const_vals, fvals) |cv, *dst| {
            if (cv) |v| dst.* = v;
        }
        var rem = flat;
        var di = dr.dyn_indices.items.len;
        while (di > 0) {
            di -= 1;
            const card = dr.dyn_cards.items[di];
            const digit = rem % card;
            rem /= card;
            const fi = dr.dyn_indices.items[di];
            fvals[fi] = switch (dr.dyn_kinds.items[di]) {
                .boolean => p.mk_bool(digit != 0),
                .int => |r| try self.ctx.mk_int(@as(i64, r.lo) + @as(i64, @intCast(digit))),
                .enum_vals => |xs| xs[digit],
                .narrow_set => return error.Bail,
            };
        }
        const item_v = if (dr.is_tuple)
            p.mk_tuple(fvals) catch |err| return map_eval_err(err)
        else
            p.mk_record(dr.field_names, fvals) catch |err| return map_eval_err(err);
        const found = try self.ctx.find_val(dr.target_elems, item_v);
        const code: u64 = if (found) |idx|
            (if (dr.is_wide_bitset) @as(u64, dr.target_base_off) + idx else idx)
        else
            0xFFFF;
        try self.tables.values.append(self.ctx.gpa, code);
    }
    try self.emit(.{ .lut_lookup = .{ .start = start, .len = @intCast(dr.prod) } });
    last_kind.* = if (dr.is_wide_bitset)
        .{ .int = .{ .lo = 0, .hi = 511 } }
    else
        .{ .enum_vals = dr.target_elems };
}

pub fn try_emit_bound_sym(
    self: *ExtCompiler,
    work: *ExprWork,
    n: ast.Expr,
    hint: ?ValKind,
    last_kind: *ValKind,
) Err!bool {
    if (n != .ident or n.ident.module_alias != none) return false;
    const sb = self.lookup_sym(n.ident.name) orelse return false;
    switch (sb.kind) {
        .local_val => |lv| {
            try self.emit(.{ .load_local = lv.slot });
            last_kind.* = lv.vk;
        },
        .term_alias => |al| try self.push_eval(work, al, hint),
        .filtered_set => return error.Bail,
    }
    return true;
}
