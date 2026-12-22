//! `ExprLowerer` IF, records, function definition/application and EXCEPT over CoreIR.
const std = @import("std");
const assert = std.debug.assert;
const btor2_lowerer = @import("btor2_lowerer.zig");
const btor2_types = @import("btor2_types.zig");
const core_ir = @import("core_ir.zig");
const intern = @import("intern.zig");
const value = @import("value.zig");

const Binder = btor2_types.Binder;
const BtorError = btor2_types.BtorError;
const ExprId = core_ir.ExprId;
const ExprLowerer = btor2_lowerer.ExprLowerer;
const LowerFrame = btor2_types.LowerFrame;
const RecFieldVal = btor2_types.RecFieldVal;
const StrId = intern.StrId;
const SymVal = btor2_types.SymVal;
const ValueId = value.ValueId;
const find_rec_field = btor2_lowerer.find_rec_field;
const find_val_index = btor2_lowerer.find_val_index;
const invalid = intern.invalid_id;

pub fn step_if_cond(self: *ExprLowerer, fr: LowerFrame) BtorError!void {
    const ir = &self.model.ir;
    const cond = try self.as_bool(self.vstack.pop().?);
    assert(fr.expr < ir.tags.len);
    assert(ir.tags[fr.expr] == .if_expr);
    const then_br = ir.b[fr.expr];
    const else_br = ir.c[fr.expr];
    if (cond == self.b.one1) {
        try self.push_expr(.expr, then_br);
        return;
    }
    if (cond == self.b.zero1) {
        try self.push_expr(.expr, else_br);
        return;
    }
    try self.frames.append(self.arena, .{
        .kind = .if_then,
        .expr = fr.expr,
        .extra_a = cond,
    });
    try self.push_expr(.expr, then_br);
}

pub fn step_if_then(self: *ExprLowerer, fr: LowerFrame) BtorError!void {
    const ir = &self.model.ir;
    assert(self.vstack.items.len >= 1);
    assert(self.b.width_of(fr.extra_a) == 1);
    const then_v = self.vstack.pop().?;
    try self.frames.append(self.arena, .{
        .kind = .if_else,
        .expr = fr.expr,
        .extra_a = fr.extra_a,
        .sym_acc = then_v,
    });
    try self.push_expr(.expr, ir.c[fr.expr]);
}

pub fn step_if_else(self: *ExprLowerer, fr: LowerFrame) BtorError!void {
    assert(fr.sym_acc != null);
    assert(self.vstack.items.len >= 1);
    const else_v = self.vstack.pop().?;
    const merged = try self.sym_ite(fr.extra_a, fr.sym_acc.?, else_v);
    try self.vstack.append(self.arena, merged);
}

pub fn sym_ite(self: *ExprLowerer, cond: u32, yes: SymVal, no: SymVal) BtorError!SymVal {
    assert(self.b.width_of(cond) == 1);
    assert(self.b.bv1 == 1);
    if (cond == self.b.one1) return yes;
    if (cond == self.b.zero1) return no;
    if (try self.sym_ite_leaf(cond, yes, no)) |res| return res;
    if (yes == .bv_set) return self.sym_ite_set_const(cond, yes.bv_set, no, false);
    if (no == .bv_set) return self.sym_ite_set_const(cond, no.bv_set, yes, true);
    return self.sym_ite_compound(cond, yes, no);
}

pub fn sym_ite_leaf(self: *ExprLowerer, cond: u32, yes: SymVal, no: SymVal) BtorError!?SymVal {
    assert(self.b.width_of(cond) == 1);
    assert(self.b.bv1 == 1);
    if (yes == .bv_bool and no == .bv_bool) {
        return .{ .bv_bool = try self.b.ite(cond, yes.bv_bool, no.bv_bool) };
    }
    if (yes == .bv_int and no == .bv_int) {
        return .{ .bv_int = try self.b.ite(cond, yes.bv_int, no.bv_int) };
    }
    if (yes == .bv_enum and no == .bv_enum and yes.bv_enum.vals.ptr == no.bv_enum.vals.ptr and
        yes.bv_enum.vals.len == no.bv_enum.vals.len)
    {
        return .{ .bv_enum = .{
            .nid = try self.b.ite(cond, yes.bv_enum.nid, no.bv_enum.nid),
            .vals = yes.bv_enum.vals,
        } };
    }
    if (yes == .bv_enum and no == .const_val) {
        return try self.sym_ite_enum_const(cond, yes.bv_enum, no.const_val, false);
    }
    if (no == .bv_enum and yes == .const_val) {
        return try self.sym_ite_enum_const(cond, no.bv_enum, yes.const_val, true);
    }
    if (yes == .const_val and no == .const_val) {
        if (self.pool.value_eq(yes.const_val, no.const_val) catch |e|
            if (e == error.OutOfMemory) return error.OutOfMemory else false) return yes;
        const vals = try self.arena.alloc(ValueId, 2);
        vals[0] = no.const_val;
        vals[1] = yes.const_val;
        return .{ .bv_enum = .{ .nid = cond, .vals = vals } };
    }
    if (yes == .bv_set and no == .bv_set and yes.bv_set.vals.ptr == no.bv_set.vals.ptr and
        yes.bv_set.vals.len == no.bv_set.vals.len)
    {
        return .{ .bv_set = .{
            .nid = try self.b.ite(cond, yes.bv_set.nid, no.bv_set.nid),
            .vals = yes.bv_set.vals,
        } };
    }
    return null;
}

pub fn sym_ite_enum_const(
    self: *ExprLowerer,
    cond: u32,
    bv: anytype,
    cv: ValueId,
    flip: bool,
) BtorError!SymVal {
    assert(self.b.width_of(cond) == 1);
    assert(bv.vals.len > 0);
    const idx = (try find_val_index(self.pool, bv.vals, cv)) orelse
        return error.Unsupported;
    const cn = try self.b.const_u64(self.b.width_of(bv.nid), idx);
    const t_nid = if (flip) cn else bv.nid;
    const f_nid = if (flip) bv.nid else cn;
    return .{ .bv_enum = .{
        .nid = try self.b.ite(cond, t_nid, f_nid),
        .vals = bv.vals,
    } };
}

pub fn sym_ite_set_const(
    self: *ExprLowerer,
    cond: u32,
    bv: anytype,
    other: SymVal,
    flip: bool,
) BtorError!SymVal {
    assert(self.b.width_of(cond) == 1);
    assert(self.b.bv1 == 1);
    const ms = (try self.const_set_as_mask_checked(other, bv.vals)) orelse
        return error.Unsupported;
    if (ms.all_in_univ != self.b.one1) return error.Unsupported;
    const t_nid = if (flip) ms.mask else bv.nid;
    const f_nid = if (flip) bv.nid else ms.mask;
    return .{ .bv_set = .{
        .nid = try self.b.ite(cond, t_nid, f_nid),
        .vals = bv.vals,
    } };
}

pub fn sym_ite_compound(self: *ExprLowerer, cond: u32, yes: SymVal, no: SymVal) BtorError!SymVal {
    assert(self.b.width_of(cond) == 1);
    assert(self.pool.consistent());
    if (yes == .record and no == .record and yes.record.len == no.record.len) {
        const out = try self.arena.alloc(RecFieldVal, yes.record.len);
        for (yes.record, 0..) |fy, i| {
            const fn_v = find_rec_field(no.record, fy.name) orelse return error.Unsupported;
            out[i] = .{ .name = fy.name, .val = try self.sym_ite_scalar(cond, fy.val, fn_v) };
        }
        return .{ .record = out };
    }
    if (yes == .fcn and no == .fcn and yes.fcn.keys.len == no.fcn.keys.len) {
        const out = try self.arena.alloc(SymVal, yes.fcn.vals.len);
        for (yes.fcn.keys, 0..) |ky, i| {
            const j = (try find_val_index(self.pool, no.fcn.keys, ky)) orelse
                return error.Unsupported;
            out[i] = try self.sym_ite_scalar(cond, yes.fcn.vals[i], no.fcn.vals[j]);
        }
        return .{ .fcn = .{ .keys = yes.fcn.keys, .vals = out } };
    }
    if (yes == .seq and no == .seq and yes.seq.vals.len == no.seq.vals.len) {
        const out = try self.arena.alloc(SymVal, yes.seq.vals.len);
        const len_nid = try self.b.ite(cond, yes.seq.len_nid, no.seq.len_nid);
        for (yes.seq.vals, 0..) |vy, i| {
            out[i] = try self.sym_ite_scalar(cond, vy, no.seq.vals[i]);
        }
        return .{ .seq = .{ .len_nid = len_nid, .vals = out } };
    }
    return error.Unsupported;
}

pub fn sym_ite_scalar(self: *ExprLowerer, cond: u32, yes: SymVal, no: SymVal) BtorError!SymVal {
    assert(self.b.width_of(cond) == 1);
    assert(self.b.bv1 == 1);
    return (try self.sym_ite_leaf(cond, yes, no)) orelse error.Unsupported;
}

pub fn start_record(self: *ExprLowerer, id: ExprId) BtorError!void {
    const ir = &self.model.ir;
    assert(id < ir.tags.len);
    assert(ir.tags[id] == .record);
    const fns = ir.fields_slice(ir.a[id], ir.b[id]);
    assert(fns.len <= 64);
    try self.frames.append(self.arena, .{
        .kind = .rec_field,
        .expr = id,
        .total = @intCast(fns.len),
    });
    var i = fns.len;
    while (i > 0) {
        i -= 1;
        try self.push_expr(.expr, fns[i].expr);
    }
}

pub fn step_rec_field(self: *ExprLowerer, fr: LowerFrame) BtorError!void {
    const ir = &self.model.ir;
    assert(fr.expr < ir.tags.len);
    const fns = ir.fields_slice(ir.a[fr.expr], ir.b[fr.expr]);
    assert(self.vstack.items.len >= fns.len);
    const base = self.vstack.items.len - fns.len;
    const out = try self.arena.alloc(RecFieldVal, fns.len);
    for (fns, 0..) |fn_n, i| {
        out[i] = .{ .name = fn_n.name, .val = self.vstack.items[base + i] };
    }
    self.vstack.shrinkRetainingCapacity(base);
    try self.vstack.append(self.arena, .{ .record = out });
}

pub fn step_field_access(self: *ExprLowerer, fr: LowerFrame) BtorError!void {
    assert(self.vstack.items.len >= 1);
    assert(fr.extra_a != invalid);
    const rec = self.vstack.pop().?;
    const field: StrId = fr.extra_a;
    if (rec == .record) {
        const v = find_rec_field(rec.record, field) orelse return error.Unsupported;
        try self.vstack.append(self.arena, v);
        return;
    }
    if (rec == .const_val and self.pool.tag(rec.const_val) == .record) {
        const v = self.pool.record_field_fast(rec.const_val, field) orelse
            return error.Unsupported;
        try self.vstack.append(self.arena, try self.sym_from_const(v));
        return;
    }
    return error.Unsupported;
}

pub fn start_fcn_def(self: *ExprLowerer, id: ExprId) BtorError!void {
    const ir = &self.model.ir;
    assert(id < ir.tags.len);
    assert(ir.tags[id] == .fcn_def);
    const fd = ir.fcn_defs[ir.a[id]];
    if (fd.rec_sym != invalid) return error.Unsupported;
    try self.push_bound(.{
        .kind = .bound_set,
        .expr = id,
        .extra_b = @backingInt(Binder.fcn_def),
    }, fd.set_expr);
}

pub fn fcn_def_body(self: *ExprLowerer, fr: LowerFrame, elems: []const ValueId) BtorError!void {
    const ir = &self.model.ir;
    const fd = ir.fcn_defs[ir.a[fr.expr]];
    assert(fd.body < ir.tags.len);
    if (elems.len == 0 or elems.len > 64) return error.Unsupported;
    try self.begin_elem_iter(.{
        .kind = .fcn_def_step,
        .expr = fr.expr,
        .total = @intCast(elems.len),
        .extra_b = fd.sym,
        .vals_ptr = elems,
    }, 0, fd.body);
}

/// Opens an element loop: marks the locals stack (`extra_a`) and runs `step_elem_iter` for
/// element `idx` of `proto.vals_ptr`; `proto.extra_b` is the loop variable's `SymId`.
pub fn begin_elem_iter(
    self: *ExprLowerer,
    proto: LowerFrame,
    idx: u32,
    body: ExprId,
) BtorError!void {
    assert(idx < proto.vals_ptr.len);
    assert(proto.extra_b != invalid);
    var fr = proto;
    fr.extra_a = @intCast(self.locals.items.len);
    try self.step_elem_iter(fr, idx, fr.sym_acc, body);
}

/// Pushes `fr` re-aimed at element `idx` (with accumulator `acc`), binds the loop variable
/// to that element and lowers `body`; the next `step_*` pops the locals back to `extra_a`.
pub fn step_elem_iter(
    self: *ExprLowerer,
    fr: LowerFrame,
    idx: u32,
    acc: ?SymVal,
    body: ExprId,
) BtorError!void {
    assert(idx < fr.vals_ptr.len);
    assert(fr.extra_a <= self.locals.items.len);
    var next = fr;
    next.idx = idx;
    next.sym_acc = acc;
    try self.frames.append(self.arena, next);
    try self.locals.append(self.arena, .{
        .sym = fr.extra_b,
        .val = try self.sym_from_const(fr.vals_ptr[idx]),
    });
    try self.push_expr(.expr, body);
}

pub fn step_fcn_def(self: *ExprLowerer, fr: LowerFrame) BtorError!void {
    assert(fr.idx < fr.total);
    assert(fr.vals_ptr.len == fr.total);
    self.locals.shrinkRetainingCapacity(fr.extra_a);
    const next_idx = fr.idx + 1;
    if (next_idx < fr.total) {
        const ir = &self.model.ir;
        return self.step_elem_iter(fr, next_idx, null, ir.fcn_defs[ir.a[fr.expr]].body);
    }
    assert(self.vstack.items.len >= fr.total);
    const base = self.vstack.items.len - fr.total;
    const vals = try self.arena.dupe(SymVal, self.vstack.items[base..]);
    self.vstack.shrinkRetainingCapacity(base);
    try self.vstack.append(self.arena, .{ .fcn = .{ .keys = fr.vals_ptr, .vals = vals } });
}

pub fn start_fcn_apply(self: *ExprLowerer, id: ExprId) BtorError!void {
    const ir = &self.model.ir;
    assert(id < ir.tags.len);
    assert(ir.tags[id] == .fcn_apply);
    const args = ir.ids_slice(ir.b[id], ir.c[id]);
    assert(args.len >= 1);
    if (args.len != 1) return error.Unsupported;
    try self.push_expr(.fcn_apply_eval, id);
    try self.push_expr(.expr, args[0]);
    try self.push_expr(.expr, ir.a[id]);
}

pub fn step_fcn_apply(self: *ExprLowerer, fr: LowerFrame) BtorError!void {
    assert(fr.expr < self.model.ir.tags.len);
    assert(self.vstack.items.len >= 2);
    const key = self.vstack.pop().?;
    const fcn = self.vstack.pop().?;
    const out = try self.apply_fcn_val(fcn, key);
    try self.vstack.append(self.arena, out);
}

pub fn apply_fcn_val(self: *ExprLowerer, fcn: SymVal, key: SymVal) BtorError!SymVal {
    assert(self.b.bv1 == 1);
    assert(self.int_width >= 16);
    if (fcn == .fcn) {
        if (fcn.fcn.keys.len == 0) return error.Unsupported;
        if (try self.const_of_sym(key)) |ck| {
            const idx = (try find_val_index(self.pool, fcn.fcn.keys, ck)) orelse
                return error.Unsupported;
            return fcn.fcn.vals[idx];
        }
        var acc = fcn.fcn.vals[fcn.fcn.vals.len - 1];
        var i = fcn.fcn.keys.len - 1;
        while (i > 0) {
            i -= 1;
            const eq = try self.sym_eq(key, try self.sym_from_const(fcn.fcn.keys[i]));
            acc = try self.sym_ite(eq, fcn.fcn.vals[i], acc);
        }
        return acc;
    }
    if (fcn == .seq) {
        if (fcn.seq.vals.len == 0) return error.Unsupported;
        const k_int = try self.as_int(key);
        var acc = fcn.seq.vals[0];
        for (fcn.seq.vals, 0..) |sv, i| {
            const ic = try self.b.const_i64(self.int_width, @intCast(i + 1));
            const eq = try self.b.cmp_op(.eq, k_int, ic);
            acc = try self.sym_ite(eq, sv, acc);
        }
        return acc;
    }
    if (fcn == .const_val) {
        if (try self.const_of_sym(key)) |ck| {
            const v = try self.pool.fcn_apply(fcn.const_val, ck);
            return self.sym_from_const(v);
        }
    }
    return error.Unsupported;
}

pub fn step_except_base(self: *ExprLowerer, fr: LowerFrame) BtorError!void {
    assert(fr.expr < self.model.ir.tags.len);
    assert(self.vstack.items.len >= 1);
    const base_v = self.vstack.pop().?;
    try self.start_except_one(fr.expr, base_v);
}

pub fn start_except_one(self: *ExprLowerer, id: ExprId, cur_val: SymVal) BtorError!void {
    const ir = &self.model.ir;
    assert(id < ir.tags.len);
    assert(ir.tags[id] == .except_one);
    const es = ir.except_steps[ir.a[id]];
    if (ir.syms[es.val_sym].nxt_phase_lost) return error.Unsupported;
    if (es.is_field) {
        if (cur_val != .record) return error.Unsupported;
        const old = find_rec_field(cur_val.record, es.key_or_field) orelse
            return error.Unsupported;
        const lmark: u32 = @intCast(self.locals.items.len);
        try self.locals.append(self.arena, .{ .sym = es.val_sym, .val = old });
        try self.frames.append(self.arena, .{
            .kind = .except_val,
            .expr = id,
            .extra_a = es.key_or_field,
            .extra_b = lmark,
            .flag = true,
            .sym_acc = cur_val,
        });
        try self.push_expr(.expr, es.val_expr);
        return;
    }
    try self.frames.append(self.arena, .{
        .kind = .except_key,
        .expr = id,
        .sym_acc = cur_val,
    });
    try self.push_expr(.expr, es.key_or_field);
}

pub fn step_except_key(self: *ExprLowerer, fr: LowerFrame) BtorError!void {
    const ir = &self.model.ir;
    assert(self.vstack.items.len >= 1);
    assert(fr.sym_acc != null);
    const key = self.vstack.pop().?;
    const base_v = fr.sym_acc.?;
    const es = ir.except_steps[ir.a[fr.expr]];
    const old = try self.apply_fcn_val(base_v, key);
    const lmark: u32 = @intCast(self.locals.items.len);
    try self.locals.append(self.arena, .{ .sym = es.val_sym, .val = old });
    try self.vstack.append(self.arena, key);
    try self.frames.append(self.arena, .{
        .kind = .except_val,
        .expr = fr.expr,
        .extra_b = lmark,
        .flag = false,
        .sym_acc = base_v,
    });
    try self.push_expr(.expr, es.val_expr);
}

pub fn step_except_val(self: *ExprLowerer, fr: LowerFrame) BtorError!void {
    assert(fr.extra_b <= self.locals.items.len);
    assert(self.vstack.items.len >= 1);
    self.locals.shrinkRetainingCapacity(fr.extra_b);
    const new_v = self.vstack.pop().?;
    const base_v = fr.sym_acc.?;
    const updated: SymVal = if (fr.flag) blk: {
        const out = try self.arena.dupe(RecFieldVal, base_v.record);
        for (out) |*f| {
            if (f.name == fr.extra_a) f.val = new_v;
        }
        break :blk .{ .record = out };
    } else blk: {
        const key = self.vstack.pop().?;
        break :blk try self.apply_except_fcn(base_v, key, new_v);
    };
    try self.vstack.append(self.arena, updated);
}

pub fn apply_except_fcn(
    self: *ExprLowerer,
    base: SymVal,
    key: SymVal,
    val: SymVal,
) BtorError!SymVal {
    assert(self.b.bv1 == 1);
    assert(self.int_width >= 16);
    if (base == .fcn) {
        const out = try self.arena.dupe(SymVal, base.fcn.vals);
        if (try self.const_of_sym(key)) |ck| {
            if (try find_val_index(self.pool, base.fcn.keys, ck)) |idx| {
                out[idx] = val;
            }
            return .{ .fcn = .{ .keys = base.fcn.keys, .vals = out } };
        }
        for (base.fcn.keys, 0..) |k, i| {
            const eq = try self.sym_eq(key, try self.sym_from_const(k));
            out[i] = try self.sym_ite(eq, val, out[i]);
        }
        return .{ .fcn = .{ .keys = base.fcn.keys, .vals = out } };
    }
    if (base == .seq) {
        const out = try self.arena.dupe(SymVal, base.seq.vals);
        const k_int = try self.as_int(key);
        for (out, 0..) |*slot, i| {
            const ic = try self.b.const_i64(self.int_width, @intCast(i + 1));
            const eq = try self.b.cmp_op(.eq, k_int, ic);
            slot.* = try self.sym_ite(eq, val, slot.*);
        }
        return .{ .seq = .{ .len_nid = base.seq.len_nid, .vals = out } };
    }
    return error.Unsupported;
}
