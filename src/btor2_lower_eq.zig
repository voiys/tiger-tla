//! `ExprLowerer` boolean frames, equality, membership and set algebra over CoreIR.
const std = @import("std");
const core_ir = @import("core_ir.zig");
const btor2_limits = @import("btor2_limits.zig");
const btor2_lowerer = @import("btor2_lowerer.zig");
const btor2_types = @import("btor2_types.zig");
const value = @import("value.zig");
const assert = std.debug.assert;

const BoolCall = btor2_types.BoolCall;
const BoolFrame = btor2_types.BoolFrame;
const BoolNext = btor2_types.BoolNext;
const BtorError = btor2_types.BtorError;
const Bv256 = btor2_types.Bv256;
const CoreOp = core_ir.CoreOp;
const ExprLowerer = btor2_lowerer.ExprLowerer;
const RecFieldVal = btor2_types.RecFieldVal;
const SymVal = btor2_types.SymVal;
const ValueId = value.ValueId;
const find_rec_field = btor2_lowerer.find_rec_field;
const find_val_index = btor2_lowerer.find_val_index;
const max_bool_frames = btor2_limits.max_bool_frames;
const max_bool_steps = btor2_limits.max_bool_steps;
const max_bv_bits = btor2_types.max_bv_bits;
const none_val = value.none;

/// Runs one equality / membership query on the explicit `bool_frames` stack: at most
/// `max_bool_frames` suspended queries and `max_bool_steps` transitions, else Unsupported.
/// Nodes are emitted in the order the per-kind folds of `bool_child`/`bool_combine` give.
pub fn bool_run(self: *ExprLowerer, call: BoolCall) BtorError!u32 {
    const base = self.bool_frames.items.len;
    assert(base <= max_bool_frames);
    errdefer self.bool_frames.shrinkRetainingCapacity(base);
    var pending: ?BoolCall = call;
    var result: ?u32 = null;
    var steps: u32 = 0;
    while (steps < max_bool_steps) : (steps += 1) {
        if (pending) |c| {
            pending = null;
            result = try self.bool_open(c);
        }
        const depth = self.bool_frames.items.len;
        if (depth == base) return result.?;
        if (depth - base > max_bool_frames) return error.Unsupported;
        const top = &self.bool_frames.items[depth - 1];
        switch (try self.bool_advance(top, result)) {
            .call => |c| pending = c,
            .done => |r| {
                self.bool_frames.shrinkRetainingCapacity(depth - 1);
                result = r;
            },
        }
    }
    return error.Unsupported;
}

/// Starts `call`: returns its node when it needs no sub-query, else pushes a frame.
pub fn bool_open(self: *ExprLowerer, call: BoolCall) BtorError!?u32 {
    assert(self.b.bv1 == 1);
    assert(self.int_width >= 16);
    return switch (call) {
        .eq => |p| self.open_eq(p[0], p[1]),
        .in_set => |p| self.open_in_set(p[0], p[1]),
        .subseteq => |p| self.open_subseteq(p[0], p[1]),
        .in_const => |p| self.eval_in_const_set(p.elem, p.set_v),
    };
}

pub fn bool_push(self: *ExprLowerer, fr: BoolFrame) BtorError!?u32 {
    assert(fr.acc >= 1);
    assert(fr.idx == 0);
    try self.bool_frames.append(self.arena, fr);
    return null;
}

/// Feeds the pending child's node `child` (null on entry) into `fr`, then either asks for
/// the next child or finishes with the fold.
pub fn bool_advance(self: *ExprLowerer, fr: *BoolFrame, child: ?u32) BtorError!BoolNext {
    assert(fr.idx <= fr.total);
    assert(fr.acc >= 1);
    if (child) |r| {
        assert(fr.idx < fr.total);
        try self.bool_combine(fr, r);
        fr.idx += 1;
    }
    if (fr.idx == fr.total) return .{ .done = fr.acc };
    return self.bool_child(fr);
}

pub fn bool_combine(self: *ExprLowerer, fr: *BoolFrame, r: u32) BtorError!void {
    assert(r >= 1);
    assert(self.b.width_of(r) == 1);
    const b = self.b;
    switch (fr.kind) {
        .enum_other, .in_bv => {
            fr.acc = try b.bin_same(.or_op, fr.acc, try b.bin_same(.and_op, fr.pre, r));
        },
        .in_elems, .in_sym_set => fr.acc = try b.bin_same(.or_op, fr.acc, r),
        .rec_rec, .rec_const, .fcn_fcn, .in_fcn_set, .sub_const, .sub_sym_set => {
            fr.acc = try b.bin_same(.and_op, fr.acc, r);
        },
        .seq_seq, .sub_bv => {
            fr.acc = try b.bin_same(.and_op, fr.acc, try b.cmp_op(.implies, fr.pre, r));
        },
        .set_set => if (fr.idx == 0) {
            fr.pre = r;
        } else {
            fr.acc = try b.bin_same(.and_op, fr.pre, r);
        },
    }
}

/// Emits the nodes that precede child `fr.idx` (into `fr.pre`) and names the child query;
/// a missing field or key finishes the frame early with FALSE.
pub fn bool_child(self: *ExprLowerer, fr: *BoolFrame) BtorError!BoolNext {
    const i = fr.idx;
    assert(i < fr.total);
    assert(self.int_width >= 16);
    switch (fr.kind) {
        .enum_other => {
            const e = fr.a.bv_enum;
            const w = self.b.width_of(e.nid);
            fr.pre = try self.b.cmp_op(.eq, e.nid, try self.b.const_u64(w, i));
            return .{ .call = .{ .eq = .{ try self.sym_from_const(e.vals[i]), fr.b } } };
        },
        .set_set => return .{ .call = .{
            .subseteq = if (i == 0) .{ fr.a, fr.b } else .{ fr.b, fr.a },
        } },
        .rec_rec => {
            const fa = fr.a.record[i];
            const fb = find_rec_field(fr.b.record, fa.name) orelse
                return .{ .done = self.b.zero1 };
            return .{ .call = .{ .eq = .{ fa.val, fb } } };
        },
        .rec_const => {
            const fa = fr.a.record[i];
            const fv = self.pool.record_field_fast(fr.b.const_val, fa.name) orelse
                return .{ .done = self.b.zero1 };
            return .{ .call = .{ .eq = .{ fa.val, try self.sym_from_const(fv) } } };
        },
        .fcn_fcn => {
            const fa = fr.a.fcn;
            const j = (try find_val_index(self.pool, fr.b.fcn.keys, fa.keys[i])) orelse
                return .{ .done = self.b.zero1 };
            return .{ .call = .{ .eq = .{ fa.vals[i], fr.b.fcn.vals[j] } } };
        },
        .seq_seq => {
            const ic = try self.b.const_i64(self.int_width, @intCast(i));
            fr.pre = try self.b.cmp_op(.ult, ic, fr.aux);
            return .{ .call = .{ .eq = .{ fr.a.seq.vals[i], fr.b.seq.vals[i] } } };
        },
        .in_bv => {
            fr.pre = try self.b.slice(fr.b.bv_set.nid, i, i);
            const uv = try self.sym_from_const(fr.b.bv_set.vals[i]);
            return .{ .call = .{ .eq = .{ fr.a, uv } } };
        },
        .in_fcn_set => return .{ .call = .{
            .in_const = .{ .elem = fr.a.fcn.vals[i], .set_v = fr.b.const_val },
        } },
        .in_elems => {
            const uv = self.pool.elem_at(fr.b.const_val, i);
            return .{ .call = .{ .eq = .{ fr.a, try self.sym_from_const(uv) } } };
        },
        .in_sym_set => return .{ .call = .{ .eq = .{ fr.a, fr.b.sym_set[i] } } },
        .sub_bv => {
            fr.pre = try self.b.slice(fr.a.bv_set.nid, i, i);
            const uv = try self.sym_from_const(fr.a.bv_set.vals[i]);
            return .{ .call = .{ .in_set = .{ uv, fr.b } } };
        },
        .sub_const => {
            const uv = try self.sym_from_const(self.pool.elem_at(fr.aux, i));
            return .{ .call = .{ .in_set = .{ uv, fr.b } } };
        },
        .sub_sym_set => return .{ .call = .{ .in_set = .{ fr.a.sym_set[i], fr.b } } },
    }
}

pub fn open_eq(self: *ExprLowerer, a: SymVal, b: SymVal) BtorError!?u32 {
    assert(self.b.bv1 == 1);
    assert(self.int_width >= 16);
    if (a == .bv_bool and b == .bv_bool) return try self.b.cmp_op(.eq, a.bv_bool, b.bv_bool);
    if (a == .bv_int and b == .bv_int) return try self.b.cmp_op(.eq, a.bv_int, b.bv_int);
    if (a == .bv_enum and b == .bv_enum) return try self.enum_eq_enum(a, b);
    if (a == .bv_enum) return self.enum_eq_other(a, b);
    if (b == .bv_enum) return self.enum_eq_other(b, a);
    if (a == .bv_set and b == .bv_set) return self.set_eq_set(a, b);
    if (a == .bv_set) return try self.set_eq_other(a, b);
    if (b == .bv_set) return try self.set_eq_other(b, a);
    if (a == .sym_set and b == .sym_set) {
        return self.bool_push(.{
            .kind = .set_set,
            .a = a,
            .b = b,
            .total = 2,
            .acc = self.b.one1,
        });
    }
    if (a == .sym_set and b == .const_val) {
        if (!self.pool.is_set(b.const_val)) return self.b.zero1;
        return self.bool_push(.{
            .kind = .set_set,
            .a = a,
            .b = b,
            .total = 2,
            .acc = self.b.one1,
        });
    }
    if (b == .sym_set and a == .const_val) {
        if (!self.pool.is_set(a.const_val)) return self.b.zero1;
        return self.bool_push(.{
            .kind = .set_set,
            .a = b,
            .b = a,
            .total = 2,
            .acc = self.b.one1,
        });
    }
    if (a == .record and b == .record) return self.rec_eq_rec(a.record, b.record);
    if (a == .record and b == .const_val) return self.rec_eq_const(a.record, b.const_val);
    if (b == .record and a == .const_val) return self.rec_eq_const(b.record, a.const_val);
    if (a == .fcn and b == .fcn) return self.fcn_eq_fcn(a, b);
    if (a == .seq and b == .seq) return self.seq_eq_seq(a, b);
    if (a == .const_val and b == .const_val) {
        const same = self.pool.value_eq(a.const_val, b.const_val) catch
            return error.EvalFailed;
        return if (same) self.b.one1 else self.b.zero1;
    }
    return error.Unsupported;
}

pub fn enum_eq_enum(self: *ExprLowerer, a: SymVal, b: SymVal) BtorError!u32 {
    assert(a == .bv_enum);
    assert(b == .bv_enum);
    if (a.bv_enum.vals.ptr == b.bv_enum.vals.ptr and a.bv_enum.vals.len == b.bv_enum.vals.len) {
        return self.b.cmp_op(.eq, a.bv_enum.nid, b.bv_enum.nid);
    }
    const wa = self.b.width_of(a.bv_enum.nid);
    const wb = self.b.width_of(b.bv_enum.nid);
    var acc = self.b.zero1;
    for (a.bv_enum.vals, 0..) |va, ia| {
        for (b.bv_enum.vals, 0..) |vb, ib| {
            if (self.pool.value_eq(va, vb) catch |e|
                if (e == error.OutOfMemory) return error.OutOfMemory else false)
            {
                const ca = try self.b.cmp_op(.eq, a.bv_enum.nid, try self.b.const_u64(wa, ia));
                const cb = try self.b.cmp_op(.eq, b.bv_enum.nid, try self.b.const_u64(wb, ib));
                acc = try self.b.bin_same(.or_op, acc, try self.b.bin_same(.and_op, ca, cb));
            }
        }
    }
    return acc;
}

pub fn enum_eq_other(self: *ExprLowerer, e: SymVal, other: SymVal) BtorError!?u32 {
    assert(e == .bv_enum);
    const w = self.b.width_of(e.bv_enum.nid);
    assert(w >= 1);
    if (try self.const_of_sym(other)) |cv| {
        if (try find_val_index(self.pool, e.bv_enum.vals, cv)) |i| {
            return try self.b.cmp_op(.eq, e.bv_enum.nid, try self.b.const_u64(w, i));
        }
        return self.b.zero1;
    }
    return self.bool_push(.{
        .kind = .enum_other,
        .a = e,
        .b = other,
        .total = @intCast(e.bv_enum.vals.len),
        .acc = self.b.zero1,
    });
}

pub fn set_eq_set(self: *ExprLowerer, a: SymVal, b: SymVal) BtorError!?u32 {
    assert(a == .bv_set);
    assert(b == .bv_set);
    if (a.bv_set.vals.ptr == b.bv_set.vals.ptr and a.bv_set.vals.len == b.bv_set.vals.len) {
        return try self.b.cmp_op(.eq, a.bv_set.nid, b.bv_set.nid);
    }
    const one = self.b.one1;
    return self.bool_push(.{ .kind = .set_set, .a = a, .b = b, .total = 2, .acc = one });
}

pub const MaskedSet = struct { mask: u32, all_in_univ: u32 };

pub fn set_eq_other(self: *ExprLowerer, s: SymVal, other: SymVal) BtorError!?u32 {
    assert(s == .bv_set);
    assert(self.b.bv1 == 1);
    if (other == .sym_set) {
        return self.bool_push(.{
            .kind = .set_set,
            .a = s,
            .b = other,
            .total = 2,
            .acc = self.b.one1,
        });
    }
    const ms = (try self.const_set_as_mask_checked(other, s.bv_set.vals)) orelse
        return self.b.zero1;
    const eq = try self.b.cmp_op(.eq, s.bv_set.nid, ms.mask);
    return try self.b.bin_same(.and_op, eq, ms.all_in_univ);
}

pub fn const_set_as_mask_checked(
    self: *ExprLowerer,
    sv: SymVal,
    universe: []const ValueId,
) BtorError!?MaskedSet {
    assert(universe.len <= max_bv_bits);
    assert(self.b.bv1 == 1);
    const w: u32 = @max(@as(u32, 1), @as(u32, @intCast(universe.len)));
    if (sv == .bv_set) {
        if (sv.bv_set.vals.ptr == universe.ptr and sv.bv_set.vals.len == universe.len) {
            return .{ .mask = sv.bv_set.nid, .all_in_univ = self.b.one1 };
        }
        return try mask_bv_set(self, sv, universe, w);
    }
    if (sv != .const_val or !self.pool.is_set(sv.const_val)) return null;
    const en = self.pool.elems(sv.const_val) catch return error.EvalFailed;
    const cnt = self.pool.elem_count(en);
    var bv: Bv256 = .{};
    var all_in = self.b.one1;
    var k: u32 = 0;
    while (k < cnt) : (k += 1) {
        const elem = self.pool.elem_at(en, k);
        if (try find_val_index(self.pool, universe, elem)) |idx| {
            bv.set_bit(idx);
        } else {
            all_in = self.b.zero1;
        }
    }
    return .{ .mask = try self.b.const_bv256(w, bv), .all_in_univ = all_in };
}

fn mask_bv_set(
    self: *ExprLowerer,
    sv: SymVal,
    universe: []const ValueId,
    w: u32,
) BtorError!MaskedSet {
    assert(sv == .bv_set);
    assert(w >= 1);
    var mask = try self.b.zero(w);
    var all_in = self.b.one1;
    for (sv.bv_set.vals, 0..) |ev, i| {
        const bit = try self.b.slice(sv.bv_set.nid, @intCast(i), @intCast(i));
        if (try find_val_index(self.pool, universe, ev)) |idx| {
            var bv_one: Bv256 = .{};
            bv_one.set_bit(idx);
            const bm = try self.b.const_bv256(w, bv_one);
            mask = try self.b.ite(bit, try self.b.bin_same(.or_op, mask, bm), mask);
        } else {
            all_in = try self.b.bin_same(.and_op, all_in, try self.b.un_op(.not_op, bit));
        }
    }
    return .{ .mask = mask, .all_in_univ = all_in };
}

pub fn rec_eq_rec(
    self: *ExprLowerer,
    a: []const RecFieldVal,
    b: []const RecFieldVal,
) BtorError!?u32 {
    assert(a.len <= 64);
    assert(b.len <= 64);
    if (a.len != b.len) return self.b.zero1;
    return self.bool_push(.{
        .kind = .rec_rec,
        .a = .{ .record = a },
        .b = .{ .record = b },
        .total = @intCast(a.len),
        .acc = self.b.one1,
    });
}

pub fn rec_eq_const(self: *ExprLowerer, a: []const RecFieldVal, c: ValueId) BtorError!?u32 {
    assert(a.len <= 64);
    assert(c != none_val);
    if (self.pool.tag(c) != .record) return self.b.zero1;
    const e = self.pool.get(c);
    if (e.n != a.len) return self.b.zero1;
    return self.bool_push(.{
        .kind = .rec_const,
        .a = .{ .record = a },
        .b = .{ .const_val = c },
        .total = @intCast(a.len),
        .acc = self.b.one1,
    });
}

pub fn fcn_eq_fcn(self: *ExprLowerer, a: SymVal, b: SymVal) BtorError!?u32 {
    assert(a == .fcn);
    assert(b == .fcn);
    if (a.fcn.keys.len != b.fcn.keys.len) return self.b.zero1;
    const n: u32 = @intCast(a.fcn.keys.len);
    const one = self.b.one1;
    return self.bool_push(.{ .kind = .fcn_fcn, .a = a, .b = b, .total = n, .acc = one });
}

pub fn seq_eq_seq(self: *ExprLowerer, a: SymVal, b: SymVal) BtorError!?u32 {
    assert(a == .seq);
    assert(b == .seq);
    const la = try self.b.resize_u(a.seq.len_nid, self.int_width);
    const lb = try self.b.resize_u(b.seq.len_nid, self.int_width);
    return self.bool_push(.{
        .kind = .seq_seq,
        .a = a,
        .b = b,
        .total = @intCast(@min(a.seq.vals.len, b.seq.vals.len)),
        .acc = try self.b.cmp_op(.eq, la, lb),
        .aux = la,
    });
}

pub fn eval_in_set(self: *ExprLowerer, elem: SymVal, set_sv: SymVal) BtorError!u32 {
    assert(self.pool.consistent());
    assert(self.b.bv1 == 1);
    return self.bool_run(.{ .in_set = .{ elem, set_sv } });
}

pub fn open_in_set(self: *ExprLowerer, elem: SymVal, set_sv: SymVal) BtorError!?u32 {
    assert(self.b.bv1 == 1);
    assert(self.pool.consistent());
    if (set_sv == .bv_set) {
        return self.eval_in_bv_set(elem, set_sv.bv_set.nid, set_sv.bv_set.vals);
    }
    if (set_sv == .sym_set) {
        return self.bool_push(.{
            .kind = .in_sym_set,
            .a = elem,
            .b = set_sv,
            .total = @intCast(set_sv.sym_set.len),
            .acc = self.b.zero1,
        });
    }
    if (set_sv == .const_val) {
        return self.eval_in_const_set(elem, set_sv.const_val);
    }
    return error.Unsupported;
}

pub fn eval_in_bv_set(
    self: *ExprLowerer,
    elem: SymVal,
    mask_nid: u32,
    universe: []const ValueId,
) BtorError!?u32 {
    assert(universe.len <= max_bv_bits);
    assert(mask_nid >= 1);
    if (universe.len == 0) return self.b.zero1;
    const cv_opt = (try self.const_of_sym(elem)) orelse
        if (elem == .record) try self.try_const_record(elem.record) else null;
    if (cv_opt) |cv| {
        const idx = (try find_val_index(self.pool, universe, cv)) orelse
            return self.b.zero1;
        return try self.b.slice(mask_nid, idx, idx);
    }
    return self.bool_push(.{
        .kind = .in_bv,
        .a = elem,
        .b = .{ .bv_set = .{ .nid = mask_nid, .vals = universe } },
        .total = @intCast(universe.len),
        .acc = self.b.zero1,
    });
}

pub fn eval_in_const_set(self: *ExprLowerer, elem: SymVal, set_v: ValueId) BtorError!?u32 {
    assert(set_v != none_val);
    assert(self.pool.consistent());
    const tag = self.pool.tag(set_v);
    if (tag == .interval and elem == .bv_int) {
        const lo = try self.b.const_i64(self.int_width, self.pool.get(set_v).i);
        const hi = try self.b.const_i64(self.int_width, self.pool.interval_hi(set_v));
        const ge = try self.b.cmp_op(.sgte, elem.bv_int, lo);
        const le = try self.b.cmp_op(.slte, elem.bv_int, hi);
        return try self.b.bin_same(.and_op, ge, le);
    }
    if (tag == .subset and elem == .bv_set) {
        const base = self.pool.get(set_v).a;
        return self.open_subseteq(elem, .{ .const_val = base });
    }
    if (tag == .fcn_set and elem == .fcn) {
        return self.bool_push(.{
            .kind = .in_fcn_set,
            .a = elem,
            .b = .{ .const_val = self.pool.get(set_v).b },
            .total = @intCast(elem.fcn.vals.len),
            .acc = self.b.one1,
        });
    }
    if (!self.pool.is_set(set_v)) return error.Unsupported;
    const en = self.pool.elems(set_v) catch return error.EvalFailed;
    const cnt = self.pool.elem_count(en);
    if (cnt > self.max_quant) return error.Unsupported;
    return self.bool_push(.{
        .kind = .in_elems,
        .a = elem,
        .b = .{ .const_val = en },
        .total = cnt,
        .acc = self.b.zero1,
    });
}

pub fn eval_subseteq(self: *ExprLowerer, lhs: SymVal, rhs: SymVal) BtorError!u32 {
    assert(self.b.bv1 == 1);
    assert(self.pool.consistent());
    return self.bool_run(.{ .subseteq = .{ lhs, rhs } });
}

pub fn open_subseteq(self: *ExprLowerer, lhs: SymVal, rhs: SymVal) BtorError!?u32 {
    assert(self.b.bv1 == 1);
    assert(self.pool.consistent());
    if (lhs == .bv_set and rhs == .bv_set and lhs.bv_set.vals.ptr == rhs.bv_set.vals.ptr and
        lhs.bv_set.vals.len == rhs.bv_set.vals.len)
    {
        const w = self.b.width_of(lhs.bv_set.nid);
        const diff = try self.b.bin_same(
            .and_op,
            lhs.bv_set.nid,
            try self.b.un_op(.not_op, rhs.bv_set.nid),
        );
        return try self.b.cmp_op(.eq, diff, try self.b.zero(w));
    }
    if (lhs == .bv_set) {
        return self.bool_push(.{
            .kind = .sub_bv,
            .a = lhs,
            .b = rhs,
            .total = @intCast(lhs.bv_set.vals.len),
            .acc = self.b.one1,
        });
    }
    if (lhs == .sym_set) {
        return self.bool_push(.{
            .kind = .sub_sym_set,
            .a = lhs,
            .b = rhs,
            .total = @intCast(lhs.sym_set.len),
            .acc = self.b.one1,
        });
    }
    if (lhs == .const_val and self.pool.is_set(lhs.const_val)) {
        const en = self.pool.elems(lhs.const_val) catch return error.EvalFailed;
        return self.bool_push(.{
            .kind = .sub_const,
            .a = lhs,
            .b = rhs,
            .total = self.pool.elem_count(en),
            .acc = self.b.one1,
            .aux = en,
        });
    }
    return error.Unsupported;
}

pub fn eval_set_bin(
    self: *ExprLowerer,
    kind: CoreOp,
    lhs_in: SymVal,
    rhs_in: SymVal,
) BtorError!SymVal {
    assert(kind == .cup or kind == .cap or kind == .set_diff);
    const swap = lhs_in != .bv_set and rhs_in == .bv_set and kind != .set_diff;
    const lhs = if (swap) rhs_in else lhs_in;
    const rhs = if (swap) lhs_in else rhs_in;
    assert(!swap or lhs == .bv_set);
    if (lhs == .bv_set) {
        const univ = lhs.bv_set.vals;
        const ms = (try self.const_set_as_mask_checked(rhs, univ)) orelse
            try self.sym_set_to_mask_checked(rhs, univ);
        if (kind == .cup and ms.all_in_univ != self.b.one1) return error.Unsupported;
        const res_nid = switch (kind) {
            .cup => try self.b.bin_same(.or_op, lhs.bv_set.nid, ms.mask),
            .cap => try self.b.bin_same(.and_op, lhs.bv_set.nid, ms.mask),
            .set_diff => try self.b.bin_same(
                .and_op,
                lhs.bv_set.nid,
                try self.b.un_op(.not_op, ms.mask),
            ),
            else => unreachable,
        };
        return .{ .bv_set = .{ .nid = res_nid, .vals = univ } };
    }
    if (lhs == .const_val and rhs == .const_val) {
        return self.eval_const_set_bin(kind, lhs.const_val, rhs.const_val);
    }
    return error.Unsupported;
}

pub fn eval_const_set_bin(
    self: *ExprLowerer,
    kind: CoreOp,
    a: ValueId,
    b: ValueId,
) BtorError!SymVal {
    assert(a != none_val);
    assert(b != none_val);
    const tag: value.Tag = switch (kind) {
        .cup => .cup,
        .cap => .cap,
        .set_diff => .diff,
        else => return error.Unsupported,
    };
    const raw = self.pool.mk_binary_set(tag, a, b) catch return error.EvalFailed;
    const en = self.pool.elems(raw) catch return error.EvalFailed;
    return .{ .const_val = en };
}

fn item_guaranteed_in_univ(
    pool: *value.ValuePool,
    item: SymVal,
    universe: []const ValueId,
) BtorError!bool {
    assert(universe.len <= max_bv_bits);
    assert(pool.consistent());
    if (item == .const_val) return (try find_val_index(pool, universe, item.const_val)) != null;
    if (item == .bv_enum) {
        for (item.bv_enum.vals) |ev| {
            if ((try find_val_index(pool, universe, ev)) == null) return false;
        }
        return true;
    }
    return false;
}

pub fn sym_set_to_mask_checked(
    self: *ExprLowerer,
    sv: SymVal,
    universe: []const ValueId,
) BtorError!MaskedSet {
    assert(universe.len <= max_bv_bits);
    assert(self.b.bv1 == 1);
    const w: u32 = @max(@as(u32, 1), @as(u32, @intCast(universe.len)));
    if (sv == .bv_set) return mask_bv_set(self, sv, universe, w);
    if (sv != .sym_set) return error.Unsupported;
    var mask = try self.b.zero(w);
    var all_in = self.b.one1;
    for (sv.sym_set) |item| {
        var matched = self.b.zero1;
        for (universe, 0..) |uv, idx| {
            const eq = try self.sym_eq(item, try self.sym_from_const(uv));
            var bv_one: Bv256 = .{};
            bv_one.set_bit(@intCast(idx));
            const bm = try self.b.const_bv256(w, bv_one);
            mask = try self.b.ite(eq, try self.b.bin_same(.or_op, mask, bm), mask);
            matched = try self.b.bin_same(.or_op, matched, eq);
        }
        if (!(try item_guaranteed_in_univ(self.pool, item, universe))) {
            all_in = try self.b.bin_same(.and_op, all_in, matched);
        }
    }
    return .{ .mask = mask, .all_in_univ = all_in };
}

pub fn eval_set_enum(self: *ExprLowerer, args: []const SymVal) BtorError!SymVal {
    assert(args.len <= 256);
    assert(self.pool.consistent());
    var consts: std.ArrayList(ValueId) = .empty;
    defer consts.deinit(self.pool.gpa);
    var all_const = true;
    for (args) |a| {
        const cv_opt: ?ValueId = if (a == .record)
            try self.try_const_record(a.record)
        else
            try self.const_of_sym(a);
        if (cv_opt) |cv| {
            try consts.append(self.pool.gpa, cv);
        } else {
            all_const = false;
            break;
        }
    }
    if (all_const) {
        const set_id = self.pool.mk_set(consts.items) catch return error.EvalFailed;
        return .{ .const_val = set_id };
    }
    return .{ .sym_set = try self.arena.dupe(SymVal, args) };
}

pub fn eval_tuple(self: *ExprLowerer, args: []const SymVal) BtorError!SymVal {
    assert(args.len <= 256);
    assert(self.pool.consistent());
    const duped = try self.arena.dupe(SymVal, args);
    const len_nid = try self.b.const_u64(self.int_width, duped.len);
    return .{ .seq = .{ .len_nid = len_nid, .vals = duped } };
}

pub fn eval_domain(self: *ExprLowerer, sv: SymVal) BtorError!SymVal {
    assert(self.pool.consistent());
    return switch (sv) {
        .fcn => |f| blk: {
            const s = self.pool.mk_set(f.keys) catch return error.EvalFailed;
            break :blk .{ .const_val = s };
        },
        .const_val => |v| blk: {
            const d = self.pool.domain(v) catch return error.EvalFailed;
            break :blk .{ .const_val = d };
        },
        else => error.Unsupported,
    };
}
