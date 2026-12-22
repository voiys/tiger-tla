//! `ExprLowerer` quantifiers, CHOOSE, set filter/map, operator/builtin calls and sequences.
const std = @import("std");
const assert = std.debug.assert;
const btor2_limits = @import("btor2_limits.zig");
const btor2_lowerer = @import("btor2_lowerer.zig");
const btor2_types = @import("btor2_types.zig");
const core_eval = @import("core_eval.zig");
const core_ir = @import("core_ir.zig");
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");

const Binder = btor2_types.Binder;
const BtorError = btor2_types.BtorError;
const BtorOp = btor2_types.BtorOp;
const Bv256 = btor2_types.Bv256;
const ExprId = core_ir.ExprId;
const ExprLowerer = btor2_lowerer.ExprLowerer;
const LowerFrame = btor2_types.LowerFrame;
const SymVal = btor2_types.SymVal;
const ValueId = value.ValueId;
const const_eval_budget = btor2_limits.const_eval_budget;
const invalid = core_ir.invalid_id;
const max_bv_bits = btor2_types.max_bv_bits;
const max_call_depth = btor2_limits.max_call_depth;

/// Concrete elements of a bound set outside the frame machine (model compiler only):
/// lowered symbolically when that yields a constant set, else evaluated concretely.
pub fn eval_bound_set(self: *ExprLowerer, set_expr: ExprId) BtorError![]const ValueId {
    assert(set_expr < self.model.ir.tags.len);
    assert(self.pool.consistent());
    const sv = self.lower(set_expr) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => null,
    };
    if (sv) |s| {
        if (try self.const_set_elems(s)) |out| return out;
    }
    return self.bound_fallback(set_expr);
}

/// Elements of `sv` when it is a constant set, else null.
pub fn const_set_elems(self: *ExprLowerer, sv: SymVal) BtorError!?[]const ValueId {
    assert(self.pool.consistent());
    assert(self.max_quant >= 1);
    if (sv != .const_val or !self.pool.is_set(sv.const_val)) return null;
    const en = self.pool.elems(sv.const_val) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return error.EvalFailed,
    };
    const cnt = self.pool.elem_count(en);
    if (cnt > self.max_quant) return error.Unsupported;
    const out = try self.arena.alloc(ValueId, cnt);
    for (0..cnt) |k| out[k] = self.pool.elem_at(en, @intCast(k));
    return out;
}

pub fn bound_fallback(self: *ExprLowerer, set_expr: ExprId) BtorError![]const ValueId {
    assert(set_expr < self.model.ir.tags.len);
    assert(self.pool.consistent());
    const v = (core_eval.eval_const_bounded(
        self.pool.gpa,
        self.model,
        self.pool,
        self.std_ctx,
        set_expr,
        const_eval_budget,
    ) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.MayErrorSoundnessViolation => unreachable,
    }) orelse return error.Unsupported;
    if (!self.pool.is_set(v)) return error.Unsupported;
    const en = self.pool.elems(v) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return error.Unsupported,
    };
    const cnt = self.pool.elem_count(en);
    if (cnt > self.max_quant) return error.Unsupported;
    const out = try self.arena.alloc(ValueId, cnt);
    for (0..cnt) |k| out[k] = self.pool.elem_at(en, @intCast(k));
    return out;
}

/// Opens a `bound_set` frame for `set_expr` with its `CatchMark`, then lowers the set
/// expression above it; `step_bound_set` or `recover_bound` resumes the binder.
pub fn push_bound(self: *ExprLowerer, proto: LowerFrame, set_expr: ExprId) BtorError!void {
    assert(proto.kind == .bound_set);
    assert(set_expr < self.model.ir.tags.len);
    var fr = proto;
    fr.extra_a = set_expr;
    const frame_idx: u32 = @intCast(self.frames.items.len);
    try self.frames.append(self.arena, fr);
    errdefer _ = self.frames.pop();
    try self.catch_marks.append(self.arena, .{
        .frame = frame_idx,
        .vstack = @intCast(self.vstack.items.len),
        .locals = @intCast(self.locals.items.len),
        .call_depth = self.call_depth,
    });
    errdefer _ = self.catch_marks.pop();
    try self.push_expr(.expr, set_expr);
}

pub fn step_bound_set(self: *ExprLowerer, fr: LowerFrame) BtorError!void {
    const mark = self.catch_marks.pop().?;
    assert(mark.frame == self.frames.items.len);
    assert(self.vstack.items.len == mark.vstack + 1);
    const sv = self.vstack.pop().?;
    const elems = (try self.const_set_elems(sv)) orelse try self.bound_fallback(fr.extra_a);
    try self.finish_bound(fr, elems);
}

pub fn finish_bound(self: *ExprLowerer, fr: LowerFrame, elems: []const ValueId) BtorError!void {
    assert(fr.kind == .bound_set);
    assert(elems.len <= self.max_quant);
    const binder: Binder = @fromBackingInt(@intCast(@as(u8, @intCast(fr.extra_b))));
    switch (binder) {
        .quant => try self.quant_bound_done(fr, elems),
        .fcn_def => try self.fcn_def_body(fr, elems),
        .choose => try self.choose_body(fr, elems),
        .set_filter => try self.set_filter_body(fr, elems),
        .set_map => try self.set_map_body(fr, elems),
    }
}

pub fn start_quant(self: *ExprLowerer, id: ExprId) BtorError!void {
    const ir = &self.model.ir;
    assert(id < ir.tags.len);
    assert(ir.tags[id] == .quant_all or ir.tags[id] == .quant_ex);
    try self.push_bound(.{
        .kind = .bound_set,
        .expr = id,
        .extra_b = @backingInt(Binder.quant),
    }, ir.b[id]);
}

pub fn quant_bound_done(self: *ExprLowerer, fr: LowerFrame, elems: []const ValueId) BtorError!void {
    const ir = &self.model.ir;
    assert(fr.expr < ir.tags.len);
    assert(elems.len <= self.max_quant);
    const is_forall = ir.tags[fr.expr] == .quant_all;
    const init_nid = if (is_forall) self.b.one1 else self.b.zero1;
    if (elems.len == 0) {
        try self.vstack.append(self.arena, .{ .bv_bool = init_nid });
        return;
    }
    try self.begin_elem_iter(.{
        .kind = .quant_step,
        .expr = fr.expr,
        .total = @intCast(elems.len),
        .extra_b = ir.a[fr.expr],
        .flag = is_forall,
        .vals_ptr = elems,
        .sym_acc = .{ .bv_bool = init_nid },
    }, 0, ir.c[fr.expr]);
}

pub fn step_quant(self: *ExprLowerer, fr: LowerFrame) BtorError!void {
    assert(fr.idx < fr.total);
    assert(fr.sym_acc != null);
    const body_b = try self.as_bool(self.vstack.pop().?);
    self.locals.shrinkRetainingCapacity(fr.extra_a);
    const op: BtorOp = if (fr.flag) .and_op else .or_op;
    const acc = try self.b.bin_same(op, fr.sym_acc.?.bv_bool, body_b);
    const next_idx = fr.idx + 1;
    if (next_idx >= fr.total or (fr.flag and acc == self.b.zero1) or
        (!fr.flag and acc == self.b.one1))
    {
        try self.vstack.append(self.arena, .{ .bv_bool = acc });
        return;
    }
    const ir = &self.model.ir;
    try self.step_elem_iter(fr, next_idx, .{ .bv_bool = acc }, ir.c[fr.expr]);
}

fn start_binder(self: *ExprLowerer, id: ExprId, binder: Binder) BtorError!void {
    const ir = &self.model.ir;
    assert(id < ir.tags.len);
    assert(ir.b[id] < ir.tags.len);
    try self.push_bound(.{
        .kind = .bound_set,
        .expr = id,
        .extra_b = @backingInt(binder),
    }, ir.b[id]);
}

pub fn start_choose(self: *ExprLowerer, id: ExprId) BtorError!void {
    assert(self.model.ir.tags[id] == .choose);
    assert(id < self.model.ir.tags.len);
    return start_binder(self, id, .choose);
}

pub fn choose_body(self: *ExprLowerer, fr: LowerFrame, elems: []const ValueId) BtorError!void {
    const ir = &self.model.ir;
    assert(fr.expr < ir.tags.len);
    if (elems.len == 0) return error.Unsupported;
    assert(elems.len <= self.max_quant);
    const last = elems.len - 1;
    const acc = try self.sym_from_const(elems[last]);
    if (last == 0) {
        try self.vstack.append(self.arena, acc);
        return;
    }
    try self.begin_elem_iter(.{
        .kind = .choose_step,
        .expr = fr.expr,
        .extra_b = ir.a[fr.expr],
        .vals_ptr = elems,
        .sym_acc = acc,
    }, @intCast(last - 1), ir.c[fr.expr]);
}

pub fn step_choose(self: *ExprLowerer, fr: LowerFrame) BtorError!void {
    assert(fr.idx < fr.vals_ptr.len);
    assert(fr.sym_acc != null);
    const cond = try self.as_bool(self.vstack.pop().?);
    self.locals.shrinkRetainingCapacity(fr.extra_a);
    const cand = try self.sym_from_const(fr.vals_ptr[fr.idx]);
    const acc = try self.sym_ite(cond, cand, fr.sym_acc.?);
    if (fr.idx == 0) {
        try self.vstack.append(self.arena, acc);
        return;
    }
    try self.step_elem_iter(fr, fr.idx - 1, acc, self.model.ir.c[fr.expr]);
}

pub fn start_set_filter(self: *ExprLowerer, id: ExprId) BtorError!void {
    assert(self.model.ir.tags[id] == .set_filter);
    assert(id < self.model.ir.tags.len);
    return start_binder(self, id, .set_filter);
}

pub fn set_filter_body(self: *ExprLowerer, fr: LowerFrame, elems: []const ValueId) BtorError!void {
    const ir = &self.model.ir;
    assert(fr.expr < ir.tags.len);
    assert(self.pool.consistent());
    if (elems.len > max_bv_bits) return error.Unsupported;
    const w: u32 = @max(@as(u32, 1), @as(u32, @intCast(elems.len)));
    if (elems.len == 0) {
        try self.vstack.append(self.arena, .{
            .bv_set = .{ .nid = try self.b.zero(w), .vals = elems },
        });
        return;
    }
    try self.begin_elem_iter(.{
        .kind = .set_filter_step,
        .expr = fr.expr,
        .total = @intCast(elems.len),
        .extra_b = ir.a[fr.expr],
        .vals_ptr = elems,
        .sym_acc = .{ .bv_set = .{ .nid = try self.b.zero(w), .vals = elems } },
    }, 0, ir.c[fr.expr]);
}

pub fn step_set_filter(self: *ExprLowerer, fr: LowerFrame) BtorError!void {
    assert(fr.idx < fr.total);
    assert(fr.sym_acc != null);
    const keep = try self.as_bool(self.vstack.pop().?);
    self.locals.shrinkRetainingCapacity(fr.extra_a);
    const w: u32 = @max(@as(u32, 1), fr.total);
    var bv_one: Bv256 = .{};
    bv_one.set_bit(fr.idx);
    const bit_mask = try self.b.const_bv256(w, bv_one);
    const cur_mask = fr.sym_acc.?.bv_set.nid;
    const next_mask = try self.b.ite(
        keep,
        try self.b.bin_same(.or_op, cur_mask, bit_mask),
        cur_mask,
    );
    const next_idx = fr.idx + 1;
    if (next_idx >= fr.total) {
        try self.vstack.append(self.arena, .{
            .bv_set = .{ .nid = next_mask, .vals = fr.vals_ptr },
        });
        return;
    }
    const acc: SymVal = .{ .bv_set = .{ .nid = next_mask, .vals = fr.vals_ptr } };
    try self.step_elem_iter(fr, next_idx, acc, self.model.ir.c[fr.expr]);
}

pub fn start_set_map(self: *ExprLowerer, id: ExprId) BtorError!void {
    assert(self.model.ir.tags[id] == .set_map);
    assert(id < self.model.ir.tags.len);
    return start_binder(self, id, .set_map);
}

pub fn set_map_body(self: *ExprLowerer, fr: LowerFrame, elems: []const ValueId) BtorError!void {
    const ir = &self.model.ir;
    assert(fr.expr < ir.tags.len);
    if (elems.len == 0 or elems.len > 64) return self.lower_const_fallback(fr.expr);
    try self.begin_elem_iter(.{
        .kind = .set_map_step,
        .expr = fr.expr,
        .total = @intCast(elems.len),
        .extra_b = ir.a[fr.expr],
        .vals_ptr = elems,
    }, 0, ir.c[fr.expr]);
}

pub fn step_set_map(self: *ExprLowerer, fr: LowerFrame) BtorError!void {
    assert(fr.idx < fr.total);
    assert(fr.vals_ptr.len == fr.total);
    self.locals.shrinkRetainingCapacity(fr.extra_a);
    const next_idx = fr.idx + 1;
    if (next_idx < fr.total) {
        return self.step_elem_iter(fr, next_idx, null, self.model.ir.c[fr.expr]);
    }
    const base = self.vstack.items.len - fr.total;
    const res = try self.eval_set_enum(self.vstack.items[base..]);
    self.vstack.shrinkRetainingCapacity(base);
    try self.vstack.append(self.arena, res);
}

fn push_call_args(
    self: *ExprLowerer,
    kind: btor2_types.LowerFrameKind,
    id: ExprId,
    extra_a: u32,
) BtorError!void {
    const ir = &self.model.ir;
    assert(id < ir.tags.len);
    const args = ir.ids_slice(ir.b[id], ir.c[id]);
    assert(args.len <= 32);
    try self.frames.append(self.arena, .{
        .kind = kind,
        .expr = id,
        .total = @intCast(args.len),
        .extra_a = extra_a,
    });
    var i = args.len;
    while (i > 0) {
        i -= 1;
        try self.push_expr(.expr, args[i]);
    }
}

pub fn start_op_call(self: *ExprLowerer, id: ExprId) BtorError!void {
    assert(id < self.model.ir.tags.len);
    assert(self.model.ir.tags[id] == .op_call);
    return push_call_args(self, .call_arg, id, self.model.ir.a[id]);
}

pub fn step_call_arg(self: *ExprLowerer, fr: LowerFrame) BtorError!void {
    const ir = &self.model.ir;
    assert(self.vstack.items.len >= fr.total);
    assert(fr.extra_a < ir.syms.len);
    const base = self.vstack.items.len - fr.total;
    const args = self.vstack.items[base..];
    const sinfo = ir.syms[fr.extra_a];
    if (sinfo.def_idx == invalid or sinfo.def_idx >= self.model.defs.len) {
        self.vstack.shrinkRetainingCapacity(base);
        return self.lower_const_fallback(fr.expr);
    }
    const def = self.model.defs[sinfo.def_idx];
    const params = ir.syms_slice(def.params.start, def.params.len);
    if (def.is_recursive or params.len != args.len) return error.Unsupported;
    for (params) |psym| {
        if (ir.syms[psym].nxt_phase_lost) return error.Unsupported;
    }
    if (self.call_depth >= max_call_depth) return error.Unsupported;
    self.call_depth += 1;
    const lmark: u32 = @intCast(self.locals.items.len);
    for (params, args) |psym, arg_v| {
        try self.locals.append(self.arena, .{ .sym = psym, .val = arg_v });
    }
    self.vstack.shrinkRetainingCapacity(base);
    try self.frames.append(self.arena, .{
        .kind = .call_pop,
        .expr = fr.expr,
        .extra_a = lmark,
    });
    try self.push_expr(.expr, def.body);
}

pub fn start_builtin_call(self: *ExprLowerer, id: ExprId) BtorError!void {
    assert(id < self.model.ir.tags.len);
    assert(self.model.ir.tags[id] == .builtin_call);
    return push_call_args(self, .builtin_arg, id, self.model.ir.a[id]);
}

pub fn step_builtin_arg(self: *ExprLowerer, fr: LowerFrame) BtorError!void {
    assert(self.vstack.items.len >= fr.total);
    assert(fr.expr < self.model.ir.tags.len);
    const base = self.vstack.items.len - fr.total;
    const args = self.vstack.items[base..];
    if (try self.try_builtin_apply(fr.extra_a, args)) |res| {
        self.vstack.shrinkRetainingCapacity(base);
        try self.vstack.append(self.arena, res);
        return;
    }
    self.vstack.shrinkRetainingCapacity(base);
    return self.lower_const_fallback(fr.expr);
}

pub fn try_builtin_apply(
    self: *ExprLowerer,
    bi: u32,
    args: []const SymVal,
) BtorError!?SymVal {
    assert(self.pool.consistent());
    if (bi >= stdlib.table.len) return null;
    const fn_id = stdlib.table[bi].info.id;
    switch (fn_id) {
        .cardinality => if (args.len == 1) return try self.eval_cardinality(args[0]),
        .len => if (args.len == 1) {
            if (args[0] == .seq) {
                return .{ .bv_int = try self.b.resize_u(args[0].seq.len_nid, self.int_width) };
            }
            if (args[0] == .const_val and self.pool.tag(args[0].const_val) == .tuple) {
                const n = self.pool.get(args[0].const_val).n;
                return .{ .bv_int = try self.b.const_i64(self.int_width, n) };
            }
        },
        .head => if (args.len == 1 and args[0] == .seq) {
            if (args[0].seq.vals.len == 0) return error.Unsupported;
            return args[0].seq.vals[0];
        },
        .tail => if (args.len == 1 and args[0] == .seq) return try self.eval_seq_tail(args[0]),
        .append => if (args.len == 2 and args[0] == .seq) {
            return try self.eval_seq_append(args[0], args[1]);
        },
        else => {},
    }
    return null;
}

pub fn eval_cardinality(self: *ExprLowerer, sv: SymVal) BtorError!SymVal {
    assert(self.int_width >= 16);
    assert(self.b.bv1 == 1);
    if (sv == .bv_set) {
        var sum = try self.b.zero(self.int_width);
        for (0..sv.bv_set.vals.len) |i| {
            const bit = try self.b.slice(sv.bv_set.nid, @intCast(i), @intCast(i));
            const ext = try self.b.resize_u(bit, self.int_width);
            sum = try self.b.bin_same(.add, sum, ext);
        }
        return .{ .bv_int = sum };
    }
    if (sv == .const_val and self.pool.is_set(sv.const_val)) {
        const en = self.pool.elems(sv.const_val) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return error.EvalFailed,
        };
        const n = self.pool.elem_count(en);
        return .{ .bv_int = try self.b.const_i64(self.int_width, n) };
    }
    return error.Unsupported;
}

pub fn eval_seq_tail(self: *ExprLowerer, sv: SymVal) BtorError!SymVal {
    assert(sv == .seq);
    assert(self.b.bv1 == 1);
    const cap = sv.seq.vals.len;
    if (cap == 0) return error.Unsupported;
    const lw = self.b.width_of(sv.seq.len_nid);
    const z = try self.b.zero(lw);
    const o = try self.b.one(lw);
    const gt0 = try self.b.cmp_op(.ugt, sv.seq.len_nid, z);
    const dec = try self.b.bin_same(.sub, sv.seq.len_nid, o);
    const new_len = try self.b.ite(gt0, dec, z);
    const out = try self.arena.alloc(SymVal, cap);
    for (0..cap) |i| {
        out[i] = if (i + 1 < cap) sv.seq.vals[i + 1] else sv.seq.vals[cap - 1];
    }
    return .{ .seq = .{ .len_nid = new_len, .vals = out } };
}

pub fn eval_seq_append(self: *ExprLowerer, sv: SymVal, elem: SymVal) BtorError!SymVal {
    assert(sv == .seq);
    assert(self.b.bv1 == 1);
    const cap = sv.seq.vals.len;
    if (cap == 0) return error.Unsupported;
    const lw = self.b.width_of(sv.seq.len_nid);
    const out = try self.arena.alloc(SymVal, cap);
    for (0..cap) |i| {
        const ic = try self.b.const_u64(lw, i);
        const eq = try self.b.cmp_op(.eq, sv.seq.len_nid, ic);
        out[i] = try self.sym_ite(eq, elem, sv.seq.vals[i]);
    }
    const new_len = try self.b.bin_same(.add, sv.seq.len_nid, try self.b.one(lw));
    return .{ .seq = .{ .len_nid = new_len, .vals = out } };
}
