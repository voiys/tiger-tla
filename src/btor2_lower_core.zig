//! `ExprLowerer` driver over CoreIR: frame stepping, local refs, operators and symbolic equality.
const std = @import("std");
const assert = std.debug.assert;
const btor2_limits = @import("btor2_limits.zig");
const btor2_lowerer = @import("btor2_lowerer.zig");
const btor2_types = @import("btor2_types.zig");
const core_eval = @import("core_eval.zig");
const core_ir = @import("core_ir.zig");
const core_ir_const = @import("core_ir_const.zig");
const intern = @import("intern.zig");
const value = @import("value.zig");

const BtorError = btor2_types.BtorError;
const BtorOp = btor2_types.BtorOp;
const Bv256 = btor2_types.Bv256;
const CoreOp = core_ir.CoreOp;
const ExprId = core_ir.ExprId;
const ExprLowerer = btor2_lowerer.ExprLowerer;
const LowerFrame = btor2_types.LowerFrame;
const LowerFrameKind = btor2_types.LowerFrameKind;
const RecFieldVal = btor2_types.RecFieldVal;
const StrId = intern.StrId;
const SymId = core_ir.SymId;
const SymVal = btor2_types.SymVal;
const ValueId = value.ValueId;
const const_eval_budget = btor2_limits.const_eval_budget;
const invalid = intern.invalid_id;
const max_lower_frames = btor2_limits.max_lower_frames;
const max_lower_steps = btor2_limits.max_lower_steps;
const none_val = value.none;

pub fn lower(self: *ExprLowerer, root: ExprId) BtorError!SymVal {
    assert(root < self.model.ir.tags.len);
    assert(self.pool.consistent());
    const fbase = self.frames.items.len;
    const vbase = self.vstack.items.len;
    const lbase = self.locals.items.len;
    const cbase = self.catch_marks.items.len;
    const saved_depth = self.call_depth;
    errdefer {
        self.call_depth = saved_depth;
        self.frames.shrinkRetainingCapacity(fbase);
        self.vstack.shrinkRetainingCapacity(vbase);
        self.locals.shrinkRetainingCapacity(lbase);
        self.catch_marks.shrinkRetainingCapacity(cbase);
    }
    try self.push_expr(.expr, root);
    while (self.frames.items.len > fbase) {
        self.lower_step() catch |err| {
            if (err == error.OutOfMemory) return err;
            try self.recover_bound(err, cbase);
        };
    }
    assert(self.vstack.items.len == vbase + 1);
    assert(self.catch_marks.items.len == cbase);
    return self.vstack.pop().?;
}

/// Pops and runs one frame. The frame stack is bounded by `max_lower_frames` and the
/// whole lowering by `max_lower_steps`; either overflow fails with Unsupported.
pub fn lower_step(self: *ExprLowerer) BtorError!void {
    assert(self.frames.items.len > 0);
    assert(self.catch_marks.items.len <= self.frames.items.len);
    self.steps += 1;
    if (self.steps > max_lower_steps) return error.Unsupported;
    if (self.frames.items.len > max_lower_frames) return error.Unsupported;
    const fr = self.frames.pop().?;
    try self.step_frame(fr);
}

/// Unwinds a failed step to the innermost open `bound_set` frame of this `lower` call,
/// restores the stacks to its `CatchMark` and resumes it with the concrete fallback set.
/// A fallback failure unwinds to the next mark; OOM and an unmarked failure escape.
pub fn recover_bound(self: *ExprLowerer, first: BtorError, cbase: usize) BtorError!void {
    assert(cbase <= self.catch_marks.items.len);
    assert(self.catch_marks.items.len <= self.frames.items.len);
    var err = first;
    while (self.catch_marks.items.len > cbase) {
        if (err == error.OutOfMemory) return err;
        const mark = self.catch_marks.pop().?;
        assert(mark.frame < self.frames.items.len);
        const fr = self.frames.items[mark.frame];
        assert(fr.kind == .bound_set);
        self.frames.shrinkRetainingCapacity(mark.frame);
        self.vstack.shrinkRetainingCapacity(mark.vstack);
        self.locals.shrinkRetainingCapacity(mark.locals);
        self.call_depth = mark.call_depth;
        const elems = self.bound_fallback(fr.extra_a) catch |e| {
            err = e;
            continue;
        };
        self.finish_bound(fr, elems) catch |e| {
            err = e;
            continue;
        };
        return;
    }
    return err;
}

pub fn lower_bool(self: *ExprLowerer, root: ExprId) BtorError!u32 {
    assert(root < self.model.ir.tags.len);
    assert(self.pool.consistent());
    const v = try self.lower(root);
    return self.as_bool(v);
}

pub fn step_frame(self: *ExprLowerer, fr: LowerFrame) BtorError!void {
    assert(self.steps <= max_lower_steps);
    assert(fr.expr < self.model.ir.tags.len);
    switch (fr.kind) {
        .expr => try self.step_expr(fr.expr),
        .op_eval => try self.step_op_eval(fr),
        .if_cond => try self.step_if_cond(fr),
        .if_then => try self.step_if_then(fr),
        .if_else => try self.step_if_else(fr),
        .rec_field => try self.step_rec_field(fr),
        .fcn_def_step => try self.step_fcn_def(fr),
        .fcn_apply_eval => try self.step_fcn_apply(fr),
        .field_access_eval => try self.step_field_access(fr),
        .quant_step => try self.step_quant(fr),
        .choose_step => try self.step_choose(fr),
        .except_base => try self.step_except_base(fr),
        .except_key => try self.step_except_key(fr),
        .except_val => try self.step_except_val(fr),
        .call_arg => try self.step_call_arg(fr),
        .builtin_arg => try self.step_builtin_arg(fr),
        .call_pop => {
            assert(self.call_depth > 0);
            self.call_depth -= 1;
            self.locals.shrinkRetainingCapacity(fr.extra_a);
        },
        .let_eval => {
            assert(self.vstack.items.len >= 1);
            const val = self.vstack.pop().?;
            const lmark: u32 = @intCast(self.locals.items.len);
            try self.locals.append(self.arena, .{ .sym = fr.extra_a, .val = val });
            try self.frames.append(self.arena, .{
                .kind = .let_pop,
                .expr = fr.expr,
                .extra_a = lmark,
            });
            try self.push_expr(.expr, fr.extra_b);
        },
        .let_pop => self.locals.shrinkRetainingCapacity(fr.extra_a),
        .set_filter_step => try self.step_set_filter(fr),
        .set_map_step => try self.step_set_map(fr),
        .bound_set => try self.step_bound_set(fr),
    }
}

pub fn resolve_const(self: *ExprLowerer, ci: u32) BtorError!ValueId {
    const ir = &self.model.ir;
    assert(ci < ir.consts.len);
    assert(self.pool.consistent());
    if (self.const_cache.len > 0 and self.const_cache[ci] != none_val) {
        return self.const_cache[ci];
    }
    const cp = ir.const_pool orelse return error.Unsupported;
    const copied = core_ir_const.copy_value_into(
        self.pool.gpa,
        self.pool,
        cp,
        ir.consts[ci],
    ) catch |err| return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.Unsupported, error.EvalFailed => error.Unsupported,
    };
    if (self.const_cache.len > 0) self.const_cache[ci] = copied;
    return copied;
}

pub fn step_expr(self: *ExprLowerer, id: ExprId) BtorError!void {
    const ir = &self.model.ir;
    assert(id < ir.tags.len);
    assert(self.pool.consistent());
    switch (ir.tags[id]) {
        .bool_lit => try self.vstack.append(self.arena, .{
            .bv_bool = if (ir.a[id] != 0) self.b.one1 else self.b.zero1,
        }),
        .int_lit => try self.vstack.append(self.arena, .{
            .bv_int = try self.b.const_i64(self.int_width, ir.int_lit_val(id)),
        }),
        .str_lit => {
            const sv = self.pool.mk_str(ir.a[id]) catch |err| return switch (err) {
                error.OutOfMemory => error.OutOfMemory,
                error.EvalFailed => error.EvalFailed,
            };
            try self.vstack.append(self.arena, .{ .const_val = sv });
        },
        .const_val => {
            const cv = try self.resolve_const(ir.a[id]);
            try self.vstack.append(self.arena, try self.sym_from_const(cv));
        },
        .state_var => {
            const vi = ir.a[id];
            const table = if (ir.b[id] == 1) blk: {
                if (vi >= 64 or (self.nxt_assigned & (@as(u64, 1) << @intCast(vi))) == 0) {
                    return error.Unsupported;
                }
                break :blk self.nxt_vars orelse return error.Unsupported;
            } else self.cur_vars;
            try self.vstack.append(self.arena, table[vi]);
        },
        .local_ref => try self.lower_local_ref(ir.a[id]),
        .op => try self.start_op(id),
        .op_call => try self.start_op_call(id),
        .builtin_call => try self.start_builtin_call(id),
        .trap => return error.Unsupported,
        else => try self.step_expr_compound(id),
    }
}

pub fn push_expr(self: *ExprLowerer, kind: LowerFrameKind, id: ExprId) BtorError!void {
    assert(id < self.model.ir.tags.len);
    assert(self.frames.items.len <= max_lower_frames);
    try self.frames.append(self.arena, .{ .kind = kind, .expr = id });
}

pub fn step_expr_compound(self: *ExprLowerer, id: ExprId) BtorError!void {
    const ir = &self.model.ir;
    assert(id < ir.tags.len);
    assert(self.pool.consistent());
    switch (ir.tags[id]) {
        .if_expr => {
            try self.push_expr(.if_cond, id);
            try self.push_expr(.expr, ir.a[id]);
        },
        .let_bind => {
            const sym = ir.a[id];
            if (ir.syms[sym].nxt_phase_lost) return error.Unsupported;
            try self.frames.append(self.arena, .{
                .kind = .let_eval,
                .expr = id,
                .extra_a = sym,
                .extra_b = ir.c[id],
            });
            try self.push_expr(.expr, ir.b[id]);
        },
        .record => try self.start_record(id),
        .field_get => {
            try self.frames.append(self.arena, .{
                .kind = .field_access_eval,
                .expr = id,
                .extra_a = ir.b[id],
            });
            try self.push_expr(.expr, ir.a[id]);
        },
        .fcn_def => try self.start_fcn_def(id),
        .fcn_apply => try self.start_fcn_apply(id),
        .except_one => {
            const es = ir.except_steps[ir.a[id]];
            try self.push_expr(.except_base, id);
            try self.push_expr(.expr, es.base);
        },
        .quant_all, .quant_ex => try self.start_quant(id),
        .choose => try self.start_choose(id),
        .set_filter => try self.start_set_filter(id),
        .set_map => try self.start_set_map(id),
        else => try self.lower_const_fallback(id),
    }
}

pub fn lower_const_fallback(self: *ExprLowerer, id: ExprId) BtorError!void {
    assert(id < self.model.ir.tags.len);
    assert(self.pool.consistent());
    const v = (core_eval.eval_const_bounded(
        self.pool.gpa,
        self.model,
        self.pool,
        self.std_ctx,
        id,
        const_eval_budget,
    ) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.MayErrorSoundnessViolation => unreachable,
    }) orelse return error.Unsupported;
    try self.vstack.append(self.arena, try self.sym_from_const(v));
}

pub fn sym_from_const(self: *ExprLowerer, pv: ValueId) BtorError!SymVal {
    assert(pv != none_val);
    assert(self.pool.consistent());
    return switch (self.pool.tag(pv)) {
        .bool_v => .{
            .bv_bool = if (self.pool.bool_of(pv)) self.b.one1 else self.b.zero1,
        },
        .int_v => .{
            .bv_int = try self.b.const_i64(self.int_width, self.pool.int_of(pv)),
        },
        else => .{ .const_val = pv },
    };
}

pub fn lookup_local(self: *const ExprLowerer, sym: SymId) ?SymVal {
    assert(sym != invalid);
    assert(self.locals.items.len <= 4096);
    var i = self.locals.items.len;
    while (i > 0) {
        i -= 1;
        if (self.locals.items[i].sym == sym) return self.locals.items[i].val;
    }
    return null;
}

pub fn lower_local_ref(self: *ExprLowerer, sym: SymId) BtorError!void {
    assert(sym < self.model.ir.syms.len);
    assert(self.pool.consistent());
    if (self.model.ir.syms[sym].nxt_phase_lost) return error.Unsupported;
    const lv = self.lookup_local(sym) orelse return error.Unsupported;
    try self.vstack.append(self.arena, lv);
}

pub fn start_op(self: *ExprLowerer, id: ExprId) BtorError!void {
    const ir = &self.model.ir;
    assert(id < ir.tags.len);
    assert(ir.tags[id] == .op);
    const kind = ir.op_of(id);
    const args = ir.ids_slice(ir.b[id], ir.c[id]);
    assert(args.len <= 256);
    try self.frames.append(self.arena, .{
        .kind = .op_eval,
        .expr = id,
        .total = @intCast(args.len),
        .extra_a = @backingInt(kind),
    });
    var i = args.len;
    while (i > 0) {
        i -= 1;
        try self.push_expr(.expr, args[i]);
    }
}

pub fn step_op_eval(self: *ExprLowerer, fr: LowerFrame) BtorError!void {
    const kind: CoreOp = @fromBackingInt(@intCast(@as(u8, @intCast(fr.extra_a))));
    assert(self.vstack.items.len >= fr.total);
    const base = self.vstack.items.len - fr.total;
    const args = self.vstack.items[base..];
    const res = try self.eval_op(kind, args, fr.expr);
    self.vstack.shrinkRetainingCapacity(base);
    try self.vstack.append(self.arena, res);
}

pub fn eval_op(
    self: *ExprLowerer,
    kind: CoreOp,
    args: []const SymVal,
    id: ExprId,
) BtorError!SymVal {
    assert(args.len <= 256);
    assert(id < self.model.ir.tags.len);
    return switch (kind) {
        .not_op => .{ .bv_bool = try self.b.un_op(.not_op, try self.as_bool(args[0])) },
        .and_ => try self.fold_bool(.and_op, args, self.b.one1),
        .or_ => try self.fold_bool(.or_op, args, self.b.zero1),
        .imp => .{ .bv_bool = try self.b.cmp_op(
            .implies,
            try self.as_bool(args[0]),
            try self.as_bool(args[1]),
        ) },
        .eqv => .{ .bv_bool = try self.b.cmp_op(
            .iff,
            try self.as_bool(args[0]),
            try self.as_bool(args[1]),
        ) },
        .eq => .{ .bv_bool = try self.sym_eq(args[0], args[1]) },
        .ne => .{ .bv_bool = try self.b.un_op(.not_op, try self.sym_eq(args[0], args[1])) },
        .lt, .le, .gt, .ge, .neg, .add, .sub, .mul, .div_floor, .mod_op => self.eval_op_int(
            kind,
            args,
        ),
        .in_set => .{ .bv_bool = try self.eval_in_set(args[0], args[1]) },
        .not_in_set => blk: {
            const mem = try self.eval_in_set(args[0], args[1]);
            break :blk .{ .bv_bool = try self.b.un_op(.not_op, mem) };
        },
        .subseteq => .{ .bv_bool = try self.eval_subseteq(args[0], args[1]) },
        .cup, .cap, .set_diff => try self.eval_set_bin(kind, args[0], args[1]),
        .set_enum => try self.eval_set_enum(args),
        .tuple => try self.eval_tuple(args),
        .domain => try self.eval_domain(args[0]),
        else => self.eval_op_const(id),
    };
}

pub fn eval_op_int(self: *ExprLowerer, kind: CoreOp, args: []const SymVal) BtorError!SymVal {
    assert(args.len >= 1);
    assert(args.len <= 2);
    assert(self.int_width >= 16);
    if (kind == .neg) return .{ .bv_int = try self.b.un_op(.neg, try self.as_int(args[0])) };
    if (kind == .div_floor) return self.eval_div_floor(args[0], args[1]);
    const a = try self.as_int(args[0]);
    const b = try self.as_int(args[1]);
    return switch (kind) {
        .lt => .{ .bv_bool = try self.b.cmp_op(.slt, a, b) },
        .le => .{ .bv_bool = try self.b.cmp_op(.slte, a, b) },
        .gt => .{ .bv_bool = try self.b.cmp_op(.sgt, a, b) },
        .ge => .{ .bv_bool = try self.b.cmp_op(.sgte, a, b) },
        .add => .{ .bv_int = try self.b.bin_same(.add, a, b) },
        .sub => .{ .bv_int = try self.b.bin_same(.sub, a, b) },
        .mul => .{ .bv_int = try self.b.bin_same(.mul, a, b) },
        .mod_op => .{ .bv_int = try self.b.bin_same(.smod, a, b) },
        else => unreachable,
    };
}

pub fn eval_op_const(self: *ExprLowerer, id: ExprId) BtorError!SymVal {
    assert(id < self.model.ir.tags.len);
    assert(self.pool.consistent());
    const v = (core_eval.eval_const_bounded(
        self.pool.gpa,
        self.model,
        self.pool,
        self.std_ctx,
        id,
        const_eval_budget,
    ) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.MayErrorSoundnessViolation => unreachable,
    }) orelse return error.Unsupported;
    return self.sym_from_const(v);
}

pub fn eval_div_floor(self: *ExprLowerer, lhs: SymVal, rhs: SymVal) BtorError!SymVal {
    const a = try self.as_int(lhs);
    const b = try self.as_int(rhs);
    assert(self.b.width_of(a) == self.int_width);
    assert(self.b.width_of(b) == self.int_width);
    const rem = try self.b.bin_same(.smod, a, b);
    const adj = try self.b.bin_same(.sub, a, rem);
    return .{ .bv_int = try self.b.bin_same(.sdiv, adj, b) };
}

pub fn fold_bool(
    self: *ExprLowerer,
    op: BtorOp,
    args: []const SymVal,
    init_v: u32,
) BtorError!SymVal {
    assert(op == .and_op or op == .or_op);
    assert(self.b.width_of(init_v) == 1);
    var acc = init_v;
    for (args) |a| {
        acc = try self.b.bin_same(op, acc, try self.as_bool(a));
    }
    return .{ .bv_bool = acc };
}

pub fn as_bool(self: *ExprLowerer, sv: SymVal) BtorError!u32 {
    assert(self.b.bv1 == 1);
    return switch (sv) {
        .bv_bool => |n| blk: {
            assert(self.b.width_of(n) == 1);
            break :blk n;
        },
        .const_val => |v| if (self.pool.tag(v) == .bool_v)
            (if (self.pool.bool_of(v)) self.b.one1 else self.b.zero1)
        else
            error.Unsupported,
        else => error.Unsupported,
    };
}

pub fn as_int(self: *ExprLowerer, sv: SymVal) BtorError!u32 {
    assert(self.int_width >= 16);
    return switch (sv) {
        .bv_int => |n| blk: {
            assert(self.b.width_of(n) == self.int_width);
            break :blk n;
        },
        .const_val => |v| if (self.pool.tag(v) == .int_v)
            self.b.const_i64(self.int_width, self.pool.int_of(v))
        else
            error.Unsupported,
        else => error.Unsupported,
    };
}

pub fn const_of_sym(self: *ExprLowerer, sv: SymVal) error{OutOfMemory}!?ValueId {
    assert(self.pool.consistent());
    if (sv == .const_val) return sv.const_val;
    if (sv == .bv_bool) {
        if (sv.bv_bool == self.b.one1) return self.pool.mk_bool(true);
        if (sv.bv_bool == self.b.zero1) return self.pool.mk_bool(false);
    }
    if (sv == .bv_int) {
        const node = self.b.nodes.items[sv.bv_int - 1];
        const val_opt: ?i64 = switch (node.op) {
            .zero => 0,
            .one => 1,
            .constd => Bv256.from_u64(node.val).as_signed(self.int_width),
            else => null,
        };
        if (val_opt) |iv| {
            return self.pool.mk_int(iv) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => null,
            };
        }
    }
    return null;
}

pub fn try_const_record(self: *ExprLowerer, fields: []const RecFieldVal) BtorError!?ValueId {
    assert(fields.len <= 64);
    assert(self.pool.consistent());
    var names: [64]StrId = undefined;
    var vals: [64]ValueId = undefined;
    for (fields, 0..) |f, i| {
        names[i] = f.name;
        vals[i] = (try self.const_of_sym(f.val)) orelse return null;
    }
    return try self.pool.mk_record(names[0..fields.len], vals[0..fields.len]);
}

pub fn sym_eq(self: *ExprLowerer, a: SymVal, b: SymVal) BtorError!u32 {
    assert(self.b.bv1 == 1);
    assert(self.int_width >= 16);
    return self.bool_run(.{ .eq = .{ a, b } });
}
