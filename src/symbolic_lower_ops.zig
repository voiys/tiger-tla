//! Lowerer: builtin and operator stepping (boolean, comparison, arithmetic) over CoreIR.

const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const intern = @import("intern.zig");
const schema_mod = @import("symbolic_schema.zig");
const smt = @import("smt.zig");
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");

const Frame = @import("symbolic_types.zig").Frame;
const FrameKind = @import("symbolic_types.zig").FrameKind;
const LinExpr = @import("symbolic_types.zig").LinExpr;
const Lowerer = @import("symbolic_lower.zig").Lowerer;
const Range = @import("symbolic_types.zig").Range;
const SetBinKind = @import("symbolic_types.zig").SetBinKind;
const SymValId = @import("symbolic_types.zig").SymValId;
const StrId = intern.StrId;
const ExprId = core_ir.ExprId;
const CoreOp = core_ir.CoreOp;
const ValueId = value.ValueId;
const invalid = schema_mod.invalid;
const max_fcn_dom = schema_mod.max_fcn_dom;
const max_call_depth = schema_mod.max_call_depth;
const SymError = schema_mod.SymError;
const Polarity = schema_mod.Polarity;

pub fn inline_def(
    self: *Lowerer,
    def_idx: u32,
    args: []const ExprId,
    f: Frame,
) SymError!void {
    const ir = &self.model.ir;
    assert(def_idx < self.model.defs.len);
    assert(f.kind == .eval_node);
    const def = self.model.defs[def_idx];
    if (def.is_recursive) return error.Unsupported;
    const params = ir.syms_slice(def.params.start, def.params.len);
    if (params.len != args.len) return error.Unsupported;
    if (self.active_defs.items.len >= max_call_depth) return error.Unsupported;
    for (self.active_defs.items) |ad| {
        if (ad == def_idx) return error.Unsupported;
    }
    var bhead: u32 = invalid;
    for (params, args) |psym, arg_node| {
        const si = ir.syms[psym];
        if (si.arity != 0 or si.nxt_phase_lost) return error.Unsupported;
        bhead = try self.push_bind(.{
            .kind = .thunk,
            .sym = psym,
            .next = bhead,
            .a = arg_node,
            .b = f.bind,
        });
    }
    try self.active_defs.append(self.gpa, def_idx);
    try self.push_frame(.{
        .kind = .restore_ctx,
        .a = @intCast(self.active_defs.items.len),
        .b = 1,
    });
    try self.push_eval(def.body, bhead, f.pol);
}

pub fn eval_builtin(self: *Lowerer, bi: u32, args: []const ExprId, f: Frame) SymError!void {
    assert(bi < stdlib.table.len);
    assert(f.kind == .eval_node);
    const bid = stdlib.table[bi].info.id;
    switch (bid) {
        .boolean_set => {
            if (args.len != 0) return error.Unsupported;
            const raw = self.pool.mk_set(&.{
                self.pool.mk_bool(false),
                self.pool.mk_bool(true),
            }) catch return error.EvalFailed;
            const bs = self.pool.promote(raw) catch return error.EvalFailed;
            try self.vstack.append(self.gpa, try self.add_val(.{ .set_const = bs }));
        },
        .nat => {
            if (args.len != 0) return error.Unsupported;
            const ns = self.pool.mk_inf(.inf_nat) catch return error.EvalFailed;
            try self.vstack.append(self.gpa, try self.add_val(.{ .set_const = ns }));
        },
        .int_set => {
            if (args.len != 0) return error.Unsupported;
            const is = self.pool.mk_inf(.inf_int) catch return error.EvalFailed;
            try self.vstack.append(self.gpa, try self.add_val(.{ .set_const = is }));
        },
        .len, .head, .tail, .cardinality => {
            if (args.len != 1) return error.Unsupported;
            try self.push_frame(.{ .kind = .builtin_step, .a = bi });
            try self.push_eval(args[0], f.bind, .both);
        },
        else => return self.eval_const_fallback(f),
    }
}

pub fn step_builtin(self: *Lowerer) SymError!void {
    const f = self.frames.pop().?;
    assert(f.a < stdlib.table.len);
    const arg = self.vstack.pop().?;
    assert(arg < self.vals.items.len);
    const arg_def = self.get_val_def(arg);
    const bid = stdlib.table[f.a].info.id;
    const out: SymValId = switch (bid) {
        .len => blk: {
            if (self.vals.items[arg] != .tuple_v) return error.Unsupported;
            break :blk try self.mk_int_const(self.vals.items[arg].tuple_v.len);
        },
        .head => blk: {
            if (self.vals.items[arg] != .tuple_v) return error.Unsupported;
            const t = self.vals.items[arg].tuple_v;
            if (t.len == 0) return error.Unsupported;
            break :blk self.val_ids.items[t.start];
        },
        .tail => blk: {
            if (self.vals.items[arg] != .tuple_v) return error.Unsupported;
            const t = self.vals.items[arg].tuple_v;
            if (t.len == 0) return error.Unsupported;
            break :blk try self.add_val(.{
                .tuple_v = .{ .start = t.start + 1, .len = t.len - 1 },
            });
        },
        .cardinality => try self.encode_cardinality(arg),
        else => return error.Unsupported,
    };
    try self.vstack.append(self.gpa, try self.with_extra_def(out, arg_def));
}

pub fn encode_cardinality(self: *Lowerer, set_id: SymValId) SymError!SymValId {
    assert(set_id < self.vals.items.len);
    assert(self.pool.consistent());
    switch (self.vals.items[set_id]) {
        .set_const => |sv| {
            const sz = self.pool.known_size(sv);
            if (sz < 0) return error.Unsupported;
            return self.mk_int_const(sz);
        },
        .fin_set_v => |r| {
            var bits: [max_fcn_dom]smt.Lit = undefined;
            if (r.len > max_fcn_dom) return error.Unsupported;
            for (0..r.len) |i| bits[i] = self.set_elems.items[r.start + i].lit;
            const fs = try self.solver.finite_set_const(bits[0..r.len]);
            return self.mk_int_var(try self.solver.finite_set_card_var(fs));
        },
        .set_enum => |r| return self.encode_enum_set_card(r),
        .set_bin => {
            var univ: std.ArrayList(ValueId) = .empty;
            defer univ.deinit(self.gpa);
            var bits: [max_fcn_dom]smt.Lit = undefined;
            if (!try self.materialize_set_bits(set_id, &univ, &bits)) return error.Unsupported;
            const fs = try self.solver.finite_set_const(bits[0..univ.items.len]);
            return self.mk_int_var(try self.solver.finite_set_card_var(fs));
        },
        else => return error.Unsupported,
    }
}

pub fn encode_enum_set_card(self: *Lowerer, r: Range) SymError!SymValId {
    assert(@as(usize, r.start) + r.len <= self.val_ids.items.len);
    assert(self.pool.consistent());
    if (r.len == 0) return self.mk_int_const(0);
    if (r.len == 1) return self.mk_int_const(1);
    if (r.len > max_fcn_dom) return error.Unsupported;
    var bits: [max_fcn_dom]smt.Lit = undefined;
    bits[0] = smt.lit_true;
    for (1..r.len) |i| {
        var neqs: std.ArrayList(smt.Lit) = .empty;
        defer neqs.deinit(self.gpa);
        for (0..i) |j| {
            const eq_ij = try self.encode_eq(
                self.val_ids.items[r.start + i],
                self.val_ids.items[r.start + j],
            );
            try neqs.append(self.gpa, smt.neg(eq_ij));
        }
        bits[i] = try self.solver.mk_and(neqs.items);
    }
    const fs = try self.solver.finite_set_const(bits[0..r.len]);
    return self.mk_int_var(try self.solver.finite_set_card_var(fs));
}

pub fn init_sym_consts(self: *Lowerer, names: []const StrId) SymError!void {
    assert(self.pool.consistent());
    assert(self.sym_consts.count() == 0);
    for (names) |nm| {
        const av = try self.solver.new_int();
        const sv = try self.mk_int_var(av);
        try self.sym_consts.put(self.gpa, nm, sv);
    }
    if (names.len == 0) return;
    for (self.groups.assumes) |a| {
        const lit = try self.lower_pred(a.root, &.{}, null, .pos, 0, false);
        if (self.last_def != smt.lit_true) return error.Unsupported;
        try self.solver.assert_lit(lit);
    }
}

pub fn push_unary_op(
    self: *Lowerer,
    fk: FrameKind,
    arg: ExprId,
    f: Frame,
    pol: Polarity,
) SymError!void {
    assert(arg < self.model.ir.tags.len);
    assert(f.kind == .eval_node);
    try self.push_frame(.{ .kind = fk });
    try self.push_eval(arg, f.bind, pol);
}

pub fn push_bin_op(
    self: *Lowerer,
    fk: FrameKind,
    args: []const ExprId,
    f: Frame,
    pol_l: Polarity,
    pol_r: Polarity,
    a: u32,
) SymError!void {
    assert(args.len == 2);
    assert(f.kind == .eval_node);
    var cont = f.cont(fk, pol_r).abc(a, 0, 0);
    cont.node = args[1];
    try self.defer_eval(cont, args[0], pol_l);
}

pub fn push_seq_op(
    self: *Lowerer,
    fk: FrameKind,
    args_start: u32,
    args_len: u32,
    f: Frame,
    pol: Polarity,
) SymError!void {
    assert(f.kind == .eval_node);
    assert(@as(usize, args_start) + args_len <= self.model.ir.extra_ids.len);
    var cont = f.cont(fk, pol).abc(args_start, args_len, @intCast(self.vstack.items.len));
    cont.node = invalid;
    try self.push_frame(cont);
}

pub fn eval_op(
    self: *Lowerer,
    kind: CoreOp,
    args_start: u32,
    args_len: u32,
    f: Frame,
) SymError!void {
    const args = self.model.ir.ids_slice(args_start, args_len);
    assert(f.kind == .eval_node);
    assert(args.len < invalid);
    switch (kind) {
        .not_op => try self.push_unary_op(.not_op, args[0], f, f.pol.flip()),
        .and_ => try self.push_seq_op(.and_seq, args_start, args_len, f, f.pol),
        .or_ => try self.push_seq_op(.or_seq, args_start, args_len, f, f.pol),
        .imp => try self.push_bin_op(.imp_step, args, f, f.pol.flip(), f.pol, 0),
        .eqv => try self.push_bin_op(.eqv_step, args, f, .both, .both, 0),
        .eq, .ne, .lt, .le, .gt, .ge, .tuple_check_len => {
            try self.push_bin_op(.cmp_step, args, f, .both, .both, @backingInt(kind));
        },
        .neg => try self.push_unary_op(.neg_op, args[0], f, .both),
        .add, .sub, .mul, .div_floor, .mod_op, .pow_op, .dot_dot => {
            try self.push_bin_op(.arith_step, args, f, .both, .both, @backingInt(kind));
        },
        .in_set, .not_in_set => {
            const neg_f: u32 = @intFromBool(kind == .not_in_set);
            try self.push_bin_op(.in_step, args, f, .both, .both, neg_f);
        },
        .box_act, .angle_act => {
            const fk: FrameKind = if (kind == .box_act) .box_act_step else .angle_act_step;
            var cont = f.cont(fk, f.pol);
            cont.node = args[1];
            try self.defer_eval(cont, args[0], f.pol);
        },
        .tuple => try self.push_seq_op(.tuple_step, args_start, args_len, f, .both),
        .set_enum => try self.push_seq_op(.set_enum_step, args_start, args_len, f, .both),
        .cross => try self.push_seq_op(.cross_step, args_start, args_len, f, .both),
        .cup, .cap, .set_diff => {
            const sbk: SetBinKind = switch (kind) {
                .cup => .cup,
                .cap => .cap,
                .set_diff => .diff,
                else => unreachable,
            };
            try self.push_bin_op(.set_bin_step, args, f, .both, .both, @backingInt(sbk));
        },
        .fcn_set => try self.push_bin_op(.fcn_set_step, args, f, .both, .both, 0),
        .subseteq => try self.push_bin_op(.subseteq_step, args, f, .both, .both, 0),
        .powerset => try self.push_unary_op(.powerset_step, args[0], f, .both),
        .big_union => try self.push_unary_op(.big_union_step, args[0], f, .both),
        .fcn_single => try self.push_bin_op(.fcn_single_step, args, f, .both, .both, 0),
        .fcn_combine => try self.push_bin_op(.fcn_combine_step, args, f, .both, .both, 0),
        .domain => try self.push_unary_op(.domain_step, args[0], f, .both),
        else => return error.Unsupported,
    }
}

pub fn step_not(self: *Lowerer) SymError!void {
    _ = self.frames.pop();
    const v = self.vstack.pop().?;
    assert(v < self.vals.items.len);
    assert(self.val_defs.items.len == self.vals.items.len);
    if (self.vals.items[v] != .bool_v) return error.Unsupported;
    const lit = smt.neg(self.vals.items[v].bool_v);
    try self.vstack.append(self.gpa, try self.mk_bool_val_def(lit, self.get_val_def(v)));
}

pub fn step_bool_seq(self: *Lowerer) SymError!void {
    const f = self.top_frame();
    assert(f.c <= self.vstack.items.len);
    assert(f.kind == .and_seq or f.kind == .or_seq);
    const is_and = f.kind == .and_seq;
    if (f.step > 0) {
        const last = self.vals.items[self.vstack.items[self.vstack.items.len - 1]];
        if (last != .bool_v) return error.Unsupported;
        const short_lit = if (is_and) smt.lit_false else smt.lit_true;
        if (last.bool_v == short_lit) {
            const def_seq = try self.seq_definedness(self.vstack.items[f.c..], is_and);
            self.vstack.items.len = f.c;
            _ = self.frames.pop();
            try self.vstack.append(self.gpa, try self.mk_bool_val_def(short_lit, def_seq));
            return;
        }
    }
    if (f.step < f.b) {
        const nid = self.model.ir.extra_ids[f.a + f.step];
        try self.eval_next(f, nid, f.pol);
        return;
    }
    const base = f.c;
    _ = self.frames.pop();
    const slice = self.vstack.items[base..];
    const def_seq = try self.seq_definedness(slice, is_and);
    self.lit_scratch.clearRetainingCapacity();
    for (slice) |vid| {
        if (self.vals.items[vid] != .bool_v) return error.Unsupported;
        try self.lit_scratch.append(self.gpa, self.vals.items[vid].bool_v);
    }
    self.vstack.items.len = base;
    const out = if (is_and)
        try self.solver.mk_and(self.lit_scratch.items)
    else
        try self.solver.mk_or(self.lit_scratch.items);
    try self.vstack.append(self.gpa, try self.mk_bool_val_def(out, def_seq));
}

pub fn step_bool_bin(self: *Lowerer, is_imp: bool) SymError!void {
    const f = self.top_frame();
    assert(f.node < self.model.ir.tags.len);
    assert(f.step <= 1);
    if (f.step == 0) {
        const lhs = self.vstack.pop().?;
        if (self.vals.items[lhs] != .bool_v) return error.Unsupported;
        const a = self.vals.items[lhs].bool_v;
        const a_def = self.get_val_def(lhs);
        if (is_imp and a == smt.lit_false) {
            _ = self.frames.pop();
            try self.vstack.append(self.gpa, try self.mk_bool_val_def(smt.lit_true, a_def));
            return;
        }
        f.lit = a;
        f.def_lit = a_def;
        f.step = 1;
        try self.push_eval(f.node, f.bind, if (is_imp) f.pol else .both);
        return;
    }
    const a = f.lit;
    const a_def = f.def_lit;
    _ = self.frames.pop();
    const rhs = self.vstack.pop().?;
    if (self.vals.items[rhs] != .bool_v) return error.Unsupported;
    const b = self.vals.items[rhs].bool_v;
    const b_def = self.get_val_def(rhs);
    const out = if (is_imp) try self.solver.mk_imp(a, b) else try self.solver.mk_iff(a, b);
    const out_def = if (is_imp)
        try self.solver.mk_and(&.{ a_def, try self.solver.mk_imp(a, b_def) })
    else
        try self.solver.mk_and(&.{ a_def, b_def });
    try self.vstack.append(self.gpa, try self.mk_bool_val_def(out, out_def));
}

pub fn pop_bin_operands(
    self: *Lowerer,
) SymError!?struct { lhs: SymValId, rhs: SymValId, a: u32 } {
    const f = self.top_frame();
    assert(f.step <= 1);
    assert(self.frames.items.len > 0);
    if (try self.begin_operand(f)) return null;
    const a = f.a;
    _ = self.frames.pop();
    const rhs = self.vstack.pop().?;
    const lhs = self.vstack.pop().?;
    assert(lhs < self.vals.items.len);
    assert(rhs < self.vals.items.len);
    return .{ .lhs = lhs, .rhs = rhs, .a = a };
}

pub fn step_cmp(self: *Lowerer) SymError!void {
    const ops = (try self.pop_bin_operands()) orelse return;
    const kind: CoreOp = @fromBackingInt(@intCast(ops.a));
    const lhs = ops.lhs;
    const rhs = ops.rhs;
    const lit = switch (kind) {
        .eq => try self.encode_eq(lhs, rhs),
        .ne => smt.neg(try self.encode_eq(lhs, rhs)),
        .tuple_check_len => blk: {
            if (self.vals.items[lhs] != .tuple_v or self.vals.items[rhs] != .int_v) {
                break :blk smt.lit_false;
            }
            const ri = self.vals.items[rhs].int_v;
            if (ri.len != 0) return error.Unsupported;
            break :blk if (self.vals.items[lhs].tuple_v.len == ri.offset)
                smt.lit_true
            else
                smt.lit_false;
        },
        .lt, .le, .gt, .ge => blk: {
            if (self.vals.items[lhs] != .int_v or self.vals.items[rhs] != .int_v) {
                return error.Unsupported;
            }
            const a = self.vals.items[lhs].int_v;
            const b = self.vals.items[rhs].int_v;
            const sa = self.lin_slice(a);
            const sb = self.lin_slice(b);
            break :blk switch (kind) {
                .lt => try self.solver.mk_lt(sa, a.offset, sb, b.offset),
                .le => try self.solver.mk_le(sa, a.offset, sb, b.offset),
                .gt => try self.solver.mk_gt(sa, a.offset, sb, b.offset),
                .ge => try self.solver.mk_ge(sa, a.offset, sb, b.offset),
                else => unreachable,
            };
        },
        else => unreachable,
    };
    const def_l = try self.combine_defs(&.{ lhs, rhs });
    try self.vstack.append(self.gpa, try self.mk_bool_val_def(lit, def_l));
}

pub fn step_neg(self: *Lowerer) SymError!void {
    _ = self.frames.pop();
    const v = self.vstack.pop().?;
    assert(v < self.vals.items.len);
    assert(self.val_defs.items.len == self.vals.items.len);
    if (self.vals.items[v] != .int_v) return error.Unsupported;
    const nv = try self.lin_scale(self.vals.items[v].int_v, -1);
    self.set_val_def(nv, self.get_val_def(v));
    try self.vstack.append(self.gpa, nv);
}

pub fn step_arith(self: *Lowerer) SymError!void {
    const ops = (try self.pop_bin_operands()) orelse return;
    const kind: CoreOp = @fromBackingInt(@intCast(ops.a));
    const lhs = ops.lhs;
    const rhs = ops.rhs;
    if (self.vals.items[lhs] != .int_v or self.vals.items[rhs] != .int_v) {
        return error.Unsupported;
    }
    const a = self.vals.items[lhs].int_v;
    const b = self.vals.items[rhs].int_v;
    const out: SymValId = switch (kind) {
        .add => try self.lin_add_sub(a, b, false),
        .sub => try self.lin_add_sub(a, b, true),
        .mul => if (a.len == 0)
            try self.lin_scale(b, a.offset)
        else if (b.len == 0)
            try self.lin_scale(a, b.offset)
        else
            return error.Unsupported,
        .div_floor => if (b.len == 0)
            try self.lin_div_mod(a, b.offset, false)
        else
            return error.Unsupported,
        .mod_op => if (b.len == 0)
            try self.lin_div_mod(a, b.offset, true)
        else
            return error.Unsupported,
        .pow_op => try self.const_pow(a, b),
        .dot_dot => try self.add_val(.{ .set_interval = .{ .lo = lhs, .hi = rhs } }),
        else => unreachable,
    };
    self.set_val_def(out, try self.combine_defs(&.{ lhs, rhs }));
    try self.vstack.append(self.gpa, out);
}

pub fn const_pow(self: *Lowerer, a: LinExpr, b: LinExpr) SymError!SymValId {
    assert(self.vals.items.len < invalid);
    if (a.len != 0 or b.len != 0 or b.offset < 0 or b.offset > 62) return error.Unsupported;
    var res: i128 = 1;
    var i: i128 = 0;
    while (i < b.offset) : (i += 1) res = try smt.checked_mul(res, a.offset);
    return self.mk_int_const(res);
}

pub fn eval_next(self: *Lowerer, f: *Frame, node: ExprId, pol: Polarity) SymError!void {
    assert(f == self.top_frame());
    assert(node < self.model.ir.tags.len);
    f.step += 1;
    try self.push_eval(node, f.bind, pol);
}

pub fn begin_operand(self: *Lowerer, f: *Frame) SymError!bool {
    assert(f == self.top_frame());
    if (f.step != 0) return false;
    f.step = 1;
    try self.push_eval(f.node, f.bind, .both);
    return true;
}

pub fn step_bin_bool_rel(
    self: *Lowerer,
    rel: enum { in_set, subseteq },
) SymError!void {
    const ops = (try self.pop_bin_operands()) orelse return;
    const negate = rel == .in_set and ops.a != 0;
    const lhs = ops.lhs;
    const rhs = ops.rhs;
    const raw = switch (rel) {
        .in_set => try self.encode_in_set(lhs, rhs),
        .subseteq => try self.encode_subseteq(lhs, rhs),
    };
    const out = if (negate) smt.neg(raw) else raw;
    const def_l = try self.combine_defs(&.{ lhs, rhs });
    try self.vstack.append(self.gpa, try self.mk_bool_val_def(out, def_l));
}

pub fn step_box_angle(self: *Lowerer) SymError!void {
    const f = self.top_frame();
    assert(f.step <= 1);
    if (f.step == 0) {
        const act_v = self.vstack.pop().?;
        if (self.vals.items[act_v] != .bool_v) return error.Unsupported;
        const act_lit = self.vals.items[act_v].bool_v;
        const act_def = self.get_val_def(act_v);
        const is_box = f.kind == .box_act_step;
        if ((is_box and act_lit == smt.lit_true) or (!is_box and act_lit == smt.lit_false)) {
            _ = self.frames.pop();
            try self.vstack.append(self.gpa, try self.mk_bool_val_def(act_lit, act_def));
            return;
        }
        f.lit = act_lit;
        f.def_lit = act_def;
        f.step = 1;
        try self.push_eval(f.node, f.bind, .both);
        return;
    }
    const is_box = f.kind == .box_act_step;
    const act_lit = f.lit;
    const act_def = f.def_lit;
    _ = self.frames.pop();
    const unch_v = self.vstack.pop().?;
    if (self.vals.items[unch_v] != .bool_v) return error.Unsupported;
    const ulit = self.vals.items[unch_v].bool_v;
    const out = if (is_box)
        try self.solver.mk_or(&.{ act_lit, ulit })
    else
        try self.solver.mk_and(&.{ act_lit, smt.neg(ulit) });
    const guard_unch = if (is_box) smt.neg(act_lit) else act_lit;
    const out_def = try self.solver.mk_and(&.{
        act_def,
        try self.solver.mk_imp(guard_unch, self.get_val_def(unch_v)),
    });
    try self.vstack.append(self.gpa, try self.mk_bool_val_def(out, out_def));
}
