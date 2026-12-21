//! `ExprLowerer` driver: frame stepping, identifiers, operators and symbolic equality.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const btor2_limits = @import("btor2_limits.zig");
const btor2_lowerer = @import("btor2_lowerer.zig");
const btor2_types = @import("btor2_types.zig");
const eval_persist = @import("eval_persist.zig");
const intern = @import("intern.zig");
const value = @import("value.zig");

const BtorError = btor2_types.BtorError;
const BtorOp = btor2_types.BtorOp;
const Bv256 = btor2_types.Bv256;
const ExprLowerer = btor2_lowerer.ExprLowerer;
const LowerFrame = btor2_types.LowerFrame;
const LowerFrameKind = btor2_types.LowerFrameKind;
const NodeId = ast.NodeId;
const RecFieldVal = btor2_types.RecFieldVal;
const StrId = intern.StrId;
const SymVal = btor2_types.SymVal;
const ValueId = value.ValueId;
const const_eval_budget = btor2_limits.const_eval_budget;
const invalid = intern.invalid_id;
const max_call_depth = btor2_limits.max_call_depth;
const max_lower_frames = btor2_limits.max_lower_frames;
const max_lower_steps = btor2_limits.max_lower_steps;
const none_val = value.none;

pub fn lower(self: *ExprLowerer, root: NodeId, root_env: u32) BtorError!SymVal {
    assert(root != invalid);
    assert(root_env < self.env.cells.items.len);
    const pmark = eval_persist.mark_persist(self.env);
    defer eval_persist.restore_persist(self.env, pmark);
    const fbase = self.frames.items.len;
    const vbase = self.vstack.items.len;
    const lbase = self.locals.items.len;
    const abase = self.at_stack.items.len;
    const cbase = self.catch_marks.items.len;
    const saved_depth = self.call_depth;
    const saved_prime = self.prime_active;
    errdefer {
        self.call_depth = saved_depth;
        self.prime_active = saved_prime;
        self.frames.shrinkRetainingCapacity(fbase);
        self.vstack.shrinkRetainingCapacity(vbase);
        self.locals.shrinkRetainingCapacity(lbase);
        self.at_stack.shrinkRetainingCapacity(abase);
        self.catch_marks.shrinkRetainingCapacity(cbase);
    }
    try self.push_expr(.expr, root, root_env);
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
        self.at_stack.shrinkRetainingCapacity(mark.at_stack);
        self.call_depth = mark.call_depth;
        self.prime_active = mark.prime_active;
        const elems = self.bound_fallback(fr.extra_a, fr.env) catch |e| {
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

pub fn lower_bool(self: *ExprLowerer, root: NodeId, root_env: u32) BtorError!u32 {
    assert(root != invalid);
    assert(root_env < self.env.cells.items.len);
    const v = try self.lower(root, root_env);
    return self.as_bool(v);
}

pub fn step_frame(self: *ExprLowerer, fr: LowerFrame) BtorError!void {
    assert(self.steps <= max_lower_steps);
    assert(fr.env < self.env.cells.items.len);
    switch (fr.kind) {
        .expr => try self.step_expr(fr.node, fr.env),
        .op_eval => try self.step_op_eval(fr),
        .if_cond => try self.step_if_cond(fr),
        .if_then => try self.step_if_then(fr),
        .if_else => try self.step_if_else(fr),
        .case_arm_guard => try self.step_case_guard(fr),
        .case_arm_body => try self.step_case_body(fr),
        .case_other => try self.step_case_other(fr),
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
        .call_pop => {
            assert(self.call_depth > 0);
            self.call_depth -= 1;
            self.locals.shrinkRetainingCapacity(fr.extra_a);
        },
        .let_pop => self.locals.shrinkRetainingCapacity(fr.extra_a),
        .prime_pop => self.prime_active = fr.flag,
        .set_filter_step => try self.step_set_filter(fr),
        .set_map_step => try self.step_set_map(fr),
        .bound_set => try self.step_bound_set(fr),
    }
}

pub fn step_expr(self: *ExprLowerer, nid: NodeId, cur_env: u32) BtorError!void {
    assert(nid != invalid);
    assert(cur_env < self.env.cells.items.len);
    switch (self.env.node(nid)) {
        .bool_lit => |bv| try self.vstack.append(self.arena, .{
            .bv_bool = if (bv) self.b.one1 else self.b.zero1,
        }),
        .int_lit => |iv| try self.vstack.append(self.arena, .{
            .bv_int = try self.b.const_i64(self.int_width, iv),
        }),
        .str_lit => |sid| {
            const sv = try self.env.pool.mk_str(sid);
            const pv = try self.env.pool.promote(sv);
            try self.vstack.append(self.arena, .{ .const_val = pv });
        },
        .at_val => {
            if (self.at_stack.items.len == 0) return error.Unsupported;
            const top = self.at_stack.items[self.at_stack.items.len - 1];
            try self.vstack.append(self.arena, top);
        },
        .ident => |id| try self.lower_ident(nid, id.name, id.module_alias, cur_env),
        .op => |op| try self.start_op(nid, op.kind, op.args, cur_env),
        .apply => |ap| try self.start_apply(nid, ap.op_name, ap.module_alias, ap.args, cur_env),
        else => try self.step_expr_compound(nid, cur_env),
    }
}

pub fn push_expr(
    self: *ExprLowerer,
    kind: LowerFrameKind,
    nid: NodeId,
    cur_env: u32,
) BtorError!void {
    assert(nid != invalid);
    assert(cur_env < self.env.cells.items.len);
    try self.frames.append(self.arena, .{ .kind = kind, .node = nid, .env = cur_env });
}

pub fn step_expr_compound(self: *ExprLowerer, nid: NodeId, cur_env: u32) BtorError!void {
    assert(nid != invalid);
    assert(cur_env < self.env.cells.items.len);
    switch (self.env.node(nid)) {
        .if_expr => |ie| {
            try self.push_expr(.if_cond, nid, cur_env);
            try self.push_expr(.expr, ie.cond, cur_env);
        },
        .case_expr => |ce| try self.start_case(nid, ce, cur_env),
        .let_in => |lt| {
            const lenv = self.env.bind_let_defs(cur_env, lt.defs, lt.insts) catch
                return error.EvalFailed;
            try self.frames.append(self.arena, .{
                .kind = .let_pop,
                .node = nid,
                .env = cur_env,
                .extra_a = @intCast(self.locals.items.len),
            });
            try self.push_expr(.expr, lt.body, lenv);
        },
        .record => |fields| try self.start_record(nid, fields, cur_env),
        .field_access => |fa| {
            try self.frames.append(self.arena, .{
                .kind = .field_access_eval,
                .node = nid,
                .env = cur_env,
                .extra_a = fa.field,
            });
            try self.push_expr(.expr, fa.rec, cur_env);
        },
        .fcn_def => |fd| try self.start_fcn_def(nid, fd, cur_env),
        .fcn_apply => |fa| try self.start_fcn_apply(nid, fa, cur_env),
        .except => |ex| {
            try self.push_expr(.except_base, nid, cur_env);
            try self.push_expr(.expr, ex.base, cur_env);
        },
        .quant => |q| try self.start_quant(nid, q, cur_env),
        .choose => |ch| try self.start_choose(nid, ch, cur_env),
        .label => |lb| try self.push_expr(.expr, lb.body, cur_env),
        .set_filter => |sf| try self.start_set_filter(nid, sf, cur_env),
        .set_map => |sm| try self.start_set_map(nid, sm, cur_env),
        else => try self.lower_const_fallback(nid, cur_env),
    }
}

pub fn lower_const_fallback(self: *ExprLowerer, nid: NodeId, cur_env: u32) BtorError!void {
    assert(nid != invalid);
    assert(cur_env < self.env.cells.items.len);
    const v = self.env.eval_const_bounded(nid, cur_env, false, const_eval_budget) catch {
        self.env.reset_scratch();
        return error.Unsupported;
    };
    const pv = self.env.pool.promote(v) catch |err| {
        self.env.reset_scratch();
        return err;
    };
    self.env.reset_scratch();
    try self.vstack.append(self.arena, try self.sym_from_const(pv));
}

pub fn sym_from_const(self: *ExprLowerer, pv: ValueId) BtorError!SymVal {
    assert(pv != none_val);
    assert(self.env.pool.consistent());
    return switch (self.env.pool.tag(pv)) {
        .bool_v => .{
            .bv_bool = if (self.env.pool.bool_of(pv)) self.b.one1 else self.b.zero1,
        },
        .int_v => .{
            .bv_int = try self.b.const_i64(self.int_width, self.env.pool.int_of(pv)),
        },
        else => .{ .const_val = pv },
    };
}

pub fn lookup_local(self: *const ExprLowerer, name: StrId) ?SymVal {
    assert(name != invalid);
    assert(self.locals.items.len <= 4096);
    var i = self.locals.items.len;
    while (i > 0) {
        i -= 1;
        if (self.locals.items[i].name == name) return self.locals.items[i].val;
    }
    return null;
}

pub fn lower_ident(
    self: *ExprLowerer,
    nid: NodeId,
    name: StrId,
    alias: StrId,
    cur_env: u32,
) BtorError!void {
    assert(name != invalid);
    assert(cur_env < self.env.cells.items.len);
    if (alias == invalid) {
        if (self.lookup_local(name)) |lv| {
            try self.vstack.append(self.arena, lv);
            return;
        }
    }
    const found = self.env.resolve_def_in_env(cur_env, alias, name) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => null,
    };
    if (found) |rd| {
        const def = self.env.def_of(rd.def);
        if (def.params.len == 0 and def.body != invalid) {
            if (self.call_depth >= max_call_depth) return error.Unsupported;
            self.call_depth += 1;
            try self.frames.append(self.arena, .{
                .kind = .call_pop,
                .node = nid,
                .env = cur_env,
                .extra_a = @intCast(self.locals.items.len),
            });
            try self.push_expr(.expr, def.body, rd.env);
            return;
        }
    } else if (alias == invalid) {
        if (self.env.var_index.get(name)) |vi| {
            const table = if (self.prime_active)
                (self.nxt_vars orelse return error.Unsupported)
            else
                self.cur_vars;
            try self.vstack.append(self.arena, table[vi]);
            return;
        }
        const txt = self.env.name_text(name);
        if (std.mem.eql(u8, txt, "TRUE")) {
            try self.vstack.append(self.arena, .{ .bv_bool = self.b.one1 });
            return;
        }
        if (std.mem.eql(u8, txt, "FALSE")) {
            try self.vstack.append(self.arena, .{ .bv_bool = self.b.zero1 });
            return;
        }
    }
    try self.lower_const_fallback(nid, cur_env);
}

pub fn start_op(
    self: *ExprLowerer,
    nid: NodeId,
    kind: ast.OpKind,
    args_range: ast.RangeSlice,
    cur_env: u32,
) BtorError!void {
    const args = self.env.node_ids(args_range);
    assert(cur_env < self.env.cells.items.len);
    assert(args.len <= 256);
    if (kind == .prime) {
        if (args.len != 1 or self.nxt_vars == null or self.prime_active) return error.Unsupported;
        try self.frames.append(self.arena, .{
            .kind = .prime_pop,
            .node = nid,
            .env = cur_env,
            .flag = self.prime_active,
        });
        self.prime_active = true;
        try self.push_expr(.expr, args[0], cur_env);
        return;
    }
    if (kind == .unchanged) {
        return self.lower_unchanged_pred(args[0], cur_env);
    }
    try self.frames.append(self.arena, .{
        .kind = .op_eval,
        .node = nid,
        .env = cur_env,
        .total = @intCast(args.len),
        .extra_a = @backingInt(kind),
    });
    var i = args.len;
    while (i > 0) {
        i -= 1;
        try self.push_expr(.expr, args[i], cur_env);
    }
}

pub fn lower_unchanged_pred(self: *ExprLowerer, target: NodeId, cur_env: u32) BtorError!void {
    assert(target != invalid);
    if (self.nxt_vars == null) return error.Unsupported;
    var buf: [64]u8 = undefined;
    const cnt = (self.env.resolve_unchanged_vars(target, cur_env, &buf) catch
        return error.EvalFailed) orelse return error.Unsupported;
    var acc = self.b.one1;
    for (buf[0..cnt]) |vi| {
        const eq = try self.sym_eq(self.nxt_vars.?[vi], self.cur_vars[vi]);
        acc = try self.b.bin_same(.and_op, acc, eq);
    }
    try self.vstack.append(self.arena, .{ .bv_bool = acc });
}

pub fn step_op_eval(self: *ExprLowerer, fr: LowerFrame) BtorError!void {
    const kind: ast.OpKind = @fromBackingInt(@intCast(fr.extra_a));
    assert(self.vstack.items.len >= fr.total);
    const base = self.vstack.items.len - fr.total;
    const args = self.vstack.items[base..];
    const res = try self.eval_op(kind, args, fr.node, fr.env);
    self.vstack.shrinkRetainingCapacity(base);
    try self.vstack.append(self.arena, res);
}

pub fn eval_op(
    self: *ExprLowerer,
    kind: ast.OpKind,
    args: []const SymVal,
    nid: NodeId,
    cur_env: u32,
) BtorError!SymVal {
    assert(args.len <= 256);
    assert(cur_env < self.env.cells.items.len);
    return switch (kind) {
        .not_op => .{ .bv_bool = try self.b.un_op(.not_op, try self.as_bool(args[0])) },
        .and_op, .conj_list => try self.fold_bool(.and_op, args, self.b.one1),
        .or_op, .disj_list => try self.fold_bool(.or_op, args, self.b.zero1),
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
        .in_set => .{ .bv_bool = try self.eval_in_set(args[0], args[1], cur_env) },
        .not_in_set => blk: {
            const mem = try self.eval_in_set(args[0], args[1], cur_env);
            break :blk .{ .bv_bool = try self.b.un_op(.not_op, mem) };
        },
        .subseteq => .{ .bv_bool = try self.eval_subseteq(args[0], args[1]) },
        .cup, .cap, .set_diff => try self.eval_set_bin(kind, args[0], args[1]),
        .set_enum => try self.eval_set_enum(args, nid, cur_env),
        .tuple => try self.eval_tuple(args),
        .domain => try self.eval_domain(args[0]),
        else => self.eval_op_const(nid, cur_env),
    };
}

pub fn eval_op_int(self: *ExprLowerer, kind: ast.OpKind, args: []const SymVal) BtorError!SymVal {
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

pub fn eval_op_const(self: *ExprLowerer, nid: NodeId, cur_env: u32) BtorError!SymVal {
    assert(nid != invalid);
    assert(cur_env < self.env.cells.items.len);
    const v = self.env.eval_const_bounded(nid, cur_env, false, const_eval_budget) catch {
        self.env.reset_scratch();
        return error.Unsupported;
    };
    const pv = self.env.pool.promote(v) catch |err| {
        self.env.reset_scratch();
        return err;
    };
    self.env.reset_scratch();
    return self.sym_from_const(pv);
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
        .const_val => |v| if (self.env.pool.tag(v) == .bool_v)
            (if (self.env.pool.bool_of(v)) self.b.one1 else self.b.zero1)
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
        .const_val => |v| if (self.env.pool.tag(v) == .int_v)
            self.b.const_i64(self.int_width, self.env.pool.int_of(v))
        else
            error.Unsupported,
        else => error.Unsupported,
    };
}

pub fn const_of_sym(self: *ExprLowerer, sv: SymVal) error{OutOfMemory}!?ValueId {
    assert(self.env.pool.consistent());
    if (sv == .const_val) return sv.const_val;
    if (sv == .bv_bool) {
        if (sv.bv_bool == self.b.one1) return self.env.pool.mk_bool(true);
        if (sv.bv_bool == self.b.zero1) return self.env.pool.mk_bool(false);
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
            const id = self.env.pool.mk_int(iv) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return null,
            };
            return self.env.pool.promote(id) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => null,
            };
        }
    }
    return null;
}

pub fn try_const_record(self: *ExprLowerer, fields: []const RecFieldVal) BtorError!?ValueId {
    assert(fields.len <= 64);
    assert(self.env.pool.consistent());
    var names: [64]StrId = undefined;
    var vals: [64]ValueId = undefined;
    for (fields, 0..) |f, i| {
        names[i] = f.name;
        vals[i] = (try self.const_of_sym(f.val)) orelse return null;
    }
    const rec = try self.env.pool.mk_record(names[0..fields.len], vals[0..fields.len]);
    return try self.env.pool.promote(rec);
}

pub fn sym_eq(self: *ExprLowerer, a: SymVal, b: SymVal) BtorError!u32 {
    assert(self.b.bv1 == 1);
    assert(self.int_width >= 16);
    return self.bool_run(.{ .eq = .{ a, b } });
}
