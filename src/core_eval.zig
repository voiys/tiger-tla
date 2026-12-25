//! Direct iterative stack-machine evaluator over immutable `core_ir.CoreModel`.
//!
//! Zero imports of `ast.zig` or `eval.zig`. Zero writes to `ModelEnv.cells`.
//! Zero recursion: every expression, short-circuit, binder, EXCEPT, and user op call runs on
//! one explicit `Frame` stack.

const std = @import("std");
const assert = std.debug.assert;
const bind = @import("core_eval_bind.zig");
const core_ir = @import("core_ir.zig");
const core_ir_const = @import("core_ir_const.zig");
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");

const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;
const CoreModel = core_ir.CoreModel;
const CoreOp = core_ir.CoreOp;
const invalid = core_ir.invalid_id;

pub const ErrKind = bind.ErrKind;
pub const EvalOutcome = union(enum) { ok: ValueId, err: ErrKind };
pub const EvalError = bind.EvalError;
pub const EvalConfig = struct { verify_may_error: bool = false, step_budget: ?u64 = null };

const EnvEntry = struct {
    sym: SymId,
    is_thunk: bool,
    val: ValueId,
    expr: ExprId,
    env: u32,
    next: u32,
};

const FrameKind = enum(u8) {
    eval,
    op_args,
    short_bool,
    if_cond,
    if_body,
    builtin_args,
    op_call_body,
    apply_lambda,
    fcn_apply_args,
    field_get,
    tuple_proj,
    thunk_force,
    sum_fold_set,
    sum_fold_fcn,
    quant_set,
    quant_body,
    choose_set,
    choose_body,
    filter_set,
    filter_body,
    map_set,
    map_body,
    fcn_set,
    fcn_body,
    record_fields,
    except_base,
    except_key,
    except_val,
};

const Frame = struct {
    kind: FrameKind,
    expr: ExprId,
    env: u32,
    step: u32 = 0,
    vbase: u32 = 0,
    a: u32 = 0,
    b: u32 = 0,
    c: u32 = 0,
};

const StepRes = bind.StepRes;

const Machine = struct {
    gpa: std.mem.Allocator,
    model: *const CoreModel,
    pool: *ValuePool,
    ctx: *stdlib.Ctx,
    cur: ?[]const ValueId,
    nxt: ?[]const ValueId,
    cfg: EvalConfig,
    frames: std.ArrayList(Frame) = .empty,
    vstack: std.ArrayList(ValueId) = .empty,
    envs: std.ArrayList(EnvEntry) = .empty,
    const_cache: []ValueId = &.{},
    steps: u64 = 0,

    fn deinit(self: *Machine) void {
        assert(self.model.var_names.len == self.model.var_count);
        assert(self.pool.consistent());
        self.frames.deinit(self.gpa);
        self.vstack.deinit(self.gpa);
        self.envs.deinit(self.gpa);
        if (self.const_cache.len > 0) self.gpa.free(self.const_cache);
    }

    fn resolve_const(self: *Machine, ci: u32) EvalError!StepRes {
        const ir = &self.model.ir;
        assert(ci < ir.consts.len);
        if (self.const_cache.len > 0 and self.const_cache[ci] != value.none) {
            return .{ .ret = self.const_cache[ci] };
        }
        const cp = ir.const_pool orelse return .{ .ret = ir.consts[ci] };
        if (cp == self.pool) return .{ .ret = ir.consts[ci] };
        const copied = core_ir_const.copy_value_into(
            self.gpa,
            self.pool,
            cp,
            ir.consts[ci],
        ) catch |e| return switch (e) {
            error.OutOfMemory => error.OutOfMemory,
            error.Unsupported, error.EvalFailed => .{ .err = .other },
        };
        if (self.const_cache.len > 0) self.const_cache[ci] = copied;
        return .{ .ret = copied };
    }

    pub fn bind_env(
        self: *Machine,
        parent: u32,
        sym: SymId,
        is_thunk: bool,
        val: ValueId,
        expr: ExprId,
        env: u32,
    ) !u32 {
        assert(sym < self.model.ir.syms.len);
        const idx: u32 = @intCast(self.envs.items.len);
        try self.envs.append(self.gpa, .{
            .sym = sym,
            .is_thunk = is_thunk,
            .val = val,
            .expr = expr,
            .env = env,
            .next = parent,
        });
        return idx;
    }

    fn lookup(self: *const Machine, env: u32, sym: SymId) ?u32 {
        assert(sym < self.model.ir.syms.len);
        var cur = env;
        var hops: u32 = 0;
        while (cur != invalid and hops < 1 << 16) : (hops += 1) {
            assert(cur < self.envs.items.len);
            if (self.envs.items[cur].sym == sym) return cur;
            cur = self.envs.items[cur].next;
        }
        return null;
    }

    pub fn push_eval(self: *Machine, expr: ExprId, env: u32) !void {
        assert(expr < self.model.ir.tags.len);
        try self.frames.append(self.gpa, .{
            .kind = .eval,
            .expr = expr,
            .env = env,
            .vbase = @intCast(self.vstack.items.len),
        });
    }

    pub fn map_err(self: *const Machine, err: value.Error, fallback: ErrKind) EvalError!StepRes {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        const msg = self.pool.error_text();
        if (std.mem.indexOf(u8, msg, "division by zero") != null or
            std.mem.indexOf(u8, msg, "second argument of \\div is 0") != null or
            std.mem.indexOf(u8, msg, "second argument of / is 0") != null or
            std.mem.indexOf(u8, msg, "second argument of %") != null or
            std.mem.indexOf(u8, msg, "modulus") != null) return .{ .err = .div_zero };
        if (std.mem.indexOf(u8, msg, "overflow") != null) return .{ .err = .overflow };
        if (std.mem.indexOf(u8, msg, "not in the domain") != null or
            std.mem.indexOf(u8, msg, "out of range") != null) return .{ .err = .bad_domain };
        if (std.mem.indexOf(u8, msg, "field") != null) return .{ .err = .bad_field };
        if (std.mem.indexOf(u8, msg, "CHOOSE") != null) return .{ .err = .choose_empty };
        if (std.mem.indexOf(u8, msg, "CASE") != null) return .{ .err = .trap_case };
        if (std.mem.indexOf(u8, msg, "non-") != null) return .{ .err = .bad_type };
        return .{ .err = fallback };
    }

    fn check_err(self: *const Machine, expr: ExprId, ek: ErrKind) EvalError!EvalOutcome {
        assert(expr < self.model.ir.meta.len);
        if (self.cfg.verify_may_error and !self.model.ir.meta[expr].flags.may_error) {
            return error.MayErrorSoundnessViolation;
        }
        return .{ .err = ek };
    }

    fn run(self: *Machine, root: ExprId, env0: u32) EvalError!EvalOutcome {
        assert(root < self.model.ir.tags.len);
        try self.push_eval(root, env0);
        var pending: ?ValueId = null;
        while (self.frames.items.len > 0) {
            if (self.cfg.step_budget) |b| {
                if (self.steps >= b) return self.check_err(root, .other);
            }
            self.steps += 1;
            const f = self.frames.pop().?;
            pending = switch (try self.step(f, pending)) {
                .cont => null,
                .ret => |v| v,
                .err => |ek| return self.check_err(f.expr, ek),
            };
        }
        assert(pending != null);
        return .{ .ok = pending.? };
    }

    fn step(self: *Machine, f: Frame, ret: ?ValueId) EvalError!StepRes {
        assert(f.expr < self.model.ir.tags.len);
        return switch (f.kind) {
            .eval => self.step_eval(f),
            .short_bool => self.step_short_bool(f, ret.?),
            .op_args => self.step_op_args(f, ret.?),
            .if_cond => self.step_if_cond(f, ret.?),
            .if_body, .op_call_body, .apply_lambda => .{ .ret = ret.? },
            .thunk_force => {
                self.envs.items[f.a].is_thunk = false;
                self.envs.items[f.a].val = ret.?;
                return .{ .ret = ret.? };
            },
            .builtin_args => self.step_builtin_args(f, ret.?),
            .fcn_apply_args => self.step_fcn_apply_args(f, ret.?),
            .field_get => self.step_field_get(f, ret.?),
            .tuple_proj => self.step_tuple_proj(f, ret.?),
            .sum_fold_set => self.step_sum_fold_set(f, ret.?),
            .sum_fold_fcn => self.step_sum_fold_fcn(f, ret.?),
            else => bind.step_binder(self, f, ret.?),
        };
    }

    fn step_eval(self: *Machine, f: Frame) EvalError!StepRes {
        const ir = &self.model.ir;
        const i: usize = f.expr;
        assert(i < ir.tags.len);
        assert(ir.tags.len == ir.a.len);
        return switch (ir.tags[i]) {
            .bool_lit => .{ .ret = self.pool.mk_bool(ir.a[i] != 0) },
            .int_lit => blk: {
                const iv = ir.int_lit_val(f.expr);
                if (iv < value.tlc_int_min or iv > value.tlc_int_max) {
                    break :blk .{ .err = .overflow };
                }
                break :blk .{ .ret = self.pool.mk_int(iv) catch |e|
                    return self.map_err(e, .overflow) };
            },
            .str_lit => .{ .ret = self.pool.mk_str(ir.a[i]) catch |e|
                return self.map_err(e, .other) },
            .const_val => self.resolve_const(ir.a[i]),
            .trap => .{ .err = .trap_case },
            .state_var => self.eval_state_var(ir.a[i], ir.b[i]),
            .local_ref => self.eval_local(ir.a[i], f.env),
            .if_expr => self.push_pair(.if_cond, f.expr, f.env, ir.a[i], 0),
            .let_bind => {
                const nenv = try self.bind_env(f.env, ir.a[i], true, value.none, ir.b[i], f.env);
                try self.push_eval(ir.c[i], nenv);
                return .cont;
            },
            .op => self.start_op(f),
            .builtin_call => self.start_builtin(f),
            .op_call => self.start_op_call(f),
            .apply_expr => self.start_apply_expr(f),
            .fcn_apply => self.start_fcn_apply(f),
            .field_get => self.push_pair(.field_get, f.expr, f.env, ir.a[i], ir.b[i]),
            .tuple_proj => self.push_pair(.tuple_proj, f.expr, f.env, ir.a[i], ir.b[i]),
            else => bind.start_binder(self, f),
        };
    }

    pub fn push_pair(
        self: *Machine,
        kind: FrameKind,
        expr: ExprId,
        env: u32,
        child: ExprId,
        a: u32,
    ) !StepRes {
        assert(expr < self.model.ir.tags.len);
        assert(child < self.model.ir.tags.len);
        try self.frames.append(self.gpa, .{ .kind = kind, .expr = expr, .env = env, .a = a });
        try self.push_eval(child, env);
        return .cont;
    }

    fn eval_state_var(self: *const Machine, vi: u32, phase: u32) StepRes {
        assert(vi < self.model.var_count);
        assert(phase <= 1);
        const row = (if (phase == 1) self.nxt else self.cur) orelse return .{ .err = .no_next };
        return if (vi < row.len) .{ .ret = row[vi] } else .{ .err = .no_next };
    }

    fn eval_local(self: *Machine, sym: SymId, env: u32) EvalError!StepRes {
        assert(sym < self.model.ir.syms.len);
        const idx = self.lookup(env, sym) orelse return .{ .err = .other };
        const ent = self.envs.items[idx];
        if (!ent.is_thunk) return .{ .ret = ent.val };
        try self.frames.append(self.gpa, .{
            .kind = .thunk_force,
            .expr = ent.expr,
            .env = ent.env,
            .a = idx,
        });
        try self.push_eval(ent.expr, ent.env);
        return .cont;
    }

    fn start_op(self: *Machine, f: Frame) EvalError!StepRes {
        const ir = &self.model.ir;
        assert(f.expr < ir.tags.len);
        assert(ir.tags[f.expr] == .op);
        const op = ir.op_of(f.expr);
        const args = ir.ids_slice(ir.b[f.expr], ir.c[f.expr]);
        switch (op) {
            .and_, .or_, .imp, .box_act, .angle_act => {
                if ((op == .and_ or op == .or_) and args.len == 0) {
                    return .{ .ret = self.pool.mk_bool(op == .and_) };
                }
                if ((op == .box_act or op == .angle_act) and args.len != 2) {
                    return .{ .err = .bad_type };
                }
                return self.push_pair(.short_bool, f.expr, f.env, args[0], @backingInt(op));
            },
            .set_enum => if (args.len == 0) return .{ .ret = self.pool.empty_set },
            .tuple => if (args.len == 0) return .{ .ret = self.pool.empty_tuple },
            .sum_fold => {
                if (args.len != 2) return .{ .err = .bad_type };
                return self.push_pair(.sum_fold_set, f.expr, f.env, args[1], args[0]);
            },
            else => {},
        }
        if (args.len == 0) return .{ .err = .other };
        try self.frames.append(self.gpa, .{
            .kind = .op_args,
            .expr = f.expr,
            .env = f.env,
            .vbase = @intCast(self.vstack.items.len),
        });
        try self.push_eval(args[0], f.env);
        return .cont;
    }

    fn step_short_bool(self: *Machine, f: Frame, v: ValueId) EvalError!StepRes {
        const ir = &self.model.ir;
        assert(f.expr < ir.tags.len);
        assert(v != value.none);
        const op: CoreOp = @fromBackingInt(@intCast(@as(u8, @intCast(f.a))));
        const args = ir.ids_slice(ir.b[f.expr], ir.c[f.expr]);
        if (!ValuePool.is_bool(v)) return .{ .err = .bad_type };
        const b = self.pool.bool_of(v);
        if (op == .box_act or op == .angle_act) {
            const is_box = op == .box_act;
            if (f.step == 1) return .{ .ret = self.pool.mk_bool(if (is_box) b else !b) };
            if (b == is_box) return .{ .ret = self.pool.mk_bool(is_box) };
        } else if (op == .imp) {
            if (f.step == 1 or !b) {
                return .{ .ret = self.pool.mk_bool(if (f.step == 0) true else b) };
            }
        } else {
            const is_and = op == .and_;
            if (b != is_and) return .{ .ret = self.pool.mk_bool(b) };
            if (f.step + 1 >= args.len) return .{ .ret = self.pool.mk_bool(is_and) };
        }
        var nf = f;
        nf.step += 1;
        try self.frames.append(self.gpa, nf);
        try self.push_eval(args[nf.step], f.env);
        return .cont;
    }

    pub fn push_next_arg(self: *Machine, f: Frame, next_expr: ExprId) EvalError!void {
        assert(next_expr < self.model.ir.tags.len);
        assert(f.expr < self.model.ir.tags.len);
        var nf = f;
        nf.step += 1;
        try self.frames.append(self.gpa, nf);
        try self.push_eval(next_expr, f.env);
    }

    fn collect_arg(self: *Machine, f: Frame, v: ValueId, args: []const ExprId) EvalError!bool {
        assert(v != value.none);
        assert(f.step < args.len);
        try self.vstack.append(self.gpa, v);
        if (f.step + 1 < args.len) {
            try self.push_next_arg(f, args[f.step + 1]);
            return false;
        }
        return true;
    }

    fn gather_call_args(self: *Machine, f: Frame, v: ValueId) EvalError!?[]const ValueId {
        const ir = &self.model.ir;
        assert(f.expr < ir.tags.len);
        assert(v != value.none);
        const args = ir.ids_slice(ir.b[f.expr], ir.c[f.expr]);
        if (!try self.collect_arg(f, v, args)) return null;
        return self.vstack.items[f.vbase..];
    }

    fn step_op_args(self: *Machine, f: Frame, v: ValueId) EvalError!StepRes {
        const vals = (try self.gather_call_args(f, v)) orelse return .cont;
        defer self.vstack.items.len = f.vbase;
        return self.eval_op_values(self.model.ir.op_of(f.expr), vals);
    }

    fn eval_op_values(self: *Machine, op: CoreOp, xs: []const ValueId) EvalError!StepRes {
        const p = self.pool;
        assert(p.consistent());
        assert(xs.len >= 1);
        const res: value.Error!ValueId = switch (op) {
            .not_op => if (ValuePool.is_bool(xs[0]))
                p.mk_bool(!p.bool_of(xs[0]))
            else
                return .{ .err = .bad_type },
            .eqv => if (ValuePool.is_bool(xs[0]) and ValuePool.is_bool(xs[1]))
                p.mk_bool(p.bool_of(xs[0]) == p.bool_of(xs[1]))
            else
                return .{ .err = .bad_type },
            .eq, .ne => if (p.value_eq(xs[0], xs[1])) |eq| p.mk_bool(eq == (op == .eq)) else |e| e,
            .neg => stdlib.negate(p, xs[0]),
            .in_set, .not_in_set => if (p.contains(xs[1], xs[0])) |yes|
                p.mk_bool(yes == (op == .in_set))
            else |e|
                e,
            .subseteq => stdlib.subseteq(p, xs[0], xs[1]),
            .cup => stdlib.set_union(p, xs[0], xs[1]),
            .cap => stdlib.set_intersect(p, xs[0], xs[1]),
            .set_diff => stdlib.set_difference(p, xs[0], xs[1]),
            .powerset => if (p.is_set(xs[0])) p.mk_subset(xs[0]) else return .{ .err = .bad_type },
            .big_union => stdlib.big_union(p, xs[0]),
            .set_enum => p.mk_set_raw(xs),
            .tuple => p.mk_tuple(xs),
            .cross => p.mk_cross(xs),
            .domain => p.domain(xs[0]),
            .fcn_set => if (p.is_set(xs[0]) and p.is_set(xs[1]))
                p.mk_fcn_set(xs[0], xs[1])
            else
                return .{ .err = .bad_type },
            .seq_cat => stdlib.seq_concat(p, xs[0], xs[1]),
            .fcn_combine => stdlib.at_at(p, xs[0], xs[1]),
            .fcn_single => stdlib.colon_gt(p, xs[0], xs[1]),
            .tuple_check_len => blk: {
                if (p.tag(xs[0]) != .tuple) return .{ .err = .bad_type };
                const want = p.int_of(xs[1]);
                if (want < 0 or p.get(xs[0]).n != @as(u32, @intCast(want))) {
                    return .{ .err = .bad_domain };
                }
                break :blk p.mk_bool(true);
            },
            .check_enum_seq => blk: {
                for (xs) |xv| {
                    if (!p.is_set(xv)) return .{ .err = .bad_type };
                    _ = p.elems(xv) catch |e| return self.map_err(e, .other);
                }
                break :blk xs[0];
            },
            .add,
            .sub,
            .mul,
            .div_floor,
            .div_real,
            .mod_op,
            .pow_op,
            .lt,
            .le,
            .gt,
            .ge,
            .dot_dot,
            => return self.eval_arith_cmp(op, xs),
            else => return .{ .err = .other },
        };
        return if (res) |v| .{ .ret = v } else |e| self.map_err(e, .bad_type);
    }

    fn eval_arith_cmp(self: *Machine, op: CoreOp, xs: []const ValueId) EvalError!StepRes {
        assert(xs.len == 2);
        assert(self.pool.consistent());
        const fn_id: stdlib.Fn = switch (op) {
            .add => .plus,
            .sub => .minus,
            .mul => .times,
            .div_floor => .div_floor,
            .div_real => .div_real,
            .mod_op => .mod_op,
            .pow_op => .pow_op,
            .lt => .lt,
            .le => .le,
            .gt => .gt,
            .ge => .ge,
            .dot_dot => .dot_dot,
            else => unreachable,
        };
        const r = stdlib.arith(self.pool, fn_id, xs[0], xs[1]) catch |e| {
            return self.map_err(e, .bad_type);
        };
        return .{ .ret = r };
    }

    fn step_if_cond(self: *Machine, f: Frame, v: ValueId) EvalError!StepRes {
        const ir = &self.model.ir;
        assert(f.expr < ir.tags.len);
        assert(v != value.none);
        if (!ValuePool.is_bool(v)) return .{ .err = .bad_type };
        const br = if (self.pool.bool_of(v)) ir.b[f.expr] else ir.c[f.expr];
        return self.push_pair(.if_body, f.expr, f.env, br, 0);
    }

    fn start_builtin(self: *Machine, f: Frame) EvalError!StepRes {
        const ir = &self.model.ir;
        assert(f.expr < ir.tags.len);
        assert(ir.tags[f.expr] == .builtin_call);
        const bi = ir.a[f.expr];
        const args = ir.ids_slice(ir.b[f.expr], ir.c[f.expr]);
        if (bi >= stdlib.table.len) return .{ .err = .other };
        const info = stdlib.table[bi].info;
        if (info.kind == .higher_order) return .{ .err = .other };
        if (args.len == 0) {
            const r = stdlib.call(self.ctx, info.id, &.{}) catch |e| return self.map_err(e, .other);
            return .{ .ret = r };
        }
        try self.frames.append(self.gpa, .{
            .kind = .builtin_args,
            .expr = f.expr,
            .env = f.env,
            .a = bi,
            .vbase = @intCast(self.vstack.items.len),
        });
        try self.push_eval(args[0], f.env);
        return .cont;
    }

    fn step_builtin_args(self: *Machine, f: Frame, v: ValueId) EvalError!StepRes {
        const vals = (try self.gather_call_args(f, v)) orelse return .cont;
        defer self.vstack.items.len = f.vbase;
        const bid = stdlib.table[f.a].info.id;
        const r = stdlib.call(self.ctx, bid, vals) catch |e| {
            return self.map_err(e, .other);
        };
        return .{ .ret = r };
    }

    fn start_op_call(self: *Machine, f: Frame) EvalError!StepRes {
        const ir = &self.model.ir;
        assert(f.expr < ir.tags.len);
        assert(ir.tags[f.expr] == .op_call);
        const sym = ir.a[f.expr];
        const sinfo = ir.syms[sym];
        const args = ir.ids_slice(ir.b[f.expr], ir.c[f.expr]);
        if (sinfo.def_idx == invalid or sinfo.def_idx >= self.model.defs.len) {
            const idx = self.lookup(f.env, sym) orelse return .{ .err = .other };
            const ent = self.envs.items[idx];
            if (!ent.is_thunk or ir.tags[ent.expr] != .lambda) return .{ .err = .other };
            const ps = ir.syms_slice(ir.a[ent.expr], ir.b[ent.expr]);
            if (ps.len != args.len) return .{ .err = .bad_type };
            var nenv = ent.env;
            for (ps, args) |psym, a_expr| {
                nenv = try self.bind_env(nenv, psym, true, value.none, a_expr, f.env);
            }
            try self.frames.append(self.gpa, .{
                .kind = .apply_lambda,
                .expr = f.expr,
                .env = nenv,
            });
            try self.push_eval(ir.c[ent.expr], nenv);
            return .cont;
        }
        const def = self.model.defs[sinfo.def_idx];
        if (args.len != def.params.len) return .{ .err = .bad_type };
        var nenv: u32 = invalid;
        for (ir.syms_slice(def.params.start, def.params.len), args) |psym, a_expr| {
            nenv = try self.bind_env(nenv, psym, true, value.none, a_expr, f.env);
        }
        try self.frames.append(self.gpa, .{ .kind = .op_call_body, .expr = f.expr, .env = nenv });
        try self.push_eval(def.body, nenv);
        return .cont;
    }

    fn start_apply_expr(self: *Machine, f: Frame) EvalError!StepRes {
        const ir = &self.model.ir;
        assert(f.expr < ir.tags.len);
        assert(ir.tags[f.expr] == .apply_expr);
        const callee = ir.a[f.expr];
        if (ir.tags[callee] != .lambda) return .{ .err = .bad_type };
        const ps = ir.syms_slice(ir.a[callee], ir.b[callee]);
        const args = ir.ids_slice(ir.b[f.expr], ir.c[f.expr]);
        if (ps.len != args.len) return .{ .err = .bad_type };
        var nenv = f.env;
        for (ps, args) |psym, a_expr| {
            nenv = try self.bind_env(nenv, psym, true, value.none, a_expr, f.env);
        }
        try self.frames.append(self.gpa, .{ .kind = .apply_lambda, .expr = f.expr, .env = nenv });
        try self.push_eval(ir.c[callee], nenv);
        return .cont;
    }

    fn start_fcn_apply(self: *Machine, f: Frame) EvalError!StepRes {
        const ir = &self.model.ir;
        assert(f.expr < ir.tags.len);
        assert(ir.tags[f.expr] == .fcn_apply);
        try self.frames.append(self.gpa, .{
            .kind = .fcn_apply_args,
            .expr = f.expr,
            .env = f.env,
            .vbase = @intCast(self.vstack.items.len),
        });
        try self.push_eval(ir.a[f.expr], f.env);
        return .cont;
    }

    fn step_fcn_apply_args(self: *Machine, f: Frame, v: ValueId) EvalError!StepRes {
        const ir = &self.model.ir;
        assert(f.expr < ir.tags.len);
        assert(v != value.none);
        const args = ir.ids_slice(ir.b[f.expr], ir.c[f.expr]);
        try self.vstack.append(self.gpa, v);
        if (f.step < args.len) {
            var nf = f;
            nf.step += 1;
            try self.frames.append(self.gpa, nf);
            try self.push_eval(args[f.step], f.env);
            return .cont;
        }
        const slice = self.vstack.items[f.vbase..];
        const key: ValueId = if (slice.len == 2)
            slice[1]
        else
            self.pool.mk_tuple(slice[1..]) catch |e| {
                self.vstack.items.len = f.vbase;
                return self.map_err(e, .other);
            };
        const out = self.pool.fcn_apply(slice[0], key) catch |e| {
            self.vstack.items.len = f.vbase;
            return self.map_err(e, .bad_domain);
        };
        self.vstack.items.len = f.vbase;
        return .{ .ret = out };
    }

    fn step_field_get(self: *Machine, f: Frame, rec: ValueId) EvalError!StepRes {
        assert(self.pool.consistent());
        assert(rec != value.none);
        if (self.pool.tag(rec) != .record) return .{ .err = .bad_type };
        const str_v = self.pool.mk_str(f.a) catch |e| return self.map_err(e, .other);
        const out = self.pool.fcn_apply(rec, str_v) catch |e| {
            return if (e == error.OutOfMemory) error.OutOfMemory else .{ .err = .bad_field };
        };
        return .{ .ret = out };
    }

    fn step_tuple_proj(self: *Machine, f: Frame, tup: ValueId) EvalError!StepRes {
        assert(self.pool.consistent());
        assert(tup != value.none);
        if (self.pool.tag(tup) != .tuple) return .{ .err = .bad_type };
        if (f.a >= self.pool.get(tup).n) return .{ .err = .bad_domain };
        return .{ .ret = self.pool.kid(tup, f.a) };
    }

    fn step_sum_fold_set(self: *Machine, f: Frame, set_v: ValueId) EvalError!StepRes {
        assert(f.kind == .sum_fold_set);
        assert(set_v != value.none);
        const p = self.pool;
        if (!p.is_set(set_v)) return .{ .err = .bad_type };
        const el = p.elems(set_v) catch |e| return self.map_err(e, .bad_domain);
        const n = p.elem_count(el);
        if (n == 0) return .{ .ret = p.mk_int(0) catch |e| return self.map_err(e, .overflow) };
        try self.frames.append(self.gpa, .{
            .kind = .sum_fold_fcn,
            .expr = f.expr,
            .env = f.env,
            .a = el,
            .b = n,
        });
        try self.push_eval(f.a, f.env);
        return .cont;
    }

    fn step_sum_fold_fcn(self: *Machine, f: Frame, fcn_v: ValueId) EvalError!StepRes {
        assert(f.kind == .sum_fold_fcn);
        assert(fcn_v != value.none);
        const p = self.pool;
        if (!p.is_fcn_like(fcn_v)) return .{ .err = .bad_type };
        var acc: i64 = 0;
        var i: u32 = f.b;
        while (i > 0) {
            i -= 1;
            const k = p.elem_at(f.a, i);
            const v = p.fcn_apply(fcn_v, k) catch |e| return self.map_err(e, .bad_domain);
            if (p.tag(v) != .int_v) return .{ .err = .bad_type };
            const iv = p.int_of(v);
            const sum = std.math.add(i64, iv, acc) catch return .{ .err = .overflow };
            if (sum < value.tlc_int_min or sum > value.tlc_int_max) return .{ .err = .overflow };
            acc = sum;
        }
        return .{ .ret = p.mk_int(acc) catch |e| return self.map_err(e, .overflow) };
    }
};

pub const InitBind = struct { sym: SymId, val: ValueId };

pub fn eval_expr(
    gpa: std.mem.Allocator,
    model: *const CoreModel,
    pool: *ValuePool,
    ctx: *stdlib.Ctx,
    root: ExprId,
    cur: ?[]const ValueId,
    nxt: ?[]const ValueId,
    cfg: EvalConfig,
) EvalError!EvalOutcome {
    return eval_expr_with_binds(gpa, model, pool, ctx, root, cur, nxt, &.{}, cfg);
}

pub fn eval_expr_with_binds(
    gpa: std.mem.Allocator,
    model: *const CoreModel,
    pool: *ValuePool,
    ctx: *stdlib.Ctx,
    root: ExprId,
    cur: ?[]const ValueId,
    nxt: ?[]const ValueId,
    binds: []const InitBind,
    cfg: EvalConfig,
) EvalError!EvalOutcome {
    assert(root < model.ir.tags.len);
    assert(pool.consistent());
    var m: Machine = .{
        .gpa = gpa,
        .model = model,
        .pool = pool,
        .ctx = ctx,
        .cur = cur,
        .nxt = nxt,
        .cfg = cfg,
    };
    defer m.deinit();
    if (model.ir.consts.len > 0) {
        m.const_cache = try gpa.alloc(ValueId, model.ir.consts.len);
        @memset(m.const_cache, value.none);
    }
    var env0: u32 = invalid;
    for (binds) |b| env0 = try m.bind_env(env0, b.sym, false, b.val, 0, invalid);
    return m.run(root, env0);
}

/// Bounded constant evaluator over CoreIR for `T438` lowerers (replaces `eval_const_bounded`).
pub fn eval_const_bounded(
    gpa: std.mem.Allocator,
    model: *const CoreModel,
    pool: *ValuePool,
    ctx: *stdlib.Ctx,
    root: ExprId,
    budget: u64,
) EvalError!?ValueId {
    assert(root < model.ir.tags.len);
    assert(budget > 0);
    const out = try eval_expr(gpa, model, pool, ctx, root, null, null, .{ .step_budget = budget });
    return switch (out) {
        .ok => |v| v,
        .err => null,
    };
}
