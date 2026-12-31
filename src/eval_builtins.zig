//! Builtin operators and the first group of standard operators.
//! Part of `ModelEnv` (`eval.zig`), bound back as methods. No function in this file calls
//! itself, directly or through another.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const et = @import("eval_types.zig");
const ev_core = @import("eval.zig");
const eval_levels = @import("eval_levels.zig");
const intern = @import("intern.zig");
const m_machine = @import("eval_machine.zig");
const m_setup = @import("eval_setup.zig");
const op_registry = @import("op_registry.zig");
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const Error = value.Error;
const StrId = intern.StrId;
const NodeId = ast.NodeId;
const RangeSlice = ast.RangeSlice;
const AstStore = ast.AstStore;
const invalid = intern.invalid_id;
const none = value.none;
const param_name: StrId = et.param_name;
const Frame = et.Frame;
const ModelEnv = ev_core.ModelEnv;
const is_impure = eval_levels.is_impure;
const builtin_index = eval_levels.builtin_index;
const shadowable_op_bit = m_setup.shadowable_op_bit;
const CollectForce = m_machine.CollectForce;

// ---------------------------------------------------------------- builtins

pub fn ev_builtin(self: *ModelEnv, f: Frame, bi: u32, args: []const NodeId) Error!void {
    assert(f.vbase <= self.vstack.items.len);
    assert(bi < stdlib.table.len);
    if (self.builtin_over.count() > 0) {
        if (self.builtin_over.get(bi)) |ov| {
            if (ov.table_len > 0) {
                const nm = if (self.is_worker)
                    self.strings.lookup(stdlib.table[bi].name) orelse {
                        self.pool.need_serial = true;
                        return error.EvalFailed;
                    }
                else
                    try self.strings.intern(self.gpa, stdlib.table[bi].name);
                return self.ev_op_table(f, ov, nm, args);
            }
        }
    }
    const info = stdlib.table[bi].info;
    if (info.kind == .constant) {
        if (args.len > 0) return self.fail("{s} takes no arguments.", .{stdlib.table[bi].name});
        if (is_impure(info.id)) self.impure_calls +%= 1;
        if (!op_registry.spec_of(info.id).flags.pure) self.nonpure_calls +%= 1;
        return self.finish(try stdlib.call(&self.ctx, info.id, &.{}));
    }
    if (args.len != info.arity) {
        return self.fail(
            "The operator {s} requires {d} arguments, but is applied to {d}.",
            .{ stdlib.table[bi].name, info.arity, args.len },
        );
    }
    if (info.id == .tlc_cache) return self.ev_tlc_cache(f, args);
    if (info.id == .assert_error) return self.ev_assert_error(f, args);
    if (info.kind == .higher_order) return self.start_ho(f, info, args);
    switch (info.id) {
        .head, .tail, .len, .sub_seq, .append => {
            if (!try self.collect_lazy_force(f, args, .top_fcn)) return;
        },
        .is_finite_set => {
            if (!try self.collect_lazy(f, args, f.lazy)) return;
        },
        .cardinality => {
            if (f.step < 2) {
                if (!try self.collect_lazy(f, args, f.lazy)) return;
                const s = self.args_slice(f)[0];
                if (self.pool.is_raw_set(s) and self.pool.has_lazy(s)) {
                    _ = self.take();
                    self.top().step = 2;
                    return self.push_op(.force, false, s, 0);
                }
            }
        },
        else => {
            if (!try self.collect_lazy_force(f, args, .deep)) return;
        },
    }
    const v = try self.call_builtin(info.id, self.args_slice(f));
    try self.finish(v);
}

pub fn ev_tlc_cache(self: *ModelEnv, f: Frame, args: []const NodeId) Error!void {
    assert(args.len == 2);
    assert(f.vbase <= self.vstack.items.len);
    if (self.is_worker) {
        self.pool.need_serial = true;
        return error.EvalFailed;
    }
    switch (f.step) {
        0 => {
            self.top().step = 1;
            return self.push_eval(args[1], f.env, false);
        },
        1 => {
            const deps_v = self.take();
            if ((try self.node_level_in_env(args[0], f.env)) > 0) {
                self.top().step = 3;
                return self.push_eval(args[0], f.env, false);
            }
            const fp = (try self.pool.value_fp(deps_v)).fold64();
            const key = ValuePool.mix_add(@as(u64, f.node) *% 0x9e3779b97f4a7c15, fp);
            if (self.tlc_cache.get(key)) |cached| return self.finish(cached);
            const t = self.top();
            t.x = key;
            t.step = 2;
            return self.push_eval(args[0], f.env, false);
        },
        2 => {
            const v = self.take();
            const kept = self.pool.promote_keep_lazy(v) catch |err| switch (err) {
                error.EvalFailed => return self.finish(v),
                else => |e| return e,
            };
            try self.tlc_cache.put(self.gpa, f.x, kept);
            return self.finish(kept);
        },
        else => return self.finish(self.take()),
    }
}

pub fn ev_assert_error(self: *ModelEnv, f: Frame, args: []const NodeId) Error!void {
    assert(args.len == 2);
    assert(f.vbase <= self.vstack.items.len);
    if (f.step == 0) {
        self.top().step = 1;
        return self.push_eval(args[0], f.env, false);
    }
    const exp = self.take();
    if (self.pool.tag(exp) != .str_v) return self.pool.fail_value(
        "The first argument of AssertError must be a string, got ",
        exp,
        "",
    );
    const t = self.top();
    t.op = .assert_error;
    t.a = exp;
    self.impure_calls +%= 1;
    self.nonpure_calls +%= 1;
    t.b = @intCast(self.hos.items.len);
    t.c = @intCast(self.drivers.items.len);
    t.d = @intCast(self.pool.mem_stack.items.len);
    t.x = @as(u64, self.cur) | (@as(u64, self.nxt) << 32);
    const cur_len: u64 = @intCast(self.cursors.items.len);
    assert(cur_len <= 0x7FFF_FFFF);
    t.y = @as(u64, @intFromBool(self.init_mode)) |
        (cur_len << 1) |
        (@as(u64, self.prime_depth) << 32);
    return self.push_eval(args[1], f.env, false);
}

pub fn call_builtin(self: *ModelEnv, id: stdlib.Fn, args: []const ValueId) Error!ValueId {
    assert(args.len <= 5);
    var copy: [5]ValueId = undefined;
    @memcpy(copy[0..args.len], args);
    if (is_impure(id)) self.impure_calls +%= 1;
    if (!op_registry.spec_of(id).flags.pure) self.nonpure_calls +%= 1;
    self.ctx.assert_failed = false;
    self.ctx.prime_depth = self.prime_depth;
    const v = try stdlib.call(&self.ctx, id, copy[0..args.len]);
    assert(v != none);
    return v;
}

/// A higher-order builtin: operator arguments become op cells, the others are evaluated;
/// then the frame turns into an `ho` frame that drives `stdlib.ho_step`.
pub fn start_ho(self: *ModelEnv, f: Frame, info: stdlib.Info, args: []const NodeId) Error!void {
    assert(f.vbase <= self.vstack.items.len);
    if (is_impure(info.id)) self.impure_calls +%= 1;
    if (!op_registry.spec_of(info.id).flags.pure) self.nonpure_calls +%= 1;
    var k: u32 = f.step;
    while (k < args.len and (info.ops >> @intCast(k)) & 1 == 1) : (k += 1) {
        const cell = try self.bind_op_arg(f.env, param_name, args[k], f.env);
        try self.vstack.append(self.gpa, cell);
    }
    if (k < args.len) {
        self.top().step = k + 1;
        return self.push_eval(args[k], f.env, false);
    }
    assert(self.vstack.items.len == f.vbase + args.len);
    const hi: u32 = @intCast(self.hos.items.len);
    try self.hos.append(self.gpa, .{ .id = info.id });
    const t = self.top();
    t.op = .ho;
    t.a = hi;
    t.b = info.ops;
    t.c = @intCast(args.len);
    t.step = 0;
}

pub fn step_ho(self: *ModelEnv, f: Frame) Error!void {
    assert(f.vbase <= self.vstack.items.len);
    const argc = f.c;
    assert(f.a == self.hos.items.len - 1);
    var last_v: ValueId = none;
    if (f.step == 1) last_v = self.take();
    var vals: [5]ValueId = undefined;
    var k: u32 = 0;
    while (k < argc) : (k += 1) {
        const op_pos = (f.b >> @intCast(k)) & 1 == 1;
        vals[k] = if (op_pos) none else self.vstack.items[f.vbase + k];
    }
    const r = try stdlib.ho_step(&self.ctx, &self.hos.items[f.a], vals[0..argc], last_v);
    switch (r) {
        .done => |v| {
            var h = self.hos.pop().?;
            h.deinit(self.gpa);
            try self.finish(v);
        },
        .call => |c| {
            self.top().step = 1;
            const cell = self.vstack.items[f.vbase + c.op];
            try self.vstack.appendSlice(self.gpa, c.argv[0..c.argc]);
            try self.push(.{
                .op = .call_op,
                .vbase = @intCast(self.vstack.items.len - c.argc),
                .abase = @intCast(self.aux.items.len),
                .a = cell,
                .b = c.argc,
            });
        },
    }
}

/// Applies op cell `a` to the `b` values on the stack.
pub fn step_call_op(self: *ModelEnv, f: Frame) Error!void {
    assert(f.vbase <= self.vstack.items.len);
    if (f.step == 1) return self.finish(self.take());
    const c = self.cells.items[f.a];
    const vals = self.args_slice(f);
    assert(vals.len == f.b);
    switch (c.kind) {
        .op_builtin => {
            const info = stdlib.table[c.a].info;
            if (info.kind == .higher_order) return self.fail(
                "A higher-order builtin cannot be passed as an operator argument here.",
                .{},
            );
            return self.finish(try self.call_builtin(info.id, vals));
        },
        .op_def, .op_let => {
            const params = self.def_params(c.a);
            return self.bind_and_eval_params(
                params,
                vals,
                c.b,
                self.def_of(c.a).body,
                "The operator argument expects {d} arguments, but is applied to {d}.",
            );
        },
        .op_lambda => {
            const l = self.node(c.a).lambda;
            const params = AstStore.get_slice(ast.Param, &self.store.params, l.params);
            return self.bind_and_eval_params(
                params,
                vals,
                c.b,
                l.body,
                "A LAMBDA with {d} parameters is applied to {d} arguments.",
            );
        },
        .op_subexpr => {
            const sr = try self.resolve_subexpr_apply(c.a, c.b, &.{}, vals, c.b);
            self.top().step = 1;
            return self.push_eval(sr.node, sr.env, false);
        },
        else => return self.fail(
            "The argument {s} is not an operator.",
            .{self.name_text(c.name)},
        ),
    }
}

pub fn bind_and_eval_params(
    self: *ModelEnv,
    params: []const ast.Param,
    vals: []const ValueId,
    base_env: u32,
    body: NodeId,
    comptime mismatch_fmt: []const u8,
) Error!void {
    assert(base_env < self.cells.items.len);
    assert(body != invalid);
    if (params.len != vals.len) return self.fail(mismatch_fmt, .{ params.len, vals.len });
    var env = base_env;
    for (params, vals) |prm, v| env = try self.bind_val(env, prm.name, v);
    self.top().step = 1;
    return self.push_eval(body, env, false);
}

pub fn ev_apply_expr(self: *ModelEnv, f: Frame, callee: NodeId, args_r: RangeSlice) Error!void {
    assert(f.vbase <= self.vstack.items.len);
    if (f.step >= 100) return self.ev_name_done(f);
    const e = self.node(callee);
    if (e == .subexpr) {
        const sr = try self.resolve_subexpr_apply(
            f.node,
            f.env,
            &.{},
            &.{},
            f.env,
        );
        return self.push_body(f, sr.node, sr.env, 100, 0, 0);
    }
    if (e != .lambda) return self.fail(
        "Only a LAMBDA expression can be applied to arguments here.",
        .{},
    );
    assert(callee != invalid);
    try self.call_lambda(f, callee, f.env, self.node_ids(args_r));
}

// ---------------------------------------------------------------- operators

fn shadowed_spellings(kind: ast.OpKind) []const []const u8 {
    return switch (kind) {
        .add => &.{"+"},
        .sub => &.{"-"},
        .mul => &.{"*"},
        .div_floor => &.{"\\div"},
        .div_real => &.{"/"},
        .mod_op => &.{"%"},
        .pow_op => &.{"^"},
        .lt => &.{"<"},
        .le => &.{ "<=", "=<", "\\leq" },
        .gt => &.{">"},
        .ge => &.{ ">=", "\\geq" },
        .dot_dot => &.{".."},
        .neg => &.{"-."},
        .cup => &.{ "\\cup", "\\union" },
        .cap => &.{ "\\cap", "\\intersect" },
        .set_diff => &.{"\\"},
        .subseteq => &.{"\\subseteq"},
        .seq_cat => &.{ "\\o", "\\circ" },
        .fcn_single => &.{":>"},
        .fcn_combine => &.{"@@"},
        .cdot => &.{"\\cdot"},
        else => &.{},
    };
}

pub fn find_shadowed_op(self: *ModelEnv, kind: ast.OpKind, env: u32) Error!?StrId {
    assert(env < self.cells.items.len);
    const bit = shadowable_op_bit(kind) orelse return null;
    if ((self.any_shadowed_ops & (@as(u64, 1) << bit)) == 0) return null;
    const sc = self.scope_of(env);
    for (shadowed_spellings(kind)) |sp| {
        const sid = self.strings.lookup(sp) orelse continue;
        if (self.lookup_local(env, sid)) |c| {
            const cell = self.cells.items[c];
            if (cell.kind != .inst_open) return sid;
            const isc = try self.inst_scope(cell.a, cell.b);
            const r = try self.scope_res(.{ .kind = .missing, .name = sid }, isc);
            if (r.kind == .sym) return sid;
        }
        const r = try self.scope_res(.{ .kind = .missing, .name = sid }, sc);
        if (r.kind == .sym) return sid;
        if (self.builtin_over.count() > 0) {
            if (self.builtin_names.get(sid) orelse builtin_index(sp)) |bi| {
                if (self.builtin_over.contains(bi)) return sid;
            }
        }
    }
    return null;
}

pub fn ev_op(self: *ModelEnv, f: Frame, kind: ast.OpKind, args_r: RangeSlice) Error!void {
    assert(f.vbase <= self.vstack.items.len);
    assert(f.abase <= self.aux.items.len);
    if (self.any_shadowed_ops != 0) {
        if (f.step >= 100) return self.ev_name_done(f);
        if (try self.find_shadowed_op(kind, f.env)) |sid| {
            return self.ev_name(f, sid, invalid, args_r);
        }
    }
    const args = self.node_ids(args_r);
    switch (kind) {
        .and_op, .conj_list, .or_op, .disj_list => return self.ev_junction(f, kind, args),
        .not_op => {
            if (!try self.collect_lazy(f, args, f.lazy)) return;
            return self.finish(
                self.pool.mk_bool(!try self.want_bool(self.args_slice(f)[0], "~")),
            );
        },
        .imp => return self.ev_implies(f, args),
        .eqv => {
            if (!try self.collect_lazy(f, args, f.lazy)) return;
            const a = try self.want_bool(self.args_slice(f)[0], "<=>");
            const b = try self.want_bool(self.args_slice(f)[1], "<=>");
            return self.finish(self.pool.mk_bool(a == b));
        },
        .eq, .ne => {
            if (!try self.collect_lazy_force(f, args, .deep)) return;
            const xs = self.args_slice(f);
            const eq = try self.pool.value_eq(xs[0], xs[1]);
            return self.finish(self.pool.mk_bool(eq == (kind == .eq)));
        },
        .in_set, .not_in_set => return self.ev_membership(f, kind == .in_set, args),
        .subseteq => return self.ev_subseteq(f, args),
        .cap, .set_diff => {
            if (!try self.collect_lazy_force(f, args, .deep)) return;
            const xs = self.args_slice(f);
            if (try self.maybe_set_filter_bin(kind, xs[0], xs[1])) return;
            return self.finish(try self.op_values(kind, xs));
        },
        .prime => return self.ev_prime(f, args[0]),
        .unchanged => {
            if (f.step == 1) return self.finish(self.take());
            self.top().step = 1;
            return self.push_unch(args[0], f.env, false);
        },
        .enabled => return self.ev_enabled(f, args[0]),
        .box_act, .angle_act => return self.ev_act(f, kind, args),
        .always, .eventually, .leads_to, .wf, .sf, .guarantee => return self.temporal_error(),
        .cdot => return self.ev_cdot(f, args[0], args[1]),
        .domain => return self.ev_domain(f, args[0]),
        .big_union => return self.ev_big_union(f, args),
        .set_enum, .tuple => {
            if (!try self.collect_lazy(f, args, f.lazy)) return;
            const xs = try self.copy_vals(self.args_slice(f));
            return self.finish(if (kind == .tuple)
                try self.pool.mk_tuple(xs)
            else
                try self.pool.mk_set_raw(xs));
        },
        else => {
            const mode: CollectForce = if (kind == .seq_cat) .top_fcn else .deep;
            if (!try self.collect_lazy_force(f, args, mode)) return;
            return self.finish(try self.op_values(kind, self.args_slice(f)));
        },
    }
}

pub fn ev_big_union(self: *ModelEnv, f: Frame, args: []const NodeId) Error!void {
    assert(args.len == 1);
    assert(f.vbase <= self.vstack.items.len);
    const inner = self.node(args[0]);
    if (inner == .op and inner.op.kind == .set_enum) {
        if (!try self.collect_lazy_force(f, self.node_ids(inner.op.args), .deep)) return;
        const parts = try self.copy_vals(self.args_slice(f));
        return self.finish(try stdlib.big_union_parts(&self.pool, parts));
    }
    if (inner == .set_map) {
        if (f.step == 0) {
            self.top().step = 1;
            return self.push_eval_mode(args[0], f.env, f.lazy, true);
        }
        const v = self.take();
        if (f.step == 1 and self.pool.has_lazy(v)) {
            self.top().step = 2;
            return self.push_op(.force, false, v, 0);
        }
        return self.finish(try stdlib.big_union(&self.pool, v));
    }
    if (!try self.collect_lazy_force(f, args, .deep)) return;
    return self.finish(try stdlib.big_union(&self.pool, self.args_slice(f)[0]));
}

pub fn maybe_set_filter_bin(
    self: *ModelEnv,
    kind: ast.OpKind,
    a: ValueId,
    b: ValueId,
) Error!bool {
    assert(kind == .cap or kind == .set_diff);
    const p = &self.pool;
    if (!p.is_set(a) or !p.is_set(b)) return false;
    const a_en = p.enumerable(a);
    const b_en = p.enumerable(b);
    if (a_en and !b_en) {
        const t = self.top();
        t.op = .set_filter_bin;
        t.a = try p.elems(a);
        t.b = b;
        t.c = 0;
        t.d = @intFromBool(kind == .cap);
        t.step = 0;
        return true;
    }
    if (kind == .cap and !a_en and b_en) {
        const t = self.top();
        t.op = .set_filter_bin;
        t.a = try p.elems(b);
        t.b = a;
        t.c = 0;
        t.d = 1;
        t.step = 0;
        return true;
    }
    return false;
}

pub inline fn scan_set_membership(
    self: *ModelEnv,
    comptime is_subset: bool,
    want_in: bool,
    resume_step: u32,
) Error!bool {
    const p = &self.pool;
    const t = self.top();
    assert(t.c <= p.elem_count(t.a));
    assert(t.b != none);
    const n = p.elem_count(t.a);
    while (t.c < n) : (t.c += 1) {
        const x = p.elem_at(t.a, t.c);
        const yes = (try p.try_fast_contains(t.b, x)) orelse blk: {
            const base = try p.mem_begin(t.b, x);
            break :blk switch (try p.mem_step(base, null)) {
                .done => |d| d,
                .filter => |flt| {
                    t.step = resume_step;
                    try self.push_mem_resumed(base, flt.handle, flt.val, flt.dom);
                    return true;
                },
            };
        };
        if (is_subset) {
            if (!yes) {
                try self.finish(p.mk_bool(false));
                return true;
            }
        } else if (yes == want_in) {
            try self.aux.append(self.gpa, x);
        }
    }
    return false;
}

pub fn step_set_filter_bin(self: *ModelEnv, f: Frame) Error!void {
    assert(f.op == .set_filter_bin);
    assert(f.abase <= self.aux.items.len);
    const p = &self.pool;
    const want_in = f.d == 1;
    if (f.step == 1) {
        const yes = p.bool_of(self.take());
        if (yes == want_in) try self.aux.append(self.gpa, p.elem_at(f.a, f.c));
        const t = self.top();
        t.c += 1;
        t.step = 0;
    }
    if (try self.scan_set_membership(false, want_in, 1)) return;
    const kept = try self.copy_vals(self.aux.items[self.top().abase..]);
    return self.finish(try p.mk_set_sorted(.scratch, kept));
}

pub fn op_values(self: *ModelEnv, kind: ast.OpKind, xs: []const ValueId) Error!ValueId {
    const p = &self.pool;
    assert(p.consistent());
    assert(xs.len > 0 or kind == .set_enum or kind == .tuple);
    errdefer {
        if (@import("eval_setup.zig").op_required_std_mask(kind) != 0) {
            p.fault_origin = .module;
        }
    }
    return switch (kind) {
        .add => stdlib.arith(p, .plus, xs[0], xs[1]),
        .sub => stdlib.arith(p, .minus, xs[0], xs[1]),
        .mul => stdlib.arith(p, .times, xs[0], xs[1]),
        .div_floor => stdlib.arith(p, .div_floor, xs[0], xs[1]),
        .div_real => stdlib.arith(p, .div_real, xs[0], xs[1]),
        .mod_op => stdlib.arith(p, .mod_op, xs[0], xs[1]),
        .pow_op => stdlib.arith(p, .pow_op, xs[0], xs[1]),
        .lt => stdlib.arith(p, .lt, xs[0], xs[1]),
        .le => stdlib.arith(p, .le, xs[0], xs[1]),
        .gt => stdlib.arith(p, .gt, xs[0], xs[1]),
        .ge => stdlib.arith(p, .ge, xs[0], xs[1]),
        .dot_dot => stdlib.arith(p, .dot_dot, xs[0], xs[1]),
        .neg => stdlib.negate(p, xs[0]),
        .subseteq => stdlib.subseteq(p, xs[0], xs[1]),
        .cup => stdlib.set_union(p, xs[0], xs[1]),
        .cap => stdlib.set_intersect(p, xs[0], xs[1]),
        .set_diff => stdlib.set_difference(p, xs[0], xs[1]),
        .powerset => self.set_op1(xs[0], .subset),
        .big_union => stdlib.big_union(p, xs[0]),
        .set_enum => p.mk_set_raw(try self.copy_vals(xs)),
        .tuple => p.mk_tuple(try self.copy_vals(xs)),
        .cross => self.cross(xs),
        .fcn_set => self.fcn_set(xs[0], xs[1]),
        .seq_cat => stdlib.seq_concat(p, xs[0], xs[1]),
        .fcn_combine => stdlib.at_at(p, xs[0], xs[1]),
        .fcn_single => stdlib.colon_gt(p, xs[0], xs[1]),
        else => self.fail("Internal error: unexpected operator {s}.", .{@tagName(kind)}),
    };
}

/// Copies values off the value stack (the pool must not read its own buffers).
pub fn copy_vals(self: *ModelEnv, xs: []const ValueId) Error![]const ValueId {
    assert(xs.len <= std.math.maxInt(u32));
    self.scratch_list.clearRetainingCapacity();
    try self.scratch_list.appendSlice(self.gpa, xs);
    assert(self.scratch_list.items.len == xs.len);
    return self.scratch_list.items;
}
