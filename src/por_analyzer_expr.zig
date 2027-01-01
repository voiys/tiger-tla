//! `Analyzer` expression-walk steps over CoreIR (refs, applications, LET, definition inlining).
//!
//! Zero imports of `ast.zig` or `eval.zig`.

const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const por_domains = @import("por_domains.zig");
const por_types = @import("por_types.zig");
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");

const CoreOp = core_ir.CoreOp;
const ExprId = core_ir.ExprId;
const StrId = core_ir.StrId;
const SymId = core_ir.SymId;
const ValKind = por_types.ValKind;
const ValueId = value.ValueId;
const eval_const_pure = por_domains.eval_const_pure;
const eval_const_set = por_domains.eval_const_set;
const eval_fcn_const_domain = por_domains.eval_fcn_const_domain;
const expr_may_alias_state_var = por_domains.expr_may_alias_state_var;
const expr_uses_syms = por_domains.expr_uses_syms;
const expr_val_kind = por_domains.expr_val_kind;
const invalid = core_ir.invalid_id;
const is_set_subset = por_domains.is_set_subset;
const max_inline_depth = por_types.max_inline_depth;
const none = value.none;
const set_contains_val = por_domains.set_contains_val;
const state_var_with_phase = por_domains.state_var_with_phase;

fn expr_vk(self: anytype, id: ExprId) ValKind {
    assert(id < self.ec.model.ir.tags.len);
    assert(self.ec.pool.consistent());
    return expr_val_kind(&self.ec.model.ir, self.ec.pool, id, self.var_domains, .unknown);
}

pub fn step_expr(self: anytype, id: ExprId) error{OutOfMemory}!void {
    const ir = &self.ec.model.ir;
    assert(id < ir.tags.len);
    assert(self.wsp <= self.work.len);
    switch (ir.tags[id]) {
        .bool_lit, .str_lit, .const_val => {},
        .int_lit => {
            const iv = ir.int_lit_val(id);
            if (iv < value.tlc_int_min or iv > value.tlc_int_max) self.has_fallible_op = true;
        },
        .trap => self.has_fallible_op = true,
        .state_var => self.mark_var_read(ir.a[id], ir.b[id] == 1),
        .local_ref => if (!self.is_bound(ir.a[id])) {
            self.closed = false;
        },
        .op => self.step_expr_op(id, ir.op_of(id), ir.ids_slice(ir.b[id], ir.c[id])),
        .builtin_call => {
            const bi = ir.a[id];
            if (bi >= stdlib.table.len) {
                self.closed = false;
            } else {
                const info = stdlib.table[bi].info;
                if (info.kind == .impure or info.kind == .higher_order) self.closed = false;
                if (info.kind != .constant) self.has_fallible_op = true;
            }
            for (ir.ids_slice(ir.b[id], ir.c[id])) |arg| {
                self.push(.{ .kind = .expr, .expr = arg });
            }
        },
        .op_call => try self.step_op_call(id, false),
        .fcn_apply => try self.step_fcn_apply(ir.a[id], ir.ids_slice(ir.b[id], ir.c[id])),
        .field_get => try self.step_field_access(ir.a[id], ir.b[id]),
        .tuple_proj => {
            self.has_fallible_op = true;
            self.push(.{ .kind = .expr, .expr = ir.a[id] });
        },
        .if_expr => {
            if (expr_vk(self, ir.a[id]) != .bool_) self.has_fallible_op = true;
            self.push(.{ .kind = .expr, .expr = ir.c[id] });
            self.push(.{ .kind = .expr, .expr = ir.b[id] });
            self.push(.{ .kind = .expr, .expr = ir.a[id] });
        },
        .let_bind => self.step_let(ir.a[id], ir.b[id], ir.c[id], false),
        else => try step_expr_compound(self, id),
    }
}

fn step_expr_compound(self: anytype, id: ExprId) error{OutOfMemory}!void {
    const ir = &self.ec.model.ir;
    assert(id < ir.tags.len);
    assert(self.wsp <= self.work.len);
    switch (ir.tags[id]) {
        .quant_all, .quant_ex => try step_binder_expr(self, ir.a[id], ir.b[id], ir.c[id], true),
        .set_filter, .set_map, .choose => {
            self.has_fallible_op = true;
            try step_binder_expr(self, ir.a[id], ir.b[id], ir.c[id], false);
        },
        .fcn_def => {
            self.has_fallible_op = true;
            const fd = ir.fcn_defs[ir.a[id]];
            if (fd.rec_sym != invalid) self.closed = false;
            try step_binder_expr(self, fd.sym, fd.set_expr, fd.body, false);
        },
        .record, .record_set => |tag| {
            if (tag == .record_set) self.has_fallible_op = true;
            for (ir.fields_slice(ir.a[id], ir.b[id])) |fd| {
                self.push(.{ .kind = .expr, .expr = fd.expr });
            }
        },
        .except_one => {
            self.has_fallible_op = true;
            const es = ir.except_steps[ir.a[id]];
            if (self.push_bound_one(es.val_sym, none)) {
                self.push(.{ .kind = .expr, .expr = es.val_expr });
            }
            if (!es.is_field) self.push(.{ .kind = .expr, .expr = es.key_or_field });
            self.push(.{ .kind = .expr, .expr = es.base });
        },
        .apply_expr, .lambda, .temporal_quant => {
            self.has_fallible_op = true;
            self.closed = false;
        },
        else => unreachable,
    }
}

fn step_binder_expr(
    self: anytype,
    sym: SymId,
    set_e: ExprId,
    body: ExprId,
    is_quant: bool,
) error{OutOfMemory}!void {
    assert(sym != invalid);
    assert(set_e < self.ec.model.ir.tags.len);
    const dom = if (!self.expr_uses_bound(set_e))
        (try eval_const_set(self.ec, set_e)) orelse none
    else
        none;
    if (is_quant and (dom == none or expr_vk(self, body) != .bool_)) self.has_fallible_op = true;
    if (self.push_bound_one(sym, dom)) {
        self.push(.{ .kind = .expr, .expr = body });
    }
    self.push(.{ .kind = .expr, .expr = set_e });
}

const Oom = error{OutOfMemory};

pub fn is_key_in_var_domain(self: anytype, arg: ExprId, key_set: ValueId) Oom!bool {
    assert(arg < self.ec.model.ir.tags.len);
    assert(key_set != none);
    if (try self.eval_const_key(arg)) |kv| {
        return set_contains_val(self.ec.pool, key_set, kv);
    }
    const bdom = self.bound_arg_domain(arg);
    if (bdom != none) return try is_set_subset(self.ec.pool, bdom, key_set);
    return false;
}

pub fn is_fcn_apply_total(self: anytype, fcn: ExprId, args: []const ExprId) Oom!bool {
    const ir = &self.ec.model.ir;
    assert(fcn < ir.tags.len);
    assert(self.ec.pool.consistent());
    if (args.len != 1) return false;
    if (ir.tags[fcn] == .state_var) {
        const vi = ir.a[fcn];
        const vd = self.var_domains[vi];
        if (vd.kind != .fcn_set or vd.keys == none) return false;
        return self.is_key_in_var_domain(args[0], vd.keys);
    }
    if (self.expr_uses_bound(fcn)) return false;
    const cdom = (try eval_fcn_const_domain(self.ec, fcn)) orelse return false;
    if (cdom.kind != .fcn_set or cdom.keys == none) return false;
    return self.is_key_in_var_domain(args[0], cdom.keys);
}

pub fn is_field_access_total(self: anytype, rec: ExprId, field: StrId) Oom!bool {
    const ir = &self.ec.model.ir;
    assert(rec < ir.tags.len);
    assert(field != invalid);
    const kv = self.ec.pool.mk_str(field) catch |e|
        return if (e == error.OutOfMemory) error.OutOfMemory else false;
    if (ir.tags[rec] == .state_var) {
        const vi = ir.a[rec];
        const vd = self.var_domains[vi];
        if (vd.kind != .rec_fields or vd.keys == none) return false;
        return set_contains_val(self.ec.pool, vd.keys, kv);
    }
    if (self.expr_uses_bound(rec)) return false;
    const cdom = (try eval_fcn_const_domain(self.ec, rec)) orelse return false;
    if (cdom.kind != .rec_fields or cdom.keys == none) return false;
    return set_contains_val(self.ec.pool, cdom.keys, kv);
}

pub fn step_fcn_apply(self: anytype, fcn: ExprId, args: []const ExprId) Oom!void {
    assert(fcn < self.ec.model.ir.tags.len);
    assert(self.wsp <= self.work.len);
    if (!try self.is_fcn_apply_total(fcn, args)) self.has_fallible_op = true;
    if (args.len == 1 and try self.step_var_key_read(fcn, args[0])) return;
    self.push(.{ .kind = .expr, .expr = fcn });
    for (args) |arg| self.push(.{ .kind = .expr, .expr = arg });
}

pub fn step_var_key_read(self: anytype, fcn: ExprId, arg: ExprId) Oom!bool {
    const ir = &self.ec.model.ir;
    assert(fcn < ir.tags.len);
    assert(arg < ir.tags.len);
    if (ir.tags[fcn] != .state_var) return false;
    const vi = ir.a[fcn];
    const primed = ir.b[fcn] == 1;
    if (try self.eval_const_key(arg)) |kv| {
        self.read_key_slot(vi, kv, primed);
        return true;
    }
    self.mark_var_read(vi, primed);
    self.push(.{ .kind = .expr, .expr = arg });
    return true;
}

pub fn step_field_access(self: anytype, rec: ExprId, field: StrId) Oom!void {
    const ir = &self.ec.model.ir;
    assert(rec < ir.tags.len);
    assert(field != invalid);
    if (!try self.is_field_access_total(rec, field)) self.has_fallible_op = true;
    const vi = state_var_with_phase(ir, rec, .cur) orelse state_var_with_phase(ir, rec, .nxt);
    if (vi) |v| {
        const primed = ir.b[rec] == 1;
        const kv = self.ec.pool.mk_str(field) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => {
                self.mark_var_read(v, primed);
                return;
            },
        };
        self.read_key_slot(v, kv, primed);
        return;
    }
    self.push(.{ .kind = .expr, .expr = rec });
}

pub fn step_expr_op(self: anytype, id: ExprId, op: CoreOp, args: []const ExprId) void {
    assert(id < self.ec.model.ir.tags.len);
    assert(self.wsp <= self.work.len);
    if (op == .enabled) {
        self.has_enabled = true;
        self.closed = false;
        return;
    }
    switch (op) {
        .and_, .or_, .not_op, .imp, .eqv => {
            if (op == .imp and args.len != 2) self.has_fallible_op = true;
            for (args) |arg| {
                if (expr_vk(self, arg) != .bool_) self.has_fallible_op = true;
            }
        },
        .eq, .ne => {
            if (args.len != 2) {
                self.has_fallible_op = true;
            } else {
                const lk = expr_vk(self, args[0]);
                const rk = expr_vk(self, args[1]);
                if (lk == .unknown or lk != rk) self.has_fallible_op = true;
            }
        },
        .lt, .le, .gt, .ge => {
            if (args.len != 2 or expr_vk(self, args[0]) != .int_ or
                expr_vk(self, args[1]) != .int_) self.has_fallible_op = true;
        },
        .set_enum, .tuple => {},
        .dot_dot => if (self.ec.model.ir.meta[id].flags.may_error) {
            self.has_fallible_op = true;
        },
        else => self.has_fallible_op = true,
    }
    for (args) |arg| self.push(.{ .kind = .expr, .expr = arg });
}

pub fn step_let(self: anytype, sym: SymId, val_expr: ExprId, body: ExprId, is_action: bool) void {
    const ir = &self.ec.model.ir;
    assert(sym < ir.syms.len);
    assert(body < ir.tags.len);
    // CoreIR drops `.nxt` phase on `let_val` aliases (`LET v == x IN v' = ...`).
    if (ir.syms[sym].kind == .let_val and expr_may_alias_state_var(ir, val_expr)) {
        self.closed = false;
    }
    if (self.push_bound_one(sym, none)) {
        self.push(.{ .kind = if (is_action) .action else .expr, .expr = body });
    }
    self.push(.{ .kind = .expr, .expr = val_expr });
}

pub fn step_op_call(self: anytype, id: ExprId, is_action: bool) Oom!void {
    const model = self.ec.model;
    const ir = &model.ir;
    assert(id < ir.tags.len);
    assert(ir.tags[id] == .op_call);
    const args = ir.ids_slice(ir.b[id], ir.c[id]);
    const sinfo = ir.syms[ir.a[id]];
    if (sinfo.def_idx == invalid or sinfo.def_idx >= model.defs.len) {
        self.closed = false;
        return;
    }
    const def = model.defs[sinfo.def_idx];
    if (def.is_recursive or def.impure or self.depth >= max_inline_depth) {
        self.closed = false;
        for (args) |arg| self.push(.{ .kind = .expr, .expr = arg });
        return;
    }
    const prms = ir.syms_slice(def.params.start, def.params.len);
    if (prms.len != args.len or prms.len > 16) {
        self.closed = false;
        for (args) |arg| self.push(.{ .kind = .expr, .expr = arg });
        return;
    }
    // CoreIR drops `.nxt` phase when a `state_var` is passed into a `.param_val` and primed.
    if (self.analyzing_action and args.len > 0) {
        for (args) |arg| {
            if (expr_may_alias_state_var(ir, arg)) {
                self.closed = false;
                break;
            }
        }
    }
    var doms: [16]ValueId = @splat(none);
    var vals: [16]ValueId = @splat(none);
    for (args, 0..) |arg, idx| {
        if (ir.tags[arg] == .local_ref) doms[idx] = self.bound_dom_of(ir.a[arg]);
        vals[idx] = (try self.eval_const_key(arg)) orelse none;
    }
    self.depth += 1;
    self.push(.{ .kind = .pop_depth });
    if (prms.len == 0 or self.push_bound_many(prms, doms[0..prms.len], vals[0..prms.len])) {
        self.push(.{ .kind = if (is_action) .action else .expr, .expr = def.body });
    }
    for (args) |arg| self.push(.{ .kind = .expr, .expr = arg });
}

fn eval_const_leaf(self: anytype, id: ExprId) Oom!?ValueId {
    const ir = &self.ec.model.ir;
    assert(id < ir.tags.len);
    assert(self.bsp <= self.bound.len);
    if (!self.expr_uses_bound(id)) return try eval_const_pure(self.ec, id);
    if (ir.tags[id] == .local_ref) {
        if (self.bound_entry_of(ir.a[id])) |be| {
            return if (be.val != none) be.val else null;
        }
    }
    return null;
}

fn eval_const_record(self: anytype, root: ExprId) Oom!?ValueId {
    const ir = &self.ec.model.ir;
    assert(root < ir.tags.len);
    assert(ir.tags[root] == .record);
    const fds = ir.fields_slice(ir.a[root], ir.b[root]);
    if (fds.len > 16) return null;
    var names: [16]StrId = undefined;
    var vs: [16]ValueId = undefined;
    for (fds, 0..) |fd, i| {
        names[i] = fd.name;
        vs[i] = (try eval_const_leaf(self, fd.expr)) orelse return null;
    }
    return try por_domains.soft_val(
        self.ec.pool,
        self.ec.pool.mk_record(names[0..fds.len], vs[0..fds.len]),
    );
}

fn eval_const_bound_compound(self: anytype, root: ExprId) Oom!?ValueId {
    const ir = &self.ec.model.ir;
    assert(root < ir.tags.len);
    assert(self.bsp <= self.bound.len);
    switch (ir.tags[root]) {
        .local_ref => return try eval_const_leaf(self, root),
        .record => return try eval_const_record(self, root),
        .op => if (ir.op_of(root) == .set_enum) {
            const args = ir.ids_slice(ir.b[root], ir.c[root]);
            if (args.len > 16) return null;
            var vs: [16]ValueId = undefined;
            for (args, 0..) |arg, i| {
                const v = if (ir.tags[arg] == .record)
                    try eval_const_record(self, arg)
                else
                    try eval_const_leaf(self, arg);
                vs[i] = v orelse return null;
            }
            return try por_domains.soft_val(self.ec.pool, self.ec.pool.mk_set(vs[0..args.len]));
        } else return null,
        else => return null,
    }
}

pub fn eval_const_key(self: anytype, root: ExprId) Oom!?ValueId {
    assert(root < self.ec.model.ir.tags.len);
    assert(self.bsp <= self.bound.len);
    if (!self.expr_uses_bound(root)) return try eval_const_pure(self.ec, root);
    return try eval_const_bound_compound(self, root);
}

pub fn expr_uses_bound(self: anytype, root: ExprId) bool {
    const ir = &self.ec.model.ir;
    assert(root < ir.tags.len);
    assert(self.bsp <= self.bound.len);
    if (self.bsp == 0) return false;
    var syms: [por_types.max_bound_names]SymId = undefined;
    for (0..self.bsp) |i| syms[i] = self.bound[i].sym;
    return expr_uses_syms(ir, root, syms[0..self.bsp]);
}
