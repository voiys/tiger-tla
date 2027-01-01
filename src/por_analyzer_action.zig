//! `Analyzer` action-walk steps over CoreIR (conjunction, branch, primed writes, EXCEPT).
//!
//! Zero imports of `ast.zig` or `eval.zig`.

const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const por_domains = @import("por_domains.zig");
const value = @import("value.zig");

const CoreOp = core_ir.CoreOp;
const ExceptStep = core_ir.ExceptStep;
const ExprId = core_ir.ExprId;
const eval_const_set = por_domains.eval_const_set;
const expr_val_kind = por_domains.expr_val_kind;
const none = value.none;
const soft_val = por_domains.soft_val;
const state_var_with_phase = por_domains.state_var_with_phase;

pub fn step_action(self: anytype, id: ExprId) error{OutOfMemory}!void {
    const ir = &self.ec.model.ir;
    assert(id < ir.tags.len);
    assert(self.wsp <= self.work.len);
    switch (ir.tags[id]) {
        .op => try self.step_action_op(id, ir.op_of(id), ir.ids_slice(ir.b[id], ir.c[id])),
        .if_expr => {
            if (expr_val_kind(ir, self.ec.pool, ir.a[id], self.var_domains, .unknown) != .bool_) {
                self.has_fallible_op = true;
            }
            if (!self.begin_branch()) return;
            self.push(.{ .kind = .action, .expr = ir.c[id] });
            self.push(.{ .kind = .branch_next });
            self.push(.{ .kind = .action, .expr = ir.b[id] });
            self.push(.{ .kind = .expr, .expr = ir.a[id] });
        },
        .let_bind => self.step_let(ir.a[id], ir.b[id], ir.c[id], true),
        .quant_ex => {
            const sym = ir.a[id];
            const set_e = ir.b[id];
            const body = ir.c[id];
            const dom = if (!self.expr_uses_bound(set_e))
                (try eval_const_set(self.ec, set_e)) orelse none
            else
                none;
            if (dom == none) self.has_fallible_op = true;
            if (self.push_bound_one(sym, dom)) {
                self.push(.{ .kind = .action, .expr = body });
            }
            self.push(.{ .kind = .expr, .expr = set_e });
        },
        .quant_all => {
            const sym = ir.a[id];
            const set_e = ir.b[id];
            const body = ir.c[id];
            const dom = if (!self.expr_uses_bound(set_e))
                (try eval_const_set(self.ec, set_e)) orelse none
            else
                none;
            const bvk = expr_val_kind(ir, self.ec.pool, body, self.var_domains, .unknown);
            if (dom == none or bvk != .bool_) self.has_fallible_op = true;
            if (self.push_bound_one(sym, dom)) {
                self.push(.{ .kind = .expr, .expr = body });
            }
            self.push(.{ .kind = .expr, .expr = set_e });
        },
        .op_call => try self.step_op_call(id, true),
        .trap => self.has_fallible_op = true,
        else => {
            self.has_fallible_op = true;
            self.closed = false;
            self.push(.{ .kind = .expr, .expr = id });
        },
    }
}

pub fn step_action_op(
    self: anytype,
    id: ExprId,
    op: CoreOp,
    args: []const ExprId,
) error{OutOfMemory}!void {
    const ir = &self.ec.model.ir;
    assert(id < ir.tags.len);
    assert(self.wsp <= self.work.len);
    switch (op) {
        .and_ => {
            var k = args.len;
            while (k > 0) {
                k -= 1;
                self.push(.{ .kind = .action, .expr = args[k] });
            }
        },
        .or_ => {
            if (args.len == 0) return;
            if (!self.begin_branch()) return;
            var k = args.len;
            while (k > 0) {
                k -= 1;
                if (k + 1 < args.len) self.push(.{ .kind = .branch_next });
                self.push(.{ .kind = .action, .expr = args[k] });
            }
        },
        .imp => {
            if (args.len != 2) {
                self.closed = false;
                return;
            }
            self.has_fallible_op = true;
            self.push(.{ .kind = .action, .expr = args[1] });
            self.push(.{ .kind = .expr, .expr = args[0] });
        },
        .box_act, .angle_act => {
            if (args.len != 2) {
                self.closed = false;
                return;
            }
            self.closed = false;
            self.push(.{ .kind = .expr, .expr = args[1] });
            self.push(.{ .kind = .action, .expr = args[0] });
        },
        .enabled => {
            self.has_enabled = true;
            self.closed = false;
        },
        .eq => try self.step_action_eq(id, args),
        .in_set => step_action_member(self, id, args, true),
        .subseteq => step_action_member(self, id, args, false),
        else => {
            if (expr_val_kind(ir, self.ec.pool, id, self.var_domains, .unknown) != .bool_) {
                self.has_fallible_op = true;
            }
            self.push(.{ .kind = .expr, .expr = id });
        },
    }
}

fn step_action_member(self: anytype, id: ExprId, args: []const ExprId, is_in: bool) void {
    const ir = &self.ec.model.ir;
    assert(id < ir.tags.len);
    assert(self.wsp <= self.work.len);
    if (args.len == 2) {
        if (state_var_with_phase(ir, args[0], .nxt)) |vi| {
            if (self.touch_nxt_var(vi)) self.mark_var_full_rw(vi) else self.mark_var_write(vi);
            self.push(.{ .kind = .expr, .expr = args[1] });
            return;
        }
        if (is_in) {
            if (state_var_with_phase(ir, args[1], .cur)) |vi| {
                self.has_fallible_op = true;
                self.mark_var_mono_read(vi);
                self.push(.{ .kind = .expr, .expr = args[0] });
                return;
            }
        }
    }
    self.has_fallible_op = true;
    self.push(.{ .kind = .expr, .expr = id });
}

fn try_append_cup_rhs(self: anytype, vi: u32, rhs: ExprId) error{OutOfMemory}!bool {
    const ir = &self.ec.model.ir;
    assert(vi < self.slots.n_vars);
    assert(rhs < ir.tags.len);
    if (ir.tags[rhs] != .op or ir.op_of(rhs) != .cup) return false;
    const cargs = ir.ids_slice(ir.b[rhs], ir.c[rhs]);
    if (cargs.len != 2) return false;
    const elem_e: ExprId = if (state_var_with_phase(ir, cargs[0], .cur) == vi)
        cargs[1]
    else if (state_var_with_phase(ir, cargs[1], .cur) == vi)
        cargs[0]
    else
        return false;
    const const_set: ?value.ValueId = if (!self.discover_only)
        try self.eval_const_key(elem_e)
    else
        null;
    const valid_set: ?value.ValueId = if (const_set) |sv|
        if (self.ec.pool.is_set(sv) and self.ec.pool.get(sv).fin) sv else null
    else
        null;
    self.mark_var_append_write(vi, valid_set);
    self.push(.{ .kind = .expr, .expr = elem_e });
    return true;
}

pub fn step_action_eq(self: anytype, id: ExprId, args: []const ExprId) error{OutOfMemory}!void {
    const ir = &self.ec.model.ir;
    assert(id < ir.tags.len);
    assert(args.len == 2);
    const lhs = args[0];
    const rhs = args[1];
    const lhs_nxt = state_var_with_phase(ir, lhs, .nxt);
    const rhs_nxt = state_var_with_phase(ir, rhs, .nxt);
    if (lhs_nxt == null) {
        if (rhs_nxt) |vi| {
            if (state_var_with_phase(ir, lhs, .cur)) |lvi| {
                if (lvi == vi) {
                    if (self.touch_nxt_var(vi)) {
                        self.mark_var_full_rw(vi);
                    } else {
                        self.conj_unchanged |= @as(u64, 1) << @intCast(vi);
                    }
                    return;
                }
            }
        }
        self.push(.{ .kind = .expr, .expr = id });
        return;
    }
    const vi = lhs_nxt.?;
    if (state_var_with_phase(ir, rhs, .cur)) |rvi| {
        if (rvi == vi) {
            if (self.touch_nxt_var(vi)) {
                self.mark_var_full_rw(vi);
            } else {
                self.conj_unchanged |= @as(u64, 1) << @intCast(vi);
            }
            return;
        }
    }
    if (self.touch_nxt_var(vi)) {
        self.mark_var_full_rw(vi);
        self.push(.{ .kind = .expr, .expr = rhs });
        return;
    }
    if (ir.tags[rhs] == .except_one) {
        try self.step_var_except_write(vi, rhs);
        return;
    }
    if (try try_append_cup_rhs(self, vi, rhs)) return;
    self.mark_var_write(vi);
    self.push(.{ .kind = .expr, .expr = rhs });
}

fn except_chain_root_var(self: anytype, root_except: ExprId) ?u32 {
    const ir = &self.ec.model.ir;
    assert(root_except < ir.tags.len);
    assert(ir.tags[root_except] == .except_one);
    var cur = root_except;
    var steps: u32 = 0;
    while (ir.tags[cur] == .except_one and steps < 64) : (steps += 1) {
        cur = ir.except_steps[ir.a[cur]].base;
    }
    if (ir.tags[cur] == .except_one) return null;
    return state_var_with_phase(ir, cur, .cur);
}

pub fn step_var_except_write(self: anytype, vi: u32, root_except: ExprId) error{OutOfMemory}!void {
    const ir = &self.ec.model.ir;
    assert(vi < self.slots.n_vars);
    assert(root_except < ir.tags.len);
    const base_vi = except_chain_root_var(self, root_except);
    if (base_vi == null or base_vi.? != vi) {
        self.mark_var_write(vi);
        self.push(.{ .kind = .expr, .expr = root_except });
        return;
    }
    var cur = root_except;
    var steps: u32 = 0;
    while (ir.tags[cur] == .except_one and steps < 64) : (steps += 1) {
        const es = ir.except_steps[ir.a[cur]];
        if (self.push_bound_one(es.val_sym, none)) {
            self.push(.{ .kind = .expr, .expr = es.val_expr });
        }
        try self.record_except_head(vi, es);
        cur = es.base;
    }
}

pub fn record_except_head(self: anytype, vi: u32, es: ExceptStep) error{OutOfMemory}!void {
    assert(vi < self.slots.n_vars);
    assert(self.wsp <= self.work.len);
    const kval = if (es.is_field)
        try soft_val(self.ec.pool, self.ec.pool.mk_str(es.key_or_field))
    else
        try self.eval_const_key(es.key_or_field);
    if (kval) |kv| {
        if (self.discover_only) {
            self.slots.register_key(self.ec.pool, vi, kv);
        } else {
            const mask = self.slots.key_mask(self.ec.pool, vi, kv);
            const bit = @as(u64, 1) << @intCast(vi);
            self.write |= mask;
            self.read_cur |= mask;
            self.write_other_vars |= bit;
            self.read_non_mono_vars |= bit;
        }
        return;
    }
    self.mark_var_full_rw(vi);
    if (!es.is_field) self.push(.{ .kind = .expr, .expr = es.key_or_field });
}
