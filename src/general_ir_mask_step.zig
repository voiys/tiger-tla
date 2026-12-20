//! MaskAnalyzer entry points and action/expression worklist steps.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const AstStore = ast.AstStore;
const NodeId = ast.NodeId;
const intern = @import("intern.zig");
const StrId = intern.StrId;
const invalid = intern.invalid_id;
const eval = @import("eval.zig");
const stdlib = @import("stdlib.zig");
const ModelEnv = eval.ModelEnv;
const ir_match = @import("general_ir_match.zig");
const is_vm_pure_builtin = ir_match.is_vm_pure_builtin;
const is_parallel_unsafe_builtin = ir_match.is_parallel_unsafe_builtin;
const fcn_is_self_recursive = ir_match.fcn_is_self_recursive;
const general_ir = @import("general_ir.zig");
const max_mask_vars = general_ir.max_mask_vars;
const ir_common = @import("general_ir_common.zig");
const max_inline_depth = ir_common.max_inline_depth;
const ir_mask = @import("general_ir_mask.zig");
const MaskAnalyzer = ir_mask.MaskAnalyzer;
const MaskInfo = ir_mask.MaskInfo;
const MaskWork = ir_mask.MaskWork;

pub fn analyze(env: *ModelEnv, root: NodeId, root_env: u32, is_action: bool) MaskInfo {
    return analyze_inner(env, root, root_env, is_action, invalid);
}

pub fn analyze_with_bound(env: *ModelEnv, root: NodeId, root_env: u32, bound_name: StrId) MaskInfo {
    assert(bound_name != invalid);
    return analyze_inner(env, root, root_env, false, bound_name);
}

pub fn analyze_with_bounds(
    env: *ModelEnv,
    root: NodeId,
    root_env: u32,
    is_action: bool,
    bound_names: []const StrId,
) MaskInfo {
    assert(root != invalid);
    assert(root_env < env.cells.items.len);
    var a: MaskAnalyzer = .{ .env = env };
    if (bound_names.len > a.bound.len) {
        a.info.closed = false;
        a.info.pure_total = false;
        return a.info;
    }
    for (bound_names, 0..) |nm, k| {
        a.bound[k] = nm;
        a.bound_is_thunk[k] = false;
    }
    a.bsp = bound_names.len;
    return a.run_analyze(root, root_env, is_action);
}

pub fn analyze_inner(
    env: *ModelEnv,
    root: NodeId,
    root_env: u32,
    is_action: bool,
    bound_name: StrId,
) MaskInfo {
    assert(root != invalid);
    assert(root_env < env.cells.items.len);
    const names: []const StrId = if (bound_name != invalid) &.{bound_name} else &.{};
    return analyze_with_bounds(env, root, root_env, is_action, names);
}

pub fn run_analyze(self: *MaskAnalyzer, root: NodeId, root_env: u32, is_action: bool) MaskInfo {
    assert(root != invalid);
    assert(root_env < self.env.cells.items.len);
    const env = self.env;
    if (env.any_shadowed_ops != 0 or env.var_count() > max_mask_vars) {
        self.info.closed = false;
        self.info.pure_total = false;
    }
    const err_len = env.pool.err_msg.items.len;
    defer env.pool.restore_err_len(err_len);
    const saved_mark = if (env.frozen) env.mark_scratch() else null;
    defer if (saved_mark) |m| env.restore_scratch_env(m);
    self.push(.{
        .kind = if (is_action) .action else .expr,
        .node = root,
        .env = root_env,
        .primed = false,
    });
    var steps: u32 = 0;
    while (self.wsp > 0 and steps < 8192) : (steps += 1) {
        self.wsp -= 1;
        const w = self.work[self.wsp];
        switch (w.kind) {
            .pop_bound => self.bsp -= w.count,
            .pop_depth => self.depth -= 1,
            .pop_enabled => self.in_enabled -= 1,
            .unchanged => self.step_unchanged(w.node, w.env),
            .let_def => self.step_let_def(w.node, w.env, w.primed),
            .action => self.step_action(w.node, w.env),
            .expr => self.step_expr(w.node, w.env, w.primed),
        }
    }
    if (self.wsp > 0) self.mark_opaque();
    return self.info;
}

pub fn push(self: *MaskAnalyzer, w: MaskWork) void {
    assert(self.wsp <= self.work.len);
    assert(self.bsp <= self.bound.len);
    if (self.wsp >= self.work.len) return self.mark_opaque();
    self.work[self.wsp] = w;
    self.wsp += 1;
}

pub fn mark_opaque(self: *MaskAnalyzer) void {
    assert(self.wsp <= self.work.len);
    assert(self.bsp <= self.bound.len);
    self.info.closed = false;
    self.info.pure_total = false;
    self.info.has_partial = true;
}

/// Records `error.OutOfMemory` from an evaluator call in `info.oom`; other errors are ignored.
pub fn note_oom(self: *MaskAnalyzer, err: eval.Error) void {
    assert(self.wsp <= self.work.len);
    assert(self.bsp <= self.bound.len);
    if (err == error.OutOfMemory) self.info.oom = true;
}

pub fn step_unchanged(self: *MaskAnalyzer, n: NodeId, env: u32) void {
    assert(n != invalid);
    assert(env < self.env.cells.items.len);
    const e = self.env.node(n);
    if (e == .op and e.op.kind == .tuple) {
        for (self.env.node_ids(e.op.args)) |arg| {
            self.push(.{ .kind = .unchanged, .node = arg, .env = env });
        }
        return;
    }
    if (e == .ident) {
        const vi_opt = self.resolve_var(e.ident.name, e.ident.module_alias, env) catch |err| {
            self.note_oom(err);
            self.mark_opaque();
            return;
        };
        if (vi_opt) |vi| {
            self.record_read(vi, false);
            self.record_write(vi);
            return;
        }
    }
    if ((e == .ident or e == .apply) and self.depth < max_inline_depth and self.bsp == 0) {
        const exp = self.env.expand_goal(n, env) catch |err| {
            self.note_oom(err);
            self.mark_opaque();
            return;
        };
        if (exp) |ex| {
            if (ex.def != invalid and
                (self.env.def_of(ex.def).is_recursive or self.env.def_impure.items[ex.def]))
            {
                if (self.env.def_impure.items[ex.def]) self.info.parallel_safe = false;
                self.mark_opaque();
                return;
            }
            self.depth += 1;
            self.push(.{ .kind = .pop_depth });
            self.push(.{ .kind = .unchanged, .node = ex.node, .env = ex.env });
            return;
        }
    }
    self.mark_opaque();
    self.push(.{ .kind = .expr, .node = n, .env = env, .primed = false });
}

pub fn step_action(self: *MaskAnalyzer, n: NodeId, env: u32) void {
    assert(n != invalid);
    assert(env < self.env.cells.items.len);
    switch (self.env.node(n)) {
        .bool_lit => {},
        .op => |o| self.step_action_op(n, o.kind, self.env.node_ids(o.args), env),
        .if_expr => |i| {
            self.push(.{ .kind = .action, .node = i.else_br, .env = env });
            self.push(.{ .kind = .action, .node = i.then_br, .env = env });
            self.push(.{ .kind = .expr, .node = i.cond, .env = env, .primed = false });
        },
        .case_expr => |c| {
            if (c.other != invalid) {
                self.push(.{ .kind = .action, .node = c.other, .env = env });
            } else {
                self.info.has_partial = true;
            }
            const arms = AstStore.get_slice(ast.CaseArm, &self.env.store.case_arms, c.arms);
            for (arms) |arm| {
                self.push(.{ .kind = .action, .node = arm.body, .env = env });
                self.push(.{ .kind = .expr, .node = arm.guard, .env = env, .primed = false });
            }
        },
        .label => |lb| self.push(.{ .kind = .action, .node = lb.body, .env = env }),
        .let_in => |l| self.step_let(l.defs, l.insts, l.body, env, true, false),
        .quant => |q| self.step_quant(q.bounds, q.body, env, true, false),
        .ident, .apply => {
            if (self.try_expand_action_call(n, env)) return;
            self.push(.{ .kind = .expr, .node = n, .env = env, .primed = false });
        },
        else => {
            self.mark_opaque();
            self.push(.{ .kind = .expr, .node = n, .env = env, .primed = false });
        },
    }
}

pub inline fn push_expr(self: *MaskAnalyzer, node: NodeId, env: u32, primed: bool) void {
    self.push(.{ .kind = .expr, .node = node, .env = env, .primed = primed });
}

pub inline fn push_act(self: *MaskAnalyzer, node: NodeId, env: u32) void {
    self.push(.{ .kind = .action, .node = node, .env = env });
}

pub fn is_pure_bin_builtin_id(bid: u32) bool {
    assert(bid < stdlib.table.len);
    const bi = stdlib.table[bid].info;
    return bi.arity == 2 and is_vm_pure_builtin(bi) and !is_parallel_unsafe_builtin(bi);
}

pub fn mod_binds_const_or_var(self: *const MaskAnalyzer, m: anytype, names: []const StrId) bool {
    assert(self.wsp <= self.work.len);
    for (names) |nm| {
        if (self.env.lookup_sym_with_parent(m, nm)) |sym| {
            if (sym.kind == .constant or sym.kind == .variable) return true;
        }
    }
    return false;
}

pub fn step_action_op(
    self: *MaskAnalyzer,
    n: NodeId,
    kind: ast.OpKind,
    args: []const NodeId,
    env: u32,
) void {
    assert(n != invalid);
    assert(env < self.env.cells.items.len);
    switch (kind) {
        .and_op, .conj_list, .or_op, .disj_list => for (args) |a| self.push_act(a, env),
        .imp => {
            self.push_act(args[1], env);
            self.push_expr(args[0], env, false);
        },
        .unchanged => self.push(.{ .kind = .unchanged, .node = args[0], .env = env }),
        .box_act, .angle_act => {
            self.push(.{ .kind = .unchanged, .node = args[1], .env = env });
            self.push_act(args[0], env);
        },
        .cdot => self.mark_opaque(),
        .eq, .in_set, .subseteq => {
            const vi_opt = self.as_primed_var(args[0], env) catch |err| {
                self.note_oom(err);
                self.mark_opaque();
                return;
            };
            if (vi_opt) |vi| {
                self.record_write(vi);
                self.push_expr(args[1], env, false);
                return;
            }
            self.push_expr(n, env, false);
        },
        else => self.push_expr(n, env, false),
    }
}

pub fn try_expand_action_call(self: *MaskAnalyzer, n: NodeId, env: u32) bool {
    assert(n != invalid);
    assert(env < self.env.cells.items.len);
    if (self.depth >= max_inline_depth) {
        self.mark_opaque();
        return true;
    }
    const name, const alias, const args_r = switch (self.env.node(n)) {
        .ident => |i| .{ i.name, i.module_alias, ast.RangeSlice{} },
        .apply => |a| .{ a.op_name, a.module_alias, a.args },
        else => return false,
    };
    if (alias == invalid and self.is_bound(name)) return false;
    const args = self.env.node_ids(args_r);
    const res = self.env.resolve_ref(name, alias, env, args) catch |err| {
        self.note_oom(err);
        self.mark_opaque();
        return true;
    };
    if (res.kind == .builtin) {
        const info = stdlib.table[res.builtin].info;
        if (is_parallel_unsafe_builtin(info)) self.info.parallel_safe = false;
        return false;
    }
    if (res.kind == .sym and res.sym.kind == .def) {
        const d = res.sym.id;
        if (self.env.def_of(d).is_recursive or self.env.def_impure.items[d]) {
            self.mark_opaque();
            if (self.env.def_impure.items[d]) self.info.parallel_safe = false;
            return true;
        }
    }
    const exp = self.env.expand_goal(n, env) catch |err| {
        self.note_oom(err);
        self.mark_opaque();
        return true;
    };
    if (exp) |ex| {
        if (ex.def != invalid and
            (self.env.def_of(ex.def).is_recursive or self.env.def_impure.items[ex.def]))
        {
            if (self.env.def_impure.items[ex.def]) self.info.parallel_safe = false;
            self.mark_opaque();
            return true;
        }
        self.depth += 1;
        self.push(.{ .kind = .pop_depth });
        self.push(.{ .kind = .action, .node = ex.node, .env = ex.env });
        return true;
    }
    return false;
}

pub fn step_expr(self: *MaskAnalyzer, n: NodeId, env: u32, primed: bool) void {
    assert(n != invalid);
    assert(env < self.env.cells.items.len);
    switch (self.env.node(n)) {
        .bool_lit, .int_lit, .str_lit, .at_val => {},
        .ident => |i| self.step_ref(i.name, i.module_alias, &.{}, env, primed),
        .apply => |a| self.step_ref(
            a.op_name,
            a.module_alias,
            self.env.node_ids(a.args),
            env,
            primed,
        ),
        .op => |o| self.step_expr_op(o.kind, self.env.node_ids(o.args), env, primed),
        .fcn_apply => |fa| {
            self.info.has_partial = true;
            self.push_expr(fa.fcn, env, primed);
            self.push_args(self.env.node_ids(fa.args), env, primed);
        },
        .field_access => |fa| {
            self.info.has_partial = true;
            self.push_expr(fa.rec, env, primed);
        },
        .if_expr => |i| {
            self.push_expr(i.else_br, env, primed);
            self.push_expr(i.then_br, env, primed);
            self.push_expr(i.cond, env, primed);
        },
        .case_expr => |c| self.step_case(c.arms, c.other, env, primed),
        .let_in => |l| self.step_let(l.defs, l.insts, l.body, env, false, primed),
        .quant => |q| self.step_quant(q.bounds, q.body, env, false, primed),
        .choose => |c| {
            self.info.has_partial = true;
            self.step_single_bound(c.bound, c.body, env, primed);
        },
        .set_filter => |sf| self.step_single_bound(sf.bound, sf.pred, env, primed),
        .set_map => |sm| self.step_quant(sm.bounds, sm.elem, env, false, primed),
        .fcn_def => |fd| {
            if (fcn_is_self_recursive(self.env, fd)) self.info.has_partial = true;
            self.step_quant(fd.bounds, fd.body, env, false, primed);
        },
        .record, .record_set => |r| {
            for (AstStore.get_slice(ast.FieldNode, &self.env.store.field_nodes, r)) |fd| {
                self.push_expr(fd.node, env, primed);
            }
        },
        .except => |ex| {
            self.info.has_partial = true;
            self.step_except(ex.base, ex.updates, env, primed);
        },
        .label => |lb| self.push_expr(lb.body, env, primed),
        .lambda => |lb| self.step_lambda(lb.params, lb.body, env, primed),
        .apply_expr => |ae| {
            self.mark_opaque();
            self.push_args(self.env.node_ids(ae.args), env, primed);
            self.push_expr(ae.callee, env, primed);
        },
        .subexpr, .temporal_quant => {
            self.mark_opaque();
            self.info.parallel_safe = false;
        },
    }
}

pub fn step_case(
    self: *MaskAnalyzer,
    arms_r: ast.RangeSlice,
    other: NodeId,
    env: u32,
    primed: bool,
) void {
    assert(env < self.env.cells.items.len);
    assert(arms_r.len <= std.math.maxInt(u32));
    if (other != invalid) self.push_expr(other, env, primed) else self.info.has_partial = true;
    for (AstStore.get_slice(ast.CaseArm, &self.env.store.case_arms, arms_r)) |arm| {
        self.push_expr(arm.body, env, primed);
        self.push_expr(arm.guard, env, primed);
    }
}

pub fn step_expr_op(
    self: *MaskAnalyzer,
    kind: ast.OpKind,
    args: []const NodeId,
    env: u32,
    primed: bool,
) void {
    assert(env < self.env.cells.items.len);
    assert(args.len <= std.math.maxInt(u32));
    if (kind == .prime) {
        if (primed) self.mark_opaque();
        self.push_expr(args[0], env, true);
        return;
    }
    if (kind == .cdot) return self.mark_opaque();
    if (kind == .enabled) {
        if (primed or self.in_enabled > 0 or args.len != 1 or self.wsp + 2 > self.work.len) {
            return self.mark_opaque();
        }
        self.in_enabled += 1;
        self.push(.{ .kind = .pop_enabled });
        self.push_act(args[0], env);
        return;
    }
    if (kind == .unchanged) {
        self.push_expr(args[0], env, false);
        self.push_expr(args[0], env, true);
        return;
    }
    if (kind == .box_act or kind == .angle_act) {
        if (primed) self.mark_opaque();
        self.push_expr(args[0], env, false);
        self.push_expr(args[1], env, false);
        self.push_expr(args[1], env, true);
        return;
    }
    if (is_partial_op(kind)) self.info.has_partial = true;
    if (is_overflow_arith_op(kind)) self.info.has_arith = true;
    self.push_args(args, env, primed);
}

pub fn is_overflow_arith_op(kind: ast.OpKind) bool {
    assert(@sizeOf(ast.OpKind) == 1);
    assert(@backingInt(kind) <= 255);
    return switch (kind) {
        .add, .sub, .mul, .neg => true,
        else => false,
    };
}

pub fn is_partial_op(kind: ast.OpKind) bool {
    assert(@sizeOf(ast.OpKind) == 1);
    assert(@backingInt(kind) <= 255);
    return switch (kind) {
        .div_floor, .div_real, .mod_op, .pow_op, .dot_dot, .in_set => true,
        .not_in_set, .subseteq, .cup, .cap, .set_diff, .powerset => true,
        .big_union, .cross, .domain, .fcn_set, .seq_cat, .fcn_combine => true,
        else => false,
    };
}

pub fn bind_mask_let_insts(
    self: *MaskAnalyzer,
    defs_r: ast.RangeSlice,
    insts_r: ast.RangeSlice,
    names: []const StrId,
    env: u32,
) ?u32 {
    assert(insts_r.len > 0);
    assert(env < self.env.cells.items.len);
    assert(self.bsp <= self.bound.len);
    const insts = AstStore.get_slice(ast.InstId, &self.env.store.inst_ids, insts_r);
    for (insts) |inst_id| {
        const in = self.env.store.insts.items[inst_id];
        if (in.params.len > 0) return null;
        if (in.substs.len > 0 and (self.bsp > 0 or names.len > 0)) return null;
        const m = self.env.mod_by_name.get(in.module_name) orelse return null;
        if (self.mod_binds_const_or_var(m, self.bound[0..self.bsp]) or
            self.mod_binds_const_or_var(m, names)) return null;
    }
    return self.env.bind_let_insts(defs_r, insts_r, env) catch |err| {
        self.note_oom(err);
        return null;
    };
}
