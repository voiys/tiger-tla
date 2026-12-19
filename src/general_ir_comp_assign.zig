//! Compiler primed assignments, function self-updates and action connectives.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const AstStore = ast.AstStore;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const intern = @import("intern.zig");
const StrId = intern.StrId;
const invalid = intern.invalid_id;
const ir_match = @import("general_ir_match.zig");
const push_expr_children_cap = ir_match.push_expr_children_cap;
const is_plain_ident = ir_match.is_plain_ident;
const general_ir = @import("general_ir.zig");
const max_mask_vars = general_ir.max_mask_vars;
const ir_comp = @import("general_ir_comp.zig");
const Compiler = ir_comp.Compiler;
const ir_comp_ctx = @import("general_ir_comp_ctx.zig");
const Task = ir_comp_ctx.Task;
const TaskKind = ir_comp_ctx.TaskKind;

pub fn compile_action_assign(
    self: *Compiler,
    ti: usize,
    kind: ast.OpKind,
    args: []const NodeId,
) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    assert(args.len == 2);
    const t = self.tasks.items[ti];
    if (t.step == 0) {
        if (self.as_primed_var_id(args[0], t.env, t.bind_limit)) |vi| {
            if (kind == .eq) {
                _ = self.tasks.pop();
                try self.push_child(t, .{
                    .kind = .assign_rhs,
                    .node = args[1],
                    .primed = false,
                    .slot = @intCast(vi),
                });
                return;
            }
            self.tasks.items[ti].step = 2;
            self.tasks.items[ti].aux1 = vi;
            try self.push_child(t, .{ .kind = .expr, .node = args[1], .primed = false });
            return;
        }
        try self.compile_action_guard(ti);
        return;
    }
    if (t.step == 1) {
        try self.compile_action_guard(ti);
        return;
    }
    _ = self.tasks.pop();
    _ = try self.emit(.{
        .op = .assign_nxt_in,
        .flags = @intFromBool(kind == .subseteq),
        .a = @intCast(t.aux1),
    }, t.node);
}

pub fn rhs_has_self_update(self: *Compiler, root: NodeId, vi: u32, env_id: u32, bl: u16) bool {
    assert(root != invalid);
    assert(vi < max_mask_vars);
    assert(env_id < self.env.cells.items.len);
    var stk: [16]NodeId = undefined;
    var sp: usize = 1;
    stk[0] = root;
    var steps: u32 = 0;
    while (sp > 0 and steps < 24) : (steps += 1) {
        sp -= 1;
        const n = stk[sp];
        if (self.as_cur_var_id(n, env_id, bl) == vi or
            self.as_self_except(n, vi, env_id, bl) or
            self.as_self_set_add(n, vi, env_id, bl) != null or
            self.as_self_set_del(n, vi, env_id, bl) != null) return true;
        switch (self.env.node(n)) {
            .if_expr => |ie| if (sp + 2 <= stk.len) {
                stk[sp] = ie.else_br;
                stk[sp + 1] = ie.then_br;
                sp += 2;
            },
            .let_in => |l| if (l.insts.len == 0 and sp < stk.len) {
                stk[sp] = l.body;
                sp += 1;
            },
            .label => |lb| if (sp < stk.len) {
                stk[sp] = lb.body;
                sp += 1;
            },
            else => {},
        }
    }
    return false;
}

pub fn is_cur_var_idx_bound(
    self: *Compiler,
    n0: NodeId,
    vi: u32,
    x_name: StrId,
    env0: u32,
    bl0: u16,
) ?NodeId {
    assert(n0 != invalid);
    assert(x_name != invalid);
    const u = self.unwrap_field_rec_base(n0, env0, bl0);
    var cur = u.node;
    while (self.env.node(cur) == .label) cur = self.env.node(cur).label.body;
    const fa = switch (self.env.node(cur)) {
        .fcn_apply => |f| f,
        else => return null,
    };
    const args = self.env.node_ids(fa.args);
    if (args.len != 1 or !is_plain_ident(self.env, args[0], x_name)) return null;
    if (self.as_cur_var_id(fa.fcn, u.env, u.bind_limit) != vi) return null;
    return args[0];
}

pub fn is_fcn_self_update_body(
    self: *Compiler,
    body0: NodeId,
    vi: u32,
    x_name: StrId,
    env: u32,
    bl: u16,
) bool {
    assert(body0 != invalid);
    assert(x_name != invalid);
    var root = body0;
    while (self.env.node(root) == .label) root = self.env.node(root).label.body;
    if (self.env.node(root) != .if_expr) return false;
    var stk: [16]NodeId = undefined;
    var sp: usize = 1;
    stk[0] = root;
    var has_noop = false;
    var steps: u32 = 0;
    while (sp > 0 and steps < 32) : (steps += 1) {
        sp -= 1;
        var cur = stk[sp];
        while (self.env.node(cur) == .label) cur = self.env.node(cur).label.body;
        switch (self.env.node(cur)) {
            .if_expr => |ie| {
                if (sp + 2 > stk.len) return false;
                stk[sp] = ie.then_br;
                stk[sp + 1] = ie.else_br;
                sp += 2;
            },
            else => {
                if (self.is_cur_var_idx_bound(cur, vi, x_name, env, bl) != null) {
                    has_noop = true;
                }
            },
        }
    }
    return has_noop and sp == 0;
}

pub fn fcn_body_small_for_ev(self: *const Compiler, root: NodeId) bool {
    assert(root != invalid);
    assert(self.env.frozen);
    var stk: [128]NodeId = undefined;
    var sp: usize = 1;
    stk[0] = root;
    var count: u32 = 0;
    while (sp > 0) {
        sp -= 1;
        count += 1;
        if (count > 32) return false;
        const cur = stk[sp];
        if (!push_expr_children_cap(self.env, &stk, &sp, cur)) return false;
    }
    return true;
}

pub fn try_start_fcn_self_update(self: *Compiler, ti: usize, t: Task, vi: u32) bool {
    assert(ti < self.tasks.items.len);
    assert(vi < max_mask_vars);
    const fd = self.env.node(t.node).fcn_def;
    if (fd.rec_name != invalid) return false;
    const bounds = AstStore.get_slice(ast.Bound, &self.env.store.bounds, fd.bounds);
    if (bounds.len != 1 or bounds[0].is_tuple or bounds[0].set_node == invalid) return false;
    const names = self.env.str_ids(bounds[0].names);
    if (names.len != 1) return false;
    if (!self.is_fcn_self_update_body(fd.body, vi, names[0], t.env, t.bind_limit) and
        !self.fcn_body_small_for_ev(fd.body)) return false;
    self.tasks.items[ti] = t.child(.{
        .kind = .fcn_self_update,
        .node = t.node,
        .primed = false,
        .aux1 = vi,
    });
    return true;
}

pub fn step_compile_fcn_self_update(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    assert(self.env.frozen);
    const t = self.tasks.items[ti];
    const fd = self.env.node(t.node).fcn_def;
    const b = AstStore.get_slice(ast.Bound, &self.env.store.bounds, fd.bounds)[0];
    const x_name = self.env.str_ids(b.names)[0];
    switch (t.step) {
        0 => {
            const x_slot = self.alloc_locals(1) orelse return;
            self.tasks.items[ti].slot = x_slot;
            try self.step_push(ti, 1, t, .{
                .kind = .expr,
                .node = b.set_node,
                .primed = false,
                .lazy = false,
            });
        },
        1 => {
            _ = try self.emit(.{ .op = .check_set }, t.node);
            const chk_pc = try self.emit(
                .{ .op = .except_var_begin, .flags = 1, .a = @intCast(t.aux1) },
                t.node,
            );
            const ipc = try self.emit(.{ .op = .iter_push, .a = t.slot }, t.node);
            const body_rel = self.rel_pc();
            const tk = &self.tasks.items[ti];
            tk.aux2 = chk_pc;
            tk.aux3 = ipc;
            tk.aux4 = body_rel;
            tk.step = 2;
            const bbase: u32 = @intCast(self.binds.items.len);
            const head = (try self.bind_slot(x_name, t.bind_limit, t.slot)) orelse return;
            try self.push_task(.{ .kind = .pop_binds, .aux1 = bbase });
            try self.push_child(t, .{
                .kind = .fcn_self_update_br,
                .node = fd.body,
                .primed = false,
                .bind_limit = head,
                .slot = t.slot,
                .aux1 = t.aux1,
                .aux2 = x_name,
            });
        },
        2 => try self.step_fsu_fallback(ti, t, fd.body, x_name),
        else => {
            _ = try self.emit(.{ .op = .build_push_kv }, t.node);
            _ = try self.emit(.{ .op = .iter_next, .a = @intCast(t.aux4) }, t.node);
            self.code.items[t.aux3].b = self.rel_pc();
            _ = try self.emit(.{ .op = .build_end }, t.node);
            _ = try self.emit(.{ .op = .assign_nxt, .a = @intCast(t.aux1) }, t.node);
            self.code.items[t.aux2].a = self.rel_pc();
            self.release_locals(t.slot);
            _ = self.tasks.pop();
        },
    }
}

pub fn step_fsu_fallback(
    self: *Compiler,
    ti: usize,
    t: Task,
    body: NodeId,
    x_name: StrId,
) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    assert(body != invalid);
    _ = try self.emit(.{ .op = .iter_next, .a = @intCast(t.aux4) }, t.node);
    self.code.items[t.aux3].b = self.rel_pc();
    _ = try self.emit(.{ .op = .except_var_end, .a = @intCast(t.aux1) }, t.node);
    const jend = try self.emit(.{ .op = .jmp }, t.node);
    self.code.items[t.aux2].b = self.rel_pc();
    _ = try self.emit(.{ .op = .build_begin, .flags = 2 }, t.node);
    const f_ipc = try self.emit(.{ .op = .iter_push, .a = t.slot }, t.node);
    const f_body_rel = self.rel_pc();
    _ = try self.emit(.{ .op = .load_local, .a = t.slot }, t.node);
    const tk = &self.tasks.items[ti];
    tk.aux2 = jend;
    tk.aux3 = f_ipc;
    tk.aux4 = f_body_rel;
    tk.step = 3;
    const bbase: u32 = @intCast(self.binds.items.len);
    const head = (try self.bind_slot(x_name, t.bind_limit, t.slot)) orelse return;
    try self.push_task(.{ .kind = .pop_binds, .aux1 = bbase });
    try self.push_child(t, .{
        .kind = .expr,
        .node = body,
        .primed = false,
        .bind_limit = head,
    });
}

pub fn step_compile_fcn_self_update_br(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    assert(self.env.frozen);
    const t = self.tasks.items[ti];
    const vi = t.aux1;
    const x_name: StrId = t.aux2;
    if (t.step == 0) {
        if (self.env.node(t.node) == .label) {
            self.tasks.items[ti].node = self.env.node(t.node).label.body;
            return;
        }
        if (self.is_cur_var_idx_bound(t.node, vi, x_name, t.env, t.bind_limit) != null) {
            _ = self.tasks.pop();
            return;
        }
        if (self.env.node(t.node) == .if_expr) {
            const ie = self.env.node(t.node).if_expr;
            try self.step_push(ti, 1, t, .{ .kind = .expr, .node = ie.cond, .primed = false });
            return;
        }
        if (self.env.node(t.node) == .except) {
            const ex = self.env.node(t.node).except;
            if (self.is_cur_var_idx_bound(ex.base, vi, x_name, t.env, t.bind_limit)) |xk| {
                if (self.sub_except_path_ok(ex.updates)) {
                    self.tasks.items[ti] = t.child(.{
                        .kind = .except_var,
                        .node = t.node,
                        .primed = false,
                        .lazy = true,
                        .aux1 = vi,
                        .aux2 = xk,
                    });
                    return;
                }
            }
        }
        _ = try self.emit(.{ .op = .load_local, .a = t.slot }, t.node);
        const spc = try self.emit(
            .{ .op = .except_var_step, .flags = 2, .a = 0, .c = 0 },
            t.node,
        );
        self.tasks.items[ti].aux3 = spc;
        try self.step_push(ti, 4, t, .{ .kind = .expr, .node = t.node, .primed = false });
        return;
    }
    try self.step_fsu_br_cont(ti, t);
}

pub fn sub_except_path_ok(self: *const Compiler, updates_r: ast.RangeSlice) bool {
    assert(self.env.frozen);
    assert(updates_r.len <= std.math.maxInt(u32));
    const ups = self.slice_exc_ups(updates_r);
    if (ups.len == 0) return false;
    for (ups) |u| if (u.path.len == 0 or u.path.len >= 16) return false;
    return true;
}

pub fn step_if_branch(
    self: *Compiler,
    ti: usize,
    t: Task,
    kind: TaskKind,
    cond_step: u16,
    comptime use_aux34: bool,
) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    assert(t.step >= cond_step);
    const ie = self.env.node(t.node).if_expr;
    const rel = t.step - cond_step;
    if (rel == 0) {
        const jpc = try self.emit_op(.jmp_false, t.node);
        if (use_aux34) self.tasks.items[ti].aux3 = jpc else self.tasks.items[ti].aux1 = jpc;
        return self.step_push(ti, cond_step + 1, t, .{
            .kind = kind,
            .node = ie.then_br,
            .primed = false,
            .slot = t.slot,
            .aux1 = if (use_aux34) t.aux1 else 0,
            .aux2 = if (use_aux34) t.aux2 else 0,
        });
    }
    if (rel == 1) {
        const jend = try self.emit_op(.jmp, t.node);
        self.patch_a(if (use_aux34) t.aux3 else t.aux1);
        if (use_aux34) self.tasks.items[ti].aux4 = jend else self.tasks.items[ti].aux2 = jend;
        return self.step_push(ti, cond_step + 2, t, .{
            .kind = kind,
            .node = ie.else_br,
            .primed = false,
            .slot = t.slot,
            .aux1 = if (use_aux34) t.aux1 else 0,
            .aux2 = if (use_aux34) t.aux2 else 0,
        });
    }
    self.patch_a(if (use_aux34) t.aux4 else t.aux2);
    _ = self.tasks.pop();
}

pub fn step_fsu_br_cont(self: *Compiler, ti: usize, t: Task) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    assert(t.step >= 1);
    if (t.step <= 3) return self.step_if_branch(ti, t, .fcn_self_update_br, 1, true);
    _ = try self.emit_loc(.except_var_write, 1, t.node);
    self.patch_b(t.aux3);
    _ = self.tasks.pop();
}

pub fn try_start_assign_set_rhs(
    self: *Compiler,
    ti: usize,
    t: Task,
    vi: u32,
) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    assert(vi < max_mask_vars);
    var next_step: u16 = 0;
    var arg_node: NodeId = invalid;
    if (self.as_self_set_add(t.node, vi, t.env, t.bind_limit)) |e| {
        next_step = 3;
        arg_node = e;
    } else if (self.as_self_set_del(t.node, vi, t.env, t.bind_limit)) |e| {
        next_step = 4;
        arg_node = e;
    } else if (self.as_self_set_del_add(t.node, vi, t.env, t.bind_limit)) |da| {
        self.tasks.items[ti].aux1 = da.add_node;
        next_step = 8;
        arg_node = da.del_node;
    } else if (self.as_self_set_bulk(t.node, vi, t.env, t.bind_limit)) |bk| {
        next_step = if (bk.is_del) 11 else 10;
        arg_node = bk.set_node;
    } else return false;
    self.tasks.items[ti].step = next_step;
    try self.push_child(t, .{ .kind = .expr, .node = arg_node, .primed = false });
    return true;
}

pub fn step_assign_rhs_start(self: *Compiler, ti: usize, t: Task, vi: u32) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    assert(vi < max_mask_vars);
    if (self.as_cur_var_id(t.node, t.env, t.bind_limit) == vi) {
        _ = self.tasks.pop();
        _ = try self.emit(.{ .op = .unchanged_var, .a = t.slot }, t.node);
        return;
    }
    if (self.as_self_except(t.node, vi, t.env, t.bind_limit)) {
        self.tasks.items[ti] = t.child(.{
            .kind = .except_var,
            .node = t.node,
            .primed = false,
            .aux1 = vi,
        });
        return;
    }
    if (try self.try_start_assign_set_rhs(ti, t, vi)) return;
    switch (self.env.node(t.node)) {
        .if_expr => |ie| if (self.rhs_has_self_update(t.node, vi, t.env, t.bind_limit)) {
            try self.step_push(ti, 5, t, .{ .kind = .expr, .node = ie.cond, .primed = false });
            return;
        },
        .let_in => |l| if (l.insts.len == 0 and
            self.rhs_has_self_update(l.body, vi, t.env, t.bind_limit))
        {
            return self.compile_let(ti, l.defs, l.insts, l.body, true);
        },
        .label => |lb| {
            self.tasks.items[ti].node = lb.body;
            return;
        },
        .fcn_def => if (self.try_start_fcn_self_update(ti, t, vi)) return,
        else => {},
    }
    try self.step_push(ti, 2, t, .{ .kind = .expr, .node = t.node, .primed = false });
}

pub fn step_compile_assign_rhs(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const vi: u32 = t.slot;
    assert(t.kind == .assign_rhs);
    assert(t.env < self.env.cells.items.len);
    assert(vi < max_mask_vars);
    switch (t.step) {
        0 => try self.step_assign_rhs_start(ti, t, vi),
        2 => {
            _ = self.tasks.pop();
            _ = try self.emit(.{ .op = .assign_nxt, .a = t.slot }, t.node);
        },
        3, 4, 9, 10, 11 => {
            const fl: u8 = switch (t.step) {
                3 => 0,
                4 => 2,
                9 => 4,
                10 => 8,
                else => 10,
            };
            _ = self.tasks.pop();
            _ = try self.emit(.{ .op = .assign_nxt_set_add, .flags = fl, .a = t.slot }, t.node);
        },
        8 => {
            try self.step_push(ti, 9, t, .{ .kind = .expr, .node = t.aux1, .primed = false });
        },
        5, 6, 7 => try self.step_if_branch(ti, t, .assign_rhs, 5, false),
        else => unreachable,
    }
}

pub fn compile_action_disj(
    self: *Compiler,
    ti: usize,
    args: []const NodeId,
) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    assert(t.kind == .action);
    assert(t.env < self.env.cells.items.len);
    assert(t.bind_limit <= self.binds.items.len);
    if (args.len == 0) {
        _ = self.tasks.pop();
        const ci = (try self.intern_const(self.env.pool.mk_bool(false))) orelse return;
        _ = try self.emit(.{ .op = .load_const, .a = ci }, t.node);
        _ = try self.emit(.{ .op = .guard_check }, t.node);
        return;
    }
    if (args.len == 1) {
        self.tasks.items[ti].node = args[0];
        return;
    }
    if (t.step == 0) {
        self.tasks.items[ti].aux1 = @intCast(self.patches.items.len);
        const cpc = try self.emit(.{ .op = .choice_disj }, t.node);
        self.tasks.items[ti].aux2 = cpc;
        try self.step_push(ti, 1, t, .{ .kind = .action, .node = args[0], .primed = false });
        return;
    }
    if (t.step < args.len) {
        const jend = try self.emit(.{ .op = .jmp }, t.node);
        try self.patches.append(self.gpa, jend);
        self.code.items[t.aux2].a = self.rel_pc();
        const next_idx = t.step;
        if (next_idx + 1 < args.len) {
            const cpc = try self.emit(.{ .op = .choice_disj }, t.node);
            self.tasks.items[ti].aux2 = cpc;
        }
        self.tasks.items[ti].step = next_idx + 1;
        try self.push_child(t, .{ .kind = .action, .node = args[next_idx], .primed = false });
        return;
    }
    const end_rel = self.rel_pc();
    for (self.patches.items[t.aux1..]) |jpc| self.code.items[jpc].a = end_rel;
    self.patches.shrinkRetainingCapacity(t.aux1);
    _ = self.tasks.pop();
}

pub fn compile_action_imp(
    self: *Compiler,
    ti: usize,
    ante: NodeId,
    conseq: NodeId,
) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    assert(ante != invalid);
    assert(conseq != invalid);
    const t = self.tasks.items[ti];
    switch (t.step) {
        0 => {
            try self.step_push(ti, 1, t, .{ .kind = .expr, .node = ante, .primed = false });
        },
        1 => {
            const jpc = try self.emit(.{ .op = .jmp_false }, t.node);
            self.tasks.items[ti].aux1 = jpc;
            try self.step_push(ti, 2, t, .{ .kind = .action, .node = conseq, .primed = false });
        },
        else => {
            self.code.items[t.aux1].a = self.rel_pc();
            _ = self.tasks.pop();
        },
    }
}

pub fn compile_action_box(
    self: *Compiler,
    ti: usize,
    act: NodeId,
    sub: NodeId,
) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    assert(act != invalid);
    assert(sub != invalid);
    const t = self.tasks.items[ti];
    if (t.step == 0) {
        const cpc = try self.emit(.{ .op = .choice_disj }, t.node);
        self.tasks.items[ti].aux1 = cpc;
        try self.step_push(ti, 1, t, .{ .kind = .action, .node = act, .primed = false });
        return;
    }
    const jend = try self.emit(.{ .op = .jmp }, t.node);
    self.code.items[t.aux1].a = self.rel_pc();
    try self.emit_unchanged(sub, t.env, t.bind_limit);
    self.code.items[jend].a = self.rel_pc();
    _ = self.tasks.pop();
}

pub fn compile_action_angle(
    self: *Compiler,
    ti: usize,
    act: NodeId,
    sub: NodeId,
) error{OutOfMemory}!void {
    return self.compile_sub_act_common(ti, act, sub, true, false);
}

pub fn unwrap_powerset_base(self: *const Compiler, node: NodeId) ?NodeId {
    assert(node != invalid);
    assert(self.env.frozen);
    const e = self.env.node(node);
    if (e != .op or e.op.kind != .powerset) return null;
    const args = self.env.node_ids(e.op.args);
    if (args.len != 1) return null;
    return args[0];
}

const UnaryDefRes = struct {
    param: StrId,
    body: NodeId,
    body_env: u32,
    arg: NodeId,
};

pub fn unwrap_unary_pure_def(self: *const Compiler, node: NodeId, env_id: u32) ?UnaryDefRes {
    assert(node != invalid);
    assert(env_id < self.env.cells.items.len);
    assert(self.env.frozen);
    const ap = switch (self.env.node(node)) {
        .apply => |a| a,
        else => return null,
    };
    const all_args = self.env.node_ids(ap.args);
    const res = self.env.resolve_ref(ap.op_name, ap.module_alias, env_id, all_args) catch
        return null;
    const args = all_args[res.skip..];
    if (args.len != 1) return null;
    var d: DefId = invalid;
    var body_env: u32 = env_id;
    if (res.kind == .local) {
        const cell = self.env.cells.items[res.cell];
        if (cell.kind != .op_let and cell.kind != .let_val) return null;
        d = cell.a;
        body_env = cell.b;
    } else if (res.kind == .sym and res.sym.kind == .def) {
        const ov_res = self.resolve_pure_def_override(res.sym.id, res.scope) orelse return null;
        d = ov_res.d;
        body_env = self.env.scopes.items[ov_res.scope].root;
    } else return null;
    const def = self.env.def_of(d);
    if (def.body == invalid or def.is_recursive or self.env.def_impure.items[d]) return null;
    const prms = self.env.def_params(d);
    if (prms.len != 1 or prms[0].arity != 0) return null;
    return .{ .param = prms[0].name, .body = def.body, .body_env = body_env, .arg = args[0] };
}
