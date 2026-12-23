//! CoreIR action assignment, function self-update, nondet set assignment and disj/imp/box/angle.
//! Zero imports of `ast.zig` or `eval.zig`.
const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const general_ir = @import("general_ir.zig");
const ir_common = @import("general_ir_common.zig");
const ir_comp = @import("general_ir_comp.zig");
const ir_comp_ctx = @import("general_ir_comp_ctx.zig");

const Compiler = ir_comp.Compiler;
const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;
const CoreOp = core_ir.CoreOp;
const invalid = core_ir.invalid_id;
const max_inline_depth = ir_common.max_inline_depth;
const max_mask_vars = general_ir.max_mask_vars;

pub fn compile_action_assign(
    self: *Compiler,
    ti: usize,
    op: CoreOp,
    args: []const ExprId,
) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    assert(t.kind == .action);
    assert(args.len == 2);
    if (t.step == 0) {
        const vi_opt: ?u32 = self.as_primed_var_id(args[0]) orelse blk: {
            var cur = args[0];
            var bl = t.bind_limit;
            var hops: u8 = 0;
            while (hops < 8) : (hops += 1) {
                if (self.as_primed_var_id(cur)) |v| break :blk v;
                if (self.tag_of(cur) != .local_ref) break :blk null;
                const lb = self.lookup_bind(self.ir().a[cur], bl) orelse break :blk null;
                if (lb.kind != .thunk) break :blk null;
                cur = lb.expr;
                bl = lb.bind_base;
            }
            break :blk null;
        };
        if (vi_opt) |vi| {
            if (vi >= max_mask_vars) {
                self.aborted = true;
                return;
            }
            if (op == .eq) {
                _ = self.tasks.pop();
                try self.push_child(t, .{
                    .kind = .assign_rhs,
                    .expr = args[1],
                    .primed = false,
                    .slot = @intCast(vi),
                });
                return;
            }
            self.tasks.items[ti].step = 2;
            self.tasks.items[ti].aux1 = vi;
            try self.push_child(t, .{ .kind = .expr, .expr = args[1], .primed = false });
            return;
        }
        return self.compile_action_guard(ti);
    }
    if (t.step == 2) {
        _ = self.tasks.pop();
        _ = try self.emit(.{
            .op = .assign_nxt_in,
            .flags = @intFromBool(op == .subseteq),
            .a = @intCast(t.aux1),
        }, t.expr);
        return;
    }
    self.aborted = true;
}

fn rhs_is_self_except_bound(self: *const Compiler, rhs0: ExprId, vi: u32, bl: u16) ?ExprId {
    return @import("general_ir_comp_varref.zig").as_self_except_bound(self, vi, rhs0, bl);
}

fn rhs_has_self_update(self: *const Compiler, root: ExprId, vi: u32, bl: u16) bool {
    const ci = self.ir();
    var stk: [16]ExprId = undefined;
    var sp: usize = 1;
    stk[0] = root;
    var steps: u32 = 0;
    while (sp > 0 and steps < 24) : (steps += 1) {
        sp -= 1;
        const e = self.unwrap_pure_expr(stk[sp]);
        if ((self.as_cur_var_id_bound(e, bl) orelse invalid) == vi or
            rhs_is_self_except_bound(self, e, vi, bl) != null or
            self.as_self_set_add(vi, e) != null or
            self.as_self_set_del(vi, e) != null) return true;
        switch (ci.tags[e]) {
            .if_expr => if (sp + 2 <= stk.len) {
                stk[sp] = ci.c[e];
                stk[sp + 1] = ci.b[e];
                sp += 2;
            },
            .let_bind => if (sp < stk.len) {
                stk[sp] = ci.c[e];
                sp += 1;
            },
            .op_call, .fcn_def => return true,
            else => {},
        }
    }
    return false;
}

fn try_inline_assign_op_call(
    self: *Compiler,
    ti: usize,
    vi: u32,
    expr: ExprId,
) error{OutOfMemory}!bool {
    const ci = self.ir();
    const t = self.tasks.items[ti];
    if (ci.tags[expr] != .op_call or self.inline_depth >= max_inline_depth) return false;
    const sinfo = self.sym_info(ci.a[expr]);
    if (sinfo.def_idx == invalid or sinfo.def_idx >= self.model.defs.len) return false;
    const def = self.def_of(sinfo.def_idx);
    if (def.is_recursive or def.impure) return false;
    const params = self.def_params(sinfo.def_idx);
    const args = ci.ids_slice(ci.b[expr], ci.c[expr]);
    if (params.len != args.len) return false;
    const body = self.unwrap_pure_expr(def.body);
    if (ci.tags[body] != .except_one and ci.tags[body] != .if_expr and
        ci.tags[body] != .let_bind and ci.tags[body] != .fcn_def and
        ci.tags[body] != .op_call) return false;
    var references_vi = false;
    for (args) |a| {
        if ((self.as_cur_var_id_bound(a, t.bind_limit) orelse invalid) == vi) {
            references_vi = true;
            break;
        }
    }
    if (!references_vi) return false;
    const bbase: u32 = @intCast(self.binds.items.len);
    var head: u16 = 0;
    for (params, args) |psym, arg| {
        const kind: ir_comp_ctx.LexBindKind = if (self.tag_of(arg) == .lambda)
            .op_lambda
        else
            .thunk;
        head = (try self.push_bind(.{
            .sym = psym,
            .kind = kind,
            .prev = head,
            .expr = arg,
            .bind_base = t.bind_limit,
        })) orelse return true;
    }
    self.inline_depth += 1;
    _ = self.tasks.pop();
    try self.push_task(.{ .kind = .pop_depth });
    try self.push_task(.{ .kind = .pop_binds, .aux1 = bbase });
    try self.push_task(.{
        .kind = .assign_rhs,
        .expr = def.body,
        .primed = false,
        .slot = @intCast(vi),
        .bind_limit = head,
    });
    return true;
}

fn try_step_assign_let_or_ref(
    self: *Compiler,
    vi: u32,
    expr: ExprId,
    t: ir_comp_ctx.Task,
) error{OutOfMemory}!bool {
    const ci = self.ir();
    if (ci.tags[expr] == .let_bind and rhs_has_self_update(self, ci.c[expr], vi, t.bind_limit) and
        self.inline_depth < max_inline_depth)
    {
        const bbase: u32 = @intCast(self.binds.items.len);
        const val_e = ci.b[expr];
        const kind: ir_comp_ctx.LexBindKind = if (self.tag_of(val_e) == .lambda)
            .op_lambda
        else
            .thunk;
        const head = (try self.push_bind(.{
            .sym = ci.a[expr],
            .kind = kind,
            .prev = t.bind_limit,
            .expr = val_e,
            .bind_base = t.bind_limit,
        })) orelse return true;
        self.inline_depth += 1;
        _ = self.tasks.pop();
        try self.push_task(.{ .kind = .pop_depth });
        try self.push_task(.{ .kind = .pop_binds, .aux1 = bbase });
        try self.push_task(.{
            .kind = .assign_rhs,
            .expr = ci.c[expr],
            .primed = false,
            .slot = @intCast(vi),
            .bind_limit = head,
        });
        return true;
    }
    if (ci.tags[expr] == .local_ref and self.inline_depth < max_inline_depth) {
        if (self.lookup_bind(ci.a[expr], t.bind_limit)) |lb| {
            if (lb.kind == .thunk and rhs_has_self_update(self, lb.expr, vi, lb.bind_base)) {
                self.inline_depth += 1;
                _ = self.tasks.pop();
                try self.push_task(.{ .kind = .pop_depth });
                try self.push_task(.{
                    .kind = .assign_rhs,
                    .expr = lb.expr,
                    .primed = false,
                    .slot = @intCast(vi),
                    .bind_limit = lb.bind_base,
                });
                return true;
            }
        }
    }
    return false;
}

fn step_assign_rhs_start(self: *Compiler, ti: usize, vi: u32) error{OutOfMemory}!void {
    const t = self.tasks.items[ti];
    const ci = self.ir();
    assert(vi < max_mask_vars);
    const expr = self.unwrap_pure_expr(t.expr);
    if ((self.as_cur_var_id_bound(expr, t.bind_limit) orelse invalid) == vi) {
        _ = self.tasks.pop();
        _ = try self.emit(.{ .op = .unchanged_var, .a = @intCast(vi) }, expr);
        return;
    }
    if (rhs_is_self_except_bound(self, expr, vi, t.bind_limit)) |ex_expr| {
        if (try self.try_compile_except_var(ti, @intCast(vi), ex_expr)) return;
    }
    if (try self.try_start_fcn_self_update(ti, vi, expr)) return;
    if (try self.try_start_assign_set_rhs(ti, vi, expr)) return;
    switch (ci.tags[expr]) {
        .if_expr => if (rhs_has_self_update(self, expr, vi, t.bind_limit)) {
            self.tasks.items[ti].expr = expr;
            self.tasks.items[ti].step = 5;
            try self.push_child(t, .{ .kind = .expr, .expr = ci.a[expr], .primed = false });
            return;
        },
        .op_call => if (try try_inline_assign_op_call(self, ti, vi, expr)) return,
        .let_bind, .local_ref => if (try try_step_assign_let_or_ref(self, vi, expr, t)) return,
        else => {},
    }
    self.tasks.items[ti].step = 9;
    try self.push_child(t, .{ .kind = .expr, .expr = t.expr, .primed = false });
}

pub fn try_start_assign_set_rhs(
    self: *Compiler,
    ti: usize,
    vi: u32,
    rhs: ExprId,
) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    assert(vi < max_mask_vars);
    const t = self.tasks.items[ti];
    if (self.as_self_set_del_add(vi, rhs)) |da| {
        if (!da.del_single or !da.add_single) return false;
        self.tasks.items[ti] = .{
            .kind = .assign_rhs,
            .expr = t.expr,
            .bind_limit = t.bind_limit,
            .step = 2,
            .aux1 = vi,
            .aux2 = 5,
            .aux3 = da.add_e,
        };
        try self.push_child(t, .{ .kind = .expr, .expr = da.del_e, .primed = false });
        return true;
    }
    if (self.as_self_set_add(vi, rhs)) |sa| {
        self.tasks.items[ti] = .{
            .kind = .assign_rhs,
            .expr = t.expr,
            .bind_limit = t.bind_limit,
            .step = 1,
            .aux1 = vi,
            .aux2 = if (sa.is_elem) 1 else 0,
        };
        try self.push_child(t, .{ .kind = .expr, .expr = sa.elem, .primed = false });
        return true;
    }
    if (self.as_self_set_del(vi, rhs)) |sd| {
        self.tasks.items[ti] = .{
            .kind = .assign_rhs,
            .expr = t.expr,
            .bind_limit = t.bind_limit,
            .step = 1,
            .aux1 = vi,
            .aux2 = if (sd.is_elem) 3 else 4,
        };
        try self.push_child(t, .{ .kind = .expr, .expr = sd.elem, .primed = false });
        return true;
    }
    return false;
}

pub fn step_compile_assign_rhs(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci = self.ir();
    assert(t.kind == .assign_rhs);
    switch (t.step) {
        0 => return step_assign_rhs_start(self, ti, t.slot),
        2 => {
            self.tasks.items[ti].step = 1;
            try self.push_child(t, .{ .kind = .expr, .expr = t.aux3, .primed = false });
        },
        1 => {
            const mode: u8 = @intCast(t.aux2);
            const op_flags: u8 = switch (mode) {
                0 => 8, // cup set (bulk)
                1 => 0, // cup elem
                3 => 2, // diff elem
                4 => 10, // diff set (bulk)
                5 => 4, // (s \ {del}) \cup {add}
                else => mode,
            };
            _ = self.tasks.pop();
            _ = try self.emit(
                .{ .op = .assign_nxt_set_add, .flags = op_flags, .a = @intCast(t.aux1) },
                t.expr,
            );
        },
        5 => {
            const jpc = try self.emit(.{ .op = .jmp_false }, t.expr);
            self.tasks.items[ti].aux1 = jpc;
            self.tasks.items[ti].step = 6;
            try self.push_child(t, .{
                .kind = .assign_rhs,
                .expr = ci.b[t.expr],
                .primed = false,
                .slot = t.slot,
            });
        },
        6 => {
            const jend = try self.emit(.{ .op = .jmp }, t.expr);
            self.patch_a(t.aux1);
            self.tasks.items[ti].aux2 = jend;
            self.tasks.items[ti].step = 7;
            try self.push_child(t, .{
                .kind = .assign_rhs,
                .expr = ci.c[t.expr],
                .primed = false,
                .slot = t.slot,
            });
        },
        7 => {
            self.patch_a(t.aux2);
            _ = self.tasks.pop();
        },
        9 => {
            _ = self.tasks.pop();
            _ = try self.emit(.{ .op = .assign_nxt, .a = t.slot }, t.expr);
        },
        else => self.aborted = true,
    }
}

fn is_cur_var_idx_sym(self: *const Compiler, expr0: ExprId, vi: u32, x_sym: SymId) bool {
    const ci = self.ir();
    const expr = self.unwrap_pure_expr(expr0);
    if (ci.tags[expr] != .fcn_apply) return false;
    const args = ci.ids_slice(ci.b[expr], ci.c[expr]);
    if (args.len != 1) return false;
    const a0 = self.unwrap_pure_expr(args[0]);
    if (ci.tags[a0] != .local_ref or ci.a[a0] != x_sym) return false;
    return self.as_cur_var_id(ci.a[expr]) == vi;
}

fn match_fcn_self_update_body(
    self: *const Compiler,
    body0: ExprId,
    vi: u32,
    q_sym: SymId,
) ?struct { cond: ExprId, then_br: ExprId, else_br: ExprId, swapped: bool } {
    const ci = self.ir();
    const body = self.unwrap_pure_expr(body0);
    if (ci.tags[body] != .if_expr) return null;
    const cond = ci.a[body];
    const then_br = ci.b[body];
    const else_br = ci.c[body];
    if (is_cur_var_idx_sym(self, else_br, vi, q_sym)) {
        return .{ .cond = cond, .then_br = then_br, .else_br = else_br, .swapped = false };
    }
    if (is_cur_var_idx_sym(self, then_br, vi, q_sym)) {
        return .{ .cond = cond, .then_br = else_br, .else_br = then_br, .swapped = true };
    }
    return null;
}

pub fn try_start_fcn_self_update(
    self: *Compiler,
    ti: usize,
    vi: u32,
    rhs0: ExprId,
) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(ti < self.tasks.items.len);
    assert(vi < max_mask_vars);
    const rhs = self.unwrap_pure_expr(rhs0);
    if (ci.tags[rhs] != .fcn_def) return false;
    const fd = ci.fcn_defs[ci.a[rhs]];
    if (fd.rec_sym != invalid and self.expr_refs_sym(fd.body, fd.rec_sym)) return false;
    if (match_fcn_self_update_body(self, fd.body, vi, fd.sym) == null) return false;
    const t = self.tasks.items[ti];
    self.tasks.items[ti] = .{
        .kind = .fcn_self_update,
        .expr = rhs,
        .bind_limit = t.bind_limit,
        .aux1 = vi,
    };
    return true;
}

pub fn step_compile_fcn_self_update(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci = self.ir();
    assert(t.kind == .fcn_self_update);
    const fd = ci.fcn_defs[ci.a[t.expr]];
    const vi: u16 = @intCast(t.aux1);
    switch (t.step) {
        0 => {
            const x_slot = self.alloc_locals(1) orelse return;
            self.tasks.items[ti].slot = x_slot;
            self.tasks.items[ti].step = 1;
            try self.push_expr_lazy(fd.set_expr, false, false, t.bind_limit);
        },
        1 => {
            _ = try self.emit(.{ .op = .check_set }, t.expr);
            const chk_pc = try self.emit(.{ .op = .except_var_begin, .flags = 1, .a = vi }, t.expr);
            const ipc = try self.emit(.{ .op = .iter_push, .a = t.slot }, t.expr);
            const body_rel = self.rel_pc();
            self.tasks.items[ti].aux2 = chk_pc;
            self.tasks.items[ti].aux3 = ipc;
            self.tasks.items[ti].aux4 = body_rel;
            self.tasks.items[ti].step = 2;
            const bbase: u32 = @intCast(self.binds.items.len);
            const head = (try self.bind_slot(fd.sym, t.bind_limit, t.slot)) orelse return;
            try self.push_task(.{ .kind = .pop_binds, .aux1 = bbase });
            try self.push_task(.{
                .kind = .fcn_self_update_br,
                .expr = fd.body,
                .bind_limit = head,
                .slot = t.slot,
                .aux1 = vi,
                .aux2 = fd.sym,
            });
        },
        2 => {
            _ = try self.emit(.{ .op = .iter_next, .a = @intCast(t.aux4) }, t.expr);
            self.code.items[t.aux3].b = self.rel_pc();
            _ = try self.emit(.{ .op = .except_var_end, .a = vi }, t.expr);
            const jend = try self.emit(.{ .op = .jmp }, t.expr);
            self.code.items[t.aux2].b = self.rel_pc();
            _ = try self.emit(.{ .op = .build_begin, .flags = 2 }, t.expr);
            const f_ipc = try self.emit(.{ .op = .iter_push, .a = t.slot }, t.expr);
            const f_body_rel = self.rel_pc();
            _ = try self.emit(.{ .op = .load_local, .a = t.slot }, t.expr);
            self.tasks.items[ti].aux2 = jend;
            self.tasks.items[ti].aux3 = f_ipc;
            self.tasks.items[ti].aux4 = f_body_rel;
            self.tasks.items[ti].step = 3;
            const bbase: u32 = @intCast(self.binds.items.len);
            const head = (try self.bind_slot(fd.sym, t.bind_limit, t.slot)) orelse return;
            try self.push_task(.{ .kind = .pop_binds, .aux1 = bbase });
            try self.push_expr_lazy(fd.body, false, false, head);
        },
        else => {
            _ = try self.emit(.{ .op = .build_push_kv }, t.expr);
            _ = try self.emit(.{ .op = .iter_next, .a = @intCast(t.aux4) }, t.expr);
            self.code.items[t.aux3].b = self.rel_pc();
            _ = try self.emit(.{ .op = .build_end }, t.expr);
            _ = try self.emit(.{ .op = .assign_nxt, .a = vi }, t.expr);
            self.code.items[t.aux2].a = self.rel_pc();
            self.release_locals(t.slot);
            _ = self.tasks.pop();
        },
    }
}

pub fn step_compile_fcn_self_update_br(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci = self.ir();
    assert(t.kind == .fcn_self_update_br);
    const vi = t.aux1;
    const x_sym: SymId = t.aux2;
    switch (t.step) {
        0 => {
            if (is_cur_var_idx_sym(self, t.expr, vi, x_sym)) {
                _ = self.tasks.pop();
                return;
            }
            if (ci.tags[t.expr] == .if_expr) {
                self.tasks.items[ti].step = 1;
                try self.push_expr_lazy(ci.a[t.expr], false, false, t.bind_limit);
                return;
            }
            _ = try self.emit(.{ .op = .load_local, .a = t.slot }, t.expr);
            self.tasks.items[ti].aux3 = try self.emit(
                .{ .op = .except_var_step, .flags = 2, .a = t.slot, .c = 0 },
                t.expr,
            );
            self.tasks.items[ti].step = 4;
            try self.push_expr_lazy(t.expr, false, false, t.bind_limit);
        },
        1 => {
            self.tasks.items[ti].aux3 = try self.emit(.{ .op = .jmp_false }, t.expr);
            self.tasks.items[ti].step = 2;
            try self.push_task(.{
                .kind = .fcn_self_update_br,
                .expr = ci.b[t.expr],
                .bind_limit = t.bind_limit,
                .slot = t.slot,
                .aux1 = vi,
                .aux2 = x_sym,
            });
        },
        2 => {
            const jend = try self.emit(.{ .op = .jmp }, t.expr);
            self.patch_a(t.aux3);
            self.tasks.items[ti].aux4 = jend;
            self.tasks.items[ti].step = 3;
            try self.push_task(.{
                .kind = .fcn_self_update_br,
                .expr = ci.c[t.expr],
                .bind_limit = t.bind_limit,
                .slot = t.slot,
                .aux1 = vi,
                .aux2 = x_sym,
            });
        },
        3 => {
            self.patch_a(t.aux4);
            _ = self.tasks.pop();
        },
        4 => {
            _ = try self.emit_loc(.except_var_write, 1, t.expr);
            self.patch_b(t.aux3);
            _ = self.tasks.pop();
        },
        else => self.aborted = true,
    }
}

pub fn compile_action_disj(
    self: *Compiler,
    ti: usize,
    args: []const ExprId,
) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    assert(t.kind == .action);
    if (args.len == 0) {
        _ = self.tasks.pop();
        _ = try self.emit(.{ .op = .guard_check }, t.expr);
        return;
    }
    if (args.len == 1) {
        self.tasks.items[ti].expr = args[0];
        return;
    }
    const idx: usize = t.step >> 1;
    const after_br = (t.step & 1) != 0;
    if (t.step == 0) {
        self.tasks.items[ti].aux2 = @intCast(self.patches.items.len);
    }
    if (!after_br) {
        if (idx + 1 < args.len) {
            self.tasks.items[ti].aux1 = try self.emit(.{ .op = .choice_disj }, t.expr);
        }
        self.tasks.items[ti].step = @intCast((idx << 1) | 1);
        try self.push_at(.action, args[idx], false, t.bind_limit);
        return;
    }
    if (idx + 1 < args.len) {
        const jend = try self.emit(.{ .op = .jmp }, t.expr);
        try self.patches.append(self.gpa, jend);
        self.code.items[t.aux1].a = self.rel_pc();
        self.tasks.items[ti].step = @intCast((idx + 1) << 1);
        return;
    }
    const end_rel = self.rel_pc();
    for (self.patches.items[t.aux2..]) |jpc| self.code.items[jpc].a = end_rel;
    self.patches.shrinkRetainingCapacity(t.aux2);
    _ = self.tasks.pop();
}

fn step_binary_action_branch(
    self: *Compiler,
    ti: usize,
    args: []const ExprId,
    is_box: bool,
) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    assert(t.kind == .action);
    if (args.len != 2) {
        self.aborted = true;
        return;
    }
    if (t.step == 0) {
        if (is_box) {
            self.tasks.items[ti].aux1 = try self.emit(.{ .op = .choice_disj }, t.expr);
            self.tasks.items[ti].step = 1;
            try self.push_at(.action, args[0], false, t.bind_limit);
        } else {
            self.tasks.items[ti].step = 1;
            try self.push_child(t, .{ .kind = .expr, .expr = args[0], .primed = false });
        }
        return;
    }
    if (t.step == 1) {
        const jpc = if (is_box) blk: {
            const jend = try self.emit(.{ .op = .jmp }, t.expr);
            self.code.items[t.aux1].a = self.rel_pc();
            break :blk jend;
        } else try self.emit(.{ .op = .jmp_false }, t.expr);
        self.tasks.items[ti].aux1 = jpc;
        self.tasks.items[ti].step = 2;
        try self.push_at(.action, args[1], false, t.bind_limit);
        return;
    }
    self.code.items[t.aux1].a = self.rel_pc();
    _ = self.tasks.pop();
}

pub fn compile_action_imp(
    self: *Compiler,
    ti: usize,
    args: []const ExprId,
) error{OutOfMemory}!void {
    return step_binary_action_branch(self, ti, args, false);
}

pub fn compile_action_box(
    self: *Compiler,
    ti: usize,
    args: []const ExprId,
) error{OutOfMemory}!void {
    return step_binary_action_branch(self, ti, args, true);
}

pub fn compile_action_angle(
    self: *Compiler,
    ti: usize,
    args: []const ExprId,
) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    assert(t.kind == .action);
    if (args.len != 2) {
        self.aborted = true;
        return;
    }
    if (t.step == 0) {
        self.tasks.items[ti].step = 1;
        try self.push_at(.action, args[0], false, t.bind_limit);
        return;
    }
    if (t.step == 1) {
        self.tasks.items[ti].step = 2;
        try self.push_child(t, .{ .kind = .expr, .expr = args[1], .primed = false });
        return;
    }
    _ = try self.emit(.{ .op = .not_op }, t.expr);
    _ = try self.emit(.{ .op = .guard_check }, t.expr);
    _ = self.tasks.pop();
}
