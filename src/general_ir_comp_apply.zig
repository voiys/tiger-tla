//! CoreIR short-circuit boolean ops, IF, box/angle actions, tuple_proj and beta-fcn apply.
//! Zero imports of `ast.zig` or `eval.zig`.
const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const ir_comp = @import("general_ir_comp.zig");
const ir_comp_ctx = @import("general_ir_comp_ctx.zig");
const ir_types = @import("general_ir_types.zig");

const Compiler = ir_comp.Compiler;
const ExprId = core_ir.ExprId;
const TaskKind = ir_comp_ctx.TaskKind;
const invalid = core_ir.invalid_id;

pub fn compile_short_circuit(
    self: *Compiler,
    ti: usize,
    is_and: bool,
    args: []const ExprId,
) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    assert(t.kind == .expr);
    if (args.len == 0) {
        const v = self.pool.mk_bool(is_and);
        try self.emit_const_and_pop(v, t.expr);
        return;
    }
    const jmp_op: ir_types.Op = if (is_and) .jmp_false_keep else .jmp_true_keep;
    if (t.step == 0) {
        self.tasks.items[ti].aux1 = @intCast(self.patches.items.len);
        self.tasks.items[ti].step = 1;
        try self.push_child(t, .{ .kind = .expr, .expr = args[0] });
        return;
    }
    if (t.step < args.len) {
        const jpc = try self.emit(.{ .op = jmp_op }, t.expr);
        try self.patches.append(self.gpa, jpc);
        self.tasks.items[ti].step = t.step + 1;
        try self.push_child(t, .{ .kind = .expr, .expr = args[t.step] });
        return;
    }
    const end_rel = self.rel_pc();
    for (self.patches.items[t.aux1..]) |jpc| self.code.items[jpc].a = end_rel;
    self.patches.shrinkRetainingCapacity(t.aux1);
    if (args.len == 1) _ = try self.emit(.{ .op = .to_bool }, t.expr);
    _ = self.tasks.pop();
}

pub fn compile_implies(self: *Compiler, ti: usize, args: []const ExprId) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    assert(t.kind == .expr);
    if (args.len != 2) {
        self.aborted = true;
        return;
    }
    if (t.step == 0) {
        self.tasks.items[ti].step = 1;
        try self.push_child(t, .{ .kind = .expr, .expr = args[0] });
        return;
    }
    if (t.step == 1) {
        const jpc = try self.emit(.{ .op = .imp_check }, t.expr);
        self.tasks.items[ti].aux1 = jpc;
        self.tasks.items[ti].step = 2;
        try self.push_child(t, .{ .kind = .expr, .expr = args[1] });
        return;
    }
    _ = try self.emit(.{ .op = .to_bool }, t.expr);
    self.code.items[t.aux1].a = self.rel_pc();
    _ = self.tasks.pop();
}

pub fn compile_box_angle_expr(
    self: *Compiler,
    ti: usize,
    is_box: bool,
    args: []const ExprId,
) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    assert(t.kind == .expr);
    if (args.len != 2) {
        self.aborted = true;
        return;
    }
    const jmp_op: ir_types.Op = if (is_box) .jmp_true_keep else .jmp_false_keep;
    if (t.step == 0) {
        self.tasks.items[ti].step = 1;
        try self.push_child(t, .{ .kind = .expr, .expr = args[0] });
        return;
    }
    if (t.step == 1) {
        const jpc = try self.emit(.{ .op = jmp_op }, t.expr);
        self.tasks.items[ti].aux1 = jpc;
        self.tasks.items[ti].step = 2;
        try self.push_child(t, .{ .kind = .expr, .expr = args[1] });
        return;
    }
    if (!is_box) _ = try self.emit(.{ .op = .not_op }, t.expr);
    self.code.items[t.aux1].a = self.rel_pc();
    _ = self.tasks.pop();
}

pub fn compile_if(
    self: *Compiler,
    is_action: bool,
    ti: usize,
    cond: ExprId,
    then_br: ExprId,
    else_br: ExprId,
) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    assert(cond < self.ir().tags.len);
    const kind: TaskKind = if (is_action) .action else .expr;
    if (t.step == 0) {
        try self.step_push(ti, 1, t, .{ .kind = .expr, .expr = cond, .primed = t.primed });
        return;
    }
    if (t.step == 1) {
        const jfalse = try self.emit(.{ .op = .jmp_false }, t.expr);
        self.tasks.items[ti].aux1 = jfalse;
        self.tasks.items[ti].aux2 = @intFromBool(self.all_assigned);
        self.tasks.items[ti].aux3 = @truncate(self.assigned_mask);
        self.tasks.items[ti].aux4 = @truncate(self.assigned_mask >> 32);
        self.tasks.items[ti].step = 2;
        try self.push_child(t, .{ .kind = kind, .expr = then_br, .lazy = !is_action and t.lazy });
        return;
    }
    if (t.step == 2) {
        const jend = try self.emit(.{ .op = .jmp }, t.expr);
        self.code.items[t.aux1].a = self.rel_pc();
        self.tasks.items[ti].aux1 = jend;
        if (is_action) {
            const then_mask = self.assigned_mask;
            const then_all = self.all_assigned;
            self.assigned_mask = @as(u64, t.aux3) | (@as(u64, t.aux4) << 32);
            self.all_assigned = t.aux2 != 0;
            self.tasks.items[ti].aux2 = @intFromBool(then_all);
            self.tasks.items[ti].aux3 = @truncate(then_mask);
            self.tasks.items[ti].aux4 = @truncate(then_mask >> 32);
        }
        self.tasks.items[ti].step = 3;
        try self.push_child(t, .{ .kind = kind, .expr = else_br, .lazy = !is_action and t.lazy });
        return;
    }
    self.code.items[t.aux1].a = self.rel_pc();
    if (is_action) {
        const then_mask = @as(u64, t.aux3) | (@as(u64, t.aux4) << 32);
        self.assigned_mask &= then_mask;
        self.all_assigned = self.all_assigned and (t.aux2 != 0);
    }
    _ = self.tasks.pop();
}

pub fn compile_tuple_proj(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci = self.ir();
    assert(ci.tags[t.expr] == .tuple_proj);
    const tup = ci.a[t.expr];
    const idx_1based: i64 = @as(i64, ci.b[t.expr]) + 1;
    if (t.step == 0) {
        self.tasks.items[ti].step = 1;
        try self.push_child(t, .{ .kind = .expr, .expr = tup });
        return;
    }
    const kv = self.pool.mk_int(idx_1based) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        self.aborted = true;
        return;
    };
    const cid = (try self.intern_const(kv)) orelse return;
    _ = try self.emit(.{ .op = .load_const, .a = cid }, t.expr);
    _ = try self.emit(.{ .op = .fcn_apply, .a = 1 }, t.expr);
    _ = self.tasks.pop();
}

pub fn try_compile_direct_apply(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci = self.ir();
    assert(ci.tags[t.expr] == .apply_expr);
    const callee = ci.a[t.expr];
    const args = ci.ids_slice(ci.b[t.expr], ci.c[t.expr]);
    if (ci.tags[callee] == .lambda) {
        if (try self.inline_lambda_body(callee, args, t.bind_limit, false, t)) return;
    }
    if (ci.tags[callee] == .local_ref) {
        if (self.lookup_bind(ci.a[callee], t.bind_limit)) |lb| {
            if (lb.kind == .op_lambda) {
                if (try self.inline_lambda_body(lb.expr, args, lb.bind_base, false, t)) return;
            }
        }
    }
    self.aborted = true;
}

pub fn try_compile_beta_fcn_apply(
    self: *Compiler,
    ti: usize,
    fcn_expr: ExprId,
    args_start: u32,
    args_len: u32,
) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(ti < self.tasks.items.len);
    const f = self.unwrap_pure_expr(fcn_expr);
    if (ci.tags[f] != .fcn_def or args_len != 1) return false;
    const fd_idx = ci.a[f];
    const fd = ci.fcn_defs[fd_idx];
    if (fd.rec_sym != invalid and self.expr_refs_sym(fd.body, fd.rec_sym)) return false;
    const t = self.tasks.items[ti];
    const saved = self.next_local;
    const arg_slot = self.alloc_locals(1) orelse return false;
    const set_slot = self.alloc_locals(1) orelse return false;
    const ctx_idx: u32 = @intCast(self.beta_ctxs.items.len);
    try self.beta_ctxs.append(self.gpa, .{
        .fd_idx = fd_idx,
        .call_bl = t.bind_limit,
        .args_start = args_start,
        .args_len = @intCast(args_len),
        .saved_local = saved,
        .arg_slot = arg_slot,
        .set_slot = set_slot,
    });
    self.tasks.items[ti] = .{
        .kind = .beta_fcn,
        .expr = t.expr,
        .primed = t.primed,
        .aux1 = ctx_idx,
    };
    try self.push_child(t, .{ .kind = .expr, .expr = ci.extra_ids[args_start] });
    return true;
}

pub fn step_beta_fcn(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci_idx: usize = t.aux1;
    const ci = self.ir();
    assert(ci_idx < self.beta_ctxs.items.len);
    const ctx = self.beta_ctxs.items[ci_idx];
    const fd = ci.fcn_defs[ctx.fd_idx];
    if (t.step == 0) {
        _ = try self.emit_loc(.store_local, ctx.arg_slot, t.expr);
        _ = try self.emit_loc(.load_local, ctx.arg_slot, t.expr);
        self.tasks.items[ti].step = 1;
        try self.push_expr_lazy(fd.set_expr, t.primed, false, ctx.call_bl);
        return;
    }
    if (t.step == 1) {
        _ = try self.emit(.{ .op = .check_in_set }, t.expr);
        const bbase: u32 = @intCast(self.binds.items.len);
        const head = (try self.bind_slot(fd.sym, ctx.call_bl, ctx.arg_slot)) orelse return;
        _ = self.beta_ctxs.pop();
        _ = self.tasks.pop();
        try self.push_task(.{ .kind = .pop_local, .slot = ctx.saved_local });
        try self.push_task(.{ .kind = .pop_binds, .aux1 = bbase });
        try self.push_expr_lazy(fd.body, t.primed, false, head);
        return;
    }
    self.aborted = true;
}

pub fn try_compile_rec_fcn_apply(
    self: *Compiler,
    ti: usize,
    fcn_expr: ExprId,
    args: []const ExprId,
) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(ti < self.tasks.items.len);
    const t = self.tasks.items[ti];
    if (ci.tags[fcn_expr] != .local_ref or args.len != 1) return false;
    const lb = self.lookup_bind(ci.a[fcn_expr], t.bind_limit) orelse return false;
    if (lb.kind != .rec_fcn) return false;
    const cap = if (lb.slot < self.rec_caps.items.len)
        self.rec_caps.items[lb.slot]
    else
        ir_comp_ctx.RecCap{};
    _ = self.tasks.pop();
    try self.push_task(.{
        .kind = .emit_call_def,
        .expr = t.expr,
        .primed = t.primed,
        .slot = lb.slot,
    });
    var k: usize = cap.count;
    while (k > 0) {
        k -= 1;
        const cb = self.lookup_bind(cap.syms[k], t.bind_limit) orelse {
            self.aborted = true;
            return true;
        };
        switch (cb.kind) {
            .slot => try self.push_task(.{
                .kind = .emit_load_local,
                .expr = t.expr,
                .slot = cb.slot,
            }),
            .const_val => {
                const cid = (try self.intern_const(cb.val)) orelse return true;
                try self.push_task(.{ .kind = .emit_load_const, .expr = t.expr, .slot = cid });
            },
            .thunk => try self.push_expr_lazy(cb.expr, t.primed, false, cb.bind_base),
            else => {
                self.aborted = true;
                return true;
            },
        }
    }
    try self.push_child(t, .{ .kind = .expr, .expr = args[0] });
    return true;
}
