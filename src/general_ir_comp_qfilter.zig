//! CoreIR quantifier-over-filter fusion and error-free symbol checks.
//! Zero imports of `ast.zig` or `eval.zig`.
const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const ir_comp = @import("general_ir_comp.zig");
const ir_comp_ctx = @import("general_ir_comp_ctx.zig");
const ir_comp_infilter = @import("general_ir_comp_infilter.zig");

const Compiler = ir_comp.Compiler;
const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;

pub fn is_error_free_sym(self: *const Compiler, expr: ExprId, sym: SymId) bool {
    const ci = self.ir();
    assert(expr < ci.tags.len);
    return ci.tags[expr] == .local_ref and ci.a[expr] == sym;
}

pub fn try_compile_quant_filter(
    self: *Compiler,
    ti: usize,
    is_forall: bool,
    q_sym: SymId,
    set_expr0: ExprId,
    body: ExprId,
) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(ti < self.tasks.items.len);
    assert(set_expr0 < ci.tags.len);
    const t = self.tasks.items[ti];
    const tf = ir_comp_infilter.resolve_set_filter_thunk(
        self,
        set_expr0,
        t.bind_limit,
        false,
    ) orelse return false;
    const cidx: u32 = @intCast(self.qf_ctxs.items.len);
    try self.qf_ctxs.append(self.gpa, .{
        .is_forall = is_forall,
        .is_diff = false,
        .outer_sym = q_sym,
        .outer_body = body,
        .outer_bind = t.bind_limit,
        .sf_sym = ci.a[tf.sf],
        .sf_set = ci.b[tf.sf],
        .sf_pred = ci.c[tf.sf],
        .sf_bind = tf.bl,
    });
    self.tasks.items[ti] = .{
        .kind = .quant_filter,
        .expr = t.expr,
        .primed = t.primed,
        .aux1 = cidx,
    };
    return true;
}

pub fn try_compile_quant_diff(
    self: *Compiler,
    ti: usize,
    is_forall: bool,
    q_sym: SymId,
    set_expr0: ExprId,
    body: ExprId,
) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(ti < self.tasks.items.len);
    const set_expr = self.unwrap_pure_expr(set_expr0);
    if (ci.tags[set_expr] != .op or ci.op_of(set_expr) != .set_diff) return false;
    const args = ci.ids_slice(ci.b[set_expr], ci.c[set_expr]);
    if (args.len != 2) return false;
    const t = self.tasks.items[ti];
    const cidx: u32 = @intCast(self.qf_ctxs.items.len);
    try self.qf_ctxs.append(self.gpa, .{
        .is_forall = is_forall,
        .is_diff = true,
        .outer_sym = q_sym,
        .outer_body = body,
        .outer_bind = t.bind_limit,
        .sf_sym = q_sym,
        .sf_set = args[0],
        .sf_pred = args[1],
        .sf_bind = t.bind_limit,
    });
    self.tasks.items[ti] = .{
        .kind = .quant_filter,
        .expr = t.expr,
        .primed = t.primed,
        .aux1 = cidx,
    };
    return true;
}

fn emit_qf_body_step(
    self: *Compiler,
    ti: usize,
    cidx: usize,
    ctx: ir_comp_ctx.QuantFilterCtx,
    primed: bool,
    expr: ExprId,
) error{OutOfMemory}!void {
    assert(cidx < self.qf_ctxs.items.len);
    assert(ti < self.tasks.items.len);
    self.qf_ctxs.items[cidx].skip_pc = try self.emit(.{ .op = .jmp_false }, expr);
    const bbase: u32 = @intCast(self.binds.items.len);
    const head = (try self.bind_slot(ctx.outer_sym, ctx.outer_bind, ctx.val_slot)) orelse return;
    self.qf_ctxs.items[cidx].bind_base = bbase;
    self.tasks.items[ti].step = 4;
    try self.push_expr_lazy(ctx.outer_body, primed, false, head);
}

fn start_qf_step(
    self: *Compiler,
    ti: usize,
    cidx: usize,
    ctx: ir_comp_ctx.QuantFilterCtx,
    primed: bool,
) error{OutOfMemory}!void {
    assert(cidx < self.qf_ctxs.items.len);
    assert(ti < self.tasks.items.len);
    const saved = self.next_local;
    const vslot = self.alloc_locals(if (ctx.is_diff) 2 else 1) orelse return;
    self.qf_ctxs.items[cidx].saved_local = saved;
    self.qf_ctxs.items[cidx].val_slot = vslot;
    self.qf_ctxs.items[cidx].set_slot = if (ctx.is_diff) vslot + 1 else vslot;
    self.tasks.items[ti].step = 1;
    try self.push_expr_lazy(ctx.sf_set, primed, false, ctx.sf_bind);
}

fn step_qf_diff_init(
    self: *Compiler,
    ti: usize,
    cidx: usize,
    ctx: ir_comp_ctx.QuantFilterCtx,
    primed: bool,
    expr: ExprId,
) error{OutOfMemory}!void {
    assert(cidx < self.qf_ctxs.items.len);
    assert(ctx.is_diff);
    const qflag: u8 = @intFromBool(ctx.is_forall);
    const is_single = self.singleton_elem(ctx.sf_pred) != null;
    if (!is_single) _ = try self.emit(.{ .op = .check_set }, ctx.sf_pred);
    _ = try self.emit_loc(.store_local, ctx.set_slot, ctx.sf_pred);
    _ = try self.emit_loc(.load_local, ctx.val_slot, ctx.sf_set);
    self.qf_ctxs.items[cidx].init_pc = try self.emit(
        .{ .op = .quant_init, .flags = qflag, .a = ctx.val_slot },
        expr,
    );
    self.qf_ctxs.items[cidx].body_rel = self.rel_pc();
    _ = try self.emit_loc(.load_local, ctx.val_slot, expr);
    _ = try self.emit_loc(.load_local, ctx.set_slot, expr);
    _ = try self.emit(.{ .op = if (is_single) .ne else .not_in_set, .a = 2 }, expr);
    try emit_qf_body_step(self, ti, cidx, ctx, primed, expr);
}

pub fn step_quant_filter(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const cidx: usize = t.aux1;
    assert(t.kind == .quant_filter);
    assert(cidx < self.qf_ctxs.items.len);
    const ctx = self.qf_ctxs.items[cidx];
    const qflag: u8 = @intFromBool(ctx.is_forall);
    if (t.step == 0) {
        return start_qf_step(self, ti, cidx, ctx, t.primed);
    }
    if (t.step == 1) {
        if (ctx.is_diff) {
            self.tasks.items[ti].step = 2;
            _ = try self.emit(.{ .op = .check_set }, ctx.sf_set);
            _ = try self.emit_loc(.store_local, ctx.val_slot, ctx.sf_set);
            const rhs_e = self.singleton_elem(ctx.sf_pred) orelse ctx.sf_pred;
            try self.push_expr_lazy(rhs_e, t.primed, false, ctx.sf_bind);
            return;
        }
        _ = try self.emit(.{ .op = .check_set }, ctx.sf_set);
        self.qf_ctxs.items[cidx].init_pc = try self.emit(
            .{ .op = .quant_init, .flags = qflag, .a = ctx.val_slot },
            t.expr,
        );
        self.qf_ctxs.items[cidx].body_rel = self.rel_pc();
        const bbase: u32 = @intCast(self.binds.items.len);
        const head = (try self.bind_slot(ctx.sf_sym, ctx.sf_bind, ctx.val_slot)) orelse return;
        self.qf_ctxs.items[cidx].bind_base = bbase;
        self.tasks.items[ti].step = 3;
        try self.push_expr_lazy(ctx.sf_pred, t.primed, false, head);
        return;
    }
    if (t.step == 2) {
        return step_qf_diff_init(self, ti, cidx, ctx, t.primed, t.expr);
    }
    if (t.step == 3) {
        self.binds.shrinkRetainingCapacity(ctx.bind_base);
        try emit_qf_body_step(self, ti, cidx, ctx, t.primed, t.expr);
        return;
    }
    self.binds.shrinkRetainingCapacity(ctx.bind_base);
    const npc = try self.emit(.{ .op = .quant_next, .flags = qflag, .b = ctx.body_rel }, t.expr);
    const jskip_end = try self.emit(.{ .op = .jmp }, t.expr);
    self.code.items[ctx.skip_pc].a = self.rel_pc();
    const c_id = (try self.intern_const(self.pool.mk_bool(ctx.is_forall))) orelse return;
    _ = try self.emit(.{ .op = .load_const, .a = c_id }, t.expr);
    const end_pc = try self.emit(.{ .op = .quant_next, .flags = qflag, .b = ctx.body_rel }, t.expr);
    const done = self.rel_pc();
    self.code.items[ctx.init_pc].b = done;
    self.code.items[npc].a = done;
    self.code.items[end_pc].a = done;
    self.code.items[jskip_end].a = done;
    self.pop_ctx_task(&self.qf_ctxs, cidx, ctx.saved_local);
}

comptime {
    _ = ir_comp_ctx;
}
