//! CoreIR quantifier compilation, hoisted loop-invariant guards and one-point elimination.
//! Zero imports of `ast.zig` or `eval.zig`.
const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const ir_comp = @import("general_ir_comp.zig");
const ir_comp_ctx = @import("general_ir_comp_ctx.zig");
const ir_types = @import("general_ir_types.zig");

const Compiler = ir_comp.Compiler;
const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;
const invalid = core_ir.invalid_id;

pub fn try_compile_quant_hoisted_guard(
    self: *Compiler,
    ti: usize,
    is_forall: bool,
    q_sym: SymId,
    body: ExprId,
) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(ti < self.tasks.items.len);
    const t = self.tasks.items[ti];
    if (is_forall) {
        if (ci.tags[body] != .op or ci.op_of(body) != .imp) return false;
        const args = ci.ids_slice(ci.b[body], ci.c[body]);
        if (args.len != 2) return false;
        if (self.expr_refs_sym(args[0], q_sym)) return false;
        const mi = self.analyze_mask(args[0], self.allow_nxt_reads);
        if (!mi.parallel_safe) return false;
        const cidx: u32 = @intCast(self.qh_ctxs.items.len);
        var qh: ir_comp_ctx.QuantHoistCtx = .{
            .is_forall = true,
            .quant_expr = t.expr,
            .bind_limit = t.bind_limit,
            .n_guards = 1,
        };
        qh.guards[0] = .{ .expr = args[0], .bind_limit = t.bind_limit };
        try self.qh_ctxs.append(self.gpa, qh);
        self.tasks.items[ti] = .{
            .kind = .quant_hoist,
            .expr = t.expr,
            .primed = t.primed,
            .aux1 = cidx,
        };
        return true;
    }
    return false;
}

pub fn step_quant_hoist(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const cidx: usize = t.aux1;
    const ci = self.ir();
    assert(t.kind == .quant_hoist);
    assert(cidx < self.qh_ctxs.items.len);
    const ctx = self.qh_ctxs.items[cidx];
    const g0 = ctx.guards[0];
    const set_expr = ci.b[ctx.quant_expr];
    const q_sym = ci.a[ctx.quant_expr];
    const body = ci.c[ctx.quant_expr];
    const cons = ci.ids_slice(ci.b[body], ci.c[body])[1];
    if (t.step == 0) {
        self.tasks.items[ti].step = 1;
        try self.push_expr_lazy(set_expr, t.primed, false, ctx.bind_limit);
        return;
    }
    if (t.step == 1) {
        const saved = self.next_local;
        const slot = self.alloc_locals(1) orelse return;
        _ = try self.emit(.{ .op = .check_set }, set_expr);
        const ipc = try self.emit(.{ .op = .quant_init, .flags = 1, .a = slot }, ctx.quant_expr);
        const loop_start = self.rel_pc();
        self.tasks.items[ti].slot = slot;
        self.tasks.items[ti].aux2 = saved;
        self.tasks.items[ti].aux3 = ipc;
        self.tasks.items[ti].aux4 = loop_start;
        self.tasks.items[ti].step = 2;
        try self.push_expr_lazy(g0.expr, t.primed, false, g0.bind_limit);
        return;
    }
    if (t.step == 2) {
        const jimp = try self.emit(.{ .op = .imp_check }, g0.expr);
        const saved_pc: u32 = @intCast(self.code.items.len - 1);
        const bbase: u32 = @intCast(self.binds.items.len);
        const head = (try self.bind_slot(q_sym, ctx.bind_limit, t.slot)) orelse return;
        self.tasks.items[ti].aux4 = bbase;
        self.tasks.items[ti].step = 3;
        self.qh_ctxs.items[cidx].guards[1] = .{
            .expr = jimp,
            .bind_limit = @intCast(saved_pc & 0xFFFF),
        };
        try self.push_expr_lazy(cons, t.primed, false, head);
        return;
    }
    self.binds.shrinkRetainingCapacity(t.aux4);
    _ = try self.emit(.{ .op = .to_bool }, t.expr);
    const imp_pc = self.qh_ctxs.items[cidx].guards[1].expr;
    self.code.items[imp_pc].a = self.rel_pc();
    const ipc = t.aux3;
    const body_rel: u16 = @intCast((ipc + 1) - self.unit_code_start);
    const npc = try self.emit(.{ .op = .quant_next, .flags = 1, .b = body_rel }, t.expr);
    const end_rel = self.rel_pc();
    self.code.items[ipc].b = end_rel;
    self.code.items[npc].a = end_rel;
    self.pop_ctx_task(&self.qh_ctxs, cidx, @intCast(t.aux2));
}

pub fn try_compile_quant_one_point(self: *Compiler, ti: usize) error{OutOfMemory}!bool {
    _ = self;
    _ = ti;
    return false;
}

pub fn step_quant_one_point(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    _ = self;
    _ = ti;
}

pub fn compile_quant(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci = self.ir();
    assert(ci.tags[t.expr] == .quant_all or ci.tags[t.expr] == .quant_ex);
    const is_forall = ci.tags[t.expr] == .quant_all;
    const qflag: u8 = @intFromBool(is_forall);
    const q_sym = ci.a[t.expr];
    const set_expr = ci.b[t.expr];
    const body = ci.c[t.expr];
    if (t.step == 0) {
        if (ci.tags[body] == ci.tags[t.expr] and !self.expr_refs_sym(ci.b[body], q_sym) and
            ci.meta[ci.b[body]].flags.may_error)
        {
            self.aborted = true;
            return;
        }
        if (try self.try_compile_quant_hoisted_guard(ti, is_forall, q_sym, body)) return;
        if (try self.try_compile_quant_filter(ti, is_forall, q_sym, set_expr, body)) return;
        const is_dom = ci.tags[set_expr] == .op and ci.op_of(set_expr) == .domain and
            ci.ids_slice(ci.b[set_expr], ci.c[set_expr]).len == 1;
        const saved = self.next_local;
        const slot = self.alloc_locals(1) orelse return;
        self.tasks.items[ti].slot = slot;
        self.tasks.items[ti].aux1 = saved;
        self.tasks.items[ti].aux2 = @intFromBool(is_dom);
        self.tasks.items[ti].step = 1;
        try self.push_expr_lazy(
            if (is_dom) ci.ids_slice(ci.b[set_expr], ci.c[set_expr])[0] else set_expr,
            t.primed,
            is_dom,
            t.bind_limit,
        );
        return;
    }
    if (t.step == 1) {
        const is_dom = t.aux2 != 0;
        const flags: u8 = qflag | (if (is_dom) @as(u8, 0x80) else 0);
        const ipc = try self.emit(.{ .op = .quant_init, .flags = flags, .a = t.slot }, t.expr);
        const body_rel = self.rel_pc();
        const bbase: u32 = @intCast(self.binds.items.len);
        const head = (try self.bind_slot(q_sym, t.bind_limit, t.slot)) orelse return;
        self.tasks.items[ti].aux2 = ipc;
        self.tasks.items[ti].aux3 = body_rel;
        self.tasks.items[ti].aux4 = bbase;
        self.tasks.items[ti].step = 2;
        try self.push_expr_lazy(body, t.primed, false, head);
        return;
    }
    self.binds.shrinkRetainingCapacity(t.aux4);
    const npc = try self.emit(
        .{ .op = .quant_next, .flags = qflag, .b = @intCast(t.aux3) },
        t.expr,
    );
    const end_rel = self.rel_pc();
    self.code.items[t.aux2].b = end_rel;
    self.code.items[npc].a = end_rel;
    self.release_locals(@intCast(t.aux1));
    _ = self.tasks.pop();
}

comptime {
    _ = invalid;
    _ = ir_types;
}
