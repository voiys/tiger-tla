//! CoreIR CHOOSE extrema matching, CHOOSE lowering and quantifier unrolling.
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

pub fn match_choose_extrema(
    self: *const Compiler,
    q_sym: SymId,
    set_expr: ExprId,
    body: ExprId,
) ?struct { is_max: bool, set_expr: ExprId } {
    const ci = self.ir();
    assert(body < ci.tags.len);
    if (ci.tags[body] != .quant_all) return null;
    const y_sym = ci.a[body];
    const y_set = ci.b[body];
    if (y_sym == q_sym) return null;
    const same_set = y_set == set_expr or
        (ci.tags[y_set] == .local_ref and ci.tags[set_expr] == .local_ref and
            ci.a[y_set] == ci.a[set_expr]);
    if (!same_set) return null;
    const pred = ci.c[body];
    if (ci.tags[pred] != .op) return null;
    const op = ci.op_of(pred);
    if (op != .ge and op != .le) return null;
    const args = ci.ids_slice(ci.b[pred], ci.c[pred]);
    if (args.len != 2) return null;
    if (ci.tags[args[0]] == .local_ref and ci.a[args[0]] == q_sym and
        ci.tags[args[1]] == .local_ref and ci.a[args[1]] == y_sym)
    {
        return .{ .is_max = op == .ge, .set_expr = set_expr };
    }
    if (ci.tags[args[1]] == .local_ref and ci.a[args[1]] == q_sym and
        ci.tags[args[0]] == .local_ref and ci.a[args[0]] == y_sym)
    {
        return .{ .is_max = op == .le, .set_expr = set_expr };
    }
    return null;
}

pub fn try_compile_choose_extrema(self: *Compiler, ti: usize) error{OutOfMemory}!bool {
    const t = self.task_at(ti);
    const ci = self.ir();
    assert(ci.tags[t.expr] == .choose);
    const m = self.match_choose_extrema(ci.a[t.expr], ci.b[t.expr], ci.c[t.expr]) orelse
        return false;
    const flags: u8 = 0x40 | @as(u8, @intFromBool(m.is_max));
    self.tasks.items[ti].step = 9;
    self.tasks.items[ti].aux1 = flags;
    try self.push_child(t, .{ .kind = .expr, .expr = m.set_expr });
    return true;
}

pub fn compile_choose(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci = self.ir();
    assert(ci.tags[t.expr] == .choose);
    const c_sym = ci.a[t.expr];
    const set_expr = ci.b[t.expr];
    const body = ci.c[t.expr];
    if (t.step == 0) {
        if (try self.try_compile_choose_extrema(ti)) return;
        const saved = self.next_local;
        const slot = self.alloc_locals(1) orelse return;
        self.tasks.items[ti].slot = slot;
        self.tasks.items[ti].aux1 = saved;
        self.tasks.items[ti].step = 1;
        try self.push_expr_lazy(set_expr, t.primed, false, t.bind_limit);
        return;
    }
    if (t.step == 9) {
        _ = self.tasks.pop();
        _ = try self.emit(.{ .op = .choose_init, .flags = @intCast(t.aux1) }, t.expr);
        return;
    }
    if (t.step == 1) {
        _ = try self.emit(.{ .op = .check_set }, set_expr);
        const ipc = try self.emit(.{ .op = .choose_init, .flags = 0, .a = t.slot }, t.expr);
        const body_rel = self.rel_pc();
        const bbase: u32 = @intCast(self.binds.items.len);
        const head = (try self.bind_slot(c_sym, t.bind_limit, t.slot)) orelse return;
        self.tasks.items[ti].aux2 = ipc;
        self.tasks.items[ti].aux3 = body_rel;
        self.tasks.items[ti].aux4 = bbase;
        self.tasks.items[ti].step = 2;
        try self.push_expr_lazy(body, t.primed, false, head);
        return;
    }
    self.binds.shrinkRetainingCapacity(t.aux4);
    const npc = try self.emit(
        .{ .op = .choose_next, .a = 0, .b = @intCast(t.aux3), .c = t.slot },
        t.expr,
    );
    const end_rel = self.rel_pc();
    self.code.items[t.aux2].b = end_rel;
    self.code.items[npc].a = end_rel;
    self.release_locals(@intCast(t.aux1));
    _ = self.tasks.pop();
}

pub fn start_unroll(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    _ = self;
    _ = ti;
}

pub fn step_unroll_quant(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    _ = self;
    _ = ti;
}

comptime {
    _ = ir_comp_ctx;
    _ = ir_types;
}
