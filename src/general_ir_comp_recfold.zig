//! CoreIR recursive function LET lowering and set-peel fold/extrema helpers.
//! Zero imports of `ast.zig` or `eval.zig`.
const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const ir_common = @import("general_ir_common.zig");
const ir_comp = @import("general_ir_comp.zig");
const ir_types = @import("general_ir_types.zig");

const Compiler = ir_comp.Compiler;
const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;
const Op = ir_types.Op;
const invalid = core_ir.invalid_id;
const invalid_pc = ir_types.invalid_pc;

pub fn try_compile_rec_fcn_let(
    self: *Compiler,
    ti: usize,
    fcn_expr: ExprId,
    body_expr: ExprId,
    is_action: bool,
) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(ti < self.tasks.items.len);
    assert(ci.tags[fcn_expr] == .fcn_def);
    const fd = ci.fcn_defs[ci.a[fcn_expr]];
    if (fd.rec_sym == invalid) return false;
    if (self.rec_defs.items.len >= ir_common.max_rec_defs) return false;
    const t = self.tasks.items[ti];
    var cap: @import("general_ir_comp_ctx.zig").RecCap = .{};
    var cur_b = t.bind_limit;
    var hops: u16 = 0;
    while (cur_b != 0 and hops < 128) : (hops += 1) {
        const b = self.binds.items[cur_b - 1];
        cur_b = b.prev;
        if (b.sym == fd.sym or b.sym == fd.rec_sym or b.sym == ci.a[t.expr]) continue;
        if (b.kind != .slot and b.kind != .thunk and b.kind != .const_val) continue;
        if (!self.expr_refs_sym(fd.body, b.sym) and !self.expr_refs_sym(fd.set_expr, b.sym)) {
            continue;
        }
        var dup = false;
        for (cap.syms[0..cap.count]) |cs| {
            if (cs == b.sym) dup = true;
        }
        if (dup) continue;
        if (cap.count >= cap.syms.len) return false;
        cap.syms[cap.count] = b.sym;
        cap.count += 1;
    }
    const ridx: u16 = @intCast(self.rec_defs.items.len);
    try self.rec_defs.append(self.gpa, .{
        .kind = .rec_fcn,
        .arity = 1 + cap.count,
        .is_recursive = true,
        .primed = t.primed,
    });
    try self.rec_exprs.append(self.gpa, fcn_expr);
    try self.rec_caps.append(self.gpa, cap);
    const bbase: u32 = @intCast(self.binds.items.len);
    const head = (try self.push_bind(.{
        .sym = ci.a[t.expr],
        .kind = .rec_fcn,
        .prev = t.bind_limit,
        .slot = ridx,
    })) orelse return false;
    _ = self.tasks.pop();
    try self.push_task(.{ .kind = .pop_binds, .aux1 = bbase });
    if (is_action) {
        try self.push_at(.action, body_expr, false, head);
    } else {
        try self.push_expr_lazy(body_expr, t.primed, false, head);
    }
    return true;
}

pub fn compile_rec_set_extrema(self: *Compiler, ti: usize) error{OutOfMemory}!bool {
    _ = self;
    _ = ti;
    return false;
}

pub fn resolve_fold_combiner(self: *const Compiler, expr: ExprId) ?Op {
    const ci = self.ir();
    assert(expr < ci.tags.len);
    if (ci.tags[expr] != .op) return null;
    return switch (ci.op_of(expr)) {
        .add => .add,
        .sub => .sub,
        .mul => .mul,
        .cup => .set_cup,
        .cap => .set_cap,
        .set_diff => .set_diff,
        else => null,
    };
}

fn is_empty_cmp_sym(self: *const Compiler, cond: ExprId, s_sym: SymId) bool {
    const ci = self.ir();
    if (ci.tags[cond] != .op or ci.op_of(cond) != .eq) return false;
    const args = ci.ids_slice(ci.b[cond], ci.c[cond]);
    if (args.len != 2) return false;
    const l_s = ci.tags[args[0]] == .local_ref and ci.a[args[0]] == s_sym;
    const r_s = ci.tags[args[1]] == .local_ref and ci.a[args[1]] == s_sym;
    return (l_s and self.is_empty_set_lit(args[1])) or (r_s and self.is_empty_set_lit(args[0]));
}

fn is_diff_singleton(self: *const Compiler, expr: ExprId, s_sym: SymId, e_sym: SymId) bool {
    const ci = self.ir();
    if (ci.tags[expr] != .op or ci.op_of(expr) != .set_diff) return false;
    const args = ci.ids_slice(ci.b[expr], ci.c[expr]);
    if (args.len != 2) return false;
    if (ci.tags[args[0]] != .local_ref or ci.a[args[0]] != s_sym) return false;
    const el = self.singleton_elem(args[1]) orelse return false;
    return ci.tags[el] == .local_ref and ci.a[el] == e_sym;
}

fn is_rec_call_diff(
    self: *const Compiler,
    expr: ExprId,
    rec_sym: SymId,
    s_sym: SymId,
    e_sym: SymId,
) bool {
    const ci = self.ir();
    if (ci.tags[expr] != .fcn_apply or ci.c[expr] != 1) return false;
    if (ci.tags[ci.a[expr]] != .local_ref or ci.a[ci.a[expr]] != rec_sym) return false;
    const a0 = ci.ids_slice(ci.b[expr], ci.c[expr])[0];
    return is_diff_singleton(self, a0, s_sym, e_sym);
}

fn match_comb_expr(
    self: *const Compiler,
    comb: ExprId,
    bl: u16,
    rec_sym: SymId,
    s_sym: SymId,
    e_sym: SymId,
) ?struct { op: Op, acc_first: bool } {
    const ci = self.ir();
    var op_expr = comb;
    var a0: ExprId = invalid;
    var a1: ExprId = invalid;
    var p0: SymId = invalid;
    var p1: SymId = invalid;
    if (ci.tags[comb] == .op) {
        const args = ci.ids_slice(ci.b[comb], ci.c[comb]);
        if (args.len != 2) return null;
        a0 = args[0];
        a1 = args[1];
    } else if (ci.tags[comb] == .op_call and ci.c[comb] == 2) {
        const lb = self.lookup_bind(ci.a[comb], bl) orelse return null;
        if (lb.kind != .op_lambda) return null;
        const lam = lb.expr;
        if (ci.tags[lam] != .lambda or ci.b[lam] != 2) return null;
        const ps = ci.syms_slice(ci.a[lam], ci.b[lam]);
        p0 = ps[0];
        p1 = ps[1];
        op_expr = ci.c[lam];
        if (ci.tags[op_expr] != .op) return null;
        const largs = ci.ids_slice(ci.b[op_expr], ci.c[op_expr]);
        if (largs.len != 2) return null;
        const cargs = ci.ids_slice(ci.b[comb], ci.c[comb]);
        if (ci.tags[largs[0]] == .local_ref and ci.a[largs[0]] == p0 and
            ci.tags[largs[1]] == .local_ref and ci.a[largs[1]] == p1)
        {
            a0 = cargs[0];
            a1 = cargs[1];
        } else if (ci.tags[largs[0]] == .local_ref and ci.a[largs[0]] == p1 and
            ci.tags[largs[1]] == .local_ref and ci.a[largs[1]] == p0)
        {
            a0 = cargs[1];
            a1 = cargs[0];
        } else return null;
    } else return null;
    const vm_op = self.resolve_fold_combiner(op_expr) orelse return null;
    const e0 = ci.tags[a0] == .local_ref and ci.a[a0] == e_sym;
    const e1 = ci.tags[a1] == .local_ref and ci.a[a1] == e_sym;
    const r0 = is_rec_call_diff(self, a0, rec_sym, s_sym, e_sym);
    const r1 = is_rec_call_diff(self, a1, rec_sym, s_sym, e_sym);
    if (e0 and r1) return .{ .op = vm_op, .acc_first = false };
    if (r0 and e1) return .{ .op = vm_op, .acc_first = true };
    return null;
}

pub fn try_compile_rec_set_fold(self: *Compiler, ti: usize) error{OutOfMemory}!bool {
    const t = self.task_at(ti);
    const ci = self.ir();
    if (ci.tags[t.expr] != .let_bind) return false;
    const iter_sym = ci.a[t.expr];
    const fcn_expr = ci.b[t.expr];
    const body_expr = ci.c[t.expr];
    if (ci.tags[fcn_expr] != .fcn_def) return false;
    const fd = ci.fcn_defs[ci.a[fcn_expr]];
    if (fd.rec_sym == invalid) return false;
    if (ci.tags[fd.set_expr] != .op or ci.op_of(fd.set_expr) != .powerset or
        ci.c[fd.set_expr] != 1)
    {
        return false;
    }
    if (ci.tags[body_expr] != .fcn_apply or ci.c[body_expr] != 1) return false;
    if (ci.tags[ci.a[body_expr]] != .local_ref or ci.a[ci.a[body_expr]] != iter_sym) return false;
    const set_arg = ci.ids_slice(ci.b[body_expr], ci.c[body_expr])[0];
    if (ci.tags[fd.body] != .if_expr) return false;
    if (!is_empty_cmp_sym(self, ci.a[fd.body], fd.sym)) return false;
    const base_expr = ci.b[fd.body];
    const else_br = ci.c[fd.body];
    if (ci.tags[else_br] != .let_bind) return false;
    const e_sym = ci.a[else_br];
    const ch = ci.b[else_br];
    if (ci.tags[ch] != .choose) return false;
    if (ci.tags[ci.b[ch]] != .local_ref or ci.a[ci.b[ch]] != fd.sym) return false;
    if (ci.tags[ci.c[ch]] != .bool_lit or ci.a[ci.c[ch]] == 0) return false;
    const mc = match_comb_expr(self, ci.c[else_br], t.bind_limit, fd.rec_sym, fd.sym, e_sym) orelse
        return false;
    if (self.expr_refs_any_sym(base_expr, &.{ fd.sym, fd.rec_sym, e_sym })) return false;
    const cidx: u32 = @intCast(self.rf_ctxs.items.len);
    try self.rf_ctxs.append(self.gpa, .{
        .is_def_fold = false,
        .acc_first = mc.acc_first,
        .comb_op = mc.op,
        .set_expr = set_arg,
        .base_expr = base_expr,
        .item_expr = fd.set_expr,
        .call_bl = t.bind_limit,
        .primed = t.primed,
    });
    self.tasks.items[ti] = .{
        .kind = .rec_set_fold,
        .expr = t.expr,
        .primed = t.primed,
        .aux1 = cidx,
    };
    return true;
}

pub fn try_compile_rec_def_set_fold(self: *Compiler, ti: usize) error{OutOfMemory}!bool {
    _ = self;
    _ = ti;
    return false;
}

pub fn step_rec_set_fold(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const cidx: usize = t.aux1;
    assert(t.kind == .rec_set_fold);
    assert(cidx < self.rf_ctxs.items.len);
    const ctx = self.rf_ctxs.items[cidx];
    if (t.step == 0) {
        const saved = self.next_local;
        const s0 = self.alloc_locals(3) orelse return;
        self.rf_ctxs.items[cidx].saved_local = saved;
        self.rf_ctxs.items[cidx].slot0 = s0;
        self.tasks.items[ti].step = 1;
        try self.push_expr_lazy(ctx.set_expr, ctx.primed, false, ctx.call_bl);
        return;
    }
    const flag_slot = ctx.slot0;
    const acc_slot = ctx.slot0 + 1;
    const elem_slot = ctx.slot0 + 2;
    if (t.step == 1) {
        _ = try self.emit_loc(.store_local, acc_slot, t.expr);
        _ = try self.emit_loc(.load_local, acc_slot, t.expr);
        self.tasks.items[ti].step = 2;
        try self.push_expr_lazy(ctx.item_expr, ctx.primed, false, ctx.call_bl);
        return;
    }
    if (t.step == 2) {
        _ = try self.emit(.{ .op = .check_in_set }, t.expr);
        _ = try self.emit_loc(.load_local, acc_slot, t.expr);
        _ = try self.emit(.{ .op = .check_set }, t.expr);
        const ipc = try self.emit(.{ .op = .seq_iter_push, .flags = 5, .a = elem_slot }, t.expr);
        const c_true = (try self.intern_const(@import("value.zig").true_id)) orelse return;
        const c_false = (try self.intern_const(@import("value.zig").false_id)) orelse return;
        _ = try self.emit(.{ .op = .load_const, .a = c_true }, t.expr);
        const j_base = try self.emit(.{ .op = .jmp }, t.expr);
        self.code.items[ipc].b = self.rel_pc();
        _ = try self.emit(.{ .op = .load_const, .a = c_false }, t.expr);
        self.code.items[j_base].a = self.rel_pc();
        _ = try self.emit(.{ .op = .store_local, .a = flag_slot }, t.expr);
        self.tasks.items[ti].step = 3;
        try self.push_expr_lazy(ctx.base_expr, ctx.primed, false, ctx.call_bl);
        return;
    }
    _ = try self.emit_loc(.store_local, acc_slot, t.expr);
    _ = try self.emit_loc(.load_local, flag_slot, t.expr);
    const j_done = try self.emit_op(.jmp_false, t.expr);
    const loop_pc = self.rel_pc();
    _ = try self.emit_loc(.load_local, if (ctx.acc_first) acc_slot else elem_slot, t.expr);
    _ = try self.emit_loc(.load_local, if (ctx.acc_first) elem_slot else acc_slot, t.expr);
    _ = try self.emit(.{ .op = ctx.comb_op, .a = 2 }, t.expr);
    _ = try self.emit_loc(.store_local, acc_slot, t.expr);
    _ = try self.emit_loc(.iter_next, loop_pc, t.expr);
    self.patch_a(j_done);
    _ = try self.emit_loc(.load_local, acc_slot, t.expr);
    self.pop_ctx_task(&self.rf_ctxs, cidx, ctx.saved_local);
}

comptime {
    _ = SymId;
    _ = invalid_pc;
}
