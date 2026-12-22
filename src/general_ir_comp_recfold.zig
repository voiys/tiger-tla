//! CoreIR recursive function LET lowering and set-peel fold/extrema helpers.
//! Zero imports of `ast.zig` or `eval.zig`.
const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const ir_common = @import("general_ir_common.zig");
const ir_comp = @import("general_ir_comp.zig");
const ir_comp_ctx = @import("general_ir_comp_ctx.zig");
const ir_types = @import("general_ir_types.zig");
const stdlib = @import("stdlib.zig");

const Compiler = ir_comp.Compiler;
const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;
const Op = ir_types.Op;
const RecSetFoldCtx = ir_comp_ctx.RecSetFoldCtx;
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

fn match_rec_extrema_body(
    self: *const Compiler,
    expr: ExprId,
    rec_sym: SymId,
    s_sym: SymId,
    e_sym: SymId,
) ?Op {
    const ci = self.ir();
    if (ci.tags[expr] != .if_expr) return null;
    const cond = ci.a[expr];
    const tbr = ci.b[expr];
    const fbr = ci.c[expr];
    if (ci.tags[cond] != .op) return null;
    const op = ci.op_of(cond);
    const cmp: Op = switch (op) {
        .gt => .gt,
        .ge => .ge,
        .lt => .lt,
        .le => .le,
        else => return null,
    };
    const args = ci.ids_slice(ci.b[cond], ci.c[cond]);
    if (args.len != 2) return null;
    const e0 = ci.tags[args[0]] == .local_ref and ci.a[args[0]] == e_sym;
    const e1 = ci.tags[args[1]] == .local_ref and ci.a[args[1]] == e_sym;
    const r0 = is_rec_call_diff(self, args[0], rec_sym, s_sym, e_sym);
    const r1 = is_rec_call_diff(self, args[1], rec_sym, s_sym, e_sym);
    const t_is_e = ci.tags[tbr] == .local_ref and ci.a[tbr] == e_sym;
    const f_is_e = ci.tags[fbr] == .local_ref and ci.a[fbr] == e_sym;
    const t_is_r = is_rec_call_diff(self, tbr, rec_sym, s_sym, e_sym);
    const f_is_r = is_rec_call_diff(self, fbr, rec_sym, s_sym, e_sym);
    if (e0 and r1 and t_is_e and f_is_r) return cmp;
    if (r0 and e1 and t_is_r and f_is_e) return cmp;
    if (e0 and r1 and t_is_r and f_is_e) return switch (cmp) {
        .gt => .le,
        .ge => .lt,
        .lt => .ge,
        .le => .gt,
        else => unreachable,
    };
    return null;
}

const RecPowersetShell = struct {
    set_arg: ExprId,
    base_expr: ExprId,
    item_expr: ExprId,
    rec_sym: SymId,
    s_sym: SymId,
    e_sym: SymId,
    comb_expr: ExprId,
};

fn match_rec_powerset_shell(self: *const Compiler, expr: ExprId) ?RecPowersetShell {
    const ci = self.ir();
    if (ci.tags[expr] != .let_bind) return null;
    const iter_sym = ci.a[expr];
    const fcn_expr = ci.b[expr];
    const body_expr = ci.c[expr];
    if (ci.tags[fcn_expr] != .fcn_def) return null;
    const fd = ci.fcn_defs[ci.a[fcn_expr]];
    if (fd.rec_sym == invalid) return null;
    if (ci.tags[fd.set_expr] != .op or ci.op_of(fd.set_expr) != .powerset or
        ci.c[fd.set_expr] != 1) return null;
    if (ci.tags[body_expr] != .fcn_apply or ci.c[body_expr] != 1) return null;
    if (ci.tags[ci.a[body_expr]] != .local_ref or ci.a[ci.a[body_expr]] != iter_sym) return null;
    if (ci.tags[fd.body] != .if_expr) return null;
    if (!is_empty_cmp_sym(self, ci.a[fd.body], fd.sym)) return null;
    const else_br = ci.c[fd.body];
    if (ci.tags[else_br] != .let_bind) return null;
    const ch = ci.b[else_br];
    if (ci.tags[ch] != .choose) return null;
    if (ci.tags[ci.b[ch]] != .local_ref or ci.a[ci.b[ch]] != fd.sym) return null;
    if (ci.tags[ci.c[ch]] != .bool_lit or ci.a[ci.c[ch]] == 0) return null;
    const base_expr = ci.b[fd.body];
    const e_sym = ci.a[else_br];
    if (self.expr_refs_any_sym(base_expr, &.{ fd.sym, fd.rec_sym, e_sym })) return null;
    return .{
        .set_arg = ci.ids_slice(ci.b[body_expr], ci.c[body_expr])[0],
        .base_expr = base_expr,
        .item_expr = fd.set_expr,
        .rec_sym = fd.rec_sym,
        .s_sym = fd.sym,
        .e_sym = e_sym,
        .comb_expr = ci.c[else_br],
    };
}

pub fn compile_rec_set_extrema(self: *Compiler, ti: usize) error{OutOfMemory}!bool {
    const t = self.task_at(ti);
    const sh = match_rec_powerset_shell(self, t.expr) orelse return false;
    const cmp_op = match_rec_extrema_body(self, sh.comb_expr, sh.rec_sym, sh.s_sym, sh.e_sym) orelse
        return false;
    const cidx: u32 = @intCast(self.rf_ctxs.items.len);
    try self.rf_ctxs.append(self.gpa, .{
        .is_def_fold = true,
        .acc_first = false,
        .comb_op = cmp_op,
        .set_expr = sh.set_arg,
        .base_expr = sh.base_expr,
        .item_expr = sh.item_expr,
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

fn is_rec_call_diff_ex(
    self: *const Compiler,
    expr: ExprId,
    rec_sym: SymId,
    s_sym: SymId,
    e_sym: SymId,
    is_op_call: bool,
) bool {
    const ci = self.ir();
    if (is_op_call) {
        if (ci.tags[expr] != .op_call or ci.c[expr] != 1) return false;
        if (ci.a[expr] != rec_sym) return false;
    } else {
        if (ci.tags[expr] != .fcn_apply or ci.c[expr] != 1) return false;
        if (ci.tags[ci.a[expr]] != .local_ref or ci.a[ci.a[expr]] != rec_sym) return false;
    }
    const a0 = ci.ids_slice(ci.b[expr], ci.c[expr])[0];
    return is_diff_singleton(self, a0, s_sym, e_sym);
}

fn is_rec_call_diff(
    self: *const Compiler,
    expr: ExprId,
    rec_sym: SymId,
    s_sym: SymId,
    e_sym: SymId,
) bool {
    return is_rec_call_diff_ex(self, expr, rec_sym, s_sym, e_sym, false);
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
    const sh = match_rec_powerset_shell(self, t.expr) orelse return false;
    const mc = match_comb_expr(
        self,
        sh.comb_expr,
        t.bind_limit,
        sh.rec_sym,
        sh.s_sym,
        sh.e_sym,
    ) orelse return false;
    const cidx: u32 = @intCast(self.rf_ctxs.items.len);
    try self.rf_ctxs.append(self.gpa, .{
        .is_def_fold = false,
        .acc_first = mc.acc_first,
        .comb_op = mc.op,
        .set_expr = sh.set_arg,
        .base_expr = sh.base_expr,
        .item_expr = sh.item_expr,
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

const FoldComb = struct {
    is_builtin: bool = false,
    op: Op = .add,
    builtin: stdlib.Fn = .plus,
};

fn resolve_any_comb(self: *const Compiler, expr: ExprId) ?FoldComb {
    const ci = self.ir();
    assert(expr < ci.tags.len);
    if (self.resolve_fold_combiner(expr)) |op| return .{ .op = op };
    if (ci.tags[expr] == .builtin_call and ci.c[expr] == 2) {
        const bi = ci.a[expr];
        if (bi < stdlib.table.len and stdlib.table[bi].info.kind == .pure) {
            return .{ .is_builtin = true, .builtin = stdlib.table[bi].info.id };
        }
    }
    return null;
}

fn match_rec_def_call_diff(
    self: *const Compiler,
    expr: ExprId,
    rec_sym: SymId,
    params: []const SymId,
    set_idx: usize,
    e_sym: SymId,
) bool {
    const ci = self.ir();
    if (ci.tags[expr] != .op_call or ci.a[expr] != rec_sym) return false;
    const args = ci.ids_slice(ci.b[expr], ci.c[expr]);
    if (args.len != params.len) return false;
    for (params, args, 0..) |p, a, k| {
        if (k == set_idx) {
            if (!is_diff_singleton(self, a, p, e_sym)) return false;
        } else {
            if (ci.tags[a] != .local_ref or ci.a[a] != p) return false;
        }
    }
    return true;
}

fn install_rec_def_fold(
    self: *Compiler,
    ti: usize,
    t: ir_comp_ctx.Task,
    params: []const SymId,
    cargs: []const ExprId,
    set_idx: usize,
    base_expr: ExprId,
    item_expr: ExprId,
    e_sym: SymId,
    fc: FoldComb,
    acc_first: bool,
) error{OutOfMemory}!bool {
    const saved = self.next_local;
    const s0 = self.alloc_locals(4) orelse return false;
    const bbase: u32 = @intCast(self.binds.items.len);
    var head: u16 = 0;
    for (params, cargs, 0..) |p, a, k| {
        if (k == set_idx) continue;
        head = (try self.push_bind(.{
            .sym = p,
            .kind = .thunk,
            .prev = head,
            .expr = a,
            .bind_base = t.bind_limit,
        })) orelse {
            self.binds.shrinkRetainingCapacity(bbase);
            self.release_locals(saved);
            return false;
        };
    }
    const cidx: u32 = @intCast(self.rf_ctxs.items.len);
    try self.rf_ctxs.append(self.gpa, .{
        .is_def_fold = true,
        .acc_first = acc_first,
        .comb_is_builtin = fc.is_builtin,
        .comb_op = fc.op,
        .comb_builtin = fc.builtin,
        .set_expr = cargs[set_idx],
        .base_expr = base_expr,
        .item_expr = item_expr,
        .x_sym = e_sym,
        .p_sym = invalid,
        .call_bl = t.bind_limit,
        .primed = t.primed,
        .saved_local = saved,
        .slot0 = s0,
        .bind_base = bbase,
        .param_head = head,
    });
    self.inline_depth += 1;
    self.tasks.items[ti] = .{
        .kind = .rec_set_fold,
        .expr = t.expr,
        .primed = t.primed,
        .aux1 = cidx,
    };
    return true;
}

const MatchedDefFold = struct {
    set_idx: usize,
    set_ref_expr: ExprId,
    base_expr: ExprId,
    item_expr: ExprId,
    e_sym: SymId,
    fc: FoldComb,
    acc_first: bool,
};

fn match_rec_def_fold_body(
    self: *const Compiler,
    def_idx: u32,
    rec_sym: SymId,
) ?MatchedDefFold {
    const ci = self.ir();
    const def = self.def_of(def_idx);
    const params = self.def_params(def_idx);
    if (!def.is_recursive or def.impure or params.len == 0 or params.len > 8) return null;
    if (ci.tags[def.body] != .if_expr) return null;
    var set_idx: usize = params.len;
    for (params, 0..) |p, k| {
        if (is_empty_cmp_sym(self, ci.a[def.body], p)) {
            set_idx = k;
            break;
        }
    }
    if (set_idx == params.len) return null;
    const s_sym = params[set_idx];
    const base_expr = ci.b[def.body];
    const else_br = ci.c[def.body];
    if (ci.tags[else_br] != .let_bind) return null;
    const e_sym = ci.a[else_br];
    const ch = ci.b[else_br];
    if (ci.tags[ch] != .choose) return null;
    if (ci.tags[ci.b[ch]] != .local_ref or ci.a[ci.b[ch]] != s_sym) return null;
    if (ci.tags[ci.c[ch]] != .bool_lit or ci.a[ci.c[ch]] == 0) return null;
    const comb = ci.c[else_br];
    const fc = resolve_any_comb(self, comb) orelse return null;
    const args = ci.ids_slice(ci.b[comb], ci.c[comb]);
    if (args.len != 2) return null;
    const r0 = match_rec_def_call_diff(self, args[0], rec_sym, params, set_idx, e_sym);
    const r1 = match_rec_def_call_diff(self, args[1], rec_sym, params, set_idx, e_sym);
    const item_expr, const acc_first = if (r1 and !r0)
        .{ args[0], false }
    else if (r0 and !r1)
        .{ args[1], true }
    else
        return null;
    if (self.expr_refs_any_sym(item_expr, &.{ s_sym, rec_sym })) return null;
    if (self.expr_refs_any_sym(base_expr, &.{ s_sym, rec_sym, e_sym })) return null;
    return .{
        .set_idx = set_idx,
        .set_ref_expr = ci.b[ch],
        .base_expr = base_expr,
        .item_expr = item_expr,
        .e_sym = e_sym,
        .fc = fc,
        .acc_first = acc_first,
    };
}

pub fn try_compile_rec_body_set_fold(
    self: *Compiler,
    def_idx: u32,
    param_head: u16,
) error{OutOfMemory}!bool {
    assert(def_idx < self.model.defs.len);
    if (self.inline_depth >= ir_common.max_inline_depth) return false;
    const def = self.def_of(def_idx);
    const m = match_rec_def_fold_body(self, def_idx, def.sym) orelse return false;
    const saved = self.next_local;
    const s0 = self.alloc_locals(4) orelse return false;
    const cidx: u32 = @intCast(self.rf_ctxs.items.len);
    try self.rf_ctxs.append(self.gpa, .{
        .is_def_fold = true,
        .acc_first = m.acc_first,
        .comb_is_builtin = m.fc.is_builtin,
        .comb_op = m.fc.op,
        .comb_builtin = m.fc.builtin,
        .set_expr = m.set_ref_expr,
        .base_expr = m.base_expr,
        .item_expr = m.item_expr,
        .x_sym = m.e_sym,
        .p_sym = invalid,
        .call_bl = param_head,
        .primed = false,
        .saved_local = saved,
        .slot0 = s0,
        .bind_base = @intCast(self.binds.items.len),
        .param_head = param_head,
    });
    self.inline_depth += 1;
    try self.push_task(.{ .kind = .rec_set_fold, .expr = def.body, .primed = false, .aux1 = cidx });
    return true;
}

pub fn try_compile_rec_def_set_fold(self: *Compiler, ti: usize) error{OutOfMemory}!bool {
    const t = self.task_at(ti);
    const ci = self.ir();
    if (ci.tags[t.expr] != .op_call) return false;
    if (t.primed or self.inline_depth >= ir_common.max_inline_depth) return false;
    const rec_sym = ci.a[t.expr];
    const sinfo = ci.syms[rec_sym];
    if (sinfo.def_idx == invalid or sinfo.def_idx >= self.model.defs.len) return false;
    const params = self.def_params(sinfo.def_idx);
    const cargs = ci.ids_slice(ci.b[t.expr], ci.c[t.expr]);
    if (params.len == 0 or params.len > 4 or params.len != cargs.len) return false;
    const m = match_rec_def_fold_body(self, sinfo.def_idx, rec_sym) orelse return false;
    return install_rec_def_fold(
        self,
        ti,
        t,
        params,
        cargs,
        m.set_idx,
        m.base_expr,
        m.item_expr,
        m.e_sym,
        m.fc,
        m.acc_first,
    );
}

fn emit_rec_fold_comb(self: *Compiler, ctx: RecSetFoldCtx, span: ExprId) error{OutOfMemory}!void {
    if (ctx.comb_is_builtin) {
        _ = try self.emit_ab(.call_builtin, @backingInt(ctx.comb_builtin), 2, span);
    } else {
        _ = try self.emit(.{ .op = ctx.comb_op, .a = 2 }, span);
    }
}

fn step_rec_def_fold(
    self: *Compiler,
    ti: usize,
    cidx: usize,
    ctx: RecSetFoldCtx,
    expr: ExprId,
) error{OutOfMemory}!void {
    const t = self.tasks.items[ti];
    const vec_slot = ctx.slot0;
    const acc_slot = ctx.slot0 + 1;
    const elem_slot = ctx.slot0 + 2;
    const x_slot = ctx.slot0 + 3;
    if (t.step == 0) {
        self.tasks.items[ti].step = 1;
        try self.push_expr_lazy(ctx.set_expr, ctx.primed, false, ctx.call_bl);
        return;
    }
    if (t.step == 1) {
        _ = try self.emit(.{ .op = .check_set }, expr);
        _ = try self.emit(.{ .op = .build_begin, .flags = 3 }, expr);
        const ipc = try self.emit(.{ .op = .iter_push, .flags = 0, .a = x_slot }, expr);
        const loop_pc = self.rel_pc();
        const xb: u32 = @intCast(self.binds.items.len);
        const xhead = (try self.bind_slot(ctx.x_sym, ctx.param_head, x_slot)) orelse return;
        self.rf_ctxs.items[cidx].ipc = ipc;
        self.rf_ctxs.items[cidx].loop_pc = loop_pc;
        self.rf_ctxs.items[cidx].x_bind_base = xb;
        self.tasks.items[ti].step = 2;
        try self.push_expr_lazy(ctx.item_expr, ctx.primed, false, xhead);
        return;
    }
    if (t.step == 2) {
        self.binds.shrinkRetainingCapacity(ctx.x_bind_base);
        _ = try self.emit(.{ .op = .build_push_val }, expr);
        _ = try self.emit(.{ .op = .iter_next, .a = ctx.loop_pc }, expr);
        self.code.items[ctx.ipc].b = self.rel_pc();
        _ = try self.emit(.{ .op = .build_end }, expr);
        _ = try self.emit(.{ .op = .store_local, .a = vec_slot }, expr);
        self.tasks.items[ti].step = 3;
        try self.push_expr_lazy(ctx.base_expr, ctx.primed, false, ctx.param_head);
        return;
    }
    self.binds.shrinkRetainingCapacity(ctx.bind_base);
    self.inline_depth -= 1;
    _ = try self.emit_loc(.store_local, acc_slot, expr);
    _ = try self.emit_loc(.load_local, vec_slot, expr);
    const sipc = try self.emit(.{ .op = .seq_iter_push, .flags = 1, .a = elem_slot }, expr);
    const comb_pc = self.rel_pc();
    _ = try self.emit_loc(.load_local, if (ctx.acc_first) acc_slot else elem_slot, expr);
    _ = try self.emit_loc(.load_local, if (ctx.acc_first) elem_slot else acc_slot, expr);
    try emit_rec_fold_comb(self, ctx, expr);
    _ = try self.emit_loc(.store_local, acc_slot, expr);
    _ = try self.emit_loc(.iter_next, comb_pc, expr);
    self.code.items[sipc].b = self.rel_pc();
    _ = try self.emit_loc(.load_local, acc_slot, expr);
    self.pop_ctx_task(&self.rf_ctxs, cidx, ctx.saved_local);
}

fn start_rf_locals(
    self: *Compiler,
    ti: usize,
    cidx: usize,
    ctx: RecSetFoldCtx,
    n_locals: u16,
) error{OutOfMemory}!bool {
    const saved = self.next_local;
    const s0 = self.alloc_locals(n_locals) orelse return false;
    self.rf_ctxs.items[cidx].saved_local = saved;
    self.rf_ctxs.items[cidx].slot0 = s0;
    self.tasks.items[ti].step = 1;
    try self.push_expr_lazy(ctx.set_expr, ctx.primed, false, ctx.call_bl);
    return true;
}

fn step_rec_extrema_fold(
    self: *Compiler,
    ti: usize,
    cidx: usize,
    ctx: RecSetFoldCtx,
    expr: ExprId,
) error{OutOfMemory}!void {
    if (ctx.x_sym != invalid) return step_rec_def_fold(self, ti, cidx, ctx, expr);
    const t = self.tasks.items[ti];
    if (t.step == 0) {
        _ = try start_rf_locals(self, ti, cidx, ctx, 2);
        return;
    }
    const acc_slot = ctx.slot0;
    const elem_slot = ctx.slot0 + 1;
    if (t.step == 1) {
        _ = try self.emit_loc(.store_local, acc_slot, expr);
        _ = try self.emit_loc(.load_local, acc_slot, expr);
        self.tasks.items[ti].step = 2;
        try self.push_expr_lazy(ctx.item_expr, ctx.primed, false, ctx.call_bl);
        return;
    }
    if (t.step == 2) {
        _ = try self.emit(.{ .op = .check_in_set }, expr);
        _ = try self.emit_loc(.load_local, acc_slot, expr);
        self.tasks.items[ti].step = 3;
        try self.push_expr_lazy(ctx.base_expr, ctx.primed, false, ctx.call_bl);
        return;
    }
    _ = try self.emit_loc(.store_local, acc_slot, expr);
    _ = try self.emit(.{ .op = .check_set }, expr);
    const ipc = try self.emit(.{ .op = .iter_push, .flags = 0, .a = elem_slot }, expr);
    const loop_pc = self.rel_pc();
    _ = try self.emit_loc(.load_local, elem_slot, expr);
    _ = try self.emit_loc(.load_local, acc_slot, expr);
    _ = try self.emit(.{ .op = ctx.comb_op }, expr);
    const jskip = try self.emit_op(.jmp_false, expr);
    _ = try self.emit_loc(.load_local, elem_slot, expr);
    _ = try self.emit_loc(.store_local, acc_slot, expr);
    self.patch_a(jskip);
    _ = try self.emit_loc(.iter_next, loop_pc, expr);
    self.patch_b(ipc);
    _ = try self.emit_loc(.load_local, acc_slot, expr);
    self.pop_ctx_task(&self.rf_ctxs, cidx, ctx.saved_local);
}

fn emit_set_fold_nonempty(
    self: *Compiler,
    elem_slot: u16,
    flag_slot: u16,
    expr: ExprId,
) error{OutOfMemory}!void {
    _ = try self.emit(.{ .op = .check_set }, expr);
    const ipc = try self.emit(.{ .op = .seq_iter_push, .flags = 5, .a = elem_slot }, expr);
    const c_true = (try self.intern_const(@import("value.zig").true_id)) orelse return;
    const c_false = (try self.intern_const(@import("value.zig").false_id)) orelse return;
    _ = try self.emit(.{ .op = .load_const, .a = c_true }, expr);
    const j_base = try self.emit(.{ .op = .jmp }, expr);
    self.code.items[ipc].b = self.rel_pc();
    _ = try self.emit(.{ .op = .load_const, .a = c_false }, expr);
    self.code.items[j_base].a = self.rel_pc();
    _ = try self.emit(.{ .op = .store_local, .a = flag_slot }, expr);
}

pub fn step_rec_set_fold(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const cidx: usize = t.aux1;
    assert(t.kind == .rec_set_fold);
    assert(cidx < self.rf_ctxs.items.len);
    const ctx = self.rf_ctxs.items[cidx];
    if (ctx.is_def_fold) return step_rec_extrema_fold(self, ti, cidx, ctx, t.expr);
    if (t.step == 0) {
        _ = try start_rf_locals(self, ti, cidx, ctx, 3);
        return;
    }
    const flag_slot = ctx.slot0;
    const acc_slot = ctx.slot0 + 1;
    const elem_slot = ctx.slot0 + 2;
    if (t.step == 1) {
        if (ctx.item_expr == invalid) {
            try emit_set_fold_nonempty(self, elem_slot, flag_slot, t.expr);
            self.tasks.items[ti].step = 3;
            try self.push_expr_lazy(ctx.base_expr, ctx.primed, false, ctx.call_bl);
            return;
        }
        _ = try self.emit_loc(.store_local, acc_slot, t.expr);
        _ = try self.emit_loc(.load_local, acc_slot, t.expr);
        self.tasks.items[ti].step = 2;
        try self.push_expr_lazy(ctx.item_expr, ctx.primed, false, ctx.call_bl);
        return;
    }
    if (t.step == 2) {
        _ = try self.emit(.{ .op = .check_in_set }, t.expr);
        _ = try self.emit_loc(.load_local, acc_slot, t.expr);
        try emit_set_fold_nonempty(self, elem_slot, flag_slot, t.expr);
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
