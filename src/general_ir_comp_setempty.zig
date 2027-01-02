//! CoreIR empty-set tests, eq_nxt_var_except1, eq_fcn_except1, and binary/small set membership.
//! Zero imports of `ast.zig` or `eval.zig`.
const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const ir_comp = @import("general_ir_comp.zig");
const ir_comp_ctx = @import("general_ir_comp_ctx.zig");
const ir_comp_infilter = @import("general_ir_comp_infilter.zig");
const ir_types = @import("general_ir_types.zig");

const Compiler = ir_comp.Compiler;
const ExprId = core_ir.ExprId;
const CoreOp = core_ir.CoreOp;
const Op = ir_types.Op;
const invalid = core_ir.invalid_id;

pub fn try_compile_eq_nxt_var_except1(
    self: *Compiler,
    ti: usize,
    lhs: ExprId,
    rhs: ExprId,
) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    if (self.is_action_unit or !self.allow_nxt_reads) return false;
    const t = self.tasks.items[ti];
    const m = self.match_except1_rhs(lhs, rhs) orelse
        self.match_except1_rhs(rhs, lhs) orelse return false;
    _ = self.tasks.pop();
    try self.push_task(.{
        .kind = .emit_eq_nxt_var_except1,
        .expr = t.expr,
        .slot = m.vi,
        .aux1 = m.mode,
    });
    try self.push_child(t, .{ .kind = .expr, .expr = m.rhs, .primed = false });
    try self.push_child(t, .{ .kind = .expr, .expr = m.key, .primed = false });
    return true;
}

pub fn try_compile_eq_fcn_except1(
    self: *Compiler,
    ti: usize,
    lhs: ExprId,
    rhs0: ExprId,
) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(ti < self.tasks.items.len);
    if (self.is_action_unit) return false;
    const rhs = self.unwrap_pure_expr(rhs0);
    if (ci.tags[rhs] != .except_one) return false;
    const es = ci.except_steps[ci.a[rhs]];
    if (es.is_field) return false;
    const m = self.match_single_except1(rhs) orelse return false;
    const t = self.tasks.items[ti];
    _ = self.tasks.pop();
    try self.push_task(.{ .kind = .emit_eq_fcn_except1, .expr = t.expr, .aux1 = m.mode });
    try self.push_child(t, .{ .kind = .expr, .expr = m.rhs, .primed = false });
    try self.push_child(t, .{ .kind = .expr, .expr = m.key, .primed = false });
    try self.push_child(t, .{ .kind = .expr, .expr = es.base, .primed = false });
    try self.push_child(t, .{ .kind = .expr, .expr = lhs, .primed = false });
    return true;
}

fn set_scalar_elem_kind(ci: *const core_ir.CoreIr, expr0: ExprId) ?u8 {
    assert(expr0 < ci.tags.len);
    assert(ci.doms.nodes.items.len >= 4);
    var cur = expr0;
    var hops: u8 = 0;
    while (hops < 8 and ci.tags[cur] == .set_filter) : (hops += 1) cur = ci.b[cur];
    const d = ci.meta[cur].dom;
    const doms = &ci.doms;
    const n = doms.nodes.items[d];
    if (n.kind != .fin_set or n.a == invalid or n.a >= doms.nodes.items.len) return null;
    return switch (doms.nodes.items[n.a].kind) {
        .boolean => 1,
        .int_range, .int_any => 2,
        .str_enum => 3,
        else => null,
    };
}

fn cup_doms_compatible(ci: *const core_ir.CoreIr, a: ExprId, b: ExprId) bool {
    assert(a < ci.meta.len);
    assert(b < ci.meta.len);
    const ka = set_scalar_elem_kind(ci, a) orelse return false;
    const kb = set_scalar_elem_kind(ci, b) orelse return false;
    return ka == kb;
}

const BigUnionArg = struct {
    base: ExprId,
    excl: ExprId = invalid,
};

fn match_big_union_arg(self: *const Compiler, expr0: ExprId) ?BigUnionArg {
    const ci = self.ir();
    assert(expr0 < ci.tags.len);
    assert(ci.tags.len == ci.meta.len);
    if (self.const_fold_candidate(expr0)) return null;
    const expr = self.unwrap_pure_expr(expr0);
    if (ci.tags[expr] != .op or ci.op_of(expr) != .big_union) return null;
    if (self.const_fold_candidate(expr)) return null;
    const mi = self.analyze_mask(expr, self.allow_nxt_reads);
    if (mi.closed and mi.read_cur == 0 and mi.read_nxt == 0) return null;
    const uargs = ci.ids_slice(ci.b[expr], ci.c[expr]);
    if (uargs.len != 1) return null;
    const s = self.unwrap_pure_expr(uargs[0]);
    if (ci.tags[s] == .op and ci.op_of(s) == .powerset) return null;
    if (ci.tags[s] == .op and ci.op_of(s) == .set_diff) {
        const dargs = ci.ids_slice(ci.b[s], ci.c[s]);
        if (dargs.len == 2) {
            if (self.singleton_elem(dargs[1])) |excl| {
                return .{ .base = dargs[0], .excl = excl };
            }
        }
    }
    return .{ .base = uargs[0] };
}

fn install_union_check(
    self: *Compiler,
    ti: usize,
    ctx: ir_comp_ctx.UnionCheckCtx,
) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    assert(ctx.base_expr < self.ir().tags.len);
    const t = self.tasks.items[ti];
    const cidx: u32 = @intCast(self.uc_ctxs.items.len);
    try self.uc_ctxs.append(self.gpa, ctx);
    self.tasks.items[ti] = .{
        .kind = .union_check,
        .expr = t.expr,
        .primed = t.primed,
        .bind_limit = t.bind_limit,
        .aux1 = cidx,
    };
    return true;
}

pub fn try_compile_in_union(
    self: *Compiler,
    ti: usize,
    negate: bool,
    elem_expr: ExprId,
    set_expr0: ExprId,
) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    assert(elem_expr < self.ir().tags.len);
    const u = match_big_union_arg(self, set_expr0) orelse return false;
    return install_union_check(self, ti, .{
        .is_cap = false,
        .want_eq = negate,
        .union_first = false,
        .lhs_expr = elem_expr,
        .base_expr = u.base,
        .excl_expr = u.excl,
    });
}

pub fn try_compile_set_empty_op(
    self: *Compiler,
    ti: usize,
    op: CoreOp,
    args: []const ExprId,
    want_eq: bool,
) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    if (args.len != 2) return false;
    const t = self.tasks.items[ti];
    if (op == .cap) {
        if (match_big_union_arg(self, args[1])) |u| {
            return install_union_check(self, ti, .{
                .is_cap = true,
                .want_eq = want_eq,
                .union_first = false,
                .lhs_expr = args[0],
                .base_expr = u.base,
                .excl_expr = u.excl,
            });
        }
        if (match_big_union_arg(self, args[0])) |u| {
            if (!self.ir().meta[args[1]].flags.may_error) {
                return install_union_check(self, ti, .{
                    .is_cap = true,
                    .want_eq = want_eq,
                    .union_first = true,
                    .lhs_expr = args[1],
                    .base_expr = u.base,
                    .excl_expr = u.excl,
                });
            }
        }
        self.tasks.items[ti] = .{
            .kind = .set_empty_cap,
            .expr = t.expr,
            .primed = t.primed,
            .bind_limit = t.bind_limit,
            .aux1 = @intFromBool(!want_eq),
            .aux2 = args[0],
            .aux3 = args[1],
        };
        return true;
    }
    if (op == .cup and cup_doms_compatible(self.ir(), args[0], args[1])) {
        self.tasks.items[ti] = .{
            .kind = .set_empty_cup,
            .expr = t.expr,
            .primed = t.primed,
            .bind_limit = t.bind_limit,
            .aux1 = @intFromBool(want_eq),
            .aux2 = args[0],
            .aux3 = args[1],
        };
        return true;
    }
    return false;
}

fn unwrap_nonrec_def0(self: *const Compiler, expr0: ExprId) ExprId {
    const ci = self.ir();
    const expr = self.unwrap_pure_expr(expr0);
    if (ci.tags[expr] != .op_call or ci.c[expr] != 0) return expr;
    const sinfo = ci.syms[ci.a[expr]];
    if (sinfo.def_idx == invalid or sinfo.def_idx >= self.model.defs.len) return expr;
    const def = self.def_of(sinfo.def_idx);
    if (def.is_recursive or def.params.len != 0) return expr;
    return self.unwrap_pure_expr(def.body);
}

fn try_match_set_empty_fcn_apply(
    self: *Compiler,
    ti: usize,
    set_arg: ExprId,
    want_eq: bool,
) bool {
    const ci = self.ir();
    if (ci.tags[set_arg] != .fcn_apply or ci.c[set_arg] != 1) return false;
    const fcn = unwrap_nonrec_def0(self, ci.a[set_arg]);
    if (ci.tags[fcn] != .fcn_def) return false;
    const fd = ci.fcn_defs[ci.a[fcn]];
    const fbody = self.unwrap_pure_expr(fd.body);
    if (fd.rec_sym != invalid and self.expr_refs_sym(fbody, fd.rec_sym)) return false;
    if (ci.tags[fbody] != .set_filter) return false;
    const t = self.tasks.items[ti];
    const arg_e = ci.ids_slice(ci.b[set_arg], ci.c[set_arg])[0];
    self.tasks.items[ti] = .{
        .kind = .set_empty_cmp,
        .expr = fbody,
        .primed = t.primed,
        .bind_limit = t.bind_limit,
        .aux1 = @intFromBool(want_eq) | (ci.a[fcn] << 1),
        .aux4 = arg_e,
    };
    return true;
}

pub fn try_compile_set_empty_cmp(
    self: *Compiler,
    ti: usize,
    want_eq: bool,
    lhs: ExprId,
    rhs: ExprId,
) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(ti < self.tasks.items.len);
    assert(lhs < ci.tags.len);
    assert(rhs < ci.tags.len);
    const set_arg0 = if (self.is_empty_set_lit(rhs))
        lhs
    else if (self.is_empty_set_lit(lhs))
        rhs
    else
        return false;
    const t = self.tasks.items[ti];
    if (ir_comp_infilter.resolve_set_filter_thunk(self, set_arg0, t.bind_limit, false)) |tf| {
        self.tasks.items[ti] = .{
            .kind = .set_empty_cmp,
            .expr = tf.sf,
            .primed = t.primed,
            .bind_limit = tf.bl,
            .aux1 = @intFromBool(want_eq),
            .aux4 = invalid,
        };
        return true;
    }
    const set_arg = unwrap_nonrec_def0(self, set_arg0);
    if (try_match_set_empty_fcn_apply(self, ti, set_arg, want_eq)) return true;
    if (ci.tags[set_arg] == .op) {
        return self.try_compile_set_empty_op(
            ti,
            ci.op_of(set_arg),
            ci.ids_slice(ci.b[set_arg], ci.c[set_arg]),
            want_eq,
        );
    }
    return false;
}

pub fn try_compile_in_small_set_lit(
    self: *Compiler,
    ti: usize,
    negate: bool,
    elem_expr: ExprId,
    set_expr: ExprId,
) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(ti < self.tasks.items.len);
    const t = self.tasks.items[ti];
    if (t.step != 0 or t.primed) return false;
    _ = elem_expr;
    const s = self.unwrap_pure_expr(set_expr);
    if (ci.tags[s] != .op or ci.op_of(s) != .set_enum) return false;
    const elems = ci.ids_slice(ci.b[s], ci.c[s]);
    if (elems.len == 0 or elems.len > 4) return false;
    for (elems) |el| {
        if (ci.meta[el].flags.may_error) return false;
        const mi = self.analyze_mask(el, self.allow_nxt_reads);
        if (!mi.parallel_safe or mi.nxt_loss or mi.write != 0) return false;
    }
    self.tasks.items[ti] = .{
        .kind = .in_small_set_lit,
        .expr = t.expr,
        .primed = false,
        .bind_limit = t.bind_limit,
        .aux1 = @intFromBool(negate),
        .aux2 = s,
    };
    return true;
}

pub fn step_compile_in_small_set_lit(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci = self.ir();
    assert(t.kind == .in_small_set_lit);
    const elems = ci.ids_slice(ci.b[t.aux2], ci.c[t.aux2]);
    const is_not_in = t.aux1 != 0;
    if (t.step == 0) {
        const saved = self.next_local;
        const tmp = self.alloc_locals(1) orelse return;
        const args = ci.ids_slice(ci.b[t.expr], ci.c[t.expr]);
        self.tasks.items[ti].slot = tmp;
        self.tasks.items[ti].aux3 = saved;
        self.tasks.items[ti].aux4 = @import("general_ir_types.zig").invalid_pc;
        self.tasks.items[ti].step = 1;
        try self.push_expr_lazy(args[0], false, false, t.bind_limit);
        return;
    }
    if (t.step == 1) {
        _ = try self.emit_loc(.store_local, t.slot, t.expr);
        _ = try self.emit_loc(.load_local, t.slot, t.expr);
        self.tasks.items[ti].step = 2;
        try self.push_expr_lazy(elems[0], false, false, t.bind_limit);
        return;
    }
    const idx = t.step - 2;
    _ = try self.emit(.{ .op = if (is_not_in) .ne else .eq, .a = 2 }, t.expr);
    if (idx + 1 < elems.len) {
        const inv_u16 = ir_types.invalid_u16;
        const inv_pc = ir_types.invalid_pc;
        const jop: Op = if (is_not_in) .jmp_false_keep else .jmp_true_keep;
        const prev_rel: u16 = if (t.aux4 == inv_pc)
            inv_u16
        else
            @intCast(t.aux4 - self.unit_code_start);
        const jpc = try self.emit(.{ .op = jop, .a = prev_rel }, t.expr);
        self.tasks.items[ti].aux4 = jpc;
        _ = try self.emit_loc(.load_local, t.slot, t.expr);
        self.tasks.items[ti].step = t.step + 1;
        try self.push_expr_lazy(elems[idx + 1], false, false, t.bind_limit);
        return;
    }
    const end_rel = self.rel_pc();
    var cur_j = t.aux4;
    while (cur_j != ir_types.invalid_pc) {
        const prev_j: u32 = if (self.code.items[cur_j].a == ir_types.invalid_u16)
            ir_types.invalid_pc
        else
            @intCast(self.unit_code_start + self.code.items[cur_j].a);
        self.code.items[cur_j].a = end_rel;
        cur_j = prev_j;
    }
    self.release_locals(@intCast(t.aux3));
    _ = self.tasks.pop();
}

pub fn try_compile_in_bin_set(
    self: *Compiler,
    ti: usize,
    negate: bool,
    elem_expr: ExprId,
    set_expr0: ExprId,
) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(ti < self.tasks.items.len);
    const set_expr = self.unwrap_pure_expr(set_expr0);
    if (ci.tags[set_expr] != .op) return false;
    const op = ci.op_of(set_expr);
    if (op != .cap and op != .cup and op != .set_diff) return false;
    const args = ci.ids_slice(ci.b[set_expr], ci.c[set_expr]);
    if (args.len != 2) return false;
    const mode: u32 = switch (op) {
        .cap => 0,
        .cup => 1,
        .set_diff => 2,
        else => unreachable,
    };
    const t = self.tasks.items[ti];
    self.tasks.items[ti] = .{
        .kind = .in_bin_set,
        .expr = t.expr,
        .primed = t.primed,
        .bind_limit = t.bind_limit,
        .aux1 = mode | (@as(u32, @intFromBool(negate)) << 2),
        .aux2 = elem_expr,
        .aux3 = set_expr,
    };
    return true;
}

pub fn step_compile_in_bin_set(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci = self.ir();
    assert(t.kind == .in_bin_set);
    const mode = t.aux1 & 3;
    const negate = (t.aux1 & 4) != 0;
    const args = ci.ids_slice(ci.b[t.aux3], ci.c[t.aux3]);
    if (t.step == 0) {
        const saved = self.next_local;
        const slot = self.alloc_locals(1) orelse return;
        self.tasks.items[ti].slot = slot;
        self.tasks.items[ti].aux4 = saved;
        self.tasks.items[ti].step = 1;
        try self.push_expr_lazy(t.aux2, t.primed, false, t.bind_limit);
        return;
    }
    if (t.step == 1) {
        _ = try self.emit_loc(.store_local, t.slot, t.expr);
        self.tasks.items[ti].step = 2;
        try self.push_expr_lazy(args[0], t.primed, false, t.bind_limit);
        return;
    }
    if (t.step == 2) {
        _ = try self.emit(.{ .op = .check_set }, args[0]);
        const lslot = self.alloc_locals(1) orelse return;
        _ = try self.emit_loc(.store_local, lslot, args[0]);
        self.tasks.items[ti].aux4 = (t.aux4 & 0xFFFF) | (@as(u32, lslot) << 16);
        self.tasks.items[ti].step = 3;
        try self.push_expr_lazy(args[1], t.primed, false, t.bind_limit);
        return;
    }
    const saved: u16 = @intCast(t.aux4 & 0xFFFF);
    const lslot: u16 = @intCast(t.aux4 >> 16);
    const rslot = self.alloc_locals(1) orelse return;
    _ = try self.emit(.{ .op = .check_set }, args[1]);
    _ = try self.emit_loc(.store_local, rslot, args[1]);
    _ = try self.emit_loc(.load_local, t.slot, t.expr);
    _ = try self.emit_loc(.load_local, lslot, args[0]);
    _ = try self.emit(.{ .op = .in_set, .a = 2 }, t.expr);
    const jpc: u32 = switch (mode) {
        0 => try self.emit(.{ .op = .jmp_false_keep }, t.expr), // cap: in A /\ in B
        1 => try self.emit(.{ .op = .jmp_true_keep }, t.expr), // cup: in A \/ in B
        else => try self.emit(.{ .op = .jmp_false_keep }, t.expr), // diff: in A /\ ~in B
    };
    _ = try self.emit_loc(.load_local, t.slot, t.expr);
    _ = try self.emit_loc(.load_local, rslot, args[1]);
    _ = try self.emit(.{ .op = if (mode == 2) .not_in_set else .in_set, .a = 2 }, t.expr);
    self.code.items[jpc].a = self.rel_pc();
    if (negate) _ = try self.emit(.{ .op = .not_op }, t.expr);
    self.release_locals(saved);
    _ = self.tasks.pop();
}

fn push_union_store_step(
    self: *Compiler,
    ti: usize,
    store_slot: u16,
    store_expr: ExprId,
    next_step: u16,
    next_expr: ExprId,
) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    assert(next_expr < self.ir().tags.len);
    assert(store_expr < self.ir().tags.len);
    _ = try self.emit_loc(.store_local, store_slot, store_expr);
    self.tasks.items[ti].step = next_step;
    try self.push_expr_lazy(next_expr, t.primed, false, t.bind_limit);
}

fn emit_union_check_loop(
    self: *Compiler,
    cidx: usize,
    ctx: ir_comp_ctx.UnionCheckCtx,
    expr: ExprId,
) error{OutOfMemory}!void {
    assert(cidx < self.uc_ctxs.items.len);
    assert(expr < self.ir().tags.len);
    const has_excl = ctx.excl_expr != invalid;
    const c_init = (try self.intern_const(self.pool.mk_bool(ctx.want_eq))) orelse return;
    const c_hit = (try self.intern_const(self.pool.mk_bool(!ctx.want_eq))) orelse return;
    _ = try self.emit(.{ .op = .check_set }, ctx.base_expr);
    _ = try self.emit(.{ .op = .load_const, .a = c_init }, expr);
    _ = try self.emit_loc(.store_local, ctx.res_slot, expr);
    const ipc = try self.emit(.{ .op = .iter_push, .flags = 0, .a = ctx.s_slot }, expr);
    const loop_pc = self.rel_pc();
    var j_skip_excl: u32 = ir_types.invalid_pc;
    if (has_excl) {
        _ = try self.emit_loc(.load_local, ctx.s_slot, expr);
        _ = try self.emit_loc(.load_local, ctx.excl_slot, expr);
        _ = try self.emit(.{ .op = .eq, .a = 2 }, expr);
        j_skip_excl = try self.emit_op(.jmp_true, expr);
    }
    _ = try self.emit_loc(.load_local, ctx.res_slot, expr);
    const j_already = try self.emit_op(if (ctx.want_eq) .jmp_false else .jmp_true, expr);
    const j_no_hit: u32 = if (ctx.is_cap) blk: {
        _ = try self.emit_loc(.load_local, ctx.s_slot, expr);
        _ = try self.emit_loc(.load_local, ctx.lhs_slot, expr);
        _ = try self.emit(.{ .op = .set_cap, .flags = 1, .a = 2 }, expr);
        break :blk try self.emit_op(.jmp_true, expr);
    } else blk: {
        _ = try self.emit_loc(.load_local, ctx.lhs_slot, expr);
        _ = try self.emit_loc(.load_local, ctx.s_slot, expr);
        _ = try self.emit(.{ .op = .in_set, .a = 2 }, expr);
        break :blk try self.emit_op(.jmp_false, expr);
    };
    _ = try self.emit(.{ .op = .load_const, .a = c_hit }, expr);
    _ = try self.emit_loc(.store_local, ctx.res_slot, expr);
    const j_hit_next = try self.emit_op(.jmp, expr);
    if (!self.aborted) self.patch_a(j_already);
    _ = try self.emit_loc(.load_local, ctx.s_slot, expr);
    _ = try self.emit(.{ .op = .check_set }, expr);
    _ = try self.emit_op(.pop, expr);
    if (!self.aborted) {
        if (j_skip_excl != ir_types.invalid_pc) self.patch_a(j_skip_excl);
        self.patch_a(j_no_hit);
        self.patch_a(j_hit_next);
    }
    _ = try self.emit_loc(.iter_next, loop_pc, expr);
    if (!self.aborted) self.patch_b(ipc);
    if (ctx.is_cap) {
        _ = try self.emit_loc(.load_local, ctx.lhs_slot, ctx.lhs_expr);
        _ = try self.emit(.{ .op = .check_set }, ctx.lhs_expr);
        _ = try self.emit_op(.pop, ctx.lhs_expr);
    }
    _ = try self.emit_loc(.load_local, ctx.res_slot, expr);
    self.pop_ctx_task(&self.uc_ctxs, cidx, ctx.saved_local);
}

pub fn step_compile_union_check(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const cidx: usize = t.aux1;
    assert(t.kind == .union_check);
    assert(cidx < self.uc_ctxs.items.len);
    const ctx = self.uc_ctxs.items[cidx];
    const has_excl = ctx.excl_expr != invalid;
    if (t.step == 0) {
        const saved = self.next_local;
        const base = self.alloc_locals(if (has_excl) 4 else 3) orelse return;
        self.uc_ctxs.items[cidx].saved_local = saved;
        self.uc_ctxs.items[cidx].lhs_slot = base;
        self.uc_ctxs.items[cidx].s_slot = base + 1;
        self.uc_ctxs.items[cidx].res_slot = base + 2;
        if (has_excl) self.uc_ctxs.items[cidx].excl_slot = base + 3;
        self.tasks.items[ti].step = if (ctx.union_first) 10 else 1;
        const first = if (ctx.union_first) ctx.base_expr else ctx.lhs_expr;
        try self.push_expr_lazy(first, t.primed, false, t.bind_limit);
        return;
    }
    if (t.step == 1) {
        return push_union_store_step(
            self,
            ti,
            ctx.lhs_slot,
            ctx.lhs_expr,
            if (has_excl) 2 else 3,
            ctx.base_expr,
        );
    }
    if (t.step == 2) {
        return push_union_store_step(self, ti, ctx.s_slot, ctx.base_expr, 4, ctx.excl_expr);
    }
    if (t.step == 4) {
        _ = try self.emit_loc(.store_local, ctx.excl_slot, ctx.excl_expr);
        _ = try self.emit_loc(.load_local, ctx.s_slot, ctx.base_expr);
        return emit_union_check_loop(self, cidx, ctx, t.expr);
    }
    if (t.step == 10) {
        return push_union_store_step(
            self,
            ti,
            ctx.s_slot,
            ctx.base_expr,
            if (has_excl) 11 else 12,
            if (has_excl) ctx.excl_expr else ctx.lhs_expr,
        );
    }
    if (t.step == 11) {
        return push_union_store_step(self, ti, ctx.excl_slot, ctx.excl_expr, 12, ctx.lhs_expr);
    }
    if (t.step == 12) {
        _ = try self.emit_loc(.store_local, ctx.lhs_slot, ctx.lhs_expr);
        _ = try self.emit_loc(.load_local, ctx.s_slot, ctx.base_expr);
    }
    return emit_union_check_loop(self, cidx, ctx, t.expr);
}

pub fn step_compile_set_empty_cap(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    assert(t.kind == .set_empty_cap);
    const is_diff = (t.aux1 & 2) != 0;
    const is_ne = (t.aux1 & 1) != 0;
    const flag: u8 = if (is_ne) 2 else 1;
    if (t.step == 0) {
        self.tasks.items[ti].step = 1;
        try self.push_expr_lazy(t.aux2, t.primed, false, t.bind_limit);
        return;
    }
    if (t.step == 1) {
        self.tasks.items[ti].step = 2;
        try self.push_expr_lazy(t.aux3, t.primed, false, t.bind_limit);
        return;
    }
    _ = self.tasks.pop();
    const op: Op = if (is_diff) .set_diff else .set_cap;
    _ = try self.emit(.{ .op = op, .flags = flag, .a = 2 }, t.expr);
}

fn push_cup_empty_side(
    self: *Compiler,
    t: ir_comp_ctx.Task,
    side: ExprId,
    want_eq: bool,
) error{OutOfMemory}!void {
    assert(side < self.ir().tags.len);
    assert(t.kind == .set_empty_cup);
    if (self.ir().tags[side] == .set_filter) {
        try self.push_task(.{
            .kind = .set_empty_cmp,
            .expr = side,
            .primed = t.primed,
            .bind_limit = t.bind_limit,
            .aux1 = @intFromBool(want_eq),
            .aux4 = invalid,
        });
        return;
    }
    try self.push_expr_lazy(side, t.primed, false, t.bind_limit);
}

fn finish_cup_empty_side(
    self: *Compiler,
    side: ExprId,
    span: ExprId,
    want_eq: bool,
) error{OutOfMemory}!void {
    assert(side < self.ir().tags.len);
    assert(span < self.ir().tags.len);
    if (self.ir().tags[side] == .set_filter) return;
    _ = try self.emit(.{ .op = .check_set }, side);
    const eci = (try self.intern_const(self.pool.empty_set)) orelse return;
    _ = try self.emit(.{ .op = .load_const, .a = eci }, span);
    _ = try self.emit(.{ .op = if (want_eq) .eq else .ne, .a = 2 }, span);
}

pub fn step_compile_set_empty_cup(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    assert(t.kind == .set_empty_cup);
    const want_eq = t.aux1 != 0;
    if (t.step == 0) {
        const saved = self.next_local;
        const slot = self.alloc_locals(1) orelse return;
        self.tasks.items[ti].slot = slot;
        self.tasks.items[ti].aux4 = saved;
        self.tasks.items[ti].step = 1;
        return push_cup_empty_side(self, t, t.aux2, want_eq);
    }
    if (t.step == 1) {
        try finish_cup_empty_side(self, t.aux2, t.expr, want_eq);
        _ = try self.emit_loc(.store_local, t.slot, t.expr);
        self.tasks.items[ti].step = 2;
        return push_cup_empty_side(self, t, t.aux3, want_eq);
    }
    try finish_cup_empty_side(self, t.aux3, t.expr, want_eq);
    const jop: Op = if (want_eq) .jmp_false_keep else .jmp_true_keep;
    const jpc = try self.emit(.{ .op = jop }, t.expr);
    _ = try self.emit_loc(.load_local, t.slot, t.expr);
    if (!self.aborted) self.code.items[jpc].a = self.rel_pc();
    self.release_locals(@intCast(t.aux4));
    _ = self.tasks.pop();
}

pub fn step_compile_set_empty_cmp(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci = self.ir();
    assert(t.kind == .set_empty_cmp);
    assert(ci.tags[t.expr] == .set_filter);
    const want_eq = (t.aux1 & 1) != 0;
    const has_fcn = t.aux4 != invalid;
    const sf_sym = ci.a[t.expr];
    const sf_set = ci.b[t.expr];
    const sf_pred = ci.c[t.expr];
    if (t.step == 0) {
        const saved = self.next_local;
        const slot = self.alloc_locals(if (has_fcn) 2 else 1) orelse return;
        self.tasks.items[ti].slot = slot;
        self.tasks.items[ti].aux2 = saved;
        if (has_fcn) {
            self.tasks.items[ti].step = 10;
            try self.push_expr_lazy(t.aux4, t.primed, false, t.bind_limit);
            return;
        }
        self.tasks.items[ti].step = 1;
        try self.push_expr_lazy(sf_set, t.primed, false, t.bind_limit);
        return;
    }
    if (t.step == 10) {
        const fd = ci.fcn_defs[t.aux1 >> 1];
        _ = try self.emit_loc(.store_local, t.slot + 1, t.expr);
        _ = try self.emit_loc(.load_local, t.slot + 1, t.expr);
        self.tasks.items[ti].step = 11;
        try self.push_expr_lazy(fd.set_expr, t.primed, false, t.bind_limit);
        return;
    }
    if (t.step == 11) {
        const fd = ci.fcn_defs[t.aux1 >> 1];
        _ = try self.emit(.{ .op = .check_in_set }, t.expr);
        const bbase: u32 = @intCast(self.binds.items.len);
        const head = (try self.bind_slot(fd.sym, t.bind_limit, t.slot + 1)) orelse return;
        self.tasks.items[ti].aux4 = bbase;
        self.tasks.items[ti].step = 12;
        try self.push_expr_lazy(sf_set, t.primed, false, head);
        return;
    }
    if (t.step == 1 or t.step == 12) {
        const is_fcn_step = t.step == 12;
        const fcn_bbase: u32 = if (is_fcn_step) t.aux4 else @intCast(self.binds.items.len);
        const pred_bl: u16 = if (is_fcn_step) @intCast(self.binds.items.len) else t.bind_limit;
        _ = try self.emit(.{ .op = .check_set }, sf_set);
        const ipc = try self.emit(.{ .op = .quant_init, .flags = 0, .a = t.slot }, t.expr);
        const body_rel = self.rel_pc();
        const head = (try self.bind_slot(sf_sym, pred_bl, t.slot)) orelse return;
        const ipc_rel: u32 = if (self.aborted) 0 else @intCast(ipc - self.unit_code_start);
        self.tasks.items[ti].aux3 = ipc_rel | (@as(u32, body_rel) << 16);
        self.tasks.items[ti].aux4 = fcn_bbase;
        self.tasks.items[ti].step = 2;
        try self.push_expr_lazy(sf_pred, t.primed, false, head);
        return;
    }
    self.binds.shrinkRetainingCapacity(t.aux4);
    const ipc: usize = self.unit_code_start + (t.aux3 & 0xFFFF);
    const body_rel: u16 = @intCast(t.aux3 >> 16);
    const npc = try self.emit(.{ .op = .quant_next, .flags = 0, .b = body_rel }, t.expr);
    if (!self.aborted) {
        const end_rel = self.rel_pc();
        self.code.items[ipc].b = end_rel;
        self.code.items[npc].a = end_rel;
    }
    if (want_eq) _ = try self.emit(.{ .op = .not_op }, t.expr);
    self.release_locals(@intCast(t.aux2));
    _ = self.tasks.pop();
}

comptime {
    _ = invalid;
}

test "T1684: UNION cap-empty and membership avoidance preserve non-set errors" {
    const testing = std.testing;
    const dyadic = @import("general_ir_comp_dyadic.zig");
    const tla =
        \\---- MODULE T1684Union ----
        \\EXTENDS Naturals
        \\CONSTANT M
        \\VARIABLES s, a
        \\Init == s = {{1, 2}, {3, 4}} /\ a = {2, 5}
        \\Next == UNCHANGED <<s, a>>
        \\InvDisjF == (a \cap (UNION s) = {}) = FALSE
        \\InvDisjT == ({9} \cap (UNION s) = {}) = TRUE
        \\InvSymNe == ((UNION s) \cap a /= {}) = TRUE
        \\InvDiff == ({1} \cap (UNION (s \ {{1, 2}})) = {}) = TRUE
        \\InvDiffMiss == ({1} \cap (UNION (s \ {{99}})) = {}) = FALSE
        \\InvDiffMv == ({1} \cap (UNION (s \ {M})) = {}) = FALSE
        \\InvDiffSkipBad == (a \cap (UNION ({M, {2}} \ {M})) = {}) = FALSE
        \\InvMem == (2 \in UNION s) /\ (9 \notin UNION s) /\ (1 \notin UNION (s \ {{1, 2}}))
        \\InvErrBadElem == (a \cap (UNION {M, {2}}) = {})
        \\InvErrIncompExcl == ({1} \cap (UNION (s \ {99})) = {})
        \\InvErrNonSetA == (42 \cap (UNION {}) = {})
        \\InvErrMemBad == (2 \in UNION {M, {2}})
        \\InvErrMemTup == (2 \in UNION {<<1, 2>>})
        \\====
    ;
    const cfg =
        \\CONSTANT M = M
        \\INIT Init
        \\NEXT Next
        \\INVARIANT InvDisjF
        \\INVARIANT InvDisjT
        \\INVARIANT InvSymNe
        \\INVARIANT InvDiff
        \\INVARIANT InvDiffMiss
        \\INVARIANT InvDiffMv
        \\INVARIANT InvDiffSkipBad
        \\INVARIANT InvMem
        \\INVARIANT InvErrBadElem
        \\INVARIANT InvErrIncompExcl
        \\INVARIANT InvErrNonSetA
        \\INVARIANT InvErrMemBad
        \\INVARIANT InvErrMemTup
    ;
    const want_err = [_]bool{
        false, false, false, false, false, false, false, false,
        true,  true,  true,  true,  true,
    };
    try dyadic.check_inv_matrix(testing.allocator, false, tla, cfg, &want_err, null);
}
