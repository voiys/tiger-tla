//! CoreIR rec_def drain, builtin calls, higher-order sequence and fold compilation.
//! Zero imports of `ast.zig` or `eval.zig`.
const std = @import("std");
const assert = std.debug.assert;
const community = @import("community.zig");
const core_ir = @import("core_ir.zig");
const general_ir = @import("general_ir.zig");
const ir_common = @import("general_ir_common.zig");
const ir_comp = @import("general_ir_comp.zig");
const ir_comp_ctx = @import("general_ir_comp_ctx.zig");
const ir_types = @import("general_ir_types.zig");
const stdlib = @import("stdlib.zig");

const Compiler = ir_comp.Compiler;
const ExprId = core_ir.ExprId;
const CoreOp = core_ir.CoreOp;
const Op = ir_types.Op;
const HoSeqKind = ir_comp_ctx.HoSeqKind;
const invalid = core_ir.invalid_id;
const invalid_pc = ir_types.invalid_pc;
const max_inline_depth = ir_common.max_inline_depth;

pub fn is_cheap_set_expr(self: *const Compiler, expr0: ExprId) bool {
    const ci = self.ir();
    const expr = self.unwrap_pure_expr(expr0);
    return switch (ci.tags[expr]) {
        .const_val, .state_var, .local_ref => true,
        .op => ci.op_of(expr) == .dot_dot or ci.op_of(expr) == .set_enum,
        else => false,
    };
}

fn rec_op_read_var(inst: ir_types.Inst) ?u16 {
    assert(@backingInt(inst.op) < std.enums.values(Op).len);
    assert(ir_common.max_rec_defs <= std.math.maxInt(u16));
    return switch (inst.op) {
        .load_cur_var => inst.a,
        .load_cur_var_idx1,
        .load_cur_var_idx2,
        .load_cur_var_field,
        .load_cur_var_idx1_field,
        .load_cur_var_idx2_field,
        => if ((inst.flags & 1) == 0) inst.a else null,
        else => null,
    };
}

fn rec_op_impure(inst: ir_types.Inst) bool {
    assert(@backingInt(inst.op) < std.enums.values(Op).len);
    assert(ir_common.max_rec_defs <= std.math.maxInt(u16));
    return switch (inst.op) {
        .load_cur_var_idx1, .load_cur_var_idx2, .load_cur_var_field => (inst.flags & 1) != 0,
        .load_cur_var_idx1_field, .load_cur_var_idx2_field => (inst.flags & 1) != 0,
        .load_nxt_var, .eq_cur_nxt_var, .eq_nxt_var_except1, .eq_fcn_except1 => true,
        .load_cur_slot, .check_cur_fcn, .bit_test_slot, .eq_cur_bitset_const => true,
        .in_cur_bitset, .check_packed_type, .check_packed_type_idx1 => true,
        .load_packed_const, .load_schema_dom_idx1 => true,
        .except_var_begin, .except_var_step, .except_var_slot => true,
        .except_var_write, .except_var_end => true,
        .choice_disj, .choice_iter_init, .choice_iter_bitset => true,
        .choice_powerset_init, .guard_check => true,
        .assign_nxt, .assign_nxt_set_add, .bitset_nxt_upd, .assign_nxt_in => true,
        .unchanged_var, .unchanged_mask, .emit_action => true,
        .fallback_ast, .eval_enabled, .load_def_cache => true,
        .call_builtin => blk: {
            if (inst.a >= stdlib.table.len) break :blk true;
            const info = stdlib.table[inst.a].info;
            break :blk info.id == .tlc_get or info.id == .tlc_set or
                info.id == .random_element or community.is_impure(info.id) or
                (info.kind == .impure and info.id != .assert_op);
        },
        else => false,
    };
}

pub fn mark_pure_rec_defs(self: *Compiler) void {
    const count = self.rec_defs.items.len;
    assert(count <= ir_common.max_rec_defs);
    assert(self.code.items.len == self.spans.items.len);
    if (count == 0) return;
    var impure: [ir_common.max_rec_defs]bool = @splat(false);
    var rmask: [ir_common.max_rec_defs]u64 = @splat(0);
    for (self.rec_defs.items, 0..) |rd, i| {
        const def_imp = rd.kind == .def and rd.def_id < self.model.defs.len and
            self.def_of(rd.def_id).impure;
        if (rd.entry == invalid_pc or rd.code_len == 0 or rd.arity > 4 or
            rd.kind == .enabled_act or rd.primed or def_imp)
        {
            impure[i] = true;
            continue;
        }
        for (self.code.items[rd.entry..][0..rd.code_len]) |inst| {
            if (rec_op_read_var(inst)) |vi| {
                if (vi >= general_ir.max_mask_vars) {
                    impure[i] = true;
                    break;
                }
                rmask[i] |= @as(u64, 1) << @intCast(vi);
            } else if (rec_op_impure(inst)) {
                impure[i] = true;
                break;
            }
        }
    }
    var changed = true;
    while (changed) {
        changed = false;
        for (self.rec_defs.items, 0..) |rd, i| {
            if (impure[i]) continue;
            for (self.code.items[rd.entry..][0..rd.code_len]) |inst| {
                if (inst.op != .call_def) continue;
                if (inst.flags != 0 or inst.a >= count or impure[inst.a]) {
                    impure[i] = true;
                    changed = true;
                    break;
                }
                const next_m = rmask[i] | rmask[inst.a];
                if (next_m != rmask[i]) {
                    rmask[i] = next_m;
                    changed = true;
                }
            }
        }
    }
    for (self.rec_defs.items, 0..) |*rd, i| {
        rd.is_pure = !impure[i];
        rd.read_cur_mask = if (impure[i]) 0 else rmask[i];
    }
}

pub fn compile_pending_rec_defs(self: *Compiler) error{OutOfMemory}!void {
    assert(self.rec_defs.items.len <= ir_common.max_rec_defs);
    var idx: usize = 0;
    while (idx < self.rec_defs.items.len) : (idx += 1) {
        if (self.rec_defs.items[idx].entry == invalid_pc) {
            try self.compile_one_rec_def(@intCast(idx));
        }
    }
    self.mark_pure_rec_defs();
}

pub fn compile_builtin(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci = self.ir();
    assert(ci.tags[t.expr] == .builtin_call);
    const bi = ci.a[t.expr];
    if (bi >= stdlib.table.len) {
        self.aborted = true;
        return;
    }
    const info = stdlib.table[bi].info;
    const args = ci.ids_slice(ci.b[t.expr], ci.c[t.expr]);
    if (t.step == 0) {
        if (info.id == .cardinality and args.len == 1) {
            if (try self.try_compile_card_filter(ti, args[0])) return;
        }
        if (info.id == .dyadic_is_dyadic and args.len == 1) {
            if (try @import("general_ir_comp_dyadic.zig").try_compile_is_dyadic(
                self,
                ti,
                args[0],
            )) return;
        }
        if (info.id == .dyadic_add and args.len == 2) {
            if (try @import("general_ir_comp_dyadic.zig").try_compile_dyadic_add_fused(
                self,
                ti,
                args[0],
                args[1],
            )) return;
        }
        if (info.kind == .higher_order) {
            if (try self.try_compile_ho_seq(ti, info.id, args)) return;
            if (try self.try_compile_ho_fold(ti, info.id, args)) return;
            self.aborted = true;
            return;
        }
        if (info.kind == .impure and info.id != .assert_op) {
            self.aborted = true;
            return;
        }
        if (args.len == 0) {
            _ = self.tasks.pop();
            _ = try self.emit_ab(.call_builtin, @backingInt(info.id), 0, t.expr);
            return;
        }
    }
    if (t.step < args.len) {
        self.tasks.items[ti].step = t.step + 1;
        try self.push_child(t, .{ .kind = .expr, .expr = args[t.step] });
        return;
    }
    _ = self.tasks.pop();
    if (info.id == .assert_op) {
        _ = try self.emit(.{ .op = .assert_true }, t.expr);
    } else {
        _ = try self.emit_ab(.call_builtin, @backingInt(info.id), @intCast(args.len), t.expr);
    }
}

pub fn try_compile_ho_seq(
    self: *Compiler,
    ti: usize,
    id: stdlib.Fn,
    args: []const ExprId,
) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(ti < self.tasks.items.len);
    const kind: HoSeqKind = switch (id) {
        .select_seq => .select_seq,
        .select_in_seq => .select_in_seq,
        .select_last_in_seq => .select_last_in_seq,
        .sort_seq => .sort_seq,
        .set_to_sort_seq => .set_to_sort_seq,
        else => return false,
    };
    if (args.len != 2 or ci.tags[args[1]] != .lambda) return false;
    const arity: u8 = if (kind == .sort_seq or kind == .set_to_sort_seq) 2 else 1;
    if (ci.b[args[1]] != arity or self.inline_depth >= max_inline_depth) return false;
    const t = self.tasks.items[ti];
    const cidx: u32 = @intCast(self.ho_ctxs.items.len);
    try self.ho_ctxs.append(self.gpa, .{
        .kind = kind,
        .seq_expr = args[0],
        .op_expr = args[1],
        .call_bl = t.bind_limit,
        .primed = t.primed,
    });
    self.tasks.items[ti] = .{ .kind = .ho_seq, .expr = t.expr, .primed = t.primed, .aux1 = cidx };
    return true;
}

fn emit_ho_seq_end(
    self: *Compiler,
    cidx: usize,
    ctx: ir_comp_ctx.HoSeqCtx,
    expr: ExprId,
) error{OutOfMemory}!void {
    assert(cidx < self.ho_ctxs.items.len);
    assert(expr < self.ir().tags.len);
    self.binds.shrinkRetainingCapacity(ctx.bind_base);
    self.inline_depth -= 1;
    switch (ctx.kind) {
        .select_seq => {
            _ = try self.emit_loc(.build_push_filter, ctx.slot0, expr);
            _ = try self.emit_loc(.iter_next, ctx.body_rel, expr);
            self.patch_b(ctx.patch_pc);
            _ = try self.emit_op(.build_end, expr);
        },
        .select_in_seq, .select_last_in_seq => {
            const ipc = try self.emit(.{
                .op = .select_idx_next,
                .flags = @intFromBool(ctx.kind == .select_last_in_seq),
                .a = ctx.body_rel,
            }, expr);
            self.patch_b(ctx.patch_pc);
            self.patch_b(ipc);
        },
        .sort_seq, .set_to_sort_seq => {
            _ = try self.emit(.{
                .op = .sort_step,
                .a = ctx.body_rel,
                .b = ctx.slot0,
                .c = ctx.slot1,
            }, expr);
            self.patch_b(ctx.patch_pc);
        },
    }
    self.pop_ctx_task(&self.ho_ctxs, cidx, ctx.saved_local);
}

pub fn step_ho_seq(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const cidx: usize = t.aux1;
    const ci = self.ir();
    assert(cidx < self.ho_ctxs.items.len);
    const ctx = self.ho_ctxs.items[cidx];
    if (t.step == 0) {
        const saved = self.next_local;
        const is_sort = ctx.kind == .sort_seq or ctx.kind == .set_to_sort_seq;
        const s0 = self.alloc_locals(if (is_sort) 2 else 1) orelse return;
        self.ho_ctxs.items[cidx].saved_local = saved;
        self.ho_ctxs.items[cidx].slot0 = s0;
        self.ho_ctxs.items[cidx].slot1 = if (is_sort) s0 + 1 else s0;
        if (ctx.kind == .select_seq) _ = try self.emit(.{ .op = .build_begin, .flags = 3 }, t.expr);
        self.tasks.items[ti].step = 1;
        try self.push_expr_lazy(ctx.seq_expr, ctx.primed, false, ctx.call_bl);
        return;
    }
    if (t.step == 1) {
        const ppc: u32 = switch (ctx.kind) {
            .select_seq, .select_in_seq, .select_last_in_seq => try self.emit(.{
                .op = .seq_iter_push,
                .flags = switch (ctx.kind) {
                    .select_seq => 0,
                    .select_in_seq => 2,
                    else => 3,
                },
                .a = ctx.slot0,
            }, t.expr),
            .sort_seq, .set_to_sort_seq => try self.emit(.{
                .op = .sort_begin,
                .flags = @intFromBool(ctx.kind == .set_to_sort_seq),
                .a = ctx.slot0,
                .c = ctx.slot1,
            }, t.expr),
        };
        self.ho_ctxs.items[cidx].patch_pc = ppc;
        self.ho_ctxs.items[cidx].body_rel = self.rel_pc();
        self.ho_ctxs.items[cidx].bind_base = @intCast(self.binds.items.len);
        const ps = ci.syms_slice(ci.a[ctx.op_expr], ci.b[ctx.op_expr]);
        var head = ctx.call_bl;
        head = (try self.bind_slot(ps[0], head, ctx.slot0)) orelse return;
        if (ps.len == 2) head = (try self.bind_slot(ps[1], head, ctx.slot1)) orelse return;
        self.inline_depth += 1;
        self.tasks.items[ti].step = 2;
        try self.push_expr_lazy(ci.c[ctx.op_expr], ctx.primed, false, head);
        return;
    }
    try emit_ho_seq_end(self, cidx, ctx, t.expr);
}

const LambdaBinKind = enum(u8) { bin_op, builtin, def_ref, lambda };
const LambdaBin = struct {
    kind: LambdaBinKind,
    op: Op = .add,
    bi: stdlib.Fn = .plus,
    def_idx: u32 = invalid,
};

fn match_lambda_bin(self: *const Compiler, lam: ExprId) ?LambdaBin {
    const ci = self.ir();
    if (ci.tags[lam] != .lambda or ci.b[lam] != 2) return null;
    const ps = ci.syms_slice(ci.a[lam], ci.b[lam]);
    const body = ci.c[lam];
    if (ci.tags[body] == .op) {
        const args = ci.ids_slice(ci.b[body], ci.c[body]);
        if (args.len == 2 and ci.tags[args[0]] == .local_ref and ci.a[args[0]] == ps[0] and
            ci.tags[args[1]] == .local_ref and ci.a[args[1]] == ps[1])
        {
            if (Compiler.expr_op_to_vm(ci.op_of(body))) |vmop| {
                return .{ .kind = .bin_op, .op = vmop };
            }
        }
    }
    if (ci.tags[body] == .builtin_call) {
        const args = ci.ids_slice(ci.b[body], ci.c[body]);
        const bi = ci.a[body];
        if (args.len == 2 and bi < stdlib.table.len and
            ci.tags[args[0]] == .local_ref and ci.a[args[0]] == ps[0] and
            ci.tags[args[1]] == .local_ref and ci.a[args[1]] == ps[1])
        {
            const info = stdlib.table[bi].info;
            if (info.kind == .pure and info.arity == 2) {
                return .{ .kind = .builtin, .bi = info.id };
            }
        }
    }
    if (ci.tags[body] == .op_call) {
        const args = ci.ids_slice(ci.b[body], ci.c[body]);
        const sinfo = ci.syms[ci.a[body]];
        if (args.len == 2 and sinfo.def_idx != invalid and sinfo.def_idx < self.model.defs.len and
            ci.tags[args[0]] == .local_ref and ci.a[args[0]] == ps[0] and
            ci.tags[args[1]] == .local_ref and ci.a[args[1]] == ps[1])
        {
            return .{ .kind = .def_ref, .def_idx = sinfo.def_idx };
        }
    }
    return .{ .kind = .lambda };
}

pub fn try_compile_ho_fold(
    self: *Compiler,
    ti: usize,
    id: stdlib.Fn,
    args: []const ExprId,
) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(ti < self.tasks.items.len);
    const is_fold = id == .fold_function or id == .fold_function_on_set or id == .fold_set;
    const min_args: usize = if (id == .fold_function_on_set) 4 else 3;
    if (!is_fold or args.len < min_args) return false;
    const t = self.tasks.items[ti];
    if (ci.tags[args[0]] != .lambda or self.inline_depth >= max_inline_depth) return false;
    const m = match_lambda_bin(self, args[0]) orelse return false;
    if ((id == .fold_set or id == .fold_function_on_set) and m.kind == .bin_op) {
        const set_arg = self.unwrap_pure_expr(if (id == .fold_set) args[2] else args[3]);
        if (ci.tags[set_arg] == .set_filter) {
            if (try try_compile_fold_filter_inner(self, ti, id == .fold_set, m.op, args, set_arg)) {
                return true;
            }
        }
    }
    const col_var: u16 = if (!t.primed and id == .fold_function and
        m.kind == .builtin and m.bi == .dyadic_add)
    blk: {
        const vi = self.as_cur_var_id_bound(args[2], t.bind_limit) orelse
            break :blk ir_types.invalid_u16;
        break :blk if (vi < general_ir.max_mask_vars) @intCast(vi) else ir_types.invalid_u16;
    } else ir_types.invalid_u16;
    const cidx: u32 = @intCast(self.hf_ctxs.items.len);
    try self.hf_ctxs.append(self.gpa, .{
        .id = id,
        .base_expr = args[1],
        .col_expr = args[2],
        .set_expr = if (id == .fold_function_on_set) args[3] else invalid,
        .op_kind = switch (m.kind) {
            .bin_op => .bin_op,
            .builtin => .builtin,
            .def_ref => .def_ref,
            .lambda => .lambda,
        },
        .op_builtin = m.bi,
        .op_bin = m.op,
        .op_expr = args[0],
        .op_def_idx = m.def_idx,
        .call_bl = t.bind_limit,
        .primed = t.primed,
        .col_var = col_var,
    });
    self.tasks.items[ti] = .{ .kind = .ho_fold, .expr = t.expr, .primed = t.primed, .aux1 = cidx };
    return true;
}

fn emit_ho_fold_dyadic_var(
    self: *Compiler,
    cidx: usize,
    ctx: ir_comp_ctx.HoFoldCtx,
    expr: ExprId,
) error{OutOfMemory}!void {
    assert(cidx < self.hf_ctxs.items.len);
    assert(ctx.col_var < general_ir.max_mask_vars);
    const dyadic = @import("general_ir_comp_dyadic.zig");
    _ = try self.emit_loc(.store_local, ctx.acc_slot, expr);
    _ = try self.emit_loc(.load_cur_var, ctx.col_var, ctx.col_expr);
    _ = try self.emit(.{ .op = .build_begin, .flags = 4 }, expr);
    const ipc = try self.emit(.{ .op = .iter_push, .flags = 0x80, .a = ctx.key_slot }, expr);
    const loop_pc = self.rel_pc();
    if (!try dyadic.try_emit_dyadic_var_fold_elem(
        self,
        ctx.col_var,
        ctx.key_slot,
        ctx.fun_slot,
        ctx.elem_slot,
        true,
        expr,
    )) {
        _ = try self.emit_loc(.load_local, ctx.key_slot, expr);
        _ = try self.emit(.{ .op = .load_cur_var_idx1, .flags = 0, .a = ctx.col_var }, expr);
        _ = try self.emit(.{ .op = .build_push_val, .flags = 4 }, expr);
    }
    _ = try self.emit_loc(.iter_next, loop_pc, expr);
    self.patch_b(ipc);
    _ = try self.emit_loc(.load_local, ctx.acc_slot, expr);
    _ = try self.emit(.{
        .op = .rec_fold_rev_reduce,
        .a = @backingInt(stdlib.Fn.dyadic_add),
        .flags = 0,
    }, expr);
    self.pop_ctx_task(&self.hf_ctxs, cidx, ctx.saved_local);
}

fn emit_ho_fold_dyadic_loop(
    self: *Compiler,
    cidx: usize,
    ctx: ir_comp_ctx.HoFoldCtx,
    expr: ExprId,
) error{OutOfMemory}!void {
    assert(cidx < self.hf_ctxs.items.len);
    assert(expr < self.ir().tags.len);
    const is_set = ctx.id == .fold_set;
    const is_dom = ctx.id == .fold_function;
    const ipc = try self.emit(.{
        .op = .iter_push,
        .flags = if (is_dom) 0x80 else 0,
        .a = ctx.key_slot,
    }, expr);
    _ = try self.emit(.{ .op = .build_begin, .flags = 4 }, expr);
    const loop_pc = self.rel_pc();
    if (is_set) {
        _ = try self.emit_loc(.load_local, ctx.key_slot, expr);
    } else {
        _ = try self.emit_loc(.load_local, ctx.fun_slot, expr);
        _ = try self.emit_loc(.load_local, ctx.key_slot, expr);
        _ = try self.emit(.{ .op = .fcn_apply, .a = 1 }, expr);
    }
    _ = try self.emit(.{ .op = .build_push_val, .flags = 4 }, expr);
    _ = try self.emit_loc(.iter_next, loop_pc, expr);
    _ = try self.emit_loc(.load_local, ctx.acc_slot, expr);
    _ = try self.emit(.{
        .op = .rec_fold_rev_reduce,
        .a = @backingInt(stdlib.Fn.dyadic_add),
        .flags = 0,
    }, expr);
    const j_done = try self.emit_op(.jmp, expr);
    self.patch_b(ipc);
    _ = try self.emit_loc(.load_local, ctx.acc_slot, expr);
    self.patch_a(j_done);
    self.pop_ctx_task(&self.hf_ctxs, cidx, ctx.saved_local);
}

fn step_ho_fold_loop(
    self: *Compiler,
    ti: usize,
    cidx: usize,
    ctx: ir_comp_ctx.HoFoldCtx,
    expr: ExprId,
) error{OutOfMemory}!void {
    const ci = self.ir();
    assert(cidx < self.hf_ctxs.items.len);
    assert(expr < ci.tags.len);
    const is_set = ctx.id == .fold_set;
    const is_dom_fold = ctx.id == .fold_function;
    self.hf_ctxs.items[cidx].ipc = try self.emit(.{
        .op = .iter_push,
        .flags = if (is_dom_fold) 0x80 else 0,
        .a = ctx.key_slot,
    }, expr);
    self.hf_ctxs.items[cidx].loop_pc = self.rel_pc();
    const elem_slot = if (is_set) ctx.key_slot else ctx.elem_slot;
    if (!is_set) {
        _ = try self.emit_loc(.load_local, ctx.fun_slot, expr);
        _ = try self.emit_loc(.load_local, ctx.key_slot, expr);
        _ = try self.emit(.{ .op = .fcn_apply, .a = 1 }, expr);
        _ = try self.emit_loc(.store_local, ctx.elem_slot, expr);
    }
    if (ctx.op_kind == .def_ref) {
        if (try self.get_or_register_rec_def(ctx.op_def_idx, 2, false)) |rd_idx| {
            _ = try self.emit_loc(.load_local, elem_slot, expr);
            _ = try self.emit_loc(.load_local, ctx.acc_slot, expr);
            _ = try self.emit(.{ .op = .call_def, .a = rd_idx, .b = 0 }, expr);
            self.tasks.items[ti].step = 6;
            return;
        }
    }
    if (ctx.op_kind == .bin_op or ctx.op_kind == .builtin) {
        _ = try self.emit_loc(.load_local, elem_slot, expr);
        _ = try self.emit_loc(.load_local, ctx.acc_slot, expr);
        if (ctx.op_kind == .bin_op) {
            _ = try self.emit(.{ .op = ctx.op_bin, .a = 2 }, expr);
        } else {
            _ = try self.emit_ab(.call_builtin, @backingInt(ctx.op_builtin), 2, expr);
        }
        self.tasks.items[ti].step = 6;
        return;
    }
    const ps = ci.syms_slice(ci.a[ctx.op_expr], ci.b[ctx.op_expr]);
    const bbase: u32 = @intCast(self.binds.items.len);
    var head = ctx.call_bl;
    head = (try self.bind_slot(ps[0], head, elem_slot)) orelse return;
    head = (try self.bind_slot(ps[1], head, ctx.acc_slot)) orelse return;
    self.hf_ctxs.items[cidx].bind_base = bbase;
    self.inline_depth += 1;
    self.tasks.items[ti].step = 5;
    try self.push_expr_lazy(ci.c[ctx.op_expr], ctx.primed, false, head);
}

fn step_ho_fold_init(
    self: *Compiler,
    ti: usize,
    cidx: usize,
    ctx: ir_comp_ctx.HoFoldCtx,
    is_set: bool,
    is_dyadic: bool,
) error{OutOfMemory}!void {
    assert(cidx < self.hf_ctxs.items.len);
    assert(ti < self.tasks.items.len);
    const saved = self.next_local;
    const n_loc: u16 = if (is_set)
        2
    else if (is_dyadic and ctx.col_var != ir_types.invalid_u16)
        4
    else if (ctx.col_var != ir_types.invalid_u16)
        2
    else if (is_dyadic)
        3
    else
        4;
    const base = self.alloc_locals(n_loc) orelse return;
    self.hf_ctxs.items[cidx].saved_local = saved;
    self.hf_ctxs.items[cidx].acc_slot = base;
    self.hf_ctxs.items[cidx].key_slot = base + 1;
    if (n_loc >= 3) self.hf_ctxs.items[cidx].fun_slot = base + 2;
    if (n_loc >= 4) self.hf_ctxs.items[cidx].elem_slot = base + 3;
    self.tasks.items[ti].step = 1;
    try self.push_expr_lazy(ctx.base_expr, ctx.primed, false, ctx.call_bl);
}

pub fn step_ho_fold(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const cidx: usize = t.aux1;
    assert(cidx < self.hf_ctxs.items.len);
    const ctx = self.hf_ctxs.items[cidx];
    const is_set = ctx.id == .fold_set;
    const is_dyadic = ctx.op_kind == .builtin and ctx.op_builtin == .dyadic_add;
    if (t.step == 0) return step_ho_fold_init(self, ti, cidx, ctx, is_set, is_dyadic);
    if (t.step == 1) {
        if (is_dyadic and ctx.col_var != ir_types.invalid_u16) {
            return emit_ho_fold_dyadic_var(self, cidx, ctx, t.expr);
        }
        _ = try self.emit_loc(.store_local, ctx.acc_slot, t.expr);
        self.tasks.items[ti].step = 2;
        try self.push_expr_lazy(ctx.col_expr, ctx.primed, false, ctx.call_bl);
        return;
    }
    if (t.step == 2) {
        if (is_set) {
            _ = try self.emit(.{ .op = .check_set }, t.expr);
        } else {
            if (is_dyadic and ctx.id == .fold_function_on_set) {
                _ = try self.emit(.{ .op = .check_set, .flags = 1 }, t.expr);
            }
            _ = try self.emit_loc(.store_local, ctx.fun_slot, t.expr);
            if (ctx.id == .fold_function_on_set) {
                self.tasks.items[ti].step = 3;
                try self.push_expr_lazy(ctx.set_expr, ctx.primed, false, ctx.call_bl);
                return;
            }
            _ = try self.emit_loc(.load_local, ctx.fun_slot, t.expr);
        }
        self.tasks.items[ti].step = 4;
        return;
    }
    if (t.step == 3) {
        _ = try self.emit(.{ .op = .check_set }, t.expr);
        self.tasks.items[ti].step = 4;
        return;
    }
    if (t.step == 4) {
        if (is_dyadic) return emit_ho_fold_dyadic_loop(self, cidx, ctx, t.expr);
        return step_ho_fold_loop(self, ti, cidx, ctx, t.expr);
    }
    if (t.step == 5) {
        self.binds.shrinkRetainingCapacity(ctx.bind_base);
        self.inline_depth -= 1;
    }
    _ = try self.emit_loc(.store_local, ctx.acc_slot, t.expr);
    _ = try self.emit_loc(.iter_next, ctx.loop_pc, t.expr);
    self.patch_b(ctx.ipc);
    _ = try self.emit_loc(.load_local, ctx.acc_slot, t.expr);
    self.pop_ctx_task(&self.hf_ctxs, cidx, ctx.saved_local);
}

pub fn try_compile_fold_filter(self: *Compiler, ti: usize) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    return false;
}

fn try_compile_fold_filter_inner(
    self: *Compiler,
    ti: usize,
    is_set: bool,
    bin_op: Op,
    args: []const ExprId,
    sf_expr: ExprId,
) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(ci.tags[sf_expr] == .set_filter);
    const t = self.tasks.items[ti];
    const cidx: u32 = @intCast(self.ff_ctxs.items.len);
    try self.ff_ctxs.append(self.gpa, .{
        .is_set = is_set,
        .bin_op = bin_op,
        .base_expr = args[1],
        .fun_expr = if (is_set) invalid else args[2],
        .outer_bind = t.bind_limit,
        .sf_sym = ci.a[sf_expr],
        .sf_set = ci.b[sf_expr],
        .sf_pred = ci.c[sf_expr],
        .sf_bind = t.bind_limit,
    });
    self.tasks.items[ti] = .{
        .kind = .fold_filter,
        .expr = t.expr,
        .primed = t.primed,
        .aux1 = cidx,
    };
    return true;
}

pub fn step_fold_filter(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const cidx: usize = t.aux1;
    assert(t.kind == .fold_filter);
    assert(cidx < self.ff_ctxs.items.len);
    const ctx = self.ff_ctxs.items[cidx];
    if (t.step == 0) {
        const saved = self.next_local;
        const vbase = self.alloc_locals(if (ctx.is_set) 2 else 3) orelse return;
        self.ff_ctxs.items[cidx].saved_local = saved;
        self.ff_ctxs.items[cidx].acc_slot = vbase;
        self.tasks.items[ti].step = 1;
        try self.push_expr_lazy(ctx.base_expr, t.primed, false, ctx.outer_bind);
        return;
    }
    if (t.step == 1) {
        _ = try self.emit_loc(.store_local, ctx.acc_slot, t.expr);
        if (!ctx.is_set) {
            self.tasks.items[ti].step = 2;
            try self.push_expr_lazy(ctx.fun_expr, t.primed, false, ctx.outer_bind);
            return;
        }
        self.tasks.items[ti].step = 3;
        try self.push_expr_lazy(ctx.sf_set, t.primed, false, ctx.sf_bind);
        return;
    }
    if (t.step == 2) {
        _ = try self.emit(.{ .op = .dup }, t.expr);
        _ = try self.emit(.{ .op = .domain, .a = 1 }, t.expr);
        _ = try self.emit(.{ .op = .pop }, t.expr);
        _ = try self.emit_loc(.store_local, ctx.acc_slot + 2, t.expr);
        self.tasks.items[ti].step = 3;
        try self.push_expr_lazy(ctx.sf_set, t.primed, false, ctx.sf_bind);
        return;
    }
    const key_slot = ctx.acc_slot + 1;
    if (t.step == 3) {
        _ = try self.emit(.{ .op = .check_set }, t.expr);
        const ipc = try self.emit(.{ .op = .iter_push, .a = key_slot }, t.expr);
        const loop_pc = self.rel_pc();
        const bbase: u32 = @intCast(self.binds.items.len);
        const head = (try self.bind_slot(ctx.sf_sym, ctx.sf_bind, key_slot)) orelse return;
        self.ff_ctxs.items[cidx].ipc = ipc;
        self.ff_ctxs.items[cidx].loop_pc = loop_pc;
        self.ff_ctxs.items[cidx].bind_base = bbase;
        self.tasks.items[ti].step = 4;
        try self.push_expr_lazy(ctx.sf_pred, t.primed, false, head);
        return;
    }
    self.binds.shrinkRetainingCapacity(ctx.bind_base);
    const skip_pc = try self.emit_op(.jmp_false, t.expr);
    if (ctx.is_set) {
        _ = try self.emit_loc(.load_local, key_slot, t.expr);
    } else {
        _ = try self.emit_loc(.load_local, ctx.acc_slot + 2, t.expr);
        _ = try self.emit_loc(.load_local, key_slot, t.expr);
        _ = try self.emit_loc(.fcn_apply, 1, t.expr);
    }
    _ = try self.emit_loc(.load_local, ctx.acc_slot, t.expr);
    _ = try self.emit(.{ .op = ctx.bin_op, .a = 2 }, t.expr);
    _ = try self.emit_loc(.store_local, ctx.acc_slot, t.expr);
    self.patch_a(skip_pc);
    _ = try self.emit_loc(.iter_next, ctx.loop_pc, t.expr);
    self.patch_b(ctx.ipc);
    _ = try self.emit_loc(.load_local, ctx.acc_slot, t.expr);
    self.pop_ctx_task(&self.ff_ctxs, cidx, ctx.saved_local);
}

comptime {
    _ = CoreOp;
}

test {
    _ = @import("general_ir_comp_dyadic.zig");
}
