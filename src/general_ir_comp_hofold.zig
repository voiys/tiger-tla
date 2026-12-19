//! Compiler builtins, higher-order sequence ops and fold filters.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const intern = @import("intern.zig");
const invalid = intern.invalid_id;
const stdlib = @import("stdlib.zig");
const eval = @import("eval.zig");
const ModelEnv = eval.ModelEnv;
const ir_match = @import("general_ir_match.zig");
const is_vm_pure_builtin = ir_match.is_vm_pure_builtin;
const is_parallel_unsafe_builtin = ir_match.is_parallel_unsafe_builtin;
const ir_types = @import("general_ir_types.zig");
const invalid_pc = ir_types.invalid_pc;
const Op = ir_types.Op;
const Inst = ir_types.Inst;
const general_ir = @import("general_ir.zig");
const max_mask_vars = general_ir.max_mask_vars;
const ir_common = @import("general_ir_common.zig");
const is_vm_fold_builtin = ir_common.is_vm_fold_builtin;
const max_inline_depth = ir_common.max_inline_depth;
const max_rec_defs = ir_common.max_rec_defs;
const ir_comp = @import("general_ir_comp.zig");
const Compiler = ir_comp.Compiler;
const ir_comp_ctx = @import("general_ir_comp_ctx.zig");
const HoFoldCtx = ir_comp_ctx.HoFoldCtx;
const HoSeqKind = ir_comp_ctx.HoSeqKind;
const ir_vm = @import("general_ir_vm.zig");
const domain_loop_flag = ir_vm.domain_loop_flag;
const is_memo_worthy_op = Compiler.is_memo_worthy_op;

pub fn rec_op_read_var(inst: Inst) ?u16 {
    assert(@backingInt(inst.op) < std.enums.values(Op).len);
    assert(max_mask_vars == 64);
    return switch (inst.op) {
        .load_cur_var, .check_cur_fcn => inst.a,
        .load_cur_var_idx1,
        .load_cur_var_idx2,
        .load_cur_var_field,
        .load_cur_var_idx1_field,
        .load_cur_var_idx2_field,
        => if ((inst.flags & 1) == 0) inst.a else null,
        else => null,
    };
}

pub fn rec_op_impure(inst: Inst) bool {
    assert(@backingInt(inst.op) < std.enums.values(Op).len);
    assert(max_rec_defs <= std.math.maxInt(u16));
    return switch (inst.op) {
        .load_cur_var_idx1, .load_cur_var_idx2, .load_cur_var_field => (inst.flags & 1) != 0,
        .load_cur_var_idx1_field, .load_cur_var_idx2_field => (inst.flags & 1) != 0,
        .load_nxt_var, .eq_cur_nxt_var, .eq_nxt_var_except1, .eq_fcn_except1 => true,
        .load_cur_slot, .bit_test_slot, .eq_cur_bitset_const, .in_cur_bitset => true,
        .check_packed_type, .check_packed_type_idx1, .load_packed_const => true,
        .load_schema_dom_idx1, .assign_nxt, .assign_nxt_set_add, .bitset_nxt_upd => true,
        .assign_nxt_in, .unchanged_var, .unchanged_mask, .emit_action => true,
        .fallback_ast, .eval_enabled, .load_def_cache => true,
        .call_builtin => is_parallel_unsafe_builtin(stdlib.table[inst.a].info),
        else => false,
    };
}

pub fn mark_pure_rec_defs(self: *Compiler) void {
    const count = self.rec_defs.items.len;
    assert(count <= max_rec_defs);
    assert(self.code.items.len == self.spans.items.len);
    if (count == 0) return;
    var impure: [max_rec_defs]bool = @splat(false);
    var rmask: [max_rec_defs]u64 = @splat(0);
    for (self.rec_defs.items, 0..) |rd, i| {
        if (rd.entry == invalid_pc or rd.arity > 4 or rd.kind == .enabled_act or rd.primed) {
            impure[i] = true;
            continue;
        }
        for (self.code.items[rd.entry..][0..rd.code_len]) |inst| {
            if (rec_op_read_var(inst)) |vi| {
                if (vi >= max_mask_vars) {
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
                if (inst.flags != 0 or impure[inst.a]) {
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
    assert(self.env.frozen);
    assert(self.rec_defs.items.len <= max_rec_defs);
    var idx: usize = 0;
    while (idx < self.rec_defs.items.len) : (idx += 1) {
        try self.compile_one_rec_def(idx);
    }
    self.mark_pure_rec_defs();
}

pub fn is_cache_worthy_const(env: *const ModelEnv, d: DefId) bool {
    assert(d < env.store.defs.items.len);
    const def = env.def_of(d);
    if (def.body == invalid or def.is_recursive) return false;
    assert(def.body < env.store.nodes.items.len);
    return switch (env.node(def.body)) {
        .set_filter, .set_map, .fcn_def => true,
        .op => |o| o.kind == .big_union,
        else => false,
    };
}

pub fn is_cheap_set_expr(env: *const ModelEnv, n: NodeId) bool {
    assert(n != invalid);
    assert(n < env.store.nodes.items.len);
    return switch (env.node(n)) {
        .ident => true,
        .op => |o| switch (o.kind) {
            .powerset, .dot_dot, .cross, .fcn_set, .set_enum, .cup, .cap, .set_diff => true,
            else => false,
        },
        .record_set => true,
        else => false,
    };
}

pub fn compile_builtin(
    self: *Compiler,
    ti: usize,
    bi: u32,
    args: []const NodeId,
) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const info = stdlib.table[bi].info;
    assert(bi < stdlib.table.len);
    assert(t.kind == .expr);
    assert(t.env < self.env.cells.items.len);
    if (args.len != info.arity) {
        self.aborted = true;
        return;
    }
    if (info.kind == .constant) {
        const cv = stdlib.call(&self.env.ctx, info.id, &.{}) catch {
            self.aborted = true;
            return;
        };
        try self.emit_const_and_pop(cv, t.node);
        return;
    }
    if (is_vm_fold_builtin(self.env, info, args)) {
        return self.compile_fold_builtin(ti, info.id, args);
    }
    if (info.id == .cardinality and args.len == 1) {
        if (try self.try_compile_card_filter(ti, args[0])) return;
    }
    if (try self.try_compile_ho_seq(ti, info.id, args)) return;
    if (try self.try_compile_ho_fold(ti, info.id, args)) return;
    const is_assert = info.id == .assert_op;
    if (!is_assert and !is_vm_pure_builtin(info)) {
        self.aborted = true;
        return;
    }
    if (t.step == 0) {
        self.tasks.items[ti].step = 1;
        var k = args.len;
        while (k > 0) {
            k -= 1;
            try self.push_child(t, .{ .kind = .expr, .node = args[k] });
        }
        return;
    }
    _ = self.tasks.pop();
    if (is_assert) {
        _ = try self.emit(.{ .op = .assert_true }, t.node);
    } else {
        _ = try self.emit_ab(.call_builtin, @backingInt(info.id), info.arity, t.node);
    }
}

pub fn try_compile_ho_seq(
    self: *Compiler,
    ti: usize,
    id: stdlib.Fn,
    args: []const NodeId,
) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    const kind: HoSeqKind = switch (id) {
        .select_seq => .select_seq,
        .select_in_seq => .select_in_seq,
        .select_last_in_seq => .select_last_in_seq,
        .sort_seq => .sort_seq,
        .set_to_sort_seq => .set_to_sort_seq,
        else => return false,
    };
    const t = self.tasks.items[ti];
    assert(args.len == 2);
    const arity: u8 = if (kind == .sort_seq or kind == .set_to_sort_seq) 2 else 1;
    if (self.inline_depth >= max_inline_depth) return false;
    const ro = self.resolve_op_arg(args[1], t.env, t.bind_limit, arity) orelse return false;
    if (ro.kind == .bin_op) return false;
    const ci: u32 = @intCast(self.ho_ctxs.items.len);
    try self.ho_ctxs.append(self.gpa, .{
        .kind = kind,
        .seq_node = args[0],
        .op_kind = switch (ro.kind) {
            .lambda => .lambda,
            .def_ref => .def_ref,
            .bin_op => unreachable,
        },
        .op_node = ro.node,
        .op_def = ro.def_id,
        .op_env = ro.env,
        .op_bl = ro.bl,
        .call_env = t.env,
        .call_bl = t.bind_limit,
        .primed = t.primed,
    });
    self.tasks.items[ti] = t.child(.{ .kind = .ho_seq, .node = t.node, .aux1 = ci });
    return true;
}

pub fn step_ho_seq(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci: usize = t.aux1;
    assert(ci < self.ho_ctxs.items.len);
    const ctx = self.ho_ctxs.items[ci];
    if (t.step == 0) {
        const saved = self.next_local;
        const is_sort = ctx.kind == .sort_seq or ctx.kind == .set_to_sort_seq;
        const n_slots: u16 = if (is_sort) 2 else 1;
        const s0 = self.alloc_locals(n_slots) orelse return;
        self.ho_ctxs.items[ci].saved_local = saved;
        self.ho_ctxs.items[ci].slot0 = s0;
        self.ho_ctxs.items[ci].slot1 = if (n_slots == 2) s0 + 1 else s0;
        if (ctx.kind == .select_seq) {
            _ = try self.emit(.{ .op = .build_begin, .flags = 3 }, t.node);
        }
        self.tasks.items[ti].step = 1;
        try self.push_at(.expr, ctx.seq_node, ctx.call_env, ctx.primed, ctx.call_bl);
        return;
    }
    if (t.step == 1) return self.step_ho_seq_body(ti, ci);
    self.binds.shrinkRetainingCapacity(ctx.bind_base);
    self.inline_depth -= 1;
    switch (ctx.kind) {
        .select_seq => {
            _ = try self.emit_loc(.build_push_filter, ctx.slot0, t.node);
            _ = try self.emit_loc(.iter_next, ctx.body_rel, t.node);
            self.patch_b(ctx.patch_pc);
            _ = try self.emit_op(.build_end, t.node);
        },
        .select_in_seq, .select_last_in_seq => {
            const ipc = try self.emit(.{
                .op = .select_idx_next,
                .flags = @intFromBool(ctx.kind == .select_last_in_seq),
                .a = ctx.body_rel,
            }, t.node);
            self.patch_b(ctx.patch_pc);
            self.patch_b(ipc);
        },
        .sort_seq, .set_to_sort_seq => {
            _ = try self.emit(.{
                .op = .sort_step,
                .a = ctx.body_rel,
                .b = ctx.slot0,
                .c = ctx.slot1,
            }, t.node);
            self.patch_b(ctx.patch_pc);
        },
    }
    self.pop_ctx_task(&self.ho_ctxs, ci, ctx.saved_local);
}

pub fn step_ho_seq_body(self: *Compiler, ti: usize, ci: usize) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    assert(ci < self.ho_ctxs.items.len);
    const t = self.tasks.items[ti];
    const ctx = self.ho_ctxs.items[ci];
    const ppc: u32 = switch (ctx.kind) {
        .select_seq, .select_in_seq, .select_last_in_seq => try self.emit(.{
            .op = .seq_iter_push,
            .flags = switch (ctx.kind) {
                .select_seq => 0,
                .select_in_seq => 2,
                else => 3,
            },
            .a = ctx.slot0,
        }, t.node),
        .sort_seq, .set_to_sort_seq => try self.emit(.{
            .op = .sort_begin,
            .flags = @intFromBool(ctx.kind == .set_to_sort_seq),
            .a = ctx.slot0,
            .c = ctx.slot1,
        }, t.node),
    };
    self.ho_ctxs.items[ci].patch_pc = ppc;
    self.ho_ctxs.items[ci].body_rel = self.rel_pc();
    self.ho_ctxs.items[ci].bind_base = @intCast(self.binds.items.len);
    const op_b = (try self.bind_op_slots(
        ctx.op_kind,
        ctx.op_node,
        ctx.op_def,
        ctx.op_bl,
        &.{ ctx.slot0, ctx.slot1 },
    )) orelse return;
    self.inline_depth += 1;
    self.tasks.items[ti].step = 2;
    try self.push_at(.expr, op_b.body, ctx.op_env, ctx.primed, op_b.head);
}

pub fn resolve_pure_bin_builtin(self: *const Compiler, arg: NodeId, env: u32, bl: u16) ?stdlib.Fn {
    assert(arg != invalid);
    assert(env < self.env.cells.items.len);
    const id = switch (self.env.node(arg)) {
        .ident => |i| i,
        else => return null,
    };
    if (id.module_alias == invalid and self.lookup_bind(id.name, bl) != null) return null;
    const res = self.env.resolve_ref(id.name, id.module_alias, env, &.{}) catch return null;
    if (res.kind == .builtin) {
        const info = stdlib.table[res.builtin].info;
        return if (info.arity == 2 and is_vm_pure_builtin(info)) info.id else null;
    }
    if (res.kind != .sym or res.sym.kind != .def) return null;
    const ov = self.env.def_over.get(res.sym.id) orelse return null;
    if (!self.env.override_applies(ov, self.env.scope_of(env), id.module_alias != invalid)) {
        return null;
    }
    if (ov.builtin == invalid) return null;
    const info = stdlib.table[ov.builtin].info;
    return if (info.arity == 2 and is_vm_pure_builtin(info)) info.id else null;
}

pub fn try_compile_ho_fold(
    self: *Compiler,
    ti: usize,
    id: stdlib.Fn,
    args: []const NodeId,
) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    const is_fold = id == .fold_function or id == .fold_function_on_set or id == .fold_set;
    if (!is_fold or args.len < 3) return false;
    const t = self.tasks.items[ti];
    if (self.inline_depth >= max_inline_depth) return false;
    const b_op = self.resolve_pure_bin_builtin(args[0], t.env, t.bind_limit);
    const ro_opt = if (b_op == null)
        self.resolve_op_arg(args[0], t.env, t.bind_limit, 2)
    else
        null;
    if (b_op == null and ro_opt == null) return false;
    assert(id != .fold_function_on_set or args.len == 4);
    const ci: u32 = @intCast(self.hf_ctxs.items.len);
    var ctx: HoFoldCtx = .{
        .id = id,
        .base_node = args[1],
        .col_node = args[2],
        .set_node = if (id == .fold_function_on_set) args[3] else invalid,
        .op_kind = if (b_op != null) .builtin else switch (ro_opt.?.kind) {
            .lambda => .lambda,
            .def_ref => .def_ref,
            .bin_op => .bin_op,
        },
        .op_builtin = b_op orelse .plus,
        .op_bin = if (ro_opt) |ro| ro.bin_op else .add,
        .call_env = t.env,
        .call_bl = t.bind_limit,
        .primed = t.primed,
    };
    if (ro_opt) |ro| {
        ctx.op_node = ro.node;
        ctx.op_def = ro.def_id;
        ctx.op_scope = ro.scope;
        ctx.op_env = ro.env;
        ctx.op_bl = ro.bl;
    }
    try self.hf_ctxs.append(self.gpa, ctx);
    self.tasks.items[ti] = t.child(.{ .kind = .ho_fold, .node = t.node, .aux1 = ci });
    return true;
}

pub fn step_ho_fold(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci: usize = t.aux1;
    assert(ci < self.hf_ctxs.items.len);
    const ctx = self.hf_ctxs.items[ci];
    if (t.step == 0) {
        const is_set = ctx.id == .fold_set;
        const saved = self.next_local;
        const s0 = self.alloc_locals(if (is_set) 2 else 4) orelse return;
        self.hf_ctxs.items[ci].saved_local = saved;
        self.hf_ctxs.items[ci].acc_slot = s0;
        self.hf_ctxs.items[ci].key_slot = s0 + 1;
        self.hf_ctxs.items[ci].elem_slot = if (is_set) s0 + 1 else s0 + 2;
        self.hf_ctxs.items[ci].fun_slot = if (is_set) s0 else s0 + 3;
        self.tasks.items[ti].step = 1;
        try self.push_at(.expr, ctx.base_node, ctx.call_env, ctx.primed, ctx.call_bl);
        return;
    }
    if (t.step == 1) {
        _ = try self.emit_loc(.store_local, ctx.acc_slot, t.node);
        self.tasks.items[ti].step = 2;
        try self.push_at(.expr, ctx.col_node, ctx.call_env, ctx.primed, ctx.call_bl);
        return;
    }
    if (t.step == 2) return self.step_ho_fold_col(ti, ci);
    if (t.step == 3) return self.step_ho_fold_body(ti, ci);
    self.binds.shrinkRetainingCapacity(ctx.bind_base);
    self.inline_depth -= 1;
    _ = try self.emit_loc(.store_local, ctx.acc_slot, t.node);
    _ = try self.emit_loc(.iter_next, ctx.loop_pc, t.node);
    self.patch_b(ctx.ipc);
    _ = try self.emit_loc(.load_local, ctx.acc_slot, t.node);
    self.pop_ctx_task(&self.hf_ctxs, ci, ctx.saved_local);
}

pub fn step_ho_fold_col(self: *Compiler, ti: usize, ci: usize) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    assert(ci < self.hf_ctxs.items.len);
    const t = self.tasks.items[ti];
    const ctx = self.hf_ctxs.items[ci];
    if (ctx.id == .fold_function) {
        _ = try self.emit(.{ .op = .dup }, t.node);
        _ = try self.emit(.{ .op = .store_local, .a = ctx.fun_slot }, t.node);
        return self.step_ho_fold_body(ti, ci);
    }
    if (ctx.id == .fold_function_on_set) {
        _ = try self.emit(.{ .op = .dup }, t.node);
        _ = try self.emit(.{ .op = .domain, .a = 1 }, t.node);
        _ = try self.emit(.{ .op = .pop }, t.node);
        _ = try self.emit(.{ .op = .store_local, .a = ctx.fun_slot }, t.node);
        self.tasks.items[ti].step = 3;
        try self.push_at(.expr, ctx.set_node, ctx.call_env, ctx.primed, ctx.call_bl);
        return;
    }
    assert(ctx.id == .fold_set);
    return self.step_ho_fold_body(ti, ci);
}

pub fn step_ho_fold_body(self: *Compiler, ti: usize, ci: usize) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    assert(ci < self.hf_ctxs.items.len);
    const t = self.tasks.items[ti];
    const ctx = self.hf_ctxs.items[ci];
    const is_dom_fold = ctx.id == .fold_function;
    if (!is_dom_fold) _ = try self.emit(.{ .op = .check_set }, t.node);
    const ipc = try self.emit(.{
        .op = .iter_push,
        .flags = if (is_dom_fold) domain_loop_flag else 0,
        .a = ctx.key_slot,
    }, t.node);
    const loop_pc = self.rel_pc();
    if (ctx.id != .fold_set) {
        _ = try self.emit(.{ .op = .load_local, .a = ctx.fun_slot }, t.node);
        _ = try self.emit(.{ .op = .load_local, .a = ctx.key_slot }, t.node);
        _ = try self.emit(.{ .op = .fcn_apply, .a = 1 }, t.node);
        _ = try self.emit(.{ .op = .store_local, .a = ctx.elem_slot }, t.node);
    }
    if (ctx.op_kind == .builtin or ctx.op_kind == .bin_op) {
        return self.finish_ho_fold_call(ctx, ipc, loop_pc, t.node, null);
    }
    if (ctx.op_kind == .def_ref and ctx.op_bl == 0 and !ctx.primed and
        ctx.op_scope < self.env.scopes_frozen and
        self.env.def_level.items[ctx.op_def] == 0 and
        is_memo_worthy_op(self.env, ctx.op_def))
    {
        if (try self.get_or_register_rec_def(ctx.op_def, ctx.op_scope, 2, false)) |rid| {
            return self.finish_ho_fold_call(ctx, ipc, loop_pc, t.node, rid);
        }
    }
    self.hf_ctxs.items[ci].ipc = ipc;
    self.hf_ctxs.items[ci].loop_pc = loop_pc;
    self.hf_ctxs.items[ci].bind_base = @intCast(self.binds.items.len);
    const op_b = (try self.bind_op_slots(
        ctx.op_kind,
        ctx.op_node,
        ctx.op_def,
        ctx.op_bl,
        &.{ ctx.elem_slot, ctx.acc_slot },
    )) orelse return;
    self.inline_depth += 1;
    self.tasks.items[ti].step = 4;
    try self.push_at(.expr, op_b.body, ctx.op_env, ctx.primed, op_b.head);
}

pub fn finish_ho_fold_call(
    self: *Compiler,
    ctx: HoFoldCtx,
    ipc: u32,
    loop_pc: u16,
    span: NodeId,
    rec_id: ?u16,
) error{OutOfMemory}!void {
    assert(self.hf_ctxs.items.len > 0);
    assert(ipc < self.code.items.len);
    _ = try self.emit_loc(.load_local, ctx.elem_slot, span);
    _ = try self.emit_loc(.load_local, ctx.acc_slot, span);
    if (rec_id) |rid| {
        _ = try self.emit_loc(.call_def, rid, span);
    } else if (ctx.op_kind == .bin_op) {
        _ = try self.emit(.{ .op = ctx.op_bin, .a = 2 }, span);
    } else {
        _ = try self.emit_ab(.call_builtin, @backingInt(ctx.op_builtin), 2, span);
    }
    _ = try self.emit_loc(.store_local, ctx.acc_slot, span);
    _ = try self.emit_loc(.iter_next, loop_pc, span);
    self.patch_b(ipc);
    _ = try self.emit_loc(.load_local, ctx.acc_slot, span);
    self.pop_ctx_task(&self.hf_ctxs, self.hf_ctxs.items.len - 1, ctx.saved_local);
}

pub fn try_compile_fold_filter(
    self: *Compiler,
    ti: usize,
    id: stdlib.Fn,
    bin_op: Op,
    args: []const NodeId,
) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    assert(id == .fold_set or id == .fold_function_on_set);
    const t = self.tasks.items[ti];
    const is_set = id == .fold_set;
    const set_arg = if (is_set) args[2] else args[3];
    const src = (try self.resolve_quant_filter_src(set_arg, t)) orelse return false;
    const sf_name = self.env.str_ids(src.bound.names)[0];
    const fvar: u32 = if (!is_set and !t.primed)
        (self.as_cur_var_id(args[2], t.env, t.bind_limit) orelse invalid)
    else
        invalid;
    const ci: u32 = @intCast(self.ff_ctxs.items.len);
    try self.ff_ctxs.append(self.gpa, .{
        .is_set = is_set,
        .bin_op = bin_op,
        .base_node = args[1],
        .fun_node = if (is_set) invalid else args[2],
        .outer_env = t.env,
        .outer_bind = t.bind_limit,
        .fvar = fvar,
        .sf_name = sf_name,
        .sf_set = src.bound.set_node,
        .sf_pred = src.pred,
        .sf_env = src.env,
        .sf_bind = src.bind,
    });
    _ = self.tasks.pop();
    if (src.pushed_apply) try self.push_apply_cleanup(src.apply_bbase);
    try self.push_task(.{
        .kind = .fold_filter,
        .node = t.node,
        .primed = t.primed,
        .aux1 = ci,
    });
    return true;
}

pub fn step_fold_filter(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci: usize = t.aux1;
    assert(ci < self.ff_ctxs.items.len);
    if (t.step <= 2) return self.step_fold_filter_init(ti, ci);
    if (t.step == 3) return self.step_fold_filter_pred(ti, ci);
    const ctx = self.ff_ctxs.items[ci];
    self.binds.shrinkRetainingCapacity(ctx.bind_base);
    const skip_pc = try self.emit_op(.jmp_false, t.node);
    const key_slot = ctx.acc_slot + 1;
    if (ctx.is_set) {
        _ = try self.emit_loc(.load_local, key_slot, t.node);
    } else if (ctx.fvar != invalid) {
        _ = try self.emit_loc(.load_local, key_slot, t.node);
        _ = try self.emit_loc(.load_cur_var_idx1, @intCast(ctx.fvar), t.node);
    } else {
        _ = try self.emit_loc(.load_local, ctx.acc_slot + 2, t.node);
        _ = try self.emit_loc(.load_local, key_slot, t.node);
        _ = try self.emit_loc(.fcn_apply, 1, t.node);
    }
    _ = try self.emit_loc(.load_local, ctx.acc_slot, t.node);
    _ = try self.emit_loc(ctx.bin_op, 2, t.node);
    _ = try self.emit_loc(.store_local, ctx.acc_slot, t.node);
    self.patch_a(skip_pc);
    _ = try self.emit_loc(.iter_next, ctx.loop_pc, t.node);
    self.patch_b(ctx.ipc);
    _ = try self.emit_loc(.load_local, ctx.acc_slot, t.node);
    self.pop_ctx_task(&self.ff_ctxs, ci, ctx.saved_local);
}

pub fn step_fold_filter_init(self: *Compiler, ti: usize, ci: usize) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    assert(ci < self.ff_ctxs.items.len);
    const t = self.tasks.items[ti];
    const ctx = self.ff_ctxs.items[ci];
    if (t.step == 0) {
        const saved = self.next_local;
        const vbase = self.alloc_locals(3) orelse return;
        self.ff_ctxs.items[ci].saved_local = saved;
        self.ff_ctxs.items[ci].acc_slot = vbase;
        self.tasks.items[ti].step = 1;
        try self.push_at(.expr, ctx.base_node, ctx.outer_env, t.primed, ctx.outer_bind);
        return;
    }
    if (t.step == 1) {
        _ = try self.emit(.{ .op = .store_local, .a = ctx.acc_slot }, t.node);
        if (!ctx.is_set and ctx.fvar == invalid) {
            self.tasks.items[ti].step = 2;
            try self.push_at(.expr, ctx.fun_node, ctx.outer_env, t.primed, ctx.outer_bind);
            return;
        }
        if (!ctx.is_set) {
            _ = try self.emit(.{ .op = .check_cur_fcn, .a = @intCast(ctx.fvar) }, t.node);
        }
    } else {
        _ = try self.emit(.{ .op = .dup }, t.node);
        _ = try self.emit(.{ .op = .domain, .a = 1 }, t.node);
        _ = try self.emit(.{ .op = .pop }, t.node);
        _ = try self.emit(.{ .op = .store_local, .a = ctx.acc_slot + 2 }, t.node);
    }
    self.tasks.items[ti].step = 3;
    try self.push_at(.expr, ctx.sf_set, ctx.sf_env, t.primed, ctx.sf_bind);
}
