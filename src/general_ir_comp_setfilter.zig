//! Compiler set filters, map filters, set builders and LET.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const AstStore = ast.AstStore;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const intern = @import("intern.zig");
const StrId = intern.StrId;
const invalid = intern.invalid_id;
const ir_types = @import("general_ir_types.zig");
const invalid_pc = ir_types.invalid_pc;
const ir_common = @import("general_ir_common.zig");
const match_rec_set_extrema = ir_common.match_rec_set_extrema;
const max_inline_depth = ir_common.max_inline_depth;
const ir_comp = @import("general_ir_comp.zig");
const Compiler = ir_comp.Compiler;
const ir_comp_ctx = @import("general_ir_comp_ctx.zig");
const SetFilterPairCtx = ir_comp_ctx.SetFilterPairCtx;
const Task = ir_comp_ctx.Task;
const ir_comp_pure = @import("general_ir_comp_pure.zig");
const BindRange = ir_comp_pure.BindRange;
const ir_vm = @import("general_ir_vm.zig");
const domain_loop_flag = ir_vm.domain_loop_flag;

pub fn find_choose_hoist(
    self: *Compiler,
    body: NodeId,
    elem_name: StrId,
    env_id: u32,
    bind_limit: u16,
) error{OutOfMemory}!NodeId {
    assert(body != invalid);
    assert(elem_name != invalid);
    var stk: [16]NodeId = undefined;
    var sp: usize = 1;
    stk[0] = body;
    while (sp > 0) {
        sp -= 1;
        const n = self.env.node(stk[sp]);
        if (n != .op) continue;
        const args = self.env.node_ids(n.op.args);
        if (n.op.kind == .and_op or n.op.kind == .conj_list) {
            for (args) |a| {
                if (sp < stk.len) {
                    stk[sp] = a;
                    sp += 1;
                }
            }
            continue;
        }
        if (n.op.kind == .eq and args.len == 2) {
            for (args) |side| {
                const sn = self.env.node(side);
                const worthy = sn == .apply or sn == .set_filter or sn == .set_map or
                    sn == .choose or sn == .quant or sn == .let_in;
                if (!worthy) continue;
                if (self.node_mentions_name(side, elem_name)) continue;
                if (try self.expr_is_pure_guard(side, env_id, bind_limit)) return side;
            }
        }
    }
    assert(sp == 0);
    return invalid;
}

pub fn bind_single_bound(
    self: *Compiler,
    b: ast.Bound,
    vslot: u16,
    arity: u8,
    parent_head: u16,
) error{OutOfMemory}!?BindRange {
    assert(b.names.len > 0);
    const bbase: u32 = @intCast(self.binds.items.len);
    var head = parent_head;
    const nms = self.env.str_ids(b.names);
    if (arity > 0) {
        var k: u16 = 0;
        while (k < arity) : (k += 1) {
            head = (try self.bind_slot(nms[k], head, vslot + 1 + k)) orelse return null;
        }
    } else {
        head = (try self.bind_slot(nms[0], head, vslot)) orelse return null;
    }
    assert(self.binds.items.len > bbase);
    return .{ .base = bbase, .head = head };
}

pub fn try_compile_set_filter_pair(
    self: *Compiler,
    ti: usize,
    b: ast.Bound,
    pred: NodeId,
) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    assert(pred != invalid);
    assert(!b.is_tuple);
    assert(b.names.len == 1);
    const t = self.tasks.items[ti];
    const elem_name = self.env.str_ids(b.names)[0];
    var has_exists = false;
    const pm_opt = self.match_pair_in_edge_set(pred, elem_name) orelse
        blk: {
            has_exists = true;
            break :blk self.match_exists_pair_in_edge_set(pred, elem_name);
        };
    const ctx: SetFilterPairCtx = if (pm_opt) |pm| .{
        .has_exists = has_exists,
        .vset_node = b.set_node,
        .key_or_s_node = pm.key_node,
        .edge_node = pm.edge_node,
        .env = t.env,
        .bind_limit = t.bind_limit,
        .primed = t.primed,
    } else .{
        .has_exists = false,
        .is_key_in_set = true,
        .vset_node = b.set_node,
        .key_or_s_node = self.match_elem_first_in_set(pred, elem_name) orelse return false,
        .edge_node = invalid,
        .env = t.env,
        .bind_limit = t.bind_limit,
        .primed = t.primed,
    };
    const ci: u32 = @intCast(self.sfp_ctxs.items.len);
    try self.sfp_ctxs.append(self.gpa, ctx);
    _ = self.tasks.pop();
    try self.push_task(.{
        .kind = .set_filter_pair,
        .node = t.node,
        .primed = t.primed,
        .aux1 = ci,
    });
    return true;
}

pub fn init_set_filter_pair(self: *Compiler, ti: usize, ci: usize) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    assert(ci < self.sfp_ctxs.items.len);
    const ctx = self.sfp_ctxs.items[ci];
    assert(ctx.vset_node != invalid);
    const saved = self.next_local;
    const nloc: u16 = if (ctx.has_exists) 4 else if (ctx.is_key_in_set) 3 else 2;
    const base = self.alloc_locals(nloc) orelse return;
    self.sfp_ctxs.items[ci].saved_local = saved;
    self.sfp_ctxs.items[ci].vset_slot = base;
    self.sfp_ctxs.items[ci].c_slot = base + 1;
    if (ctx.has_exists) {
        self.sfp_ctxs.items[ci].eset_slot = base + 2;
        self.sfp_ctxs.items[ci].v_slot = base + 3;
    } else if (ctx.is_key_in_set) {
        self.sfp_ctxs.items[ci].v_slot = base + 2;
    }
    self.tasks.items[ti].step = 1;
    try self.push_expr_lazy(ctx.vset_node, ctx.env, ctx.primed, true, ctx.bind_limit);
}

pub fn step_set_filter_pair(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci: usize = t.aux1;
    assert(ci < self.sfp_ctxs.items.len);
    const ctx = self.sfp_ctxs.items[ci];
    if (t.step == 0) return self.init_set_filter_pair(ti, ci);
    if (t.step == 1) {
        _ = try self.emit(.{ .op = .check_set }, t.node);
        _ = try self.emit(.{ .op = .store_local, .a = ctx.vset_slot }, t.node);
        self.tasks.items[ti].step = 2;
        if (ctx.is_key_in_set) {
            try self.push_expr_lazy(
                ctx.key_or_s_node,
                ctx.env,
                ctx.primed,
                true,
                ctx.bind_limit,
            );
            return;
        }
        try self.push_expr_lazy(ctx.edge_node, ctx.env, ctx.primed, true, ctx.bind_limit);
        if (!ctx.has_exists) {
            try self.push_at(.expr, ctx.key_or_s_node, ctx.env, ctx.primed, ctx.bind_limit);
        }
        return;
    }
    if (t.step == 2 and ctx.has_exists) {
        _ = try self.emit(.{ .op = .check_set }, t.node);
        _ = try self.emit(.{ .op = .store_local, .a = ctx.eset_slot }, t.node);
        self.tasks.items[ti].step = 3;
        try self.push_at(.expr, ctx.key_or_s_node, ctx.env, ctx.primed, ctx.bind_limit);
        return;
    }
    try self.finish_set_filter_pair(ci, t.node);
    self.release_locals(ctx.saved_local);
    assert(ci + 1 == self.sfp_ctxs.items.len);
    _ = self.sfp_ctxs.pop();
    _ = self.tasks.pop();
}

pub fn finish_set_filter_pair_key(
    self: *Compiler,
    ctx: SetFilterPairCtx,
    span: NodeId,
) error{OutOfMemory}!void {
    assert(ctx.is_key_in_set);
    assert(span != invalid);
    assert(self.code.items.len == self.spans.items.len);
    _ = try self.emit(.{ .op = .check_set }, span);
    _ = try self.emit(.{ .op = .build_begin, .flags = 1 }, span);
    const outer_ipc = try self.emit(.{ .op = .iter_push, .a = ctx.v_slot }, span);
    const outer_body = self.rel_pc();
    _ = try self.emit(.{ .op = .load_local, .a = ctx.v_slot }, span);
    _ = try self.emit(.{ .op = .load_local, .a = ctx.vset_slot }, span);
    const inner_ipc = try self.emit(.{ .op = .pair_iter_push, .a = ctx.c_slot }, span);
    const inner_body = self.rel_pc();
    try self.emit_seq(&.{
        .{ .op = .load_local, .a = ctx.v_slot },
        .{ .op = .load_local, .a = ctx.c_slot },
        .{ .op = .mk_tuple, .a = 2 },
        .{ .op = .build_push_val },
        .{ .op = .iter_next, .a = inner_body },
    }, span);
    self.patch_b(inner_ipc);
    _ = try self.emit_loc(.iter_next, outer_body, span);
    const jmp_done = try self.emit_op(.jmp, span);
    self.patch_b(outer_ipc);
    const dummy = (try self.intern_const(self.env.pool.mk_bool(false))) orelse return;
    try self.emit_seq(&.{
        .{ .op = .load_const, .a = dummy },
        .{ .op = .load_local, .a = ctx.vset_slot },
    }, span);
    const chk_ipc = try self.emit_loc(.pair_iter_push, ctx.c_slot, span);
    const chk_body = self.rel_pc();
    _ = try self.emit_loc(.iter_next, chk_body, span);
    self.patch_b(chk_ipc);
    self.patch_a(jmp_done);
    _ = try self.emit_op(.build_end, span);
}

pub fn finish_set_filter_pair(self: *Compiler, ci: usize, span: NodeId) error{OutOfMemory}!void {
    assert(ci < self.sfp_ctxs.items.len);
    assert(span != invalid);
    const ctx = self.sfp_ctxs.items[ci];
    if (ctx.is_key_in_set) return self.finish_set_filter_pair_key(ctx, span);
    try self.emit_seq(&.{
        .{ .op = .check_set },
        .{ .op = .build_begin, .flags = @intFromBool(ctx.has_exists) },
    }, span);
    var outer_ipc: u32 = invalid_pc;
    var outer_body: u16 = 0;
    if (ctx.has_exists) {
        outer_ipc = try self.emit_loc(.iter_push, ctx.v_slot, span);
        outer_body = self.rel_pc();
        try self.emit_seq(&.{
            .{ .op = .load_local, .a = ctx.v_slot },
            .{ .op = .load_local, .a = ctx.eset_slot },
        }, span);
    }
    const inner_ipc = try self.emit_loc(.pair_iter_push, ctx.c_slot, span);
    const inner_body = self.rel_pc();
    try self.emit_seq(&.{
        .{ .op = .load_local, .a = ctx.c_slot },
        .{ .op = .load_local, .a = ctx.vset_slot },
        .{ .op = .in_set, .a = 2 },
        .{ .op = .build_push_filter, .a = ctx.c_slot },
        .{ .op = .iter_next, .a = inner_body },
    }, span);
    self.patch_b(inner_ipc);
    if (ctx.has_exists) {
        _ = try self.emit_loc(.iter_next, outer_body, span);
        self.patch_b(outer_ipc);
    }
    _ = try self.emit_op(.build_end, span);
}

pub fn compile_set_filter(
    self: *Compiler,
    ti: usize,
    b: ast.Bound,
    pred: NodeId,
) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    assert(pred != invalid);
    const t = self.tasks.items[ti];
    if (t.lazy or b.set_node == invalid or b.names.len == 0 or
        (b.is_tuple and b.names.len > 16) or (!b.is_tuple and b.names.len != 1))
    {
        self.aborted = true;
        return;
    }
    const arity: u8 = if (b.is_tuple) @intCast(b.names.len) else 0;
    if (t.step == 0) {
        if (arity == 0 and try self.try_compile_set_filter_pair(ti, b, pred)) return;
        return self.start_single_bound_task(ti, t, arity, b.set_node);
    }
    const vslot: u16 = @intCast(t.aux1);
    if (t.step == 1) {
        const is_dom = self.unwrap_domain_arg(b.set_node) != null;
        if (!is_dom) _ = try self.emit(.{ .op = .check_set }, t.node);
        _ = try self.emit(.{ .op = .build_begin, .flags = 0 }, t.node);
        const dflag: u8 = if (is_dom) domain_loop_flag else 0;
        const ipc = try self.emit_fa(.iter_push, arity | dflag, vslot, t.node);
        self.tasks.items[ti].aux2 = ipc;
        self.tasks.items[ti].aux4 = self.rel_pc();
        const br = (try self.bind_single_bound(b, vslot, arity, t.bind_limit)) orelse return;
        self.tasks.items[ti].aux3 = br.base;
        try self.step_push(ti, 2, t, .{ .kind = .expr, .node = pred, .bind_limit = br.head });
        return;
    }
    self.binds.shrinkRetainingCapacity(t.aux3);
    _ = try self.emit(.{ .op = .build_push_filter, .a = vslot }, t.node);
    _ = try self.emit(.{ .op = .iter_next, .a = @intCast(t.aux4) }, t.node);
    self.code.items[t.aux2].b = self.rel_pc();
    _ = try self.emit(.{ .op = .build_end }, t.node);
    self.release_locals(t.slot);
    _ = self.tasks.pop();
}

pub fn try_compile_map_filter(
    self: *Compiler,
    ti: usize,
    bounds: []const ast.Bound,
    body: NodeId,
) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    assert(body != invalid);
    const t = self.tasks.items[ti];
    if (t.lazy or bounds.len != 1) return false;
    const b = bounds[0];
    if (b.is_tuple or b.names.len != 1 or b.set_node == invalid) return false;
    const fl = self.resolve_in_filter(b.set_node, t.env, t.bind_limit) orelse return false;
    if (fl.bound.is_tuple or fl.bound.names.len != 1 or fl.bound.set_node == invalid) {
        return false;
    }
    const ci: u32 = @intCast(self.mf_ctxs.items.len);
    try self.mf_ctxs.append(self.gpa, .{
        .set_node = fl.bound.set_node,
        .pred_node = fl.pred,
        .body_node = body,
        .set_env = fl.set_env,
        .set_bind = fl.set_bind,
        .body_env = t.env,
        .body_bind = t.bind_limit,
        .pred_name = self.env.str_ids(fl.bound.names)[0],
        .body_name = self.env.str_ids(b.names)[0],
        .primed = t.primed,
    });
    _ = self.tasks.pop();
    try self.push_task(.{
        .kind = .map_filter,
        .node = t.node,
        .primed = t.primed,
        .aux1 = ci,
    });
    return true;
}

pub fn step_map_filter_head(self: *Compiler, ti: usize, ci: usize) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    assert(ci < self.mf_ctxs.items.len);
    const t = self.tasks.items[ti];
    const ctx = self.mf_ctxs.items[ci];
    if (t.step == 0) {
        const saved = self.next_local;
        const vslot = self.alloc_locals(1) orelse return;
        const dom0 = self.unwrap_domain_arg(ctx.set_node);
        self.mf_ctxs.items[ci].saved_local = saved;
        self.mf_ctxs.items[ci].vslot = vslot;
        self.mf_ctxs.items[ci].is_dom = dom0 != null;
        self.tasks.items[ti].step = 1;
        try self.push_expr_lazy(
            dom0 orelse ctx.set_node,
            ctx.set_env,
            ctx.primed,
            dom0 != null,
            ctx.set_bind,
        );
        return;
    }
    if (!ctx.is_dom) _ = try self.emit(.{ .op = .check_set }, t.node);
    _ = try self.emit(.{ .op = .build_begin, .flags = 1 }, t.node);
    const dflag: u8 = if (ctx.is_dom) domain_loop_flag else 0;
    const ipc = try self.emit(.{ .op = .iter_push, .flags = dflag, .a = ctx.vslot }, t.node);
    const body_rel = self.rel_pc();
    const bbase: u32 = @intCast(self.binds.items.len);
    const head = (try self.bind_slot(ctx.pred_name, ctx.set_bind, ctx.vslot)) orelse return;
    self.mf_ctxs.items[ci].iter_pc = ipc;
    self.mf_ctxs.items[ci].body_rel = body_rel;
    self.mf_ctxs.items[ci].bbase = bbase;
    self.tasks.items[ti].step = 2;
    try self.push_at(.expr, ctx.pred_node, ctx.set_env, ctx.primed, head);
}

pub fn step_map_filter(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci: usize = t.aux1;
    assert(t.kind == .map_filter);
    assert(ci < self.mf_ctxs.items.len);
    if (t.step <= 1) return self.step_map_filter_head(ti, ci);
    const ctx = self.mf_ctxs.items[ci];
    if (t.step == 2) {
        self.binds.shrinkRetainingCapacity(ctx.bbase);
        const skip_pc = try self.emit(.{ .op = .jmp_false }, t.node);
        const head = (try self.bind_slot(
            ctx.body_name,
            ctx.body_bind,
            ctx.vslot,
        )) orelse return;
        self.mf_ctxs.items[ci].skip_pc = skip_pc;
        self.tasks.items[ti].step = 3;
        try self.push_at(.expr, ctx.body_node, ctx.body_env, ctx.primed, head);
        return;
    }
    self.binds.shrinkRetainingCapacity(ctx.bbase);
    _ = try self.emit(.{ .op = .build_push_val }, t.node);
    self.code.items[ctx.skip_pc].a = self.rel_pc();
    _ = try self.emit(.{ .op = .iter_next, .a = @intCast(ctx.body_rel) }, t.node);
    self.code.items[ctx.iter_pc].b = self.rel_pc();
    _ = try self.emit(.{ .op = .build_end }, t.node);
    self.release_locals(ctx.saved_local);
    _ = self.tasks.pop();
}

pub fn compile_build_comp(
    self: *Compiler,
    ti: usize,
    bounds_r: ast.RangeSlice,
    body: NodeId,
    is_fcn: bool,
) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const bounds = AstStore.get_slice(ast.Bound, &self.env.store.bounds, bounds_r);
    assert(t.kind == .expr);
    assert(bounds.len > 0);
    assert(body != invalid);
    assert(t.env < self.env.cells.items.len);
    if (t.step == 0) {
        if (!is_fcn and try self.try_compile_map_filter(ti, bounds, body)) return;
        if (try self.try_unroll_bitset_quant(ti, false, true, bounds, body)) return;
        _ = (try self.prepare_and_bind_flat_bounds(ti, bounds)) orelse return;
        try self.push_task_set_arg(ti, 1, t, bounds[0].set_node, true);
        return;
    }
    if (t.step <= bounds.len) {
        if (try self.step_flat_bounds(ti, t, bounds, false)) return;
        return self.compile_build_comp_body(ti, body, is_fcn);
    }
    self.binds.shrinkRetainingCapacity(t.aux3);
    _ = try self.emit_op(if (is_fcn) .build_push_kv else .build_push_val, t.node);
    const pbase = t.aux4;
    var k: usize = t.aux2;
    while (k > 0) {
        k -= 1;
        const ipc = self.patches.items[pbase + 2 * k];
        const body_rel: u16 = @intCast(self.patches.items[pbase + 2 * k + 1]);
        _ = try self.emit_loc(.iter_next, body_rel, t.node);
        self.patch_b(ipc);
    }
    _ = try self.emit_op(.build_end, t.node);
    self.patches.shrinkRetainingCapacity(pbase);
    self.flat_bounds.shrinkRetainingCapacity(t.aux1);
    self.release_locals(t.slot);
    _ = self.tasks.pop();
}

pub fn compile_build_comp_body(
    self: *Compiler,
    ti: usize,
    body: NodeId,
    is_fcn: bool,
) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    assert(body != invalid);
    const t = self.tasks.items[ti];
    _ = try self.emit(.{ .op = .build_begin, .flags = if (is_fcn) 2 else 1 }, t.node);
    const pbase = try self.emit_flat_loop_inits(t, false, false, false);
    if (is_fcn) {
        const fbs = self.flat_bounds.items[t.aux1..][0..t.aux2];
        for (fbs) |fb| _ = try self.emit_loc(.load_local, fb.val_slot, t.node);
        if (fbs.len > 1) _ = try self.emit_loc(.mk_tuple, @intCast(fbs.len), t.node);
    }
    const br = (try self.bind_flat_bounds(t.aux1, t.aux2, t.bind_limit)) orelse return;
    self.tasks.items[ti].aux3 = br.base;
    self.tasks.items[ti].aux4 = pbase;
    self.tasks.items[ti].step = t.step + 1;
    try self.push_child(t, .{ .kind = .expr, .node = body, .bind_limit = br.head });
}

pub fn bind_compile_let_insts(
    self: *Compiler,
    defs_r: ast.RangeSlice,
    insts_r: ast.RangeSlice,
    dids: []const DefId,
    t: Task,
) error{OutOfMemory}!?u32 {
    assert(insts_r.len > 0);
    assert(t.env < self.env.cells.items.len);
    assert(t.bind_limit <= self.binds.items.len);
    const insts = AstStore.get_slice(ast.InstId, &self.env.store.inst_ids, insts_r);
    var has_non_inst = false;
    for (dids) |did| if (self.env.def_of(did).inst_id == invalid) {
        has_non_inst = true;
    };
    for (insts) |inst_id| {
        const in = self.env.store.insts.items[inst_id];
        if (in.params.len > 0) return null;
        if (in.substs.len > 0 and (t.bind_limit != 0 or has_non_inst)) return null;
        const m = self.env.mod_by_name.get(in.module_name) orelse return null;
        var cur = t.bind_limit;
        var steps: u16 = 0;
        while (cur != 0 and steps < 512) : (steps += 1) {
            const b = self.binds.items[cur - 1];
            if (self.env.lookup_sym_with_parent(m, b.name)) |sym| {
                if (sym.kind == .constant or sym.kind == .variable) return null;
            }
            cur = b.prev;
        }
        for (dids) |did| {
            const d = self.env.def_of(did);
            if (d.inst_id != invalid) continue;
            if (self.env.lookup_sym_with_parent(m, d.name)) |sym| {
                if (sym.kind == .constant or sym.kind == .variable) return null;
            }
        }
    }
    return self.env.bind_let_insts(defs_r, insts_r, t.env) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => {
            self.env.pool.err_msg.clearRetainingCapacity();
            return null;
        },
    };
}

pub fn compile_let(
    self: *Compiler,
    ti: usize,
    defs_r: ast.RangeSlice,
    insts_r: ast.RangeSlice,
    body: NodeId,
    is_action: bool,
) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    assert(is_action == (t.kind == .action or t.kind == .assign_rhs));
    assert(body != invalid);
    assert(t.env < self.env.cells.items.len);
    if (self.inline_depth >= max_inline_depth) {
        self.aborted = true;
        return;
    }
    if (insts_r.len == 0) {
        if (!is_action and t.kind != .enabled_guard and t.kind != .field_proj) {
            if (match_rec_set_extrema(self.env, defs_r, body)) |ex| {
                return self.compile_rec_set_extrema(ti, ex);
            }
            if (try self.try_compile_rec_set_fold(ti, defs_r, body)) return;
        }
        if (t.kind != .assign_rhs and t.kind != .enabled_guard and t.kind != .field_proj) {
            if (try self.try_compile_rec_fcn_let(ti, defs_r, body, is_action)) return;
        }
    }
    const dids = AstStore.get_slice(DefId, &self.env.store.def_ids, defs_r);
    var let_env = t.env;
    if (insts_r.len > 0) {
        let_env = (try self.bind_compile_let_insts(defs_r, insts_r, dids, t)) orelse {
            self.aborted = true;
            return;
        };
    }
    const bbase: u32 = @intCast(self.binds.items.len);
    var head = t.bind_limit;
    for (dids) |did| {
        const d = self.env.def_of(did);
        if (d.inst_id != invalid) continue;
        const prms = self.env.def_params(did);
        if (d.is_recursive or d.body == invalid) {
            self.aborted = true;
            return;
        }
        for (prms) |p| if (p.arity != 0) {
            self.aborted = true;
            return;
        };
        head = (try self.push_bind(.{
            .name = d.name,
            .kind = if (prms.len == 0) .thunk else .let_def,
            .prev = head,
            .node = d.body,
            .env = let_env,
            .bind_base = 0,
            .def_id = did,
        })) orelse return;
    }
    for (self.binds.items[bbase..]) |*b| b.bind_base = head;
    const cbase_opt: ?u16 = if (!t.primed and self.binds.items.len > bbase)
        try self.alloc_let_caches(bbase, t.node, true)
    else
        null;
    try self.push_scoped_body(bbase, cbase_opt, body, let_env, head, is_action, t);
}

pub fn push_scoped_body(
    self: *Compiler,
    bbase: u32,
    cbase_opt: ?u16,
    body: NodeId,
    body_env: u32,
    head: u16,
    is_action: bool,
    t: Task,
) error{OutOfMemory}!void {
    assert(bbase <= self.binds.items.len);
    assert(body != invalid);
    const bend: u32 = @intCast(self.binds.items.len);
    const pbase: u32 = @intCast(self.thunk_patches.items.len);
    self.inline_depth += 1;
    _ = self.tasks.pop();
    try self.push_task(.{ .kind = .pop_depth });
    try self.push_task(.{ .kind = .pop_binds, .aux1 = bbase });
    if (cbase_opt) |cbase| {
        try self.push_task(.{ .kind = .pop_local, .slot = cbase });
        try self.push_task(.{
            .kind = .emit_let_thunks,
            .node = t.node,
            .slot = cbase,
            .aux1 = bbase,
            .aux2 = bend,
            .aux3 = pbase,
            .aux4 = invalid,
        });
    }
    try self.push_task(.{
        .kind = if (t.kind == .assign_rhs)
            .assign_rhs
        else if (t.kind == .enabled_guard)
            .enabled_guard
        else if (t.kind == .field_proj)
            .field_proj
        else if (is_action)
            .action
        else
            .expr,
        .node = body,
        .env = body_env,
        .primed = t.primed,
        .lazy = !is_action and t.lazy,
        .aux4 = if (t.kind == .field_proj) t.aux4 else 0,
        .bind_limit = head,
        .slot = if (t.kind == .assign_rhs) t.slot else 0,
    });
}
