//! CoreIR set_filter, set_map, fcn_def compilation and CHOOSE hoist helpers.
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
const invalid_pc = ir_types.invalid_pc;

pub fn find_choose_hoist(self: *const Compiler, body: ExprId, elem_sym: core_ir.SymId) ?ExprId {
    const ci = self.ir();
    assert(body < ci.tags.len);
    assert(elem_sym != invalid);
    var stk: [16]ExprId = undefined;
    var sp: usize = 1;
    stk[0] = body;
    var steps: u32 = 0;
    while (sp > 0 and steps < 32) : (steps += 1) {
        sp -= 1;
        const e = stk[sp];
        if (ci.tags[e] != .op) continue;
        const op = ci.op_of(e);
        const args = ci.ids_slice(ci.b[e], ci.c[e]);
        if (op == .and_) {
            for (args) |a| {
                if (sp < stk.len) {
                    stk[sp] = a;
                    sp += 1;
                }
            }
            continue;
        }
        if (op == .eq and args.len == 2) {
            for (args) |side| {
                const worthy = switch (ci.tags[side]) {
                    .op_call,
                    .set_filter,
                    .set_map,
                    .choose,
                    .quant_all,
                    .quant_ex,
                    .let_bind,
                    => true,
                    else => false,
                };
                if (!worthy) continue;
                const fl = ci.meta[side].flags;
                if (fl.impure or fl.level > 1) continue;
                if (self.expr_refs_sym(side, elem_sym)) continue;
                const mi = self.analyze_mask(side, false);
                if (mi.parallel_safe and !mi.nxt_loss and mi.write == 0 and mi.read_nxt == 0) {
                    return side;
                }
            }
        }
    }
    return null;
}

pub fn compile_set_filter(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci = self.ir();
    assert(ci.tags[t.expr] == .set_filter);
    const sf_sym = ci.a[t.expr];
    const sf_set = ci.b[t.expr];
    const sf_pred = ci.c[t.expr];
    if (t.step == 0) {
        if (!t.lazy and try try_compile_set_filter_pair(self, ti)) return;
        const saved = self.next_local;
        const vslot = self.alloc_locals(1) orelse return;
        self.tasks.items[ti].slot = vslot;
        self.tasks.items[ti].aux1 = saved;
        self.tasks.items[ti].step = 1;
        try self.push_expr_lazy(sf_set, t.primed, false, t.bind_limit);
        return;
    }
    if (t.step == 1) {
        _ = try self.emit(.{ .op = .check_set }, sf_set);
        _ = try self.emit(.{ .op = .build_begin, .flags = 0 }, t.expr);
        const ipc = try self.emit(.{ .op = .iter_push, .flags = 0, .a = t.slot }, t.expr);
        const body_rel = self.rel_pc();
        const bbase: u32 = @intCast(self.binds.items.len);
        const head = (try self.bind_slot(sf_sym, t.bind_limit, t.slot)) orelse return;
        self.tasks.items[ti].aux2 = ipc;
        self.tasks.items[ti].aux3 = body_rel;
        self.tasks.items[ti].aux4 = bbase;
        self.tasks.items[ti].step = 2;
        try self.push_expr_lazy(sf_pred, t.primed, false, head);
        return;
    }
    self.binds.shrinkRetainingCapacity(t.aux4);
    _ = try self.emit_loc(.build_push_filter, t.slot, t.expr);
    _ = try self.emit_loc(.iter_next, @intCast(t.aux3), t.expr);
    self.code.items[t.aux2].b = self.rel_pc();
    _ = try self.emit_op(.build_end, t.expr);
    self.release_locals(@intCast(t.aux1));
    _ = self.tasks.pop();
}

pub fn compile_build_comp(self: *Compiler, ti: usize, is_map: bool) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci = self.ir();
    const sym, const set_expr, const body = if (is_map) blk: {
        assert(ci.tags[t.expr] == .set_map);
        break :blk .{ ci.a[t.expr], ci.b[t.expr], ci.c[t.expr] };
    } else blk: {
        assert(ci.tags[t.expr] == .fcn_def);
        const fd = ci.fcn_defs[ci.a[t.expr]];
        if (fd.rec_sym != invalid and self.expr_refs_sym(fd.body, fd.rec_sym)) {
            self.aborted = true;
            return;
        }
        break :blk .{ fd.sym, fd.set_expr, fd.body };
    };
    if (t.step == 0) {
        if (is_map and try self.try_compile_map_filter(ti)) return;
        const saved = self.next_local;
        const vslot = self.alloc_locals(1) orelse return;
        self.tasks.items[ti].slot = vslot;
        self.tasks.items[ti].aux1 = saved;
        self.tasks.items[ti].step = 1;
        const is_dom = ci.tags[set_expr] == .op and ci.op_of(set_expr) == .domain and
            ci.ids_slice(ci.b[set_expr], ci.c[set_expr]).len == 1;
        try self.push_expr_lazy(
            if (is_dom) ci.ids_slice(ci.b[set_expr], ci.c[set_expr])[0] else set_expr,
            t.primed,
            is_dom,
            t.bind_limit,
        );
        return;
    }
    if (t.step == 1) {
        const is_dom = ci.tags[set_expr] == .op and ci.op_of(set_expr) == .domain and
            ci.ids_slice(ci.b[set_expr], ci.c[set_expr]).len == 1;
        if (!is_dom) _ = try self.emit(.{ .op = .check_set }, set_expr);
        _ = try self.emit(.{ .op = .build_begin, .flags = if (is_map) 1 else 2 }, t.expr);
        const dflag: u8 = if (is_dom) 0x80 else 0;
        const ipc = try self.emit(.{ .op = .iter_push, .flags = dflag, .a = t.slot }, t.expr);
        const body_rel = self.rel_pc();
        const bbase: u32 = @intCast(self.binds.items.len);
        const head = (try self.bind_slot(sym, t.bind_limit, t.slot)) orelse return;
        if (!is_map) _ = try self.emit_loc(.load_local, t.slot, t.expr);
        self.tasks.items[ti].aux2 = ipc;
        self.tasks.items[ti].aux3 = body_rel;
        self.tasks.items[ti].aux4 = bbase;
        self.tasks.items[ti].step = 2;
        try self.push_expr_lazy(body, t.primed, false, head);
        return;
    }
    self.binds.shrinkRetainingCapacity(t.aux4);
    if (is_map) {
        _ = try self.emit_op(.build_push_val, t.expr);
    } else {
        _ = try self.emit_op(.build_push_kv, t.expr);
    }
    _ = try self.emit_loc(.iter_next, @intCast(t.aux3), t.expr);
    self.code.items[t.aux2].b = self.rel_pc();
    _ = try self.emit_op(.build_end, t.expr);
    self.release_locals(@intCast(t.aux1));
    _ = self.tasks.pop();
}

pub fn try_compile_map_filter(self: *Compiler, ti: usize) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(ti < self.tasks.items.len);
    const t = self.tasks.items[ti];
    if (t.lazy or ci.tags[t.expr] != .set_map) return false;
    const set_expr = self.unwrap_pure_expr(ci.b[t.expr]);
    if (ci.tags[set_expr] != .set_filter) return false;
    const cidx: u32 = @intCast(self.mf_ctxs.items.len);
    try self.mf_ctxs.append(self.gpa, .{
        .set_expr = ci.b[set_expr],
        .pred_expr = ci.c[set_expr],
        .body_expr = ci.c[t.expr],
        .set_bind = t.bind_limit,
        .body_bind = t.bind_limit,
        .pred_sym = ci.a[set_expr],
        .body_sym = ci.a[t.expr],
        .primed = t.primed,
    });
    self.tasks.items[ti] = .{
        .kind = .map_filter,
        .expr = t.expr,
        .primed = t.primed,
        .aux1 = cidx,
    };
    return true;
}

pub fn step_map_filter(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci = self.ir();
    const cidx: usize = t.aux1;
    assert(t.kind == .map_filter);
    assert(cidx < self.mf_ctxs.items.len);
    const ctx = self.mf_ctxs.items[cidx];
    if (t.step == 0) {
        const saved = self.next_local;
        const vslot = self.alloc_locals(1) orelse return;
        const is_dom = ci.tags[ctx.set_expr] == .op and ci.op_of(ctx.set_expr) == .domain and
            ci.ids_slice(ci.b[ctx.set_expr], ci.c[ctx.set_expr]).len == 1;
        self.mf_ctxs.items[cidx].saved_local = saved;
        self.mf_ctxs.items[cidx].vslot = vslot;
        self.mf_ctxs.items[cidx].is_dom = is_dom;
        self.tasks.items[ti].step = 1;
        const push_e = if (is_dom)
            ci.ids_slice(ci.b[ctx.set_expr], ci.c[ctx.set_expr])[0]
        else
            ctx.set_expr;
        try self.push_expr_lazy(push_e, ctx.primed, is_dom, ctx.set_bind);
        return;
    }
    if (t.step == 1) {
        if (!ctx.is_dom) _ = try self.emit(.{ .op = .check_set }, t.expr);
        _ = try self.emit(.{ .op = .build_begin, .flags = 1 }, t.expr);
        const dflag: u8 = if (ctx.is_dom) 0x80 else 0;
        const ipc = try self.emit(.{ .op = .iter_push, .flags = dflag, .a = ctx.vslot }, t.expr);
        const body_rel = self.rel_pc();
        const bbase: u32 = @intCast(self.binds.items.len);
        const head = (try self.bind_slot(ctx.pred_sym, ctx.set_bind, ctx.vslot)) orelse return;
        self.mf_ctxs.items[cidx].iter_pc = ipc;
        self.mf_ctxs.items[cidx].body_rel = body_rel;
        self.mf_ctxs.items[cidx].bbase = bbase;
        self.tasks.items[ti].step = 2;
        try self.push_expr_lazy(ctx.pred_expr, ctx.primed, false, head);
        return;
    }
    if (t.step == 2) {
        self.binds.shrinkRetainingCapacity(ctx.bbase);
        const skip_pc = try self.emit(.{ .op = .jmp_false }, t.expr);
        const head = (try self.bind_slot(ctx.body_sym, ctx.body_bind, ctx.vslot)) orelse return;
        self.mf_ctxs.items[cidx].skip_pc = skip_pc;
        self.tasks.items[ti].step = 3;
        try self.push_expr_lazy(ctx.body_expr, ctx.primed, false, head);
        return;
    }
    self.binds.shrinkRetainingCapacity(ctx.bbase);
    _ = try self.emit_op(.build_push_val, t.expr);
    self.code.items[ctx.skip_pc].a = self.rel_pc();
    _ = try self.emit_loc(.iter_next, @intCast(ctx.body_rel), t.expr);
    self.code.items[ctx.iter_pc].b = self.rel_pc();
    _ = try self.emit_op(.build_end, t.expr);
    self.pop_ctx_task(&self.mf_ctxs, cidx, ctx.saved_local);
}

const PairPredMatch = struct {
    key_expr: ExprId,
    edge_expr: ExprId,
};

fn is_local_sym(ci: *const core_ir.CoreIr, e: ExprId, sym: SymId) bool {
    return ci.tags[e] == .local_ref and ci.a[e] == sym;
}

fn match_pair_in_edge_set(
    self: *const Compiler,
    pred0: ExprId,
    elem_sym: SymId,
) ?PairPredMatch {
    const ci = self.ir();
    const pred = self.unwrap_pure_expr(pred0);
    if (ci.tags[pred] != .op or ci.op_of(pred) != .in_set) return null;
    const args = ci.ids_slice(ci.b[pred], ci.c[pred]);
    if (args.len != 2) return null;
    const tup = self.unwrap_pure_expr(args[0]);
    if (ci.tags[tup] != .op or ci.op_of(tup) != .tuple) return null;
    const items = ci.ids_slice(ci.b[tup], ci.c[tup]);
    if (items.len != 2) return null;
    if (!is_local_sym(ci, items[1], elem_sym)) return null;
    if (self.expr_refs_sym(items[0], elem_sym)) return null;
    if (self.expr_refs_sym(args[1], elem_sym)) return null;
    return .{ .key_expr = items[0], .edge_expr = args[1] };
}

fn match_exists_pair_in_edge_set(
    self: *const Compiler,
    pred0: ExprId,
    elem_sym: SymId,
) ?PairPredMatch {
    const ci = self.ir();
    const pred = self.unwrap_pure_expr(pred0);
    if (ci.tags[pred] != .quant_ex) return null;
    const v_sym = ci.a[pred];
    if (v_sym == elem_sym) return null;
    const pm = match_pair_in_edge_set(self, ci.c[pred], elem_sym) orelse return null;
    if (!is_local_sym(ci, pm.key_expr, v_sym)) return null;
    const v_set = ci.b[pred];
    if (self.expr_refs_sym(v_set, elem_sym)) return null;
    if (self.expr_refs_sym(pm.edge_expr, v_sym)) return null;
    return .{ .key_expr = v_set, .edge_expr = pm.edge_expr };
}

fn is_const_one(ci: *const core_ir.CoreIr, e: ExprId) bool {
    return ci.tags[e] == .int_lit and ci.int_lit_val(e) == 1;
}

fn match_elem_first_in_set(
    self: *const Compiler,
    pred0: ExprId,
    elem_sym: SymId,
) ?ExprId {
    const ci = self.ir();
    const pred = self.unwrap_pure_expr(pred0);
    if (ci.tags[pred] != .op or ci.op_of(pred) != .in_set) return null;
    const args = ci.ids_slice(ci.b[pred], ci.c[pred]);
    if (args.len != 2) return null;
    const lhs = self.unwrap_pure_expr(args[0]);
    const ok_lhs = switch (ci.tags[lhs]) {
        .tuple_proj => is_local_sym(ci, ci.a[lhs], elem_sym) and ci.b[lhs] == 0,
        .fcn_apply => blk: {
            if (!is_local_sym(ci, ci.a[lhs], elem_sym) or ci.c[lhs] != 1) break :blk false;
            const fa = ci.ids_slice(ci.b[lhs], 1);
            break :blk is_const_one(ci, fa[0]);
        },
        else => false,
    };
    if (!ok_lhs) return null;
    if (self.expr_refs_sym(args[1], elem_sym)) return null;
    return args[1];
}

fn try_compile_set_filter_pair(self: *Compiler, ti: usize) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(ti < self.tasks.items.len);
    const t = self.tasks.items[ti];
    assert(ci.tags[t.expr] == .set_filter);
    const elem_sym = ci.a[t.expr];
    const vset_expr = ci.b[t.expr];
    const pred = ci.c[t.expr];
    var has_exists = false;
    const pm_opt = match_pair_in_edge_set(self, pred, elem_sym) orelse blk: {
        has_exists = true;
        break :blk match_exists_pair_in_edge_set(self, pred, elem_sym);
    };
    const ctx: ir_comp_ctx.SetFilterPairCtx = if (pm_opt) |pm| .{
        .has_exists = has_exists,
        .vset_expr = vset_expr,
        .key_or_s_expr = pm.key_expr,
        .edge_expr = pm.edge_expr,
        .bind_limit = t.bind_limit,
        .primed = t.primed,
    } else .{
        .is_key_in_set = true,
        .vset_expr = vset_expr,
        .key_or_s_expr = match_elem_first_in_set(self, pred, elem_sym) orelse return false,
        .bind_limit = t.bind_limit,
        .primed = t.primed,
    };
    const cidx: u32 = @intCast(self.sfp_ctxs.items.len);
    try self.sfp_ctxs.append(self.gpa, ctx);
    self.tasks.items[ti] = .{
        .kind = .set_filter_pair,
        .expr = t.expr,
        .primed = t.primed,
        .aux1 = cidx,
    };
    return true;
}

fn emit_empty_set_guard(self: *Compiler, slot: u16, span: ExprId) error{OutOfMemory}!?u32 {
    const emp = (try self.intern_const(self.pool.empty_set)) orelse return null;
    try self.emit_seq(&.{
        .{ .op = .load_local, .a = slot },
        .{ .op = .load_const, .a = emp },
        .{ .op = .eq },
    }, span);
    const jf = try self.emit(.{ .op = .jmp_false }, span);
    _ = try self.emit(.{ .op = .load_const, .a = emp }, span);
    const jdone = try self.emit(.{ .op = .jmp }, span);
    self.code.items[jf].a = self.rel_pc();
    return jdone;
}

fn finish_set_filter_pair_key(
    self: *Compiler,
    ctx: ir_comp_ctx.SetFilterPairCtx,
    span: ExprId,
) error{OutOfMemory}!void {
    assert(ctx.is_key_in_set);
    assert(span < self.ir().tags.len);
    _ = try self.emit(.{ .op = .check_set }, span);
    _ = try self.emit(.{ .op = .build_begin, .flags = 0 }, span);
    const outer_ipc = try self.emit(.{ .op = .iter_push, .a = ctx.v_slot }, span);
    const outer_body = self.rel_pc();
    try self.emit_seq(&.{
        .{ .op = .load_local, .a = ctx.v_slot },
        .{ .op = .load_local, .a = ctx.vset_slot },
    }, span);
    const inner_ipc = try self.emit(.{
        .op = .pair_iter_push,
        .flags = 1,
        .a = ctx.c_slot,
    }, span);
    const inner_body = self.rel_pc();
    try self.emit_seq(&.{
        .{ .op = .load_local, .a = ctx.c_slot },
        .{ .op = .build_push_val },
        .{ .op = .iter_next, .a = @intCast(inner_body) },
    }, span);
    self.code.items[inner_ipc].b = self.rel_pc();
    _ = try self.emit_loc(.iter_next, @intCast(outer_body), span);
    const jmp_done = try self.emit_op(.jmp, span);
    self.code.items[outer_ipc].b = self.rel_pc();
    const dummy = (try self.intern_const(self.pool.mk_bool(false))) orelse return;
    try self.emit_seq(&.{
        .{ .op = .load_const, .a = dummy },
        .{ .op = .load_local, .a = ctx.vset_slot },
    }, span);
    const chk_ipc = try self.emit(.{
        .op = .pair_iter_push,
        .flags = 1,
        .a = ctx.c_slot,
    }, span);
    const chk_body = self.rel_pc();
    _ = try self.emit_loc(.iter_next, @intCast(chk_body), span);
    self.code.items[chk_ipc].b = self.rel_pc();
    self.code.items[jmp_done].a = self.rel_pc();
    _ = try self.emit_op(.build_end, span);
}

fn finish_set_filter_pair(
    self: *Compiler,
    ctx: ir_comp_ctx.SetFilterPairCtx,
    span: ExprId,
) error{OutOfMemory}!void {
    if (ctx.is_key_in_set) return finish_set_filter_pair_key(self, ctx, span);
    var outer_ipc: u32 = invalid_pc;
    var outer_body: u32 = 0;
    if (ctx.has_exists) {
        try self.emit_seq(&.{
            .{ .op = .check_set },
            .{ .op = .store_local, .a = ctx.eset_slot },
            .{ .op = .load_local, .a = ctx.v_slot },
            .{ .op = .build_begin, .flags = 1 },
        }, span);
        outer_ipc = try self.emit_loc(.iter_push, ctx.v_slot, span);
        outer_body = self.rel_pc();
        try self.emit_seq(&.{
            .{ .op = .load_local, .a = ctx.v_slot },
            .{ .op = .load_local, .a = ctx.eset_slot },
        }, span);
    } else {
        try self.emit_seq(&.{
            .{ .op = .check_set },
            .{ .op = .build_begin, .flags = 0 },
        }, span);
    }
    const inner_ipc = try self.emit_loc(.pair_iter_push, ctx.c_slot, span);
    const inner_body = self.rel_pc();
    try self.emit_seq(&.{
        .{ .op = .load_local, .a = ctx.c_slot },
        .{ .op = .load_local, .a = ctx.vset_slot },
        .{ .op = .in_set, .a = 2 },
        .{ .op = .build_push_filter, .a = ctx.c_slot },
        .{ .op = .iter_next, .a = @intCast(inner_body) },
    }, span);
    self.code.items[inner_ipc].b = self.rel_pc();
    if (ctx.has_exists) {
        _ = try self.emit_loc(.iter_next, @intCast(outer_body), span);
        self.code.items[outer_ipc].b = self.rel_pc();
    }
    _ = try self.emit_op(.build_end, span);
}

pub fn step_set_filter_pair(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const cidx: usize = t.aux1;
    assert(t.kind == .set_filter_pair);
    assert(cidx < self.sfp_ctxs.items.len);
    const ctx = self.sfp_ctxs.items[cidx];
    if (t.step == 0) {
        const saved = self.next_local;
        const nloc: u16 = if (ctx.has_exists) 4 else if (ctx.is_key_in_set) 3 else 2;
        const base = self.alloc_locals(nloc) orelse return;
        self.sfp_ctxs.items[cidx].saved_local = saved;
        self.sfp_ctxs.items[cidx].vset_slot = base;
        self.sfp_ctxs.items[cidx].c_slot = base + 1;
        if (ctx.has_exists) {
            self.sfp_ctxs.items[cidx].eset_slot = base + 2;
            self.sfp_ctxs.items[cidx].v_slot = base + 3;
        } else if (ctx.is_key_in_set) {
            self.sfp_ctxs.items[cidx].v_slot = base + 2;
        }
        self.tasks.items[ti].step = 1;
        try self.push_expr_lazy(ctx.vset_expr, ctx.primed, true, ctx.bind_limit);
        return;
    }
    if (t.step == 1) {
        _ = try self.emit(.{ .op = .check_set }, t.expr);
        _ = try self.emit(.{ .op = .store_local, .a = ctx.vset_slot }, t.expr);
        const j1 = (try emit_empty_set_guard(self, ctx.vset_slot, t.expr)) orelse return;
        self.sfp_ctxs.items[cidx].empty_jmp1 = j1;
        if (ctx.is_key_in_set) {
            self.tasks.items[ti].step = 3;
            try self.push_expr_lazy(ctx.key_or_s_expr, ctx.primed, true, ctx.bind_limit);
            return;
        }
        if (ctx.has_exists) {
            self.tasks.items[ti].step = 2;
            try self.push_expr_lazy(ctx.key_or_s_expr, ctx.primed, true, ctx.bind_limit);
            return;
        }
        self.tasks.items[ti].step = 3;
        try self.push_expr_lazy(ctx.edge_expr, ctx.primed, true, ctx.bind_limit);
        try self.push_expr_lazy(ctx.key_or_s_expr, ctx.primed, false, ctx.bind_limit);
        return;
    }
    if (t.step == 2) {
        assert(ctx.has_exists);
        _ = try self.emit(.{ .op = .check_set }, t.expr);
        _ = try self.emit(.{ .op = .store_local, .a = ctx.v_slot }, t.expr);
        const j2 = (try emit_empty_set_guard(self, ctx.v_slot, t.expr)) orelse return;
        self.sfp_ctxs.items[cidx].empty_jmp2 = j2;
        self.tasks.items[ti].step = 3;
        try self.push_expr_lazy(ctx.edge_expr, ctx.primed, true, ctx.bind_limit);
        return;
    }
    try finish_set_filter_pair(self, ctx, t.expr);
    const done_rel = self.rel_pc();
    if (ctx.empty_jmp1 != invalid_pc) self.code.items[ctx.empty_jmp1].a = done_rel;
    if (ctx.empty_jmp2 != invalid_pc) self.code.items[ctx.empty_jmp2].a = done_rel;
    self.pop_ctx_task(&self.sfp_ctxs, cidx, ctx.saved_local);
}

comptime {
    _ = ir_comp_ctx;
    _ = ir_types;
}
