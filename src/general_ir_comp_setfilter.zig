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
const invalid = core_ir.invalid_id;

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
                if (fl.may_error or fl.impure or fl.level > 1) continue;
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

pub fn step_set_filter_pair(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    _ = self;
    _ = ti;
}

comptime {
    _ = ir_comp_ctx;
    _ = ir_types;
}
