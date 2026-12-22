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

pub fn find_choose_hoist(self: *const Compiler, expr: ExprId) ?ExprId {
    const ci = self.ir();
    assert(expr < ci.tags.len);
    return if (ci.tags[expr] == .choose) expr else null;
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
    _ = self;
    _ = ti;
    return false;
}

pub fn step_map_filter(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    _ = self;
    _ = ti;
}

pub fn step_set_filter_pair(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    _ = self;
    _ = ti;
}

comptime {
    _ = ir_comp_ctx;
    _ = ir_types;
}
