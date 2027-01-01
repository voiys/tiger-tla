//! CoreIR compiler task stack, unit drivers and action dispatch loop.
//! Zero imports of `ast.zig` or `eval.zig`. Zero recursion.
const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const ir_common = @import("general_ir_common.zig");
const ir_comp = @import("general_ir_comp.zig");
const ir_comp_ctx = @import("general_ir_comp_ctx.zig");
const ir_types = @import("general_ir_types.zig");

const Compiler = ir_comp.Compiler;
const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;
const Inst = ir_types.Inst;
const Task = ir_comp_ctx.Task;
const TaskKind = ir_comp_ctx.TaskKind;
const invalid = core_ir.invalid_id;
const max_compile_tasks = ir_common.max_compile_tasks;

pub fn push_task(self: *Compiler, t: Task) error{OutOfMemory}!void {
    assert(self.code.items.len == self.spans.items.len);
    if (self.tasks.items.len >= max_compile_tasks) {
        self.aborted = true;
        return;
    }
    try self.tasks.append(self.gpa, t);
    assert(self.tasks.items.len <= max_compile_tasks);
}

pub fn task_at(self: *const Compiler, ti: usize) Task {
    assert(ti < self.tasks.items.len);
    const t = self.tasks.items[ti];
    assert(t.bind_limit <= self.binds.items.len);
    return t;
}

pub fn push_child(self: *Compiler, t: Task, c: Task.Child) error{OutOfMemory}!void {
    assert(t.bind_limit <= self.binds.items.len);
    assert(c.bind_limit == null or c.bind_limit.? <= self.binds.items.len);
    try self.push_task(t.child(c));
}

pub fn push_expr_lazy(
    self: *Compiler,
    expr: ExprId,
    primed: bool,
    lazy: bool,
    bind_limit: u16,
) error{OutOfMemory}!void {
    assert(expr < self.ir().tags.len);
    assert(bind_limit <= self.binds.items.len);
    try self.push_task(.{
        .kind = .expr,
        .expr = expr,
        .primed = primed,
        .lazy = lazy,
        .bind_limit = bind_limit,
    });
}

pub fn step_push(
    self: *Compiler,
    ti: usize,
    step: u16,
    t: Task,
    c: Task.Child,
) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    assert(self.tasks.items[ti].kind == t.kind);
    self.tasks.items[ti].step = step;
    try self.push_child(t, c);
}

pub fn push_at(
    self: *Compiler,
    kind: TaskKind,
    expr: ExprId,
    primed: bool,
    bind_limit: u16,
) error{OutOfMemory}!void {
    if (kind == .expr) return self.push_expr_lazy(expr, primed, false, bind_limit);
    assert(expr < self.ir().tags.len);
    assert(bind_limit <= self.binds.items.len);
    try self.push_task(.{
        .kind = kind,
        .expr = expr,
        .primed = primed,
        .bind_limit = bind_limit,
    });
}

pub fn compile_unit_expr(
    self: *Compiler,
    root: ExprId,
    allow_nxt: bool,
    want_bool: bool,
) error{OutOfMemory}!u32 {
    assert(root < self.ir().tags.len);
    self.reset_unit(allow_nxt, false);
    const entry: u32 = @intCast(self.code.items.len);
    const has_hdr = try self.begin_unit_top_cache(root);
    try self.compile_subexpr(root, false);
    if (self.aborted) return self.rollback_checked();
    try self.finish_unit_top_cache(entry, has_hdr, root);
    if (self.aborted) return self.rollback_checked();
    _ = try self.emit(.{ .op = if (want_bool) .ret_bool else .ret_val }, root);
    return if (self.aborted) try self.rollback_checked() else entry;
}

pub fn compile_unit_action(self: *Compiler, root: ExprId) error{OutOfMemory}!u32 {
    return compile_unit_action_mode(self, root, false);
}

pub fn compile_unit_action_mode(
    self: *Compiler,
    root: ExprId,
    is_enabled: bool,
) error{OutOfMemory}!u32 {
    assert(root < self.ir().tags.len);
    self.reset_unit(true, true);
    self.in_enabled = is_enabled;
    defer self.in_enabled = false;
    const entry: u32 = @intCast(self.code.items.len);
    const has_hdr = try self.begin_unit_top_cache(root);
    try self.push_at(.action, root, false, 0);
    try self.run_tasks();
    if (self.aborted) return self.rollback_checked();
    try self.finish_unit_top_cache(entry, has_hdr, root);
    if (self.aborted) return self.rollback_checked();
    _ = try self.emit(.{ .op = .emit_action }, root);
    return if (self.aborted) try self.rollback_checked() else entry;
}

pub fn compile_unit_expr_with_locals(
    self: *Compiler,
    root: ExprId,
    syms: []const SymId,
) error{OutOfMemory}!u32 {
    assert(root < self.ir().tags.len);
    assert(syms.len >= 1);
    assert(syms.len <= 2);
    self.reset_unit(false, false);
    const entry: u32 = @intCast(self.code.items.len);
    var head: u16 = 0;
    for (syms, 0..) |sym, k| {
        head = (try self.bind_slot(sym, head, @intCast(k))) orelse return self.rollback_checked();
    }
    self.next_local = @intCast(syms.len);
    self.max_unit_local = self.next_local;
    try self.push_at(.expr, root, false, head);
    try self.run_tasks();
    if (self.aborted) return self.rollback_checked();
    _ = try self.emit(.{ .op = .ret_bool }, root);
    return if (self.aborted) try self.rollback_checked() else entry;
}

pub fn compile_subexpr(self: *Compiler, root: ExprId, primed: bool) error{OutOfMemory}!void {
    assert(root < self.ir().tags.len);
    try self.push_at(.expr, root, primed, 0);
    try self.run_tasks();
}

pub fn run_tasks(self: *Compiler) error{OutOfMemory}!void {
    assert(self.code.items.len == self.spans.items.len);
    var steps: u32 = 0;
    while (self.tasks.items.len > 0 and !self.aborted) : (steps += 1) {
        if (steps >= 32768) {
            self.aborted = true;
            return;
        }
        const ti = self.tasks.items.len - 1;
        const t = self.tasks.items[ti];
        switch (t.kind) {
            .pop_binds, .pop_local, .pop_depth => self.step_pop_task(t),
            .finish_thunk_ret => try step_finish_thunk_ret(self, t),
            .emit_let_thunks => try self.step_emit_let_thunks(ti),
            .emit_call_def,
            .emit_eq_nxt_var_except1,
            .emit_eq_fcn_except1,
            .emit_load_local,
            .emit_load_const,
            .emit_store_local,
            .emit_eval_enabled,
            .emit_bin_op,
            .emit_load_var_field,
            => try self.step_emit_simple(t),
            .eq_fixed_rec => try self.step_eq_fixed_rec(ti),
            .beta_fcn => try self.step_beta_fcn(ti),
            .ho_seq => try self.step_ho_seq(ti),
            .ho_fold => try self.step_ho_fold(ti),
            .is_dyadic => try self.step_is_dyadic(ti),
            .rec_set_fold => try self.step_rec_set_fold(ti),
            .in_filter => try self.step_compile_in_filter(ti),
            .quant_filter => try self.step_quant_filter(ti),
            .fold_filter => try self.step_fold_filter(ti),
            .set_filter_pair => try self.step_set_filter_pair(ti),
            .unroll_quant => try self.step_unroll_quant(ti),
            .quant_hoist => try self.step_quant_hoist(ti),
            .quant_one_point => try self.step_quant_one_point(ti),
            .map_filter => try self.step_map_filter(ti),
            .emit_guard_check,
            .emit_cmp_guard,
            .emit_load_cur_var,
            .emit_narrow_check,
            => try step_emit_action_helper(self, ti),
            .action_quant_filter => try self.step_action_quant_filter(ti),
            .card_filter => try self.step_card_filter(ti),
            .action => try self.step_compile_action(ti),
            .enabled_guard => try self.step_compile_enabled_guard(ti),
            .field_proj => try self.step_compile_field_proj(ti),
            .fcn_self_update => try self.step_compile_fcn_self_update(ti),
            .fcn_self_update_br => try self.step_compile_fcn_self_update_br(ti),
            .set_empty_cmp => try self.step_compile_set_empty_cmp(ti),
            .set_empty_cup => try self.step_compile_set_empty_cup(ti),
            .set_empty_cap => try self.step_compile_set_empty_cap(ti),
            .union_check => try self.step_compile_union_check(ti),
            .in_bin_set => try self.step_compile_in_bin_set(ti),
            .in_small_set_lit => try self.step_compile_in_small_set_lit(ti),
            .expr => try self.step_compile_expr(ti),
            .except_var => try self.step_compile_except_var(ti),
            .assign_rhs => try self.step_compile_assign_rhs(ti),
        }
    }
    assert(self.aborted or self.tasks.items.len == 0);
}

pub fn step_pop_task(self: *Compiler, t: Task) void {
    assert(self.tasks.items.len > 0);
    assert(self.code.items.len == self.spans.items.len);
    switch (t.kind) {
        .pop_binds => self.binds.shrinkRetainingCapacity(t.aux1),
        .pop_local => self.release_locals(t.slot),
        .pop_depth => self.inline_depth -= 1,
        else => unreachable,
    }
    _ = self.tasks.pop();
}

fn step_finish_thunk_ret(self: *Compiler, t: Task) error{OutOfMemory}!void {
    assert(self.tasks.items.len > 0);
    assert(t.expr != invalid);
    _ = try self.emit(.{ .op = .dup }, t.expr);
    _ = try self.emit(.{ .op = .store_local, .a = t.slot }, t.expr);
    _ = try self.emit(.{ .op = .ret_thunk }, t.expr);
    _ = self.tasks.pop();
}

pub fn step_emit_simple(self: *Compiler, t: Task) error{OutOfMemory}!void {
    assert(self.tasks.items.len > 0);
    assert(t.expr != invalid);
    const inst: Inst = switch (t.kind) {
        .emit_call_def => .{
            .op = .call_def,
            .flags = @intFromBool(t.primed),
            .a = t.slot,
            .b = 0,
        },
        .emit_eq_nxt_var_except1 => .{
            .op = .eq_nxt_var_except1,
            .flags = @intCast(t.aux1),
            .a = t.slot,
        },
        .emit_eq_fcn_except1 => .{ .op = .eq_fcn_except1, .flags = @intCast(t.aux1) },
        .emit_load_local => .{ .op = .load_local, .a = t.slot },
        .emit_load_const => .{ .op = .load_const, .a = t.slot },
        .emit_store_local => .{ .op = .store_local, .a = t.slot },
        .emit_eval_enabled => .{ .op = .eval_enabled, .a = t.slot, .b = @intCast(t.aux1) },
        .emit_bin_op => .{
            .op = @fromBackingInt(@intCast(t.aux1)),
            .flags = @intCast(t.aux2),
            .a = if (t.aux3 != 0) @intCast(t.aux3) else 2,
            .b = @intCast(t.aux4),
        },
        .emit_load_var_field => .{
            .op = .load_cur_var_field,
            .flags = @intCast(t.aux1),
            .a = t.slot,
            .b = @intCast(t.aux2),
        },
        else => unreachable,
    };
    _ = try self.emit(inst, t.expr);
    _ = self.tasks.pop();
}

fn step_emit_action_helper(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    assert(t.expr != invalid);
    switch (t.kind) {
        .emit_guard_check => {
            _ = try self.emit(.{ .op = .guard_check }, t.expr);
            _ = self.tasks.pop();
        },
        .emit_cmp_guard => {
            _ = try self.emit(.{ .op = @fromBackingInt(@intCast(t.aux1)), .a = 2 }, t.expr);
            _ = try self.emit(.{ .op = .guard_check }, t.expr);
            _ = self.tasks.pop();
        },
        .emit_load_cur_var => {
            _ = try self.emit(.{ .op = .load_cur_var, .a = t.slot }, t.expr);
            _ = self.tasks.pop();
        },
        .emit_narrow_check => {
            _ = try self.emit(.{ .op = .load_cur_var, .a = t.slot }, t.expr);
            _ = try self.emit(.{ .op = .eq, .a = 2 }, t.expr);
            _ = try self.emit(.{ .op = .guard_check }, t.expr);
            _ = self.tasks.pop();
        },
        else => unreachable,
    }
}

pub fn step_compile_action(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    assert(t.kind == .action);
    const ci = self.ir();
    assert(t.expr < ci.tags.len);
    switch (ci.tags[t.expr]) {
        .op => try self.compile_action_op(ti),
        .if_expr => try self.compile_if(true, ti, ci.a[t.expr], ci.b[t.expr], ci.c[t.expr]),
        .quant_all, .quant_ex => try self.compile_action_quant(ti),
        .let_bind => try self.compile_let_bind(ti, true),
        .local_ref => {
            if (t.step == 0) {
                if (self.lookup_bind(ci.a[t.expr], t.bind_limit)) |lb| {
                    if (lb.kind == .thunk) {
                        if (self.inline_depth >= ir_common.max_inline_depth) {
                            self.aborted = true;
                            return;
                        }
                        self.inline_depth += 1;
                        _ = self.tasks.pop();
                        try self.push_task(.{ .kind = .pop_depth });
                        try self.push_at(.action, lb.expr, false, lb.bind_base);
                        return;
                    }
                }
            }
            try self.finish_action_call(ti, t);
        },
        .op_call => try self.finish_action_call(ti, t),
        .trap => {
            _ = self.tasks.pop();
            _ = try self.emit(.{ .op = .case_fail }, t.expr);
        },
        else => try self.compile_action_guard(ti),
    }
}

pub fn finish_action_call(self: *Compiler, ti: usize, t: Task) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    assert(t.kind == .action);
    if (t.step == 0 and self.tag_of(t.expr) == .op_call) {
        const sinfo = self.sym_info(self.ir().a[t.expr]);
        if (sinfo.def_idx != invalid and sinfo.def_idx < self.model.defs.len) {
            const def = self.def_of(sinfo.def_idx);
            if (def.is_recursive) {
                self.aborted = true;
                return;
            }
            const args = self.ids_of(t.expr);
            if (try self.inline_def_body(sinfo.def_idx, args, true, t)) return;
        }
    }
    try self.compile_action_guard(ti);
}
