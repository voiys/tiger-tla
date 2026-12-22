//! CoreIR set-filter membership fusion, structural record/tuple equality and simple ops.
//! Zero imports of `ast.zig` or `eval.zig`.
const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const ir_comp = @import("general_ir_comp.zig");
const ir_types = @import("general_ir_types.zig");

const Compiler = ir_comp.Compiler;
const ExprId = core_ir.ExprId;
const CoreOp = core_ir.CoreOp;
const Op = ir_types.Op;

pub fn try_compile_in_filter(
    self: *Compiler,
    ti: usize,
    negate: bool,
    elem_expr: ExprId,
    set_expr0: ExprId,
) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(ti < self.tasks.items.len);
    const set_expr = self.unwrap_pure_expr(set_expr0);
    if (ci.tags[set_expr] != .set_filter) return false;
    const t = self.tasks.items[ti];
    self.tasks.items[ti] = .{
        .kind = .in_filter,
        .expr = t.expr,
        .primed = t.primed,
        .bind_limit = t.bind_limit,
        .aux1 = @intFromBool(negate),
        .aux2 = elem_expr,
        .aux3 = set_expr,
    };
    return true;
}

pub fn step_compile_in_filter(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci = self.ir();
    assert(t.kind == .in_filter);
    const negate = t.aux1 != 0;
    const elem_expr = t.aux2;
    const sf = t.aux3;
    const sf_sym = ci.a[sf];
    const sf_set = ci.b[sf];
    const sf_pred = ci.c[sf];
    if (t.step == 0) {
        const saved = self.next_local;
        const slot = self.alloc_locals(1) orelse return;
        self.tasks.items[ti].slot = slot;
        self.tasks.items[ti].aux4 = saved;
        self.tasks.items[ti].step = 1;
        try self.push_expr_lazy(elem_expr, t.primed, false, t.bind_limit);
        return;
    }
    if (t.step == 1) {
        _ = try self.emit_loc(.store_local, t.slot, t.expr);
        self.tasks.items[ti].step = 2;
        try self.push_expr_lazy(sf_set, t.primed, false, t.bind_limit);
        return;
    }
    if (t.step == 2) {
        _ = try self.emit(.{ .op = .check_set }, sf_set);
        _ = try self.emit_loc(.load_local, t.slot, t.expr);
        _ = try self.emit(.{ .op = .in_set, .a = 2 }, t.expr);
        const jfalse = try self.emit(.{ .op = .jmp_false_keep }, t.expr);
        const bbase: u32 = @intCast(self.binds.items.len);
        const head = (try self.bind_slot(sf_sym, t.bind_limit, t.slot)) orelse return;
        self.tasks.items[ti].aux2 = jfalse;
        self.tasks.items[ti].aux3 = bbase;
        self.tasks.items[ti].step = 3;
        try self.push_expr_lazy(sf_pred, t.primed, false, head);
        return;
    }
    self.binds.shrinkRetainingCapacity(t.aux3);
    _ = try self.emit(.{ .op = .to_bool }, t.expr);
    self.code.items[t.aux2].a = self.rel_pc();
    if (negate) _ = try self.emit(.{ .op = .not_op }, t.expr);
    self.release_locals(@intCast(t.aux4));
    _ = self.tasks.pop();
}

pub fn try_compile_eq_struct(
    self: *Compiler,
    ti: usize,
    lhs0: ExprId,
    rhs0: ExprId,
) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(ti < self.tasks.items.len);
    const lhs = self.unwrap_pure_expr(lhs0);
    const rhs = self.unwrap_pure_expr(rhs0);
    const lit_first = ci.tags[lhs] == .record and ci.tags[rhs] != .record;
    const rec_e = if (lit_first) lhs else if (ci.tags[rhs] == .record) rhs else return false;
    const other_e = if (lit_first) rhs else lhs;
    const fs = ci.fields_slice(ci.a[rec_e], ci.b[rec_e]);
    if (fs.len == 0 or fs.len > 16) return false;
    const t = self.tasks.items[ti];
    if (self.field_names.items.len + fs.len >= std.math.maxInt(u16)) return false;
    const fstart: u16 = @intCast(self.field_names.items.len);
    var sorted = true;
    var prev_name: u32 = 0;
    for (fs, 0..) |f, i| {
        if (i > 0 and f.name <= prev_name) sorted = false;
        prev_name = f.name;
        try self.field_names.append(self.gpa, f.name);
    }
    const flags: u8 = 1 | (@as(u8, @intFromBool(lit_first)) << 2) |
        (@as(u8, @intFromBool(sorted)) << 3);
    _ = self.tasks.pop();
    try self.push_task(.{
        .kind = .emit_bin_op,
        .expr = t.expr,
        .aux1 = @backingInt(Op.eq),
        .aux2 = flags,
        .aux3 = @intCast(fs.len),
        .aux4 = fstart,
    });
    if (lit_first) {
        try self.push_child(t, .{ .kind = .expr, .expr = other_e });
    }
    var k = fs.len;
    while (k > 0) {
        k -= 1;
        try self.push_child(t, .{ .kind = .expr, .expr = fs[k].expr });
    }
    if (!lit_first) {
        try self.push_child(t, .{ .kind = .expr, .expr = other_e });
    }
    return true;
}

pub fn compile_simple_op(
    self: *Compiler,
    ti: usize,
    op: CoreOp,
    args: []const ExprId,
) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci = self.ir();
    assert(ci.tags[t.expr] == .op);
    const vm_op = Compiler.expr_op_to_vm(op) orelse {
        self.aborted = true;
        return;
    };
    if (t.step < args.len) {
        self.tasks.items[ti].step = t.step + 1;
        try self.push_child(t, .{
            .kind = .expr,
            .expr = args[t.step],
            .lazy = op == .domain and t.lazy,
        });
        return;
    }
    _ = self.tasks.pop();
    _ = try self.emit(.{ .op = vm_op, .a = @intCast(args.len) }, t.expr);
}

pub fn short_circuit_arg_cost(self: *const Compiler, expr: ExprId) u32 {
    const ci = self.ir();
    assert(expr < ci.tags.len);
    return switch (ci.tags[expr]) {
        .bool_lit, .int_lit, .str_lit, .const_val, .state_var, .local_ref => 1,
        .field_get, .tuple_proj => 2,
        .op => 3,
        .builtin_call, .op_call, .fcn_apply => 4,
        else => 8,
    };
}
