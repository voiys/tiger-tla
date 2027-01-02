//! CoreIR expression operator lowering, lazy membership fusion and Cardinality(filter).
//! Zero imports of `ast.zig` or `eval.zig`.
const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const ir_comp = @import("general_ir_comp.zig");
const ir_comp_ctx = @import("general_ir_comp_ctx.zig");
const ir_comp_infilter = @import("general_ir_comp_infilter.zig");
const ir_comp_unchanged = @import("general_ir_comp_unchanged.zig");
const ir_types = @import("general_ir_types.zig");

const Compiler = ir_comp.Compiler;
const ExprId = core_ir.ExprId;
const CoreOp = core_ir.CoreOp;
const Op = ir_types.Op;
const invalid = core_ir.invalid_id;

pub fn expr_op_to_vm(op: CoreOp) ?Op {
    assert(@backingInt(op) <= std.math.maxInt(u8));
    assert(@sizeOf(Op) == 1);
    return switch (op) {
        .eq => .eq,
        .ne => .ne,
        .eqv => .eqv,
        .lt => .lt,
        .le => .le,
        .gt => .gt,
        .ge => .ge,
        .add => .add,
        .sub => .sub,
        .mul => .mul,
        .div_floor => .div_floor,
        .mod_op => .mod_op,
        .pow_op => .pow_op,
        .neg => .neg,
        .dot_dot => .dot_dot,
        .not_op => .not_op,
        .in_set => .in_set,
        .not_in_set => .not_in_set,
        .subseteq => .subseteq,
        .cup => .set_cup,
        .cap => .set_cap,
        .set_diff => .set_diff,
        .powerset => .powerset,
        .big_union => .big_union,
        .domain => .domain,
        .seq_cat => .seq_cat,
        .fcn_single => .fcn_single,
        .fcn_combine => .fcn_combine,
        .cross => .cross,
        .fcn_set => .fcn_set,
        .set_enum => .mk_set,
        .tuple => .mk_tuple,
        else => null,
    };
}

pub fn try_compile_expr_in_set(
    self: *Compiler,
    ti: usize,
    op: CoreOp,
    args: []const ExprId,
) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(ti < self.tasks.items.len);
    assert(args.len == 2);
    if (op != .in_set and op != .not_in_set) return false;
    const rhs = self.unwrap_pure_expr(args[1]);
    if (ci.tags[rhs] == .op and ci.op_of(rhs) == .domain) {
        const dargs = ci.ids_slice(ci.b[rhs], ci.c[rhs]);
        if (dargs.len == 1) {
            const t = self.tasks.items[ti];
            _ = self.tasks.pop();
            try self.push_task(.{
                .kind = .emit_bin_op,
                .expr = t.expr,
                .aux1 = @backingInt(Op.in_domain),
                .aux2 = @intFromBool(op == .not_in_set),
            });
            try self.push_child(t, .{ .kind = .expr, .expr = dargs[0], .lazy = true });
            try self.push_child(t, .{ .kind = .expr, .expr = args[0] });
            return true;
        }
    }
    if (try self.try_compile_in_bin_set(ti, op == .not_in_set, args[0], rhs)) return true;
    if (try self.try_compile_in_union(ti, op == .not_in_set, args[0], args[1])) return true;
    if (try self.try_compile_in_filter(ti, op == .not_in_set, args[0], rhs)) return true;
    if (try self.try_compile_in_small_set_lit(ti, op == .not_in_set, args[0], rhs)) return true;
    if (try @import("general_ir_comp_perm.zig").try_compile_in_perm(
        self,
        ti,
        op == .not_in_set,
        args[0],
        args[1],
    )) return true;
    return false;
}

fn compile_check_enum_seq(
    self: *Compiler,
    ti: usize,
    args: []const ExprId,
) error{OutOfMemory}!void {
    assert(args.len >= 1);
    const t = self.task_at(ti);
    assert(t.step <= args.len);
    if (t.step == 0) {
        self.tasks.items[ti].step = 1;
        try self.push_child(t, .{ .kind = .expr, .expr = args[0] });
        return;
    }
    _ = try self.emit(.{ .op = .check_set, .flags = 3 }, args[t.step - 1]);
    if (t.step > 1) _ = try self.emit_op(.pop, args[t.step - 1]);
    if (t.step < args.len) {
        const next_arg = args[t.step];
        self.tasks.items[ti].step = t.step + 1;
        try self.push_child(t, .{ .kind = .expr, .expr = next_arg });
        return;
    }
    _ = self.tasks.pop();
}

pub fn compile_expr_op(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci = self.ir();
    assert(ci.tags[t.expr] == .op);
    const op = ci.op_of(t.expr);
    const args = ci.ids_slice(ci.b[t.expr], ci.c[t.expr]);
    switch (op) {
        .and_ => return self.compile_short_circuit(ti, true, args),
        .or_ => return self.compile_short_circuit(ti, false, args),
        .imp => return self.compile_implies(ti, args),
        .box_act => return self.compile_box_angle_expr(ti, true, args),
        .angle_act => return self.compile_box_angle_expr(ti, false, args),
        .enabled => return self.compile_expr_enabled(ti, args),
        .tuple_check_len => if (args.len == 2) {
            if (t.step == 0) {
                self.tasks.items[ti].step = 1;
                try self.push_child(t, .{ .kind = .expr, .expr = args[0] });
                return;
            }
            if (t.step == 1) {
                const len_id = @backingInt(@import("stdlib.zig").Fn.len);
                _ = try self.emit_ab(.call_builtin, len_id, 1, t.expr);
                self.tasks.items[ti].step = 2;
                try self.push_child(t, .{ .kind = .expr, .expr = args[1] });
                return;
            }
            _ = self.tasks.pop();
            _ = try self.emit(.{ .op = .eq, .a = 2 }, t.expr);
            return;
        },
        .check_enum_seq => if (args.len >= 1) return compile_check_enum_seq(self, ti, args),
        else => {},
    }
    if (op == .eq and args.len == 2 and t.step >= 10) {
        return ir_comp_unchanged.step_compile_unch_eq(self, ti, args[0], args[1]);
    }
    if (t.step == 0) {
        switch (op) {
            .eq, .ne => if (args.len == 2) {
                if (op == .eq and try self.try_compile_eq_nxt_var_except1(ti, args[0], args[1]))
                    return;
                if (op == .eq and try self.try_compile_eq_fcn_except1(ti, args[0], args[1])) return;
                if (op == .eq and try self.try_compile_unch_eq(ti, args[0], args[1], false)) return;
                if (try self.try_compile_set_empty_cmp(ti, op == .eq, args[0], args[1])) return;
                if (op == .eq and try self.try_compile_eq_struct(ti, args[0], args[1])) return;
            },
            .in_set, .not_in_set => if (args.len == 2) {
                if (try self.try_compile_expr_in_set(ti, op, args)) return;
            },
            .subseteq => {},
            .set_enum => if (args.len == 0) {
                try self.emit_const_and_pop(self.pool.empty_set, t.expr);
                return;
            },
            .tuple => if (args.len == 0) {
                try self.emit_const_and_pop(self.pool.empty_tuple, t.expr);
                return;
            },
            .always, .eventually, .leads_to, .wf, .sf, .cdot, .guarantee, .div_real, .sum_fold => {
                self.aborted = true;
                return;
            },
            else => {},
        }
    }
    return self.compile_simple_op(ti, op, args);
}

pub fn try_compile_card_filter(self: *Compiler, ti: usize, arg0: ExprId) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(ti < self.tasks.items.len);
    assert(arg0 < ci.tags.len);
    const t = self.tasks.items[ti];
    const outer = ir_comp_infilter.resolve_set_filter_thunk(self, arg0, t.bind_limit, true) orelse
        return false;
    const outer_sym = ci.a[outer.sf];
    const outer_set = ci.b[outer.sf];
    const outer_pred = ci.c[outer.sf];
    const ctx_idx: u32 = @intCast(self.cf_ctxs.items.len);
    var ctx: ir_comp_ctx.CardFilterCtx = .{
        .outer_sym = outer_sym,
        .outer_set = outer_set,
        .outer_pred = outer_pred,
        .outer_bind = outer.bl,
        .has_inner = false,
    };
    if (ir_comp_infilter.resolve_set_filter_thunk(self, outer_set, outer.bl, true)) |inner| {
        ctx.has_inner = true;
        ctx.inner_sym = ci.a[inner.sf];
        ctx.inner_set = ci.b[inner.sf];
        ctx.inner_pred = ci.c[inner.sf];
        ctx.inner_bind = inner.bl;
    }
    try self.cf_ctxs.append(self.gpa, ctx);
    self.tasks.items[ti] = .{
        .kind = .card_filter,
        .expr = t.expr,
        .primed = t.primed,
        .aux1 = ctx_idx,
    };
    return true;
}

fn start_card_filter(
    self: *Compiler,
    ti: usize,
    cidx: usize,
    ctx: ir_comp_ctx.CardFilterCtx,
    t: ir_comp_ctx.Task,
) error{OutOfMemory}!void {
    assert(cidx < self.cf_ctxs.items.len);
    assert(ti < self.tasks.items.len);
    const saved = self.next_local;
    const acc = self.alloc_locals(2) orelse return;
    const zero_v = self.pool.mk_int(0) catch {
        self.aborted = true;
        return;
    };
    const zci = (try self.intern_const(zero_v)) orelse return;
    _ = try self.emit(.{ .op = .load_const, .a = zci }, t.expr);
    _ = try self.emit_loc(.store_local, acc, t.expr);
    self.cf_ctxs.items[cidx].saved_local = saved;
    self.cf_ctxs.items[cidx].acc_slot = acc;
    self.tasks.items[ti].step = 1;
    const src_set = if (ctx.has_inner) ctx.inner_set else ctx.outer_set;
    const src_bl = if (ctx.has_inner) ctx.inner_bind else ctx.outer_bind;
    try self.push_expr_lazy(src_set, t.primed, false, src_bl);
}

pub fn step_card_filter(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const cidx: usize = t.aux1;
    assert(t.kind == .card_filter);
    assert(cidx < self.cf_ctxs.items.len);
    const ctx = self.cf_ctxs.items[cidx];
    if (t.step == 0) {
        return start_card_filter(self, ti, cidx, ctx, t);
    }
    if (t.step == 1) {
        const vslot: u16 = ctx.acc_slot + 1;
        _ = try self.emit(.{ .op = .check_set }, t.expr);
        self.cf_ctxs.items[cidx].init_pc = try self.emit(
            .{ .op = .iter_push, .flags = 0, .a = vslot },
            t.expr,
        );
        self.cf_ctxs.items[cidx].body_rel = self.rel_pc();
        const bsym = if (ctx.has_inner) ctx.inner_sym else ctx.outer_sym;
        const src_bl = if (ctx.has_inner) ctx.inner_bind else ctx.outer_bind;
        const bbase: u32 = @intCast(self.binds.items.len);
        const head = (try self.bind_slot(bsym, src_bl, vslot)) orelse return;
        self.cf_ctxs.items[cidx].bind_base = bbase;
        self.tasks.items[ti].step = if (ctx.has_inner) 2 else 3;
        const pred = if (ctx.has_inner) ctx.inner_pred else ctx.outer_pred;
        try self.push_expr_lazy(pred, t.primed, false, head);
        return;
    }
    self.binds.shrinkRetainingCapacity(ctx.bind_base);
    if (t.step == 2) {
        self.cf_ctxs.items[cidx].skip_pc1 = try self.emit(.{ .op = .jmp_false }, t.expr);
        const vslot: u16 = ctx.acc_slot + 1;
        const bbase: u32 = @intCast(self.binds.items.len);
        const head = (try self.bind_slot(ctx.outer_sym, ctx.outer_bind, vslot)) orelse return;
        self.cf_ctxs.items[cidx].bind_base = bbase;
        self.tasks.items[ti].step = 3;
        try self.push_expr_lazy(ctx.outer_pred, t.primed, false, head);
        return;
    }
    const jskip = try self.emit(.{ .op = .jmp_false }, t.expr);
    const one_v = self.pool.mk_int(1) catch {
        self.aborted = true;
        return;
    };
    const oci = (try self.intern_const(one_v)) orelse return;
    _ = try self.emit_loc(.load_local, ctx.acc_slot, t.expr);
    _ = try self.emit(.{ .op = .load_const, .a = oci }, t.expr);
    _ = try self.emit(.{ .op = .add, .a = 2 }, t.expr);
    _ = try self.emit_loc(.store_local, ctx.acc_slot, t.expr);
    const skip_rel = self.rel_pc();
    self.code.items[jskip].a = skip_rel;
    if (ctx.has_inner) self.code.items[ctx.skip_pc1].a = skip_rel;
    _ = try self.emit(.{ .op = .iter_next, .a = ctx.body_rel }, t.expr);
    self.code.items[ctx.init_pc].b = self.rel_pc();
    _ = try self.emit_loc(.load_local, ctx.acc_slot, t.expr);
    self.pop_ctx_task(&self.cf_ctxs, cidx, ctx.saved_local);
}

comptime {
    _ = invalid;
}
