//! CoreIR action guard/conjunction ordering, ENABLED guard compilation and changed-var extract.
//! Zero imports of `ast.zig` or `eval.zig`.
const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const general_ir = @import("general_ir.zig");
const ir_comp = @import("general_ir_comp.zig");
const ir_comp_ctx = @import("general_ir_comp_ctx.zig");

const Compiler = ir_comp.Compiler;
const ExprId = core_ir.ExprId;
const CoreOp = core_ir.CoreOp;
const invalid = core_ir.invalid_id;
const max_mask_vars = general_ir.max_mask_vars;

pub fn compile_action_guard(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    assert(t.kind == .action);
    _ = self.tasks.pop();
    try self.push_task(.{ .kind = .emit_guard_check, .expr = t.expr });
    try self.push_task(.{
        .kind = .expr,
        .expr = t.expr,
        .primed = false,
        .bind_limit = t.bind_limit,
    });
}

pub fn is_simple_primed_assign(self: *const Compiler, expr: ExprId) bool {
    const ci = self.ir();
    assert(expr < ci.tags.len);
    if (ci.tags[expr] != .op) return false;
    const op = ci.op_of(expr);
    if (op != .eq and op != .in_set and op != .subseteq) return false;
    const args = ci.ids_slice(ci.b[expr], ci.c[expr]);
    if (args.len != 2) return false;
    return self.as_primed_var_id(args[0]) != null;
}

pub fn order_action_conj_args(
    self: *const Compiler,
    args: []const ExprId,
    out: []ExprId,
) usize {
    assert(out.len >= args.len);
    var any_may_error = false;
    for (args) |a| {
        if (self.ir().meta[a].flags.may_error) {
            any_may_error = true;
            break;
        }
    }
    if (any_may_error) {
        @memcpy(out[0..args.len], args);
        return args.len;
    }
    var n: usize = 0;
    for (args) |a| {
        const mi = self.analyze_mask(a, true);
        if (mi.write == 0 and mi.read_nxt == 0) {
            out[n] = a;
            n += 1;
        }
    }
    for (args) |a| {
        const mi = self.analyze_mask(a, true);
        if (!(mi.write == 0 and mi.read_nxt == 0)) {
            out[n] = a;
            n += 1;
        }
    }
    assert(n == args.len);
    return n;
}

fn resolve_primed_var(self: *const Compiler, expr0: ExprId, bl0: u16) ?u32 {
    const ci = self.ir();
    var expr = expr0;
    var bl = bl0;
    var hops: u8 = 0;
    while (hops < 8) : (hops += 1) {
        if (self.as_primed_var_id(expr)) |vi| return vi;
        if (ci.tags[expr] == .local_ref) {
            const lb = self.lookup_bind(ci.a[expr], bl) orelse return null;
            if (lb.kind != .thunk) return null;
            expr = lb.expr;
            bl = lb.bind_base;
            continue;
        }
        return null;
    }
    return null;
}

pub fn compile_action_op(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci = self.ir();
    assert(ci.tags[t.expr] == .op);
    const op = ci.op_of(t.expr);
    const args = ci.ids_slice(ci.b[t.expr], ci.c[t.expr]);
    switch (op) {
        .and_ => {
            if (args.len == 0) {
                _ = self.tasks.pop();
                return;
            }
            var ordered: [64]ExprId = undefined;
            const use_args = if (args.len <= ordered.len) blk: {
                const n = self.order_action_conj_args(args, &ordered);
                break :blk ordered[0..n];
            } else args;
            _ = self.tasks.pop();
            var k = use_args.len;
            while (k > 0) {
                k -= 1;
                try self.push_at(.action, use_args[k], false, t.bind_limit);
            }
        },
        .or_ => try self.compile_action_disj(ti, args),
        .imp => try self.compile_action_imp(ti, args),
        .box_act => try self.compile_action_box(ti, args),
        .angle_act => try self.compile_action_angle(ti, args),
        .eq, .in_set, .subseteq => {
            if (args.len == 2 and resolve_primed_var(self, args[0], t.bind_limit) != null) {
                return self.compile_action_assign(ti, op, args);
            }
            if (op == .eq and args.len == 2) {
                if (try self.try_compile_unch_eq(ti, args[0], args[1], true)) return;
            }
            return self.compile_action_guard(ti);
        },
        else => return self.compile_action_guard(ti),
    }
}

fn step_enabled_and(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    assert(t.kind == .enabled_guard);
    assert(t.expr < self.ir().tags.len);
    var conjs: [32]ExprId = undefined;
    const cn = self.flatten_pred_conjs(t.expr, &conjs) orelse {
        self.aborted = true;
        return;
    };
    var guards: [32]ExprId = undefined;
    var gn: usize = 0;
    for (conjs[0..cn]) |a| {
        if (self.is_simple_primed_assign(a)) continue;
        const ami = self.analyze_mask(a, true);
        if (ami.read_nxt == 0 and ami.write == 0) {
            if (gn >= guards.len) {
                self.aborted = true;
                return;
            }
            guards[gn] = a;
            gn += 1;
        } else if (!is_unchanged_eq_expr(self, a)) {
            self.aborted = true;
            return;
        }
    }
    if (gn == 0) {
        try self.emit_const_and_pop(self.pool.mk_bool(true), t.expr);
        return;
    }
    if (t.step == 0) {
        self.tasks.items[ti].aux1 = @intCast(self.patches.items.len);
        self.tasks.items[ti].step = 1;
        try self.push_child(t, .{ .kind = .expr, .expr = guards[0], .primed = false });
        return;
    }
    if (t.step < gn) {
        const jpc = try self.emit(.{ .op = .jmp_false_keep }, t.expr);
        try self.patches.append(self.gpa, jpc);
        self.tasks.items[ti].step = t.step + 1;
        try self.push_child(t, .{ .kind = .expr, .expr = guards[t.step], .primed = false });
        return;
    }
    const end_rel = self.rel_pc();
    for (self.patches.items[t.aux1..]) |jpc| self.code.items[jpc].a = end_rel;
    self.patches.shrinkRetainingCapacity(t.aux1);
    _ = self.tasks.pop();
}

pub fn step_compile_enabled_guard(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci = self.ir();
    assert(t.kind == .enabled_guard);
    assert(t.expr < ci.tags.len);
    const mi = self.analyze_mask(t.expr, true);
    if (!mi.parallel_safe or !mi.closed) {
        self.aborted = true;
        return;
    }
    if (ci.tags[t.expr] == .op and ci.op_of(t.expr) == .and_) {
        return step_enabled_and(self, ti);
    }
    if (ci.tags[t.expr] == .let_bind) {
        const bbase: u32 = @intCast(self.binds.items.len);
        const head = (try self.push_bind(.{
            .sym = ci.a[t.expr],
            .kind = .thunk,
            .prev = t.bind_limit,
            .expr = ci.b[t.expr],
            .bind_base = t.bind_limit,
        })) orelse return;
        _ = self.tasks.pop();
        try self.push_task(.{ .kind = .pop_binds, .aux1 = bbase });
        try self.push_at(.enabled_guard, ci.c[t.expr], false, head);
        return;
    }
    if (ci.tags[t.expr] == .op_call) {
        const sinfo = self.sym_info(ci.a[t.expr]);
        if (sinfo.def_idx != invalid and sinfo.def_idx < self.model.defs.len) {
            const def = self.def_of(sinfo.def_idx);
            const params = self.def_params(sinfo.def_idx);
            const args = self.ids_of(t.expr);
            if (!def.is_recursive and params.len == args.len) {
                const bbase: u32 = @intCast(self.binds.items.len);
                var head: u16 = 0;
                for (params, args) |ps, a| {
                    head = (try self.push_bind(.{
                        .sym = ps,
                        .kind = .thunk,
                        .prev = head,
                        .expr = a,
                        .bind_base = t.bind_limit,
                    })) orelse return;
                }
                _ = self.tasks.pop();
                try self.push_apply_cleanup(bbase);
                try self.push_at(.enabled_guard, def.body, false, head);
                return;
            }
        }
    }
    self.aborted = true;
}

fn is_unchanged_eq_expr(self: *const Compiler, expr: ExprId) bool {
    const ci = self.ir();
    if (ci.tags[expr] != .op or ci.op_of(expr) != .eq) return false;
    const args = ci.ids_slice(ci.b[expr], ci.c[expr]);
    if (args.len != 2) return false;
    var dummy: [max_mask_vars]u16 = undefined;
    return self.emit_unch_eq_vars(args[0], args[1], &dummy) != null;
}

pub fn extract_changed_vars(
    self: *const Compiler,
    unch_expr: ExprId,
    out: *[max_mask_vars]u8,
) ?u8 {
    const ci = self.ir();
    assert(unch_expr < ci.tags.len);
    var stk: [64]ExprId = undefined;
    var sp: usize = 1;
    stk[0] = unch_expr;
    var n: usize = 0;
    var steps: u32 = 0;
    while (sp > 0 and steps < 128) : (steps += 1) {
        sp -= 1;
        const e = stk[sp];
        if (ci.tags[e] == .bool_lit and ci.a[e] != 0) continue;
        if (ci.tags[e] == .op and ci.op_of(e) == .and_) {
            const args = ci.ids_slice(ci.b[e], ci.c[e]);
            if (sp + args.len > stk.len) return null;
            for (args) |a| {
                stk[sp] = a;
                sp += 1;
            }
            continue;
        }
        if (ci.tags[e] == .op and ci.op_of(e) == .eq) {
            const args = ci.ids_slice(ci.b[e], ci.c[e]);
            if (args.len != 2) return null;
            var uv: [max_mask_vars]u16 = undefined;
            const un = self.emit_unch_eq_vars(args[0], args[1], &uv) orelse return null;
            if (n + un > out.len) return null;
            for (uv[0..un]) |vi| {
                out[n] = @intCast(vi);
                n += 1;
            }
            continue;
        }
        return null;
    }
    return if (sp == 0) @intCast(n) else null;
}

comptime {
    _ = CoreOp;
    _ = ir_comp_ctx;
}
