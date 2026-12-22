//! CoreIR quantifier compilation, hoisted loop-invariant guards and one-point elimination.
//! Zero imports of `ast.zig` or `eval.zig`.
const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const ir_comp = @import("general_ir_comp.zig");
const ir_comp_ctx = @import("general_ir_comp_ctx.zig");
const ir_types = @import("general_ir_types.zig");
const value = @import("value.zig");

const Compiler = ir_comp.Compiler;
const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;
const Op = ir_types.Op;
const invalid = core_ir.invalid_id;

pub fn is_safe_hoist_bound_set(self: *Compiler, set_expr: ExprId) error{OutOfMemory}!bool {
    assert(set_expr < self.ir().tags.len);
    if (!self.allow_const_fold) return false;
    const smi = self.analyze_mask(set_expr, false);
    if (!smi.parallel_safe or !smi.closed or !smi.pure_total or
        smi.read_cur != 0 or smi.read_nxt != 0) return false;
    const raw = (try self.eval_pure_const_expr(set_expr)) orelse return false;
    const pool = self.pool;
    if (!pool.is_set(raw) or !pool.enumerable(raw)) return false;
    const sz = (pool.finite_size(raw) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => {
            pool.err_msg.clearRetainingCapacity();
            return false;
        },
    }) orelse return false;
    return sz > 0 and sz <= value.tlc_int_max;
}

fn peel_quant_bounds(
    self: *Compiler,
    is_forall: bool,
    q_sym: SymId,
    set_expr: ExprId,
    body: ExprId,
    forbid: *[16]SymId,
    nf: *usize,
) error{OutOfMemory}!?ExprId {
    const ci = self.ir();
    assert(body < ci.tags.len);
    var cur_sym = q_sym;
    var cur_set = set_expr;
    var cur_body = body;
    const want_tag: core_ir.ExprTag = if (is_forall) .quant_all else .quant_ex;
    var depth: u8 = 0;
    while (depth < 3) : (depth += 1) {
        if (!try is_safe_hoist_bound_set(self, cur_set)) return null;
        if (nf.* >= forbid.len) return null;
        forbid[nf.*] = cur_sym;
        nf.* += 1;
        if (ci.tags[cur_body] == want_tag) {
            cur_sym = ci.a[cur_body];
            cur_set = ci.b[cur_body];
            cur_body = ci.c[cur_body];
            continue;
        }
        break;
    }
    return cur_body;
}

fn collect_hoist_guards(
    self: *const Compiler,
    guard_root: ExprId,
    bind_limit: u16,
    forbid: []const SymId,
    out: *[4]ir_comp_ctx.QuantHoistGuard,
) u8 {
    const ci = self.ir();
    var work: [32]ExprId = undefined;
    var wp: usize = 1;
    work[0] = guard_root;
    var ng: u8 = 0;
    var steps: u32 = 0;
    while (wp > 0 and ng < out.len and steps < 64) : (steps += 1) {
        wp -= 1;
        const e = work[wp];
        if (ci.tags[e] == .op and ci.op_of(e) == .and_) {
            const args = ci.ids_slice(ci.b[e], ci.c[e]);
            var k = args.len;
            while (k > 0 and wp < work.len) {
                k -= 1;
                work[wp] = args[k];
                wp += 1;
            }
            continue;
        }
        if (self.expr_refs_any_sym(e, forbid)) break;
        if (ci.meta[e].flags.may_error) break;
        const mi = self.analyze_mask(e, self.allow_nxt_reads);
        if (!mi.parallel_safe or mi.write != 0 or mi.nxt_loss) break;
        out[ng] = .{ .expr = e, .bind_limit = bind_limit };
        ng += 1;
    }
    return ng;
}

pub fn try_compile_quant_hoisted_guard(
    self: *Compiler,
    ti: usize,
    is_forall: bool,
    q_sym: SymId,
    body: ExprId,
) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(ti < self.tasks.items.len);
    const t = self.tasks.items[ti];
    if (t.primed or t.aux4 != 0) return false;
    var forbid: [16]SymId = undefined;
    var nf: usize = 0;
    const set_expr = ci.b[t.expr];
    const cur_body = (try peel_quant_bounds(
        self,
        is_forall,
        q_sym,
        set_expr,
        body,
        &forbid,
        &nf,
    )) orelse return false;
    const guard_root: ExprId = if (is_forall) blk: {
        if (ci.tags[cur_body] != .op or ci.op_of(cur_body) != .imp) return false;
        const args = ci.ids_slice(ci.b[cur_body], ci.c[cur_body]);
        if (args.len != 2) return false;
        break :blk args[0];
    } else cur_body;
    var guards: [4]ir_comp_ctx.QuantHoistGuard = undefined;
    const ng = collect_hoist_guards(self, guard_root, t.bind_limit, forbid[0..nf], &guards);
    if (ng == 0) return false;
    const cidx: u32 = @intCast(self.qh_ctxs.items.len);
    try self.qh_ctxs.append(self.gpa, .{
        .guards = guards,
        .n_guards = ng,
        .is_forall = is_forall,
        .quant_expr = t.expr,
        .bind_limit = t.bind_limit,
    });
    self.tasks.items[ti] = .{
        .kind = .quant_hoist,
        .expr = t.expr,
        .primed = false,
        .aux1 = cidx,
    };
    return true;
}

pub fn step_quant_hoist(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const cidx: usize = t.aux1;
    assert(t.kind == .quant_hoist);
    assert(cidx < self.qh_ctxs.items.len);
    const ctx = self.qh_ctxs.items[cidx];
    if (t.step == 0) {
        self.tasks.items[ti].aux2 = @intCast(self.patches.items.len);
        self.tasks.items[ti].aux3 = 0;
        self.tasks.items[ti].step = 1;
        const g0 = ctx.guards[0];
        try self.push_expr_lazy(g0.expr, false, false, g0.bind_limit);
        return;
    }
    if (t.step == 1) {
        const jpc = try self.emit(.{
            .op = if (ctx.is_forall) .imp_check else .jmp_false_keep,
        }, ctx.quant_expr);
        try self.patches.append(self.gpa, jpc);
        const nxt = t.aux3 + 1;
        if (nxt < ctx.n_guards) {
            self.tasks.items[ti].aux3 = nxt;
            const g = ctx.guards[nxt];
            try self.push_expr_lazy(g.expr, false, false, g.bind_limit);
            return;
        }
        self.tasks.items[ti].step = 2;
        try self.push_task(.{
            .kind = .expr,
            .expr = ctx.quant_expr,
            .primed = false,
            .aux4 = 1,
            .bind_limit = ctx.bind_limit,
        });
        return;
    }
    const pbase = t.aux2;
    const done_rel = self.rel_pc();
    for (self.patches.items[pbase..]) |jpc| self.code.items[jpc].a = done_rel;
    self.patches.shrinkRetainingCapacity(pbase);
    self.pop_ctx_task(&self.qh_ctxs, cidx, self.next_local);
}

fn is_safe_one_point_rhs(
    self: *const Compiler,
    rhs: ExprId,
    q_sym: SymId,
    allow_prime: bool,
) bool {
    const ci = self.ir();
    if (self.expr_refs_sym(rhs, q_sym)) return false;
    if (ci.meta[rhs].flags.may_error) return false;
    const mi = self.analyze_mask(rhs, allow_prime);
    return mi.parallel_safe and !mi.nxt_loss and
        (allow_prime or mi.read_nxt == 0) and mi.write == 0;
}

fn find_one_point_eq(
    self: *const Compiler,
    root: ExprId,
    q_sym: SymId,
    allow_prime: bool,
) ?ExprId {
    const ci = self.ir();
    var work: [16]ExprId = undefined;
    var wp: usize = 1;
    work[0] = root;
    var steps: u32 = 0;
    while (wp > 0 and steps < 32) : (steps += 1) {
        wp -= 1;
        const e = work[wp];
        if (ci.tags[e] == .op and ci.op_of(e) == .and_) {
            const args = ci.ids_slice(ci.b[e], ci.c[e]);
            if (wp + args.len > work.len) return null;
            var k = args.len;
            while (k > 0) : (wp += 1) {
                k -= 1;
                work[wp] = args[k];
            }
            continue;
        }
        if (ci.tags[e] == .op and ci.op_of(e) == .eq) {
            const args = ci.ids_slice(ci.b[e], ci.c[e]);
            if (args.len == 2) {
                const rhs: ?ExprId = if (ci.tags[args[0]] == .local_ref and
                    ci.a[args[0]] == q_sym)
                    args[1]
                else if (ci.tags[args[1]] == .local_ref and ci.a[args[1]] == q_sym)
                    args[0]
                else
                    null;
                if (rhs) |r| {
                    if (is_safe_one_point_rhs(self, r, q_sym, allow_prime)) return r;
                }
            }
        }
        if (!is_total_bool_conj(ci, e)) break;
    }
    return null;
}

fn is_total_bool_conj(ci: *const core_ir.CoreIr, e: ExprId) bool {
    if (ci.meta[e].flags.may_error) return false;
    return switch (ci.tags[e]) {
        .bool_lit => true,
        .op => switch (ci.op_of(e)) {
            .eq, .ne => true,
            else => false,
        },
        else => false,
    };
}

fn push_one_point(
    self: *Compiler,
    ti: usize,
    is_forall: bool,
    is_action: bool,
    q_sym: SymId,
    set_expr: ExprId,
    eq_expr: ExprId,
    body: ExprId,
) error{OutOfMemory}!void {
    const t = self.tasks.items[ti];
    const cidx: u32 = @intCast(self.op_ctxs.items.len);
    try self.op_ctxs.append(self.gpa, .{
        .is_forall = is_forall,
        .is_action = is_action,
        .bound_sym = q_sym,
        .set_expr = set_expr,
        .eq_expr = eq_expr,
        .eq_bind = t.bind_limit,
        .body_expr = body,
        .bind_limit = t.bind_limit,
    });
    self.tasks.items[ti] = .{
        .kind = .quant_one_point,
        .expr = t.expr,
        .primed = false,
        .aux1 = cidx,
    };
}

pub fn try_compile_quant_one_point(self: *Compiler, ti: usize) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(ti < self.tasks.items.len);
    const t = self.tasks.items[ti];
    if (t.primed) return false;
    const is_forall = ci.tags[t.expr] == .quant_all;
    const q_sym = ci.a[t.expr];
    const set_expr = ci.b[t.expr];
    const body = ci.c[t.expr];
    const guard_root: ExprId = if (is_forall) blk: {
        if (ci.tags[body] != .op or ci.op_of(body) != .imp) return false;
        const args = ci.ids_slice(ci.b[body], ci.c[body]);
        if (args.len != 2) return false;
        break :blk args[0];
    } else body;
    const eq_expr = find_one_point_eq(self, guard_root, q_sym, self.allow_nxt_reads) orelse
        return false;
    try push_one_point(self, ti, is_forall, false, q_sym, set_expr, eq_expr, body);
    return true;
}

pub fn try_compile_action_powerset_one_point(self: *Compiler, ti: usize) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(ti < self.tasks.items.len);
    const t = self.tasks.items[ti];
    assert(ci.tags[t.expr] == .quant_ex);
    const q_sym = ci.a[t.expr];
    const set_expr = ci.b[t.expr];
    const body = ci.c[t.expr];
    if (self.unwrap_powerset_base(set_expr) == null) return false;
    const eq_expr = find_one_point_eq(self, body, q_sym, false) orelse return false;
    try push_one_point(self, ti, false, true, q_sym, set_expr, eq_expr, body);
    return true;
}

pub fn step_quant_one_point(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const cidx: usize = t.aux1;
    assert(t.kind == .quant_one_point);
    assert(cidx < self.op_ctxs.items.len);
    const ctx = &self.op_ctxs.items[cidx];
    switch (t.step) {
        0 => {
            ctx.saved_local = self.next_local;
            ctx.set_slot = self.alloc_locals(2) orelse return;
            ctx.val_slot = ctx.set_slot + 1;
            self.tasks.items[ti].step = 1;
            try self.push_expr_lazy(ctx.set_expr, false, false, ctx.bind_limit);
        },
        1 => {
            _ = try self.emit(.{ .op = .check_set, .flags = 3 }, t.expr);
            _ = try self.emit(.{ .op = .store_local, .a = ctx.set_slot }, t.expr);
            self.tasks.items[ti].step = 2;
            try self.push_expr_lazy(ctx.eq_expr, false, false, ctx.eq_bind);
        },
        2 => {
            _ = try self.emit(.{ .op = .dup }, t.expr);
            _ = try self.emit(.{ .op = .store_local, .a = ctx.val_slot }, t.expr);
            _ = try self.emit(.{ .op = .load_local, .a = ctx.set_slot }, t.expr);
            _ = try self.emit(.{ .op = .in_set, .a = 2 }, t.expr);
            if (ctx.is_action) {
                _ = try self.emit(.{ .op = .guard_check }, t.expr);
            } else {
                const skip_op: Op = if (ctx.is_forall) .imp_check else .jmp_false_keep;
                ctx.skip_pc = try self.emit(.{ .op = skip_op }, t.expr);
            }
            ctx.bind_base = @intCast(self.binds.items.len);
            const head = (try self.bind_slot(
                ctx.bound_sym,
                ctx.bind_limit,
                ctx.val_slot,
            )) orelse return;
            self.tasks.items[ti].step = 3;
            const kind: ir_comp_ctx.TaskKind = if (ctx.is_action) .action else .expr;
            try self.push_at(kind, ctx.body_expr, false, head);
        },
        else => {
            self.binds.shrinkRetainingCapacity(ctx.bind_base);
            if (!ctx.is_action) {
                _ = try self.emit(.{ .op = .to_bool }, t.expr);
                self.code.items[ctx.skip_pc].a = self.rel_pc();
            }
            self.pop_ctx_task(&self.op_ctxs, cidx, ctx.saved_local);
        },
    }
}

fn push_child_slice(
    stk: *[32][2]ExprId,
    sp: *usize,
    xs: []const ExprId,
    ys: []const ExprId,
) bool {
    if (xs.len != ys.len or sp.* + xs.len > stk.len) return false;
    for (xs, ys) |x, y| {
        stk[sp.*] = .{ x, y };
        sp.* += 1;
    }
    return true;
}

fn same_core_expr(ci: *const core_ir.CoreIr, a: ExprId, b: ExprId) bool {
    var stk: [32][2]ExprId = undefined;
    var sp: usize = 1;
    stk[0] = .{ a, b };
    var steps: u32 = 0;
    while (sp > 0 and steps < 64) : (steps += 1) {
        sp -= 1;
        const x = stk[sp][0];
        const y = stk[sp][1];
        if (x == y) {
            if (ci.meta[x].flags.impure) return false;
            continue;
        }
        if (ci.tags[x] != ci.tags[y]) return false;
        if (ci.meta[x].flags.impure or ci.meta[y].flags.impure) return false;
        switch (ci.tags[x]) {
            .bool_lit, .str_lit, .const_val, .local_ref => if (ci.a[x] != ci.a[y]) return false,
            .int_lit, .state_var => if (ci.a[x] != ci.a[y] or ci.b[x] != ci.b[y]) return false,
            .field_get, .tuple_proj => {
                if (ci.b[x] != ci.b[y] or sp >= stk.len) return false;
                stk[sp] = .{ ci.a[x], ci.a[y] };
                sp += 1;
            },
            .op, .builtin_call, .op_call => {
                if (ci.a[x] != ci.a[y]) return false;
                const xs = ci.ids_slice(ci.b[x], ci.c[x]);
                const ys = ci.ids_slice(ci.b[y], ci.c[y]);
                if (!push_child_slice(&stk, &sp, xs, ys)) return false;
            },
            .fcn_apply => {
                if (sp >= stk.len) return false;
                stk[sp] = .{ ci.a[x], ci.a[y] };
                sp += 1;
                const xs = ci.ids_slice(ci.b[x], ci.c[x]);
                const ys = ci.ids_slice(ci.b[y], ci.c[y]);
                if (!push_child_slice(&stk, &sp, xs, ys)) return false;
            },
            .if_expr => {
                if (sp + 3 > stk.len) return false;
                stk[sp] = .{ ci.a[x], ci.a[y] };
                stk[sp + 1] = .{ ci.b[x], ci.b[y] };
                stk[sp + 2] = .{ ci.c[x], ci.c[y] };
                sp += 3;
            },
            else => return false,
        }
    }
    return sp == 0;
}

fn try_quant_opts(
    self: *Compiler,
    ti: usize,
    is_forall: bool,
    q_sym: SymId,
    set_expr: ExprId,
    body: ExprId,
) error{OutOfMemory}!bool {
    const unroll = @import("general_ir_comp_unroll.zig");
    if (try self.try_compile_quant_hoisted_guard(ti, is_forall, q_sym, body)) return true;
    if (try self.try_compile_quant_one_point(ti)) return true;
    if (try self.try_compile_quant_filter(ti, is_forall, q_sym, set_expr, body)) return true;
    if (try unroll.try_unroll_bitset_quant(self, ti, is_forall, false, q_sym, set_expr, body)) {
        return true;
    }
    return unroll.try_unroll_const_dep_quant(self, ti, is_forall, false, q_sym, set_expr, body);
}

pub fn compile_quant(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci = self.ir();
    assert(ci.tags[t.expr] == .quant_all or ci.tags[t.expr] == .quant_ex);
    const is_forall = ci.tags[t.expr] == .quant_all;
    const qflag: u8 = @intFromBool(is_forall);
    const q_sym = ci.a[t.expr];
    const set_expr = ci.b[t.expr];
    const body = ci.c[t.expr];
    if (t.step == 0) {
        if (ci.tags[body] == ci.tags[t.expr] and !self.expr_refs_sym(ci.b[body], q_sym) and
            ci.meta[ci.b[body]].flags.may_error and
            !same_core_expr(ci, set_expr, ci.b[body]) and
            !try is_safe_hoist_bound_set(self, set_expr))
        {
            self.aborted = true;
            return;
        }
        if (try try_quant_opts(self, ti, is_forall, q_sym, set_expr, body)) return;
        const is_dom = ci.tags[set_expr] == .op and ci.op_of(set_expr) == .domain and
            ci.ids_slice(ci.b[set_expr], ci.c[set_expr]).len == 1;
        const saved = self.next_local;
        const slot = self.alloc_locals(1) orelse return;
        self.tasks.items[ti].slot = slot;
        self.tasks.items[ti].aux1 = saved;
        self.tasks.items[ti].aux2 = @intFromBool(is_dom);
        self.tasks.items[ti].step = 1;
        try self.push_expr_lazy(
            if (is_dom) ci.ids_slice(ci.b[set_expr], ci.c[set_expr])[0] else set_expr,
            t.primed,
            is_dom,
            t.bind_limit,
        );
        return;
    }
    if (t.step == 1) {
        const is_dom = t.aux2 != 0;
        const flags: u8 = qflag | (if (is_dom) @as(u8, 0x80) else 0);
        const ipc = try self.emit(.{ .op = .quant_init, .flags = flags, .a = t.slot }, t.expr);
        const body_rel = self.rel_pc();
        const bbase: u32 = @intCast(self.binds.items.len);
        const head = (try self.bind_slot(q_sym, t.bind_limit, t.slot)) orelse return;
        self.tasks.items[ti].aux2 = ipc;
        self.tasks.items[ti].aux3 = body_rel;
        self.tasks.items[ti].aux4 = bbase;
        self.tasks.items[ti].step = 2;
        try self.push_expr_lazy(body, t.primed, false, head);
        return;
    }
    self.binds.shrinkRetainingCapacity(t.aux4);
    const npc = try self.emit(
        .{ .op = .quant_next, .flags = qflag, .b = @intCast(t.aux3) },
        t.expr,
    );
    const end_rel = self.rel_pc();
    self.code.items[t.aux2].b = end_rel;
    self.code.items[npc].a = end_rel;
    self.release_locals(@intCast(t.aux1));
    _ = self.tasks.pop();
}

comptime {
    _ = invalid;
    _ = ir_types;
}
