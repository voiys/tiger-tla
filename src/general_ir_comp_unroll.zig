//! CoreIR CHOOSE extrema matching, CHOOSE lowering and quantifier unrolling.
//! Zero imports of `ast.zig` or `eval.zig`.
const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const general_ir = @import("general_ir.zig");
const ir_comp = @import("general_ir_comp.zig");
const ir_comp_ctx = @import("general_ir_comp_ctx.zig");
const ir_types = @import("general_ir_types.zig");
const value = @import("value.zig");

const Compiler = ir_comp.Compiler;
const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;

pub fn match_choose_extrema(
    self: *const Compiler,
    q_sym: SymId,
    set_expr: ExprId,
    body: ExprId,
) ?struct { is_max: bool, set_expr: ExprId } {
    const ci = self.ir();
    assert(body < ci.tags.len);
    if (ci.tags[body] != .quant_all) return null;
    const y_sym = ci.a[body];
    const y_set = ci.b[body];
    if (y_sym == q_sym) return null;
    const same_set = y_set == set_expr or
        (ci.tags[y_set] == .local_ref and ci.tags[set_expr] == .local_ref and
            ci.a[y_set] == ci.a[set_expr]);
    if (!same_set) return null;
    const pred = ci.c[body];
    if (ci.tags[pred] != .op) return null;
    const op = ci.op_of(pred);
    if (op != .ge and op != .le) return null;
    const args = ci.ids_slice(ci.b[pred], ci.c[pred]);
    if (args.len != 2) return null;
    if (ci.tags[args[0]] == .local_ref and ci.a[args[0]] == q_sym and
        ci.tags[args[1]] == .local_ref and ci.a[args[1]] == y_sym)
    {
        return .{ .is_max = op == .ge, .set_expr = set_expr };
    }
    if (ci.tags[args[1]] == .local_ref and ci.a[args[1]] == q_sym and
        ci.tags[args[0]] == .local_ref and ci.a[args[0]] == y_sym)
    {
        return .{ .is_max = op == .le, .set_expr = set_expr };
    }
    return null;
}

pub fn try_compile_choose_extrema(self: *Compiler, ti: usize) error{OutOfMemory}!bool {
    const t = self.task_at(ti);
    const ci = self.ir();
    assert(ci.tags[t.expr] == .choose);
    const m = self.match_choose_extrema(ci.a[t.expr], ci.b[t.expr], ci.c[t.expr]) orelse
        return false;
    const flags: u8 = 0x40 | @as(u8, @intFromBool(m.is_max));
    self.tasks.items[ti].step = 9;
    self.tasks.items[ti].aux1 = flags;
    try self.push_child(t, .{ .kind = .expr, .expr = m.set_expr });
    return true;
}

fn finish_choose_step2(
    self: *Compiler,
    ti: usize,
    t: ir_comp_ctx.Task,
    npc: u32,
) error{OutOfMemory}!void {
    if (t.lazy) {
        const hexpr = self.choose_hoist_expr;
        const hslot = self.choose_hoist_slot;
        const hpc = self.choose_hoist_pc;
        self.choose_hoist_expr = core_ir.invalid_id;
        self.choose_hoist_slot = ir_types.invalid_u16;
        self.choose_hoist_pc = ir_types.invalid_pc;
        if (hpc != ir_types.invalid_pc) {
            const jpc_rel = self.rel_pc();
            const jpc = try self.emit(.{ .op = .jmp }, t.expr);
            self.code.items[t.aux2].b = jpc_rel;
            self.code.items[npc].a = jpc_rel;
            self.code.items[hpc].b = self.rel_pc();
            self.tasks.items[ti].aux2 = jpc;
            self.tasks.items[ti].step = 3;
            try self.push_task(.{ .kind = .finish_thunk_ret, .expr = t.expr, .slot = hslot });
            try self.push_expr_lazy(hexpr, t.primed, false, t.bind_limit);
            return;
        }
    }
    const end_rel = self.rel_pc();
    self.code.items[t.aux2].b = end_rel;
    self.code.items[npc].a = end_rel;
    self.release_locals(@intCast(t.aux1));
    _ = self.tasks.pop();
}

pub fn compile_choose(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci = self.ir();
    assert(t.expr < ci.tags.len);
    assert(ci.tags[t.expr] == .choose);
    const c_sym = ci.a[t.expr];
    const set_expr = ci.b[t.expr];
    const body = ci.c[t.expr];
    if (t.step == 0) {
        if (try self.try_compile_choose_extrema(ti)) return;
        const is_dom = ci.tags[set_expr] == .op and ci.op_of(set_expr) == .domain and
            ci.ids_slice(ci.b[set_expr], ci.c[set_expr]).len == 1;
        const saved = self.next_local;
        const slot = self.alloc_locals(1) orelse return;
        self.tasks.items[ti].slot = slot;
        self.tasks.items[ti].aux1 = saved;
        self.tasks.items[ti].aux2 = @intFromBool(is_dom);
        self.tasks.items[ti].lazy = false;
        self.tasks.items[ti].step = 1;
        const target = if (is_dom) ci.ids_slice(ci.b[set_expr], ci.c[set_expr])[0] else set_expr;
        try self.push_expr_lazy(target, t.primed, is_dom, t.bind_limit);
        return;
    }
    if (t.step == 9) {
        _ = self.tasks.pop();
        _ = try self.emit(.{ .op = .choose_init, .flags = @intCast(t.aux1) }, t.expr);
        return;
    }
    if (t.step == 1) {
        const is_dom = t.aux2 != 0;
        if (!is_dom) _ = try self.emit(.{ .op = .check_set }, set_expr);
        if (!t.primed and self.choose_hoist_expr == core_ir.invalid_id) {
            if (self.find_choose_hoist(body, c_sym)) |cand| {
                if (self.alloc_locals(1)) |hslot| {
                    _ = try self.emit(.{ .op = .clear_locals, .a = hslot, .b = 1 }, t.expr);
                    self.choose_hoist_expr = cand;
                    self.choose_hoist_slot = hslot;
                    self.choose_hoist_pc = ir_types.invalid_pc;
                    self.tasks.items[ti].lazy = true;
                }
            }
        }
        const flags: u8 = if (is_dom) 0x80 else 0;
        const ipc = try self.emit(.{ .op = .choose_init, .flags = flags, .a = t.slot }, t.expr);
        const body_rel = self.rel_pc();
        const bbase: u32 = @intCast(self.binds.items.len);
        const head = (try self.bind_slot(c_sym, t.bind_limit, t.slot)) orelse return;
        self.tasks.items[ti].aux2 = ipc;
        self.tasks.items[ti].aux3 = body_rel;
        self.tasks.items[ti].aux4 = bbase;
        self.tasks.items[ti].step = 2;
        try self.push_expr_lazy(body, t.primed, false, head);
        return;
    }
    if (t.step == 2) {
        self.binds.shrinkRetainingCapacity(t.aux4);
        const npc = try self.emit(
            .{ .op = .choose_next, .a = 0, .b = @intCast(t.aux3), .c = t.slot },
            t.expr,
        );
        return finish_choose_step2(self, ti, t, npc);
    }
    self.code.items[t.aux2].a = self.rel_pc();
    self.release_locals(@intCast(t.aux1));
    _ = self.tasks.pop();
}

pub fn can_start_unroll(self: *const Compiler, t: ir_comp_ctx.Task) bool {
    assert(self.code.items.len >= self.unit_code_start);
    assert(self.unroll_ctxs.items.len <= 4);
    if (t.primed or self.unroll_ctxs.items.len >= 4) return false;
    return self.code.items.len - self.unit_code_start <= 1500;
}

fn has_bitset_var(self: *const Compiler) bool {
    const nv = @min(self.model.var_count, general_ir.max_mask_vars);
    for (self.var_subset_univ[0..nv]) |u| {
        if (u != value.none) return true;
    }
    return false;
}

fn is_bitset_var_expr(self: *const Compiler, expr: ExprId) bool {
    const vi = self.as_cur_var_id(expr) orelse return false;
    return vi < general_ir.max_mask_vars and self.var_subset_univ[vi] != value.none;
}

fn is_bitset_unroll_body(self: *const Compiler, root: ExprId, allow_filter: bool) bool {
    const ci = self.ir();
    var work: [24]ExprId = undefined;
    var sp: usize = 1;
    work[0] = root;
    var steps: u32 = 0;
    while (sp > 0 and steps < 48) : (steps += 1) {
        sp -= 1;
        const e = work[sp];
        switch (ci.tags[e]) {
            .quant_all, .quant_ex => if (sp < work.len) {
                work[sp] = ci.c[e];
                sp += 1;
            },
            .let_bind => {
                if (allow_filter and ci.tags[ci.b[e]] == .set_filter and
                    is_bitset_var_expr(self, ci.b[ci.b[e]]))
                {
                    return true;
                }
                if (sp < work.len) {
                    work[sp] = ci.c[e];
                    sp += 1;
                }
            },
            .op => {
                const op = ci.op_of(e);
                const args = ci.ids_slice(ci.b[e], ci.c[e]);
                if ((op == .in_set or op == .not_in_set) and args.len == 2 and
                    is_bitset_var_expr(self, args[1]))
                {
                    return true;
                }
                if (op == .and_ or op == .or_ or op == .not_op) {
                    for (args) |a| {
                        if (sp < work.len) {
                            work[sp] = a;
                            sp += 1;
                        }
                    }
                }
            },
            else => {},
        }
    }
    return false;
}

pub fn try_unroll_bitset_quant(
    self: *Compiler,
    ti: usize,
    is_forall: bool,
    is_action: bool,
    q_sym: SymId,
    set_expr: ExprId,
    body: ExprId,
) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    const t = self.tasks.items[ti];
    if (!has_bitset_var(self) or !can_start_unroll(self, t)) return false;
    if (!is_bitset_unroll_body(self, body, is_action)) return false;
    const max_elems: u16 = if (is_action) 8 else 12;
    const set_val = (try self.eval_promoted_const_set(set_expr, max_elems)) orelse return false;
    const len: u16 = @intCast(self.pool.elem_count(set_val));
    if (len == 0 or len > max_elems) return false;
    try start_unroll_ctx(self, ti, .{
        .is_forall = is_forall,
        .is_action = is_action,
        .sym = q_sym,
        .set_val = set_val,
        .len = len,
        .body = body,
        .bind_limit = t.bind_limit,
        .patch_base = @intCast(self.patches.items.len),
    });
    return true;
}

pub fn try_unroll_const_dep_quant(
    self: *Compiler,
    ti: usize,
    is_forall: bool,
    is_action: bool,
    q_sym: SymId,
    set_expr: ExprId,
    body: ExprId,
) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(ti < self.tasks.items.len);
    const t = self.tasks.items[ti];
    if (!can_start_unroll(self, t)) return false;
    const want_tag: core_ir.ExprTag = if (is_forall) .quant_all else .quant_ex;
    if (ci.tags[body] != want_tag) return false;
    const inner_set = ci.b[body];
    if (!self.expr_refs_sym(inner_set, q_sym)) return false;
    const dmi = self.analyze_mask_bounds(inner_set, false, &.{q_sym});
    if (!dmi.parallel_safe or !dmi.closed or !dmi.pure_total or
        dmi.read_cur != 0 or dmi.read_nxt != 0)
    {
        return false;
    }
    const set_val = (try self.eval_promoted_const_set(set_expr, 6)) orelse return false;
    const len: u16 = @intCast(self.pool.elem_count(set_val));
    if (len == 0 or len > 6) return false;
    try start_unroll_ctx(self, ti, .{
        .is_forall = is_forall,
        .is_action = is_action,
        .sym = q_sym,
        .set_val = set_val,
        .len = len,
        .body = body,
        .bind_limit = t.bind_limit,
        .patch_base = @intCast(self.patches.items.len),
    });
    return true;
}

pub fn start_unroll(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    self.aborted = true;
}

fn start_unroll_ctx(
    self: *Compiler,
    ti: usize,
    ctx: ir_comp_ctx.UnrollQuantCtx,
) error{OutOfMemory}!void {
    assert(self.unroll_ctxs.items.len < 4);
    const t = self.tasks.items[ti];
    const cidx: u32 = @intCast(self.unroll_ctxs.items.len);
    try self.unroll_ctxs.append(self.gpa, ctx);
    self.tasks.items[ti] = .{
        .kind = .unroll_quant,
        .expr = t.expr,
        .primed = false,
        .aux1 = cidx,
    };
}

pub fn step_unroll_quant(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const cidx: usize = t.aux1;
    assert(t.kind == .unroll_quant);
    assert(cidx < self.unroll_ctxs.items.len);
    const ctx = self.unroll_ctxs.items[cidx];
    if (ctx.idx >= ctx.len) {
        if (!ctx.is_action) _ = try self.emit(.{ .op = .to_bool }, t.expr);
        const end_rel = self.rel_pc();
        for (self.patches.items[ctx.patch_base..]) |jpc| self.code.items[jpc].a = end_rel;
        self.patches.shrinkRetainingCapacity(ctx.patch_base);
        self.pop_ctx_task(&self.unroll_ctxs, cidx, self.next_local);
        return;
    }
    if (ctx.is_action) {
        if (ctx.idx > 0) {
            const jend = try self.emit(.{ .op = .jmp }, t.expr);
            try self.patches.append(self.gpa, jend);
            self.code.items[ctx.choice_pc].a = self.rel_pc();
        }
        if (ctx.idx + 1 < ctx.len) {
            const cpc = try self.emit(.{ .op = .choice_disj }, t.expr);
            self.unroll_ctxs.items[cidx].choice_pc = cpc;
        }
    } else if (ctx.idx > 0) {
        const jop: ir_types.Op = if (ctx.is_forall) .jmp_false_keep else .jmp_true_keep;
        const jpc = try self.emit(.{ .op = jop }, t.expr);
        try self.patches.append(self.gpa, jpc);
    }
    const bbase: u32 = @intCast(self.binds.items.len);
    const head = (try self.push_bind(.{
        .sym = ctx.sym,
        .kind = .const_val,
        .prev = ctx.bind_limit,
        .val = self.pool.elem_at(ctx.set_val, ctx.idx),
    })) orelse return;
    self.unroll_ctxs.items[cidx].idx = ctx.idx + 1;
    try self.push_task(.{ .kind = .pop_binds, .aux1 = bbase });
    try self.push_at(if (ctx.is_action) .action else .expr, ctx.body, false, head);
}

comptime {
    _ = ir_comp_ctx;
    _ = ir_types;
}
