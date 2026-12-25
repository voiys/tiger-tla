//! CoreIR constant folding (via `core_eval.eval_const_bounded`), local refs, LET, and inlining.
//! Zero imports of `ast.zig` or `eval.zig`.
const std = @import("std");
const assert = std.debug.assert;
const core_eval = @import("core_eval.zig");
const core_ir = @import("core_ir.zig");
const ir_common = @import("general_ir_common.zig");
const ir_comp = @import("general_ir_comp.zig");
const ir_comp_ctx = @import("general_ir_comp_ctx.zig");
const ir_types = @import("general_ir_types.zig");
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");

const Compiler = ir_comp.Compiler;
const ExprId = core_ir.ExprId;
const ValueId = value.ValueId;
const Task = ir_comp_ctx.Task;
const invalid = core_ir.invalid_id;
const invalid_u16 = ir_types.invalid_u16;
const max_inline_depth = ir_common.max_inline_depth;
const max_unit_locals = ir_common.max_unit_locals;

pub fn emit_const_and_pop(self: *Compiler, v: ValueId, span: ExprId) error{OutOfMemory}!void {
    assert(v != value.none);
    assert(self.tasks.items.len > 0);
    const cid = (try self.intern_const(v)) orelse return;
    _ = self.tasks.pop();
    _ = try self.emit(.{ .op = .load_const, .a = cid }, span);
}

pub fn try_const_fold(
    self: *Compiler,
    expr: ExprId,
    lazy: bool,
    allow_set_enum: bool,
) error{OutOfMemory}!bool {
    assert(expr < self.ir().tags.len);
    assert(self.pool.consistent());
    if (!self.allow_const_fold) return false;
    const saved_err = self.pool.err_msg.items.len;
    defer self.pool.restore_err_len(saved_err);
    const raw = (core_eval.eval_const_bounded(
        self.gpa,
        self.model,
        self.pool,
        &self.ctx,
        expr,
        ir_common.const_fold_budget,
    ) catch |err| return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.MayErrorSoundnessViolation => false,
    }) orelse return false;
    if (!self.safe_to_promote_const(raw, lazy or allow_set_enum)) return false;
    const prom = (try self.promote_const_or_null_mode(raw, lazy)) orelse return false;
    if (lazy and self.pool.is_set(prom)) {
        self.pool.ensure(.prep, prom) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => {
                self.pool.err_msg.clearRetainingCapacity();
                return false;
            },
        };
    }
    const cid = (try self.intern_const(prom)) orelse return false;
    _ = try self.emit(.{ .op = .load_const, .a = cid }, expr);
    return true;
}

pub fn compile_local_ref(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci = self.ir();
    assert(ci.tags[t.expr] == .local_ref);
    const sym = ci.a[t.expr];
    if (ci.syms[sym].nxt_phase_lost) {
        self.aborted = true;
        return;
    }
    const lb = self.lookup_bind(sym, t.bind_limit) orelse {
        self.aborted = true;
        return;
    };
    switch (lb.kind) {
        .slot => {
            _ = self.tasks.pop();
            _ = try self.emit_loc(.load_local, lb.slot, t.expr);
        },
        .const_val => try self.emit_const_and_pop(lb.val, t.expr),
        .thunk => {
            const use_cache = lb.cache_slot != invalid_u16 and !t.primed and
                (!t.lazy or self.is_always_eager_let(lb.expr));
            if (use_cache) {
                const pc = try self.emit(
                    .{ .op = .load_or_call_thunk, .a = lb.cache_slot, .b = 0 },
                    t.expr,
                );
                try self.thunk_patches.append(self.gpa, .{ .slot = lb.cache_slot, .pc = pc });
                _ = self.tasks.pop();
                return;
            }
            if (self.inline_depth >= max_inline_depth) {
                self.aborted = true;
                return;
            }
            self.inline_depth += 1;
            _ = self.tasks.pop();
            try self.push_task(.{ .kind = .pop_depth });
            try self.push_expr_lazy(lb.expr, t.primed, t.lazy, lb.bind_base);
        },
        .rec_fcn, .op_lambda, .op_def => self.aborted = true,
    }
}

fn finish_thunk_bind_scope(
    self: *Compiler,
    bbase: u32,
    bend: u32,
    cbase_opt: ?u16,
    body: ExprId,
    is_action: bool,
    t: Task,
    head: u16,
) error{OutOfMemory}!void {
    const pbase: u32 = @intCast(self.thunk_patches.items.len);
    _ = self.tasks.pop();
    try self.push_apply_cleanup(bbase);
    if (cbase_opt) |cbase| {
        try self.push_task(.{ .kind = .pop_local, .slot = cbase });
        try self.push_task(.{
            .kind = .emit_let_thunks,
            .expr = t.expr,
            .slot = cbase,
            .aux1 = bbase,
            .aux2 = bend,
            .aux3 = pbase,
            .aux4 = invalid,
        });
    }
    try self.push_at(if (is_action) .action else .expr, body, t.primed, head);
}

fn push_lazy_let_bind(
    self: *Compiler,
    sym: core_ir.SymId,
    val_expr: ExprId,
    body_expr: ExprId,
    val_refs: bool,
    is_action: bool,
    t: Task,
) error{OutOfMemory}!void {
    const ci = self.ir();
    if (self.inline_depth >= max_inline_depth) {
        self.aborted = true;
        return;
    }
    const bbase: u32 = @intCast(self.binds.items.len);
    const kind: ir_comp_ctx.LexBindKind = if (ci.tags[val_expr] == .lambda) .op_lambda else .thunk;
    const head = (try self.push_bind(.{
        .sym = sym,
        .kind = kind,
        .prev = t.bind_limit,
        .expr = val_expr,
        .bind_base = t.bind_limit,
    })) orelse return;
    const bend: u32 = @intCast(self.binds.items.len);
    const cbase_opt: ?u16 = if (!t.primed and kind == .thunk and val_refs)
        try self.alloc_let_caches(bbase, t.expr, true)
    else
        null;
    try finish_thunk_bind_scope(self, bbase, bend, cbase_opt, body_expr, is_action, t, head);
}

pub fn compile_let_bind(self: *Compiler, ti: usize, is_action: bool) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci = self.ir();
    assert(ci.tags[t.expr] == .let_bind);
    const sym = ci.a[t.expr];
    const val_expr = ci.b[t.expr];
    const body_expr = ci.c[t.expr];
    if (ci.syms[sym].nxt_phase_lost) {
        self.aborted = true;
        return;
    }
    if (t.step == 0 and ci.tags[val_expr] == .fcn_def) {
        if (!is_action and try self.compile_rec_set_extrema(ti)) return;
        if (!is_action and try self.try_compile_rec_set_fold(ti)) return;
        const fd = ci.fcn_defs[ci.a[val_expr]];
        if (fd.rec_sym != invalid and self.expr_refs_sym(fd.body, fd.rec_sym) and
            try self.try_compile_rec_fcn_let(ti, val_expr, body_expr, is_action))
        {
            return;
        }
    }
    const val_mi = self.analyze_mask(val_expr, self.allow_nxt_reads);
    const val_refs = self.expr_refs_sym(body_expr, sym);
    const eager = !is_action and val_refs and val_mi.parallel_safe and
        !self.ir().meta[val_expr].flags.may_error and !val_mi.nxt_loss and
        ci.tags[val_expr] != .lambda;
    if (eager and t.step == 0) {
        const saved = self.next_local;
        const slot = self.alloc_locals(1) orelse return;
        self.tasks.items[ti].step = 1;
        self.tasks.items[ti].slot = slot;
        self.tasks.items[ti].aux1 = saved;
        try self.push_expr_lazy(val_expr, t.primed, false, t.bind_limit);
        return;
    }
    if (eager and t.step == 1) {
        const slot = t.slot;
        const saved: u16 = @intCast(t.aux1);
        const bbase: u32 = @intCast(self.binds.items.len);
        _ = try self.emit_loc(.store_local, slot, val_expr);
        const head = (try self.bind_slot(sym, t.bind_limit, slot)) orelse return;
        _ = self.tasks.pop();
        try self.push_task(.{ .kind = .pop_local, .slot = saved });
        try self.push_task(.{ .kind = .pop_binds, .aux1 = bbase });
        try self.push_at(if (is_action) .action else .expr, body_expr, t.primed, head);
        return;
    }
    try push_lazy_let_bind(self, sym, val_expr, body_expr, val_refs, is_action, t);
}

pub fn inline_def_body(
    self: *Compiler,
    def_idx: u32,
    args: []const ExprId,
    is_action: bool,
    t: Task,
) error{OutOfMemory}!bool {
    assert(def_idx < self.model.defs.len);
    assert(self.tasks.items.len > 0);
    const def = self.def_of(def_idx);
    const params = self.def_params(def_idx);
    if (def.is_recursive or params.len != args.len) return false;
    return inline_params_body(self, params, args, 0, def.body, is_action, t);
}

pub fn inline_lambda_body(
    self: *Compiler,
    lam_expr: ExprId,
    args: []const ExprId,
    lam_bl: u16,
    is_action: bool,
    t: Task,
) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(lam_expr < ci.tags.len);
    assert(ci.tags[lam_expr] == .lambda);
    const params = ci.syms_slice(ci.a[lam_expr], ci.b[lam_expr]);
    if (params.len != args.len) return false;
    return inline_params_body(self, params, args, lam_bl, ci.c[lam_expr], is_action, t);
}

fn inline_params_body(
    self: *Compiler,
    params: []const core_ir.SymId,
    args: []const ExprId,
    base_head: u16,
    body: ExprId,
    is_action: bool,
    t: Task,
) error{OutOfMemory}!bool {
    assert(params.len == args.len);
    if (self.inline_depth >= max_inline_depth) {
        self.aborted = true;
        return true;
    }
    const bbase: u32 = @intCast(self.binds.items.len);
    var head = base_head;
    for (params, args) |psym, arg| {
        const kind: ir_comp_ctx.LexBindKind = if (self.tag_of(arg) == .lambda)
            .op_lambda
        else
            .thunk;
        head = (try self.push_bind(.{
            .sym = psym,
            .kind = kind,
            .prev = head,
            .expr = arg,
            .bind_base = t.bind_limit,
        })) orelse return true;
    }
    const bend: u32 = @intCast(self.binds.items.len);
    const cbase_opt: ?u16 = if (!t.primed and bend > bbase)
        try self.alloc_let_caches(bbase, t.expr, false)
    else
        null;
    try finish_thunk_bind_scope(self, bbase, bend, cbase_opt, body, is_action, t, head);
    return true;
}

fn tuple_is_always_eager(self: *const Compiler, root: ExprId) bool {
    const ci = self.ir();
    assert(root < ci.tags.len);
    assert(ci.tags[root] == .op);
    assert(ci.op_of(root) == .tuple);
    var stk: [16]ExprId = undefined;
    const init_args = ci.ids_slice(ci.b[root], ci.c[root]);
    if (init_args.len > stk.len) return false;
    var sp: usize = init_args.len;
    @memcpy(stk[0..sp], init_args);
    var steps: u8 = 0;
    while (sp > 0 and steps < 16) : (steps += 1) {
        sp -= 1;
        const e = self.unwrap_pure_expr(stk[sp]);
        switch (ci.tags[e]) {
            .bool_lit, .int_lit, .str_lit, .const_val, .state_var, .local_ref => {},
            .fcn_apply, .tuple_proj, .quant_all, .quant_ex, .choose => {},
            .op => switch (ci.op_of(e)) {
                .powerset, .fcn_set, .big_union, .cross, .domain => return false,
                else => {
                    const args = ci.ids_slice(ci.b[e], ci.c[e]);
                    if (sp + args.len > stk.len) return false;
                    @memcpy(stk[sp..][0..args.len], args);
                    sp += args.len;
                },
            },
            else => return false,
        }
    }
    return sp == 0;
}

pub fn is_always_eager_let(self: *const Compiler, expr0: ExprId) bool {
    const ci = self.ir();
    assert(expr0 < ci.tags.len);
    assert(ci.tags.len == ci.meta.len);
    var expr = self.unwrap_pure_expr(expr0);
    var hops: u8 = 0;
    while (hops < 8) : (hops += 1) {
        switch (ci.tags[expr]) {
            .set_filter, .set_map, .choose, .quant_all, .quant_ex => return true,
            .if_expr, .int_lit, .bool_lit, .str_lit, .const_val => return true,
            .fcn_apply, .state_var, .tuple_proj => return true,
            .let_bind => expr = self.unwrap_pure_expr(ci.c[expr]),
            .op_call => {
                const sinfo = ci.syms[ci.a[expr]];
                if (sinfo.def_idx == invalid or sinfo.def_idx >= self.model.defs.len) return false;
                const def = self.def_of(sinfo.def_idx);
                if (def.is_recursive) return true;
                if (def.body == invalid) return false;
                expr = self.unwrap_pure_expr(def.body);
            },
            .builtin_call => {
                const bi = ci.a[expr];
                if (bi >= stdlib.table.len) return false;
                return switch (stdlib.table[bi].info.id) {
                    .fold_set, .fold_function, .fold_function_on_set, .sort_seq => true,
                    else => false,
                };
            },
            .op => return switch (ci.op_of(expr)) {
                .cup, .cap, .set_diff, .big_union, .seq_cat, .fcn_combine, .set_enum => true,
                .tuple => tuple_is_always_eager(self, expr),
                else => false,
            },
            else => return false,
        }
    }
    return false;
}

pub fn is_let_cache_worthy(self: *const Compiler, expr0: ExprId, is_let: bool) bool {
    const ci = self.ir();
    assert(expr0 < ci.tags.len);
    assert(ci.tags.len == ci.meta.len);
    const expr = self.unwrap_pure_expr(expr0);
    return switch (ci.tags[expr]) {
        .set_filter, .set_map, .choose, .quant_all, .quant_ex, .let_bind, .if_expr => true,
        .fcn_apply, .fcn_def, .record, .record_set => is_let,
        .op_call => blk: {
            if (is_let) break :blk true;
            const sinfo = ci.syms[ci.a[expr]];
            break :blk sinfo.def_idx != invalid and sinfo.def_idx < self.model.defs.len;
        },
        .builtin_call => blk: {
            const bi = ci.a[expr];
            if (bi >= stdlib.table.len) break :blk false;
            if (is_let) break :blk true;
            break :blk switch (stdlib.table[bi].info.id) {
                .fold_set, .fold_function, .fold_function_on_set, .sort_seq => true,
                else => false,
            };
        },
        .op => switch (ci.op_of(expr)) {
            .cup, .cap, .set_diff, .big_union, .powerset, .seq_cat, .fcn_combine => true,
            .set_enum => ci.c[expr] >= 2,
            else => false,
        },
        else => false,
    };
}

pub fn alloc_let_caches(
    self: *Compiler,
    bbase: u32,
    span: ExprId,
    is_let: bool,
) error{OutOfMemory}!?u16 {
    assert(bbase <= self.binds.items.len);
    assert(span < self.ir().tags.len);
    const slice = self.binds.items[bbase..];
    const n_chk: usize = @min(slice.len, 32);
    var count: u16 = 0;
    for (slice[0..n_chk], 0..) |b, idx| {
        if (b.kind != .thunk or !self.is_let_cache_worthy(b.expr, is_let)) continue;
        if (!self.expr_is_pure_guard(b.expr, self.allow_nxt_reads)) continue;
        const mi = self.analyze_mask(b.expr, self.allow_nxt_reads);
        if (mi.nxt_loss or (self.is_action_unit and mi.read_nxt != 0)) continue;
        self.binds.items[bbase + idx].cache_slot = 0;
        count += 1;
    }
    if (count == 0) return null;
    if (@as(usize, self.next_local) + count + self.def_thunk_len > max_unit_locals) {
        for (self.binds.items[bbase..][0..n_chk]) |*b| b.cache_slot = invalid_u16;
        return null;
    }
    const cbase = self.alloc_locals(count).?;
    var off: u16 = 0;
    for (self.binds.items[bbase..][0..n_chk]) |*b| {
        if (b.cache_slot == invalid_u16) continue;
        b.cache_slot = cbase + off;
        off += 1;
    }
    assert(off == count);
    _ = try self.emit(.{ .op = .clear_locals, .a = cbase, .b = count }, span);
    return cbase;
}

pub fn step_emit_let_thunks(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const bbase: usize = t.aux1;
    const bend: usize = t.aux2;
    const pbase: usize = t.aux3;
    assert(bbase <= bend);
    assert(bend <= self.binds.items.len);
    assert(pbase <= self.thunk_patches.items.len);
    const patches = self.thunk_patches.items[pbase..];
    for (self.binds.items[bbase..bend], bbase..) |b, bi| {
        if (b.cache_slot == invalid_u16 or b.val != value.none) continue;
        var used = false;
        for (patches) |p| {
            if (p.slot == b.cache_slot) {
                used = true;
                break;
            }
        }
        if (!used) continue;
        if (t.step == 0) {
            const jpc = try self.emit(.{ .op = .jmp }, t.expr);
            self.tasks.items[ti].aux4 = jpc;
            self.tasks.items[ti].step = 1;
        }
        const next_l = @max(self.next_local, self.max_unit_local);
        if (@as(usize, next_l) + self.def_thunk_len > max_unit_locals) {
            self.aborted = true;
            return;
        }
        self.next_local = next_l;
        self.binds.items[bi].val = self.rel_pc();
        try self.push_task(.{
            .kind = .finish_thunk_ret,
            .expr = t.expr,
            .slot = b.cache_slot,
        });
        try self.push_expr_lazy(b.expr, false, false, b.bind_base);
        return;
    }
    if (t.step == 1) {
        self.code.items[t.aux4].a = self.rel_pc();
        var write_idx: usize = pbase;
        for (self.thunk_patches.items[pbase..]) |p| {
            var matched = false;
            for (self.binds.items[bbase..bend]) |b| {
                if (b.cache_slot == p.slot) {
                    assert(b.val != value.none);
                    self.code.items[p.pc].b = @intCast(b.val);
                    matched = true;
                    break;
                }
            }
            if (!matched) {
                self.thunk_patches.items[write_idx] = p;
                write_idx += 1;
            }
        }
        self.thunk_patches.shrinkRetainingCapacity(write_idx);
    }
    _ = self.tasks.pop();
}

pub fn try_compile_def_thunk(
    self: *Compiler,
    def_idx: u32,
    expr: ExprId,
    t: Task,
) error{OutOfMemory}!bool {
    assert(def_idx < self.model.defs.len);
    assert(expr < self.ir().tags.len);
    if (!self.def_thunk_enabled or t.primed) return false;
    const tg = self.tag_of(expr);
    if (tg != .set_filter and tg != .set_map) return false;
    const mi = self.analyze_mask(expr, self.allow_nxt_reads);
    if (!mi.parallel_safe or mi.write != 0 or mi.nxt_loss) return false;
    if (self.is_action_unit and mi.read_nxt != 0) return false;
    const slot = self.alloc_def_thunk_slot(def_idx, expr) orelse return false;
    _ = self.tasks.pop();
    const pc = try self.emit(.{ .op = .load_or_call_thunk, .a = slot, .b = 0 }, t.expr);
    try self.thunk_patches.append(self.gpa, .{ .slot = slot, .pc = pc });
    return true;
}
