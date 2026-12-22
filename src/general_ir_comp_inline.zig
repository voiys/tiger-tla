//! CoreIR constant folding (via `core_eval.eval_const_bounded`), local refs, LET, and inlining.
//! Zero imports of `ast.zig` or `eval.zig`.
const std = @import("std");
const assert = std.debug.assert;
const core_eval = @import("core_eval.zig");
const core_ir = @import("core_ir.zig");
const ir_common = @import("general_ir_common.zig");
const ir_comp = @import("general_ir_comp.zig");
const ir_comp_ctx = @import("general_ir_comp_ctx.zig");
const value = @import("value.zig");

const Compiler = ir_comp.Compiler;
const ExprId = core_ir.ExprId;
const ValueId = value.ValueId;
const Task = ir_comp_ctx.Task;
const invalid = core_ir.invalid_id;
const max_inline_depth = ir_common.max_inline_depth;

pub fn emit_const_and_pop(self: *Compiler, v: ValueId, span: ExprId) error{OutOfMemory}!void {
    assert(v != value.none);
    assert(self.tasks.items.len > 0);
    const cid = (try self.intern_const(v)) orelse return;
    _ = self.tasks.pop();
    _ = try self.emit(.{ .op = .load_const, .a = cid }, span);
}

pub fn try_const_fold(self: *Compiler, expr: ExprId, allow_set_enum: bool) error{OutOfMemory}!bool {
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
    if (!self.safe_to_promote_const(raw, allow_set_enum)) return false;
    const prom = (try self.promote_const_or_null(raw)) orelse return false;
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
    _ = self.tasks.pop();
    try self.push_apply_cleanup(bbase);
    try self.push_at(if (is_action) .action else .expr, body_expr, t.primed, head);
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
    _ = self.tasks.pop();
    try self.push_apply_cleanup(bbase);
    try self.push_at(if (is_action) .action else .expr, body, t.primed, head);
    return true;
}
