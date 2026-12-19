//! Compiler task stack, unit drivers and ENABLED guard worklist setup.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const AstStore = ast.AstStore;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const intern = @import("intern.zig");
const StrId = intern.StrId;
const invalid = intern.invalid_id;
const value = @import("value.zig");
const none = value.none;
const ir_types = @import("general_ir_types.zig");
const Inst = ir_types.Inst;
const ir_common = @import("general_ir_common.zig");
const false_unless_oom = ir_common.false_unless_oom;
const max_compile_tasks = ir_common.max_compile_tasks;
const max_inline_depth = ir_common.max_inline_depth;
const ir_comp = @import("general_ir_comp.zig");
const Compiler = ir_comp.Compiler;
const ir_comp_ctx = @import("general_ir_comp_ctx.zig");
const LexBind = ir_comp_ctx.LexBind;
const QuantFilterCtx = ir_comp_ctx.QuantFilterCtx;
const Task = ir_comp_ctx.Task;
const TaskKind = ir_comp_ctx.TaskKind;
const ir_mask = @import("general_ir_mask.zig");
const MaskAnalyzer = ir_mask.MaskAnalyzer;

pub fn push_thunk_binds(
    self: *Compiler,
    prms: []const ast.Param,
    args: []const NodeId,
    base_bind: u16,
    arg_env: u32,
    arg_bl: u16,
) error{OutOfMemory}!?struct { base: u32, head: u16 } {
    assert(prms.len == args.len);
    assert(base_bind <= self.binds.items.len);
    const bbase: u32 = @intCast(self.binds.items.len);
    var head = base_bind;
    for (prms, args) |p, arg| {
        head = (try self.push_bind(.{
            .name = p.name,
            .kind = .thunk,
            .prev = head,
            .node = arg,
            .env = arg_env,
            .bind_base = arg_bl,
        })) orelse return null;
    }
    return .{ .base = bbase, .head = head };
}

pub fn bind_op_slots(
    self: *Compiler,
    op_kind: anytype,
    op_node: NodeId,
    op_def: DefId,
    op_bl: u16,
    slots: []const u16,
) error{OutOfMemory}!?struct { body: NodeId, head: u16 } {
    assert(op_bl <= self.binds.items.len);
    assert(slots.len > 0);
    assert(op_kind == .lambda or op_kind == .def_ref);
    const prms, const body_node = if (op_kind == .lambda) blk: {
        const lm = self.env.node(op_node).lambda;
        break :blk .{
            AstStore.get_slice(ast.Param, &self.env.store.params, lm.params),
            lm.body,
        };
    } else .{ self.env.def_params(op_def), self.env.def_of(op_def).body };
    assert(prms.len <= slots.len);
    var head = op_bl;
    for (prms, 0..) |p, k| {
        head = (try self.bind_slot(p.name, head, slots[k])) orelse return null;
    }
    return .{ .body = body_node, .head = head };
}

pub fn push_qf_task(
    self: *Compiler,
    t: Task,
    ctx: QuantFilterCtx,
    kind: TaskKind,
    pushed_apply: bool,
    apply_bbase: u32,
    keep_primed: bool,
) error{OutOfMemory}!void {
    assert(self.tasks.items.len > 0);
    assert(t.node != invalid);
    const ctx_idx: u32 = @intCast(self.qf_ctxs.items.len);
    try self.qf_ctxs.append(self.gpa, ctx);
    _ = self.tasks.pop();
    if (pushed_apply) try self.push_apply_cleanup(apply_bbase);
    try self.push_task(.{
        .kind = kind,
        .node = t.node,
        .primed = if (keep_primed) t.primed else false,
        .aux1 = ctx_idx,
    });
}

pub fn step_flat_bounds(
    self: *Compiler,
    ti: usize,
    t: Task,
    bounds: []const ast.Bound,
    enum_const_next: bool,
) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    assert(t.step >= 1);
    assert(t.step <= bounds.len);
    const is_dom = self.unwrap_domain_arg(bounds[t.step - 1].set_node) != null;
    _ = try self.emit(.{ .op = .check_set, .flags = @intFromBool(is_dom) }, t.node);
    _ = try self.emit_loc(.store_local, @intCast(t.aux3 + t.step - 1), t.node);
    if (t.step < bounds.len) {
        try self.push_task_set_arg(ti, t.step + 1, t, bounds[t.step].set_node, enum_const_next);
        return true;
    }
    return false;
}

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
    const env = self.tasks.items[ti].env;
    assert(env == invalid or env < self.env.cells.items.len);
    assert(self.tasks.items[ti].bind_limit <= self.binds.items.len);
    return self.tasks.items[ti];
}

pub fn push_child(self: *Compiler, t: Task, c: Task.Child) error{OutOfMemory}!void {
    assert(t.env < self.env.cells.items.len);
    assert(t.bind_limit <= self.binds.items.len);
    try self.push_task(t.child(c));
}

pub fn push_expr_lazy(
    self: *Compiler,
    node: NodeId,
    env: u32,
    primed: bool,
    lazy: bool,
    bind_limit: u16,
) error{OutOfMemory}!void {
    assert(node != invalid);
    assert(env < self.env.cells.items.len);
    assert(bind_limit <= self.binds.items.len);
    try self.push_task(.{
        .kind = .expr,
        .node = node,
        .env = env,
        .primed = primed,
        .lazy = lazy,
        .bind_limit = bind_limit,
    });
}

/// Moves task `ti` to `step`, then pushes `c` as a child of `t`.
pub fn step_push(
    self: *Compiler,
    ti: usize,
    step: u16,
    t: Task,
    c: Task.Child,
) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    assert(self.tasks.items[ti].kind == t.kind);
    assert(t.env < self.env.cells.items.len);
    self.tasks.items[ti].step = step;
    try self.push_child(t, c);
}

pub fn push_at(
    self: *Compiler,
    kind: TaskKind,
    node: NodeId,
    env: u32,
    primed: bool,
    bind_limit: u16,
) error{OutOfMemory}!void {
    if (kind == .expr) return self.push_expr_lazy(node, env, primed, false, bind_limit);
    assert(node != invalid);
    assert(env < self.env.cells.items.len);
    assert(bind_limit <= self.binds.items.len);
    try self.push_task(.{
        .kind = kind,
        .node = node,
        .env = env,
        .primed = primed,
        .bind_limit = bind_limit,
    });
}

/// Rolls the unit back, but raises a sticky OOM first: an OOM-driven abort must not look like
/// an ordinary "cannot compile this unit" fallback.
pub fn rollback_checked(self: *Compiler) error{OutOfMemory}!u32 {
    assert(self.unit_code_start <= self.code.items.len);
    assert(self.code.items.len == self.spans.items.len);
    if (self.oom) return error.OutOfMemory;
    return self.rollback_unit();
}

pub fn compile_unit_expr(
    self: *Compiler,
    root: NodeId,
    root_env: u32,
    allow_nxt: bool,
    want_bool: bool,
) error{OutOfMemory}!u32 {
    assert(root != invalid);
    assert(root_env < self.env.cells.items.len);
    const mark = if (self.env.frozen) self.env.mark_scratch() else null;
    defer if (mark) |m| self.env.restore_scratch_env(m);
    self.reset_unit(allow_nxt, false);
    const entry: u32 = @intCast(self.code.items.len);
    const has_hdr = try self.begin_unit_top_cache(root_env, root);
    try self.compile_subexpr(root, root_env, false);
    if (self.aborted) return rollback_checked(self);
    try self.finish_unit_top_cache(entry, has_hdr, root);
    if (self.aborted) return rollback_checked(self);
    _ = try self.emit(.{ .op = if (want_bool) .ret_bool else .ret_val }, root);
    return if (self.aborted) try rollback_checked(self) else entry;
}

pub fn compile_unit_action(self: *Compiler, root: NodeId, root_env: u32) error{OutOfMemory}!u32 {
    assert(root != invalid);
    assert(root_env < self.env.cells.items.len);
    const mark = if (self.env.frozen) self.env.mark_scratch() else null;
    defer if (mark) |m| self.env.restore_scratch_env(m);
    self.reset_unit(true, true);
    const entry: u32 = @intCast(self.code.items.len);
    const has_hdr = try self.begin_unit_top_cache(root_env, root);
    try self.push_at(.action, root, root_env, false, 0);
    try self.run_tasks();
    if (self.aborted) return rollback_checked(self);
    try self.finish_unit_top_cache(entry, has_hdr, root);
    if (self.aborted) return rollback_checked(self);
    _ = try self.emit(.{ .op = .emit_action }, root);
    return if (self.aborted) try rollback_checked(self) else entry;
}

pub fn compile_subexpr(
    self: *Compiler,
    root: NodeId,
    root_env: u32,
    primed: bool,
) error{OutOfMemory}!void {
    assert(root != invalid);
    assert(root_env < self.env.cells.items.len);
    try self.push_at(.expr, root, root_env, primed, 0);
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
            .pop_binds, .pop_local, .pop_depth, .pop_fbounds => self.step_pop_task(t),
            .finish_inst_cache, .finish_thunk_ret => try self.step_finish_cache_task(t),
            .emit_let_thunks => try self.step_emit_let_thunks(ti),
            .emit_call_def,
            .emit_eq_nxt_var_except1,
            .emit_eq_fcn_except1,
            .emit_load_local,
            .emit_load_const,
            .emit_store_local,
            .emit_eval_enabled,
            .emit_bin_op,
            => try self.step_emit_simple(t),
            .beta_fcn => try self.step_beta_fcn(ti),
            .ho_seq => try self.step_ho_seq(ti),
            .ho_fold => try self.step_ho_fold(ti),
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
            .action_second_bound,
            => try self.step_action_helper(ti),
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
        .pop_fbounds => self.flat_bounds.shrinkRetainingCapacity(t.aux1),
        else => unreachable,
    }
    _ = self.tasks.pop();
}

pub fn step_finish_cache_task(self: *Compiler, t: Task) error{OutOfMemory}!void {
    assert(self.tasks.items.len > 0);
    assert(t.node != invalid);
    assert(t.kind == .finish_inst_cache or t.kind == .finish_thunk_ret);
    _ = try self.emit(.{ .op = .dup }, t.node);
    _ = try self.emit(.{ .op = .store_local, .a = t.slot }, t.node);
    if (t.kind == .finish_inst_cache) {
        self.code.items[t.aux1].b = self.rel_pc();
    } else {
        _ = try self.emit(.{ .op = .ret_thunk }, t.node);
    }
    _ = self.tasks.pop();
}

pub fn step_emit_simple(self: *Compiler, t: Task) error{OutOfMemory}!void {
    assert(self.tasks.items.len > 0);
    assert(t.node != invalid);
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
        .emit_bin_op => .{ .op = @fromBackingInt(@intCast(t.aux1)), .a = 2 },
        else => unreachable,
    };
    _ = try self.emit(inst, t.node);
    _ = self.tasks.pop();
}

pub fn step_compile_action(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    assert(t.kind == .action);
    assert(t.env < self.env.cells.items.len);
    switch (self.env.node(t.node)) {
        .op => |o| try self.compile_action_op(ti, o.kind, self.env.node_ids(o.args)),
        .if_expr => |i| try self.compile_if(true, ti, i.cond, i.then_br, i.else_br),
        .case_expr => |c| try self.compile_case(ti, c.arms, c.other, true),
        .quant => |q| try self.compile_action_quant(ti, q.is_forall, q.bounds, q.body),
        .label => |lb| {
            self.tasks.items[ti].node = lb.body;
        },
        .let_in => |l| try self.compile_let(ti, l.defs, l.insts, l.body, true),
        .ident => |i| {
            if (t.step == 0 and i.module_alias == invalid) {
                if (self.lookup_bind(i.name, t.bind_limit)) |lb| {
                    if (lb.kind == .thunk) return self.inline_action_thunk(lb);
                    if (lb.kind == .let_def) {
                        if (try self.inline_def_body(
                            lb.def_id,
                            lb.env,
                            &.{},
                            lb.bind_base,
                            true,
                            t,
                        )) return;
                    }
                }
            }
            try self.finish_action_call(ti, t);
        },
        .apply => |a| {
            if (t.step == 0 and a.module_alias == invalid) {
                if (self.lookup_bind(a.op_name, t.bind_limit)) |lb| {
                    if (lb.kind == .let_def or lb.kind == .op_def) {
                        const args = self.env.node_ids(a.args);
                        if (try self.inline_def_body(
                            lb.def_id,
                            lb.env,
                            args,
                            lb.bind_base,
                            true,
                            t,
                        )) return;
                    } else if (lb.kind == .op_lambda) {
                        if (try self.inline_lambda_body(
                            lb.node,
                            lb.env,
                            self.env.node_ids(a.args),
                            lb.bind_base,
                            true,
                            t,
                        )) return;
                    }
                }
            }
            try self.finish_action_call(ti, t);
        },
        else => try self.compile_action_guard(ti),
    }
}

pub fn finish_action_call(self: *Compiler, ti: usize, t: Task) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    assert(t.kind == .action);
    if (t.step == 0 and try self.try_inline_call(ti, true)) return;
    if (t.step == 0 and try self.is_recursive_action_call(t)) {
        self.aborted = true;
        return;
    }
    try self.compile_action_guard(ti);
}

/// True when an action-position `.ident`/`.apply` resolves to a `RECURSIVE` operator.
/// TLC evaluates every disjunct in a recursive operator body while any primed variable is
/// still unassigned, so compiled actions cannot lower it to a short-circuiting guard.
pub fn is_recursive_action_call(self: *const Compiler, t: Task) error{OutOfMemory}!bool {
    assert(t.kind == .action);
    assert(t.node != invalid);
    const name, const alias, const args_r = switch (self.env.node(t.node)) {
        .ident => |i| .{ i.name, i.module_alias, ast.RangeSlice{} },
        .apply => |a| .{ a.op_name, a.module_alias, a.args },
        else => return false,
    };
    if (alias == invalid) {
        if (self.lookup_bind(name, t.bind_limit)) |lb| {
            if (lb.kind == .let_def or lb.kind == .op_def) {
                return self.env.def_of(lb.def_id).is_recursive;
            }
            return false;
        }
    }
    const all_args = self.env.node_ids(args_r);
    const res = self.env.resolve_ref(name, alias, t.env, all_args) catch |err|
        return false_unless_oom(err);
    const args = all_args[res.skip..];
    if (res.kind == .local) {
        const cell = self.env.cells.items[res.cell];
        if (cell.kind == .let_val or cell.kind == .op_let or cell.kind == .op_def) {
            return self.env.def_of(cell.a).is_recursive;
        }
        return false;
    }
    const resolved = self.resolve_inline_sym_def(
        res,
        true,
        args.len,
        self.env.scope_of(t.env),
        alias != invalid,
    ) orelse return false;
    return resolved.const_val == none and self.env.def_of(resolved.def_id).is_recursive;
}

pub fn inline_action_thunk(self: *Compiler, lb: LexBind) error{OutOfMemory}!void {
    assert(lb.kind == .thunk);
    assert(self.tasks.items.len > 0);
    if (self.inline_depth >= max_inline_depth) {
        self.aborted = true;
        return;
    }
    self.inline_depth += 1;
    _ = self.tasks.pop();
    try self.push_task(.{ .kind = .pop_depth });
    try self.push_at(.action, lb.node, lb.env, false, lb.bind_base);
}

pub const EnWork = struct {
    kind: enum(u8) { act, enter_br, save_br, merge_br, pop_depth, pop_params },
    node: NodeId = invalid,
    env: u32 = invalid,
    bl: u16 = 0,
    saved_w: u64 = 0,
};

pub const EnState = struct {
    work: [64]EnWork = undefined,
    wsp: usize = 0,
    cur_w: u64 = 0,
    br_acc: u64 = 0,
    br_stk: [16]u64 = @splat(0),
    bsp: u8 = 0,
    en_params: [24]StrId = undefined,
    en_n_params: u8 = 0,
    depth: u8 = 0,
    ok: bool = true,
};

pub fn en_push(es: *EnState, w: EnWork) void {
    assert(es.wsp <= es.work.len);
    assert(es.depth <= max_inline_depth + 1);
    if (es.wsp >= es.work.len) {
        es.ok = false;
        return;
    }
    es.work[es.wsp] = w;
    es.wsp += 1;
}

pub fn en_push_param(es: *EnState, name: StrId) void {
    assert(es.en_n_params <= es.en_params.len);
    assert(name != invalid);
    if (es.en_n_params >= es.en_params.len) {
        es.ok = false;
        return;
    }
    es.en_params[es.en_n_params] = name;
    es.en_n_params += 1;
}

pub fn en_expr_unprimed(
    self: *Compiler,
    es: *const EnState,
    node: NodeId,
    env: u32,
    bl: u16,
) bool {
    assert(node != invalid);
    assert(env < self.env.cells.items.len);
    var bnames: [32]StrId = undefined;
    var nb: usize = 0;
    if (bl != 0) {
        nb = self.collect_bind_names_any(bl, bnames[0..16]) orelse return false;
    }
    for (es.en_params[0..es.en_n_params]) |pn| {
        if (nb >= bnames.len) return false;
        bnames[nb] = pn;
        nb += 1;
    }
    const mi = self.note_mask(
        MaskAnalyzer.analyze_with_bounds(self.env, node, env, false, bnames[0..nb]),
    );
    return mi.closed and mi.parallel_safe and mi.read_nxt == 0 and mi.write == 0;
}

pub fn collect_bind_names_any(self: *const Compiler, bl: u16, out: *[16]StrId) ?usize {
    assert(bl <= self.binds.items.len);
    assert(out.len == 16);
    var n: usize = 0;
    var cur = bl;
    var steps: u16 = 0;
    while (cur != 0 and steps < 64) : (steps += 1) {
        const b = self.binds.items[cur - 1];
        if (n >= out.len) return null;
        out[n] = b.name;
        n += 1;
        cur = b.prev;
    }
    return if (cur == 0) n else null;
}

pub fn en_mark_unchanged(self: *Compiler, es: *EnState, node: NodeId, env: u32, bl: u16) void {
    assert(node != invalid);
    assert(env < self.env.cells.items.len);
    var stk: [32]NodeId = undefined;
    var sp: usize = 1;
    stk[0] = node;
    var steps: u32 = 0;
    while (sp > 0 and steps < 64) : (steps += 1) {
        sp -= 1;
        const n = stk[sp];
        const e = self.env.node(n);
        if (e == .op and e.op.kind == .tuple) {
            for (self.env.node_ids(e.op.args)) |a| {
                if (sp >= stk.len) {
                    es.ok = false;
                    return;
                }
                stk[sp] = a;
                sp += 1;
            }
            continue;
        }
        if (self.as_cur_var_id(n, env, bl)) |vi| {
            const bit = @as(u64, 1) << @intCast(vi);
            if ((es.cur_w & bit) != 0) es.ok = false;
            es.cur_w |= bit;
            continue;
        }
        if (e == .ident) {
            const res = self.env.resolve_ref(
                e.ident.name,
                e.ident.module_alias,
                env,
                &.{},
            ) catch {
                es.ok = false;
                return;
            };
            if (res.kind == .sym and res.sym.kind == .def and
                self.env.def_params(res.sym.id).len == 0)
            {
                const d = self.env.def_of(res.sym.id);
                if (d.body != invalid and !d.is_recursive and sp < stk.len) {
                    stk[sp] = d.body;
                    sp += 1;
                    continue;
                }
            }
        }
        es.ok = false;
        return;
    }
    if (sp > 0) es.ok = false;
}
