//! Compiler const binds, env/def thunks and operator inlining.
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
const ValueId = value.ValueId;
const none = value.none;
const eval = @import("eval.zig");
const ModelEnv = eval.ModelEnv;
const ir_types = @import("general_ir_types.zig");
const invalid_u16 = ir_types.invalid_u16;
const Op = ir_types.Op;
const ir_common = @import("general_ir_common.zig");
const const_fold_budget = ir_common.const_fold_budget;
const fold_bin_op = ir_common.fold_bin_op;
const fold_bin_op_name = ir_common.fold_bin_op_name;
const max_inline_depth = ir_common.max_inline_depth;
const ir_comp = @import("general_ir_comp.zig");
const Compiler = ir_comp.Compiler;
const ir_comp_ctx = @import("general_ir_comp_ctx.zig");
const LexBind = ir_comp_ctx.LexBind;
const Task = ir_comp_ctx.Task;
const ir_comp_varref = @import("general_ir_comp_varref.zig");
const ResolvedConstBind = ir_comp_varref.ResolvedConstBind;
const ir_mask = @import("general_ir_mask.zig");
const MaskAnalyzer = ir_mask.MaskAnalyzer;
const bounded_set_upper = Compiler.bounded_set_upper;
const const_fold_candidate = Compiler.const_fold_candidate;
const safe_to_promote_const = Compiler.safe_to_promote_const;

pub fn push_const_binds_to_env(
    self: *Compiler,
    base_env: u32,
    bind_limit: u16,
) error{OutOfMemory}!?u32 {
    assert(base_env < self.env.cells.items.len);
    assert(bind_limit <= self.binds.items.len);
    assert(self.env.frozen);
    var chain: [32]struct { name: StrId, rb: ResolvedConstBind } = undefined;
    var n: usize = 0;
    var cur = bind_limit;
    while (cur > 0) {
        const lb = self.binds.items[cur - 1];
        if (self.resolve_const_lex_bind(lb)) |rb| {
            if (n >= chain.len) return null;
            chain[n] = .{ .name = lb.name, .rb = rb };
            n += 1;
        }
        cur = lb.prev;
    }
    var eff_env = base_env;
    const scope = self.env.cells.items[base_env].scope;
    var k: usize = n;
    while (k > 0) {
        k -= 1;
        const id: u32 = @intCast(self.env.cells.items.len);
        const rb = chain[k].rb;
        try self.env.cells.append(self.env.gpa, .{
            .kind = if (rb.is_val) .val else .thunk,
            .name = chain[k].name,
            .next = eff_env,
            .scope = scope,
            .a = if (rb.is_val) rb.val else rb.node,
            .b = if (rb.is_val) 0 else rb.env,
        });
        eff_env = id;
    }
    return eff_env;
}

pub fn try_const_fold(self: *Compiler, t: Task) error{OutOfMemory}!bool {
    assert(!t.primed);
    assert(self.allow_const_fold);
    if (self.env.cells.items.len > self.env.cells_frozen or
        self.env.scopes.items.len > self.env.scopes_frozen) return false;
    if (!const_fold_candidate(self.env.node(t.node))) return false;
    const mark = self.env.mark_scratch();
    const eff_env = if (t.bind_limit != 0)
        (try self.push_const_binds_to_env(t.env, t.bind_limit)) orelse {
            self.env.restore_scratch_env(mark);
            return false;
        }
    else
        t.env;
    const mi = self.note_mask(MaskAnalyzer.analyze(self.env, t.node, eff_env, false));
    if (!mi.parallel_safe or !mi.closed or mi.read_cur != 0 or mi.read_nxt != 0) {
        self.env.restore_scratch_env(mark);
        return false;
    }
    var v = self.env.eval_const_bounded(
        t.node,
        eff_env,
        t.lazy,
        const_fold_budget,
    ) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        self.env.pool.err_msg.clearRetainingCapacity();
        self.env.reset_scratch();
        return false;
    };
    if (t.enum_const_set and !t.lazy and self.env.pool.is_set(v) and
        self.env.pool.get(v).tag != .set_enum and
        self.env.pool.get(v).tag != .interval and
        bounded_set_upper(&self.env.pool, v, 64) != null)
    {
        const en = self.env.pool.elems(v) catch |err| blk: {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            self.env.pool.err_msg.clearRetainingCapacity();
            break :blk v;
        };
        if (self.env.pool.elem_count(en) <= 64) v = en;
    }
    if (!safe_to_promote_const(&self.env.pool, v, t.lazy)) {
        self.env.reset_scratch();
        return false;
    }
    const p = (if (t.lazy)
        self.env.pool.promote_keep_lazy(v)
    else
        self.env.pool.promote(v)) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        self.env.pool.err_msg.clearRetainingCapacity();
        self.env.reset_scratch();
        return false;
    };
    if (t.lazy and self.env.pool.is_set(p)) {
        self.env.pool.ensure(.prep, p) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            self.env.pool.err_msg.clearRetainingCapacity();
            self.env.reset_scratch();
            return false;
        };
    }
    self.env.reset_scratch();
    try self.emit_const_and_pop(p, t.node);
    return true;
}

pub fn emit_const_and_pop(self: *Compiler, v: ValueId, span: NodeId) error{OutOfMemory}!void {
    assert(v != none);
    assert(self.tasks.items.len > 0);
    _ = self.tasks.pop();
    const ci = (try self.intern_const(v)) orelse return;
    _ = try self.emit(.{ .op = .load_const, .a = ci }, span);
}

pub fn compile_bind(self: *Compiler, lb: LexBind, t: Task) error{OutOfMemory}!void {
    assert(lb.name != invalid);
    assert(self.tasks.items.len > 0);
    _ = self.tasks.pop();
    switch (lb.kind) {
        .slot => _ = try self.emit(.{ .op = .load_local, .a = lb.slot }, t.node),
        .const_val => {
            const ci = (try self.intern_const(lb.val)) orelse return;
            _ = try self.emit(.{ .op = .load_const, .a = ci }, t.node);
        },
        .thunk => {
            const use_cache = lb.cache_slot != invalid_u16 and !t.primed and
                (!t.lazy or self.is_always_eager_let(lb.node, lb.env));
            if (use_cache) {
                const pc = try self.emit(
                    .{ .op = .load_or_call_thunk, .a = lb.cache_slot, .b = 0 },
                    t.node,
                );
                try self.thunk_patches.append(self.gpa, .{ .slot = lb.cache_slot, .pc = pc });
                return;
            }
            if (self.inline_depth >= max_inline_depth) {
                self.aborted = true;
                return;
            }
            self.inline_depth += 1;
            try self.push_task(.{ .kind = .pop_depth });
            try self.push_expr_lazy(lb.node, lb.env, t.primed, t.lazy, lb.bind_base);
        },
        .let_def, .op_lambda, .op_def, .op_bin, .rec_fcn => self.aborted = true,
    }
}

pub fn compile_ref(
    self: *Compiler,
    ti: usize,
    name: StrId,
    alias: StrId,
    args: []const NodeId,
) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    assert(name != invalid);
    assert(t.kind == .expr);
    assert(t.env < self.env.cells.items.len);
    if (alias == invalid) {
        if (self.lookup_bind(name, t.bind_limit)) |lb| {
            if (try self.compile_ref_bind(lb, args, t)) return;
        }
    }
    if (try self.try_inline_call(ti, false)) return;
    const res = self.env.resolve_ref(name, alias, t.env, args) catch {
        self.aborted = true;
        return;
    };
    const eff_args = args[res.skip..];
    switch (res.kind) {
        .local => {
            const cell = self.env.cells.items[res.cell];
            if (cell.kind == .val and eff_args.len == 0) {
                try self.emit_const_and_pop(cell.a, t.node);
                return;
            }
            if (cell.kind == .thunk and eff_args.len == 0) {
                if (try self.try_compile_env_thunk(res.cell, cell.a, cell.b, t)) return;
                return self.inline_expr_task(cell.a, cell.b, t);
            }
            self.aborted = true;
        },
        .value => if (eff_args.len == 0) {
            try self.emit_const_and_pop(res.node, t.node);
        } else {
            self.aborted = true;
        },
        .sym => try self.compile_sym_ref(ti, res, eff_args),
        .builtin => try self.compile_builtin(ti, res.builtin, eff_args),
        .expr => if (eff_args.len == 0) {
            if (self.inst_cache_enabled and self.env.node(res.node) != .set_filter) {
                if (try self.try_compile_inst_cached(res.node, res.env, t)) return;
            }
            try self.inline_expr_task(res.node, res.env, t);
        } else {
            self.aborted = true;
        },
        else => self.aborted = true,
    }
}

pub fn compile_ref_bind(
    self: *Compiler,
    lb: LexBind,
    args: []const NodeId,
    t: Task,
) error{OutOfMemory}!bool {
    assert(lb.name != invalid);
    assert(self.tasks.items.len > 0);
    if (lb.kind == .let_def or lb.kind == .op_def) {
        if (!(try self.inline_def_body(lb.def_id, lb.env, args, lb.bind_base, false, t))) {
            self.aborted = true;
        }
        return true;
    }
    if (lb.kind == .op_lambda) {
        if (!(try self.inline_lambda_body(lb.node, lb.env, args, lb.bind_base, false, t))) {
            self.aborted = true;
        }
        return true;
    }
    if (lb.kind == .op_bin) {
        if (args.len != 2) {
            self.aborted = true;
            return true;
        }
        _ = self.tasks.pop();
        try self.push_task(.{ .kind = .emit_bin_op, .node = t.node, .aux1 = lb.aux });
        try self.push_child(t, .{ .kind = .expr, .node = args[1] });
        try self.push_child(t, .{ .kind = .expr, .node = args[0] });
        return true;
    }
    if (args.len == 0) {
        try self.compile_bind(lb, t);
        return true;
    }
    return false;
}

pub fn emit_env_thunk(
    self: *Compiler,
    key: u32,
    node: NodeId,
    env_id: u32,
    t: Task,
) error{OutOfMemory}!bool {
    assert(node != invalid);
    assert(env_id < self.env.cells.items.len);
    if (!try self.expr_is_pure_guard(node, env_id, 0)) return false;
    const slot = self.alloc_env_thunk_slot(key, node, env_id) orelse return false;
    _ = self.tasks.pop();
    const pc = try self.emit(.{ .op = .load_or_call_thunk, .a = slot, .b = 0 }, t.node);
    try self.thunk_patches.append(self.gpa, .{ .slot = slot, .pc = pc });
    return true;
}

pub fn try_compile_env_thunk(
    self: *Compiler,
    cell_id: u32,
    node: NodeId,
    env_id: u32,
    t: Task,
) error{OutOfMemory}!bool {
    assert(node != invalid);
    assert(env_id < self.env.cells.items.len);
    if (!self.env_thunk_enabled or t.primed or cell_id >= self.env.cells_frozen) return false;
    if (t.lazy and !self.is_always_eager_let(node, env_id)) return false;
    if (!self.is_let_cache_worthy(node, env_id, true)) return false;
    return self.emit_env_thunk(cell_id, node, env_id, t);
}

pub fn try_compile_def_thunk(
    self: *Compiler,
    def_id: DefId,
    node: NodeId,
    env_id: u32,
    t: Task,
) error{OutOfMemory}!bool {
    assert(node != invalid);
    assert(def_id < self.env.store.defs.items.len);
    if (!self.env_thunk_enabled or t.primed) return false;
    return self.emit_env_thunk(def_id | 0x8000_0000, node, env_id, t);
}

pub fn try_compile_inst_cached(
    self: *Compiler,
    node: NodeId,
    env_id: u32,
    t: Task,
) error{OutOfMemory}!bool {
    assert(node != invalid);
    assert(env_id < self.env.cells.items.len);
    if (self.inline_depth >= max_inline_depth) return false;
    if ((self.is_action_unit and t.primed) or env_id >= self.env.cells_frozen) return false;
    const cslot = self.alloc_inst_cache_slot(node, env_id, t.primed) orelse return false;
    _ = self.tasks.pop();
    const jpc = try self.emit(.{ .op = .jmp_if_cached, .a = cslot, .b = 0 }, t.node);
    self.inline_depth += 1;
    try self.push_task(.{
        .kind = .finish_inst_cache,
        .node = t.node,
        .slot = cslot,
        .aux1 = jpc,
    });
    try self.push_task(.{ .kind = .pop_depth });
    try self.push_expr_lazy(node, env_id, t.primed, false, 0);
    return true;
}

pub fn inline_expr_task(self: *Compiler, node: NodeId, env: u32, t: Task) error{OutOfMemory}!void {
    assert(node != invalid);
    assert(env < self.env.cells.items.len);
    if (self.inline_depth >= max_inline_depth) {
        self.aborted = true;
        return;
    }
    self.inline_depth += 1;
    _ = self.tasks.pop();
    try self.push_task(.{ .kind = .pop_depth });
    try self.push_expr_lazy(node, env, t.primed, t.lazy, t.bind_limit);
}

pub fn compile_sym_ref(
    self: *Compiler,
    ti: usize,
    res: ModelEnv.Res,
    args: []const NodeId,
) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    assert(res.kind == .sym);
    assert(t.kind == .expr);
    assert(t.bind_limit <= self.binds.items.len);
    switch (res.sym.kind) {
        .variable => {
            if (args.len != 0) {
                self.aborted = true;
                return;
            }
            const vi = self.env.var_index.get(res.name) orelse {
                self.aborted = true;
                return;
            };
            if (t.primed and !self.allow_nxt_reads) {
                self.aborted = true;
                return;
            }
            _ = self.tasks.pop();
            const op: Op = if (t.primed) .load_nxt_var else .load_cur_var;
            _ = try self.emit(.{ .op = op, .a = @intCast(vi) }, t.node);
        },
        .constant => {
            if (args.len != 0) {
                self.aborted = true;
                return;
            }
            const ov = self.env.const_vals.get(res.name) orelse {
                self.aborted = true;
                return;
            };
            var cval = ov.val;
            if (cval == none and ov.def != invalid and
                self.env.def_params(ov.def).len == 0 and !self.env.def_impure.items[ov.def])
            {
                const key = (@as(u64, ov.def) << 32) | self.env.over_scope(ov);
                cval = self.env.def_cache.get(key) orelse none;
            }
            if (cval == none) {
                self.aborted = true;
                return;
            }
            try self.emit_const_and_pop(cval, t.node);
        },
        else => self.aborted = true,
    }
}

const ResolvedOpArg = struct {
    kind: enum(u8) { lambda, def_ref, bin_op },
    node: NodeId = invalid,
    def_id: DefId = invalid,
    scope: u32 = invalid,
    env: u32 = invalid,
    bl: u16 = 0,
    bin_op: Op = .add,
};

pub fn resolve_op_arg(
    self: *Compiler,
    arg: NodeId,
    env: u32,
    bl: u16,
    arity: u8,
) ?ResolvedOpArg {
    assert(arg != invalid);
    assert(arity > 0);
    assert(env < self.env.cells.items.len);
    switch (self.env.node(arg)) {
        .lambda => |lb| {
            const prms = AstStore.get_slice(ast.Param, &self.env.store.params, lb.params);
            if (prms.len != arity) return null;
            for (prms) |p| if (p.arity != 0) return null;
            if (arity == 2) {
                if (fold_bin_op(self.env, arg)) |op| {
                    return .{ .kind = .bin_op, .bin_op = op };
                }
            }
            return .{ .kind = .lambda, .node = arg, .env = env, .bl = bl };
        },
        .ident => |id| {
            if (id.module_alias == invalid) {
                if (self.lookup_bind(id.name, bl)) |lb| {
                    return self.resolve_op_bind(lb, arity);
                }
            }
            const res = self.resolve_ref_or_flag(id.name, id.module_alias, env, &.{}) orelse {
                if (arity == 2 and id.module_alias == invalid) {
                    if (fold_bin_op_name(self.env, id.name)) |op| {
                        return .{ .kind = .bin_op, .bin_op = op };
                    }
                }
                return null;
            };
            if (res.kind == .builtin) {
                if (arity == 2 and id.module_alias == invalid) {
                    if (fold_bin_op_name(self.env, id.name)) |op| {
                        return .{ .kind = .bin_op, .bin_op = op };
                    }
                }
                return null;
            }
            if (res.kind != .sym or res.sym.kind != .def) return null;
            const d = res.sym.id;
            const def = self.env.def_of(d);
            if (def.body == invalid or def.is_recursive or self.env.def_impure.items[d] or
                self.env.def_over.contains(d)) return null;
            const ps = self.env.def_params(d);
            if (ps.len != arity) return null;
            for (ps) |p| if (p.arity != 0) return null;
            return .{
                .kind = .def_ref,
                .def_id = d,
                .scope = res.scope,
                .env = self.env.scopes.items[res.scope].root,
                .bl = 0,
            };
        },
        else => return null,
    }
}

pub fn resolve_op_bind(self: *const Compiler, lb: LexBind, arity: u8) ?ResolvedOpArg {
    assert(lb.name != invalid);
    assert(arity > 0);
    if (lb.kind == .op_bin) {
        if (arity != 2) return null;
        return .{ .kind = .bin_op, .bin_op = @fromBackingInt(lb.aux) };
    }
    if (lb.kind == .op_lambda) {
        const lm = self.env.node(lb.node).lambda;
        const ps = AstStore.get_slice(ast.Param, &self.env.store.params, lm.params);
        if (ps.len != arity) return null;
        return .{ .kind = .lambda, .node = lb.node, .env = lb.env, .bl = lb.bind_base };
    }
    if (lb.kind == .let_def or lb.kind == .op_def) {
        const ps = self.env.def_params(lb.def_id);
        if (ps.len != arity) return null;
        for (ps) |p| if (p.arity != 0) return null;
        return .{ .kind = .def_ref, .def_id = lb.def_id, .env = lb.env, .bl = lb.bind_base };
    }
    return null;
}

pub fn finish_inline_body(
    self: *Compiler,
    bbase: u32,
    body: NodeId,
    body_env: u32,
    head: u16,
    is_action: bool,
    t: Task,
) error{OutOfMemory}!bool {
    assert(body != invalid);
    assert(body_env < self.env.cells.items.len);
    const cbase_opt: ?u16 = if (!is_action and !t.primed)
        try self.alloc_let_caches(bbase, t.node, false)
    else
        null;
    try self.push_scoped_body(bbase, cbase_opt, body, body_env, head, is_action, t);
    return true;
}

pub fn inline_lambda_body(
    self: *Compiler,
    lam_node: NodeId,
    lam_env: u32,
    args: []const NodeId,
    base_bind: u16,
    is_action: bool,
    t: Task,
) error{OutOfMemory}!bool {
    assert(lam_node != invalid);
    assert(lam_env < self.env.cells.items.len);
    const lm = self.env.node(lam_node).lambda;
    const prms = AstStore.get_slice(ast.Param, &self.env.store.params, lm.params);
    if (prms.len != args.len or self.inline_depth >= max_inline_depth) return false;
    const bbase: u32 = @intCast(self.binds.items.len);
    var head = base_bind;
    for (prms, args) |p, a| {
        head = (try self.push_bind(.{
            .name = p.name,
            .kind = .thunk,
            .prev = head,
            .node = a,
            .env = t.env,
            .bind_base = t.bind_limit,
        })) orelse return false;
    }
    return self.finish_inline_body(bbase, lm.body, lam_env, head, is_action, t);
}

pub fn inline_def_body(
    self: *Compiler,
    d: DefId,
    body_env: u32,
    args: []const NodeId,
    base_bind: u16,
    is_action: bool,
    t: Task,
) error{OutOfMemory}!bool {
    assert(d < self.env.store.defs.items.len);
    assert(body_env < self.env.cells.items.len);
    const def = self.env.def_of(d);
    if (def.body == invalid or def.is_recursive or self.env.def_impure.items[d]) return false;
    const prms = self.env.def_params(d);
    if (prms.len != args.len or self.inline_depth >= max_inline_depth) return false;
    const bbase: u32 = @intCast(self.binds.items.len);
    var head = base_bind;
    for (prms, args) |p, a| {
        if (p.arity > 0) {
            const ro = self.resolve_op_arg(a, t.env, t.bind_limit, p.arity) orelse {
                self.binds.shrinkRetainingCapacity(bbase);
                return false;
            };
            head = (try self.push_bind(switch (ro.kind) {
                .lambda => .{
                    .name = p.name,
                    .kind = .op_lambda,
                    .prev = head,
                    .node = ro.node,
                    .env = ro.env,
                    .bind_base = ro.bl,
                },
                .def_ref => .{
                    .name = p.name,
                    .kind = .op_def,
                    .prev = head,
                    .def_id = ro.def_id,
                    .env = ro.env,
                    .bind_base = ro.bl,
                },
                .bin_op => .{
                    .name = p.name,
                    .kind = .op_bin,
                    .prev = head,
                    .aux = @backingInt(ro.bin_op),
                },
            })) orelse return false;
        } else {
            head = (try self.push_bind(.{
                .name = p.name,
                .kind = .thunk,
                .prev = head,
                .node = a,
                .env = t.env,
                .bind_base = t.bind_limit,
            })) orelse return false;
        }
    }
    return self.finish_inline_body(bbase, def.body, body_env, head, is_action, t);
}

const InlineSymRes = struct {
    def_id: DefId = invalid,
    scope: u32 = 0,
    const_val: ValueId = none,
};

pub fn resolve_inline_sym_def(
    self: *const Compiler,
    res: ModelEnv.Res,
    is_action: bool,
    arity: usize,
    caller_scope: u32,
    qualified: bool,
) ?InlineSymRes {
    assert(self.env.frozen);
    assert(arity <= std.math.maxInt(u32));
    if (res.kind != .sym) return null;
    var d: DefId = undefined;
    var scope: u32 = undefined;
    var cur_caller = caller_scope;
    var cur_qual = qualified;
    if (res.sym.kind == .def) {
        d = res.sym.id;
        scope = res.scope;
    } else if (res.sym.kind == .constant) {
        const ov = self.env.const_vals.get(res.name) orelse return null;
        if (ov.val != none or ov.table_len > 0 or ov.builtin != invalid or
            ov.def == invalid) return null;
        d = ov.def;
        scope = self.env.over_scope(ov);
        cur_caller = scope;
        cur_qual = false;
    } else return null;
    var hops: u8 = 0;
    while (hops < 16) : (hops += 1) {
        if (self.env.def_impure.items[d]) return null;
        const ov = self.env.def_over.get(d) orelse break;
        if (!self.env.override_applies(ov, cur_caller, cur_qual)) break;
        if (ov.val != none) {
            return if (!is_action and arity == 0) .{ .const_val = ov.val } else null;
        }
        if (ov.def == invalid or ov.table_len > 0 or ov.builtin != invalid) return null;
        d = ov.def;
        scope = self.env.over_scope(ov);
        cur_caller = scope;
        cur_qual = false;
    } else return null;
    return .{ .def_id = d, .scope = scope };
}
