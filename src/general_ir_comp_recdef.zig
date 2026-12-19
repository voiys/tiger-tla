//! Compiler recursive and memoized definition calls.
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
const eval = @import("eval.zig");
const ModelEnv = eval.ModelEnv;
const ir_types = @import("general_ir_types.zig");
const invalid_pc = ir_types.invalid_pc;
const ir_common = @import("general_ir_common.zig");
const false_unless_oom = ir_common.false_unless_oom;
const max_rec_defs = ir_common.max_rec_defs;
const ir_comp = @import("general_ir_comp.zig");
const Compiler = ir_comp.Compiler;
const ir_comp_ctx = @import("general_ir_comp_ctx.zig");
const Task = ir_comp_ctx.Task;
const is_cache_worthy_const = Compiler.is_cache_worthy_const;

pub fn try_inline_call(self: *Compiler, ti: usize, is_action: bool) error{OutOfMemory}!bool {
    const t = self.task_at(ti);
    assert(is_action == (t.kind == .action));
    assert(t.env < self.env.cells.items.len);
    const name, const alias, const args_r = switch (self.env.node(t.node)) {
        .ident => |i| .{ i.name, i.module_alias, ast.RangeSlice{} },
        .apply => |a| .{ a.op_name, a.module_alias, a.args },
        else => return false,
    };
    if (alias == invalid and self.lookup_bind(name, t.bind_limit) != null) return false;
    const all_args = self.env.node_ids(args_r);
    const res = self.env.resolve_ref(name, alias, t.env, all_args) catch |err|
        return false_unless_oom(err);
    const args = all_args[res.skip..];
    if (res.kind == .local) {
        const cell = self.env.cells.items[res.cell];
        if (cell.kind == .let_val and !is_action and t.kind != .enabled_guard and
            t.kind != .field_proj and args.len == 0)
        {
            const def = self.env.def_of(cell.a);
            if (def.body != invalid and !def.is_recursive and
                !self.env.def_impure.items[cell.a] and self.env.def_params(cell.a).len == 0)
            {
                if (try self.try_compile_env_thunk(res.cell, def.body, cell.b, t)) return true;
            }
        }
        if (cell.kind == .let_val or cell.kind == .op_let) {
            return self.inline_def_body(cell.a, cell.b, args, 0, is_action, t);
        }
        return false;
    }
    const cscope = self.env.scope_of(t.env);
    const resolved = self.resolve_inline_sym_def(
        res,
        is_action,
        args.len,
        cscope,
        alias != invalid,
    ) orelse return false;
    if (resolved.const_val != none) {
        try self.emit_const_and_pop(resolved.const_val, t.node);
        return true;
    }
    const d = resolved.def_id;
    const scope = resolved.scope;
    if (!is_action and args.len == 0 and self.env.def_params(d).len == 0) {
        const key = (@as(u64, d) << 32) | scope;
        if (self.env.def_cache.get(key)) |cv| {
            try self.emit_const_and_pop(cv, t.node);
            return true;
        }
        if (self.env.def_level.items[d] == 0 and !self.env.def_impure.items[d] and
            scope < self.env.scopes_frozen and is_cache_worthy_const(self.env, d))
        {
            const ki = (try self.intern_def_key(key)) orelse return false;
            _ = self.tasks.pop();
            _ = try self.emit(.{ .op = .load_def_cache, .a = ki }, t.node);
            return true;
        }
    }
    if (!is_action and t.kind != .enabled_guard and t.kind != .field_proj) {
        if (try self.try_compile_def_special(d, scope, args, t)) return true;
    }
    return self.inline_def_body(d, self.env.scopes.items[scope].root, args, 0, is_action, t);
}

pub fn try_compile_def_special(
    self: *Compiler,
    d: DefId,
    scope: u32,
    args: []const NodeId,
    t: Task,
) error{OutOfMemory}!bool {
    assert(d < self.env.store.defs.items.len);
    assert(scope < self.env.scopes.items.len);
    if (!t.primed) {
        if (try self.try_compile_rec_call(d, scope, args, t)) return true;
        if (try self.try_compile_set_def_thunk(d, scope, args, t)) return true;
        return self.try_compile_memo_def_call(d, scope, args, t);
    }
    if (args.len == 0 and self.allow_nxt_reads and !self.is_action_unit) {
        return self.try_compile_memo_def_call(d, scope, args, t);
    }
    return false;
}

pub fn try_compile_set_def_thunk(
    self: *Compiler,
    d: DefId,
    scope: u32,
    args: []const NodeId,
    t: Task,
) error{OutOfMemory}!bool {
    assert(d < self.env.store.defs.items.len);
    assert(!t.primed);
    if (args.len != 0 or self.env.def_params(d).len != 0) return false;
    if (self.env.def_level.items[d] != 1 or !self.env_thunk_enabled) return false;
    const def = self.env.def_of(d);
    if (def.body == invalid or def.is_recursive or self.env.def_impure.items[d]) return false;
    const bn = self.env.node(def.body);
    if (bn != .set_filter and bn != .set_map) return false;
    const sroot = self.env.scopes.items[scope].root;
    return self.try_compile_def_thunk(d, def.body, sroot, t);
}

pub fn get_or_register_rec_def(
    self: *Compiler,
    d: DefId,
    scope: u32,
    arity: u8,
    is_recursive: bool,
) error{OutOfMemory}!?u16 {
    assert(d < self.env.store.defs.items.len);
    assert(scope < self.env.scopes_frozen);
    for (self.rec_defs.items, 0..) |rd, i| {
        if (rd.kind == .def and rd.def_id == d and rd.scope == scope) return @intCast(i);
    }
    if (self.rec_defs.items.len >= max_rec_defs) return null;
    const idx: u16 = @intCast(self.rec_defs.items.len);
    try self.rec_defs.append(self.gpa, .{
        .def_id = d,
        .scope = scope,
        .arity = arity,
        .is_recursive = is_recursive,
    });
    return idx;
}

pub fn memo_callee_body(env: *const ModelEnv, caller: DefId, name: StrId) NodeId {
    assert(caller < env.store.defs.items.len);
    assert(name != invalid);
    const mod = env.def_module.items[caller];
    if (mod == invalid) return invalid;
    const sym = env.lookup_sym_with_parent(mod, name) orelse return invalid;
    if (sym.kind != .def or sym.id == caller or env.def_of(sym.id).is_recursive) return invalid;
    return env.def_of(sym.id).body;
}

pub fn quant_bound_is_param(env: *const ModelEnv, d: DefId, set_node: NodeId) bool {
    assert(d < env.store.defs.items.len);
    assert(env.frozen);
    if (set_node == invalid) return true;
    var cur = set_node;
    while (env.node(cur) == .label) cur = env.node(cur).label.body;
    const id = switch (env.node(cur)) {
        .ident => |i| i,
        else => return false,
    };
    if (id.module_alias != invalid) return false;
    for (env.def_params(d)) |p| {
        if (p.name == id.name) return true;
    }
    return false;
}

pub fn has_memo_worthy_body(env: *const ModelEnv, d: DefId, body: NodeId) bool {
    assert(d < env.store.defs.items.len);
    assert(body != invalid);
    assert(env.frozen);
    var stack: [32]NodeId = undefined;
    var sp: usize = 1;
    stack[0] = body;
    var steps: u32 = 0;
    var def_hops: u8 = 0;
    while (sp > 0 and steps < 48) : (steps += 1) {
        sp -= 1;
        const nid = stack[sp];
        if (nid == invalid) continue;
        switch (env.node(nid)) {
            .set_filter, .set_map, .fcn_def, .record_set, .case_expr, .quant => return true,
            .choose => |c| push_small(&stack, &sp, &.{ c.body, c.bound.set_node }),
            .op => |o| push_small(&stack, &sp, env.node_ids(o.args)),
            .apply => |a| {
                const txt = env.name_text(a.op_name);
                if (std.mem.eql(u8, txt, "FoldFunctionOnSet") or
                    std.mem.eql(u8, txt, "FoldFunction") or
                    std.mem.eql(u8, txt, "FoldSet") or
                    std.mem.eql(u8, txt, "Sum")) return true;
                if (def_hops < 4 and a.module_alias == invalid) {
                    const cb = memo_callee_body(env, d, a.op_name);
                    if (cb != invalid) {
                        def_hops += 1;
                        push_small(&stack, &sp, &.{cb});
                    }
                }
                push_small(&stack, &sp, env.node_ids(a.args));
            },
            .let_in => |l| {
                push_small(&stack, &sp, &.{l.body});
                for (AstStore.get_slice(DefId, &env.store.def_ids, l.defs)) |ld| {
                    push_small(&stack, &sp, &.{env.def_of(ld).body});
                }
            },
            .if_expr => |i| push_small(&stack, &sp, &.{ i.cond, i.then_br, i.else_br }),
            .record => |r| {
                for (AstStore.get_slice(ast.FieldNode, &env.store.field_nodes, r)) |fd| {
                    push_small(&stack, &sp, &.{fd.node});
                }
            },
            else => {},
        }
    }
    return false;
}

pub fn is_memo_worthy_op(env: *const ModelEnv, d: DefId) bool {
    assert(d < env.store.defs.items.len);
    assert(env.frozen);
    const def = env.def_of(d);
    if (def.body == invalid or def.is_recursive or env.def_impure.items[d]) return false;
    if (env.def_level.items[d] == 0 and env.def_params(d).len > 0) {
        return switch (env.node(def.body)) {
            .record_set, .fcn_def, .set_filter, .set_map, .let_in => true,
            .quant => |q| blk: {
                const bs = AstStore.get_slice(ast.Bound, &env.store.bounds, q.bounds);
                break :blk bs.len == 1 and !quant_bound_is_param(env, d, bs[0].set_node);
            },
            .if_expr, .apply, .case_expr => has_memo_worthy_body(env, d, def.body),
            .op => |o| o.kind == .fcn_set or o.kind == .powerset or o.kind == .cross,
            else => false,
        };
    }
    if (env.def_level.items[d] == 1 and env.def_params(d).len == 0 and
        env.node(def.body) == .fcn_def)
    {
        return true;
    }
    // Keep set-valued aliases inlined so quantifier-filter fusion and tuple-proj folding fire.
    switch (env.node(def.body)) {
        .set_filter, .set_map, .fcn_def, .op => return false,
        else => {},
    }
    return has_memo_worthy_body(env, d, def.body);
}

/// True iff a 1-arg pure level-0 operator unconditionally evaluates its parameter before any
/// other potentially failing expression (so evaluating `arg0` eagerly preserves TLC order).
pub fn op_strict_in_first_param(env: *const ModelEnv, d: DefId) bool {
    assert(d < env.store.defs.items.len);
    assert(env.frozen);
    const prms = env.def_params(d);
    if (prms.len != 1 or prms[0].arity != 0) return false;
    const pname = prms[0].name;
    var cur = env.def_of(d).body;
    var steps: u8 = 0;
    while (cur != invalid and steps < 16) : (steps += 1) {
        switch (env.node(cur)) {
            .label => |lb| cur = lb.body,
            .ident => |id| return id.module_alias == invalid and id.name == pname,
            .field_access => |fa| cur = fa.rec,
            .fcn_apply => |fa| cur = fa.fcn,
            .if_expr => |i| cur = i.cond,
            .quant => |q| {
                const bs = AstStore.get_slice(ast.Bound, &env.store.bounds, q.bounds);
                if (bs.len == 0 or bs[0].set_node == invalid) return false;
                cur = bs[0].set_node;
            },
            .set_filter => |sf| {
                if (sf.bound.set_node == invalid) return false;
                cur = sf.bound.set_node;
            },
            .op => |o| {
                switch (o.kind) {
                    .dot_dot, .eq, .ne, .lt, .le, .gt, .ge, .add, .sub => {},
                    .mul, .neg, .in_set, .not_in_set, .set_enum, .tuple, .domain => {},
                    else => return false,
                }
                var next: NodeId = invalid;
                for (env.node_ids(o.args)) |a| {
                    switch (env.node(a)) {
                        .bool_lit, .int_lit, .str_lit => continue,
                        else => {
                            next = a;
                            break;
                        },
                    }
                }
                cur = next;
            },
            else => return false,
        }
    }
    return false;
}

/// Safe to eagerly evaluate as the sole argument of a head-strict 1-arg level-0 op (allows
/// `fcn_apply` such as `msgs[p][i]` / `weight[p]`, while excluding lazy set comprehensions).
pub fn is_strict_value_arg(env: *const ModelEnv, node: NodeId) bool {
    assert(node != invalid);
    assert(env.frozen);
    if (is_safe_eager_arg(env, node)) return true;
    var cur = node;
    var hops: u8 = 0;
    while (hops < 8) : (hops += 1) {
        switch (env.node(cur)) {
            .label => |lb| cur = lb.body,
            .fcn_apply => |fa| {
                const fa_args = env.node_ids(fa.args);
                if (fa_args.len != 1 or !is_safe_eager_arg(env, fa_args[0])) return false;
                cur = fa.fcn;
            },
            .field_access => |fa| cur = fa.rec,
            .ident => return true,
            else => return false,
        }
    }
    return false;
}

pub fn push_small(stack: *[32]NodeId, sp: *usize, nodes: []const NodeId) void {
    assert(sp.* <= stack.len);
    assert(nodes.len <= std.math.maxInt(u32));
    for (nodes) |c| {
        if (c != invalid and sp.* < stack.len) {
            stack[sp.*] = c;
            sp.* += 1;
        }
    }
}

pub fn is_safe_eager_arg(env: *const ModelEnv, node: NodeId) bool {
    assert(node != invalid);
    assert(env.frozen);
    var stack: [24]NodeId = undefined;
    var sp: usize = 1;
    stack[0] = node;
    var steps: u32 = 0;
    while (sp > 0 and steps < 28) : (steps += 1) {
        sp -= 1;
        switch (env.node(stack[sp])) {
            .bool_lit, .int_lit, .str_lit, .ident => {},
            .field_access => |fa| {
                if (sp >= stack.len) return false;
                stack[sp] = fa.rec;
                sp += 1;
            },
            .op => |o| {
                switch (o.kind) {
                    .add, .sub, .mul, .neg, .cup, .cap, .set_diff, .dot_dot => {},
                    .set_enum, .tuple, .eq, .ne, .lt, .le, .gt, .ge => {},
                    .in_set, .not_in_set, .subseteq => {},
                    else => return false,
                }
                for (env.node_ids(o.args)) |c| {
                    if (sp >= stack.len) return false;
                    stack[sp] = c;
                    sp += 1;
                }
            },
            .apply => |a| {
                const args = env.node_ids(a.args);
                if (args.len > 4) return false;
                for (args) |c| {
                    if (sp >= stack.len) return false;
                    stack[sp] = c;
                    sp += 1;
                }
            },
            else => return false,
        }
    }
    return sp == 0;
}

pub fn emit_call_def_args(
    self: *Compiler,
    rec_id: u16,
    args: []const NodeId,
    t: Task,
    keep_primed: bool,
) error{OutOfMemory}!void {
    assert(self.tasks.items.len > 0);
    assert(t.node != invalid);
    _ = self.tasks.pop();
    try self.push_task(.{
        .kind = .emit_call_def,
        .node = t.node,
        .slot = rec_id,
        .primed = if (keep_primed) t.primed else false,
    });
    var k = args.len;
    while (k > 0) {
        k -= 1;
        try self.push_child(t, .{ .kind = .expr, .node = args[k], .primed = false });
    }
}

pub fn try_compile_memo_def_call(
    self: *Compiler,
    d: DefId,
    scope: u32,
    args: []const NodeId,
    t: Task,
) error{OutOfMemory}!bool {
    assert(d < self.env.store.defs.items.len);
    assert((!t.primed or args.len == 0));
    if (scope >= self.env.scopes_frozen or self.env.def_level.items[d] == 2) return false;
    if (args.len == 0 and self.env.def_level.items[d] == 0) return false;
    const prms = self.env.def_params(d);
    if (prms.len != args.len or prms.len > 4) return false;
    for (prms) |p| if (p.arity != 0) return false;
    if (!is_memo_worthy_op(self.env, d)) return false;
    const strict1 = args.len == 1 and self.env.def_level.items[d] == 0 and
        op_strict_in_first_param(self.env, d);
    for (args) |a| {
        const ok = if (strict1)
            is_strict_value_arg(self.env, a)
        else
            is_safe_eager_arg(self.env, a);
        if (!ok) return false;
    }
    const rec_id = (try self.get_or_register_rec_def(
        d,
        scope,
        @intCast(prms.len),
        false,
    )) orelse return false;
    try self.emit_call_def_args(rec_id, args, t, true);
    return true;
}

pub fn try_compile_rec_call(
    self: *Compiler,
    d: DefId,
    scope: u32,
    args: []const NodeId,
    t: Task,
) error{OutOfMemory}!bool {
    assert(d < self.env.store.defs.items.len);
    assert(!t.primed);
    const def = self.env.def_of(d);
    if (!def.is_recursive or def.body == invalid or self.env.def_impure.items[d]) return false;
    if (scope >= self.env.scopes_frozen) return false;
    const prms = self.env.def_params(d);
    if (prms.len != args.len or prms.len == 0 or prms.len > 8) return false;
    for (prms) |p| if (p.arity != 0) return false;
    if (try self.try_compile_rec_def_set_fold(d, scope, args, t)) return true;
    const rec_id = (try self.get_or_register_rec_def(
        d,
        scope,
        @intCast(prms.len),
        true,
    )) orelse return false;
    try self.emit_call_def_args(rec_id, args, t, false);
    return true;
}

pub fn cleanup_rec_scratch(self: *Compiler, mark: eval.ModelEnv.ScratchMark) void {
    assert(self.env.frozen);
    assert(self.env.cells.items.len >= mark.cells);
    if (self.preserve_env_scratch) {
        self.env.restore_scratch_env(mark);
    } else {
        self.env.reset_scratch();
    }
}

pub fn compile_one_rec_def(self: *Compiler, idx: usize) error{OutOfMemory}!void {
    assert(idx < self.rec_defs.items.len);
    const rd = self.rec_defs.items[idx];
    assert(rd.arity <= 8);
    if (rd.kind == .rec_fcn) return self.compile_rec_fcn_def(idx);
    if (rd.kind == .enabled_act) return self.compile_enabled_act_def(idx);
    assert(rd.scope < self.env.scopes.items.len);
    const mark = self.env.mark_scratch();
    const def = self.env.def_of(rd.def_id);
    self.reset_unit(false, false);
    const entry: u32 = @intCast(self.code.items.len);
    const prms = self.env.def_params(rd.def_id);
    assert(prms.len == rd.arity);
    if (rd.arity > 0) {
        _ = self.alloc_locals(rd.arity) orelse {
            self.aborted = true;
            return self.finish_rec_def(idx, entry, mark);
        };
    }
    var head: u16 = 0;
    for (prms, 0..) |p, k| {
        head = (try self.bind_slot(p.name, head, @intCast(k))) orelse {
            self.aborted = true;
            return self.finish_rec_def(idx, entry, mark);
        };
    }
    try self.push_expr_lazy(def.body, self.env.scopes.items[rd.scope].root, false, false, head);
    try self.run_tasks();
    if (!self.aborted) _ = try self.emit(.{ .op = .ret_def }, def.body);
    self.finish_rec_def(idx, entry, mark);
}

pub fn finish_rec_def(
    self: *Compiler,
    idx: usize,
    entry: u32,
    mark: eval.ModelEnv.ScratchMark,
) void {
    assert(idx < self.rec_defs.items.len);
    assert(entry <= self.code.items.len);
    if (!self.aborted) {
        self.rec_defs.items[idx].entry = entry;
        self.rec_defs.items[idx].code_len = @intCast(self.code.items.len - entry);
        self.rec_defs.items[idx].num_locals = self.max_unit_local;
    } else {
        self.rec_defs.items[idx].entry = invalid_pc;
        _ = self.rollback_unit();
    }
    self.cleanup_rec_scratch(mark);
}

pub fn compile_rec_fcn_def(self: *Compiler, idx: usize) error{OutOfMemory}!void {
    assert(idx < self.rec_defs.items.len);
    const rd = self.rec_defs.items[idx];
    assert(rd.kind == .rec_fcn);
    assert(rd.arity >= 1);
    assert(rd.arity <= 4);
    const mark = self.env.mark_scratch();
    const fd = self.env.node(rd.node).fcn_def;
    const b = AstStore.get_slice(ast.Bound, &self.env.store.bounds, fd.bounds)[0];
    self.reset_unit(rd.primed, false);
    const entry: u32 = @intCast(self.code.items.len);
    _ = self.alloc_locals(rd.arity) orelse {
        self.aborted = true;
        return self.finish_rec_def(idx, entry, mark);
    };
    const n_cap: u8 = rd.arity - 1;
    var head: u16 = 0;
    for (0..n_cap) |k| {
        head = (try self.bind_slot(
            rd.param_names[k],
            head,
            @intCast(k),
        )) orelse return self.finish_rec_def(idx, entry, mark);
    }
    const cap_head = head;
    head = (try self.bind_slot(
        rd.param_names[n_cap],
        head,
        n_cap,
    )) orelse return self.finish_rec_def(idx, entry, mark);
    head = (try self.push_bind(.{
        .name = rd.rec_fcn_name,
        .kind = .rec_fcn,
        .prev = head,
        .def_id = @intCast(idx),
        .slot = 0,
        .aux = n_cap,
    })) orelse return self.finish_rec_def(idx, entry, mark);
    _ = try self.emit(.{ .op = .load_local, .a = n_cap }, rd.node);
    try self.push_at(.expr, b.set_node, rd.env, rd.primed, cap_head);
    try self.run_tasks();
    if (!self.aborted) {
        _ = try self.emit(.{ .op = .check_in_set }, rd.node);
        try self.push_at(.expr, fd.body, rd.env, rd.primed, head);
        try self.run_tasks();
    }
    if (!self.aborted) _ = try self.emit(.{ .op = .ret_def }, fd.body);
    self.finish_rec_def(idx, entry, mark);
}

pub fn compile_enabled_act_def(self: *Compiler, idx: usize) error{OutOfMemory}!void {
    assert(idx < self.rec_defs.items.len);
    const rd = self.rec_defs.items[idx];
    assert(rd.kind == .enabled_act);
    assert(rd.arity <= 4);
    const mark = self.env.mark_scratch();
    self.reset_unit(true, true);
    self.in_enabled_def = true;
    defer self.in_enabled_def = false;
    const entry: u32 = @intCast(self.code.items.len);
    if (rd.arity > 0) {
        _ = self.alloc_locals(rd.arity) orelse {
            self.aborted = true;
            return self.finish_rec_def(idx, entry, mark);
        };
    }
    var head: u16 = 0;
    for (0..rd.arity) |k| {
        head = (try self.bind_slot(
            rd.param_names[k],
            head,
            @intCast(k),
        )) orelse return self.finish_rec_def(idx, entry, mark);
    }
    try self.push_at(.action, rd.node, rd.env, false, head);
    try self.run_tasks();
    if (!self.aborted) _ = try self.emit(.{ .op = .emit_action }, rd.node);
    self.finish_rec_def(idx, entry, mark);
}
