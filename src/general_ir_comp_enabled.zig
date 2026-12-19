//! Compiler ENABLED guard inlining and action conjunct ordering.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const AstStore = ast.AstStore;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const intern = @import("intern.zig");
const StrId = intern.StrId;
const invalid = intern.invalid_id;
const ir_match = @import("general_ir_match.zig");
const push_expr_children_cap = ir_match.push_expr_children_cap;
const push_nodes_cap = ir_match.push_nodes_cap;
const ir_common = @import("general_ir_common.zig");
const max_inline_depth = ir_common.max_inline_depth;
const ir_comp = @import("general_ir_comp.zig");
const Compiler = ir_comp.Compiler;
const ir_comp_ctx = @import("general_ir_comp_ctx.zig");
const Task = ir_comp_ctx.Task;
const ir_comp_tasks = @import("general_ir_comp_tasks.zig");
const EnState = ir_comp_tasks.EnState;
const EnWork = ir_comp_tasks.EnWork;
const ir_mask = @import("general_ir_mask.zig");
const MaskAnalyzer = ir_mask.MaskAnalyzer;
const en_push = Compiler.en_push;
const en_push_param = Compiler.en_push_param;
const short_circuit_arg_cost = Compiler.short_circuit_arg_cost;

pub fn en_step_op(
    self: *Compiler,
    es: *EnState,
    node: NodeId,
    kind: ast.OpKind,
    args: []const NodeId,
    env: u32,
    bl: u16,
) void {
    assert(node != invalid);
    assert(env < self.env.cells.items.len);
    switch (kind) {
        .and_op, .conj_list => {
            var k = args.len;
            while (k > 0) {
                k -= 1;
                en_push(es, .{ .kind = .act, .node = args[k], .env = env, .bl = bl });
            }
        },
        .or_op, .disj_list => {
            if (args.len == 0) return;
            en_push(es, .{ .kind = .merge_br, .saved_w = es.cur_w });
            var k = args.len;
            while (k > 0) {
                k -= 1;
                if (k > 0) en_push(es, .{ .kind = .save_br, .saved_w = es.cur_w });
                en_push(es, .{ .kind = .act, .node = args[k], .env = env, .bl = bl });
            }
            en_push(es, .{ .kind = .enter_br });
        },
        .imp => {
            if (!self.en_expr_unprimed(es, args[0], env, bl)) {
                es.ok = false;
                return;
            }
            en_push(es, .{ .kind = .merge_br, .saved_w = es.cur_w });
            en_push(es, .{ .kind = .act, .node = args[1], .env = env, .bl = bl });
            en_push(es, .{ .kind = .enter_br });
        },
        .unchanged => self.en_mark_unchanged(es, args[0], env, bl),
        .eq, .in_set, .subseteq => {
            if (self.as_primed_var_id(args[0], env, bl)) |vi| {
                const bit = @as(u64, 1) << @intCast(vi);
                if ((es.cur_w & bit) != 0) es.ok = false;
                es.cur_w |= bit;
                if (!self.en_expr_unprimed(es, args[1], env, bl)) es.ok = false;
            } else if (!self.en_expr_unprimed(es, node, env, bl)) {
                es.ok = false;
            }
        },
        .box_act, .angle_act, .enabled, .cdot => es.ok = false,
        else => if (!self.en_expr_unprimed(es, node, env, bl)) {
            es.ok = false;
        },
    }
}

pub fn en_inline_def(
    self: *Compiler,
    es: *EnState,
    d: DefId,
    body_env: u32,
    args: []const NodeId,
    env: u32,
    bl: u16,
) bool {
    assert(d < self.env.store.defs.items.len);
    assert(body_env < self.env.cells.items.len);
    const def = self.env.def_of(d);
    const ps = self.env.def_params(d);
    if (def.body == invalid or def.is_recursive or self.env.def_impure.items[d] or
        ps.len != args.len or es.depth >= max_inline_depth) return false;
    for (ps) |pr| if (pr.arity != 0) return false;
    for (args) |a| if (!self.en_expr_unprimed(es, a, env, bl)) {
        es.ok = false;
        return true;
    };
    const old_np = es.en_n_params;
    for (ps) |pr| en_push_param(es, pr.name);
    es.depth += 1;
    en_push(es, .{ .kind = .pop_params, .bl = old_np });
    en_push(es, .{ .kind = .pop_depth });
    en_push(es, .{ .kind = .act, .node = def.body, .env = body_env, .bl = 0 });
    return true;
}

pub fn en_step_call(
    self: *Compiler,
    es: *EnState,
    node: NodeId,
    name: StrId,
    alias: StrId,
    args: []const NodeId,
    env: u32,
    bl: u16,
) void {
    assert(node != invalid);
    assert(env < self.env.cells.items.len);
    if (alias == invalid and bl != 0) {
        if (self.lookup_bind(name, bl)) |lb| {
            if (lb.kind == .thunk and args.len == 0 and es.depth < max_inline_depth) {
                es.depth += 1;
                en_push(es, .{ .kind = .pop_depth });
                en_push(es, .{
                    .kind = .act,
                    .node = lb.node,
                    .env = lb.env,
                    .bl = lb.bind_base,
                });
                return;
            }
            if (!self.en_expr_unprimed(es, node, env, bl)) es.ok = false;
            return;
        }
    }
    const res = self.env.resolve_ref(name, alias, env, args) catch {
        es.ok = false;
        return;
    };
    if (res.kind == .local) {
        const cell = self.env.cells.items[res.cell];
        if ((cell.kind == .let_val or cell.kind == .op_let) and
            self.en_inline_def(es, cell.a, cell.b, args[res.skip..], env, bl)) return;
    } else if (res.kind == .sym and res.sym.kind == .def and
        !self.env.def_over.contains(res.sym.id))
    {
        const sroot = self.env.scopes.items[res.scope].root;
        if (self.en_inline_def(es, res.sym.id, sroot, args[res.skip..], env, bl)) return;
    }
    if (!self.en_expr_unprimed(es, node, env, bl)) es.ok = false;
}

pub fn can_inline_enabled_guard(self: *Compiler, root: NodeId, env: u32, bl: u16) bool {
    assert(root != invalid);
    assert(env < self.env.cells.items.len);
    var es: EnState = .{};
    en_push(&es, .{ .kind = .act, .node = root, .env = env, .bl = bl });
    var steps: u32 = 0;
    while (es.wsp > 0 and es.ok and steps < 256) : (steps += 1) {
        es.wsp -= 1;
        const w = es.work[es.wsp];
        switch (w.kind) {
            .pop_depth => es.depth -= 1,
            .pop_params => es.en_n_params = @intCast(w.bl),
            .enter_br => {
                if (es.bsp >= es.br_stk.len) {
                    es.ok = false;
                } else {
                    es.br_stk[es.bsp] = es.br_acc;
                    es.bsp += 1;
                    es.br_acc = 0;
                }
            },
            .save_br => {
                es.br_acc |= es.cur_w;
                es.cur_w = w.saved_w;
            },
            .merge_br => {
                es.cur_w |= es.br_acc | w.saved_w;
                es.bsp -= 1;
                es.br_acc = es.br_stk[es.bsp];
            },
            .act => self.en_step_act(&es, w),
        }
    }
    return es.ok and es.wsp == 0;
}

pub fn en_step_let(
    self: *Compiler,
    es: *EnState,
    defs: ast.RangeSlice,
    insts: ast.RangeSlice,
    body: NodeId,
    env: u32,
    bl: u16,
) void {
    assert(body != invalid);
    assert(env < self.env.cells.items.len);
    if (insts.len > 0 or es.depth >= max_inline_depth) {
        es.ok = false;
        return;
    }
    const old_np = es.en_n_params;
    for (AstStore.get_slice(DefId, &self.env.store.def_ids, defs)) |did| {
        const d = self.env.def_of(did);
        if (d.is_recursive or d.body == invalid or self.env.def_params(did).len != 0 or
            !self.en_expr_unprimed(es, d.body, env, bl))
        {
            es.ok = false;
            return;
        }
        en_push_param(es, d.name);
    }
    es.depth += 1;
    en_push(es, .{ .kind = .pop_params, .bl = old_np });
    en_push(es, .{ .kind = .pop_depth });
    en_push(es, .{ .kind = .act, .node = body, .env = env, .bl = bl });
}

pub fn en_step_act(self: *Compiler, es: *EnState, w: EnWork) void {
    assert(w.node != invalid);
    assert(w.env < self.env.cells.items.len);
    switch (self.env.node(w.node)) {
        .label => |lb| {
            en_push(es, .{ .kind = .act, .node = lb.body, .env = w.env, .bl = w.bl });
        },
        .op => |o| self.en_step_op(es, w.node, o.kind, self.env.node_ids(o.args), w.env, w.bl),
        .if_expr => |ie| {
            if (!self.en_expr_unprimed(es, ie.cond, w.env, w.bl)) {
                es.ok = false;
                return;
            }
            en_push(es, .{ .kind = .merge_br, .saved_w = es.cur_w });
            en_push(es, .{ .kind = .act, .node = ie.else_br, .env = w.env, .bl = w.bl });
            en_push(es, .{ .kind = .save_br, .saved_w = es.cur_w });
            en_push(es, .{ .kind = .act, .node = ie.then_br, .env = w.env, .bl = w.bl });
            en_push(es, .{ .kind = .enter_br });
        },
        .let_in => |l| self.en_step_let(es, l.defs, l.insts, l.body, w.env, w.bl),
        .quant => |q| {
            if (q.is_forall) {
                if (!self.en_expr_unprimed(es, w.node, w.env, w.bl)) es.ok = false;
                return;
            }
            const old_np = es.en_n_params;
            for (AstStore.get_slice(ast.Bound, &self.env.store.bounds, q.bounds)) |b| {
                if (b.set_node == invalid or
                    !self.en_expr_unprimed(es, b.set_node, w.env, w.bl))
                {
                    es.ok = false;
                    return;
                }
                for (AstStore.get_slice(StrId, &self.env.store.str_ids, b.names)) |vn| {
                    en_push_param(es, vn);
                }
            }
            en_push(es, .{ .kind = .pop_params, .bl = old_np });
            en_push(es, .{ .kind = .act, .node = q.body, .env = w.env, .bl = w.bl });
        },
        .ident => |i| self.en_step_call(es, w.node, i.name, i.module_alias, &.{}, w.env, w.bl),
        .apply => |a| self.en_step_call(
            es,
            w.node,
            a.op_name,
            a.module_alias,
            self.env.node_ids(a.args),
            w.env,
            w.bl,
        ),
        else => if (!self.en_expr_unprimed(es, w.node, w.env, w.bl)) {
            es.ok = false;
        },
    }
}

pub fn step_compile_enabled_guard(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    assert(t.kind == .enabled_guard);
    assert(t.env < self.env.cells.items.len);
    switch (self.env.node(t.node)) {
        .op => |o| try self.compile_enabled_guard_op(ti, o.kind, self.env.node_ids(o.args)),
        .if_expr => |i| try self.compile_if(false, ti, i.cond, i.then_br, i.else_br),
        .quant => |q| {
            if (q.is_forall) {
                self.tasks.items[ti].kind = .expr;
                return;
            }
            try self.compile_quant(ti, false, q.bounds, q.body);
        },
        .label => |lb| self.tasks.items[ti].node = lb.body,
        .let_in => |l| try self.compile_let(ti, l.defs, l.insts, l.body, false),
        .ident => |i| {
            if (t.step == 0 and i.module_alias == invalid) {
                if (self.lookup_bind(i.name, t.bind_limit)) |lb| {
                    if (lb.kind == .thunk and self.inline_depth < max_inline_depth) {
                        self.inline_depth += 1;
                        _ = self.tasks.pop();
                        try self.push_task(.{ .kind = .pop_depth });
                        try self.push_at(.enabled_guard, lb.node, lb.env, false, lb.bind_base);
                        return;
                    }
                }
            }
            if (t.step == 0 and try self.try_inline_call(ti, false)) return;
            self.tasks.items[ti].kind = .expr;
        },
        .apply => {
            if (t.step == 0 and try self.try_inline_call(ti, false)) return;
            self.tasks.items[ti].kind = .expr;
        },
        else => self.tasks.items[ti].kind = .expr,
    }
}

pub fn compile_enabled_guard_op(
    self: *Compiler,
    ti: usize,
    kind: ast.OpKind,
    args: []const NodeId,
) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    assert(t.kind == .enabled_guard);
    assert(self.env.node(t.node) == .op);
    switch (kind) {
        .and_op, .conj_list => try self.compile_short_circuit(ti, args, true),
        .or_op, .disj_list => try self.compile_short_circuit(ti, args, false),
        .imp => try self.compile_implies(ti, args),
        .unchanged => try self.emit_const_and_pop(self.env.pool.mk_bool(true), t.node),
        .eq, .in_set, .subseteq => try self.compile_enabled_guard_assign(ti, kind, args),
        else => self.tasks.items[ti].kind = .expr,
    }
}

pub fn compile_enabled_guard_assign(
    self: *Compiler,
    ti: usize,
    kind: ast.OpKind,
    args: []const NodeId,
) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    assert(args.len == 2);
    const t = self.tasks.items[ti];
    if (t.step == 0) {
        if (self.as_primed_var_id(args[0], t.env, t.bind_limit) == null) {
            self.tasks.items[ti].kind = .expr;
            return;
        }
        if (kind == .eq and self.is_trivial_total_expr(args[1], t.env, t.bind_limit)) {
            try self.emit_const_and_pop(self.env.pool.mk_bool(true), t.node);
            return;
        }
        self.tasks.items[ti].aux1 = @intCast(self.code.items.len);
        try self.step_push(ti, 1, t, .{
            .kind = .expr,
            .node = args[1],
            .primed = false,
            .lazy = false,
        });
        return;
    }
    _ = self.tasks.pop();
    if (kind == .eq) {
        _ = try self.emit(.{ .op = .pop }, t.node);
        try self.dead_ranges.append(self.gpa, .{
            .start = t.aux1,
            .end = @intCast(self.code.items.len),
        });
        const ci = (try self.intern_const(self.env.pool.mk_bool(true))) orelse return;
        _ = try self.emit(.{ .op = .load_const, .a = ci }, t.node);
    } else if (kind == .in_set) {
        _ = try self.emit(.{ .op = .check_set, .flags = 2 }, t.node);
    } else {
        _ = try self.emit(.{ .op = .check_set }, t.node);
        _ = try self.emit(.{ .op = .pop }, t.node);
        const ci = (try self.intern_const(self.env.pool.mk_bool(true))) orelse return;
        _ = try self.emit(.{ .op = .load_const, .a = ci }, t.node);
    }
}

pub fn compile_action_guard(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    assert(t.kind == .action);
    assert(t.env < self.env.cells.items.len);
    if (t.step == 0) {
        try self.step_push(ti, 1, t, .{ .kind = .expr, .node = t.node, .primed = false });
        return;
    }
    _ = self.tasks.pop();
    _ = try self.emit(.{ .op = .guard_check }, t.node);
    assert(self.code.items.len == self.spans.items.len);
}

pub fn is_enabled_guard_node(self: *const Compiler, n: NodeId) bool {
    assert(n != invalid);
    assert(self.env.frozen);
    return switch (self.env.node(n)) {
        .op => |o| if (o.kind == .enabled)
            true
        else if (o.kind == .not_op) blk: {
            const a = self.env.node_ids(o.args);
            break :blk a.len == 1 and self.env.node(a[0]) == .op and
                self.env.node(a[0]).op.kind == .enabled;
        } else false,
        else => false,
    };
}

pub fn rhs_safe_for_enabled_elide(self: *const Compiler, root: NodeId) bool {
    assert(root != invalid);
    assert(self.env.frozen);
    var stk: [128]NodeId = undefined;
    var sp: usize = 1;
    stk[0] = root;
    var steps: u32 = 0;
    while (sp > 0 and steps < 96) : (steps += 1) {
        sp -= 1;
        const nid = stk[sp];
        switch (self.env.node(nid)) {
            .choose, .case_expr, .apply_expr, .subexpr, .temporal_quant => return false,
            .op => |o| {
                if (o.kind == .div_floor or o.kind == .mod_op or o.kind == .prime or
                    o.kind == .enabled or o.kind == .cdot) return false;
                if (!push_nodes_cap(&stk, &sp, self.env.node_ids(o.args))) return false;
            },
            else => {
                if (!push_expr_children_cap(self.env, &stk, &sp, nid)) return false;
            },
        }
    }
    return sp == 0;
}

pub fn trim_enabled_dead_tail(self: *Compiler, eff: []const NodeId, t: Task) []const NodeId {
    assert(self.in_enabled_def);
    assert(eff.len >= 2);
    assert(eff.len <= 16);
    assert(t.node != invalid);
    var bnames: [16]StrId = undefined;
    const nb = if (t.bind_limit != 0)
        (self.collect_pure_bind_names(t.bind_limit, &bnames) orelse return eff)
    else
        0;
    var writes: [16]u64 = @splat(0);
    var is_tail: [16]bool = @splat(false);
    var all_read_nxt: u64 = 0;
    for (eff, 0..) |a, i| {
        const mi = self.note_mask(MaskAnalyzer.analyze_with_bounds(
            self.env,
            a,
            t.env,
            true,
            bnames[0..nb],
        ));
        if (!mi.closed or !mi.pure_total) return eff;
        all_read_nxt |= mi.read_nxt;
        writes[i] = mi.write;
        const e = self.env.node(a);
        if (e == .op and e.op.kind == .unchanged) {
            is_tail[i] = true;
        } else if (e == .op and e.op.kind == .eq) {
            const ea = self.env.node_ids(e.op.args);
            if (ea.len == 2 and self.as_primed_var_id(ea[0], t.env, t.bind_limit) != null and
                self.rhs_safe_for_enabled_elide(ea[1]))
            {
                is_tail[i] = true;
            }
        }
    }
    if (all_read_nxt != 0) return eff;
    var cut = eff.len;
    while (cut > 0 and is_tail[cut - 1]) : (cut -= 1) {}
    if (cut == eff.len) return eff;
    var seen_w: u64 = 0;
    for (0..eff.len) |i| {
        if ((seen_w & writes[i]) != 0) return eff;
        seen_w |= writes[i];
    }
    return eff[0..cut];
}

pub fn is_simple_primed_assign(self: *Compiler, n: NodeId, env_id: u32, bind_limit: u16) bool {
    assert(n != invalid);
    assert(env_id < self.env.cells.items.len);
    const e = self.env.node(n);
    if (e != .op) return false;
    if (e.op.kind == .unchanged) return true;
    if (e.op.kind == .eq) {
        const args = self.env.node_ids(e.op.args);
        return args.len == 2 and self.as_primed_var_id(args[0], env_id, bind_limit) != null;
    }
    return false;
}

/// Stable insertion sort of `out[seg_s..seg_e]` by ascending `keys`; true when anything moved.
pub fn sort_seg_by_key(
    comptime cap: usize,
    out: *[cap]NodeId,
    keys: *[cap]u8,
    seg_s: usize,
    seg_e: usize,
) bool {
    assert(seg_s <= seg_e);
    assert(seg_e <= cap);
    assert(out.len == keys.len);
    if (seg_e - seg_s < 2) return false;
    var changed = false;
    var i = seg_s + 1;
    while (i < seg_e) : (i += 1) {
        const kv = out[i];
        const kk = keys[i];
        var j = i;
        while (j > seg_s and keys[j - 1] > kk) : (j -= 1) {
            out[j] = out[j - 1];
            keys[j] = keys[j - 1];
            changed = true;
        }
        out[j] = kv;
        keys[j] = kk;
    }
    return changed;
}

pub fn sort_key_segments(comptime n: usize, out: *[n]NodeId, keys: *[n]u8, len: usize) bool {
    assert(len >= 2);
    assert(len <= n);
    assert(n <= 16);
    var changed = false;
    var seg_s: usize = 0;
    for (0..len) |i| {
        if (keys[i] == 255) {
            if (sort_seg_by_key(n, out, keys, seg_s, i)) changed = true;
            seg_s = i + 1;
        }
    }
    if (sort_seg_by_key(n, out, keys, seg_s, len)) changed = true;
    return changed;
}

pub fn order_action_conj_args(
    self: *Compiler,
    args: []const NodeId,
    t: Task,
    out: *[16]NodeId,
) error{OutOfMemory}!bool {
    assert(args.len >= 2);
    assert(args.len <= 16);
    assert(t.node != invalid);
    var bnames: [16]StrId = undefined;
    const nb = if (t.bind_limit != 0)
        (self.collect_pure_bind_names(t.bind_limit, &bnames) orelse return false)
    else
        0;
    var keys: [16]u8 = undefined;
    for (args, 0..) |a, i| {
        out[i] = a;
        const mi = self.note_mask(MaskAnalyzer.analyze_with_bounds(
            self.env,
            a,
            t.env,
            true,
            bnames[0..nb],
        ));
        if (!mi.closed or !mi.pure_total or mi.has_partial or mi.has_arith) {
            keys[i] = 255;
        } else if (mi.write == 0 and mi.read_nxt == 0 and
            try self.expr_is_pure_guard(a, t.env, t.bind_limit))
        {
            const c = short_circuit_arg_cost(self.env, a, t.env);
            keys[i] = if (c <= 1) 0 else if (c <= 2) 1 else c;
        } else if (mi.write == 0 and mi.read_nxt == 0 and self.is_enabled_guard_node(a)) {
            keys[i] = 15;
        } else if (self.is_simple_primed_assign(a, t.env, t.bind_limit)) {
            keys[i] = 20;
        } else {
            keys[i] = 255;
        }
    }
    return sort_key_segments(16, out, &keys, args.len);
}

pub fn compile_action_op(
    self: *Compiler,
    ti: usize,
    kind: ast.OpKind,
    args: []const NodeId,
) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    assert(t.kind == .action);
    assert(self.env.node(t.node) == .op);
    switch (kind) {
        .and_op, .conj_list => {
            _ = self.tasks.pop();
            var ord_buf: [16]NodeId = undefined;
            var eff: []const NodeId = if (args.len >= 2 and args.len <= 16 and
                try self.order_action_conj_args(args, t, &ord_buf))
                ord_buf[0..args.len]
            else
                args;
            if (self.in_enabled_def and eff.len >= 2 and eff.len <= 16) {
                eff = self.trim_enabled_dead_tail(eff, t);
            }
            var k = eff.len;
            while (k > 0) {
                k -= 1;
                try self.push_child(t, .{ .kind = .action, .node = eff[k], .primed = false });
            }
        },
        .or_op, .disj_list => try self.compile_action_disj(ti, args),
        .imp => try self.compile_action_imp(ti, args[0], args[1]),
        .unchanged => {
            _ = self.tasks.pop();
            try self.emit_unchanged(args[0], t.env, t.bind_limit);
        },
        .eq, .in_set, .subseteq => try self.compile_action_assign(ti, kind, args),
        .box_act => try self.compile_action_box(ti, args[0], args[1]),
        .angle_act => try self.compile_action_angle(ti, args[0], args[1]),
        else => try self.compile_action_guard(ti),
    }
}
