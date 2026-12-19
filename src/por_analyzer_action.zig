//! `Analyzer` action-walk steps (conjunction, branch, `UNCHANGED`, primed writes, EXCEPT).

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const intern = @import("intern.zig");
const AstStore = ast.AstStore;
const NodeId = ast.NodeId;
const invalid = intern.invalid_id;

const por_domains = @import("por_domains.zig");
const por_types = @import("por_types.zig");

const max_inline_depth = por_types.max_inline_depth;
const soft_val = por_domains.soft_val;

pub fn step_unchanged(self: anytype, n: NodeId, env: u32) error{OutOfMemory}!void {
    assert(n != invalid);
    assert(env < self.env.cells.items.len);
    const e = self.env.node(n);
    if (e == .op and e.op.kind == .tuple) {
        const args = self.env.node_ids(e.op.args);
        var k = args.len;
        while (k > 0) {
            k -= 1;
            self.push(.{ .kind = .unchanged, .node = args[k], .env = env });
        }
        return;
    }
    if (e == .ident) {
        if (try self.resolve_var(e.ident.name, e.ident.module_alias, env)) |vi| {
            if (self.touch_nxt_var(vi)) {
                self.mark_var_full_rw(vi);
            } else {
                self.conj_unchanged |= @as(u64, 1) << @intCast(vi);
            }
            return;
        }
    }
    if ((e == .ident or e == .apply) and self.depth < max_inline_depth and self.bsp == 0) {
        const exp = self.env.expand_goal(n, env) catch {
            self.closed = false;
            return;
        };
        if (exp) |ex| {
            self.depth += 1;
            self.push(.{ .kind = .pop_depth });
            self.push(.{ .kind = .unchanged, .node = ex.node, .env = ex.env });
            return;
        }
    }
    self.push(.{ .kind = .expr, .node = n, .env = env, .primed = false });
    self.push(.{ .kind = .expr, .node = n, .env = env, .primed = true });
}

pub fn step_action(self: anytype, n: NodeId, env: u32) error{OutOfMemory}!void {
    assert(n != invalid);
    assert(env < self.env.cells.items.len);
    switch (self.env.node(n)) {
        .op => |o| try self.step_action_op(n, o.kind, self.env.node_ids(o.args), env),
        .if_expr => |i| {
            if (!self.begin_branch()) return;
            self.push(.{ .kind = .action, .node = i.else_br, .env = env });
            self.push(.{ .kind = .branch_next });
            self.push(.{ .kind = .action, .node = i.then_br, .env = env });
            self.push(.{ .kind = .expr, .node = i.cond, .env = env, .primed = false });
        },
        .case_expr => |c| self.step_action_case(c, env),
        .label => |lb| self.push(.{ .kind = .action, .node = lb.body, .env = env }),
        .let_in => |l| self.step_let(l.defs, l.insts, l.body, env, true, false),
        .quant => |q| self.step_quant(q.bounds, q.body, env, !q.is_forall, false),
        .ident, .apply => {
            if (self.try_expand_call(n, env, true)) return;
            self.push(.{ .kind = .expr, .node = n, .env = env, .primed = false });
        },
        else => {
            self.closed = false;
            self.push(.{ .kind = .expr, .node = n, .env = env, .primed = false });
        },
    }
}

pub fn step_action_case(self: anytype, c: anytype, env: u32) void {
    assert(env < self.env.cells.items.len);
    const arms = AstStore.get_slice(ast.CaseArm, &self.env.store.case_arms, c.arms);
    assert(arms.len <= std.math.maxInt(u32));
    if (!self.begin_branch()) return;
    var has_branch = false;
    if (c.other != invalid) {
        self.push(.{ .kind = .action, .node = c.other, .env = env });
        has_branch = true;
    } else {
        self.has_fallible_op = true;
    }
    var k = arms.len;
    while (k > 0) {
        k -= 1;
        if (has_branch) self.push(.{ .kind = .branch_next });
        self.push(.{ .kind = .action, .node = arms[k].body, .env = env });
        self.push(.{ .kind = .expr, .node = arms[k].guard, .env = env, .primed = false });
        has_branch = true;
    }
}

pub fn step_action_op(
    self: anytype,
    n: NodeId,
    kind: ast.OpKind,
    args: []const NodeId,
    env: u32,
) error{OutOfMemory}!void {
    assert(n != invalid);
    assert(env < self.env.cells.items.len);
    switch (kind) {
        .and_op, .conj_list => {
            var k = args.len;
            while (k > 0) {
                k -= 1;
                self.push(.{ .kind = .action, .node = args[k], .env = env });
            }
        },
        .or_op, .disj_list => {
            if (args.len == 0) return;
            if (!self.begin_branch()) return;
            var k = args.len;
            while (k > 0) {
                k -= 1;
                if (k + 1 < args.len) self.push(.{ .kind = .branch_next });
                self.push(.{ .kind = .action, .node = args[k], .env = env });
            }
        },
        .imp => {
            self.has_fallible_op = true;
            self.push(.{ .kind = .action, .node = args[1], .env = env });
            self.push(.{ .kind = .expr, .node = args[0], .env = env, .primed = false });
        },
        .unchanged => self.push(.{ .kind = .unchanged, .node = args[0], .env = env }),
        .box_act, .angle_act => {
            self.push(.{ .kind = .expr, .node = args[1], .env = env, .primed = false });
            self.push(.{ .kind = .expr, .node = args[1], .env = env, .primed = true });
            self.push(.{ .kind = .action, .node = args[0], .env = env });
        },
        .enabled => {
            self.has_enabled = true;
            self.closed = false;
        },
        .eq => try self.step_action_eq(n, args, env),
        .in_set, .subseteq => {
            if (try self.as_primed_var(args[0], env)) |vi| {
                if (self.touch_nxt_var(vi)) {
                    self.mark_var_full_rw(vi);
                } else {
                    self.mark_var_write(vi);
                }
                self.push(.{ .kind = .expr, .node = args[1], .env = env, .primed = false });
                return;
            }
            self.push(.{ .kind = .expr, .node = n, .env = env, .primed = false });
        },
        else => self.push(.{ .kind = .expr, .node = n, .env = env, .primed = false }),
    }
}

pub fn step_action_eq(
    self: anytype,
    n: NodeId,
    args: []const NodeId,
    env: u32,
) error{OutOfMemory}!void {
    assert(n != invalid);
    assert(args.len == 2);
    const vi = (try self.as_primed_var(args[0], env)) orelse {
        self.push(.{ .kind = .expr, .node = n, .env = env, .primed = false });
        return;
    };
    const rhs = self.env.node(args[1]);
    if (rhs == .ident) {
        if (try self.resolve_var(rhs.ident.name, rhs.ident.module_alias, env)) |rvi| {
            if (rvi == vi) {
                if (self.touch_nxt_var(vi)) {
                    self.mark_var_full_rw(vi);
                } else {
                    self.conj_unchanged |= @as(u64, 1) << @intCast(vi);
                }
                return;
            }
        }
    }
    const overlap = self.touch_nxt_var(vi);
    if (overlap) {
        self.mark_var_full_rw(vi);
        self.push(.{ .kind = .expr, .node = args[1], .env = env, .primed = false });
        return;
    }
    if (rhs == .except) {
        const base = self.env.node(rhs.except.base);
        if (base == .ident) {
            if (try self.resolve_var(base.ident.name, base.ident.module_alias, env)) |bvi| {
                if (bvi == vi) {
                    try self.step_var_except_write(vi, rhs.except.updates, env);
                    return;
                }
            }
        }
    }
    self.mark_var_write(vi);
    self.push(.{ .kind = .expr, .node = args[1], .env = env, .primed = false });
}

pub fn step_var_except_write(
    self: anytype,
    vi: u32,
    updates_r: ast.RangeSlice,
    env: u32,
) error{OutOfMemory}!void {
    assert(vi < self.slots.n_vars);
    assert(env < self.env.cells.items.len);
    const ups = AstStore.get_slice(ast.ExceptUpdate, &self.env.store.except_updates, updates_r);
    if (ups.len == 0) {
        self.mark_var_full_rw(vi);
        return;
    }
    for (ups) |up| {
        self.push(.{ .kind = .expr, .node = up.value, .env = env, .primed = false });
        const path = AstStore.get_slice(
            ast.ExceptPathElem,
            &self.env.store.except_paths,
            up.path,
        );
        if (path.len == 0) {
            self.mark_var_full_rw(vi);
            continue;
        }
        try self.record_except_head(vi, path[0], env);
        for (path[1..]) |pe| {
            if (!pe.is_field) {
                self.push(.{ .kind = .expr, .node = pe.key_node, .env = env, .primed = false });
            }
        }
    }
}

pub fn record_except_head(
    self: anytype,
    vi: u32,
    pe0: ast.ExceptPathElem,
    env: u32,
) error{OutOfMemory}!void {
    assert(vi < self.slots.n_vars);
    assert(env < self.env.cells.items.len);
    const kval = if (pe0.is_field)
        try soft_val(&self.env.pool, self.env.pool.mk_str(pe0.field_name))
    else
        try self.eval_const_key(pe0.key_node, env);
    if (kval) |kv| {
        if (self.discover_only) {
            self.slots.register_key(&self.env.pool, vi, kv);
        } else {
            const mask = self.slots.key_mask(&self.env.pool, vi, kv);
            self.write |= mask;
            self.read_cur |= mask;
        }
        return;
    }
    self.mark_var_full_rw(vi);
    if (!pe0.is_field) {
        self.push(.{ .kind = .expr, .node = pe0.key_node, .env = env, .primed = false });
    }
}

pub fn try_expand_call(self: anytype, n: NodeId, env: u32, is_action: bool) bool {
    assert(n != invalid);
    assert(env < self.env.cells.items.len);
    if (self.bsp > 0) return false;
    if (self.depth >= max_inline_depth) {
        self.closed = false;
        return true;
    }
    const name, const alias, const args_r = switch (self.env.node(n)) {
        .ident => |i| .{ i.name, i.module_alias, ast.RangeSlice{} },
        .apply => |a| .{ a.op_name, a.module_alias, a.args },
        else => return false,
    };
    const args = self.env.node_ids(args_r);
    const res = self.env.resolve_ref(name, alias, env, args) catch {
        self.closed = false;
        return true;
    };
    if (res.kind == .builtin) return false;
    if (res.kind == .sym and res.sym.kind == .def) {
        const d = res.sym.id;
        if (self.env.def_of(d).is_recursive or self.env.def_impure.items[d]) {
            self.closed = false;
            return true;
        }
    }
    const exp = self.env.expand_goal(n, env) catch {
        self.closed = false;
        return true;
    };
    if (exp) |ex| {
        if (ex.def != invalid and
            (self.env.def_of(ex.def).is_recursive or self.env.def_impure.items[ex.def]))
        {
            self.closed = false;
            return true;
        }
        self.depth += 1;
        self.push(.{ .kind = .pop_depth });
        self.push(.{
            .kind = if (is_action) .action else .expr,
            .node = ex.node,
            .env = ex.env,
            .primed = false,
        });
        return true;
    }
    return false;
}
