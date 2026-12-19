//! `Analyzer` expression-walk steps (references, applications, LET, definition inlining).

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const ast_kids = @import("ast_kids.zig");
const eval = @import("eval.zig");
const intern = @import("intern.zig");
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");
const AstStore = ast.AstStore;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const StrId = intern.StrId;
const ValueId = value.ValueId;
const ModelEnv = eval.ModelEnv;
const invalid = intern.invalid_id;
const none = value.none;

const por_domains = @import("por_domains.zig");
const por_types = @import("por_types.zig");

const eval_const_set = por_domains.eval_const_set;
const eval_fcn_const_domain = por_domains.eval_fcn_const_domain;
const is_set_subset = por_domains.is_set_subset;
const max_inline_depth = por_types.max_inline_depth;
const node_mentions_any_name = por_domains.node_mentions_any_name;
const set_contains_val = por_domains.set_contains_val;

pub fn step_expr(self: anytype, n: NodeId, env: u32, primed: bool) error{OutOfMemory}!void {
    assert(n != invalid);
    assert(env < self.env.cells.items.len);
    switch (self.env.node(n)) {
        .bool_lit, .int_lit, .str_lit, .at_val => {},
        .ident => |i| {
            if (!primed and self.try_expand_call(n, env, false)) return;
            self.step_ref(i.name, i.module_alias, &.{}, env, primed);
        },
        .apply => |a| {
            if (!primed and self.try_expand_call(n, env, false)) return;
            self.step_ref(a.op_name, a.module_alias, self.env.node_ids(a.args), env, primed);
        },
        .op => |o| self.step_expr_op(o.kind, self.env.node_ids(o.args), env, primed),
        .fcn_apply => |fa| {
            try self.step_fcn_apply(fa.fcn, self.env.node_ids(fa.args), env, primed);
        },
        .field_access => |fa| try self.step_field_access(fa.rec, fa.field, env, primed),
        .if_expr => |i| {
            self.push(.{ .kind = .expr, .node = i.else_br, .env = env, .primed = primed });
            self.push(.{ .kind = .expr, .node = i.then_br, .env = env, .primed = primed });
            self.push(.{ .kind = .expr, .node = i.cond, .env = env, .primed = primed });
        },
        .case_expr => |c| {
            if (c.other != invalid) {
                self.push(.{ .kind = .expr, .node = c.other, .env = env, .primed = primed });
            } else {
                self.has_fallible_op = true;
            }
            const arms = AstStore.get_slice(ast.CaseArm, &self.env.store.case_arms, c.arms);
            for (arms) |arm| {
                self.push(.{ .kind = .expr, .node = arm.body, .env = env, .primed = primed });
                self.push(.{ .kind = .expr, .node = arm.guard, .env = env, .primed = primed });
            }
        },
        .let_in => |l| self.step_let(l.defs, l.insts, l.body, env, false, primed),
        .quant => |q| self.step_quant(q.bounds, q.body, env, false, primed),
        .choose => |c| {
            self.has_fallible_op = true;
            self.step_single_bound(c.bound, c.body, env, primed);
        },
        .set_filter => |sf| self.step_single_bound(sf.bound, sf.pred, env, primed),
        .set_map => |sm| self.step_quant(sm.bounds, sm.elem, env, false, primed),
        .fcn_def => |fd| {
            if (fd.rec_name != invalid) self.closed = false;
            self.step_quant(fd.bounds, fd.body, env, false, primed);
        },
        .record, .record_set => |r| {
            const fds = AstStore.get_slice(ast.FieldNode, &self.env.store.field_nodes, r);
            for (fds) |fd| {
                self.push(.{ .kind = .expr, .node = fd.node, .env = env, .primed = primed });
            }
        },
        .except => |ex| self.step_except(ex.base, ex.updates, env, primed),
        .label => |lb| self.push(
            .{ .kind = .expr, .node = lb.body, .env = env, .primed = primed },
        ),
        .apply_expr, .lambda, .subexpr, .temporal_quant => self.closed = false,
    }
}

const Oom = error{OutOfMemory};

pub fn is_key_in_var_domain(self: anytype, arg: NodeId, env: u32, key_set: ValueId) Oom!bool {
    assert(arg != invalid);
    assert(key_set != none);
    if (try self.eval_const_key(arg, env)) |kv| {
        return set_contains_val(&self.env.pool, key_set, kv);
    }
    const bdom = self.bound_arg_domain(arg, env);
    if (bdom != none) return try is_set_subset(&self.env.pool, bdom, key_set);
    return false;
}

pub fn is_fcn_apply_total(
    self: anytype,
    fcn: NodeId,
    args: []const NodeId,
    env: u32,
) error{OutOfMemory}!bool {
    assert(fcn != invalid);
    assert(env < self.env.cells.items.len);
    if (args.len != 1) return false;
    const fn_expr = self.env.node(fcn);
    if (fn_expr == .ident) {
        if (try self.resolve_var(fn_expr.ident.name, fn_expr.ident.module_alias, env)) |vi| {
            const vd = self.var_domains[vi];
            if (vd.kind != .fcn_set or vd.keys == none) return false;
            return self.is_key_in_var_domain(args[0], env, vd.keys);
        }
        if (fn_expr.ident.module_alias == invalid and self.is_bound(fn_expr.ident.name)) {
            return false;
        }
    } else if (self.expr_uses_bound(fcn)) {
        return false;
    }
    const cdom = (try eval_fcn_const_domain(self.env, fcn, env)) orelse return false;
    if (cdom.kind != .fcn_set or cdom.keys == none) return false;
    return self.is_key_in_var_domain(args[0], env, cdom.keys);
}

pub fn is_field_access_total(
    self: anytype,
    rec: NodeId,
    field: StrId,
    env: u32,
) error{OutOfMemory}!bool {
    assert(rec != invalid);
    assert(field != invalid);
    const kv = self.env.pool.mk_str(field) catch |e|
        return if (e == error.OutOfMemory) error.OutOfMemory else false;
    const rec_expr = self.env.node(rec);
    if (rec_expr == .ident) {
        if (try self.resolve_var(rec_expr.ident.name, rec_expr.ident.module_alias, env)) |vi| {
            const vd = self.var_domains[vi];
            if (vd.kind != .rec_fields or vd.keys == none) return false;
            return set_contains_val(&self.env.pool, vd.keys, kv);
        }
        if (rec_expr.ident.module_alias == invalid and self.is_bound(rec_expr.ident.name)) {
            return false;
        }
    } else if (self.expr_uses_bound(rec)) {
        return false;
    }
    const cdom = (try eval_fcn_const_domain(self.env, rec, env)) orelse return false;
    if (cdom.kind != .rec_fields or cdom.keys == none) return false;
    return set_contains_val(&self.env.pool, cdom.keys, kv);
}

pub fn step_fcn_apply(
    self: anytype,
    fcn: NodeId,
    args: []const NodeId,
    env: u32,
    primed: bool,
) error{OutOfMemory}!void {
    assert(fcn != invalid);
    assert(env < self.env.cells.items.len);
    if (!try self.is_fcn_apply_total(fcn, args, env)) self.has_fallible_op = true;
    if (args.len == 1 and try self.step_var_key_read(fcn, args[0], env, primed)) return;
    self.push(.{ .kind = .expr, .node = fcn, .env = env, .primed = primed });
    for (args) |arg| self.push(.{ .kind = .expr, .node = arg, .env = env, .primed = primed });
}

/// Records a read of `fcn[arg]` when `fcn` resolves to a state variable; returns `false` when
/// `fcn` is not a plain variable reference so the caller walks it generically.
pub fn step_var_key_read(
    self: anytype,
    fcn: NodeId,
    arg: NodeId,
    env: u32,
    primed: bool,
) Oom!bool {
    assert(fcn != invalid);
    assert(env < self.env.cells.items.len);
    const fn_expr = self.env.node(fcn);
    if (fn_expr != .ident) return false;
    const rv = try self.resolve_var(fn_expr.ident.name, fn_expr.ident.module_alias, env);
    const vi = rv orelse return false;
    if (try self.eval_const_key(arg, env)) |kv| {
        self.read_key_slot(vi, kv, primed);
        return true;
    }
    self.mark_var_read(vi, primed);
    self.push(.{ .kind = .expr, .node = arg, .env = env, .primed = primed });
    return true;
}

pub fn step_field_access(
    self: anytype,
    rec: NodeId,
    field: StrId,
    env: u32,
    primed: bool,
) error{OutOfMemory}!void {
    assert(rec != invalid);
    assert(field != invalid);
    if (!try self.is_field_access_total(rec, field, env)) self.has_fallible_op = true;
    const rec_expr = self.env.node(rec);
    if (rec_expr == .ident) {
        if (try self.resolve_var(rec_expr.ident.name, rec_expr.ident.module_alias, env)) |vi| {
            const kv = self.env.pool.mk_str(field) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => {
                    self.mark_var_read(vi, primed);
                    return;
                },
            };
            self.read_key_slot(vi, kv, primed);
            return;
        }
    }
    self.push(.{ .kind = .expr, .node = rec, .env = env, .primed = primed });
}

pub fn step_expr_op(
    self: anytype,
    kind: ast.OpKind,
    args: []const NodeId,
    env: u32,
    primed: bool,
) void {
    assert(env < self.env.cells.items.len);
    assert(args.len <= std.math.maxInt(u32));
    if (kind == .prime) {
        if (primed) self.closed = false;
        self.push(.{ .kind = .expr, .node = args[0], .env = env, .primed = true });
        return;
    }
    if (kind == .enabled) {
        self.has_enabled = true;
        self.closed = false;
        return;
    }
    if (kind == .unchanged) {
        self.push(.{ .kind = .expr, .node = args[0], .env = env, .primed = false });
        self.push(.{ .kind = .expr, .node = args[0], .env = env, .primed = true });
        return;
    }
    switch (kind) {
        .div_floor, .div_real, .mod_op, .pow_op => self.has_fallible_op = true,
        else => {},
    }
    for (args) |arg| self.push(.{ .kind = .expr, .node = arg, .env = env, .primed = primed });
}

pub fn step_let(
    self: anytype,
    defs_r: ast.RangeSlice,
    insts_r: ast.RangeSlice,
    body: NodeId,
    env: u32,
    is_action: bool,
    primed: bool,
) void {
    assert(body != invalid);
    assert(env < self.env.cells.items.len);
    if (insts_r.len > 0) {
        self.closed = false;
        return;
    }
    const dids = AstStore.get_slice(DefId, &self.env.store.def_ids, defs_r);
    var names_buf: [32]StrId = undefined;
    if (dids.len > names_buf.len) {
        self.closed = false;
        return;
    }
    for (dids, 0..) |did, k| {
        const d = self.env.def_of(did);
        names_buf[k] = d.name;
        if (d.is_recursive or d.params.len > 0) self.closed = false;
    }
    if (!self.push_bound_names(names_buf[0..dids.len], true)) return;
    self.push(.{
        .kind = if (is_action) .action else .expr,
        .node = body,
        .env = env,
        .primed = primed,
    });
    for (dids) |did| {
        const d = self.env.def_of(did);
        if (d.body != invalid) {
            self.push(.{ .kind = .expr, .node = d.body, .env = env, .primed = primed });
        }
    }
}

pub fn bound_dom_for_node(
    self: anytype,
    b: ast.Bound,
    env: u32,
    prior_names: []const StrId,
) ValueId {
    assert(env < self.env.cells.items.len);
    assert(self.bsp <= self.bound.len);
    if (b.is_tuple or b.set_node == invalid or self.expr_uses_bound(b.set_node)) return none;
    if (node_mentions_any_name(self.env, b.set_node, prior_names)) return none;
    const set_v = eval_const_set(self.env, b.set_node, env) catch {
        self.oom_pending = true;
        return none;
    };
    return set_v orelse none;
}

pub fn step_ref(
    self: anytype,
    name: StrId,
    alias: StrId,
    args: []const NodeId,
    env: u32,
    primed: bool,
) void {
    assert(name != invalid);
    assert(env < self.env.cells.items.len);
    for (args) |arg| self.push(.{ .kind = .expr, .node = arg, .env = env, .primed = primed });
    if (alias == invalid) {
        if (self.bound_thunk(name)) |is_thunk| {
            if (primed and is_thunk) self.closed = false;
            return;
        }
    }
    const res = self.env.resolve_ref(name, alias, env, args) catch |err| {
        if (err == error.OutOfMemory) self.oom_pending = true;
        self.closed = false;
        return;
    };
    switch (res.kind) {
        .local => {
            const cell = self.env.cells.items[res.cell];
            if (cell.kind == .val) return;
            if (cell.kind == .thunk and self.depth < max_inline_depth) {
                self.depth += 1;
                self.push(.{ .kind = .pop_depth });
                self.push(.{ .kind = .expr, .node = cell.a, .env = cell.b, .primed = primed });
                return;
            }
            self.closed = false;
        },
        .value => {},
        .builtin => {
            const info = stdlib.table[res.builtin].info;
            if (info.kind == .impure or info.kind == .higher_order) self.closed = false;
            if (info.kind != .constant) self.has_fallible_op = true;
        },
        .expr => {
            if (self.depth >= max_inline_depth) {
                self.closed = false;
                return;
            }
            self.depth += 1;
            self.push(.{ .kind = .pop_depth });
            self.push(.{ .kind = .expr, .node = res.node, .env = res.env, .primed = primed });
        },
        .sym => self.step_sym(res, env, primed),
        else => self.closed = false,
    }
}

pub fn step_sym(self: anytype, res: ModelEnv.Res, env: u32, primed: bool) void {
    assert(res.kind == .sym);
    assert(env < self.env.cells.items.len);
    switch (res.sym.kind) {
        .variable => {
            if (self.env.var_index.get(res.name)) |vi| {
                self.mark_var_read(vi, primed);
            } else self.closed = false;
        },
        .constant => {
            if (self.env.const_vals.get(res.name)) |ov| {
                if (ov.val != none) return;
                if (ov.table_len > 0) {
                    self.closed = false;
                    return;
                }
                if (ov.builtin != invalid) {
                    const info = stdlib.table[ov.builtin].info;
                    if (info.kind == .impure or info.kind == .higher_order) self.closed = false;
                    if (info.kind != .constant) self.has_fallible_op = true;
                    return;
                }
                if (ov.def != invalid) {
                    self.step_def_sym(ov.def, self.env.over_scope(ov), primed);
                    return;
                }
                self.closed = false;
            }
        },
        .def => self.step_def_sym(res.sym.id, res.scope, primed),
        else => self.closed = false,
    }
}

pub fn step_def_sym(self: anytype, d: DefId, scope: u32, primed: bool) void {
    assert(d < self.env.store.defs.items.len);
    assert(scope < self.env.scopes.items.len);
    var target_d = d;
    var target_scope = scope;
    var hops: u8 = 0;
    while (hops < 16) : (hops += 1) {
        if (self.env.def_impure.items[target_d]) {
            self.closed = false;
            return;
        }
        const ov = self.env.def_over.get(target_d) orelse break;
        if (ov.val != none) return;
        if (ov.table_len > 0) {
            self.closed = false;
            return;
        }
        if (ov.builtin != invalid) {
            const info = stdlib.table[ov.builtin].info;
            if (info.kind == .impure or info.kind == .higher_order) self.closed = false;
            if (info.kind != .constant) self.has_fallible_op = true;
            return;
        }
        if (ov.def == invalid) {
            self.closed = false;
            return;
        }
        target_d = ov.def;
        target_scope = self.env.over_scope(ov);
    } else {
        self.closed = false;
        return;
    }
    if (self.depth >= max_inline_depth or self.env.def_of(target_d).is_recursive) {
        self.closed = false;
        return;
    }
    const def = self.env.def_of(target_d);
    if (def.body == invalid) {
        self.closed = false;
        return;
    }
    const prms = self.env.def_params(target_d);
    var pnames: [16]StrId = undefined;
    if (prms.len > pnames.len) {
        self.closed = false;
        return;
    }
    for (prms, 0..) |p, k| {
        if (p.arity != 0) {
            self.closed = false;
            return;
        }
        pnames[k] = p.name;
    }
    self.depth += 1;
    self.push(.{ .kind = .pop_depth });
    if (prms.len > 0 and !self.push_bound_names(pnames[0..prms.len], true)) return;
    const denv = self.env.scopes.items[target_scope].root;
    self.push(.{ .kind = .expr, .node = def.body, .env = denv, .primed = primed });
}

pub fn eval_const_key(self: anytype, root: NodeId, root_env: u32) Oom!?ValueId {
    assert(root != invalid);
    assert(root_env < self.env.cells.items.len);
    var node = root;
    var cur_env = root_env;
    var hops: u8 = 0;
    while (hops < 8) : (hops += 1) {
        const e = self.env.node(node);
        if (e != .ident or e.ident.module_alias != invalid) break;
        if (self.is_bound(e.ident.name)) return null;
        const rr = self.env.resolve_ref(e.ident.name, invalid, cur_env, &.{});
        const res = rr catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return null,
        };
        if (res.kind == .local) {
            const cell = self.env.cells.items[res.cell];
            if (cell.kind == .val) return cell.a;
            if (cell.kind == .thunk) {
                node = cell.a;
                cur_env = cell.b;
                continue;
            }
            return null;
        }
        break;
    }
    if (self.expr_uses_bound(node)) return null;
    return try self.env.eval_const_simple(node, cur_env);
}

pub fn expr_uses_bound(self: anytype, root: NodeId) bool {
    assert(root != invalid);
    assert(self.bsp <= self.bound.len);
    if (self.bsp == 0) return false;
    var stack: [32]NodeId = undefined;
    var sp: usize = 1;
    stack[0] = root;
    var steps: u32 = 0;
    while (sp > 0 and steps < 64) : (steps += 1) {
        sp -= 1;
        const cur = stack[sp];
        switch (self.env.node(cur)) {
            .bool_lit, .int_lit, .str_lit => {},
            .ident => |id| if (id.module_alias == invalid and self.is_bound(id.name)) {
                return true;
            },
            .op => ast_kids.push_children_slice(self.env.store, cur, .{}, &stack, &sp) catch {
                return true;
            },
            else => return true,
        }
    }
    return sp > 0;
}
