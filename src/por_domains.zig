//! Constant-domain evaluation and Init-time variable domain inference for POR.

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const ast_kids = @import("ast_kids.zig");
const eval = @import("eval.zig");
const intern = @import("intern.zig");
const value = @import("value.zig");
const AstStore = ast.AstStore;
const NodeId = ast.NodeId;
const StrId = intern.StrId;
const ValueId = value.ValueId;
const ModelEnv = eval.ModelEnv;
const invalid = intern.invalid_id;
const none = value.none;

const por_types = @import("por_types.zig");

const VarDomain = por_types.VarDomain;
const empty_var_domains = por_types.empty_var_domains;
const max_inline_depth = por_types.max_inline_depth;
const max_por_vars = por_types.max_por_vars;

pub fn node_mentions_any_name(env: *const ModelEnv, root: NodeId, names: []const StrId) bool {
    assert(root != invalid);
    assert(names.len <= 32);
    if (names.len == 0) return false;
    var stack: [32]NodeId = undefined;
    var sp: usize = 1;
    stack[0] = root;
    var steps: u32 = 0;
    while (sp > 0 and steps < 64) : (steps += 1) {
        sp -= 1;
        const cur = stack[sp];
        switch (env.node(cur)) {
            .bool_lit, .int_lit, .str_lit => {},
            .ident => |id| {
                if (id.module_alias == invalid) {
                    for (names) |nm| if (id.name == nm) return true;
                }
            },
            .op => ast_kids.push_children_slice(env.store, cur, .{}, &stack, &sp) catch {
                return true;
            },
            else => return true,
        }
    }
    return sp > 0;
}

fn interval_bounds(e: value.Entry) struct { lo: i64, hi: i64 } {
    assert(e.tag == .interval);
    assert(e.i <= std.math.maxInt(i64));
    const hb: u64 = @as(u64, e.a) | (@as(u64, e.b) << 32);
    return .{ .lo = e.i, .hi = @bitCast(hb) };
}

/// Maps an evaluator result to `null` on `EvalFailed`; `OutOfMemory` always propagates.
pub fn soft_val(pool: *const value.ValuePool, r: value.Error!ValueId) error{OutOfMemory}!?ValueId {
    assert(pool.consistent());
    const v = r catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return null,
    };
    assert(v != none);
    return v;
}

/// `expand_goal` that maps `EvalFailed` to `null`; `OutOfMemory` always propagates.
pub fn expand_goal_soft(
    env: *ModelEnv,
    n: NodeId,
    env_id: u32,
) error{OutOfMemory}!?ModelEnv.Expansion {
    assert(n != invalid);
    assert(env_id < env.cells.items.len);
    return env.expand_goal(n, env_id) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return null,
    };
}

pub fn eval_const_set(env: *ModelEnv, root: NodeId, root_env: u32) error{OutOfMemory}!?ValueId {
    assert(root != invalid);
    assert(root_env < env.cells.items.len);
    const err_len = env.pool.err_msg.items.len;
    defer env.pool.restore_err_len(err_len);
    var cur = root;
    var ce = root_env;
    var hop: u8 = 0;
    while (hop < max_inline_depth) : (hop += 1) {
        if (try env.eval_const_simple(cur, ce)) |v| {
            return if (env.pool.is_set(v) and env.pool.get(v).fin) v else null;
        }
        const e = env.node(cur);
        if (e == .op and e.op.kind == .set_enum) {
            const args = env.node_ids(e.op.args);
            if (args.len > 64) return null;
            var vals: [64]ValueId = undefined;
            for (args, 0..) |arg, idx| {
                vals[idx] = (try env.eval_const_simple(arg, ce)) orelse return null;
            }
            return try soft_val(&env.pool, env.pool.mk_set(vals[0..args.len]));
        }
        const ex = (try expand_goal_soft(env, cur, ce)) orelse return null;
        cur = ex.node;
        ce = ex.env;
    }
    return null;
}

fn record_fields_domain(
    env: *ModelEnv,
    fields_r: ast.RangeSlice,
) error{OutOfMemory}!?VarDomain {
    assert(env.frozen);
    assert(env.pool.consistent());
    const fds = AstStore.get_slice(ast.FieldNode, &env.store.field_nodes, fields_r);
    if (fds.len == 0 or fds.len > 64) return null;
    var strs: [64]ValueId = undefined;
    for (fds, 0..) |fd, i| {
        strs[i] = (try soft_val(&env.pool, env.pool.mk_str(fd.name))) orelse return null;
    }
    const set_v = (try soft_val(&env.pool, env.pool.mk_set(strs[0..fds.len]))) orelse return null;
    return .{ .kind = .rec_fields, .keys = set_v };
}

pub fn eval_fcn_const_domain(
    env: *ModelEnv,
    root: NodeId,
    root_env: u32,
) error{OutOfMemory}!?VarDomain {
    assert(root != invalid);
    assert(root_env < env.cells.items.len);
    const err_len = env.pool.err_msg.items.len;
    defer env.pool.restore_err_len(err_len);
    var cur = root;
    var ce = root_env;
    var hop: u8 = 0;
    while (hop < max_inline_depth) : (hop += 1) {
        switch (env.node(cur)) {
            .op => |o| if (o.kind == .tuple) {
                const args = env.node_ids(o.args);
                if (args.len == 0) return .{ .kind = .fcn_set, .keys = env.pool.empty_set };
                const ivr = env.pool.mk_interval(1, @intCast(args.len));
                const iv = (try soft_val(&env.pool, ivr)) orelse return null;
                return .{ .kind = .fcn_set, .keys = iv };
            },
            .fcn_def => |fd| {
                const bs = AstStore.get_slice(ast.Bound, &env.store.bounds, fd.bounds);
                if (bs.len != 1 or bs[0].is_tuple or bs[0].set_node == invalid) return null;
                const d = (try eval_const_set(env, bs[0].set_node, ce)) orelse return null;
                return .{ .kind = .fcn_set, .keys = d };
            },
            .record => |r| return try record_fields_domain(env, r),
            .ident, .apply => {
                if (try env.eval_const_simple(cur, ce)) |v| {
                    const tag = env.pool.tag(v);
                    if (tag == .tuple or tag == .fcn or tag == .record) {
                        const dv = (try soft_val(&env.pool, env.pool.domain(v))) orelse
                            return null;
                        return .{
                            .kind = if (tag == .record) .rec_fields else .fcn_set,
                            .keys = dv,
                        };
                    }
                    return null;
                }
                const ex = (try expand_goal_soft(env, cur, ce)) orelse return null;
                cur = ex.node;
                ce = ex.env;
                continue;
            },
            else => return null,
        }
        return null;
    }
    return null;
}

pub fn set_contains_val(
    pool: *value.ValuePool,
    set_v: ValueId,
    val: ValueId,
) error{OutOfMemory}!bool {
    assert(set_v != none);
    assert(val != none);
    const err_len = pool.err_msg.items.len;
    defer pool.restore_err_len(err_len);
    return pool.contains(set_v, val) catch |e|
        if (e == error.OutOfMemory) return error.OutOfMemory else false;
}

pub fn is_set_subset(
    pool: *value.ValuePool,
    sub_v: ValueId,
    sup_v: ValueId,
) error{OutOfMemory}!bool {
    assert(sub_v != none);
    assert(sup_v != none);
    if (sub_v == sup_v) return true;
    const err_len = pool.err_msg.items.len;
    defer pool.restore_err_len(err_len);
    const sub_e = pool.get(sub_v);
    const sup_e = pool.get(sup_v);
    if (sub_e.tag == .interval) {
        const sb = interval_bounds(sub_e);
        if (sb.hi < sb.lo) return true;
        if (sup_e.tag == .interval) {
            const pb = interval_bounds(sup_e);
            return sb.lo >= pb.lo and sb.hi <= pb.hi;
        }
    }
    if (!pool.is_set(sub_v) or !sub_e.fin or !pool.is_set(sup_v)) return false;
    const es = pool.elems(sub_v) catch |e|
        return if (e == error.OutOfMemory) error.OutOfMemory else false;
    const cnt = pool.elem_count(es);
    if (cnt > 256) return false;
    for (0..cnt) |i| {
        if (!(try set_contains_val(pool, sup_v, pool.elem_at(es, @intCast(i))))) return false;
    }
    return true;
}

pub fn domains_equal(pool: *value.ValuePool, a: VarDomain, b: VarDomain) error{OutOfMemory}!bool {
    assert(a.kind != .none);
    assert(a.keys != none);
    assert(b.kind != .none);
    assert(b.keys != none);
    if (a.kind != b.kind) return false;
    const err_len = pool.err_msg.items.len;
    defer pool.restore_err_len(err_len);
    return pool.value_eq(a.keys, b.keys) catch |e|
        if (e == error.OutOfMemory) return error.OutOfMemory else false;
}

pub fn resolve_var_no_bound(
    env: *ModelEnv,
    node: NodeId,
    cur_env: u32,
) error{OutOfMemory}!?u32 {
    assert(node != invalid);
    assert(cur_env < env.cells.items.len);
    var cur_node = node;
    var ce = cur_env;
    var hop: u8 = 0;
    while (hop < max_inline_depth) : (hop += 1) {
        const e = env.node(cur_node);
        if (e != .ident) return null;
        const res = env.resolve_ref(e.ident.name, e.ident.module_alias, ce, &.{}) catch |err|
            switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return null,
            };
        if (res.kind == .sym and res.sym.kind == .variable) {
            return env.var_index.get(res.name);
        }
        if (res.kind == .expr) {
            cur_node = res.node;
            ce = res.env;
            continue;
        }
        return null;
    }
    return null;
}

pub fn as_primed_var_no_bound(
    env: *ModelEnv,
    node: NodeId,
    cur_env: u32,
) error{OutOfMemory}!?u32 {
    assert(node != invalid);
    assert(cur_env < env.cells.items.len);
    const e = env.node(node);
    if (e != .op or e.op.kind != .prime) return null;
    return try resolve_var_no_bound(env, env.node_ids(e.op.args)[0], cur_env);
}

pub fn set_expr_member_domain(
    env: *ModelEnv,
    node: NodeId,
    cur_env: u32,
) error{OutOfMemory}!?VarDomain {
    assert(node != invalid);
    assert(cur_env < env.cells.items.len);
    var cur = node;
    var ce = cur_env;
    var hop: u8 = 0;
    while (hop < max_inline_depth) : (hop += 1) {
        switch (env.node(cur)) {
            .op => |o| if (o.kind == .fcn_set) {
                const args = env.node_ids(o.args);
                const d = (try eval_const_set(env, args[0], ce)) orelse return null;
                return .{ .kind = .fcn_set, .keys = d };
            },
            .record_set => |r| return try record_fields_domain(env, r),
            .ident, .apply => {
                const ex = (try expand_goal_soft(env, cur, ce)) orelse return null;
                cur = ex.node;
                ce = ex.env;
                continue;
            },
            else => return null,
        }
        return null;
    }
    return null;
}

fn merge_init_domain(
    doms: *[max_por_vars]VarDomain,
    conflicted: *[max_por_vars]bool,
    pool: *value.ValuePool,
    vi: u32,
    dom: VarDomain,
) error{OutOfMemory}!void {
    assert(vi < max_por_vars);
    assert(dom.kind != .none);
    assert(dom.keys != none);
    if (conflicted[vi]) return;
    if (doms[vi].kind == .none) {
        doms[vi] = dom;
    } else if (!try domains_equal(pool, doms[vi], dom)) {
        conflicted[vi] = true;
        doms[vi] = .{};
    }
}

fn infer_init_constraint(
    env: *ModelEnv,
    kind: ast.OpKind,
    args: []const NodeId,
    cur_env: u32,
    doms: *[max_por_vars]VarDomain,
    conflicted: *[max_por_vars]bool,
) error{OutOfMemory}!void {
    assert(cur_env < env.cells.items.len);
    assert(args.len == 2);
    if (kind == .eq) {
        if (try resolve_var_no_bound(env, args[0], cur_env)) |vi| {
            if (try eval_fcn_const_domain(env, args[1], cur_env)) |d| {
                try merge_init_domain(doms, conflicted, &env.pool, vi, d);
            }
        } else if (try resolve_var_no_bound(env, args[1], cur_env)) |vi| {
            if (try eval_fcn_const_domain(env, args[0], cur_env)) |d| {
                try merge_init_domain(doms, conflicted, &env.pool, vi, d);
            }
        }
    } else if (kind == .in_set) {
        if (try resolve_var_no_bound(env, args[0], cur_env)) |vi| {
            if (try set_expr_member_domain(env, args[1], cur_env)) |d| {
                try merge_init_domain(doms, conflicted, &env.pool, vi, d);
            }
        }
    }
}

pub fn infer_init_domains(env: *ModelEnv) error{OutOfMemory}![max_por_vars]VarDomain {
    assert(env.frozen);
    assert(env.var_count() <= max_por_vars);
    var doms = empty_var_domains;
    var conflicted: [max_por_vars]bool = @splat(false);
    var work: [128]struct { node: NodeId, env: u32, depth: u8 } = undefined;
    var wsp: usize = 0;
    for (env.init_preds.items) |ip| {
        if (wsp >= work.len) return empty_var_domains;
        work[wsp] = .{ .node = ip.node, .env = ip.env, .depth = 0 };
        wsp += 1;
    }
    var steps: u32 = 0;
    while (wsp > 0 and steps < 512) : (steps += 1) {
        wsp -= 1;
        const item = work[wsp];
        switch (env.node(item.node)) {
            .label => |lb| if (wsp < work.len) {
                work[wsp] = .{ .node = lb.body, .env = item.env, .depth = item.depth };
                wsp += 1;
            },
            .ident, .apply => if (item.depth < max_inline_depth and wsp < work.len) {
                if (try expand_goal_soft(env, item.node, item.env)) |ex| {
                    work[wsp] = .{ .node = ex.node, .env = ex.env, .depth = item.depth + 1 };
                    wsp += 1;
                }
            },
            .op => |o| switch (o.kind) {
                .and_op, .conj_list => {
                    for (env.node_ids(o.args)) |arg| {
                        if (wsp >= work.len) return empty_var_domains;
                        work[wsp] = .{ .node = arg, .env = item.env, .depth = item.depth };
                        wsp += 1;
                    }
                },
                .eq, .in_set => try infer_init_constraint(
                    env,
                    o.kind,
                    env.node_ids(o.args),
                    item.env,
                    &doms,
                    &conflicted,
                ),
                else => {},
            },
            else => {},
        }
    }
    return doms;
}
