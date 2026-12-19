//! Action-preservation checks that confirm inferred variable domains for POR.

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const eval = @import("eval.zig");
const intern = @import("intern.zig");
const value = @import("value.zig");
const AstStore = ast.AstStore;
const NodeId = ast.NodeId;
const StrId = intern.StrId;
const ModelEnv = eval.ModelEnv;
const invalid = intern.invalid_id;
const none = value.none;

const por_domains = @import("por_domains.zig");
const por_types = @import("por_types.zig");

const VarDomain = por_types.VarDomain;
const as_primed_var_no_bound = por_domains.as_primed_var_no_bound;
const domains_equal = por_domains.domains_equal;
const expand_goal_soft = por_domains.expand_goal_soft;
const eval_fcn_const_domain = por_domains.eval_fcn_const_domain;
const infer_init_domains = por_domains.infer_init_domains;
const max_inline_depth = por_types.max_inline_depth;
const max_por_vars = por_types.max_por_vars;
const resolve_var_no_bound = por_domains.resolve_var_no_bound;
const set_expr_member_domain = por_domains.set_expr_member_domain;

fn unchanged_mentions_var(
    env: *ModelEnv,
    root: NodeId,
    cur_env: u32,
    vi: u32,
) error{OutOfMemory}!bool {
    assert(root != invalid);
    assert(vi < env.var_count());
    var work: [64]struct { node: NodeId, env: u32, depth: u8 } = undefined;
    var wsp: usize = 1;
    work[0] = .{ .node = root, .env = cur_env, .depth = 0 };
    var steps: u32 = 0;
    while (wsp > 0 and steps < 128) : (steps += 1) {
        wsp -= 1;
        const it = work[wsp];
        switch (env.node(it.node)) {
            .op => |o| if (o.kind == .tuple) {
                for (env.node_ids(o.args)) |arg| {
                    if (wsp >= work.len) return false;
                    work[wsp] = .{ .node = arg, .env = it.env, .depth = it.depth };
                    wsp += 1;
                }
            },
            .ident => {
                if (try resolve_var_no_bound(env, it.node, it.env)) |v| {
                    if (v == vi) return true;
                } else if (it.depth < max_inline_depth and wsp < work.len) {
                    if (try expand_goal_soft(env, it.node, it.env)) |ex| {
                        work[wsp] = .{ .node = ex.node, .env = ex.env, .depth = it.depth + 1 };
                        wsp += 1;
                    }
                }
            },
            .apply => if (it.depth < max_inline_depth and wsp < work.len) {
                if (try expand_goal_soft(env, it.node, it.env)) |ex| {
                    work[wsp] = .{ .node = ex.node, .env = ex.env, .depth = it.depth + 1 };
                    wsp += 1;
                }
            },
            else => {},
        }
    }
    return false;
}

fn rhs_preserves_domain(
    env: *ModelEnv,
    vi: u32,
    dom: VarDomain,
    root: NodeId,
    cur_env: u32,
) error{OutOfMemory}!bool {
    assert(vi < env.var_count());
    assert(dom.kind != .none);
    assert(dom.keys != none);
    var cur = root;
    const ce = cur_env;
    var hop: u8 = 0;
    while (hop < max_inline_depth) : (hop += 1) {
        if (try resolve_var_no_bound(env, cur, ce)) |v| return v == vi;
        switch (env.node(cur)) {
            .label => |lb| {
                cur = lb.body;
                continue;
            },
            .except => |ex| {
                cur = ex.base;
                continue;
            },
            else => {
                if (try eval_fcn_const_domain(env, cur, ce)) |d| {
                    return domains_equal(&env.pool, dom, d);
                }
                return false;
            },
        }
    }
    return false;
}

fn leaf_preserves_domain(
    env: *ModelEnv,
    kind: ast.OpKind,
    args: []const NodeId,
    cur_env: u32,
    vi: u32,
    dom: VarDomain,
) error{OutOfMemory}!bool {
    assert(vi < env.var_count());
    assert(dom.kind != .none);
    assert(dom.keys != none);
    switch (kind) {
        .unchanged => return try unchanged_mentions_var(env, args[0], cur_env, vi),
        .eq => {
            if (try as_primed_var_no_bound(env, args[0], cur_env)) |v| {
                return v == vi and try rhs_preserves_domain(env, vi, dom, args[1], cur_env);
            }
            if (try as_primed_var_no_bound(env, args[1], cur_env)) |v| {
                return v == vi and try rhs_preserves_domain(env, vi, dom, args[0], cur_env);
            }
            return false;
        },
        .in_set => {
            if (try as_primed_var_no_bound(env, args[0], cur_env)) |v| {
                if (v != vi) return false;
                const d = (try set_expr_member_domain(env, args[1], cur_env)) orelse return false;
                return domains_equal(&env.pool, dom, d);
            }
            return false;
        },
        else => return false,
    }
}

fn bound_shadows_var(env: *const ModelEnv, bounds_r: ast.RangeSlice, var_name: StrId) bool {
    assert(var_name != invalid);
    assert(env.frozen);
    const bs = AstStore.get_slice(ast.Bound, &env.store.bounds, bounds_r);
    for (bs) |b| {
        for (env.str_ids(b.names)) |nm| if (nm == var_name) return true;
    }
    return false;
}

const DomCheckFrame = struct {
    node: NodeId,
    env: u32,
    depth: u8,
    step: u8 = 0,
    is_and: bool = false,
    n_kids: u8 = 0,
};

fn push_dom_children(
    work: *[64]DomCheckFrame,
    wsp: *usize,
    parent: *DomCheckFrame,
    kids: []const NodeId,
    env_id: u32,
    depth: u8,
    is_and: bool,
) bool {
    assert(wsp.* > 0);
    assert(wsp.* <= work.len);
    assert(kids.len > 0);
    if (kids.len > std.math.maxInt(u8) or wsp.* + kids.len > work.len) return false;
    parent.step = 1;
    parent.is_and = is_and;
    parent.n_kids = @intCast(kids.len);
    var k = kids.len;
    while (k > 0) {
        k -= 1;
        work[wsp.*] = .{ .node = kids[k], .env = env_id, .depth = depth };
        wsp.* += 1;
    }
    return true;
}

fn step_dom_case(
    env: *ModelEnv,
    c: anytype,
    work: *[64]DomCheckFrame,
    wsp: *usize,
    f: *DomCheckFrame,
    res: *[64]bool,
    rsp: *usize,
) error{OutOfMemory}!bool {
    assert(wsp.* > 0);
    assert(rsp.* < res.len);
    assert(f.env < env.cells.items.len);
    const arms = AstStore.get_slice(ast.CaseArm, &env.store.case_arms, c.arms);
    const total = arms.len + @intFromBool(c.other != invalid);
    if (total == 0) {
        wsp.* -= 1;
        res[rsp.*] = false;
        rsp.* += 1;
        return true;
    }
    if (total > std.math.maxInt(u8) or wsp.* + total > work.len) return false;
    f.step = 1;
    f.is_and = false;
    f.n_kids = @intCast(total);
    if (c.other != invalid) {
        work[wsp.*] = .{ .node = c.other, .env = f.env, .depth = f.depth };
        wsp.* += 1;
    }
    var k = arms.len;
    while (k > 0) {
        k -= 1;
        work[wsp.*] = .{ .node = arms[k].body, .env = f.env, .depth = f.depth };
        wsp.* += 1;
    }
    return true;
}

fn reduce_dom_frame(
    f: DomCheckFrame,
    res: *[64]bool,
    rsp: *usize,
) void {
    assert(f.n_kids > 0);
    assert(rsp.* >= f.n_kids);
    assert(rsp.* <= res.len);
    var acc = !f.is_and;
    var i: u8 = 0;
    while (i < f.n_kids) : (i += 1) {
        rsp.* -= 1;
        const v = res[rsp.*];
        acc = if (f.is_and) (acc or v) else (acc and v);
    }
    res[rsp.*] = acc;
    rsp.* += 1;
}

fn step_dom_open(
    env: *ModelEnv,
    vi: u32,
    dom: VarDomain,
    work: *[64]DomCheckFrame,
    wsp: *usize,
    res: *[64]bool,
    rsp: *usize,
) error{OutOfMemory}!bool {
    assert(wsp.* > 0);
    assert(rsp.* < res.len);
    assert(vi < env.var_count());
    const f = &work[wsp.* - 1];
    switch (env.node(f.node)) {
        .label => |lb| f.node = lb.body,
        .quant => |q| if (!q.is_forall and
            !bound_shadows_var(env, q.bounds, env.vars.items[vi]))
        {
            f.node = q.body;
        } else {
            wsp.* -= 1;
            res[rsp.*] = false;
            rsp.* += 1;
        },
        .ident, .apply => {
            const ex = if (f.depth < max_inline_depth)
                try expand_goal_soft(env, f.node, f.env)
            else
                null;
            if (ex) |e| {
                f.node = e.node;
                f.env = e.env;
                f.depth += 1;
            } else {
                wsp.* -= 1;
                res[rsp.*] = false;
                rsp.* += 1;
            }
        },
        .if_expr => |i| {
            const br = [_]NodeId{ i.then_br, i.else_br };
            if (!push_dom_children(work, wsp, f, &br, f.env, f.depth, false)) return false;
        },
        .case_expr => |c| return step_dom_case(env, c, work, wsp, f, res, rsp),
        .op => |o| {
            const args = env.node_ids(o.args);
            const is_and = o.kind == .and_op or o.kind == .conj_list;
            const is_or = o.kind == .or_op or o.kind == .disj_list;
            if (is_and or is_or) {
                if (args.len == 0) {
                    wsp.* -= 1;
                    res[rsp.*] = false;
                    rsp.* += 1;
                } else if (!push_dom_children(work, wsp, f, args, f.env, f.depth, is_and)) {
                    return false;
                }
            } else {
                wsp.* -= 1;
                res[rsp.*] = try leaf_preserves_domain(env, o.kind, args, f.env, vi, dom);
                rsp.* += 1;
            }
        },
        else => {
            wsp.* -= 1;
            res[rsp.*] = false;
            rsp.* += 1;
        },
    }
    return true;
}

fn action_preserves_domain(
    env: *ModelEnv,
    root: NodeId,
    root_env: u32,
    vi: u32,
    dom: VarDomain,
) error{OutOfMemory}!bool {
    assert(vi < env.var_count());
    assert(dom.kind != .none);
    assert(dom.keys != none);
    var work: [64]DomCheckFrame = undefined;
    var res: [64]bool = undefined;
    var wsp: usize = 1;
    var rsp: usize = 0;
    work[0] = .{ .node = root, .env = root_env, .depth = 0 };
    var steps: u32 = 0;
    while (wsp > 0 and steps < 512) : (steps += 1) {
        const f = work[wsp - 1];
        if (f.step == 1) {
            wsp -= 1;
            reduce_dom_frame(f, &res, &rsp);
            continue;
        }
        if (rsp >= res.len) return false;
        if (!try step_dom_open(env, vi, dom, &work, &wsp, &res, &rsp)) return false;
    }
    return wsp == 0 and rsp == 1 and res[0];
}

pub fn infer_var_domains(env: *ModelEnv) error{OutOfMemory}![max_por_vars]VarDomain {
    assert(env.frozen);
    assert(env.var_count() <= max_por_vars);
    const err_len = env.pool.err_msg.items.len;
    defer env.pool.restore_err_len(err_len);
    var doms = try infer_init_domains(env);
    var vi: u32 = 0;
    while (vi < env.var_count()) : (vi += 1) {
        if (doms[vi].kind == .none) continue;
        for (env.actions.items) |act| {
            if (!try action_preserves_domain(env, act.node, act.env, vi, doms[vi])) {
                doms[vi] = .{};
                break;
            }
        }
    }
    return doms;
}
