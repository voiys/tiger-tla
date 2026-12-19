//! Cold pure builtin classification and recursive set/fold AST matchers for `general_ir.zig`.
//! Zero runtime recursion; zero dependency on `pipeline.zig` or `general_ir.zig` (`comptime Op`).
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const intern = @import("intern.zig");
const stdlib = @import("stdlib.zig");
const eval = @import("eval.zig");
const ast_kids = @import("ast_kids.zig");

const AstStore = ast.AstStore;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const StrId = intern.StrId;
const ModelEnv = eval.ModelEnv;
const invalid = intern.invalid_id;

pub fn is_vm_pure_builtin(info: stdlib.Info) bool {
    assert(info.arity <= 5);
    assert(@backingInt(info.id) < std.enums.values(stdlib.Fn).len);
    if (info.kind != .pure or info.ops != 0) return false;
    return switch (info.id) {
        .tlc_get_and_set, .tlc_cache, .tlc_eval_definition, .pick_successor => false,
        .counter_example, .to_trace, .tlc_trace, .assert_error, .io_env => false,
        .tlc_defer, .tlc_model_value => false,
        else => true,
    };
}

pub fn fold_ast_bin_op(comptime Op: type, kind: ast.OpKind) ?Op {
    assert(@backingInt(kind) < std.enums.values(ast.OpKind).len);
    assert(@backingInt(Op.add) < std.enums.values(Op).len);
    return switch (kind) {
        .add => .add,
        .sub => .sub,
        .mul => .mul,
        .div_floor => .div_floor,
        .mod_op => .mod_op,
        .pow_op => .pow_op,
        .cup => .set_cup,
        .cap => .set_cap,
        .set_diff => .set_diff,
        .seq_cat => .seq_cat,
        .fcn_combine => .fcn_combine,
        else => null,
    };
}

pub fn fold_bin_op_name(comptime Op: type, env: *const ModelEnv, name: StrId) ?Op {
    assert(name != invalid);
    assert(env.frozen);
    if (env.any_shadowed_ops != 0) return null;
    const map = std.StaticStringMap(Op).initComptime(.{
        .{ "+", .add },
        .{ "-", .sub },
        .{ "*", .mul },
        .{ "\\div", .div_floor },
        .{ "%", .mod_op },
        .{ "^", .pow_op },
        .{ "\\cup", .set_cup },
        .{ "\\union", .set_cup },
        .{ "\\cap", .set_cap },
        .{ "\\intersect", .set_cap },
        .{ "\\", .set_diff },
        .{ "\\o", .seq_cat },
        .{ "\\circ", .seq_cat },
        .{ "@@", .fcn_combine },
    });
    return map.get(env.name_text(name));
}

pub fn fold_bin_op(comptime Op: type, env: *const ModelEnv, op_node: NodeId) ?Op {
    assert(op_node != invalid);
    assert(env.frozen);
    if (env.any_shadowed_ops != 0) return null;
    switch (env.node(op_node)) {
        .lambda => |lb| {
            const prms = AstStore.get_slice(ast.Param, &env.store.params, lb.params);
            if (prms.len != 2 or prms[0].arity != 0 or prms[1].arity != 0) return null;
            if (prms[0].name == prms[1].name) return null;
            const bo = switch (env.node(lb.body)) {
                .op => |o| o,
                else => return null,
            };
            const args = env.node_ids(bo.args);
            if (args.len != 2) return null;
            if (!is_plain_ident(env, args[0], prms[0].name)) return null;
            if (!is_plain_ident(env, args[1], prms[1].name)) return null;
            return fold_ast_bin_op(Op, bo.kind);
        },
        .ident => |id| {
            if (id.module_alias != invalid) return null;
            return fold_bin_op_name(Op, env, id.name);
        },
        else => return null,
    }
}

pub fn is_vm_fold_builtin(
    comptime Op: type,
    env: *const ModelEnv,
    info: stdlib.Info,
    args: []const NodeId,
) bool {
    assert(info.arity <= 5);
    assert(env.frozen);
    const is_fold = info.id == .fold_function_on_set or
        info.id == .fold_function or info.id == .fold_set;
    if (!is_fold or args.len != info.arity or args.len < 3) return false;
    return fold_bin_op(Op, env, args[0]) != null;
}

pub fn is_parallel_unsafe_builtin(info: stdlib.Info) bool {
    assert(info.arity <= 5);
    assert(@backingInt(info.id) < std.enums.values(stdlib.Fn).len);
    if (info.id == .assert_op) return false;
    if (info.kind == .impure) return true;
    return switch (info.id) {
        .tlc_get_and_set, .tlc_cache, .tlc_eval_definition, .pick_successor => true,
        .counter_example, .to_trace, .tlc_trace, .io_env => true,
        else => false,
    };
}

pub fn RecSetExtrema(comptime Op: type) type {
    return struct {
        set_node: NodeId,
        base_node: NodeId,
        cmp_op: Op,
    };
}

pub const RecSetFold = struct {
    set_node: NodeId,
    base_node: NodeId,
    comb_node: NodeId,
    acc_first: bool,
};

pub const RecDefSetFold = struct {
    set_idx: u8,
    x_name: StrId,
    base_node: NodeId,
    item_node: NodeId,
    comb_node: NodeId,
};

pub fn push_expr_children_cap(
    env: *const ModelEnv,
    stack: *[128]NodeId,
    sp: *usize,
    nid: NodeId,
) bool {
    assert(sp.* <= stack.len);
    assert(nid != invalid);
    switch (env.node(nid)) {
        .subexpr, .temporal_quant => return false,
        .let_in => |l| if (l.insts.len > 0) return false,
        else => {},
    }
    const opts: ast_kids.VisitOpts = .{ .include_let_insts = false };
    ast_kids.push_children_slice(env.store, nid, opts, stack, sp) catch |err| switch (err) {
        error.Overflow => return false,
    };
    return true;
}

pub fn expr_mentions_any(env: *const ModelEnv, root: NodeId, names: []const StrId) bool {
    assert(root != invalid);
    assert(names.len > 0);
    assert(env.frozen);
    var stack: [128]NodeId = undefined;
    var sp: usize = 1;
    stack[0] = root;
    var steps: u32 = 0;
    while (sp > 0 and steps < 512) : (steps += 1) {
        sp -= 1;
        const nid = stack[sp];
        switch (env.node(nid)) {
            .ident => |i| if (i.module_alias == invalid) {
                for (names) |nm| if (i.name == nm) return true;
            },
            .apply => |a| if (a.module_alias == invalid) {
                for (names) |nm| if (a.op_name == nm) return true;
            },
            else => {},
        }
        if (!push_expr_children_cap(env, &stack, &sp, nid)) return true;
    }
    return sp > 0;
}

pub fn fcn_is_self_recursive(env: *const ModelEnv, fd: @FieldType(ast.Expr, "fcn_def")) bool {
    assert(fd.body != invalid);
    assert(env.frozen);
    if (fd.rec_name == invalid) return false;
    var stack: [128]NodeId = undefined;
    var sp: usize = 0;
    if (!push_bounds_and_body(env, &stack, &sp, fd.bounds, fd.body)) return true;
    var steps: u32 = 0;
    while (sp > 0 and steps < 512) : (steps += 1) {
        sp -= 1;
        const nid = stack[sp];
        switch (env.node(nid)) {
            .ident => |i| if (i.module_alias == invalid and i.name == fd.rec_name) return true,
            .apply => |a| {
                if (a.module_alias == invalid and a.op_name == fd.rec_name) return true;
            },
            else => {},
        }
        if (!push_expr_children_cap(env, &stack, &sp, nid)) return true;
    }
    return sp > 0;
}

pub fn push_nodes_cap(stack: *[128]NodeId, sp: *usize, nodes: []const NodeId) bool {
    assert(sp.* <= stack.len);
    assert(nodes.len <= std.math.maxInt(u32));
    for (nodes) |n| {
        if (n == invalid) continue;
        if (sp.* >= stack.len) return false;
        stack[sp.*] = n;
        sp.* += 1;
    }
    return true;
}

pub fn push_bounds_and_body(
    env: *const ModelEnv,
    stack: *[128]NodeId,
    sp: *usize,
    bounds_r: ast.RangeSlice,
    body: NodeId,
) bool {
    assert(sp.* <= stack.len);
    assert(body != invalid);
    if (!push_nodes_cap(stack, sp, &.{body})) return false;
    for (AstStore.get_slice(ast.Bound, &env.store.bounds, bounds_r)) |b| {
        if (!push_nodes_cap(stack, sp, &.{b.set_node})) return false;
    }
    return true;
}

pub fn is_plain_ident(env: *const ModelEnv, n: NodeId, name: StrId) bool {
    assert(n != invalid);
    assert(name != invalid);
    const id = switch (env.node(n)) {
        .ident => |i| i,
        else => return false,
    };
    return id.module_alias == invalid and id.name == name;
}

pub fn is_empty_set_lit(env: *const ModelEnv, n: NodeId) bool {
    assert(n != invalid);
    assert(env.store.nodes.items.len > 0);
    return switch (env.node(n)) {
        .op => |o| o.kind == .set_enum and o.args.len == 0,
        else => false,
    };
}

fn match_extrema_cmp(
    comptime Op: type,
    env: *const ModelEnv,
    ie: anytype,
    n_name: StrId,
    r_name: StrId,
) ?Op {
    assert(n_name != invalid);
    assert(r_name != invalid);
    assert(ie.cond != invalid);
    const co = switch (env.node(ie.cond)) {
        .op => |o| o,
        else => return null,
    };
    const ca = env.node_ids(co.args);
    if (ca.len != 2) return null;
    const n_then = is_plain_ident(env, ie.then_br, n_name) and
        is_plain_ident(env, ie.else_br, r_name);
    const r_then = is_plain_ident(env, ie.then_br, r_name) and
        is_plain_ident(env, ie.else_br, n_name);
    if (!n_then and !r_then) return null;
    const lhs_n = is_plain_ident(env, ca[0], n_name) and is_plain_ident(env, ca[1], r_name);
    const lhs_r = is_plain_ident(env, ca[0], r_name) and is_plain_ident(env, ca[1], n_name);
    if (!lhs_n and !lhs_r) return null;
    const flip = (r_then != lhs_r);
    return switch (co.kind) {
        .ge => if (flip) .lt else .ge,
        .gt => if (flip) .le else .gt,
        .le => if (flip) .gt else .le,
        .lt => if (flip) .ge else .lt,
        else => null,
    };
}

/// Matches the textbook recursive set-extrema idiom:
/// `LET F[T \in SUBSET S] == IF T = {} THEN base ELSE LET n == CHOOSE x \in T : TRUE;
///  r == F[T \ {n}] IN IF n >= r THEN n ELSE r IN F[S]` (for >=, >, <=, <).
pub fn match_rec_set_extrema(
    comptime Op: type,
    env: *const ModelEnv,
    defs_r: ast.RangeSlice,
    body: NodeId,
) ?RecSetExtrema(Op) {
    assert(body != invalid);
    assert(env.frozen);
    const h = match_rec_set_header(env, defs_r, body) orelse return null;
    return match_rec_set_extrema_body(Op, env, h.fbody, h.f_name, h.var_name, h.s_node);
}

const RecSetHeader = struct { f_name: StrId, var_name: StrId, s_node: NodeId, fbody: NodeId };

/// Shared frame of the recursive set LET idioms: `LET F[T \in SUBSET S] == fbody IN F[S]`
/// with a plain `S` identifier that shadows neither `F` nor `T`.
fn match_rec_set_header(env: *const ModelEnv, defs_r: ast.RangeSlice, body: NodeId) ?RecSetHeader {
    assert(body != invalid);
    assert(env.frozen);
    assert(defs_r.start <= env.store.def_ids.items.len);
    if (env.any_shadowed_ops != 0 or defs_r.len != 1) return null;
    const did = AstStore.get_slice(DefId, &env.store.def_ids, defs_r)[0];
    const d = env.def_of(did);
    if (env.def_params(did).len != 0 or d.body == invalid) return null;
    const fd = switch (env.node(d.body)) {
        .fcn_def => |f| f,
        else => return null,
    };
    if (fd.rec_name != d.name or fd.bounds.len != 1) return null;
    const b = AstStore.get_slice(ast.Bound, &env.store.bounds, fd.bounds)[0];
    if (b.is_tuple or b.names.len != 1 or b.set_node == invalid) return null;
    const var_name = env.str_ids(b.names)[0];
    const ps = switch (env.node(b.set_node)) {
        .op => |o| o,
        else => return null,
    };
    if (ps.kind != .powerset or ps.args.len != 1) return null;
    const s_node = env.node_ids(ps.args)[0];
    const bfa = switch (env.node(body)) {
        .fcn_apply => |fa| fa,
        else => return null,
    };
    const bargs = env.node_ids(bfa.args);
    if (bargs.len != 1 or !is_plain_ident(env, bfa.fcn, d.name)) return null;
    const s_id = switch (env.node(s_node)) {
        .ident => |i| if (i.module_alias == invalid) i.name else return null,
        else => return null,
    };
    if (s_id == d.name or var_name == d.name) return null;
    if (!is_plain_ident(env, bargs[0], s_id)) return null;
    return .{ .f_name = d.name, .var_name = var_name, .s_node = s_node, .fbody = fd.body };
}

fn match_rec_set_extrema_body(
    comptime Op: type,
    env: *const ModelEnv,
    fbody: NodeId,
    f_name: StrId,
    t_name: StrId,
    s_node: NodeId,
) ?RecSetExtrema(Op) {
    assert(fbody != invalid);
    assert(s_node != invalid);
    const ie = switch (env.node(fbody)) {
        .if_expr => |i| i,
        else => return null,
    };
    if (!match_set_empty_cond(env, ie.cond, t_name)) return null;
    if (expr_mentions_any(env, ie.then_br, &.{ f_name, t_name })) return null;
    const il = switch (env.node(ie.else_br)) {
        .let_in => |l| l,
        else => return null,
    };
    if (il.insts.len != 0 or il.defs.len != 2) return null;
    const idids = AstStore.get_slice(DefId, &env.store.def_ids, il.defs);
    if (env.def_params(idids[0]).len != 0 or env.def_params(idids[1]).len != 0) return null;
    const dn = env.def_of(idids[0]);
    const dr = env.def_of(idids[1]);
    if (dn.body == invalid or dr.body == invalid) return null;
    if (dn.name == f_name or dn.name == t_name or dr.name == dn.name or
        dr.name == f_name or dr.name == t_name) return null;
    if (!match_choose_any(env, dn.body, t_name)) return null;
    if (!match_fcn_peel_call(env, dr.body, f_name, t_name, dn.name)) return null;
    const ib = switch (env.node(il.body)) {
        .if_expr => |i| i,
        else => return null,
    };
    const cmp_op = match_extrema_cmp(Op, env, ib, dn.name, dr.name) orelse return null;
    return .{ .set_node = s_node, .base_node = ie.then_br, .cmp_op = cmp_op };
}

fn match_set_peel_diff(env: *const ModelEnv, node: NodeId, set_name: StrId, x_name: StrId) bool {
    assert(node != invalid);
    assert(set_name != invalid);
    assert(x_name != invalid);
    const diff = switch (env.node(node)) {
        .op => |o| o,
        else => return false,
    };
    if (diff.kind != .set_diff) return false;
    const da = env.node_ids(diff.args);
    if (da.len != 2 or !is_plain_ident(env, da[0], set_name)) return false;
    const sing = switch (env.node(da[1])) {
        .op => |o| o,
        else => return false,
    };
    if (sing.kind != .set_enum) return false;
    const sa = env.node_ids(sing.args);
    return sa.len == 1 and is_plain_ident(env, sa[0], x_name);
}

fn match_choose_any(env: *const ModelEnv, node: NodeId, set_name: StrId) bool {
    assert(node != invalid);
    assert(set_name != invalid);
    assert(env.frozen);
    const ch = switch (env.node(node)) {
        .choose => |c| c,
        else => return false,
    };
    if (ch.bound.is_tuple or ch.bound.names.len != 1 or ch.bound.set_node == invalid) return false;
    if (!is_plain_ident(env, ch.bound.set_node, set_name)) return false;
    return env.node(ch.body) == .bool_lit and env.node(ch.body).bool_lit;
}

fn match_set_empty_cond(env: *const ModelEnv, cond: NodeId, set_name: StrId) bool {
    assert(cond != invalid);
    assert(set_name != invalid);
    assert(env.frozen);
    const co = switch (env.node(cond)) {
        .op => |o| o,
        else => return false,
    };
    if (co.kind != .eq) return false;
    const ca = env.node_ids(co.args);
    if (ca.len != 2) return false;
    return (is_plain_ident(env, ca[0], set_name) and is_empty_set_lit(env, ca[1])) or
        (is_plain_ident(env, ca[1], set_name) and is_empty_set_lit(env, ca[0]));
}

fn match_fcn_peel_call(
    env: *const ModelEnv,
    node: NodeId,
    f_name: StrId,
    s_name: StrId,
    x_name: StrId,
) bool {
    assert(node != invalid);
    assert(f_name != invalid);
    assert(s_name != invalid);
    assert(x_name != invalid);
    const fa = switch (env.node(node)) {
        .fcn_apply => |f| f,
        else => return false,
    };
    const fargs = env.node_ids(fa.args);
    return fargs.len == 1 and is_plain_ident(env, fa.fcn, f_name) and
        match_set_peel_diff(env, fargs[0], s_name, x_name);
}

/// Matches recursive set-fold LETs such as `Util!ReduceSet`:
/// `LET iter[s \in SUBSET S] == IF s = {} THEN base ELSE LET x == CHOOSE _ \in s : TRUE
///  IN op(x, iter[s \ {x}]) IN iter[S]` (or with a second LET `r == iter[s \ {x}]`).
pub fn match_rec_set_fold(
    comptime Op: type,
    env: *const ModelEnv,
    defs_r: ast.RangeSlice,
    body: NodeId,
) ?RecSetFold {
    assert(body != invalid);
    assert(env.frozen);
    assert(defs_r.start <= env.store.def_ids.items.len);
    const h = match_rec_set_header(env, defs_r, body) orelse return null;
    return match_rec_set_fold_body(Op, env, h.fbody, h.f_name, h.var_name, h.s_node);
}

fn match_fold_comb_args(
    comptime Op: type,
    env: *const ModelEnv,
    comb_node: NodeId,
    f_name: StrId,
    prms: []const ast.Param,
    s_name: StrId,
    x_name: StrId,
    r_name: StrId,
) ?[]const NodeId {
    assert(comb_node != invalid);
    assert(f_name != invalid);
    assert(x_name != invalid);
    const cargs: []const NodeId = switch (env.node(comb_node)) {
        .apply => |a| blk: {
            if (a.module_alias == invalid) {
                const nm = a.op_name;
                if (nm == x_name or nm == r_name or nm == f_name or nm == s_name) return null;
                for (prms) |p| if (nm == p.name) return null;
            }
            break :blk env.node_ids(a.args);
        },
        .op => |o| if (fold_ast_bin_op(Op, o.kind) != null) env.node_ids(o.args) else return null,
        else => return null,
    };
    return if (cargs.len == 2) cargs else null;
}

const FoldLetHeader = struct {
    then_br: NodeId,
    comb_body: NodeId,
    dx_name: StrId,
    r_name: StrId,
    cargs: []const NodeId,
};

fn bind_name_clashes(name: StrId, f_name: StrId, s_name: StrId, prms: []const ast.Param) bool {
    assert(name != invalid);
    assert(f_name != invalid);
    if (prms.len > 0) return name_clashes_rec_params(name, f_name, prms);
    return name == f_name or name == s_name;
}

fn match_fold_let_header(
    comptime Op: type,
    env: *const ModelEnv,
    ie: @FieldType(ast.Expr, "if_expr"),
    f_name: StrId,
    prms: []const ast.Param,
    s_name: StrId,
    set_idx: usize,
) ?FoldLetHeader {
    assert(ie.then_br != invalid);
    assert(ie.else_br != invalid);
    if (expr_mentions_any(env, ie.then_br, &.{ f_name, s_name })) return null;
    const il = switch (env.node(ie.else_br)) {
        .let_in => |l| l,
        else => return null,
    };
    if (il.insts.len != 0 or (il.defs.len != 1 and il.defs.len != 2)) return null;
    const idids = AstStore.get_slice(DefId, &env.store.def_ids, il.defs);
    if (env.def_params(idids[0]).len != 0) return null;
    const dx = env.def_of(idids[0]);
    if (dx.body == invalid or bind_name_clashes(dx.name, f_name, s_name, prms)) return null;
    if (!match_choose_any(env, dx.body, s_name)) return null;
    var r_name: StrId = invalid;
    if (idids.len == 2) {
        if (env.def_params(idids[1]).len != 0) return null;
        const dr = env.def_of(idids[1]);
        if (dr.body == invalid or dr.name == dx.name) return null;
        if (bind_name_clashes(dr.name, f_name, s_name, prms)) return null;
        const peel_ok = if (prms.len > 0)
            match_rec_def_self_call(env, dr.body, f_name, prms, set_idx, dx.name)
        else
            match_fcn_peel_call(env, dr.body, f_name, s_name, dx.name);
        if (!peel_ok) return null;
        r_name = dr.name;
    }
    const cargs = match_fold_comb_args(
        Op,
        env,
        il.body,
        f_name,
        prms,
        s_name,
        dx.name,
        r_name,
    ) orelse return null;
    return .{
        .then_br = ie.then_br,
        .comb_body = il.body,
        .dx_name = dx.name,
        .r_name = r_name,
        .cargs = cargs,
    };
}

fn match_rec_set_fold_body(
    comptime Op: type,
    env: *const ModelEnv,
    fbody: NodeId,
    f_name: StrId,
    s_name: StrId,
    s_node: NodeId,
) ?RecSetFold {
    assert(fbody != invalid);
    assert(s_node != invalid);
    const ie = switch (env.node(fbody)) {
        .if_expr => |i| i,
        else => return null,
    };
    if (!match_set_empty_cond(env, ie.cond, s_name)) return null;
    const h = match_fold_let_header(Op, env, ie, f_name, &.{}, s_name, 0) orelse return null;
    const a0_x = is_plain_ident(env, h.cargs[0], h.dx_name);
    const a1_x = is_plain_ident(env, h.cargs[1], h.dx_name);
    const a0_r = if (h.r_name != invalid)
        is_plain_ident(env, h.cargs[0], h.r_name)
    else
        match_fcn_peel_call(env, h.cargs[0], f_name, s_name, h.dx_name);
    const a1_r = if (h.r_name != invalid)
        is_plain_ident(env, h.cargs[1], h.r_name)
    else
        match_fcn_peel_call(env, h.cargs[1], f_name, s_name, h.dx_name);
    if ((a0_x and a1_r) or (a0_r and a1_x)) {
        return .{
            .set_node = s_node,
            .base_node = h.then_br,
            .comb_node = h.comb_body,
            .acc_first = !(a0_x and a1_r),
        };
    }
    return null;
}

fn match_rec_def_self_call(
    env: *const ModelEnv,
    node: NodeId,
    d_name: StrId,
    prms: []const ast.Param,
    set_idx: usize,
    x_name: StrId,
) bool {
    assert(node != invalid);
    assert(set_idx < prms.len);
    assert(d_name != invalid);
    assert(x_name != invalid);
    const ap = switch (env.node(node)) {
        .apply => |a| a,
        else => return false,
    };
    if (ap.module_alias != invalid or ap.op_name != d_name) return false;
    const args = env.node_ids(ap.args);
    if (args.len != prms.len) return false;
    for (prms, 0..) |p, k| {
        if (k == set_idx) {
            if (!match_set_peel_diff(env, args[k], p.name, x_name)) return false;
        } else if (!is_plain_ident(env, args[k], p.name)) {
            return false;
        }
    }
    return true;
}

fn name_clashes_rec_params(name: StrId, def_name: StrId, prms: []const ast.Param) bool {
    assert(name != invalid);
    assert(def_name != invalid);
    assert(prms.len > 0);
    if (name == def_name) return true;
    for (prms) |p| if (p.name == name) return true;
    return false;
}

fn rec_def_params_valid(def_name: StrId, prms: []const ast.Param) bool {
    assert(def_name != invalid);
    assert(prms.len > 0);
    assert(prms.len <= 8);
    for (prms, 0..) |p, i| {
        if (p.arity != 0 or p.name == def_name) return false;
        for (prms[0..i]) |prev| if (prev.name == p.name) return false;
    }
    return true;
}

/// Matches `RECURSIVE F(p_0, ..., set_p, ...) == IF set_p = {} THEN base ELSE LET x ==
/// CHOOSE _ \in set_p : TRUE [; r == F(..., set_p \ {x}, ...)] IN comb(item(x), F(...))`.
pub fn match_rec_def_set_fold(
    comptime Op: type,
    env: *const ModelEnv,
    d: DefId,
) ?RecDefSetFold {
    assert(d < env.store.defs.items.len);
    assert(env.frozen);
    if (env.any_shadowed_ops != 0) return null;
    const def = env.def_of(d);
    if (!def.is_recursive or def.body == invalid or env.def_impure.items[d]) return null;
    const prms = env.def_params(d);
    if (prms.len == 0 or prms.len > 8 or !rec_def_params_valid(def.name, prms)) return null;
    const ie = switch (env.node(def.body)) {
        .if_expr => |i| i,
        else => return null,
    };
    var set_idx: ?usize = null;
    for (prms, 0..) |p, k| {
        if (match_set_empty_cond(env, ie.cond, p.name)) {
            set_idx = k;
            break;
        }
    }
    const si = set_idx orelse return null;
    const s_name = prms[si].name;
    const h = match_fold_let_header(Op, env, ie, def.name, prms, s_name, si) orelse return null;
    const cargs = h.cargs;
    const r_name = h.r_name;
    const a1_r = if (r_name != invalid)
        is_plain_ident(env, cargs[1], r_name)
    else
        match_rec_def_self_call(env, cargs[1], def.name, prms, si, h.dx_name);
    if (!a1_r or expr_mentions_any(env, cargs[0], &.{ def.name, s_name })) return null;
    if (r_name != invalid and expr_mentions_any(env, cargs[0], &.{r_name})) return null;
    return .{
        .set_idx = @intCast(si),
        .x_name = h.dx_name,
        .base_node = h.then_br,
        .item_node = cargs[0],
        .comb_node = h.comb_body,
    };
}
