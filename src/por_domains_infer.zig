//! Action-preservation checks that confirm inferred variable domains for POR over CoreIR.
//!
//! Zero imports of `ast.zig` or `eval.zig`.

const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const por_domains = @import("por_domains.zig");
const por_types = @import("por_types.zig");
const value = @import("value.zig");

const CoreOp = core_ir.CoreOp;
const EvalCtx = por_domains.EvalCtx;
const ExprId = core_ir.ExprId;
const ValKind = por_types.ValKind;
const VarDomain = por_types.VarDomain;
const domains_equal = por_domains.domains_equal;
const eval_const_set = por_domains.eval_const_set;
const eval_fcn_const_domain = por_domains.eval_fcn_const_domain;
const expr_val_kind = por_domains.expr_val_kind;
const infer_init_domains = por_domains.infer_init_domains;
const inline_zero_arg_def = por_domains.inline_zero_arg_def;
const max_inline_depth = por_types.max_inline_depth;
const max_por_vars = por_types.max_por_vars;
const none = value.none;
const set_elem_val_kind = por_domains.set_elem_val_kind;
const set_expr_member_domain = por_domains.set_expr_member_domain;
const state_var_with_phase = por_domains.state_var_with_phase;

fn rhs_preserves_domain(
    ec: EvalCtx,
    vi: u32,
    dom: VarDomain,
    root: ExprId,
    check_val_kind: bool,
) error{OutOfMemory}!bool {
    const ir = &ec.model.ir;
    assert(vi < ec.model.var_count);
    assert(dom.kind != .none);
    assert(dom.kind == .scalar or dom.keys != none);
    if (dom.kind == .scalar) {
        return expr_val_kind(ir, ec.pool, root, &por_types.empty_var_domains, .unknown) ==
            dom.val_kind;
    }
    var cur = root;
    var hop: u8 = 0;
    while (hop < max_inline_depth) : (hop += 1) {
        if (state_var_with_phase(ir, cur, .cur)) |v| return v == vi;
        if (ir.tags[cur] == .except_one) {
            const es = ir.except_steps[ir.a[cur]];
            if (check_val_kind and dom.val_kind != .unknown) {
                const evk = expr_val_kind(
                    ir,
                    ec.pool,
                    es.val_expr,
                    &por_types.empty_var_domains,
                    dom.val_kind,
                );
                if (evk != dom.val_kind) return false;
            }
            cur = es.base;
            continue;
        }
        if (try eval_fcn_const_domain(ec, cur)) |d| {
            if (!try domains_equal(ec.pool, dom, d)) return false;
            return !check_val_kind or dom.val_kind == .unknown or d.val_kind == dom.val_kind;
        }
        return false;
    }
    return false;
}

fn leaf_preserves_domain(
    ec: EvalCtx,
    op: CoreOp,
    args: []const ExprId,
    vi: u32,
    dom: VarDomain,
    check_val_kind: bool,
) error{OutOfMemory}!bool {
    const ir = &ec.model.ir;
    assert(vi < ec.model.var_count);
    assert(dom.kind != .none);
    assert(dom.kind == .scalar or dom.keys != none);
    if (args.len != 2) return false;
    switch (op) {
        .eq => {
            if (state_var_with_phase(ir, args[0], .nxt)) |v| {
                return v == vi and try rhs_preserves_domain(ec, vi, dom, args[1], check_val_kind);
            }
            if (state_var_with_phase(ir, args[1], .nxt)) |v| {
                return v == vi and try rhs_preserves_domain(ec, vi, dom, args[0], check_val_kind);
            }
            return false;
        },
        .in_set => {
            if (state_var_with_phase(ir, args[0], .nxt)) |v| {
                if (v != vi) return false;
                if (dom.kind == .scalar) {
                    const sv = (try eval_const_set(ec, args[1])) orelse return false;
                    return (try set_elem_val_kind(ec.pool, sv)) == dom.val_kind;
                }
                const d = (try set_expr_member_domain(ec, args[1])) orelse return false;
                if (!try domains_equal(ec.pool, dom, d)) return false;
                return !check_val_kind or dom.val_kind == .unknown or d.val_kind == dom.val_kind;
            }
            return false;
        },
        else => return false,
    }
}

const DomCheckFrame = struct {
    expr: ExprId,
    depth: u8,
    step: u8 = 0,
    is_and: bool = false,
    n_kids: u8 = 0,
};

fn push_dom_children(
    work: *[64]DomCheckFrame,
    wsp: *usize,
    parent: *DomCheckFrame,
    kids: []const ExprId,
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
        work[wsp.*] = .{ .expr = kids[k], .depth = depth };
        wsp.* += 1;
    }
    return true;
}

fn reduce_dom_frame(f: DomCheckFrame, res: *[64]bool, rsp: *usize) void {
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
    ec: EvalCtx,
    vi: u32,
    dom: VarDomain,
    check_val_kind: bool,
    work: *[64]DomCheckFrame,
    wsp: *usize,
    res: *[64]bool,
    rsp: *usize,
) error{OutOfMemory}!bool {
    const ir = &ec.model.ir;
    assert(wsp.* > 0);
    assert(rsp.* < res.len);
    assert(vi < ec.model.var_count);
    const f = &work[wsp.* - 1];
    switch (ir.tags[f.expr]) {
        .quant_ex => f.expr = ir.c[f.expr],
        .op_call => {
            const body = if (f.depth < max_inline_depth)
                inline_zero_arg_def(ec.model, f.expr)
            else
                null;
            if (body) |b| {
                f.expr = b;
                f.depth += 1;
            } else {
                wsp.* -= 1;
                res[rsp.*] = false;
                rsp.* += 1;
            }
        },
        .if_expr => {
            const br = [_]ExprId{ ir.b[f.expr], ir.c[f.expr] };
            if (!push_dom_children(work, wsp, f, &br, f.depth, false)) return false;
        },
        .op => {
            const op = ir.op_of(f.expr);
            const args = ir.ids_slice(ir.b[f.expr], ir.c[f.expr]);
            if (op == .and_ or op == .or_) {
                if (args.len == 0) {
                    wsp.* -= 1;
                    res[rsp.*] = false;
                    rsp.* += 1;
                } else if (!push_dom_children(work, wsp, f, args, f.depth, op == .and_)) {
                    return false;
                }
            } else {
                wsp.* -= 1;
                res[rsp.*] = try leaf_preserves_domain(ec, op, args, vi, dom, check_val_kind);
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
    ec: EvalCtx,
    root: ExprId,
    vi: u32,
    dom: VarDomain,
    check_val_kind: bool,
) error{OutOfMemory}!bool {
    assert(vi < ec.model.var_count);
    assert(dom.kind != .none);
    assert(dom.kind == .scalar or dom.keys != none);
    var work: [64]DomCheckFrame = undefined;
    var res: [64]bool = undefined;
    var wsp: usize = 1;
    var rsp: usize = 0;
    work[0] = .{ .expr = root, .depth = 0 };
    var steps: u32 = 0;
    while (wsp > 0 and steps < 512) : (steps += 1) {
        const f = work[wsp - 1];
        if (f.step == 1) {
            wsp -= 1;
            reduce_dom_frame(f, &res, &rsp);
            continue;
        }
        if (rsp >= res.len) return false;
        if (!try step_dom_open(ec, vi, dom, check_val_kind, &work, &wsp, &res, &rsp)) return false;
    }
    return wsp == 0 and rsp == 1 and res[0];
}

pub fn infer_var_domains(ec: EvalCtx) error{OutOfMemory}![max_por_vars]VarDomain {
    const model = ec.model;
    assert(model.var_count <= max_por_vars);
    assert(ec.pool.consistent());
    const err_len = ec.pool.err_msg.items.len;
    defer ec.pool.restore_err_len(err_len);
    var doms = try infer_init_domains(ec);
    var vi: u32 = 0;
    while (vi < model.var_count) : (vi += 1) {
        if (doms[vi].kind == .none) continue;
        var keep_vk = doms[vi].val_kind != .unknown;
        for (model.groups) |g| {
            if (g.kind != .action) continue;
            if (doms[vi].kind == .scalar) {
                if (!try action_preserves_domain(ec, g.root, vi, doms[vi], true)) {
                    doms[vi] = .{};
                    keep_vk = false;
                    break;
                }
            } else if (!try action_preserves_domain(ec, g.root, vi, doms[vi], false)) {
                doms[vi] = .{};
                keep_vk = false;
                break;
            } else if (keep_vk and !try action_preserves_domain(ec, g.root, vi, doms[vi], true)) {
                keep_vk = false;
            }
        }
        if (doms[vi].kind == .fcn_set and !keep_vk) doms[vi].val_kind = ValKind.unknown;
    }
    return doms;
}
