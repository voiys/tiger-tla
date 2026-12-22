//! Constant-domain evaluation and Init-time variable domain inference for POR over CoreIR.
//!
//! Zero imports of `ast.zig` or `eval.zig`. Uses `core_eval.eval_const_bounded` against
//! `model.ir.const_pool`.

const std = @import("std");
const assert = std.debug.assert;
const core_eval = @import("core_eval.zig");
const core_ir = @import("core_ir.zig");
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");
const por_types = @import("por_types.zig");

pub const EvalCtx = struct {
    gpa: std.mem.Allocator,
    model: *const core_ir.CoreModel,
    pool: *value.ValuePool,
    ctx: *stdlib.Ctx,
};

const CoreIr = core_ir.CoreIr;
const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;
const ValueId = value.ValueId;
const ValKind = por_types.ValKind;
const ValuePool = value.ValuePool;
const VarDomain = por_types.VarDomain;
const invalid = core_ir.invalid_id;
const none = value.none;
const max_inline_depth = por_types.max_inline_depth;
const max_por_vars = por_types.max_por_vars;

/// Maps an evaluator result to `null` on `EvalFailed`; `OutOfMemory` always propagates.
pub fn soft_val(pool: *const ValuePool, r: value.Error!ValueId) error{OutOfMemory}!?ValueId {
    assert(pool.consistent());
    const v = r catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return null,
    };
    assert(v != none);
    return v;
}

fn interval_bounds(e: value.Entry) struct { lo: i64, hi: i64 } {
    assert(e.tag == .interval);
    assert(e.i <= std.math.maxInt(i64));
    const hb: u64 = @as(u64, e.a) | (@as(u64, e.b) << 32);
    return .{ .lo = e.i, .hi = @bitCast(hb) };
}

pub fn value_val_kind(pool: *const ValuePool, v: ValueId) ValKind {
    assert(pool.consistent());
    assert(v != none);
    return switch (pool.tag(v)) {
        .bool_v => .bool_,
        .int_v => .int_,
        .str_v => .str_,
        else => .unknown,
    };
}

pub fn set_elem_val_kind(pool: *ValuePool, sv: ValueId) error{OutOfMemory}!ValKind {
    assert(pool.consistent());
    assert(sv != none);
    const e = pool.get(sv);
    if (e.tag == .interval) return .int_;
    if (!pool.is_set(sv) or !e.fin) return .unknown;
    const err_len = pool.err_msg.items.len;
    defer pool.restore_err_len(err_len);
    const es = pool.elems(sv) catch |err|
        return if (err == error.OutOfMemory) error.OutOfMemory else .unknown;
    const cnt = pool.elem_count(es);
    if (cnt == 0 or cnt > 256) return .unknown;
    var kind = value_val_kind(pool, pool.elem_at(es, 0));
    if (kind == .unknown) return .unknown;
    for (1..cnt) |i| {
        if (value_val_kind(pool, pool.elem_at(es, @intCast(i))) != kind) {
            kind = .unknown;
            break;
        }
    }
    return kind;
}

fn op_val_kind(op: core_ir.CoreOp) ValKind {
    return switch (op) {
        .and_,
        .or_,
        .not_op,
        .imp,
        .eqv,
        .eq,
        .ne,
        .lt,
        .le,
        .gt,
        .ge,
        .in_set,
        .not_in_set,
        .subseteq,
        => .bool_,
        .add, .sub, .mul, .neg, .div_floor, .mod_op, .pow_op => .int_,
        else => .unknown,
    };
}

pub fn expr_val_kind(
    ir: *const CoreIr,
    pool: *const ValuePool,
    id: ExprId,
    var_doms: *const [max_por_vars]VarDomain,
    at_kind: ValKind,
) ValKind {
    assert(id < ir.tags.len);
    assert(pool.consistent());
    return switch (ir.tags[id]) {
        .bool_lit, .quant_all, .quant_ex => .bool_,
        .int_lit => .int_,
        .str_lit => .str_,
        .const_val => value_val_kind(pool, ir.consts[ir.a[id]]),
        .state_var => if (ir.b[id] == 0 and ir.a[id] < max_por_vars and
            var_doms[ir.a[id]].kind == .scalar) var_doms[ir.a[id]].val_kind else .unknown,
        .local_ref => if (ir.syms[ir.a[id]].kind == .at_val) at_kind else .unknown,
        .fcn_apply => blk: {
            const f = ir.a[id];
            if (ir.tags[f] == .state_var and ir.b[f] == 0 and ir.a[f] < max_por_vars and
                var_doms[ir.a[f]].kind == .fcn_set) break :blk var_doms[ir.a[f]].val_kind;
            break :blk .unknown;
        },
        .op => op_val_kind(ir.op_of(id)),
        else => .unknown,
    };
}

/// Evaluates a closed, pure, level-0 CoreIR expression using `core_eval.eval_const_bounded`.
pub fn eval_const_pure(ec: EvalCtx, root: ExprId) error{OutOfMemory}!?ValueId {
    const ir = &ec.model.ir;
    assert(root < ir.tags.len);
    assert(ec.pool.consistent());
    const fl = ir.meta[root].flags;
    if (fl.level != 0 or fl.impure) return null;
    const err_len = ec.pool.err_msg.items.len;
    defer ec.pool.restore_err_len(err_len);
    return core_eval.eval_const_bounded(
        ec.gpa,
        ec.model,
        ec.pool,
        ec.ctx,
        root,
        por_types.const_eval_budget,
    ) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.MayErrorSoundnessViolation => unreachable,
    };
}

/// Conservatively returns true when `root` references any symbol in `syms` or contains an
/// unsupported/complex construct.
pub fn expr_uses_syms(ir: *const CoreIr, root: ExprId, syms: []const SymId) bool {
    assert(root < ir.tags.len);
    assert(syms.len <= por_types.max_bound_names);
    if (syms.len == 0) return false;
    var stack: [32]ExprId = undefined;
    var sp: usize = 1;
    stack[0] = root;
    var steps: u32 = 0;
    while (sp > 0 and steps < 64) : (steps += 1) {
        sp -= 1;
        const cur = stack[sp];
        switch (ir.tags[cur]) {
            .bool_lit, .int_lit, .str_lit, .const_val, .state_var => {},
            .local_ref => {
                const s = ir.a[cur];
                for (syms) |target| if (s == target) return true;
            },
            .op => {
                const args = ir.ids_slice(ir.b[cur], ir.c[cur]);
                if (sp + args.len > stack.len) return true;
                for (args) |arg| {
                    stack[sp] = arg;
                    sp += 1;
                }
            },
            else => return true,
        }
    }
    return sp > 0;
}

/// Conservatively returns true when `root` may refer to a state variable (used to guard
/// CoreIR `let_bind` / `op_call` parameters that could lose `.nxt` phase if aliased as `v'`).
pub fn expr_may_alias_state_var(ir: *const CoreIr, root: ExprId) bool {
    assert(root < ir.tags.len);
    assert(ir.tags.len == ir.meta.len);
    var stack: [32]ExprId = undefined;
    var sp: usize = 1;
    stack[0] = root;
    var steps: u32 = 0;
    while (sp > 0 and steps < 64) : (steps += 1) {
        sp -= 1;
        const cur = stack[sp];
        switch (ir.tags[cur]) {
            .bool_lit, .int_lit, .str_lit, .const_val => {},
            .local_ref => {
                const k = ir.syms[ir.a[cur]].kind;
                if (k == .let_val or k == .param_val or k == .at_val or k == .rec_fcn) {
                    return true;
                }
            },
            .state_var => return true,
            .op => {
                const args = ir.ids_slice(ir.b[cur], ir.c[cur]);
                if (sp + args.len > stack.len) return true;
                for (args) |arg| {
                    stack[sp] = arg;
                    sp += 1;
                }
            },
            else => return true,
        }
    }
    return sp > 0;
}

/// Resolves a zero-argument `op_call` to its `CoreDef.body` if pure/non-recursive.
pub fn inline_zero_arg_def(model: *const core_ir.CoreModel, id: ExprId) ?ExprId {
    const ir = &model.ir;
    assert(id < ir.tags.len);
    assert(ir.tags.len == ir.meta.len);
    if (ir.tags[id] != .op_call or ir.c[id] != 0) return null;
    const sinfo = ir.syms[ir.a[id]];
    if (sinfo.def_idx == invalid or sinfo.def_idx >= model.defs.len) return null;
    const def = model.defs[sinfo.def_idx];
    if (def.is_recursive or def.impure or def.params.len != 0) return null;
    return def.body;
}

pub fn eval_const_set(ec: EvalCtx, root: ExprId) error{OutOfMemory}!?ValueId {
    const ir = &ec.model.ir;
    assert(root < ir.tags.len);
    assert(ec.pool.consistent());
    var cur = root;
    var hop: u8 = 0;
    while (hop < max_inline_depth) : (hop += 1) {
        if (try eval_const_pure(ec, cur)) |v| {
            return if (ec.pool.is_set(v) and ec.pool.get(v).fin) v else null;
        }
        cur = inline_zero_arg_def(ec.model, cur) orelse return null;
    }
    return null;
}

fn record_fields_domain(
    pool: *ValuePool,
    fields: []const core_ir.CoreField,
) error{OutOfMemory}!?VarDomain {
    assert(pool.consistent());
    if (fields.len == 0 or fields.len > 64) return null;
    var strs: [64]ValueId = undefined;
    for (fields, 0..) |fd, i| {
        strs[i] = (try soft_val(pool, pool.mk_str(fd.name))) orelse return null;
    }
    const set_v = (try soft_val(pool, pool.mk_set(strs[0..fields.len]))) orelse return null;
    return .{ .kind = .rec_fields, .keys = set_v };
}

fn fcn_const_val_kind(
    pool: *ValuePool,
    v: ValueId,
    dv: ValueId,
) error{OutOfMemory}!ValKind {
    assert(pool.consistent());
    assert(v != none);
    assert(dv != none);
    const err_len = pool.err_msg.items.len;
    defer pool.restore_err_len(err_len);
    const es = pool.elems(dv) catch |e|
        return if (e == error.OutOfMemory) error.OutOfMemory else .unknown;
    const cnt = pool.elem_count(es);
    if (cnt == 0 or cnt > 256) return .unknown;
    const fv = pool.fcn_apply(v, pool.elem_at(es, 0)) catch |e|
        return if (e == error.OutOfMemory) error.OutOfMemory else .unknown;
    const vk = value_val_kind(pool, fv);
    if (vk == .unknown) return .unknown;
    for (1..cnt) |i| {
        const rv = pool.fcn_apply(v, pool.elem_at(es, @intCast(i))) catch |e|
            return if (e == error.OutOfMemory) error.OutOfMemory else .unknown;
        if (value_val_kind(pool, rv) != vk) return .unknown;
    }
    return vk;
}

fn const_val_domain(pool: *ValuePool, v: ValueId) error{OutOfMemory}!?VarDomain {
    assert(pool.consistent());
    assert(v != none);
    const tag = pool.tag(v);
    if (tag != .tuple and tag != .fcn and tag != .record) return null;
    const dv = (try soft_val(pool, pool.domain(v))) orelse return null;
    if (tag == .record) return .{ .kind = .rec_fields, .keys = dv };
    return .{ .kind = .fcn_set, .keys = dv, .val_kind = try fcn_const_val_kind(pool, v, dv) };
}

pub fn eval_fcn_const_domain(ec: EvalCtx, root: ExprId) error{OutOfMemory}!?VarDomain {
    const ir = &ec.model.ir;
    assert(root < ir.tags.len);
    assert(ec.pool.consistent());
    const err_len = ec.pool.err_msg.items.len;
    defer ec.pool.restore_err_len(err_len);
    var cur = root;
    var hop: u8 = 0;
    while (hop < max_inline_depth) : (hop += 1) {
        switch (ir.tags[cur]) {
            .op => if (ir.op_of(cur) == .tuple) {
                const len = ir.c[cur];
                if (len == 0) return .{ .kind = .fcn_set, .keys = ec.pool.empty_set };
                const iv = (try soft_val(ec.pool, ec.pool.mk_interval(1, @intCast(len)))) orelse
                    return null;
                return .{ .kind = .fcn_set, .keys = iv };
            },
            .fcn_def => {
                const fd = ir.fcn_defs[ir.a[cur]];
                const d = (try eval_const_set(ec, fd.set_expr)) orelse return null;
                const vk = expr_val_kind(
                    ir,
                    ec.pool,
                    fd.body,
                    &por_types.empty_var_domains,
                    .unknown,
                );
                return .{ .kind = .fcn_set, .keys = d, .val_kind = vk };
            },
            .record => {
                return try record_fields_domain(ec.pool, ir.fields_slice(ir.a[cur], ir.b[cur]));
            },
            .const_val => {
                if (try eval_const_pure(ec, cur)) |v| return try const_val_domain(ec.pool, v);
                return null;
            },
            .op_call => {
                if (try eval_const_pure(ec, cur)) |v| return try const_val_domain(ec.pool, v);
                cur = inline_zero_arg_def(ec.model, cur) orelse return null;
                continue;
            },
            else => return null,
        }
        return null;
    }
    return null;
}

pub fn set_contains_val(pool: *ValuePool, set_v: ValueId, val: ValueId) error{OutOfMemory}!bool {
    assert(set_v != none);
    assert(val != none);
    const err_len = pool.err_msg.items.len;
    defer pool.restore_err_len(err_len);
    return pool.contains(set_v, val) catch |e|
        if (e == error.OutOfMemory) return error.OutOfMemory else false;
}

pub fn is_set_subset(pool: *ValuePool, sub_v: ValueId, sup_v: ValueId) error{OutOfMemory}!bool {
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

pub fn domains_equal(pool: *ValuePool, a: VarDomain, b: VarDomain) error{OutOfMemory}!bool {
    assert(a.kind != .none);
    assert(b.kind != .none);
    if (a.kind != b.kind) return false;
    if (a.kind == .scalar) return a.val_kind != .unknown and a.val_kind == b.val_kind;
    assert(a.keys != none);
    assert(b.keys != none);
    const err_len = pool.err_msg.items.len;
    defer pool.restore_err_len(err_len);
    return pool.value_eq(a.keys, b.keys) catch |e|
        if (e == error.OutOfMemory) return error.OutOfMemory else false;
}

pub fn state_var_with_phase(ir: *const CoreIr, id: ExprId, phase: core_ir.Phase) ?u32 {
    assert(id < ir.tags.len);
    assert(ir.tags.len == ir.meta.len);
    if (ir.tags[id] != .state_var) return null;
    if (ir.b[id] != @backingInt(phase)) return null;
    return ir.a[id];
}

pub fn set_expr_member_domain(ec: EvalCtx, root: ExprId) error{OutOfMemory}!?VarDomain {
    const ir = &ec.model.ir;
    assert(root < ir.tags.len);
    assert(ec.pool.consistent());
    var cur = root;
    var hop: u8 = 0;
    while (hop < max_inline_depth) : (hop += 1) {
        switch (ir.tags[cur]) {
            .op => if (ir.op_of(cur) == .fcn_set and ir.c[cur] == 2) {
                const args = ir.ids_slice(ir.b[cur], ir.c[cur]);
                const d = (try eval_const_set(ec, args[0])) orelse return null;
                const rng = try eval_const_set(ec, args[1]);
                const vk: ValKind = if (rng) |rs| try set_elem_val_kind(ec.pool, rs) else .unknown;
                return .{ .kind = .fcn_set, .keys = d, .val_kind = vk };
            },
            .record_set => {
                return try record_fields_domain(ec.pool, ir.fields_slice(ir.a[cur], ir.b[cur]));
            },
            .op_call => {
                cur = inline_zero_arg_def(ec.model, cur) orelse return null;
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
    pool: *ValuePool,
    vi: u32,
    dom: VarDomain,
) error{OutOfMemory}!void {
    assert(vi < max_por_vars);
    assert(dom.kind != .none);
    assert(dom.kind == .scalar or dom.keys != none);
    if (conflicted[vi]) return;
    if (doms[vi].kind == .none) {
        doms[vi] = dom;
    } else if (!try domains_equal(pool, doms[vi], dom)) {
        conflicted[vi] = true;
        doms[vi] = .{};
    } else if (doms[vi].val_kind != dom.val_kind) {
        doms[vi].val_kind = .unknown;
    }
}

fn infer_init_constraint(
    ec: EvalCtx,
    op: core_ir.CoreOp,
    args: []const ExprId,
    doms: *[max_por_vars]VarDomain,
    conflicted: *[max_por_vars]bool,
) error{OutOfMemory}!void {
    const ir = &ec.model.ir;
    assert(args.len == 2);
    assert(ec.pool.consistent());
    if (op == .eq) {
        const pair: ?struct { vi: u32, rhs: ExprId } =
            if (state_var_with_phase(ir, args[0], .cur)) |vi|
                .{ .vi = vi, .rhs = args[1] }
            else if (state_var_with_phase(ir, args[1], .cur)) |vi|
                .{ .vi = vi, .rhs = args[0] }
            else
                null;
        if (pair) |pr| {
            if (try eval_fcn_const_domain(ec, pr.rhs)) |d| {
                try merge_init_domain(doms, conflicted, ec.pool, pr.vi, d);
            } else {
                const vk = expr_val_kind(
                    ir,
                    ec.pool,
                    pr.rhs,
                    &por_types.empty_var_domains,
                    .unknown,
                );
                if (vk != .unknown) {
                    try merge_init_domain(
                        doms,
                        conflicted,
                        ec.pool,
                        pr.vi,
                        .{ .kind = .scalar, .val_kind = vk },
                    );
                }
            }
        }
    } else if (op == .in_set) {
        if (state_var_with_phase(ir, args[0], .cur)) |vi| {
            if (try set_expr_member_domain(ec, args[1])) |d| {
                try merge_init_domain(doms, conflicted, ec.pool, vi, d);
            } else if (try eval_const_set(ec, args[1])) |sv| {
                const vk = try set_elem_val_kind(ec.pool, sv);
                if (vk != .unknown) {
                    try merge_init_domain(
                        doms,
                        conflicted,
                        ec.pool,
                        vi,
                        .{ .kind = .scalar, .val_kind = vk },
                    );
                }
            }
        }
    }
}

pub fn infer_init_domains(ec: EvalCtx) error{OutOfMemory}![max_por_vars]VarDomain {
    const model = ec.model;
    const ir = &model.ir;
    assert(model.var_count <= max_por_vars);
    assert(ec.pool.consistent());
    var doms = por_types.empty_var_domains;
    var conflicted: [max_por_vars]bool = @splat(false);
    var work: [128]struct { expr: ExprId, depth: u8 } = undefined;
    var wsp: usize = 0;
    for (model.groups) |g| {
        if (g.kind != .init) continue;
        if (wsp >= work.len) return por_types.empty_var_domains;
        work[wsp] = .{ .expr = g.root, .depth = 0 };
        wsp += 1;
    }
    var steps: u32 = 0;
    while (wsp > 0 and steps < 512) : (steps += 1) {
        wsp -= 1;
        const item = work[wsp];
        switch (ir.tags[item.expr]) {
            .op_call => if (item.depth < max_inline_depth and wsp < work.len) {
                if (inline_zero_arg_def(model, item.expr)) |body| {
                    work[wsp] = .{ .expr = body, .depth = item.depth + 1 };
                    wsp += 1;
                }
            },
            .op => {
                const op = ir.op_of(item.expr);
                const args = ir.ids_slice(ir.b[item.expr], ir.c[item.expr]);
                if (op == .and_) {
                    for (args) |arg| {
                        if (wsp >= work.len) return por_types.empty_var_domains;
                        work[wsp] = .{ .expr = arg, .depth = item.depth };
                        wsp += 1;
                    }
                } else if ((op == .eq or op == .in_set) and args.len == 2) {
                    try infer_init_constraint(ec, op, args, &doms, &conflicted);
                }
            },
            else => {},
        }
    }
    return doms;
}
