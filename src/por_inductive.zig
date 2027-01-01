//! Certified per-conjunct inductive TypeOK pruning over CoreIR for POR.
//!
//! Splits invariants into top-level conjuncts and certifies typing conjuncts (`v \in S`,
//! `f \in [Dom -> Cod]`, `s \subseteq U`, `s \in SUBSET U`) via Initiation (`Init => I_j`)
//! and Full Consecution (`\forall a : I_j /\ a => I_j'`). Certified inductive conjuncts hold
//! on every reachable state and are excluded from `non_ind_inv_read_mask`. Zero recursion.

const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const por_domains = @import("por_domains.zig");
const por_types = @import("por_types.zig");
const value = @import("value.zig");

const CoreIr = core_ir.CoreIr;
const CoreOp = core_ir.CoreOp;
const EvalCtx = por_domains.EvalCtx;
const ExprId = core_ir.ExprId;
const PinsGroup = core_ir.PinsGroup;
const SymId = core_ir.SymId;
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const eval_const_pure = por_domains.eval_const_pure;
const eval_const_set = por_domains.eval_const_set;
const inline_zero_arg_def = por_domains.inline_zero_arg_def;
const invalid = core_ir.invalid_id;
const max_inline_depth = por_types.max_inline_depth;
const none = value.none;
const set_contains_val = por_domains.set_contains_val;
const state_var_with_phase = por_domains.state_var_with_phase;

fn is_set_subset(pool: *ValuePool, sub_v: ValueId, sup_v: ValueId) error{OutOfMemory}!bool {
    assert(sub_v != none);
    assert(sup_v != none);
    if (sub_v == sup_v) return true;
    const tag = pool.tag(sub_v);
    if (tag == .fcn_set or tag == .subset) return false;
    return por_domains.is_set_subset(pool, sub_v, sup_v);
}

const Oom = error{OutOfMemory};
pub const max_conjuncts: usize = 128;

pub const TypingKind = enum(u8) { scalar, fcn_set, subset };

pub const TypingSpec = struct {
    kind: TypingKind,
    var_idx: u32,
    dom: ValueId = none,
    target: ValueId = none,
};

const BoundVar = struct {
    sym: SymId,
    dom: ValueId = none,
    val: ValueId = none,
};

const GuardBounds = por_types.GuardBounds;
const ScalarBounds = por_types.ScalarBounds;

/// Flattens top-level `/\` and zero-arg pure `op_call`s into conjunct expressions.
/// Returns `null` if the conjunct limit is exceeded.
pub fn flatten_conjuncts(
    model: *const core_ir.CoreModel,
    root: ExprId,
    out: *[max_conjuncts]ExprId,
) ?usize {
    const ir = &model.ir;
    assert(root < ir.tags.len);
    assert(out.len == max_conjuncts);
    var work: [max_conjuncts]struct { expr: ExprId, depth: u8 } = undefined;
    var wsp: usize = 1;
    work[0] = .{ .expr = root, .depth = 0 };
    var n: usize = 0;
    var steps: u32 = 0;
    while (wsp > 0 and steps < 512) : (steps += 1) {
        wsp -= 1;
        const it = work[wsp];
        if (ir.tags[it.expr] == .op_call and it.depth < max_inline_depth) {
            if (inline_zero_arg_def(model, it.expr)) |body| {
                if (wsp >= work.len) return null;
                work[wsp] = .{ .expr = body, .depth = it.depth + 1 };
                wsp += 1;
                continue;
            }
        }
        if (ir.tags[it.expr] == .op and ir.op_of(it.expr) == .and_) {
            const args = ir.ids_slice(ir.b[it.expr], ir.c[it.expr]);
            if (wsp + args.len > work.len) return null;
            var k = args.len;
            while (k > 0) {
                k -= 1;
                work[wsp] = .{ .expr = args[k], .depth = it.depth };
                wsp += 1;
            }
            continue;
        }
        if (n >= max_conjuncts) return null;
        out[n] = it.expr;
        n += 1;
    }
    if (wsp > 0) return null;
    return n;
}

fn eval_const_type_set(ec: EvalCtx, root: ExprId) Oom!?ValueId {
    assert(root < ec.model.ir.tags.len);
    assert(ec.pool.consistent());
    var cur = root;
    var hop: u8 = 0;
    while (hop < max_inline_depth) : (hop += 1) {
        if (try eval_const_pure(ec, cur)) |v| {
            return if (ec.pool.is_set(v)) v else null;
        }
        cur = inline_zero_arg_def(ec.model, cur) orelse return null;
    }
    return null;
}

/// Classifies a conjunct as a candidate typing invariant (`v \in S`, `f \in [D -> C]`,
/// `s \subseteq U`, or `s \in SUBSET U`). Deliberately ignores inequalities (`>=`, `<=`, etc.).
pub fn classify_typing_conjunct(ec: EvalCtx, expr: ExprId) Oom!?TypingSpec {
    const ir = &ec.model.ir;
    assert(expr < ir.tags.len);
    assert(ec.pool.consistent());
    if (ir.tags[expr] != .op) return null;
    const op = ir.op_of(expr);
    const args = ir.ids_slice(ir.b[expr], ir.c[expr]);
    if (args.len != 2) return null;
    const vi = state_var_with_phase(ir, args[0], .cur) orelse return null;
    if (op == .subseteq) {
        const u = (try eval_const_type_set(ec, args[1])) orelse return null;
        return .{ .kind = .subset, .var_idx = vi, .target = u };
    }
    if (op != .in_set) return null;
    var rhs = args[1];
    var hop: u8 = 0;
    while (hop < max_inline_depth and ir.tags[rhs] == .op_call) : (hop += 1) {
        rhs = inline_zero_arg_def(ec.model, rhs) orelse break;
    }
    if (ir.tags[rhs] == .op) {
        const rop = ir.op_of(rhs);
        const rargs = ir.ids_slice(ir.b[rhs], ir.c[rhs]);
        if (rop == .fcn_set and rargs.len == 2) {
            const dom = (try eval_const_set(ec, rargs[0])) orelse return null;
            const cod = (try eval_const_type_set(ec, rargs[1])) orelse return null;
            return .{ .kind = .fcn_set, .var_idx = vi, .dom = dom, .target = cod };
        }
        if (rop == .powerset and rargs.len == 1) {
            const u = (try eval_const_type_set(ec, rargs[0])) orelse return null;
            return .{ .kind = .subset, .var_idx = vi, .target = u };
        }
    }
    if (try eval_const_type_set(ec, rhs)) |sv| {
        const e = ec.pool.get(sv);
        if (e.tag == .fcn_set) {
            return .{ .kind = .fcn_set, .var_idx = vi, .dom = e.a, .target = e.b };
        }
        if (e.tag == .subset) return .{ .kind = .subset, .var_idx = vi, .target = e.a };
        if (e.fin) return .{ .kind = .scalar, .var_idx = vi, .target = sv };
    }
    return null;
}

fn find_bound(bounds: []const BoundVar, sym: SymId) ?BoundVar {
    assert(sym != invalid);
    assert(bounds.len <= 32);
    var k = bounds.len;
    while (k > 0) {
        k -= 1;
        if (bounds[k].sym == sym) return bounds[k];
    }
    return null;
}

fn eval_int_const(ec: EvalCtx, id: ExprId) Oom!?i64 {
    assert(id < ec.model.ir.tags.len);
    assert(ec.pool.consistent());
    const v = (try eval_const_pure(ec, id)) orelse return null;
    if (ec.pool.tag(v) != .int_v) return null;
    return ec.pool.int_of(v);
}

fn interval_of_set(pool: *const ValuePool, sv: ValueId) ?struct { lo: i64, hi: i64 } {
    assert(sv != none);
    assert(pool.consistent());
    const e = pool.get(sv);
    if (e.tag != .interval) return null;
    const hi: i64 = @bitCast(@as(u64, e.a) | (@as(u64, e.b) << 32));
    if (e.i > hi) return null;
    return .{ .lo = e.i, .hi = hi };
}

/// Checks if a record literal `[f1 |-> e1, ...]` with bounded/constant fields belongs to `set_v`
/// (which may be a `.rec_set` or a `.cup` tree of `.rec_set`s like `Messages` in Commit/TwoPhase).
fn record_expr_in_set(
    ec: EvalCtx,
    rec_expr: ExprId,
    set_v: ValueId,
    bounds: []const BoundVar,
) Oom!bool {
    const ir = &ec.model.ir;
    assert(rec_expr < ir.tags.len);
    assert(ir.tags[rec_expr] == .record);
    const fds = ir.fields_slice(ir.a[rec_expr], ir.b[rec_expr]);
    var stack: [16]ValueId = undefined;
    var sp: usize = 1;
    stack[0] = set_v;
    var steps: u32 = 0;
    while (sp > 0 and steps < 32) : (steps += 1) {
        sp -= 1;
        const sv = stack[sp];
        const e = ec.pool.get(sv);
        if (e.tag == .cup) {
            if (sp + 2 <= stack.len) {
                stack[sp] = e.a;
                stack[sp + 1] = e.b;
                sp += 2;
            }
            continue;
        }
        if (e.tag != .rec_set or e.n != fds.len) continue;
        if (try record_fields_match_rec_set(ec, fds, sv, bounds)) return true;
    }
    return false;
}

fn field_leaf_in_set(
    ec: EvalCtx,
    expr: ExprId,
    fset: ValueId,
    bounds: []const BoundVar,
) Oom!bool {
    const ir = &ec.model.ir;
    assert(expr < ir.tags.len);
    assert(fset != none);
    if (try eval_const_pure(ec, expr)) |cv| return try set_contains_val(ec.pool, fset, cv);
    if (ir.tags[expr] == .local_ref) {
        const bv = find_bound(bounds, ir.a[expr]) orelse return false;
        if (bv.val != none) return try set_contains_val(ec.pool, fset, bv.val);
        if (bv.dom != none) return try is_set_subset(ec.pool, bv.dom, fset);
    }
    return false;
}

fn record_fields_match_rec_set(
    ec: EvalCtx,
    fds: []const core_ir.CoreField,
    rec_set: ValueId,
    bounds: []const BoundVar,
) Oom!bool {
    const pool = ec.pool;
    assert(pool.tag(rec_set) == .rec_set);
    assert(pool.get(rec_set).n == fds.len);
    const n: u32 = @intCast(fds.len);
    for (fds) |fd| {
        var fset: ValueId = none;
        for (0..n) |j| {
            if (pool.kid(rec_set, @intCast(j)) == fd.name) {
                fset = pool.kid(rec_set, n + @as(u32, @intCast(j)));
                break;
            }
        }
        if (fset == none) return false;
        if (!try field_leaf_in_set(ec, fd.expr, fset, bounds)) return false;
    }
    return true;
}

const InSetItem = struct { expr: ExprId, set_v: ValueId, depth: u8 };

/// Checks if expression `expr` provably evaluates into constant set `target_set` under
/// Induction Hypothesis (`ih_spec`, when checking consecution) and `gbounds`.
fn expr_in_set_simple(
    ec: EvalCtx,
    root: ExprId,
    target_set: ValueId,
    bounds: []const BoundVar,
    ih_spec: ?TypingSpec,
    gbounds: ?ScalarBounds,
) Oom!bool {
    assert(root < ec.model.ir.tags.len);
    assert(target_set != none);
    var work: [32]InSetItem = undefined;
    var wsp: usize = 1;
    work[0] = .{ .expr = root, .set_v = target_set, .depth = 0 };
    var steps: u32 = 0;
    while (wsp > 0 and steps < 64) : (steps += 1) {
        wsp -= 1;
        const it = work[wsp];
        const ok = try check_one_in_set(
            ec,
            it.expr,
            it.set_v,
            it.depth,
            bounds,
            ih_spec,
            gbounds,
            &work,
            &wsp,
        );
        if (!ok) return false;
    }
    return wsp == 0;
}

fn check_one_in_set(
    ec: EvalCtx,
    expr: ExprId,
    set_v: ValueId,
    depth: u8,
    bounds: []const BoundVar,
    ih_spec: ?TypingSpec,
    gbounds: ?ScalarBounds,
    work: *[32]InSetItem,
    wsp: *usize,
) Oom!bool {
    const ir = &ec.model.ir;
    assert(expr < ir.tags.len);
    assert(set_v != none);
    if (try eval_const_pure(ec, expr)) |cv| {
        return try set_contains_val(ec.pool, set_v, cv);
    }
    switch (ir.tags[expr]) {
        .local_ref => return try check_local_in_set(ec, ir.a[expr], set_v, bounds, ih_spec),
        .state_var => {
            if (ih_spec) |ih| {
                if (ih.kind == .scalar and ir.b[expr] == 0 and ir.a[expr] == ih.var_idx) {
                    return try is_set_subset(ec.pool, ih.target, set_v);
                }
            }
            return false;
        },
        .fcn_apply => return try check_fcn_apply_ih(ec, expr, set_v, ih_spec),
        .if_expr => {
            if (wsp.* + 2 > work.len or depth >= max_inline_depth) return false;
            work[wsp.*] = .{ .expr = ir.b[expr], .set_v = set_v, .depth = depth + 1 };
            work[wsp.* + 1] = .{ .expr = ir.c[expr], .set_v = set_v, .depth = depth + 1 };
            wsp.* += 2;
            return true;
        },
        .choose => {
            const dom = (try eval_const_set(ec, ir.b[expr])) orelse return false;
            return try is_set_subset(ec.pool, dom, set_v);
        },
        .record => return try record_expr_in_set(ec, expr, set_v, bounds),
        .fcn_def => return try check_fcn_def_in_set(ec, expr, set_v, depth, work, wsp),
        .except_one => return check_nested_except_in_set(ec, expr, set_v, depth, work, wsp),
        .op_call => {
            if (depth >= max_inline_depth or wsp.* >= work.len) return false;
            const body = inline_zero_arg_def(ec.model, expr) orelse return false;
            work[wsp.*] = .{ .expr = body, .set_v = set_v, .depth = depth + 1 };
            wsp.* += 1;
            return true;
        },
        .op => return try check_arith_in_set(ec, expr, set_v, ih_spec, gbounds),
        else => return false,
    }
}

fn check_local_in_set(
    ec: EvalCtx,
    sym: SymId,
    set_v: ValueId,
    bounds: []const BoundVar,
    ih_spec: ?TypingSpec,
) Oom!bool {
    assert(sym < ec.model.ir.syms.len);
    assert(set_v != none);
    if (ec.model.ir.syms[sym].kind == .at_val) {
        if (ih_spec) |ih| {
            if (ih.kind == .fcn_set) return try is_set_subset(ec.pool, ih.target, set_v);
        }
        return false;
    }
    const bv = find_bound(bounds, sym) orelse return false;
    if (bv.val != none) return try set_contains_val(ec.pool, set_v, bv.val);
    if (bv.dom != none) return try is_set_subset(ec.pool, bv.dom, set_v);
    return false;
}

fn check_fcn_apply_ih(ec: EvalCtx, expr: ExprId, set_v: ValueId, ih_spec: ?TypingSpec) Oom!bool {
    const ir = &ec.model.ir;
    assert(ir.tags[expr] == .fcn_apply);
    assert(set_v != none);
    const ih = ih_spec orelse return false;
    if (ih.kind != .fcn_set) return false;
    if (state_var_with_phase(ir, ir.a[expr], .cur) != ih.var_idx) return false;
    return try is_set_subset(ec.pool, ih.target, set_v);
}

fn check_fcn_def_in_set(
    ec: EvalCtx,
    expr: ExprId,
    set_v: ValueId,
    depth: u8,
    work: *[32]InSetItem,
    wsp: *usize,
) Oom!bool {
    const ir = &ec.model.ir;
    assert(ir.tags[expr] == .fcn_def);
    assert(set_v != none);
    const e = ec.pool.get(set_v);
    if (e.tag != .fcn_set or depth >= max_inline_depth or wsp.* >= work.len) return false;
    const fd = ir.fcn_defs[ir.a[expr]];
    if (fd.rec_sym != invalid) return false;
    const dom = (try eval_const_set(ec, fd.set_expr)) orelse return false;
    const err_len = ec.pool.err_msg.items.len;
    defer ec.pool.restore_err_len(err_len);
    const dom_eq = ec.pool.value_eq(dom, e.a) catch |err|
        return if (err == error.OutOfMemory) error.OutOfMemory else false;
    if (!dom_eq) return false;
    work[wsp.*] = .{ .expr = fd.body, .set_v = e.b, .depth = depth + 1 };
    wsp.* += 1;
    return true;
}

fn check_nested_except_in_set(
    ec: EvalCtx,
    expr: ExprId,
    set_v: ValueId,
    depth: u8,
    work: *[32]InSetItem,
    wsp: *usize,
) bool {
    const ir = &ec.model.ir;
    assert(ir.tags[expr] == .except_one);
    assert(set_v != none);
    const e = ec.pool.get(set_v);
    if (e.tag != .fcn_set or depth >= max_inline_depth) return false;
    var cur = expr;
    var steps: u32 = 0;
    while (ir.tags[cur] == .except_one and steps < 16) : (steps += 1) {
        const es = ir.except_steps[ir.a[cur]];
        if (wsp.* >= work.len) return false;
        work[wsp.*] = .{ .expr = es.val_expr, .set_v = e.b, .depth = depth + 1 };
        wsp.* += 1;
        cur = es.base;
    }
    return ir.tags[cur] == .local_ref and ir.syms[ir.a[cur]].kind == .at_val;
}

fn check_arith_in_set(
    ec: EvalCtx,
    expr: ExprId,
    set_v: ValueId,
    ih_spec: ?TypingSpec,
    gbounds: ?ScalarBounds,
) Oom!bool {
    const ir = &ec.model.ir;
    assert(ir.tags[expr] == .op);
    assert(set_v != none);
    const op = ir.op_of(expr);
    const args = ir.ids_slice(ir.b[expr], ir.c[expr]);
    if (args.len != 2) return false;
    if (op == .mod_op) {
        const m = (try eval_int_const(ec, args[1])) orelse return false;
        if (m <= 0) return false;
        const iv = interval_of_set(ec.pool, set_v) orelse return false;
        return iv.lo <= 0 and (m - 1) <= iv.hi;
    }
    if (op != .add and op != .sub) return false;
    const ih = ih_spec orelse return false;
    const gb = gbounds orelse return false;
    const iv = interval_of_set(ec.pool, set_v) orelse return false;
    if (!try is_set_subset(ec.pool, ih.target, set_v)) return false;
    var delta: i64 = 0;
    var base_ok = false;
    if (try eval_int_const(ec, args[1])) |c| {
        if (op == .sub and c == std.math.minInt(i64)) return false;
        delta = if (op == .add) c else -c;
        base_ok = is_ih_self_expr(ir, args[0], ih);
    } else if (op == .add) {
        if (try eval_int_const(ec, args[0])) |c| {
            delta = c;
            base_ok = is_ih_self_expr(ir, args[1], ih);
        }
    }
    if (!base_ok or delta == 0) return false;
    return gb.allows_add(delta, iv.lo, iv.hi);
}

fn is_ih_self_expr(ir: *const CoreIr, id: ExprId, ih: TypingSpec) bool {
    assert(id < ir.tags.len);
    assert(ih.target != none);
    if (ih.kind == .scalar) return state_var_with_phase(ir, id, .cur) == ih.var_idx;
    if (ih.kind == .fcn_set) {
        return ir.tags[id] == .local_ref and ir.syms[ir.a[id]].kind == .at_val;
    }
    return false;
}

fn rhs_preserves_typing(
    ec: EvalCtx,
    spec: TypingSpec,
    rhs: ExprId,
    bounds: []const BoundVar,
    gbounds: GuardBounds,
    is_init: bool,
) Oom!bool {
    const ir = &ec.model.ir;
    assert(rhs < ir.tags.len);
    assert(spec.target != none);
    const ih: ?TypingSpec = if (is_init) null else spec;
    if (!is_init and state_var_with_phase(ir, rhs, .cur) == spec.var_idx) return true;
    switch (spec.kind) {
        .scalar => return try expr_in_set_simple(ec, rhs, spec.target, bounds, ih, gbounds.scalar),
        .fcn_set => return try rhs_preserves_fcn(ec, spec, rhs, bounds, gbounds, ih),
        .subset => return try rhs_preserves_subset(ec, spec, rhs, bounds, is_init),
    }
}

fn const_fcn_in_spec(pool: *ValuePool, cv: ValueId, dom: ValueId, target: ValueId) Oom!bool {
    assert(cv != none);
    assert(dom != none);
    const tag = pool.tag(cv);
    if (tag != .fcn and tag != .tuple and tag != .record) return false;
    const err_len = pool.err_msg.items.len;
    defer pool.restore_err_len(err_len);
    const dv = pool.domain(cv) catch |err|
        return if (err == error.OutOfMemory) error.OutOfMemory else false;
    const deq = pool.value_eq(dv, dom) catch |err|
        return if (err == error.OutOfMemory) error.OutOfMemory else false;
    if (!deq) return false;
    const es = pool.elems(dv) catch |err|
        return if (err == error.OutOfMemory) error.OutOfMemory else false;
    const cnt = pool.elem_count(es);
    if (cnt > 256) return false;
    for (0..cnt) |i| {
        const fv = pool.fcn_apply(cv, pool.elem_at(es, @intCast(i))) catch |err|
            return if (err == error.OutOfMemory) error.OutOfMemory else false;
        if (!try set_contains_val(pool, target, fv)) return false;
    }
    return true;
}

fn rhs_preserves_fcn(
    ec: EvalCtx,
    spec: TypingSpec,
    rhs: ExprId,
    bounds: []const BoundVar,
    gbounds: GuardBounds,
    ih: ?TypingSpec,
) Oom!bool {
    const ir = &ec.model.ir;
    assert(spec.kind == .fcn_set);
    assert(spec.dom != none);
    if (try eval_const_pure(ec, rhs)) |cv| {
        return try const_fcn_in_spec(ec.pool, cv, spec.dom, spec.target);
    }
    if (ir.tags[rhs] == .fcn_def) {
        const fd = ir.fcn_defs[ir.a[rhs]];
        if (fd.rec_sym != invalid) return false;
        const dom = (try eval_const_set(ec, fd.set_expr)) orelse return false;
        const err_len = ec.pool.err_msg.items.len;
        defer ec.pool.restore_err_len(err_len);
        const deq = ec.pool.value_eq(dom, spec.dom) catch |err|
            return if (err == error.OutOfMemory) error.OutOfMemory else false;
        if (!deq) return false;
        var nb: [32]BoundVar = undefined;
        if (bounds.len >= nb.len) return false;
        @memcpy(nb[0..bounds.len], bounds);
        nb[bounds.len] = .{ .sym = fd.sym, .dom = dom };
        return try expr_in_set_simple(
            ec,
            fd.body,
            spec.target,
            nb[0 .. bounds.len + 1],
            ih,
            null,
        );
    }
    if (ih != null and ir.tags[rhs] == .except_one) {
        return try except_chain_preserves_fcn(ec, spec, rhs, bounds, gbounds);
    }
    return false;
}

fn except_chain_preserves_fcn(
    ec: EvalCtx,
    spec: TypingSpec,
    root: ExprId,
    bounds: []const BoundVar,
    gbounds: GuardBounds,
) Oom!bool {
    const ir = &ec.model.ir;
    assert(spec.kind == .fcn_set);
    assert(ir.tags[root] == .except_one);
    var cur = root;
    var steps: u32 = 0;
    while (ir.tags[cur] == .except_one and steps < 32) : (steps += 1) {
        const es = ir.except_steps[ir.a[cur]];
        const key_gb: ?ScalarBounds = if (!es.is_field)
            gbounds.for_key(ir, es.key_or_field)
        else
            null;
        if (!try expr_in_set_simple(ec, es.val_expr, spec.target, bounds, spec, key_gb)) {
            return false;
        }
        cur = es.base;
    }
    return state_var_with_phase(ir, cur, .cur) == spec.var_idx;
}

fn rhs_preserves_subset(
    ec: EvalCtx,
    spec: TypingSpec,
    rhs: ExprId,
    bounds: []const BoundVar,
    is_init: bool,
) Oom!bool {
    const ir = &ec.model.ir;
    assert(spec.kind == .subset);
    assert(spec.target != none);
    if (try eval_const_set(ec, rhs)) |sv| {
        return try is_set_subset(ec.pool, sv, spec.target);
    }
    if (ir.tags[rhs] != .op) return false;
    const op = ir.op_of(rhs);
    const args = ir.ids_slice(ir.b[rhs], ir.c[rhs]);
    if (op == .set_enum) return try set_enum_in_universe(ec, args, spec.target, bounds);
    if (is_init or args.len != 2) return false;
    if (op == .set_diff and state_var_with_phase(ir, args[0], .cur) == spec.var_idx) return true;
    if (op == .cap and (state_var_with_phase(ir, args[0], .cur) == spec.var_idx or
        state_var_with_phase(ir, args[1], .cur) == spec.var_idx)) return true;
    if (op == .cup) {
        const other: ExprId = if (state_var_with_phase(ir, args[0], .cur) == spec.var_idx)
            args[1]
        else if (state_var_with_phase(ir, args[1], .cur) == spec.var_idx)
            args[0]
        else
            return false;
        if (try eval_const_set(ec, other)) |sv| {
            return try is_set_subset(ec.pool, sv, spec.target);
        }
        if (ir.tags[other] == .op and ir.op_of(other) == .set_enum) {
            const se_args = ir.ids_slice(ir.b[other], ir.c[other]);
            return try set_enum_in_universe(ec, se_args, spec.target, bounds);
        }
    }
    return false;
}

fn set_enum_in_universe(
    ec: EvalCtx,
    elems: []const ExprId,
    univ: ValueId,
    bounds: []const BoundVar,
) Oom!bool {
    assert(univ != none);
    assert(ec.pool.consistent());
    for (elems) |el| {
        if (!try expr_in_set_simple(ec, el, univ, bounds, null, null)) return false;
    }
    return true;
}

fn collect_conj_guards(
    ec: EvalCtx,
    spec: TypingSpec,
    conj_args: []const ExprId,
    gbounds: *GuardBounds,
) Oom!void {
    const ir = &ec.model.ir;
    assert(spec.target != none);
    assert(ec.pool.consistent());
    for (conj_args) |c| {
        if (ir.tags[c] != .op) continue;
        const op = ir.op_of(c);
        if (op != .lt and op != .le and op != .gt and op != .ge) continue;
        const a = ir.ids_slice(ir.b[c], ir.c[c]);
        if (a.len != 2) continue;
        if (spec.kind == .scalar and state_var_with_phase(ir, a[0], .cur) == spec.var_idx) {
            if (try eval_int_const(ec, a[1])) |iv| gbounds.scalar.note_cmp(op, iv);
        } else if (spec.kind == .fcn_set and ir.tags[a[0]] == .fcn_apply and
            state_var_with_phase(ir, ir.a[a[0]], .cur) == spec.var_idx)
        {
            if (try eval_int_const(ec, a[1])) |iv| gbounds.note_key_cmp(ir, ir.b[a[0]], op, iv);
        }
    }
}

const CheckFrame = struct {
    expr: ExprId,
    depth: u8,
    step: u8 = 0,
    is_and: bool = false,
    n_kids: u8 = 0,
    pop_bounds: u8 = 0,
    saved_gb: GuardBounds = .{},
};

fn check_formula_preserves(
    ec: EvalCtx,
    root: ExprId,
    spec: TypingSpec,
    is_init: bool,
) Oom!bool {
    assert(root < ec.model.ir.tags.len);
    assert(spec.target != none);
    var work: [64]CheckFrame = undefined;
    var res: [64]bool = undefined;
    var bounds: [32]BoundVar = undefined;
    var wsp: usize = 1;
    var rsp: usize = 0;
    var bsp: usize = 0;
    var gb: GuardBounds = .{};
    work[0] = .{ .expr = root, .depth = 0 };
    var steps: u32 = 0;
    while (wsp > 0 and steps < 512) : (steps += 1) {
        const f = work[wsp - 1];
        if (f.step == 1) {
            wsp -= 1;
            bsp -= f.pop_bounds;
            gb = f.saved_gb;
            var acc = !f.is_and;
            for (0..f.n_kids) |_| {
                rsp -= 1;
                acc = if (f.is_and) (acc or res[rsp]) else (acc and res[rsp]);
            }
            res[rsp] = acc;
            rsp += 1;
            continue;
        }
        if (rsp >= res.len) return false;
        if (!try step_check_open(ec, spec, is_init, &work, &wsp, &res, &rsp, &bounds, &bsp, &gb)) {
            return false;
        }
    }
    return wsp == 0 and rsp == 1 and res[0];
}

fn step_check_open(
    ec: EvalCtx,
    spec: TypingSpec,
    is_init: bool,
    work: *[64]CheckFrame,
    wsp: *usize,
    res: *[64]bool,
    rsp: *usize,
    bounds: *[32]BoundVar,
    bsp: *usize,
    gb: *GuardBounds,
) Oom!bool {
    const ir = &ec.model.ir;
    assert(wsp.* > 0);
    assert(rsp.* < res.len);
    const f = &work[wsp.* - 1];
    switch (ir.tags[f.expr]) {
        .let_bind, .quant_ex => |tag| {
            const bvar: BoundVar = if (tag == .let_bind)
                .{ .sym = ir.a[f.expr], .val = (try eval_const_pure(ec, ir.b[f.expr])) orelse none }
            else
                .{ .sym = ir.a[f.expr], .dom = (try eval_const_set(ec, ir.b[f.expr])) orelse none };
            if (bsp.* >= bounds.len or wsp.* >= work.len) return false;
            bounds[bsp.*] = bvar;
            bsp.* += 1;
            const child = ir.c[f.expr];
            f.step = 1;
            f.is_and = true;
            f.n_kids = 1;
            f.pop_bounds = 1;
            f.saved_gb = gb.*;
            work[wsp.*] = .{ .expr = child, .depth = f.depth };
            wsp.* += 1;
            return true;
        },
        .op_call => return try step_check_op_call(ec, f, work, wsp, res, rsp, bounds, bsp, gb),
        .if_expr => {
            const br = [_]ExprId{ ir.b[f.expr], ir.c[f.expr] };
            return push_check_kids(work, wsp, f, &br, f.depth, false, gb.*);
        },
        .op => {
            const op = ir.op_of(f.expr);
            const args = ir.ids_slice(ir.b[f.expr], ir.c[f.expr]);
            if (op == .and_ or op == .or_) {
                if (args.len == 0) {
                    wsp.* -= 1;
                    res[rsp.*] = false;
                    rsp.* += 1;
                    return true;
                }
                const saved = gb.*;
                if (op == .and_ and !is_init) try collect_conj_guards(ec, spec, args, gb);
                return push_check_kids(work, wsp, f, args, f.depth, op == .and_, saved);
            }
            wsp.* -= 1;
            res[rsp.*] = try leaf_preserves(ec, spec, op, args, bounds[0..bsp.*], gb.*, is_init);
            rsp.* += 1;
            return true;
        },
        else => {
            wsp.* -= 1;
            res[rsp.*] = false;
            rsp.* += 1;
            return true;
        },
    }
}

fn step_check_op_call(
    ec: EvalCtx,
    f: *CheckFrame,
    work: *[64]CheckFrame,
    wsp: *usize,
    res: *[64]bool,
    rsp: *usize,
    bounds: *[32]BoundVar,
    bsp: *usize,
    gb: *GuardBounds,
) Oom!bool {
    const ir = &ec.model.ir;
    assert(ir.tags[f.expr] == .op_call);
    assert(wsp.* > 0);
    const args = ir.ids_slice(ir.b[f.expr], ir.c[f.expr]);
    const sinfo = ir.syms[ir.a[f.expr]];
    if (f.depth >= max_inline_depth or sinfo.def_idx == invalid or
        sinfo.def_idx >= ec.model.defs.len)
    {
        wsp.* -= 1;
        res[rsp.*] = false;
        rsp.* += 1;
        return true;
    }
    const def = ec.model.defs[sinfo.def_idx];
    const prms = ir.syms_slice(def.params.start, def.params.len);
    if (def.is_recursive or def.impure or prms.len != args.len or
        bsp.* + prms.len > bounds.len or wsp.* >= work.len)
    {
        wsp.* -= 1;
        res[rsp.*] = false;
        rsp.* += 1;
        return true;
    }
    for (prms, args) |prm, arg| {
        const cv = (try eval_const_pure(ec, arg)) orelse none;
        const dm = if (ir.tags[arg] == .local_ref)
            (if (find_bound(bounds[0..bsp.*], ir.a[arg])) |bv| bv.dom else none)
        else
            none;
        bounds[bsp.*] = .{ .sym = prm, .dom = dm, .val = cv };
        bsp.* += 1;
    }
    f.step = 1;
    f.is_and = true;
    f.n_kids = 1;
    f.pop_bounds = @intCast(prms.len);
    f.saved_gb = gb.*;
    work[wsp.*] = .{ .expr = def.body, .depth = f.depth + 1 };
    wsp.* += 1;
    return true;
}

fn push_check_kids(
    work: *[64]CheckFrame,
    wsp: *usize,
    parent: *CheckFrame,
    kids: []const ExprId,
    depth: u8,
    is_and: bool,
    saved_gb: GuardBounds,
) bool {
    assert(wsp.* > 0);
    assert(kids.len > 0);
    if (kids.len > std.math.maxInt(u8) or wsp.* + kids.len > work.len) return false;
    parent.step = 1;
    parent.is_and = is_and;
    parent.n_kids = @intCast(kids.len);
    parent.pop_bounds = 0;
    parent.saved_gb = saved_gb;
    var k = kids.len;
    while (k > 0) {
        k -= 1;
        work[wsp.*] = .{ .expr = kids[k], .depth = depth };
        wsp.* += 1;
    }
    return true;
}

fn leaf_preserves(
    ec: EvalCtx,
    spec: TypingSpec,
    op: CoreOp,
    args: []const ExprId,
    bounds: []const BoundVar,
    gb: GuardBounds,
    is_init: bool,
) Oom!bool {
    const ir = &ec.model.ir;
    assert(spec.target != none);
    assert(ec.pool.consistent());
    if (args.len != 2) return false;
    const phase: core_ir.Phase = if (is_init) .cur else .nxt;
    if (op == .eq) {
        if (state_var_with_phase(ir, args[0], phase) == spec.var_idx) {
            return try rhs_preserves_typing(ec, spec, args[1], bounds, gb, is_init);
        }
        if (state_var_with_phase(ir, args[1], phase) == spec.var_idx) {
            return try rhs_preserves_typing(ec, spec, args[0], bounds, gb, is_init);
        }
        return false;
    }
    if (op == .in_set and state_var_with_phase(ir, args[0], phase) == spec.var_idx) {
        if (spec.kind == .scalar) {
            const sv = (try eval_const_set(ec, args[1])) orelse return false;
            return try is_set_subset(ec.pool, sv, spec.target);
        }
        if (spec.kind == .subset) {
            if (ir.tags[args[1]] == .op and ir.op_of(args[1]) == .powerset) {
                const sub_arg = ir.ids_slice(ir.b[args[1]], ir.c[args[1]])[0];
                const u = (try eval_const_type_set(ec, sub_arg)) orelse return false;
                return try is_set_subset(ec.pool, u, spec.target);
            }
        }
    }
    return false;
}

/// Proves both Initiation (`Init => spec`) and Full Consecution (`\forall a : spec /\ a => spec'`).
pub fn certify_typing_inductive(
    ec: EvalCtx,
    act_groups: []const PinsGroup,
    spec: TypingSpec,
) Oom!bool {
    assert(act_groups.len >= 2);
    assert(spec.target != none);
    var init_count: usize = 0;
    var init_ok = false;
    for (ec.model.groups) |g| {
        if (g.kind != .init) continue;
        init_count += 1;
        if (try check_formula_preserves(ec, g.root, spec, true)) init_ok = true;
    }
    if (init_count == 0 or !init_ok) return false;
    for (act_groups) |ag| {
        if (!try check_formula_preserves(ec, ag.root, spec, false)) return false;
    }
    return true;
}
