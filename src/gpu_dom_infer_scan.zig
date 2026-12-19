//! Stage A of `gpu_dom_infer.zig`: elementwise function domains and integer bounds.
//!
//! Static-only scans of invariants, constraints and an unconfigured root `TypeOK`, plus the
//! shared unresolved-variable helpers used by the later stages.

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const lower = @import("gpu_lower.zig");
const value = @import("value.zig");

const Allocator = std.mem.Allocator;
const Id = value.ValueId;
const none = ast.invalid_id;
const Err = lower.Err;
const Term = lower.Term;
const ExtCtx = lower.ExtCtx;
const DomId = lower.DomId;
const DomPool = lower.DomPool;
const VarLayoutInfo = lower.VarLayoutInfo;

const FieldBound = struct {
    var_idx: u32,
    field: ast.StrId,
    lo: i32 = std.math.minInt(i32),
    hi: i32 = std.math.maxInt(i32),
    exact: bool = false,
};

pub const ExtraBounds = struct {
    fields: std.ArrayList(FieldBound) = .empty,
    seq_elem: [64]Id = @splat(none),

    fn record_field(
        self: *ExtraBounds,
        gpa: Allocator,
        vi: u32,
        field: ast.StrId,
        lo: ?i32,
        hi: ?i32,
        exact: bool,
    ) Allocator.Error!void {
        assert(vi < 64);
        assert(lo != null or hi != null);
        for (self.fields.items) |*fb| {
            if (fb.var_idx == vi and fb.field == field) {
                if (lo) |l| fb.lo = @max(fb.lo, l);
                if (hi) |h| fb.hi = @min(fb.hi, h);
                if (exact) fb.exact = true;
                return;
            }
        }
        try self.fields.append(gpa, .{
            .var_idx = vi,
            .field = field,
            .lo = lo orelse std.math.minInt(i32),
            .hi = hi orelse std.math.maxInt(i32),
            .exact = exact,
        });
    }

    pub fn lookup_field(self: *const ExtraBounds, vi: u32, field: ast.StrId) ?FieldBound {
        assert(vi < 64);
        assert(self.fields.items.len <= 1024);
        for (self.fields.items) |fb| {
            if (fb.var_idx == vi and fb.field == field) return fb;
        }
        return null;
    }
};

/// Forwards `error.OutOfMemory` and maps a `Bail` to `fallback` (shape not statically known).
pub fn oom_or(T: type, err: Err, fallback: T) Allocator.Error!T {
    return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.Bail => fallback,
    };
}

pub fn var_needs_seq_cap(pool: *const DomPool, v: VarLayoutInfo) bool {
    assert(v.dom == none or v.dom < pool.nodes.items.len);
    assert(v.seq_cap <= 64);
    return v.dom != none and v.seq_cap == 0 and pool.has_uncapped_seq(v.dom);
}

pub fn has_unresolved(pool: *const DomPool, vars: []const VarLayoutInfo) bool {
    assert(vars.len > 0);
    assert(vars.len <= 64);
    var missing: u32 = 0;
    for (vars) |v| {
        if (v.dom == none or var_needs_seq_cap(pool, v)) missing += 1;
    }
    assert(missing <= vars.len);
    return missing > 0;
}

pub fn known_static_bits(pool: *const DomPool, vars: []const VarLayoutInfo) u32 {
    assert(vars.len > 0);
    assert(vars.len <= 64);
    var total: u32 = 0;
    for (vars) |v| {
        if (v.dom != none) total +|= pool.min_dom_bits(v.dom, v.seq_cap);
    }
    assert(vars.len <= 64);
    return total;
}

/// Static-only scan of invariants, constraints, then (while variables stay unbounded) the
/// unconfigured root `TypeOK`. Variables bounded only by `TypeOK` are marked speculative.
pub fn scan_extra_constraints(
    ctx: ExtCtx,
    pool: *DomPool,
    vars: []VarLayoutInfo,
    extra: *ExtraBounds,
) Err!void {
    assert(vars.len == ctx.env.var_count());
    for (ctx.env.invariants.items) |inv| {
        try scan_extra_term(ctx, pool, vars, extra, .{ .node = inv.node, .env = inv.env });
    }
    for (ctx.env.constraints.items) |c| {
        try scan_extra_term(ctx, pool, vars, extra, .{ .node = c.node, .env = c.env });
    }
    if (has_unresolved(pool, vars)) try scan_extra_type_ok(ctx, pool, vars, extra);
    assert(extra.fields.items.len <= 1024);
}

fn scan_extra_type_ok(
    ctx: ExtCtx,
    pool: *DomPool,
    vars: []VarLayoutInfo,
    extra: *ExtraBounds,
) Err!void {
    assert(vars.len > 0);
    assert(vars.len <= 64);
    assert(vars.len == ctx.env.var_count());
    const root = (try lower.unconfigured_type_ok(ctx)) orelse return;
    var before: [64]DomId = undefined;
    for (vars, 0..) |v, i| before[i] = v.dom;
    try scan_extra_term(ctx, pool, vars, extra, root);
    for (vars, 0..) |*v, i| {
        if (v.dom != before[i]) v.speculative = true;
    }
}

const ExtraWork = struct {
    term: Term,
    quant_keys: ?[]const Id = null,
    quant_name: ast.StrId = none,
};

fn scan_extra_term(
    ctx: ExtCtx,
    pool: *DomPool,
    vars: []VarLayoutInfo,
    extra: *ExtraBounds,
    root: Term,
) Err!void {
    assert(root.node < ctx.store.nodes.items.len);
    var work: std.ArrayList(ExtraWork) = .empty;
    defer work.deinit(ctx.gpa);
    try work.append(ctx.gpa, .{ .term = root });
    var steps: u32 = 0;
    while (work.pop()) |item| {
        steps += 1;
        if (steps > lower.max_work) return error.Bail;
        const t = try ctx.expand(item.term);
        assert(t.node < ctx.store.nodes.items.len);
        const n = ctx.expr(t);
        if (n == .op and (n.op.kind == .and_op or n.op.kind == .conj_list)) {
            for (ctx.args(n.op.args)) |a| {
                try work.append(ctx.gpa, .{
                    .term = t.with(a),
                    .quant_keys = item.quant_keys,
                    .quant_name = item.quant_name,
                });
            }
            continue;
        }
        if (n == .quant and n.quant.is_forall) {
            try step_extra_forall(ctx, &work, t, n.quant);
            continue;
        }
        if (n == .op and n.op.kind == .in_set) {
            try step_extra_in(ctx, pool, vars, extra, t, ctx.args(n.op.args), item);
            continue;
        }
        if (n == .op and is_bound_cmp(n.op.kind)) {
            try step_extra_cmp(ctx, vars, extra, t, n.op.kind, ctx.args(n.op.args));
            continue;
        }
        if (n == .op and n.op.kind == .eq) {
            try step_extra_card_eq(ctx, vars, t, ctx.args(n.op.args));
        }
    }
    assert(steps > 0);
}

fn card_upper_bound(ctx: ExtCtx, raw: Term) Err!?i32 {
    assert(raw.node < ctx.store.nodes.items.len);
    const t = try ctx.expand(raw);
    const n = ctx.expr(t);
    if (n != .apply or n.apply.module_alias != none) return null;
    if (!std.mem.eql(u8, ctx.env.strings.get(n.apply.op_name), "Cardinality")) return null;
    const xs = ctx.args(n.apply.args);
    if (xs.len != 1) return null;
    const st = try ctx.expand(t.with(xs[0]));
    if (try ctx.eval_const(st)) |sv| {
        const es = ctx.enumerate_set(sv, lower.max_items) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.Bail => return null,
        };
        assert(es.len <= lower.max_items);
        return @intCast(es.len);
    }
    const sn = ctx.expr(st);
    if (sn == .set_filter) {
        const sv = (try ctx.eval_const(st.with(sn.set_filter.bound.set_node))) orelse return null;
        const es = ctx.enumerate_set(sv, lower.max_items) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.Bail => return null,
        };
        assert(es.len <= lower.max_items);
        return @intCast(es.len);
    }
    return null;
}

fn step_extra_card_eq(
    ctx: ExtCtx,
    vars: []VarLayoutInfo,
    t: Term,
    xs: []const ast.NodeId,
) Err!void {
    assert(vars.len == ctx.env.var_count());
    if (xs.len != 2) return;
    var vi_opt: ?u32 = null;
    var hi_opt: ?i32 = null;
    const lt = try ctx.expand(t.with(xs[0]));
    if (ctx.variable_of(lt)) |vi| {
        vi_opt = vi;
        hi_opt = try card_upper_bound(ctx, t.with(xs[1]));
    } else {
        const rt = try ctx.expand(t.with(xs[1]));
        if (ctx.variable_of(rt)) |vi| {
            vi_opt = vi;
            hi_opt = try card_upper_bound(ctx, t.with(xs[0]));
        }
    }
    const vi = vi_opt orelse return;
    const hi = hi_opt orelse return;
    assert(vi < vars.len);
    assert(hi >= 0);
    vars[vi].int_lo = @max(vars[vi].int_lo, 0);
    vars[vi].int_hi = @min(vars[vi].int_hi, hi);
}

pub fn materialize_bounded_ints(
    ctx: ExtCtx,
    pool: *DomPool,
    vars: []VarLayoutInfo,
    init_rows: []const Id,
) Err!void {
    const nvars = vars.len;
    assert(nvars > 0);
    assert(init_rows.len % nvars == 0);
    const n_init = init_rows.len / nvars;
    const p = &ctx.env.pool;
    for (vars, 0..) |*v, vi| {
        if (v.dom != none) continue;
        if (v.int_lo == std.math.minInt(i32) or v.int_hi == std.math.maxInt(i32)) continue;
        if (v.int_lo > v.int_hi) continue;
        const span = @as(i64, v.int_hi) - @as(i64, v.int_lo) + 1;
        if (span <= 0 or span > 65536) continue;
        var all_int = true;
        var lo: i64 = v.int_lo;
        var hi: i64 = v.int_hi;
        for (0..n_init) |ri| {
            const val = init_rows[ri * nvars + vi];
            if (p.tag(val) != .int_v) {
                all_int = false;
                break;
            }
            const iv = p.int_of(val);
            lo = @min(lo, iv);
            hi = @max(hi, iv);
        }
        if (!all_int) continue;
        const lo32 = std.math.cast(i32, lo) orelse continue;
        const hi32 = std.math.cast(i32, hi + 1) orelse continue;
        v.dom = try pool.add(.{ .integer = .{ .lo = lo32, .hi = hi32 } });
        v.speculative = true;
    }
    assert(n_init > 0);
}

fn is_bound_cmp(k: ast.OpKind) bool {
    const ok = k == .le or k == .lt or k == .ge or k == .gt;
    assert(@backingInt(k) <= 255);
    return ok;
}

fn step_extra_forall(
    ctx: ExtCtx,
    work: *std.ArrayList(ExtraWork),
    t: Term,
    q: @FieldType(ast.Expr, "quant"),
) Err!void {
    const bounds = ast.AstStore.get_slice(ast.Bound, &ctx.store.bounds, q.bounds);
    assert(bounds.len > 0);
    if (bounds.len != 1 or bounds[0].is_tuple) return;
    const names = ast.AstStore.get_slice(ast.StrId, &ctx.store.str_ids, bounds[0].names);
    if (names.len != 1) return;
    const sv = (try ctx.eval_const(t.with(bounds[0].set_node))) orelse return;
    const keys = ctx.enumerate_set(sv, lower.max_items) catch return;
    if (keys.len == 0) return;
    try work.append(ctx.gpa, .{
        .term = t.with(q.body),
        .quant_keys = keys,
        .quant_name = names[0],
    });
    assert(keys.len <= lower.max_items);
}

fn step_extra_in(
    ctx: ExtCtx,
    pool: *DomPool,
    vars: []VarLayoutInfo,
    extra: *ExtraBounds,
    t: Term,
    xs: []const ast.NodeId,
    item: ExtraWork,
) Err!void {
    assert(vars.len == ctx.env.var_count());
    if (xs.len != 2) return;
    const lhs = try ctx.expand(t.with(xs[0]));
    const ln = ctx.expr(lhs);
    if (ctx.variable_of(lhs)) |vi| {
        if (vars[vi].dom == none) {
            if (try ctx.eval_const(t.with(xs[1]))) |rhs_v| {
                try record_type_set_bounds(ctx, vars, extra, vi, rhs_v);
            }
        }
        return;
    }
    // Check `\A k \in D : v[k] \in CONST_SET`.
    const qk = item.quant_keys orelse return;
    if (ln != .fcn_apply) return;
    const fargs = ctx.args(ln.fcn_apply.args);
    if (fargs.len != 1) return;
    const arg_n = ctx.expr(lhs.with(fargs[0]));
    if (arg_n != .ident or arg_n.ident.name != item.quant_name) return;
    const base = try ctx.expand(lhs.with(ln.fcn_apply.fcn));
    const vi = ctx.variable_of(base) orelse return;
    if (vars[vi].dom != none) return;
    const rhs_v = (try ctx.eval_const(t.with(xs[1]))) orelse return;
    if (ctx.env.pool.tag(rhs_v) == .inf_nat) {
        vars[vi].int_lo = @max(vars[vi].int_lo, 0);
        return;
    }
    const fid = try pool.add(.{ .function = .{ .keys = qk, .elem = none } });
    assert(fid < pool.nodes.items.len);
    const elem_dom = pool.build_from_val(ctx, rhs_v) catch |err| switch (err) {
        error.Bail => {
            pool.nodes.shrinkRetainingCapacity(fid);
            return;
        },
        error.OutOfMemory => return error.OutOfMemory,
    };
    pool.nodes.items[fid].kind.function.elem = elem_dom;
    vars[vi].dom = fid;
    assert(vars[vi].dom < pool.nodes.items.len);
}

fn record_type_set_bounds(
    ctx: ExtCtx,
    vars: []VarLayoutInfo,
    extra: *ExtraBounds,
    vi: u32,
    rhs_v0: Id,
) Err!void {
    const p = &ctx.env.pool;
    assert(vi < vars.len);
    var rhs_v = rhs_v0;
    for (0..4) |_| {
        const ue = p.get(rhs_v);
        if (ue.tag == .union_set and ue.n == 1) {
            rhs_v = p.kid(rhs_v, 0);
            continue;
        }
        break;
    }
    const e = p.get(rhs_v);
    if (e.tag == .inf_nat) {
        vars[vi].int_lo = @max(vars[vi].int_lo, 0);
    } else if (e.tag == .seq_set) {
        extra.seq_elem[vi] = e.a;
        if (p.tag(e.a) == .inf_nat) vars[vi].int_lo = @max(vars[vi].int_lo, 0);
    } else if (e.tag == .fcn_set) {
        const be = p.get(e.b);
        if (be.tag == .inf_nat) {
            vars[vi].int_lo = @max(vars[vi].int_lo, 0);
        } else if (be.tag == .seq_set) {
            extra.seq_elem[vi] = be.a;
            if (p.tag(be.a) == .inf_nat) vars[vi].int_lo = @max(vars[vi].int_lo, 0);
        }
    } else if (e.tag == .rec_set) {
        for (0..e.n) |i| {
            const fname = p.kid(rhs_v, @intCast(i));
            const fv = p.kid(rhs_v, @intCast(e.n + i));
            const fe = p.get(fv);
            if (fe.tag == .inf_nat) {
                try extra.record_field(ctx.gpa, vi, fname, 0, null, false);
            } else if (fe.tag == .interval) {
                const lo = std.math.cast(i32, fe.i) orelse continue;
                const hi = std.math.cast(i32, p.interval_hi(fv)) orelse continue;
                try extra.record_field(ctx.gpa, vi, fname, lo, hi, true);
            }
        }
    }
    assert(rhs_v != none);
}

fn flip_bound_cmp(k: ast.OpKind) ast.OpKind {
    assert(is_bound_cmp(k));
    const flipped: ast.OpKind = switch (k) {
        .le => .ge,
        .lt => .gt,
        .ge => .le,
        .gt => .lt,
        else => unreachable,
    };
    assert(is_bound_cmp(flipped));
    return flipped;
}

fn step_extra_cmp(
    ctx: ExtCtx,
    vars: []VarLayoutInfo,
    extra: *ExtraBounds,
    t: Term,
    kind0: ast.OpKind,
    xs: []const ast.NodeId,
) Err!void {
    assert(is_bound_cmp(kind0));
    if (xs.len != 2) return;
    const p = &ctx.env.pool;
    var expr_node = xs[0];
    var kind = kind0;
    var const_v: ?Id = try ctx.eval_const(t.with(xs[1]));
    if (const_v == null or p.tag(const_v.?) != .int_v) {
        const lv = (try ctx.eval_const(t.with(xs[0]))) orelse return;
        if (p.tag(lv) != .int_v) return;
        const_v = lv;
        expr_node = xs[1];
        kind = flip_bound_cmp(kind0);
    }
    const c_raw = p.int_of(const_v.?);
    const lo_val: ?i32 = switch (kind) {
        .ge => std.math.cast(i32, c_raw),
        .gt => std.math.cast(i32, c_raw + 1),
        else => null,
    };
    const hi_val: ?i32 = switch (kind) {
        .le => std.math.cast(i32, c_raw),
        .lt => std.math.cast(i32, c_raw - 1),
        else => null,
    };
    if (lo_val == null and hi_val == null) return;
    const lhs = try ctx.expand(t.with(expr_node));
    const ln = ctx.expr(lhs);
    if (ctx.variable_of(lhs)) |vi| {
        if (lo_val) |l| vars[vi].int_lo = @max(vars[vi].int_lo, l);
        if (hi_val) |h| vars[vi].int_hi = @min(vars[vi].int_hi, h);
        return;
    }
    if (ln == .fcn_apply) {
        const base = try ctx.expand(lhs.with(ln.fcn_apply.fcn));
        if (ctx.variable_of(base)) |vi| {
            if (lo_val) |l| vars[vi].int_lo = @max(vars[vi].int_lo, l);
            if (hi_val) |h| vars[vi].int_hi = @min(vars[vi].int_hi, h);
        }
        return;
    }
    if (ln == .field_access) {
        const base = try ctx.expand(lhs.with(ln.field_access.rec));
        if (ctx.variable_of(base)) |vi| {
            try extra.record_field(ctx.gpa, vi, ln.field_access.field, lo_val, hi_val, false);
        }
    }
    assert(vars.len <= 64);
}
