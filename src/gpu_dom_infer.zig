//! Extended finite-domain inference for `gpu_lower.zig`.
//!
//! Runs only when static `v \in CONST_SET` / `v \subseteq CONST_SET` scanning leaves one or
//! more state variables unresolved. Combines three general, spec-agnostic stages:
//! 1. Elementwise constraint and bound scanning (`\A k \in D : v[k] \in S`, `v[k] <= C`,
//!    `v.f <= C`, `Nat` lower bounds), including an unconfigured root `TypeOK` whose
//!    bounds are always marked speculative (never trusted without a configured invariant).
//! 2. Static Init + Next set-union and literal collection (handles union-arm tuples such as
//!    `{<<>>} \cup (N \times R)` and filtered compound bitsets such as DAG edges).
//! 3. Bounded interpreter pre-run observation with headroom (exiting early without compiling on
//!    tiny specs or early violations, and marking speculative variables so runtime bounds checks
//!    bail cleanly on any overflow).

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const eval = @import("eval.zig");
const value = @import("value.zig");
const gpu_ir = @import("gpu_ir.zig");
const lower = @import("gpu_lower.zig");

const Allocator = std.mem.Allocator;
const Id = value.ValueId;
const none = ast.invalid_id;
const Err = lower.Err;
const Term = lower.Term;
const ExtCtx = lower.ExtCtx;
const DomId = lower.DomId;
const DomPool = lower.DomPool;
const RecFieldDom = lower.RecFieldDom;
const VarLayoutInfo = lower.VarLayoutInfo;

const max_prerun_states: usize = 256;
const max_prerun_settle: usize = 128;
const max_prerun_steps: u64 = 2_000_000;
const prerun_probe_steps: u64 = 1_000_000;
const prerun_probe_min_states: usize = 4;
const int_headroom: i64 = 16;
const seq_headroom: u16 = 6;
const seq_min_cap: u16 = 12;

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

    fn lookup_field(self: *const ExtraBounds, vi: u32, field: ast.StrId) ?FieldBound {
        assert(vi < 64);
        assert(self.fields.items.len <= 1024);
        for (self.fields.items) |fb| {
            if (fb.var_idx == vi and fb.field == field) return fb;
        }
        return null;
    }
};

pub fn infer_missing_domains(
    ctx: ExtCtx,
    pool: *DomPool,
    vars: []VarLayoutInfo,
    check_deadlock: bool,
) Err!void {
    assert(vars.len == ctx.env.var_count());
    assert(vars.len > 0 and vars.len <= 64);
    if (!has_unresolved(pool, vars)) return;

    var extra: ExtraBounds = .{};
    try scan_extra_constraints(ctx, pool, vars, &extra);
    if (!has_unresolved(pool, vars)) return;

    if (known_static_bits(pool, vars) >= 512) return error.Bail;

    var init_rows: std.ArrayList(Id) = .empty;
    defer init_rows.deinit(ctx.env.gpa);
    ctx.env.eval_init(&init_rows) catch |err| return lower.map_eval_err(err);
    const nvars = vars.len;
    if (init_rows.items.len == 0 or init_rows.items.len % nvars != 0) return error.Bail;

    try infer_static_unions(ctx, pool, vars, init_rows.items);
    try materialize_bounded_ints(ctx, pool, vars, init_rows.items);
    if (!has_unresolved(pool, vars)) return;

    const known = known_static_bits(pool, vars);
    if (known >= 512) return error.Bail;
    try infer_from_prerun(ctx, pool, vars, &extra, init_rows.items, known, check_deadlock);
}

fn var_needs_seq_cap(pool: *const DomPool, v: VarLayoutInfo) bool {
    assert(v.dom == none or v.dom < pool.nodes.items.len);
    assert(v.seq_cap <= 64);
    return v.dom != none and v.seq_cap == 0 and pool.has_uncapped_seq(v.dom);
}

fn has_unresolved(pool: *const DomPool, vars: []const VarLayoutInfo) bool {
    assert(vars.len > 0 and vars.len <= 64);
    var missing: u32 = 0;
    for (vars) |v| {
        if (v.dom == none or var_needs_seq_cap(pool, v)) missing += 1;
    }
    assert(missing <= vars.len);
    return missing > 0;
}

fn known_static_bits(pool: *const DomPool, vars: []const VarLayoutInfo) u32 {
    assert(vars.len > 0 and vars.len <= 64);
    var total: u32 = 0;
    for (vars) |v| {
        if (v.dom != none) total +|= pool.min_dom_bits(v.dom, v.seq_cap);
    }
    assert(vars.len <= 64);
    return total;
}

// =========================================================================
// Stage A: Elementwise Function Domains & Integer Bounds
// =========================================================================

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
    assert(vars.len > 0 and vars.len <= 64);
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
        const es = ctx.enumerate_set(sv, lower.max_items) catch return null;
        return @intCast(es.len);
    }
    const sn = ctx.expr(st);
    if (sn == .set_filter) {
        const sv = (try ctx.eval_const(st.with(sn.set_filter.bound.set_node))) orelse return null;
        const es = ctx.enumerate_set(sv, lower.max_items) catch return null;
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
    assert(vi < vars.len and hi >= 0);
    vars[vi].int_lo = @max(vars[vi].int_lo, 0);
    vars[vi].int_hi = @min(vars[vi].int_hi, hi);
}

fn materialize_bounded_ints(
    ctx: ExtCtx,
    pool: *DomPool,
    vars: []VarLayoutInfo,
    init_rows: []const Id,
) Err!void {
    const nvars = vars.len;
    assert(nvars > 0 and init_rows.len % nvars == 0);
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

// =========================================================================
// Stage B: Static Init + Next Set-Union & Filtered-Universe Collection
// =========================================================================

const SupersetBind = struct {
    name: ast.StrId,
    elems: []const Id,
};

const UnionCollector = struct {
    ctx: ExtCtx,
    pool: *DomPool,
    vars: []VarLayoutInfo,
    sets: []std.ArrayList(Id),
    is_set_var: []bool,
    opaque_assign: []bool,

    fn add_elem(self: *UnionCollector, vi: u32, v: Id) Err!bool {
        assert(vi < self.vars.len);
        assert(v != none);
        const list = &self.sets[vi];
        if ((try self.ctx.find_val(list.items, v)) != null) return false;
        if (list.items.len >= lower.max_subset_elems) {
            self.opaque_assign[vi] = true;
            return false;
        }
        try list.append(self.ctx.gpa, v);
        return true;
    }

    fn known_subset_elems(self: *const UnionCollector, vi: u32) ?[]const Id {
        assert(vi < self.vars.len);
        if (self.vars[vi].dom != none) {
            const node = self.pool.nodes.items[self.vars[vi].dom];
            if (node.kind == .subset) return node.kind.subset;
        }
        if (self.is_set_var[vi] and !self.opaque_assign[vi] and self.sets[vi].items.len > 0) {
            return self.sets[vi].items;
        }
        assert(self.vars.len <= 64);
        return null;
    }
};

fn infer_static_unions(
    ctx: ExtCtx,
    pool: *DomPool,
    vars: []VarLayoutInfo,
    init_rows: []const Id,
) Err!void {
    assert(vars.len == ctx.env.var_count());
    const nvars = vars.len;
    assert(init_rows.len > 0 and init_rows.len % nvars == 0);

    const sets = try ctx.gpa.alloc(std.ArrayList(Id), nvars);
    const is_set_var = try ctx.gpa.alloc(bool, nvars);
    const opaque_assign = try ctx.gpa.alloc(bool, nvars);
    for (0..nvars) |i| {
        sets[i] = .empty;
        is_set_var[i] = vars[i].dom == none;
        opaque_assign[i] = false;
    }
    var col: UnionCollector = .{
        .ctx = ctx,
        .pool = pool,
        .vars = vars,
        .sets = sets,
        .is_set_var = is_set_var,
        .opaque_assign = opaque_assign,
    };
    const n_init = init_rows.len / nvars;
    for (0..n_init) |ri| {
        for (0..nvars) |vi| {
            if (!is_set_var[vi]) continue;
            const val = init_rows[ri * nvars + vi];
            if (!value.ValuePool.is_set_tag(ctx.env.pool.tag(val))) {
                is_set_var[vi] = false;
                continue;
            }
            const elems = ctx.enumerate_set(val, lower.max_subset_elems) catch {
                is_set_var[vi] = false;
                continue;
            };
            for (elems) |el| _ = try col.add_elem(@intCast(vi), el);
        }
    }
    var any_set = false;
    for (is_set_var) |b| if (b) {
        any_set = true;
    };
    if (!any_set) return;

    try run_union_fixpoint(&col, sets, opaque_assign);
    for (0..nvars) |vi| {
        if (vars[vi].dom == none and is_set_var[vi] and !opaque_assign[vi] and
            sets[vi].items.len > 0)
        {
            vars[vi].dom = try pool.add(.{ .subset = sets[vi].items });
            vars[vi].speculative = true;
        }
    }
    assert(nvars <= 64);
}

fn run_union_fixpoint(
    col: *UnionCollector,
    sets: []std.ArrayList(Id),
    opaque_assign: []bool,
) Err!void {
    assert(sets.len == opaque_assign.len);
    assert(sets.len == col.vars.len);
    var converged = false;
    for (0..8) |_| {
        var before: usize = 0;
        for (sets) |sl| before += sl.items.len;
        @memset(opaque_assign, false);
        for (col.ctx.env.actions.items) |act| {
            try walk_action_unions(col, .{ .node = act.node, .env = act.env });
        }
        var after: usize = 0;
        for (sets) |sl| after += sl.items.len;
        if (after == before) {
            converged = true;
            break;
        }
    }
    if (!converged) mark_all_opaque(col);
}

fn mark_all_opaque(col: *UnionCollector) void {
    assert(col.opaque_assign.len == col.vars.len);
    assert(col.vars.len <= 64);
    @memset(col.opaque_assign, true);
}

fn expand_or_opaque(col: *UnionCollector, t: Term) Err!?Term {
    assert(t.node < col.ctx.store.nodes.items.len);
    return col.ctx.expand(t) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Bail => {
            mark_all_opaque(col);
            return null;
        },
    };
}

fn is_pure_union_builtin(nm: []const u8) bool {
    assert(nm.len > 0);
    assert(nm.len < 256);
    return std.mem.eql(u8, nm, "Len") or std.mem.eql(u8, nm, "Head") or
        std.mem.eql(u8, nm, "Tail") or std.mem.eql(u8, nm, "Cardinality") or
        std.mem.eql(u8, nm, "Append") or std.mem.eql(u8, nm, "SubSeq");
}

fn mark_primed_target(col: *UnionCollector, cur: Term, pxs: []const ast.NodeId) Err!bool {
    assert(col.vars.len <= 64);
    assert(cur.node < col.ctx.store.nodes.items.len);
    if (pxs.len != 1) return false;
    const vn = col.ctx.expand(cur.with(pxs[0])) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Bail => return false,
    };
    const vi = col.ctx.variable_of(vn) orelse return false;
    if (col.is_set_var[vi] and col.vars[vi].dom == none) {
        col.opaque_assign[vi] = true;
    }
    return true;
}

fn union_mark_primed_set_vars(col: *UnionCollector, root: Term) Err!void {
    assert(root.node < col.ctx.store.nodes.items.len);
    assert(root.env < col.ctx.env.cells.items.len);
    var work: std.ArrayList(Term) = .empty;
    defer work.deinit(col.ctx.gpa);
    try work.append(col.ctx.gpa, root);
    var steps: u32 = 0;
    while (work.pop()) |raw| {
        steps += 1;
        if (steps > 512 or work.items.len >= 512) return mark_all_opaque(col);
        const cur = try expand_or_opaque(col, raw) orelse return;
        const n = col.ctx.expr(cur);
        switch (n) {
            .op => |o| {
                if (o.kind == .prime) {
                    if (!try mark_primed_target(col, cur, col.ctx.args(o.args))) {
                        return mark_all_opaque(col);
                    }
                    continue;
                }
                for (col.ctx.args(o.args)) |a| try work.append(col.ctx.gpa, cur.with(a));
            },
            .apply => |ap| {
                if (ap.module_alias != none or
                    !is_pure_union_builtin(col.ctx.env.strings.get(ap.op_name)))
                {
                    return mark_all_opaque(col);
                }
                for (col.ctx.args(ap.args)) |a| try work.append(col.ctx.gpa, cur.with(a));
            },
            .let_in => |li| {
                const le = col.ctx.let_scope(cur.env, li) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.Bail => return mark_all_opaque(col),
                };
                const defs = ast.AstStore.get_slice(ast.DefId, &col.ctx.store.def_ids, li.defs);
                for (defs) |did| {
                    const d = col.ctx.store.defs.items[did];
                    if (d.body != none) {
                        try work.append(col.ctx.gpa, .{ .node = d.body, .env = le });
                    }
                }
                try work.append(col.ctx.gpa, .{ .node = li.body, .env = le });
            },
            else => try lower.push_ast_children(col.ctx, cur, n, &work),
        }
    }
    assert(steps > 0);
}

const UnionTask = struct {
    term: Term,
    supers: []const SupersetBind = &.{},
};

fn walk_action_unions(col: *UnionCollector, root: Term) Err!void {
    assert(root.node < col.ctx.store.nodes.items.len);
    var work: std.ArrayList(UnionTask) = .empty;
    defer work.deinit(col.ctx.gpa);
    try work.append(col.ctx.gpa, .{ .term = root });
    var steps: u32 = 0;
    while (work.pop()) |task| {
        steps += 1;
        if (steps > lower.max_work) {
            mark_all_opaque(col);
            return;
        }
        const t = try expand_or_opaque(col, task.term) orelse return;
        const n = col.ctx.expr(t);
        switch (n) {
            .op => |o| try step_union_op(col, &work, task, t, o),
            .if_expr => |ie| try step_union_if(col, &work, task, t, ie),
            .case_expr => |ce| {
                const arms = ast.AstStore.get_slice(ast.CaseArm, &col.ctx.store.case_arms, ce.arms);
                for (arms) |arm| {
                    try work.append(col.ctx.gpa, .{
                        .term = t.with(arm.body),
                        .supers = task.supers,
                    });
                }
                if (ce.other != none) {
                    try work.append(col.ctx.gpa, .{
                        .term = t.with(ce.other),
                        .supers = task.supers,
                    });
                }
            },
            .let_in => |li| try step_union_let(col, &work, task, t, li),
            .quant => |q| try step_union_quant(col, &work, task, t, q),
            else => try union_mark_primed_set_vars(col, t),
        }
    }
    assert(steps > 0);
}

fn step_union_op(
    col: *UnionCollector,
    work: *std.ArrayList(UnionTask),
    task: UnionTask,
    t: Term,
    o: @FieldType(ast.Expr, "op"),
) Err!void {
    assert(t.node < col.ctx.store.nodes.items.len);
    if (o.kind == .and_op or o.kind == .conj_list or o.kind == .or_op or o.kind == .disj_list) {
        for (col.ctx.args(o.args)) |a| {
            try work.append(col.ctx.gpa, .{ .term = t.with(a), .supers = task.supers });
        }
        return;
    }
    const xs = col.ctx.args(o.args);
    if (o.kind == .imp) {
        if (xs.len == 2) {
            try work.append(col.ctx.gpa, .{ .term = t.with(xs[1]), .supers = task.supers });
        }
        return;
    }
    if (o.kind == .in_set and xs.len == 2) {
        try union_mark_primed_set_vars(col, t.with(xs[0]));
        return;
    }
    if (o.kind != .eq) {
        if (o.kind != .unchanged) try union_mark_primed_set_vars(col, t);
        return;
    }
    if (xs.len != 2) return;
    const lhs = try expand_or_opaque(col, t.with(xs[0])) orelse return;
    const ln = col.ctx.expr(lhs);
    if (ln != .op or ln.op.kind != .prime) {
        try union_mark_primed_set_vars(col, t);
        return;
    }
    const px = col.ctx.args(ln.op.args);
    if (px.len != 1) return;
    const vn = try expand_or_opaque(col, lhs.with(px[0])) orelse return;
    const vi = col.ctx.variable_of(vn) orelse {
        mark_all_opaque(col);
        return;
    };
    if (!col.is_set_var[vi] or col.vars[vi].dom != none) return;
    const rhs = col.ctx.expand(t.with(xs[1])) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Bail => {
            col.opaque_assign[vi] = true;
            return;
        },
    };
    if (!try collect_set_rhs(col, vi, rhs, task.supers)) {
        col.opaque_assign[vi] = true;
    }
    assert(vi < col.vars.len);
}

fn step_union_if(
    col: *UnionCollector,
    work: *std.ArrayList(UnionTask),
    task: UnionTask,
    t: Term,
    ie: @FieldType(ast.Expr, "if_expr"),
) Err!void {
    assert(ie.cond < col.ctx.store.nodes.items.len);
    if (col.ctx.eval_const(t.with(ie.cond)) catch null) |cv| {
        if (col.ctx.env.pool.tag(cv) == .bool_v) {
            const br = if (col.ctx.env.pool.get(cv).i != 0) ie.then_br else ie.else_br;
            try work.append(col.ctx.gpa, .{ .term = t.with(br), .supers = task.supers });
            return;
        }
    }
    try work.append(col.ctx.gpa, .{ .term = t.with(ie.then_br), .supers = task.supers });
    try work.append(col.ctx.gpa, .{ .term = t.with(ie.else_br), .supers = task.supers });
    assert(work.items.len > 0);
}

fn step_union_let(
    col: *UnionCollector,
    work: *std.ArrayList(UnionTask),
    task: UnionTask,
    t: Term,
    li: @FieldType(ast.Expr, "let_in"),
) Err!void {
    assert(li.body < col.ctx.store.nodes.items.len);
    const let_env = col.ctx.let_scope(t.env, li) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Bail => {
            mark_all_opaque(col);
            return;
        },
    };
    try work.append(col.ctx.gpa, .{
        .term = .{ .node = li.body, .env = let_env },
        .supers = task.supers,
    });
    assert(work.items.len > 0);
}

fn step_union_quant(
    col: *UnionCollector,
    work: *std.ArrayList(UnionTask),
    task: UnionTask,
    t: Term,
    q: @FieldType(ast.Expr, "quant"),
) Err!void {
    const bounds = ast.AstStore.get_slice(ast.Bound, &col.ctx.store.bounds, q.bounds);
    assert(bounds.len > 0);
    if (q.is_forall or bounds.len != 1) {
        try union_mark_primed_set_vars(col, t.with(q.body));
        return;
    }
    const b0 = bounds[0];
    if (try step_union_exists_one(col, work, task, t, b0, q.body)) return;
    try union_mark_primed_set_vars(col, t.with(q.body));
    assert(bounds.len == 1);
}

fn step_union_exists_one(
    col: *UnionCollector,
    work: *std.ArrayList(UnionTask),
    task: UnionTask,
    t: Term,
    b0: ast.Bound,
    body: ast.NodeId,
) Err!bool {
    assert(body < col.ctx.store.nodes.items.len);
    assert(b0.set_node < col.ctx.store.nodes.items.len);
    if (col.ctx.eval_const(t.with(b0.set_node)) catch null) |sv| {
        const elems = col.ctx.enumerate_set(sv, 64) catch return false;
        for (elems) |el| {
            const bt = col.ctx.bind_bound(t, b0, el) catch return false;
            try work.append(col.ctx.gpa, .{ .term = bt.with(body), .supers = task.supers });
        }
        return true;
    }
    const set_t = col.ctx.expand(t.with(b0.set_node)) catch return false;
    const sn = col.ctx.expr(set_t);
    if (sn == .set_filter) {
        if (col.ctx.eval_const(set_t.with(sn.set_filter.bound.set_node)) catch null) |csv| {
            const elems = col.ctx.enumerate_set(csv, 64) catch return false;
            for (elems) |el| {
                const bt = col.ctx.bind_bound(t, b0, el) catch return false;
                try work.append(col.ctx.gpa, .{ .term = bt.with(body), .supers = task.supers });
            }
            return true;
        }
    }
    if (sn == .op and sn.op.kind == .powerset and !b0.is_tuple) {
        const names = ast.AstStore.get_slice(ast.StrId, &col.ctx.store.str_ids, b0.names);
        if (names.len != 1) return false;
        const pxs = col.ctx.args(sn.op.args);
        if (pxs.len != 1) return false;
        const elems = (try resolve_superset(col, set_t.with(pxs[0]), task.supers)) orelse
            return false;
        const next_s = try col.ctx.gpa.alloc(SupersetBind, task.supers.len + 1);
        @memcpy(next_s[0..task.supers.len], task.supers);
        next_s[task.supers.len] = .{ .name = names[0], .elems = elems };
        try work.append(col.ctx.gpa, .{ .term = t.with(body), .supers = next_s });
        return true;
    }
    return false;
}

fn resolve_superset(
    col: *const UnionCollector,
    raw: Term,
    supers: []const SupersetBind,
) Err!?[]const Id {
    assert(raw.node < col.ctx.store.nodes.items.len);
    const t = col.ctx.expand(raw) catch return null;
    const n = col.ctx.expr(t);
    if (n == .ident and n.ident.module_alias == none) {
        var i = supers.len;
        while (i > 0) {
            i -= 1;
            if (supers[i].name == n.ident.name) return supers[i].elems;
        }
        if (col.ctx.variable_of(t)) |vi| return col.known_subset_elems(vi);
    }
    if (col.ctx.eval_const(t) catch null) |sv| {
        return col.ctx.enumerate_set(sv, lower.max_subset_elems) catch null;
    }
    if (n == .set_filter) {
        const base = (try resolve_superset(
            col,
            t.with(n.set_filter.bound.set_node),
            supers,
        )) orelse return null;
        var out: std.ArrayList(Id) = .empty;
        for (base) |el| {
            const bt = col.ctx.bind_bound(t, n.set_filter.bound, el) catch return null;
            if (col.ctx.eval_const(bt.with(n.set_filter.pred)) catch null) |pv| {
                if (col.ctx.env.pool.tag(pv) == .bool_v and col.ctx.env.pool.get(pv).i == 0) {
                    continue;
                }
            }
            try out.append(col.ctx.gpa, el);
        }
        assert(out.items.len <= base.len);
        return out.items;
    }
    return null;
}

fn collect_set_rhs(
    col: *UnionCollector,
    vi: u32,
    rhs: Term,
    supers: []const SupersetBind,
) Err!bool {
    assert(vi < col.vars.len);
    assert(rhs.node < col.ctx.store.nodes.items.len);
    if (col.ctx.variable_of(rhs)) |v2| return v2 == vi;
    if (col.ctx.eval_const(rhs) catch null) |cv| {
        const elems = col.ctx.enumerate_set(cv, lower.max_subset_elems) catch return false;
        for (elems) |el| _ = try col.add_elem(vi, el);
        return true;
    }
    const n = col.ctx.expr(rhs);
    if (n == .op and n.op.kind == .cup) {
        const xs = col.ctx.args(n.op.args);
        if (xs.len != 2) return false;
        const l = col.ctx.expand(rhs.with(xs[0])) catch return false;
        const r = col.ctx.expand(rhs.with(xs[1])) catch return false;
        return (try collect_set_rhs(col, vi, l, supers)) and
            (try collect_set_rhs(col, vi, r, supers));
    }
    if (n == .op and n.op.kind == .set_diff) {
        const xs = col.ctx.args(n.op.args);
        if (xs.len != 2) return false;
        const l = col.ctx.expand(rhs.with(xs[0])) catch return false;
        return collect_set_rhs(col, vi, l, supers);
    }
    if (n == .op and n.op.kind == .set_enum) {
        for (col.ctx.args(n.op.args)) |a| {
            const it = col.ctx.expand(rhs.with(a)) catch return false;
            const cv = (col.ctx.eval_const(it) catch null) orelse return false;
            _ = try col.add_elem(vi, cv);
        }
        return true;
    }
    if (n == .set_map) {
        const bs = ast.AstStore.get_slice(ast.Bound, &col.ctx.store.bounds, n.set_map.bounds);
        if (bs.len != 1) return false;
        const base = (try resolve_superset(col, rhs.with(bs[0].set_node), supers)) orelse
            return false;
        for (base) |el| {
            const bt = col.ctx.bind_bound(rhs, bs[0], el) catch return false;
            const cv = (col.ctx.eval_const(bt.with(n.set_map.elem)) catch null) orelse
                return false;
            _ = try col.add_elem(vi, cv);
        }
        return true;
    }
    return false;
}

// =========================================================================
// Stage C: Bounded Pre-Run Observer with Headroom & Safety Early-Exit
// =========================================================================

const ObsRecField = struct {
    name: ast.StrId,
    shape: *ObsShape,
};

const ObsShape = union(enum) {
    empty,
    boolean,
    integer: struct { lo: i32, hi: i32 },
    enumeration: std.ArrayList(Id),
    subset: std.ArrayList(Id),
    record: []ObsRecField,
    function: struct { keys: []const Id, elem: *ObsShape },
    sequence: struct { elem: *ObsShape, max_len: u16 },
};

fn new_obs(gpa: Allocator) Allocator.Error!*ObsShape {
    const p = try gpa.create(ObsShape);
    p.* = .empty;
    assert(p.* == .empty);
    return p;
}

const ObsTask = struct {
    shape: *ObsShape,
    val: Id,
};

fn observe_val(ctx: ExtCtx, root_shape: *ObsShape, root_val: Id) Err!bool {
    assert(root_val != none);
    var work: std.ArrayList(ObsTask) = .empty;
    defer work.deinit(ctx.gpa);
    try work.append(ctx.gpa, .{ .shape = root_shape, .val = root_val });
    var steps: u32 = 0;
    var grew = false;
    while (work.pop()) |task| {
        steps += 1;
        if (steps > 4096) return error.Bail;
        if (try observe_one(ctx, &work, task.shape, task.val)) grew = true;
    }
    assert(steps > 0);
    return grew;
}

fn promote_int_to_enum(ctx: ExtCtx, shape: *ObsShape, lo: i32, hi: i32, extra_val: Id) Err!void {
    assert(lo <= hi);
    assert(extra_val != none);
    const span: i64 = @as(i64, hi) - lo + 1;
    if (span <= 0 or span > 64) return error.Bail;
    var list: std.ArrayList(Id) = .empty;
    var iv: i64 = lo;
    while (iv <= hi) : (iv += 1) {
        const vid = ctx.env.pool.mk_int(iv) catch |err| return lower.map_eval_err(err);
        try list.append(ctx.gpa, vid);
    }
    try list.append(ctx.gpa, extra_val);
    shape.* = .{ .enumeration = list };
}

fn observe_one(ctx: ExtCtx, work: *std.ArrayList(ObsTask), shape: *ObsShape, val: Id) Err!bool {
    assert(val != none);
    const p = &ctx.env.pool;
    const tag = p.tag(val);
    if (shape.* == .empty) {
        try init_obs_shape(ctx, work, shape, val, tag);
        return true;
    }
    var grew = false;
    switch (shape.*) {
        .empty => unreachable,
        .boolean => if (tag != .bool_v) return error.Bail,
        .integer => |*r| {
            // Only untyped model values (`b == 0`) compare cleanly against ints in TLC;
            // mixing ints with strings or typed model values would throw `EvalFailed` on `=`.
            if (tag == .model_v and p.get(val).b == 0) {
                try promote_int_to_enum(ctx, shape, r.lo, r.hi, val);
                return true;
            }
            if (tag != .int_v) return error.Bail;
            const iv = std.math.cast(i32, p.int_of(val)) orelse return error.Bail;
            if (iv < r.lo or iv > r.hi) grew = true;
            r.lo = @min(r.lo, iv);
            r.hi = @max(r.hi, iv);
        },
        .enumeration => |*xs| {
            if ((try ctx.find_val(xs.items, val)) == null) {
                if (xs.items.len >= lower.max_items) return error.Bail;
                try xs.append(ctx.gpa, val);
                grew = true;
            }
        },
        .subset => |*xs| {
            if (!value.ValuePool.is_set_tag(tag)) return error.Bail;
            const elems = try ctx.enumerate_set(val, lower.max_subset_elems);
            for (elems) |el| {
                if ((try ctx.find_val(xs.items, el)) == null) {
                    if (xs.items.len >= lower.max_subset_elems) return error.Bail;
                    try xs.append(ctx.gpa, el);
                    grew = true;
                }
            }
        },
        .record => |fields| try observe_record_into(ctx, work, fields, val),
        .function => |f| try observe_fcn_into(ctx, work, f.keys, f.elem, val),
        .sequence => |*s| {
            if (s.max_len == 0 and s.elem.* == .empty and tag == .tuple and
                is_hetero_tuple(p, val))
            {
                const empty_tup = p.mk_tuple(&.{}) catch |err| return lower.map_eval_err(err);
                var list: std.ArrayList(Id) = .empty;
                try list.append(ctx.gpa, empty_tup);
                try list.append(ctx.gpa, val);
                shape.* = .{ .enumeration = list };
                return true;
            }
            const prev_len = s.max_len;
            try observe_seq_into(ctx, work, s.elem, &s.max_len, val);
            if (s.max_len > prev_len) grew = true;
        },
    }
    assert(val != none);
    return grew;
}

fn init_obs_shape(
    ctx: ExtCtx,
    work: *std.ArrayList(ObsTask),
    shape: *ObsShape,
    val: Id,
    tag: value.Tag,
) Err!void {
    assert(shape.* == .empty);
    const p = &ctx.env.pool;
    switch (tag) {
        .bool_v => shape.* = .boolean,
        .int_v => {
            const iv = std.math.cast(i32, p.int_of(val)) orelse return error.Bail;
            shape.* = .{ .integer = .{ .lo = iv, .hi = iv } };
        },
        .str_v, .model_v => {
            var list: std.ArrayList(Id) = .empty;
            try list.append(ctx.gpa, val);
            shape.* = .{ .enumeration = list };
        },
        .record => {
            const e = p.get(val);
            if (e.n == 0 or e.n > lower.max_items) return error.Bail;
            const fields = try ctx.gpa.alloc(ObsRecField, e.n);
            for (fields, 0..) |*f, i| {
                f.* = .{ .name = p.kid(val, @intCast(i)), .shape = try new_obs(ctx.gpa) };
                const kv = p.kid(val, @intCast(e.n + i));
                try work.append(ctx.gpa, .{ .shape = f.shape, .val = kv });
            }
            shape.* = .{ .record = fields };
        },
        .fcn => {
            const e = p.get(val);
            if (e.n == 0 or e.n > lower.max_items) return error.Bail;
            const keys = try ctx.gpa.alloc(Id, e.n);
            const elem = try new_obs(ctx.gpa);
            for (0..e.n) |i| {
                keys[i] = p.kid(val, @intCast(i));
                try work.append(ctx.gpa, .{ .shape = elem, .val = p.kid(val, @intCast(e.n + i)) });
            }
            shape.* = .{ .function = .{ .keys = keys, .elem = elem } };
        },
        .tuple => try init_obs_tuple(ctx, work, shape, val),
        else => {
            if (!value.ValuePool.is_set_tag(tag)) return error.Bail;
            var list: std.ArrayList(Id) = .empty;
            const elems = try ctx.enumerate_set(val, lower.max_subset_elems);
            try list.appendSlice(ctx.gpa, elems);
            shape.* = .{ .subset = list };
        },
    }
    assert(shape.* != .empty);
}

fn init_obs_tuple(ctx: ExtCtx, work: *std.ArrayList(ObsTask), shape: *ObsShape, val: Id) Err!void {
    const p = &ctx.env.pool;
    assert(shape.* == .empty);
    assert(p.tag(val) == .tuple);
    const e = p.get(val);
    if (is_hetero_tuple(p, val)) {
        var list: std.ArrayList(Id) = .empty;
        try list.append(ctx.gpa, val);
        shape.* = .{ .enumeration = list };
        return;
    }
    const elem = try new_obs(ctx.gpa);
    for (0..e.n) |i| {
        const kid = p.kid(val, @intCast(i));
        // Sequence elements cannot themselves pack as nested sequences; enumerate tuples up front.
        if (elem.* == .empty and p.tag(kid) == .tuple) {
            elem.* = .{ .enumeration = .empty };
        }
        try work.append(ctx.gpa, .{ .shape = elem, .val = kid });
    }
    shape.* = .{ .sequence = .{ .elem = elem, .max_len = @intCast(e.n) } };
}

fn is_hetero_tuple(p: *const value.ValuePool, val: Id) bool {
    assert(p.tag(val) == .tuple);
    const e = p.get(val);
    if (e.n < 2) return false;
    const t0 = p.tag(p.kid(val, 0));
    for (1..e.n) |i| {
        if (p.tag(p.kid(val, @intCast(i))) != t0) return true;
    }
    assert(e.n >= 2);
    return false;
}

fn observe_record_into(
    ctx: ExtCtx,
    work: *std.ArrayList(ObsTask),
    fields: []ObsRecField,
    val: Id,
) Err!void {
    const p = &ctx.env.pool;
    assert(fields.len > 0);
    if (p.tag(val) != .record) return error.Bail;
    const e = p.get(val);
    if (e.n != fields.len) return error.Bail;
    for (fields, 0..) |f, i| {
        if (p.kid(val, @intCast(i)) != f.name) return error.Bail;
        try work.append(ctx.gpa, .{ .shape = f.shape, .val = p.kid(val, @intCast(e.n + i)) });
    }
    assert(e.n == fields.len);
}

fn observe_fcn_into(
    ctx: ExtCtx,
    work: *std.ArrayList(ObsTask),
    keys: []const Id,
    elem: *ObsShape,
    val: Id,
) Err!void {
    const p = &ctx.env.pool;
    assert(keys.len > 0);
    if (p.tag(val) == .fcn) {
        const e = p.get(val);
        if (e.n != keys.len) return error.Bail;
        for (keys, 0..) |k, i| {
            const eq = p.value_eq(p.kid(val, @intCast(i)), k) catch |err|
                return lower.map_eval_err(err);
            if (!eq) return error.Bail;
            try work.append(ctx.gpa, .{ .shape = elem, .val = p.kid(val, @intCast(e.n + i)) });
        }
        return;
    }
    if (p.tag(val) == .tuple) {
        const e = p.get(val);
        if (e.n != keys.len) return error.Bail;
        for (0..e.n) |i| {
            try work.append(ctx.gpa, .{ .shape = elem, .val = p.kid(val, @intCast(i)) });
        }
        return;
    }
    return error.Bail;
}

fn observe_seq_into(
    ctx: ExtCtx,
    work: *std.ArrayList(ObsTask),
    elem: *ObsShape,
    max_len: *u16,
    val: Id,
) Err!void {
    const p = &ctx.env.pool;
    assert(val != none);
    if (p.tag(val) != .tuple) return error.Bail;
    const e = p.get(val);
    if (e.n > 64) return error.Bail;
    if (e.n > max_len.*) max_len.* = @intCast(e.n);
    for (0..e.n) |i| {
        const kid = p.kid(val, @intCast(i));
        if (elem.* == .empty and p.tag(kid) == .tuple) {
            elem.* = .{ .enumeration = .empty };
        } else if (elem.* == .sequence) {
            return error.Bail;
        }
        try work.append(ctx.gpa, .{ .shape = elem, .val = kid });
    }
    assert(max_len.* <= 64);
}

fn state_fp(p: *value.ValuePool, row: []const Id) Err!u128 {
    assert(row.len > 0);
    var h = std.crypto.hash.Blake3.init(.{});
    for (row) |v| {
        const fp = p.value_fp(v) catch |err| return lower.map_eval_err(err);
        var buf: [16]u8 = undefined;
        std.mem.writeInt(u64, buf[0..8], fp.lo, .little);
        std.mem.writeInt(u64, buf[8..16], fp.hi, .little);
        h.update(&buf);
    }
    var out: [16]u8 = undefined;
    h.final(&out);
    assert(row.len <= 64);
    return std.mem.readInt(u128, &out, .little);
}

fn check_prerun_state(env: *eval.ModelEnv, row: []const Id) Err!bool {
    assert(row.len == env.var_count());
    for (env.constraints.items) |c| {
        const ok = env.eval_pred(c, row, null) catch |err| return lower.map_eval_err(err);
        if (!ok) return false;
    }
    for (env.invariants.items) |inv| {
        const ok = env.eval_pred(inv, row, null) catch |err| return lower.map_eval_err(err);
        if (!ok) return error.Bail;
    }
    assert(row.len > 0);
    return true;
}

fn bit_width_lb(max_code: u64) u32 {
    assert(max_code < std.math.maxInt(u64));
    const w: u32 = if (max_code == 0) 0 else @intCast(64 - @clz(max_code));
    assert(w <= 64);
    return w;
}

/// Returns strict lower bound on packed bits for `root`, or `null` if shape is not GPU-lowerable
/// (e.g. a sequence whose element is composite or a wide subset > 64 elements).
fn obs_min_bits(root: *const ObsShape) ?u32 {
    const Item = struct { shape: *const ObsShape, mult: u32 };
    var stack: [64]Item = undefined;
    var sp: usize = 1;
    stack[0] = .{ .shape = root, .mult = 1 };
    var total: u32 = 0;
    while (sp > 0) {
        sp -= 1;
        const cur = stack[sp];
        switch (cur.shape.*) {
            .empty => {},
            .boolean => total +|= cur.mult,
            .integer => |r| {
                const span: u64 = @intCast(@as(i64, r.hi) - r.lo);
                total +|= cur.mult *| bit_width_lb(span);
            },
            .enumeration => |xs| if (xs.items.len > 1) {
                total +|= cur.mult *| bit_width_lb(xs.items.len - 1);
            },
            .subset => |xs| total +|= cur.mult *| @as(u32, @intCast(xs.items.len)),
            .record => |fields| for (fields) |rf| if (sp < stack.len) {
                stack[sp] = .{ .shape = rf.shape, .mult = cur.mult };
                sp += 1;
            },
            .function => |f| if (sp < stack.len) {
                stack[sp] = .{
                    .shape = f.elem,
                    .mult = cur.mult *| @as(u32, @intCast(f.keys.len)),
                };
                sp += 1;
            },
            .sequence => |s| {
                switch (s.elem.*) {
                    .record, .function => return null,
                    .subset => |xs| if (xs.items.len > 64) return null,
                    else => {},
                }
                const cap = @max(s.max_len, 1);
                total +|= cur.mult *| bit_width_lb(cap);
                if (s.max_len > 0 and sp < stack.len) {
                    stack[sp] = .{ .shape = s.elem, .mult = cur.mult *| s.max_len };
                    sp += 1;
                }
            },
        }
    }
    assert(sp == 0);
    return total;
}

fn observe_seq_len_into(
    ctx: ExtCtx,
    pool: *const DomPool,
    root_dom: DomId,
    root_val: Id,
    max_len: *u16,
) Err!bool {
    assert(root_dom < pool.nodes.items.len);
    assert(root_val != none);
    const p = &ctx.env.pool;
    const Item = struct { dom: DomId, val: Id };
    var work: [64]Item = undefined;
    var sp: usize = 1;
    work[0] = .{ .dom = root_dom, .val = root_val };
    var grew = false;
    while (sp > 0) {
        sp -= 1;
        const cur = work[sp];
        switch (pool.nodes.items[cur.dom].kind) {
            .sequence => {
                if (p.tag(cur.val) != .tuple) return error.Bail;
                const n = p.get(cur.val).n;
                if (n > 64) return error.Bail;
                if (n > max_len.*) {
                    max_len.* = @intCast(n);
                    grew = true;
                }
            },
            .function => |f| {
                const tag = p.tag(cur.val);
                const e = p.get(cur.val);
                if (tag == .fcn) {
                    for (0..e.n) |i| if (sp < work.len) {
                        work[sp] = .{ .dom = f.elem, .val = p.kid(cur.val, @intCast(e.n + i)) };
                        sp += 1;
                    };
                } else if (tag == .tuple) {
                    for (0..e.n) |i| if (sp < work.len) {
                        work[sp] = .{ .dom = f.elem, .val = p.kid(cur.val, @intCast(i)) };
                        sp += 1;
                    };
                } else return error.Bail;
            },
            .record => |fields| {
                if (p.tag(cur.val) != .record) return error.Bail;
                const e = p.get(cur.val);
                for (fields) |rf| {
                    for (0..e.n) |k| {
                        if (p.kid(cur.val, @intCast(k)) == rf.name) {
                            if (sp < work.len) {
                                work[sp] = .{
                                    .dom = rf.dom,
                                    .val = p.kid(cur.val, @intCast(e.n + k)),
                                };
                                sp += 1;
                            }
                            break;
                        }
                    }
                }
            },
            else => {},
        }
    }
    return grew;
}

const PrerunState = struct {
    pool: *const DomPool,
    vars: []const VarLayoutInfo,
    obs: []*ObsShape,
    seq_lens: []u16,
    known_bits: u32,
};

fn observe_prerun_row(ctx: ExtCtx, ps: *PrerunState, row: []const Id) Err!bool {
    assert(row.len == ps.vars.len);
    assert(ps.obs.len == ps.vars.len);
    var grew = false;
    var extra_bits: u32 = 0;
    for (ps.vars, 0..) |v, vi| {
        if (v.dom == none) {
            if (try observe_val(ctx, ps.obs[vi], row[vi])) grew = true;
            const lb = obs_min_bits(ps.obs[vi]) orelse return error.Bail;
            extra_bits +|= lb;
        } else if (var_needs_seq_cap(ps.pool, v)) {
            if (try observe_seq_len_into(ctx, ps.pool, v.dom, row[vi], &ps.seq_lens[vi])) {
                grew = true;
            }
            if (ps.seq_lens[vi] > 0) {
                const full = ps.pool.min_dom_bits(v.dom, ps.seq_lens[vi]);
                const base = ps.pool.min_dom_bits(v.dom, 0);
                extra_bits +|= full -| base;
            }
        }
    }
    if (ps.known_bits +| extra_bits >= 512) return error.Bail;
    return grew;
}

fn infer_from_prerun(
    ctx: ExtCtx,
    pool: *DomPool,
    vars: []VarLayoutInfo,
    extra: *const ExtraBounds,
    init_rows: []const Id,
    known_bits: u32,
    check_deadlock: bool,
) Err!void {
    assert(vars.len == ctx.env.var_count());
    const env = ctx.env;
    const nvars = vars.len;
    assert(init_rows.len > 0 and init_rows.len % nvars == 0);
    const saved_budget = env.step_budget;
    env.step_budget = max_prerun_steps;
    defer env.step_budget = saved_budget;

    const obs = try ctx.gpa.alloc(*ObsShape, nvars);
    for (0..nvars) |i| obs[i] = try new_obs(ctx.gpa);
    const seq_lens = try ctx.gpa.alloc(u16, nvars);
    @memset(seq_lens, 0);
    var ps: PrerunState = .{
        .pool = pool,
        .vars = vars,
        .obs = obs,
        .seq_lens = seq_lens,
        .known_bits = known_bits,
    };

    var queue: std.ArrayList(Id) = .empty;
    defer queue.deinit(ctx.gpa);
    var seen: std.AutoHashMapUnmanaged(u128, void) = .empty;
    defer seen.deinit(ctx.gpa);

    const n_init = init_rows.len / nvars;
    for (0..n_init) |ri| {
        const row = init_rows[ri * nvars ..][0..nvars];
        if (!try check_prerun_state(env, row)) continue;
        const fp = try state_fp(&env.pool, row);
        const gop = try seen.getOrPut(ctx.gpa, fp);
        if (!gop.found_existing) {
            _ = try observe_prerun_row(ctx, &ps, row);
            try queue.appendSlice(ctx.gpa, row);
            if (seen.count() >= max_prerun_states) break;
        }
    }
    if (seen.count() == 0) return error.Bail;

    try run_prerun_bfs(ctx, &queue, &seen, &ps, nvars, check_deadlock);
    try collect_static_except_literals(ctx, vars, obs);
    try materialize_obs_domains(ctx, pool, vars, extra, obs, seq_lens);
}

fn prerun_probe_failed(env: *const eval.ModelEnv, seen_count: usize) bool {
    assert(max_prerun_steps >= prerun_probe_steps);
    const rem = env.step_budget orelse return false;
    const spent = max_prerun_steps -| rem;
    assert(spent <= max_prerun_steps);
    return spent >= prerun_probe_steps and seen_count < prerun_probe_min_states;
}

fn run_prerun_bfs(
    ctx: ExtCtx,
    queue: *std.ArrayList(Id),
    seen: *std.AutoHashMapUnmanaged(u128, void),
    ps: *PrerunState,
    nvars: usize,
    check_deadlock: bool,
) Err!void {
    assert(nvars > 0 and nvars <= 64);
    const env = ctx.env;
    var head: usize = 0;
    var succs: std.ArrayList(Id) = .empty;
    defer succs.deinit(env.gpa);
    var acts: std.ArrayList(u32) = .empty;
    defer acts.deinit(env.gpa);
    var cur_copy: [64]Id = undefined;

    while (head * nvars < queue.items.len and seen.count() < max_prerun_states) : (head += 1) {
        if (prerun_probe_failed(env, seen.count())) return error.Bail;
        @memcpy(cur_copy[0..nvars], queue.items[head * nvars ..][0..nvars]);
        succs.clearRetainingCapacity();
        acts.clearRetainingCapacity();
        env.eval_next(cur_copy[0..nvars], &succs, &acts) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => {
                if (env.step_budget != null and env.step_budget.? == 0 and
                    seen.count() >= max_prerun_settle)
                {
                    env.abort();
                    break;
                }
                return error.Bail;
            },
        };
        if (succs.items.len == 0 and check_deadlock) return error.Bail;
        try ingest_prerun_succs(ctx, queue, seen, ps, succs.items, nvars);
    }
    // If BFS finished the entire state space within the pre-run cap, decline compiling tiny specs.
    if (head * nvars >= queue.items.len and seen.count() < max_prerun_settle) return error.Bail;
    assert(seen.count() > 0);
}

fn ingest_prerun_succs(
    ctx: ExtCtx,
    queue: *std.ArrayList(Id),
    seen: *std.AutoHashMapUnmanaged(u128, void),
    ps: *PrerunState,
    succs: []const Id,
    nvars: usize,
) Err!void {
    assert(nvars > 0 and nvars <= 64);
    const env = ctx.env;
    const n_succ = succs.len / nvars;
    for (0..n_succ) |si| {
        const row = succs[si * nvars ..][0..nvars];
        const ok = check_prerun_state(env, row) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.Bail => {
                if (env.step_budget != null and env.step_budget.? == 0 and
                    seen.count() >= max_prerun_settle)
                {
                    env.abort();
                    return;
                }
                return error.Bail;
            },
        };
        if (!ok) continue;
        const fp = try state_fp(&env.pool, row);
        const gop = try seen.getOrPut(ctx.gpa, fp);
        if (!gop.found_existing) {
            _ = try observe_prerun_row(ctx, ps, row);
            try queue.appendSlice(ctx.gpa, row);
            if (seen.count() >= max_prerun_states) break;
        }
    }
    assert(seen.count() <= max_prerun_states);
}

/// Enriches unresolved function/scalar observed shapes with static constant literals assigned
/// via `[v EXCEPT ![...] = CONST]` in `Next` (e.g., terminal PlusCal `pc` labels like `"Done"`).
fn collect_static_except_literals(
    ctx: ExtCtx,
    vars: []const VarLayoutInfo,
    obs: []*ObsShape,
) Err!void {
    assert(vars.len == obs.len);
    var work: std.ArrayList(Term) = .empty;
    defer work.deinit(ctx.gpa);
    for (ctx.env.actions.items) |act| {
        try work.append(ctx.gpa, .{ .node = act.node, .env = act.env });
    }
    var steps: u32 = 0;
    while (work.pop()) |raw| {
        steps += 1;
        if (steps > lower.max_work) break;
        const t = ctx.expand(raw) catch |e| {
            try oom_only(e);
            continue;
        };
        const n = ctx.expr(t);
        switch (n) {
            .op => |o| {
                if (o.kind == .and_op or o.kind == .conj_list or o.kind == .or_op or
                    o.kind == .disj_list)
                {
                    for (ctx.args(o.args)) |a| try work.append(ctx.gpa, t.with(a));
                } else if (o.kind == .eq) {
                    try record_except_rhs_consts(ctx, vars, obs, t, ctx.args(o.args));
                }
            },
            .if_expr => |ie| {
                try work.append(ctx.gpa, t.with(ie.then_br));
                try work.append(ctx.gpa, t.with(ie.else_br));
            },
            .case_expr => |ce| {
                const arms = ast.AstStore.get_slice(ast.CaseArm, &ctx.store.case_arms, ce.arms);
                for (arms) |arm| try work.append(ctx.gpa, t.with(arm.body));
                if (ce.other != none) try work.append(ctx.gpa, t.with(ce.other));
            },
            .let_in => |li| {
                const le = ctx.let_scope(t.env, li) catch continue;
                try work.append(ctx.gpa, .{ .node = li.body, .env = le });
            },
            .quant => |q| if (!q.is_forall) try work.append(ctx.gpa, t.with(q.body)),
            else => {},
        }
    }
    assert(vars.len <= 64);
}

fn oom_only(err: Err) error{OutOfMemory}!void {
    return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.Bail => {},
    };
}

fn record_except_rhs_consts(
    ctx: ExtCtx,
    vars: []const VarLayoutInfo,
    obs: []*ObsShape,
    t: Term,
    xs: []const ast.NodeId,
) Err!void {
    assert(vars.len == obs.len);
    if (xs.len != 2) return;
    const lhs = ctx.expand(t.with(xs[0])) catch |e| return oom_only(e);
    const ln = ctx.expr(lhs);
    if (ln != .op or ln.op.kind != .prime) return;
    const px = ctx.args(ln.op.args);
    if (px.len != 1) return;
    const vn = ctx.expand(lhs.with(px[0])) catch |e| return oom_only(e);
    const vi = ctx.variable_of(vn) orelse return;
    if (vars[vi].dom != none) return;
    const rhs = ctx.expand(t.with(xs[1])) catch |e| return oom_only(e);
    const rn = ctx.expr(rhs);
    if (rn == .except and obs[vi].* == .function) {
        const upds = ast.AstStore.get_slice(
            ast.ExceptUpdate,
            &ctx.store.except_updates,
            rn.except.updates,
        );
        for (upds) |u| {
            const pe = ast.AstStore.get_slice(ast.ExceptPathElem, &ctx.store.except_paths, u.path);
            if (pe.len != 1 or pe[0].is_field) continue;
            const maybe = ctx.eval_const(rhs.with(u.value)) catch |e| {
                try oom_only(e);
                continue;
            };
            const cv = maybe orelse continue;
            if (observe_val(ctx, obs[vi].function.elem, cv)) |_| {} else |e| try oom_only(e);
        }
    } else if (obs[vi].* == .enumeration) {
        const cv = (ctx.eval_const(rhs) catch |e| return oom_only(e)) orelse return;
        _ = observe_val(ctx, obs[vi], cv) catch |e| return oom_only(e);
    }
    assert(vi < vars.len);
}

fn find_matching_universe(
    ctx: ExtCtx,
    pool: *const DomPool,
    vars: []const VarLayoutInfo,
    elem: *const ObsShape,
) Err!?[]const Id {
    assert(vars.len <= 64);
    var best: ?[]const Id = null;
    for (vars) |v| {
        if (v.dom == none) continue;
        const node = pool.nodes.items[v.dom];
        const cand: []const Id = switch (node.kind) {
            .subset => |xs| xs,
            .enumeration => |xs| xs,
            else => continue,
        };
        if (cand.len == 0 or cand.len > 64) continue;
        if (obs_fits_universe(ctx, elem, cand)) {
            if (best == null or cand.len < best.?.len) best = cand;
        }
    }
    assert(best == null or best.?.len <= 64);
    return best;
}

fn obs_fits_universe(ctx: ExtCtx, elem: *const ObsShape, univ: []const Id) bool {
    assert(univ.len > 0);
    assert(univ.len <= 64);
    switch (elem.*) {
        .empty => return true,
        .enumeration => |xs| {
            for (xs.items) |v| {
                const found = ctx.find_val(univ, v) catch return false;
                if (found == null) return false;
            }
            return true;
        },
        else => return false,
    }
}

fn materialize_obs_domains(
    ctx: ExtCtx,
    pool: *DomPool,
    vars: []VarLayoutInfo,
    extra: *const ExtraBounds,
    obs: []*ObsShape,
    seq_lens: []const u16,
) Err!void {
    assert(vars.len == obs.len);
    assert(vars.len == seq_lens.len);
    for (vars, 0..) |*v, vi| {
        if (v.dom == none) {
            v.dom = try obs_to_dom(ctx, pool, vars, extra, @intCast(vi), none, obs[vi]);
            v.speculative = true;
        } else if (var_needs_seq_cap(pool, v.*)) {
            const cap: u16 = @min(@as(u16, 64), @max(seq_lens[vi] + seq_headroom, 4));
            v.seq_cap = cap;
            v.speculative = true;
        }
    }
    assert(!has_unresolved(pool, vars));
}

fn obs_to_dom(
    ctx: ExtCtx,
    pool: *DomPool,
    vars: []const VarLayoutInfo,
    extra: *const ExtraBounds,
    vi: u32,
    rec_field: ast.StrId,
    root: *const ObsShape,
) Err!DomId {
    assert(vi < vars.len);
    const Slot = union(enum) { root, fcn: DomId, seq: DomId, rec: struct { id: DomId, i: usize } };
    const Work = struct { slot: Slot, field: ast.StrId, shape: *const ObsShape };
    var work: std.ArrayList(Work) = .empty;
    defer work.deinit(ctx.gpa);
    try work.append(ctx.gpa, .{ .slot = .root, .field = rec_field, .shape = root });
    var root_id: DomId = none;
    var steps: u32 = 0;
    while (work.pop()) |task| {
        steps += 1;
        if (steps > 1024) return error.Bail;
        const nid = try obs_one_to_dom(ctx, pool, vars, extra, vi, task.field, task.shape, &work);
        switch (task.slot) {
            .root => root_id = nid,
            .fcn => |fid| pool.nodes.items[fid].kind.function.elem = nid,
            .seq => |sid| pool.nodes.items[sid].kind.sequence.elem = nid,
            .rec => |rc| pool.nodes.items[rc.id].kind.record[rc.i].dom = nid,
        }
    }
    assert(root_id != none);
    return root_id;
}

fn obs_int_to_dom(
    pool: *DomPool,
    vars: []const VarLayoutInfo,
    extra: *const ExtraBounds,
    vi: u32,
    field: ast.StrId,
    obs_lo: i32,
    obs_hi: i32,
) Err!DomId {
    assert(vi < vars.len);
    assert(obs_lo <= obs_hi);
    var lo: i64 = @as(i64, obs_lo) - int_headroom;
    var hi: i64 = @as(i64, obs_hi) + int_headroom;
    if (field != none) {
        if (extra.lookup_field(vi, field)) |fb| {
            const pad: i64 = if (fb.exact) 0 else 4;
            if (fb.lo > std.math.minInt(i32)) lo = @max(lo, @as(i64, fb.lo) - pad);
            if (fb.hi < std.math.maxInt(i32)) hi = @min(hi, @as(i64, fb.hi) + pad);
        }
    } else {
        if (vars[vi].int_lo == 0) {
            lo = @max(lo, 0);
        } else if (vars[vi].int_lo > std.math.minInt(i32)) {
            lo = @max(lo, @as(i64, vars[vi].int_lo) - 4);
        }
        if (vars[vi].int_hi < std.math.maxInt(i32)) hi = @min(hi, @as(i64, vars[vi].int_hi) + 4);
    }
    if (lo > obs_lo) lo = obs_lo;
    if (hi < obs_hi) hi = obs_hi;
    const lo32 = std.math.cast(i32, lo) orelse return error.Bail;
    const hi32 = std.math.cast(i32, hi) orelse return error.Bail;
    return pool.add(.{ .integer = .{ .lo = lo32, .hi = hi32 } });
}

fn obs_enum_to_dom(ctx: ExtCtx, pool: *DomPool, items: []const Id) Err!DomId {
    assert(pool.nodes.items.len < lower.max_work);
    if (items.len == 0) return error.Bail;
    const p = &ctx.env.pool;
    var n_ints: u32 = 0;
    var max_i: i64 = std.math.minInt(i64);
    for (items) |v| {
        if (p.tag(v) == .int_v) {
            n_ints += 1;
            max_i = @max(max_i, p.int_of(v));
        }
    }
    if (n_ints < 2 or n_ints == items.len or items.len >= 64) {
        assert(items.len > 0);
        return pool.add(.{ .enumeration = items });
    }
    var out: std.ArrayList(Id) = .empty;
    try out.appendSlice(ctx.gpa, items);
    var v: i64 = max_i + 1;
    const limit = max_i + int_headroom;
    while (v <= limit and out.items.len < 64) : (v += 1) {
        const vid = p.mk_int(v) catch |err| return lower.map_eval_err(err);
        if ((try ctx.find_val(out.items, vid)) == null) try out.append(ctx.gpa, vid);
    }
    assert(out.items.len >= items.len);
    return pool.add(.{ .enumeration = out.items });
}

fn obs_one_to_dom(
    ctx: ExtCtx,
    pool: *DomPool,
    vars: []const VarLayoutInfo,
    extra: *const ExtraBounds,
    vi: u32,
    field: ast.StrId,
    shape: *const ObsShape,
    work: anytype,
) Err!DomId {
    assert(vi < vars.len);
    assert(vi < extra.seq_elem.len);
    switch (shape.*) {
        .empty => return error.Bail,
        .boolean => return pool.add(.boolean),
        .integer => |r| return obs_int_to_dom(pool, vars, extra, vi, field, r.lo, r.hi),
        .enumeration => |xs| return obs_enum_to_dom(ctx, pool, xs.items),
        .subset => |xs| {
            if (xs.items.len == 0) return error.Bail;
            return pool.add(.{ .subset = xs.items });
        },
        .record => |fields| {
            const rf = try ctx.gpa.alloc(RecFieldDom, fields.len);
            const rid = try pool.add(.{ .record = rf });
            for (fields, rf, 0..) |src, *dst, i| {
                dst.* = .{ .name = src.name, .dom = none };
                try work.append(ctx.gpa, .{
                    .slot = .{ .rec = .{ .id = rid, .i = i } },
                    .field = src.name,
                    .shape = src.shape,
                });
            }
            return rid;
        },
        .function => |f| {
            const fid = try pool.add(.{ .function = .{ .keys = f.keys, .elem = none } });
            try work.append(ctx.gpa, .{ .slot = .{ .fcn = fid }, .field = none, .shape = f.elem });
            return fid;
        },
        .sequence => |s| {
            const raw_cap: u16 = if (vars[vi].seq_cap > 0)
                @max(s.max_len, vars[vi].seq_cap)
            else
                @max(s.max_len + seq_headroom, seq_min_cap);
            const cap: u16 = @min(@as(u16, 64), raw_cap);
            if (try find_matching_universe(ctx, pool, vars, s.elem)) |univ| {
                const sid = try pool.add(.{ .sequence = .{ .elem = none, .capacity = cap } });
                const eid = try pool.add(.{ .enumeration = univ });
                pool.nodes.items[sid].kind.sequence.elem = eid;
                return sid;
            }
            if (s.elem.* == .empty) {
                return materialize_empty_seq(ctx, pool, extra.seq_elem[vi], cap);
            }
            const sid = try pool.add(.{ .sequence = .{ .elem = none, .capacity = cap } });
            try work.append(ctx.gpa, .{ .slot = .{ .seq = sid }, .field = none, .shape = s.elem });
            return sid;
        },
    }
}

fn materialize_empty_seq(ctx: ExtCtx, pool: *DomPool, hint_val: Id, cap: u16) Err!DomId {
    assert(cap > 0 and cap <= 64);
    if (hint_val == none) return error.Bail;
    const p = &ctx.env.pool;
    const elem_dom: DomId = switch (p.tag(hint_val)) {
        .inf_nat => try pool.add(.{ .integer = .{ .lo = 0, .hi = @intCast(int_headroom) } }),
        .inf_int => try pool.add(.{ .integer = .{
            .lo = -@as(i32, @intCast(int_headroom)),
            .hi = @intCast(int_headroom),
        } }),
        else => try pool.build_from_val(ctx, hint_val),
    };
    const sid = try pool.add(.{ .sequence = .{ .elem = elem_dom, .capacity = cap } });
    assert(sid < pool.nodes.items.len);
    return sid;
}

test "gpu_dom_infer: early abort on non-scalar seq elem and static Cardinality bound" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;

    // Sequence of records cannot pack into scalar GPU sequence -> immediate state-0 abort.
    const rec_seq_tla =
        \\---- MODULE RecSeqAbort ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLE q
        \\Init == q = <<[a |-> 0, b |-> 1]>>
        \\Next == q' = Append(q, [a |-> Len(q), b |-> 1])
        \\====
    ;
    var env1: gpu_ir.LoadedEnv = undefined;
    try env1.load_buffers(gpa, io, rec_seq_tla, "INIT Init\nNEXT Next\n");
    defer env1.deinit(gpa);
    var d1: gpu_ir.LowerDiag = .{};
    try testing.expectError(
        error.GpuUnsupported,
        lower.try_lower_extended(gpa, &env1.env, .{}, &d1),
    );
    try testing.expect(d1.reason.len > 0);

    // Variable bounded statically by `rdv = Cardinality({p \in 1..4 : ...})` skips prerun!
    const card_tla =
        \\---- MODULE CardBound ----
        \\EXTENDS Integers, FiniteSets
        \\VARIABLES pc, rdv
        \\Init == pc = [p \in 1..4 |-> 0] /\ rdv = 0
        \\Next == \E p \in 1..4 :
        \\  \/ (pc[p] = 0 /\ pc' = [pc EXCEPT ![p] = 1] /\ rdv' = rdv + 1)
        \\  \/ (pc[p] = 1 /\ pc' = [pc EXCEPT ![p] = 0] /\ rdv' = rdv - 1)
        \\TypeOK == pc \in [1..4 -> 0..1] /\ rdv \in Int
        \\CardInv == rdv = Cardinality({p \in 1..4 : pc[p] = 1})
        \\====
    ;
    const card_cfg = "INIT Init\nNEXT Next\nINVARIANTS TypeOK CardInv\n";
    var env2: gpu_ir.LoadedEnv = undefined;
    try env2.load_buffers(gpa, io, card_tla, card_cfg);
    defer env2.deinit(gpa);
    var d2: gpu_ir.LowerDiag = .{};
    var prog2 = try lower.try_lower_extended(gpa, &env2.env, .{}, &d2);
    defer prog2.deinit(gpa);
    try testing.expect(prog2.init_states.len == 1);
    try testing.expect(prog2.action_count() > 0);
    // CardInv bound is speculative (`trusted_domains == false`) so bugs bail cleanly.
    try testing.expect(!prog2.trusted_domains);
}

test "gpu_dom_infer: mixed Int union sentinel observation and bounded UNION Seq domain" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;

    // `UNION { [1..k -> 0..2] : k \in 0..3 }` lowers directly to bounded sequence domain!
    const useq_tla =
        \\---- MODULE BoundedSeqUnion ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLE s
        \\Init == s = <<>>
        \\Next ==
        \\  \/ (Len(s) < 3 /\ s' = Append(s, Len(s)))
        \\  \/ (Len(s) > 0 /\ s' = Tail(s))
        \\TypeOK == s \in UNION { [1..k -> 0..2] : k \in 0..3 }
        \\====
    ;
    var env1: gpu_ir.LoadedEnv = undefined;
    try env1.load_buffers(gpa, io, useq_tla, "INIT Init\nNEXT Next\nINVARIANT TypeOK\n");
    defer env1.deinit(gpa);
    var d1: gpu_ir.LowerDiag = .{};
    var prog1 = try lower.try_lower_extended(gpa, &env1.env, .{}, &d1);
    defer prog1.deinit(gpa);
    try testing.expectEqual(@as(usize, 1), prog1.sequences.len);
    try testing.expectEqual(@as(u16, 3), prog1.sequences[0].capacity);
    try testing.expect(prog1.trusted_domains);

    // Mixed `Int \cup {NULL}` (untyped model value) promotes in either order with int headroom.
    const mix_tla =
        \\---- MODULE MixedIntSentinel ----
        \\EXTENDS Naturals
        \\CONSTANT NULL
        \\VARIABLES x, y, c
        \\Init == x = NULL /\ y = 0 /\ c = 0
        \\Next ==
        \\  \/ (c < 200 /\ x' = c /\ y' = NULL /\ c' = c + 1)
        \\  \/ (c < 200 /\ x' = NULL /\ y' = c /\ c' = c + 1)
        \\TypeOK == c \in 0..200
        \\====
    ;
    const mix_cfg = "CONSTANT NULL = NULL\nINIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    var env2: gpu_ir.LoadedEnv = undefined;
    try env2.load_buffers(gpa, io, mix_tla, mix_cfg);
    defer env2.deinit(gpa);
    var d2: gpu_ir.LowerDiag = .{};
    var prog2 = try lower.try_lower_extended(gpa, &env2.env, .{}, &d2);
    defer prog2.deinit(gpa);
    try testing.expectEqual(@as(usize, 3), prog2.vars.len);
    try testing.expect(!prog2.trusted_domains);
}

test "gpu_dom_infer: infer_static_unions sets speculative=true, seq cap clamps <=64, tuple obs" {
    const testing = std.testing;
    const gpu_sim = @import("gpu_sim.zig");
    const gpa = testing.allocator;
    const io = testing.io;

    // P1 #4: infer_static_unions must mark inferred subset domains speculative (`!trusted`).
    const union_tla =
        \\---- MODULE StaticUnionSpeculative ----
        \\EXTENDS Naturals
        \\VARIABLE s
        \\Init == s = {1}
        \\Next == s' = s \cup {2}
        \\====
    ;
    var env_u: gpu_ir.LoadedEnv = undefined;
    try env_u.load_buffers(gpa, io, union_tla, "INIT Init\nNEXT Next\n");
    defer env_u.deinit(gpa);
    var diag: gpu_ir.LowerDiag = .{};
    var prog_u = try lower.try_lower_extended(gpa, &env_u.env, .{}, &diag);
    defer prog_u.deinit(gpa);
    try testing.expect(!prog_u.trusted_domains);
    const res_u = try gpu_sim.run_sim(gpa, &prog_u, .{});
    try testing.expectEqual(gpu_sim.GpuViolationKind.none, res_u.violation);
    try testing.expectEqual(@as(u64, 2), res_u.distinct);

    // P1 #3: observed sequence of length 60 (`60 + seq_headroom = 66`) clamps cap to <= 64.
    const long_seq_tla =
        \\---- MODULE LongSeqClamp ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLES q, c
        \\Init == q = <<>> /\ c = 0
        \\Next ==
        \\  \/ (Len(q) < 60 /\ q' = Append(q, 0) /\ UNCHANGED c)
        \\  \/ (Len(q) = 60 /\ c < 200 /\ UNCHANGED q /\ c' = c + 1)
        \\TypeOK == c \in 0..200
        \\====
    ;
    var env_s: gpu_ir.LoadedEnv = undefined;
    try env_s.load_buffers(gpa, io, long_seq_tla, "INIT Init\nNEXT Next\nINVARIANT TypeOK\n");
    defer env_s.deinit(gpa);
    var prog_s = try lower.try_lower_extended(gpa, &env_s.env, .{}, &diag);
    defer prog_s.deinit(gpa);
    try testing.expectEqual(@as(usize, 1), prog_s.sequences.len);
    try testing.expect(prog_s.sequences[0].capacity <= 64);
    try testing.expect(prog_s.sequences[0].capacity >= 60);

    // P2 #2: sequence of tuples preserves initial-state tuple `<<1, 2>>` when observing `<<3, 4>>`.
    const tup_seq_tla =
        \\---- MODULE TupleSeqPreserve ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLES q, c
        \\Init == q = <<<<1, 2>>>> /\ c = 0
        \\Next ==
        \\  \/ (c < 200 /\ c' = c + 1 /\ q' = IF c = 0 THEN <<<<3, 4>>>> ELSE q)
        \\  \/ (c = 200 /\ UNCHANGED <<q, c>>)
        \\TypeOK == c \in 0..200
        \\====
    ;
    var env_t: gpu_ir.LoadedEnv = undefined;
    try env_t.load_buffers(gpa, io, tup_seq_tla, "INIT Init\nNEXT Next\nINVARIANT TypeOK\n");
    defer env_t.deinit(gpa);
    var prog_t = try lower.try_lower_extended(gpa, &env_t.env, .{}, &diag);
    defer prog_t.deinit(gpa);
    const res_t = try gpu_sim.run_sim(gpa, &prog_t, .{});
    try testing.expectEqual(gpu_sim.GpuViolationKind.none, res_t.violation);
    try testing.expectEqual(@as(u64, 201), res_t.distinct);
}
