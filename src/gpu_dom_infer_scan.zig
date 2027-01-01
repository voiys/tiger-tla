//! Stage A of `gpu_dom_infer.zig`: elementwise function domains and integer bounds.
//!
//! Static-only scans of invariants, constraints and an unconfigured root `TypeOK`, plus the
//! shared unresolved-variable helpers used by the later stages.

const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const gpu_ir = @import("gpu_ir.zig");
const intern = @import("intern.zig");
const lower = @import("gpu_lower.zig");
const lower_types = @import("gpu_lower_types.zig");
const value = @import("value.zig");

const Allocator = std.mem.Allocator;
const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;
const Id = value.ValueId;
const none = intern.invalid_id;
const Err = lower.Err;
const Term = lower.Term;
const ExtCtx = lower.ExtCtx;
const DomId = lower.DomId;
const DomPool = lower.DomPool;
const VarLayoutInfo = lower.VarLayoutInfo;

const FieldBound = struct {
    var_idx: u32,
    field: intern.StrId,
    lo: i32 = std.math.minInt(i32),
    hi: i32 = std.math.maxInt(i32),
    exact: bool = false,
};

pub const FieldDomEntry = struct {
    var_idx: u32,
    field: intern.StrId,
    dom: DomId,
    quant_keys: ?[]const Id = null,
    from_inv: bool = false,
};

pub const ExtraBounds = struct {
    fields: std.ArrayList(FieldBound) = .empty,
    field_doms: std.ArrayList(FieldDomEntry) = .empty,
    seq_elem: [64]Id = @splat(none),

    pub fn deinit(self: *ExtraBounds, gpa: Allocator) void {
        assert(self.fields.items.len <= 1024);
        assert(self.field_doms.items.len <= 1024);
        self.fields.deinit(gpa);
        self.field_doms.deinit(gpa);
    }

    fn record_field_dom(
        self: *ExtraBounds,
        gpa: Allocator,
        entry: FieldDomEntry,
    ) Allocator.Error!void {
        assert(entry.var_idx < 64);
        assert(entry.dom != none);
        const is_quant = entry.quant_keys != null;
        for (self.field_doms.items) |*fd| {
            if (fd.var_idx == entry.var_idx and fd.field == entry.field and
                (fd.quant_keys != null) == is_quant)
            {
                if (!fd.from_inv and entry.from_inv) fd.* = entry;
                return;
            }
        }
        if (self.field_doms.items.len >= 1024) return;
        try self.field_doms.append(gpa, entry);
    }

    fn lookup_field_dom(
        self: *const ExtraBounds,
        vi: u32,
        field: intern.StrId,
        is_quant: bool,
    ) ?FieldDomEntry {
        assert(vi < 64);
        assert(self.field_doms.items.len <= 1024);
        for (self.field_doms.items) |fd| {
            if (fd.var_idx == vi and fd.field == field and
                (fd.quant_keys != null) == is_quant)
            {
                return fd;
            }
        }
        return null;
    }

    fn record_field(
        self: *ExtraBounds,
        gpa: Allocator,
        vi: u32,
        field: intern.StrId,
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

    pub fn lookup_field(self: *const ExtraBounds, vi: u32, field: intern.StrId) ?FieldBound {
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
    assert(vars.len == ctx.var_count());
    for (ctx.model.groups) |g| {
        if (g.kind == .invariant or g.kind == .constraint) {
            try scan_extra_term(
                ctx,
                pool,
                vars,
                extra,
                .{ .node = g.root, .env = 0 },
                g.kind == .invariant,
            );
        }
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
    assert(vars.len == ctx.var_count());
    const root = (try lower.unconfigured_type_ok(ctx)) orelse return;
    var before: [64]DomId = undefined;
    for (vars, 0..) |v, i| before[i] = v.dom;
    try scan_extra_term(ctx, pool, vars, extra, root, false);
    for (vars, 0..) |*v, i| {
        if (v.dom != before[i]) v.speculative = true;
    }
}

const ExtraWork = struct {
    term: Term,
    quant_keys: ?[]const Id = null,
    quant_sym: SymId = none,
};

fn scan_extra_term(
    ctx: ExtCtx,
    pool: *DomPool,
    vars: []VarLayoutInfo,
    extra: *ExtraBounds,
    root: Term,
    from_inv: bool,
) Err!void {
    assert(root.node < ctx.node_count());
    var work: std.ArrayList(ExtraWork) = .empty;
    defer work.deinit(ctx.gpa);
    try work.append(ctx.gpa, .{ .term = root });
    var steps: u32 = 0;
    while (work.pop()) |item| {
        steps += 1;
        if (steps > lower.max_work) return error.Bail;
        const t = try ctx.expand(item.term);
        assert(t.node < ctx.node_count());
        const n = ctx.expr(t);
        if (n == .op and n.op.kind == .and_) {
            for (n.op.args) |a| {
                try work.append(ctx.gpa, .{
                    .term = t.with(a),
                    .quant_keys = item.quant_keys,
                    .quant_sym = item.quant_sym,
                });
            }
            continue;
        }
        if (n == .quant and n.quant.is_forall) {
            try step_extra_forall(ctx, &work, t, n.quant.bound, n.quant.body);
            continue;
        }
        if (n == .op and (n.op.kind == .in_set or n.op.kind == .subseteq)) {
            try step_extra_in(
                ctx,
                pool,
                vars,
                extra,
                t,
                n.op.args,
                item,
                n.op.kind == .subseteq,
                from_inv,
            );
            continue;
        }
        if (n == .op and is_bound_cmp(n.op.kind)) {
            try step_extra_cmp(ctx, vars, extra, t, n.op.kind, n.op.args);
            continue;
        }
        if (n == .op and n.op.kind == .eq) {
            try step_extra_card_eq(ctx, vars, t, n.op.args);
        }
    }
    assert(steps > 0);
}

fn card_upper_bound(ctx: ExtCtx, raw: Term) Err!?i32 {
    assert(raw.node < ctx.node_count());
    const t = try ctx.expand(raw);
    const n = ctx.expr(t);
    if (n != .builtin_call or !ctx.is_builtin_named(n.builtin_call.bi, "Cardinality")) return null;
    const xs = n.builtin_call.args;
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
    xs: []const ExprId,
) Err!void {
    assert(vars.len == ctx.var_count());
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
    const p = ctx.pool;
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

fn is_bound_cmp(k: core_ir.CoreOp) bool {
    const ok = k == .le or k == .lt or k == .ge or k == .gt;
    assert(@backingInt(k) <= 255);
    return ok;
}

fn step_extra_forall(
    ctx: ExtCtx,
    work: *std.ArrayList(ExtraWork),
    t: Term,
    bound: lower_types.CoreBound,
    body: ExprId,
) Err!void {
    assert(body < ctx.node_count());
    const sv = (try ctx.eval_const(t.with(bound.set_node))) orelse return;
    const keys = ctx.enumerate_set(sv, lower.max_items) catch return;
    if (keys.len == 0) return;
    try work.append(ctx.gpa, .{
        .term = t.with(body),
        .quant_keys = keys,
        .quant_sym = bound.sym,
    });
    assert(keys.len <= lower.max_items);
}

fn build_member_dom(
    ctx: ExtCtx,
    pool: *DomPool,
    rhs_v: Id,
    is_subseteq: bool,
) Err!?DomId {
    assert(rhs_v != none);
    assert(pool.nodes.items.len < lower.max_work);
    if (is_subseteq) {
        const elems = ctx.enumerate_set(rhs_v, lower.max_subset_elems) catch |err|
            return oom_or(?DomId, err, null);
        return try pool.add(.{ .subset = elems });
    }
    const before = pool.nodes.items.len;
    return pool.build_from_val(ctx, rhs_v) catch |err| switch (err) {
        error.Bail => blk: {
            pool.nodes.shrinkRetainingCapacity(before);
            break :blk null;
        },
        error.OutOfMemory => return error.OutOfMemory,
    };
}

fn step_extra_field_in(
    ctx: ExtCtx,
    pool: *DomPool,
    vars: []VarLayoutInfo,
    extra: *ExtraBounds,
    lhs: Term,
    field: intern.StrId,
    rec_expr: ExprId,
    rhs_expr: ExprId,
    t: Term,
    item: ExtraWork,
    is_subseteq: bool,
    from_inv: bool,
) Err!void {
    assert(vars.len == ctx.var_count());
    assert(rec_expr < ctx.node_count());
    const rec = try ctx.expand(lhs.with(rec_expr));
    var vi_opt: ?u32 = null;
    var qk_opt: ?[]const Id = null;
    if (item.quant_keys == null) {
        vi_opt = ctx.variable_of(rec);
    } else {
        const rn = ctx.expr(rec);
        if (rn == .fcn_apply and rn.fcn_apply.args.len == 1) {
            const arg_n = ctx.expr(rec.with(rn.fcn_apply.args[0]));
            if (arg_n == .local_ref and arg_n.local_ref == item.quant_sym) {
                const base = try ctx.expand(rec.with(rn.fcn_apply.fcn));
                vi_opt = ctx.variable_of(base);
                qk_opt = item.quant_keys;
            }
        }
    }
    const vi = vi_opt orelse return;
    if (vars[vi].dom != none) return;
    const rhs_v = (try ctx.eval_const(t.with(rhs_expr))) orelse return;
    if (!is_subseteq and ctx.pool.tag(rhs_v) == .inf_nat) {
        if (qk_opt == null) try extra.record_field(ctx.gpa, vi, field, 0, null, false);
        return;
    }
    const fdom = (try build_member_dom(ctx, pool, rhs_v, is_subseteq)) orelse return;
    try extra.record_field_dom(ctx.gpa, .{
        .var_idx = vi,
        .field = field,
        .dom = fdom,
        .quant_keys = qk_opt,
        .from_inv = from_inv,
    });
}

fn step_extra_in(
    ctx: ExtCtx,
    pool: *DomPool,
    vars: []VarLayoutInfo,
    extra: *ExtraBounds,
    t: Term,
    xs: []const ExprId,
    item: ExtraWork,
    is_subseteq: bool,
    from_inv: bool,
) Err!void {
    assert(vars.len == ctx.var_count());
    if (xs.len != 2) return;
    const lhs = try ctx.expand(t.with(xs[0]));
    const ln = ctx.expr(lhs);
    if (ctx.variable_of(lhs)) |vi| {
        if (!is_subseteq and vars[vi].dom == none) {
            if (try ctx.eval_const(t.with(xs[1]))) |rhs_v| {
                try record_type_set_bounds(ctx, vars, extra, vi, rhs_v);
            }
        }
        return;
    }
    if (ln == .field_get) {
        try step_extra_field_in(
            ctx,
            pool,
            vars,
            extra,
            lhs,
            ln.field_get.field,
            ln.field_get.rec,
            xs[1],
            t,
            item,
            is_subseteq,
            from_inv,
        );
        return;
    }
    // Check `\A k \in D : v[k] \in CONST_SET` (or `\subseteq`).
    const qk = item.quant_keys orelse return;
    if (ln != .fcn_apply) return;
    const fargs = ln.fcn_apply.args;
    if (fargs.len != 1) return;
    const arg_n = ctx.expr(lhs.with(fargs[0]));
    if (arg_n != .local_ref or arg_n.local_ref != item.quant_sym) return;
    const base = try ctx.expand(lhs.with(ln.fcn_apply.fcn));
    const vi = ctx.variable_of(base) orelse return;
    if (vars[vi].dom != none) return;
    const rhs_v = (try ctx.eval_const(t.with(xs[1]))) orelse return;
    if (!is_subseteq and ctx.pool.tag(rhs_v) == .inf_nat) {
        vars[vi].int_lo = @max(vars[vi].int_lo, 0);
        return;
    }
    const elem_dom = (try build_member_dom(ctx, pool, rhs_v, is_subseteq)) orelse return;
    vars[vi].dom = try pool.add(.{ .function = .{ .keys = qk, .elem = elem_dom } });
    assert(vars[vi].dom < pool.nodes.items.len);
}

fn same_key_slice(ctx: ExtCtx, a: []const Id, b: []const Id) Err!bool {
    assert(a.len <= lower.max_items);
    assert(b.len <= lower.max_items);
    if (a.len != b.len) return false;
    for (a, b) |ka, kb| {
        if (!try ctx.same(ka, kb)) return false;
    }
    return true;
}

fn same_rec_shape(p: *const value.ValuePool, rec0: Id, val: Id) bool {
    assert(p.tag(rec0) == .record);
    assert(val != none);
    if (p.tag(val) != .record) return false;
    const e0 = p.get(rec0);
    const e = p.get(val);
    if (e.n != e0.n) return false;
    for (0..e0.n) |i| {
        if (p.kid(val, @intCast(i)) != p.kid(rec0, @intCast(i))) return false;
    }
    return true;
}

const RecBuildResult = struct { dom: DomId, all_from_inv: bool };

fn build_record_dom_from_fields(
    ctx: ExtCtx,
    pool: *DomPool,
    rec0: Id,
    vi: u32,
    extra: *const ExtraBounds,
    qk: ?[]const Id,
) Err!?RecBuildResult {
    const p = ctx.pool;
    assert(p.tag(rec0) == .record);
    assert(vi < 64);
    const e0 = p.get(rec0);
    if (e0.n == 0 or e0.n > lower.max_items) return null;
    const is_quant = qk != null;
    var all_from_inv = true;
    for (0..e0.n) |i| {
        const fd = extra.lookup_field_dom(vi, p.kid(rec0, @intCast(i)), is_quant) orelse
            return null;
        if (qk) |keys| {
            if (!try same_key_slice(ctx, fd.quant_keys.?, keys)) return null;
        }
        all_from_inv = all_from_inv and fd.from_inv;
    }
    const rf = try pool.gpa.alloc(lower.RecFieldDom, e0.n);
    for (0..e0.n) |i| {
        const fname = p.kid(rec0, @intCast(i));
        rf[i] = .{ .name = fname, .dom = extra.lookup_field_dom(vi, fname, is_quant).?.dom };
    }
    return .{ .dom = try pool.add(.{ .record = rf }), .all_from_inv = all_from_inv };
}

fn materialize_one_record_var(
    ctx: ExtCtx,
    pool: *DomPool,
    v: *VarLayoutInfo,
    vi: u32,
    extra: *const ExtraBounds,
    init_rows: []const Id,
    nvars: usize,
) Err!void {
    const p = ctx.pool;
    assert(vi < nvars);
    assert(init_rows.len % nvars == 0);
    const n_init = init_rows.len / nvars;
    const rec0 = init_rows[vi];
    for (1..n_init) |ri| {
        if (!same_rec_shape(p, rec0, init_rows[ri * nvars + vi])) return;
    }
    const built = (try build_record_dom_from_fields(ctx, pool, rec0, vi, extra, null)) orelse
        return;
    v.dom = built.dom;
    if (!built.all_from_inv) v.speculative = true;
}

fn init_fcn_rec_matches(
    ctx: ExtCtx,
    fv: Id,
    rec0: Id,
    qk: []const Id,
    is_tuple: bool,
) Err!bool {
    const p = ctx.pool;
    assert(qk.len > 0);
    assert(p.tag(rec0) == .record);
    if (is_tuple) {
        if (p.tag(fv) != .tuple or p.get(fv).n != qk.len) return false;
        for (0..qk.len) |ki| {
            if (!same_rec_shape(p, rec0, p.kid(fv, @intCast(ki)))) return false;
        }
        return true;
    }
    if (p.tag(fv) != .fcn or p.get(fv).n != qk.len) return false;
    for (0..qk.len) |ki| {
        if (!try ctx.same(p.kid(fv, @intCast(ki)), qk[ki])) return false;
        if (!same_rec_shape(p, rec0, p.kid(fv, @intCast(qk.len + ki)))) return false;
    }
    return true;
}

fn materialize_one_fcn_rec_var(
    ctx: ExtCtx,
    pool: *DomPool,
    v: *VarLayoutInfo,
    vi: u32,
    extra: *const ExtraBounds,
    init_rows: []const Id,
    nvars: usize,
) Err!void {
    const p = ctx.pool;
    assert(vi < nvars);
    assert(init_rows.len % nvars == 0);
    const n_init = init_rows.len / nvars;
    const f0 = init_rows[vi];
    const is_tuple = p.tag(f0) == .tuple;
    const fe0 = p.get(f0);
    if (fe0.n == 0 or fe0.n > lower.max_items) return;
    const rec0 = if (is_tuple) p.kid(f0, 0) else p.kid(f0, @intCast(fe0.n));
    if (p.tag(rec0) != .record or p.get(rec0).n == 0) return;
    const first_fd = extra.lookup_field_dom(vi, p.kid(rec0, 0), true) orelse return;
    const qk = first_fd.quant_keys.?;
    if (qk.len != fe0.n) return;
    if (is_tuple) {
        const r = @import("gpu_lower_dompool.zig").range_of_ints(p, qk) orelse return;
        if (r.lo != 1 or r.hi != @as(i32, @intCast(fe0.n))) return;
    }
    for (0..n_init) |ri| {
        if (!try init_fcn_rec_matches(ctx, init_rows[ri * nvars + vi], rec0, qk, is_tuple)) return;
    }
    const built = (try build_record_dom_from_fields(ctx, pool, rec0, vi, extra, qk)) orelse
        return;
    v.dom = try pool.add(.{ .function = .{ .keys = qk, .elem = built.dom } });
    if (!built.all_from_inv) v.speculative = true;
}

pub fn materialize_record_field_doms(
    ctx: ExtCtx,
    pool: *DomPool,
    vars: []VarLayoutInfo,
    extra: *const ExtraBounds,
    init_rows: []const Id,
) Err!void {
    const nvars = vars.len;
    assert(nvars > 0);
    assert(init_rows.len % nvars == 0);
    if (extra.field_doms.items.len == 0) return;
    const p = ctx.pool;
    for (vars, 0..) |*v, vi| {
        if (v.dom != none) continue;
        const tag0 = p.tag(init_rows[vi]);
        if (tag0 == .record) {
            try materialize_one_record_var(ctx, pool, v, @intCast(vi), extra, init_rows, nvars);
        } else if (tag0 == .fcn or tag0 == .tuple) {
            try materialize_one_fcn_rec_var(ctx, pool, v, @intCast(vi), extra, init_rows, nvars);
        }
    }
}

fn record_type_set_bounds(
    ctx: ExtCtx,
    vars: []VarLayoutInfo,
    extra: *ExtraBounds,
    vi: u32,
    rhs_v0: Id,
) Err!void {
    const p = ctx.pool;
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

fn flip_bound_cmp(k: core_ir.CoreOp) core_ir.CoreOp {
    assert(is_bound_cmp(k));
    const flipped: core_ir.CoreOp = switch (k) {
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
    kind0: core_ir.CoreOp,
    xs: []const ExprId,
) Err!void {
    assert(is_bound_cmp(kind0));
    if (xs.len != 2) return;
    const p = ctx.pool;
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
    if (ln == .field_get) {
        const base = try ctx.expand(lhs.with(ln.field_get.rec));
        if (ctx.variable_of(base)) |vi| {
            try extra.record_field(ctx.gpa, vi, ln.field_get.field, lo_val, hi_val, false);
        }
    }
    assert(vars.len <= 64);
}

test "gpu_dom_infer: static Cardinality bound lowers speculative without prerun" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;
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

    // Static union marks speculative, and bounded UNION Seq lowers directly without prerun.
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
    var env_u: gpu_ir.LoadedEnv = undefined;
    try env_u.load_buffers(gpa, io, "---- MODULE StaticUnionSpeculative ----\nEXTENDS Naturals\n" ++
        "VARIABLE s\nInit == s = {1}\nNext == s' = s \\cup {2}\n====\n", "INIT Init\nNEXT Next\n");
    defer env_u.deinit(gpa);
    var prog_u = try lower.try_lower_extended(gpa, &env_u.env, .{}, &d1);
    defer prog_u.deinit(gpa);
    try testing.expect(!prog_u.trusted_domains);
    const res_u = try test_sim_prog(gpa, &prog_u, true);
    try testing.expectEqual(@as(u64, 2), res_u);
}

fn test_sim_prog(gpa: Allocator, prog: *const gpu_ir.GpuProgram, deadlock: bool) !u64 {
    assert(prog.init_states.len > 0);
    assert(prog.action_count() > 0);
    const gpu_sim = @import("gpu_sim.zig");
    const res = try gpu_sim.run_sim(gpa, prog, .{ .check_deadlock = deadlock });
    try std.testing.expectEqual(gpu_sim.GpuViolationKind.none, res.violation);
    return res.distinct;
}

fn test_lower_static_prog(
    gpa: Allocator,
    io: std.Io,
    tla: []const u8,
    cfg: []const u8,
) !gpu_ir.GpuProgram {
    assert(tla.len > 0);
    assert(cfg.len > 0);
    var env: gpu_ir.LoadedEnv = undefined;
    try env.load_buffers(gpa, io, tla, cfg);
    defer env.deinit(gpa);
    var d: gpu_ir.LowerDiag = .{};
    const out = try lower.try_lower_extended_mode(gpa, &env.env, .{}, &d, .{});
    return switch (out) {
        .ok => |p| p,
        .needs_obs => error.TestUnexpectedResult,
    };
}

test "gpu_dom_infer: fieldwise record and fcn-of-record TypeOK lower statically" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;
    const rec_tla =
        \\---- MODULE FieldwiseRec ----
        \\EXTENDS Integers
        \\VARIABLES s, f
        \\Init == s = [a |-> 0, b |-> "x", c |-> {}] /\ f = [k \in 1..2 |-> [x |-> 0, y |-> FALSE]]
        \\Next ==
        \\  \/ (s.a < 2 /\ s' = [s EXCEPT !.a = @ + 1, !.b = "y", !.c = @ \cup {1}] /\ f' = f)
        \\  \/ (f' = [f EXCEPT ![1].x = 1, ![2].y = TRUE] /\ s' = s)
        \\TypeOK ==
        \\  /\ s.a \in 0..2 /\ s.b \in {"x", "y"} /\ s.c \subseteq 1..2
        \\  /\ \A k \in 1..2 : f[k].x \in 0..1 /\ f[k].y \in BOOLEAN
        \\====
    ;
    const cfg1 = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    var p1 = try test_lower_static_prog(gpa, io, rec_tla, cfg1);
    defer p1.deinit(gpa);
    try testing.expect(p1.trusted_domains);
    try testing.expectEqual(@as(u64, 6), try test_sim_prog(gpa, &p1, false));

    // Unconfigured TypeOK must still lower statically, but marked speculative.
    var p2 = try test_lower_static_prog(gpa, io, rec_tla, "INIT Init\nNEXT Next\n");
    defer p2.deinit(gpa);
    try testing.expect(!p2.trusted_domains);
}

test "gpu_dom_infer: Next record EXCEPT, IF, and primed in_set enrich observed enums" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;
    const obs_mod = @import("gpu_dom_infer_obs.zig");
    const tla =
        \\---- MODULE NextEnumLits ----
        \\VARIABLES g, ph, r
        \\Init == g = "none" /\ ph = "idle" /\ r = [st |-> "a", flag |-> FALSE]
        \\Next ==
        \\  \/ (g = "none" /\ g' \in {"agent", "denied"} /\ r' = r /\
        \\      ph' = IF g' = "denied" THEN "refused" ELSE "marked")
        \\  \/ (ph = "marked" /\ ph' = "done" /\ g' = g /\
        \\      r' = [r EXCEPT !.st = IF r.flag THEN "c" ELSE "b", !.flag = TRUE])
        \\====
    ;
    var env: gpu_ir.LoadedEnv = undefined;
    try env.load_buffers(gpa, io, tla, "INIT Init\nNEXT Next\n");
    defer env.deinit(gpa);
    var init_rows: std.ArrayList(Id) = .empty;
    defer init_rows.deinit(gpa);
    try env.env.eval_init(&init_rows);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const agpa = arena.allocator();
    const obs = try agpa.alloc(*obs_mod.ObsShape, 3);
    const seq_lens = try agpa.alloc(u16, 3);
    @memset(seq_lens, 0);
    for (0..3) |i| {
        obs[i] = try obs_mod.new_obs(agpa);
        _ = try obs_mod.observe_val(agpa, &env.env.pool, obs[i], init_rows.items[i]);
    }
    var diag: gpu_ir.LowerDiag = .{};
    const out = try lower.try_lower_extended_mode(gpa, &env.env, .{}, &diag, .{
        .obs_in = .{ .obs = obs, .seq_lens = seq_lens },
    });
    var prog = switch (out) {
        .ok => |p| p,
        .needs_obs => return error.TestUnexpectedResult,
    };
    defer prog.deinit(gpa);
    try testing.expectEqual(@as(u64, 4), try test_sim_prog(gpa, &prog, false));
}
