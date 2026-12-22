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

pub const ExtraBounds = struct {
    fields: std.ArrayList(FieldBound) = .empty,
    seq_elem: [64]Id = @splat(none),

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
            try scan_extra_term(ctx, pool, vars, extra, .{ .node = g.root, .env = 0 });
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
    try scan_extra_term(ctx, pool, vars, extra, root);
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
        if (n == .op and n.op.kind == .in_set) {
            try step_extra_in(ctx, pool, vars, extra, t, n.op.args, item);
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

fn step_extra_in(
    ctx: ExtCtx,
    pool: *DomPool,
    vars: []VarLayoutInfo,
    extra: *ExtraBounds,
    t: Term,
    xs: []const ExprId,
    item: ExtraWork,
) Err!void {
    assert(vars.len == ctx.var_count());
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
    const fargs = ln.fcn_apply.args;
    if (fargs.len != 1) return;
    const arg_n = ctx.expr(lhs.with(fargs[0]));
    if (arg_n != .local_ref or arg_n.local_ref != item.quant_sym) return;
    const base = try ctx.expand(lhs.with(ln.fcn_apply.fcn));
    const vi = ctx.variable_of(base) orelse return;
    if (vars[vi].dom != none) return;
    const rhs_v = (try ctx.eval_const(t.with(xs[1]))) orelse return;
    if (ctx.pool.tag(rhs_v) == .inf_nat) {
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
    const gpu_sim = @import("gpu_sim.zig");
    const res_u = try gpu_sim.run_sim(gpa, &prog_u, .{});
    try testing.expectEqual(gpu_sim.GpuViolationKind.none, res_u.violation);
    try testing.expectEqual(@as(u64, 2), res_u.distinct);
}
