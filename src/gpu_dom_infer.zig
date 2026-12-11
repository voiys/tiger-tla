//! Extended finite-domain inference for `gpu_lower.zig`.
//!
//! Runs only when static `v \in CONST_SET` / `v \subseteq CONST_SET` scanning leaves one or
//! more state variables unresolved. Combines three general, spec-agnostic stages:
//! 1. Elementwise constraint and bound scanning (`\A k \in D : v[k] \in S`, `v[k] <= C`,
//!    `v.f <= C`, `Nat` lower bounds).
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
const ir = @import("bitpack_ir.zig");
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

const ExtraBounds = struct {
    fields: std.ArrayList(FieldBound) = .empty,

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
    if (!has_unresolved(vars)) return;

    var extra: ExtraBounds = .{};
    try scan_extra_constraints(ctx, pool, vars, &extra);
    if (!has_unresolved(vars)) return;

    try infer_static_unions(ctx, pool, vars);
    if (!has_unresolved(vars)) return;

    try infer_from_prerun(ctx, pool, vars, &extra, check_deadlock);
}

fn has_unresolved(vars: []const VarLayoutInfo) bool {
    assert(vars.len > 0 and vars.len <= 64);
    var missing: u32 = 0;
    for (vars) |v| {
        if (v.dom == none) missing += 1;
    }
    assert(missing <= vars.len);
    return missing > 0;
}

// =========================================================================
// Stage A: Elementwise Function Domains & Integer Bounds
// =========================================================================

fn scan_extra_constraints(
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
    for (ctx.env.init_preds.items) |ip| {
        try scan_extra_term(ctx, pool, vars, extra, .{ .node = ip.node, .env = ip.env });
    }
    assert(extra.fields.items.len <= 1024);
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
        }
    }
    assert(steps > 0);
}

fn is_bound_cmp(k: ast.OpKind) bool {
    const ok = k == .le or k == .lt or k == .ge or k == .gt;
    assert(@intFromEnum(k) <= 255);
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
    rhs_v: Id,
) Err!void {
    const p = &ctx.env.pool;
    assert(vi < vars.len);
    const e = p.get(rhs_v);
    if (e.tag == .inf_nat) {
        vars[vi].int_lo = @max(vars[vi].int_lo, 0);
    } else if (e.tag == .fcn_set and p.tag(e.b) == .inf_nat) {
        vars[vi].int_lo = @max(vars[vi].int_lo, 0);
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

fn step_extra_cmp(
    ctx: ExtCtx,
    vars: []VarLayoutInfo,
    extra: *ExtraBounds,
    t: Term,
    kind: ast.OpKind,
    xs: []const ast.NodeId,
) Err!void {
    assert(is_bound_cmp(kind));
    if (xs.len != 2) return;
    const rhs_v = (try ctx.eval_const(t.with(xs[1]))) orelse return;
    if (ctx.env.pool.tag(rhs_v) != .int_v) return;
    const c_raw = ctx.env.pool.int_of(rhs_v);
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
    const lhs = try ctx.expand(t.with(xs[0]));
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

fn infer_static_unions(ctx: ExtCtx, pool: *DomPool, vars: []VarLayoutInfo) Err!void {
    assert(vars.len == ctx.env.var_count());
    var init_rows: std.ArrayList(Id) = .empty;
    defer init_rows.deinit(ctx.env.gpa);
    ctx.env.eval_init(&init_rows) catch |err| return lower.map_eval_err(err);
    const nvars = vars.len;
    if (init_rows.items.len == 0 or init_rows.items.len % nvars != 0) return;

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
    const n_init = init_rows.items.len / nvars;
    for (0..n_init) |ri| {
        for (0..nvars) |vi| {
            if (!is_set_var[vi]) continue;
            const val = init_rows.items[ri * nvars + vi];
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

    for (0..8) |_| {
        var before: usize = 0;
        for (sets) |sl| before += sl.items.len;
        @memset(opaque_assign, false);
        for (ctx.env.actions.items) |act| {
            try walk_action_unions(&col, .{ .node = act.node, .env = act.env });
        }
        var after: usize = 0;
        for (sets) |sl| after += sl.items.len;
        if (after == before) break;
    }
    for (0..nvars) |vi| {
        if (vars[vi].dom == none and is_set_var[vi] and !opaque_assign[vi] and
            sets[vi].items.len > 0)
        {
            vars[vi].dom = try pool.add(.{ .subset = sets[vi].items });
        }
    }
    assert(nvars <= 64);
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
        if (steps > lower.max_work) return;
        const t = col.ctx.expand(task.term) catch continue;
        const n = col.ctx.expr(t);
        switch (n) {
            .op => |o| try step_union_op(col, &work, task, t, o),
            .if_expr => |ie| try step_union_if(col, &work, task, t, ie),
            .let_in => |li| try step_union_let(col, &work, task, t, li),
            .quant => |q| try step_union_quant(col, &work, task, t, q),
            else => {},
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
    if (o.kind != .eq) return;
    const xs = col.ctx.args(o.args);
    if (xs.len != 2) return;
    const lhs = col.ctx.expand(t.with(xs[0])) catch return;
    const ln = col.ctx.expr(lhs);
    if (ln != .op or ln.op.kind != .prime) return;
    const px = col.ctx.args(ln.op.args);
    if (px.len != 1) return;
    const vn = col.ctx.expand(lhs.with(px[0])) catch return;
    const vi = col.ctx.variable_of(vn) orelse return;
    if (!col.is_set_var[vi] or col.vars[vi].dom != none) return;
    const rhs = col.ctx.expand(t.with(xs[1])) catch {
        col.opaque_assign[vi] = true;
        return;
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
    const let_env = col.ctx.let_scope(t.env, li) catch return;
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
    if (q.is_forall) return;
    const bounds = ast.AstStore.get_slice(ast.Bound, &col.ctx.store.bounds, q.bounds);
    assert(bounds.len > 0);
    if (bounds.len != 1) return;
    const b0 = bounds[0];
    if (col.ctx.eval_const(t.with(b0.set_node)) catch null) |sv| {
        const elems = col.ctx.enumerate_set(sv, 64) catch return;
        for (elems) |el| {
            const bt = col.ctx.bind_bound(t, b0, el) catch continue;
            try work.append(col.ctx.gpa, .{ .term = bt.with(q.body), .supers = task.supers });
        }
        return;
    }
    // Check `\E r \in {x \in CONST_SET : state_pred}` -> enumerate CONST_SET!
    const set_t = col.ctx.expand(t.with(b0.set_node)) catch return;
    const sn = col.ctx.expr(set_t);
    if (sn == .set_filter) {
        if (col.ctx.eval_const(set_t.with(sn.set_filter.bound.set_node)) catch null) |csv| {
            const elems = col.ctx.enumerate_set(csv, 64) catch return;
            for (elems) |el| {
                const bt = col.ctx.bind_bound(t, b0, el) catch continue;
                try work.append(col.ctx.gpa, .{ .term = bt.with(q.body), .supers = task.supers });
            }
            return;
        }
    }
    // Check `\E S \in SUBSET {u \in w : P(u)}` where `w` has a known subset universe!
    if (sn == .op and sn.op.kind == .powerset and !b0.is_tuple) {
        const names = ast.AstStore.get_slice(ast.StrId, &col.ctx.store.str_ids, b0.names);
        if (names.len != 1) return;
        const pxs = col.ctx.args(sn.op.args);
        if (pxs.len != 1) return;
        const elems = (try resolve_superset(col, set_t.with(pxs[0]), task.supers)) orelse return;
        const next_s = try col.ctx.gpa.alloc(SupersetBind, task.supers.len + 1);
        @memcpy(next_s[0..task.supers.len], task.supers);
        next_s[task.supers.len] = .{ .name = names[0], .elems = elems };
        try work.append(col.ctx.gpa, .{ .term = t.with(q.body), .supers = next_s });
    }
    assert(bounds.len == 1);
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
    assert(@intFromPtr(p) != 0);
    return p;
}

const ObsTask = struct {
    shape: *ObsShape,
    val: Id,
};

fn observe_val(ctx: ExtCtx, root_shape: *ObsShape, root_val: Id) Err!void {
    assert(root_val != none);
    var work: std.ArrayList(ObsTask) = .empty;
    defer work.deinit(ctx.gpa);
    try work.append(ctx.gpa, .{ .shape = root_shape, .val = root_val });
    var steps: u32 = 0;
    while (work.pop()) |task| {
        steps += 1;
        if (steps > 4096) return error.Bail;
        try observe_one(ctx, &work, task.shape, task.val);
    }
    assert(steps > 0);
}

fn observe_one(
    ctx: ExtCtx,
    work: *std.ArrayList(ObsTask),
    shape: *ObsShape,
    val: Id,
) Err!void {
    assert(val != none);
    const p = &ctx.env.pool;
    const tag = p.tag(val);
    if (shape.* == .empty) {
        try init_obs_shape(ctx, work, shape, val, tag);
        return;
    }
    switch (shape.*) {
        .empty => unreachable,
        .boolean => if (tag != .bool_v) return error.Bail,
        .integer => |*r| {
            if (tag != .int_v) return error.Bail;
            const iv = std.math.cast(i32, p.int_of(val)) orelse return error.Bail;
            r.lo = @min(r.lo, iv);
            r.hi = @max(r.hi, iv);
        },
        .enumeration => |*xs| {
            if ((try ctx.find_val(xs.items, val)) == null) {
                if (xs.items.len >= lower.max_items) return error.Bail;
                try xs.append(ctx.gpa, val);
            }
        },
        .subset => |*xs| {
            if (!value.ValuePool.is_set_tag(tag)) return error.Bail;
            const elems = try ctx.enumerate_set(val, lower.max_subset_elems);
            for (elems) |el| {
                if ((try ctx.find_val(xs.items, el)) == null) {
                    if (xs.items.len >= lower.max_subset_elems) return error.Bail;
                    try xs.append(ctx.gpa, el);
                }
            }
        },
        .record => |fields| try observe_record_into(ctx, work, fields, val),
        .function => |f| try observe_fcn_into(ctx, work, f.keys, f.elem, val),
        .sequence => |*s| try observe_seq_into(ctx, work, s.elem, &s.max_len, val),
    }
    assert(val != none);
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
        .set_enum, .interval, .subset, .fcn_set, .rec_set, .seq_set, .k_subset, .union_set => {
            var list: std.ArrayList(Id) = .empty;
            const elems = try ctx.enumerate_set(val, lower.max_subset_elems);
            try list.appendSlice(ctx.gpa, elems);
            shape.* = .{ .subset = list };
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
        .tuple => {
            const e = p.get(val);
            if (is_hetero_tuple(p, val)) {
                var list: std.ArrayList(Id) = .empty;
                try list.append(ctx.gpa, val);
                shape.* = .{ .enumeration = list };
            } else {
                const elem = try new_obs(ctx.gpa);
                for (0..e.n) |i| {
                    try work.append(ctx.gpa, .{ .shape = elem, .val = p.kid(val, @intCast(i)) });
                }
                shape.* = .{ .sequence = .{ .elem = elem, .max_len = @intCast(e.n) } };
            }
        },
        else => return error.Bail,
    }
    assert(shape.* != .empty);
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
        // If `elem` was initialized as a sequence/tuple, union-arm tuples become enumeration!
        if (elem.* == .sequence and p.tag(kid) == .tuple) {
            elem.* = .{ .enumeration = .empty };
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

fn infer_from_prerun(
    ctx: ExtCtx,
    pool: *DomPool,
    vars: []VarLayoutInfo,
    extra: *const ExtraBounds,
    check_deadlock: bool,
) Err!void {
    assert(vars.len == ctx.env.var_count());
    const env = ctx.env;
    const nvars = vars.len;
    const saved_budget = env.step_budget;
    env.step_budget = max_prerun_steps;
    defer env.step_budget = saved_budget;

    var init_rows: std.ArrayList(Id) = .empty;
    defer init_rows.deinit(env.gpa);
    env.eval_init(&init_rows) catch |err| return lower.map_eval_err(err);
    if (init_rows.items.len == 0 or init_rows.items.len % nvars != 0) return error.Bail;

    var queue: std.ArrayList(Id) = .empty;
    defer queue.deinit(ctx.gpa);
    var seen: std.AutoHashMapUnmanaged(u128, void) = .empty;
    defer seen.deinit(ctx.gpa);

    const n_init = init_rows.items.len / nvars;
    for (0..n_init) |ri| {
        const row = init_rows.items[ri * nvars ..][0..nvars];
        if (!try check_prerun_state(env, row)) continue;
        const fp = try state_fp(&env.pool, row);
        const gop = try seen.getOrPut(ctx.gpa, fp);
        if (!gop.found_existing) {
            try queue.appendSlice(ctx.gpa, row);
            if (seen.count() >= max_prerun_states) break;
        }
    }
    if (seen.count() == 0) return error.Bail;

    try run_prerun_bfs(ctx, &queue, &seen, nvars, check_deadlock);
    const obs = try ctx.gpa.alloc(*ObsShape, nvars);
    for (0..nvars) |i| obs[i] = try new_obs(ctx.gpa);

    const total = queue.items.len / nvars;
    for (0..total) |si| {
        const row = queue.items[si * nvars ..][0..nvars];
        for (0..nvars) |vi| {
            if (vars[vi].dom == none) try observe_val(ctx, obs[vi], row[vi]);
        }
    }
    try collect_static_except_literals(ctx, vars, obs);
    try materialize_obs_domains(ctx, pool, vars, extra, obs);
    assert(total > 0);
}

fn run_prerun_bfs(
    ctx: ExtCtx,
    queue: *std.ArrayList(Id),
    seen: *std.AutoHashMapUnmanaged(u128, void),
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
        const n_succ = succs.items.len / nvars;
        for (0..n_succ) |si| {
            const row = succs.items[si * nvars ..][0..nvars];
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
                try queue.appendSlice(ctx.gpa, row);
                if (seen.count() >= max_prerun_states) break;
            }
        }
    }
    // If BFS finished the entire state space within the pre-run cap, decline compiling tiny specs.
    if (head * nvars >= queue.items.len and seen.count() < max_prerun_settle) return error.Bail;
    assert(seen.count() > 0);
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
        const t = ctx.expand(raw) catch continue;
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
            .let_in => |li| {
                const le = ctx.let_scope(t.env, li) catch continue;
                try work.append(ctx.gpa, .{ .node = li.body, .env = le });
            },
            .quant => |q| {
                if (!q.is_forall) try work.append(ctx.gpa, t.with(q.body));
            },
            else => {},
        }
    }
    assert(vars.len <= 64);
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
    const lhs = ctx.expand(t.with(xs[0])) catch return;
    const ln = ctx.expr(lhs);
    if (ln != .op or ln.op.kind != .prime) return;
    const px = ctx.args(ln.op.args);
    if (px.len != 1) return;
    const vn = ctx.expand(lhs.with(px[0])) catch return;
    const vi = ctx.variable_of(vn) orelse return;
    if (vars[vi].dom != none) return;
    const rhs = ctx.expand(t.with(xs[1])) catch return;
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
            if (ctx.eval_const(rhs.with(u.value)) catch null) |cv| {
                observe_val(ctx, obs[vi].function.elem, cv) catch {};
            }
        }
    } else if (obs[vi].* == .enumeration) {
        if (ctx.eval_const(rhs) catch null) |cv| {
            observe_val(ctx, obs[vi], cv) catch {};
        }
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
) Err!void {
    assert(vars.len == obs.len);
    for (vars, 0..) |*v, vi| {
        if (v.dom != none) continue;
        v.dom = try obs_to_dom(ctx, pool, vars, extra, @intCast(vi), none, obs[vi]);
        v.speculative = true;
    }
    assert(!has_unresolved(vars));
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
    switch (shape.*) {
        .empty => return error.Bail,
        .boolean => return pool.add(.boolean),
        .integer => |r| return obs_int_to_dom(pool, vars, extra, vi, field, r.lo, r.hi),
        .enumeration => |xs| {
            if (xs.items.len == 0) return error.Bail;
            return pool.add(.{ .enumeration = xs.items });
        },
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
            const cap: u16 = @max(s.max_len + seq_headroom, seq_min_cap);
            if (try find_matching_universe(ctx, pool, vars, s.elem)) |univ| {
                const sid = try pool.add(.{ .sequence = .{ .elem = none, .capacity = cap } });
                const eid = try pool.add(.{ .enumeration = univ });
                pool.nodes.items[sid].kind.sequence.elem = eid;
                return sid;
            }
            if (s.elem.* == .empty) return error.Bail;
            const sid = try pool.add(.{ .sequence = .{ .elem = none, .capacity = cap } });
            try work.append(ctx.gpa, .{ .slot = .{ .seq = sid }, .field = none, .shape = s.elem });
            return sid;
        },
    }
    assert(false);
}
