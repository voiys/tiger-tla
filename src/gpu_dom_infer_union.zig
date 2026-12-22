//! Stage B of `gpu_dom_infer.zig`: static Init + Next set-union and filtered-universe
//! collection. Both RHS collection and superset resolution use explicit bounded stacks.

const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const intern = @import("intern.zig");
const lower = @import("gpu_lower.zig");
const lower_types = @import("gpu_lower_types.zig");
const value = @import("value.zig");

const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;
const Id = value.ValueId;
const none = intern.invalid_id;
const Err = lower.Err;
const Term = lower.Term;
const ExtCtx = lower.ExtCtx;
const DomPool = lower.DomPool;
const VarLayoutInfo = lower.VarLayoutInfo;
const scan = @import("gpu_dom_infer_scan.zig");
const oom_or = scan.oom_or;

const SupersetBind = struct {
    sym: SymId,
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

pub fn infer_static_unions(
    ctx: ExtCtx,
    pool: *DomPool,
    vars: []VarLayoutInfo,
    init_rows: []const Id,
) Err!void {
    assert(vars.len == ctx.var_count());
    const nvars = vars.len;
    assert(init_rows.len > 0);
    assert(init_rows.len % nvars == 0);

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
            if (!value.ValuePool.is_set_tag(ctx.pool.tag(val))) {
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
        for (col.ctx.model.groups) |g| {
            if (g.kind == .action) {
                try walk_action_unions(col, .{ .node = g.root, .env = 0 });
            }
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
    assert(t.node < col.ctx.node_count());
    return col.ctx.expand(t) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Bail => {
            mark_all_opaque(col);
            return null;
        },
    };
}

fn is_pure_union_builtin(ctx: ExtCtx, bi: u32) bool {
    return ctx.is_builtin_named(bi, "Len") or ctx.is_builtin_named(bi, "Head") or
        ctx.is_builtin_named(bi, "Tail") or ctx.is_builtin_named(bi, "Cardinality") or
        ctx.is_builtin_named(bi, "Append") or ctx.is_builtin_named(bi, "SubSeq");
}

fn union_mark_primed_set_vars(col: *UnionCollector, root: Term) Err!void {
    assert(root.node < col.ctx.node_count());
    assert(root.env < col.ctx.cell_count());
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
            .state_var => |sv| {
                if (sv.primed and col.is_set_var[sv.idx] and col.vars[sv.idx].dom == none) {
                    col.opaque_assign[sv.idx] = true;
                }
            },
            .builtin_call => |bc| {
                if (!is_pure_union_builtin(col.ctx, bc.bi)) return mark_all_opaque(col);
                try lower.push_term_kids(col.ctx, cur.node, cur.env, &work);
            },
            .op_call => return mark_all_opaque(col),
            .let_bind => {
                const le = lower.walk_scope(col.ctx, cur) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.Bail => return mark_all_opaque(col),
                };
                try lower.push_term_kids(col.ctx, cur.node, le, &work);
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
    assert(root.node < col.ctx.node_count());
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
            .op => |o| try step_union_op(col, &work, task, t, o.kind, o.args),
            .if_expr => |ie| try step_union_if(
                col,
                &work,
                task,
                t,
                ie.cond,
                ie.then_br,
                ie.else_br,
            ),
            .trap => {},
            .let_bind => |lb| try step_union_let(col, &work, task, t, lb.sym, lb.val, lb.body),
            .quant => |q| try step_union_quant(col, &work, task, t, q.is_forall, q.bound, q.body),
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
    kind: core_ir.CoreOp,
    xs: []const ExprId,
) Err!void {
    assert(t.node < col.ctx.node_count());
    if (kind == .and_ or kind == .or_) {
        for (xs) |a| {
            try work.append(col.ctx.gpa, .{ .term = t.with(a), .supers = task.supers });
        }
        return;
    }
    if (kind == .imp) {
        if (xs.len == 2) {
            try work.append(col.ctx.gpa, .{ .term = t.with(xs[1]), .supers = task.supers });
        }
        return;
    }
    if (kind == .in_set and xs.len == 2) {
        try union_mark_primed_set_vars(col, t.with(xs[0]));
        return;
    }
    if (kind != .eq) {
        try union_mark_primed_set_vars(col, t);
        return;
    }
    if (xs.len != 2) return;
    const lhs = try expand_or_opaque(col, t.with(xs[0])) orelse return;
    const ln = col.ctx.expr(lhs);
    if (ln != .state_var or !ln.state_var.primed) {
        try union_mark_primed_set_vars(col, t);
        return;
    }
    const vi = ln.state_var.idx;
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
    cond: ExprId,
    then_br: ExprId,
    else_br: ExprId,
) Err!void {
    assert(cond < col.ctx.node_count());
    const cond_v = col.ctx.eval_const(t.with(cond)) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Bail => null,
    };
    if (cond_v) |cv| {
        if (col.ctx.pool.tag(cv) == .bool_v) {
            const br = if (col.ctx.pool.get(cv).i != 0) then_br else else_br;
            try work.append(col.ctx.gpa, .{ .term = t.with(br), .supers = task.supers });
            return;
        }
    }
    try work.append(col.ctx.gpa, .{ .term = t.with(then_br), .supers = task.supers });
    try work.append(col.ctx.gpa, .{ .term = t.with(else_br), .supers = task.supers });
    assert(work.items.len > 0);
}

fn step_union_let(
    col: *UnionCollector,
    work: *std.ArrayList(UnionTask),
    task: UnionTask,
    t: Term,
    sym: SymId,
    val: ExprId,
    body: ExprId,
) Err!void {
    assert(body < col.ctx.node_count());
    const let_env = col.ctx.emit_cell(t.env, sym, .thunk, val, t.env) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Bail => {
            mark_all_opaque(col);
            return;
        },
    };
    try work.append(col.ctx.gpa, .{
        .term = .{ .node = body, .env = let_env },
        .supers = task.supers,
    });
    assert(work.items.len > 0);
}

fn step_union_quant(
    col: *UnionCollector,
    work: *std.ArrayList(UnionTask),
    task: UnionTask,
    t: Term,
    is_forall: bool,
    b0: lower_types.CoreBound,
    body: ExprId,
) Err!void {
    assert(body < col.ctx.node_count());
    if (is_forall) {
        try union_mark_primed_set_vars(col, t.with(body));
        return;
    }
    if (try step_union_exists_one(col, work, task, t, b0, body)) return;
    try union_mark_primed_set_vars(col, t.with(body));
}

fn step_union_exists_one(
    col: *UnionCollector,
    work: *std.ArrayList(UnionTask),
    task: UnionTask,
    t: Term,
    b0: lower_types.CoreBound,
    body: ExprId,
) Err!bool {
    assert(body < col.ctx.node_count());
    assert(b0.set_node < col.ctx.node_count());
    const const_set = col.ctx.eval_const(t.with(b0.set_node)) catch |e| try oom_or(?Id, e, null);
    if (const_set) |sv| return push_bound_elems(col, work, task, t, b0, body, sv);
    const set_t = col.ctx.expand(t.with(b0.set_node)) catch |e| return oom_or(bool, e, false);
    const sn = col.ctx.expr(set_t);
    if (sn == .set_filter) {
        const base_t = set_t.with(sn.set_filter.bound.set_node);
        const base_v = col.ctx.eval_const(base_t) catch |e| try oom_or(?Id, e, null);
        if (base_v) |csv| return push_bound_elems(col, work, task, t, b0, body, csv);
    }
    if (sn != .op or sn.op.kind != .powerset) return false;
    const pxs = sn.op.args;
    if (pxs.len != 1) return false;
    const elems = (try resolve_superset(col, set_t.with(pxs[0]), task.supers)) orelse
        return false;
    const next_s = try col.ctx.gpa.alloc(SupersetBind, task.supers.len + 1);
    @memcpy(next_s[0..task.supers.len], task.supers);
    next_s[task.supers.len] = .{ .sym = b0.sym, .elems = elems };
    try work.append(col.ctx.gpa, .{ .term = t.with(body), .supers = next_s });
    return true;
}

fn push_bound_elems(
    col: *UnionCollector,
    work: *std.ArrayList(UnionTask),
    task: UnionTask,
    t: Term,
    b0: lower_types.CoreBound,
    body: ExprId,
    set_v: Id,
) Err!bool {
    assert(set_v != none);
    assert(body < col.ctx.node_count());
    const elems = col.ctx.enumerate_set(set_v, 64) catch |e| return oom_or(bool, e, false);
    for (elems) |el| {
        const bt = col.ctx.bind_bound(t, b0, el) catch |e| return oom_or(bool, e, false);
        try work.append(col.ctx.gpa, .{ .term = bt.with(body), .supers = task.supers });
    }
    return true;
}

/// Max nested set filters (`{x \in {y \in S : P} : Q}`) unwound by `resolve_superset`; deeper
/// chains stay unresolved (the caller then treats the assignment as opaque).
const max_filter_chain: usize = 16;

const SupersetStep = union(enum) {
    elems: []const Id,
    unknown,
    /// The term is a set filter; resolve its base set (the payload) first.
    filter: Term,
};

/// Resolves a superset term to its element list without recursion: walks down the chain of
/// set filters into a fixed stack, resolves the innermost base, then applies the filters
/// innermost-first.
fn resolve_superset(
    col: *const UnionCollector,
    raw: Term,
    supers: []const SupersetBind,
) Err!?[]const Id {
    assert(raw.node < col.ctx.node_count());
    var filters: [max_filter_chain]Term = undefined;
    var depth: usize = 0;
    var cur = raw;
    const base: []const Id = while (depth < filters.len) {
        const t = col.ctx.expand(cur) catch |e| return oom_or(?[]const Id, e, null);
        switch (try superset_step(col, t, supers)) {
            .elems => |xs| break xs,
            .unknown => return null,
            .filter => |inner| {
                filters[depth] = t;
                depth += 1;
                cur = inner;
            },
        }
    } else return null;
    assert(depth <= filters.len);
    var elems = base;
    while (depth > 0) {
        depth -= 1;
        elems = (try filter_superset(col, filters[depth], elems)) orelse return null;
    }
    return elems;
}

fn superset_step(
    col: *const UnionCollector,
    t: Term,
    supers: []const SupersetBind,
) Err!SupersetStep {
    assert(t.node < col.ctx.node_count());
    assert(t.env < col.ctx.cell_count());
    const n = col.ctx.expr(t);
    if (n == .local_ref) {
        var i = supers.len;
        while (i > 0) {
            i -= 1;
            if (supers[i].sym == n.local_ref) return .{ .elems = supers[i].elems };
        }
    } else if (n == .state_var) {
        if (col.known_subset_elems(n.state_var.idx)) |xs| return .{ .elems = xs };
        return .unknown;
    }
    const const_v = col.ctx.eval_const(t) catch |e| try oom_or(?Id, e, null);
    if (const_v) |sv| {
        const xs = col.ctx.enumerate_set(sv, lower.max_subset_elems) catch |e|
            return oom_or(SupersetStep, e, .unknown);
        return .{ .elems = xs };
    }
    if (n == .set_filter) return .{ .filter = t.with(n.set_filter.bound.set_node) };
    return .unknown;
}

fn filter_superset(col: *const UnionCollector, t: Term, base: []const Id) Err!?[]const Id {
    const n = col.ctx.expr(t);
    assert(n == .set_filter);
    assert(t.node < col.ctx.node_count());
    const p = col.ctx.pool;
    var out: std.ArrayList(Id) = .empty;
    for (base) |el| {
        const bt = col.ctx.bind_bound(t, n.set_filter.bound, el) catch |e|
            return oom_or(?[]const Id, e, null);
        const pv = col.ctx.eval_const(bt.with(n.set_filter.pred)) catch |e|
            try oom_or(?Id, e, null);
        if (pv) |v| {
            if (p.tag(v) == .bool_v and p.get(v).i == 0) continue;
        }
        try out.append(col.ctx.gpa, el);
    }
    assert(out.items.len <= base.len);
    return out.items;
}

/// Max pending `\cup` / `\` operands while flattening one assignment RHS.
const rhs_stack_cap: usize = 64;
/// Max RHS nodes visited per assignment; also cuts cycles through self-referential definitions.
const rhs_max_steps: u32 = 4096;

const RhsStep = union(enum) {
    fail,
    done,
    split: struct { first: Term, second: ?Term },
};

/// Collects every element an assignment RHS can add to set variable `vi` without recursion:
/// `\cup` / `\` operands go on a fixed stack, left operand first (same visit order as a
/// depth-first walk). Stack overflow or step exhaustion returns `false` (opaque assignment).
fn collect_set_rhs(
    col: *UnionCollector,
    vi: u32,
    rhs: Term,
    supers: []const SupersetBind,
) Err!bool {
    assert(vi < col.vars.len);
    assert(rhs.node < col.ctx.node_count());
    var stack: [rhs_stack_cap]Term = undefined;
    stack[0] = rhs;
    var sp: usize = 1;
    var steps: u32 = 0;
    while (sp > 0) {
        steps += 1;
        if (steps > rhs_max_steps) return false;
        sp -= 1;
        switch (try collect_rhs_step(col, vi, stack[sp], supers)) {
            .fail => return false,
            .done => {},
            .split => |kids| {
                if (sp + 2 > stack.len) return false;
                if (kids.second) |r| {
                    stack[sp] = r;
                    sp += 1;
                }
                stack[sp] = kids.first;
                sp += 1;
            },
        }
    }
    assert(sp == 0);
    return true;
}

fn collect_rhs_step(
    col: *UnionCollector,
    vi: u32,
    rhs: Term,
    supers: []const SupersetBind,
) Err!RhsStep {
    assert(vi < col.vars.len);
    assert(rhs.node < col.ctx.node_count());
    if (col.ctx.variable_of(rhs)) |v2| return if (v2 == vi) .done else .fail;
    const const_v = col.ctx.eval_const(rhs) catch |e| try oom_or(?Id, e, null);
    if (const_v) |cv| {
        const elems = col.ctx.enumerate_set(cv, lower.max_subset_elems) catch |e|
            return oom_or(RhsStep, e, .fail);
        for (elems) |el| _ = try col.add_elem(vi, el);
        return .done;
    }
    const n = col.ctx.expr(rhs);
    if (n == .op and (n.op.kind == .cup or n.op.kind == .set_diff)) {
        const xs = n.op.args;
        if (xs.len != 2) return .fail;
        const l = col.ctx.expand(rhs.with(xs[0])) catch |e| return oom_or(RhsStep, e, .fail);
        if (n.op.kind == .set_diff) return .{ .split = .{ .first = l, .second = null } };
        const r = col.ctx.expand(rhs.with(xs[1])) catch |e| return oom_or(RhsStep, e, .fail);
        return .{ .split = .{ .first = l, .second = r } };
    }
    const ok = if (n == .op and n.op.kind == .set_enum)
        try collect_set_enum(col, vi, rhs, n.op.args)
    else if (n == .set_map)
        try collect_set_map(col, vi, rhs, n.set_map.bound, n.set_map.elem, supers)
    else
        false;
    return if (ok) .done else .fail;
}

fn collect_set_enum(col: *UnionCollector, vi: u32, rhs: Term, xs: []const ExprId) Err!bool {
    assert(vi < col.vars.len);
    assert(rhs.node < col.ctx.node_count());
    for (xs) |a| {
        const it = col.ctx.expand(rhs.with(a)) catch |e| return oom_or(bool, e, false);
        const maybe = col.ctx.eval_const(it) catch |e| try oom_or(?Id, e, null);
        const cv = maybe orelse return false;
        _ = try col.add_elem(vi, cv);
    }
    return true;
}

fn collect_set_map(
    col: *UnionCollector,
    vi: u32,
    rhs: Term,
    b0: lower_types.CoreBound,
    elem: ExprId,
    supers: []const SupersetBind,
) Err!bool {
    assert(vi < col.vars.len);
    assert(rhs.node < col.ctx.node_count());
    const base = (try resolve_superset(col, rhs.with(b0.set_node), supers)) orelse
        return false;
    for (base) |el| {
        const bt = col.ctx.bind_bound(rhs, b0, el) catch |e| return oom_or(bool, e, false);
        const maybe = col.ctx.eval_const(bt.with(elem)) catch |e| try oom_or(?Id, e, null);
        const cv = maybe orelse return false;
        _ = try col.add_elem(vi, cv);
    }
    return true;
}
