//! Stage B of `gpu_dom_infer.zig`: static Init + Next set-union and filtered-universe
//! collection. Both RHS collection and superset resolution use explicit bounded stacks.

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const lower = @import("gpu_lower.zig");
const value = @import("value.zig");

const Id = value.ValueId;
const none = ast.invalid_id;
const Err = lower.Err;
const Term = lower.Term;
const ExtCtx = lower.ExtCtx;
const DomPool = lower.DomPool;
const VarLayoutInfo = lower.VarLayoutInfo;
const scan = @import("gpu_dom_infer_scan.zig");
const oom_or = scan.oom_or;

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

pub fn infer_static_unions(
    ctx: ExtCtx,
    pool: *DomPool,
    vars: []VarLayoutInfo,
    init_rows: []const Id,
) Err!void {
    assert(vars.len == ctx.env.var_count());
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
                try lower.push_term_kids(col.ctx, cur.node, cur.env, &work);
            },
            .apply => |ap| {
                if (ap.module_alias != none or
                    !is_pure_union_builtin(col.ctx.env.strings.get(ap.op_name)))
                {
                    return mark_all_opaque(col);
                }
                try lower.push_term_kids(col.ctx, cur.node, cur.env, &work);
            },
            .let_in => {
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
    const cond_v = col.ctx.eval_const(t.with(ie.cond)) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Bail => null,
    };
    if (cond_v) |cv| {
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
    const const_set = col.ctx.eval_const(t.with(b0.set_node)) catch |e| try oom_or(?Id, e, null);
    if (const_set) |sv| return push_bound_elems(col, work, task, t, b0, body, sv);
    const set_t = col.ctx.expand(t.with(b0.set_node)) catch |e| return oom_or(bool, e, false);
    const sn = col.ctx.expr(set_t);
    if (sn == .set_filter) {
        const base_t = set_t.with(sn.set_filter.bound.set_node);
        const base_v = col.ctx.eval_const(base_t) catch |e| try oom_or(?Id, e, null);
        if (base_v) |csv| return push_bound_elems(col, work, task, t, b0, body, csv);
    }
    if (sn != .op or sn.op.kind != .powerset or b0.is_tuple) return false;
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

fn push_bound_elems(
    col: *UnionCollector,
    work: *std.ArrayList(UnionTask),
    task: UnionTask,
    t: Term,
    b0: ast.Bound,
    body: ast.NodeId,
    set_v: Id,
) Err!bool {
    assert(set_v != none);
    assert(body < col.ctx.store.nodes.items.len);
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
    assert(raw.node < col.ctx.store.nodes.items.len);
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
    assert(t.node < col.ctx.store.nodes.items.len);
    assert(t.env < col.ctx.env.cells.items.len);
    const n = col.ctx.expr(t);
    if (n == .ident and n.ident.module_alias == none) {
        var i = supers.len;
        while (i > 0) {
            i -= 1;
            if (supers[i].name == n.ident.name) return .{ .elems = supers[i].elems };
        }
        if (col.ctx.variable_of(t)) |vi| {
            const xs = col.known_subset_elems(vi) orelse return .unknown;
            return .{ .elems = xs };
        }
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
    assert(t.node < col.ctx.store.nodes.items.len);
    const p = &col.ctx.env.pool;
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
    assert(rhs.node < col.ctx.store.nodes.items.len);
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
    assert(rhs.node < col.ctx.store.nodes.items.len);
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
        const xs = col.ctx.args(n.op.args);
        if (xs.len != 2) return .fail;
        const l = col.ctx.expand(rhs.with(xs[0])) catch |e| return oom_or(RhsStep, e, .fail);
        if (n.op.kind == .set_diff) return .{ .split = .{ .first = l, .second = null } };
        const r = col.ctx.expand(rhs.with(xs[1])) catch |e| return oom_or(RhsStep, e, .fail);
        return .{ .split = .{ .first = l, .second = r } };
    }
    const ok = if (n == .op and n.op.kind == .set_enum)
        try collect_set_enum(col, vi, rhs, col.ctx.args(n.op.args))
    else if (n == .set_map)
        try collect_set_map(col, vi, rhs, n.set_map, supers)
    else
        false;
    return if (ok) .done else .fail;
}

fn collect_set_enum(col: *UnionCollector, vi: u32, rhs: Term, xs: []const ast.NodeId) Err!bool {
    assert(vi < col.vars.len);
    assert(rhs.node < col.ctx.store.nodes.items.len);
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
    sm: @FieldType(ast.Expr, "set_map"),
    supers: []const SupersetBind,
) Err!bool {
    assert(vi < col.vars.len);
    assert(rhs.node < col.ctx.store.nodes.items.len);
    const bs = ast.AstStore.get_slice(ast.Bound, &col.ctx.store.bounds, sm.bounds);
    if (bs.len != 1) return false;
    const base = (try resolve_superset(col, rhs.with(bs[0].set_node), supers)) orelse
        return false;
    for (base) |el| {
        const bt = col.ctx.bind_bound(rhs, bs[0], el) catch |e| return oom_or(bool, e, false);
        const maybe = col.ctx.eval_const(bt.with(sm.elem)) catch |e| try oom_or(?Id, e, null);
        const cv = maybe orelse return false;
        _ = try col.add_elem(vi, cv);
    }
    return true;
}
