//! Static AST eligibility checks, term walkers, and unconfigured `TypeOK` scan.

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const ast_kids = @import("ast_kids.zig");
const gpu_ir = @import("gpu_ir.zig");
const lower = @import("gpu_lower.zig");
const plan = @import("plan.zig");
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");

const Allocator = std.mem.Allocator;
const none = ast.invalid_id;
const LowerDiag = gpu_ir.LowerDiag;
const Err = lower.Err;
const Term = lower.Term;
const ExtCtx = lower.ExtCtx;
const ExtCompiler = lower.ExtCompiler;
const DomId = lower.DomId;
const DomPool = lower.DomPool;
const VarLayoutInfo = lower.VarLayoutInfo;
const scan_term_for_domains = lower.scan_term_for_domains;

pub fn static_ast_eligible(ctx: ExtCtx, diag: *LowerDiag) Err!bool {
    const env = ctx.env;
    assert(env.frozen);
    assert(env.actions.items.len > 0);
    var seen: std.AutoHashMapUnmanaged(u64, void) = .empty;
    defer seen.deinit(ctx.gpa);
    if (!try static_ast_check_list(ctx, env.init_preds.items, false, &seen, diag)) return false;
    if (!try static_ast_check_list(ctx, env.actions.items, false, &seen, diag)) return false;
    if (!try static_ast_check_list(ctx, env.invariants.items, false, &seen, diag)) return false;
    if (!try static_ast_check_list(ctx, env.constraints.items, false, &seen, diag)) return false;
    if (!try static_ast_check_list(ctx, env.implied_inits.items, false, &seen, diag)) return false;
    if (!try static_ast_check_list(ctx, env.implied_actions.items, true, &seen, diag)) return false;
    return true;
}

fn is_blocked_gpu_op(kind: ast.OpKind, allow_box: bool) bool {
    assert(@backingInt(kind) <= 255);
    const blocked = switch (kind) {
        .enabled,
        .cdot,
        .always,
        .eventually,
        .leads_to,
        .wf,
        .sf,
        .guarantee,
        .angle_act,
        => true,
        .box_act => !allow_box,
        else => false,
    };
    assert(!blocked or kind != .eq);
    return blocked;
}

fn static_ast_check_list(
    ctx: ExtCtx,
    preds: anytype,
    allow_box: bool,
    seen: *std.AutoHashMapUnmanaged(u64, void),
    diag: *LowerDiag,
) Err!bool {
    assert(ctx.env.frozen);
    if (preds.len == 0) return true;
    var work: std.ArrayList(Term) = .empty;
    defer work.deinit(ctx.gpa);
    for (preds) |p| try work.append(ctx.gpa, .{ .node = p.node, .env = p.env });
    var steps: u32 = 0;
    while (work.pop()) |cur| {
        steps += 1;
        if (steps > plan.GpuThresholds.static_walk_cap) {
            diag.reason = "static AST eligibility check exceeded 8192-node limit";
            return false;
        }
        const n = ctx.expr(cur);
        switch (n) {
            .op => |o| {
                if (is_blocked_gpu_op(o.kind, allow_box)) {
                    diag.reason = "specification uses ENABLED or temporal operators";
                    return false;
                }
                for (ctx.args(o.args)) |a| try work.append(ctx.gpa, cur.with(a));
            },
            .temporal_quant => {
                diag.reason = "specification uses temporal quantifiers";
                return false;
            },
            .ident => |id| {
                if (!try static_check_ref(
                    ctx,
                    cur,
                    id.name,
                    id.module_alias,
                    .{},
                    seen,
                    &work,
                    diag,
                )) return false;
            },
            .apply => |ap| {
                for (ctx.args(ap.args)) |a| try work.append(ctx.gpa, cur.with(a));
                if (!try static_check_ref(
                    ctx,
                    cur,
                    ap.op_name,
                    ap.module_alias,
                    ap.args,
                    seen,
                    &work,
                    diag,
                )) return false;
            },
            else => try push_ast_children(ctx, cur, n, &work),
        }
    }
    assert(steps > 0);
    return true;
}

fn is_impure_builtin(id: u32) bool {
    return id < stdlib.table.len and stdlib.table[id].info.kind == .impure;
}

fn static_check_def(
    ctx: ExtCtx,
    def_id: ast.DefId,
    scope: u32,
    seen: *std.AutoHashMapUnmanaged(u64, void),
    work: *std.ArrayList(Term),
    diag: *LowerDiag,
) Err!bool {
    assert(def_id < ctx.store.defs.items.len);
    const td = (ctx.resolve_override_def(def_id, scope) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Bail => return true,
    }) orelse {
        const ov = ctx.env.def_over.get(def_id) orelse return true;
        if (!is_impure_builtin(ov.builtin)) return true;
        diag.reason = "specification calls impure overridden operator";
        return false;
    };
    if (td.def < ctx.env.def_impure.items.len and ctx.env.def_impure.items[td.def]) {
        diag.reason = "specification calls impure TLC/IO operator";
        return false;
    }
    const gop = try seen.getOrPut(ctx.gpa, (@as(u64, td.def) << 32) | td.scope);
    if (gop.found_existing) return true;
    const d = ctx.store.defs.items[td.def];
    if (d.body != none) {
        const base = ctx.env.scopes.items[td.scope].root;
        try work.append(ctx.gpa, .{ .node = d.body, .env = base });
    }
    return true;
}

fn static_check_ref(
    ctx: ExtCtx,
    cur: Term,
    name: ast.StrId,
    alias: ast.StrId,
    args_r: ast.RangeSlice,
    seen: *std.AutoHashMapUnmanaged(u64, void),
    work: *std.ArrayList(Term),
    diag: *LowerDiag,
) Err!bool {
    assert(cur.env < ctx.env.cells.items.len);
    assert(name < ctx.env.strings.count());
    const r = ctx.env.resolve_ref(name, alias, cur.env, ctx.args(args_r)) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return true,
    };
    const bid: ?u32 = switch (r.kind) {
        .builtin => r.builtin,
        .sym => if (r.sym.kind == .builtin) r.sym.id else null,
        else => null,
    };
    if (bid) |id| {
        if (!is_impure_builtin(id)) return true;
        diag.reason = "specification calls impure TLC/IO operator";
        return false;
    }
    switch (r.kind) {
        .sym => if (r.sym.kind == .def) {
            return static_check_def(ctx, r.sym.id, r.scope, seen, work, diag);
        },
        .expr => try work.append(ctx.gpa, .{ .node = r.node, .env = r.env }),
        .local => {
            const c = ctx.env.cells.items[r.cell];
            if (c.kind == .thunk) try work.append(ctx.gpa, .{ .node = c.a, .env = c.b });
        },
        else => {},
    }
    return true;
}

/// Adapts `ast_kids` to a `Term` worklist: every child is pushed in `env`, source order.
const TermSink = struct {
    gpa: Allocator,
    work: *std.ArrayList(Term),
    env: u32,

    pub const Error = Err;

    pub fn emit(self: *TermSink, id: ast.NodeId) Err!void {
        assert(id != none);
        const before = self.work.items.len;
        try self.work.append(self.gpa, .{ .node = id, .env = self.env });
        assert(self.work.items.len == before + 1);
    }
};

/// Worklist traversal shape: `let_in` instance substitutions are never walked.
const term_kid_opts: ast_kids.VisitOpts = .{ .include_let_insts = false };

/// Pushes every child of `node` as a `Term` in `env`. A `subexpr` contributes only its base.
pub fn push_term_kids(
    ctx: ExtCtx,
    node: ast.NodeId,
    env: u32,
    work: *std.ArrayList(Term),
) Err!void {
    assert(node < ctx.store.nodes.items.len);
    assert(env < ctx.env.cells.items.len);
    var sink: TermSink = .{ .gpa = ctx.gpa, .work = work, .env = env };
    switch (ctx.store.node(node)) {
        .subexpr => |se| try sink.emit(se.base),
        else => try ast_kids.visit_children(ctx.store, node, term_kid_opts, TermSink, &sink),
    }
}

/// `let_in` body/def scope for a walker: `Bail` when the scope cannot be built.
pub fn walk_scope(ctx: ExtCtx, t: Term) Err!u32 {
    assert(t.env < ctx.env.cells.items.len);
    const n = ctx.expr(t);
    if (n != .let_in) return t.env;
    return ctx.let_scope(t.env, n.let_in);
}

/// Pushes the children of `n` for callers that handle `op`/`apply` themselves (those add
/// nothing here). A `let_in` that cannot build a scope falls back to the parent env.
pub fn push_ast_children(ctx: ExtCtx, cur: Term, n: ast.Expr, work: *std.ArrayList(Term)) Err!void {
    assert(cur.node < ctx.store.nodes.items.len);
    assert(cur.env < ctx.env.cells.items.len);
    switch (n) {
        .op, .apply => {},
        else => {
            const env = walk_scope(ctx, cur) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.Bail => cur.env,
            };
            try push_term_kids(ctx, cur.node, env, work);
        },
    }
}

/// Verdict a `term_any` predicate returns for one expanded node.
pub const WalkVerdict = enum { hit, descend, stop };

pub const TermWalkOpts = struct {
    max_steps: u32,
    max_work: usize = std.math.maxInt(usize),
    skip_unexpandable: bool = false,
};

/// Early-exit worklist walk over `root`'s expanded terms (zero recursion). Budget exhaustion,
/// an unbuildable `let_in` scope and (unless skipped) an unexpandable term all count as a hit,
/// so callers stay conservative.
pub fn term_any(
    ctx: ExtCtx,
    root: Term,
    comptime opts: TermWalkOpts,
    P: type,
    p: *P,
) Err!bool {
    assert(root.node < ctx.store.nodes.items.len);
    assert(root.env < ctx.env.cells.items.len);
    var work: std.ArrayList(Term) = .empty;
    defer work.deinit(ctx.gpa);
    try work.append(ctx.gpa, root);
    var steps: u32 = 0;
    while (work.pop()) |raw| {
        steps += 1;
        if (steps > opts.max_steps or work.items.len >= opts.max_work) return true;
        const t = ctx.expand(raw) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.Bail => if (opts.skip_unexpandable) continue else return true,
        };
        switch (try p.visit(ctx, t, ctx.expr(t), &work)) {
            .hit => return true,
            .stop => {},
            .descend => {
                const env = walk_scope(ctx, t) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.Bail => return true,
                };
                try push_term_kids(ctx, t.node, env, &work);
            },
        }
    }
    assert(steps > 0);
    return false;
}

/// True when the term mentions `'` or `UNCHANGED`; unexpandable terms are skipped.
pub const PrimeScan = struct {
    fn visit(
        _: *PrimeScan,
        ctx: ExtCtx,
        t: Term,
        n: ast.Expr,
        _: *std.ArrayList(Term),
    ) Err!WalkVerdict {
        assert(t.node < ctx.store.nodes.items.len);
        assert(t.env < ctx.env.cells.items.len);
        const prime = n == .op and (n.op.kind == .prime or n.op.kind == .unchanged);
        return if (prime) .hit else .descend;
    }
};

/// True when the term holds a `CASE` without `OTHER`. Legacy shape: `op`/`apply` operands are
/// not scanned.
pub const BareCaseScan = struct {
    fn visit(
        _: *BareCaseScan,
        ctx: ExtCtx,
        t: Term,
        n: ast.Expr,
        _: *std.ArrayList(Term),
    ) Err!WalkVerdict {
        assert(t.node < ctx.store.nodes.items.len);
        assert(t.env < ctx.env.cells.items.len);
        return switch (n) {
            .case_expr => |ce| if (ce.other == none) .hit else .descend,
            .op, .apply => .stop,
            else => .descend,
        };
    }
};

/// True when the term uses `@` (directly or through a `term_alias` binding of the compiler).
pub const AtScan = struct {
    c: *const ExtCompiler,

    fn visit(
        s: *AtScan,
        ctx: ExtCtx,
        t: Term,
        n: ast.Expr,
        work: *std.ArrayList(Term),
    ) Err!WalkVerdict {
        assert(t.node < ctx.store.nodes.items.len);
        assert(t.env < ctx.env.cells.items.len);
        switch (n) {
            .at_val => return .hit,
            .ident => |id| {
                if (id.module_alias != none) return .stop;
                const sb = s.c.lookup_sym(id.name) orelse return .stop;
                if (sb.kind == .term_alias) try work.append(ctx.gpa, sb.kind.term_alias);
                return .stop;
            },
            else => return .descend,
        }
    }
};

/// True when the term can take a positive (non-`\A`) existential or a real disjunction on a
/// branch-selecting path (`/\`, `\/`, `=>` consequent, `IF`/`CASE` arms, `LET` body).
pub const PositiveExistsScan = struct {
    fn visit(
        _: *PositiveExistsScan,
        ctx: ExtCtx,
        t: Term,
        n: ast.Expr,
        work: *std.ArrayList(Term),
    ) Err!WalkVerdict {
        assert(t.node < ctx.store.nodes.items.len);
        assert(t.env < ctx.env.cells.items.len);
        switch (n) {
            .quant => |q| return if (q.is_forall) .stop else .hit,
            .op => |o| {
                const xs = ctx.args(o.args);
                switch (o.kind) {
                    .or_op, .disj_list => if (xs.len > 1) return .hit,
                    .and_op, .conj_list => {},
                    .imp => {
                        if (xs.len == 2) try work.append(ctx.gpa, t.with(xs[1]));
                        return .stop;
                    },
                    else => return .stop,
                }
                for (xs) |a| try work.append(ctx.gpa, t.with(a));
            },
            .if_expr => |ie| {
                try work.append(ctx.gpa, t.with(ie.then_br));
                try work.append(ctx.gpa, t.with(ie.else_br));
            },
            .case_expr => |ce| {
                for (ctx.arms(ce.arms)) |arm| {
                    try work.append(ctx.gpa, t.with(arm.body));
                }
                if (ce.other != none) try work.append(ctx.gpa, t.with(ce.other));
            },
            .let_in => |li| {
                const le = ctx.let_scope(t.env, li) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.Bail => return .stop,
                };
                try work.append(ctx.gpa, .{ .node = li.body, .env = le });
            },
            .label => |lb| try work.append(ctx.gpa, t.with(lb.body)),
            else => {},
        }
        return .stop;
    }
};

pub fn has_missing_dom(vars: []const VarLayoutInfo) bool {
    assert(vars.len > 0);
    assert(vars.len <= 64);
    for (vars) |v| if (v.dom == none) return true;
    assert(vars[0].dom != none);
    return false;
}

/// Resolves the unconfigured root `TypeOK` definition (zero-parameter, non-instanced) if any.
pub fn unconfigured_type_ok(ctx: ExtCtx) Err!?Term {
    const env = ctx.env;
    assert(env.frozen);
    assert(env.root_module < env.store.modules.items.len);
    const name = env.strings.lookup("TypeOK") orelse return null;
    const r = env.resolve_ref(name, none, env.root_env(), &.{}) catch |err| switch (err) {
        error.EvalFailed => return null,
        error.OutOfMemory => return error.OutOfMemory,
    };
    if (r.kind != .sym or r.sym.kind != .def) return null;
    const td = (try ctx.resolve_override_def(r.sym.id, r.scope)) orelse return null;
    const def = ctx.store.defs.items[td.def];
    if (def.params.len != 0 or def.body == none or def.inst_id != none) return null;
    return .{ .node = def.body, .env = env.scopes.items[td.scope].root };
}

/// Scans an unconfigured `TypeOK` for domains. Every variable it newly bounds (domain or
/// sequence cap) is marked speculative, so `trusted_domains` stays false and runtime
/// bounds checks remain in force: an unchecked `TypeOK` is never trusted.
pub fn scan_unconfigured_type_ok(ctx: ExtCtx, pool: *DomPool, vars: []VarLayoutInfo) Err!void {
    assert(vars.len == ctx.env.var_count());
    assert(vars.len <= 64);
    const root = (try unconfigured_type_ok(ctx)) orelse return;
    var before_dom: [64]DomId = undefined;
    var before_cap: [64]u16 = undefined;
    for (vars, 0..) |v, i| {
        before_dom[i] = v.dom;
        before_cap[i] = v.seq_cap;
    }
    try scan_term_for_domains(ctx, pool, vars, root, false);
    for (vars, 0..) |*v, i| {
        if (v.dom != before_dom[i] or v.seq_cap != before_cap[i]) v.speculative = true;
    }
}

const max_init_filter_steps: u32 = 4096;

/// Iterative AST pre-check for bit-space `Init` filters. Rejects primes/`UNCHANGED`,
/// unbounded binders, unexpanded definitions, and any state variable not in `covered_vars`.
pub fn init_filter_ast_ok(ctx: ExtCtx, tm: Term, covered_vars: u64) Err!bool {
    assert(tm.node < ctx.store.nodes.items.len);
    assert(tm.env < ctx.env.cells.items.len);
    const saved_cells = ctx.env.cells.items.len;
    defer ctx.env.cells.shrinkRetainingCapacity(saved_cells);
    var work: std.ArrayList(Term) = .empty;
    defer work.deinit(ctx.gpa);
    var seen: std.AutoHashMapUnmanaged(u64, void) = .empty;
    defer seen.deinit(ctx.gpa);
    try work.append(ctx.gpa, tm);
    var steps: u32 = 0;
    while (work.pop()) |raw| {
        steps += 1;
        if (steps > max_init_filter_steps) return false;
        const gop = try seen.getOrPut(ctx.gpa, (@as(u64, raw.node) << 32) | raw.env);
        if (gop.found_existing) continue;
        if (!try init_filter_step(ctx, raw, covered_vars, &work)) return false;
    }
    assert(steps > 0);
    return true;
}

fn init_filter_step(
    ctx: ExtCtx,
    raw: Term,
    covered: u64,
    work: *std.ArrayList(Term),
) Err!bool {
    assert(raw.node < ctx.store.nodes.items.len);
    assert(raw.env < ctx.env.cells.items.len);
    const rn = ctx.expr(raw);
    if (rn == .label) {
        try work.append(ctx.gpa, raw.with(rn.label.body));
        return true;
    }
    if (rn == .apply) {
        for (ctx.args(rn.apply.args)) |a| try work.append(ctx.gpa, raw.with(a));
    }
    const cur = ctx.expand_shallow(raw) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Bail => return false,
    };
    if (cur.node != raw.node or cur.env != raw.env) {
        try work.append(ctx.gpa, cur);
        return true;
    }
    return init_filter_visit(ctx, cur, ctx.expr(cur), covered, work);
}

fn init_filter_visit(
    ctx: ExtCtx,
    cur: Term,
    n: ast.Expr,
    covered: u64,
    work: *std.ArrayList(Term),
) Err!bool {
    assert(cur.node < ctx.store.nodes.items.len);
    assert(cur.env < ctx.env.cells.items.len);
    switch (n) {
        .bool_lit, .int_lit, .str_lit, .at_val => return true,
        .temporal_quant, .subexpr => return false,
        .op => |o| {
            if (o.kind == .prime or o.kind == .unchanged) return false;
            for (ctx.args(o.args)) |a| try work.append(ctx.gpa, cur.with(a));
            return true;
        },
        .ident => |id| return init_check_ident(ctx, cur, id, covered),
        .apply => |ap| return init_check_apply_unexpanded(ctx, cur, ap),
        .quant => |q| return init_push_bounds(ctx, cur, ctx.bounds(q.bounds), none, q.body, work),
        .set_map => |sm| {
            return init_push_bounds(ctx, cur, ctx.bounds(sm.bounds), none, sm.elem, work);
        },
        .fcn_def => |fd| {
            return init_push_bounds(ctx, cur, ctx.bounds(fd.bounds), fd.rec_name, fd.body, work);
        },
        .choose => |ch| return init_push_bounds(ctx, cur, &.{ch.bound}, none, ch.body, work),
        .set_filter => |sf| return init_push_bounds(ctx, cur, &.{sf.bound}, none, sf.pred, work),
        .let_in => |li| return init_push_let(ctx, cur, li, work),
        .lambda => |lm| return init_push_lambda(ctx, cur, lm, work),
        .apply_expr => |ae| {
            try work.append(ctx.gpa, cur.with(ae.callee));
            for (ctx.args(ae.args)) |a| try work.append(ctx.gpa, cur.with(a));
            return true;
        },
        .fcn_apply, .field_access, .if_expr, .case_expr, .record, .record_set, .except => {
            try push_term_kids(ctx, cur.node, cur.env, work);
            return true;
        },
        .label => unreachable,
    }
}

fn init_bind_val_cell(ctx: ExtCtx, env: u32, name: ast.StrId) Err!?u32 {
    assert(env < ctx.env.cells.items.len);
    assert(name < ctx.env.strings.count());
    return ctx.emit_cell(env, name, .val, value.none, 0) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Bail => return null,
    };
}

fn init_push_bounds(
    ctx: ExtCtx,
    cur: Term,
    bs: []const ast.Bound,
    rec_name: ast.StrId,
    body: ast.NodeId,
    work: *std.ArrayList(Term),
) Err!bool {
    assert(cur.env < ctx.env.cells.items.len);
    assert(body < ctx.store.nodes.items.len);
    var env = cur.env;
    for (bs) |b| {
        if (b.set_node == none) return false;
        try work.append(ctx.gpa, .{ .node = b.set_node, .env = cur.env });
        const names = ast.AstStore.get_slice(ast.StrId, &ctx.store.str_ids, b.names);
        for (names) |nm| env = (try init_bind_val_cell(ctx, env, nm)) orelse return false;
    }
    if (rec_name != none) env = (try init_bind_val_cell(ctx, env, rec_name)) orelse return false;
    try work.append(ctx.gpa, .{ .node = body, .env = env });
    return true;
}

fn init_push_let(
    ctx: ExtCtx,
    cur: Term,
    li: @FieldType(ast.Expr, "let_in"),
    work: *std.ArrayList(Term),
) Err!bool {
    assert(cur.env < ctx.env.cells.items.len);
    assert(li.body < ctx.store.nodes.items.len);
    const le = ctx.let_scope(cur.env, li) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Bail => return false,
    };
    try work.append(ctx.gpa, .{ .node = li.body, .env = le });
    for (ctx.defs(li.defs)) |did| {
        const d = ctx.store.defs.items[did];
        if (d.body == none) continue;
        var de = le;
        const ps = ast.AstStore.get_slice(ast.Param, &ctx.store.params, d.params);
        for (ps) |p| de = (try init_bind_val_cell(ctx, de, p.name)) orelse return false;
        try work.append(ctx.gpa, .{ .node = d.body, .env = de });
    }
    return true;
}

fn init_push_lambda(
    ctx: ExtCtx,
    cur: Term,
    lm: @FieldType(ast.Expr, "lambda"),
    work: *std.ArrayList(Term),
) Err!bool {
    assert(cur.env < ctx.env.cells.items.len);
    assert(lm.body < ctx.store.nodes.items.len);
    var env = cur.env;
    const ps = ast.AstStore.get_slice(ast.Param, &ctx.store.params, lm.params);
    for (ps) |p| env = (try init_bind_val_cell(ctx, env, p.name)) orelse return false;
    try work.append(ctx.gpa, .{ .node = lm.body, .env = env });
    return true;
}

fn init_override_is_val_or_builtin(ctx: ExtCtx, def_id: ast.DefId, scope: u32) Err!bool {
    assert(def_id < ctx.store.defs.items.len);
    assert(scope < ctx.env.scopes.items.len);
    const td = ctx.resolve_override_def(def_id, scope) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Bail => return false,
    };
    if (td != null) return false;
    const ov = ctx.env.def_over.get(def_id) orelse return false;
    return ov.val != value.none or ov.builtin != none;
}

fn init_check_ident(
    ctx: ExtCtx,
    cur: Term,
    id: @FieldType(ast.Expr, "ident"),
    covered: u64,
) Err!bool {
    assert(cur.env < ctx.env.cells.items.len);
    assert(id.name < ctx.env.strings.count());
    const r = ctx.env.resolve_ref(
        id.name,
        id.module_alias,
        cur.env,
        &.{},
    ) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return false,
    };
    return switch (r.kind) {
        .local => ctx.env.cells.items[r.cell].kind == .val,
        .value, .builtin => true,
        .sym => switch (r.sym.kind) {
            .variable => blk: {
                if (id.module_alias != none) break :blk false;
                const vi = ctx.env.var_index.get(id.name) orelse break :blk false;
                break :blk vi < 64 and (covered & (@as(u64, 1) << @intCast(vi))) != 0;
            },
            .constant, .builtin => true,
            .def => init_override_is_val_or_builtin(ctx, r.sym.id, r.scope),
            else => false,
        },
        else => false,
    };
}

fn init_check_apply_unexpanded(
    ctx: ExtCtx,
    cur: Term,
    ap: @FieldType(ast.Expr, "apply"),
) Err!bool {
    assert(cur.env < ctx.env.cells.items.len);
    assert(ap.op_name < ctx.env.strings.count());
    const r = ctx.env.resolve_ref(
        ap.op_name,
        ap.module_alias,
        cur.env,
        ctx.args(ap.args),
    ) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return false,
    };
    return switch (r.kind) {
        .builtin, .value => true,
        .sym => switch (r.sym.kind) {
            .builtin => true,
            .def => init_override_is_val_or_builtin(ctx, r.sym.id, r.scope),
            else => false,
        },
        else => false,
    };
}

test "gpu_lower_static: exceeding 8192-node AST check limit fails closed" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;
    var buf: std.Io.Writer.Allocating = .init(gpa);
    defer buf.deinit();
    try buf.writer.writeAll(
        \\---- MODULE BigAstCheck ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next ==
        \\
    );
    for (0..2800) |i| {
        if (i == 0) {
            try buf.writer.writeAll("  \\/ (x' = 0 /\\ x = 0)\n");
        } else {
            try buf.writer.print("  \\/ (x' = {d} /\\ x = 0)\n", .{i % 2});
        }
    }
    try buf.writer.writeAll("====\n");
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, io, buf.written(), "INIT Init\nNEXT Next\n");
    defer loaded.deinit(gpa);
    var diag: LowerDiag = .{};
    const ctx: ExtCtx = .{ .gpa = gpa, .env = &loaded.env, .store = loaded.env.store };
    try testing.expect(!try static_ast_eligible(ctx, &diag));
    try testing.expect(std.mem.indexOf(u8, diag.reason, "8192") != null);
}
