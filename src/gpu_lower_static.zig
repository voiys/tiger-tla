//! Static CoreIR eligibility checks, term walkers, and unconfigured `TypeOK` scan.
//!
//! Zero imports of `ast.zig` or `eval.zig`. Zero recursion.

const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const gpu_ir = @import("gpu_ir.zig");
const intern = @import("intern.zig");
const lower = @import("gpu_lower.zig");
const lower_types = @import("gpu_lower_types.zig");
const plan = @import("plan.zig");
const stdlib = @import("stdlib.zig");
const tailrec_mod = @import("gpu_lower_tailrec.zig");
const value = @import("value.zig");

const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;
const CoreOp = core_ir.CoreOp;
const none = intern.invalid_id;
const LowerDiag = gpu_ir.LowerDiag;
const Err = lower.Err;
const Term = lower.Term;
const CoreExpr = lower_types.CoreExpr;
const ExtCtx = lower.ExtCtx;
const ExtCompiler = lower.ExtCompiler;
const DomId = lower.DomId;
const DomPool = lower.DomPool;
const VarLayoutInfo = lower.VarLayoutInfo;
const scan_term_for_domains = lower.scan_term_for_domains;

pub fn static_ast_eligible(ctx: ExtCtx, diag: *LowerDiag) Err!bool {
    assert(ctx.model.var_names.len == ctx.model.var_count);
    assert(ctx.model.groups.len > 0);
    const kinds = [_]core_ir.PinsKind{
        .init, .action, .invariant, .constraint, .implied_init, .implied_action,
    };
    var seen_defs: std.AutoHashMapUnmanaged(u32, void) = .empty;
    defer seen_defs.deinit(ctx.gpa);
    var seen_exprs: std.AutoHashMapUnmanaged(u32, void) = .empty;
    defer seen_exprs.deinit(ctx.gpa);
    var action_count: usize = 0;
    for (ctx.model.groups) |g| if (g.kind == .action) {
        action_count += 1;
    };
    const high_actions = action_count >= lower.max_host_root_actions;
    for (kinds) |kind| {
        const allow_box = kind == .implied_action;
        var steps: u32 = 0;
        for (ctx.model.groups) |g| {
            if (g.kind != kind) continue;
            if (!try static_check_expr(
                ctx,
                g.root,
                allow_box,
                high_actions,
                &seen_defs,
                &seen_exprs,
                &steps,
                diag,
            )) return false;
        }
    }
    return true;
}

fn is_blocked_gpu_op(kind: CoreOp, allow_box: bool) bool {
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

fn is_impure_builtin(id: u32) bool {
    return id < stdlib.table.len and stdlib.table[id].info.kind == .impure;
}

fn is_unchanged_eq(ctx: ExtCtx, args: []const ExprId) bool {
    assert(ctx.node_count() > 0);
    if (args.len != 2) return false;
    assert(args[0] < ctx.node_count());
    const l = ctx.expr_id(args[0]);
    const r = ctx.expr_id(args[1]);
    return l == .state_var and r == .state_var and
        l.state_var.idx == r.state_var.idx and
        l.state_var.primed != r.state_var.primed;
}

fn static_check_expr(
    ctx: ExtCtx,
    root: ExprId,
    allow_box: bool,
    high_actions: bool,
    seen_defs: *std.AutoHashMapUnmanaged(u32, void),
    seen_exprs: *std.AutoHashMapUnmanaged(u32, void),
    steps: *u32,
    diag: *LowerDiag,
) Err!bool {
    assert(root < ctx.node_count());
    var work: std.ArrayList(ExprId) = .empty;
    defer work.deinit(ctx.gpa);
    try work.append(ctx.gpa, root);
    while (work.pop()) |id| {
        steps.* += 1;
        if (steps.* > plan.GpuThresholds.static_walk_cap) {
            diag.reason = "static AST eligibility check exceeded 8192-node limit";
            return false;
        }
        const egop = try seen_exprs.getOrPut(ctx.gpa, id);
        if (egop.found_existing) continue;
        const n = ctx.expr_id(id);
        switch (n) {
            .op => |o| {
                if (is_blocked_gpu_op(o.kind, allow_box)) {
                    diag.reason = "specification uses ENABLED or temporal operators";
                    return false;
                }
                if (o.kind == .eq and is_unchanged_eq(ctx, o.args)) continue;
                for (o.args) |a| try work.append(ctx.gpa, a);
            },
            .temporal_quant => {
                diag.reason = "specification uses temporal quantifiers";
                return false;
            },
            .builtin_call => |bc| {
                if (is_impure_builtin(bc.bi)) {
                    diag.reason = "specification calls impure TLC/IO operator";
                    return false;
                }
                for (bc.args) |a| try work.append(ctx.gpa, a);
            },
            .local_ref => |sym| {
                if (ctx.sym_info(sym).nxt_phase_lost) {
                    diag.reason = "specification primes a local or parameter binding";
                    return false;
                }
            },
            .op_call => |oc| {
                if (!try check_op_call_static(
                    ctx,
                    oc.sym,
                    oc.args,
                    high_actions,
                    seen_defs,
                    &work,
                    diag,
                )) return false;
            },
            else => try push_expr_kids(ctx, n, &work),
        }
    }
    assert(steps.* > 0);
    return true;
}

fn check_op_call_static(
    ctx: ExtCtx,
    sym: SymId,
    args: []const ExprId,
    high_actions: bool,
    seen_defs: *std.AutoHashMapUnmanaged(u32, void),
    work: *std.ArrayList(ExprId),
    diag: *LowerDiag,
) Err!bool {
    assert(sym < ctx.model.ir.syms.len);
    assert(ctx.node_count() > 0);
    if (ctx.sym_info(sym).nxt_phase_lost) {
        diag.reason = "specification primes a local or parameter binding";
        return false;
    }
    for (args) |a| try work.append(ctx.gpa, a);
    if (ctx.def_of_sym(sym)) |d| {
        if (d.impure) {
            diag.reason = "specification calls impure TLC/IO operator";
            return false;
        }
        if (high_actions and
            try tailrec_mod.is_unlowerable_rec_call(ctx, sym, args.len) and
            try tailrec_mod.def_body_reads_state_var(ctx, d.body))
        {
            diag.reason = "JIT lowering budget exceeded (high-action host-runtime spec)";
            return false;
        }
        const gop = try seen_defs.getOrPut(ctx.gpa, ctx.sym_info(sym).def_idx);
        if (!gop.found_existing) try work.append(ctx.gpa, d.body);
    }
    return true;
}

pub fn push_expr_kids(ctx: ExtCtx, n: CoreExpr, work: *std.ArrayList(ExprId)) Err!void {
    assert(ctx.node_count() > 0);
    assert(work.items.len <= lower_types.max_work);
    switch (n) {
        .bool_lit, .int_lit, .str_lit, .const_val, .state_var, .local_ref, .trap => {},
        .op => |o| try work.appendSlice(ctx.gpa, o.args),
        .builtin_call => |bc| try work.appendSlice(ctx.gpa, bc.args),
        .op_call => |oc| try work.appendSlice(ctx.gpa, oc.args),
        .apply_expr => |ae| {
            try work.append(ctx.gpa, ae.callee);
            try work.appendSlice(ctx.gpa, ae.args);
        },
        .fcn_apply => |fa| {
            try work.append(ctx.gpa, fa.fcn);
            try work.appendSlice(ctx.gpa, fa.args);
        },
        .field_get => |fg| try work.append(ctx.gpa, fg.rec),
        .tuple_proj => |tp| try work.append(ctx.gpa, tp.tuple),
        .if_expr => |ie| {
            try work.append(ctx.gpa, ie.cond);
            try work.append(ctx.gpa, ie.then_br);
            try work.append(ctx.gpa, ie.else_br);
        },
        .let_bind => |lb| {
            try work.append(ctx.gpa, lb.val);
            try work.append(ctx.gpa, lb.body);
        },
        .quant => |q| {
            if (q.bound.set_node != none) try work.append(ctx.gpa, q.bound.set_node);
            try work.append(ctx.gpa, q.body);
        },
        .choose => |ch| {
            if (ch.bound.set_node != none) try work.append(ctx.gpa, ch.bound.set_node);
            try work.append(ctx.gpa, ch.body);
        },
        .set_filter => |sf| {
            if (sf.bound.set_node != none) try work.append(ctx.gpa, sf.bound.set_node);
            try work.append(ctx.gpa, sf.pred);
        },
        .set_map => |sm| {
            if (sm.bound.set_node != none) try work.append(ctx.gpa, sm.bound.set_node);
            try work.append(ctx.gpa, sm.elem);
        },
        .fcn_def => |fd| {
            try work.append(ctx.gpa, fd.set_expr);
            try work.append(ctx.gpa, fd.body);
        },
        .record, .record_set => |fs| for (fs) |f| try work.append(ctx.gpa, f.expr),
        .except_one => |es| {
            try work.append(ctx.gpa, es.base);
            if (!es.is_field) try work.append(ctx.gpa, es.key_or_field);
            try work.append(ctx.gpa, es.val_expr);
        },
        .lambda => |lm| try work.append(ctx.gpa, lm.body),
        .temporal_quant => |tq| try work.append(ctx.gpa, tq.body),
    }
}

/// Pushes every child of `node` as a `Term` in `env`.
pub fn push_term_kids(
    ctx: ExtCtx,
    node: ExprId,
    env: u32,
    work: *std.ArrayList(Term),
) Err!void {
    assert(node < ctx.node_count());
    assert(env < ctx.cell_count());
    var kids: std.ArrayList(ExprId) = .empty;
    defer kids.deinit(ctx.gpa);
    try push_expr_kids(ctx, ctx.expr_id(node), &kids);
    for (kids.items) |k| try work.append(ctx.gpa, .{ .node = k, .env = env });
}

/// CoreIR `let_bind` has no AST scope object; returns `t.env`.
pub fn walk_scope(ctx: ExtCtx, t: Term) Err!u32 {
    assert(t.env < ctx.cell_count());
    assert(t.node < ctx.node_count());
    return t.env;
}

/// Pushes the children of `n` for callers that handle `op`/`op_call` themselves.
pub fn push_ast_children(
    ctx: ExtCtx,
    cur: Term,
    n: CoreExpr,
    work: *std.ArrayList(Term),
) Err!void {
    assert(cur.node < ctx.node_count());
    assert(cur.env < ctx.cell_count());
    switch (n) {
        .op, .op_call => {},
        else => try push_term_kids(ctx, cur.node, cur.env, work),
    }
}

/// Verdict a `term_any` predicate returns for one expanded node.
pub const WalkVerdict = enum { hit, descend, stop };

pub const TermWalkOpts = struct {
    max_steps: u32,
    max_work: usize = std.math.maxInt(usize),
    skip_unexpandable: bool = false,
};

/// Early-exit worklist walk over `root`'s expanded terms (zero recursion).
pub fn term_any(
    ctx: ExtCtx,
    root: Term,
    comptime opts: TermWalkOpts,
    P: type,
    p: *P,
) Err!bool {
    assert(root.node < ctx.node_count());
    assert(root.env < ctx.cell_count());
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
            .descend => try push_term_kids(ctx, t.node, t.env, &work),
        }
    }
    assert(steps > 0);
    return false;
}

/// True when the term mentions a primed `state_var`; unexpandable terms are skipped.
pub const PrimeScan = struct {
    fn visit(
        _: *PrimeScan,
        ctx: ExtCtx,
        t: Term,
        n: CoreExpr,
        _: *std.ArrayList(Term),
    ) Err!WalkVerdict {
        assert(t.node < ctx.node_count());
        assert(t.env < ctx.cell_count());
        return if (n == .state_var and n.state_var.primed) .hit else .descend;
    }
};

/// CoreIR desugars `CASE` into nested `if_expr` + `trap`.
pub const BareCaseScan = struct {
    fn visit(
        _: *BareCaseScan,
        ctx: ExtCtx,
        t: Term,
        n: CoreExpr,
        _: *std.ArrayList(Term),
    ) Err!WalkVerdict {
        assert(t.node < ctx.node_count());
        assert(t.env < ctx.cell_count());
        return switch (n) {
            .trap => .hit,
            .op, .op_call => .stop,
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
        n: CoreExpr,
        work: *std.ArrayList(Term),
    ) Err!WalkVerdict {
        assert(t.node < ctx.node_count());
        assert(t.env < ctx.cell_count());
        switch (n) {
            .local_ref => |sym| {
                if (ctx.sym_info(sym).kind == .at_val) return .hit;
                const sb = s.c.lookup_sym_id(sym) orelse return .stop;
                if (sb.kind == .term_alias) try work.append(ctx.gpa, sb.kind.term_alias);
                return .stop;
            },
            else => return .descend,
        }
    }
};

/// True when the term can take a positive (non-`\A`) existential or a real disjunction on a
/// branch-selecting path (`/\`, `\/`, `=>` consequent, `IF` arms, `LET` body).
pub const PositiveExistsScan = struct {
    fn visit(
        _: *PositiveExistsScan,
        ctx: ExtCtx,
        t: Term,
        n: CoreExpr,
        work: *std.ArrayList(Term),
    ) Err!WalkVerdict {
        assert(t.node < ctx.node_count());
        assert(t.env < ctx.cell_count());
        switch (n) {
            .quant => |q| return if (q.is_forall) .stop else .hit,
            .op => |o| {
                switch (o.kind) {
                    .or_ => if (o.args.len > 1) return .hit,
                    .and_ => {},
                    .imp => {
                        if (o.args.len == 2) try work.append(ctx.gpa, t.with(o.args[1]));
                        return .stop;
                    },
                    else => return .stop,
                }
                for (o.args) |a| try work.append(ctx.gpa, t.with(a));
            },
            .if_expr => |ie| {
                try work.append(ctx.gpa, t.with(ie.then_br));
                try work.append(ctx.gpa, t.with(ie.else_br));
            },
            .let_bind => |lb| try work.append(ctx.gpa, t.with(lb.body)),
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

/// Resolves an unconfigured `TypeOK` definition in `model.defs` if desugared.
pub fn unconfigured_type_ok(ctx: ExtCtx) Err!?Term {
    assert(ctx.model.var_names.len == ctx.model.var_count);
    const name = ctx.strings.lookup("TypeOK") orelse return null;
    for (ctx.model.defs) |d| {
        if (d.name == name and d.params.len == 0 and !d.is_recursive) {
            return .{ .node = d.body, .env = 0 };
        }
    }
    return null;
}

pub fn scan_unconfigured_type_ok(ctx: ExtCtx, pool: *DomPool, vars: []VarLayoutInfo) Err!void {
    assert(vars.len == ctx.var_count());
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

/// Iterative CoreIR pre-check for bit-space `Init` filters.
pub fn init_filter_ast_ok(ctx: ExtCtx, tm: Term, covered_vars: u64) Err!bool {
    assert(tm.node < ctx.node_count());
    assert(tm.env < ctx.cell_count());
    const saved_cells = ctx.cells.items.len;
    defer ctx.cells.shrinkRetainingCapacity(saved_cells);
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
    assert(raw.node < ctx.node_count());
    assert(raw.env < ctx.cell_count());
    const rn = ctx.expr(raw);
    if (rn == .op_call) {
        for (rn.op_call.args) |a| try work.append(ctx.gpa, raw.with(a));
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

fn init_bind_sym(ctx: ExtCtx, env: u32, sym: SymId) Err!?u32 {
    assert(env < ctx.cell_count());
    assert(sym < ctx.model.ir.syms.len);
    return ctx.emit_cell(env, sym, .val, value.none, 0) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Bail => return null,
    };
}

fn init_filter_visit(
    ctx: ExtCtx,
    cur: Term,
    n: CoreExpr,
    covered: u64,
    work: *std.ArrayList(Term),
) Err!bool {
    assert(cur.node < ctx.node_count());
    assert(cur.env < ctx.cell_count());
    switch (n) {
        .bool_lit, .int_lit, .str_lit, .const_val, .trap => return true,
        .temporal_quant => return false,
        .state_var => |sv| return !sv.primed and sv.idx < 64 and
            (covered & (@as(u64, 1) << @intCast(sv.idx))) != 0,
        .local_ref => |sym| {
            const si = ctx.sym_info(sym);
            if (si.kind == .at_val) return true;
            const ci = ctx.lookup_local(cur, sym) orelse return false;
            return ctx.cells.items[ci].kind == .val;
        },
        .op_call => return false,
        .builtin_call => |bc| {
            for (bc.args) |a| try work.append(ctx.gpa, cur.with(a));
            return true;
        },
        .op => |o| {
            for (o.args) |a| try work.append(ctx.gpa, cur.with(a));
            return true;
        },
        .quant => |q| return init_push_bound(ctx, cur, q.bound, q.body, work),
        .choose => |ch| return init_push_bound(ctx, cur, ch.bound, ch.body, work),
        .set_filter => |sf| return init_push_bound(ctx, cur, sf.bound, sf.pred, work),
        .set_map => |sm| return init_push_bound(ctx, cur, sm.bound, sm.elem, work),
        .fcn_def => |fd| {
            if (fd.set_expr == none) return false;
            try work.append(ctx.gpa, cur.with(fd.set_expr));
            var env = (try init_bind_sym(ctx, cur.env, fd.sym)) orelse return false;
            if (fd.rec_sym != none) {
                env = (try init_bind_sym(ctx, env, fd.rec_sym)) orelse return false;
            }
            try work.append(ctx.gpa, .{ .node = fd.body, .env = env });
            return true;
        },
        .let_bind => |lb| {
            try work.append(ctx.gpa, cur.with(lb.val));
            const env = (try init_bind_sym(ctx, cur.env, lb.sym)) orelse return false;
            try work.append(ctx.gpa, .{ .node = lb.body, .env = env });
            return true;
        },
        .lambda => |lm| {
            var env = cur.env;
            for (lm.syms) |s| env = (try init_bind_sym(ctx, env, s)) orelse return false;
            try work.append(ctx.gpa, .{ .node = lm.body, .env = env });
            return true;
        },
        .except_one => |es| {
            try work.append(ctx.gpa, cur.with(es.base));
            if (!es.is_field) try work.append(ctx.gpa, cur.with(es.key_or_field));
            const env = (try init_bind_sym(ctx, cur.env, es.val_sym)) orelse return false;
            try work.append(ctx.gpa, .{ .node = es.val_expr, .env = env });
            return true;
        },
        else => {
            try push_term_kids(ctx, cur.node, cur.env, work);
            return true;
        },
    }
}

fn init_push_bound(
    ctx: ExtCtx,
    cur: Term,
    bound: lower_types.CoreBound,
    body: ExprId,
    work: *std.ArrayList(Term),
) Err!bool {
    assert(cur.env < ctx.cell_count());
    assert(body < ctx.node_count());
    if (bound.set_node == none) return false;
    try work.append(ctx.gpa, cur.with(bound.set_node));
    const env = (try init_bind_sym(ctx, cur.env, bound.sym)) orelse return false;
    try work.append(ctx.gpa, .{ .node = body, .env = env });
    return true;
}

test "gpu_lower_static: exceeding 8192-node AST check limit fails closed" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;
    const core_desugar = @import("core_desugar.zig");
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
    var model = try core_desugar.desugar_model(gpa, &loaded.env);
    defer model.deinit(gpa);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var ctx = try ExtCtx.init(
        arena.allocator(),
        arena.allocator(),
        &model,
        loaded.env.strings,
        &.{},
    );
    defer ctx.deinit(arena.allocator());
    var diag: LowerDiag = .{};
    try testing.expect(!try static_ast_eligible(ctx, &diag));
    try testing.expect(std.mem.indexOf(u8, diag.reason, "8192") != null);
}
