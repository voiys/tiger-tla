//! Triple-oracle tests: `eval(AST) == eval(CoreIR) == eval(OptCore)` with
//! `verify_may_error = true`, `verify_invariants()`, and `env.cells` immutability.
//!
//! ZERO direct `@import("ast.zig")`! Reuses `core_eval_test.Harness` and proves every `core_opt`
//! Pass 1-5 rewrite fires (`OptStats` counters > 0) while preserving exact value/error semantics.

const std = @import("std");
const assert = std.debug.assert;
const core_eval = @import("core_eval.zig");
const core_eval_test = @import("core_eval_test.zig");
const core_ir = @import("core_ir.zig");
const core_opt = @import("core_opt.zig");
const value = @import("value.zig");

const testing = std.testing;
const ValueId = value.ValueId;

const TripleCtx = struct {
    base: core_eval_test.Harness,
    opt: core_ir.CoreModel,
    opt_pool: value.ValuePool,
    stats: core_opt.OptStats,

    fn init_in_place(
        self: *TripleCtx,
        name: []const u8,
        spec: []const u8,
        cfg_text: []const u8,
        budget: core_opt.OptBudget,
    ) !void {
        const gpa = testing.allocator;
        try self.base.init_spec(name, spec, cfg_text, &.{});
        errdefer self.base.deinit();
        try self.opt_pool.init_in_place(gpa, &self.base.strings);
        errdefer self.opt_pool.deinit();
        var b = budget;
        if (b.io == null) b.io = testing.io;
        const frozen_before = self.base.env.cells.items.len;
        var res = try core_opt.optimize(gpa, &self.base.model, &self.opt_pool, b);
        errdefer res.model.deinit(gpa);
        res.model.verify_invariants();
        try testing.expectEqual(frozen_before, self.base.env.cells.items.len);
        try testing.expectEqual(self.base.env.cells_frozen, self.base.env.cells.items.len);
        self.opt = res.model;
        self.stats = res.stats;
    }

    fn deinit(self: *TripleCtx) void {
        assert(self.base.has_model);
        assert(self.base.env.frozen);
        self.opt.deinit(testing.allocator);
        self.opt_pool.deinit();
        self.base.deinit();
    }

    fn find_opt_group(
        self: *const TripleCtx,
        kind: core_ir.PinsKind,
        nm: []const u8,
    ) ?core_ir.PinsGroup {
        assert(self.base.has_model);
        assert(nm.len > 0);
        for (self.opt.groups) |g| {
            if (g.kind == kind and std.mem.eql(u8, self.base.strings.get(g.name), nm)) return g;
        }
        return null;
    }

    fn check_all_invs(self: *TripleCtx, cur: []const ValueId) !void {
        assert(self.base.has_model);
        assert(self.base.env.frozen);
        for (self.base.env.invariants.items) |p| {
            const nm = self.base.strings.get(p.name);
            const raw_r = try self.base.check_group_eq(.invariant, nm, p, cur, null);
            const g_opt = self.find_opt_group(.invariant, nm) orelse return error.MissingOptGroup;
            const opt_r = try core_eval.eval_expr(
                testing.allocator,
                &self.opt,
                &self.base.core_pool,
                &self.base.core_ctx,
                g_opt.root,
                cur,
                null,
                .{ .verify_may_error = true },
            );
            try self.expect_eq_outcome(nm, raw_r, opt_r);
        }
    }

    fn expect_eq_outcome(
        self: *TripleCtx,
        nm: []const u8,
        raw_r: core_eval.EvalOutcome,
        opt_r: core_eval.EvalOutcome,
    ) !void {
        assert(nm.len > 0);
        assert(self.base.has_model);
        if (raw_r == .ok) {
            if (opt_r != .ok) {
                std.debug.print("raw ok, opt err={s} on {s}\n", .{ @tagName(opt_r.err), nm });
                return error.TestUnexpectedResult;
            }
            var rbuf: std.ArrayList(u8) = .empty;
            defer rbuf.deinit(testing.allocator);
            var obuf: std.ArrayList(u8) = .empty;
            defer obuf.deinit(testing.allocator);
            try self.base.core_pool.format_value(raw_r.ok, &rbuf);
            try self.base.core_pool.format_value(opt_r.ok, &obuf);
            try testing.expectEqualStrings(rbuf.items, obuf.items);
        } else if (opt_r == .ok) {
            std.debug.print("raw err={s}, opt ok on {s}\n", .{ @tagName(raw_r.err), nm });
            return error.TestUnexpectedResult;
        }
    }
};

fn run_triple(
    t: *TripleCtx,
    name: []const u8,
    spec: []const u8,
    cfg_text: []const u8,
    cur_int: i64,
    budget: core_opt.OptBudget,
) !void {
    try t.init_in_place(name, spec, cfg_text, budget);
    errdefer t.deinit();
    const cur = [_]ValueId{try t.base.env.pool.mk_int(cur_int)};
    try t.check_all_invs(&cur);
}

test "core_opt pass 1: recursive Sum canonicalizes to sum_fold with triple parity" {
    const spec =
        \\---- MODULE SumOpt ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\RECURSIVE Sum(_, _)
        \\Sum(f, S) == IF S = {} THEN 0
        \\             ELSE LET e == CHOOSE y \in S : TRUE
        \\                  IN f[e] + Sum(f, S \ {e})
        \\Init == x = 0
        \\Next == x' = x
        \\SumEmpty == Sum([k \in 1..3 |-> k * 10], {}) = 0
        \\SumFull == Sum([k \in 1..3 |-> k * 10], {1, 2, 3}) = 60
        \\SumErr == Sum([k \in 1..2 |-> k], {1, 2, 3}) = 0
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT SumEmpty SumFull SumErr\n";
    var t: TripleCtx = undefined;
    try run_triple(&t, "SumOpt", spec, cfg, 0, .{});
    defer t.deinit();
    try testing.expect(t.stats.sum_folds > 0);
}

test "core_opt pass 1: set_filter empty and in_set_filter preserve errors" {
    const spec =
        \\---- MODULE FilterOpt ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 2
        \\Next == x' = x
        \\FiltEmpty == ({y \in 1..3 : y > 10} = {}) = TRUE
        \\FiltNonEmpty == ({y \in 1..3 : y = 2} # {}) = TRUE
        \\InFiltOk == (x \in {y \in 1..5 : y > 1}) = TRUE
        \\InFiltGuard == (10 \in {y \in 1..3 : (1 \div (y - 10) = 0)}) = FALSE
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT FiltEmpty FiltNonEmpty InFiltOk InFiltGuard\n";
    var t: TripleCtx = undefined;
    try run_triple(&t, "FilterOpt", spec, cfg, 2, .{});
    defer t.deinit();
    try testing.expect(t.stats.folded > 0);
}

test "core_opt pass 2: LET/op inlining, dead LET barrier, and tuple_proj" {
    const spec =
        \\---- MODULE InlineOpt ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Double(a) == a + a
        \\Init == x = 3
        \\Next == x' = x
        \\LetInline == (LET t == x + 1 IN t * 2) = 8
        \\DeadPure == (LET unused == 1 + 2 IN x) = 3
        \\DeadErr == (LET bad == 1 \div 0 IN x) = 3
        \\SmallOp == Double(x) = 6
        \\TupPure == (<<x, 10>>[1]) = 3
        \\TupErr == (<<x, 1 \div 0>>[1]) = 3
        \\====
    ;
    const cfg =
        "INIT Init\nNEXT Next\nINVARIANT LetInline DeadPure DeadErr SmallOp TupPure TupErr\n";
    var t: TripleCtx = undefined;
    try run_triple(&t, "InlineOpt", spec, cfg, 3, .{});
    defer t.deinit();
    try testing.expect(t.stats.inlined > 0);
    try testing.expect(t.find_opt_group(.invariant, "DeadErr").?.may_error);
}

test "core_opt pass 3: constant folding preserves div0 and overflow" {
    const spec =
        \\---- MODULE FoldOpt ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 1
        \\Next == x' = x
        \\Arith == ((2 + 3) * 4 - 5) = 15 /\ (7 \div 2 = 3) /\ (7 % 3 = 1) /\ (2 ^ 5 = 32)
        \\BoolId == (TRUE /\ (x = 1)) /\ (FALSE => (1 \div 0 = 0))
        \\  /\ (IF TRUE THEN x = 1 ELSE FALSE)
        \\InSet == (3 \in 1..5) /\ (9 \notin {1, 2, 3})
        \\DivZero == (1 \div 0 = 0)
        \\Ovf == (2147483647 + 1) = 0
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Arith BoolId InSet DivZero Ovf\n";
    var t: TripleCtx = undefined;
    try run_triple(&t, "FoldOpt", spec, cfg, 1, .{});
    defer t.deinit();
    try testing.expect(t.stats.folded > 0);
}

test "core_opt pass 4: DomId totality on lexical/ctor exprs and TypeOK violation" {
    const spec =
        \\---- MODULE DomOpt ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\TypeOK == x \in 1..3
        \\Init == x = 2
        \\Next == x' = x
        \\RecTotal == (LET y == 2 IN [a |-> y, b |-> 2].a >= 1)
        \\FcnTotal == (LET y == 2 IN [k \in 1..3 |-> k + 1][y] >= 2)
        \\DivTotal == (LET y == 2 IN (10 \div y) >= 1)
        \\GuardInv == (x # 0) /\ (10 \div x >= 1)
        \\NonContig == (x = 2) /\ ([k \in {1, 3} |-> k][2] = 0)
        \\SetOfSets == (x = 2) /\ ([S \in {{1}} |-> 0][{999}] = 0)
        \\BadRecSet == (x = 2) /\ ([a : 1] = {})
        \\MinDiv == (x = 2) /\ ((-2147483647 - 1) \div (-1) = 0)
        \\====
    ;
    const cfg =
        "INIT Init\nNEXT Next\n" ++
        "INVARIANT TypeOK RecTotal FcnTotal DivTotal GuardInv " ++
        "NonContig SetOfSets BadRecSet MinDiv\n";
    var t: TripleCtx = undefined;
    try run_triple(&t, "DomOpt", spec, cfg, 2, .{});
    defer t.deinit();
    try testing.expect(!t.find_opt_group(.invariant, "RecTotal").?.may_error);
    try testing.expect(!t.find_opt_group(.invariant, "FcnTotal").?.may_error);
    try testing.expect(!t.find_opt_group(.invariant, "DivTotal").?.may_error);
    try testing.expect(t.find_opt_group(.invariant, "GuardInv").?.may_error);
    try testing.expect(t.find_opt_group(.invariant, "NonContig").?.may_error);
    try testing.expect(t.find_opt_group(.invariant, "SetOfSets").?.may_error);
    try testing.expect(t.find_opt_group(.invariant, "BadRecSet").?.may_error);
    try testing.expect(t.find_opt_group(.invariant, "MinDiv").?.may_error);
    // Violating state x = 0 must evaluate GuardInv to FALSE cleanly (not div_zero or soundness err)
    const bad_cur = [_]ValueId{try t.base.env.pool.mk_int(0)};
    const g_guard = t.find_opt_group(.invariant, "GuardInv").?;
    const r_bad = try core_eval.eval_expr(
        testing.allocator,
        &t.opt,
        &t.base.core_pool,
        &t.base.core_ctx,
        g_guard.root,
        &bad_cur,
        null,
        .{ .verify_may_error = true },
    );
    try testing.expect(r_bad == .ok);
    try testing.expect(!t.base.core_pool.bool_of(r_bad.ok));
}

test "core_opt pass 5: pushdown, barriers, one-point, CSE, and budget" {
    const spec =
        \\---- MODULE Pass5Opt ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\TypeOK == x \in 0..5
        \\Init == x = 0
        \\Next == x' = x
        \\PushEx == (\E b \in 0..2 : \E a \in 1..3 : (b = 0 /\ a > 1)) = TRUE
        \\PushAllEmpty == (\A a \in {} : (x = 99 /\ a > 1)) = TRUE
        \\OnePtEx == (\E a \in 1..5 : a = 3 /\ a + x = 3) = TRUE
        \\OnePtAll == (\A a \in 1..5 : (a = 3) => (a + x = 3)) = TRUE
        \\GuardBarrier == (x # 0 /\ (10 \div x > 1)) = FALSE
        \\CseSame == (LET b == 1 IN ((b + 1) + (b + 1) = 4)) = TRUE
        \\OrderPure == (\A b \in 0..2 : (b > -1 /\ b = 0 /\ b < 10)) = FALSE
        \\====
    ;
    const cfg =
        "INIT Init\nNEXT Next\n" ++
        "INVARIANT TypeOK PushEx PushAllEmpty OnePtEx OnePtAll GuardBarrier CseSame OrderPure\n";
    var t: TripleCtx = undefined;
    try run_triple(&t, "Pass5Opt", spec, cfg, 0, .{});
    defer t.deinit();
    std.debug.print(
        "Pass5Opt stats: rounds={d} steps={d} ns={d} fold={d} inl={d} hst={d} 1pt={d} cse={d}\n",
        .{
            t.stats.rounds,  t.stats.steps,   t.stats.elapsed_ns, t.stats.folded,
            t.stats.inlined, t.stats.hoisted, t.stats.one_point,  t.stats.cse,
        },
    );
    try testing.expect(t.stats.hoisted > 0);
    try testing.expect(t.stats.one_point > 0);
    try testing.expect(t.find_opt_group(.invariant, "GuardBarrier").?.may_error);
    // Verify tdom ordering moved `b = 0` before weak range comparisons `b > -1` / `b < 10`.
    const g_ord = t.find_opt_group(.invariant, "OrderPure").?;
    const ord_lhs = t.opt.ir.ids_slice(t.opt.ir.b[g_ord.root], t.opt.ir.c[g_ord.root])[0];
    const ord_body = if (t.opt.ir.tags[ord_lhs] == .quant_all)
        t.opt.ir.c[ord_lhs]
    else
        ord_lhs;
    try testing.expectEqual(core_ir.CoreOp.and_, t.opt.ir.op_of(ord_body));
    const first_conj = t.opt.ir.ids_slice(t.opt.ir.b[ord_body], t.opt.ir.c[ord_body])[0];
    try testing.expectEqual(core_ir.CoreOp.eq, t.opt.ir.op_of(first_conj));
    // P0 #7: verify wide (> 64 child) expression does not drop free symbol references.
    const cur_z = [_]ValueId{try t.base.env.pool.mk_int(0)};
    var wspec: std.ArrayList(u8) = .empty;
    defer wspec.deinit(testing.allocator);
    try wspec.appendSlice(testing.allocator, "---- MODULE WideSym ----\nVARIABLE x\n");
    try wspec.appendSlice(testing.allocator, "Init == x = 0\nNext == x' = x\n");
    try wspec.appendSlice(testing.allocator, "Wide == \\E a \\in {1, 2} : (a = 1");
    for (0..70) |_| try wspec.appendSlice(testing.allocator, " /\\ (x = 0)");
    try wspec.appendSlice(testing.allocator, " /\\ (a = 1))\n====\n");
    var tw: TripleCtx = undefined;
    try tw.init_in_place("WideSym", wspec.items, "INIT Init\nNEXT Next\nINVARIANT Wide\n", .{});
    defer tw.deinit();
    try tw.check_all_invs(&cur_z);
    // Verify `x # 0` stayed before partial `10 \div x > 1`.
    const g_gb = t.find_opt_group(.invariant, "GuardBarrier").?;
    const gb_lhs = t.opt.ir.ids_slice(t.opt.ir.b[g_gb.root], t.opt.ir.c[g_gb.root])[0];
    const gb_args = t.opt.ir.ids_slice(t.opt.ir.b[gb_lhs], t.opt.ir.c[gb_lhs]);
    try testing.expectEqual(core_ir.CoreOp.ne, t.opt.ir.op_of(gb_args[0]));
    var t_lim: TripleCtx = undefined;
    try run_triple(&t_lim, "Pass5Opt", spec, cfg, 0, .{ .max_steps = 1, .max_rounds = 1 });
    defer t_lim.deinit();
    try testing.expect(t_lim.stats.elapsed_ns < 50_000_000);
}

test "core_opt audit A-T435: hygiene, non-bool, pushdown, one-point, sum" {
    const spec =
        \\---- MODULE AuditOpt ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\F(a, b) == a + b
        \\G(D) == \A y \in D : (10 \div y > 0)
        \\RECURSIVE Sum(_, _)
        \\Sum(f, S) == IF S = {} THEN 0
        \\             ELSE LET e == CHOOSE y \in S : TRUE
        \\                  IN f[e] + Sum(f, S \ {e})
        \\Init == x = 0
        \\Next == x' = x
        \\NestedF == F(1, F(10 \div x, 2)) = 8
        \\DupBinder == G({0}) /\ G(1..3)
        \\BadAndFalse == (x >= 0) /\ (42 /\ FALSE)
        \\BadAndTrue == (x >= 0) /\ (42 /\ TRUE)
        \\BadImpL == (x >= 0) /\ (TRUE => 42)
        \\BadImpR == (x >= 0) /\ (42 => TRUE)
        \\ExEmptyHoist == (\E a \in {} : (x = 0 /\ x < 5)) = FALSE
        \\AllEmptyHoist == (\A a \in {} : (FALSE \/ FALSE)) = TRUE
        \\ExErrBarrier == \E a \in {1, 2} : ((1 \div 0 = 0) /\ (x = 99))
        \\ExNonSetDom == \E a \in 42 : (x = 99 /\ a > 0)
        \\OrdNonBool == (x = 99) /\ 42
        \\OnePtNonBool == \E a \in {1, 2} : (42 /\ a = 99)
        \\SwapNonSet == (x >= 0) /\ (\A a \in 42 : \A b \in {} : TRUE)
        \\SumRtl == (x >= 0) /\
        \\  (Sum(<<2147483647, 2147483647, -2147483647 - 1>>, {1, 2, 3}) = 2147483646)
        \\====
    ;
    const cfg =
        "INIT Init\nNEXT Next\n" ++
        "INVARIANT NestedF DupBinder " ++
        "BadAndFalse BadAndTrue BadImpL BadImpR " ++
        "ExEmptyHoist AllEmptyHoist ExErrBarrier ExNonSetDom " ++
        "OrdNonBool OnePtNonBool SwapNonSet SumRtl\n";
    var t: TripleCtx = undefined;
    try run_triple(&t, "AuditOpt", spec, cfg, 2, .{});
    defer t.deinit();
    // Re-check at x = 0 where NestedF errs, ExEmptyHoist is FALSE, ExErrBarrier/OrdNonBool differ
    const cur0 = [_]ValueId{try t.base.env.pool.mk_int(0)};
    try t.check_all_invs(&cur0);
    // Also verify P0 #5: raw and optimized core_eval both error on eager set_filter predicates.
    const filter_spec =
        \\---- MODULE AuditInFilt ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = x
        \\InFiltNonBool == (x >= 0) /\ (10 \in {y \in 1..3 : 42})
        \\InFiltErr == (x >= 0) /\ (10 \in {y \in 1..3 : (1 \div (y - 2) = 0)})
        \\====
    ;
    const filter_cfg = "INIT Init\nNEXT Next\nINVARIANT InFiltNonBool InFiltErr\n";
    var tf: TripleCtx = undefined;
    try tf.init_in_place("AuditInFilt", filter_spec, filter_cfg, .{});
    defer tf.deinit();
    for ([_][]const u8{ "InFiltNonBool", "InFiltErr" }) |nm| {
        const gr = tf.base.find_group(.invariant, nm).?;
        const go = tf.find_opt_group(.invariant, nm).?;
        const rr = try core_eval.eval_expr(
            testing.allocator,
            &tf.base.model,
            &tf.base.core_pool,
            &tf.base.core_ctx,
            gr.root,
            &cur0,
            null,
            .{ .verify_may_error = true },
        );
        const ro = try core_eval.eval_expr(
            testing.allocator,
            &tf.opt,
            &tf.base.core_pool,
            &tf.base.core_ctx,
            go.root,
            &cur0,
            null,
            .{ .verify_may_error = true },
        );
        try testing.expect(rr == .err);
        try testing.expect(ro == .err);
    }
}

test "core_opt audit A-T435: 65 invariants and OOM cleanup" {
    var spec: std.ArrayList(u8) = .empty;
    defer spec.deinit(testing.allocator);
    var cfg: std.ArrayList(u8) = .empty;
    defer cfg.deinit(testing.allocator);
    try spec.appendSlice(testing.allocator, "---- MODULE ManyInvs ----\nVARIABLE x\n");
    try spec.appendSlice(testing.allocator, "Init == x = 0\nNext == x' = x\n");
    try cfg.appendSlice(testing.allocator, "INIT Init\nNEXT Next\n");
    for (0..65) |i| {
        var line: [64]u8 = undefined;
        const s = try std.fmt.bufPrint(&line, "Inv{d} == x = {d}\n", .{ i, i });
        try spec.appendSlice(testing.allocator, s);
        const c = try std.fmt.bufPrint(&line, "INVARIANT Inv{d}\n", .{i});
        try cfg.appendSlice(testing.allocator, c);
    }
    try spec.appendSlice(testing.allocator, "====\n");
    var t: TripleCtx = undefined;
    try run_triple(&t, "ManyInvs", spec.items, cfg.items, 0, .{});
    defer t.deinit();
    var failing = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 2 });
    var opt_pool: value.ValuePool = undefined;
    try opt_pool.init_in_place(testing.allocator, &t.base.strings);
    defer opt_pool.deinit();
    const oom_res = core_opt.optimize(failing.allocator(), &t.base.model, &opt_pool, .{});
    if (oom_res) |r| {
        var m = r.model;
        m.deinit(failing.allocator());
    } else |e| {
        try testing.expectEqual(error.OutOfMemory, e);
    }
}

test "core_opt: multi-spec corpus triple parity and timing" {
    const Case = struct { name: []const u8, spec: []const u8, cfg: []const u8, x: i64 };
    const cases = [_]Case{
        .{
            .name = "CorpusCounter",
            .spec =
            \\---- MODULE CorpusCounter ----
            \\EXTENDS Integers
            \\VARIABLE x
            \\TypeOK == x \in 0..10
            \\Init == x = 0
            \\Next == x' = (x + 1) % 10
            \\Inv == (x >= 0 /\ x <= 10) /\ (LET y == x + 1 IN y + y = 2 * (x + 1))
            \\====
            ,
            .cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK Inv\n",
            .x = 4,
        },
        .{
            .name = "CorpusRec",
            .spec =
            \\---- MODULE CorpusRec ----
            \\EXTENDS Integers
            \\VARIABLE x
            \\TypeOK == x \in 1..4
            \\Init == x = 1
            \\Next == x' = x
            \\Inv == ([a |-> x, b |-> x + 1].a = x) /\ ([k \in 1..4 |-> k * 2][x] = x + x)
            \\====
            ,
            .cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK Inv\n",
            .x = 3,
        },
        .{
            .name = "CorpusQuant",
            .spec =
            \\---- MODULE CorpusQuant ----
            \\EXTENDS Integers
            \\VARIABLE x
            \\TypeOK == x \in 0..3
            \\Init == x = 0
            \\Next == x' = x
            \\Inv == (\E i \in 0..3 : i = x /\ i >= 0) /\ (\A j \in 1..3 : j > 0)
            \\====
            ,
            .cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK Inv\n",
            .x = 2,
        },
    };
    for (cases) |c| {
        var t: TripleCtx = undefined;
        try run_triple(&t, c.name, c.spec, c.cfg, c.x, .{});
        defer t.deinit();
        std.debug.print("{s}: ns={d} steps={d} fold={d} inl={d} hst={d} 1pt={d} cse={d}\n", .{
            c.name,          t.stats.elapsed_ns, t.stats.steps,     t.stats.folded,
            t.stats.inlined, t.stats.hoisted,    t.stats.one_point, t.stats.cse,
        });
    }
}

test "core_opt audit A-T435-r2: 5-def PINS chain, big int_lit, copy_mask, compact OOM" {
    const spec =
        \\---- MODULE AuditR2Opt ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\D3(v) == x' = x + v
        \\D2(v) == D3(v)
        \\D1(v) == D2(v)
        \\D0(v) == D1(v)
        \\Act == D0(1)
        \\Neg(p) == ~p
        \\NegCopy == Neg(x' = x)
        \\LetCopy == LET eq == (x' = x) IN ~eq
        \\InvX == x >= 0
        \\====
    ;
    const cfg = "INIT Init\nNEXT Act\nINVARIANT InvX\nACTION_CONSTRAINT NegCopy LetCopy\n";
    var h: core_eval_test.Harness = undefined;
    try h.init_spec("AuditR2Opt", spec, cfg, &.{});
    defer h.deinit();
    const lookup = struct {
        fn get(
            hh: *const core_eval_test.Harness,
            k: core_ir.PinsKind,
            nm: []const u8,
        ) ?core_ir.PinsGroup {
            for (hh.model.groups) |g| {
                if (g.kind == k and std.mem.eql(u8, hh.strings.get(g.name), nm)) return g;
            }
            return null;
        }
    }.get;
    var act_opt: ?core_ir.PinsGroup = null;
    var act_count: usize = 0;
    for (h.model.groups) |g| {
        if (g.kind == .action) {
            act_opt = g;
            act_count += 1;
        }
    }
    try testing.expectEqual(@as(usize, 1), act_count);
    const act = act_opt.?;
    try testing.expectEqual(@as(u64, 1), act.write_nxt);
    try testing.expectEqual(@as(u64, 1), act.read_cur);
    try testing.expectEqual(@as(u64, 1), h.model.action_dirty_inv[0]);
    const neg_cp = lookup(&h, .action_constraint, "NegCopy") orelse return error.MissingNegCopy;
    try testing.expectEqual(@as(u64, 0), neg_cp.copy_mask);
    const let_cp = lookup(&h, .action_constraint, "LetCopy") orelse return error.MissingLetCopy;
    try testing.expectEqual(@as(u64, 0), let_cp.copy_mask);
    // Out-of-range .int_lit must stay may_error = true and not fold to FALSE in core_opt.
    var b = try core_ir.CoreIrBuilder.init(testing.allocator);
    defer b.deinit(testing.allocator);
    const big = try b.emit_int(testing.allocator, 3_000_000_000, .{});
    const zero = try b.emit_int(testing.allocator, 0, .{});
    const eq = try b.emit_op(testing.allocator, .eq, &.{ big, zero }, .{});
    var bm: core_ir.CoreModel = .{
        .ir = try b.finalize(testing.allocator),
        .groups = try testing.allocator.dupe(core_ir.PinsGroup, &.{.{
            .id = 0,
            .kind = .invariant,
            .name = try h.env.strings.intern(testing.allocator, "BigEq"),
            .root = eq,
        }}),
    };
    defer bm.deinit(testing.allocator);
    var opool: value.ValuePool = undefined;
    try opool.init_in_place(testing.allocator, h.env.strings);
    defer opool.deinit();
    var opt_r = try core_opt.optimize(testing.allocator, &bm, &opool, .{});
    defer opt_r.model.deinit(testing.allocator);
    const root = opt_r.model.groups[0].root;
    try testing.expect(opt_r.model.ir.meta[root].flags.may_error);
    try testing.expect(opt_r.model.ir.tags[root] != .bool_lit);
    // Exercise CompactBuf / optimize under FailingAllocator OOM sweep.
    for (0..40) |fi| {
        var failing = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = fi });
        var fp: value.ValuePool = undefined;
        try fp.init_in_place(testing.allocator, h.env.strings);
        defer fp.deinit();
        const res = core_opt.optimize(failing.allocator(), &h.model, &fp, .{});
        if (res) |ok| {
            var m = ok.model;
            m.deinit(failing.allocator());
        } else |e| try testing.expectEqual(error.OutOfMemory, e);
    }
}

test "T1675: core_opt field_get(record/if_expr) and scalar_replace preserve errors" {
    const spec =
        \\---- MODULE T1675CoreOpt ----
        \\EXTENDS Integers, Sequences
        \\VARIABLE x
        \\ArrSlice(a, s, e) == [elems |-> SubSeq(a.elems, s + 1, e)]
        \\ArrCat(a, b) == [elems |-> a.elems \o b.elems]
        \\Init == x = 0
        \\Next == x' = 1 - x
        \\InvFold == ([a |-> x + 1, b |-> 2]).a = x + 1
        \\InvDropErr == ([a |-> x + 1, b |-> 1 \div 0]).a = x + 1
        \\InvIfRec == (IF x = 0 THEN [elems |-> <<1, 2>>] ELSE [elems |-> <<3>>]).elems[1] >= 1
        \\InvIfErr == (IF x = 0 THEN [elems |-> <<1>>] ELSE [other |-> 2]).elems[1] = 1
        \\InvCat ==
        \\  LET r == [elems |-> <<1, 2>>]
        \\      c == ArrCat(ArrSlice(r, 0, 1), ArrSlice(r, 1, 2))
        \\  IN Len(c.elems) = 2 /\ c.elems[2] = 2
        \\====
    ;
    const cfg =
        \\INIT Init
        \\NEXT Next
        \\INVARIANT InvFold InvDropErr InvIfRec InvIfErr InvCat
    ;
    var t0: TripleCtx = undefined;
    try run_triple(&t0, "T1675CoreOpt", spec, cfg, 0, .{});
    defer t0.deinit();
    try testing.expect(t0.stats.inlined > 0);
    var t1: TripleCtx = undefined;
    try run_triple(&t1, "T1675CoreOpt", spec, cfg, 1, .{});
    defer t1.deinit();
}
