//! End-to-end pipeline regression tests for corpus105 and corpus109 specs.
const std = @import("std");
const assert = std.debug.assert;
const testing = std.testing;
const core_tests = @import("pipeline_core_tests.zig");
const pipeline = @import("pipeline.zig");
const test_support = @import("test_support.zig");
const types = @import("types.zig");

const Allocator = std.mem.Allocator;
const check_file = pipeline.check_file;
const check_buffers = pipeline.check_buffers;
const check_text = core_tests.check_text;
const expect_text_exit = core_tests.expect_text_exit;

fn t004_spec(comptime name: []const u8, comptime next_body: []const u8) []const u8 {
    assert(name.len > 0);
    assert(next_body.len > 0);
    return "---- MODULE " ++ name ++ " ----\n" ++
        "EXTENDS Integers, Sequences\n" ++
        "VARIABLES x, y\n" ++
        "RECURSIVE Sorted(_)\n" ++
        "Sorted(s) == Len(s) <= 1 \\/ (s[1] <= s[2] /\\ Sorted(Tail(s)))\n" ++
        "Init == x = 0 /\\ y = 0\n" ++
        "Next == " ++ next_body ++ "\n" ++
        "====\n";
}

pub fn expect_fuzztla_status(
    gpa: Allocator,
    io: std.Io,
    tla: []const u8,
    cfg: []const u8,
    want: types.CheckStatus,
) !void {
    assert(tla.len > 0);
    assert(cfg.len > 0);
    var r = check_buffers(gpa, io, tla, cfg, .{ .workers = 1, .check_deadlock = false });
    defer r.deinit(gpa);
    try testing.expectEqual(want, r.status);
}

test "corpus105: ttla-002, ttla-003, ttla-004, ttla-005 regressions" {
    const gpa = testing.allocator;
    const io = testing.io;
    // ttla-002: R == INSTANCE RecursionTLC with LET x shadowing VARIABLE x exits 12 / 13.
    var tio = test_support.TmpIo.init(testing.allocator);
    defer tio.deinit();
    try tio.write_file("RecursionTLC.tla",
        \\---- MODULE RecursionTLC ----
        \\EXTENDS Integers
        \\Any(S) == CHOOSE x \in S : TRUE
        \\RECURSIVE SetSum(_)
        \\SetSum(S) == IF S = {} THEN 0 ELSE LET x == Any(S) IN x + SetSum(S \ {x})
        \\====
    );
    try tio.write_file("FoldInst.tla",
        \\---- MODULE FoldInst ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\R == INSTANCE RecursionTLC
        \\Init == x \in BOOLEAN
        \\Next == UNCHANGED x
        \\Inv == R!SetSum({1}) = 5
        \\====
    );
    try tio.write_file(
        "FoldInst.cfg",
        "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
    );
    const sp = try tio.join(gpa, "FoldInst.tla");
    defer gpa.free(sp);
    const cp = try tio.join(gpa, "FoldInst.cfg");
    defer gpa.free(cp);
    var r002 = check_file(gpa, io, sp, cp, .{ .workers = 1, .check_deadlock = false });
    defer r002.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, r002.status);

    // ttla-003: ApaFoldSeqLeft / ApaFoldSet returning filter over <<acc>>[1].
    const t003 =
        \\---- MODULE T003 ----
        \\EXTENDS Integers, Apalache
        \\VARIABLE x
        \\L(acc, e) == { f \in <<acc>>[1] : TRUE }
        \\Init == x = ApaFoldSeqLeft(L, {1}, <<1, 2>>)
        \\Next == UNCHANGED x
        \\Inv == ApaFoldSeqLeft(L, {1}, <<1, 2>>) = {1} /\ ApaFoldSet(L, {1}, {1, 2}) = {1}
        \\====
    ;
    try expect_fuzztla_status(gpa, io, t003, "INIT Init\nNEXT Next\nINVARIANT Inv\n", .ok);

    // ttla-004: RECURSIVE disjunction in action evaluates every disjunct while vars unassigned.
    const t004_a = comptime t004_spec(
        "T004A",
        "x < 2 /\\ Sorted(<<1>>) /\\ x' = x + 1 /\\ y' = y",
    );
    try expect_fuzztla_status(gpa, io, t004_a, "INIT Init\nNEXT Next\n", .runtime_error);
    const t004_b = comptime t004_spec(
        "T004B",
        "x < 2 /\\ x' = x + 1 /\\ y' = y /\\ Sorted(<<1>>)",
    );
    try expect_fuzztla_status(gpa, io, t004_b, "INIT Init\nNEXT Next\n", .ok);

    // ttla-005: property state predicates evaluated on initial state before invariants.
    const t005_head =
        \\---- MODULE T005 ----
        \\EXTENDS Integers, Sequences
        \\VARIABLE x
        \\Init == x \in {0, 10}
        \\Next == x < 3 /\ x' = x + 1
        \\Spec == Init /\ [][Next]_x
        \\P == <<1>>[x] = 1
        \\
    ;
    const t005_cfg = "SPECIFICATION Spec\nINVARIANT Inv\nPROPERTY Prop\n";
    try expect_fuzztla_status(
        gpa,
        io,
        t005_head ++ "Inv == x # 1\nProp == <>(P ~> FALSE)\n====\n",
        t005_cfg,
        .runtime_error,
    );
    try expect_fuzztla_status(
        gpa,
        io,
        t005_head ++ "Inv == TRUE\nProp == <>FALSE ~> []P\n====\n",
        t005_cfg,
        .runtime_error,
    );
    try expect_fuzztla_status(
        gpa,
        io,
        t005_head ++ "Inv == x > 5\nProp == <>P\n====\n",
        t005_cfg,
        .runtime_error,
    );
}

test "corpus105: ttla-006, ttla-008, ttla-010 and deep recursion overflow regressions" {
    const gpa = testing.allocator;
    const io = testing.io;
    // ttla-006: Variants defers payload inside tuple and VariantGetOrElse like TLC.
    const t006_head =
        \\---- MODULE T006 ----
        \\EXTENDS Integers, Sequences, Variants
        \\VARIABLE f
        \\Init == f = [i \in {"1"} |-> FALSE]
        \\Next == UNCHANGED f
        \\
    ;
    const t006_ok = t006_head ++
        "Inv == /\\ VariantTag(<<Variant(\"T\", f[\"ZH\"]), \"\">>[1]) = \"T\"\n" ++
        "       /\\ VariantGetOrElse(\"U\", <<Variant(\"T\", f[\"ZH\"])>>[1], 0) = 0\n" ++
        "       /\\ VariantGetOrElse(\"U\", Variant(\"T\", f[\"ZH\"]), [a |-> 0])[\"a\"] = 0\n" ++
        "====\n";
    try expect_fuzztla_status(gpa, io, t006_ok, "INIT Init\nNEXT Next\nINVARIANT Inv\n", .ok);
    const t006_err = t006_head ++ "Inv == VariantTag(Variant(\"T\", f[\"ZH\"])) = \"T\"\n====\n";
    try expect_fuzztla_status(
        gpa,
        io,
        t006_err,
        "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        .runtime_error,
    );
    const t006_err2 = t006_head ++
        "Inv == VariantGetOrElse(\"U\", Variant(\"T\", f[\"ZH\"]), 0) = 0\n====\n";
    try expect_fuzztla_status(
        gpa,
        io,
        t006_err2,
        "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        .runtime_error,
    );
    // FuzzTLA seed 20261217 (92287ce8, 6078d5a3): EvalControl.KeepLazy propagates through
    // quantifiers, CASE guards, set ops, and Head/set_enum like TLC Tool.evalAppl, while
    // eager contexts and multi-element/equality normalization still force lazy payloads.
    const kl_head =
        \\---- MODULE KeepLazyProp ----
        \\EXTENDS Integers, Sequences, FiniteSets, Variants
        \\VARIABLES var0, step
        \\Init == var0 = 1 /\ step = 0
        \\Next == UNCHANGED <<var0, step>>
        \\
    ;
    const kl_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    const kl_vgoe =
        "\\E q \\in (VariantGetOrElse(\"Tag7\", Head(<< Variant(\"Tag5\", 1 \\div step) >>)," ++
        " {1}) \\ {1}) : FALSE";
    const kl_ok = kl_head ++
        "Inv == /\\ (IF " ++ kl_vgoe ++ " THEN <<\"b\">> ELSE <<\"b\">>)[1] = \"b\"\n" ++
        "       /\\ (CASE (\\E q \\in { Variant(\"Tag5\", 1 \\div step) } : FALSE)" ++
        " -> <<\"a\">> [] OTHER -> <<\"b\">>)[1] = \"b\"\n====\n";
    try expect_fuzztla_status(gpa, io, kl_ok, kl_cfg, .ok);
    const kl_eager_err = kl_head ++
        "Inv == (IF " ++ kl_vgoe ++ " THEN \"b\" ELSE \"b\") = \"b\"\n====\n";
    try expect_fuzztla_status(gpa, io, kl_eager_err, kl_cfg, .runtime_error);
    const kl_eq_err = kl_head ++
        "Inv == (IF Variant(\"Tag5\", 1 \\div step) = Variant(\"Tag5\", 1)" ++
        " THEN <<\"a\">> ELSE <<\"b\">>)[1] = \"b\"\n====\n";
    try expect_fuzztla_status(gpa, io, kl_eq_err, kl_cfg, .runtime_error);
    const kl_set2_err = kl_head ++
        "Inv == (IF \\E q \\in { Variant(\"Tag5\", 1 \\div step), Variant(\"Tag6\", 2) } : FALSE" ++
        " THEN <<\"a\">> ELSE <<\"b\">>)[1] = \"b\"\n====\n";
    try expect_fuzztla_status(gpa, io, kl_set2_err, kl_cfg, .runtime_error);
    // Termination proof: unenumerable infinite-domain lazy functions inside a raw set under
    // KeepLazy must attempt force at most once and fail cleanly rather than looping.
    const kl_inf_err = kl_head ++
        "Inv == (IF \\E q \\in { [n \\in Nat |-> n], [n \\in Nat |-> n + 1] } : FALSE" ++
        " THEN <<\"a\">> ELSE <<\"b\">>)[1] = \"b\"\n====\n";
    try expect_fuzztla_status(gpa, io, kl_inf_err, kl_cfg, .runtime_error);
    // corpus109 (b004f887, da5494c2, 9daa5caf): lazy arg passed to lazy/recursive fcn must force
    // before domain lookup/comparison; constant FALSE invariant still reports config_error (151).
    const kl_const_false = kl_head ++
        "Inv == VariantGetUnsafe(\"Tag0\", [y \\in {Variant(\"Tag1\", TRUE)," ++
        " Variant(\"Tag1\", FALSE)} |-> Variant(\"Tag0\", FALSE)]" ++
        "[Variant(\"Tag1\", FALSE)])\n====\n";
    try expect_fuzztla_status(gpa, io, kl_const_false, kl_cfg, .config_error);
    // corpus109 (e9487c04): recursive fcn application evaluates domain/arg under KeepLazy (TLC
    // OPCODE_fa + OPCODE_rfs), whereas bare DOMAIN with !KeepLazy evaluates eagerly (ed8c8f1c).
    const kl_dom_eager = kl_head ++
        "Inv == DOMAIN (lbl :: [a \\in {1, 2} |-> CHOOSE z \\in {1} : FALSE]) = {1, 2}\n====\n";
    try expect_fuzztla_status(gpa, io, kl_dom_eager, kl_cfg, .runtime_error);
    const kl_dom_rec = kl_head ++
        "RecWrap(S) == LET p[T \\in SUBSET S] == IF T = {} THEN {{}} ELSE {{T}} IN p[S]\n" ++
        "Inv == RecWrap(DOMAIN (lbl :: [a \\in {1, 2} |-> CHOOSE z \\in {1} : FALSE]))" ++
        " # {}\n====\n";
    try expect_fuzztla_status(gpa, io, kl_dom_rec, kl_cfg, .ok);
    // corpus109 (5325e79c, f5ab623b): TLC OPCODE_fc/OPCODE_rfs still evaluate function domain
    // expressions under KeepLazy / recursive fcn defs even when the body stays lazy.
    const kl_lazy_dom_err = kl_head ++
        "RecWrap(S) == LET p[T \\in SUBSET S] == IF T = {} THEN {{}} ELSE {{T}} IN p[S]\n" ++
        "Inv == RecWrap({\"\" : m \\in {[y \\in {1 \\div step} |-> 1]}}) = {{}, {\"\"}}\n====\n";
    try expect_fuzztla_status(gpa, io, kl_lazy_dom_err, kl_cfg, .runtime_error);
    const kl_rec_dom_err = kl_head ++
        "Inv == Len(<<LET f[k \\in 0..(1 \\div step)] == IF k = 0 THEN 1 ELSE f[k - 1] IN f>>)" ++
        " = 1\n====\n";
    try expect_fuzztla_status(gpa, io, kl_rec_dom_err, kl_cfg, .runtime_error);
    const kl_lazy_body_ok = kl_head ++
        "RecWrap(S) == LET p[T \\in SUBSET S] == IF T = {} THEN {{}} ELSE {{T}} IN p[S]\n" ++
        "Inv == RecWrap({\"\" : m \\in {[y \\in {1} |-> 1 \\div step]}}) = {{{\"\"" ++
        "}}}\n====\n";
    try expect_fuzztla_status(gpa, io, kl_lazy_body_ok, kl_cfg, .ok);
    // M_mt_temporal (505954eb): tuple/record projection in JIT/bitpack must not drop runtime
    // errors in sibling elements/fields.
    const mt_pair_err =
        \\---- MODULE MtPairErr ----
        \\EXTENDS Integers
        \\VARIABLES var0, step
        \\Init == var0 = FALSE /\ step = 0
        \\Next == (step < 3 /\ var0' = FALSE /\ step' = step + 1) \/ UNCHANGED <<var0, step>>
        \\Pair(u, w) == <<u, w>>
        \\Inv == var0 = (Pair(FALSE, [t \in {"1", "2"} |-> 1][""]))[1]
        \\====
    ;
    try expect_fuzztla_status(gpa, io, mt_pair_err, kl_cfg, .runtime_error);
    // F_bags (5f4e6a25, 429b8e70): match TLC tlc2.module.Bags overrides for zero/non-int counts.
    const bags_zero_in =
        \\---- MODULE BagsZeroIn ----
        \\EXTENDS Integers, Bags
        \\VARIABLE step
        \\Init == step = 0
        \\Next == UNCHANGED step
        \\Inv == ~BagIn(TRUE, [t \in {TRUE, FALSE} |-> step])
        \\    /\ ([t \in {TRUE} |-> 0] \sqsubseteq EmptyBag)
        \\    /\ CopiesIn(TRUE, [t \in {TRUE} |-> 0]) = 0
        \\====
    ;
    try expect_fuzztla_status(gpa, io, bags_zero_in, kl_cfg, .ok);
    const bags_card_err =
        \\---- MODULE BagsCardErr ----
        \\EXTENDS Integers, Bags
        \\VARIABLE step
        \\Init == step = 0
        \\Next == UNCHANGED step
        \\Inv == BagCardinality([t \in {TRUE} |-> step]) = 0
        \\====
    ;
    try expect_fuzztla_status(gpa, io, bags_card_err, kl_cfg, .runtime_error);

    // ttla-008: bounded \A property over empty set -> tautology (77); over const FALSE -> 151.
    const t008_head =
        \\---- MODULE T008 ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x < 2 /\ x' = x + 1
        \\Spec == Init /\ [][Next]_x
        \\
    ;
    const t008_cfg = "SPECIFICATION Spec\nPROPERTY Prop\n";
    try expect_fuzztla_status(
        gpa,
        io,
        t008_head ++ "Prop == \\A q \\in {} : x > 5\n====\n",
        t008_cfg,
        .tautology,
    );
    try expect_fuzztla_status(
        gpa,
        io,
        t008_head ++ "Prop == \\A q \\in <<{1, 2}, [t \\in {1} |-> x]>>[1] : FALSE\n====\n",
        t008_cfg,
        .config_error,
    );
    try expect_fuzztla_status(
        gpa,
        io,
        t008_head ++ "Prop == \\A q \\in {x} : FALSE\n====\n",
        t008_cfg,
        .property,
    );

    // ttla-010: violating earlier successor beats later disjunct/quantifier eval error.
    const t010_a =
        \\---- MODULE T010A ----
        \\EXTENDS Integers, Sequences
        \\VARIABLE x
        \\Init == x = 0
        \\Next == (x' = x + 1) \/ (x' = <<>>[1])
        \\Inv == x < 1
        \\====
    ;
    try expect_fuzztla_status(gpa, io, t010_a, "INIT Init\nNEXT Next\nINVARIANT Inv\n", .invariant);
    const t010_b =
        \\---- MODULE T010B ----
        \\EXTENDS Integers, Sequences
        \\VARIABLE x
        \\Init == x = 0
        \\Next == \E i \in {1, 2} : x' = IF i = 1 THEN x + 1 ELSE <<>>[1]
        \\Inv == x < 1
        \\====
    ;
    try expect_fuzztla_status(gpa, io, t010_b, "INIT Init\nNEXT Next\nINVARIANT Inv\n", .invariant);
    const t010_c =
        \\---- MODULE T010C ----
        \\EXTENDS Integers, Sequences
        \\VARIABLE x
        \\Init == x = 0
        \\Next == (x' = <<>>[1]) \/ (x' = x + 1)
        \\Inv == x < 1
        \\====
    ;
    try expect_fuzztla_status(
        gpa,
        io,
        t010_c,
        "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        .runtime_error,
    );

    // Deep recursion (>= 260 frames) must not overflow u16 def_strict_mask streak.
    const t_rec =
        \\---- MODULE DeepRec ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\RECURSIVE Down(_)
        \\Down(n) == IF n <= 0 THEN 0 ELSE Down(n - 1)
        \\Init == x = 0
        \\Next == UNCHANGED x
        \\Inv == Down(300) = 0
        \\====
    ;
    try expect_fuzztla_status(gpa, io, t_rec, "INIT Init\nNEXT Next\nINVARIANT Inv\n", .ok);
}

// TLC 1.8.0 ("Clarke") value-semantics shifts, tlaplus/tlaplus ec64e692 + b6b70662 + ed8c8f1c
// (test-model/ValueSemanticsCases.tla) and Github issue #1532 (350f5ea6 + 691068b0).

test "v0123: corpus109 ttla-013..016, QuantHoist, SymFault, grammar, and E0 telemetry" {
    const gpa = testing.allocator;
    const io = testing.io;
    // ttla-013: [][A]_FALSE must evaluate A even on constant/stuttering subscript.
    const t013_cfg = "SPECIFICATION Spec\nPROPERTY Prop\n";
    const t013_a =
        \\---- MODULE T013A ----
        \\EXTENDS Integers, Sequences
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = x
        \\Spec == Init /\ [][Next]_x
        \\Prop == [][<<>>[1] = 1]_FALSE
        \\====
    ;
    try expect_fuzztla_status(gpa, io, t013_a, t013_cfg, .runtime_error);
    const t013_b =
        \\---- MODULE T013B ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = x
        \\Spec == Init /\ [][Next]_x
        \\Prop == [][(1 + "a") = 0]_FALSE
        \\====
    ;
    try expect_fuzztla_status(gpa, io, t013_b, t013_cfg, .runtime_error);

    // ttla-014: [][]P and []~<>~P report violation before later Next runtime error (1w and 4w).
    const t014 =
        \\---- MODULE T014 ----
        \\EXTENDS Integers, Sequences
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = <<1, 2>>[x + 1]
        \\Spec == Init /\ [][Next]_x
        \\Prop == [][](x < 1)
        \\====
    ;
    for ([_]u32{ 1, 4 }) |w| {
        try expect_text_exit(t014, t013_cfg, .{ .workers = w, .check_deadlock = false }, null, 12);
    }
    // corpus109 (0dc0252e, ede71204): when Next(state 0) itself errors before completing, TLC
    // exits 75 in getNextStates before doNextCheckLiveness runs (do not override with [][]P).
    const t014_err0 =
        \\---- MODULE T014Err0 ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Next == (\E p \in {CHOOSE z \in {1} : FALSE} : x' = 1) \/ UNCHANGED x
        \\Spec == Init /\ [][Next]_x
        \\Prop == [][](x > 1)
        \\====
    ;
    for ([_]u32{ 1, 4 }) |w| {
        try expect_text_exit(
            t014_err0,
            t013_cfg,
            .{ .workers = w, .check_deadlock = false },
            null,
            75,
        );
    }
    // corpus109 (127acb09, ecc117cb): when Inv fails on a successor of state 0, expand(0) has
    // not completed (`completed_expands == 0`), so error 76 must not be overridden by [][]P.
    const t014_succ_err =
        \\---- MODULE T014SuccErr ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x = 0 /\ x' \in {1, 2, 3}
        \\Spec == Init /\ [][Next]_x
        \\Inv == x < 3 \/ (1 \div (x - 3) = 0)
        \\Prop == [][](x > 0)
        \\====
    ;
    const t014_succ_cfg = "SPECIFICATION Spec\nINVARIANT Inv\nPROPERTY Prop\n";
    for ([_]u32{ 1, 4 }) |w| {
        try expect_text_exit(t014_succ_err, t014_succ_cfg, .{
            .workers = w,
            .check_deadlock = false,
        }, null, 76);
    }

    // ttla-015: lazy fcn_def inside primed record/tuple under ENABLED and Next.
    const t015_cfg = "SPECIFICATION Spec\nINVARIANT Inv\n";
    const t015_rec =
        \\---- MODULE T015Rec ----
        \\EXTENDS Integers
        \\VARIABLE x, y
        \\Init == x = 0 /\ y = 0
        \\Next == x < 2 /\ [a |-> [t \in {1} |-> x], b |-> 1]'["b"] = 1 /\ x' = x + 1 /\ y' = y
        \\Spec == Init /\ [][Next]_<<x, y>>
        \\Inv == ENABLED ([a |-> [t \in {1} |-> x], b |-> 1]'["b"] = 1)
        \\====
    ;
    try expect_fuzztla_status(gpa, io, t015_rec, t015_cfg, .ok);
    const t015_bad =
        \\---- MODULE T015Bad ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = x
        \\Spec == Init /\ [][Next]_x
        \\Inv == ENABLED ([a |-> x, b |-> 1]'["b"] = 1)
        \\====
    ;
    try expect_fuzztla_status(gpa, io, t015_bad, t015_cfg, .runtime_error);

    // ttla-016: labeled empty quant and constant TRUE disjunct exit 77 (tautology).
    const t016_a =
        \\---- MODULE T016A ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = x
        \\Spec == Init /\ [][Next]_x
        \\Prop == lbl :: (\A q \in {} : <>(x > 5))
        \\====
    ;
    var r16a = check_text(t016_a, t013_cfg, .{ .workers = 1, .check_deadlock = false });
    defer r16a.deinit(gpa);
    try testing.expectEqual(@as(u8, 77), r16a.exit_code());
    const t016_b =
        \\---- MODULE T016B ----
        \\EXTENDS Integers, Sequences
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = x
        \\Spec == Init /\ [][Next]_x
        \\Prop == <>[]FALSE \/ <<TRUE>>[1]
        \\====
    ;
    try expect_text_exit(t016_b, t013_cfg, .{ .workers = 1, .check_deadlock = false }, null, 77);

    // QuantHoist soundness: do not hoist x = 1 across partial i \div x = 1.
    const qh =
        \\---- MODULE QuantHoist ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == UNCHANGED x
        \\Inv == ~(\E i \in {1, 2} : (i \div x = 1) /\ x = 1)
        \\====
    ;
    try expect_text_exit(qh, "INIT Init\nNEXT Next\nINVARIANT Inv\n", .{
        .workers = 1,
        .check_deadlock = false,
    }, null, 75);

    // SymFault soundness: --symbolic must not falsely prove safety when Next faults at x = 1.
    const sf =
        \\---- MODULE SymFault ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLE x
        \\Init == x = 0
        \\Next == (x = 0 /\ x' = 1) \/ (x = 1 /\ <<1>>[x + 1] = 0 /\ FALSE /\ x' = x)
        \\Inv == x >= 0
        \\====
    ;
    var rsf = check_text(sf, "INIT Init\nNEXT Next\nINVARIANT Inv\n", .{
        .workers = 1,
        .check_deadlock = false,
        .symbolic = true,
    });
    defer rsf.deinit(gpa);
    try testing.expect(!rsf.symbolic_proved);
    try testing.expect(rsf.status != .ok);

    // stdlib grammar (#38): "an integer" (not "a integer") + E0 jit_decline_reason.
    const gr =
        \\---- MODULE Gram ----
        \\EXTENDS Sequences
        \\VARIABLE x
        \\Init == x = SubSeq(<<1, 2>>, "a", 2)
        \\Next == x' = x
        \\====
    ;
    var rgr = check_text(gr, "INIT Init\nNEXT Next\n", .{ .workers = 1 });
    defer rgr.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.runtime_error, rgr.status);
    try testing.expect(std.mem.indexOf(u8, rgr.message.?, "an integer") != null);

    // E0 telemetry: temporal spec records explicit jit_decline_reason.
    const e0_tla =
        \\---- MODULE E0Decline ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = 1 - x
        \\Spec == Init /\ [][Next]_x
        \\Prop == <>[](x \in {0, 1})
        \\====
    ;
    var re0 = check_text(e0_tla, t013_cfg, .{ .workers = 1, .check_deadlock = false });
    defer re0.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, re0.status);
    try testing.expect(!re0.used_jit);
    try testing.expect(re0.jit_decline_reason != null);
}
