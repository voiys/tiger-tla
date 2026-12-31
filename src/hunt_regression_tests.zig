//! Focused regression tests for bugs reproduced by the 4-way autonomous hunt campaign
//! (SymView/checkpoint, liveness/ENABLED/implied-action fold, evaluator memo/lazy/recovery,
//! and ValuePool membership / runaway tail-recursion / packed record commit).
const core_tests = @import("pipeline_core_tests.zig");

const expect_text = core_tests.expect_text;
const expect_text_exit = core_tests.expect_text_exit;

test "hunt-01: packed SYMMETRY+VIEW zero bitset word and singleton non-model symmetry" {
    const empty_bitset =
        \\---- MODULE SymViewEmptyBitset ----
        \\EXTENDS TLC
        \\CONSTANTS S
        \\VARIABLES msgs, y
        \\Sym == Permutations(S)
        \\View == <<y, msgs>>
        \\Init == msgs = {} /\ y \in S
        \\Next == msgs' \in SUBSET S /\ y' \in S
        \\====
    ;
    try expect_text(
        empty_bitset,
        "CONSTANTS S = {s1, s2, s3}\nINIT Init\nNEXT Next\nSYMMETRY Sym\nVIEW View\n",
        .{ .tier_mode = .force_general },
        .{ .generated = 147, .distinct = 6 },
    );

    const ast_sym_int =
        \\---- MODULE AstSymIntSingleton ----
        \\EXTENDS TLC
        \\CONSTANTS S
        \\VARIABLES x
        \\Sym == Permutations({1}) \cup Permutations(S)
        \\Init == x \in S
        \\Next == x' \in S
        \\====
    ;
    try expect_text_exit(
        ast_sym_int,
        "CONSTANTS S = {s1, s2, s3}\nINIT Init\nNEXT Next\nSYMMETRY Sym\n",
        .{},
        null,
        255,
    );

    const single_int_perm =
        \\---- MODULE SingleIntPerm ----
        \\EXTENDS TLC
        \\VARIABLES x
        \\Sym == Permutations({1})
        \\Init == x \in {1, 2}
        \\Next == x' \in {1, 2}
        \\====
    ;
    try expect_text(
        single_int_perm,
        "INIT Init\nNEXT Next\nSYMMETRY Sym\n",
        .{},
        .{ .generated = 6, .distinct = 2 },
    );
}

test "hunt-02: packed implied-action fold eq_cur_nxt_var and eq_nxt_var_except1" {
    const imp_eq =
        \\---- MODULE ImpProjEqCurNxt ----
        \\EXTENDS Naturals
        \\VARIABLES x, y, r
        \\Init == x = 0 /\ y = 0 /\ r = [a |-> 0, b |-> 0]
        \\Next ==
        \\    \/ (x = 0 /\ y = 0 /\ x' = 1 /\ y' = 0 /\ r' = r)
        \\    \/ (x = 1 /\ y = 0 /\ x' = 0 /\ y' = 1 /\ r' = r)
        \\    \/ (x = 0 /\ y = 1 /\ x' = 1 /\ y' = 2 /\ r' = r)
        \\    \/ (x = 1 /\ y = 2 /\ UNCHANGED <<x, y, r>>)
        \\Prop == [][x = 0 /\ x' = 1 => y' = y]_<<x, y, r>>
        \\====
    ;
    try expect_text_exit(
        imp_eq,
        "INIT Init\nNEXT Next\nPROPERTY Prop\nCHECK_DEADLOCK FALSE\n",
        .{ .tier_mode = .force_general },
        null,
        13,
    );

    const imp_exc =
        \\---- MODULE ImpProjExcept1 ----
        \\EXTENDS Naturals
        \\VARIABLES f, y
        \\Init == f = [i \in 1..2 |-> 0] /\ y = 0
        \\Next == f[1] < 2 /\ f' = [f EXCEPT ![1] = @ + 1] /\ y' = y + 1
        \\Prop == [][f' = [f EXCEPT ![2] = 1]]_y
        \\====
    ;
    try expect_text_exit(
        imp_exc,
        "INIT Init\nNEXT Next\nPROPERTY Prop\nCHECK_DEADLOCK FALSE\n",
        .{ .tier_mode = .force_general },
        null,
        13,
    );

    const imp_err =
        \\---- MODULE ImpProjEvalErr ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 0
        \\Next == x < 2 /\ x' = x + 1 /\ y' = y + 1
        \\Prop == [][x' = (1 \div 0)]_y
        \\====
    ;
    try expect_text_exit(
        imp_err,
        "INIT Init\nNEXT Next\nPROPERTY Prop\nCHECK_DEADLOCK FALSE\n",
        .{ .tier_mode = .force_general },
        null,
        75,
    );
}

test "hunt-03: recursive lazy EXCEPT self-binding and lazy_fcn in fcn_set" {
    const rec_exc =
        \\---- MODULE RecExceptMemoPoison ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\f[n \in 1..3] == IF n = 1 THEN 1 ELSE f[n - 1] + 1
        \\Init == x = <<[f EXCEPT ![1] = 10][2], f[2]>>
        \\Next == UNCHANGED x
        \\Inv == x = <<2, 2>>
        \\====
    ;
    try expect_text(
        rec_exc,
        "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        .{},
        .{ .generated = 2, .distinct = 1 },
    );

    const lazy_in_fcn =
        \\---- MODULE LazyFcnInFcnSet ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\G == [k \in 1..2 |-> IF ([j \in 1..2 |-> j] \in [1..2 -> 1..2]) THEN 1 ELSE 2]
        \\Init == x = G[1]
        \\Next == UNCHANGED x
        \\Inv == x = 1
        \\====
    ;
    try expect_text(
        lazy_in_fcn,
        "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        .{},
        .{ .generated = 2, .distinct = 1 },
    );
}

test "hunt-03: CompactIdTable recovery, filter cache branches, op_memo purity, ev_field" {
    const compact_rec =
        \\---- MODULE CompactRecoveryCrash ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x \in 1..4096
        \\Next ==
        \\    \/ (x <= 4096 /\ x' \in {x + 4096, x})
        \\    \/ (x > 4096 /\ UNCHANGED x)
        \\Inv == x <= 4096 \/ (1 \div 0 = 0)
        \\====
    ;
    try expect_text_exit(
        compact_rec,
        "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        .{},
        null,
        76,
    );

    const filter_disj =
        \\---- MODULE FilterCachePureCounts ----
        \\EXTENDS Naturals, TLC
        \\CONSTANT D
        \\VARIABLES x, y
        \\P(a) == a = 1 \/ a = 1
        \\ASSUME Assert({a \in D : P(a)} = {1}, "ok")
        \\Init == x \in D /\ P(x) /\ y \in 1..5
        \\Next == UNCHANGED <<x, y>>
        \\====
    ;
    try expect_text(
        filter_disj,
        "CONSTANTS D = {1, 2}\nINIT Init\nNEXT Next\n",
        .{},
        .{ .generated = 15, .distinct = 5 },
    );

    const op_memo_rand =
        \\---- MODULE OpMemoRandomSuppress ----
        \\EXTENDS Naturals, TLC
        \\VARIABLE x
        \\Pick(k) == LET big == {i + k : i \in 1000..1060} IN RandomElement(big)
        \\Init == x = 0
        \\Next == x' = IF x < 2 THEN x + 1 ELSE x
        \\Inv == x >= 0 /\ (Pick(1) = Pick(1))
        \\====
    ;
    try expect_text_exit(
        op_memo_rand,
        "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        .{},
        null,
        12,
    );

    const field_fcn_lazy =
        \\---- MODULE EvFieldFcnAndLazy ----
        \\EXTENDS Naturals, TLC
        \\CONSTANT m
        \\VARIABLE x
        \\Init == x = <<([a |-> 1] @@ (m :> 2)).a, (([k \in {"a"} |-> [j \in 1..2 |-> j]]).a)[1]>>
        \\Next == UNCHANGED x
        \\Inv == x = <<1, 1>>
        \\====
    ;
    try expect_text(
        field_fcn_lazy,
        "CONSTANTS m = m\nINIT Init\nNEXT Next\nINVARIANT Inv\n",
        .{},
        .{ .generated = 2, .distinct = 1 },
    );
}

test "hunt-03: strict mask set_lazy/order, small const interval fcn, frozen LET purity" {
    const strict_lazy_and_order =
        \\---- MODULE StrictMaskAndLazyFcn ----
        \\EXTENDS Naturals, TLC
        \\VARIABLE x
        \\CheckIn(S) == [i \in 1..2 |-> 1] \in S
        \\F(z) == (1 \div 0) + z
        \\Tbl == [k \in 1..2 |-> IF k = 1 THEN 1 ELSE (1 \div 0)]
        \\Init == x = Tbl[1]
        \\Next == UNCHANGED x
        \\InvLazy == CheckIn({f \in [1..2 -> 1..2] : IF f[1] = 1 THEN TRUE ELSE (1 \div 0) = 0})
        \\InvOrder == F(Assert(FALSE, "ARG_BOOM")) = 0
        \\====
    ;
    try expect_text(
        strict_lazy_and_order,
        "INIT Init\nNEXT Next\nINVARIANT InvLazy\n",
        .{},
        .{ .generated = 2, .distinct = 1 },
    );
    try expect_text_exit(
        strict_lazy_and_order,
        "INIT Init\nNEXT Next\nINVARIANT InvOrder\n",
        .{},
        null,
        75,
    );

    const frozen_let_rand =
        \\---- MODULE FrozenLetRandomCached ----
        \\EXTENDS Naturals, TLC
        \\VARIABLE x
        \\Init == x = 1
        \\Next == (x < 4 /\ x' = x + 1) \/ (x = 4 /\ UNCHANGED x)
        \\Spec == Init /\ [][Next]_x
        \\Prop == LET r == RandomElement(1..1000000000) IN [](x >= 1 /\ (r = r))
        \\====
    ;
    try expect_text_exit(
        frozen_let_rand,
        "SPECIFICATION Spec\nPROPERTY Prop\n",
        .{},
        null,
        12,
    );
}

test "hunt-04: ValuePool membership TypeErrors and infinite tail-rec Append cap" {
    const fcn_dom_err =
        \\---- MODULE SeqFcnDomainErr ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLES s, step
        \\Init == s = <<[i \in 1..2 |-> 3]>> /\ step = 0
        \\Next == step = 0 /\ step' = 1 /\ s' = Append(s, [a |-> 3, b |-> 4])
        \\InvSeq == s \in Seq([1..2 -> {3, 4}])
        \\====
    ;
    try expect_text_exit(
        fcn_dom_err,
        "INIT Init\nNEXT Next\nINVARIANT InvSeq\nCHECK_DEADLOCK FALSE\n",
        .{},
        null,
        76,
    );

    const rec_cross_seq_err =
        \\---- MODULE MemTypeErrors ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLE s
        \\Init == s = 1
        \\Next == UNCHANGED s
        \\InvRec == s = 1 /\ (42 \in [a : {1, 2}])
        \\InvCross == s = 1 /\ (42 \in ({1, 2} \X {3, 4}))
        \\InvSeq == s = 1 /\ (42 \in Seq(1..2))
        \\InvEmptyTupInRec == s = 1 /\ (<<>> \in [a : {1, 2}])
        \\====
    ;
    try expect_text_exit(
        rec_cross_seq_err,
        "INIT Init\nNEXT Next\nINVARIANT InvRec\n",
        .{},
        .runtime_error,
        75,
    );
    try expect_text_exit(
        rec_cross_seq_err,
        "INIT Init\nNEXT Next\nINVARIANT InvCross\n",
        .{},
        .runtime_error,
        75,
    );
    try expect_text_exit(
        rec_cross_seq_err,
        "INIT Init\nNEXT Next\nINVARIANT InvSeq\n",
        .{},
        .runtime_error,
        75,
    );
    try expect_text_exit(
        rec_cross_seq_err,
        "INIT Init\nNEXT Next\nINVARIANT InvEmptyTupInRec\n",
        .{},
        null,
        12,
    );

    const inf_tail_append =
        \\---- MODULE InfTailAppend ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLE x
        \\RECURSIVE Loop(_, _)
        \\Loop(k, acc) == IF k < 0 THEN acc ELSE Loop(k + 1, Append(acc, k))
        \\Init == x = 0
        \\Next == x' = Len(Loop(0, <<>>))
        \\====
    ;
    try expect_text_exit(
        inf_tail_append,
        "INIT Init\nNEXT Next\n",
        .{ .tier_mode = .force_general },
        .runtime_error,
        255,
    );
}
