//! End-to-end pipeline tests for Wave 25 FuzzTLA/TLC 1.8 parity and Wave 29 regressions.
const std = @import("std");
const assert = std.debug.assert;
const testing = std.testing;
const core_tests = @import("pipeline_core_tests.zig");
const test_support = @import("test_support.zig");
const types = @import("types.zig");

const check_path = core_tests.check_path;
const check_text = core_tests.check_text;
const expect_text = core_tests.expect_text;
const expect_text_exit = core_tests.expect_text_exit;

test "wave25: FuzzTLA action subscripts, ENABLED in Init/UNCHANGED, temporal" {
    const spec =
        \\---- MODULE Wave25FuzzTemporal ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0 /\ ENABLED (x' = 1) /\ ENABLED (UNCHANGED x)
        \\Step == x < 2 /\ x' = x + 1
        \\Next == Step \/ UNCHANGED x
        \\SpecConst == Init /\ [][Next]_TRUE /\ WF_FALSE(Step) /\ SF_TRUE(Step)
        \\SpecFair == Init /\ [][Next]_x /\ WF_x(Step)
        \\DoubleNeg == ~~<>(x = 2)
        \\AngleSC == [][~<<FALSE /\ (1 \div 0 = 0)>>_x]_x
        \\BoxConj == <>([] (x >= 0) /\ [] (x <= 2))
        \\====
    ;
    // Constant action subscripts TRUE/FALSE make WF/SF vacuous (tlx-001 parity).
    try expect_text(
        spec,
        "SPECIFICATION SpecConst\nPROPERTIES DoubleNeg AngleSC BoxConj\n",
        .{ .tier_mode = .force_general },
        .{ .status = .property },
    );

    try expect_text(
        spec,
        "SPECIFICATION SpecFair\nPROPERTIES DoubleNeg AngleSC BoxConj\n",
        .{ .tier_mode = .force_general },
        .{ .distinct = 3 },
    );
}

test "wave25: FuzzTLA lazy EXCEPT, DOMAIN, empty fcn-set, CASE, AntiFunction" {
    const spec =
        \\---- MODULE Wave25FuzzValues ----
        \\EXTENDS Integers, Sequences, Functions
        \\VARIABLE x
        \\LazyDom == DOMAIN [[i \in Nat |-> i] EXCEPT ![0] = 1] = Nat
        \\TupleDom == DOMAIN (<<[i \in Nat |-> i]>>[1]) = Nat
        \\EmptyFcn == ([{} -> {}] = {[i \in {} |-> i]}) /\ ([{1} -> {}] = {})
        \\CaseMulti == (CASE TRUE -> 1 [] TRUE -> 2) \in {1, 2}
        \\RecInj == IsInjective([a |-> 1, b |-> 2]) /\ ~IsInjective([a |-> 1, b |-> 1])
        \\RecAnti == AntiFunction([a |-> 1, b |-> 2])[2] = "b"
        \\UserEq == ({} = Seq({}) \cap {<<1>>}) /\ ({<<>>} = Seq({}) \cap {<<>>}) /\
        \\          (0 \in Nat) /\ (Nat = Nat)
        \\Init == x = 0 /\ LazyDom /\ TupleDom /\ EmptyFcn /\ CaseMulti /\
        \\        RecInj /\ RecAnti /\ UserEq
        \\Next == x' = x
        \\====
    ;
    try expect_text(spec, "INIT Init\nNEXT Next\n", .{ .tier_mode = .force_general }, .{});
    // Non-sequence element checked against Seq({}) raises TLC TypeError (exit 75).
    try expect_text_exit(
        "---- MODULE SeqEmptyNonSeq ----\nEXTENDS Integers, Sequences\nVARIABLE x\n" ++
            "Init == x = 0 /\\ ({} = Seq({}) \\cap {1})\nNext == x' = x\n====\n",
        "INIT Init\nNEXT Next\n",
        .{ .tier_mode = .force_general },
        .runtime_error,
        75,
    );

    try expect_text(
        "---- MODULE ZP ----\nEXTENDS Naturals\nVARIABLE x\n" ++
            "Init == x = 0 ^ 0\nNext == x' = x\n====\n",
        "INIT Init\nNEXT Next\n",
        .{ .tier_mode = .force_general },
        .{ .status = .runtime_error },
    );

    try expect_text(
        "---- MODULE NoArm ----\nVARIABLE x\nInit == x = (CASE FALSE -> 1)\nNext == x' = x\n====\n",
        "INIT Init\nNEXT Next\n",
        .{ .tier_mode = .force_general },
        .{ .status = .runtime_error },
    );

    try expect_text(
        "---- MODULE BigInt ----\nVARIABLE x\nInit == x = 2147483648\nNext == x' = x\n====\n",
        "INIT Init\nNEXT Next\n",
        .{ .tier_mode = .force_general },
        .{ .status = .runtime_error },
    );

    try expect_text(
        "---- MODULE LblExc ----\nVARIABLE x\n" ++
            "Init == x = [[i \\in {1} |-> 0] EXCEPT ![1] = L:: 1]\nNext == x' = x\n====\n",
        "INIT Init\nNEXT Next\n",
        .{ .tier_mode = .force_general },
        .{ .status = .parse_error },
    );
}

test "wave25: E4200-E4203 duplicate, shadowing, and unknown operator errors" {
    const cases = [_][]const u8{
        "---- MODULE DupDef ----\nVARIABLE x\nA == 1\nA == 2\n" ++
            "Init == x = A\nNext == x' = x\n====\n",
        "---- MODULE ShadowP ----\nVARIABLE x\nA(x) == x = 1\n" ++
            "Init == x = 0\nNext == x' = x\n====\n",
        "---- MODULE ShadowQ ----\nVARIABLE y\nA(x) == \\E x \\in {1} : x = 1\n" ++
            "Init == y = 0 /\\ A(1)\nNext == y' = y\n====\n",
        "---- MODULE UnkId ----\nVARIABLE x\nInit == x = MissingOp\nNext == x' = x\n====\n",
        "---- MODULE UnkAlias ----\nVARIABLE x\n---- MODULE Sub ----\nOk == 1\n====\n" ++
            "S == INSTANCE Sub\nInit == x = S!NoSuchOp\nNext == x' = x\n====\n",
    };
    for (cases) |src| {
        try expect_text(src, "INIT Init\nNEXT Next\n", .{ .tier_mode = .force_general }, .{
            .status = .parse_error,
        });
    }
}

test "DeclDuplicate: same-kind/same-arity VARIABLE and CONSTANT allowed; conflicts rejected" {
    try expect_text(
        "---- MODULE DupVar ----\nVARIABLE x\nVARIABLE x\nInit == x = 0\nNext == x' = x\n====\n",
        "INIT Init\nNEXT Next\n",
        .{ .tier_mode = .force_general },
        .{ .distinct = 1 },
    );
    try expect_text(
        "---- MODULE DupConst ----\nCONSTANT c\nCONSTANT c\nVARIABLE x\n" ++
            "Init == x = c\nNext == x' = x\n====\n",
        "CONSTANT c = 7\nINIT Init\nNEXT Next\n",
        .{ .tier_mode = .force_general },
        .{ .distinct = 1 },
    );
    try expect_text(
        "---- MODULE VarConstConflict ----\nVARIABLE x\nCONSTANT x\n" ++
            "Init == x = 0\nNext == x' = x\n====\n",
        "INIT Init\nNEXT Next\n",
        .{ .tier_mode = .force_general },
        .{ .status = .parse_error },
    );
    try expect_text(
        "---- MODULE ConstArityConflict ----\nCONSTANT c\nCONSTANT c(_)\nVARIABLE x\n" ++
            "Init == x = 0\nNext == x' = x\n====\n",
        "INIT Init\nNEXT Next\n",
        .{ .tier_mode = .force_general },
        .{ .status = .parse_error },
    );
}

test "wave25: TLC 1.8 named THEOREM/LEMMA/PROPOSITION/COROLLARY in cfg" {
    const spec =
        \\---- MODULE Wave25Theorems ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = (x + 1) % 3
        \\Spec == Init /\ [][Next]_x /\ WF_x(Next)
        \\LEMMA SafeInv == x < 3
        \\PROPOSITION BadInv == x < 2
        \\THEOREM SafeProp == Spec => [](x < 3)
        \\COROLLARY LiveProp == Spec => <>(x = 2)
        \\THEOREM PlainProp == [](x >= 0)
        \\THEOREM SeqThm == ASSUME TRUE PROVE x >= 0
        \\====
    ;
    try expect_text(
        spec,
        "SPECIFICATION Spec\nINVARIANT SafeInv\nPROPERTIES SafeProp LiveProp PlainProp\n",
        .{ .tier_mode = .force_general },
        .{},
    );

    try expect_text(
        spec,
        "SPECIFICATION Spec\nINVARIANT BadInv\n",
        .{ .tier_mode = .force_general },
        .{ .status = .invariant },
    );

    try expect_text(
        spec,
        "SPECIFICATION Spec\nPROPERTY SeqThm\n",
        .{ .tier_mode = .force_general },
        .{ .status = .config_error },
    );
}

test "wave25: TLC 1.8 primed subseteq in Init, Next, and ENABLED" {
    const spec =
        \\---- MODULE Wave25PrimedSub ----
        \\EXTENDS FiniteSets
        \\VARIABLES s, empty_ok
        \\Init == s \subseteq {1, 2} /\ empty_ok = ENABLED (s' \subseteq {})
        \\Next == /\ s' \subseteq {1, 2}
        \\        /\ empty_ok' = (s' \subseteq {1, 2} /\ ENABLED (s' \subseteq {1}))
        \\Inv == s \subseteq {1, 2} /\ empty_ok
        \\====
    ;
    try expect_text(spec, "INIT Init\nNEXT Next\nINVARIANT Inv\n", .{}, .{ .distinct = 4 });
}

test "wave25: TLC 1.8 RECURSIVE operators in liveness properties" {
    const spec =
        \\---- MODULE Wave25RecLive ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = (x + 1) % 3
        \\Spec == Init /\ [][Next]_x /\ WF_x(Next)
        \\RECURSIVE Sum(_)
        \\Sum(n) == IF n = 0 THEN 0 ELSE n + Sum(n - 1)
        \\RECURSIVE AllHit(_)
        \\AllHit(n) == IF n = 0 THEN <>(x = 0) ELSE <>(x = n) /\ AllHit(n - 1)
        \\OkProp == AllHit(2) /\ [](Sum(x) <= 3)
        \\BadProp == AllHit(3)
        \\====
    ;
    try expect_text(
        spec,
        "SPECIFICATION Spec\nPROPERTY OkProp\n",
        .{ .tier_mode = .force_general },
        .{},
    );

    try expect_text(
        spec,
        "SPECIFICATION Spec\nPROPERTY BadProp\n",
        .{ .tier_mode = .force_general },
        .{ .status = .property },
    );
}

test "wave25: TLC 1.8 TLCSet exit, TLCGet generated, and BFS/simulate stats" {
    const gpa = testing.allocator;
    const bfs_spec =
        \\---- MODULE Wave25BfsStats ----
        \\EXTENDS Naturals, TLC
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = x + 1 /\ (x < 4 \/ TLCSet("exit", TRUE))
        \\Inv == LET st == TLCGet("stats") IN
        \\       /\ TLCGet("generated") = st.generated
        \\       /\ TLCGet("config").mode = "bfs"
        \\       /\ {"queue", "distinct", "initial", "generated", "diameter",
        \\           "duration", "worker", "traces"} \subseteq DOMAIN st
        \\====
    ;
    var bfs = check_text(bfs_spec, "INIT Init\nNEXT Next\nINVARIANT Inv\n", .{});
    defer bfs.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, bfs.status);
    try testing.expect(bfs.distinct <= 8);

    const sim_spec =
        \\---- MODULE Wave25SimStats ----
        \\EXTENDS Naturals, TLC
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = (x + 1) % 3
        \\Inv == LET st == TLCGet("stats") IN
        \\       /\ TLCGet("generated") = st.generated
        \\       /\ TLCGet("config").mode = "simulate"
        \\       /\ {"traces", "duration", "generated", "behavior", "worker",
        \\           "distinct", "distinctvalues", "retries", "actions",
        \\           "levelmean", "levelvariance"} \subseteq DOMAIN st
        \\       /\ {"id", "actions"} \subseteq DOMAIN st.behavior
        \\       /\ IF st.traces >= 2 THEN TLCSet("exit", TRUE) ELSE TRUE
        \\====
    ;
    try expect_text(
        sim_spec,
        "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        .{ .simulate = true, .sim_num = 50, .sim_depth = 5, .sim_seed = 7 },
        .{},
    );
}

test "wave25: empty-graph temporal safety and nested raw singleton set membership" {
    const empty_spec =
        \\---- MODULE Wave25EmptyLive ----
        \\VARIABLE x
        \\Init == x \in {}
        \\Next == x' = x
        \\Spec == Init /\ [][Next]_x
        \\Prop == [](x = 0)
        \\====
    ;
    try expect_text(
        empty_spec,
        "SPECIFICATION Spec\nPROPERTY Prop\n",
        .{ .tier_mode = .force_general },
        .{ .distinct = 0 },
    );

    const raw_spec =
        \\---- MODULE Wave25RawSingleton ----
        \\VARIABLE s
        \\Init == s \in {{<<TRUE>>, <<FALSE>>}}
        \\Next == s' = s
        \\Inv == s \in {{<<TRUE>>, <<FALSE>>}}
        \\====
    ;
    try expect_text(
        raw_spec,
        "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        .{ .tier_mode = .force_general },
        .{ .distinct = 1 },
    );
}

/// The FuzzTLA probe module of the w29 findings, with `defs` before `Init`.
fn w29_check(defs: []const u8) types.CheckResult {
    assert(defs.len > 0);
    assert(defs.len < 4096);
    var buf: [4608]u8 = undefined;
    const tla = std.fmt.bufPrint(&buf,
        \\---- MODULE FuzzInput ----
        \\EXTENDS Integers, Apalache
        \\VARIABLE x
        \\{s}
        \\Init == x = 0
        \\Next == x' = x
        \\Spec == Init /\ [][Next]_x
        \\====
        \\
    , .{defs}) catch unreachable;
    return check_text(tla, "SPECIFICATION Spec\nINVARIANT Inv\n", .{ .workers = 1 });
}

test "w29 F1: an operator ignoring its state-level argument is checked per state" {
    const gpa = testing.allocator;
    var r = w29_check("Op(p) == FALSE\nInv == Op(x)");
    defer r.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, r.status);
    try testing.expectEqual(@as(u8, 12), r.exit_code());
    var nested = w29_check("Op(p) == FALSE\nWrap(q) == Op(q)\nInv == Wrap(x + 1)");
    defer nested.deinit(gpa);
    try testing.expectEqual(@as(u8, 12), nested.exit_code());
    // Constant arguments keep the invariant constant-level: TLC's "is equal to FALSE".
    var constant = w29_check("Op(p) == FALSE\nInv == Op(1)");
    defer constant.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.config_error, constant.status);
    try testing.expect(std.mem.indexOf(u8, constant.message.?, "equal to FALSE") != null);
}

test "w29 F2: CASE is a function-constructor domain without parentheses" {
    const gpa = testing.allocator;
    var r = w29_check("Inv == [a \\in CASE TRUE -> {1, 2} |-> a][1] = 1");
    defer r.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, r.status);
    var other = w29_check("Inv == [a \\in CASE FALSE -> {1} [] OTHER -> {1, 2} |-> a][2] = 2");
    defer other.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, other.status);
    var fail = w29_check("Inv == [a \\in CASE TRUE -> {1, 2} |-> a][1] = x + 2");
    defer fail.deinit(gpa);
    try testing.expectEqual(@as(u8, 12), fail.exit_code());
}

fn w29_expect_too_big(defs: []const u8) !void {
    assert(defs.len > 0);
    assert(defs.len < 4096);
    var r = w29_check(defs);
    defer r.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.runtime_error, r.status);
    try testing.expectEqual(@as(u8, 255), r.exit_code());
    const too_big = "TLC can't handle a number this big.";
    try testing.expect(std.mem.startsWith(u8, r.message.?, too_big));
}

test "w29 F4/F6: integer literals outside TLC's range fail at load time with exit 255" {
    try w29_expect_too_big("Inv == IF FALSE THEN 2147483648 > 0 ELSE TRUE");
    try w29_expect_too_big("Inv == IF FALSE THEN -2147483648 > 0 ELSE TRUE");
    try w29_expect_too_big("Inv == CASE FALSE -> 2147483648 > 0 [] OTHER -> TRUE");
    try w29_expect_too_big("Unused == 4294967296\nInv == TRUE");
    try w29_expect_too_big("Inv == x < 9223372036854775808");
    try w29_expect_too_big("Inv == x > -9223372036854775808");
    try w29_expect_too_big("Inv == x < 850884247036052841491");
    try w29_expect_too_big("Inv == x < \\hFFFFFFFFFFFFFFFFFFFF");
    var edge = w29_check("Inv == x > -2147483647 /\\ x < 2147483647");
    defer edge.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, edge.status);
}

test "w29 F5: ApaFoldSet and ApaFoldSeqLeft never force an ignored accumulator" {
    const gpa = testing.allocator;
    const cases = [_][]const u8{
        "L(a, b) == TRUE\nInv == ApaFoldSeqLeft(L, CHOOSE y \\in {1}: FALSE, <<1>>)",
        "L(a, b) == TRUE\nInv == ApaFoldSet(L, CHOOSE y \\in {1}: FALSE, {1})",
        "L(a, b) == TRUE\nInv == ApaFoldSeqLeft(L, 1 \\div 0, <<1>>)",
        "L(a, b) == IF b = 2 THEN TRUE ELSE 1 \\div 0\nInv == ApaFoldSeqLeft(L, 0, <<1, 2>>)",
        "Add(a, b) == a + b\nInv == /\\ ApaFoldSet(Add, x, 1..300) = 45150\n" ++
            "       /\\ ApaFoldSeqLeft(Add, 1, <<2, 3, 4>>) = 10",
        "C(a, b) == a * 10 + b\nInv == ApaFoldSeqLeft(C, 1, <<2, 3, 4>>) = 1234",
    };
    for (cases) |defs| {
        var r = w29_check(defs);
        defer r.deinit(gpa);
        try testing.expectEqual(types.CheckStatus.ok, r.status);
    }
    // With nothing to fold, the result is the initial value itself: TLC evaluates it (75).
    var empty = w29_check(
        "L(a, b) == TRUE\nInv == ApaFoldSeqLeft(L, CHOOSE y \\in {1}: FALSE, <<>>)",
    );
    defer empty.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.runtime_error, empty.status);
    try testing.expectEqual(@as(u8, 75), empty.exit_code());
}

test "w29 F3: the parse error of a module with 45+ definitions names the module" {
    const gpa = testing.allocator;
    var tio = test_support.TmpIo.init(testing.allocator);
    defer tio.deinit();
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(gpa);
    try text.appendSlice(gpa, "---- MODULE FuzzInput ----\nEXTENDS Integers\nVARIABLE x\n");
    var k: u32 = 1;
    while (k <= 45) : (k += 1) try text.print(gpa, "D{d} == {d}\n", .{ k, k });
    try text.appendSlice(gpa, "Init == x = 0\nNext == x' = x\nInv == [a \\in {1} |-> ]\n====\n");
    try tio.write_file("FuzzInput.tla", text.items);
    try tio.write_file("FuzzInput.cfg", "INIT Init\n");
    const path = try tio.join(gpa, "FuzzInput.tla");
    defer gpa.free(path);
    var r = check_path(path, .{});
    defer r.deinit(gpa);
    try testing.expectEqual(@as(u8, 150), r.exit_code());
    const want = "Could not load module FuzzInput at line 52, column 1: ExpectedExpression.";
    try testing.expectEqualStrings(want, r.message.?);
}

test "w29 lazy Apalache/Variants/Option defs never force unused defaults" {
    const lazy_ok =
        \\---- MODULE LazyVar ----
        \\EXTENDS Integers, FiniteSets, Apalache, Variants, Option
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = x
        \\Spec == Init /\ [][Next]_x
        \\L(a, b) == TRUE
        \\Inv ==
        \\  /\ VariantGetOrElse("TagA", Variant("TagA", TRUE), 1 \div 0)
        \\  /\ VariantGetOrElse("TagB", Variant("TagB", 7),
        \\       VariantGetUnsafe("Nope", Variant("Other", 1))) = 7
        \\  /\ OptionGetOrElse(Some(5), 1 \div 0) = 5
        \\  /\ Gen(1 \div 0) = {}
        \\  /\ Repeat(L, 2, 1 \div 0)
        \\====
    ;
    try expect_text(lazy_ok, "SPECIFICATION Spec\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n", .{}, .{});

    // Regression for FuzzTLA 1f66f018: constant-FALSE PROPERTY under VariantGetOrElse must
    // reject at setup (151) instead of swallowing an eager default error and hitting Inv (12).
    const lazy_prop =
        \\---- MODULE LazyProp ----
        \\EXTENDS Integers, FiniteSets, Variants
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = x
        \\Spec == Init /\ [][Next]_x
        \\Inv == ENABLED FALSE
        \\Fairness == TRUE
        \\Prop == VariantGetOrElse("Tag7", Variant("Tag7", FALSE), ~IsFiniteSet(Int))
        \\Liveness == Fairness => Prop
        \\====
    ;
    try expect_text_exit(
        lazy_prop,
        "SPECIFICATION Spec\nINVARIANT Inv\nPROPERTY Liveness\nCHECK_DEADLOCK FALSE\n",
        .{},
        .config_error,
        151,
    );
}

test "h14: higher-order lambda passing does not panic in IR purity walk" {
    const compose =
        \\---- MODULE H14Compose ----
        \\EXTENDS Integers
        \\Compose(f(_), g(_), a) == f(g(a))
        \\ASSUME Compose(LAMBDA x : x + 1, LAMBDA x : x * 2, 3) = 7
        \\====
    ;
    try expect_text(compose, "", .{}, .{});

    const pass_on =
        \\---- MODULE H14PassOn ----
        \\EXTENDS Integers
        \\Apply(f(_), a) == f(a)
        \\Twice(f(_), a) == Apply(f, Apply(f, a))
        \\ASSUME Twice(LAMBDA x : x * 2, 1) = 4
        \\====
    ;
    try expect_text(pass_on, "", .{}, .{});
}

test "h14: CONSTRAINT excluding initial states with PROPERTY skips on_init hook" {
    const all_excl =
        \\---- MODULE H14ConAll ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Next == x' = x + 1
        \\Spec == x = 0 /\ [][Next]_x /\ WF_x(Next)
        \\No == x > 5
        \\Prop == <>(x = 99)
        \\====
    ;
    try expect_text(
        all_excl,
        "SPECIFICATION Spec\nPROPERTY Prop\nCONSTRAINT No\n",
        .{ .tier_mode = .force_general },
        .{ .generated = 1, .distinct = 0 },
    );

    const some_excl =
        \\---- MODULE H14ConSome ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Next == x' = x + 1
        \\Con == x <= 2
        \\Spec2 == x \in {0, 7} /\ [][Next]_x /\ WF_x(Next)
        \\Prop == <>(x = 1)
        \\====
    ;
    try expect_text(
        some_excl,
        "SPECIFICATION Spec2\nPROPERTY Prop\nCONSTRAINT Con\n",
        .{ .tier_mode = .force_general },
        .{ .generated = 5, .distinct = 3 },
    );
}

test "h14: TLCCache never serves stale values for state or action level" {
    const state_spec =
        \\---- MODULE H14CacheState ----
        \\EXTENDS TLCExt, Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = (x + 1) % 3
        \\Inv == TLCCache(x, 0) = x /\ TLCCache(x, 0) = x
        \\====
    ;
    try expect_text(
        state_spec,
        "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        .{},
        .{ .generated = 4, .distinct = 3 },
    );

    const action_spec =
        \\---- MODULE H14CacheAct ----
        \\EXTENDS TLCExt, Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = (x + 1) % 3
        \\Act == TLCCache(x', 0) = x'
        \\====
    ;
    try expect_text(
        action_spec,
        "INIT Init\nNEXT Next\nACTION_CONSTRAINT Act\n",
        .{},
        .{ .generated = 4, .distinct = 3 },
    );
}

test "h14: TLCSet exit in Init emits initial states before stopping BFS" {
    const spec =
        \\---- MODULE H14ExitInit ----
        \\EXTENDS Naturals, TLC
        \\VARIABLE x
        \\Init == x = 0 /\ TLCSet("exit", TRUE)
        \\Next == x' = x
        \\====
    ;
    try expect_text(
        spec,
        "INIT Init\nNEXT Next\n",
        .{},
        .{ .generated = 1, .distinct = 1 },
    );
    try expect_text(
        spec,
        "INIT Init\nNEXT Next\n",
        .{ .tier_mode = .force_general },
        .{ .generated = 1, .distinct = 1 },
    );
}

test "h14: ENABLED with conflicting prime and UNCHANGED evaluates FALSE" {
    const cases = [_][]const u8{
        "x' = 1 /\\ UNCHANGED x",
        "x' = 1 /\\ UNCHANGED <<x>>",
        "UNCHANGED x /\\ x' = 1",
    };
    for (cases, 0..) |act_body, i| {
        const spec = try std.fmt.allocPrint(
            testing.allocator,
            "---- MODULE H14EnUnch{d} ----\nEXTENDS Naturals\nVARIABLE x\n" ++
                "Init == x = 0\nA == {s}\nNext == x' = 0\nInv == ENABLED A\n====\n",
            .{ i, act_body },
        );
        defer testing.allocator.free(spec);
        try expect_text_exit(
            spec,
            "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            .{},
            .invariant,
            12,
        );
    }
}
