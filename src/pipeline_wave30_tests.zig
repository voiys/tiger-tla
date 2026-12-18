//! End-to-end pipeline tests for Wave 30 regressions.
const std = @import("std");
const assert = std.debug.assert;
const testing = std.testing;
const core_tests = @import("pipeline_core_tests.zig");
const types = @import("types.zig");

const check_text = core_tests.check_text;

fn w30_check(defs: []const u8, cfg_extra: []const u8) types.CheckResult {
    assert(defs.len > 0);
    assert(defs.len < 4096);
    var buf: [4096]u8 = undefined;
    const spec = std.fmt.bufPrint(
        &buf,
        "---- MODULE W30 ----\nEXTENDS Integers, Sequences, FiniteSets\n" ++
            "VARIABLES x, step\n{s}\n====\n",
        .{defs},
    ) catch unreachable;
    var cbuf: [512]u8 = undefined;
    const cfg = std.fmt.bufPrint(
        &cbuf,
        "SPECIFICATION Spec\nCHECK_DEADLOCK FALSE\n{s}",
        .{cfg_extra},
    ) catch unreachable;
    return check_text(spec, cfg, .{ .workers = 1 });
}

test "wave30: miss_1..3/7 property constant check, tlc_bound level, and temporal IF fallback" {
    const gpa = testing.allocator;
    const base =
        "Init == x = FALSE /\\ step = 0\n" ++
        "Next == (step < 2 /\\ x' = FALSE /\\ step' = step + 1) \\/ UNCHANGED <<x, step>>\n" ++
        "Spec == Init /\\ [][Next]_<<x, step>>\nInv == x\n";
    const cfg = "INVARIANT Inv\nPROPERTY Prop\n";

    // miss_1/miss_2: IF with LET mentioning state var is state-level under tlc_bound.
    var m2 = w30_check(base ++ "Prop == IF LET L == step IN FALSE THEN x ELSE FALSE", cfg);
    defer m2.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, m2.status);
    try testing.expectEqual(@as(u8, 12), m2.exit_code());
    try testing.expectEqual(@as(u64, 1), m2.generated);

    // miss_3: temporal IF is not unwrapped in property_part; Inv runs first.
    var m3 = w30_check(base ++ "Op1 == FALSE\nProp == IF Op1 THEN <>x ELSE FALSE", cfg);
    defer m3.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, m3.status);
    try testing.expectEqual(@as(u8, 12), m3.exit_code());
    try testing.expectEqual(@as(u64, 1), m3.generated);

    // miss_7: failing constant PROPERTY falls through check_const_pred; Inv runs first.
    var m7 = w30_check(
        base ++ "Prop == IF (CHOOSE y \\in {1}: FALSE) = 0 THEN FALSE ELSE FALSE",
        cfg,
    );
    defer m7.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, m7.status);
    try testing.expectEqual(@as(u8, 12), m7.exit_code());

    // Sibling: temporal IF with failing constant guard falls back to disjunctive expansion
    // (does not fail with exit 151 at config time); per ttla-005, TLC evaluates tableau
    // initial-state predicates before invariants, so this stops with exit 75 on Init.
    var tif = w30_check(
        base ++ "Prop == IF (CHOOSE y \\in {1}: FALSE) = 0 THEN <>x ELSE FALSE",
        cfg,
    );
    defer tif.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.runtime_error, tif.status);
    try testing.expectEqual(@as(u8, 75), tif.exit_code());
}

test "wave30: property top-level constant FALSE, theorem, bool_lit, and 0-arity const ident" {
    const gpa = testing.allocator;
    const ok_base =
        "Init == x = 0 /\\ step = 0\n" ++
        "Next == (step < 2 /\\ x' = x /\\ step' = step + 1) \\/ UNCHANGED <<x, step>>\n" ++
        "Spec == Init /\\ [][Next]_<<x, step>>\n";
    const pcfg = "PROPERTY Prop\n";

    var pt = w30_check(ok_base ++ "Prop == TRUE", pcfg);
    defer pt.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, pt.status);

    var pf = w30_check(ok_base ++ "Prop == 1 = 2", pcfg);
    defer pf.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.config_error, pf.status);
    try testing.expectEqual(@as(u8, 151), pf.exit_code());

    var conj_f = w30_check(ok_base ++ "OpF == 1 = 2\nProp == [](x = 0) /\\ OpF", pcfg);
    defer conj_f.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.config_error, conj_f.status);
    try testing.expectEqual(@as(u8, 151), conj_f.exit_code());

    var conj_t = w30_check(ok_base ++ "OpT == 1 = 1\nProp == [](x = 0) /\\ OpT", pcfg);
    defer conj_t.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, conj_t.status);

    var thm_t = w30_check(ok_base ++ "THEOREM Prop == Spec => TRUE", pcfg);
    defer thm_t.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, thm_t.status);

    var thm_f = w30_check(ok_base ++ "THEOREM Prop == Spec => FALSE", pcfg);
    defer thm_f.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.config_error, thm_f.status);
    try testing.expectEqual(@as(u8, 151), thm_f.exit_code());

    // Label is not unwrapped in property_part, so lbl :: FALSE goes to implied_inits (not 151).
    var lbl = w30_check(
        ok_base ++ "Inv == x = 1\nProp == [](x = 0) /\\ (lbl :: FALSE)",
        "INVARIANT Inv\nPROPERTY Prop\n",
    );
    defer lbl.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, lbl.status);
    try testing.expectEqual(@as(u8, 12), lbl.exit_code());
}

test "wave30: miss_4 packed_inv_err does not panic when record=true (frontier == null)" {
    const gpa = testing.allocator;
    const tla =
        \\---- MODULE W30Miss4 ----
        \\EXTENDS Integers
        \\VARIABLES x, step
        \\Init == x = 0 /\ step = 0
        \\Next == (step < 3 /\ x' = x + 1 /\ step' = step + 1) \/ UNCHANGED <<x, step>>
        \\Spec == Init /\ [][Next]_<<x, step>>
        \\Inv == IF step = 0 THEN TRUE ELSE (CHOOSE y \in {1}: FALSE) = 1
        \\Prop == SF_FALSE(x = 0)
        \\====
    ;
    const cfg = "SPECIFICATION Spec\nINVARIANT Inv\nPROPERTY Prop\nCHECK_DEADLOCK FALSE\n";
    for ([_]types.TierMode{ .auto, .force_general }) |mode| {
        var r = check_text(tla, cfg, .{ .workers = 1, .tier_mode = mode });
        defer r.deinit(gpa);
        try testing.expectEqual(types.CheckStatus.runtime_error, r.status);
        try testing.expectEqual(@as(u8, 76), r.exit_code());
        try testing.expectEqual(@as(u64, 2), r.generated);
        try testing.expectEqual(@as(u64, 2), r.distinct);
    }
}

test "wave30: miss_5 quant hoisting and action hoisting reject failing/non-enum bound sets" {
    const gpa = testing.allocator;
    const base =
        "Init == x = FALSE /\\ step = 0\n" ++
        "Next == UNCHANGED <<x, step>>\n" ++
        "Spec == Init /\\ [][Next]_<<x, step>>\n";
    const icfg = "INVARIANT Inv\n";

    const bad_bounds = [_][]const u8{
        "Inv == \\E q \\in {[a \\in {1} |-> a][2]}: x",
        "Inv == \\E q \\in Nat: x",
        "Inv == \\E q \\in 1: x",
        "Inv == \\E q \\in {1 \\div 0}: x",
        "Inv == \\E q \\in {CHOOSE y \\in {1}: FALSE}: x",
    };
    inline for (bad_bounds) |inv| {
        var r = w30_check(base ++ inv, icfg);
        defer r.deinit(gpa);
        try testing.expectEqual(types.CheckStatus.runtime_error, r.status);
    }

    // Action quantifier hoisting must not skip a failing bound set.
    var act_err = w30_check(
        "Init == x = 0 /\\ step = 0\n" ++
            "Next == (\\E q \\in {[a \\in {1} |-> a][2]}: x = 1 /\\ x' = 1 /\\ step' = 1)\n" ++
            "Spec == Init /\\ [][Next]_<<x, step>>\nInv == TRUE",
        icfg,
    );
    defer act_err.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.runtime_error, act_err.status);

    // Valid constant bound set still passes cleanly.
    var good = w30_check(base ++ "Inv == \\E q \\in {1, 2}: ~x /\\ q = 2", icfg);
    defer good.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, good.status);
}

test "wave30: conj reordering has_partial and one-point quantifier soundness" {
    const gpa = testing.allocator;
    const base =
        "Init == x = 0 /\\ step = 0\n" ++
        "Next == UNCHANGED <<x, step>>\n" ++
        "Spec == Init /\\ [][Next]_<<x, step>>\n";
    const icfg = "INVARIANT Inv\n";

    // Expression & action conj reordering must not reorder FALSE before partial ops.
    const err_invs = [_][]const u8{
        "Inv == ([a \\in {1} |-> a][2] = 0) /\\ FALSE",
        "Inv == (Cardinality(Nat) = 0) /\\ FALSE",
        "Inv == (Len(1) = 0) /\\ FALSE",
        "Inv == \\E q \\in Nat: q = 1",
        "Inv == \\E q \\in Seq({1}): q = <<1>>",
        "Inv == \\E q \\in {1, 2}: ([a \\in {1} |-> a][2] = 0) /\\ q = 3",
    };
    inline for (err_invs) |inv| {
        var r = w30_check(base ++ inv, icfg);
        defer r.deinit(gpa);
        try testing.expectEqual(types.CheckStatus.runtime_error, r.status);
    }

    var act_ord = w30_check(
        "Init == x = 0 /\\ step = 0\n" ++
            "Next == ([a \\in {1} |-> a][2] = 0) /\\ x' = 1 /\\ step' = 1 /\\ FALSE\n" ++
            "Spec == Init /\\ [][Next]_<<x, step>>\nInv == TRUE",
        icfg,
    );
    defer act_ord.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.runtime_error, act_ord.status);

    // Sound one-point quantifier over finite enumerable set still succeeds.
    var ok_op = w30_check(
        base ++ "Inv == (\\E q \\in {1, 2}: q = 2) /\\ ~(\\E q \\in {1, 2}: q = 3)",
        icfg,
    );
    defer ok_op.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, ok_op.status);
}

test "wave30: miss_6 IsFiniteSet(Nat) returns FALSE and Cardinality(Nat) preserves error" {
    const gpa = testing.allocator;
    const base =
        "Init == x = 0 /\\ step = 0\n" ++
        "Next == UNCHANGED <<x, step>>\n" ++
        "Spec == Init /\\ [][Next]_<<x, step>>\n";
    const icfg = "INVARIANT Inv\n";

    var m6 = w30_check(
        base ++ "Inv == IF IsFiniteSet(Nat) THEN (step \\div 0 = 0) ELSE FALSE",
        icfg,
    );
    defer m6.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, m6.status);
    try testing.expectEqual(@as(u8, 12), m6.exit_code());
    try testing.expectEqual(@as(u64, 1), m6.generated);

    var m6_const = w30_check(
        base ++ "Inv == IF IsFiniteSet(Nat) THEN (1 \\div 0 = 0) ELSE FALSE",
        icfg,
    );
    defer m6_const.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.config_error, m6_const.status);
    try testing.expectEqual(@as(u8, 151), m6_const.exit_code());

    var ok = w30_check(
        base ++ "Inv == ~IsFiniteSet(Nat) /\\ ~IsFiniteSet(Nat \\ {1}) /\\ " ++
            "IsFiniteSet(Nat \\cap {1}) /\\ IsFiniteSet(Seq({})) /\\ ~IsFiniteSet(Seq({1}))",
        icfg,
    );
    defer ok.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, ok.status);

    var card_nat = w30_check(base ++ "Inv == Cardinality(Nat) = 0", icfg);
    defer card_nat.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.runtime_error, card_nat.status);
    try testing.expect(std.mem.indexOf(
        u8,
        card_nat.message.?,
        "Attempted to compute the number of elements in the overridden value Nat.",
    ) != null);
}

test "wave30: PackedLive ENABLED action, compound primed action prop, and 2-particle live_view" {
    const gpa = testing.allocator;
    const src =
        \\---- MODULE W30Live ----
        \\EXTENDS Naturals
        \\VARIABLE c
        \\Can == [a : 0..10, b : 0..10]
        \\Sum == c.a + c.b
        \\Init == c \in {x \in Can : x.a + x.b \in 1..10}
        \\DecA == Sum > 1 /\ c.a >= 1 /\ c' = [c EXCEPT !.a = @ - 1]
        \\DecB == Sum > 1 /\ c.b >= 1 /\ c' = [c EXCEPT !.b = @ - 1]
        \\Done == Sum = 1 /\ UNCHANGED c
        \\Next == DecA \/ DecB \/ Done
        \\Spec == Init /\ [][Next]_c /\ WF_c(Next)
        \\TypeOK == c \in Can
        \\Mono == [][Sum' < Sum]_c
        \\EvDone == <>(ENABLED Done)
        \\Hyp == IF c.a = 0 THEN <>(c.a = 0 /\ c.b = 1) ELSE <>(Sum = 1)
        \\====
    ;
    const cfg =
        "SPECIFICATION Spec\nINVARIANT TypeOK\nPROPERTY Mono\nPROPERTY EvDone\nPROPERTY Hyp\n";
    var ok = check_text(src, cfg, .{});
    defer ok.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, ok.status);
    try testing.expect(!ok.used_jit);
    try testing.expectEqual(@as(u64, 65), ok.distinct);
}
