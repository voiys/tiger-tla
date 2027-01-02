//! Targeted soundness and memory tests for Wave 2C Lane 2 tasks.
const std = @import("std");
const assert = std.debug.assert;
const testing = std.testing;
const gpa = testing.allocator;
const intern = @import("intern.zig");
const support = @import("test_support.zig");
const Model = support.TestModel;
const value = @import("value.zig");

fn check_assume_mode(src: []const u8, use_vm: bool, want_fail: bool) !void {
    assert(src.len > 0);
    assert(src.len <= 1 << 20);
    var tm: Model = undefined;
    try tm.init_in_place(gpa, src, "");
    defer tm.deinit(gpa);
    tm.env.assume_vm = use_vm;
    const failure = try tm.env.check_assumptions();
    try testing.expectEqual(want_fail, failure != null);
}

test "T1623: interpreter and VM CHOOSE reclaim rejected candidates with bounded scratch" {
    const src =
        \\---- MODULE ChooseReclaim ----
        \\EXTENDS Naturals, Sequences
        \\LateInt == CHOOSE i \in 1..60000 : i = 60000
        \\FirstInt == CHOOSE i \in 1..60000 : i > 0
        \\CompoundWin == CHOOSE f \in [1..4 -> 1..6] : f[1] = 6 /\ f[2] = 6 /\ f[3] = 6 /\ f[4] = 6
        \\OuterLet ==
        \\    LET target == <<6, 6, 6, 6>>
        \\    IN CHOOSE f \in [1..4 -> 1..6] : f = target
        \\HoistTarget(n) == {k \in 1..n : k = n}
        \\HoistWin == CHOOSE i \in 1..5000 : i \in HoistTarget(5000) /\ i = 5000
        \\NestedWin ==
        \\    CHOOSE x \in 1..3000 :
        \\        x = 3000 /\ (CHOOSE y \in 1..3000 : y = x) = 3000
        \\ASSUME LateInt = 60000
        \\ASSUME FirstInt = 1
        \\ASSUME CompoundWin = <<6, 6, 6, 6>>
        \\ASSUME OuterLet = <<6, 6, 6, 6>>
        \\ASSUME HoistWin = 5000
        \\ASSUME NestedWin = 3000
        \\====
    ;
    for ([_]bool{ false, true }) |use_vm| {
        try check_assume_mode(src, use_vm, false);
    }

    // Verify interpreter scratch stays strictly bounded well below 60,000 candidates.
    const late_src =
        \\---- MODULE ChooseBound ----
        \\EXTENDS Naturals
        \\Target == CHOOSE i \in 1..60000 : i = 60000
        \\LatePred == Target = 60000
        \\====
    ;
    var tm: Model = undefined;
    try tm.init_in_place(gpa, late_src, "INVARIANT LatePred\n");
    defer tm.deinit(gpa);
    const m = &tm.env;
    m.assume_vm = false;
    try testing.expect(try m.eval_pred(m.invariants.items[0], null, null));
    try testing.expect(m.pool.scratch_count() < 20000);
    try testing.expect(m.cells.items.len - m.cells_frozen < 20000);
}

test "T1623: CHOOSE preserves empty, no-match, thrown predicate error, and outer LET capture" {
    const no_match =
        \\---- MODULE ChooseNoMatch ----
        \\EXTENDS Naturals
        \\ASSUME (CHOOSE i \in 1..40000 : i = 99999) = 0
        \\====
    ;
    const thrown =
        \\---- MODULE ChooseThrow ----
        \\EXTENDS Naturals
        \\ASSUME (CHOOSE i \in 1..10 : IF i = 5 THEN (1 \div 0) = 1 ELSE FALSE) = 5
        \\====
    ;
    const lazy_outer =
        \\---- MODULE ChooseOuterCapture ----
        \\EXTENDS Naturals
        \\Big(n) == [i \in 1..4 |-> n + i]
        \\Run ==
        \\    LET c == Big(20000)
        \\        w == CHOOSE i \in 1..25000 : i = c[4] - 4
        \\    IN w = 20000 /\ c[1] = 20001 /\ c[4] = 20004
        \\ASSUME Run
        \\====
    ;
    for ([_]bool{ false, true }) |use_vm| {
        try check_assume_mode(no_match, use_vm, true);
        try check_assume_mode(thrown, use_vm, true);
        try check_assume_mode(lazy_outer, use_vm, false);
    }

    // Side-effecting CHOOSE runs each predicate check once and does not lose effects.
    const effects =
        \\---- MODULE ChooseEffect ----
        \\EXTENDS Naturals, TLC
        \\ASSUME TLCSet(7, 0) /\ (CHOOSE i \in 1..5 : TLCSet(7, TLCGet(7) + 1) /\ i = 4) = 4
        \\       /\ TLCGet(7) = 4
        \\====
    ;
    try check_assume_mode(effects, false, false);
}

test "T1634: frozen instances isolate cold sweeps and recover across phases and same-phase hits" {
    const base =
        \\---- MODULE Base ----
        \\EXTENDS Naturals
        \\CONSTANT a
        \\Plus(n) == LET Inc(x) == x + a IN Inc(n)
        \\====
    ;
    const src =
        \\---- MODULE DualSweep ----
        \\EXTENDS Naturals
        \\VARIABLE v
        \\A == INSTANCE Base WITH a <- 1
        \\B == INSTANCE Base WITH a <- 9
        \\ASSUME B!Plus(1) = 10
        \\ASSUME \A i \in 1..300 : A!Plus(i) = i + 1
        \\ASSUME \A i \in 1..50 : B!Plus(1) = 10
        \\ASSUME \A i \in 1..400 : A!Plus(1) = 2
        \\Init == v = B!Plus(1) /\ A!Plus(1) = 2 /\ B!Plus(999) = 1008
        \\Next == UNCHANGED v
        \\====
    ;
    var tm: Model = undefined;
    try tm.init_stubbed_in_place(gpa, &.{base}, src, support.cfg_init_next);
    defer tm.deinit(gpa);
    const m = &tm.env;
    m.assume_vm = false;
    try testing.expect(try m.check_assumptions() == null);

    // Distinct frozen instances must have separate stat slots; B!Plus(1) must hit all 50 times
    // in ASSUME 3 despite A!Plus going cold in ASSUME 2, and A!Plus must recover in ASSUME 4.
    var total_hits: u32 = 0;
    var live_slots: usize = 0;
    for (m.op_memo_stats.items) |st| {
        if (st.def == intern.invalid_id) continue;
        live_slots += 1;
        total_hits += st.hits;
    }
    try testing.expectEqual(@as(usize, 2), live_slots);
    try testing.expect(total_hits >= 450);

    const perm_before = m.perm_op_memo.count();
    var rows: std.ArrayList(value.ValueId) = .empty;
    defer rows.deinit(gpa);
    try m.eval_init(&rows);
    try testing.expectEqual(@as(usize, 1), rows.items.len);
    try testing.expectEqual(@as(i64, 10), m.pool.int_of(rows.items[0]));
    // Init must stay strictly read-only on perm_op_memo and reuse both B!Plus(1) and A!Plus(1).
    try testing.expectEqual(perm_before, m.perm_op_memo.count());
    var hits_after: u32 = 0;
    for (m.op_memo_stats.items) |st| hits_after += st.hits;
    try testing.expectEqual(total_hits + 2, hits_after);
}

test "T1634: same-phase cold sweep recovers via low-rate reprobe and caps no-hit scan probes" {
    const src =
        \\---- MODULE ColdRecovery ----
        \\EXTENDS Naturals
        \\F(x) == x + 1
        \\G(x) == x + 2
        \\ASSUME /\ F(1) = 2
        \\       /\ (\A i \in 2..300 : F(i) = i + 1)
        \\       /\ (\A j \in 1..200 : F(1) = 2)
        \\       /\ (\A k \in 1..2000 : G(k) = k + 2)
        \\====
    ;
    var tm: Model = undefined;
    try tm.init_in_place(gpa, src, "");
    defer tm.deinit(gpa);
    const m = &tm.env;
    m.assume_vm = false;
    try testing.expect(try m.check_assumptions() == null);
    // F recovered after 1-in-64 reprobe hit (>100 hits out of 200); G stopped admitting after 256.
    var f_hits: u32 = 0;
    var g_probes: u32 = 0;
    for (m.op_memo_stats.items) |st| {
        if (st.def == intern.invalid_id) continue;
        if (st.hits > 0) f_hits += st.hits else g_probes += st.probes;
    }
    try testing.expect(f_hits >= 130);
    // G(1..2000): 256 initial probes + ~27 low-rate reprobes (<< 2000) and perm cap bounded.
    try testing.expect(g_probes < 350);
    try testing.expect(m.perm_op_memo.count() < 600);
}

test "T1634: temporary LET scopes purge stats on rewind and reset_scratch" {
    const src =
        \\---- MODULE TempScopeStats ----
        \\EXTENDS Naturals
        \\Run(k) == LET H(x) == x + k IN H(1) + H(1) = 2 * (1 + k)
        \\ASSUME \A k \in 1..10 : Run(k)
        \\====
    ;
    var tm: Model = undefined;
    try tm.init_in_place(gpa, src, "");
    defer tm.deinit(gpa);
    const m = &tm.env;
    m.assume_vm = false;
    try testing.expect(try m.check_assumptions() == null);
    // After check_assumptions calls reset_scratch, zero temporary-scope stats may remain.
    for (m.op_memo_stats.items) |st| {
        if (st.def == intern.invalid_id) continue;
        try testing.expect(st.denv < m.cells_frozen);
    }
}

test "T1632: constant modular quantifier proves MC_sums_even in O(1) and preserves all hazards" {
    // Huge bound (10M) proves immediately without iterating 10M times, including negative ranges.
    const ok_src =
        \\---- MODULE SumsEvenProof ----
        \\EXTENDS Integers
        \\Even(x) == x % 2 = 0
        \\NatOverride == 0 .. 10000000
        \\T1 == \A x \in NatOverride : Even(x + x)
        \\T2 == \A x \in -5000000 .. 5000000 : (2 * x - 1) % 2 = 1
        \\T3 == \A x \in 0 .. 1000000 : \A y \in 0 .. 1000000 : (3 * x - 6 * y + 4) % 3 = 1
        \\Ignore(a, b) == b
        \\T4 == \A x \in 0 .. 1000000 : Ignore(1 \div 0, Even(x + x))
        \\T5 == \A x \in 1 .. 0 : (1 \div 0) = 0
        \\ASSUME T1
        \\ASSUME T2
        \\ASSUME T3
        \\ASSUME T4
        \\ASSUME T5
        \\====
    ;
    try check_assume_mode(ok_src, true, false);

    // Verify 32-bit overflow before modulo (x + x at 1073741824) is NOT swallowed!
    const ovf_src =
        \\---- MODULE SumsEvenOverflow ----
        \\EXTENDS Integers
        \\Even(x) == x % 2 = 0
        \\ASSUME \A x \in 1073741823 .. 1073741824 : Even(x + x)
        \\====
    ;
    try check_assume_mode(ovf_src, true, true);

    // Non-positive modulus must fail cleanly.
    const bad_mod =
        \\---- MODULE BadMod ----
        \\EXTENDS Integers
        \\ASSUME \A x \in 0 .. 10 : (x + x) % 0 = 0
        \\====
    ;
    try check_assume_mode(bad_mod, true, true);

    // Negatively-signed modulus must also fail cleanly.
    const neg_mod =
        \\---- MODULE NegMod ----
        \\EXTENDS Integers
        \\ASSUME \A x \in 0 .. 10 : (x + x) % (-2) = 0
        \\====
    ;
    try check_assume_mode(neg_mod, true, true);

    // False modular predicate must still fail (not be proven TRUE).
    const false_src =
        \\---- MODULE SumsEvenFalse ----
        \\EXTENDS Integers
        \\ASSUME \A x \in 0 .. 10 : (x + x) % 2 = 1
        \\====
    ;
    try check_assume_mode(false_src, true, true);

    // Effectful body must NOT be bypassed by proof.
    const eff_src =
        \\---- MODULE SumsEvenEffect ----
        \\EXTENDS Integers, TLC
        \\ASSUME TLCSet(8, 0) /\ (\A x \in 1 .. 5 : TLCSet(8, TLCGet(8) + 1) /\ (x + x) % 2 = 0)
        \\       /\ TLCGet(8) = 5
        \\====
    ;
    try check_assume_mode(eff_src, true, false);
}

test "T1633: sequence permutation membership adversarial soundness and T1632 cfg override" {
    // Adversarial cases: mixed-value comparison error, shadowed **, partial surjectivity, CHOOSE.
    const mixed_err =
        \\---- MODULE PermMixedErr ----
        \\EXTENDS Integers, Sequences
        \\Automorphisms(S) == { f \in [S -> S] : \A y \in S : \E x \in S : f[x] = y }
        \\f ** g == [x \in DOMAIN g |-> f[g[x]]]
        \\PermsOf(s) == { s ** f : f \in Automorphisms(DOMAIN s) }
        \\ASSUME <<1, "a">> \in PermsOf(<<1, 2>>)
        \\====
    ;
    try check_assume_mode(mixed_err, true, true);

    const shadowed_comp =
        \\---- MODULE PermShadowed ----
        \\EXTENDS Integers, Sequences
        \\Automorphisms(S) == { f \in [S -> S] : \A y \in S : \E x \in S : f[x] = y }
        \\f ** g == [x \in DOMAIN g |-> g[x]]
        \\NotPerms(s) == { s ** f : f \in Automorphisms(DOMAIN s) }
        \\ASSUME <<2, 1>> \in NotPerms(<<10, 20>>) /\ ~(<<20, 10>> \in NotPerms(<<10, 20>>))
        \\====
    ;
    try check_assume_mode(shadowed_comp, true, false);

    const partial_auto =
        \\---- MODULE PermPartial ----
        \\EXTENDS Integers, Sequences
        \\AllEndo(S) == { f \in [S -> S] : \E y \in S : \E x \in S : f[x] = y }
        \\f ** g == [x \in DOMAIN g |-> f[g[x]]]
        \\Images(s) == { s ** f : f \in AllEndo(DOMAIN s) }
        \\ASSUME <<1, 1>> \in Images(<<1, 2>>)
        \\====
    ;
    try check_assume_mode(partial_auto, true, false);

    const choose_perm =
        \\---- MODULE PermChoose ----
        \\EXTENDS Integers, Sequences
        \\Automorphisms(S) == { f \in [S -> S] : \A y \in S : \E x \in S : f[x] = y }
        \\f ** g == [x \in DOMAIN g |-> f[g[x]]]
        \\PermsOf(s) == { s ** f : f \in Automorphisms(DOMAIN s) }
        \\ASSUME (CHOOSE p \in PermsOf(<<2, 1>>) : p[1] = 1) = <<1, 2>>
        \\====
    ;
    try check_assume_mode(choose_perm, true, false);

    // Extra T1632/T1633 edge checks: Nat <- NatOverride, LET shadowing, Permutations(DOMAIN s),
    // string sequences, and non-sequence record fallback.
    const cfg_nat =
        \\CONSTANT
        \\  MaxNat = 5000000
        \\  Nat <- NatOverride
        \\
    ;
    const nat_src =
        \\---- MODULE NatOverrideSums ----
        \\EXTENDS Naturals
        \\CONSTANT MaxNat
        \\NatOverride == 0 .. MaxNat
        \\Even(x) == x % 2 = 0
        \\ASSUME \A x \in Nat : Even(x + x)
        \\ASSUME \A x \in 0 .. 100000 : LET x_inner == x + 1 IN (2 * x_inner) % 2 = 0
        \\====
    ;
    var tm_nat: Model = undefined;
    try tm_nat.init_in_place(gpa, nat_src, cfg_nat);
    defer tm_nat.deinit(gpa);
    try testing.expect(try tm_nat.env.check_assumptions() == null);

    const std_perm =
        \\---- MODULE StdPerm ----
        \\EXTENDS Integers, Sequences, TLC
        \\f ** g == [x \in DOMAIN g |-> f[g[x]]]
        \\PermsOf(s) == { s ** f : f \in Permutations(DOMAIN s) }
        \\ASSUME <<"b", "a", "b">> \in PermsOf(<<"a", "b", "b">>)
        \\ASSUME ~(<<"a", "a", "b">> \in PermsOf(<<"a", "b", "b">>))
        \\ASSUME [a |-> 2, b |-> 1] \in PermsOf([a |-> 1, b |-> 2])
        \\====
    ;
    try check_assume_mode(std_perm, true, false);
}
