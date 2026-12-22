//! Packed BFS wave E, G, 14, and 15 regression tests.
const std = @import("std");
const testing = std.testing;
const cfg_parser = @import("cfg_parser.zig");
const fpset_mod = @import("general_bfs_fpset.zig");
const general_bfs = @import("general_bfs.zig");
const parser = @import("parser.zig");
const th = @import("general_bfs_test_helpers.zig");
const types = @import("types.zig");
const value = @import("value.zig");
const FpSet128 = fpset_mod.FpSet128;
const run_general_bfs = general_bfs.run_general_bfs;

const wave_e_packed_spec =
    \\---- MODULE WaveEPacked ----
    \\EXTENDS Naturals, Sequences
    \\VARIABLES grid, clk, msg, done
    \\Proc == {1, 2}
    \\Init ==
    \\    /\ grid = [p \in Proc |-> [q \in Proc |-> 0]]
    \\    /\ clk = [p \in Proc |-> 0]
    \\    /\ msg = [p \in Proc |-> <<>>]
    \\    /\ done = {}
    \\Send(p, q) ==
    \\    /\ clk[p] < 3
    \\    /\ grid[p][q] < 2
    \\    /\ grid' = [grid EXCEPT ![p][q] = @ + 1]
    \\    /\ clk' = [clk EXCEPT ![p] = @ + 1]
    \\    /\ msg' = [msg EXCEPT ![q] = Append(@, p)]
    \\    /\ UNCHANGED done
    \\Recv(p) ==
    \\    /\ msg[p] # <<>>
    \\    /\ msg' = [msg EXCEPT ![p] = Tail(@)]
    \\    /\ done' = done \union {Head(msg[p])}
    \\    /\ UNCHANGED <<grid, clk>>
    \\Next ==
    \\    \/ \E p \in Proc : \E q \in Proc : Send(p, q)
    \\    \/ \E p \in Proc : Recv(p)
    \\Cap == \A p \in Proc : clk[p] <= 3
    \\TypeOK ==
    \\    /\ grid \in [Proc -> [Proc -> 0..2]]
    \\    /\ clk \in [Proc -> 0..3]
    \\    /\ \A p \in Proc : Len(msg[p]) <= 6
    \\    /\ done \subseteq Proc
    \\BadInv == \A p \in Proc : clk[p] < 3
    \\====
;

test "waveE: packed BFS w=1 vs w=4 parity, lock-free FpSet128, and fail_sid rollback" {
    const ok_cfg =
        "INIT Init\nNEXT Next\nCONSTRAINT Cap\nINVARIANT TypeOK\nCHECK_DEADLOCK FALSE\n";
    var m_ok: th.Model = undefined;
    try th.open_model(&m_ok, wave_e_packed_spec, ok_cfg);
    defer m_ok.deinit();
    var p4_ok = try th.expect_packed_parity(&m_ok, true);
    defer p4_ok.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, p4_ok.status);

    const bad_cfg =
        "INIT Init\nNEXT Next\nCONSTRAINT Cap\nINVARIANT TypeOK\n" ++
        "INVARIANT BadInv\nCHECK_DEADLOCK FALSE\n";
    var m_bad: th.Model = undefined;
    try th.open_model(&m_bad, wave_e_packed_spec, bad_cfg);
    defer m_bad.deinit();
    var p4_bad = try th.expect_packed_parity(&m_bad, true);
    defer p4_bad.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, p4_bad.status);
}

test "waveE: packed dynamic shape change restarts unpacked cleanly (w=1 vs w=4)" {
    const dyn_spec =
        \\---- MODULE WaveEDyn ----
        \\EXTENDS Naturals
        \\VARIABLES step, box
        \\Init == step = 0 /\ box = [i \in {1, 2} |-> i]
        \\Grow ==
        \\    /\ step < 6
        \\    /\ step' = step + 1
        \\    /\ box' = IF step < 2 THEN [box EXCEPT ![1] = @ + 1]
        \\               ELSE IF step = 2 THEN [a |-> step, b |-> 9]
        \\               ELSE [a |-> box.a + 1, b |-> box.b]
        \\Branch ==
        \\    /\ step < 4
        \\    /\ step' = step + 1
        \\    /\ box' = box
        \\Next == Grow \/ Branch
        \\Inv == step < 6
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var m: th.Model = undefined;
    try th.open_model(&m, dyn_spec, cfg);
    defer m.deinit();
    var ref = try th.run_packed_check(&m, 1, true, false, false);
    defer ref.deinit(testing.allocator);
    for ([_]u32{ 1, 4 }) |w| {
        var ck = try th.init_checker(&m, .{ .workers = w });
        defer ck.deinit();
        ck.parallel_min_frontier = 2;
        const f = try ck.run();
        try testing.expect(ck.packed_disabled and !ck.packed_active);
        var res = try ck.result(f);
        defer res.deinit(testing.allocator);
        try th.expect_results_exact(&ref, &res);
    }
}

test "waveE: incremental EXCEPT invariants, constraints, aliasing and fallback parity" {
    const inc_spec =
        \\---- MODULE WaveEInc ----
        \\EXTENDS Naturals
        \\VARIABLES f, lim, step
        \\Dom == {1, 2, 3}
        \\Init == f = [p \in Dom |-> 0] /\ lim = 2 /\ step = 0
        \\Bump(p) ==
        \\    /\ step < 4
        \\    /\ f' = [f EXCEPT ![p] = @ + 1]
        \\    /\ lim' = lim
        \\    /\ step' = step + 1
        \\Tighten ==
        \\    /\ step < 4
        \\    /\ lim > 1
        \\    /\ lim' = lim - 1
        \\    /\ UNCHANGED <<f, step>>
        \\Next == (\E p \in Dom : Bump(p)) \/ Tighten
        \\Keep == \A p \in Dom : f[p] <= 1
        \\InvAlias == \A p \in Dom : f[p] <= lim
        \\InvMix == (\A p \in Dom : f[p] <= 1) /\ (f \in [Dom -> 0..1])
        \\====
    ;
    const cfg =
        "INIT Init\nNEXT Next\nCONSTRAINT Keep\n" ++
        "INVARIANT InvAlias\nINVARIANT InvMix\nCHECK_DEADLOCK FALSE\n";
    var m: th.Model = undefined;
    try th.open_model(&m, inc_spec, cfg);
    defer m.deinit();
    var p4 = try th.expect_packed_parity(&m, false);
    defer p4.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, p4.status);
}

test "waveE: FpSet128 atomic_insert_level, strip_uncommitted, and mid-commit grow" {
    const gpa = testing.allocator;
    var fps = try FpSet128.init_mode(gpa, 64, false);
    defer fps.deinit(gpa);
    var i: u64 = 1;
    while (i <= 20) : (i += 1) {
        const fp: value.Fp128 = .{ .lo = i *% 0x9e3779b97f4a7c15, .hi = i *% 0xbf58476d1ce4e5b9 };
        try testing.expect(try fps.put(gpa, fp, @intCast(i - 1)) == null);
    }
    try fps.prepare_atomic(gpa, 16, 4);
    var local_ins: u32 = 0;
    const fp_new: value.Fp128 = .{ .lo = 0x1111222233334444, .hi = 0x5555666677778888 };
    const r1 = fps.atomic_insert_level(fp_new, 10, 4, &local_ins);
    try testing.expect(r1 == .inserted);
    const r2 = fps.atomic_insert_level(fp_new, 5, 4, &local_ins);
    try testing.expect(r2 == .cur_level and r2.cur_level.need_stage);
    const r3 = fps.atomic_insert_level(fp_new, 12, 4, &local_ins);
    try testing.expect(r3 == .cur_level and !r3.cur_level.need_stage);
    try fps.strip_uncommitted(gpa);
    try testing.expectEqual(@as(u32, 20), fps.size);
    try fps.prepare_atomic(gpa, 16, 4);
    try testing.expect(fps.atomic_lookup(fp_new, 1) == .miss);
    var grew = false;
    try testing.expect(try fps.commit_or_put(gpa, fp_new, 5, &grew));
    try testing.expect(!try fps.commit_or_put(gpa, fp_new, 10, &grew));
    try testing.expectEqual(@as(u32, 21), fps.size);
}

test "waveG: rehash_inits_packed handles non-power-of-two n_inits > 512" {
    const spec =
        \\---- MODULE RehashNonPow2 ----
        \\EXTENDS Integers
        \\VARIABLES x, f
        \\Init == x \in 1..600 /\ f = [i \in {1, 2} |-> 0]
        \\Next == x < 600 /\ x' = x + 1 /\ f' = [f EXCEPT ![1] = (@ + 1) % 2]
        \\Inv == x >= 1 /\ f[1] \in 0..1
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var m: th.Model = undefined;
    try th.open_model(&m, spec, cfg);
    defer m.deinit();
    var p4 = try th.expect_packed_parity(&m, false);
    defer p4.deinit(testing.allocator);
    try testing.expectEqual(@as(u64, 1199), p4.distinct);
    try testing.expectEqual(types.CheckStatus.ok, p4.status);
}

test "waveG: bitset_set packed BFS parity (bit-15, masked loops, idx2_field, Maximum, fallback)" {
    const spec =
        \\---- MODULE BitsetParity ----
        \\EXTENDS Integers
        \\VARIABLES msgs, a
        \\Univ == [type : {"a", "b"}, v : 0..9]
        \\Maximum(S) ==
        \\  LET Max[T \in SUBSET S] ==
        \\    IF T = {} THEN -1
        \\    ELSE LET n == CHOOSE x \in T : TRUE
        \\             r == Max[T \ {n}]
        \\         IN IF n >= r THEN n ELSE r
        \\  IN Max[S]
        \\Init == msgs = {[type |-> "a", v |-> 0]}
        \\     /\ a = [i \in {1, 2} |-> [j \in {1, 2} |-> [bal |-> 0]]]
        \\AddA == msgs' = msgs \union {[type |-> "a", v |-> 8]} /\ UNCHANGED a
        \\Step ==
        \\  /\ ~\E m \in msgs : m.type = "b" /\ m.v = 9
        \\  /\ \E m \in msgs :
        \\       /\ m.type = "a"
        \\       /\ a[1][2].bal <= m.v
        \\       /\ LET s == {k \in msgs : k.type = "a"}
        \\              mx == Maximum({k.v : k \in s})
        \\          IN /\ msgs' = msgs \union {[type |-> "b", v |-> mx]}
        \\             /\ a' = [a EXCEPT ![1][2].bal = mx + 1]
        \\Next == AddA \/ Step
        \\Inv == msgs \subseteq Univ /\ a[1][2].bal \in 0..9
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var m: th.Model = undefined;
    try th.open_model(&m, spec, cfg);
    defer m.deinit();
    var p4 = try th.expect_packed_parity(&m, false);
    defer p4.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, p4.status);
    try testing.expect(p4.distinct >= 6);

    const spec_bad =
        \\---- MODULE BitsetBad ----
        \\EXTENDS Integers
        \\VARIABLES msgs
        \\Univ == 0..17
        \\Init == msgs = {0, 15}
        \\Next == msgs' = msgs \union {99}
        \\Inv == msgs \subseteq Univ
        \\====
    ;
    var mb: th.Model = undefined;
    try th.open_model(&mb, spec_bad, cfg);
    defer mb.deinit();
    var b_ref = try th.run_packed_check(&mb, 1, true, false, false);
    defer b_ref.deinit(testing.allocator);
    var b_p1 = try th.run_packed_check(&mb, 1, false, false, false);
    defer b_p1.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, b_ref.status);
    try testing.expectEqual(types.CheckStatus.invariant, b_p1.status);
}

test "waveG: action composition (cdot), lazy filter_set, and UNION monotonic pruning" {
    const spec_cdot =
        \\---- MODULE CdotTest ----
        \\EXTENDS Integers
        \\VARIABLES x
        \\Init == x = 0
        \\Inc == x < 3 /\ x' = x + 1
        \\Next == (Inc \cdot Inc) \/ (x = 2 /\ x' = 3)
        \\Inv == x \in {0, 2, 3}
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var m1: th.Model = undefined;
    try th.open_model(&m1, spec_cdot, cfg);
    defer m1.deinit();
    var r1 = try th.run_packed_check(&m1, 1, false, false, false);
    defer r1.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r1.status);
    try testing.expectEqual(@as(u64, 3), r1.distinct);

    const spec_filter =
        \\---- MODULE LazyFilterMemo ----
        \\EXTENDS Integers, FiniteSets
        \\VARIABLES x
        \\F[p \in {1, 2}] == {k \in {p, p + 1} : k > 0}
        \\Init == x \in F[1] /\ 2 \in F[1]
        \\Next == x' \in F[2]
        \\Inv == x \in 1..3
        \\====
    ;
    var m2: th.Model = undefined;
    try th.open_model(&m2, spec_filter, cfg);
    defer m2.deinit();
    var r2 = try th.run_packed_check(&m2, 1, false, false, false);
    defer r2.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r2.status);
    try testing.expectEqual(@as(u64, 3), r2.distinct);

    const spec_union =
        \\---- MODULE UnionPrune ----
        \\EXTENDS Integers, Sequences
        \\VARIABLES s
        \\S == {ss \in UNION {[1..n -> 1..4] : n \in 0..5} :
        \\        \A i, j \in 1..Len(ss) : (i < j) => (ss[i] =< ss[j])}
        \\Init == s \in S
        \\Next == UNCHANGED s
        \\Inv == Len(s) <= 5
        \\====
    ;
    var m3: th.Model = undefined;
    try th.open_model(&m3, spec_union, cfg);
    defer m3.deinit();
    var r3 = try th.run_packed_check(&m3, 1, false, false, false);
    defer r3.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r3.status);
    try testing.expectEqual(@as(u64, 126), r3.distinct);
}

test "waveG: repeated ENABLED releases driver goals and unenumerable set still fails" {
    const spec_en =
        \\---- MODULE RepeatedEnabled ----
        \\EXTENDS Integers
        \\VARIABLES x
        \\Init == x \in 1..50
        \\Step == x > 0 /\ x' = x - 1
        \\Next == Step
        \\Prop == <>[](~ENABLED Step)
        \\====
    ;
    const cfg_en = "INIT Init\nNEXT Next\nPROPERTY Prop\nCHECK_DEADLOCK FALSE\n";
    var m1: th.Model = undefined;
    try th.open_model(&m1, spec_en, cfg_en);
    defer m1.deinit();
    var r1 = try th.run_packed_check(&m1, 1, false, false, false);
    defer r1.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r1.status);
    try testing.expectEqual(@as(u64, 51), r1.distinct);

    const spec_unenum =
        \\---- MODULE UnenumFilter ----
        \\EXTENDS Integers
        \\VARIABLES x
        \\Bad == {n \in Nat : n < 2}
        \\Init == x \in Bad
        \\Next == UNCHANGED x
        \\====
    ;
    const cfg_unenum = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    var m2: th.Model = undefined;
    try th.open_model(&m2, spec_unenum, cfg_unenum);
    defer m2.deinit();
    var r2 = try th.run_packed_check(&m2, 1, false, false, false);
    defer r2.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.runtime_error, r2.status);
}

test "waveG: FoldFunctionOnSet and FoldSet bare-operator lambda compile parallel-safe" {
    const stub_fse =
        \\---- MODULE FiniteSetsExt ----
        \\FoldSet(op(_, _), base, S) == base
        \\====
    ;
    const stub_fn =
        \\---- MODULE Functions ----
        \\FoldFunctionOnSet(op(_, _), base, f, S) == base
        \\====
    ;
    const spec =
        \\---- MODULE WaveGFold ----
        \\EXTENDS Integers, FiniteSetsExt, Functions
        \\VARIABLES f, x
        \\Dom == 1..3
        \\Init == f = [i \in Dom |-> 0] /\ x = 0
        \\Next == \E i \in Dom :
        \\  /\ f[i] < 2
        \\  /\ f' = [f EXCEPT ![i] = @ + 1]
        \\  /\ x' = FoldFunctionOnSet(+, 0, f, Dom) + FoldSet(+, 0, {k \in Dom : f[k] > 0})
        \\Inv == FoldFunctionOnSet(+, 0, f, Dom) <= 6 /\ x >= 0
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var m: th.Model = undefined;
    _ = try m.init();
    defer m.deinit();
    _ = try parser.parse_module(testing.allocator, &m.strings, &m.store, stub_fse);
    _ = try parser.parse_module(testing.allocator, &m.strings, &m.store, stub_fn);
    const root = try parser.parse_module(testing.allocator, &m.strings, &m.store, spec);
    try cfg_parser.parse(testing.allocator, &m.strings, cfg, &m.cfg);
    try m.start(root);
    try testing.expect(m.env.compiled.parallel_safe);
    var p4 = try th.expect_packed_parity(&m, false);
    defer p4.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, p4.status);
    try testing.expect(p4.distinct > 20);
}

test "wave14: forall_set_grow packed, DirectSym moving nodes, and worker self-loop dedup" {
    // 1. Packed forall_set_grow catches violation on newly added element AND shrinking mono var.
    const spec_grow =
        \\---- MODULE Wave14Grow ----
        \\EXTENDS Integers
        \\VARIABLES vs, es
        \\Init == vs = {1, 2} /\ es = {<<1, 2>>}
        \\Next ==
        \\  \/ (es' = es \cup {<<2, 3>>} /\ vs' = vs)
        \\  \/ (vs' = vs \cup {3} /\ es' = es)
        \\Inv == \A e \in es : {e[1], e[2]} \subseteq vs
        \\====
    ;
    const cfg_grow = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var mg: th.Model = undefined;
    try th.open_model(&mg, spec_grow, cfg_grow);
    defer mg.deinit();
    var rg_ref = try th.run_packed_check(&mg, 1, true, false, false);
    defer rg_ref.deinit(testing.allocator);
    var rg_p4 = try th.run_packed_check(&mg, 4, false, true, false);
    defer rg_p4.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, rg_ref.status);
    try testing.expectEqual(types.CheckStatus.invariant, rg_p4.status);

    // 2. DirectSym moving-node subset hashing matches serial oracle on mixed fixed/moving vars.
    const spec_sym =
        \\---- MODULE Wave14Sym ----
        \\EXTENDS Integers, TLC
        \\CONSTANTS A
        \\VARIABLES fixed, moving
        \\Sym == Permutations(A)
        \\Init == fixed = 0 /\ moving = [a \in A |-> 0]
        \\Next ==
        \\  \E a \in A :
        \\    /\ moving[a] < 2
        \\    /\ moving' = [moving EXCEPT ![a] = @ + 1]
        \\    /\ fixed' = (fixed + 1) % 3
        \\====
    ;
    const cfg_sym =
        "CONSTANTS A = {a1, a2, a3}\nSYMMETRY Sym\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    var ms: th.Model = undefined;
    try th.open_model(&ms, spec_sym, cfg_sym);
    defer ms.deinit();
    var rs1 = try th.run_packed_check(&ms, 1, false, false, false);
    defer rs1.deinit(testing.allocator);
    var rs4 = try th.run_packed_check(&ms, 4, false, false, false);
    defer rs4.deinit(testing.allocator);
    try th.expect_results_exact(&rs1, &rs4);
    try testing.expectEqual(types.CheckStatus.ok, rs1.status);

    // 3. Record-mode worker self-loop + duplicate-edge dedup preserves exact generated & distinct.
    const spec_rec =
        \\---- MODULE Wave14SelfDedup ----
        \\EXTENDS Integers
        \\VARIABLES x
        \\Init == x = 0
        \\Next == \E i \in 1..4 :
        \\  \/ (x < 5 /\ x' = x + 1)
        \\  \/ UNCHANGED x
        \\====
    ;
    const cfg_rec = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    var mr: th.Model = undefined;
    try th.open_model(&mr, spec_rec, cfg_rec);
    defer mr.deinit();
    var g1 = types.CsrGraph.init_empty();
    defer g1.deinit(testing.allocator);
    var rr1 = try run_general_bfs(
        testing.allocator,
        &mr.env,
        .{ .workers = 1, .check_deadlock = false },
        &g1,
    );
    defer rr1.deinit(testing.allocator);
    var g4 = types.CsrGraph.init_empty();
    defer g4.deinit(testing.allocator);
    var rr4 = try run_general_bfs(
        testing.allocator,
        &mr.env,
        .{ .workers = 4, .check_deadlock = false },
        &g4,
    );
    defer rr4.deinit(testing.allocator);
    try th.expect_results_exact(&rr1, &rr4);
    try testing.expectEqual(@as(u64, 6), rr4.distinct);
    try testing.expectEqual(@as(u64, 45), rr4.generated);
}

test "wave15: const record folding, bitset quant unrolling, and field-in-set mask parity" {
    const spec =
        \\---- MODULE Wave15BitsetUnroll ----
        \\EXTENDS Integers, FiniteSets
        \\VARIABLES msgs, dec
        \\Acc == {1, 2, 3}
        \\Bal == {0, 1}
        \\Maj == {S \in SUBSET Acc : Cardinality(S) = 2}
        \\Msg == [type : {"p1b", "p2a"}, acc : Acc, bal : Bal]
        \\Init == msgs = {[type |-> "p1b", acc |-> 1, bal |-> 0]} /\ dec = FALSE
        \\Send1b(a, b) ==
        \\  /\ msgs' = msgs \cup {[type |-> "p1b", acc |-> a, bal |-> b]}
        \\  /\ UNCHANGED dec
        \\Phase2a(b) ==
        \\  /\ ~\E m \in msgs : m.type = "p2a" /\ m.bal = b
        \\  /\ \E MS \in Maj :
        \\       /\ \A ac \in MS : [type |-> "p1b", acc |-> ac, bal |-> b] \in msgs
        \\       /\ \E m \in msgs : m.type = "p1b" /\ m.acc \in MS /\ m.bal = b
        \\  /\ msgs' = msgs \cup {[type |-> "p2a", acc |-> 1, bal |-> b]}
        \\  /\ dec' = TRUE
        \\Next == (\E a \in Acc, b \in Bal : Send1b(a, b)) \/ (\E b \in Bal : Phase2a(b))
        \\Inv == msgs \subseteq Msg /\ (dec => \E m \in msgs : m.type = "p2a")
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var m: th.Model = undefined;
    try th.open_model(&m, spec, cfg);
    defer m.deinit();
    var p4 = try th.expect_packed_parity(&m, false);
    defer p4.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, p4.status);
    try testing.expect(p4.distinct >= 30);
}

fn expect_audit_case(
    spec: []const u8,
    cfg: []const u8,
    want_status: types.CheckStatus,
    want_distinct: ?u64,
) !void {
    var m: th.Model = undefined;
    try th.open_model(&m, spec, cfg);
    defer m.deinit();
    var r = try m.check(.{ .workers = 1, .check_deadlock = false });
    defer r.deinit(testing.allocator);
    try testing.expectEqual(want_status, r.status);
    if (want_distinct) |d| try testing.expectEqual(d, r.distinct);
}

test "Neon audit: primed LET thunk cache and lifted recursive LET phase" {
    const r3b =
        \\---- MODULE AuditR3b ----
        \\EXTENDS Naturals
        \\VARIABLES x, y, z
        \\Init == x = 0 /\ y = {} /\ z = 0
        \\Next ==
        \\  /\ z' = z
        \\  /\ LET a == { k \in {1, 2} : k = x' }
        \\     IN \/ (x' = 1 /\ y' = a) \/ (x' = 2 /\ y' = a)
        \\Inv == (x = 0 /\ y = {}) \/ (y = {x})
        \\====
    ;
    try expect_audit_case(r3b, "INIT Init\nNEXT Next\nINVARIANT Inv\n", .ok, 3);
    const r1b =
        \\---- MODULE AuditR1b ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = 1 - x
        \\ActProp == LET RECURSIVE F(_) F(n) == IF n = 0 THEN x ELSE F(n - 1) IN (F(1))' = x'
        \\BoxAct == [][ActProp]_x
        \\====
    ;
    try expect_audit_case(r1b, "INIT Init\nNEXT Next\nPROPERTY BoxAct\n", .ok, 2);
    const r1c =
        \\---- MODULE AuditR1c ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = 1 - x
        \\AC == LET RECURSIVE F(_) F(n) == IF n = 0 THEN x ELSE F(n - 1) IN (F(1))' = x'
        \\====
    ;
    try expect_audit_case(r1c, "INIT Init\nNEXT Next\nACTION_CONSTRAINT AC\n", .ok, 2);
}

test "Neon audit: guard hoist, dispatch index, one-point, and ENABLED error order" {
    const r4a =
        \\---- MODULE AuditR4a ----
        \\EXTENDS Naturals, Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Next == \E p \in {1, 2} : (1 \div 0) = 1 /\ x = 99 /\ x' = p
        \\====
    ;
    try expect_audit_case(r4a, "INIT Init\nNEXT Next\n", .runtime_error, null);
    const r4c =
        \\---- MODULE AuditR4c ----
        \\EXTENDS Naturals, Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Next == (1 \div 0) = 1 /\ x = 99 /\ x' = 1
        \\====
    ;
    try expect_audit_case(r4c, "INIT Init\nNEXT Next\n", .runtime_error, null);
    const r5 =
        \\---- MODULE AuditR5 ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = x
        \\Inv == ~(\E p \in {1, 2} : p /\ (p = 99))
        \\====
    ;
    try expect_audit_case(r5, "INIT Init\nNEXT Next\nINVARIANT Inv\n", .runtime_error, null);
    const r6 =
        \\---- MODULE AuditR6 ----
        \\EXTENDS Naturals, Integers
        \\VARIABLES x, s
        \\Init == x = 0 /\ s = {1, 2}
        \\A == \E y \in { z \in s : z = 1 \/ (1 \div 0 = 0) } : x' = y /\ s' = s
        \\Next == x' = x /\ s' = s
        \\Inv == ENABLED A
        \\====
    ;
    try expect_audit_case(r6, "INIT Init\nNEXT Next\nINVARIANT Inv\n", .runtime_error, null);
}
