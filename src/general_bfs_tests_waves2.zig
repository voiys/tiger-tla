//! Packed BFS wave 16, 17, 19, 21, 22, and 30 regression tests.
const std = @import("std");
const testing = std.testing;
const fpset_mod = @import("general_bfs_fpset.zig");
const general_bfs = @import("general_bfs.zig");
const test_support = @import("test_support.zig");
const th = @import("general_bfs_test_helpers.zig");
const types = @import("types.zig");
const value = @import("value.zig");
const ValueId = value.ValueId;
const FpSet128 = fpset_mod.FpSet128;
const AtomicInsertResult = fpset_mod.AtomicInsertResult;
const Checker = general_bfs.Checker;
const max_sym_elems = general_bfs.max_sym_elems;

test "wave16: DirectSym fp_flat_unordered distinguishes singletons and small groups" {
    const spec =
        \\---- MODULE Wave16DirectSymSingleton ----
        \\EXTENDS Integers, TLC
        \\CONSTANT Nodes
        \\VARIABLES net, fcn
        \\Sym == IF Nodes /= {} THEN Permutations(Nodes) ELSE {}
        \\Init ==
        \\  /\ net = [n \in Nodes |-> {}]
        \\  /\ fcn = [n \in Nodes |-> [k \in {n} |-> [v |-> 0]]]
        \\Next ==
        \\  \E a \in Nodes, b \in Nodes, t \in 1..3 :
        \\    \/ /\ net' = [net EXCEPT ![a] = {[from |-> b, now |-> t]}]
        \\       /\ UNCHANGED fcn
        \\    \/ /\ fcn' = [fcn EXCEPT ![a] = [k \in {b} |-> [v |-> t]]]
        \\       /\ UNCHANGED net
        \\====
    ;
    const cfg =
        "CONSTANT Nodes = {n1, n2}\nINIT Init\nNEXT Next\nSYMMETRY Sym\nCHECK_DEADLOCK FALSE\n";
    var m: th.Model = undefined;
    try th.open_model(&m, spec, cfg);
    defer m.deinit();

    _ = try th.expect_fp_parity(&m, 40);
}

test "wave16: Assert and pure LAMBDA stay parallel-safe; failing Assert reports rc=14" {
    const ok_spec =
        \\---- MODULE Wave16ParAssertLambda ----
        \\EXTENDS Integers, Sequences, TLC
        \\VARIABLE s
        \\Init == s = <<1, 2, 3>>
        \\Next ==
        \\  /\ Assert(Len(s) >= 1, "non-empty")
        \\  /\ \E v \in 1..3 :
        \\       LET f == SelectSeq(Append(s, v), LAMBDA x : x <= 3) IN
        \\       Len(f) <= 4 /\ s' = f
        \\====
    ;
    var m_ok: th.Model = undefined;
    try th.open_model(&m_ok, ok_spec, "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n");
    defer m_ok.deinit();
    try testing.expect(m_ok.env.compiled.parallel_safe);
    var r1 = try m_ok.check(.{ .check_deadlock = false, .workers = 1 });
    defer r1.deinit(testing.allocator);
    var r4 = try m_ok.check(.{ .check_deadlock = false, .workers = 4 });
    defer r4.deinit(testing.allocator);
    try th.expect_results_exact(&r1, &r4);
    try testing.expectEqual(types.CheckStatus.ok, r4.status);

    const fail_spec =
        \\---- MODULE Wave16FailAssert ----
        \\EXTENDS Integers, TLC
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x < 3 /\ Assert(x < 2, "boom") /\ x' = x + 1
        \\====
    ;
    var m_fail: th.Model = undefined;
    try th.open_model(&m_fail, fail_spec, "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n");
    defer m_fail.deinit();
    try testing.expect(m_fail.env.compiled.parallel_safe);
    var rf4 = try m_fail.check(.{ .check_deadlock = false, .workers = 4 });
    defer rf4.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.assertion, rf4.status);
    try testing.expect(rf4.trace_text != null and rf4.trace_text.?.len > 0);

    const impure_spec =
        \\---- MODULE Wave16ImpureLambda ----
        \\EXTENDS Integers, Sequences, TLC
        \\VARIABLE s
        \\Init == s = <<1, 2>>
        \\Next == s' = SelectSeq(s, LAMBDA x : TLCSet(1, x) /\ x > 0)
        \\====
    ;
    var m_imp: th.Model = undefined;
    try th.open_model(&m_imp, impure_spec, "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n");
    defer m_imp.deinit();
    try testing.expect(!m_imp.env.compiled.parallel_safe);
}

test "wave17: Orbit-Delta DirectSym parity (S2xS3, exact_keys, atomic FP, sym+record)" {
    const spec =
        \\---- MODULE Wave17OrbitDeltaSym ----
        \\EXTENDS Integers, TLC
        \\CONSTANTS A, B
        \\VARIABLES f, s, r, x
        \\vars == <<f, s, r, x>>
        \\Sym == Permutations(A) \cup Permutations(B)
        \\Init ==
        \\  /\ f = [a \in A |-> [k |-> a, vals |-> {}]]
        \\  /\ s = {}
        \\  /\ r = [b \in B |-> 0]
        \\  /\ x = 0
        \\Next ==
        \\  \/ \E a \in A, b \in B :
        \\       /\ f' = [f EXCEPT ![a].vals = @ \cup {b}]
        \\       /\ s' = s \cup {<<a, b>>}
        \\       /\ r' = [r EXCEPT ![b] = (@ + 1) % 2]
        \\       /\ x' = (x + 1) % 3
        \\  \/ \E a \in A :
        \\       /\ f' = [f EXCEPT ![a].vals = {}]
        \\       /\ UNCHANGED <<s, r, x>>
        \\Spec == Init /\ [][Next]_vars
        \\AlwaysOk == [](x \in 0..2)
        \\====
    ;
    const cfg =
        \\CONSTANT A = {a1, a2}
        \\CONSTANT B = {b1, b2, b3}
        \\INIT Init
        \\NEXT Next
        \\SYMMETRY Sym
        \\CHECK_DEADLOCK FALSE
        \\
    ;
    var m: th.Model = undefined;
    try th.open_model(&m, spec, cfg);
    defer m.deinit();

    const exact_distinct = try th.expect_fp_parity(&m, 20);

    // Also exercise record_graph=true under DirectSym (regression for Ex_BRAF w=8).
    var r_rec1 = try m.check(.{ .check_deadlock = false, .workers = 1, .record_graph = true });
    defer r_rec1.deinit(testing.allocator);
    var r_rec4 = try m.check(.{ .check_deadlock = false, .workers = 4, .record_graph = true });
    defer r_rec4.deinit(testing.allocator);
    try testing.expectEqual(exact_distinct, r_rec1.distinct);
    try testing.expectEqual(exact_distinct, r_rec4.distinct);

    // Direct bit-for-bit parity check:
    // 1) canonical_fp_small_delta == canonical_fp_small on every successor
    // 2) canonical_fp_small is bit-for-bit invariant under every permutation in S2 x S3.
    var ck = try th.init_checker(&m, .{ .check_deadlock = false, .workers = 1 });
    defer ck.deinit();
    try ck.load_symmetry();
    try testing.expectEqual(@as(u8, 12), ck.direct_sym.small_m);
    var inits: std.ArrayList(ValueId) = .empty;
    defer inits.deinit(testing.allocator);
    try m.env.eval_init(&inits);
    const nv = m.env.var_count();
    const cur = inits.items[0..nv];
    var succs: std.ArrayList(ValueId) = .empty;
    defer succs.deinit(testing.allocator);
    var acts: std.ArrayList(u32) = .empty;
    defer acts.deinit(testing.allocator);
    try m.env.eval_next(cur, &succs, &acts);
    try testing.expect(acts.items.len > 0);
    const b_perms = [6][3]u8{
        .{ 0, 1, 2 }, .{ 0, 2, 1 }, .{ 1, 0, 2 },
        .{ 1, 2, 0 }, .{ 2, 0, 1 }, .{ 2, 1, 0 },
    };
    var perm_buf: [8]ValueId = undefined;
    var fwd: [max_sym_elems]u8 = @splat(0);
    for (0..acts.items.len) |i| {
        const nxt = succs.items[i * nv ..][0..nv];
        const fp_delta = (try ck.direct_sym.canonical_fp_small_delta(&ck, 0, cur, nxt)).?;
        const fp_full = (try ck.direct_sym.canonical_fp_small(&ck, nxt)).?;
        try testing.expectEqual(fp_full, fp_delta);
        for (0..2) |sw| {
            for (b_perms) |bp| {
                fwd[0] = @intCast(sw);
                fwd[1] = @intCast(1 - sw);
                fwd[2] = bp[0];
                fwd[3] = bp[1];
                fwd[4] = bp[2];
                for (0..nv) |v_idx| {
                    perm_buf[v_idx] = try ck.direct_sym.permute_fwd(&ck, nxt[v_idx], &fwd);
                }
                const fp_perm = (try ck.direct_sym.canonical_fp_small(&ck, perm_buf[0..nv])).?;
                try testing.expectEqual(fp_full, fp_perm);
            }
        }
    }
}

test "wave19: FlatSlotSym SIMD parent delta parity and parallel batch prefetch" {
    const tla =
        \\---- MODULE Wave19SymFlat ----
        \\EXTENDS Integers, TLC
        \\CONSTANT N
        \\VARIABLES pc, box, active
        \\Init ==
        \\  /\ pc = [n \in N |-> 0]
        \\  /\ box = [n \in N |-> n]
        \\  /\ active = {}
        \\Step(n) ==
        \\  /\ pc[n] < 2
        \\  /\ pc' = [pc EXCEPT ![n] = @ + 1]
        \\  /\ \E m \in N : box' = [box EXCEPT ![n] = m]
        \\  /\ active' = IF pc[n] = 0 THEN active \cup {n} ELSE active \ {n}
        \\Next == \E n \in N : Step(n)
        \\Sym == Permutations(N)
        \\====
    ;
    const cfg = "CONSTANT N = {n1, n2, n3}\nSYMMETRY Sym\nINIT Init\nNEXT Next\n";
    var m: th.Model = undefined;
    try th.open_model(&m, tla, cfg);
    defer m.deinit();
    var r_exact = try m.check(.{ .check_deadlock = false, .workers = 1, .exact_keys = true });
    defer r_exact.deinit(testing.allocator);
    var r_1w = try m.check(.{ .check_deadlock = false, .workers = 1 });
    defer r_1w.deinit(testing.allocator);
    var r_4w = try m.check(.{ .check_deadlock = false, .workers = 4 });
    defer r_4w.deinit(testing.allocator);
    var r_rec4 = try m.check(.{ .check_deadlock = false, .workers = 4, .record_graph = true });
    defer r_rec4.deinit(testing.allocator);
    try testing.expect(r_exact.distinct > 50);
    try testing.expectEqual(r_exact.distinct, r_1w.distinct);
    try testing.expectEqual(r_exact.distinct, r_4w.distinct);
    try testing.expectEqual(r_exact.distinct, r_rec4.distinct);
}

test "wave21 r3 unpacked parallel shared_curr jit" {
    const tla =
        \\---- MODULE W21R3Unpacked ----
        \\EXTENDS Integers, Sequences, FiniteSets
        \\VARIABLES nodes, active, dyn
        \\Init ==
        \\  /\ nodes = [i \in {1, 2, 3} |-> [term |-> 0, log |-> <<1>>]]
        \\  /\ active = {}
        \\  /\ dyn = [k |-> 0]
        \\Next ==
        \\  \E i \in {1, 2, 3} :
        \\    \/ /\ Len(nodes[i].log) < 3
        \\       /\ nodes' = [nodes EXCEPT ![i].term = nodes[i].term + 1,
        \\                                 ![i].log = Append(nodes[i].log, Head(nodes[i].log) + 1)]
        \\       /\ active' = active \cup {i}
        \\       /\ dyn' = IF i = 1 THEN [k |-> nodes[i].term]
        \\                        ELSE [a |-> i, b |-> Len(nodes[i].log)]
        \\    \/ /\ i \in active
        \\       /\ nodes' = nodes
        \\       /\ active' = active \ {i}
        \\       /\ dyn' = [k |-> Cardinality(active)]
        \\Inv == \A i \in {1, 2, 3} :
        \\  /\ nodes[i].term <= 4
        \\  /\ Len(nodes[i].log) <= 3
        \\  /\ Head(nodes[i].log) = 1
        \\  /\ Cardinality(active) <= 3
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    var m1: th.Model = undefined;
    try th.open_model(&m1, tla, cfg);
    defer m1.deinit();
    var r1 = try m1.check(.{ .check_deadlock = false, .workers = 1, .exact_keys = true });
    defer r1.deinit(testing.allocator);

    var m4: th.Model = undefined;
    try th.open_model(&m4, tla, cfg);
    defer m4.deinit();
    try m4.env.compiled.ensure_jit(testing.allocator, &m4.env.pool);
    var r4 = try m4.check(.{ .check_deadlock = false, .workers = 4 });
    defer r4.deinit(testing.allocator);
    try testing.expect(r1.distinct > 50);
    try testing.expectEqual(r1.distinct, r4.distinct);
    try testing.expectEqual(r1.generated, r4.generated);
}

test "wave22: higher-order action op_def/op_lambda purity does not panic" {
    const tla =
        \\---- MODULE W22HoPurity ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLES q, n
        \\MapSeq(s, Op(_)) == [i \in DOMAIN s |-> Op(s[i])]
        \\Inc(x) == x + 1
        \\NextInc(x) == x + n'
        \\Doubled == MapSeq(q, LAMBDA x : 2 * x)
        \\Bumped == MapSeq(q, Inc)
        \\Shifted == MapSeq(q, LAMBDA x : x + n')
        \\Pushed == MapSeq(q, NextInc)
        \\Init == q = <<1, 2>> /\ n = 0
        \\Next == /\ n < 3
        \\        /\ n' = n + 1
        \\        /\ q' = IF Len(Shifted) = Len(Pushed) /\ Shifted = Pushed
        \\                THEN Append(Doubled, n + 1)
        \\                ELSE q
        \\Inv == \A i \in DOMAIN q : Doubled[i] = 2 * q[i] /\ Bumped[i] = q[i] + 1
        \\====
    ;
    var m: th.Model = undefined;
    try th.open_model(&m, tla, test_support.cfg_init_next_inv);
    defer m.deinit();
    var r = try m.check(.{ .check_deadlock = false, .workers = 1 });
    defer r.deinit(testing.allocator);
    try testing.expect(r.status == .ok);
    try testing.expectEqual(@as(u64, 4), r.distinct);
    try testing.expectEqual(@as(u64, 4), r.generated);
}

test "wave22: DyadicRationals Reduce(0, 0) fails cleanly without gcd panic" {
    const tla =
        \\---- MODULE W22DyrReduceZero ----
        \\EXTENDS DyadicRationals, Integers
        \\VARIABLE x
        \\Init == x = 2
        \\Next == x > 0 /\ x' = x - 1
        \\Inv == x > 0 \/ Half([num |-> 0, den |-> x]) = Zero
        \\====
    ;
    var m: th.Model = undefined;
    try th.open_model(&m, tla, test_support.cfg_init_next_inv);
    defer m.deinit();
    var r = try m.check(.{ .check_deadlock = false, .workers = 1 });
    defer r.deinit(testing.allocator);
    try testing.expect(r.status == .runtime_error);
    try testing.expectEqual(@as(u64, 3), r.distinct);
}

test "wave22: nested parameterized INSTANCE ENABLED guards scratch env cells" {
    const tla =
        \\---- MODULE W22InstNested ----
        \\EXTENDS Naturals
        \\---- MODULE Level2 ----
        \\EXTENDS Naturals
        \\CONSTANT c2
        \\VARIABLE v2
        \\Step2 == v2' = v2 + c2
        \\CanStep2 == ENABLED Step2
        \\====
        \\---- MODULE Level1 ----
        \\EXTENDS Naturals
        \\CONSTANT c1
        \\VARIABLE v1
        \\J(p2) == INSTANCE Level2 WITH c2 <- c1 * 10 + p2, v2 <- v1 + 1
        \\====
        \\VARIABLE x
        \\I(p1) == INSTANCE Level1 WITH c1 <- p1, v1 <- x
        \\Init == x = 0
        \\Next == x < 3 /\ x' = x + 1
        \\Inv == I(1)!J(2)!CanStep2
        \\====
    ;
    var m: th.Model = undefined;
    try th.open_model(&m, tla, test_support.cfg_init_next_inv);
    defer m.deinit();
    var r = try m.check(.{ .check_deadlock = false, .workers = 1 });
    defer r.deinit(testing.allocator);
    try testing.expect(r.status == .ok);
    try testing.expectEqual(@as(u64, 4), r.distinct);
}

test "wave22: trace replay matches compiled streaming SUBSET successor order" {
    const tla =
        \\---- MODULE W22SubsetReplay ----
        \\EXTENDS FiniteSets
        \\VARIABLES east, west, boat
        \\People == {"m1", "m2", "c1", "c2"}
        \\Init == east = People /\ west = {} /\ boat = "E"
        \\Next ==
        \\  IF boat = "E"
        \\  THEN \E g \in SUBSET east :
        \\         /\ Cardinality(g) \in {1, 2}
        \\         /\ east' = east \ g
        \\         /\ west' = west \cup g
        \\         /\ boat' = "W"
        \\  ELSE \E g \in SUBSET west :
        \\         /\ Cardinality(g) \in {1, 2}
        \\         /\ west' = west \ g
        \\         /\ east' = east \cup g
        \\         /\ boat' = "E"
        \\Inv == west /= People
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    var m1: th.Model = undefined;
    try th.open_model(&m1, tla, cfg);
    defer m1.deinit();
    var r1 = try m1.check(.{ .check_deadlock = false, .workers = 1 });
    defer r1.deinit(testing.allocator);
    try testing.expect(r1.status == .invariant);
    try testing.expect(r1.trace_text != null);
    try testing.expect(r1.trace_text.?.len > 0);

    var m4: th.Model = undefined;
    try th.open_model(&m4, tla, cfg);
    defer m4.deinit();
    var r4 = try m4.check(.{ .check_deadlock = false, .workers = 4 });
    defer r4.deinit(testing.allocator);
    try testing.expect(r4.status == .invariant);
    try testing.expect(r4.trace_text != null);
    try testing.expectEqual(r1.depth, r4.depth);
}

test "wave22: parallel packed record commit matches 1w exact states, edges, and strip_uncommitted" {
    const gpa = testing.allocator;
    // 1. FpSet128.strip_uncommitted preserves saved IDs when save_ids == true.
    var fps = try FpSet128.init_mode(gpa, 64, true);
    defer fps.deinit(gpa);
    const fp1: value.Fp128 = .{ .lo = 0x101, .hi = 0x202 };
    const fp2: value.Fp128 = .{ .lo = 0x303, .hi = 0x404 };
    try testing.expect(try fps.put(gpa, fp1, 7) == null);
    try fps.prepare_atomic(gpa, 8, 2);
    var local_ins: u32 = 0;
    try testing.expectEqual(
        AtomicInsertResult{ .old_level = 7 },
        fps.atomic_insert_level(fp1, 1, 2, &local_ins),
    );
    try testing.expect(fps.atomic_insert_level(fp2, 1, 2, &local_ins) == .inserted);
    try fps.strip_uncommitted(gpa);
    try testing.expectEqual(@as(?u32, 7), fps.get(fp1));
    try testing.expectEqual(@as(?u32, null), fps.get(fp2));

    // 2. Parallel packed record BFS (> 256 succs/level) matches 1w exact state & edge counts.
    const tla =
        \\---- MODULE W22ParRecord ----
        \\EXTENDS Integers
        \\VARIABLES x, y
        \\Init == x \in 0..19 /\ y = 0
        \\Next ==
        \\  \/ /\ x < 19 /\ x' = x + 1 /\ y' = (y + 1) % 25
        \\  \/ /\ x > 0 /\ x' = x - 1 /\ y' = y
        \\  \/ /\ y < 24 /\ x' = x /\ y' = y + 1
        \\Inv == x \in 0..19 /\ y \in 0..24
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var m1: th.Model = undefined;
    try th.open_model(&m1, tla, cfg);
    defer m1.deinit();
    var c1 = try Checker.init(
        gpa,
        &m1.env,
        .{ .check_deadlock = false, .workers = 1 },
        true,
        true,
        null,
    );
    defer c1.deinit();
    c1.allow_packed_record = true;
    const f1 = try c1.run();
    try testing.expect(f1.status == .ok);
    try testing.expect(c1.packed_active);

    var m4: th.Model = undefined;
    try th.open_model(&m4, tla, cfg);
    defer m4.deinit();
    var c4 = try Checker.init(
        gpa,
        &m4.env,
        .{ .check_deadlock = false, .workers = 4 },
        true,
        true,
        null,
    );
    defer c4.deinit();
    c4.allow_packed_record = true;
    c4.parallel_min_frontier = 16;
    const f4 = try c4.run();
    try testing.expect(f4.status == .ok);
    try testing.expect(c4.packed_active);
    try testing.expectEqual(c1.count(), c4.count());
    try testing.expectEqual(c1.generated, c4.generated);
    try testing.expectEqual(c1.edge_to.items.len, c4.edge_to.items.len);
    try testing.expectEqualSlices(u32, c1.edge_deg.items, c4.edge_deg.items);
}

test "wave22: PackedCode remaps SortSeq and SelectSeq jump targets" {
    const tla =
        \\---- MODULE W22PackedHoSeq ----
        \\EXTENDS Integers, Sequences, TLC
        \\VARIABLES x, inbox
        \\Init == x = 0 /\ inbox = [i \in {0, 1} |-> <<1, 2>>]
        \\Next == x < 2 /\ x' = x + 1 /\ inbox' = inbox
        \\Inv ==
        \\  /\ x \in Any
        \\  /\ SortSeq(<<x, 1>>, <) \in {<<0, 1>>, <<1, 1>>, <<1, 2>>}
        \\  /\ Len(SelectSeq(inbox[0], LAMBDA v : v > 1)) = 1
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var m: th.Model = undefined;
    try th.open_model(&m, tla, cfg);
    defer m.deinit();
    var c = try th.init_checker(&m, .{ .check_deadlock = false, .workers = 2 });
    defer c.deinit();
    const f = try c.run();
    try testing.expect(f.status == .ok);
    try testing.expect(c.packed_active);
    try testing.expectEqual(@as(u32, 3), c.count());
}

test "wave30: x86_64 JIT batch resets st_inited between Tier A load_var and Tier B loop" {
    const tla =
        \\---- MODULE W30BatchStInited ----
        \\EXTENDS Integers, Sequences
        \\VARIABLES node, pending
        \\Init ==
        \\    /\ node = [r \in {1, 2} |-> [flag |-> (r = 2), val |-> 0, sub |-> <<0>>]]
        \\    /\ pending = <<1, 2>>
        \\Act(self) ==
        \\    /\ node[self].sub[1] = 0
        \\    /\ node[self].val = 0
        \\    /\ node[self].flag
        \\    /\ Len(SelectSeq(pending, LAMBDA c : c > 0)) > 0
        \\    /\ node' = [node EXCEPT ![self].val = self]
        \\    /\ pending' = pending
        \\Next == \E self \in {1, 2} : Act(self)
        \\TypeOK == \A r \in {1, 2} : node[r].val \in {0, r}
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nCHECK_DEADLOCK FALSE\n";
    var m: th.Model = undefined;
    try th.open_model(&m, tla, cfg);
    defer m.deinit();
    var c = try th.init_checker(&m, .{ .check_deadlock = false, .workers = 1 });
    defer c.deinit();
    c.vm.interp_steps = 300_000;
    const f = try c.run();
    try testing.expect(f.status == .ok);
    try testing.expect(c.packed_active);
    try testing.expect(c.packed_code.jit_tried);
    try testing.expectEqual(@as(u32, 2), c.count());
}

test "wave30: bound variable or param before VARIABLE decl is allowed, after is rejected" {
    const ok_tla =
        \\---- MODULE W30DeclOrderOk ----
        \\EXTENDS Integers, Sequences
        \\SeqToSet(seq) == {seq[i] : i \in 1..Len(seq)}
        \\Inc(i) == i + 1
        \\VARIABLES i, s
        \\Init == i = 1 /\ s = SeqToSet(<<10, 20>>)
        \\Next == i < 2 /\ i' = Inc(i) /\ s' = s
        \\Inv == s = {10, 20} /\ i \in {1, 2}
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var m: th.Model = undefined;
    try th.open_model(&m, ok_tla, cfg);
    defer m.deinit();
    var c = try th.init_checker(&m, .{ .check_deadlock = false, .workers = 1 });
    defer c.deinit();
    const f = try c.run();
    try testing.expect(f.status == .ok);
    try testing.expectEqual(@as(u32, 2), c.count());

    const bad_bound =
        \\---- MODULE W30DeclOrderBadBound ----
        \\VARIABLES i
        \\Init == i = 1 /\ (\E i \in {1, 2} : i = 1)
        \\Next == i' = i
        \\====
    ;
    try th.expect_setup_parse_failed(bad_bound, "INIT Init\nNEXT Next\n");

    const bad_param =
        \\---- MODULE W30DeclOrderBadParam ----
        \\VARIABLES i
        \\Op(i) == i
        \\Init == i = Op(1)
        \\Next == i' = i
        \\====
    ;
    try th.expect_setup_parse_failed(bad_param, "INIT Init\nNEXT Next\n");
}

test "wave30: eval_const_node with RECURSIVE op preserves active eval frames and vstack" {
    const tla =
        \\---- MODULE W30ConstRecAssume ----
        \\EXTENDS Integers, FiniteSets
        \\RECURSIVE Sum(_, _)
        \\Sum(f, S) ==
        \\    IF S = {} THEN 0
        \\    ELSE LET x == CHOOSE y \in S : TRUE IN f[x] + Sum(f, S \ {x})
        \\Break == {B \in [1..3 -> 1..4] :
        \\    Sum(B, 1..3) = 4 /\ \A a \in 1..3 : \A b \in (a + 1)..3 : B[a] =< B[b]}
        \\ASSUME <<"tag", Cardinality(Break)>> = <<"tag", 1>>
        \\====
    ;
    var m: th.Model = undefined;
    try th.open_model(&m, tla, "");
    defer m.deinit();
    const fail = try m.env.check_assumptions();
    try testing.expect(fail == null);
}

// Note: packed `64..511` deadlock-beats-action_property via `finish_parallel_level_fail_packed`
// shortest-CE priority is the intended T434 contract (matching unpacked behavior).
test "T437: narrow 64..511 implied_actions parallel parity (ok, smallest sid/ord, deadlock prio)" {
    const spec =
        \\---- MODULE NarrowImp ----
        \\EXTENDS Naturals
        \\VARIABLES x, step
        \\Init == x \in 0..127 /\ step = 0
        \\ActA == step = 0 /\ x' = x /\ step' = 1
        \\ActB == step = 0 /\ x' = x /\ step' = 2
        \\Next == ActA \/ ActB
        \\OkProp == [][step' >= step]_<<x, step>>
        \\BadProp == [][~(x = 40 /\ step' = 2) /\ ~(x = 90 /\ step' = 1)]_<<x, step>>
        \\DeadlockSpec == step = 0 /\ x /= 10 /\ x' = x /\ step' = 1
        \\DeadlockVsAct == [][~(x = 80 /\ step' = 1)]_<<x, step>>
        \\====
    ;
    const cases = [_]struct { cfg: []const u8, want: @import("types.zig").CheckStatus }{
        .{
            .cfg = "INIT Init\nNEXT Next\nPROPERTY OkProp\nCHECK_DEADLOCK FALSE\n",
            .want = .ok,
        },
        .{
            .cfg = "INIT Init\nNEXT Next\nPROPERTY BadProp\nCHECK_DEADLOCK FALSE\n",
            .want = .action_property,
        },
        .{
            .cfg = "INIT Init\nNEXT DeadlockSpec\nPROPERTY DeadlockVsAct\nCHECK_DEADLOCK TRUE\n",
            .want = .deadlock,
        },
    };
    for (cases) |tc| {
        var m: th.Model = undefined;
        try th.open_model(&m, spec, tc.cfg);
        defer m.deinit();
        var c1 = try th.init_checker(&m, .{ .workers = 1 });
        defer c1.deinit();
        try testing.expect(c1.parallel_work_ready(128));
        try testing.expect(!c1.parallel_work_ready(63));
        var r1 = try m.check(.{ .workers = 1 });
        defer r1.deinit(testing.allocator);
        try testing.expectEqual(tc.want, r1.status);
        for ([_]u32{ 4, 8 }) |w| {
            var rw = try th.run_checker(&m, .{ .workers = w }, 2);
            defer rw.deinit(testing.allocator);
            try testing.expectEqual(r1.status, rw.status);
            if (tc.want == .ok or tc.want == .action_property) {
                try testing.expectEqual(r1.distinct, rw.distinct);
                try testing.expectEqual(r1.depth, rw.depth);
            }
            if (tc.want != .ok) {
                try testing.expectEqualStrings(r1.trace_text.?, rw.trace_text.?);
            }
        }
    }
}

const history_spec =
    \\---- MODULE SymHistory ----
    \\EXTENDS Naturals, Sequences, TLC
    \\CONSTANT Nodes
    \\VARIABLE h
    \\Sym == Permutations(Nodes)
    \\Init == h = <<>>
    \\Next == \E n \in Nodes : h' = Append(h, n)
    \\Bound == Len(h) <= 3
    \\Different == Len(h) = 0 \/ h'[Len(h')] # h[Len(h)]
    \\Safe == Len(h) <= 3
    \\Step == [][Len(h') <= 3]_h
    \\====
;
const history_cfg =
    "CONSTANT Nodes = {a, b, c, d}\nINIT Init\nNEXT Next\nSYMMETRY Sym\nCONSTRAINT Bound\n";

test "bounded symmetric history retains only admitted leaves and orbits" {
    var m: th.Model = undefined;
    try th.open_model(&m, history_spec, history_cfg);
    defer m.deinit();
    for ([_]u32{ 1, 4 }) |workers| {
        var ck = try th.init_checker(&m, .{ .workers = workers });
        defer ck.deinit();
        ck.parallel_min_frontier = 2;
        const f = try ck.run();
        try testing.expectEqual(types.CheckStatus.ok, f.status);
        try testing.expect(ck.packed_sym.active);
        try testing.expectEqual(9, ck.count());
        try testing.expectEqual(37, ck.generated);
        // Initial state plus four extensions of each of the four non-boundary parents.
        try testing.expect(ck.packed_leaves.count() <= 17);
        try testing.expect(ck.packed_sym.leaf_orbs.items.len <= 17);
    }
}

test "bounded symmetric history reports rejected invariant before action property" {
    var m: th.Model = undefined;
    try th.open_model(&m, history_spec, history_cfg ++ "INVARIANT Safe\nPROPERTY Step\n");
    defer m.deinit();
    try expect_history_failure(&m, .invariant);
}

test "bounded symmetric history includes rejected action in replayed trace" {
    var m: th.Model = undefined;
    try th.open_model(&m, history_spec, history_cfg ++ "PROPERTY Step\n");
    defer m.deinit();
    try expect_history_failure(&m, .action_property);
}

fn expect_history_failure(m: *th.Model, status: types.CheckStatus) !void {
    try th.expect_replayed_trace(m, status, 4);
    for ([_]u32{ 1, 4 }) |workers| {
        var result = try th.run_checker(m, .{ .workers = workers }, 2);
        defer result.deinit(testing.allocator);
        try testing.expectEqual(status, result.status);
        try testing.expectEqual(18, result.generated);
        try testing.expectEqual(9, result.distinct);
        try testing.expect(std.mem.indexOf(u8, result.trace_text.?, "h = <<a, a, a, a>>") != null);
    }
}

test "bounded symmetric history mixes accepted and rejected rows of one parent" {
    var m: th.Model = undefined;
    try th.open_model(&m, history_spec, history_cfg ++ "ACTION_CONSTRAINT Different\n");
    defer m.deinit();
    for ([_]u32{ 1, 4 }) |workers| {
        var result = try th.run_checker(&m, .{ .workers = workers }, 1);
        defer result.deinit(testing.allocator);
        try testing.expectEqual(types.CheckStatus.ok, result.status);
        try testing.expectEqual(5, result.distinct);
        try testing.expectEqual(21, result.generated);
    }
}

const scoped_spec =
    \\---- MODULE ScopedCache ----
    \\EXTENDS Naturals, TLC
    \\---- MODULE Inner ----
    \\EXTENDS Naturals, TLC
    \\VARIABLE v
    \\Val == v
    \\Shown == PrintT(v)
    \\Printed == Print(v, v)
    \\Level == TLCGet("level") + v
    \\Pick == RandomElement({v})
    \\====
    \\VARIABLE x
    \\One == INSTANCE Inner WITH v <- 1
    \\Two == INSTANCE Inner WITH v <- 2
    \\Live == INSTANCE Inner WITH v <- x
    \\Init == x \in 0..127
    \\Next == x' = (x + One!Val) % 256
    \\Inv == One!Val = 1 /\ Two!Val = 2 /\ Live!Val = x
    \\====
;

test "INSTANCE constants retain distinct permanent values while a sibling follows state" {
    var m: th.Model = undefined;
    const b = try m.init();
    defer m.deinit();
    try th.parse_test_model(&m, scoped_spec, test_support.cfg_init_next_inv);
    const env = &m.env;
    const root = env.root_env();
    for ([_][]const u8{ "One", "Two", "Live" }, 1..) |alias, index| {
        const ref = try env.resolve_ref(b.s("Val"), b.s(alias), root, &.{});
        const key = (@as(u64, ref.sym.id) << 32) | ref.scope;
        const node = b.qid(alias, "Val");
        for ([_]i64{ 7, 9 }) |x| {
            const state = [_]ValueId{value.ValuePool.mk_small_int(x)};
            const v = try env.eval_value(.{
                .name = ref.name,
                .node = node,
                .env = root,
            }, &state, null);
            const want = if (index == 3) x else @as(i64, @intCast(index));
            try testing.expectEqual(value.ValuePool.mk_small_int(want), v);
            if (index == 3) {
                try testing.expect(!env.def_cache.contains(key));
            } else {
                try testing.expectEqual(v, env.def_cache.get(key).?);
                try testing.expect(!value.ValuePool.is_scratch(v));
            }
            env.reset_scratch();
        }
    }
}

test "INSTANCE constants match TLC caching polarity for effects when substitutions are literals" {
    var m: th.Model = undefined;
    const b = try m.init();
    defer m.deinit();
    try th.parse_test_model(&m, scoped_spec, test_support.cfg_init_next_inv);
    const env = &m.env;
    // TLCGet depends on checker state (not const_cacheable) and must never be cached.
    {
        const ref = try env.resolve_ref(b.s("Level"), b.s("One"), env.root_env(), &.{});
        const key = (@as(u64, ref.sym.id) << 32) | ref.scope;
        try testing.expect(!env.is_scope_constant(ref.sym.id, ref.scope));
        _ = try env.eval_value(.{
            .name = ref.name,
            .node = b.qid("One", "Level"),
            .env = env.root_env(),
        }, null, null);
        try testing.expect(!env.def_cache.contains(key));
    }
    // Print/PrintT/RandomElement are const_cacheable in 0-arity INSTANCE defs (matching Java TLC).
    for ([_][]const u8{ "Shown", "Printed", "Pick" }) |name| {
        const ref = try env.resolve_ref(b.s(name), b.s("One"), env.root_env(), &.{});
        const key = (@as(u64, ref.sym.id) << 32) | ref.scope;
        try testing.expect(env.is_scope_constant(ref.sym.id, ref.scope));
        _ = try env.eval_value(.{
            .name = ref.name,
            .node = b.qid("One", name),
            .env = env.root_env(),
        }, null, null);
        try testing.expect(env.def_cache.contains(key));
    }
}

test "INSTANCE constant and variable substitutions agree across four BFS workers" {
    var m: th.Model = undefined;
    try th.open_model(&m, scoped_spec, test_support.cfg_init_next_inv);
    defer m.deinit();
    var result = try th.run_checker(&m, .{ .workers = 4 }, 1);
    defer result.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, result.status);
    try testing.expectEqual(@as(u64, 256), result.distinct);
    try testing.expectEqual(@as(u64, 384), result.generated);
}

test "INSTANCE root wrappers check higher-order arguments and state-level overrides" {
    const source =
        \\---- MODULE ScopedOperators ----
        \\EXTENDS Naturals
        \\---- MODULE Apply ----
        \\VARIABLE v
        \\Call(F(_)) == F(v)
        \\====
        \\VARIABLE x
        \\I == INSTANCE Apply WITH v <- 1
        \\Inc(n) == n + 1
        \\Read(n) == n + x
        \\Alias(n) == n
        \\Fixed == I!Call(Inc)
        \\Dynamic == I!Call(Alias)
        \\Init == x = 0
        \\Next == x' = (x + 1) % 4
        \\Inv == Fixed = 2 /\ Dynamic = x + 1
        \\====
    ;
    var m: th.Model = undefined;
    const b = try m.init();
    defer m.deinit();
    const cfg = "CONSTANT Alias <- Read\n" ++ test_support.cfg_init_next_inv;
    try th.parse_test_model(&m, source, cfg);
    const env = &m.env;
    const fixed = try env.resolve_ref(b.s("Fixed"), value.none, env.root_env(), &.{});
    const live = try env.resolve_ref(b.s("Dynamic"), value.none, env.root_env(), &.{});
    try testing.expect(env.is_scope_constant(fixed.sym.id, fixed.scope));
    try testing.expect(!env.is_scope_constant(live.sym.id, live.scope));
    var result = try m.check(.{});
    defer result.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, result.status);
    try testing.expectEqual(@as(u64, 4), result.distinct);
}

const sequence_spec =
    \\---- MODULE PackedSequence ----
    \\EXTENDS Naturals, Sequences
    \\VARIABLE h
    \\Good == h \in Seq(1..2)
    \\Init == h = <<1>>
    \\BadInit == h = <<3>>
    \\TailBad == h' = Append(Append(h, 2), 3)
    \\PrefixBad == h' = Append([h EXCEPT ![1] = 3], 2)
    \\ShortBad == h' = <<3>>
    \\Scalar == h' = 1
    \\Extend == Len(h) = 1 /\ h' = Append(h, 2)
    \\Guard == Len(h) = 1 \/ Good
    \\After == Len(h) = 1 \/ (1 \div (Len(h) - 2) = 0)
    \\====
;

test "packed sequence rejects bad prefixes, tails, non-tuples and invalid initial states" {
    const Case = struct {
        config: []const u8,
        initial: bool = false,
        excluded: bool = false,
        runtime_error: bool = false,
    };
    const good = "\nINVARIANT Good\n";
    for ([_]Case{
        .{ .config = "INIT Init\nNEXT TailBad" ++ good },
        .{ .config = "INIT Init\nNEXT PrefixBad" ++ good },
        .{ .config = "INIT Init\nNEXT ShortBad" ++ good },
        .{ .config = "INIT Init\nNEXT Scalar" ++ good, .runtime_error = true },
        .{ .config = "INIT BadInit\nNEXT Extend" ++ good, .initial = true },
        .{ .config = "INIT BadInit\nNEXT Extend\nINVARIANT Guard\n" },
        .{ .config = "INIT Init\nNEXT TailBad\nCONSTRAINT Good\n", .excluded = true },
    }) |case| {
        var m: th.Model = undefined;
        try th.open_model(&m, sequence_spec, case.config);
        defer m.deinit();
        for ([_]u32{ 1, 4 }) |workers| {
            var result = try th.run_checker(&m, .{ .workers = workers }, 1);
            defer result.deinit(testing.allocator);
            if (case.excluded) {
                try testing.expectEqual(types.CheckStatus.ok, result.status);
                try testing.expectEqual(1, result.distinct);
                try testing.expectEqual(2, result.generated);
            } else if (case.runtime_error) {
                try testing.expectEqual(types.CheckStatus.runtime_error, result.status);
                try testing.expectEqual(@as(u8, 76), result.exit_code());
            } else {
                try testing.expectEqual(types.CheckStatus.invariant, result.status);
                try testing.expectEqual(case.initial, result.initial_violation);
            }
        }
    }
}

test "packed sequence continue mode rechecks an invalid parent after a valid append" {
    // A missed violation would evaluate After on the successor and divide by zero.
    var m: th.Model = undefined;
    const cfg = "INIT BadInit\nNEXT Extend\nINVARIANT Good\nINVARIANT After\n";
    try th.open_model(&m, sequence_spec, cfg);
    defer m.deinit();
    var ck = try th.init_checker(&m, .{ .continue_on_error = true });
    defer ck.deinit();
    var result = try ck.result(try ck.run());
    defer result.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, result.status);
    try testing.expectEqual(2, result.distinct);
    try testing.expect(!ck.packed_active);
}

test "packed sequence explosive frontier matches serial search" {
    const spec =
        \\---- MODULE BranchingHistory ----
        \\EXTENDS Naturals, Sequences, TLC
        \\CONSTANT Nodes
        \\VARIABLE h
        \\Sym == Permutations(Nodes)
        \\Init == h = <<>>
        \\Next == Len(h) < 4 /\ \E i \in 1..10 : h' = Append(h, i)
        \\Good == h \in Seq(1..10)
        \\====
    ;
    const cfg = "CONSTANT Nodes = {a,b}\nSYMMETRY Sym\nINIT Init\nNEXT Next\nINVARIANT Good\n";
    var m: th.Model = undefined;
    try th.open_model(&m, spec, cfg);
    defer m.deinit();
    var serial = try th.run_checker(&m, .{ .check_deadlock = false }, 1);
    defer serial.deinit(testing.allocator);
    var ck = try th.init_checker(&m, .{ .workers = 4, .check_deadlock = false });
    defer ck.deinit();
    ck.parallel_min_frontier = 1;
    var parallel = try ck.result(try ck.run());
    defer parallel.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, serial.status);
    try testing.expectEqual(11111, serial.distinct);
    try th.expect_results_exact(&serial, &parallel);
    try testing.expect(ck.fast_fps_active);
    try testing.expectEqual(10000, ck.worker_pool.?.packed_growth.parents);
    try testing.expectEqual(0, ck.fast_fps.table_grows);
}
