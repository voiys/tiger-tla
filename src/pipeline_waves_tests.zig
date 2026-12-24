//! End-to-end pipeline tests for Waves 15-23 packed liveness, symmetry, Streett pruning,
//! and tableau.
const std = @import("std");
const testing = std.testing;
const core_tests = @import("pipeline_core_tests.zig");
const types = @import("types.zig");

const check_text = core_tests.check_text;
const expect_text = core_tests.expect_text;

test "wave15: packed-row record-mode liveness and CSR SafetyMonitor parity" {
    const gpa = testing.allocator;
    const spec =
        \\---- MODULE Wave15PackedLive ----
        \\EXTENDS Naturals
        \\VARIABLES st, cnt
        \\P == {1, 2}
        \\vars == <<st, cnt>>
        \\Init == st = [p \in P |-> "init"] /\ cnt = 0
        \\Adv(p) ==
        \\  /\ st[p] = "init"
        \\  /\ st' = [st EXCEPT ![p] = "mid"]
        \\  /\ cnt' = cnt + 1
        \\Fin(p) ==
        \\  /\ st[p] = "mid"
        \\  /\ st' = [st EXCEPT ![p] = "done"]
        \\  /\ cnt' = cnt + 1
        \\Next == (\E p \in P : Adv(p) \/ Fin(p)) \/ (cnt >= 4 /\ UNCHANGED vars)
        \\SpecSafe == Init /\ [][Next]_vars
        \\Spec == SpecSafe /\ WF_vars(Next)
        \\SafeOk == [](st[1] = "done" => [](st[1] # "init"))
        \\SafeBad == [](st[1] = "mid" => [](st[1] # "done"))
        \\LiveOk == <>(st[1] = "done" /\ st[2] = "done")
        \\LiveBad == <>(st[1] = "never")
        \\====
    ;
    const cfg_safe_ok = "SPECIFICATION SpecSafe\nPROPERTY SafeOk\nCHECK_DEADLOCK FALSE\n";
    var sok1 = check_text(spec, cfg_safe_ok, .{ .tier_mode = .force_general, .workers = 1 });
    defer sok1.deinit(gpa);
    var sok4 = check_text(spec, cfg_safe_ok, .{ .tier_mode = .force_general, .workers = 4 });
    defer sok4.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, sok1.status);
    try testing.expectEqual(sok1.distinct, sok4.distinct);
    try testing.expectEqual(sok1.generated, sok4.generated);

    const cfg_ok =
        "SPECIFICATION Spec\nPROPERTY SafeOk\nPROPERTY LiveOk\nCHECK_DEADLOCK FALSE\n";
    var ok1 = check_text(spec, cfg_ok, .{ .tier_mode = .force_general, .workers = 1 });
    defer ok1.deinit(gpa);
    var ok4 = check_text(spec, cfg_ok, .{ .tier_mode = .force_general, .workers = 4 });
    defer ok4.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, ok1.status);
    try testing.expectEqual(ok1.status, ok4.status);
    try testing.expectEqual(ok1.distinct, ok4.distinct);
    try testing.expectEqual(ok1.generated, ok4.generated);

    const cfg_sb = "SPECIFICATION SpecSafe\nPROPERTY SafeBad\nCHECK_DEADLOCK FALSE\n";
    for ([_]u32{ 1, 4 }) |w| {
        var r = check_text(spec, cfg_sb, .{ .tier_mode = .force_general, .workers = w });
        defer r.deinit(gpa);
        try testing.expectEqual(types.CheckStatus.invariant, r.status);
        try testing.expect(r.safety_temporal);
        try testing.expectEqualStrings("SafeBad", r.violated_name.?);
        try testing.expect(r.trace_text != null and r.trace_text.?.len > 0);
    }

    const cfg_lb = "SPECIFICATION Spec\nPROPERTY LiveBad\nCHECK_DEADLOCK FALSE\n";
    for ([_]u32{ 1, 4 }) |w| {
        var r = check_text(
            spec,
            cfg_lb,
            .{ .tier_mode = .force_general, .workers = w, .diff_trace = true },
        );
        defer r.deinit(gpa);
        try testing.expectEqual(types.CheckStatus.property, r.status);
        try testing.expect(r.loop_to != null);
        try testing.expect(r.trace_text != null and r.trace_text.?.len > 0);
    }

    // Mid-BFS shape_mismatch fallback in packed record mode preserves liveness verdicts.
    const fb_spec =
        \\---- MODULE Wave15PackedLiveFb ----
        \\EXTENDS Naturals
        \\VARIABLES box, step
        \\vars == <<box, step>>
        \\Init == box = <<0, 1>> /\ step = 0
        \\Next ==
        \\  \/ (step = 0 /\ step' = 1 /\ box' = <<1, 2>>)
        \\  \/ (step = 1 /\ step' = 2 /\ box' = [a |-> 2, b |-> 3, c |-> 4])
        \\  \/ (step = 2 /\ UNCHANGED vars)
        \\Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
        \\LiveOk == <>(step = 2)
        \\LiveBad == <>(step = 9)
        \\====
    ;
    try expect_text(
        fb_spec,
        "SPECIFICATION Spec\nPROPERTY LiveOk\nCHECK_DEADLOCK FALSE\n",
        .{ .tier_mode = .force_general, .workers = 4 },
        .{ .distinct = 3 },
    );

    var fb_bad = check_text(
        fb_spec,
        "SPECIFICATION Spec\nPROPERTY LiveBad\nCHECK_DEADLOCK FALSE\n",
        .{ .tier_mode = .force_general, .workers = 4 },
    );
    defer fb_bad.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.property, fb_bad.status);
    try testing.expect(fb_bad.loop_to != null);
}

test "wave16: packed liveness ENABLED fallback safety and plain ENABLED A" {
    const gpa = testing.allocator;
    // Regression for ElevatorLiveMed ReleaseSafe panic (packed_graph != null + ENABLED fallback)
    // and plain `ENABLED A` without `<<A>>_vars` in temporal properties (Mongo_RaftMongo).
    const spec =
        \\---- MODULE Wave16PackedLiveEnabled ----
        \\EXTENDS Integers
        \\VARIABLES st, done
        \\vars == <<st, done>>
        \\Step ==
        \\  /\ ~done
        \\  /\ st' = [st EXCEPT !.v = IF st.v < 2 THEN st.v + 1 ELSE st.v]
        \\  /\ done' = (st.v = 2)
        \\Init == st = [v |-> 0] /\ done = FALSE
        \\Next == Step \/ (done /\ UNCHANGED vars)
        \\Spec == Init /\ [][Next]_vars /\ WF_vars(Step)
        \\LiveOk == <>(\neg ENABLED Step)
        \\LiveBad == <>(st.v = 9)
        \\====
    ;
    for ([_]u32{ 1, 4 }) |w| {
        try expect_text(
            spec,
            "SPECIFICATION Spec\nPROPERTY LiveOk\nCHECK_DEADLOCK FALSE\n",
            .{ .tier_mode = .force_general, .workers = w },
            .{ .distinct = 4 },
        );

        var bad = check_text(
            spec,
            "SPECIFICATION Spec\nPROPERTY LiveBad\nCHECK_DEADLOCK FALSE\n",
            .{ .tier_mode = .force_general, .workers = w },
        );
        defer bad.deinit(gpa);
        try testing.expectEqual(types.CheckStatus.property, bad.status);
        try testing.expect(bad.loop_to != null);
    }
}

test "wave17: parallel multi-group liveness deterministic parity and fault-tolerant atom bits" {
    const gpa = testing.allocator;
    const spec =
        \\---- MODULE Wave17ParallelLiveness ----
        \\EXTENDS Integers
        \\VARIABLES x, y
        \\vars == <<x, y>>
        \\N == 1..4
        \\Step(i) ==
        \\  /\ x = i
        \\  /\ y' = i
        \\  /\ x' = IF i < 4 THEN i + 1 ELSE 1
        \\Init == x = 1 /\ y = 0
        \\Next == \E i \in N : Step(i)
        \\Spec == Init /\ [][Next]_vars /\ \A i \in N : WF_vars(Step(i))
        \\LiveOk == \A i \in N : (x = i) ~> (y = i)
        \\LiveBad ==
        \\  /\ \A i \in 1..2 : (x = i) ~> (y = i)
        \\  /\ \A i \in 3..4 : (x = i) ~> (y = 9)
        \\====
    ;
    var ok1 = check_text(
        spec,
        "SPECIFICATION Spec\nPROPERTY LiveOk\nCHECK_DEADLOCK FALSE\n",
        .{ .tier_mode = .force_general, .workers = 1 },
    );
    defer ok1.deinit(gpa);
    var ok4 = check_text(
        spec,
        "SPECIFICATION Spec\nPROPERTY LiveOk\nCHECK_DEADLOCK FALSE\n",
        .{ .tier_mode = .force_general, .workers = 4 },
    );
    defer ok4.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, ok1.status);
    try testing.expectEqual(types.CheckStatus.ok, ok4.status);
    try testing.expectEqual(ok1.distinct, ok4.distinct);

    var bad1 = check_text(
        spec,
        "SPECIFICATION Spec\nPROPERTY LiveBad\nCHECK_DEADLOCK FALSE\n",
        .{ .tier_mode = .force_general, .workers = 1 },
    );
    defer bad1.deinit(gpa);
    var bad4 = check_text(
        spec,
        "SPECIFICATION Spec\nPROPERTY LiveBad\nCHECK_DEADLOCK FALSE\n",
        .{ .tier_mode = .force_general, .workers = 4 },
    );
    defer bad4.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.property, bad1.status);
    try testing.expectEqual(types.CheckStatus.property, bad4.status);
    try testing.expectEqual(bad1.loop_to, bad4.loop_to);
    try testing.expectEqualStrings(bad1.trace_text.?, bad4.trace_text.?);
}

test "wave18: packed symmetry FlatSlotSym, depth demotion, and 1-field record 2D TypeOK parity" {
    const gpa = testing.allocator;
    const spec =
        \\---- MODULE Wave18PackedSym ----
        \\EXTENDS Integers, TLC
        \\CONSTANTS N, V
        \\VARIABLES tbl, bag, shape
        \\Sym == Permutations(N) \cup Permutations(V)
        \\Init ==
        \\  /\ tbl = [n \in N |-> [v |-> CHOOSE x \in V : TRUE]]
        \\  /\ bag = {}
        \\  /\ shape = [n \in N |-> 0]
        \\Step(n, v) ==
        \\  /\ tbl' = [tbl EXCEPT ![n].v = v]
        \\  /\ bag' = IF n \in bag THEN bag \ {n} ELSE bag \cup {n}
        \\  /\ shape' = IF shape = [k \in N |-> 0] THEN [n |-> v] ELSE [k \in N |-> 1]
        \\Next == \E n \in N, v \in V : Step(n, v)
        \\TypeOK ==
        \\  /\ \A n \in N : tbl[n] \in [v : V]
        \\  /\ bag \subseteq N
        \\BadInv == \A n \in N : tbl[n].v # CHOOSE x \in V : TRUE
        \\====
    ;
    const cfg_ok = "CONSTANTS N = {n1, n2, n3}\n V = {v1, v2}\nSYMMETRY Sym\n" ++
        "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    var r1 = check_text(spec, cfg_ok, .{ .tier_mode = .force_general, .workers = 1 });
    defer r1.deinit(gpa);
    var r4 = check_text(spec, cfg_ok, .{ .tier_mode = .force_general, .workers = 4 });
    defer r4.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, r1.status);
    try testing.expectEqual(types.CheckStatus.ok, r4.status);
    try testing.expectEqual(r1.distinct, r4.distinct);
    try testing.expect(r1.distinct > 10);

    const cfg_bad = "CONSTANTS N = {n1, n2}\n V = {v1, v2}\nSYMMETRY Sym\n" ++
        "INIT Init\nNEXT Next\nINVARIANT BadInv\n";
    try expect_text(spec, cfg_bad, .{ .tier_mode = .force_general, .workers = 4 }, .{
        .status = .invariant,
    });
}

test "wave18: 18-variable WF liveness and multi-SF Streett pruning pass and fail parity" {
    const gpa = testing.allocator;
    const spec18 =
        \\---- MODULE Wave18Live18Vars ----
        \\EXTENDS Integers
        \\VARIABLES v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
        \\vars == <<v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17>>
        \\Init == v0=0 /\ v1=0 /\ v2=0 /\ v3=0 /\ v4=0 /\ v5=0 /\ v6=0 /\ v7=0 /\ v8=0
        \\     /\ v9=0 /\ v10=0 /\ v11=0 /\ v12=0 /\ v13=0 /\ v14=0 /\ v15=0 /\ v16=0 /\ v17=0
        \\Inc == v0 < 3 /\ v0' = v0 + 1
        \\    /\ UNCHANGED <<v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17>>
        \\Done == v0 = 3 /\ UNCHANGED vars
        \\Next == Inc \/ Done
        \\Spec == Init /\ [][Next]_vars /\ WF_vars(Inc)
        \\LiveOk == <>(v0 = 3)
        \\LiveBad == <>(v0 = 9)
        \\====
    ;
    for ([_]u32{ 1, 4 }) |w| {
        var ok = check_text(
            spec18,
            "SPECIFICATION Spec\nPROPERTY LiveOk\n",
            .{ .tier_mode = .force_general, .workers = w },
        );
        defer ok.deinit(gpa);
        try testing.expectEqual(types.CheckStatus.ok, ok.status);
        try testing.expectEqual(@as(u64, 4), ok.distinct);
        try expect_text(
            spec18,
            "SPECIFICATION Spec\nPROPERTY LiveBad\n",
            .{ .tier_mode = .force_general, .workers = w },
            .{ .status = .property },
        );
    }

    const spec_sf =
        \\---- MODULE Wave18MultiSF ----
        \\EXTENDS Integers
        \\VARIABLES g, d
        \\vars == <<g, d>>
        \\K == 1..10
        \\Init == g = 0 /\ d = FALSE
        \\Flip == ~d /\ g' = (g + 1) % 2 /\ UNCHANGED d
        \\Hit(k) == ~d /\ g = 1 /\ k = 1 /\ d' = TRUE /\ UNCHANGED g
        \\Idle == d /\ UNCHANGED vars
        \\Next == Flip \/ (\E k \in K : Hit(k)) \/ Idle
        \\SpecOk == Init /\ [][Next]_vars /\ WF_vars(Flip) /\ \A k \in K : SF_vars(Hit(k))
        \\SpecBad == Init /\ [][Next]_vars /\ WF_vars(Flip) /\ \A k \in 2..10 : SF_vars(Hit(k))
        \\Done == <>d
        \\====
    ;
    for ([_]u32{ 1, 4 }) |w| {
        var ok = check_text(
            spec_sf,
            "SPECIFICATION SpecOk\nPROPERTY Done\n",
            .{ .tier_mode = .force_general, .workers = w },
        );
        defer ok.deinit(gpa);
        try testing.expectEqual(types.CheckStatus.ok, ok.status);
        var bad = check_text(
            spec_sf,
            "SPECIFICATION SpecBad\nPROPERTY Done\n",
            .{ .tier_mode = .force_general, .workers = w },
        );
        defer bad.deinit(gpa);
        try testing.expectEqual(types.CheckStatus.property, bad.status);
        try testing.expect(bad.loop_to != null and bad.loop_to.? >= 0);
    }
}

test "wave23: initial-state tableau pruning and P => []Q decomposition parity" {
    const gpa = testing.allocator;
    const spec =
        \\---- MODULE Wave23InitPrune ----
        \\EXTENDS Integers
        \\VARIABLES x, mode
        \\vars == <<x, mode>>
        \\Init == mode \in {0, 1, 2, 3} /\ x = mode
        \\Step == /\ x < 6
        \\        /\ x' = IF mode = 0 THEN (IF x < 2 THEN x + 1 ELSE x) ELSE x + 1
        \\        /\ UNCHANGED mode
        \\Next == Step \/ UNCHANGED vars
        \\Spec == Init /\ [][Next]_vars /\ WF_vars(Step)
        \\SafeOk == (mode = 0) => [](x <= 2)
        \\DeadLive == (mode = 1) => <>(x >= 1)
        \\SafeBad == (mode = 2) => [](x <= 3)
        \\LiveBad == (mode = 0) => <>(x = 5)
        \\====
    ;
    for ([_]u32{ 1, 4 }) |w| {
        try expect_text(
            spec,
            "SPECIFICATION Spec\nPROPERTIES SafeOk DeadLive\n",
            .{ .tier_mode = .force_general, .workers = w },
            .{ .distinct = 18 },
        );

        try expect_text(
            spec,
            "SPECIFICATION Spec\nPROPERTIES SafeBad DeadLive\n",
            .{ .tier_mode = .force_general, .workers = w },
            .{ .status = .property, .distinct = 18 },
        );

        var bad_live = check_text(
            spec,
            "SPECIFICATION Spec\nPROPERTIES SafeOk LiveBad\n",
            .{ .tier_mode = .force_general, .workers = w },
        );
        defer bad_live.deinit(gpa);
        try testing.expectEqual(types.CheckStatus.property, bad_live.status);
        try testing.expect(bad_live.loop_to != null);
    }
}
