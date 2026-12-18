//! End-to-end pipeline tests for symbolic k-induction and bounded model checking.
const std = @import("std");
const testing = std.testing;
const core_tests = @import("pipeline_core_tests.zig");
const types = @import("types.zig");

const check_text = core_tests.check_text;
const expect_text = core_tests.expect_text;

test "symbolic: proves huge 1..10^9 bank conservation for all depths via k-induction" {
    const tla =
        \\---- MODULE BankSym ----
        \\EXTENDS Integers
        \\VARIABLES a, b
        \\Init == a \in 1..1000000000 /\ b = 1000000000 - a
        \\Transfer(amt) == amt <= a /\ a' = a - amt /\ b' = b + amt
        \\Next == (\E amt \in 1..1000000000 : Transfer(amt)) \/ UNCHANGED <<a, b>>
        \\Inv == a >= 0 /\ b >= 0 /\ a + b = 1000000000
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    var r = check_text(tla, cfg, .{ .symbolic = true, .symbolic_depth = 8 });
    defer r.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r.status);
    try testing.expect(r.symbolic_active);
    try testing.expect(r.symbolic_proved);
    try testing.expectEqual(@as(u32, 0), r.symbolic_k);
}

test "symbolic: unbounded Nat simple-path k-induction proves k >= 2" {
    const tla =
        \\---- MODULE UnboundedKInd ----
        \\EXTENDS Naturals
        \\VARIABLES mode, x
        \\Init == mode = 0 /\ x \in Nat
        \\Next ==
        \\    \/ (mode = 0 /\ mode' = 0 /\ x' = x + 1)
        \\    \/ (mode = 1 /\ mode' = 2 /\ x' = x)
        \\    \/ (mode = 2 /\ mode' = 1 /\ x' = x)
        \\    \/ (mode = 2 /\ mode' = 3 /\ x' = x)
        \\Inv == mode # 3 /\ x >= 0
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var r = check_text(tla, cfg, .{ .symbolic = true, .symbolic_depth = 10 });
    defer r.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r.status);
    try testing.expect(r.symbolic_active);
    try testing.expect(r.symbolic_proved);
    try testing.expect(r.symbolic_k >= 2);
}

test "symbolic: deep BMC counterexample in 1..10^9 with Skolem witness and diff-trace" {
    const tla =
        \\---- MODULE DeepBugBank ----
        \\EXTENDS Integers
        \\VARIABLES a, b
        \\Init == a = 1000000000 /\ b = 0
        \\Transfer(amt) == amt <= 300000000 /\ amt <= a /\ a' = a - amt /\ b' = b + amt
        \\DoTransfer == \E amt \in 1..1000000000 : Transfer(amt)
        \\Next == DoTransfer \/ UNCHANGED <<a, b>>
        \\Inv == b < 750000000
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    var r = check_text(tla, cfg, .{ .symbolic = true, .symbolic_depth = 8 });
    defer r.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, r.status);
    try testing.expect(r.symbolic_active);
    try testing.expect(!r.symbolic_proved);
    try testing.expectEqual(@as(u32, 3), r.symbolic_k);
    try testing.expectEqual(@as(u32, 4), r.depth);
    try testing.expectEqualStrings("Inv", r.violated_name.?);
    try testing.expect(std.mem.indexOf(u8, r.trace_text.?, "State 4:") != null);

    var rd = check_text(tla, cfg, .{ .symbolic = true, .symbolic_depth = 8, .diff_trace = true });
    defer rd.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, rd.status);
    try testing.expectEqual(@as(u32, 3), rd.symbolic_k);
    try testing.expect(rd.trace_text != null);
}

test "symbolic: bounded depth limit returns bounded-safe open proof" {
    const tla =
        \\---- MODULE OpenBound ----
        \\EXTENDS Naturals
        \\VARIABLES m, x
        \\Init == m = 0 /\ x \in Nat
        \\Next ==
        \\    \/ (m = 0 /\ m' = 0 /\ x' = x + 1)
        \\    \/ (m = 1 /\ m' = 2 /\ x' = x)
        \\    \/ (m = 2 /\ m' = 3 /\ x' = x)
        \\    \/ (m = 3 /\ m' = 4 /\ x' = x)
        \\    \/ (m = 4 /\ m' = 5 /\ x' = x)
        \\    \/ (m = 5 /\ m' = 1 /\ x' = x)
        \\    \/ (m = 5 /\ m' = 6 /\ x' = x)
        \\Inv == m # 6
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var r = check_text(tla, cfg, .{ .symbolic = true, .symbolic_depth = 2 });
    defer r.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r.status);
    try testing.expect(r.symbolic_active);
    try testing.expect(!r.symbolic_proved);
    try testing.expectEqual(@as(u32, 2), r.symbolic_k);
    try testing.expect(std.mem.indexOf(
        u8,
        r.message.?,
        "Proved bounded-safe up to k=2; unbounded proof open.",
    ) != null);
}

test "symbolic: records, tuples, functions, EXCEPT, div/mod, LET, CASE, enums match Mode A" {
    const tla =
        \\---- MODULE RichSym ----
        \\EXTENDS Integers, Sequences
        \\VARIABLES r, f, t, st
        \\Init ==
        \\    /\ r = [cnt |-> 0, ok |-> TRUE]
        \\    /\ f = [i \in 1..2 |-> 0]
        \\    /\ t = <<1, 2>>
        \\    /\ st = "idle"
        \\Step(i) ==
        \\    LET nxt == (r.cnt + 1) % 4
        \\        st2 == CASE st = "idle" -> "busy" [] OTHER -> "idle"
        \\    IN /\ r' = [r EXCEPT !.cnt = nxt, !.ok = (nxt \div 2) <= 1]
        \\       /\ f' = [f EXCEPT ![i] = IF @ < 2 THEN @ + 1 ELSE @]
        \\       /\ t' = <<Head(t), t[2]>>
        \\       /\ st' = st2
        \\Next == \E i \in 1..2 : Step(i)
        \\Inv ==
        \\    /\ r.ok /\ r.cnt \in 0..3 /\ f[1] <= 2
        \\    /\ f[2] <= 2 /\ Len(t) = 2 /\ st \in {"idle", "busy"}
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    var ma = check_text(tla, cfg, .{ .tier_mode = .force_general });
    defer ma.deinit(testing.allocator);
    var sy = check_text(tla, cfg, .{ .symbolic = true, .symbolic_depth = 12 });
    defer sy.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, ma.status);
    try testing.expectEqual(types.CheckStatus.ok, sy.status);
    try testing.expect(sy.symbolic_proved);
}

test "symbolic: exact deadlock, CONSTRAINT trap, and k=0 violation match Mode A" {
    const dl_tla =
        \\---- MODULE DeadlockSym ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x < 3 /\ x' = x + 1
        \\====
    ;
    var ma_dl = check_text(dl_tla, "INIT Init\nNEXT Next\n", .{ .tier_mode = .force_general });
    defer ma_dl.deinit(testing.allocator);
    var sy_dl = check_text(dl_tla, "INIT Init\nNEXT Next\n", .{ .symbolic = true });
    defer sy_dl.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.deadlock, ma_dl.status);
    try testing.expectEqual(types.CheckStatus.deadlock, sy_dl.status);
    try testing.expectEqual(@as(u32, 3), sy_dl.symbolic_k);
    try testing.expectEqual(@as(u32, 4), sy_dl.depth);

    const trap_tla =
        \\---- MODULE ConstraintTrap ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = x + 1
        \\C == x < 3
        \\Inv == x < 3
        \\====
    ;
    const trap_cfg = "INIT Init\nNEXT Next\nCONSTRAINT C\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var ma_tr = check_text(trap_tla, trap_cfg, .{ .tier_mode = .force_general });
    defer ma_tr.deinit(testing.allocator);
    var sy_tr = check_text(trap_tla, trap_cfg, .{ .symbolic = true });
    defer sy_tr.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, ma_tr.status);
    try testing.expectEqual(types.CheckStatus.invariant, sy_tr.status);
    try testing.expectEqual(@as(u32, 3), sy_tr.symbolic_k);

    const init_bad =
        \\---- MODULE InitBad ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 5
        \\Next == x' = x
        \\Inv == x < 5
        \\====
    ;
    var sy_k0 = check_text(
        init_bad,
        "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        .{ .symbolic = true },
    );
    defer sy_k0.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, sy_k0.status);
    try testing.expect(sy_k0.initial_violation);
    try testing.expectEqual(@as(u32, 0), sy_k0.symbolic_k);
    try testing.expectEqual(@as(u32, 1), sy_k0.depth);
}

test "symbolic: non-linear, temporal, recursive, and non-eliminable deadlock fail loudly" {
    const nl_tla =
        \\---- MODULE NonLin ----
        \\EXTENDS Integers
        \\VARIABLES x, y
        \\Init == x = 2 /\ y = 3
        \\Next == x' = x * y /\ y' = y
        \\Inv == x >= 0
        \\====
    ;
    var r1 = check_text(
        nl_tla,
        "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
        .{ .symbolic = true },
    );
    defer r1.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.runtime_error, r1.status);
    try testing.expect(r1.symbolic_active);

    const live_tla =
        \\---- MODULE LiveSym ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = 1
        \\Spec == Init /\ [][Next]_x
        \\Prop == <>(x = 1)
        \\====
    ;
    try expect_text(live_tla, "SPECIFICATION Spec\nPROPERTY Prop\n", .{ .symbolic = true }, .{
        .status = .runtime_error,
    });

    const rec_tla =
        \\---- MODULE RecSym ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\RECURSIVE F(_)
        \\F(n) == IF n = 0 THEN 0 ELSE 1 + F(n - 1)
        \\Init == x = 0
        \\Next == x' = F(x)
        \\Inv == x >= 0
        \\====
    ;
    try expect_text(
        rec_tla,
        "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
        .{ .symbolic = true },
        .{ .status = .runtime_error },
    );

    const dl_unsup =
        \\---- MODULE NonElimDeadlock ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' > x /\ x' < x + 5
        \\Inv == x >= 0
        \\====
    ;
    try expect_text(dl_unsup, "INIT Init\nNEXT Next\nINVARIANT Inv\n", .{ .symbolic = true }, .{
        .status = .runtime_error,
    });

    var r5 = check_text(
        dl_unsup,
        "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
        .{ .symbolic = true },
    );
    defer r5.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r5.status);
    try testing.expect(r5.symbolic_proved);
}
