//! Unit tests for `btor2.zig` (BTOR2 export, witness simulation, constraints, IC3 guards).

const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const btor2 = @import("btor2.zig");
const simulate = @import("simulate.zig");
const types = @import("types.zig");

const Allocator = std.mem.Allocator;

test "BTOR2 export: DieHard lowers cleanly and simulates counterexample witness" {
    const gpa = std.testing.allocator;
    const tla =
        \\---- MODULE DieHard ----
        \\EXTENDS Integers
        \\VARIABLES small, big
        \\TypeOK == small \in 0..3 /\ big \in 0..5
        \\Init == small = 0 /\ big = 0
        \\FillSmall == small' = 3 /\ UNCHANGED big
        \\FillBig == big' = 5 /\ UNCHANGED small
        \\EmptySmall == small' = 0 /\ UNCHANGED big
        \\EmptyBig == big' = 0 /\ UNCHANGED small
        \\SmallToBig ==
        \\  IF big + small <= 5 THEN big' = big + small /\ small' = 0
        \\  ELSE big' = 5 /\ small' = small - (5 - big)
        \\BigToSmall ==
        \\  IF big + small <= 3 THEN small' = big + small /\ big' = 0
        \\  ELSE small' = 3 /\ big' = big - (3 - small)
        \\Next == FillSmall \/ FillBig \/ EmptySmall \/ EmptyBig \/ SmallToBig \/ BigToSmall
        \\NotFour == big # 4
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANTS TypeOK NotFour\nCHECK_DEADLOCK FALSE\n";
    var tm = try simulate.TestModel.create(gpa, tla, cfg);
    defer tm.destroy(gpa);
    var exp = try btor2.export_model(gpa, &tm.env, .{});
    defer exp.deinit(gpa);
    try std.testing.expect(!exp.use_init_done);
    try std.testing.expect(exp.exact_domains);
    try std.testing.expectEqual(@as(usize, 2), exp.states.len);
    try std.testing.expectEqual(@as(usize, 2), exp.bads.len);
    try std.testing.expect(std.mem.indexOf(u8, exp.btor2_text, "sort bitvec 1") != null);
    try std.testing.expect(std.mem.indexOf(u8, exp.btor2_text, "inv_NotFour") != null);
}

test "BTOR2 export: multi-state Init emits __init_done latch and witness decodes cleanly" {
    const gpa = std.testing.allocator;
    const tla =
        \\---- MODULE MultiCounter ----
        \\EXTENDS Integers
        \\VARIABLES x, y
        \\TypeOK == x \in 0..4 /\ y \in 0..4
        \\Init == x \in 0..2 /\ y = x
        \\Next == x < 4 /\ x' = x + 1 /\ y' = y + 1
        \\Inv == x < 4
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var tm = try simulate.TestModel.create(gpa, tla, cfg);
    defer tm.destroy(gpa);
    var exp = try btor2.export_model(gpa, &tm.env, .{});
    defer exp.deinit(gpa);
    try std.testing.expect(exp.use_init_done);
    try std.testing.expect(std.mem.indexOf(u8, exp.btor2_text, "__init_done") != null);
    // Construct a minimal BTOR2 witness using #0..#3 state assignments and verify replay.
    const wit_text =
        \\sat
        \\b0
        \\#0
        \\0 0 __init_done#0
        \\1 000 x#0
        \\2 000 y#0
        \\@0
        \\0 010 __init_x@0
        \\1 010 __init_y@0
        \\#1
        \\0 1 __init_done#1
        \\1 010 x#1
        \\2 010 y#1
        \\@1
        \\#2
        \\0 1 __init_done#2
        \\1 011 x#2
        \\2 011 y#2
        \\@2
        \\#3
        \\0 1 __init_done#3
        \\1 100 x#3
        \\2 100 y#3
        \\@3
        \\.
    ;
    var parsed = try btor2.parse_witness(gpa, wit_text, 1);
    defer parsed.deinit(gpa);
    try std.testing.expectEqual(btor2.WitnessVerdict.sat, parsed.verdict);
    var res = try btor2.decode_and_verify_witness(gpa, &tm.env, &exp, &parsed, false);
    defer res.deinit(gpa);
    try std.testing.expectEqual(types.CheckStatus.invariant, res.status);
    try std.testing.expectEqual(@as(u32, 3), res.depth);
    try std.testing.expect(res.trace_text != null);
}

test "BTOR2 export: records, fixed-domain functions, bitsets, and witness unsat parsing" {
    const gpa = std.testing.allocator;
    const tla =
        \\---- MODULE MiniCommit ----
        \\VARIABLES st, done, msgs
        \\Nodes == {"a", "b"}
        \\TypeOK == /\ st \in [Nodes -> {"work", "prep", "comm"}]
        \\          /\ done \in BOOLEAN
        \\          /\ msgs \subseteq Nodes
        \\Init == st = [n \in Nodes |-> "work"] /\ done = FALSE /\ msgs = {}
        \\Prep(n) == /\ st[n] = "work"
        \\           /\ st' = [st EXCEPT ![n] = "prep"]
        \\           /\ msgs' = msgs \cup {n}
        \\           /\ UNCHANGED done
        \\Finish == /\ ~done /\ msgs = Nodes /\ done' = TRUE /\ UNCHANGED <<st, msgs>>
        \\Next == Finish \/ \E n \in Nodes : Prep(n)
        \\Safe == done => msgs = Nodes
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANTS TypeOK Safe\nCHECK_DEADLOCK FALSE\n";
    var tm = try simulate.TestModel.create(gpa, tla, cfg);
    defer tm.destroy(gpa);
    var exp = try btor2.export_model(gpa, &tm.env, .{});
    defer exp.deinit(gpa);
    try std.testing.expect(exp.exact_domains);
    try std.testing.expectEqual(@as(usize, 4), exp.states.len);
    try std.testing.expectEqual(@as(usize, 2), exp.bads.len);
    // Partial unsat (only b0) must stay unknown; both b0 and b1 => unsat.
    var p_partial = try btor2.parse_witness(gpa, "unsat\nb0\n", 2);
    defer p_partial.deinit(gpa);
    try std.testing.expectEqual(btor2.WitnessVerdict.unknown, p_partial.verdict);
    var p_all = try btor2.parse_witness(gpa, "unsat\nb0\nunsat\nb1\n", 2);
    defer p_all.deinit(gpa);
    try std.testing.expectEqual(btor2.WitnessVerdict.unsat, p_all.verdict);
}

test "BTOR2 witness simulator reconstructs intermediate states from input-only trace" {
    const gpa = std.testing.allocator;
    const tla =
        \\---- MODULE StepSim ----
        \\EXTENDS Integers
        \\VARIABLES x
        \\TypeOK == x \in 0..3
        \\Init == x = 0
        \\Next == x < 3 /\ x' = x + 1
        \\Inv == x < 2
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var tm = try simulate.TestModel.create(gpa, tla, cfg);
    defer tm.destroy(gpa);
    var exp = try btor2.export_model(gpa, &tm.env, .{});
    defer exp.deinit(gpa);
    // Input-only witness (no #1, #2 state lines): simulator must reconstruct x=0 -> 1 -> 2!
    const wit_text =
        \\sat
        \\b0
        \\#0
        \\0 00 x#0
        \\@0
        \\@1
        \\@2
        \\.
    ;
    var parsed = try btor2.parse_witness(gpa, wit_text, 1);
    defer parsed.deinit(gpa);
    var res = try btor2.decode_and_verify_witness(gpa, &tm.env, &exp, &parsed, false);
    defer res.deinit(gpa);
    try std.testing.expectEqual(types.CheckStatus.invariant, res.status);
    try std.testing.expectEqual(@as(u32, 3), res.depth);
}

fn constraint_witness(gpa: Allocator, steps: u32) btor2.BtorError!btor2.ParsedWitness {
    assert(steps >= 1);
    assert(steps <= 8);
    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    w.writeAll("sat\nb0\n#0\n0 000 x#0\n") catch unreachable;
    var f: u32 = 0;
    while (f <= steps) : (f += 1) w.print("@{d}\n", .{f}) catch unreachable;
    w.writeAll(".\n") catch unreachable;
    return btor2.parse_witness(gpa, w.buffered(), 1);
}

test "BTOR2 CONSTRAINT: invariants are checked on generated successors outside CONSTRAINT" {
    const gpa = std.testing.allocator;
    // pipeline.zig's ConstraintTrap: TLC generates x = 3 (outside C), checks Inv on it, and
    // reports the violation; only exploration *from* x = 3 is cut off.
    const tla =
        \\---- MODULE ConstraintTrap ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\TypeOK == x \in 0..7
        \\Init == x = 0
        \\Next == x' = x + 1
        \\C == x < 3
        \\Inv == x < 3
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nCONSTRAINT C\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var tm = try simulate.TestModel.create(gpa, tla, cfg);
    defer tm.destroy(gpa);
    var exp = try btor2.export_model(gpa, &tm.env, .{});
    defer exp.deinit(gpa);
    try std.testing.expect(exp.exact_domains);
    try std.testing.expectEqual(@as(usize, 1), exp.states.len);
    try std.testing.expectEqual(@as(usize, 1), exp.bads.len);
    // Three steps from x = 0 must reach x = 3 (the old encoding folded C over the successor
    // into the guard, so x stuttered at 2 and the violation was unreachable for IC3).
    var parsed = try constraint_witness(gpa, 3);
    defer parsed.deinit(gpa);
    var res = try btor2.decode_and_verify_witness(gpa, &tm.env, &exp, &parsed, false);
    defer res.deinit(gpa);
    try std.testing.expectEqual(types.CheckStatus.invariant, res.status);
    try std.testing.expectEqual(@as(u32, 4), res.depth);
    // A fourth step must not happen: x = 3 is outside C, so it is never expanded.
    var parsed4 = try constraint_witness(gpa, 4);
    defer parsed4.deinit(gpa);
    const frames = try btor2.simulate_witness(gpa, &exp, &parsed4);
    defer btor2.free_frame_states(gpa, frames);
    try std.testing.expectEqual(@as(usize, 5), frames.len);
    try std.testing.expectEqual(frames[3].values[0], frames[4].values[0]);
}

test "BTOR2 CONSTRAINT: deadlock is only reported on states inside the model" {
    const gpa = std.testing.allocator;
    const tla =
        \\---- MODULE ConstraintNoDeadlock ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\TypeOK == x \in 0..7
        \\Init == x = 0
        \\Next == x' = x + 1
        \\C == x < 3
        \\====
    ;
    var tm = try simulate.TestModel.create(gpa, tla, "INIT Init\nNEXT Next\nCONSTRAINT C\n");
    defer tm.destroy(gpa);
    var exp = try btor2.export_model(gpa, &tm.env, .{ .check_deadlock = true });
    defer exp.deinit(gpa);
    try std.testing.expect(exp.deadlock_encoded);
    try std.testing.expectEqual(@as(usize, 1), exp.bads.len);
    try std.testing.expectEqual(btor2.BadKind.deadlock, exp.bads[0].kind);
    // x = 3 is reachable but outside C: TLC never expands it, so it is no deadlock. A witness
    // ending there must not replay as one (Next is always enabled, so no state deadlocks).
    var parsed = try constraint_witness(gpa, 3);
    defer parsed.deinit(gpa);
    try std.testing.expectError(
        error.TraceReplayFailed,
        btor2.decode_and_verify_witness(gpa, &tm.env, &exp, &parsed, false),
    );
}

test "BTOR2 ACTION_CONSTRAINT: violating step is generated and checked, then not expanded" {
    const gpa = std.testing.allocator;
    const tla =
        \\---- MODULE ActionTrap ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\TypeOK == x \in 0..7
        \\Init == x = 0
        \\Next == x' = x + 1
        \\AC == x' < 2
        \\Inv == x < 2
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nACTION_CONSTRAINT AC\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var tm = try simulate.TestModel.create(gpa, tla, cfg);
    defer tm.destroy(gpa);
    var exp = try btor2.export_model(gpa, &tm.env, .{});
    defer exp.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 2), exp.states.len);
    try std.testing.expect(std.mem.indexOf(u8, exp.btor2_text, "__ac_ok") != null);
    // x = 2 comes from a step violating AC: TLC still checks Inv on it (violated, depth 3).
    var parsed = try constraint_witness(gpa, 2);
    defer parsed.deinit(gpa);
    var res = try btor2.decode_and_verify_witness(gpa, &tm.env, &exp, &parsed, false);
    defer res.deinit(gpa);
    try std.testing.expectEqual(types.CheckStatus.invariant, res.status);
    try std.testing.expectEqual(@as(u32, 3), res.depth);
    // ...but x = 2 is never expanded: the next step stutters.
    var parsed3 = try constraint_witness(gpa, 3);
    defer parsed3.deinit(gpa);
    const frames = try btor2.simulate_witness(gpa, &exp, &parsed3);
    defer btor2.free_frame_states(gpa, frames);
    try std.testing.expectEqual(frames[2].values[0], frames[3].values[0]);
}

test "IC3 never claims a proof while temporal or action PROPERTYs are unchecked" {
    if (comptime builtin.target.os.tag == .freestanding) return;
    const gpa = std.testing.allocator;
    var threaded = std.Io.Threaded.init(gpa, .{});
    defer threaded.deinit();
    const io = threaded.io();
    const lasso =
        \\---- MODULE Lasso ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = 1 - x
        \\Spec == Init /\ [][Next]_x /\ WF_x(Next)
        \\Prop == <>(x = 5)
        \\Inv == x \in 0..1
        \\Steps == [][x' # x]_x
        \\====
    ;
    const cfgs = [_][]const u8{
        // Astra's repro: no invariant at all, so BTOR2 has zero bads.
        "SPECIFICATION Spec\nPROPERTY Prop\nCHECK_DEADLOCK FALSE\n",
        // Passing invariant + failing liveness.
        "SPECIFICATION Spec\nINVARIANT Inv\nPROPERTY Prop\nCHECK_DEADLOCK FALSE\n",
        // Action property only.
        "SPECIFICATION Spec\nPROPERTY Steps\nCHECK_DEADLOCK FALSE\n",
    };
    for (cfgs) |cfg| {
        var tm = try simulate.TestModel.create(gpa, lasso, cfg);
        defer tm.destroy(gpa);
        try std.testing.expect(btor2.unencoded_obligation(&tm.env) != null);
        try std.testing.expect((try btor2.ic3_fallback_reason(gpa, &tm.env, true)) != null);
        var res = try btor2.run_ic3(gpa, io, &tm.env, .{ .solver_path = "/usr/bin/false" });
        defer res.deinit(gpa);
        try std.testing.expect(res.status != .ok);
        try std.testing.expect(!res.symbolic_proved);
    }
    // A pure-safety spec keeps the IC3 route (no fallback reason).
    var safe = try simulate.TestModel.create(gpa, lasso, "INIT Init\nNEXT Next\nINVARIANT Inv\n");
    defer safe.destroy(gpa);
    try std.testing.expect(btor2.unencoded_obligation(&safe.env) == null);
    try std.testing.expect((try btor2.ic3_fallback_reason(gpa, &safe.env, true)) == null);
}

test "IC3 evaluates ASSUME before claiming anything" {
    if (comptime builtin.target.os.tag == .freestanding) return;
    const gpa = std.testing.allocator;
    var threaded = std.Io.Threaded.init(gpa, .{});
    defer threaded.deinit();
    const tla =
        \\---- MODULE AssumeBad ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\ASSUME 1 = 2
        \\Init == x = 0
        \\Next == x' = x
        \\====
    ;
    var tm = try simulate.TestModel.create(gpa, tla, "INIT Init\nNEXT Next\n");
    defer tm.destroy(gpa);
    var res = try btor2.run_ic3(gpa, threaded.io(), &tm.env, .{ .solver_path = "/usr/bin/false" });
    defer res.deinit(gpa);
    try std.testing.expectEqual(types.CheckStatus.assumption, res.status);
    try std.testing.expect(!res.symbolic_proved);
}

test "BTOR2 export: OOM inside a bound-set binder returns OutOfMemory and leaves no state" {
    const gpa = std.testing.allocator;
    const tla =
        \\---- MODULE OomBinder ----
        \\EXTENDS Naturals
        \\VARIABLE v
        \\TypeOK == v \in 0..3
        \\Init == v = 0
        \\Next == v < 3 /\ v' = v + 1
        \\Inv == \E x \in {y \in 0..3 : y > 1} : x # v \/ v < 2
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANTS TypeOK Inv\nCHECK_DEADLOCK FALSE\n";
    var tm = try simulate.TestModel.create(gpa, tla, cfg);
    defer tm.destroy(gpa);
    const max_fail_index: usize = 4096;
    var fail_index: usize = 0;
    while (fail_index < max_fail_index) : (fail_index += 1) {
        var fa = std.testing.FailingAllocator.init(gpa, .{ .fail_index = fail_index });
        if (btor2.export_model(fa.allocator(), &tm.env, .{})) |exp| {
            var owned = exp;
            owned.deinit(fa.allocator());
            break;
        } else |err| {
            try std.testing.expectEqual(error.OutOfMemory, err);
        }
    } else return error.TestUnexpectedResult;
    try std.testing.expect(fail_index > 0);
}
