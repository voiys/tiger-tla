//! Unit and soundness tests for `symbolic.zig` (part 2: differential fuzz & P0/P1 soundness).

const std = @import("std");
const assert = std.debug.assert;
const schema_mod = @import("symbolic_schema.zig");
const sym = @import("symbolic.zig");
const th = @import("symbolic_tests_prove.zig");
const types = @import("types.zig");

const testing = std.testing;
const Allocator = std.mem.Allocator;
const EnumTable = schema_mod.EnumTable;
const CtiTriage = sym.CtiTriage;
const TestHarness = th.TestHarness;
const test_prove = th.test_prove;
const test_symbolic = th.test_symbolic;
const gen_fuzz_int_spec = th.gen_fuzz_int_spec;
const gen_fuzz_fcn_set_spec = th.gen_fuzz_fcn_set_spec;
const check_fuzz_instance = th.check_fuzz_instance;

test "prove: differential randomized fuzz test vs explicit BFS (0 false proofs, 0 leaks)" {
    const gpa = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x5A17_F002_CAFE_BEEF);
    const rng = prng.random();
    var counts = [5]u32{ 0, 0, 0, 0, 0 };

    // 24 randomized affine integer transition systems
    const int_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    for (0..24) |_| {
        const tla = try gen_fuzz_int_spec(gpa, rng);
        defer gpa.free(tla);
        try check_fuzz_instance(gpa, tla, int_cfg, &counts);
    }

    // 16 randomized finite-domain function/EXCEPT + finite-set transition systems
    const fs_cfg =
        "CONSTANT Procs = {p1, p2}\nINIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    for (0..16) |_| {
        const tla = try gen_fuzz_fcn_set_spec(gpa, rng);
        defer gpa.free(tla);
        try check_fuzz_instance(gpa, tla, fs_cfg, &counts);
    }

    // 12 randomized record + tuple + enum transition systems
    for (0..12) |_| {
        const tla = try gen_fuzz_rec_spec(gpa, rng);
        defer gpa.free(tla);
        try check_fuzz_instance(gpa, tla, int_cfg, &counts);
    }

    // Verify all four substantive verdicts were exercised by the randomized suite!
    try testing.expect(counts[@backingInt(CtiTriage.proved)] > 0);
    try testing.expect(counts[@backingInt(CtiTriage.init_violated)] > 0);
    try testing.expect(counts[@backingInt(CtiTriage.reachable_bug)] > 0);
    try testing.expect(counts[@backingInt(CtiTriage.unreachable_strengthen_inv)] > 0);
}

fn gen_fuzz_rec_spec(gpa: Allocator, rng: std.Random) ![]u8 {
    const a0 = rng.intRangeAtMost(i32, 0, 2);
    const b0 = rng.intRangeAtMost(i32, 0, 2);
    const lim = rng.intRangeAtMost(i32, 2, 4);
    const inv_lim = rng.intRangeAtMost(i32, 1, 5);
    const tag0: []const u8 = if (rng.boolean()) "\"lo\"" else "\"hi\"";
    const strong = rng.boolean();
    const extra: []const u8 = if (strong)
        " /\\ r.a >= 0 /\\ r.b >= 0 /\\ r.b <= t[1] + 2"
    else
        "";
    assert(tag0.len > 0);
    const tmpl =
        \\---- MODULE FuzzRec ----
        \\EXTENDS Integers
        \\VARIABLES r, t
        \\TypeOK == r \in [a: Int, b: Int, tag: {{"lo", "hi"}}] /\ t \in (Int \X Int)
        \\Init == r = [a |-> {d}, b |-> {d}, tag |-> {s}] /\ t = <<{d}, {d}>>
        \\Next ==
        \\  \/ (r.a < {d} /\ r' = [r EXCEPT !.a = @ + 1, !.tag = "hi"]
        \\      /\ t' = <<t[1] + 1, t[2]>>)
        \\  \/ (r.a >= {d} /\ r' = [r EXCEPT !.a = 0, !.tag = "lo"] /\ t' = <<0, t[2]>>)
        \\Inv == TypeOK /\ r.a <= {d}{s}
        \\====
        \\
    ;
    return std.fmt.allocPrint(gpa, tmpl, .{ a0, b0, tag0, a0, b0, lim, lim, inv_lim, extra });
}

test "prove: triage_depth sensitivity (depth 0 catches 1-step bug; shallow vs deep radius)" {
    const gpa = testing.allocator;
    const tla1 =
        \\---- MODULE OneStepBug ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = x + 1
        \\Inv == x < 1
        \\====
    ;
    var r0 = try test_prove(tla1, "INIT Init\nNEXT Next\nINVARIANT Inv\n", .{
        .triage_depth = 0,
    });
    defer r0.deinit(gpa);
    try testing.expectEqual(CtiTriage.reachable_bug, r0.triage);
    try testing.expectEqual(@as(?u32, 0), r0.cti.?.reach_depth);

    const tla5 =
        \\---- MODULE FiveStepBug ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x < 6 /\ x' = x + 1
        \\Inv == x < 5
        \\====
    ;
    var r_shallow = try test_prove(tla5, "INIT Init\nNEXT Next\nINVARIANT Inv\n", .{
        .triage_depth = 2,
    });
    defer r_shallow.deinit(gpa);
    try testing.expectEqual(CtiTriage.unreachable_strengthen_inv, r_shallow.triage);
    try testing.expectEqual(@as(u32, 2), r_shallow.cti.?.triage_depth_explored);
    try testing.expect(!r_shallow.cti.?.unreachable_exact);

    var r_deep = try test_prove(tla5, "INIT Init\nNEXT Next\nINVARIANT Inv\n", .{
        .triage_depth = 5,
    });
    defer r_deep.deinit(gpa);
    try testing.expectEqual(CtiTriage.reachable_bug, r_deep.triage);
    try testing.expectEqual(@as(?u32, 4), r_deep.cti.?.reach_depth);
}

test "symbolic & prove: tuples, records, UNION, set_map, fcn_single (:>), fcn_combine (@@)" {
    const gpa = testing.allocator;
    const tla =
        \\---- MODULE WideOps ----
        \\EXTENDS Naturals, FiniteSets, TLC
        \\VARIABLES r, pair, bag
        \\TypeOK ==
        \\    /\ r \in [a: Nat, b: Nat]
        \\    /\ pair \in (Nat \X BOOLEAN)
        \\    /\ bag \in SUBSET {1, 2, 3}
        \\Init ==
        \\    /\ r = [a |-> 1, b |-> 1]
        \\    /\ pair = <<1, TRUE>>
        \\    /\ bag = UNION {{1}, {2}}
        \\Step ==
        \\    /\ r' = [a |-> r.a + 1, b |-> r.b + 1]
        \\    /\ pair' = <<pair[1] + 1, ~pair[2]>>
        \\    /\ bag' = (bag \cup {3}) \cap {1, 2, 3}
        \\Inv ==
        \\    /\ TypeOK
        \\    /\ r.a = r.b
        \\    /\ pair[1] = r.a
        \\    /\ 1 \in bag
        \\    /\ LET m == (1 :> r.a) @@ (2 :> r.b) IN m[1] = m[2]
        \\    /\ 2 \in {k + 1 : k \in {1, 2}}
        \\====
    ;
    const cfg = "INIT Init\nNEXT Step\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var rp = try test_prove(tla, cfg, .{});
    defer rp.deinit(gpa);
    try testing.expectEqual(CtiTriage.proved, rp.triage);

    var rs = try test_symbolic(tla, cfg, .{
        .symbolic = true,
        .symbolic_depth = 4,
        .check_deadlock = false,
    });
    defer rs.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, rs.status);
    try testing.expect(rs.symbolic_proved);
}

test "soundness P0: domain closure rejects or widens growing sets and sequence length changes" {
    const gpa = testing.allocator;
    const grow_set_tla =
        \\---- MODULE GrowSet ----
        \\VARIABLE S
        \\Init == S = {1}
        \\Next == S' = S \cup {2}
        \\Inv == 2 \notin S
        \\====
    ;
    const grow_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var rs_grow = try test_symbolic(grow_set_tla, grow_cfg, .{
        .symbolic = true,
        .symbolic_depth = 4,
        .check_deadlock = false,
    });
    defer rs_grow.deinit(gpa);
    try testing.expect(!rs_grow.symbolic_proved);
    try testing.expectEqual(types.CheckStatus.invariant, rs_grow.status);

    var rp_grow = try test_prove(grow_set_tla, grow_cfg, .{ .triage_depth = 3 });
    defer rp_grow.deinit(gpa);
    try testing.expectEqual(CtiTriage.reachable_bug, rp_grow.triage);

    const unbounded_set_tla =
        \\---- MODULE UnboundedSet ----
        \\EXTENDS Naturals
        \\VARIABLE S
        \\Init == S = {1}
        \\Next == \E y \in Nat : S' = S \cup {y}
        \\Inv == 2 \notin S
        \\====
    ;
    var rs_unb = try test_symbolic(unbounded_set_tla, grow_cfg, .{
        .symbolic = true,
        .symbolic_depth = 4,
        .check_deadlock = false,
    });
    defer rs_unb.deinit(gpa);
    try testing.expect(!rs_unb.symbolic_proved);
    try testing.expectEqual(types.CheckStatus.runtime_error, rs_unb.status);

    const tail_tla =
        \\---- MODULE TailSeq ----
        \\EXTENDS Sequences
        \\VARIABLE s
        \\Init == s = <<1, 2>>
        \\Next == s' = Tail(s)
        \\Inv == Len(s) = 2
        \\====
    ;
    var rs_tail = try test_symbolic(tail_tla, grow_cfg, .{
        .symbolic = true,
        .symbolic_depth = 4,
        .check_deadlock = false,
    });
    defer rs_tail.deinit(gpa);
    try testing.expect(!rs_tail.symbolic_proved);
    try testing.expectEqual(types.CheckStatus.runtime_error, rs_tail.status);

    var rp_tail = try test_prove(tail_tla, grow_cfg, .{});
    defer rp_tail.deinit(gpa);
    try testing.expectEqual(CtiTriage.unknown, rp_tail.triage);

    const concat_tla =
        \\---- MODULE ConcatSeq ----
        \\EXTENDS Sequences
        \\VARIABLE s
        \\Init == s = <<1>>
        \\Next == s' = s \o <<2>>
        \\Inv == Len(s) = 1
        \\====
    ;
    var rs_cat = try test_symbolic(concat_tla, grow_cfg, .{
        .symbolic = true,
        .symbolic_depth = 3,
        .check_deadlock = false,
    });
    defer rs_cat.deinit(gpa);
    try testing.expect(!rs_cat.symbolic_proved);
    try testing.expectEqual(types.CheckStatus.runtime_error, rs_cat.status);
}

test "soundness P0: symbolic set equality and set difference preserve extensionality" {
    const gpa = testing.allocator;
    const ext_tla =
        \\---- MODULE SetExt ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 1
        \\Next == UNCHANGED x
        \\Inv == {x} # {x + 0}
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var rs = try test_symbolic(ext_tla, cfg, .{
        .symbolic = true,
        .symbolic_depth = 2,
        .check_deadlock = false,
    });
    defer rs.deinit(gpa);
    try testing.expect(!rs.symbolic_proved);
    try testing.expectEqual(types.CheckStatus.invariant, rs.status);

    var rp = try test_prove(ext_tla, cfg, .{});
    defer rp.deinit(gpa);
    try testing.expectEqual(CtiTriage.init_violated, rp.triage);

    const diff_tla =
        \\---- MODULE SetDiffExt ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x \in {1, 3}
        \\Next == UNCHANGED x
        \\Inv == ({x} \ {1}) # ({x} \ {2})
        \\====
    ;
    var rs_diff = try test_symbolic(diff_tla, cfg, .{
        .symbolic = true,
        .symbolic_depth = 2,
        .check_deadlock = false,
    });
    defer rs_diff.deinit(gpa);
    try testing.expect(!rs_diff.symbolic_proved);
    try testing.expectEqual(types.CheckStatus.invariant, rs_diff.status);

    const ok_tla =
        \\---- MODULE SetExtSafe ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 1
        \\Next == UNCHANGED x
        \\Inv == {x} = {x + 0} /\ ({x} \ {2}) = ({x} \ {3})
        \\====
    ;
    var rs_ok = try test_symbolic(ok_tla, cfg, .{
        .symbolic = true,
        .symbolic_depth = 2,
        .check_deadlock = false,
    });
    defer rs_ok.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, rs_ok.status);
    try testing.expect(rs_ok.symbolic_proved);
}

test "soundness P0: record field names pre-scanned and EnumTable frozen rejects late strings" {
    const gpa = testing.allocator;
    const domain_tla =
        \\---- MODULE DomainRecField ----
        \\VARIABLE x
        \\Init == x = "a"
        \\Next == x' \in DOMAIN [b |-> x]
        \\Inv == x = "a"
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var rs = try test_symbolic(domain_tla, cfg, .{
        .symbolic = true,
        .symbolic_depth = 3,
        .check_deadlock = false,
    });
    defer rs.deinit(gpa);
    try testing.expect(!rs.symbolic_proved);
    try testing.expectEqual(types.CheckStatus.invariant, rs.status);

    var rp = try test_prove(domain_tla, cfg, .{ .triage_depth = 2 });
    defer rp.deinit(gpa);
    try testing.expectEqual(CtiTriage.reachable_bug, rp.triage);

    var h: TestHarness = undefined;
    try h.init_in_place(gpa, domain_tla, cfg);
    defer h.deinit(gpa);
    var enums: EnumTable = .{};
    defer enums.deinit(gpa);
    const a_id = h.env.pool.mk_str(try h.env.strings.intern(gpa, "a")) catch unreachable;
    _ = try enums.intern_val(gpa, &h.env.pool, a_id);
    enums.freeze();
    const late_id = h.env.pool.mk_str(try h.env.strings.intern(gpa, "late_str")) catch unreachable;
    try testing.expectError(error.Unsupported, enums.intern_val(gpa, &h.env.pool, late_id));
}

test "soundness P1: deadlock enabledness eliminates witness vars and fails loud on replay errors" {
    const gpa = testing.allocator;
    const huge_live_tla =
        \\---- MODULE HugeWitnessLive ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Next == \E i \in 1..1000000000 : x' \in 1..i
        \\====
    ;
    var rs_live = try test_symbolic(huge_live_tla, "INIT Init\nNEXT Next\n", .{
        .symbolic = true,
        .symbolic_depth = 2,
        .check_deadlock = true,
    });
    defer rs_live.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, rs_live.status);
    try testing.expect(rs_live.symbolic_proved);

    const huge_empty_tla =
        \\---- MODULE HugeWitnessDeadlock ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Next == \E i \in -5..0 : x' \in 1..i
        \\====
    ;
    var rs_dl = try test_symbolic(huge_empty_tla, "INIT Init\nNEXT Next\n", .{
        .symbolic = true,
        .symbolic_depth = 2,
        .check_deadlock = true,
    });
    defer rs_dl.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.deadlock, rs_dl.status);

    const huge_div_tla =
        \\---- MODULE HugeNonElim ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Next == \E i \in 1..1000000000 : (i \div 2 = 3) /\ x' = i
        \\====
    ;
    var rs_non = try test_symbolic(huge_div_tla, "INIT Init\nNEXT Next\n", .{
        .symbolic = true,
        .symbolic_depth = 2,
        .check_deadlock = true,
    });
    defer rs_non.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.runtime_error, rs_non.status);
    try testing.expect(!rs_non.symbolic_proved);
}

test "soundness P1: out-of-domain, missing CASE, and empty CHOOSE fail unless guarded" {
    const gpa = testing.allocator;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";

    const oob_tla =
        \\---- MODULE OutOfDomainSeq ----
        \\EXTENDS Integers
        \\VARIABLE i
        \\Init == i = 0
        \\Next == UNCHANGED i
        \\Inv == <<1>>[i] \in Int
        \\====
    ;
    var rs_oob = try test_symbolic(oob_tla, cfg, .{
        .symbolic = true,
        .symbolic_depth = 2,
        .check_deadlock = false,
    });
    defer rs_oob.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.runtime_error, rs_oob.status);
    try testing.expect(!rs_oob.symbolic_proved);

    var rp_oob = try test_prove(oob_tla, cfg, .{});
    defer rp_oob.deinit(gpa);
    try testing.expect(rp_oob.triage != .proved);

    const guarded_tla =
        \\---- MODULE GuardedOutOfDomain ----
        \\EXTENDS Integers
        \\VARIABLE i
        \\Init == i = 0
        \\Next == UNCHANGED i
        \\Inv == (i > 0) => (<<1>>[i] \in Int)
        \\====
    ;
    var rs_ok = try test_symbolic(guarded_tla, cfg, .{
        .symbolic = true,
        .symbolic_depth = 2,
        .check_deadlock = false,
    });
    defer rs_ok.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, rs_ok.status);
    try testing.expect(rs_ok.symbolic_proved);

    const case_tla =
        \\---- MODULE MissingCase ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Next == UNCHANGED x
        \\Inv == (CASE x = 1 -> 1) \in Int
        \\====
    ;
    var rs_case = try test_symbolic(case_tla, cfg, .{
        .symbolic = true,
        .symbolic_depth = 2,
        .check_deadlock = false,
    });
    defer rs_case.deinit(gpa);
    try testing.expect(!rs_case.symbolic_proved);
    try testing.expectEqual(types.CheckStatus.runtime_error, rs_case.status);

    const choose_tla =
        \\---- MODULE WitnesslessChoose ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Next == UNCHANGED x
        \\Inv == (CHOOSE y \in {1, 2} : y > 5) \in Int
        \\====
    ;
    var rs_ch = try test_symbolic(choose_tla, cfg, .{
        .symbolic = true,
        .symbolic_depth = 2,
        .check_deadlock = false,
    });
    defer rs_ch.deinit(gpa);
    try testing.expect(!rs_ch.symbolic_proved);
    try testing.expectEqual(types.CheckStatus.runtime_error, rs_ch.status);
}

test "soundness P1: nested quantifier inside function definition keeps domain stacks in lockstep" {
    const gpa = testing.allocator;
    const nested_tla =
        \\---- MODULE FcnNestedQuant ----
        \\EXTENDS Integers
        \\VARIABLE f
        \\Init == f = [i \in 1..2 |-> \A j \in 1..2 : i + j > 0]
        \\Next == UNCHANGED f
        \\Inv == f[1] /\ f[2]
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var rs = try test_symbolic(nested_tla, cfg, .{
        .symbolic = true,
        .symbolic_depth = 2,
        .check_deadlock = false,
    });
    defer rs.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, rs.status);
    try testing.expect(rs.symbolic_proved);

    var rp = try test_prove(nested_tla, cfg, .{});
    defer rp.deinit(gpa);
    try testing.expectEqual(CtiTriage.proved, rp.triage);
}

test "soundness P0: prove consecution catches partial fault on disabled branch and constraint" {
    const gpa = testing.allocator;
    const trap_tla =
        \\---- MODULE ProvePartialTrap ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLE x
        \\Init == x = 0
        \\Next == (x = 0 /\ x' = 1) \/ (x = 1 /\ <<1>>[x + 1] = 0 /\ FALSE /\ x' = x)
        \\Inv == x \in {0, 1}
        \\====
    ;
    const trap_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var rp_trap = try test_prove(trap_tla, trap_cfg, .{});
    defer rp_trap.deinit(gpa);
    try testing.expectEqual(CtiTriage.unknown, rp_trap.triage);
    try testing.expect(!rp_trap.consecution_proved);

    const cons_tla =
        \\---- MODULE ProveConsTrap ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x = 0 /\ x' = 1
        \\Inv == x \in {0, 1}
        \\Cons == x = 0 \/ <<1>>[x + 1] = 1
        \\====
    ;
    const cons_cfg =
        "INIT Init\nNEXT Next\nINVARIANT Inv\nCONSTRAINT Cons\nCHECK_DEADLOCK FALSE\n";
    var rp_cons = try test_prove(cons_tla, cons_cfg, .{});
    defer rp_cons.deinit(gpa);
    try testing.expectEqual(CtiTriage.unknown, rp_cons.triage);
    try testing.expect(!rp_cons.consecution_proved);
}

fn expect_sym_case(
    tla: []const u8,
    cfg: []const u8,
    depth: u32,
    deadlock: bool,
    want_status: types.CheckStatus,
    want_proved: ?bool,
) !void {
    const gpa = testing.allocator;
    var rs = try test_symbolic(tla, cfg, .{
        .symbolic = true,
        .symbolic_depth = depth,
        .check_deadlock = deadlock,
    });
    defer rs.deinit(gpa);
    try testing.expectEqual(want_status, rs.status);
    if (want_proved) |wp| try testing.expectEqual(wp, rs.symbolic_proved);
}

fn expect_prove_case(tla: []const u8, cfg: []const u8, want: ?CtiTriage) !void {
    const gpa = testing.allocator;
    var rp = try test_prove(tla, cfg, .{});
    defer rp.deinit(gpa);
    if (want) |w| {
        try testing.expectEqual(w, rp.triage);
    } else {
        try testing.expect(rp.triage != .proved);
    }
}

test "soundness A-T438-3: box_act, angle_act, non-record EXCEPT, and param/LET Skolem replay" {
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";

    const angle_tla =
        \\---- MODULE AngleBoolFalseProof ----
        \\VARIABLE x
        \\Init == x = TRUE
        \\Next == <<x' = FALSE>>_x
        \\Inv == x = TRUE
        \\====
    ;
    try expect_sym_case(angle_tla, cfg, 2, false, .invariant, false);
    try expect_prove_case(angle_tla, cfg, .reachable_bug);

    const box_tla =
        \\---- MODULE BoxInt ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Step == x < 3 /\ x' = x + 1
        \\Next == [Step]_x
        \\Inv == x <= 3
        \\====
    ;
    try expect_sym_case(box_tla, cfg, 4, false, .ok, true);
    try expect_sym_case(box_tla, "INIT Init\nNEXT Next\nINVARIANT Inv\n", 4, true, .ok, true);

    const exc_tla =
        \\---- MODULE ExceptInt ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 1
        \\Next == UNCHANGED x
        \\Inv == [x EXCEPT !.a = 99] = 1
        \\====
    ;
    try expect_sym_case(exc_tla, cfg, 2, false, .runtime_error, false);
    try expect_prove_case(exc_tla, cfg, null);

    const skolem_cases = [_][]const u8{
        \\---- MODULE ParamSkolemB0 ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\AddBig(k) == \E d \in Nat : d >= k /\ x' = x + d
        \\Next == (x = 0 /\ AddBig(10)) \/ (x = 1 /\ AddBig(20))
        \\Inv == x < 5
        \\====
        ,
        \\---- MODULE ParamSkolemB1 ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 1
        \\AddBig(k) == \E d \in Nat : d >= k /\ x' = x + d
        \\Next == (x = 0 /\ AddBig(10)) \/ (x = 1 /\ AddBig(20))
        \\Inv == x < 5
        \\====
        ,
        \\---- MODULE LetSkolem ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x = 0 /\ (LET k == x + 10 IN \E d \in Nat : d >= k /\ x' = x + d)
        \\Inv == x < 5
        \\====
        ,
    };
    for (skolem_cases) |tla| {
        try expect_sym_case(tla, cfg, 2, false, .invariant, false);
        try expect_prove_case(tla, cfg, .reachable_bug);
    }
}
