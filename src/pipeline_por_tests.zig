//! Engine-level tests for POR, bitpack SYMMETRY, and unicode normalization.
//!
//! These tests drive `pipeline.check_buffers`, so they live above the lower engine modules
//! (`por`, `bitpack_ir`, `unicode_norm`) to keep those modules free of `pipeline` imports.
const std = @import("std");
const assert = std.debug.assert;
const pipeline = @import("pipeline.zig");
const types = @import("types.zig");
const unicode_norm = @import("unicode_norm.zig");

const testing = std.testing;

fn check_por_spec(
    tla: []const u8,
    cfg: []const u8,
    opts: types.CheckOptions,
) types.CheckResult {
    assert(tla.len > 0);
    assert(cfg.len > 0);
    return pipeline.check_buffers(testing.allocator, testing.io, tla, cfg, opts);
}

test "por: ineligible specs fall back cleanly to Mode A with exact results" {
    const gpa = testing.allocator;
    const base_tla =
        \\---- MODULE Inelig ----
        \\EXTENDS Naturals, TLC
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 0
        \\A1 == x < 2 /\ x' = x + 1 /\ UNCHANGED y
        \\A2 == y < 2 /\ y' = y + 1 /\ UNCHANGED x
        \\Next == A1 \/ A2
        \\Spec == Init /\ [][Next]_<<x, y>> /\ WF_<<x, y>>(A1)
        \\Live == <>(x = 2)
        \\Cons == x + y <= 3
        \\ActCons == x' >= x
        \\ViewExpr == <<x>>
        \\Post == TRUE
        \\HasEn == ENABLED A1
        \\ImpureInv == PrintT(x)
        \\AllVis == x >= 0 /\ y >= 0
        \\====
    ;
    const cases = [_]struct { cfg: []const u8, need_sub: []const u8 }{
        .{ .cfg = "SPECIFICATION Spec\nPROPERTY Live\n", .need_sub = "temporal" },
        .{ .cfg = "INIT Init\nNEXT Next\nVIEW ViewExpr\n", .need_sub = "VIEW" },
        .{ .cfg = "INIT Init\nNEXT Next\nCONSTRAINT Cons\n", .need_sub = "CONSTRAINT" },
        .{ .cfg = "INIT Init\nNEXT Next\nACTION_CONSTRAINT ActCons\n", .need_sub = "ACTION" },
        .{ .cfg = "INIT Init\nNEXT Next\nPOSTCONDITION Post\n", .need_sub = "POSTCONDITION" },
        .{ .cfg = "INIT Init\nNEXT Next\nINVARIANT HasEn\n", .need_sub = "invariant" },
        .{ .cfg = "INIT Init\nNEXT Next\nINVARIANT ImpureInv\n", .need_sub = "pure" },
        .{ .cfg = "INIT Init\nNEXT Next\nINVARIANT AllVis\n", .need_sub = "visible" },
    };
    for (cases) |c| {
        var r_a = check_por_spec(base_tla, c.cfg, .{ .check_deadlock = false });
        defer r_a.deinit(gpa);
        var r_b = check_por_spec(base_tla, c.cfg, .{ .check_deadlock = false, .por = true });
        defer r_b.deinit(gpa);
        try testing.expect(!r_b.por_active);
        try testing.expect(r_b.por_fallback_reason != null);
        try testing.expect(std.mem.indexOf(u8, r_b.por_fallback_reason.?, c.need_sub) != null);
        try testing.expectEqual(r_a.status, r_b.status);
        try testing.expectEqual(r_a.distinct, r_b.distinct);
    }
    const sym_tla =
        \\---- MODULE SymInelig ----
        \\EXTENDS TLC
        \\CONSTANTS P
        \\VARIABLES x, y
        \\Sym == Permutations(P)
        \\Init == x \in P /\ y \in P
        \\Next == (x' \in P /\ UNCHANGED y) \/ (y' \in P /\ UNCHANGED x)
        \\====
    ;
    const sym_cfg = "CONSTANTS P = {p1, p2}\nSYMMETRY Sym\nINIT Init\nNEXT Next\n";
    var rs = check_por_spec(sym_tla, sym_cfg, .{ .por = true });
    defer rs.deinit(gpa);
    try testing.expect(!rs.por_active);
    try testing.expectEqualStrings("SYMMETRY active", rs.por_fallback_reason.?);
}

test "por: diamond commutation achieves >= 2x state reduction in serial and parallel" {
    const gpa = testing.allocator;
    const tla =
        \\---- MODULE Diamond ----
        \\EXTENDS Naturals
        \\VARIABLES a, b, c, d
        \\Init == a = 0 /\ b = 0 /\ c = 0 /\ d = 0
        \\A == a < 4 /\ a' = a + 1 /\ UNCHANGED <<b, c, d>>
        \\B == b < 4 /\ b' = b + 1 /\ UNCHANGED <<a, c, d>>
        \\C == c < 4 /\ c' = c + 1 /\ UNCHANGED <<a, b, d>>
        \\D == d < 4 /\ d' = d + 1 /\ UNCHANGED <<a, b, c>>
        \\Next == A \/ B \/ C \/ D
        \\Inv == a <= 4
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var r_a = check_por_spec(tla, cfg, .{ .tier_mode = .force_general });
    defer r_a.deinit(gpa);
    var r_b1 = check_por_spec(tla, cfg, .{ .tier_mode = .auto, .por = true, .workers = 1 });
    defer r_b1.deinit(gpa);
    var r_b4 = check_por_spec(tla, cfg, .{ .tier_mode = .auto, .por = true, .workers = 4 });
    defer r_b4.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, r_a.status);
    try testing.expectEqual(@as(u64, 625), r_a.distinct);
    try testing.expectEqual(types.CheckStatus.ok, r_b1.status);
    try testing.expect(r_b1.por_active);
    try testing.expectEqual(@as(u16, 4), r_b1.por_components);
    try testing.expectEqual(@as(u16, 3), r_b1.por_invisible);
    try testing.expect(r_b1.por_ample_commits > 0);
    try testing.expect(r_b1.distinct * 2 <= r_a.distinct);
    try testing.expectEqual(r_b1.distinct, r_b4.distinct);
    try testing.expectEqual(r_b1.generated, r_b4.generated);
    try testing.expectEqual(r_b1.por_ample_commits, r_b4.por_ample_commits);
}

test "por: C3 cycle proviso never misses bugs or deadlocks hidden behind cycles" {
    const gpa = testing.allocator;
    const tla_bug =
        \\---- MODULE CycleBug ----
        \\EXTENDS Naturals
        \\VARIABLES cyc, target
        \\Init == cyc = 0 /\ target = 0
        \\Loop == cyc' = (cyc + 1) % 3 /\ UNCHANGED target
        \\Step == target < 3 /\ target' = target + 1 /\ UNCHANGED cyc
        \\Next == Loop \/ Step
        \\Safe == target < 3
        \\====
    ;
    const cfg_bug = "INIT Init\nNEXT Next\nINVARIANT Safe\nCHECK_DEADLOCK FALSE\n";
    var rb = check_por_spec(tla_bug, cfg_bug, .{ .por = true });
    defer rb.deinit(gpa);
    try testing.expect(rb.por_active);
    try testing.expectEqual(types.CheckStatus.invariant, rb.status);
    try testing.expectEqualStrings("Safe", rb.violated_name.?);
    try testing.expect(rb.trace_text != null and rb.trace_text.?.len > 0);

    var rb_exact = check_por_spec(tla_bug, cfg_bug, .{ .por = true, .exact_keys = true });
    defer rb_exact.deinit(gpa);
    try testing.expect(rb_exact.por_active);
    try testing.expectEqual(types.CheckStatus.invariant, rb_exact.status);

    const tla_dl =
        \\---- MODULE CycleDeadlock ----
        \\EXTENDS Naturals
        \\VARIABLES a, b
        \\Init == a = 0 /\ b = 0
        \\A_loop == a < 2 /\ a' = (a + 1) % 2 /\ UNCHANGED b
        \\A_stop == a = 1 /\ a' = 2 /\ UNCHANGED b
        \\B_step == b < 2 /\ b' = b + 1 /\ UNCHANGED a
        \\Next == A_loop \/ A_stop \/ B_step
        \\====
    ;
    const cfg_dl = "INIT Init\nNEXT Next\nCHECK_DEADLOCK TRUE\n";
    var rdl_a = check_por_spec(tla_dl, cfg_dl, .{ .tier_mode = .force_general });
    defer rdl_a.deinit(gpa);
    var rdl_b = check_por_spec(tla_dl, cfg_dl, .{ .por = true });
    defer rdl_b.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.deadlock, rdl_a.status);
    try testing.expect(rdl_b.por_active);
    try testing.expectEqual(types.CheckStatus.deadlock, rdl_b.status);
    try testing.expect(rdl_b.trace_text != null and rdl_b.trace_text.?.len > 0);
}

test "por: constant-key map slots separate pc[1] vs pc[2] while dynamic keys stay coupled" {
    const gpa = testing.allocator;
    const tla_const =
        \\---- MODULE MapSlots ----
        \\EXTENDS Naturals
        \\VARIABLES pc
        \\Init == pc = [p \in 1..3 |-> 0]
        \\Step(p) == pc[p] < 4 /\ pc' = [pc EXCEPT ![p] = @ + 1]
        \\Next == \E p \in 1..3 : Step(p)
        \\Inv1 == pc[1] <= 4
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv1\nCHECK_DEADLOCK FALSE\n";
    var r_a = check_por_spec(tla_const, cfg, .{ .tier_mode = .force_general });
    defer r_a.deinit(gpa);
    var r_b = check_por_spec(tla_const, cfg, .{ .por = true });
    defer r_b.deinit(gpa);
    try testing.expectEqual(@as(u64, 125), r_a.distinct);
    try testing.expect(r_b.por_active);
    try testing.expectEqual(@as(u16, 3), r_b.por_components);
    try testing.expectEqual(@as(u16, 2), r_b.por_invisible);
    try testing.expect(r_b.distinct * 2 <= r_a.distinct);

    const tla_dyn =
        \\---- MODULE MapDyn ----
        \\EXTENDS Naturals
        \\VARIABLES pc, idx
        \\Init == pc = [p \in 1..2 |-> 0] /\ idx = 1
        \\A1 == pc[1] < 2 /\ pc' = [pc EXCEPT ![1] = @ + 1] /\ UNCHANGED idx
        \\Dyn == pc[idx] < 2 /\ pc' = [pc EXCEPT ![idx] = @ + 1] /\ idx' = 3 - idx
        \\Next == A1 \/ Dyn
        \\====
    ;
    const cfg_dyn = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    var r_dyn_a = check_por_spec(tla_dyn, cfg_dyn, .{ .tier_mode = .force_general });
    defer r_dyn_a.deinit(gpa);
    var r_dyn = check_por_spec(tla_dyn, cfg_dyn, .{ .por = true });
    defer r_dyn.deinit(gpa);
    try testing.expect(!r_dyn.por_active);
    try testing.expectEqual(r_dyn_a.distinct, r_dyn.distinct);
}

test "por: PlusCal Terminating stuttering action does not glue independent processes" {
    const gpa = testing.allocator;
    const tla =
        \\---- MODULE PCalTerm ----
        \\EXTENDS Naturals
        \\VARIABLES pc
        \\Init == pc = [p \in 1..3 |-> 0]
        \\Step(p) == pc[p] < 3 /\ pc' = [pc EXCEPT ![p] = @ + 1]
        \\Terminating == (\A p \in 1..3 : pc[p] = 3) /\ UNCHANGED pc
        \\Next == (\E p \in 1..3 : Step(p)) \/ Terminating
        \\Spec == Init /\ [][Next]_pc /\ WF_pc(Next)
        \\Inv1 == pc[1] <= 3
        \\====
    ;
    const cfg = "SPECIFICATION Spec\nINVARIANT Inv1\nCHECK_DEADLOCK TRUE\n";
    var r_a = check_por_spec(tla, cfg, .{ .tier_mode = .force_general });
    defer r_a.deinit(gpa);
    var r_b = check_por_spec(tla, cfg, .{ .por = true });
    defer r_b.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, r_a.status);
    try testing.expectEqual(@as(u64, 64), r_a.distinct);
    try testing.expectEqual(types.CheckStatus.ok, r_b.status);
    try testing.expect(r_b.por_active);
    try testing.expect(r_b.distinct * 2 <= r_a.distinct);
}

test "por: primed LET, primed op param, CONSTANT op override, and fallible stutter stay sound" {
    const gpa = testing.allocator;
    const tla_let =
        \\---- MODULE PrimedLetPor ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 0
        \\A == LET v == x IN v < 2 /\ v' = v + 1 /\ UNCHANGED y
        \\B == y < 2 /\ y' = y + 1 /\ UNCHANGED x
        \\Next == A \/ B
        \\Inv == x < 2
        \\====
    ;
    const cfg_inv = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var rl_a = check_por_spec(tla_let, cfg_inv, .{ .tier_mode = .force_general });
    defer rl_a.deinit(gpa);
    var rl_b = check_por_spec(tla_let, cfg_inv, .{ .por = true });
    defer rl_b.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, rl_a.status);
    try testing.expectEqual(types.CheckStatus.invariant, rl_b.status);

    const tla_param =
        \\---- MODULE PrimedParamPor ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 0
        \\Bump(v) == v < 2 /\ v' = v + 1
        \\A == (\E k \in {1} : Bump(x)) /\ UNCHANGED y
        \\B == y < 2 /\ y' = y + 1 /\ UNCHANGED x
        \\Next == A \/ B
        \\Inv == x < 2
        \\====
    ;
    var rp_a = check_por_spec(tla_param, cfg_inv, .{ .tier_mode = .force_general });
    defer rp_a.deinit(gpa);
    var rp_b = check_por_spec(tla_param, cfg_inv, .{ .por = true });
    defer rp_b.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, rp_a.status);
    try testing.expectEqual(types.CheckStatus.invariant, rp_b.status);

    const tla_const_ov =
        \\---- MODULE ConstOvPor ----
        \\EXTENDS Naturals
        \\CONSTANT C(_)
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 0
        \\ReadX(z) == x = z
        \\A == x = 0 /\ x' = 1 /\ UNCHANGED y
        \\B == y = 0 /\ y' = 1 /\ UNCHANGED x
        \\Next == A \/ B
        \\Inv == ~C(1)
        \\====
    ;
    const cfg_cov =
        "CONSTANT C <- ReadX\nINIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var rc_a = check_por_spec(tla_const_ov, cfg_cov, .{ .tier_mode = .force_general });
    defer rc_a.deinit(gpa);
    var rc_b = check_por_spec(tla_const_ov, cfg_cov, .{ .por = true });
    defer rc_b.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, rc_a.status);
    try testing.expectEqual(types.CheckStatus.invariant, rc_b.status);

    const tla_err_stutter =
        \\---- MODULE FallibleStutterPor ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 0
        \\A == x = 0 /\ x' = 1 /\ UNCHANGED y
        \\B == y = 0 /\ y' = 1 /\ UNCHANGED x
        \\Bad == x = 0 /\ (1 \div 0 = 0) /\ UNCHANGED <<x, y>>
        \\Next == A \/ B \/ Bad
        \\Inv == y <= 1
        \\====
    ;
    var re_a = check_por_spec(tla_err_stutter, cfg_inv, .{ .tier_mode = .force_general });
    defer re_a.deinit(gpa);
    var re_b = check_por_spec(tla_err_stutter, cfg_inv, .{ .por = true });
    defer re_b.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.runtime_error, re_a.status);
    try testing.expectEqual(types.CheckStatus.runtime_error, re_b.status);

    const tla_app_stutter =
        \\---- MODULE FallibleApplyStutterPor ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 0
        \\A == x = 0 /\ x' = 1 /\ UNCHANGED y
        \\B == y = 0 /\ y' = 1 /\ UNCHANGED x
        \\Bad == x = 0 /\ <<1>>[x] = 1 /\ UNCHANGED <<x, y>>
        \\Next == A \/ B \/ Bad
        \\Inv == y <= 1
        \\====
    ;
    var ra_a = check_por_spec(tla_app_stutter, cfg_inv, .{ .tier_mode = .force_general });
    defer ra_a.deinit(gpa);
    var ra_b = check_por_spec(tla_app_stutter, cfg_inv, .{ .por = true });
    defer ra_b.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.runtime_error, ra_a.status);
    try testing.expectEqual(types.CheckStatus.runtime_error, ra_b.status);

    const tla_missing =
        \\---- MODULE MissingAssignPor ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 0
        \\A == x = 0 /\ x' = 1 /\ UNCHANGED y
        \\B == y = 0 /\ y' = 1 /\ UNCHANGED x
        \\Bad == x = 0
        \\Next == A \/ B \/ Bad
        \\Inv == y <= 1
        \\====
    ;
    var rm_a = check_por_spec(tla_missing, cfg_inv, .{ .tier_mode = .force_general });
    defer rm_a.deinit(gpa);
    var rm_b = check_por_spec(tla_missing, cfg_inv, .{ .por = true });
    defer rm_b.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.runtime_error, rm_a.status);
    try testing.expectEqual(types.CheckStatus.runtime_error, rm_b.status);
}

test "por: A-T438-1 regressions (quantified op_call phase loss & fallible pure_stutter)" {
    const gpa = testing.allocator;
    const cfg_inv = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    const tla_qop =
        \\---- MODULE QuantOpCallPor ----
        \\EXTENDS Integers
        \\VARIABLES x, y, z
        \\SetOne(v) == v' = 1
        \\Init == x = 0 /\ y = 0 /\ z = 0
        \\A == x = 0 /\ (\A i \in {1} : SetOne(x)) /\ y' = 1 /\ UNCHANGED z
        \\B == x = 0 /\ z = 0 /\ z' = 1 /\ UNCHANGED <<x, y>>
        \\C == x = 1 /\ UNCHANGED <<x, y, z>>
        \\Next == A \/ B \/ C
        \\Inv == ~(x = 1 /\ z = 1)
        \\====
    ;
    var rq_a = check_por_spec(tla_qop, cfg_inv, .{ .tier_mode = .force_general });
    defer rq_a.deinit(gpa);
    var rq_b = check_por_spec(tla_qop, cfg_inv, .{ .por = true });
    defer rq_b.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, rq_a.status);
    try testing.expectEqual(types.CheckStatus.invariant, rq_b.status);

    const guards = [_][]const u8{
        "(2147483647 + 1 > 0)",
        "(1 + \"a\" = 2)",
        "((IF 1 THEN 1 ELSE 2) = 1)",
        "((\\E i \\in x : TRUE) = TRUE)",
        "([x EXCEPT ![1] = 2] = 0)",
        "(x = \"a\")",
        "(DOMAIN x = {})",
    };
    for (guards) |g| {
        const spec = try std.fmt.allocPrint(
            gpa,
            "---- MODULE FallibleGuardPor ----\n" ++
                "EXTENDS Integers\nVARIABLES x, y\n" ++
                "Init == x = 0 /\\ y = 0\n" ++
                "A == x < 2 /\\ x' = x + 1 /\\ UNCHANGED y\n" ++
                "B == x = 1 /\\ {s} /\\ UNCHANGED <<x, y>>\n" ++
                "C == x = 2 /\\ UNCHANGED <<x, y>>\n" ++
                "Next == A \\/ B \\/ C\nInv == y = 0\n====\n",
            .{g},
        );
        defer gpa.free(spec);
        var ra = check_por_spec(spec, cfg_inv, .{ .tier_mode = .force_general });
        defer ra.deinit(gpa);
        var rb = check_por_spec(spec, cfg_inv, .{ .por = true });
        defer rb.deinit(gpa);
        try testing.expectEqual(types.CheckStatus.runtime_error, ra.status);
        try testing.expectEqual(types.CheckStatus.runtime_error, rb.status);
    }
}

test "SYMMETRY invariant violation without TypeOK returns violation cleanly without panic" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const tla =
        \\---- MODULE SymNoTypeOKViol ----
        \\EXTENDS Integers, TLC
        \\CONSTANTS p1, p2
        \\VARIABLES f, x
        \\Procs == {p1, p2}
        \\Sym == Permutations(Procs)
        \\Init == f = [p \in Procs |-> 0] /\ x = 0
        \\Next == x' = x + 1 /\ UNCHANGED f
        \\Inv == x < 2
        \\====
    ;
    const cfg =
        \\CONSTANTS p1 = p1 p2 = p2
        \\INIT Init
        \\NEXT Next
        \\INVARIANT Inv
        \\SYMMETRY Sym
        \\
    ;
    for ([_]types.TierMode{ .auto, .force_bitpack, .force_general }) |tm| {
        var res = pipeline.check_buffers(gpa, io, tla, cfg, .{
            .workers = 1,
            .tier_mode = tm,
        });
        defer res.deinit(gpa);
        if (tm == .force_bitpack) {
            try std.testing.expect(
                res.status == .invariant or res.status == .runtime_error,
            );
            continue;
        }
        try std.testing.expectEqual(types.CheckStatus.invariant, res.status);
        try std.testing.expectEqual(@as(u8, 12), res.exit_code());
        try std.testing.expect(res.trace_text != null and res.trace_text.?.len > 0);
    }
}

test "unicode_norm: normalizes RFC-5 operators, preserves comments/strings and bullet alignment" {
    const gpa = testing.allocator;
    const src =
        "---- MODULE UniDemo ----\n" ++
        "EXTENDS Naturals\n" ++
        "VARIABLES x, s\n" ++
        "\\* Keep unicode in line comments: ∧ ∨ ∈ ≜ ′\n" ++
        "(* Keep (* nested *) unicode: ∀x∈S ∧ ¬y *)\n" ++
        "Init ≜ ∧ x = 0\n" ++
        "       ∧ s = {1, 2}\n" ++
        "Step ≜ x < 2 ∧ x′ = x + 1 ∧ s′ = (s ∪ {3}) ∖ {1}\n" ++
        "Next ≜ Step ∨ (x = 2 ∧ x′ = x ∧ s′ = s)\n" ++
        "Inv ≜ ∀v∈s : v ≠ 0 ∧ v ≤ 3 ∧ \"∧ ∈ ≜\" = \"∧ ∈ ≜\"\n" ++
        "====\n";

    var res = try unicode_norm.normalize_unicode(gpa, src);
    defer res.deinit(gpa);
    try testing.expect(res.changed);
    try testing.expect(res.unicode_replacements >= 15);
    const lc = "\\* Keep unicode in line comments: ∧ ∨ ∈ ≜ ′";
    const bc = "(* Keep (* nested *) unicode: ∀x∈S ∧ ¬y *)";
    try testing.expect(std.mem.indexOf(u8, res.output, lc) != null);
    try testing.expect(std.mem.indexOf(u8, res.output, bc) != null);
    try testing.expect(std.mem.indexOf(u8, res.output, "\"∧ ∈ ≜\"") != null);
    // Word spacing & prime & setdiff normalized cleanly!
    try testing.expect(std.mem.indexOf(u8, res.output, "\\A v \\in s : v /= 0 /\\ v <= 3") != null);
    try testing.expect(std.mem.indexOf(u8, res.output, "x' = x + 1") != null);
    try testing.expect(std.mem.indexOf(u8, res.output, "\\ {1}") != null);
    // Bullet alignment preserved after `Init ≜ ∧ ...`!
    const aligned = "Init == /\\ x = 0\n        /\\ s = {1, 2}";
    try testing.expect(std.mem.indexOf(u8, res.output, aligned) != null);

    // End-to-end: normalized module parses and model-checks cleanly in tiger-tla!
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    var chk = pipeline.check_buffers(gpa, .failing, res.output, cfg, .{});
    defer chk.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, chk.status);
    try testing.expectEqual(@as(u64, 3), chk.distinct);
}

test "unicode_norm: detects and fixes LLM cross-lang operators, duplicate headers, missing footer" {
    const gpa = testing.allocator;
    const raw =
        "```tla\n" ++
        "---- MODULE LlmBad ----\n" ++
        "---- MODULE LlmBad ----\n" ++
        "EXTENDS Naturals\n" ++
        "VARIABLES x, f\n" ++
        "Init == x == 0 && f = [i \\in {1} |-> 0]\n" ++
        "Next == (x != 2 && x' = x + 1 && UNCHANGED f) || (x == 2 && UNCHANGED <<x, f>>)\n" ++
        "TypeOK == x \\in 0..2\n" ++
        "```\n";

    var res = try unicode_norm.analyze_and_fix(gpa, raw, .{ .module_name_hint = "LlmBad" });
    defer res.deinit(gpa);
    try testing.expect(res.changed);
    try testing.expect(res.framing_fixes >= 3);
    try testing.expect(res.cross_lang_fixes >= 6);
    try testing.expect(std.mem.indexOf(u8, res.output, "```") == null);
    try testing.expect(std.mem.indexOf(u8, res.output, "&&") == null);
    try testing.expect(std.mem.indexOf(u8, res.output, "||") == null);
    try testing.expect(std.mem.indexOf(u8, res.output, "!=") == null);
    try testing.expect(std.mem.indexOf(u8, res.output, "Init == x = 0 /\\ f =") != null);
    try testing.expect(std.mem.endsWith(u8, res.output, "====\n"));

    var cfg = try unicode_norm.infer_cfg(gpa, res.output);
    defer cfg.deinit(gpa);
    try testing.expect(cfg.ready);
    try testing.expect(cfg.has_init_next);
    try testing.expect(std.mem.indexOf(u8, cfg.cfg_text, "INIT Init\nNEXT Next\n") != null);
    try testing.expect(std.mem.indexOf(u8, cfg.cfg_text, "INVARIANT TypeOK\n") != null);

    var chk = pipeline.check_buffers(gpa, .failing, res.output, cfg.cfg_text, .{});
    defer chk.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, chk.status);
    try testing.expectEqual(@as(u64, 3), chk.distinct);
}
