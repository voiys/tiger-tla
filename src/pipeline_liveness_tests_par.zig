//! Regression tests for T437 Stage 2 parallel online safety monitor edge cases
//! (stale packed JIT, mid-level pending hits, back-edge vs runtime error, multi-tracker
//! prefix replay, and `-continue`).
const std = @import("std");
const testing = std.testing;
const core_tests = @import("pipeline_core_tests.zig");
const types = @import("types.zig");

const check_text = core_tests.check_text;

fn expect_parity(
    tla: []const u8,
    cfg: []const u8,
    want_status: types.CheckStatus,
    want_exit: u8,
    want_name: ?[]const u8,
    extra_opts: types.CheckOptions,
) !void {
    for ([_]u32{ 1, 4, 8 }) |w| {
        var opts = extra_opts;
        opts.workers = w;
        opts.tier_mode = .force_general;
        var r = check_text(tla, cfg, opts);
        defer r.deinit(testing.allocator);
        try testing.expectEqual(want_status, r.status);
        try testing.expectEqual(want_exit, r.exit_code());
        if (want_name) |nm| {
            try testing.expectEqualStrings(nm, r.violated_name.?);
        }
    }
}

fn expect_trace_len(tla: []const u8, cfg: []const u8, n_states: u32) !void {
    var want_buf: [24]u8 = undefined;
    var over_buf: [24]u8 = undefined;
    const want = try std.fmt.bufPrint(&want_buf, "State {d}:", .{n_states});
    const over = try std.fmt.bufPrint(&over_buf, "State {d}:", .{n_states + 1});
    for ([_]u32{ 1, 4, 8 }) |w| {
        var r = check_text(tla, cfg, .{ .workers = w, .tier_mode = .force_general });
        defer r.deinit(testing.allocator);
        try testing.expect(std.mem.indexOf(u8, r.trace_text.?, want) != null);
        try testing.expect(std.mem.indexOf(u8, r.trace_text.?, over) == null);
    }
}

fn expect_init_viol(tla: []const u8, cfg: []const u8, want: bool) !void {
    for ([_]u32{ 1, 4, 8 }) |w| {
        var r = check_text(tla, cfg, .{ .workers = w, .tier_mode = .force_general });
        defer r.deinit(testing.allocator);
        try testing.expectEqual(want, r.initial_violation);
    }
}

test "T437-2-r2: UafInitPruneFalseNeg detects depth-1 demoted task violation (rc=13)" {
    const tla =
        \\---- MODULE UafInitPruneFalseNeg ----
        \\EXTENDS Naturals
        \\VARIABLES x, y, m
        \\Init ==
        \\  /\ x \in 0..15
        \\  /\ y = 0
        \\  /\ m = [a |-> 0, b |-> [c |-> 0]]
        \\Next ==
        \\  \/ (x = 0 /\ y < 599 /\ y' = y + 1 /\ x' = x /\ m' = m)
        \\  \/ (x = 1 /\ y = 0 /\ y' = 1 /\ x' = x /\ m' = [a |-> 1, b |-> [c |-> 0, d |-> 1]])
        \\Prop1 == (x = 0) => ([](y < 1000) \/ []<>(y = 999))
        \\Prop2 == (x = 1) => ([](m.a = 0) \/ []<>(y = 999))
        \\====
    ;
    const cfg =
        \\INIT Init
        \\NEXT Next
        \\CHECK_DEADLOCK FALSE
        \\PROPERTY Prop1
        \\PROPERTY Prop2
        \\
    ;
    try expect_parity(tla, cfg, .property, 13, null, .{});
}

test "T437-2-r2: adv2d and adv2e mid-level pending hit flush beats same-level deadlock" {
    const tla =
        \\---- MODULE Adv2de ----
        \\EXTENDS Naturals
        \\VARIABLES x, s
        \\Init == x \in 0..63 /\ s = 0
        \\NextD == s = 0 /\ x /= 2 /\ s' = 1 /\ x' = x
        \\NextE ==
        \\  \/ (s = 0 /\ s' = 1 /\ x' = x)
        \\  \/ (s = 1 /\ x /= 2 /\ s' = 2 /\ x' = x)
        \\SafeInit0 == [](s = 0 => [](~(x = 0 /\ s = 0)))
        \\SafeL1_0 == [](s = 0 => [](~(x = 0 /\ s = 1)))
        \\====
    ;
    const cfg_d = "INIT Init\nNEXT NextD\nCHECK_DEADLOCK TRUE\nPROPERTY SafeInit0\n";
    try expect_parity(tla, cfg_d, .invariant, 12, "SafeInit0", .{});
    try expect_init_viol(tla, cfg_d, false);
    const cfg_e = "INIT Init\nNEXT NextE\nCHECK_DEADLOCK TRUE\nPROPERTY SafeL1_0\n";
    try expect_parity(tla, cfg_e, .invariant, 12, "SafeL1_0", .{});
}

const back_tla =
    \\---- MODULE BackEdge ----
    \\EXTENDS Naturals
    \\VARIABLES x, s
    \\Init == x \in 0..63 /\ s = 0
    \\Next ==
    \\  \/ (s = 0 /\ s' = 1 /\ x' = x)
    \\  \/ (s = 1 /\ x = 0 /\ s' = 0 /\ x' = 0)
    \\  \/ (s = 1 /\ x = 1 /\ (1 \div 0 = 0) /\ s' = 2 /\ x' = x)
    \\NextD5 ==
    \\  \/ (s = 0 /\ s' = 1 /\ x' = x)
    \\  \/ (s = 1 /\ x = 0 /\ s' = 0 /\ x' = 0)
    \\  \/ (s = 1 /\ x /= 1 /\ s' = 2 /\ x' = x)
    \\NextD6 ==
    \\  \/ (s = 0 /\ s' = 1 /\ x' = x)
    \\  \/ (s = 1 /\ x = 0 /\ s' = 0 /\ x' = 0)
    \\  \/ (s = 1 /\ x /= 2 /\ s' = 2 /\ x' = x)
    \\Inv65 == ~(s = 2 /\ x = 1)
    \\Inv66 == ~(s = 2 /\ x = 2)
    \\SafeBack == [](s = 1 => [](s /= 0))
    \\====
;

test "T437-2-r2: adv2f back-edge safety hit beats same-level runtime error" {
    const cfg = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\nPROPERTY SafeBack\n";
    try expect_parity(back_tla, cfg, .invariant, 12, "SafeBack", .{});
}

const adv3_tla =
    \\---- MODULE Adv3ab ----
    \\EXTENDS Naturals
    \\VARIABLES x, s
    \\Init == x \in 0..63 /\ s = 0
    \\Next == s < 3 /\ s' = s + 1 /\ x' = x
    \\Inv3 == ~(s = 3 /\ x = 2)
    \\PropA1 == [](s = 0 => [](~(s = 1 /\ x = 0)))
    \\PropBReach == [](s = 0 => [](IF s = 1 /\ x = 10 THEN 1 \div 0 = 0 ELSE TRUE))
    \\PropA2 == [](s = 0 => [](~(s = 2 /\ x = 0)))
    \\PropBUnreach == [](s = 99 => [](IF s = 2 /\ x = 10 THEN 1 \div 0 = 0 ELSE TRUE))
    \\PropBUnreachS1 == [](s = 99 => [](IF s = 1 /\ x = 10 THEN 1 \div 0 = 0 ELSE TRUE))
    \\====
;

test "T437-2-r2: adv3a and adv3b multi-tracker prefix replay matches 1w" {
    const base = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    try expect_parity(
        adv3_tla,
        base ++ "PROPERTY PropA1\nPROPERTY PropBReach\n",
        .runtime_error,
        255,
        null,
        .{},
    );
    const cfg_b = base ++ "INVARIANT Inv3\nPROPERTY PropA2\nPROPERTY PropBUnreach\n";
    try expect_parity(adv3_tla, cfg_b, .invariant, 12, "PropA2", .{});
    try expect_trace_len(adv3_tla, cfg_b, 3);
}

test "T437-2-r2: adv2h continue_on_error skips parallel safety monitor hits" {
    const cfg = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\nINVARIANT Inv3\nPROPERTY PropA1\n";
    try expect_parity(adv3_tla, cfg, .ok, 0, null, .{ .continue_on_error = true });
}

test "T437-2-r3: AdvNew1Stats preserves non-zero BFS stats on temporal eval error" {
    const tla =
        \\---- MODULE AdvNew1Stats ----
        \\EXTENDS Naturals, TLC
        \\VARIABLES x, s
        \\Init == x \in 0..63 /\ s = 0
        \\Next == s < 2 /\ s' = s + 1 /\ x' = x
        \\ImpErr == [](s = 0 => [](TLCGet("distinct") >= 0 /\
        \\  (IF s = 2 /\ x = 5 THEN 1 \div 0 = 0 ELSE TRUE)))
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\nPROPERTY ImpErr\n";
    var r1 = check_text(tla, cfg, .{ .workers = 1, .tier_mode = .force_general });
    defer r1.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.runtime_error, r1.status);
    try testing.expectEqual(@as(u8, 255), r1.exit_code());
    try testing.expect(r1.generated > 0 and r1.distinct > 0 and r1.depth > 0);
    try testing.expect(r1.init_distinct > 0);
    for ([_]u32{ 4, 8 }) |w| {
        var rw = check_text(tla, cfg, .{ .workers = w, .tier_mode = .force_general });
        defer rw.deinit(testing.allocator);
        try testing.expectEqual(r1.status, rw.status);
        try testing.expectEqual(r1.exit_code(), rw.exit_code());
        try testing.expectEqual(r1.generated, rw.generated);
        try testing.expectEqual(r1.distinct, rw.distinct);
        try testing.expectEqual(r1.queue, rw.queue);
        try testing.expectEqual(r1.depth, rw.depth);
        try testing.expectEqual(r1.init_distinct, rw.init_distinct);
    }
    const pipe_live_report = @import("pipeline_live_report.zig");
    var dst: types.CheckResult = .{
        .generated = 192,
        .distinct = 192,
        .queue = 64,
        .completed_expands = 128,
        .depth = 3,
        .init_distinct = 64,
    };
    const er: types.CheckResult = .{ .status = .runtime_error, .eval_code = types.eval_code_spec };
    pipe_live_report.copy_failure_fields(&dst, er);
    try testing.expectEqual(types.CheckStatus.runtime_error, dst.status);
    try testing.expectEqual(@as(u8, 75), dst.exit_code());
    try testing.expectEqual(@as(u64, 192), dst.generated);
    try testing.expectEqual(@as(u64, 192), dst.distinct);
    try testing.expectEqual(@as(u64, 64), dst.queue);
    try testing.expectEqual(@as(u64, 128), dst.completed_expands);
    try testing.expectEqual(@as(u32, 3), dst.depth);
    try testing.expectEqual(@as(u64, 64), dst.init_distinct);
}

test "T437-2-r3: AdvNew3ActAssert pending hit beats later action_property and assertion" {
    const tla =
        \\---- MODULE AdvNew3ActAssert ----
        \\EXTENDS Naturals, TLC
        \\VARIABLES x, s
        \\Init == x \in 0..63 /\ s = 0
        \\NextAct ==
        \\  \/ (s = 0 /\ s' = 1 /\ x' = x)
        \\  \/ (s = 1 /\ s' = 2 /\ x' = x)
        \\NextAssert ==
        \\  \/ (s = 0 /\ s' = 1 /\ x' = x)
        \\  \/ (s = 1 /\ (IF x = 5 THEN Assert(FALSE, "boom") ELSE TRUE) /\ s' = 2 /\ x' = x)
        \\ActProp == [][~(s = 1 /\ x = 5)]_<<x, s>>
        \\SafeL1 == [](s = 0 => [](~(s = 1 /\ x = 0)))
        \\====
    ;
    const cfg_act =
        "INIT Init\nNEXT NextAct\nCHECK_DEADLOCK FALSE\nPROPERTY ActProp\nPROPERTY SafeL1\n";
    try expect_parity(tla, cfg_act, .invariant, 12, "SafeL1", .{});
    const cfg_asrt = "INIT Init\nNEXT NextAssert\nCHECK_DEADLOCK FALSE\nPROPERTY SafeL1\n";
    try expect_parity(tla, cfg_asrt, .invariant, 12, "SafeL1", .{});
}

test "T437-2-r3: AdvNew2BackDeadlock back-edge hit beats later deadlock and invariant" {
    const base = "INIT Init\nCHECK_DEADLOCK TRUE\nPROPERTY SafeBack\n";
    try expect_parity(back_tla, base ++ "NEXT NextD5\n", .invariant, 12, "SafeBack", .{});
    try expect_parity(back_tla, base ++ "NEXT NextD6\n", .invariant, 12, "SafeBack", .{});
    try expect_parity(
        back_tla,
        "INIT Init\nNEXT NextD6\nCHECK_DEADLOCK FALSE\nINVARIANT Inv65\nPROPERTY SafeBack\n",
        .invariant,
        12,
        "SafeBack",
        .{},
    );
    try expect_parity(
        back_tla,
        "INIT Init\nNEXT NextD5\nCHECK_DEADLOCK FALSE\nINVARIANT Inv66\nPROPERTY SafeBack\n",
        .invariant,
        12,
        "SafeBack",
        .{},
    );
}

test "T437-2-r3: AdvNew5Fallback deferred probe after unreachable s=1 eval error beats Inv3" {
    const cfg =
        "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\nINVARIANT Inv3\n" ++
        "PROPERTY PropA2\nPROPERTY PropBUnreachS1\n";
    try expect_parity(adv3_tla, cfg, .invariant, 12, "PropA2", .{});
    try expect_trace_len(adv3_tla, cfg, 3);
}

test "T437-2-r3: AdvNew4MultiSucc tie-breaks succ-0-ok vs succ-0-fail at sid == pending_st + 1" {
    const tla =
        \\---- MODULE AdvNew4MultiSucc ----
        \\EXTENDS Naturals, TLC
        \\VARIABLES x, s
        \\Init == x \in 0..63 /\ s = 0
        \\NextSucc1Inv ==
        \\  \/ (s = 0 /\ s' = 1 /\ x' = x)
        \\  \/ (s = 1 /\ x /= 1 /\ s' = 2 /\ x' = x)
        \\  \/ (s = 1 /\ x = 1 /\ s' = 2 /\ x' = x)
        \\  \/ (s = 1 /\ x = 1 /\ s' = 3 /\ x' = x)
        \\NextSucc0Inv ==
        \\  \/ (s = 0 /\ s' = 1 /\ x' = x)
        \\  \/ (s = 1 /\ x /= 1 /\ s' = 2 /\ x' = x)
        \\  \/ (s = 1 /\ x = 1 /\ s' = 3 /\ x' = x)
        \\  \/ (s = 1 /\ x = 1 /\ s' = 2 /\ x' = x)
        \\NextSucc1Act ==
        \\  \/ (s = 0 /\ s' = 1 /\ x' = x)
        \\  \/ (s = 1 /\ x /= 1 /\ s' = 2 /\ x' = x)
        \\  \/ (s = 1 /\ x = 1 /\ s' = 2 /\ x' = x)
        \\  \/ (s = 1 /\ x = 1 /\ s' = 4 /\ x' = x)
        \\NextSucc0Act ==
        \\  \/ (s = 0 /\ s' = 1 /\ x' = x)
        \\  \/ (s = 1 /\ x /= 1 /\ s' = 2 /\ x' = x)
        \\  \/ (s = 1 /\ x = 1 /\ s' = 4 /\ x' = x)
        \\  \/ (s = 1 /\ x = 1 /\ s' = 2 /\ x' = x)
        \\NextSucc1Asrt ==
        \\  \/ (s = 0 /\ s' = 1 /\ x' = x)
        \\  \/ (s = 1 /\ x /= 1 /\ s' = 2 /\ x' = x)
        \\  \/ (s = 1 /\ x = 1 /\ s' = 2 /\ x' = x)
        \\  \/ (s = 1 /\ x = 1 /\ Assert(FALSE, "boom") /\ s' = 2 /\ x' = x)
        \\Inv == s /= 3
        \\ActProp == [][s' /= 4]_<<x, s>>
        \\SafeL1 == [](s = 0 => [](~(s = 1 /\ x = 0)))
        \\====
    ;
    const inv_b = "INIT Init\nCHECK_DEADLOCK FALSE\nINVARIANT Inv\nPROPERTY SafeL1\n";
    try expect_parity(tla, inv_b ++ "NEXT NextSucc1Inv\n", .invariant, 12, "SafeL1", .{});
    try expect_trace_len(tla, inv_b ++ "NEXT NextSucc1Inv\n", 2);
    try expect_parity(tla, inv_b ++ "NEXT NextSucc0Inv\n", .invariant, 12, "Inv", .{});
    const act_b = "INIT Init\nCHECK_DEADLOCK FALSE\nPROPERTY ActProp\nPROPERTY SafeL1\n";
    try expect_parity(tla, act_b ++ "NEXT NextSucc1Act\n", .invariant, 12, "SafeL1", .{});
    try expect_parity(tla, act_b ++ "NEXT NextSucc0Act\n", .action_property, 13, "ActProp", .{});
    const asrt_b = "INIT Init\nCHECK_DEADLOCK FALSE\nPROPERTY SafeL1\n";
    try expect_parity(tla, asrt_b ++ "NEXT NextSucc1Asrt\n", .assertion, 14, null, .{});
}

test "T437-2-r4: safety_temporal hit is not overwritten by deferred probe (ADV_R4_1/2)" {
    const tla =
        \\---- MODULE AdvR4Temporal ----
        \\EXTENDS Naturals
        \\VARIABLES x, s
        \\Init == x \in 0..63 /\ s = 0
        \\NextErr ==
        \\  \/ (s = 0 /\ s' = 1 /\ x' = x)
        \\  \/ (s = 1 /\ s' = 2 /\ x' = x)
        \\NextBack ==
        \\  \/ (s = 0 /\ s' = 1 /\ x' = x)
        \\  \/ (s = 1 /\ x = 5 /\ s' = 0 /\ x' = x)
        \\  \/ (s = 1 /\ x /= 5 /\ s' = 2 /\ x' = x)
        \\PropA_ErrL2 == [](s = 2 => (x = 5 => (1 \div 0 = 0)))
        \\PropA_BackL2 == [](s = 1 => [](~(s = 0 /\ x = 5)))
        \\PropB_HitL1 == [](s = 0 => [](~(s = 1 /\ x = 0)))
        \\====
    ;
    const c1 =
        "INIT Init\nNEXT NextErr\nCHECK_DEADLOCK FALSE\n" ++
        "PROPERTY PropA_ErrL2\nPROPERTY PropB_HitL1\n";
    try expect_parity(tla, c1, .invariant, 12, "PropB_HitL1", .{});
    try expect_trace_len(tla, c1, 2);
    const c2 =
        "INIT Init\nNEXT NextBack\nCHECK_DEADLOCK FALSE\n" ++
        "PROPERTY PropA_BackL2\nPROPERTY PropB_HitL1\n";
    try expect_parity(tla, c2, .invariant, 12, "PropB_HitL1", .{});
    try expect_trace_len(tla, c2, 2);
}

test "T437-2-r4: opaque LET RECURSIVE impure safety atom stays online (ADV_R4_3)" {
    const tla =
        \\---- MODULE AdvR4Opaque ----
        \\EXTENDS Naturals, TLC
        \\VARIABLES x, s
        \\Init == x \in 0..63 /\ s = 0
        \\Next ==
        \\  \/ (s = 0 /\ s' = 1 /\ x' = x)
        \\  \/ (s = 1 /\ s' = 2 /\ x' = x)
        \\ImpOpaque ==
        \\  LET RECURSIVE F(_)
        \\      F(k) == IF k = 0 THEN ~(s = 1 /\ x = 0 /\ TLCGet("generated") > 100)
        \\              ELSE F(k - 1)
        \\  IN [](s = 0 => [](F(0)))
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\nPROPERTY ImpOpaque\n";
    try expect_parity(tla, cfg, .ok, 0, null, .{});
}

test "T437-2-r4: packed parallel level-fail replays earlier states (ADV_R4_4c)" {
    const tla =
        \\---- MODULE AdvR4PackedFail ----
        \\EXTENDS Naturals
        \\VARIABLES x, s
        \\Init == x \in 0..63 /\ s = 0
        \\Next ==
        \\  \/ (s = 0 /\ s' = 1 /\ x' = x)
        \\  \/ (s = 1 /\ x /= 2 /\ s' = 2 /\ x' = x)
        \\Limit == s >= 0
        \\ActOk == [][s' >= s]_<<x, s>>
        \\SafeL1 == [](s = 0 => [](~(s = 1 /\ x = 0)))
        \\====
    ;
    const cfg =
        "INIT Init\nNEXT Next\nCONSTRAINT Limit\nCHECK_DEADLOCK TRUE\n" ++
        "PROPERTY ActOk\nPROPERTY SafeL1\n";
    try expect_parity(tla, cfg, .invariant, 12, "SafeL1", .{});
    try expect_trace_len(tla, cfg, 2);
}

test "T437-2-r4: clamp_graph_prefix keeps fail_sid passing succ 0 (ADV_R4_5/5b)" {
    const tla =
        \\---- MODULE AdvR4Clamp ----
        \\EXTENDS Naturals
        \\VARIABLES x, s
        \\Init == x \in 0..63 /\ s = 0
        \\NextInv ==
        \\  \/ (s = 0 /\ s' = 1 /\ x' = x)
        \\  \/ (s = 1 /\ x = 0 /\ s' = 0 /\ x' = x)
        \\  \/ (s = 1 /\ x = 0 /\ s' = 3 /\ x' = x)
        \\  \/ (s = 1 /\ x /= 0 /\ s' = 2 /\ x' = x)
        \\NextAct ==
        \\  \/ (s = 0 /\ s' = 1 /\ x' = x)
        \\  \/ (s = 1 /\ x = 0 /\ s' = 0 /\ x' = x)
        \\  \/ (s = 1 /\ x = 0 /\ s' = 4 /\ x' = x)
        \\  \/ (s = 1 /\ x /= 0 /\ s' = 2 /\ x' = x)
        \\Inv == s /= 3
        \\ActProp == [][s' /= 4]_<<x, s>>
        \\SafeBack == [](s = 1 => [](~(s = 0 /\ x = 0)))
        \\====
    ;
    const ci =
        "INIT Init\nNEXT NextInv\nCHECK_DEADLOCK FALSE\nINVARIANT Inv\nPROPERTY SafeBack\n";
    try expect_parity(tla, ci, .invariant, 12, "SafeBack", .{});
    try expect_trace_len(tla, ci, 3);
    const ca =
        "INIT Init\nNEXT NextAct\nCHECK_DEADLOCK FALSE\nPROPERTY ActProp\nPROPERTY SafeBack\n";
    try expect_parity(tla, ca, .invariant, 12, "SafeBack", .{});
    try expect_trace_len(tla, ca, 3);
}

fn check_sym_live_parity(
    src: []const u8,
    cfg: []const u8,
    want_status: types.CheckStatus,
) !void {
    const assert = std.debug.assert;
    assert(src.len > 0);
    assert(cfg.len > 0);
    var ref = check_text(src, cfg, .{
        .workers = 1,
        .exact_keys = true,
        .tier_mode = .force_general,
    });
    defer ref.deinit(testing.allocator);
    try testing.expectEqual(want_status, ref.status);
    for ([_]u32{ 1, 4 }) |workers| {
        var r = check_text(src, cfg, .{
            .workers = workers,
            .tier_mode = .force_general,
        });
        defer r.deinit(testing.allocator);
        try testing.expectEqual(ref.status, r.status);
        try testing.expectEqual(ref.distinct, r.distinct);
        try testing.expectEqual(ref.generated, r.generated);
        try testing.expectEqual(ref.depth, r.depth);
        try testing.expectEqual(ref.loop_to, r.loop_to);
        const sub = r.perf.subtier;
        try testing.expect(sub == .general_packed_jit or sub == .general_packed_vm);
        if (want_status == .property) {
            try testing.expect(r.trace_text != null);
            try testing.expect(
                std.mem.startsWith(u8, r.trace_text.?, "State 1: <Initial predicate>\n"),
            );
        }
    }
}

test "T1682: packed SYMMETRY + liveness passing and failing lasso at w1 and w4" {
    const rot_src =
        \\---- MODULE SymLiveRot ----
        \\EXTENDS TLC, Naturals
        \\CONSTANTS Nodes
        \\VARIABLES tok, done
        \\vars == <<tok, done>>
        \\Sym == Permutations(Nodes)
        \\Init == tok \in Nodes /\ done = FALSE
        \\Rotate == /\ ~done /\ \E n \in Nodes : n # tok /\ tok' = n /\ UNCHANGED done
        \\Finish == /\ ~done /\ done' = TRUE /\ UNCHANGED tok
        \\Stay == done /\ UNCHANGED vars
        \\NextOk == Rotate \/ Finish \/ Stay
        \\NextFail == Rotate \/ UNCHANGED vars
        \\SpecOk == Init /\ [][NextOk]_vars /\ WF_vars(Finish)
        \\SpecFail == Init /\ [][NextFail]_vars /\ WF_vars(Rotate)
        \\SpecRotFair == Init /\ [][Rotate]_vars /\ WF_vars(Rotate)
        \\Goal == <>done
        \\EventuallyChanged == []<>(\E n \in Nodes : tok = n)
        \\====
    ;
    const base_cfg = "CONSTANT Nodes = {n1, n2, n3}\nSYMMETRY Sym\nCHECK_DEADLOCK FALSE\n";
    try check_sym_live_parity(rot_src, base_cfg ++ "SPECIFICATION SpecOk\nPROPERTY Goal\n", .ok);
    try check_sym_live_parity(
        rot_src,
        base_cfg ++ "SPECIFICATION SpecFail\nPROPERTY Goal\n",
        .property,
    );
    try check_sym_live_parity(
        rot_src,
        base_cfg ++ "SPECIFICATION SpecRotFair\nPROPERTY EventuallyChanged\n",
        .ok,
    );
    const gen_live_src =
        \\---- MODULE SymLive144 ----
        \\EXTENDS TLC, Naturals
        \\CONSTANTS A, B
        \\VARIABLES a, b, phase
        \\vars == <<a, b, phase>>
        \\Sym == Permutations(A) \cup Permutations(B)
        \\Init == a \in A /\ b \in B /\ phase = 0
        \\Step == phase < 2 /\ phase' = phase + 1 /\ a' \in A /\ b' \in B
        \\Done == phase = 2 /\ UNCHANGED vars
        \\Spec == Init /\ [][Step \/ Done]_vars /\ WF_vars(Step)
        \\SpecBad == Init /\ [][Step \/ UNCHANGED vars]_vars
        \\Goal == <>(phase = 2)
        \\====
    ;
    const gen_cfg = "CONSTANTS A = {a1,a2,a3,a4} B = {b1,b2,b3}\n" ++
        "SYMMETRY Sym\nCHECK_DEADLOCK FALSE\n";
    try check_sym_live_parity(gen_live_src, gen_cfg ++ "SPECIFICATION Spec\nPROPERTY Goal\n", .ok);
    try check_sym_live_parity(
        gen_live_src,
        gen_cfg ++ "SPECIFICATION SpecBad\nPROPERTY Goal\n",
        .property,
    );
}

test "T1682: packed direct_general + liveness + CONSTRAINT promotes edge leaves" {
    const src =
        \\---- MODULE SymLive144Con ----
        \\EXTENDS TLC, Naturals, FiniteSets
        \\CONSTANTS A, B
        \\VARIABLES bag, b, phase
        \\vars == <<bag, b, phase>>
        \\Sym == Permutations(A) \cup Permutations(B)
        \\Init == bag = {} /\ b \in B /\ phase = 0
        \\Add == phase = 0 /\ \E x \in A \ bag : bag' = bag \cup {x} /\ b' \in B /\ phase' = 0
        \\Swap == phase = 0 /\ Cardinality(bag) = 2 /\ \E x \in bag, y \in A \ bag :
        \\  bag' = (bag \ {x}) \cup {y} /\ b' \in B /\ phase' = 0
        \\Finish == phase = 0 /\ Cardinality(bag) = 2 /\ phase' = 1 /\ UNCHANGED <<bag, b>>
        \\Done == phase = 1 /\ UNCHANGED vars
        \\Con == Cardinality(bag) <= 2
        \\SpecOk ==
        \\  Init /\ [][Add \/ Swap \/ Finish \/ Done]_vars /\ WF_vars(Add) /\ WF_vars(Finish)
        \\SpecBad == Init /\ [][Add \/ Swap \/ UNCHANGED vars]_vars /\ WF_vars(Swap)
        \\Goal == <>(phase = 1)
        \\====
    ;
    const cfg = "CONSTANTS A = {a1,a2,a3,a4} B = {b1,b2,b3}\n" ++
        "SYMMETRY Sym\nCONSTRAINT Con\nCHECK_DEADLOCK FALSE\n";
    try check_sym_live_parity(src, cfg ++ "SPECIFICATION SpecOk\nPROPERTY Goal\n", .ok);
    try check_sym_live_parity(src, cfg ++ "SPECIFICATION SpecBad\nPROPERTY Goal\n", .property);
}
