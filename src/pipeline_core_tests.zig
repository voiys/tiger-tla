//! Core end-to-end pipeline integration tests and shared fixtures for `pipeline_*_tests.zig`.
const std = @import("std");
const assert = std.debug.assert;
const testing = std.testing;
const pipeline = @import("pipeline.zig");
const check_tests = @import("pipeline_check_tests.zig");
const types = @import("types.zig");

const check_file = pipeline.check_file;
const check_file_outcome = pipeline.check_file_outcome;
const check_buffers = pipeline.check_buffers;

pub const models = "../formal-verification/models/";
pub const adversarial = "../formal-verification/bench/adversarial/";

pub fn require_file(path: []const u8) !void {
    assert(path.len > 0);
    assert(std.mem.endsWith(u8, path, ".tla"));
    std.Io.Dir.cwd().access(testing.io, path, .{}) catch return error.SkipZigTest;
}

pub fn check_path(path: []const u8, opts: types.CheckOptions) types.CheckResult {
    assert(std.mem.endsWith(u8, path, ".tla"));
    assert(opts.workers >= 1);
    return check_file(testing.allocator, testing.io, path, null, opts);
}

pub fn expect_counts(r: *const types.CheckResult, generated: u64, distinct: u64, depth: u32) !void {
    assert(generated >= distinct);
    assert(r.distinct <= r.generated or r.status != .ok);
    if (r.message) |m| if (r.status == .runtime_error) std.debug.print("message: {s}\n", .{m});
    try testing.expectEqual(generated, r.generated);
    try testing.expectEqual(distinct, r.distinct);
    try testing.expectEqual(depth, r.depth);
}

test "pipeline: Store.tla violates NoLostUpdates (13 / 12 / depth 5, exit 12)" {
    try require_file(models ++ "Store/Store.tla");
    var r = check_path(models ++ "Store/Store.tla", .{});
    defer r.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, r.status);
    try testing.expectEqual(@as(u8, 12), r.status.exit_code());
    try testing.expectEqualStrings("NoLostUpdates", r.violated_name.?);
    try expect_counts(&r, 13, 12, 5);
    try testing.expect(std.mem.startsWith(u8, r.trace_text.?, "State 1: <Initial predicate>\n"));
}

test "pipeline: Queue.tla passes (87,361 / 44,044 / depth 15)" {
    try require_file(models ++ "Queue/Queue.tla");
    var r = check_path(models ++ "Queue/Queue.tla", .{});
    defer r.deinit(testing.allocator);
    try expect_counts(&r, 87_361, 44_044, 15);
    try testing.expectEqual(types.CheckStatus.ok, r.status);
}

test "pipeline: Pipeline36.tla passes safety and liveness (18,605 / 4,209 / depth 28)" {
    try require_file(models ++ "Pipeline36/Pipeline36.tla");
    var r = check_path(models ++ "Pipeline36/Pipeline36.tla", .{});
    defer r.deinit(testing.allocator);
    try expect_counts(&r, 18_605, 4_209, 28);
    try testing.expectEqual(types.CheckStatus.ok, r.status);
    try testing.expectEqual(@as(?i64, null), r.loop_to);
}

test "pipeline: AdvLivenessFairness stalls without WF(Retry) (exit 13, stuttering)" {
    try require_file(adversarial ++ "AdvLivenessFairness.tla");
    var r = check_path(adversarial ++ "AdvLivenessFairness.tla", .{});
    defer r.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.property, r.status);
    try testing.expectEqual(@as(u8, 13), r.status.exit_code());
    try expect_counts(&r, 7, 4, 4);
    try testing.expectEqualStrings("EventuallyDone", r.violated_name.?);
    try testing.expectEqual(@as(?i64, -1), r.loop_to);
    const trace = r.trace_text.?;
    try testing.expect(std.mem.startsWith(u8, trace, "State 1: <Initial predicate>\n"));
    try testing.expect(std.mem.endsWith(u8, trace, ": Stuttering\n"));
}

test "pipeline: AdvPackedLiveFairness holds under SF(To2) (8 / 5 / depth 4)" {
    try require_file(adversarial ++ "AdvPackedLiveFairness.tla");
    var r = check_path(adversarial ++ "AdvPackedLiveFairness.tla", .{});
    defer r.deinit(testing.allocator);
    try expect_counts(&r, 8, 5, 4);
    try testing.expectEqual(types.CheckStatus.ok, r.status);
}

pub const fairness_spec_head =
    \\---- MODULE M ----
    \\EXTENDS Naturals
    \\VARIABLES gate, done
    \\vars == <<gate, done>>
    \\Init == gate = 0 /\ done = FALSE
    \\Toggle == ~done /\ gate' = 1 - gate /\ UNCHANGED done
    \\Win    == ~done /\ gate = 1 /\ done' = TRUE /\ UNCHANGED gate
    \\Stutter == done /\ UNCHANGED vars
    \\Next == Toggle \/ Win \/ Stutter
    \\TypeOK == gate \in {0, 1} /\ done \in BOOLEAN
    \\EventuallyDone == <>done
    \\
;
pub const fairness_cfg = "SPECIFICATION Spec\nINVARIANT TypeOK\nPROPERTY EventuallyDone\n";

pub fn check_text(tla: []const u8, cfg: ?[]const u8, opts: types.CheckOptions) types.CheckResult {
    assert(tla.len > 0);
    assert(opts.workers >= 1);
    return check_buffers(testing.allocator, testing.io, tla, cfg, opts);
}

/// Checks `tla` + `cfg` through `check_text`'s path and compares the result with `want`.
pub fn expect_text(
    tla: []const u8,
    cfg: []const u8,
    opts: types.CheckOptions,
    want: check_tests.Expect,
) !void {
    assert(tla.len > 0);
    assert(opts.workers >= 1);
    return check_tests.expect_check_opts(testing.allocator, tla, cfg, opts, want);
}

/// Like `expect_text`, for results whose process exit code matters: `status` is compared when
/// non-null, and `CheckResult.exit_code()` must equal `exit` (TLC's code for the failure).
pub fn expect_text_exit(
    tla: []const u8,
    cfg: []const u8,
    opts: types.CheckOptions,
    status: ?types.CheckStatus,
    exit: u8,
) !void {
    assert(tla.len > 0);
    assert(opts.workers >= 1);
    var r = check_text(tla, cfg, opts);
    defer r.deinit(testing.allocator);
    errdefer if (r.message) |m| std.debug.print("message: {s}\n", .{m});
    if (status) |want| try testing.expectEqual(want, r.status);
    try testing.expectEqual(exit, r.exit_code());
}

test "pipeline: SfIntermittentPass (diff-fuzz) passes under SF_vars(Win)" {
    const tla = fairness_spec_head ++
        "Spec == Init /\\ [][Next]_vars /\\ WF_vars(Toggle) /\\ SF_vars(Win)\n====\n";
    try expect_text(tla, fairness_cfg, .{}, .{ .generated = 5, .distinct = 3, .depth = 3 });
}

test "pipeline: WfIntermittentLasso (diff-fuzz) fails with a lasso back to state 1" {
    const tla = fairness_spec_head ++
        "Spec == Init /\\ [][Next]_vars /\\ WF_vars(Toggle) /\\ WF_vars(Win)\n====\n";
    var r = check_text(tla, fairness_cfg, .{});
    defer r.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.property, r.status);
    try testing.expectEqual(@as(u8, 13), r.status.exit_code());
    try expect_counts(&r, 5, 3, 3);
    try testing.expect(r.loop_to.? >= 0);
    const trace = r.trace_text.?;
    try testing.expect(std.mem.indexOf(u8, trace, "\nBack to state ") != null);
    try testing.expect(std.mem.indexOf(u8, trace, "done = TRUE") == null);
}

test "pipeline: setup failures map to TLC exit codes 150 and 151" {
    var missing = check_path("does/not/exist/Nope.tla", .{});
    defer missing.deinit(testing.allocator);
    try testing.expectEqual(@as(u8, 150), missing.status.exit_code());
    const tla = "---- MODULE M ----\nVARIABLE x\nInit == x = 0\nNext == x' = x\n====\n";
    var no_cfg = check_text(tla, null, .{});
    defer no_cfg.deinit(testing.allocator);
    try testing.expectEqual(@as(u8, 151), no_cfg.status.exit_code());
    var bad_cfg = check_text(tla, "INIT Init\nNEXT\n", .{});
    defer bad_cfg.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.config_error, bad_cfg.status);
    var no_init = check_text(tla, "INVARIANT Init\n", .{});
    defer no_init.deinit(testing.allocator);
    try testing.expectEqual(@as(u8, 151), no_init.status.exit_code());
    var bad_tla = check_text("---- MODULE M ----\nInit == (\n====\n", "INIT Init\n", .{});
    defer bad_tla.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.parse_error, bad_tla.status);
    try expect_text(tla, "INIT Init\nNEXT Next\n", .{ .tier_mode = .force_general }, .{
        .generated = 2,
        .distinct = 1,
        .depth = 1,
    });
}

test "pipeline: tier modes agree on Store (compare) and force_bitpack fails loudly or matches" {
    const path = models ++ "Store/Store.tla";
    try require_file(path);
    const gpa = testing.allocator;
    var cmp = check_file_outcome(gpa, testing.io, path, null, .{ .tier_mode = .compare_tiers });
    defer cmp.result.deinit(gpa);
    try testing.expect(!cmp.tier_mismatch);
    try testing.expectEqual(types.CheckStatus.invariant, cmp.result.status);
    try expect_counts(&cmp.result, 13, 12, 5);
    var forced = check_path(path, .{ .tier_mode = .force_bitpack });
    defer forced.deinit(gpa);
    // The JIT-backed bitpack tier reports successes only; a violating model is declined.
    try testing.expectEqual(types.CheckStatus.runtime_error, forced.status);
    try testing.expect(std.mem.indexOf(u8, forced.message.?, "bitpack") != null);
}

test "pipeline: invariant evaluation errors exit 76 (TLC EC 2111), 75 outside the model" {
    const tla =
        \\---- MODULE M ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = x + 1
        \\Inv == x < 1 \/ 1 \div 0 = 0
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCONSTRAINT Small\n";
    const with_constraint = tla[0 .. tla.len - "====".len] ++ "Small == x < 1\n====";
    var nested = check_text(with_constraint, cfg, .{});
    defer nested.deinit(testing.allocator);
    try testing.expectEqual(@as(u8, 75), nested.exit_code());
    try testing.expect(nested.eval_nested);
    try require_file(adversarial ++ "AdvExceptOutOfDomain.tla");
    var except = check_path(adversarial ++ "AdvExceptOutOfDomain.tla", .{});
    defer except.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.runtime_error, except.status);
    try testing.expectEqual(@as(u8, 76), except.exit_code());
    const head = "Evaluating invariant Inv failed.\n";
    try testing.expect(std.mem.startsWith(u8, except.message.?, head));
    try expect_counts(&except, 3, 3, 3);
    try testing.expectEqual(@as(u64, 0), except.queue);
    var subset = check_path(adversarial ++ "AdvSubsetIdentity.tla", .{});
    defer subset.deinit(testing.allocator);
    try testing.expectEqual(@as(u8, 76), subset.exit_code());
}

test "pipeline: membership in a filtered set checks the base set first (exit 76)" {
    try require_file(adversarial ++ "AdvFilterMembership.tla");
    var r = check_path(adversarial ++ "AdvFilterMembership.tla", .{});
    defer r.deinit(testing.allocator);
    try testing.expectEqual(@as(u8, 76), r.exit_code());
    try testing.expect(std.mem.indexOf(u8, r.message.?, "\"wrong\"") != null);
    try testing.expect(std.mem.indexOf(u8, r.message.?, "integer interval 1..1") != null);
    try expect_counts(&r, 2, 2, 2);
}

test "pipeline: ENABLED of an action is a state-level invariant (EnabledActionProp)" {
    const tla =
        \\---- MODULE EnabledActionProp ----
        \\EXTENDS Naturals
        \\VARIABLES x, locked, tick
        \\vars == <<x, locked, tick>>
        \\Init == x = 0 /\ locked = FALSE /\ tick = 0
        \\Inc == ~locked /\ x < 3 /\ x' = x + 1 /\ UNCHANGED <<locked, tick>>
        \\Lock == ~locked /\ x = 3 /\ locked' = TRUE /\ UNCHANGED <<x, tick>>
        \\IdleTick == locked /\ tick' = 1 - tick /\ UNCHANGED <<x, locked>>
        \\Next == Inc \/ Lock \/ IdleTick
        \\Spec == Init /\ [][Next]_vars /\ WF_vars(Inc) /\ WF_vars(Lock) /\ WF_vars(IdleTick)
        \\EnabledSound == (x < 3 /\ ~locked) <=> ENABLED Inc
        \\MonotonicX == [][x' >= x]_vars
        \\EventuallyStableLocked == <>[](locked /\ x = 3)
        \\AlwaysEventuallyTickOne == []<>(tick = 1)
        \\====
    ;
    const cfg = "SPECIFICATION Spec\nINVARIANT EnabledSound\nPROPERTY MonotonicX\n" ++
        "PROPERTY EventuallyStableLocked\nPROPERTY AlwaysEventuallyTickOne\n";
    inline for (.{ types.TierMode.auto, types.TierMode.force_general }) |mode| {
        try expect_text(tla, cfg, .{ .tier_mode = mode }, .{
            .generated = 7,
            .distinct = 6,
            .depth = 6,
        });
    }
}

test "pipeline: redefining an operator imported by EXTENDS is a semantic error (exit 150)" {
    const head = "---- MODULE M ----\n";
    const body = "EmptyBag == SetToBag({})\nVARIABLE x\nInit == x = EmptyBag\n" ++
        "Next == UNCHANGED x\n====\n";
    const cfg = "INIT Init\nNEXT Next\n";
    var bad = check_text(head ++ "EXTENDS Naturals, Bags\n" ++ body, cfg, .{});
    defer bad.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.parse_error, bad.status);
    try testing.expectEqual(@as(u8, 150), bad.exit_code());
    try testing.expect(std.mem.indexOf(u8, bad.message.?, "symbol 'EmptyBag'") != null);
    // Without Bags the name is free (SetToBag is still a builtin here).
    const own = "EmptyBag == [e \\in {} |-> 1]\nVARIABLE x\nInit == x = EmptyBag\n" ++
        "Next == UNCHANGED x\n====\n";
    try expect_text(head ++ "EXTENDS Naturals\n" ++ own, cfg, .{}, .{});
}

test "pipeline: Json's ToJson, ToJsonArray and ToJsonObject match TLC's output" {
    const tla =
        \\---- MODULE M ----
        \\EXTENDS Naturals, Sequences, Json
        \\VARIABLE x
        \\Init == x = 0
        \\Next == UNCHANGED x
        \\Inv == /\ ToJson([a |-> 1, b |-> "x"]) = "{\"a\":1,\"b\":\"x\"}"
        \\       /\ ToJson(<<1, "q\"\\">>) = "[1,\"q\\\"\\\\\"]"
        \\       /\ ToJson({3, 1, 2}) = "[1,2,3]" /\ ToJson(<<>>) = "[]"
        \\       /\ ToJson([i \in {2, 3} |-> i = 2]) = "{\"2\":true,\"3\":false}"
        \\       /\ ToJsonArray(2..4) = "[2,3,4]" /\ ToJsonArray({}) = "[]"
        \\       /\ ToJsonObject(<<1, "x">>) = "{\"0\":1,\"1\":\"x\"}"
        \\       /\ ToJsonObject([a |-> <<{}>>]) = "{\"a\":[[]]}"
        \\Bad == ToJsonObject({1})
        \\====
    ;
    var ok = check_text(tla, "INIT Init\nNEXT Next\nINVARIANT Inv\n", .{});
    defer ok.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, ok.status);
    var bad = check_text(tla, "INIT Init\nNEXT Next\nINVARIANT Bad\n", .{});
    defer bad.deinit(testing.allocator);
    try testing.expectEqual(@as(u8, 76), bad.exit_code());
    const why = "unsupported value type tlc2.value.impl.SetEnumValue";
    try testing.expect(std.mem.indexOf(u8, bad.message.?, why) != null);
}

test "pipeline: setup failures keep the evaluator's error text" {
    const tla = "---- MODULE M ----\nCONSTANT N\nVARIABLE x\nInit == x = N\nNext == x' = x\n====\n";
    var r = check_text(tla, "INIT Init\nNEXT Next\n", .{});
    defer r.deinit(testing.allocator);
    try testing.expect(r.status == .config_error or r.status == .runtime_error);
    try testing.expect(std.mem.indexOf(u8, r.message.?, "ModelEnv setup failed") == null);
    try testing.expect(std.mem.indexOf(u8, r.message.?, "N") != null);
}

test "pipeline: auto runs Pipeline36 and the fairness lasso on the general packed graph" {
    const spec = "Spec == Init /\\ [][Next]_vars /\\ WF_vars(Toggle) /\\ WF_vars(Win)\n====\n";
    var lasso = check_text(fairness_spec_head ++ spec, fairness_cfg, .{});
    defer lasso.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.property, lasso.status);
    try testing.expect(!lasso.used_jit);
    try testing.expect(std.mem.indexOf(u8, lasso.trace_text.?, "\nBack to state ") != null);
    try require_file(models ++ "Pipeline36/Pipeline36.tla");
    var r = check_path(models ++ "Pipeline36/Pipeline36.tla", .{ .tier_mode = .auto });
    defer r.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r.status);
    try expect_counts(&r, 18_605, 4_209, 28);
    try testing.expect(!r.used_jit);
}

test "pipeline: a function over lo..hi (lo /= 1) is in [lo..hi -> S] on the general tier" {
    const tla =
        \\---- MODULE M ----
        \\EXTENDS Naturals
        \\VARIABLE f
        \\Init == f = [i \in 0..4 |-> 5]
        \\Next == UNCHANGED f
        \\Inv == /\ f \in [0..4 -> 0..5] /\ f \notin [1..5 -> 0..5] /\ f \notin [0..4 -> 0..4]
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    try expect_text(tla, cfg, .{ .tier_mode = .force_general }, .{
        .generated = 2,
        .distinct = 1,
        .depth = 1,
    });
}

test "pipeline: depth is 1 when CONSTRAINT drops all initial states and 0 when Init is empty" {
    const tla =
        \\---- MODULE M ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\EmptyInit == x \in {}
        \\Next == x' = x
        \\Cons == x > 0
        \\Inv == x > 0
        \\====
    ;
    var ok = check_text(tla, "INIT Init\nNEXT Next\nCONSTRAINT Cons\n", .{
        .check_deadlock = false,
        .tier_mode = .compare_tiers,
    });
    defer ok.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, ok.status);
    try expect_counts(&ok, 1, 0, 1);
    var bad = check_text(tla, "INIT Init\nNEXT Next\nCONSTRAINT Cons\nINVARIANT Inv\n", .{
        .check_deadlock = false,
        .tier_mode = .compare_tiers,
    });
    defer bad.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, bad.status);
    try expect_counts(&bad, 1, 0, 1);
    try expect_text(tla, "INIT EmptyInit\nNEXT Next\n", .{
        .check_deadlock = false,
        .tier_mode = .compare_tiers,
    }, .{ .generated = 0, .distinct = 0, .depth = 0 });
}

test "pipeline: a model without variables only checks its assumptions (TLC: 0 states)" {
    const head = "---- MODULE M ----\nEXTENDS Naturals, TLC\n";
    var ok = check_text(head ++ "ASSUME 1 + 1 = 2\n====\n", "\n", .{});
    defer ok.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, ok.status);
    try testing.expectEqual(@as(u8, 0), ok.exit_code());
    try expect_counts(&ok, 0, 0, 0);
    var bad = check_text(head ++ "ASSUME 1 + 1 = 3\n====\n", "\n", .{});
    defer bad.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.assumption, bad.status);
    try testing.expectEqual(@as(u8, 10), bad.exit_code());
    try testing.expect(std.mem.startsWith(u8, bad.message.?, "Assumption line 3, col 8"));
    var errored = check_text(head ++ "ASSUME 1 \\div 0 = 1\n====\n", "\n", .{});
    defer errored.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.assumption, errored.status);
    try testing.expectEqual(@as(u8, 10), errored.exit_code());
    // With a variable (or NEXT, invariants, properties) INIT or SPECIFICATION is required.
    var vars = check_text(head ++ "VARIABLE x\nASSUME TRUE\n====\n", "\n", .{});
    defer vars.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.config_error, vars.status);
    try testing.expectEqual(@as(u8, 151), vars.exit_code());
    const want = "The configuration file did not specify the initial state predicate.";
    try testing.expectEqualStrings(want, vars.message.?);
    try expect_text_exit(head ++ "Inv == TRUE\n====\n", "INVARIANT Inv\n", .{}, null, 151);
}
