//! Unit tests for `vacuity.zig` (invariant vacuity, dead actions, observations, quality CLI).
const std = @import("std");
const testing = std.testing;
const mutate = @import("mutate.zig");
const test_support = @import("test_support.zig");
const vacuity = @import("vacuity.zig");

const VacuityStatus = vacuity.VacuityStatus;
const InvCheckStatus = vacuity.InvCheckStatus;
const ActionCheckStatus = vacuity.ActionCheckStatus;
const ObsCheckStatus = vacuity.ObsCheckStatus;
const VacuityResult = vacuity.VacuityResult;
const InvObligation = vacuity.InvObligation;
const run_buffers = vacuity.run_buffers;
const run_quality_cli = vacuity.run_quality_cli;
const run_inv_obligation = vacuity.run_inv_obligation;
const classify_vacuity_status = vacuity.classify_vacuity_status;
const check_action_non_stutter = vacuity.check_action_non_stutter;
const write_json = vacuity.write_json;
const write_text = vacuity.write_text;
const exit_gate_failed = vacuity.exit_gate_failed;

test "vacuity detects dead Init (0 initial states)" {
    const gpa = testing.allocator;
    const io = testing.io;
    const tla =
        \\---- MODULE DeadInitSpec ----
        \\VARIABLE x
        \\Init == x \in {}
        \\Next == x' = x
        \\Inv == x = 0
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var res = try run_buffers(gpa, io, tla, cfg, .{ .observations = &.{"x = 0"} });
    defer res.deinit(gpa);
    try testing.expectEqual(VacuityStatus.issues_found, res.status);
    try testing.expect(res.dead_init);
    try testing.expectEqual(exit_gate_failed, res.exit_code());
    try testing.expectEqual(ObsCheckStatus.unreachable_pred, res.observations.items[0].status);
}

test "vacuity detects tautological invariant and unreachable implication antecedent" {
    const gpa = testing.allocator;
    const io = testing.io;
    const tla =
        \\---- MODULE VacInvSpec ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == (x < 2 /\ x' = x + 1) \/ (x = 2 /\ x' = 0)
        \\TautInv == TRUE
        \\VacImp == x = 99 => x = 100
        \\RealImp == x = 2 => x >= 0
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANTS TautInv VacImp RealImp\nCHECK_DEADLOCK FALSE\n";
    var res = try run_buffers(gpa, io, tla, cfg, .{});
    defer res.deinit(gpa);
    try testing.expectEqual(VacuityStatus.issues_found, res.status);
    try testing.expect(!res.dead_init);
    try testing.expectEqual(@as(usize, 3), res.invariants.items.len);
    try testing.expectEqual(InvCheckStatus.tautological, res.invariants.items[0].status);
    try testing.expectEqual(InvCheckStatus.vacuous_antecedent, res.invariants.items[1].status);
    try testing.expectEqual(InvCheckStatus.non_vacuous, res.invariants.items[2].status);
    try testing.expect(res.invariants.items[2].witness_depth >= 1);
}

test "vacuity detects universal quantifier antecedent vacuity and dead/stutter Next actions" {
    const gpa = testing.allocator;
    const io = testing.io;
    const tla =
        \\---- MODULE DeadActSpec ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Inc == x < 2 /\ x' = x + 1
        \\Reset == x = 2 /\ x' = 0
        \\NeverRuns == x = 99 /\ x' = 0
        \\StutterOnly == x = 0 /\ x' = 0
        \\Next == Inc \/ Reset \/ NeverRuns \/ StutterOnly
        \\QuantVac == \A k \in {1, 2} : x = 50 => k > 0
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT QuantVac\nCHECK_DEADLOCK FALSE\n";
    var res = try run_buffers(gpa, io, tla, cfg, .{});
    defer res.deinit(gpa);
    try testing.expectEqual(VacuityStatus.issues_found, res.status);
    try testing.expectEqual(InvCheckStatus.vacuous_antecedent, res.invariants.items[0].status);
    try testing.expectEqual(@as(usize, 4), res.actions.items.len);
    try testing.expectEqual(ActionCheckStatus.exercised, res.actions.items[0].status);
    try testing.expectEqual(ActionCheckStatus.exercised, res.actions.items[1].status);
    try testing.expectEqual(ActionCheckStatus.dead_never_enabled, res.actions.items[2].status);
    try testing.expectEqual(ActionCheckStatus.dead_stutter_only, res.actions.items[3].status);
}

test "observations pass on reachable predicates and fail on unreachable ones" {
    const gpa = testing.allocator;
    const io = testing.io;
    const tla =
        \\---- MODULE ObsSpec ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == (x < 3 /\ x' = x + 1) \/ (x = 3 /\ x' = 0)
        \\Inv == x >= 0 => x \in 0..3
        \\ReachedMax == x = 3
        \\Impossible == x = 5
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var ok_res = try run_buffers(gpa, io, tla, cfg, .{
        .check_vacuity = true,
        .observations = &.{"ReachedMax"},
    });
    defer ok_res.deinit(gpa);
    try testing.expectEqual(VacuityStatus.ok, ok_res.status);
    try testing.expectEqual(@as(u8, 0), ok_res.exit_code());
    try testing.expectEqual(ObsCheckStatus.reached, ok_res.observations.items[0].status);
    try testing.expect(ok_res.observations.items[0].witness_trace != null);

    var fail_res = try run_buffers(gpa, io, tla, cfg, .{
        .check_vacuity = false,
        .observations = &.{ "ReachedMax", "Impossible" },
    });
    defer fail_res.deinit(gpa);
    try testing.expectEqual(VacuityStatus.issues_found, fail_res.status);
    try testing.expectEqual(exit_gate_failed, fail_res.exit_code());
    try testing.expectEqual(ObsCheckStatus.reached, fail_res.observations.items[0].status);
    try testing.expectEqual(ObsCheckStatus.unreachable_pred, fail_res.observations.items[1].status);

    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    try write_json(&aw.writer, &fail_res);
    try testing.expect(std.mem.indexOf(u8, aw.written(), "\"unreachable\"") != null);
    aw.clearRetainingCapacity();
    try write_text(&aw.writer, &fail_res);
    try testing.expect(std.mem.indexOf(u8, aw.written(), "FAIL Impossible") != null);
}

test "vacuity flags empty universal quantifier domain and quality CLI works on files" {
    const gpa = testing.allocator;
    const io = testing.io;
    const tla =
        \\---- MODULE EmptyDomSpec ----
        \\EXTENDS Naturals
        \\VARIABLE msgs
        \\Init == msgs = {}
        \\Next == UNCHANGED msgs
        \\EmptyForall == \A m \in msgs : m > 0
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT EmptyForall\nCHECK_DEADLOCK FALSE\n";
    var res = try run_buffers(gpa, io, tla, cfg, .{});
    defer res.deinit(gpa);
    try testing.expectEqual(VacuityStatus.issues_found, res.status);
    try testing.expectEqual(InvCheckStatus.vacuous_quantifier, res.invariants.items[0].status);

    var tmp = test_support.TmpIo.init(gpa);
    defer tmp.deinit();
    try tmp.write_file("E.tla",
        \\---- MODULE E ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == (x < 1 /\ x' = x + 1) \/ (x = 1 /\ x' = 0)
        \\Inv == x >= 0 => x \in 0..1
        \\HitOne == x = 1
        \\====
    );
    try tmp.write_file("E.cfg", "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n");
    const path = try tmp.join(gpa, "E.tla");
    defer gpa.free(path);
    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    const args = &.{ "--observation", "HitOne", "-json", path };
    const code = try run_quality_cli(gpa, io, 2, &.{}, args, &aw.writer);
    try testing.expectEqual(@as(u8, 0), code);
    try testing.expect(std.mem.indexOf(u8, aw.written(), "\"reached\"") != null);
}

test "vacuity fails closed on 0-obligation invariants, check_error outcomes, and failed probe" {
    const gpa = testing.allocator;
    const io = testing.io;

    // 1. Invariant with 0 obligations must NEVER return ok or non_vacuous.
    const zero_obl_tla =
        \\---- MODULE ZeroOblSpec ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == (x < 1 /\ x' = x + 1) \/ (x = 1 /\ x' = 0)
        \\PlainInv == x \in 0..1
        \\====
    ;
    const zero_obl_cfg = "INIT Init\nNEXT Next\nINVARIANT PlainInv\nCHECK_DEADLOCK FALSE\n";
    var inc_res = try run_buffers(gpa, io, zero_obl_tla, zero_obl_cfg, .{});
    defer inc_res.deinit(gpa);
    try testing.expectEqual(VacuityStatus.inconclusive, inc_res.status);
    try testing.expect(inc_res.status != .ok);
    try testing.expectEqual(exit_gate_failed, inc_res.exit_code());
    try testing.expectEqual(@as(usize, 1), inc_res.invariants.items.len);
    try testing.expectEqual(InvCheckStatus.inconclusive, inc_res.invariants.items[0].status);
    try testing.expect(inc_res.invariants.items[0].status != .non_vacuous);
    try testing.expect(inc_res.issue_count() >= 1);

    // 2. check_error on invariant and action must count as issues and fail closed.
    try testing.expect(InvCheckStatus.check_error.is_issue());
    try testing.expect(InvCheckStatus.inconclusive.is_issue());
    try testing.expect(ActionCheckStatus.check_error.is_issue());

    const spec = try mutate.LoadedSpec.load_buffers(gpa, io, zero_obl_tla, zero_obl_cfg);
    defer spec.destroy(gpa);
    var err_res: VacuityResult = .{ .checked_vacuity = true };
    defer err_res.deinit(gpa);
    const probe_cfg = try mutate.rewrite_cfg_for_probe(gpa, spec.cfg_text, "__ttla_vac__", false);
    defer gpa.free(probe_cfg);
    const bad_obl: InvObligation = .{
        .kind = .antecedent,
        .file = try gpa.dupe(u8, "ZeroOblSpec"),
        .line = 1,
        .col = 1,
        .clause = try gpa.dupe(u8, "UndefinedSym"),
        .probe_pred = try gpa.dupe(u8, "UndefinedSym"),
    };
    defer @constCast(&bad_obl).deinit(gpa);
    try run_inv_obligation(
        gpa,
        io,
        spec,
        "PlainInv",
        &bad_obl,
        probe_cfg,
        .{ .quiet = true, .no_warning = true },
        &err_res,
    );
    try testing.expectEqual(@as(usize, 1), err_res.invariants.items.len);
    try testing.expectEqual(InvCheckStatus.check_error, err_res.invariants.items[0].status);
    try testing.expectEqual(@as(u32, 1), err_res.issue_count());
    try testing.expectEqual(VacuityStatus.issues_found, classify_vacuity_status(&err_res));

    // 3. Failed non-stuttering probe must return check_error (never exercised / true).
    const state_cfg = try mutate.rewrite_cfg_for_probe(gpa, spec.cfg_text, null, false);
    defer gpa.free(state_cfg);
    var roles = try mutate.SpecRoles.analyze(gpa, spec);
    defer roles.deinit(gpa);
    const act_nid = roles.next_disjuncts.items[0];
    const act_loc = spec.store.loc_of(act_nid);
    const act_span = spec.indices.items[0].span_of(act_loc).?;
    const act_raw = spec.sources.items[0].bytes[act_span.start..act_span.end];
    const probe = try check_action_non_stutter(
        gpa,
        io,
        spec,
        0,
        act_span,
        act_loc,
        act_raw,
        "(UndefinedVar' /= UndefinedVar)",
        state_cfg,
        0,
        .{ .quiet = true, .no_warning = true },
    );
    defer if (probe.detail) |d| gpa.free(d);
    try testing.expectEqual(ActionCheckStatus.check_error, probe.status);
    try testing.expect(probe.status.is_issue());
}
