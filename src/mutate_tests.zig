//! Unit tests for `mutate.zig` (mutation testing engine and CLI).
const std = @import("std");
const testing = std.testing;
const mutate = @import("mutate.zig");
const test_support = @import("test_support.zig");

const LineIndex = mutate.LineIndex;
const MutateStatus = mutate.MutateStatus;
const MutateResult = mutate.MutateResult;
const run_buffers = mutate.run_buffers;
const run_file = mutate.run_file;
const run_cli = mutate.run_cli;
const write_json = mutate.write_json;
const write_text = mutate.write_text;
const finalize_score = mutate.finalize_score;
const exit_gate_failed = mutate.exit_gate_failed;

test "LineIndex handles ASCII, tabs, and multi-byte UTF-8 spans" {
    const gpa = testing.allocator;
    const src = "  x <= 5\n\ty \xe2\x89\xa4 3\n";
    var idx = try LineIndex.init(gpa, src);
    defer idx.deinit(gpa);
    const s1 = idx.span_of(.{ .line_start = 1, .col_start = 5, .line_end = 1, .col_end = 6 }).?;
    try testing.expectEqualStrings("<=", src[s1.start..s1.end]);
    const s2 = idx.span_of(.{ .line_start = 2, .col_start = 11, .line_end = 2, .col_end = 11 }).?;
    try testing.expectEqualStrings("\xe2\x89\xa4", src[s2.start..s2.end]);
}

test "mutate distinguishes strong invariants from weak invariants on counter spec" {
    const gpa = testing.allocator;
    const io = testing.io;
    const tla =
        \\---- MODULE MutCounter ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Inc == /\ x < 3
        \\       /\ x' = x + 1
        \\Reset == /\ x = 3
        \\         /\ x' = 0
        \\Next == Inc \/ Reset
        \\WeakInv == x >= 0
        \\StrongInv == x \in 0..3
        \\====
    ;
    const weak_cfg = "INIT Init\nNEXT Next\nINVARIANT WeakInv\nCHECK_DEADLOCK FALSE\n";
    const strong_cfg = "INIT Init\nNEXT Next\nINVARIANT StrongInv\nCHECK_DEADLOCK FALSE\n";

    var weak_res = try run_buffers(gpa, io, tla, weak_cfg, .{ .max_mutants = 64 });
    defer weak_res.deinit(gpa);
    try testing.expectEqual(MutateStatus.ok, weak_res.status);
    try testing.expect(weak_res.survived > 0);
    try testing.expect(weak_res.total_generated >= 6);

    var strong_res = try run_buffers(gpa, io, tla, strong_cfg, .{ .max_mutants = 64 });
    defer strong_res.deinit(gpa);
    try testing.expectEqual(MutateStatus.ok, strong_res.status);
    try testing.expect(strong_res.killed > weak_res.killed);
    try testing.expect(strong_res.score_pct > weak_res.score_pct);

    var gated = try run_buffers(gpa, io, tla, weak_cfg, .{ .max_mutants = 64, .min_score = 99.0 });
    defer gated.deinit(gpa);
    try testing.expectEqual(MutateStatus.below_threshold, gated.status);
    try testing.expectEqual(exit_gate_failed, gated.exit_code());
}

test "mutate kills fairness weakening when liveness property depends on fairness" {
    const gpa = testing.allocator;
    const io = testing.io;
    const tla =
        \\---- MODULE MutFair ----
        \\VARIABLE x
        \\Init == x = 0
        \\Step == x = 0 /\ x' = 1
        \\Next == Step \/ UNCHANGED x
        \\Spec == Init /\ [][Next]_x /\ WF_x(Step)
        \\EventuallyDone == <>(x = 1)
        \\====
    ;
    const cfg = "SPECIFICATION Spec\nPROPERTY EventuallyDone\nCHECK_DEADLOCK FALSE\n";
    var res = try run_buffers(gpa, io, tla, cfg, .{ .max_mutants = 64 });
    defer res.deinit(gpa);
    try testing.expectEqual(MutateStatus.ok, res.status);
    var saw_fairness_kill = false;
    for (res.reports.items) |r| {
        if (r.site.kind == .fairness_weaken and r.outcome == .killed) saw_fairness_kill = true;
    }
    try testing.expect(saw_fairness_kill);
}

test "mutate fast-fails on failing baseline or missing oracles and formats JSON/text" {
    const gpa = testing.allocator;
    const io = testing.io;
    const tla =
        \\---- MODULE MutFail ----
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = 1
        \\BadInv == x = 0
        \\====
    ;
    var no_inv = try run_buffers(gpa, io, tla, "INIT Init\nNEXT Next\n", .{});
    defer no_inv.deinit(gpa);
    try testing.expectEqual(MutateStatus.no_oracles, no_inv.status);
    try testing.expectEqual(@as(u8, 151), no_inv.exit_code());

    var bad_base = try run_buffers(gpa, io, tla, "INIT Init\nNEXT Next\nINVARIANT BadInv\n", .{});
    defer bad_base.deinit(gpa);
    try testing.expectEqual(MutateStatus.baseline_failed, bad_base.status);
    try testing.expectEqual(@as(u8, 12), bad_base.exit_code());

    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    try write_json(&aw.writer, &bad_base);
    try testing.expect(std.mem.indexOf(u8, aw.written(), "\"baseline_failed\"") != null);
    aw.clearRetainingCapacity();
    try write_text(&aw.writer, &bad_base);
    try testing.expect(std.mem.indexOf(u8, aw.written(), "aborted") != null);
}

test "mutate kills SF->WF weakening and supports multi-module EXTENDS" {
    const gpa = testing.allocator;
    const io = testing.io;
    const sf_tla =
        \\---- MODULE MutSF ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Flip == x \in {0, 1} /\ x' = 1 - x
        \\Finish == x = 1 /\ x' = 2
        \\Next == Flip \/ Finish
        \\Spec == Init /\ [][Next]_x /\ WF_x(Flip) /\ SF_x(Finish)
        \\Done == <>(x = 2)
        \\====
    ;
    const sf_cfg = "SPECIFICATION Spec\nPROPERTY Done\nCHECK_DEADLOCK FALSE\n";
    var sf_res = try run_buffers(gpa, io, sf_tla, sf_cfg, .{ .max_mutants = 64 });
    defer sf_res.deinit(gpa);
    try testing.expectEqual(MutateStatus.ok, sf_res.status);
    var saw_sf_kill = false;
    for (sf_res.reports.items) |r| {
        if (r.site.kind == .fairness_weaken and r.outcome == .killed) saw_sf_kill = true;
    }
    try testing.expect(saw_sf_kill);

    var tmp = test_support.TmpIo.init(gpa);
    defer tmp.deinit();
    try tmp.write_file("Helper.tla",
        \\---- MODULE Helper ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Step == x < 2 /\ x' = x + 1
        \\Reset == x = 2 /\ x' = 0
        \\Next == Step \/ Reset
        \\====
    );
    try tmp.write_file("Root.tla",
        \\---- MODULE Root ----
        \\EXTENDS Helper
        \\Safe == x \in 0..2
        \\====
    );
    try tmp.write_file("Root.cfg", "INIT Init\nNEXT Next\nINVARIANT Safe\nCHECK_DEADLOCK FALSE\n");
    const path = try tmp.join(gpa, "Root.tla");
    defer gpa.free(path);
    var mm_res = try run_file(gpa, io, path, null, .{ .max_mutants = 24 });
    defer mm_res.deinit(gpa);
    try testing.expectEqual(MutateStatus.ok, mm_res.status);
    try testing.expect(mm_res.killed > 0);
}

test "mutate CLI runs end-to-end on temp files without leaks" {
    const gpa = testing.allocator;
    var tmp = test_support.TmpIo.init(gpa);
    defer tmp.deinit();
    const io = tmp.io();
    try tmp.write_file("M.tla",
        \\---- MODULE M ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == (x < 2 /\ x' = x + 1) \/ (x = 2 /\ x' = 0)
        \\Inv == x \in 0..2
        \\====
    );
    try tmp.write_file("M.cfg", "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n");
    const path = try tmp.join(gpa, "M.tla");
    defer gpa.free(path);
    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    const args = &.{ "--max-mutants", "20", "-json", path };
    const code = try run_cli(gpa, io, 2, &.{}, args, &aw.writer);
    try testing.expectEqual(@as(u8, 0), code);
    try testing.expect(std.mem.indexOf(u8, aw.written(), "\"score_pct\":") != null);
}

test "mutate counts errored and timed_out mutants in denominator and distinguishes deadlock kills" {
    const gpa = testing.allocator;
    const io = testing.io;

    // 1. Errored mutants (out-of-bounds sequence index on mutation) must reduce score below 100%.
    const err_tla =
        \\---- MODULE MutErr ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLE idx
        \\SeqVals == <<10, 20>>
        \\Init == idx = 1
        \\Next == (idx = 1 /\ idx' = idx + 1) \/ (idx = 2 /\ idx' = 1)
        \\Inv == SeqVals[idx] > 0 /\ idx \in 1..2
        \\====
    ;
    const err_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var err_res = try run_buffers(gpa, io, err_tla, err_cfg, .{
        .max_mutants = 64,
        .min_score = 100.0,
    });
    defer err_res.deinit(gpa);
    try testing.expect(err_res.errored > 0);
    try testing.expectEqual(
        err_res.total_tested(),
        err_res.killed + err_res.survived + err_res.errored + err_res.timed_out,
    );
    try testing.expect(err_res.score_pct < 100.0);
    try testing.expectEqual(MutateStatus.below_threshold, err_res.status);
    try testing.expectEqual(exit_gate_failed, err_res.exit_code());

    // 2. Timed-out mutants (and all-errored/timed-out cases) never inflate score to 100%.
    var synthetic: MutateResult = .{
        .killed = 2,
        .killed_oracle = 2,
        .errored = 1,
        .timed_out = 1,
        .equivalent_or_error = 1,
        .skipped_timeout = 1,
        .min_score = 80.0,
    };
    try synthetic.reports.appendNTimes(gpa, .{
        .site = .{
            .id = 0,
            .kind = .relational_flip,
            .module_index = 0,
            .file_name = &.{},
            .def_name = &.{},
            .line = 1,
            .col = 1,
            .byte_start = 0,
            .byte_end = 0,
            .replacement = &.{},
            .before_snippet = &.{},
            .after_snippet = &.{},
        },
        .outcome = .killed,
    }, 4);
    defer synthetic.deinit(gpa);
    try finalize_score(gpa, &synthetic, 10);
    try testing.expectEqual(@as(u32, 4), synthetic.total_tested());
    try testing.expectApproxEqAbs(@as(f64, 50.0), synthetic.score_pct, 0.01);
    try testing.expectEqual(MutateStatus.below_threshold, synthetic.status);

    var all_bad: MutateResult = .{
        .errored = 2,
        .timed_out = 1,
        .equivalent_or_error = 2,
        .skipped_timeout = 1,
    };
    defer all_bad.deinit(gpa);
    try finalize_score(gpa, &all_bad, 10);
    try testing.expectEqual(MutateStatus.inconclusive, all_bad.status);
    try testing.expectEqual(exit_gate_failed, all_bad.exit_code());

    // 3. Deadlock kills are tracked separately from oracle kills in counts and output.
    const dl_tla =
        \\---- MODULE MutDeadlock ----
        \\VARIABLE x
        \\Init == x = 0
        \\Step == x = 0 /\ x' = 1
        \\Back == x = 1 /\ x' = 0
        \\Next == Step \/ Back
        \\TrueInv == x = x
        \\====
    ;
    const dl_cfg = "INIT Init\nNEXT Next\nINVARIANT TrueInv\nCHECK_DEADLOCK TRUE\n";
    var dl_res = try run_buffers(gpa, io, dl_tla, dl_cfg, .{ .max_mutants = 32 });
    defer dl_res.deinit(gpa);
    try testing.expect(dl_res.killed_deadlock > 0);
    try testing.expectEqual(@as(u32, 0), dl_res.killed_oracle);
    try testing.expectApproxEqAbs(@as(f64, 0.0), dl_res.oracle_score_pct, 0.01);

    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    try write_text(&aw.writer, &dl_res);
    try testing.expect(std.mem.indexOf(u8, aw.written(), "deadlock=") != null);
    try testing.expect(std.mem.indexOf(u8, aw.written(), "Oracle-only score:") != null);
    aw.clearRetainingCapacity();
    try write_json(&aw.writer, &dl_res);
    try testing.expect(std.mem.indexOf(u8, aw.written(), "\"killed_deadlock\":") != null);
    try testing.expect(std.mem.indexOf(u8, aw.written(), "\"killed_oracle\":0") != null);

    // 4. --oracle-only rejects deadlock-only kills under --min-score.
    var oo_res = try run_buffers(gpa, io, dl_tla, dl_cfg, .{
        .max_mutants = 32,
        .min_score = 50.0,
        .oracle_only = true,
    });
    defer oo_res.deinit(gpa);
    try testing.expect(oo_res.killed_deadlock > 0);
    try testing.expectEqual(@as(u32, 0), oo_res.killed_oracle);
    try testing.expectEqual(MutateStatus.below_threshold, oo_res.status);
    try testing.expectEqual(exit_gate_failed, oo_res.exit_code());

    // 5. Boolean/relational operator mutation sites report exact operator (line, col).
    const pos_tla =
        \\---- MODULE PosCol ----
        \\VARIABLE x
        \\Init == x = 0
        \\Next == (x = 0   /\ x = 0) /\ x' = 1
        \\Inv == x \in {0, 1}
        \\====
    ;
    const pos_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var pos_res = try run_buffers(gpa, io, pos_tla, pos_cfg, .{ .max_mutants = 32 });
    defer pos_res.deinit(gpa);
    var saw_bool = false;
    for (pos_res.reports.items) |*r| {
        if (r.site.kind == .boolean_flip) {
            saw_bool = true;
            try testing.expectEqual(@as(u32, 4), r.site.line);
            try testing.expectEqual(@as(u32, 18), r.site.col);
        }
    }
    try testing.expect(saw_bool);
}
