//! Disk-backed liveness (`DiskRowStore`) parity tests: sequential atom bitsets,
//! windowed action bitsets, UFSCC, symmetry, eval-error fallback, and `-workers 1/4`.
const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const testing = std.testing;
const pipeline = @import("pipeline.zig");
const test_support = @import("test_support.zig");
const types = @import("types.zig");

const check_buffers = pipeline.check_buffers;

const ParitySnap = struct {
    status: types.CheckStatus,
    distinct: u64,
    generated: u64,
    depth: u32,
    loop_to: ?i64,

    fn of(r: *const types.CheckResult) ParitySnap {
        assert(r.distinct <= r.generated);
        assert(r.depth <= std.math.maxInt(u32));
        return .{
            .status = r.status,
            .distinct = r.distinct,
            .generated = r.generated,
            .depth = r.depth,
            .loop_to = r.loop_to,
        };
    }
};

fn expect_disk_parity(
    tla: []const u8,
    cfg: []const u8,
    base_opts: types.CheckOptions,
    workers: u32,
    want_status: types.CheckStatus,
) !void {
    assert(tla.len > 0);
    assert(workers >= 1);
    const gpa = testing.allocator;
    const io = testing.io;

    var ram_opts = base_opts;
    ram_opts.workers = workers;
    var ram = check_buffers(gpa, io, tla, cfg, ram_opts);
    defer ram.deinit(gpa);

    var tio = test_support.TmpIo.init(gpa);
    defer tio.deinit();
    const sdir = try tio.join(gpa, "disk_live_store");
    defer gpa.free(sdir);

    var disk_opts = base_opts;
    disk_opts.workers = workers;
    disk_opts.store_dir = sdir;
    disk_opts.fp_mem_mib = 1;
    var disk = check_buffers(gpa, io, tla, cfg, disk_opts);
    defer disk.deinit(gpa);

    try testing.expectEqual(want_status, ram.status);
    try testing.expectEqual(ParitySnap.of(&ram), ParitySnap.of(&disk));
    if (ram.violated_name) |rn| {
        try testing.expectEqualStrings(rn, disk.violated_name.?);
    } else {
        try testing.expect(disk.violated_name == null);
    }
    if (ram.status != .ok and workers == 1) {
        if (ram.trace_text) |rt| {
            try testing.expectEqualStrings(rt, disk.trace_text.?);
        } else {
            try testing.expect(disk.trace_text == null);
        }
    }
}

test "disk liveness: DiskLive ok, lasso violation, safety property, and exact_keys (w1 & w4)" {
    if (comptime builtin.target.os.tag == .freestanding) return;
    const tla =
        \\---- MODULE DiskLive ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\vars == <<x, y>>
        \\Init == x = 0 /\ y = 0
        \\Inc == x < 3 /\ x' = x + 1 /\ y' = (y + 1) % 2
        \\Reset == x = 3 /\ x' = 0 /\ y' = y
        \\Stutter == x = 1 /\ x' = 1 /\ y' = y
        \\Next == Inc \/ Reset \/ Stutter
        \\SpecFair == Init /\ [][Next]_vars /\ WF_vars(Inc) /\ WF_vars(Reset)
        \\SpecNoFair == Init /\ [][Next]_vars
        \\LiveProp == []<>(x = 3)
        \\SafeProp == [][x' # 2]_vars
        \\====
    ;
    const cfg_ok = "SPECIFICATION SpecFair\nPROPERTY LiveProp\nCHECK_DEADLOCK FALSE\n";
    const cfg_bad = "SPECIFICATION SpecNoFair\nPROPERTY LiveProp\nCHECK_DEADLOCK FALSE\n";
    const cfg_safe = "SPECIFICATION SpecFair\nPROPERTY SafeProp\nCHECK_DEADLOCK FALSE\n";

    try expect_disk_parity(tla, cfg_ok, .{ .tier_mode = .force_general }, 1, .ok);
    try expect_disk_parity(tla, cfg_ok, .{ .tier_mode = .force_general }, 4, .ok);
    try expect_disk_parity(tla, cfg_bad, .{ .tier_mode = .force_general }, 1, .property);
    try expect_disk_parity(tla, cfg_bad, .{ .tier_mode = .force_general }, 4, .property);
    try expect_disk_parity(tla, cfg_safe, .{ .tier_mode = .force_general }, 1, .action_property);
    try expect_disk_parity(tla, cfg_ok, .{
        .tier_mode = .force_general,
        .exact_keys = true,
        .force_zero_fp = true,
    }, 1, .ok);
}

test "disk liveness: multi-WF/SF + action properties (>= 3 PEMs, windowed action bits + UFSCC)" {
    if (comptime builtin.target.os.tag == .freestanding) return;
    // 3 processes with 3 WF + 1 SF + 1 action property => >= 4 PEMs, exercises both
    // build_disk_atom_bits and windowed build_disk_action_bits + UFSCC on w1 and w4.
    const tla =
        \\---- MODULE DiskMultiPem ----
        \\EXTENDS Naturals
        \\VARIABLES p
        \\Procs == 1..3
        \\Init == p = [i \in Procs |-> 0]
        \\Step(i) == p' = [p EXCEPT ![i] = (@ + 1) % 3]
        \\Next == \E i \in Procs : Step(i)
        \\SpecFair == Init /\ [][Next]_p
        \\  /\ \A i \in Procs : WF_p(Step(i))
        \\  /\ SF_p(Step(1))
        \\SpecWeak == Init /\ [][Next]_p /\ WF_p(Step(1)) /\ WF_p(Step(2))
        \\AllHitTwo == \A i \in Procs : []<>(p[i] = 2)
        \\StepAct == \A i \in Procs : []<><<Step(i)>>_p
        \\====
    ;
    const cfg_ok =
        "SPECIFICATION SpecFair\nPROPERTY AllHitTwo\nPROPERTY StepAct\nCHECK_DEADLOCK FALSE\n";
    const cfg_bad =
        "SPECIFICATION SpecWeak\nPROPERTY AllHitTwo\nPROPERTY StepAct\nCHECK_DEADLOCK FALSE\n";

    try expect_disk_parity(tla, cfg_ok, .{ .tier_mode = .force_general }, 1, .ok);
    try expect_disk_parity(tla, cfg_ok, .{ .tier_mode = .force_general }, 4, .ok);
    try expect_disk_parity(tla, cfg_bad, .{ .tier_mode = .force_general }, 1, .property);
    try expect_disk_parity(tla, cfg_bad, .{ .tier_mode = .force_general }, 4, .property);
}

test "disk liveness: symmetry sym_succ_rows action stream and eval-error fallback parity" {
    if (comptime builtin.target.os.tag == .freestanding) return;
    const sym_tla =
        \\---- MODULE DiskSymLive ----
        \\EXTENDS Naturals, FiniteSets, TLC
        \\CONSTANT Procs
        \\VARIABLE owner
        \\Sym == Permutations(Procs)
        \\Init == owner \in Procs
        \\Pass == \E q \in Procs : q # owner /\ owner' = q
        \\Next == Pass
        \\Spec == Init /\ [][Next]_owner /\ WF_owner(Pass)
        \\AlwaysPass == []<><<Pass>>_owner
        \\====
    ;
    const sym_cfg =
        \\CONSTANT Procs = {p1, p2, p3}
        \\SYMMETRY Sym
        \\SPECIFICATION Spec
        \\PROPERTY AlwaysPass
        \\CHECK_DEADLOCK FALSE
    ;
    try expect_disk_parity(sym_tla, sym_cfg, .{ .tier_mode = .force_general }, 1, .ok);
    try expect_disk_parity(sym_tla, sym_cfg, .{ .tier_mode = .force_general }, 4, .ok);

    // Eval error inside a state predicate that is never needed on the valid branch:
    // bitset prepass marks the failing word incomplete so liveness.Checker handles it cleanly.
    const err_tla =
        \\---- MODULE DiskEvalFallback ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLE s
        \\Init == s = <<>>
        \\Next == (Len(s) = 0 /\ s' = <<1>>) \/ (Len(s) = 1 /\ s' = <<1>>)
        \\Spec == Init /\ [][Next]_s /\ WF_s(Next)
        \\SafeHead == <>(Len(s) = 1 /\ Head(s) = 1)
        \\====
    ;
    const err_cfg = "SPECIFICATION Spec\nPROPERTY SafeHead\nCHECK_DEADLOCK FALSE\n";
    try expect_disk_parity(err_tla, err_cfg, .{ .tier_mode = .force_general }, 1, .ok);
    try expect_disk_parity(err_tla, err_cfg, .{ .tier_mode = .force_general }, 4, .ok);
}
