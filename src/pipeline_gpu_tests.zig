//! End-to-end `pipeline` parity tests extracted from `gpu_lower.zig` and `gpu_sim.zig`
//! so `test-gpu` and `test-jit` stay decoupled from `pipeline.zig`.

const std = @import("std");
const assert = std.debug.assert;
const gpu_ir = @import("gpu_ir.zig");
const gpu_lower = @import("gpu_lower.zig");
const gpu_sim = @import("gpu_sim.zig");
const pipeline = @import("pipeline.zig");
const types = @import("types.zig");

fn expect_file_parity(spec_path: []const u8, exact_generated: bool) !void {
    assert(spec_path.len > 0);
    assert(std.mem.endsWith(u8, spec_path, ".tla"));
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;
    std.Io.Dir.cwd().access(io, spec_path, .{}) catch return error.SkipZigTest;

    var ref = pipeline.check_file(gpa, io, spec_path, null, .{ .tier_mode = .force_general });
    defer ref.deinit(gpa);

    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_file(gpa, io, spec_path, null, &.{});
    defer loaded.deinit(gpa);
    var diag: gpu_ir.LowerDiag = .{};
    var prog = try gpu_ir.lower_env(gpa, &loaded.env, .{}, &diag);
    defer prog.deinit(gpa);

    // Dense bitmap (when eligible) and forced hash table must both match the CPU oracle.
    for ([_]gpu_sim.VisitedPref{ .auto, .hash }) |pref| {
        const sim = try gpu_sim.run_sim(gpa, &prog, .{ .visited_mode = pref });
        try testing.expectEqual(ref.status, sim.status);
        try testing.expectEqual(ref.distinct, sim.distinct);
        if (exact_generated) {
            try testing.expectEqual(ref.generated, sim.generated);
        } else {
            try testing.expect(sim.generated >= sim.distinct and sim.generated <= ref.generated);
        }
        try testing.expectEqual(ref.depth, sim.depth);
        try testing.expectEqual(ref.init_distinct, sim.init_distinct);
        try testing.expectEqual(ref.init_generated, sim.init_generated);
    }
}

test "gpu_sim: 100% parity with pipeline on TCommit, TwoPhase, Pipeline36, Queue, GameOfLife" {
    try expect_file_parity("examples/tlaplus-examples/transaction_commit/TCommit.tla", true);
    try expect_file_parity("examples/tlaplus-examples/transaction_commit/TwoPhase.tla", true);
    try expect_file_parity("examples/fast-suite/Pipeline36/Pipeline36.tla", true);
    try expect_file_parity("examples/fast-suite/Queue/Queue.tla", true);
    try expect_file_parity("examples/fast-suite/GameOfLife/GameOfLife.tla", true);
}

test "gpu_sim: 100% parity with pipeline on MCVoting, Philosophers, Commit" {
    // MCVoting has a pure-guard existential (`\E Q \in Quorum : ShowsSafeAt(...)`) which the GPU
    // kernel short-circuits (same 6,752 distinct states & depth, fewer duplicate transitions).
    try expect_file_parity(
        "examples/tlaplus-examples/PaxosHowToWinATuringAward/MCVoting.tla",
        false,
    );
    try expect_file_parity("examples/fast-suite/Philosophers/Philosophers.tla", true);
    try expect_file_parity("examples/fast-suite/Commit/Commit.tla", true);
}

test "gpu_sim: DieHard invariant violation and deadlock parity with pipeline" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;

    const diehard_tla =
        \\---- MODULE DieHard ----
        \\EXTENDS Naturals
        \\VARIABLES small, big
        \\TypeOK == small \in 0..3 /\ big \in 0..5
        \\Init == small = 0 /\ big = 0
        \\FillSmall == small' = 3 /\ big' = big
        \\FillBig == big' = 5 /\ small' = small
        \\EmptySmall == small' = 0 /\ big' = big
        \\EmptyBig == big' = 0 /\ small' = small
        \\SmallToBig ==
        \\    IF big + small <= 5
        \\    THEN /\ big' = big + small /\ small' = 0
        \\    ELSE /\ big' = 5 /\ small' = small - (5 - big)
        \\BigToSmall ==
        \\    IF small + big <= 3
        \\    THEN /\ small' = small + big /\ big' = 0
        \\    ELSE /\ small' = 3 /\ big' = big - (3 - small)
        \\Next == FillSmall \/ FillBig \/ EmptySmall \/ EmptyBig \/ SmallToBig \/ BigToSmall
        \\NotSolved == big /= 4
        \\====
    ;
    const diehard_cfg = "INIT Init\nNEXT Next\nINVARIANTS TypeOK NotSolved\n";
    var ref_dh = pipeline.check_buffers(gpa, io, diehard_tla, diehard_cfg, .{});
    defer ref_dh.deinit(gpa);
    var loaded_dh: gpu_ir.LoadedEnv = undefined;
    try loaded_dh.load_buffers(gpa, io, diehard_tla, diehard_cfg);
    defer loaded_dh.deinit(gpa);
    var diag: gpu_ir.LowerDiag = .{};
    var prog_dh = try gpu_ir.lower_env(gpa, &loaded_dh.env, .{}, &diag);
    defer prog_dh.deinit(gpa);
    const dh_mode = gpu_ir.select_visited_mode(&prog_dh, false);
    try testing.expectEqual(gpu_ir.VisitedMode.dense_bitmap, dh_mode);
    const kind_dh = prog_dh.word_kind;
    const sim_dense = try gpu_sim.run_sim(gpa, &prog_dh, .{});
    for ([_]gpu_sim.VisitedPref{ .auto, .hash }) |pref| {
        const sim_dh = try gpu_sim.run_sim(gpa, &prog_dh, .{ .visited_mode = pref });
        try testing.expectEqual(types.CheckStatus.invariant, ref_dh.status);
        try testing.expectEqual(ref_dh.status, sim_dh.status);
        try testing.expectEqual(gpu_sim.GpuViolationKind.invariant, sim_dh.violation);
        try testing.expect(sim_dh.violation_state != null);
        try testing.expect(sim_dh.violation_parent != null);
        try testing.expectEqualStrings("NotSolved", sim_dh.violated_name.?);
        // Same deterministic BFS order => bit-identical counterexample in both modes.
        const st_a = sim_dense.violation_state.?;
        const par_a = sim_dense.violation_parent.?;
        try testing.expect(gpu_ir.word_eql(kind_dh, st_a, sim_dh.violation_state.?));
        try testing.expect(gpu_ir.word_eql(kind_dh, par_a, sim_dh.violation_parent.?));
        try testing.expectEqual(sim_dense.distinct, sim_dh.distinct);
        try testing.expectEqual(sim_dense.depth, sim_dh.depth);
    }

    const dl_tla =
        \\---- MODULE DeadlockSpec ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\TypeOK == x \in 0..3
        \\Init == x = 0
        \\Next == x < 3 /\ x' = x + 1
        \\====
    ;
    const dl_cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    var ref_dl = pipeline.check_buffers(gpa, io, dl_tla, dl_cfg, .{});
    defer ref_dl.deinit(gpa);
    var loaded_dl: gpu_ir.LoadedEnv = undefined;
    try loaded_dl.load_buffers(gpa, io, dl_tla, dl_cfg);
    defer loaded_dl.deinit(gpa);
    var prog_dl = try gpu_ir.lower_env(gpa, &loaded_dl.env, .{}, &diag);
    defer prog_dl.deinit(gpa);
    for ([_]gpu_sim.VisitedPref{ .auto, .hash }) |pref| {
        const sim_dl = try gpu_sim.run_sim(gpa, &prog_dl, .{ .visited_mode = pref });
        try testing.expectEqual(types.CheckStatus.deadlock, ref_dl.status);
        try testing.expectEqual(ref_dl.status, sim_dl.status);
        try testing.expectEqual(gpu_sim.GpuViolationKind.deadlock, sim_dl.violation);
        try testing.expectEqual(@as(u64, 4), sim_dl.distinct);
    }
}

test "gpu_lower: forall guard short-circuits without multiplying inner disjuncts" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;
    const tla =
        \\---- MODULE ForallShortCircuit ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Next == (\A k \in 0..1 : (k = 0 \/ 1 \div k = 1)) /\ x' = (x + 1) % 3
        \\TypeOK == x \in 0..2
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, io, tla, cfg);
    defer loaded.deinit(gpa);
    var diag: gpu_ir.LowerDiag = .{};
    var prog = try gpu_lower.try_lower_extended(gpa, &loaded.env, .{}, &diag);
    defer prog.deinit(gpa);
    try testing.expect(prog.exact_generated);
    const res = try gpu_sim.run_sim(gpa, &prog, .{});
    try testing.expectEqual(gpu_sim.GpuViolationKind.none, res.violation);
    try testing.expectEqual(@as(u64, 3), res.distinct);
    try testing.expectEqual(@as(u64, 4), res.generated);

    var gen = pipeline.check_buffers(gpa, io, tla, cfg, .{
        .workers = 1,
        .tier_mode = .force_general,
    });
    defer gen.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, gen.status);
    try testing.expectEqual(gen.distinct, res.distinct);
    try testing.expectEqual(gen.generated, res.generated);
}

test "gpu_lower: non-int in DOMAIN seq bails on non-empty and returns FALSE on empty" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";

    const tla_nonempty =
        \\---- MODULE NonIntDomNonEmpty ----
        \\EXTENDS Integers, Sequences
        \\VARIABLES q, b
        \\Init == q = <<1>> /\ b = FALSE
        \\Next == b' = ("a" \in DOMAIN q) /\ q' = q
        \\TypeOK == q \in Seq(1..2) /\ Len(q) <= 1 /\ b \in BOOLEAN
        \\====
    ;
    var loaded1: gpu_ir.LoadedEnv = undefined;
    try loaded1.load_buffers(gpa, io, tla_nonempty, cfg);
    defer loaded1.deinit(gpa);
    var diag1: gpu_ir.LowerDiag = .{};
    var prog1 = try gpu_lower.try_lower_extended(gpa, &loaded1.env, .{}, &diag1);
    defer prog1.deinit(gpa);
    const res1 = try gpu_sim.run_sim(gpa, &prog1, .{});
    try testing.expectEqual(gpu_sim.GpuViolationKind.runtime_bail, res1.violation);
    var gen1 = pipeline.check_buffers(gpa, io, tla_nonempty, cfg, .{
        .workers = 1,
        .tier_mode = .force_general,
    });
    defer gen1.deinit(gpa);
    var auto1 = pipeline.check_buffers(gpa, io, tla_nonempty, cfg, .{
        .workers = 1,
        .tier_mode = .auto,
    });
    defer auto1.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.runtime_error, gen1.status);
    try testing.expectEqual(types.CheckStatus.runtime_error, auto1.status);
    try testing.expectEqual(@as(u8, 75), gen1.exit_code());
    try testing.expectEqual(@as(u8, 75), auto1.exit_code());

    const tla_empty =
        \\---- MODULE NonIntDomEmpty ----
        \\EXTENDS Integers, Sequences
        \\VARIABLES q, b
        \\Init == q = <<>> /\ b = FALSE
        \\Next == b' = ("a" \in DOMAIN q) /\ q' = q
        \\TypeOK == q \in Seq(1..2) /\ Len(q) <= 1 /\ b \in BOOLEAN
        \\====
    ;
    var loaded2: gpu_ir.LoadedEnv = undefined;
    try loaded2.load_buffers(gpa, io, tla_empty, cfg);
    defer loaded2.deinit(gpa);
    var diag2: gpu_ir.LowerDiag = .{};
    var prog2 = try gpu_lower.try_lower_extended(gpa, &loaded2.env, .{}, &diag2);
    defer prog2.deinit(gpa);
    const res2 = try gpu_sim.run_sim(gpa, &prog2, .{});
    try testing.expectEqual(gpu_sim.GpuViolationKind.none, res2.violation);
    try testing.expectEqual(@as(u64, 1), res2.distinct);
    try testing.expectEqual(@as(u64, 2), res2.generated);

    var gen2 = pipeline.check_buffers(gpa, io, tla_empty, cfg, .{
        .workers = 1,
        .tier_mode = .force_general,
    });
    defer gen2.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, gen2.status);
    try testing.expectEqual(gen2.distinct, res2.distinct);
    try testing.expectEqual(gen2.generated, res2.generated);
}

test "gpu_lower: seq EXCEPT guards value evaluation with 1 <= idx <= Len(seq)" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;
    const tla =
        \\---- MODULE SeqExceptOob ----
        \\EXTENDS Integers, Sequences
        \\VARIABLES q, x
        \\Init == q = <<1>> /\ x = 0
        \\Next ==
        \\  \/ (x = 0 /\ q' = [q EXCEPT ![0] = 1 \div 0] /\ x' = 1)
        \\  \/ (x = 1 /\ q' = [q EXCEPT ![2] = 1 \div 0] /\ x' = 2)
        \\  \/ (x = 2 /\ q' = [q EXCEPT ![1] = 2] /\ x' = 0)
        \\TypeOK == q \in Seq(1..2) /\ Len(q) <= 2 /\ x \in 0..2
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, io, tla, cfg);
    defer loaded.deinit(gpa);
    var diag: gpu_ir.LowerDiag = .{};
    var prog = try gpu_lower.try_lower_extended(gpa, &loaded.env, .{}, &diag);
    defer prog.deinit(gpa);
    try testing.expectEqual(@as(usize, 1), prog.sequences.len);
    const res = try gpu_sim.run_sim(gpa, &prog, .{});
    try testing.expectEqual(gpu_sim.GpuViolationKind.none, res.violation);

    var gen = pipeline.check_buffers(gpa, io, tla, cfg, .{
        .workers = 1,
        .tier_mode = .force_general,
    });
    defer gen.deinit(gpa);
    var auto = pipeline.check_buffers(gpa, io, tla, cfg, .{ .workers = 1, .tier_mode = .auto });
    defer auto.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, gen.status);
    try testing.expectEqual(types.CheckStatus.ok, auto.status);
    try testing.expectEqual(gen.distinct, res.distinct);
    try testing.expectEqual(gen.generated, res.generated);
    try testing.expectEqual(gen.distinct, auto.distinct);
    try testing.expectEqual(gen.generated, auto.generated);
}
