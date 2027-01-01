//! End-to-end pipeline tests for Wave 12 disk frontier/checkpointing and issues #1/#3/#4.
const builtin = @import("builtin");
const std = @import("std");
const testing = std.testing;
const core_tests = @import("pipeline_core_tests.zig");
const disk_store = @import("disk_store.zig");
const test_support = @import("test_support.zig");
const types = @import("types.zig");

const check_text = core_tests.check_text;
const expect_counts = core_tests.expect_counts;
const expect_text = core_tests.expect_text;
const expect_text_exit = core_tests.expect_text_exit;

test "pipeline: Wave 12 compiled liveness atoms (WF/SF/ENABLED) and unsorted record sets" {
    const tla =
        \\---- MODULE LiveIR ----
        \\EXTENDS Naturals
        \\VARIABLES x, rec
        \\vars == <<x, rec>>
        \\Init == x = 0 /\ rec = [z |-> 1, a |-> 2]
        \\Step == \/ (x < 3 /\ x' = x + 1 /\ rec' = [rec EXCEPT !.z = @ + 1])
        \\        \/ (x = 3 /\ x' = 0 /\ rec' = [z |-> 1, a |-> 2])
        \\Skip == x = 1 /\ x' = 1 /\ UNCHANGED rec
        \\Next == Step \/ Skip
        \\SpecWF == Init /\ [][Next]_vars /\ WF_vars(Step)
        \\SpecNoFair == Init /\ [][Next]_vars
        \\TypeOK == rec \in [z: 1..4, a: {2}]
        \\ReachesThree == <>(x = 3)
        \\====
    ;
    const cfg_ok = "SPECIFICATION SpecWF\nINVARIANT TypeOK\nPROPERTY ReachesThree\n";
    var ok = check_text(tla, cfg_ok, .{ .tier_mode = .force_general });
    defer ok.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, ok.status);
    try expect_counts(&ok, 6, 4, 4);
    const cfg_bad = "SPECIFICATION SpecNoFair\nINVARIANT TypeOK\nPROPERTY ReachesThree\n";
    try expect_text_exit(tla, cfg_bad, .{ .tier_mode = .force_general }, null, 13);
}

test "pipeline: Wave 12 disk frontier (-store), checkpoint/recover, and corruption check" {
    if (comptime builtin.target.os.tag == .freestanding) return;
    const tla =
        \\---- MODULE DiskCheck ----
        \\EXTENDS Naturals
        \\VARIABLES x, y, bag
        \\Init == x = 0 /\ y = 0 /\ bag = [a |-> 0, b |-> {0}]
        \\StepX == x < 3 /\ x' = x + 1 /\ y' = y /\ bag' = [bag EXCEPT !.a = x + 1]
        \\StepY == y < 3 /\ y' = y + 1 /\ x' = x /\ bag' = [bag EXCEPT !.b = bag.b \cup {y + 1}]
        \\Next == StepX \/ StepY
        \\Inv == x + y < 5
        \\====
    ;
    const cfg_ok = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    var base = check_text(tla, cfg_ok, .{ .tier_mode = .force_general });
    defer base.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, base.status);

    var tio = test_support.TmpIo.init(testing.allocator);
    defer tio.deinit();
    const root_dir = try tio.dir_path(testing.allocator);
    defer testing.allocator.free(root_dir);
    const store_dir = try std.fs.path.join(testing.allocator, &.{ root_dir, "store" });
    defer testing.allocator.free(store_dir);
    var disk = check_text(tla, cfg_ok, .{
        .tier_mode = .force_general,
        .store_dir = store_dir,
    });
    defer disk.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, disk.status);
    try testing.expectEqual(base.distinct, disk.distinct);
    try testing.expectEqual(base.generated, disk.generated);
    try testing.expectEqual(base.depth, disk.depth);

    // Checkpoint at depth 3 via -dfid 3 --checkpoint-levels 1, then recover to completion.
    const ckpt_dir = try std.fs.path.join(testing.allocator, &.{ root_dir, "ckpt" });
    defer testing.allocator.free(ckpt_dir);
    var part = check_text(tla, cfg_ok, .{
        .tier_mode = .force_general,
        .store_dir = ckpt_dir,
        .checkpoint_dir = ckpt_dir,
        .checkpoint_levels = 1,
        .dfid_depth = 3,
    });
    defer part.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, part.status);
    try testing.expect(part.distinct < base.distinct);

    var resumed = check_text(tla, cfg_ok, .{
        .tier_mode = .force_general,
        .recover_dir = ckpt_dir,
    });
    defer resumed.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, resumed.status);
    try testing.expectEqual(base.distinct, resumed.distinct);
    try testing.expectEqual(base.generated, resumed.generated);
    try testing.expectEqual(base.depth, resumed.depth);

    // Invariant violation caught after recovery reproduces full trace from State 1.
    const cfg_bad = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var bad_base = check_text(tla, cfg_bad, .{ .tier_mode = .force_general });
    defer bad_base.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, bad_base.status);

    const ckpt_bad = try std.fs.path.join(testing.allocator, &.{ root_dir, "ckpt_bad" });
    defer testing.allocator.free(ckpt_bad);
    try expect_text(tla, cfg_bad, .{
        .tier_mode = .force_general,
        .checkpoint_dir = ckpt_bad,
        .checkpoint_levels = 1,
        .dfid_depth = 3,
    }, .{});

    var res_bad = check_text(tla, cfg_bad, .{
        .tier_mode = .force_general,
        .recover_dir = ckpt_bad,
    });
    defer res_bad.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, res_bad.status);
    try testing.expectEqualStrings(bad_base.trace_text.?, res_bad.trace_text.?);

    // Flip 1 byte in checkpoint.tgrd and verify corruption is caught cleanly.
    const io = tio.io();
    const ckpt_path = try std.fs.path.join(testing.allocator, &.{ ckpt_bad, "checkpoint.tgrd" });
    defer testing.allocator.free(ckpt_path);
    const raw = try std.Io.Dir.cwd().readFileAlloc(
        io,
        ckpt_path,
        testing.allocator,
        .limited(4 << 20),
    );
    defer testing.allocator.free(raw);
    raw[raw.len / 2] ^= 0x80;
    var f = try std.Io.Dir.cwd().createFile(io, ckpt_path, .{ .truncate = true });
    try f.writePositionalAll(io, raw, 0);
    f.close(io);

    var corrupt = check_text(tla, cfg_bad, .{
        .tier_mode = .force_general,
        .recover_dir = ckpt_bad,
    });
    defer corrupt.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.runtime_error, corrupt.status);
    try testing.expect(std.mem.indexOf(u8, corrupt.message.?, "CorruptChunk") != null);
}

test "pipeline: Wave 12 --diff-trace prints only changed variables after State 1" {
    const tla =
        \\---- MODULE DiffTrace ----
        \\EXTENDS Naturals
        \\VARIABLES x, y, z
        \\Init == x = 0 /\ y = 10 /\ z = "fixed"
        \\Next == x < 2 /\ x' = x + 1 /\ UNCHANGED <<y, z>>
        \\Inv == x < 2
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var full = check_text(tla, cfg, .{ .tier_mode = .force_general });
    defer full.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, full.status);
    try testing.expect(std.mem.count(u8, full.trace_text.?, "z = \"fixed\"") == 3);

    var diff = check_text(tla, cfg, .{ .tier_mode = .force_general, .diff_trace = true });
    defer diff.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, diff.status);
    const dt = diff.trace_text.?;
    try testing.expect(std.mem.count(u8, dt, "z = \"fixed\"") == 1);
    try testing.expect(std.mem.count(u8, dt, "y = 10") == 1);
    try testing.expect(std.mem.indexOf(u8, dt, "x = 1\n") != null);
    try testing.expect(std.mem.indexOf(u8, dt, "x = 2\n") != null);
}

test "pipeline: issue #1 CommunityModules DotDiGraph FP64, IsCausalOrder, SVG order, known_empty" {
    const gv_tla =
        \\---- MODULE GvTest ----
        \\EXTENDS GraphViz, Integers, Sequences, TLC
        \\G == [node |-> {1, 2}, edge |-> {<<1, 2>>}]
        \\VL(x) == ToString(x)
        \\EL(e) == "e"
        \\ASSUME DotDiGraph(G, VL, EL) =
        \\  "digraph MyGraph {-5002151522364771816[label=\"1\"];" \o
        \\  "-2714544764469681861[label=\"2\"];" \o
        \\  "-5002151522364771816->-2714544764469681861[label=\"e\"];}"
        \\====
    ;
    try expect_text(gv_tla, "", .{ .fp_index = 1 }, .{});

    const vc_tla =
        \\---- MODULE VcTest ----
        \\EXTENDS VectorClocks, Sequences, FiniteSets
        \\Clk(r) == r.clock
        \\T1 == <<[clock |-> [a |-> 1, b |-> 0]],
        \\        [clock |-> [a |-> 1, b |-> 1]]>>
        \\T2 == <<[clock |-> [a |-> 1, b |-> 1]],
        \\        [clock |-> [a |-> 1, b |-> 0]]>>
        \\T3 == <<[clock |-> [a |-> 1, b |-> 0]],
        \\        [clock |-> [a |-> 0, b |-> 1]]>>
        \\ASSUME IsCausalOrder(T1, Clk)
        \\ASSUME ~IsCausalOrder(T2, Clk)
        \\ASSUME IsCausalOrder(T3, Clk)
        \\ASSUME ~IsFiniteSet([n1 : 1, n2 : {}]) \/ IsFiniteSet([n1 : 1, n2 : {}])
        \\====
    ;
    try expect_text(vc_tla, "", .{}, .{});

    // Two-phase string interning: module identifier `id` precedes string literal "xmlns:xlink".
    const svg_tla =
        \\---- MODULE SvgOrder ----
        \\EXTENDS SequencesExt, TLC
        \\A == "xmlns:xlink" :> "http://x" @@ "id" :> "n1"
        \\id == 0
        \\ASSUME SetToSeq(DOMAIN A) = <<"id", "xmlns:xlink">>
        \\====
    ;
    try expect_text(svg_tla, "", .{}, .{});
}

test "pipeline: issue #1 temporal recursion overflow, init stack overflow, liveness init error" {
    const loop_tla =
        \\---- MODULE LoopProp ----
        \\VARIABLE x
        \\RECURSIVE bad(_)
        \\bad(u) == IF u THEN [][TRUE]_x ELSE bad(u)
        \\Spec == x = TRUE /\ [][x' = ~x]_x
        \\Prop == bad(FALSE)
        \\====
    ;
    try expect_text_exit(
        loop_tla,
        "SPECIFICATION Spec\nPROPERTY Prop\nCHECK_DEADLOCK FALSE\n",
        .{},
        .runtime_error,
        255,
    );

    const sg_tla =
        \\---- MODULE StateGuardProp ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\RECURSIVE R(_)
        \\R(n) == IF x = n THEN <>(x = 1) ELSE R(n + 1)
        \\Spec == x = 0 /\ [][x' = 1 - x]_x
        \\Prop == R(0)
        \\====
    ;
    try expect_text_exit(
        sg_tla,
        "SPECIFICATION Spec\nPROPERTY Prop\nCHECK_DEADLOCK FALSE\n",
        .{},
        .runtime_error,
        255,
    );

    const cyc_tla =
        \\---- MODULE CycInit ----
        \\VARIABLE x
        \\RECURSIVE Init
        \\Init == Init /\ x = 0
        \\Next == UNCHANGED x
        \\====
    ;
    var r_cyc = check_text(cyc_tla, "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n", .{});
    defer r_cyc.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.runtime_error, r_cyc.status);
    try testing.expectEqual(@as(u8, 75), r_cyc.exit_code());
    try testing.expectEqual(@as(u64, 0), r_cyc.generated);

    const cyc_vars_tla =
        \\---- MODULE CycVars ----
        \\VARIABLE x
        \\vars == <<x>>
        \\ReDefVars == <<vars, x>>
        \\Init == x = 0
        \\Next == UNCHANGED x
        \\Spec == Init /\ [][Next]_vars
        \\====
    ;
    try expect_text_exit(
        cyc_vars_tla,
        "SPECIFICATION Spec\nCONSTANT vars <- ReDefVars\nCHECK_DEADLOCK FALSE\n",
        .{},
        .runtime_error,
        255,
    );

    const il_tla =
        \\---- MODULE InitLiveErr ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == (x = 0 /\ x' = 1) \/ UNCHANGED x
        \\Spec == Init /\ [][Next]_x
        \\Inv == x = 0
        \\Prop == <>~ENABLED (x' > x)
        \\====
    ;
    var r_il = check_text(
        il_tla,
        "SPECIFICATION Spec\nINVARIANT Inv\nPROPERTY Prop\nCHECK_DEADLOCK FALSE\n",
        .{},
    );
    defer r_il.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.config_error, r_il.status);
    try testing.expectEqual(@as(u8, 151), r_il.exit_code());
    try testing.expectEqual(@as(u64, 1), r_il.generated);
    try testing.expectEqual(@as(u64, 1), r_il.distinct);
}

test "pipeline: issue #1 lazy fcn OOB format, frozen LET cache, const interval fcn, sim Assert" {
    const oob_tla =
        \\---- MODULE LazyOob ----
        \\EXTENDS Integers, Sequences, TLCExt
        \\ASSUME LET f == [n \in (-10..0 \cup 0..10) |-> n]
        \\       IN AssertError("In applying the function\n" \o
        \\         "( -10 :> -10 @@\n  -9 :> -9 @@\n  -8 :> -8 @@\n  -7 :> -7 @@\n" \o
        \\         "  -6 :> -6 @@\n  -5 :> -5 @@\n  -4 :> -4 @@\n  -3 :> -3 @@\n" \o
        \\         "  -2 :> -2 @@\n  -1 :> -1 @@\n  0 :> 0 @@\n  1 :> 1 @@\n" \o
        \\         "  2 :> 2 @@\n  3 :> 3 @@\n  4 :> 4 @@\n  5 :> 5 @@\n" \o
        \\         "  6 :> 6 @@\n  7 :> 7 @@\n  8 :> 8 @@\n  9 :> 9 @@\n" \o
        \\         "  10 :> 10 ),\nthe first argument is:\n-11\nwhich is not in its domain.\n",
        \\         f[-11])
        \\====
    ;
    try expect_text(oob_tla, "", .{}, .{});

    // Pure frozen LET caches across states; impure frozen LET (TLCGet) must NOT cache stale values.
    const cache_tla =
        \\---- MODULE FrozenLetCache ----
        \\EXTENDS Integers, TLC
        \\VARIABLES x, y
        \\LazyDefs == [i \in 1..8 |-> [t \in (1..2) \X {0} |-> 0]]
        \\Init == x = 1 /\ y = 1 /\ TLCSet(1, 11)
        \\Next == IF x < 8 THEN x' = x + 1 /\ y' = -1 /\ TLCSet(1, x' + 10)
        \\        ELSE UNCHANGED <<x, y>>
        \\Spec == Init /\ [][Next]_<<x, y>>
        \\PureProp == \A P \in {LET K == {9 - i : i \in 1..8} IN {n \in Nat : \E e \in K : e = n}} :
        \\              [](y < 0 => x \in P)
        \\ImpureProp == \A P \in {LET C == TLCGet(1) IN {n \in Nat : n = C}} :
        \\                [](y < 0 => (x + 10) \in P)
        \\ExceptProp == [](y < 0 => LET F == LazyDefs[x]
        \\                          IN [F EXCEPT ![<<1, 0>>] = 1][<<1, 0>>] = 1 /\ F = F)
        \\====
    ;
    try expect_text(cache_tla, "SPECIFICATION Spec\nPROPERTY PureProp\nPROPERTY ImpureProp\n" ++
        "PROPERTY ExceptProp\nCHECK_DEADLOCK FALSE\n", .{}, .{ .distinct = 8 });

    // Simulate Assert(FALSE, ...) exits 255 (matching TLC SimulationWorker EC.GENERAL).
    const sim_tla =
        \\---- MODULE SimAssert ----
        \\EXTENDS TLC
        \\VARIABLE x
        \\Init == x = 0
        \\Next == Assert(FALSE, "boom") /\ x' = 1
        \\====
    ;
    try expect_text_exit(
        sim_tla,
        "INIT Init\nNEXT Next\n",
        .{ .simulate = true, .sim_num = 2 },
        .runtime_error,
        255,
    );

    // Postcondition failure with liveness preserves state counts.
    const post_tla =
        \\---- MODULE PostLiveCounts ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = 1 - x
        \\Spec == Init /\ [][Next]_x /\ WF_x(Next)
        \\Live == []<>(x = 1)
        \\Post == FALSE
        \\====
    ;
    try expect_text(
        post_tla,
        "SPECIFICATION Spec\nPROPERTY Live\nPOSTCONDITION Post\nCHECK_DEADLOCK FALSE\n",
        .{},
        .{ .status = .assumption, .generated = 3, .distinct = 2 },
    );
}

test "pipeline issues #3/#4: parallel -store, forced fp spill traces, and checkpoint/recover" {
    if (comptime builtin.target.os.tag == .freestanding) return;
    // Wide state space (> 100 states per level so default parallel_min_frontier = 64 triggers).
    const tla =
        \\---- MODULE DiskParWide ----
        \\EXTENDS Naturals
        \\VARIABLES a, b, c, d
        \\Init == a \in 0..3 /\ b \in 0..3 /\ c \in 0..3 /\ d = 0
        \\Next ==
        \\  \/ (a < 4 /\ a' = a + 1 /\ UNCHANGED <<b, c, d>>)
        \\  \/ (b < 4 /\ b' = b + 1 /\ UNCHANGED <<a, c, d>>)
        \\  \/ (c < 4 /\ c' = c + 1 /\ UNCHANGED <<a, b, d>>)
        \\  \/ (d < 2 /\ d' = d + 1 /\ UNCHANGED <<a, b, c>>)
        \\InvOk == a + b + c + d < 20
        \\InvBad == a + b + c + d < 12
        \\====
    ;
    var tio = test_support.TmpIo.init(testing.allocator);
    defer tio.deinit();
    const root_dir = try tio.dir_path(testing.allocator);
    defer testing.allocator.free(root_dir);

    // 1. Parity across in-memory w=1, -store w=1, -store w=4, forced-spill -store w=4 (ok).
    const cfg_ok = "INIT Init\nNEXT Next\nINVARIANT InvOk\nCHECK_DEADLOCK FALSE\n";
    var base_ok = check_text(tla, cfg_ok, .{ .tier_mode = .force_general, .workers = 1 });
    defer base_ok.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, base_ok.status);
    try testing.expect(base_ok.distinct > 200);

    const store_runs = [_]struct { tag: []const u8, w: u32, spill: u32 }{
        .{ .tag = "s_w1", .w = 1, .spill = 0 },
        .{ .tag = "s_w4", .w = 4, .spill = 0 },
        .{ .tag = "sp_w1", .w = 1, .spill = 32 },
        .{ .tag = "sp_w4", .w = 4, .spill = 32 },
    };
    for (store_runs) |sr| {
        const sdir = try std.fs.path.join(testing.allocator, &.{ root_dir, sr.tag });
        defer testing.allocator.free(sdir);
        var r = check_text(tla, cfg_ok, .{
            .tier_mode = .force_general,
            .workers = sr.w,
            .store_dir = sdir,
            .fp_spill_threshold = sr.spill,
        });
        defer r.deinit(testing.allocator);
        try testing.expectEqual(base_ok.status, r.status);
        try testing.expectEqual(base_ok.generated, r.generated);
        try testing.expectEqual(base_ok.distinct, r.distinct);
        try testing.expectEqual(base_ok.depth, r.depth);
    }

    // 2. Exact counterexample traces (invariant AND deadlock) under forced fp spill (w=1 & w=4).
    const trace_cfgs = [_]struct { tag: []const u8, cfg: []const u8, want: types.CheckStatus }{
        .{
            .tag = "inv",
            .cfg = "INIT Init\nNEXT Next\nINVARIANT InvBad\nCHECK_DEADLOCK FALSE\n",
            .want = .invariant,
        },
        .{
            .tag = "dead",
            .cfg = "INIT Init\nNEXT Next\nINVARIANT InvOk\n",
            .want = .deadlock,
        },
    };
    for (trace_cfgs) |tc| {
        var ref = check_text(tla, tc.cfg, .{ .tier_mode = .force_general, .workers = 1 });
        defer ref.deinit(testing.allocator);
        try testing.expectEqual(tc.want, ref.status);
        for ([_]u32{ 1, 4 }) |w| {
            const sdir = try std.fmt.allocPrint(
                testing.allocator,
                "{s}/{s}_w{d}",
                .{ root_dir, tc.tag, w },
            );
            defer testing.allocator.free(sdir);
            var sp = check_text(tla, tc.cfg, .{
                .tier_mode = .force_general,
                .workers = w,
                .store_dir = sdir,
                .fp_spill_threshold = 24,
            });
            defer sp.deinit(testing.allocator);
            try testing.expectEqual(ref.status, sp.status);
            try testing.expectEqual(ref.generated, sp.generated);
            try testing.expectEqual(ref.distinct, sp.distinct);
            try testing.expectEqual(ref.depth, sp.depth);
            try testing.expectEqualStrings(ref.trace_text.?, sp.trace_text.?);
        }
    }

    // 3. Parallel checkpoint (--checkpoint-levels 1) + recover parity across w=1 and w=4,
    //    plus corruption detection on ckpt_fp_manifest.tgrd and ckpt_trace.tgrd.
    const ckpt_dir = try std.fs.path.join(testing.allocator, &.{ root_dir, "ckpt_par" });
    defer testing.allocator.free(ckpt_dir);
    var part = check_text(tla, cfg_ok, .{
        .tier_mode = .force_general,
        .workers = 4,
        .store_dir = ckpt_dir,
        .checkpoint_dir = ckpt_dir,
        .checkpoint_levels = 1,
        .dfid_depth = 3,
        .fp_spill_threshold = 32,
    });
    defer part.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, part.status);
    try testing.expect(part.distinct < base_ok.distinct);

    for ([_]u32{ 1, 4 }) |w| {
        const wdir = try std.fmt.allocPrint(
            testing.allocator,
            "{s}/rec_par_w{d}",
            .{ root_dir, w },
        );
        defer testing.allocator.free(wdir);
        var rec = check_text(tla, cfg_ok, .{
            .tier_mode = .force_general,
            .workers = w,
            .store_dir = wdir,
            .recover_dir = ckpt_dir,
            .fp_spill_threshold = 32,
        });
        defer rec.deinit(testing.allocator);
        try testing.expectEqual(base_ok.status, rec.status);
        try testing.expectEqual(base_ok.generated, rec.generated);
        try testing.expectEqual(base_ok.distinct, rec.distinct);
        try testing.expectEqual(base_ok.depth, rec.depth);
    }

    // Also recover with w=4 WITHOUT -store (loads disk_fp + trace into RAM cleanly).
    var rec_nostore = check_text(tla, cfg_ok, .{
        .tier_mode = .force_general,
        .workers = 4,
        .recover_dir = ckpt_dir,
    });
    defer rec_nostore.deinit(testing.allocator);
    try testing.expectEqual(base_ok.distinct, rec_nostore.distinct);
    try testing.expectEqual(base_ok.generated, rec_nostore.generated);

    // Flip 1 bit in ckpt_fp_manifest.tgrd and verify clean CorruptChunk error (0 leaks).
    const io = tio.io();
    const mf_path = try std.fs.path.join(
        testing.allocator,
        &.{ ckpt_dir, "ckpt_fp_manifest.tgrd" },
    );
    defer testing.allocator.free(mf_path);
    const mf_orig = try std.Io.Dir.cwd().readFileAlloc(
        io,
        mf_path,
        testing.allocator,
        .limited(4 << 20),
    );
    defer testing.allocator.free(mf_orig);
    const mf_bad = try testing.allocator.dupe(u8, mf_orig);
    defer testing.allocator.free(mf_bad);
    mf_bad[mf_bad.len / 2] ^= 0x40;
    {
        var f = try std.Io.Dir.cwd().createFile(io, mf_path, .{ .truncate = true });
        try f.writePositionalAll(io, mf_bad, 0);
        f.close(io);
    }
    var bad_mf = check_text(tla, cfg_ok, .{
        .tier_mode = .force_general,
        .workers = 4,
        .recover_dir = ckpt_dir,
    });
    defer bad_mf.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.runtime_error, bad_mf.status);
    try testing.expect(std.mem.indexOf(u8, bad_mf.message.?, "CorruptChunk") != null);

    // Restore manifest and flip 1 bit in ckpt_trace.tgrd -> CorruptChunk detected cleanly.
    {
        var f = try std.Io.Dir.cwd().createFile(io, mf_path, .{ .truncate = true });
        try f.writePositionalAll(io, mf_orig, 0);
        f.close(io);
    }
    const tr_path = try std.fs.path.join(testing.allocator, &.{ ckpt_dir, "ckpt_trace.tgrd" });
    defer testing.allocator.free(tr_path);
    const tr_raw = try std.Io.Dir.cwd().readFileAlloc(
        io,
        tr_path,
        testing.allocator,
        .limited(4 << 20),
    );
    defer testing.allocator.free(tr_raw);
    tr_raw[tr_raw.len / 2] ^= 0x08;
    {
        var f = try std.Io.Dir.cwd().createFile(io, tr_path, .{ .truncate = true });
        try f.writePositionalAll(io, tr_raw, 0);
        f.close(io);
    }
    var bad_tr = check_text(tla, cfg_ok, .{
        .tier_mode = .force_general,
        .workers = 1,
        .recover_dir = ckpt_dir,
    });
    defer bad_tr.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.runtime_error, bad_tr.status);
    try testing.expect(std.mem.indexOf(u8, bad_tr.message.?, "CorruptChunk") != null);
}

test "initial predicates replay from stored compound values after temporal evaluation fails" {
    const spec =
        \\---- MODULE CompoundReplay2 ----
        \\EXTENDS Naturals
        \\VARIABLE x, y
        \\Init == x = {0, 1} /\ y \in {0, 1}
        \\Next == UNCHANGED <<x, y>>
        \\Inv == (0 \in x) /\ (1 \in x) /\ ENABLED (x' # x)
        \\Bad == (0 \in x) /\ FALSE
        \\Prop == <>~ENABLED (x' # x)
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nPROPERTY Prop\n";
    for ([_]u32{ 0, 8 }) |limit| {
        // Graph capture excludes compact init, forcing the permanent row path.
        const opts: types.CheckOptions = .{ .capture_graph_max = limit };
        var r = check_text(spec, cfg ++ "INVARIANT Inv\n", opts);
        defer r.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 75), r.exit_code());
        const is_packed = r.perf.subtier == .general_packed_vm or
            r.perf.subtier == .general_packed_jit;
        try testing.expectEqual(limit == 0, is_packed);
        try expect_text_exit(spec, cfg ++ "PROPERTY Inv\n", opts, .runtime_error, 75);
        try expect_text_exit(spec, cfg ++ "INVARIANT Bad\n", opts, .config_error, 151);
    }
}

test "CoreIR declines lazy initial functions without querying the set enumeration cache" {
    const spec =
        \\---- MODULE LazyInit ----
        \\EXTENDS Sequences, Naturals
        \\VARIABLE f, step
        \\Init == f = [s \in Seq({FALSE}) |-> FALSE] /\ step = 0
        \\Next == (step < 5 /\ f' = [s \in {<<TRUE>>, <<FALSE>>} |-> FALSE] /\ step' = step + 1)
        \\        \/ UNCHANGED <<f, step>>
        \\Inv == f[<<TRUE>>]
        \\====
    ;
    try expect_text_exit(spec, "INIT Init\nNEXT Next\nINVARIANT Inv\n", .{}, .runtime_error, 75);
}

test "ASSUME follows nullary and parameterized INSTANCE substitutions through wrappers" {
    const prefix =
        \\---- MODULE LevelChain ----
        \\VARIABLE x
        \\---- MODULE Inner ----
    ;
    const suffix =
        \\Val == a
        \\Test(b) == a = b
        \\====
        \\Init == x = TRUE
        \\Next == UNCHANGED x
        \\M == INSTANCE Inner WITH a <-
    ;
    const head = prefix ++ "\nVARIABLE a\n" ++ suffix;
    const constant = prefix ++ "\nCONSTANT a\n" ++ suffix;
    const body = "\nAlias == M!Val\nWrapper == Alias\nCheck(b) == M!Test(b)\nASSUME ";
    const cfg = "INIT Init\nNEXT Next\n";
    inline for (.{ "Wrapper", "Check(TRUE)" }) |expr| {
        const tail = body ++ expr ++ "\n====\n";
        // SANY retains the level of a used VARIABLE even when replaced by TRUE.
        try expect_text_exit(head ++ " TRUE" ++ tail, cfg, .{}, .parse_error, 150);
        try expect_text_exit(constant ++ " TRUE" ++ tail, cfg, .{}, .ok, 0);
        try expect_text_exit(constant ++ " x" ++ tail, cfg, .{}, .parse_error, 150);
        try expect_text_exit(head ++ " x" ++ tail, cfg, .{}, .parse_error, 150);
    }
}

test "boolean config overrides replace parameterized definitions in ASSUME and Init" {
    const head =
        \\---- MODULE OverrideEval ----
        \\VARIABLE x
        \\Guard(i, j) == i = j
        \\Next == UNCHANGED x
        \\ASSUME Guard(1, 1) =
    ;
    inline for (.{ "FALSE", "TRUE" }, .{ "~Guard(0, 0)", "Guard(0, 1)" }) |lit, call| {
        const spec = head ++ " " ++ lit ++ "\nInit == x = 0 /\\ " ++ call ++ "\n====\n";
        const cfg = "INIT Init\nNEXT Next\nCONSTANT Guard <- " ++ lit ++ "\n";
        try expect_text_exit(spec, cfg, .{}, .ok, 0);
    }
}

const disk_live_tla =
    \\---- MODULE DiskLive ----
    \\EXTENDS Naturals
    \\VARIABLES x, y
    \\Init == x = 0 /\ y = 0
    \\Step ==
    \\  \/ (x < 9 /\ x' = x + 1 /\ y' = y)
    \\  \/ (x = 9 /\ y < 4 /\ x' = 0 /\ y' = y + 1)
    \\  \/ (x = 9 /\ y = 4 /\ x' = 0 /\ y' = 0)
    \\Spec == Init /\ [][Step]_<<x, y>> /\ WF_<<x, y>>(Step)
    \\LiveOk == []<>(x = 9 /\ y = 4)
    \\LiveBad == []<>(x = 9 /\ y = 9)
    \\SafeBad == [](x < 5)
    \\InvBad == x < 7
    \\====
;

fn expect_disk_parity(ram: *const types.CheckResult, disk: *const types.CheckResult) !void {
    std.debug.assert(ram.distinct <= ram.generated);
    std.debug.assert(disk.distinct <= disk.generated);
    try testing.expectEqual(ram.status, disk.status);
    try testing.expectEqual(ram.distinct, disk.distinct);
    try testing.expectEqual(ram.generated, disk.generated);
    try testing.expectEqual(ram.depth, disk.depth);
    try testing.expectEqual(ram.loop_to, disk.loop_to);
    if (ram.trace_text) |rt| {
        try testing.expect(disk.trace_text != null);
        try testing.expectEqualStrings(rt, disk.trace_text.?);
    }
}

test "Step 5B: ID-bearing external state store and disk-backed liveness match RAM BFS" {
    if (comptime disk_store.is_wasm) return;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_dir = try std.fmt.allocPrint(
        testing.allocator,
        ".zig-cache/tmp/{s}",
        .{&tmp.sub_path},
    );
    defer testing.allocator.free(root_dir);

    const cases = [_]struct {
        tag: []const u8,
        cfg: []const u8,
        want: types.CheckStatus,
        exact_zero: bool,
    }{
        .{
            .tag = "live_ok",
            .cfg = "SPECIFICATION Spec\nPROPERTY LiveOk\n",
            .want = .ok,
            .exact_zero = false,
        },
        .{
            .tag = "live_ok_exact_zero",
            .cfg = "SPECIFICATION Spec\nPROPERTY LiveOk\n",
            .want = .ok,
            .exact_zero = true,
        },
        .{
            .tag = "live_bad_lasso",
            .cfg = "SPECIFICATION Spec\nPROPERTY LiveBad\n",
            .want = .property,
            .exact_zero = false,
        },
        .{
            .tag = "safe_temporal_bad",
            .cfg = "SPECIFICATION Spec\nPROPERTY SafeBad\n",
            .want = .invariant,
            .exact_zero = false,
        },
        .{
            .tag = "inv_exact_zero",
            .cfg = "INIT Init\nNEXT Step\nINVARIANT InvBad\nCHECK_DEADLOCK FALSE\n",
            .want = .invariant,
            .exact_zero = true,
        },
    };

    for (cases) |tc| {
        var ram = check_text(disk_live_tla, tc.cfg, .{
            .tier_mode = .force_general,
            .workers = 1,
            .exact_keys = tc.exact_zero,
            .force_zero_fp = tc.exact_zero,
        });
        defer ram.deinit(testing.allocator);
        try testing.expectEqual(tc.want, ram.status);

        for ([_]u32{ 1, 2 }) |w| {
            const sdir = try std.fmt.allocPrint(
                testing.allocator,
                "{s}/{s}_w{d}",
                .{ root_dir, tc.tag, w },
            );
            defer testing.allocator.free(sdir);
            var disk = check_text(disk_live_tla, tc.cfg, .{
                .tier_mode = .force_general,
                .workers = w,
                .store_dir = sdir,
                .fp_spill_threshold = 6,
                .exact_keys = tc.exact_zero,
                .force_zero_fp = tc.exact_zero,
            });
            defer disk.deinit(testing.allocator);
            try expect_disk_parity(&ram, &disk);
        }
    }
}

test "T1701: -store with checkpoint_dir == store_dir engages disk liveness" {
    if (comptime disk_store.is_wasm) return;
    const gpa = testing.allocator;
    const th = @import("general_bfs_test_helpers.zig");
    var tio = test_support.TmpIo.init(gpa);
    defer tio.deinit();
    const sdir = try tio.join(gpa, "t1701_store");
    defer gpa.free(sdir);

    const cfg_ok = "SPECIFICATION Spec\nPROPERTY LiveOk\n";
    const cfg_bad = "SPECIFICATION Spec\nPROPERTY LiveBad\n";

    // Simulate exact CliOptions.check_options() output for `-store sdir -fpmem 1`.
    var m: th.Model = undefined;
    try th.open_model(&m, disk_live_tla, cfg_ok);
    defer m.deinit();
    m.env.ctx.io = tio.io();
    var ck = try @import("general_bfs.zig").Checker.init(gpa, &m.env, .{
        .store_dir = sdir,
        .checkpoint_dir = sdir,
        .fp_mem_mib = 1,
        .fp_spill_threshold = 6,
    }, true, true, null);
    defer ck.deinit();
    var c_res = try ck.result(try ck.run());
    defer c_res.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, c_res.status);
    try testing.expect(ck.disk_rows != null);
    try testing.expect(ck.disk_fp_id != null);
    try testing.expect(ck.disk_fp_id.?.on_disk_count > 0);
    const rows_path = try std.fs.path.join(gpa, &.{ sdir, "rows.tgrd" });
    defer gpa.free(rows_path);
    var rf = try std.Io.Dir.cwd().openFile(tio.io(), rows_path, .{});
    rf.close(tio.io());

    // Confirm at least one fpid_p*.tgrd run file exists on disk before deinit.
    var found_fpid = false;
    for (ck.disk_fp_id.?.parts, 0..) |p, pi| {
        const mask = p.active_mask;
        if (mask == 0) continue;
        const lvl: usize = @intCast(@ctz(mask));
        var nb: [36]u8 = undefined;
        const name = std.fmt.bufPrint(&nb, "fpid_p{d:0>2}_g{d:0>8}.tgrd", .{
            pi,
            p.runs[lvl].gen,
        }) catch unreachable;
        const fp_path = try std.fs.path.join(gpa, &.{ sdir, name });
        defer gpa.free(fp_path);
        var f = try std.Io.Dir.cwd().openFile(tio.io(), fp_path, .{});
        f.close(tio.io());
        found_fpid = true;
        break;
    }
    try testing.expect(found_fpid);

    for ([_][]const u8{ cfg_ok, cfg_bad }) |cfg| {
        var ram = check_text(disk_live_tla, cfg, .{ .tier_mode = .force_general });
        defer ram.deinit(gpa);
        const pdir = try tio.join(gpa, "t1701_pipe");
        defer gpa.free(pdir);
        var disk = check_text(disk_live_tla, cfg, .{
            .tier_mode = .force_general,
            .store_dir = pdir,
            .checkpoint_dir = pdir,
            .fp_mem_mib = 1,
            .fp_spill_threshold = 6,
        });
        defer disk.deinit(gpa);
        try expect_disk_parity(&ram, &disk);
    }
}

test "T1703: deep-narrow -store avoids level files and recovers cleanly across RAM-held levels" {
    if (comptime builtin.target.os.tag == .freestanding) return;
    const gpa = testing.allocator;
    const tla =
        \\---- MODULE DeepNarrowStore ----
        \\EXTENDS Naturals
        \\VARIABLES step, lane
        \\Init == step = 0 /\ lane \in 0..3
        \\Next == step < 120 /\ step' = step + 1 /\ lane' \in {lane, (lane + 1) % 4}
        \\InvBad == step < 90
        \\====
    ;
    const cfg_ok = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    var ram = check_text(tla, cfg_ok, .{ .tier_mode = .force_general });
    defer ram.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, ram.status);
    try testing.expectEqual(@as(u64, 484), ram.distinct);
    try testing.expectEqual(@as(u32, 121), ram.depth);

    var tio = test_support.TmpIo.init(gpa);
    defer tio.deinit();
    const sdir = try tio.join(gpa, "narrow_store");
    defer gpa.free(sdir);
    var disk = check_text(tla, cfg_ok, .{
        .tier_mode = .force_general,
        .store_dir = sdir,
    });
    defer disk.deinit(gpa);
    try testing.expectEqual(ram.status, disk.status);
    try testing.expectEqual(ram.distinct, disk.distinct);
    try testing.expectEqual(ram.generated, disk.generated);
    try testing.expectEqual(ram.depth, disk.depth);
    // Tiny levels stayed in RAM so the store directory was never even created on disk.
    try testing.expectError(
        error.FileNotFound,
        std.Io.Dir.cwd().openDir(tio.io(), sdir, .{}),
    );

    // Checkpoint/recover across a RAM-held tiny frontier level reproduces exact counts & trace.
    const cfg_bad = "INIT Init\nNEXT Next\nINVARIANT InvBad\nCHECK_DEADLOCK FALSE\n";
    var bad_ram = check_text(tla, cfg_bad, .{ .tier_mode = .force_general });
    defer bad_ram.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, bad_ram.status);

    const cdir = try tio.join(gpa, "narrow_ckpt");
    defer gpa.free(cdir);
    var part = check_text(tla, cfg_bad, .{
        .tier_mode = .force_general,
        .store_dir = cdir,
        .checkpoint_dir = cdir,
        .checkpoint_levels = 5,
        .dfid_depth = 20,
    });
    defer part.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, part.status);
    try testing.expect(part.distinct < bad_ram.distinct);

    var resumed = check_text(tla, cfg_bad, .{
        .tier_mode = .force_general,
        .store_dir = cdir,
        .recover_dir = cdir,
    });
    defer resumed.deinit(gpa);
    try testing.expectEqual(bad_ram.status, resumed.status);
    try testing.expectEqual(bad_ram.distinct, resumed.distinct);
    try testing.expectEqual(bad_ram.generated, resumed.generated);
    try testing.expectEqualStrings(bad_ram.trace_text.?, resumed.trace_text.?);
}
