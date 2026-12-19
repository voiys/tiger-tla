//! End-to-end pipeline tests for Wave F parity, auto-symmetry, prove/trace APIs, POR, and INSTANCE.
const std = @import("std");
const testing = std.testing;
const cache_tests = @import("pipeline_cache_tests.zig");
const core_tests = @import("pipeline_core_tests.zig");
const pipeline = @import("pipeline.zig");
const symbolic = @import("symbolic.zig");
const test_support = @import("test_support.zig");
const trace_mod = @import("trace.zig");
const types = @import("types.zig");

const check_file = pipeline.check_file;
const prove_file = pipeline.prove_file;
const validate_trace_file = pipeline.validate_trace_file;
const check_text = core_tests.check_text;
const expect_counts = core_tests.expect_counts;
const expect_text = core_tests.expect_text;
const expect_text_exit = core_tests.expect_text_exit;
const cache_dir_has_stage2 = cache_tests.cache_dir_has_stage2;

test "pipeline: Wave F test-model parity (ASSUME, safety deadlock, alias, inv76)" {
    // 1. Bitpack-eligible spec with ASSUME FALSE must exit 10 (Test4.tla).
    const assume_tla =
        \\---- MODULE BitpackAssume ----
        \\VARIABLE x
        \\ASSUME TRUE = FALSE
        \\Spec == x = 0 /\ [][UNCHANGED x]_x
        \\====
    ;
    try expect_text_exit(assume_tla, "SPECIFICATION Spec\n", .{}, .assumption, 10);

    // 2. Safety temporal property on deadlocking spec reports deadlock (11) first (Github710d).
    const dl_safe_tla =
        \\---- MODULE DlSafetyProp ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Step == x < 3 /\ x' = x + 1
        \\Spec == Init /\ [][Step]_x
        \\NeverThree == [](x = 1 => [](x # 3))
        \\====
    ;
    var r_dl = check_text(dl_safe_tla, "SPECIFICATION Spec\nPROPERTY NeverThree\n", .{});
    defer r_dl.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.deadlock, r_dl.status);
    try testing.expectEqual(@as(u8, 11), r_dl.exit_code());
    try expect_counts(&r_dl, 4, 4, 4);

    // 3. Non-deadlocking safety temporal property checks full graph then exits 12.
    const live_safe_tla =
        \\---- MODULE NonDlSafetyProp ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Step == (x < 2 /\ x' = x + 1) \/ (x = 2 /\ x' = 2)
        \\Spec == Init /\ [][Step]_x
        \\NeverTwo == [](x = 1 => [](x # 2))
        \\====
    ;
    var r_ls = check_text(live_safe_tla, "SPECIFICATION Spec\nPROPERTY NeverTwo\n", .{});
    defer r_ls.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, r_ls.status);
    try testing.expectEqual(@as(u8, 12), r_ls.exit_code());
    try testing.expect(r_ls.safety_temporal);

    // 4. Undefined ALIAS does not fail model setup with 151 (matches TLC lazy _ALIASEvalError).
    const alias_tla =
        \\---- MODULE LazyAlias ----
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x = 0 /\ x' = 1
        \\Inv == x = 0
        \\====
    ;
    const al_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nALIAS MissingAlias\n";
    try expect_text_exit(alias_tla, al_cfg, .{}, .invariant, 12);

    // 5. In-model single-successor invariant eval error exits 76 (PrintTraceRace/MC),
    //    while multi-successor failing replay exits 75 (MCBadInvNonInitState).
    const single_inv_tla =
        \\---- MODULE SingleInvErr ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLE s
        \\Init == s = <<>>
        \\Next == (s = <<>> /\ s' = <<1>>) \/ (s # <<>> /\ UNCHANGED s)
        \\Inv == s \in Seq({1..2})
        \\====
    ;
    try expect_text_exit(
        single_inv_tla,
        "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        .{},
        .runtime_error,
        76,
    );

    const multi_inv_tla =
        \\---- MODULE MultiInvErr ----
        \\EXTENDS Naturals
        \\VARIABLE b
        \\Init == b = 0
        \\Next == (b = 0 /\ b' \in 1..3) \/ (b > 0 /\ UNCHANGED b)
        \\Inv == IF b = 0 THEN TRUE ELSE (0 = "a")
        \\====
    ;
    try expect_text_exit(
        multi_inv_tla,
        "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        .{},
        .runtime_error,
        75,
    );
}

test "pipeline: opt-in --auto-symmetry collapses symmetric states and replays counterexamples" {
    const sym_tla =
        \\---- MODULE AutoSymPipe ----
        \\EXTENDS Naturals, FiniteSets
        \\CONSTANT P
        \\VARIABLE st
        \\Init == st = [p \in P |-> "w"]
        \\Next == (\E p \in P : st[p] = "w" /\ st' = [st EXCEPT ![p] = "p"]) \/ UNCHANGED st
        \\InvOk == \A p \in P : st[p] \in {"w", "p"}
        \\InvBad == Cardinality({p \in P : st[p] = "p"}) < 2
        \\====
    ;
    const cfg_ok = "CONSTANT P = {p1, p2, p3, p4}\nINIT Init\nNEXT Next\nINVARIANT InvOk\n";
    var plain = check_text(sym_tla, cfg_ok, .{});
    defer plain.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, plain.status);
    try testing.expectEqual(@as(u64, 16), plain.distinct);
    try testing.expect(!plain.auto_sym_active);

    var sym = check_text(sym_tla, cfg_ok, .{ .auto_symmetry = true });
    defer sym.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, sym.status);
    try testing.expectEqual(@as(u64, 5), sym.distinct);
    try testing.expect(sym.auto_sym_active);
    try testing.expectEqual(@as(u16, 1), sym.auto_sym_blocks);
    try testing.expectEqual(@as(u16, 4), sym.auto_sym_elems);

    // Counterexample with --auto-symmetry + --diff-trace is independently verified unreduced.
    const cfg_bad = "CONSTANT P = {p1, p2, p3, p4}\nINIT Init\nNEXT Next\nINVARIANT InvBad\n";
    var cex = check_text(sym_tla, cfg_bad, .{ .auto_symmetry = true, .diff_trace = true });
    defer cex.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, cex.status);
    try testing.expect(cex.auto_sym_active);
    try testing.expect(cex.trace_text != null);
}

test "pipeline: prove_file, validate_trace_file, library_dirs, and two-stage cache" {
    const gpa = testing.allocator;
    const io = testing.io;
    var tio = test_support.TmpIo.init(testing.allocator);
    defer tio.deinit();
    try tio.tmp.dir.createDirPath(io, "libs");
    try tio.tmp.dir.createDirPath(io, "cache_dir");
    try tio.write_file("libs/Defs.tla",
        \\---- MODULE Defs ----
        \\EXTENDS Naturals
        \\MaxN == 2
        \\====
    );
    try tio.write_file("Spec.tla",
        \\---- MODULE Spec ----
        \\EXTENDS Naturals, Defs
        \\VARIABLE x
        \\Init == x = 0
        \\Inc == x < MaxN /\ x' = x + 1
        \\Next == Inc \/ UNCHANGED x
        \\InvOk == x \in 0..MaxN
        \\InvFail == x < 1
        \\====
    );
    try tio.write_file("Spec.cfg",
        \\INIT Init
        \\NEXT Next
        \\INVARIANT InvOk
        \\
    );
    const spec_path = try tio.join(gpa, "Spec.tla");
    defer gpa.free(spec_path);
    const lib_path = try tio.join(gpa, "libs");
    defer gpa.free(lib_path);
    const cache_path = try tio.join(gpa, "cache_dir");
    defer gpa.free(cache_path);

    // 1. library_dirs + Stage 1/2 cache cold run -> Stage 1 hit -> edit INVARIANT -> Stage 2 hit.
    const opts1: types.CheckOptions = .{
        .library_dirs = &.{lib_path},
        .use_cache = true,
        .cache_dir = cache_path,
    };
    var r1 = check_file(gpa, io, spec_path, null, opts1);
    defer r1.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, r1.status);
    try testing.expectEqual(@as(u64, 3), r1.distinct);

    var r2 = check_file(gpa, io, spec_path, null, opts1);
    defer r2.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, r2.status);
    try testing.expectEqual(@as(u64, 3), r2.distinct);

    try tio.write_file("Spec.cfg",
        \\INIT Init
        \\NEXT Next
        \\INVARIANT InvFail
        \\
    );
    var r3 = check_file(gpa, io, spec_path, null, opts1);
    defer r3.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, r3.status);
    try testing.expectEqualStrings("InvFail", r3.violated_name.?);
    // A violated edit reruns the search: the full shortest trace, not a single cached state.
    try testing.expect(std.mem.indexOf(u8, r3.message.?, "Stage 2 state-space cache") == null);
    try testing.expect(std.mem.indexOf(u8, r3.trace_text.?, "State 2:") != null);

    try tio.write_file("Spec.cfg",
        \\INIT Init
        \\NEXT Next
        \\INVARIANT InvOk
        \\
    );

    // 2. prove_file verifies InvOk inductively.
    var pr = try prove_file(gpa, io, spec_path, null, .{
        .library_dirs = &.{lib_path},
        .triage_depth = 4,
    });
    defer pr.deinit(gpa);
    try testing.expectEqual(symbolic.CtiTriage.proved, pr.triage);

    // 3. validate_trace_file replays NDJSON with library_dirs.
    const ndjson = "{\"x\":0}\n{\"x\":1}\n{\"x\":2}\n";
    var tr = try validate_trace_file(gpa, io, spec_path, null, &.{lib_path}, ndjson, .{});
    defer tr.deinit(gpa);
    try testing.expectEqual(trace_mod.TraceStatus.ok, tr.status);
    try testing.expectEqual(@as(u32, 3), tr.states_matched);
}

test "pipeline: --cache invariant edits, violations and transition edits stay exact" {
    const gpa = testing.allocator;
    const io = testing.io;
    var tio = test_support.TmpIo.init(testing.allocator);
    defer tio.deinit();
    try tio.tmp.dir.createDirPath(io, "cache_dir");
    const spec =
        \\---- MODULE Two ----
        \\EXTENDS Naturals
        \\CONSTANT N
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 0
        \\Next == \/ x < N /\ x' = x + STEP /\ UNCHANGED y
        \\        \/ y < N /\ y' = y + 1 /\ UNCHANGED x
        \\InvA == x + y <= 2 * N
        \\InvB == x <= N /\ y <= N
        \\InvBad == x + y < 2 * N
        \\====
    ;
    const head = "CONSTANT N = 20\nINIT Init\nNEXT Next\n";
    const spec_path = try tio.join(gpa, "Two.tla");
    defer gpa.free(spec_path);
    const cache_path = try tio.join(gpa, "cache_dir");
    defer gpa.free(cache_path);
    const cached: types.CheckOptions = .{ .use_cache = true, .cache_dir = cache_path };
    const Step = struct {
        step: []const u8,
        cfg: []const u8,
        status: types.CheckStatus,
        distinct: u64,
    };
    const no_dl = "CHECK_DEADLOCK FALSE\n";
    const steps = [_]Step{
        // Populate (deadlock checking off: Stage 2 used to require it on).
        .{ .step = "1", .cfg = "INVARIANT InvA\n" ++ no_dl, .status = .ok, .distinct = 441 },
        // Invariant-only edit: Stage 2 hit re-checks the cached states.
        .{ .step = "1", .cfg = "INVARIANT InvB\n" ++ no_dl, .status = .ok, .distinct = 441 },
        // Violating edit: exact verdict and full shortest trace.
        .{ .step = "1", .cfg = "INVARIANT InvBad\n" ++ no_dl, .status = .invariant, .distinct = 0 },
        // Transition edit (STEP) changes the state space: Stage 2 must miss.
        .{ .step = "2", .cfg = "INVARIANT InvA\n" ++ no_dl, .status = .ok, .distinct = 231 },
        // Deadlock checking back on: the (N, N) state deadlocks, Stage 2 must not hide it.
        .{ .step = "2", .cfg = "INVARIANT InvA\n", .status = .deadlock, .distinct = 0 },
    };
    for (steps, 0..) |st, i| {
        const tla = try std.mem.replaceOwned(u8, gpa, spec, "STEP", st.step);
        defer gpa.free(tla);
        try tio.write_file("Two.tla", tla);
        const cfg = try std.mem.concat(gpa, u8, &.{ head, st.cfg });
        defer gpa.free(cfg);
        try tio.write_file("Two.cfg", cfg);
        var plain = check_file(gpa, io, spec_path, null, .{});
        defer plain.deinit(gpa);
        var hit = check_file(gpa, io, spec_path, null, cached);
        defer hit.deinit(gpa);
        try testing.expectEqual(st.status, hit.status);
        try testing.expectEqual(plain.status, hit.status);
        try testing.expectEqual(plain.distinct, hit.distinct);
        try testing.expectEqual(plain.depth, hit.depth);
        if (st.distinct > 0) try testing.expectEqual(st.distinct, hit.distinct);
        if (i == 0) try testing.expect(try cache_dir_has_stage2(io, tio.tmp.dir));
        if (st.status == .invariant) {
            try testing.expectEqualStrings("InvBad", hit.violated_name.?);
            try testing.expectEqualStrings(plain.trace_text.?, hit.trace_text.?);
            try testing.expectEqual(plain.generated, hit.generated);
            try testing.expect(std.mem.indexOf(u8, hit.trace_text.?, "State 41:") != null);
        }
    }
}

test "pipeline: --auto-symmetry on a 6-element group matches the general tier (safe and buggy)" {
    const tla =
        \\---- MODULE SymMutex ----
        \\CONSTANT Procs
        \\VARIABLE pc
        \\Init == pc = [p \in Procs |-> "idle"]
        \\Try(p) == pc[p] = "idle" /\ pc' = [pc EXCEPT ![p] = "wait"]
        \\EnterSafe(p) == /\ pc[p] = "wait"
        \\                /\ \A q \in Procs : pc[q] # "cs"
        \\                /\ pc' = [pc EXCEPT ![p] = "cs"]
        \\EnterBug(p) == pc[p] = "wait" /\ pc' = [pc EXCEPT ![p] = "cs"]
        \\Exit(p) == pc[p] = "cs" /\ pc' = [pc EXCEPT ![p] = "idle"]
        \\NextSafe == \E p \in Procs : Try(p) \/ EnterSafe(p) \/ Exit(p)
        \\NextBug == \E p \in Procs : Try(p) \/ EnterBug(p) \/ Exit(p)
        \\Mutex == \A p, q \in Procs : (pc[p] = "cs" /\ pc[q] = "cs") => p = q
        \\====
    ;
    const procs = "CONSTANT Procs = {p1, p2, p3, p4, p5, p6}\nINIT Init\nINVARIANT Mutex\n";
    const Case = struct { cfg: []const u8, status: types.CheckStatus };
    const cases = [_]Case{
        .{ .cfg = procs ++ "NEXT NextSafe\n", .status = .ok },
        .{ .cfg = procs ++ "NEXT NextBug\n", .status = .invariant },
    };
    for (cases) |c| {
        var plain = check_text(tla, c.cfg, .{});
        defer plain.deinit(testing.allocator);
        const gen_opts: types.CheckOptions = .{
            .auto_symmetry = true,
            .tier_mode = .force_general,
        };
        var gen = check_text(tla, c.cfg, gen_opts);
        defer gen.deinit(testing.allocator);
        var fast = check_text(tla, c.cfg, .{ .auto_symmetry = true });
        defer fast.deinit(testing.allocator);
        try testing.expectEqual(c.status, plain.status);
        try testing.expectEqual(c.status, gen.status);
        try testing.expectEqual(c.status, fast.status);
        try testing.expect(fast.auto_sym_active and gen.auto_sym_active);
        if (c.status == .ok) {
            // 6! = 720 permutations: auto-symmetry stays on the general tier (the JIT declines).
            try testing.expect(!fast.used_jit);
            try testing.expectEqual(gen.distinct, fast.distinct);
            try testing.expectEqual(gen.generated, fast.generated);
            try testing.expect(fast.distinct < plain.distinct);
        } else {
            try testing.expectEqualStrings("Mutex", fast.violated_name.?);
            try testing.expectEqual(gen.depth, fast.depth);
            try testing.expect(fast.trace_text != null);
        }
    }
}

test "pipeline: --por with deadlock checking on matches unreduced verdicts and stays reduced" {
    const tla =
        \\---- MODULE PorDl ----
        \\EXTENDS Naturals
        \\CONSTANT K
        \\VARIABLES a, b, c, d
        \\StepA == a < K /\ a' = a + 1 /\ UNCHANGED <<b, c, d>>
        \\StepB == b < K /\ b' = b + 1 /\ UNCHANGED <<a, c, d>>
        \\StepC == c < K /\ c' = c + 1 /\ UNCHANGED <<a, b, d>>
        \\StepD == d < K /\ d' = d + 1 /\ UNCHANGED <<a, b, c>>
        \\Init == a = 0 /\ b = 0 /\ c = 0 /\ d = 0
        \\Next == StepA \/ StepB \/ StepC \/ StepD
        \\AInRange == a \in 0..K
        \\ANeverDone == a # K
        \\====
    ;
    const Case = struct { cfg: []const u8, status: types.CheckStatus };
    const k6 = "CONSTANT K = 6\nINIT Init\nNEXT Next\n";
    const cases = [_]Case{
        .{ .cfg = k6 ++ "INVARIANT AInRange\n", .status = .deadlock },
        .{ .cfg = k6 ++ "INVARIANT AInRange\nCHECK_DEADLOCK FALSE\n", .status = .ok },
        .{ .cfg = k6 ++ "INVARIANT ANeverDone\nCHECK_DEADLOCK FALSE\n", .status = .invariant },
    };
    for (cases) |c| {
        var plain = check_text(tla, c.cfg, .{});
        defer plain.deinit(testing.allocator);
        var red = check_text(tla, c.cfg, .{ .por = true });
        defer red.deinit(testing.allocator);
        try testing.expectEqual(c.status, plain.status);
        try testing.expectEqual(c.status, red.status);
        try testing.expect(red.por_active);
        if (c.status == .invariant) {
            try testing.expectEqualStrings("ANeverDone", red.violated_name.?);
            continue;
        }
        // 4 * K + 1 states along the ample path instead of (K + 1)^4.
        try testing.expectEqual(@as(u64, 25), red.distinct);
        try testing.expectEqual(@as(u64, 2401), plain.distinct);
    }
}

test "pipeline: named INSTANCE stdlib lookup and lazy set BagIn lookup do not panic or fail" {
    const gpa = testing.allocator;
    const io = testing.io;
    var tio = test_support.TmpIo.init(testing.allocator);
    defer tio.deinit();
    try tio.write_file("InstStd.tla", "---- MODULE InstStd ----\nEXTENDS FiniteSets\n====\n");
    try tio.write_file("RootInst.tla",
        \\---- MODULE RootInst ----
        \\VARIABLES x, y
        \\x1 == INSTANCE InstStd
        \\Init == x = TRUE /\ y = TRUE
        \\Next == x' = ~x /\ y' = x1!IsFiniteSet({"S"})
        \\Inv == x => y
        \\====
    );
    try tio.write_file(
        "RootInst.cfg",
        "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
    );
    const inst_path = try tio.join(gpa, "RootInst.tla");
    defer gpa.free(inst_path);

    for ([_]types.TierMode{ .auto, .force_general }) |tm| {
        var ri = check_file(gpa, io, inst_path, null, .{ .tier_mode = tm });
        defer ri.deinit(gpa);
        try testing.expectEqual(types.CheckStatus.ok, ri.status);
        try testing.expectEqual(@as(u64, 2), ri.distinct);
    }

    const bag_tla =
        \\---- MODULE BagLazyKey ----
        \\EXTENDS Bags
        \\VARIABLES x, y
        \\Init == x = TRUE /\ y = TRUE
        \\Next == x' = ~x /\ y' = BagIn([{"S"} -> {"S"}], [k \in {{[z \in {"Z"} |-> "Z"]}} |-> 1])
        \\Inv == x => y
        \\====
    ;
    var rb = check_text(bag_tla, "INIT Init\nNEXT Next\nINVARIANT Inv\n", .{});
    defer rb.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, rb.status);
    try testing.expectEqualStrings("Inv", rb.violated_name.?);
}

test "parameterized INSTANCE guards/invariants and nested lazy fcn_set filter across states" {
    const param_src =
        \\---- MODULE ParamInstRegression ----
        \\EXTENDS Naturals
        \\VARIABLES a, b
        \\Values == 0..2
        \\---- MODULE InnerChan ----
        \\CONSTANT Data
        \\VARIABLE channel
        \\TypeOK == channel \in Data
        \\Send(v) == channel < 2 /\ channel' = v
        \\====
        \\Pair(target) == INSTANCE InnerChan WITH Data <- Values, channel <- target
        \\Init == a = 0 /\ b = 0
        \\Next == \/ Pair(a)!Send(a + 1) /\ UNCHANGED b
        \\        \/ Pair(b)!Send(b + 1) /\ UNCHANGED a
        \\Inv == Pair(a)!TypeOK /\ Pair(b)!TypeOK
        \\====
    ;
    const cfg_src = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    try expect_text(param_src, cfg_src, .{}, .{ .distinct = 9 });

    const filter_src =
        \\---- MODULE NestedLazyFilter ----
        \\EXTENDS Naturals
        \\VARIABLES x
        \\Caps == [{1, 2} -> {n \in Nat : n > 0}]
        \\Init == x = 0
        \\Next == x' = (x + 2) % 6
        \\Inv == [i \in {1, 2} |-> x + i] \in Caps
        \\====
    ;
    try expect_text(filter_src, cfg_src, .{}, .{ .distinct = 3 });
}
