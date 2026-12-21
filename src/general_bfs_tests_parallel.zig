//! Parallel BFS parity, exact keys, worker pool, and GF(2) collision tests.
const builtin = @import("builtin");
const std = @import("std");
const testing = std.testing;
const disk_store = @import("disk_store.zig");
const fpset_mod = @import("general_bfs_fpset.zig");
const general_bfs = @import("general_bfs.zig");
const general_ir = @import("general_ir.zig");
const fast_fpset_mod = @import("general_bfs_fast_fpset.zig");
const test_support = @import("test_support.zig");
const types = @import("types.zig");
const value = @import("value.zig");
const th = @import("general_bfs_test_helpers.zig");
const ValueId = value.ValueId;
const none = value.none;
const no_parent = fpset_mod.no_parent;
const FastFpSet128 = fast_fpset_mod.FastFpSet128;
const var_term128 = fast_fpset_mod.var_term128;
const fp128_to_u128 = fast_fpset_mod.fp128_to_u128;
const Checker = general_bfs.Checker;
const GeneralWorkerPool = general_bfs.GeneralWorkerPool;
const run_general_bfs = general_bfs.run_general_bfs;

test "forced fp=0 collisions with --exact-keys produce zero false merges (plain, VIEW, SYMMETRY)" {
    // 1. Plain model (Store without invariant)
    {
        var m: th.Model = undefined;
        const b = try m.init();
        defer m.deinit();
        const root = try th.build_store(b, &m);
        m.cfg.invariants.clearRetainingCapacity();
        try m.start(root);
        var ref = try m.check(.{ .check_deadlock = false });
        defer ref.deinit(testing.allocator);
        var zero_fp = try m.check(.{
            .check_deadlock = false,
            .exact_keys = true,
            .force_zero_fp = true,
        });
        defer zero_fp.deinit(testing.allocator);
        try th.expect_results_exact(&ref, &zero_fp);
        try testing.expectEqual(@as(u64, 13), zero_fp.distinct);
    }
    // 2. VIEW model with forced fp=0
    {
        var m: th.Model = undefined;
        _ = try m.init();
        defer m.deinit();
        const cfg = "INIT Init\nNEXT Next\nVIEW View\nCONSTRAINT Keep\nINVARIANT Inv\n";
        try th.parse_test_model(&m, th.view_model, cfg);
        var ref = try m.check(.{});
        defer ref.deinit(testing.allocator);
        var zero_fp = try m.check(.{ .exact_keys = true, .force_zero_fp = true });
        defer zero_fp.deinit(testing.allocator);
        try th.expect_results_exact(&ref, &zero_fp);
    }
    // 3. SYMMETRY model with forced fp=0
    {
        var m: th.Model = undefined;
        const b = try m.init();
        defer m.deinit();
        const root = try th.build_sym(b, &m);
        m.cfg.symmetry = b.s("Perms");
        try m.start(root);
        var ref = try m.check(.{});
        defer ref.deinit(testing.allocator);
        var zero_fp = try m.check(.{ .exact_keys = true, .force_zero_fp = true });
        defer zero_fp.deinit(testing.allocator);
        try th.expect_results_exact(&ref, &zero_fp);
        try testing.expectEqual(@as(u64, 4), zero_fp.distinct);
    }
}

const parallel_wide_cases = [_]struct { cfg: []const u8, want: types.CheckStatus }{
    .{ .cfg = "INIT Init\nNEXT Next\nINVARIANT InvOk\nCHECK_DEADLOCK FALSE\n", .want = .ok },
    .{
        .cfg = "INIT Init\nNEXT Next\nINVARIANT InvBad\nCHECK_DEADLOCK FALSE\n",
        .want = .invariant,
    },
    .{ .cfg = "INIT Init\nNEXT Next\nINVARIANT InvOk\n", .want = .deadlock },
    .{
        .cfg = "INIT Init\nNEXT Next\nPROPERTY ActBad\nCHECK_DEADLOCK FALSE\n",
        .want = .action_property,
    },
};

test "ordered parallel general BFS matches w=1 across w=2,4,8 (ok, inv, deadlock, act)" {
    for (parallel_wide_cases) |tc| {
        var m: th.Model = undefined;
        try th.open_model(&m, th.parallel_wide_spec, tc.cfg);
        defer m.deinit();
        var r1 = try m.check(.{ .workers = 1 });
        defer r1.deinit(testing.allocator);
        try testing.expectEqual(tc.want, r1.status);
        for ([_]u32{ 2, 4, 8 }) |w| {
            var rw = try th.run_checker(&m, .{ .workers = w }, 4);
            defer rw.deinit(testing.allocator);
            try th.expect_results_fast_fp(&r1, &rw);
        }
    }
}

test "ordered parallel BFS matches w=1 with graph, exact_keys, force_zero_fp, SYMMETRY" {
    // 1. Graph recording + exact_keys + forced fp=0 on wide frontier (>=256 states on a level!)
    {
        var m: th.Model = undefined;
        _ = try m.init();
        defer m.deinit();
        const cfg = "INIT Init\nNEXT Next\nINVARIANT InvOk\nCHECK_DEADLOCK FALSE\n";
        try th.parse_test_model(&m, th.parallel_wide_spec, cfg);
        var g1 = types.CsrGraph.init_empty();
        defer g1.deinit(testing.allocator);
        var r1 = try run_general_bfs(testing.allocator, &m.env, .{ .workers = 1 }, &g1);
        defer r1.deinit(testing.allocator);
        var g4 = types.CsrGraph.init_empty();
        defer g4.deinit(testing.allocator);
        var r4 = try run_general_bfs(
            testing.allocator,
            &m.env,
            .{ .workers = 4, .exact_keys = true, .force_zero_fp = true },
            &g4,
        );
        defer r4.deinit(testing.allocator);
        try th.expect_results_exact(&r1, &r4);
        try testing.expectEqual(g1.state_count, g4.state_count);
        try testing.expectEqualSlices(u32, g1.offsets, g4.offsets);
        try testing.expectEqualSlices(u32, g1.edges, g4.edges);
        try testing.expectEqualSlices(i32, g1.edge_acts, g4.edge_acts);
    }
    // 2. SYMMETRY (explicit perms) + DirectSym + VIEW under parallel workers
    {
        const sym_src =
            \\---- MODULE ParSym ----
            \\EXTENDS TLC, Naturals, FiniteSets
            \\CONSTANT N
            \\VARIABLES s, k
            \\Sym == Permutations(N)
            \\Init == s = {} /\ k = 0
            \\Next == \/ (\E x \in N \ s : s' = s \cup {x} /\ k' = k)
            \\        \/ (k < 3 /\ k' = k + 1 /\ UNCHANGED s)
            \\====
        ;
        const cfg =
            "CONSTANT N = {n1, n2, n3, n4, n5}\n" ++
            "INIT Init\nNEXT Next\nSYMMETRY Sym\nCHECK_DEADLOCK FALSE\n";
        var m: th.Model = undefined;
        try th.open_model(&m, sym_src, cfg);
        defer m.deinit();
        var r1 = try m.check(.{ .workers = 1 });
        defer r1.deinit(testing.allocator);
        var r4 = try th.run_checker(&m, .{ .workers = 4 }, 2);
        defer r4.deinit(testing.allocator);
        try th.expect_results_exact(&r1, &r4);
        try testing.expectEqual(@as(u64, 24), r4.distinct);
    }
}

test "parallel BFS safely materializes permanent lazy sets without mutating shared_perm" {
    const src =
        \\---- MODULE ParLazyPerm ----
        \\EXTENDS Naturals, FiniteSets
        \\S1 == 1..4
        \\S2 == SUBSET {1, 2}
        \\S3 == [1..2 -> 0..1]
        \\VARIABLES x, s
        \\Init == x \in 1..4 /\ s = {}
        \\Next ==
        \\  \/ (x < 4 /\ x' = x + 1 /\
        \\      s' = s \cup {Cardinality(S1), Cardinality(S2), Cardinality(S3)})
        \\  \/ (x = 4 /\ x' = 1 /\ s' = IF s = {} THEN S1 ELSE {})
        \\Inv == \A e \in s : e \in 1..4
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var m: th.Model = undefined;
    try th.open_model(&m, src, cfg);
    defer m.deinit();
    var r1 = try m.check(.{ .workers = 1 });
    defer r1.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r1.status);
    for ([_]bool{ false, true }) |exact| {
        var r4 = try th.run_checker(&m, .{ .workers = 4, .exact_keys = exact }, 2);
        defer r4.deinit(testing.allocator);
        try th.expect_results_exact(&r1, &r4);
    }
}

test "symmetry canonical_order is invariant across set representations" {
    const src =
        \\---- MODULE SymSetRep ----
        \\EXTENDS TLC, Naturals
        \\CONSTANTS P, p1, p2, p3
        \\VARIABLES a, b
        \\Sym == Permutations(P)
        \\Init == a = {p1} /\ b = {p2, p3}
        \\Next ==
        \\  \/ (a' = a \cup {p1} /\ b' = b)
        \\  \/ (a' = {p2} /\ b' = {p1, p3})
        \\====
    ;
    // Small group (|S3| = 6, explicit perms) and large group (|S6| = 720, DirectSym).
    const cfgs = [_][]const u8{
        "CONSTANT P = {p1, p2, p3}\nCONSTANT p1 = p1\nCONSTANT p2 = p2\nCONSTANT p3 = p3\n" ++
            "INIT Init\nNEXT Next\nSYMMETRY Sym\nCHECK_DEADLOCK FALSE\n",
        "CONSTANT P = {p1, p2, p3, p4, p5, p6}\nCONSTANT p1 = p1\nCONSTANT p2 = p2\n" ++
            "CONSTANT p3 = p3\nINIT Init\nNEXT Next\nSYMMETRY Sym\nCHECK_DEADLOCK FALSE\n",
    };
    for (cfgs) |cfg| {
        var m: th.Model = undefined;
        try th.open_model(&m, src, cfg);
        defer m.deinit();
        var r1 = try m.check(.{ .workers = 1 });
        defer r1.deinit(testing.allocator);
        try testing.expectEqual(types.CheckStatus.ok, r1.status);
        try testing.expectEqual(@as(u64, 1), r1.distinct);
    }
}

test "parallel bulk arena merge, AtomicLevelSet, and compiled box_act match w=1" {
    const src =
        \\---- MODULE BulkMergeBoxAct ----
        \\EXTENDS Naturals, Sequences
        \\P == {"a", "b"}
        \\SortedPairs == {s \in (1..3) \X (1..3) : s[1] <= s[2]}
        \\VARIABLES f, log
        \\Init == f = [p \in P |-> [x |-> 0, y |-> 0]] /\ log \in SortedPairs
        \\Step(p) ==
        \\  /\ f[p].x < 2
        \\  /\ f' = [f EXCEPT ![p] = [@ EXCEPT !.x = @ + 1, !.y = @ + log[1]]]
        \\  /\ log' = IF log[1] < log[2] THEN <<log[1] + 1, log[2]>> ELSE log
        \\Next == (\E p \in P : Step(p)) \/ UNCHANGED <<f, log>>
        \\Inv == \A p \in P : f[p].x <= 2 /\ f[p].y <= 6
        \\StepProp == [][Next]_<<f, log>>
        \\====
    ;
    const cfg =
        \\INIT Init
        \\NEXT Next
        \\INVARIANT Inv
        \\PROPERTY StepProp
        \\CHECK_DEADLOCK FALSE
        \\
    ;
    var m: th.Model = undefined;
    try th.open_model(&m, src, cfg);
    defer m.deinit();
    try testing.expectEqual(@as(usize, 1), m.env.compiled.implied_actions.len);
    try testing.expect(m.env.compiled.implied_actions[0].entry != general_ir.invalid_pc);
    var r1 = try m.check(.{ .workers = 1 });
    defer r1.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r1.status);
    var r4 = try th.run_checker(&m, .{ .workers = 4 }, 2);
    defer r4.deinit(testing.allocator);
    try th.expect_results_exact(&r1, &r4);
}

test "VIEW + SYMMETRY with multi-tier sym_order_weight matches w=1 and w=4" {
    const src =
        \\---- MODULE ViewSymWeight ----
        \\EXTENDS TLC, Naturals
        \\CONSTANTS S, s1, s2, s3
        \\VARIABLES msgs, term, leader, ctr
        \\Sym == Permutations(S)
        \\View == <<msgs, term, leader>>
        \\Init ==
        \\  /\ msgs = {}
        \\  /\ term = [s \in S |-> 0]
        \\  /\ leader = s1
        \\  /\ ctr = 0
        \\Next ==
        \\  \/ \E a, b \in S :
        \\       /\ ctr < 2
        \\       /\ msgs' = msgs \cup {[src |-> a, dst |-> b]}
        \\       /\ term' = [term EXCEPT ![a] = (@ + 1) % 2]
        \\       /\ leader' = b
        \\       /\ ctr' = ctr + 1
        \\====
    ;
    const cfg =
        \\CONSTANTS S = {s1, s2, s3}
        \\          s1 = s1
        \\          s2 = s2
        \\          s3 = s3
        \\INIT Init
        \\NEXT Next
        \\SYMMETRY Sym
        \\VIEW View
        \\CHECK_DEADLOCK FALSE
        \\
    ;
    var m: th.Model = undefined;
    try th.open_model(&m, src, cfg);
    defer m.deinit();
    var r1 = try m.check(.{ .workers = 1 });
    defer r1.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r1.status);
    var r4 = try th.run_checker(&m, .{ .workers = 4 }, 2);
    defer r4.deinit(testing.allocator);
    try th.expect_results_exact(&r1, &r4);
}

test "issues #3/#4: parallel -store & forced-spill FpSet128 match in-memory w=1 exactly" {
    if (comptime disk_store.is_wasm) return;
    var tio = test_support.TmpIo.init(testing.allocator);
    defer tio.deinit();
    const root_dir = try tio.dir_path(testing.allocator);
    defer testing.allocator.free(root_dir);
    const io = tio.io();

    for (parallel_wide_cases, 0..) |tc, ci| {
        var m: th.Model = undefined;
        try th.open_model(&m, th.parallel_wide_spec, tc.cfg);
        defer m.deinit();
        m.env.ctx.io = io;
        var ref = try m.check(.{ .workers = 1 });
        defer ref.deinit(testing.allocator);
        try testing.expectEqual(tc.want, ref.status);

        const configs = [_]struct { workers: u32, spill: u32 }{
            .{ .workers = 1, .spill = 0 },
            .{ .workers = 4, .spill = 0 },
            .{ .workers = 1, .spill = 16 },
            .{ .workers = 4, .spill = 16 },
            .{ .workers = 8, .spill = 16 },
        };
        for (configs, 0..) |cfg_run, ri| {
            const sdir = try std.fmt.allocPrint(
                testing.allocator,
                "{s}/c{d}_r{d}",
                .{ root_dir, ci, ri },
            );
            defer testing.allocator.free(sdir);
            var ck = try th.init_checker(&m, .{
                .workers = cfg_run.workers,
                .store_dir = sdir,
                .fp_spill_threshold = cfg_run.spill,
            });
            defer ck.deinit();
            ck.parallel_min_frontier = 4;
            var res = try ck.result(try ck.run());
            defer res.deinit(testing.allocator);
            try th.expect_results_exact(&ref, &res);
            if (cfg_run.spill > 0 and ref.distinct >= cfg_run.spill) {
                try testing.expect(ck.disk_fp != null and ck.disk_fp.?.spill_count > 0);
            }
        }
    }
}

test "GeneralWorkerPool: lazy thread spawn and work-aware parallel frontier threshold" {
    if (comptime disk_store.is_wasm) return;
    const gpa = testing.allocator;
    const src =
        \\---- MODULE LazyPoolThresh ----
        \\EXTENDS Integers
        \\VARIABLES a, b, c
        \\Init == a = 0 /\ b = 0 /\ c = 0
        \\Next ==
        \\  \/ (a < 5 /\ a' = a + 1 /\ UNCHANGED <<b, c>>)
        \\  \/ (b < 5 /\ b' = b + 1 /\ UNCHANGED <<a, c>>)
        \\  \/ (c < 5 /\ c' = c + 1 /\ UNCHANGED <<a, b>>)
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";

    const opts1: types.CheckOptions = .{ .check_deadlock = false, .workers = 1 };
    const opts4: types.CheckOptions = .{ .check_deadlock = false, .workers = 4 };

    // 1. GeneralWorkerPool.create does not eagerly spawn OS threads; ensure_threads spawns once.
    {
        var m: th.Model = undefined;
        try th.open_model(&m, src, cfg);
        defer m.deinit();
        var ck = try th.init_checker(&m, opts4);
        defer ck.deinit();
        const pool = try GeneralWorkerPool.create(gpa, &ck, 4);
        defer pool.deinit();
        try testing.expectEqual(@as(u32, 0), pool.team.thread_count);
        try pool.ensure_threads();
        if (comptime builtin.target.os.tag != .freestanding) {
            try testing.expectEqual(@as(u32, 3), pool.team.thread_count);
        }
        try pool.ensure_threads();
        if (comptime builtin.target.os.tag != .freestanding) {
            try testing.expectEqual(@as(u32, 3), pool.team.thread_count);
        }
    }

    // 2. Small/medium packed spec with workers=4 stays serial (no pool spawn) and matches 1w.
    var m1: th.Model = undefined;
    try th.open_model(&m1, src, cfg);
    defer m1.deinit();
    var c1 = try th.init_checker(&m1, opts1);
    defer c1.deinit();
    const f1 = try c1.run();
    try testing.expectEqual(types.CheckStatus.ok, f1.status);
    try testing.expectEqual(@as(u32, 216), c1.count());

    var m4d: th.Model = undefined;
    try th.open_model(&m4d, src, cfg);
    defer m4d.deinit();
    var c4d = try th.init_checker(&m4d, opts4);
    defer c4d.deinit();
    const f4d = try c4d.run();
    try testing.expectEqual(types.CheckStatus.ok, f4d.status);
    try testing.expect(c4d.worker_pool == null);
    try testing.expectEqual(c1.count(), c4d.count());
    try testing.expectEqual(c1.generated, c4d.generated);

    // 3. Explicit low parallel_min_frontier activates pool + threads and matches 1w identically.
    var m4p: th.Model = undefined;
    try th.open_model(&m4p, src, cfg);
    defer m4p.deinit();
    var c4p = try th.init_checker(&m4p, opts4);
    defer c4p.deinit();
    c4p.parallel_min_frontier = 4;
    const f4p = try c4p.run();
    try testing.expectEqual(types.CheckStatus.ok, f4p.status);
    try testing.expect(c4p.worker_pool != null);
    if (comptime builtin.target.os.tag != .freestanding) {
        try testing.expectEqual(@as(u32, 3), c4p.worker_pool.?.team.thread_count);
    }
    try testing.expectEqual(c1.count(), c4p.count());
    try testing.expectEqual(c1.generated, c4p.generated);

    // 4. migrate_fast_fps_to_fps preserves zero and non-zero fingerprints and blocks re-entry.
    {
        var mf: th.Model = undefined;
        try th.open_model(&mf, src, cfg);
        defer mf.deinit();
        var ck = try th.init_checker(&mf, opts4);
        defer ck.deinit();
        ck.fps.deinit(gpa);
        ck.fast_fps = try FastFpSet128.init(gpa, 16);
        ck.fast_fps_active = true;
        try testing.expect(try ck.fast_fps.insert(gpa, .zero));
        for (1..12) |i| {
            const k: value.Fp128 = .{ .lo = @as(u64, i) * 31, .hi = @as(u64, i) * 97 };
            try testing.expect(try ck.fast_fps.insert(gpa, k));
        }
        try ck.migrate_fast_fps_to_fps();
        try testing.expect(!ck.fast_fps_active and ck.fast_fps_blocked);
        try testing.expectEqual(@as(u32, 12), ck.fps.size);
        try testing.expect(ck.fps.get(.zero) != null);
        for (1..12) |i| {
            const k: value.Fp128 = .{ .lo = @as(u64, i) * 31, .hi = @as(u64, i) * 97 };
            try testing.expect(ck.fps.get(k) != null);
        }
    }
}

test "v014: 64-ternary-var GF(2) XOR collision pair gets distinct u128 fps and exact delta" {
    const gpa = testing.allocator;
    const n_vars: usize = 64;
    var tla_buf: std.ArrayList(u8) = .empty;
    defer tla_buf.deinit(gpa);
    try tla_buf.appendSlice(gpa, "---- MODULE Gf2Xor64 ----\nVARIABLES ");
    for (0..n_vars) |i| {
        if (i > 0) try tla_buf.appendSlice(gpa, ", ");
        var tmp: [16]u8 = undefined;
        try tla_buf.appendSlice(gpa, std.fmt.bufPrint(&tmp, "v{d}", .{i}) catch unreachable);
    }
    try tla_buf.appendSlice(gpa, "\nInit == ");
    for (0..n_vars) |i| {
        if (i > 0) try tla_buf.appendSlice(gpa, " /\\ ");
        var tmp: [24]u8 = undefined;
        try tla_buf.appendSlice(gpa, std.fmt.bufPrint(&tmp, "v{d} = 0", .{i}) catch unreachable);
    }
    try tla_buf.appendSlice(gpa, "\nNext == ");
    for (0..n_vars) |i| {
        if (i > 0) try tla_buf.appendSlice(gpa, " /\\ ");
        var tmp: [32]u8 = undefined;
        try tla_buf.appendSlice(
            gpa,
            std.fmt.bufPrint(&tmp, "v{d}' = v{d}", .{ i, i }) catch unreachable,
        );
    }
    try tla_buf.appendSlice(gpa, "\n====\n");

    var m: th.Model = undefined;
    try th.open_model(&m, tla_buf.items, "INIT Init\nNEXT Next\n");
    defer m.deinit();
    var ck = try th.init_checker(&m, .{ .check_deadlock = false, .workers = 1 });
    defer ck.deinit();
    const pool = &m.env.pool;

    // Find a ternary value set {0, 1, k} whose 128 GF(2) delta vectors are linearly dependent.
    const v0 = try pool.mk_int(0);
    const v1 = try pool.mk_int(1);
    const fp0 = try Checker.fingerprint_value(pool, v0);
    const fp1 = try Checker.fingerprint_value(pool, v1);
    var v2: ValueId = none;
    var kernel: u128 = 0;
    var cand_k: i64 = 2;
    while (cand_k < 64 and kernel == 0) : (cand_k += 1) {
        v2 = try pool.mk_int(cand_k);
        const fp2 = try Checker.fingerprint_value(pool, v2);
        var basis_vec: [128]u128 = @splat(0);
        var basis_comb: [128]u128 = @splat(0);
        var i: usize = 0;
        while (i < n_vars and kernel == 0) : (i += 1) {
            const t0 = fp128_to_u128(var_term128(@intCast(i), fp0));
            const deltas = [_]u128{
                fp128_to_u128(var_term128(@intCast(i), fp1)) ^ t0,
                fp128_to_u128(var_term128(@intCast(i), fp2)) ^ t0,
            };
            for (deltas, 0..) |d0, sub| {
                var v = d0;
                var comb: u128 = @as(u128, 1) << @intCast(i * 2 + sub);
                while (v != 0) {
                    const bit: usize = @intCast(@ctz(v));
                    if (basis_vec[bit] == 0) {
                        basis_vec[bit] = v;
                        basis_comb[bit] = comb;
                        break;
                    }
                    v ^= basis_vec[bit];
                    comb ^= basis_comb[bit];
                }
                if (v == 0) {
                    kernel = comb;
                    break;
                }
            }
        }
    }
    try testing.expect(kernel != 0);

    var s0: [n_vars]ValueId = undefined;
    var s1: [n_vars]ValueId = undefined;
    var diffs: usize = 0;
    var xor0: u128 = 0;
    var xor1: u128 = 0;
    for (0..n_vars) |i| {
        const b0 = ((kernel >> @intCast(i * 2)) & 1) != 0;
        const b1 = ((kernel >> @intCast(i * 2 + 1)) & 1) != 0;
        if (!b0 and !b1) {
            s0[i] = v0;
            s1[i] = v0;
        } else if (b0 and !b1) {
            s0[i] = v0;
            s1[i] = v1;
        } else if (!b0 and b1) {
            s0[i] = v0;
            s1[i] = v2;
        } else {
            s0[i] = v1;
            s1[i] = v2;
        }
        if (s0[i] != s1[i]) diffs += 1;
        xor0 ^= fp128_to_u128(var_term128(@intCast(i), try Checker.fingerprint_value(pool, s0[i])));
        xor1 ^= fp128_to_u128(var_term128(@intCast(i), try Checker.fingerprint_value(pool, s1[i])));
    }
    // Confirm the pair is a genuine 128-bit GF(2) XOR collision, yet distinct under u128 +%!
    try testing.expect(diffs > 0);
    try testing.expectEqual(xor0, xor1);

    const k0 = try ck.fingerprint_full(&s0, 0);
    const k1 = try ck.fingerprint_full(&s1, 0);
    try testing.expect(!k0.acc.eql(k1.acc));
    try testing.expect(!k0.fp.eql(k1.fp));

    // Seed sid=0 with s0 and confirm incremental fingerprint_succ matches fingerprint_full.
    try ck.state_accs.append(gpa, k0.acc);
    try ck.states.appendSlice(gpa, &s0);
    try ck.parent.append(gpa, no_parent);
    try ck.level.append(gpa, 0);
    try ck.act.append(gpa, 0);
    ck.total_distinct = 1;
    ck.init_distinct = 1;
    var t_row = s0;
    t_row[0] = v2;
    t_row[17] = v1;
    t_row[63] = v2;
    const kd = try ck.fingerprint_succ(.{ .sid = 0, .lvl = 0, .s = &s0, .t = &t_row, .ai = 0 });
    const kf = try ck.fingerprint_full(&t_row, 0);
    try testing.expectEqual(kf.acc, kd.acc);
    try testing.expectEqual(kf.fp, kd.fp);
}

const PairResults = struct { r1: types.CheckResult, r4: types.CheckResult };

fn check_t434_pair(
    src: []const u8,
    cfg: []const u8,
    opts_a: types.CheckOptions,
    opts_b: types.CheckOptions,
    want_status: types.CheckStatus,
    want_depth: u32,
) !PairResults {
    var m: th.Model = undefined;
    try th.open_model(&m, src, cfg);
    defer m.deinit();
    var r1 = try m.check(opts_a);
    errdefer r1.deinit(testing.allocator);
    var r4 = try m.check(opts_b);
    errdefer r4.deinit(testing.allocator);
    try testing.expectEqual(want_status, r1.status);
    try testing.expectEqual(want_status, r4.status);
    try testing.expectEqual(want_depth, r1.depth);
    try testing.expectEqual(want_depth, r4.depth);
    return .{ .r1 = r1, .r4 = r4 };
}

test "t434: high-fanout fast_fps record_outdegree updates total_distinct first" {
    const src =
        \\---- MODULE HighFanoutFastFp ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x \in 1..32768
        \\Next == IF x = 1 THEN x' \in 32769..65537 ELSE x' = x
        \\====
    ;
    var p = try check_t434_pair(
        src,
        "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
        .{ .workers = 1, .check_deadlock = false },
        .{ .workers = 4, .check_deadlock = false },
        .ok,
        2,
    );
    defer p.r1.deinit(testing.allocator);
    defer p.r4.deinit(testing.allocator);
    try testing.expectEqual(@as(u64, 65537), p.r1.distinct);
    try testing.expectEqual(@as(u64, 65537), p.r4.distinct);
}

test "t434: parallel packed prioritizes level-lvl deadlock over lvl+1 inv violation" {
    const src =
        \\---- MODULE DeadlockVsInv ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x \in 1..32768
        \\Next == \/ /\ x = 1 /\ x' \in 1..1024
        \\        \/ /\ x \in {1,257} /\ x' = 0
        \\        \/ /\ x = 2 /\ x' = 32769
        \\        \/ /\ x = 32769 /\ x' = 32770
        \\        \/ /\ x \in 3..32768 /\ x' = x
        \\Inv == x <= 32769
        \\====
    ;
    var p = try check_t434_pair(
        src,
        "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        .{ .workers = 1 },
        .{ .workers = 4 },
        .deadlock,
        2,
    );
    defer p.r1.deinit(testing.allocator);
    defer p.r4.deinit(testing.allocator);
    var p_exact = try check_t434_pair(
        src,
        "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        .{ .workers = 1 },
        .{ .workers = 1, .exact_keys = true },
        .deadlock,
        2,
    );
    defer p_exact.r1.deinit(testing.allocator);
    defer p_exact.r4.deinit(testing.allocator);
    try testing.expectEqual(p_exact.r4.queue, p_exact.r1.queue);
}

test "t434: uncommitted_fps rollback log keeps depth and queue_adjust exact" {
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    const o1: types.CheckOptions = .{ .workers = 1, .check_deadlock = false };
    const o4: types.CheckOptions = .{ .workers = 4, .check_deadlock = false };
    const div_src =
        \\---- MODULE InvDivZeroReplay ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\Init == x \in 0..32767 /\ y = 0
        \\Next == y = 0 /\ y' = 1 /\ x' = x
        \\Inv == (y = 0) \/ (1 \div (y - 1) = 0)
        \\====
    ;
    var d = try check_t434_pair(div_src, cfg, o1, o4, .runtime_error, 2);
    defer d.r1.deinit(testing.allocator);
    defer d.r4.deinit(testing.allocator);

    const inv_src =
        \\---- MODULE InvZeroColReplay ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\Init == x \in 0..32767 /\ y = 0
        \\Next == y = 0 /\ y' = 1 /\ x' = x
        \\Inv == y = 0
        \\====
    ;
    var v = try check_t434_pair(inv_src, cfg, o1, o4, .invariant, 2);
    defer v.r1.deinit(testing.allocator);
    defer v.r4.deinit(testing.allocator);
    try testing.expectEqual(v.r1.distinct - 2, v.r1.queue);
    try testing.expectEqual(v.r1.queue, v.r4.queue);
    try testing.expectEqual(@as(u64, 32767), v.r4.queue);
}

test "t434: 1w action-property violation on seen state keeps depth == 1" {
    const src =
        \\---- MODULE ActPropSeenDepth ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x \in {0, 1}
        \\Next == x = 1 /\ x' = 0
        \\ActProp == [][x' > x]_<<x>>
        \\====
    ;
    var p = try check_t434_pair(
        src,
        "INIT Init\nNEXT Next\nPROPERTY ActProp\nCHECK_DEADLOCK FALSE\n",
        .{ .workers = 1, .check_deadlock = false },
        .{ .workers = 1, .exact_keys = true, .check_deadlock = false },
        .action_property,
        1,
    );
    defer p.r1.deinit(testing.allocator);
    defer p.r4.deinit(testing.allocator);
}

fn count_trace_states(trace_opt: ?[]const u8) usize {
    const txt = trace_opt orelse return 0;
    var count: usize = 0;
    var it = std.mem.splitScalar(u8, txt, '\n');
    while (it.next()) |line| {
        if (std.mem.startsWith(u8, line, "State ")) count += 1;
    }
    return count;
}

test "t434-r2 #1: parallel Next div-zero and Assert(FALSE) beat later deadlock" {
    const cases = [_]struct {
        src: []const u8,
        want: types.CheckStatus,
        eval_code: u16,
    }{
        .{
            .src =
            \\---- MODULE AdvNextDivZero ----
            \\EXTENDS Naturals
            \\VARIABLE x
            \\Init == x \in 1..32768
            \\Next == (x = 1 /\ x' = 1 \div (x - 1)) \/ (x \in 2..32767 /\ x' = x)
            \\====
            ,
            .want = .runtime_error,
            .eval_code = types.eval_code_spec,
        },
        .{
            .src =
            \\---- MODULE AdvAssertFalse ----
            \\EXTENDS Naturals, TLC
            \\VARIABLE x
            \\Init == x \in 1..32768
            \\Next == (x = 1 /\ Assert(FALSE, "boom") /\ x' = 0) \/ (x \in 2..32767 /\ x' = x)
            \\====
            ,
            .want = .assertion,
            .eval_code = 0,
        },
    };
    for (cases) |tc| {
        var p = try check_t434_pair(
            tc.src,
            "INIT Init\nNEXT Next\n",
            .{ .workers = 1 },
            .{ .workers = 4 },
            tc.want,
            1,
        );
        defer p.r1.deinit(testing.allocator);
        defer p.r4.deinit(testing.allocator);
        try testing.expectEqual(tc.eval_code, p.r1.eval_code);
        try testing.expectEqual(tc.eval_code, p.r4.eval_code);
    }
}

test "t434-r2 #2: serial level scan after parallel fast_fps catches shorter deadlock" {
    const body =
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x \in 1..32768
        \\Next == \/ (x = 1 /\ x' = 200000)
        \\        \/ (x \in 2..24 /\ x' = 100000 + x)
        \\        \/ (x \in 25..32768 /\ x' = x)
        \\        \/ (x \in 100002..100024 /\ x' = x + 100000)
        \\Con == x >= 0
        \\Inv == x < 200002
        \\====
    ;
    const cases = [_]struct { name: []const u8, cfg: []const u8 }{
        .{ .name = "AdvDeadlockVsInv17b", .cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n" },
        .{
            .name = "AdvDeadlockVsInvCon",
            .cfg = "INIT Init\nNEXT Next\nCONSTRAINT Con\nINVARIANT Inv\n",
        },
    };
    for (cases) |tc| {
        const src = try std.fmt.allocPrint(
            testing.allocator,
            "---- MODULE {s} ----\n{s}",
            .{ tc.name, body },
        );
        defer testing.allocator.free(src);
        var p = try check_t434_pair(
            src,
            tc.cfg,
            .{ .workers = 1 },
            .{ .workers = 4 },
            .deadlock,
            2,
        );
        defer p.r1.deinit(testing.allocator);
        defer p.r4.deinit(testing.allocator);
        try testing.expectEqual(@as(usize, 2), count_trace_states(p.r1.trace_text));
        try testing.expectEqual(@as(usize, 2), count_trace_states(p.r4.trace_text));
    }
}

test "t434-r2 #3/#4/#5: actprop seen depth, wide par deadlock, and batch depth" {
    const act_src =
        \\---- MODULE AdvActPropSeenDepthPar ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x \in 0..32767
        \\Next == (x = 1 /\ x' = 0) \/ (x # 1 /\ x' = x)
        \\ActProp == [][x' >= x]_<<x>>
        \\====
    ;
    var ap = try check_t434_pair(
        act_src,
        "INIT Init\nNEXT Next\nPROPERTY ActProp\nCHECK_DEADLOCK FALSE\n",
        .{ .workers = 1, .check_deadlock = false },
        .{ .workers = 4, .check_deadlock = false },
        .action_property,
        1,
    );
    defer ap.r1.deinit(testing.allocator);
    defer ap.r4.deinit(testing.allocator);

    const wide_cases = [_]struct { name: []const u8, branch: []const u8, only_4w: bool }{
        .{ .name = "AdvDeadlockVsInvWidePar3", .branch = "32770..40960", .only_4w = false },
        .{ .name = "AdvDeadlockVsInvWideParLate", .branch = "32769..40959", .only_4w = true },
    };
    for (wide_cases) |wc| {
        const src = try std.fmt.allocPrint(
            testing.allocator,
            "---- MODULE {s} ----\nEXTENDS Naturals\nVARIABLE x\n" ++
                "Init == x \\in 1..32768\nNext == (x = 1 /\\ x' \\in 32769..40960) \\/ " ++
                "(x \\in 2..32768 /\\ x' = x) \\/ (x \\in {s} /\\ x' = x + 100000)\n" ++
                "Inv == x < 200000\n====\n",
            .{ wc.name, wc.branch },
        );
        defer testing.allocator.free(src);
        var p = try check_t434_pair(
            src,
            "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            .{ .workers = if (wc.only_4w) 4 else 1 },
            .{ .workers = 4 },
            .deadlock,
            2,
        );
        defer p.r1.deinit(testing.allocator);
        defer p.r4.deinit(testing.allocator);
    }

    const batch_cases = [_]struct { name: []const u8, cfg: []const u8, want: types.CheckStatus }{
        .{
            .name = "AdvBatchDepthRollback2",
            .cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            .want = .invariant,
        },
        .{ .name = "AdvBatchDeadlockQueue", .cfg = "INIT Init\nNEXT Next\n", .want = .deadlock },
    };
    for (batch_cases) |bc| {
        const src = try std.fmt.allocPrint(
            testing.allocator,
            "---- MODULE {s} ----\nEXTENDS Naturals\nVARIABLE x\n" ++
                "Init == x \\in 0..19999\nNext == (x = 0 /\\ x' = 20000) \\/ " ++
                "(x = 1 /\\ x' = 20001) \\/ (x \\in 3..19999 /\\ x' = x)\n" ++
                "Inv == x < 20001\n====\n",
            .{bc.name},
        );
        defer testing.allocator.free(src);
        var p = try check_t434_pair(
            src,
            bc.cfg,
            .{ .workers = 1 },
            .{ .workers = 1, .exact_keys = true },
            bc.want,
            2,
        );
        defer p.r1.deinit(testing.allocator);
        defer p.r4.deinit(testing.allocator);
        try testing.expectEqual(@as(u64, 20002), p.r1.distinct);
        try testing.expectEqual(@as(u64, 20002), p.r4.distinct);
        try testing.expectEqual(p.r4.queue, p.r1.queue);
    }
}

test "t434-r3: scan_level_for_shorter_failure handles -deadlock, extra_row, and depth" {
    const base_no_dl =
        \\---- MODULE AdvSerialDivZeroNoDeadlockFlag ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x \in 1..32768
        \\Next == \/ (x \in 1..200 /\ (\E k \in 0..100 : k = 100) /\ x' = x)
        \\        \/ (x = 201 /\ x' = 200000) \/ (x \in 202..224 /\ x' = 99800 + x)
        \\        \/ (x \in 225..256 /\ x' = x) \/ (x \in 257..32768 /\ x' = 200000)
        \\        \/ (x \in 100002..100024 /\ x' = x + 100000)
        \\        \/ (x = 200000 /\ x' = 1 \div (x - 200000))
        \\Inv == x < 200002
        \\====
    ;
    var nd = try check_t434_pair(
        base_no_dl,
        "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        .{ .workers = 1, .check_deadlock = false },
        .{ .workers = 4, .check_deadlock = false },
        .runtime_error,
        2,
    );
    defer nd.r1.deinit(testing.allocator);
    defer nd.r4.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 2), count_trace_states(nd.r1.trace_text));
    try testing.expectEqual(@as(usize, 2), count_trace_states(nd.r4.trace_text));

    const extra_cases = [_]struct { name: []const u8, prop: []const u8, cfg: []const u8 }{
        .{
            .name = "AdvInvAssertVsDeadlock",
            .prop = "Inv == IF x >= 200002 THEN Assert(FALSE, \"inv\") ELSE TRUE",
            .cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        },
        .{
            .name = "AdvConDivZeroVsDeadlock",
            .prop = "Con == IF x >= 200002 THEN (1 \\div 0 = 0) ELSE x >= 0",
            .cfg = "INIT Init\nNEXT Next\nCONSTRAINT Con\n",
        },
        .{
            .name = "AdvActPropDivZeroVsDeadlock",
            .prop = "Act == [][IF x' >= 200002 THEN (1 \\div 0 = 0) ELSE TRUE]_<<x>>",
            .cfg = "INIT Init\nNEXT Next\nPROPERTY Act\n",
        },
    };
    for (extra_cases) |ec| {
        const src = try std.fmt.allocPrint(
            testing.allocator,
            "---- MODULE {s} ----\nEXTENDS Naturals, TLC\nVARIABLE x\n" ++
                "Init == x \\in 1..32768\n" ++
                "Next == \\/ (x \\in 1..200 /\\ (\\E k \\in 0..100 : k = 100) /\\ x' = x)\n" ++
                "\\/ (x = 201 /\\ x' = 200000) \\/ (x \\in 202..224 /\\ x' = 99800 + x)\n" ++
                "\\/ (x \\in 225..256 /\\ x' = x) \\/ (x \\in 257..32768 /\\ x' = 200000)\n" ++
                "\\/ (x \\in 100002..100024 /\\ x' = x + 100000)\n{s}\n====\n",
            .{ ec.name, ec.prop },
        );
        defer testing.allocator.free(src);
        var ep = try check_t434_pair(
            src,
            ec.cfg,
            .{ .workers = 1 },
            .{ .workers = 4 },
            .deadlock,
            2,
        );
        defer ep.r1.deinit(testing.allocator);
        defer ep.r4.deinit(testing.allocator);
        try testing.expectEqual(@as(usize, 2), count_trace_states(ep.r4.trace_text));
    }

    const rb_src =
        \\---- MODULE AdvScanDepthRollbackEarlierBatch ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x \in 1..32768
        \\Next == \/ (x \in 1..20 /\ x' = 32768 + x)
        \\        \/ (x \in 21..200 /\ (\E k \in 0..100 : k = 100) /\ x' = x)
        \\        \/ (x = 201 /\ x' = 0) \/ (x = 202 /\ x' = 32789)
        \\        \/ (x \in 203..256 /\ x' = x) \/ (x \in 257..32768 /\ x' = 0)
        \\        \/ (x \in 32769..32788 /\ x' = x + 100000) \/ (x = 32789 /\ x' = 999999)
        \\Inv == x < 999999
        \\====
    ;
    var rb = try check_t434_pair(
        rb_src,
        "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        .{ .workers = 1 },
        .{ .workers = 4 },
        .deadlock,
        3,
    );
    defer rb.r1.deinit(testing.allocator);
    defer rb.r4.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 2), count_trace_states(rb.r1.trace_text));
    try testing.expectEqual(@as(usize, 2), count_trace_states(rb.r4.trace_text));
}
