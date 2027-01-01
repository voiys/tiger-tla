//! Unit tests for Wave 2B Lane 7: packed direct_general (T1681), packed SYMMETRY + liveness
//! (T1682), frontier-only packed ALIAS replay (T1683), and interchangeable-atom certifier (T1624).
const std = @import("std");
const assert = std.debug.assert;
const testing = std.testing;
const gpa = testing.allocator;

const gb_dsym_canon = @import("general_bfs_dsym_canon.zig");
const gb_dsym_cert = @import("general_bfs_dsym_cert.zig");
const gb_psym_general = @import("general_bfs_psym_general.zig");
const gb_sym_util = @import("general_bfs_sym_util.zig");
const general_bfs = @import("general_bfs.zig");
const packed_row = @import("packed_row.zig");
const th = @import("general_bfs_test_helpers.zig");
const types = @import("types.zig");
const value = @import("value.zig");

const max_sym_elems = general_bfs.max_sym_elems;
const PermCell = gb_sym_util.PermCell;
const max_perm_cells = gb_sym_util.max_perm_cells;

fn check_packed_sym_parity(
    src: []const u8,
    cfg: []const u8,
    want_status: types.CheckStatus,
    check_deadlock: bool,
    expect_general: bool,
) anyerror!void {
    assert(src.len > 0);
    assert(cfg.len > 0);
    var m_ref: th.Model = undefined;
    try th.open_model(&m_ref, src, cfg);
    defer m_ref.deinit();
    var ref = try m_ref.check(.{ .exact_keys = true, .check_deadlock = check_deadlock });
    defer ref.deinit(gpa);
    try testing.expectEqual(want_status, ref.status);
    for ([_]u32{ 1, 4 }) |workers| {
        var m: th.Model = undefined;
        try th.open_model(&m, src, cfg);
        defer m.deinit();
        var ck = try th.init_checker(&m, .{
            .workers = workers,
            .check_deadlock = check_deadlock,
        });
        defer ck.deinit();
        ck.parallel_min_frontier = 1;
        var r = try ck.result(try ck.run());
        defer r.deinit(gpa);
        try th.expect_results_exact(&ref, &r);
        try testing.expect(ck.packed_active);
        try testing.expect(ck.packed_sym.active);
        try testing.expectEqual(expect_general, ck.packed_sym.general != null);
        if (expect_general) try testing.expectEqual(@as(u32, 0), ck.direct_sym.small_m);
    }
}

fn check_packed_general_parity(
    src: []const u8,
    cfg: []const u8,
    want_status: types.CheckStatus,
    check_deadlock: bool,
) anyerror!void {
    assert(src.len > 0);
    assert(cfg.len > 0);
    return check_packed_sym_parity(src, cfg, want_status, check_deadlock, true);
}

test "T1681: packed direct_general matches exact_keys on Sym(4) x Sym(3) (|G|=144) at w1 and w4" {
    const src =
        \\---- MODULE GeneralPacked144 ----
        \\EXTENDS TLC, Naturals, FiniteSets
        \\CONSTANTS Replicas, Values, NoneVal
        \\VARIABLES msgs, votes, dec, last
        \\Sym == Permutations(Replicas) \cup Permutations(Values)
        \\Init ==
        \\  /\ msgs = {}
        \\  /\ votes = {}
        \\  /\ dec = NoneVal
        \\  /\ last = [r \in Replicas |-> NoneVal]
        \\Propose ==
        \\  \E r \in Replicas, v \in Values :
        \\    /\ Cardinality(msgs) < 2
        \\    /\ last[r] = NoneVal
        \\    /\ msgs' = msgs \cup {[acc |-> r, val |-> v]}
        \\    /\ votes' = votes \cup {r}
        \\    /\ last' = [last EXCEPT ![r] = v]
        \\    /\ dec' = IF dec = NoneVal THEN v ELSE dec
        \\Stutter == UNCHANGED <<msgs, votes, dec, last>>
        \\Next == Propose \/ Stutter
        \\TypeOK == /\ votes \subseteq Replicas
        \\          /\ dec \in Values \cup {NoneVal}
        \\          /\ last \in [Replicas -> Values \cup {NoneVal}]
        \\Monotonic == [][dec = NoneVal \/ dec' = dec]_<<msgs, votes, dec, last>>
        \\====
    ;
    const cfg =
        \\CONSTANTS
        \\  Replicas = {r1, r2, r3, r4}
        \\  Values = {v1, v2, v3}
        \\  NoneVal = none0
        \\INIT Init
        \\NEXT Next
        \\SYMMETRY Sym
        \\INVARIANT TypeOK
        \\PROPERTY Monotonic
        \\CHECK_DEADLOCK FALSE
        \\
    ;
    try check_packed_general_parity(src, cfg, .ok, false);
    // Also verify bit-identical Fp128 between packed general fingerprint_full and unpacked
    // direct_sym.canonical_fp on live frontier rows.
    var m: th.Model = undefined;
    try th.open_model(&m, src, cfg);
    defer m.deinit();
    var ck = try th.init_checker(&m, .{ .workers = 1, .check_deadlock = false, .dfid_depth = 2 });
    defer ck.deinit();
    const f = try ck.run();
    try testing.expectEqual(types.CheckStatus.ok, f.status);
    try testing.expect(ck.packed_active);
    try testing.expect(ck.packed_sym.general != null);
    const stride: usize = ck.packed_schema.total_slots;
    const curr = ck.frontier.?.curr_packed.items;
    try testing.expect(curr.len >= stride);
    var mat: [packed_row.max_vars]value.ValueId = undefined;
    const dispatch = @import("general_bfs_dispatch.zig");
    var off: usize = 0;
    while (off < curr.len) : (off += stride) {
        const slots = curr[off..][0..stride];
        const p_fp = try gb_psym_general.fingerprint_full(
            &ck,
            &ck.packed_schema,
            &ck.packed_leaves,
            &ck.packed_sym,
            null,
            slots,
        );
        const u_row = try dispatch.materialize_row_buf(
            &ck.packed_schema,
            &ck.packed_leaves,
            null,
            &ck.env.pool,
            slots,
            &mat,
        );
        const u_fp = (try ck.direct_sym.canonical_fp(&ck, u_row)).?;
        try testing.expect(p_fp.eql(u_fp));
        m.env.reset_scratch();
    }
}

test "T1681: packed direct_general handles Sym(9) including >256 perm fallback at w1 and w4" {
    const src =
        \\---- MODULE GeneralPackedSym9 ----
        \\EXTENDS TLC, Naturals, FiniteSets
        \\CONSTANT Nodes
        \\VARIABLES active, pairs, leader
        \\Sym == Permutations(Nodes)
        \\Init == active = {} /\ pairs = {} /\ leader \in Nodes
        \\AddNode ==
        \\  /\ Cardinality(active) < 2
        \\  /\ \E n \in Nodes \ active :
        \\       /\ active' = active \cup {n}
        \\       /\ pairs' = pairs \cup {<<n, leader>>}
        \\       /\ UNCHANGED leader
        \\Next == AddNode \/ UNCHANGED <<active, pairs, leader>>
        \\====
    ;
    const cfg =
        \\CONSTANT Nodes = {n1, n2, n3, n4, n5, n6, n7, n8, n9}
        \\INIT Init
        \\NEXT Next
        \\SYMMETRY Sym
        \\CHECK_DEADLOCK FALSE
        \\
    ;
    try check_packed_general_parity(src, cfg, .ok, false);
}

test "T1681: packed direct_general self-loop preserves implied_actions and action constraints" {
    const err_src =
        \\---- MODULE GeneralSelfLoopProp ----
        \\EXTENDS TLC, Integers
        \\CONSTANTS A, B
        \\VARIABLES x, y
        \\Sym == Permutations(A) \cup Permutations(B)
        \\Init == x \in A /\ y \in B
        \\Next == UNCHANGED <<x, y>>
        \\BadActProp == [][1 \div 0 = 0]_<<x, y>>
        \\====
    ;
    const err_cfg =
        \\CONSTANTS
        \\  A = {a1, a2, a3, a4}
        \\  B = {b1, b2, b3}
        \\INIT Init
        \\NEXT Next
        \\SYMMETRY Sym
        \\PROPERTY BadActProp
        \\CHECK_DEADLOCK FALSE
        \\
    ;
    var m_err: th.Model = undefined;
    try th.open_model(&m_err, err_src, err_cfg);
    defer m_err.deinit();
    var ref_err = try m_err.check(.{ .exact_keys = true, .check_deadlock = false });
    defer ref_err.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.runtime_error, ref_err.status);
    for ([_]u32{ 1, 4 }) |workers| {
        var m: th.Model = undefined;
        try th.open_model(&m, err_src, err_cfg);
        defer m.deinit();
        var ck = try th.init_checker(&m, .{ .workers = workers, .check_deadlock = false });
        defer ck.deinit();
        ck.parallel_min_frontier = 1;
        var r = try ck.result(try ck.run());
        defer r.deinit(gpa);
        try testing.expect(ck.packed_active and ck.packed_sym.general != null);
        try testing.expectEqual(ref_err.status, r.status);
        try testing.expectEqual(ref_err.distinct, r.distinct);
        try testing.expectEqual(ref_err.depth, r.depth);
        try testing.expect(std.mem.indexOf(u8, r.message.?, "\\div is 0") != null);
    }
    // Also verify ACTION_CONSTRAINT disabling a literal self-loop is not bypassed.
    const ac_src =
        \\---- MODULE GeneralSelfLoopAC ----
        \\EXTENDS TLC, Naturals
        \\CONSTANTS A, B
        \\VARIABLES x, y
        \\Sym == Permutations(A) \cup Permutations(B)
        \\Init == x \in A /\ y \in B
        \\Next == UNCHANGED <<x, y>>
        \\NoStutter == x' # x
        \\====
    ;
    const ac_cfg =
        \\CONSTANTS
        \\  A = {a1, a2, a3, a4}
        \\  B = {b1, b2, b3}
        \\INIT Init
        \\NEXT Next
        \\SYMMETRY Sym
        \\ACTION_CONSTRAINT NoStutter
        \\CHECK_DEADLOCK FALSE
        \\
    ;
    try check_packed_general_parity(ac_src, ac_cfg, .ok, false);
}

test "T1681: packed SYMMETRY + CONSTRAINT promotes pending leaves cleanly" {
    const src =
        \\---- MODULE SymConstraintPromote ----
        \\EXTENDS TLC, Naturals, FiniteSets
        \\CONSTANTS A, B
        \\VARIABLES bag, step
        \\Sym == Permutations(A) \cup Permutations(B)
        \\Init == bag = {} /\ step = 0
        \\Next == /\ step < 2
        \\        /\ \E a \in A, b \in B :
        \\             /\ bag' = bag \cup {<<a, b, step>>}
        \\             /\ step' = step + 1
        \\Bound == Cardinality(bag) <= 2
        \\====
    ;
    // direct_small (|G| = 12 <= 48) + CONSTRAINT exercises check_serial_constraints_and_promote
    // followed by admit_successor without aliasing `promoted`.
    const small_cfg = "CONSTANTS A = {a1,a2,a3} B = {b1,b2}\nINIT Init\nNEXT Next\n" ++
        "SYMMETRY Sym\nCONSTRAINT Bound\nCHECK_DEADLOCK FALSE\n";
    try check_packed_sym_parity(src, small_cfg, .ok, false, false);
    // direct_general (|G| = 144 > 48) + CONSTRAINT defers promotion into admit_successor.
    const gen_cfg = "CONSTANTS A = {a1,a2,a3,a4} B = {b1,b2,b3}\nINIT Init\nNEXT Next\n" ++
        "SYMMETRY Sym\nCONSTRAINT Bound\nCHECK_DEADLOCK FALSE\n";
    try check_packed_sym_parity(src, gen_cfg, .ok, false, true);
}

test "T1683: frontier-only packed ALIAS counterexample replay with TLCGet(level) at w1 and w4" {
    const src =
        \\---- MODULE AliasFrontier ----
        \\EXTENDS Naturals, TLC
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 10
        \\Next == x < 5 /\ x' = x + 1 /\ y' = y + 2
        \\Inv == x < 4
        \\A == [lvl |-> TLCGet("level"), cur_x |-> x, nxt_x |-> x', sum |-> x + y]
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nALIAS A\n";
    var m_ref: th.Model = undefined;
    try th.open_model(&m_ref, src, cfg);
    defer m_ref.deinit();
    var ref = try m_ref.check(.{ .exact_keys = true });
    defer ref.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, ref.status);
    try testing.expect(ref.trace_text != null);
    for ([_]u32{ 1, 4 }) |workers| {
        var m: th.Model = undefined;
        try th.open_model(&m, src, cfg);
        defer m.deinit();
        var ck = try th.init_checker(&m, .{ .workers = workers });
        defer ck.deinit();
        ck.parallel_min_frontier = 1;
        var r = try ck.result(try ck.run());
        defer r.deinit(gpa);
        try testing.expect(ck.packed_active);
        try testing.expect(ck.frontier != null);
        try th.expect_results_exact(&ref, &r);
        try testing.expectEqualStrings(ref.trace_text.?, r.trace_text.?);
        // Verify exact 1-indexed TLCGet("level") progression in ALIAS output.
        for ([_][]const u8{
            "lvl = 1\n",
            "lvl = 2\n",
            "lvl = 3\n",
            "lvl = 4\n",
            "lvl = 5\n",
        }) |needle| {
            try testing.expect(std.mem.indexOf(u8, r.trace_text.?, needle) != null);
        }
    }
}

fn run_cert_case(
    ck: *general_bfs.Checker,
    row: []const value.ValueId,
) anyerror!struct { p_orig: u32, p_used: u32, fp_cert: value.Fp128, fp_raw: value.Fp128 } {
    assert(row.len == ck.n);
    assert(ck.direct_sym.active());
    const ds = &ck.direct_sym;
    const used_mask = (try ds.flatten_row(ck, row)).?;
    const color = &ds.color_buf;
    const order = &ds.order_buf;
    try ds.refine_colors(ck.gpa, used_mask, color, order);
    var fwd_raw: [max_sym_elems]u8 = @splat(0);
    var cells_raw: [max_perm_cells]PermCell = undefined;
    var n_raw: usize = 0;
    const p_orig = ds.build_perm_cells(used_mask, color, order, &fwd_raw, &cells_raw, &n_raw);
    assert(p_orig <= 256);
    var fwd_cert = fwd_raw;
    var cells_cert = cells_raw;
    var n_cert = n_raw;
    const p_used = gb_dsym_cert.certify_interchangeable_cells(
        ds,
        &ck.env.pool,
        null,
        null,
        &cells_cert,
        &n_cert,
        &fwd_cert,
        p_orig,
    );
    const fp_cert = (try gb_dsym_canon.solve_flat_canonical_fp(
        ds,
        ck.gpa,
        used_mask,
        &ck.env.pool,
        null,
        null,
    )).?;
    // Independently evaluate all p_orig permutations without the certifier.
    try gb_sym_util.ensure_len_uninit(ck.gpa, &ds.fp_buf, ds.flat_nodes.items.len);
    var best: value.Fp128 = .{ .lo = std.math.maxInt(u64), .hi = std.math.maxInt(u64) };
    var rank: u32 = 0;
    while (rank < p_orig) : (rank += 1) {
        var rem = rank;
        for (cells_raw[0..n_raw]) |pc| {
            const fac: u32 = switch (pc.len) {
                2 => 2,
                3 => 6,
                4 => 24,
                5 => 120,
                else => unreachable,
            };
            general_bfs.DirectSym.apply_cell_perm(
                pc.len,
                rem % fac,
                pc.src[0..pc.len],
                pc.dst_start,
                &fwd_raw,
            );
            rem /= fac;
        }
        const cand = ds.fp_flat_permuted(&fwd_raw);
        if (cand.hi < best.hi or (cand.hi == best.hi and cand.lo < best.lo)) best = cand;
    }
    const fp_raw = @import("general_bfs_fast_fpset.zig").mix128(best);
    return .{ .p_orig = p_orig, .p_used = p_used, .fp_cert = fp_cert, .fp_raw = fp_raw };
}

test "T1624: interchangeable-atom certifier drops uniform fcn cells and preserves non-uniform" {
    const src =
        \\---- MODULE CertTest ----
        \\EXTENDS TLC
        \\CONSTANTS A, B
        \\VARIABLES v0, v1
        \\Sym == Permutations(A) \cup Permutations(B)
        \\Init == v0 = 0 /\ v1 = 0
        \\Next == UNCHANGED <<v0, v1>>
        \\====
    ;
    const cfg = "CONSTANTS A = {a1,a2,a3,a4} B = {b1,b2,b3}\nINIT Init\nNEXT Next\nSYMMETRY Sym\n";
    var m: th.Model = undefined;
    try th.open_model(&m, src, cfg);
    defer m.deinit();
    var ck = try th.init_checker(&m, .{});
    defer ck.deinit();
    try ck.load_symmetry();
    const pool = &m.env.pool;
    var a: [4]value.ValueId = undefined;
    var b: [3]value.ValueId = undefined;
    for ([_][]const u8{ "a1", "a2", "a3", "a4" }, 0..) |nm, i| {
        a[i] = try pool.mk_model(m.env.strings.lookup(nm).?);
    }
    for ([_][]const u8{ "b1", "b2", "b3" }, 0..) |nm, i| {
        b[i] = try pool.mk_model(m.env.strings.lookup(nm).?);
    }
    const z0 = try pool.mk_int(0);
    const z1 = try pool.mk_int(1);
    // 1. Positive: uniform fcn on A (24 -> 1) and nested uniform fcn on A x B (144 -> 1).
    const f_unif_a = try pool.mk_fcn_pairs(&a, &.{ z0, z0, z0, z0 });
    const f_unif_b = try pool.mk_fcn_pairs(&b, &.{ z1, z1, z1 });
    const c1 = try run_cert_case(&ck, &.{ f_unif_a, f_unif_b });
    try testing.expectEqual(@as(u32, 144), c1.p_orig);
    try testing.expectEqual(@as(u32, 1), c1.p_used);
    try testing.expect(c1.fp_cert.eql(c1.fp_raw));
    // 2. Positive nested: [a \in A |-> [b \in B |-> 1]] also reduces 144 -> 1.
    const f_nested = try pool.mk_fcn_pairs(&a, &.{ f_unif_b, f_unif_b, f_unif_b, f_unif_b });
    const c2 = try run_cert_case(&ck, &.{ f_nested, z0 });
    try testing.expectEqual(@as(u32, 144), c2.p_orig);
    try testing.expectEqual(@as(u32, 1), c2.p_used);
    try testing.expect(c2.fp_cert.eql(c2.fp_raw));
    // 3. Negative: value-position atoms (derangement / cycle) must NOT be dropped.
    const f_cycle = try pool.mk_fcn_pairs(&a, &.{ a[1], a[2], a[3], a[0] });
    const c3 = try run_cert_case(&ck, &.{ f_cycle, f_unif_b });
    try testing.expectEqual(@as(u32, 144), c3.p_orig);
    try testing.expectEqual(@as(u32, 24), c3.p_used);
    try testing.expect(c3.fp_cert.eql(c3.fp_raw));
    // 4. Negative: atoms appearing in a set or tuple must NOT be dropped.
    const set_a = try pool.mk_set(&a);
    const c4 = try run_cert_case(&ck, &.{ f_unif_a, set_a });
    try testing.expectEqual(@as(u32, 24), c4.p_orig);
    try testing.expectEqual(@as(u32, 24), c4.p_used);
    try testing.expect(c4.fp_cert.eql(c4.fp_raw));
    // 5. Partial uniform cell: {a1,a2} -> 0, {a3,a4} -> 1 (both 2-cells drop 4 -> 1!).
    const f_split = try pool.mk_fcn_pairs(&a, &.{ z0, z0, z1, z1 });
    const c5 = try run_cert_case(&ck, &.{ f_split, z0 });
    try testing.expectEqual(@as(u32, 4), c5.p_orig);
    try testing.expectEqual(@as(u32, 1), c5.p_used);
    try testing.expect(c5.fp_cert.eql(c5.fp_raw));
}
