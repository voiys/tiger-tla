//! Unit tests for `packed_row.zig`.
const std = @import("std");
const assert = std.debug.assert;
const intern = @import("intern.zig");
const value = @import("value.zig");
const packed_row = @import("packed_row.zig");

const testing = std.testing;
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const Fp128 = value.Fp128;
const none = value.none;
const LeafId = packed_row.LeafId;
const local_leaf_bit = packed_row.local_leaf_bit;
const max_flat_slots = packed_row.max_flat_slots;
const max_range_caches = packed_row.max_range_caches;
const BitsetUniv = packed_row.BitsetUniv;
const PackedSchema = packed_row.PackedSchema;
const PackedLeafPool = packed_row.PackedLeafPool;
const WorkerLeafBuf = packed_row.WorkerLeafBuf;
const LeafRangeCache = packed_row.LeafRangeCache;
const PackedRowStore = packed_row.PackedRowStore;
const pack_node_master = packed_row.pack_node_master;
const materialize_node = packed_row.materialize_node;
const slot_fp_full = packed_row.slot_fp_full;
const slot_fp_delta = packed_row.slot_fp_delta;
const slot_term_u128 = packed_row.slot_term_u128;

test "packed_row: schema inference and pack/materialize round trip across shapes" {
    var strs: intern.StringPool = undefined;
    try strs.init_in_place(testing.allocator);
    defer strs.deinit(testing.allocator);
    var pool: ValuePool = undefined;
    try pool.init_in_place(testing.allocator, &strs);
    defer pool.deinit();

    const n1 = try pool.mk_int(1);
    const n2 = try pool.mk_int(2);
    const n3 = try pool.mk_int(3);
    const n0 = try pool.mk_int(0);
    const v0 = try pool.promote(
        try pool.mk_fcn_sorted(.scratch, &.{ n1, n2, n3 }, &.{ n1, n2, n3 }),
    );
    const r0 = try pool.mk_fcn_sorted(.scratch, &.{ n1, n2, n3 }, &.{ n0, n1, n2 });
    const r1 = try pool.mk_fcn_sorted(.scratch, &.{ n1, n2, n3 }, &.{ n2, n0, n1 });
    const r2 = try pool.mk_fcn_sorted(.scratch, &.{ n1, n2, n3 }, &.{ n1, n2, n0 });
    const v1 = try pool.promote(
        try pool.mk_fcn_sorted(.scratch, &.{ n1, n2, n3 }, &.{ r0, r1, r2 }),
    );

    const fa = try strs.intern(testing.allocator, "a");
    const fb = try strs.intern(testing.allocator, "b");
    const s1 = try pool.mk_set(&.{n1});
    const rec0 = try pool.mk_record(&.{ fa, fb }, &.{ n0, pool.empty_set });
    const rec1 = try pool.mk_record(&.{ fa, fb }, &.{ n1, s1 });
    const rec2 = try pool.mk_record(&.{ fa, fb }, &.{ n2, pool.empty_set });
    const v2 = try pool.promote(try pool.mk_fcn_sorted(
        .scratch,
        &.{ n0, n1, n2 },
        &.{ rec0, rec1, rec2 },
    ));

    const m1 = try pool.mk_model(try strs.intern(testing.allocator, "m1"));
    const m2 = try pool.mk_model(try strs.intern(testing.allocator, "m2"));
    const v3 = try pool.promote(try pool.mk_fcn_sorted(.scratch, &.{ m1, m2 }, &.{ n1, n2 }));
    const v4 = try pool.promote(s1);
    pool.reset_scratch();

    const init_row = [_]ValueId{ v0, v1, v2, v3, v4 };
    var schema = try PackedSchema.infer_from_inits(testing.allocator, &pool, &init_row, 5);
    defer schema.deinit(testing.allocator);
    try testing.expect(schema.active);
    try testing.expectEqual(@as(u16, 21), schema.total_slots);

    var leaves: PackedLeafPool = .empty;
    defer leaves.deinit(testing.allocator);
    var slots: [max_flat_slots]LeafId = undefined;
    for (init_row, 0..) |val, vi| {
        const st = schema.var_slot_start[vi];
        const cnt = schema.var_slot_count[vi];
        try pack_node_master(
            &schema,
            &leaves,
            testing.allocator,
            &pool,
            schema.var_roots[vi],
            val,
            slots[st..][0..cnt],
        );
    }

    for (init_row, 0..) |val, vi| {
        const st = schema.var_slot_start[vi];
        const cnt = schema.var_slot_count[vi];
        const mat = try materialize_node(
            &schema,
            &leaves,
            null,
            &pool,
            schema.var_roots[vi],
            slots[st..][0..cnt],
        );
        try testing.expect(try pool.value_eq(val, mat));
    }

    const bad_v3 = try pool.mk_fcn_sorted(.scratch, &.{ n1, n2 }, &.{ n1, n2 });
    const res = pack_node_master(
        &schema,
        &leaves,
        testing.allocator,
        &pool,
        schema.var_roots[3],
        bad_v3,
        slots[schema.var_slot_start[3]..][0..schema.var_slot_count[3]],
    );
    try testing.expectError(error.ShapeMismatch, res);
}

test "packed_row: slot_fp_delta matches slot_fp_full across mutation orders" {
    const gpa = testing.allocator;
    var strs: intern.StringPool = undefined;
    try strs.init_in_place(gpa);
    defer strs.deinit(gpa);
    var pool: ValuePool = undefined;
    try pool.init_in_place(gpa, &strs);
    defer pool.deinit();
    const fx = try strs.intern(gpa, "x");
    const fy = try strs.intern(gpa, "y");
    const n1 = try pool.mk_int(1);
    const n2 = try pool.mk_int(2);
    const r0 = try pool.mk_record_sorted(.scratch, &.{ fx, fy }, &.{ n1, n2 });
    const f0 = try pool.mk_fcn_sorted(.scratch, &.{ n1, n2 }, &.{ r0, r0 });
    const p0 = try pool.promote(f0);
    var schema = try PackedSchema.infer_from_inits(gpa, &pool, &.{p0}, 1);
    defer schema.deinit(gpa);
    try testing.expect(schema.active and schema.total_slots == 4);
    const s1x = schema.resolve_field_leaf_slot(&pool, 0, n1, fx);
    const s2y = schema.resolve_field_leaf_slot(&pool, 0, n2, fy);
    try testing.expect(s1x != null and s2y != null and s1x.? != s2y.?);
    var leaves: PackedLeafPool = .empty;
    defer leaves.deinit(gpa);
    var row0: [4]LeafId = undefined;
    try pack_node_master(&schema, &leaves, gpa, &pool, schema.var_roots[0], p0, &row0);
    const l9 = try leaves.intern_perm(gpa, &pool, try pool.promote(try pool.mk_int(9)));
    const l7 = try leaves.intern_perm(gpa, &pool, try pool.promote(try pool.mk_int(7)));
    const acc0 = slot_fp_full(&schema, &leaves, &row0);
    var row_a = row0;
    row_a[s1x.?] = l9;
    const d_a = slot_fp_delta(&schema, &leaves, null, &row0, &row_a, acc0);
    var row_ab = row_a;
    row_ab[s2y.?] = l7;
    const d_ab = slot_fp_delta(&schema, &leaves, null, &row_a, &row_ab, d_a.acc);
    var row_b = row0;
    row_b[s2y.?] = l7;
    const d_b = slot_fp_delta(&schema, &leaves, null, &row0, &row_b, acc0);
    const d_ba = slot_fp_delta(&schema, &leaves, null, &row_b, &row_ab, d_b.acc);
    try testing.expect(d_ab.acc.eql(d_ba.acc));
    try testing.expect(d_ab.acc.eql(slot_fp_full(&schema, &leaves, &row_ab)));
    try testing.expectEqual(@as(u64, 1), d_ab.changed_mask);
}

test "packed_row: LeafRangeCache.sync handles shorter EvalFailed err_msg without panicking" {
    const gpa = testing.allocator;
    var strs: intern.StringPool = undefined;
    try strs.init_in_place(gpa);
    defer strs.deinit(gpa);
    var pool: ValuePool = undefined;
    try pool.init_in_place(gpa, &strs);
    defer pool.deinit();

    const fmbal = try strs.intern(gpa, "mbal");
    const n0 = try pool.mk_int(0);
    const rec = try pool.promote(try pool.mk_record_sorted(.scratch, &.{fmbal}, &.{n0}));
    const s_ab = try pool.mk_str(try strs.intern(gpa, "aborted"));
    const s_pr = try pool.mk_str(try strs.intern(gpa, "prepared"));
    const str_set = try pool.promote(try pool.mk_set_sorted(.scratch, &.{ s_ab, s_pr }));

    var leaves: PackedLeafPool = .empty;
    defer leaves.deinit(gpa);
    const lid = try leaves.intern_perm(gpa, &pool, rec);

    // Seed a stale err_msg longer than cmp_fail writes (~55 bytes) before sync runs.
    try pool.msg_text(&@as([140]u8, @splat('x')));
    var cache: LeafRangeCache = .empty;
    defer cache.deinit(gpa);
    const zero_masks: [max_range_caches]u64 = @splat(0);
    try cache.sync(gpa, &pool, &leaves, &.{str_set}, &zero_masks);
    try testing.expectEqual(LeafRangeCache.fallback, cache.query(0, lid));
}

test "packed_row: bitset_set pack, materialize, fp, masked scan, and bit-31 delta" {
    const gpa = testing.allocator;
    var strs: intern.StringPool = undefined;
    try strs.init_in_place(gpa);
    defer strs.deinit(gpa);
    var pool: ValuePool = undefined;
    try pool.init_in_place(gpa, &strs);
    defer pool.deinit();

    var elems: [36]ValueId = undefined;
    for (0..36) |i| elems[i] = try pool.mk_int(@intCast(i));
    const univ = try pool.promote(try pool.mk_set(&elems));
    const s0 = try pool.promote(try pool.mk_set(&.{ elems[0], elems[31], elems[35] }));
    const s1 = try pool.promote(try pool.mk_set(&.{ elems[0], elems[35] }));
    const bad = try pool.promote(try pool.mk_set(&.{try pool.mk_int(99)}));
    pool.reset_scratch();

    const init_row = [_]ValueId{ s0, elems[0] };
    const univs = [_]ValueId{ univ, none };
    var schema = try PackedSchema.infer_from_inits_with_univs(gpa, &pool, &init_row, 2, &univs);
    defer schema.deinit(gpa);
    try testing.expect(schema.active and schema.has_raw_slots);
    try testing.expectEqual(@as(u16, 2), schema.var_slot_count[0]);

    var leaves: PackedLeafPool = .empty;
    defer leaves.deinit(gpa);
    var r0: [3]LeafId = undefined;
    var r1: [3]LeafId = undefined;
    try pack_node_master(&schema, &leaves, gpa, &pool, schema.var_roots[0], s0, r0[0..2]);
    try pack_node_master(&schema, &leaves, gpa, &pool, schema.var_roots[1], elems[0], r0[2..3]);
    try pack_node_master(&schema, &leaves, gpa, &pool, schema.var_roots[0], s1, r1[0..2]);
    r1[2] = r0[2];
    try testing.expect((r0[0] & local_leaf_bit) != 0);
    var r_bad: [2]LeafId = undefined;
    try testing.expectError(
        error.ShapeMismatch,
        pack_node_master(&schema, &leaves, gpa, &pool, schema.var_roots[0], bad, &r_bad),
    );

    const fp0 = slot_fp_full(&schema, &leaves, &r0);
    const fp1 = slot_fp_full(&schema, &leaves, &r1);
    const delta = slot_fp_delta(&schema, &leaves, null, &r0, &r1, fp0);
    try testing.expect(delta.acc.eql(fp1));
    try testing.expectEqual(@as(u64, 1), delta.changed_mask);

    const mat0 = try materialize_node(&schema, &leaves, null, &pool, schema.var_roots[0], r0[0..2]);
    try testing.expect(try pool.value_eq(mat0, s0));
    const mask = [_]LeafId{ local_leaf_bit, 0 };
    try testing.expectEqual(@as(?u16, 31), BitsetUniv.next_set_bit_masked(r0[0..2], &mask, 0));
    try testing.expectEqual(@as(?u16, null), BitsetUniv.next_set_bit_masked(r0[0..2], &mask, 32));
}

fn run_row_store_widen(gpa: std.mem.Allocator) error{OutOfMemory}!void {
    var st = PackedRowStore.init(3, false);
    defer st.deinit(gpa);
    assert(st.width == .w8);
    try st.append_row(gpa, &.{ 1, 2, 255 });
    try st.append_row(gpa, &.{ 0, 256, 4096 });
    assert(st.width == .w16);
    try st.append_row(gpa, &.{ 7, 70_000, local_leaf_bit | 5 });
    assert(st.width == .w32);
    assert(st.count == 3);
    var buf: [max_flat_slots]LeafId = undefined;
    if (!std.mem.eql(LeafId, st.read_row(0, &buf), &.{ 1, 2, 255 })) unreachable;
    if (!std.mem.eql(LeafId, st.read_row(1, &buf), &.{ 0, 256, 4096 })) unreachable;
    if (!std.mem.eql(LeafId, st.read_row(2, &buf), &.{ 7, 70_000, local_leaf_bit | 5 })) {
        unreachable;
    }
    var direct = PackedRowStore.init(2, false);
    defer direct.deinit(gpa);
    try direct.append_row(gpa, &.{ 3, 4 });
    try direct.append_row(gpa, &.{ 100_000, 9 });
    assert(direct.width == .w32);
    assert(direct.count == 2);
}

test "packed_row: PackedRowStore adaptive widening w8->w16->w32 and OOM safety" {
    try testing.checkAllAllocationFailures(testing.allocator, run_row_store_widen, .{});
    var raw_st = PackedRowStore.init(2, true);
    defer raw_st.deinit(testing.allocator);
    try testing.expectEqual(PackedRowStore.Width.w32, raw_st.width);
    try raw_st.append_row(testing.allocator, &.{ 10, local_leaf_bit | 1 });
    var buf: [max_flat_slots]LeafId = undefined;
    try testing.expectEqualSlices(LeafId, &.{ 10, local_leaf_bit | 1 }, raw_st.read_row(0, &buf));
    raw_st.clear();
    try testing.expectEqual(@as(u32, 0), raw_st.count);
}

test "packed_row: WorkerLeafBuf O(1) hash growth, find_local, reset, and epoch" {
    const gpa = testing.allocator;
    var strs: intern.StringPool = undefined;
    try strs.init_in_place(gpa);
    defer strs.deinit(gpa);
    var pool: ValuePool = undefined;
    try pool.init_in_place(gpa, &strs);
    defer pool.deinit();

    var wb: WorkerLeafBuf = .empty;
    defer wb.deinit(gpa);
    var vids: [160]ValueId = undefined;
    var fps: [160]Fp128 = undefined;
    for (0..160) |i| {
        vids[i] = try pool.promote(try pool.mk_int(@intCast(i + 1000)));
        fps[i] = try pool.value_fp(vids[i]);
        const lid = try wb.append_local(gpa, vids[i], vids[i], fps[i]);
        try testing.expectEqual(local_leaf_bit | @as(LeafId, @intCast(i)), lid);
    }
    try testing.expect(wb.fp_table.buckets.len >= 512);
    wb.next_parent();
    for (0..160) |i| {
        const hit = try wb.find_local(&pool, &pool.arenas[0], vids[i], fps[i]);
        try testing.expectEqual(local_leaf_bit | @as(LeafId, @intCast(i)), hit.?);
        try testing.expectEqual(wb.cur_epoch, wb.live_epochs.items[i]);
    }
    wb.reset();
    try testing.expectEqual(@as(usize, 0), wb.vals.items.len);
    try testing.expectEqual(
        @as(?LeafId, null),
        try wb.find_local(&pool, &pool.arenas[0], vids[0], fps[0]),
    );
    const lid2 = try wb.append_local(gpa, vids[0], vids[0], fps[0]);
    try testing.expectEqual(local_leaf_bit, lid2);
    const hit2 = try wb.find_local(&pool, &pool.arenas[0], vids[0], fps[0]);
    try testing.expectEqual(lid2, hit2.?);
}

test "packed_row: 64-ternary-var GF(2) XOR collision pair gets distinct u128 fps and exact delta" {
    const gpa = testing.allocator;
    const n_vars: usize = 64;
    var strs: intern.StringPool = undefined;
    try strs.init_in_place(gpa);
    defer strs.deinit(gpa);
    var pool: ValuePool = undefined;
    try pool.init_in_place(gpa, &strs);
    defer pool.deinit();

    const v0 = try pool.promote(try pool.mk_int(0));
    const v1 = try pool.promote(try pool.mk_int(1));
    var init_row: [n_vars]ValueId = @splat(v0);
    var schema = try PackedSchema.infer_from_inits(gpa, &pool, &init_row, n_vars);
    defer schema.deinit(gpa);
    try testing.expect(schema.active and schema.total_slots == n_vars);

    var leaves: PackedLeafPool = .empty;
    defer leaves.deinit(gpa);
    const l0 = try leaves.intern_perm(gpa, &pool, v0);
    const l1 = try leaves.intern_perm(gpa, &pool, v1);
    const fp0 = leaves.val_fps.items[l0];
    const fp1 = leaves.val_fps.items[l1];
    var l2: LeafId = 0;
    var kernel: u128 = 0;
    var cand_k: i64 = 2;
    while (cand_k < 64 and kernel == 0) : (cand_k += 1) {
        const v2 = try pool.promote(try pool.mk_int(cand_k));
        l2 = try leaves.intern_perm(gpa, &pool, v2);
        const fp2 = leaves.val_fps.items[l2];
        var basis_vec: [128]u128 = @splat(0);
        var basis_comb: [128]u128 = @splat(0);
        var i: usize = 0;
        while (i < n_vars and kernel == 0) : (i += 1) {
            const t0 = slot_term_u128(i, fp0);
            const deltas = [_]u128{ slot_term_u128(i, fp1) ^ t0, slot_term_u128(i, fp2) ^ t0 };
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

    var r0: [n_vars]LeafId = undefined;
    var r1: [n_vars]LeafId = undefined;
    var diffs: usize = 0;
    var xor0: u128 = 0;
    var xor1: u128 = 0;
    for (0..n_vars) |i| {
        const b0 = ((kernel >> @intCast(i * 2)) & 1) != 0;
        const b1 = ((kernel >> @intCast(i * 2 + 1)) & 1) != 0;
        r0[i] = if (b0 and b1) l1 else l0;
        r1[i] = if (!b0 and !b1) l0 else if (b0 and !b1) l1 else l2;
        if (r0[i] != r1[i]) diffs += 1;
        xor0 ^= slot_term_u128(i, leaves.val_fps.items[r0[i]]);
        xor1 ^= slot_term_u128(i, leaves.val_fps.items[r1[i]]);
    }
    try testing.expect(diffs > 0);
    try testing.expectEqual(xor0, xor1);

    const f0 = slot_fp_full(&schema, &leaves, &r0);
    const f1 = slot_fp_full(&schema, &leaves, &r1);
    try testing.expect(!f0.eql(f1));
    const step = slot_fp_delta(&schema, &leaves, null, &r0, &r1, f0);
    try testing.expect(step.acc.eql(f1));
    const rev = slot_fp_delta(&schema, &leaves, null, &r1, &r0, f1);
    try testing.expect(rev.acc.eql(f0));

    // Also verify wide (>64 slots) non-raw and raw delta paths match slot_fp_full exactly.
    const wide_n: usize = 70;
    var wide_schema: PackedSchema = .{
        .active = true,
        .total_slots = wide_n,
        .view_var_mask = 1,
    };
    var w0: [wide_n]LeafId = @splat(l0);
    var w1: [wide_n]LeafId = @splat(l0);
    w1[0] = l1;
    w1[63] = l2;
    w1[69] = l1;
    const wf0 = slot_fp_full(&wide_schema, &leaves, &w0);
    const wf1 = slot_fp_full(&wide_schema, &leaves, &w1);
    try testing.expect(slot_fp_delta(&wide_schema, &leaves, null, &w0, &w1, wf0).acc.eql(wf1));

    wide_schema.has_raw_slots = true;
    wide_schema.slot_is_raw[69] = true;
    w0[69] = local_leaf_bit | 5;
    w1[69] = local_leaf_bit | 9;
    const rf0 = slot_fp_full(&wide_schema, &leaves, &w0);
    const rf1 = slot_fp_full(&wide_schema, &leaves, &w1);
    try testing.expect(slot_fp_delta(&wide_schema, &leaves, null, &w0, &w1, rf0).acc.eql(rf1));
}
