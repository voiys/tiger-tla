//! Unit tests for `packed_row.zig`.
const std = @import("std");
const assert = std.debug.assert;
const intern = @import("intern.zig");
const packed_row = @import("packed_row.zig");
const pr_shard = @import("packed_row_leaf_shard.zig");
const th = @import("general_bfs_test_helpers.zig");
const types = @import("types.zig");
const value = @import("value.zig");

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

test "packed_row: sharded LeafId encoding, SlabList @clz, scratch promote, and delta fp" {
    try testing.expect(packed_row.is_base_leaf(0));
    try testing.expect(packed_row.is_base_leaf(0x00FF_FFFF));
    try testing.expect(!packed_row.is_shard_leaf(0));
    try testing.expect(!packed_row.is_ephem_leaf(0));
    const s63_max = packed_row.make_shard_leaf(63, 0x00FF_FFFF);
    try testing.expect(packed_row.is_shard_leaf(s63_max));
    try testing.expect(!packed_row.is_ephem_leaf(s63_max));
    try testing.expectEqual(@as(u6, 63), packed_row.leaf_shard_id(s63_max));
    try testing.expectEqual(@as(u24, 0x00FF_FFFF), packed_row.leaf_shard_slot(s63_max));
    const ep = packed_row.local_leaf_bit | packed_row.ephem_leaf_bit | 7;
    try testing.expect(packed_row.is_ephem_leaf(ep));
    try testing.expect(!packed_row.is_shard_leaf(ep));

    try testing.expectEqual(@as(u5, 0), pr_shard.slab_loc(0).slab);
    try testing.expectEqual(@as(u5, 0), pr_shard.slab_loc(255).slab);
    try testing.expectEqual(@as(u5, 1), pr_shard.slab_loc(256).slab);
    try testing.expectEqual(@as(usize, 0), pr_shard.slab_loc(256).inner);
    try testing.expectEqual(@as(u5, 1), pr_shard.slab_loc(767).slab);
    try testing.expectEqual(@as(u5, 2), pr_shard.slab_loc(768).slab);
    try testing.expectEqual(@as(u5, 15), pr_shard.slab_loc(pr_shard.total_slab_cap - 1).slab);

    const gpa = testing.allocator;
    var strs: intern.StringPool = undefined;
    try strs.init_in_place(gpa);
    defer strs.deinit(gpa);
    var pool: ValuePool = undefined;
    try pool.init_in_place(gpa, &strs);
    defer pool.deinit();

    const fa = try strs.intern(gpa, "a");
    const n1 = try pool.mk_int(1);
    const n2 = try pool.mk_int(2);
    const base_v = try pool.promote(n1);
    const rec = try pool.mk_record_sorted(.scratch, &.{fa}, &.{n2});
    const tup = try pool.mk_tuple_flags(.scratch, &.{ rec, n1 }, 0);
    const tup_fp = try pool.value_fp(tup);

    var leaves: PackedLeafPool = .empty;
    defer leaves.deinit(gpa);
    const l0 = try leaves.intern_perm(gpa, &pool, base_v);
    try leaves.ensure_sharded(gpa, 2, 16);
    var local_ins: u32 = 0;
    const sl0 = try leaves.intern_sharded_worker(gpa, &pool, 1, tup, tup_fp, 2, &local_ins);
    try testing.expect(packed_row.is_shard_leaf(sl0));
    try testing.expectEqual(@as(u6, 1), packed_row.leaf_shard_id(sl0));
    const sl_dup = try leaves.intern_sharded_worker(gpa, &pool, 2, tup, tup_fp, 2, &local_ins);
    try testing.expectEqual(sl0, sl_dup);
    leaves.flush_worker_leaf_ins(&local_ins);

    var rc: LeafRangeCache = .empty;
    defer rc.deinit(gpa);
    rc.num_sets = 1;
    try rc.rows[0].append(gpa, LeafRangeCache.is_member);
    try testing.expectEqual(LeafRangeCache.is_member, rc.query(0, l0));
    try testing.expectEqual(LeafRangeCache.unknown, rc.query(0, sl0));
    try testing.expectEqual(LeafRangeCache.unknown, rc.query(0, ep));

    try leaves.promote_new_shard_leaves(gpa, &pool);
    try testing.expect(try pool.value_eq(tup, leaves.val_of(sl0)));
    leaves.mark_var(sl0, 3);
    try testing.expectEqual(@as(u64, 1) << 3, leaves.var_mask_of(sl0));

    const schema: PackedSchema = .{ .active = true, .total_slots = 2, .view_var_mask = 3 };
    const r0 = [_]LeafId{ l0, l0 };
    const r1 = [_]LeafId{ l0, sl0 };
    const f0 = slot_fp_full(&schema, &leaves, &r0);
    const f1 = slot_fp_full(&schema, &leaves, &r1);
    try testing.expect(slot_fp_delta(&schema, &leaves, null, &r0, &r1, f0).acc.eql(f1));
    try testing.expect(slot_fp_delta(&schema, &leaves, null, &r1, &r0, f1).acc.eql(f0));
    try testing.expect(try leaves.grow_sharded_index(gpa, 2));
    const sl_after = try leaves.intern_sharded_worker(gpa, &pool, 0, tup, tup_fp, 2, &local_ins);
    try testing.expectEqual(sl0, sl_after);
}

const ShardTestEnv = struct {
    strs: intern.StringPool = undefined,
    pool: ValuePool = undefined,
    leaves: PackedLeafPool = .empty,

    fn init(self: *ShardTestEnv, expected_new: u64) !void {
        const gpa = testing.allocator;
        try self.strs.init_in_place(gpa);
        errdefer self.strs.deinit(gpa);
        try self.pool.init_in_place(gpa, &self.strs);
        errdefer self.pool.deinit();
        self.leaves = .empty;
        try self.leaves.ensure_sharded(gpa, 2, expected_new);
    }

    fn deinit(self: *ShardTestEnv) void {
        self.leaves.deinit(testing.allocator);
        self.pool.deinit();
        self.strs.deinit(testing.allocator);
    }

    fn intern_w(self: *ShardTestEnv, sid: u6, vid: ValueId, local_ins: *u32) !LeafId {
        const fp = try self.pool.value_fp(vid);
        return self.leaves.intern_sharded_worker(
            testing.allocator,
            &self.pool,
            sid,
            vid,
            fp,
            2,
            local_ins,
        );
    }
};

test "packed_row: serial_base_overflow rebuilds ensure_sharded when base leaves exceed max_load" {
    if (comptime !pr_shard.can_atomic64) return;
    const gpa = testing.allocator;
    var env: ShardTestEnv = .{};
    try env.init(16);
    defer env.deinit();
    const sh = env.leaves.sharded.?;
    const max_l = sh.index.max_load();
    try testing.expect(max_l >= 3072);
    const n_base: usize = max_l + 64;
    var first_v: ValueId = none;
    var last_v: ValueId = none;
    for (0..n_base) |i| {
        const pv = try env.pool.promote(try env.pool.mk_int(@intCast(i)));
        if (i == 0) first_v = pv;
        last_v = pv;
        _ = try env.leaves.intern_perm(gpa, &env.pool, pv);
    }
    try testing.expectEqual(@as(u32, 0), sh.index.size);
    try env.leaves.ensure_sharded(gpa, 2, 16);
    try testing.expect(sh.index.max_load() > max_l);
    try testing.expect(@as(u64, sh.index.size) + 2 * (pr_shard.atomic_batch_sz + 1) <
        sh.index.max_load());
    try testing.expectEqual(@as(u32, @intCast(n_base)), sh.base_indexed);
    try testing.expectEqual(@as(u32, @intCast(n_base)), sh.index.size);
    try testing.expectEqual(@as(u32, @intCast(n_base)), sh.index.atomic_size.load(.monotonic));
    const f0 = try env.pool.value_fp(first_v);
    const f_last = try env.pool.value_fp(last_v);
    try testing.expectEqual(
        @as(?LeafId, 0),
        try sh.lookup_existing(&env.leaves, &env.pool, first_v, f0),
    );
    try testing.expectEqual(
        @as(?LeafId, @intCast(n_base - 1)),
        try sh.lookup_existing(&env.leaves, &env.pool, last_v, f_last),
    );
}

test "packed_row: serial_dup deduplicates intern_master and intern_perm against shards" {
    if (comptime !pr_shard.can_atomic64) return;
    const gpa = testing.allocator;
    var env: ShardTestEnv = .{};
    try env.init(16);
    defer env.deinit();
    const base_v = try env.pool.promote(try env.pool.mk_int(1));
    _ = try env.leaves.intern_perm(gpa, &env.pool, base_v);
    var local_ins: u32 = 0;

    const p99 = try env.pool.promote(try env.pool.mk_int(99));
    const sl_p = try env.intern_w(1, p99, &local_ins);
    try testing.expect(packed_row.is_shard_leaf(sl_p));

    const fa = try env.strs.intern(gpa, "a");
    const rec = try env.pool.mk_record_sorted(.scratch, &.{fa}, &.{p99});
    const sl_s = try env.intern_w(2, rec, &local_ins);
    try testing.expect(packed_row.is_shard_leaf(sl_s));
    env.leaves.flush_worker_leaf_ins(&local_ins);

    const base_before = env.leaves.count();
    try testing.expectEqual(sl_p, try env.leaves.intern_perm(gpa, &env.pool, p99));
    try testing.expectEqual(sl_p, try env.leaves.intern_master(gpa, &env.pool, p99));
    try testing.expectEqual(sl_s, try env.leaves.intern_master(gpa, &env.pool, rec));
    const rec_p = try env.pool.promote(rec);
    try testing.expectEqual(sl_s, try env.leaves.intern_perm(gpa, &env.pool, rec_p));
    try testing.expectEqual(base_before, env.leaves.count());
    for (env.leaves.perm_to_leaf.items) |entry| {
        if (entry != packed_row.leaf_none) try testing.expect(packed_row.is_base_leaf(entry));
    }
}

test "packed_row: set_eq_shard deduplicates cross-tag sets, empty intervals, and kc=0" {
    if (comptime !pr_shard.can_atomic64) return;
    const gpa = testing.allocator;
    var env: ShardTestEnv = .{};
    try env.init(32);
    defer env.deinit();
    var local_ins: u32 = 0;

    // Raw scratch empty tuple and empty set exercise copy_entry with kc == 0.
    const empty_tup = try env.pool.alloc(.scratch, .{ .tag = .tuple, .n = 0 }, &.{});
    const sl_et = try env.intern_w(0, empty_tup, &local_ins);
    try testing.expectEqual(sl_et, try env.leaves.intern_master(gpa, &env.pool, empty_tup));
    const empty_set = try env.pool.alloc(.scratch, .{ .tag = .set_enum, .n = 0 }, &.{});
    const sl_es = try env.intern_w(0, empty_set, &local_ins);
    try testing.expectEqual(sl_es, try env.leaves.intern_master(gpa, &env.pool, empty_set));

    // 1..5 interval vs explicit {1,2,3,4,5} set_enum (both insertion orders).
    var elems: [5]ValueId = undefined;
    for (0..5) |i| elems[i] = try env.pool.mk_int(@intCast(i + 1));
    const iv_15 = try env.pool.mk_interval(1, 5);
    const se_15 = try env.pool.mk_set_sorted(.scratch, &elems);
    const sl_15 = try env.intern_w(1, iv_15, &local_ins);
    try testing.expectEqual(sl_15, try env.intern_w(2, se_15, &local_ins));
    try testing.expectEqual(sl_15, try env.leaves.intern_master(gpa, &env.pool, se_15));
    try testing.expect(try env.intern_w(1, try env.pool.mk_interval(1, 4), &local_ins) != sl_15);

    const se_13 = try env.pool.mk_set_sorted(.scratch, elems[0..3]);
    const iv_13 = try env.pool.mk_interval(1, 3);
    const sl_13 = try env.intern_w(1, se_13, &local_ins);
    try testing.expectEqual(sl_13, try env.intern_w(2, iv_13, &local_ins));
    const s1 = try env.pool.mk_set_sorted(.scratch, elems[0..1]);
    const s2 = try env.pool.mk_set_sorted(.scratch, elems[1..2]);
    const fc1 = try env.intern_w(1, try env.pool.mk_fcn_set(empty_set, s1), &local_ins);
    try testing.expectEqual(
        fc1,
        try env.intern_w(2, try env.pool.mk_fcn_set(empty_set, s2), &local_ins),
    );
    const big = try env.pool.mk_int(2048);
    const sl_big = try env.intern_w(1, big, &local_ins);
    env.leaves.flush_worker_leaf_ins(&local_ins);
    try env.leaves.promote_new_shard_leaves(gpa, &env.pool);
    const pv_big = env.leaves.sharded.?.shards[packed_row.leaf_shard_id(sl_big)]
        .get_acq(packed_row.leaf_shard_slot(sl_big)).val_id.load(.acquire);
    try testing.expect(env.pool.get(pv_big).deep and env.pool.get(pv_big).prep);
    try testing.expect(try env.pool.value_eq(iv_15, se_15));
    try testing.expect(try env.pool.value_eq(se_13, iv_13));

    // Each empty same-tag pair uses a fresh env so `empty_set` is never pre-interned.
    const kinds = [_]enum { iv, fcn, cross, ksub, rec }{ .iv, .fcn, .cross, .ksub, .rec };
    for (kinds) |k| {
        var iso: ShardTestEnv = .{};
        try iso.init(16);
        defer iso.deinit();
        var iso_ins: u32 = 0;
        const es = try iso.pool.alloc(.scratch, .{ .tag = .set_enum, .n = 0 }, &.{});
        const a1 = try iso.pool.mk_set_sorted(.scratch, &.{try iso.pool.mk_int(1)});
        const a2 = try iso.pool.mk_set_sorted(.scratch, &.{try iso.pool.mk_int(2)});
        const fa = try iso.strs.intern(gpa, "a");
        const fb = try iso.strs.intern(gpa, "b");
        const fz = try iso.strs.intern(gpa, "z");
        const v1 = switch (k) {
            .iv => try iso.pool.mk_interval(2, 1),
            .fcn => try iso.pool.mk_fcn_set(a1, es),
            .cross => try iso.pool.mk_cross(&.{ a1, es }),
            .ksub => try iso.pool.mk_k_subset(2, a1),
            .rec => try iso.pool.mk_rec_set(&.{ fa, fz }, &.{ a1, es }),
        };
        const v2 = switch (k) {
            .iv => try iso.pool.mk_interval(5, 4),
            .fcn => try iso.pool.mk_fcn_set(a2, es),
            .cross => try iso.pool.mk_cross(&.{ a2, es }),
            .ksub => try iso.pool.mk_k_subset(2, a2),
            .rec => try iso.pool.mk_rec_set(&.{ fb, fz }, &.{ a1, es }),
        };
        const sl1 = try iso.intern_w(1, v1, &iso_ins);
        try testing.expect(packed_row.is_shard_leaf(sl1));
        try testing.expectEqual(sl1, try iso.intern_w(2, v2, &iso_ins));
        try testing.expectEqual(sl1, try iso.leaves.intern_master(gpa, &iso.pool, es));
        iso.leaves.flush_worker_leaf_ins(&iso_ins);
    }
}

test "packed_row: grow_seen_inv retry invalidates seen_fp_cache (1w == 4w)" {
    if (comptime !pr_shard.can_atomic64) return;
    const spec =
        \\---- MODULE GrowSeenInv ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLES x, y, phase
        \\Init == x \in 1..600 /\ y \in {<<>>, <<0>>} /\ phase = 0
        \\S0 == phase = 0 /\ \E k \in 1..10 : x' = x /\ y' = <<y, k>> /\ phase' = 1
        \\S1 == phase = 1 /\ ((\E m \in 1..3 : x' = x /\ y' = <<x, y, m>> /\ phase' = 2)
        \\                    \/ (x' = 1 /\ y' = <<>> /\ phase' = 0))
        \\S2 == phase = 2 /\ ((x = 1 /\ y = <<1, <<<<>>, 1>>, 1>> /\ x' = 1
        \\                    /\ y' = <<999, 999>> /\ phase' = 3) \/ UNCHANGED <<x, y, phase>>)
        \\Next == S0 \/ S1 \/ S2 \/ (phase = 3 /\ UNCHANGED <<x, y, phase>>)
        \\Inv == phase # 3
        \\====
    ;
    const cfgs = [_]struct { text: []const u8, want: types.CheckStatus }{
        .{ .text = "INIT Init\nNEXT Next\nINVARIANT Inv\n", .want = .invariant },
        .{ .text = "INIT Init\nNEXT Next\n", .want = .ok },
    };
    for (cfgs) |c| {
        var m1: th.Model = undefined;
        _ = try m1.init();
        defer m1.deinit();
        try th.parse_test_model(&m1, spec, c.text);
        var r1 = try m1.check(.{ .workers = 1 });
        defer r1.deinit(testing.allocator);
        var m4: th.Model = undefined;
        _ = try m4.init();
        defer m4.deinit();
        try th.parse_test_model(&m4, spec, c.text);
        var r4 = try m4.check(.{ .workers = 4 });
        defer r4.deinit(testing.allocator);
        try testing.expectEqual(c.want, r1.status);
        try testing.expectEqual(r1.status, r4.status);
        try testing.expect(r1.distinct >= 40_000);
        try testing.expectEqual(r1.distinct, r4.distinct);
    }
}

test "packed_row: 8B ShardedLeafIndex slot encoding, zero tags, max IDs, and tag collisions" {
    try testing.expectEqual(@as(usize, 8), @sizeOf(pr_shard.LeafIdxSlot));
    try testing.expectEqual(@as(usize, 64), @sizeOf(pr_shard.LeafIdxBucket));
    const cases = [_]struct { id: LeafId, hi: u64 }{
        .{ .id = 0, .hi = 0 },
        .{ .id = 0, .hi = 0x0000_0000_FFFF_FFFF },
        .{ .id = 1, .hi = 0xFFFF_FFFF_0000_0000 },
        .{ .id = pr_shard.max_slot_id, .hi = 0 },
        .{ .id = pr_shard.max_slot_id, .hi = std.math.maxInt(u64) },
    };
    for (cases) |c| {
        const w = pr_shard.encode_slot(c.id, c.hi);
        try testing.expect(w != pr_shard.slot_empty);
        try testing.expect(w != pr_shard.slot_claiming);
        try testing.expectEqual(c.id, pr_shard.slot_id(w));
        try testing.expectEqual(pr_shard.fp_tag(c.hi), pr_shard.slot_tag(w));
    }
    const Ctx = struct {
        fps: [4]Fp128,
        next_id: u32 = 0,
        pub fn fp_of(self: *const @This(), lid: LeafId) Fp128 {
            return self.fps[lid];
        }
        pub fn eql(_: *const @This(), _: *ValuePool, vid: ValueId, lid: LeafId) value.Error!bool {
            return vid == lid;
        }
        pub fn append(
            self: *@This(),
            _: std.mem.Allocator,
            _: *ValuePool,
            _: ValueId,
            _: Fp128,
            _: u6,
        ) packed_row.PackError!LeafId {
            const id = self.next_id;
            self.next_id += 1;
            return id;
        }
    };
    // Equal tag32, same fp.lo, distinct low 32 bits of fp.hi, plus zero tag.
    var ctx: Ctx = .{ .fps = .{
        .{ .lo = 0x42, .hi = 0xABCD_1234_0000_0001 },
        .{ .lo = 0x42, .hi = 0xABCD_1234_0000_0002 },
        .{ .lo = 0x42, .hi = 0x0000_0000_0000_0003 },
        .{ .lo = 0x42, .hi = 0x0000_0000_0000_0004 },
    } };
    var idx = try pr_shard.ShardedLeafIndex.alloc_buckets(1024, testing.allocator);
    defer idx.deinit(testing.allocator);
    var local_ins: u32 = 0;
    for (ctx.fps, 0..) |fp, i| {
        const lid = try idx.get_or_insert(
            testing.allocator,
            undefined,
            @intCast(i),
            fp,
            0,
            1,
            &local_ins,
            &ctx,
        );
        try testing.expectEqual(@as(LeafId, @intCast(i)), lid);
    }
    for (ctx.fps, 0..) |fp, i| {
        const lid = try idx.get_or_insert(
            testing.allocator,
            undefined,
            @intCast(i),
            fp,
            0,
            1,
            &local_ins,
            &ctx,
        );
        try testing.expectEqual(@as(LeafId, @intCast(i)), lid);
    }
    try testing.expectEqual(@as(u32, 4), ctx.next_id);
}

test "packed_row: precomputed slot salts match exact formula and 4-wide SIMD delta tail" {
    const fp: Fp128 = .{ .lo = 0x1234_5678_9ABC_DEF1, .hi = 0xFEDC_BA98_7654_3211 };
    for (0..max_flat_slots) |s| {
        const mul_lo: u64 = ((@as(u64, s) *% 0x9E37_79B9_7F4A_7C15) +% 0xBF58_476D_1CE4_E5B9) | 1;
        const x_lo = (fp.lo ^ (@as(u64, s) *% 0x94D0_49BB_1331_11EB)) *% mul_lo;
        const want_lo = x_lo ^ (x_lo >> 31);
        const mul_hi: u64 = ((@as(u64, s) *% 0x517C_C1B7_2722_0A95) +% 0x94D0_49BB_1331_11EB) | 1;
        const x_hi = (fp.hi ^ (@as(u64, s) *% 0xBF58_476D_1CE4_E5B9)) *% mul_hi;
        const want_hi = x_hi ^ (x_hi >> 31);
        try testing.expectEqual(want_lo, packed_row.slot_term_lo(s, fp.lo));
        try testing.expectEqual(want_hi, packed_row.slot_term_hi(s, fp.hi));
        try testing.expectEqual(
            (@as(u128, want_hi) << 64) | @as(u128, want_lo),
            slot_term_u128(s, fp),
        );
    }
    var strs: intern.StringPool = undefined;
    try strs.init_in_place(testing.allocator);
    defer strs.deinit(testing.allocator);
    var pool: ValuePool = undefined;
    try pool.init_in_place(testing.allocator, &strs);
    defer pool.deinit();
    var leaves: PackedLeafPool = .empty;
    defer leaves.deinit(testing.allocator);
    for (0..8) |i| {
        _ = try leaves.intern_master(testing.allocator, &pool, try pool.mk_int(@intCast(i)));
    }
    const lens = [_]u16{ 1, 3, 4, 5, 7, 8, 9, 12, 13, 17, 64, 65, 70 };
    for (lens) |slen| {
        var schema: PackedSchema = .{ .active = true, .n_vars = 1, .total_slots = slen };
        for (0..slen) |si| schema.slot_var_idx[si] = @intCast(si % 64);
        var cur: [max_flat_slots]LeafId = @splat(0);
        var nxt: [max_flat_slots]LeafId = @splat(0);
        for (0..slen) |si| {
            cur[si] = @intCast(si % 4);
            nxt[si] = if (si % 3 == 0) @intCast((si + 5) % 8) else cur[si];
        }
        const cur_acc = slot_fp_full(&schema, &leaves, cur[0..slen]);
        const want_acc = slot_fp_full(&schema, &leaves, nxt[0..slen]);
        const d = slot_fp_delta(&schema, &leaves, null, cur[0..slen], nxt[0..slen], cur_acc);
        try testing.expect(d.acc.eql(want_acc));
        for (0..slen) |si| {
            try testing.expectEqual(cur[si] != nxt[si], packed_row.slot_mask_has(d.dirty_mask, si));
        }
    }
}
