//! Packed predicate selection, failure order and worker lifetime regressions.
const std = @import("std");
const testing = std.testing;
const assert = std.debug.assert;
const ir = @import("general_ir.zig");
const packed_row = @import("packed_row.zig");
const dispatch = @import("general_ir_packed_clauses.zig");
const th = @import("general_bfs_test_helpers.zig");
const types = @import("types.zig");

test "packed masks cover repeated variables and all four slot words" {
    const Checker = @import("general_bfs.zig").Checker;
    var ck: Checker = undefined;
    ck.packed_active = true;
    ck.packed_schema.total_slots = 256;
    ck.packed_code = .empty;
    ck.packed_code.has_narrow_clause_slots = true;
    const before: [256]u32 = @splat(0);
    var after = before;
    for ([_]usize{ 0, 63, 64, 128, 255 }) |si| {
        after[si] = 1;
        ck.packed_schema.slot_var_idx[si] = if (si == 255) 63 else 1;
    }
    const changes = ck.changed_masks_fast(&before, &after);
    const high = @as(u64, 1) << 63;
    try testing.expectEqual(high | 2, changes.cm);
    try testing.expectEqual(packed_row.SlotMask{ high | 1, 1, 1, high }, changes.dmask);
    const same = ck.changed_masks_fast(&after, &after);
    try testing.expectEqual(0, same.cm);
    try testing.expectEqual(packed_row.slot_mask_empty, same.dmask);
}

fn compare_selection(len: u16) !void {
    assert(len > 0);
    assert(len <= 33);
    const pred: ir.CompiledPred = .{ .clause_start = 1, .clause_len = len };
    var clauses: [34]ir.CompiledInvClause = @splat(.{});
    var slots: [34]packed_row.SlotMask = @splat(packed_row.slot_mask_empty);
    for (1..len + 1) |cid| {
        clauses[cid].read_cur_mask = if (cid == 3) 0 else @as(u64, 1) << @intCast(cid % 3);
        if (cid != 4) packed_row.slot_mask_set(&slots[cid], (cid % 4) * 64);
        if (cid == 5) slots[cid] = packed_row.slot_mask_all;
    }
    const model: ir.CompiledModel = .{ .invariants = &.{pred}, .inv_clauses = &clauses };
    var pc: ir.PackedCode = .empty;
    defer pc.deinit(testing.allocator);
    pc.clause_slot_masks = try testing.allocator.dupe(packed_row.SlotMask, &slots);
    try dispatch.build(testing.allocator, &model, 256, &pc);
    for (0..9) |v| {
        const changed: u64 = if (v == 8) std.math.maxInt(u64) else v;
        for (0..17) |s| {
            var dirty = packed_row.slot_mask_empty;
            for (&dirty, 0..) |*word, i| word.* = (s >> @intCast(i)) & 1;
            if (s == 16) dirty = packed_row.slot_mask_all;
            var sel = dispatch.Selection.init(&pc, pred, changed, dirty);
            const expect_idx = len >= dispatch.min_indexed_clauses and len <= 32;
            try testing.expectEqual(expect_idx, sel.indexed);
            for (1..len + 1) |cid| {
                const expected = changed & clauses[cid].read_cur_mask != 0 and
                    !packed_row.slot_mask_disjoint(slots[cid], dirty);
                if (!sel.indexed or expected) try testing.expectEqual(cid - 1, sel.next(len).?);
            }
            try testing.expectEqual(null, sel.next(len));
        }
    }
    try testing.expect(!dispatch.Selection.init(null, pred, 1, slots[1]).indexed);
}

test "packed masks select ordered clause ordinals at the u32 boundary" {
    for ([_]u16{ 1, 7, 8, 32, 33 }) |len| try compare_selection(len);
}

test "packed masks preserve violation versus invalid function lookup order" {
    const spec =
        \\---- MODULE ClauseOrder ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\Init == x = 1 /\ y \in 1..128
        \\Next == x' = 2 /\ UNCHANGED y
        \\FalseFirst == x = 1 /\ <<1>>[x] = 1
        \\ErrorFirst == <<1>>[x] = 1 /\ x = 1
        \\====
    ;
    inline for (.{ "FalseFirst", "ErrorFirst" }, 0..) |name, i| {
        var m: th.Model = undefined;
        try th.open_model(&m, spec, "INIT Init\nNEXT Next\nINVARIANT " ++ name ++ "\n");
        defer m.deinit();
        const status: types.CheckStatus = if (i == 0) .invariant else .runtime_error;
        try testing.expectEqual(2, m.env.compiled.invariants[0].clause_len);
        var ref = try th.run_checker(&m, .{ .workers = 1, .exact_keys = true }, 2);
        defer ref.deinit(testing.allocator);
        try testing.expectEqual(status, ref.status);
        for ([_]u32{ 1, 4 }) |workers| {
            var ck = try th.init_checker(&m, .{ .workers = workers });
            defer ck.deinit();
            ck.parallel_min_frontier = 2;
            var res = try ck.result(try ck.run());
            defer res.deinit(testing.allocator);
            try testing.expectEqual(0, ck.packed_code.clause_index.len);
            try th.expect_results_exact(&ref, &res);
        }
    }
}

test "packed masks require a verified parent for incremental invariant checks" {
    const fast = @import("general_bfs_seval_packed.zig").eval_pred_packed_inc_fast;
    const spec =
        \\---- MODULE Unverified ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 1
        \\Next == x' = x
        \\Inv == x = 1 /\ x # 0
        \\====
    ;
    var m: th.Model = undefined;
    try th.open_model(&m, spec, "INIT Init\nNEXT Next\nINVARIANT Inv\n");
    defer m.deinit();
    var ck = try th.init_checker(&m, .{ .workers = 1 });
    defer ck.deinit();
    _ = try ck.run();
    const row = [_]packed_row.LeafId{1};
    var ctx = ck.make_pred_pctx(&row, null, null, &ck.packed_op_cache);
    for ([_]bool{ false, true }) |verified| {
        ctx.parent_invariant_verified = verified;
        const result = try fast(
            &ck,
            m.env.invariants.items[0],
            m.env.compiled.invariants[0],
            &ctx,
            if (verified) &row else null,
            null,
            null,
            null,
            0,
            packed_row.slot_mask_empty,
        );
        try testing.expectEqual(if (verified) @as(?bool, true) else null, result);
    }
}

test "packed masks release large symmetric histories before scatter and survive replay" {
    const spec =
        \\---- MODULE LongHistory ----
        \\EXTENDS Naturals, Sequences, TLC
        \\CONSTANT Nodes
        \\VARIABLE h
        \\Sym == Permutations(Nodes)
        \\Init == h = <<>>
        \\Next == \E n \in Nodes : h' = Append(h, n)
        \\Bound == Len(h) <= 8
        \\====
    ;
    const cfg = "CONSTANT Nodes = {a,b,c,d}\nINIT Init\nNEXT Next\nSYMMETRY Sym\n" ++
        "CONSTRAINT Bound\nINVARIANT Bound\n";
    var m: th.Model = undefined;
    try th.open_model(&m, spec, cfg);
    defer m.deinit();
    var ref = try th.run_checker(&m, .{ .workers = 1 }, 2);
    defer ref.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, ref.status);
    try testing.expectEqual(3772, ref.distinct);
    var ck = try th.init_checker(&m, .{ .workers = 4 });
    defer ck.deinit();
    ck.parallel_min_frontier = 2;
    const failure = try ck.run();
    try testing.expect(ck.packed_sym.active);
    const pool = ck.worker_pool.?;
    for (pool.workers) |*w| {
        try testing.expect(w.direct_sym.lazy.keys.len <= 2048);
        try testing.expect(w.local_sym.orbs.capacity <= 32 * 1024);
        try testing.expect(w.kept_arena.ids.capacity <= 64 * 1024);
        try testing.expect(w.leaf_buf.fps.capacity <= 16 * 1024);
        try w.local_sym.orbs.ensureTotalCapacity(w.gpa, 65536);
        try w.leaf_buf.fps.ensureTotalCapacity(w.gpa, 32768);
        try w.kept_arena.ids.ensureTotalCapacity(w.gpa, 131072);
        try w.leaf_buf.remap.append(w.gpa, 42);
    }
    try testing.expect(try ck.merge_worker_leaves(pool));
    for (pool.workers) |*w| {
        try testing.expectEqual(0, w.local_sym.orbs.capacity);
        try testing.expectEqual(0, w.kept_arena.ids.capacity);
        try testing.expectEqual(0, w.leaf_buf.fps.capacity);
        try testing.expectEqualSlices(u32, &.{42}, w.leaf_buf.remap.items);
    }
    var res = try ck.result(failure);
    defer res.deinit(testing.allocator);
    try th.expect_results_exact(&ref, &res);
}

test "packed masks evaluate the final clause on both sides of the dispatch limit" {
    const evaluate = @import("general_bfs_inc_packed.zig").eval_clauses_packed;
    const spec =
        \\---- MODULE LastClause ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 1
        \\Next == x' = x
        \\Inv == x > 0 /\ x = 1
        \\====
    ;
    var m: th.Model = undefined;
    try th.open_model(&m, spec, "INIT Init\nNEXT Next\nINVARIANT Inv\n");
    defer m.deinit();
    var ck = try th.init_checker(&m, .{ .workers = 1 });
    defer ck.deinit();
    _ = try ck.run();
    var rows: [2][1]packed_row.LeafId = undefined;
    for (&rows, 1..) |*row, i| {
        try packed_row.pack_node_master(
            &ck.packed_schema,
            &ck.packed_leaves,
            ck.gpa,
            &m.env.pool,
            ck.packed_schema.var_roots[0],
            try m.env.pool.mk_int(@intCast(i)),
            row,
        );
    }
    const model = &m.env.compiled;
    const original = model.inv_clauses;
    defer model.inv_clauses = original;
    try testing.expectEqual(2, original.len);
    for ([_]u16{ 1, 7, 8, 32, 33 }) |len| {
        // Extend the real compiled predicate with holding clauses before the failing one.
        var clauses: [33]ir.CompiledInvClause = @splat(original[0]);
        clauses[len - 1] = original[1];
        model.inv_clauses = clauses[0..len];
        var ci = model.invariants[0];
        ci.clause_len = len;
        const synthetic: ir.CompiledModel = .{
            .invariants = &.{ci},
            .inv_clauses = model.inv_clauses,
        };
        var pc: ir.PackedCode = .empty;
        defer pc.deinit(ck.gpa);
        pc.clause_slot_masks = try ck.gpa.alloc(packed_row.SlotMask, len);
        @memset(pc.clause_slot_masks, .{ 1, 0, 0, 0 });
        try dispatch.build(ck.gpa, &synthetic, 1, &pc);
        var ctx = ck.make_pred_pctx(&rows[1], null, null, &ck.packed_op_cache);
        ctx.parent_invariant_verified = true;
        ctx.pcode = &pc;
        ctx.code = null;
        for ([_]u64{ 1, 0 }) |bit| {
            const dirty: packed_row.SlotMask = .{ bit, 0, 0, 0 };
            const parent = &rows[0];
            const got = try evaluate(&ck.vm, &m.env, ci, &ctx, parent, null, null, 1, dirty);
            const want: @TypeOf(got) = if (bit == 1) .violated else .hold;
            try testing.expectEqual(want, got);
        }
    }
}

test {
    _ = @import("general_bfs_tests_w2c_lane1.zig");
}
