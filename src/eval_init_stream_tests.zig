//! Differential, soundness, and bounded-scratch tests for T1622 (Init streaming & key pruning).
const std = @import("std");
const assert = std.debug.assert;
const testing = std.testing;
const gpa = testing.allocator;
const support = @import("test_support.zig");
const Model = support.TestModel;
const value = @import("value.zig");
const Rows = std.ArrayList(value.ValueId);

fn eval_init_rows(src: []const u8, rows_out: *Rows, tm: *Model) !void {
    assert(src.len > 0);
    assert(rows_out.items.len == 0);
    try tm.init_in_place(gpa, src, support.cfg_init_next);
    errdefer tm.deinit(gpa);
    tm.env.assume_vm = false;
    try testing.expect(try tm.env.check_assumptions() == null);
    try tm.env.eval_init(rows_out);
}

fn expect_init_fails(src: []const u8, limit: ?usize) !void {
    assert(src.len > 0);
    assert(src.len <= 1 << 20);
    var tm: Model = undefined;
    try tm.init_in_place(gpa, src, support.cfg_init_next);
    defer tm.deinit(gpa);
    tm.env.assume_vm = false;
    var rows: Rows = .empty;
    defer rows.deinit(gpa);
    if (limit) |lim| {
        try testing.expectError(error.EvalFailed, tm.env.eval_init_limit(&rows, lim));
    } else {
        try testing.expectError(error.EvalFailed, tm.env.eval_init(&rows));
    }
}

test "T1622: streaming Init preserves exact TLC order vs materialized sets" {
    const stream_src =
        \\---- MODULE StreamOrder ----
        \\EXTENDS Naturals
        \\VARIABLES f, s, p, r
        \\Init == /\ f \in [1..2 -> 0..1]
        \\        /\ s \subseteq {1, 2}
        \\        /\ p \in (1..2) \X {"a", "b"}
        \\        /\ r \in [b: 1..2, a: 1..2]
        \\Next == UNCHANGED <<f, s, p, r>>
        \\====
    ;
    const mat_src =
        \\---- MODULE MatOrder ----
        \\EXTENDS Naturals
        \\VARIABLES f, s, p, r
        \\FSet == {x : x \in [1..2 -> 0..1]}
        \\SSet == {x : x \in SUBSET {1, 2}}
        \\PSet == {x : x \in (1..2) \X {"a", "b"}}
        \\RSet == {x : x \in [b: 1..2, a: 1..2]}
        \\Init == f \in FSet /\ s \in SSet /\ p \in PSet /\ r \in RSet
        \\Next == UNCHANGED <<f, s, p, r>>
        \\====
    ;
    var tm_s: Model = undefined;
    var rows_s: Rows = .empty;
    defer rows_s.deinit(gpa);
    try eval_init_rows(stream_src, &rows_s, &tm_s);
    defer tm_s.deinit(gpa);

    var tm_m: Model = undefined;
    var rows_m: Rows = .empty;
    defer rows_m.deinit(gpa);
    try eval_init_rows(mat_src, &rows_m, &tm_m);
    defer tm_m.deinit(gpa);

    try testing.expectEqual(rows_m.items.len, rows_s.items.len);
    try testing.expectEqual(@as(usize, 4 * 4 * 4 * 4 * 4), rows_s.items.len);
    var buf_s: std.ArrayList(u8) = .empty;
    defer buf_s.deinit(gpa);
    var buf_m: std.ArrayList(u8) = .empty;
    defer buf_m.deinit(gpa);
    for (rows_s.items, rows_m.items) |vs, vm| {
        buf_s.clearRetainingCapacity();
        buf_m.clearRetainingCapacity();
        try tm_s.env.pool.format_value(vs, &buf_s);
        try tm_m.env.pool.format_value(vm, &buf_m);
        try testing.expectEqualStrings(buf_m.items, buf_s.items);
    }
}

test "T1622: certified leading key constraint prunes 262144 candidates to 720 survivors in order" {
    const src =
        \\---- MODULE KeyPruneInit ----
        \\EXTENDS Naturals
        \\VARIABLE f
        \\Init == f \in [1..6 -> 1..8] /\ (\A i \in 1..6 : f[i] <= i)
        \\Next == UNCHANGED f
        \\====
    ;
    var tm: Model = undefined;
    var rows: Rows = .empty;
    defer rows.deinit(gpa);
    try eval_init_rows(src, &rows, &tm);
    defer tm.deinit(gpa);
    try testing.expectEqual(@as(usize, 720), rows.items.len);
    // Must never construct anywhere near 262,144 functions!
    try testing.expect(tm.env.pool.scratch_count() < 5000);
    // Check first and last elements in exact mixed-radix order.
    const first = rows.items[0];
    const last = rows.items[719];
    for (0..6) |i| {
        const ki: u32 = @intCast(i);
        try testing.expectEqual(@as(i64, 1), tm.env.pool.int_of(tm.env.pool.kid(first, ki)));
        try testing.expectEqual(
            @as(i64, @intCast(i + 1)),
            tm.env.pool.int_of(tm.env.pool.kid(last, ki)),
        );
    }

    // Direct-variable OrderedSelections + right-nested residual + multi-variable trailing goal.
    const direct_os =
        \\---- MODULE DirectOrderedSelections ----
        \\EXTENDS Integers
        \\VARIABLES row, y
        \\Keys == 1..3
        \\Accept(r) == r[1] + r[2] + r[3] = 6
        \\Init == /\ row \in [Keys -> 1..8]
        \\        /\ ((\A k \in Keys : row[k] <= k + 1) /\ Accept(row))
        \\        /\ y \in 1..2
        \\Next == UNCHANGED <<row, y>>
        \\====
    ;
    var tm2: Model = undefined;
    var rows2: Rows = .empty;
    defer rows2.deinit(gpa);
    try eval_init_rows(direct_os, &rows2, &tm2);
    defer tm2.deinit(gpa);
    // 6 surviving rows * 2 y values = 12 states (24 ValueIds).
    try testing.expectEqual(@as(usize, 24), rows2.items.len);
    try testing.expect(tm2.env.pool.scratch_count() < 1000);
}

test "T1622: eval_init_limit 0/1 streams huge bounds without materializing" {
    const huge_fcn =
        \\---- MODULE HugeInitFcn ----
        \\EXTENDS Naturals
        \\VARIABLE f
        \\Init == f \in [1..12 -> 0..2]
        \\Next == UNCHANGED f
        \\====
    ;
    const huge_sub =
        \\---- MODULE HugeInitSub ----
        \\EXTENDS Naturals
        \\VARIABLE s
        \\Init == s \subseteq 1..20
        \\Next == UNCHANGED s
        \\====
    ;
    for ([_][]const u8{ huge_fcn, huge_sub }) |src| {
        for ([_]usize{ 0, 1 }) |lim| {
            var tm: Model = undefined;
            try tm.init_in_place(gpa, src, support.cfg_init_next);
            defer tm.deinit(gpa);
            var rows: Rows = .empty;
            defer rows.deinit(gpa);
            const exceeded = try tm.env.eval_init_limit(&rows, lim);
            try testing.expect(exceeded);
            try testing.expectEqual(lim, rows.items.len);
            try testing.expect(tm.env.pool.scratch_count() < 512);
        }
    }
}

test "T1622: domain validation, enumeration limits, empty bounds, disjunct duplicates, and guards" {
    // Enumeration limits and domain errors must fail BEFORE first yield (even at limit 0/1).
    try expect_init_fails(
        "---- MODULE TooBigFcn ----\nEXTENDS Naturals\nVARIABLE f\n" ++
            "Init == f \\in [1..20 -> 1..10]\nNext == UNCHANGED f\n====",
        0,
    );
    try expect_init_fails(
        "---- MODULE TooBigSub ----\nEXTENDS Naturals\nVARIABLE s\n" ++
            "Init == s \\subseteq 1..27\nNext == UNCHANGED s\n====",
        1,
    );
    try expect_init_fails(
        "---- MODULE BadDomEmptyRng ----\nEXTENDS Naturals\nVARIABLE f\n" ++
            "Init == f \\in [{1, \"a\"} -> {}]\nNext == UNCHANGED f\n====",
        null,
    );
    try expect_init_fails(
        "---- MODULE BadCrossFactor ----\nEXTENDS Naturals\nVARIABLE p\n" ++
            "Init == p \\in {1} \\X {1, \"a\"}\nNext == UNCHANGED p\n====",
        null,
    );
    try expect_init_fails(
        "---- MODULE BadRngNonEmptyDom ----\nEXTENDS Naturals\nVARIABLE f\n" ++
            "Init == f \\in [{1} -> {1, \"a\"}]\nNext == UNCHANGED f\n====",
        null,
    );
    // Never move a guard past a preceding error or throwing per-key branch.
    try expect_init_fails(
        "---- MODULE GuardAfterErr ----\nEXTENDS Naturals\nVARIABLE f\n" ++
            "Init == f \\in [1..2 -> 0..1] /\\ (1 \\div 0 = 0) /\\" ++
            " (\\A i \\in 1..2 : f[i] > 5)\nNext == UNCHANGED f\n====",
        null,
    );
    try expect_init_fails(
        "---- MODULE GuardThrowsReachable ----\nEXTENDS Naturals\nVARIABLE f\n" ++
            "Init == f \\in [1..2 -> 0..1] /\\ (\\A i \\in 1..2 :" ++
            " IF i = 1 THEN TRUE ELSE 1 \\div f[i] = 1)\nNext == UNCHANGED f\n====",
        null,
    );

    // Unreachable throw in per-key guard, empty domain function, empty range, disjunct duplicates,
    // and local LET scope decline must all match exact TLC results.
    const unreach =
        \\---- MODULE UnreachGuard ----
        \\EXTENDS Naturals
        \\VARIABLE f
        \\Init == f \in [1..2 -> 0..1] /\ (\A i \in 1..2 : IF i = 1 THEN FALSE ELSE 1 \div f[i] = 1)
        \\Next == UNCHANGED f
        \\====
    ;
    const empty_dom =
        \\---- MODULE EmptyDom ----
        \\EXTENDS Naturals
        \\VARIABLE f
        \\Init == f \in [{} -> 1..3] /\ (\A i \in {} : f[i] = 0)
        \\Next == UNCHANGED f
        \\====
    ;
    const nat_rng_empty_dom =
        \\---- MODULE NatRngEmptyDom ----
        \\EXTENDS Naturals
        \\VARIABLE f
        \\Init == f \in [{} -> Nat]
        \\Next == UNCHANGED f
        \\====
    ;
    const nat_dom_empty_rng =
        \\---- MODULE NatDomEmptyRng ----
        \\EXTENDS Naturals
        \\VARIABLE f
        \\Init == f \in [Nat -> {}]
        \\Next == UNCHANGED f
        \\====
    ;
    const nat_cross_empty =
        \\---- MODULE NatCrossEmpty ----
        \\EXTENDS Naturals
        \\VARIABLE f
        \\Init == f \in {} \X Nat
        \\Next == UNCHANGED f
        \\====
    ;
    const disj_dups =
        \\---- MODULE DisjDups ----
        \\EXTENDS Naturals
        \\VARIABLE f
        \\Init == (f \in [1..2 -> 1..2] /\ f[1] = 1) \/ (f \in [1..2 -> 1..2] /\ f[2] = 1)
        \\Next == UNCHANGED f
        \\====
    ;
    const let_scope =
        \\---- MODULE LetScope ----
        \\EXTENDS Naturals
        \\VARIABLE f
        \\Init == LET y == 1 IN f \in [1..2 -> 0..1] /\ (\A i \in 1..2 : f[i] = y)
        \\Next == UNCHANGED f
        \\====
    ;
    const cases = [_]struct { src: []const u8, want: usize }{
        .{ .src = unreach, .want = 0 },
        .{ .src = empty_dom, .want = 1 },
        .{ .src = nat_rng_empty_dom, .want = 1 },
        .{ .src = nat_dom_empty_rng, .want = 0 },
        .{ .src = nat_cross_empty, .want = 0 },
        .{ .src = disj_dups, .want = 4 },
        .{ .src = let_scope, .want = 1 },
    };
    for (cases) |c| {
        var tm: Model = undefined;
        var rows: Rows = .empty;
        defer rows.deinit(gpa);
        try eval_init_rows(c.src, &rows, &tm);
        defer tm.deinit(gpa);
        try testing.expectEqual(c.want, rows.items.len);
    }
}

test "T1622: rejected Init candidates reclaim scratch in next_init and batched eval_init" {
    const src =
        \\---- MODULE BoundedInitRejects ----
        \\EXTENDS Naturals
        \\VARIABLE f
        \\Init == f \in [1..5 -> 1..8] /\ (f[1] + f[2] + f[3] + f[4] + f[5] = 5)
        \\Next == UNCHANGED f
        \\====
    ;
    // Batched eval_init: candidate 0 survives (kept in rows), 32767 subsequent candidates reject.
    var tm1: Model = undefined;
    var rows1: Rows = .empty;
    defer rows1.deinit(gpa);
    try eval_init_rows(src, &rows1, &tm1);
    defer tm1.deinit(gpa);
    try testing.expectEqual(@as(usize, 1), rows1.items.len);
    try testing.expect(tm1.env.pool.scratch_count() < 24000);
    for (0..5) |i| {
        try testing.expectEqual(
            @as(i64, 1),
            tm1.env.pool.int_of(tm1.env.pool.kid(rows1.items[0], @intCast(i))),
        );
    }

    // Streaming next_init: 32768 candidates visited, 1 yielded, scratch strictly bounded.
    var tm2: Model = undefined;
    try tm2.init_in_place(gpa, src, support.cfg_init_next);
    defer tm2.deinit(gpa);
    try tm2.env.start_init();
    var row: [1]value.ValueId = .{value.none};
    var count: usize = 0;
    while (try tm2.env.next_init(&row)) count += 1;
    try testing.expectEqual(@as(usize, 1), count);
    try testing.expect(tm2.env.pool.scratch_count() < 24000);
}
