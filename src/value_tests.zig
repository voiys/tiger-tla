//! Unit tests for `value.zig`.
const std = @import("std");
const assert = std.debug.assert;
const intern = @import("intern.zig");
const value = @import("value.zig");

const testing = std.testing;
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const Tag = value.Tag;
const EpochMap = value.EpochMap;
const ProductCursor = value.ProductCursor;
const none = value.none;
const tlc_int_max = value.tlc_int_max;

const TestPools = struct {
    strings: intern.StringPool,
    pool: ValuePool,

    fn init(self: *TestPools) !void {
        try self.strings.init_in_place(testing.allocator);
        try self.pool.init_in_place(testing.allocator, &self.strings);
        assert(self.pool.consistent());
        assert(self.pool.strings == &self.strings);
    }

    fn deinit(self: *TestPools) void {
        assert(self.pool.consistent());
        assert(self.pool.strings == &self.strings);
        self.pool.deinit();
        self.strings.deinit(testing.allocator);
    }

    fn str(self: *TestPools, s: []const u8) !ValueId {
        assert(self.pool.consistent());
        assert(s.len <= std.math.maxInt(u32));
        return self.pool.mk_str_text(s);
    }

    fn text(self: *TestPools, v: ValueId) ![]u8 {
        assert(self.pool.consistent());
        assert(v != none);
        var out: std.ArrayList(u8) = .empty;
        try self.pool.format_value(v, &out);
        return out.toOwnedSlice(testing.allocator);
    }

    fn expect_text(self: *TestPools, v: ValueId, want: []const u8) !void {
        assert(v != none);
        assert(want.len <= std.math.maxInt(u32));
        const got = try self.text(v);
        defer testing.allocator.free(got);
        try testing.expectEqualStrings(want, got);
    }
};

fn ints(p: *ValuePool, xs: []const i64, buf: []ValueId) ![]ValueId {
    assert(p.consistent());
    assert(xs.len <= std.math.maxInt(u32));
    for (xs, 0..) |x, k| buf[k] = try p.mk_int(x);
    return buf[0..xs.len];
}

test "sets are sorted and deduplicated; functions canonicalize" {
    var t: TestPools = undefined;
    try t.init();
    defer t.deinit();
    const p = &t.pool;
    var buf: [8]ValueId = undefined;
    const s = try p.mk_set(try ints(p, &.{ 3, 1, 2, 3, 1 }, &buf));
    try t.expect_text(s, "{1, 2, 3}");
    var dom: [3]ValueId = undefined;
    var vals: [3]ValueId = undefined;
    _ = try ints(p, &.{ 1, 2, 3 }, &dom);
    _ = try ints(p, &.{ 7, 8, 9 }, &vals);
    const f = try p.mk_fcn_sorted(.scratch, &dom, &vals);
    try testing.expectEqual(Tag.tuple, p.tag(f));
    try t.expect_text(f, "<<7, 8, 9>>");
    const a = try t.str("a");
    const b = try t.str("b");
    const r = try p.mk_fcn_pairs(&.{ b, a }, &.{ vals[0], vals[1] });
    try testing.expectEqual(Tag.record, p.tag(r));
    try t.expect_text(r, "[a |-> 8, b |-> 7]");
    const g = try p.mk_fcn_pairs(
        &.{ try p.mk_int(5), dom[1], dom[1] },
        &.{ vals[0], vals[1], vals[2] },
    );
    try testing.expectEqual(Tag.fcn, p.tag(g));
    try t.expect_text(g, "(2 :> 8 @@ 5 :> 7)");
    try testing.expectError(
        error.EvalFailed,
        p.mk_fcn_pairs(&.{ dom[1], a }, &.{ vals[0], vals[1] }),
    );
    const empty = try p.mk_fcn_sorted(.scratch, &.{}, &.{});
    try testing.expectEqual(p.empty_tuple, empty);
}

test "TLC order: sizes first, model values smallest, incomparable kinds fail" {
    var t: TestPools = undefined;
    try t.init();
    defer t.deinit();
    const p = &t.pool;
    var buf: [4]ValueId = undefined;
    const one = try p.mk_set(try ints(p, &.{5}, &buf));
    const two = try p.mk_set(try ints(p, &.{ 1, 2 }, &buf));
    try testing.expectEqual(std.math.Order.lt, try p.value_cmp(one, two));
    const m = try p.mk_model(try t.strings.intern(testing.allocator, "m1"));
    try testing.expectEqual(std.math.Order.lt, try p.value_cmp(m, try p.mk_int(0)));
    const x = try p.mk_int(1);
    const s = try t.str("s");
    try testing.expectError(error.EvalFailed, p.value_cmp(x, s));
    try testing.expect(
        std.mem.indexOf(u8, p.error_text(), "Attempted to compare integer 1 with non-integer") !=
            null,
    );
    try testing.expectError(error.EvalFailed, p.value_eq(x, s));
    try testing.expect(!try p.value_eq(m, x));
    const big = try p.check_int(tlc_int_max, "{d}+1", .{tlc_int_max});
    try testing.expectEqual(tlc_int_max, p.int_of(big));
    try testing.expectError(error.EvalFailed, p.check_int(tlc_int_max + 1, "x", .{}));
}

test "lazy sets: intervals, SUBSET, function sets, products, membership" {
    var t: TestPools = undefined;
    try t.init();
    defer t.deinit();
    const p = &t.pool;
    var buf: [4]ValueId = undefined;
    const iv = try p.mk_interval(1, 3);
    const en = try p.mk_set(try ints(p, &.{ 3, 2, 1 }, &buf));
    try testing.expect(try p.value_eq(iv, en));
    try testing.expectEqual(try p.value_fp(iv), try p.value_fp(en));
    try t.expect_text(iv, "1..3");
    const ps = try p.mk_subset(try p.mk_interval(1, 2));
    try testing.expectEqual(@as(i64, 4), try p.set_size(ps));
    try t.expect_text(try p.elems(ps), "{{}, {1}, {2}, {1, 2}}");
    const bools = try p.mk_set(&.{ p.mk_bool(true), p.mk_bool(false) });
    const fs = try p.mk_fcn_set(try p.mk_interval(1, 2), bools);
    try t.expect_text(
        try p.elems(fs),
        "{<<FALSE, FALSE>>, <<FALSE, TRUE>>, <<TRUE, FALSE>>, <<TRUE, TRUE>>}",
    );
    const pair = try p.mk_tuple(&.{ p.mk_bool(true), p.mk_bool(false) });
    try testing.expect(try p.contains(fs, pair));
    try testing.expect(!try p.contains(fs, try p.mk_tuple(&.{p.mk_bool(true)})));
    const cr = try p.mk_cross(&.{ try p.mk_interval(1, 2), bools });
    try testing.expectEqual(@as(i64, 4), try p.set_size(cr));
    try testing.expect(try p.contains(cr, try p.mk_tuple(&.{ try p.mk_int(1), p.mk_bool(false) })));
    const nat = try p.mk_inf(.inf_nat);
    try testing.expect(try p.contains(nat, try p.mk_int(7)));
    try testing.expect(!try p.contains(nat, try p.mk_int(-7)));
    try testing.expectError(error.EvalFailed, p.elems(nat));
    const seq = try p.mk_seq_set(nat);
    try testing.expectError(error.EvalFailed, p.contains(seq, pair));
    try testing.expect(!try p.contains(seq, try p.mk_tuple(&.{try p.mk_int(-2)})));
    try testing.expect(try p.contains(seq, try p.mk_tuple(&.{buf[0]})));
}

test "derived sets: cup, cap, diff, UNION stay lazy over infinite operands" {
    var t: TestPools = undefined;
    try t.init();
    defer t.deinit();
    const p = &t.pool;
    var buf: [4]ValueId = undefined;
    const nat = try p.mk_inf(.inf_nat);
    const small = try p.mk_set(try ints(p, &.{ -1, 2 }, &buf));
    const cup = try p.mk_binary_set(.cup, nat, small);
    try testing.expect(!p.enumerable(cup));
    try testing.expect(try p.contains(cup, try p.mk_int(-1)));
    try testing.expect(try p.contains(cup, try p.mk_int(9)));
    try testing.expect(!try p.contains(cup, try p.mk_int(-5)));
    const cap = try p.mk_binary_set(.cap, nat, small);
    try t.expect_text(try p.elems(cap), "{2}");
    const diff = try p.mk_binary_set(.diff, small, nat);
    try testing.expect(try p.contains(diff, try p.mk_int(-1)));
    try testing.expect(!try p.contains(diff, try p.mk_int(2)));
    try t.expect_text(try p.elems(diff), "{-1}");
    const u = try p.mk_union_set(&.{ small, try p.mk_interval(2, 3) });
    try t.expect_text(try p.elems(u), "{-1, 2, 3}");
    const ksub = try p.mk_k_subset(0, nat);
    try t.expect_text(try p.elems(ksub), "{{}}");
}

test "promotion hash-conses and survives a scratch reset" {
    var t: TestPools = undefined;
    try t.init();
    defer t.deinit();
    const p = &t.pool;
    const a = try t.str("a");
    const big = try p.mk_int(5000);
    const r1 = try p.mk_record(&.{p.str_of(a)}, &.{big});
    const tup = try p.mk_tuple(&.{ r1, try p.mk_set(&.{big}) });
    const fp = try p.value_fp(tup);
    const k1 = try p.promote(tup);
    const k2 = try p.promote(try p.mk_tuple(&.{ r1, try p.mk_set(&.{big}) }));
    try testing.expectEqual(k1, k2);
    try testing.expect(!ValuePool.is_scratch(k1));
    p.reset_scratch();
    try testing.expectEqual(@as(u32, 0), p.scratch_count());
    try testing.expectEqual(fp, try p.value_fp(k1));
    try t.expect_text(k1, "<<[a |-> 5000], {5000}>>");
    const ksub = try p.mk_k_subset(2, try p.mk_inf(.inf_nat));
    try testing.expect(!p.enumerable(ksub));
}

test "deep nesting is handled without recursion" {
    var t: TestPools = undefined;
    try t.init();
    defer t.deinit();
    const p = &t.pool;
    var v = try p.mk_int(0);
    var w = try p.mk_int(0);
    var k: u32 = 0;
    while (k < 20_000) : (k += 1) {
        v = try p.mk_tuple(&.{v});
        w = try p.mk_tuple(&.{w});
    }
    try testing.expect(try p.value_eq(v, w));
    try testing.expectEqual(std.math.Order.eq, try p.value_cmp(v, w));
    try testing.expectEqual(try p.value_fp(v), try p.value_fp(w));
    const kept = try p.promote(v);
    try testing.expectEqual(try p.value_fp(v), try p.value_fp(kept));
}

test "EpochMap O(1) clear, growth, iteration, and epoch wraparound" {
    const gpa = testing.allocator;
    var m: EpochMap(u64, u32) = .empty;
    defer m.deinit(gpa);
    try testing.expectEqual(@as(u32, 0), m.count());
    try testing.expect(m.get(1) == null);
    var k: u64 = 0;
    while (k < 200) : (k += 1) {
        try m.put(gpa, k * 7 + 3, @intCast(k));
    }
    try testing.expectEqual(@as(u32, 200), m.count());
    k = 0;
    while (k < 200) : (k += 1) {
        try testing.expectEqual(@as(?u32, @intCast(k)), m.get(k * 7 + 3));
    }
    try m.put(gpa, 3, 999);
    try testing.expectEqual(@as(u32, 200), m.count());
    try testing.expectEqual(@as(?u32, 999), m.get(3));

    var seen: u32 = 0;
    var it = m.iterator();
    while (it.next()) |_| seen += 1;
    try testing.expectEqual(@as(u32, 200), seen);

    m.clear();
    try testing.expectEqual(@as(u32, 0), m.count());
    try testing.expect(m.get(3) == null);
    try testing.expect(m.get(10) == null);

    // Force wraparound at maxInt(u32).
    m.epoch = std.math.maxInt(u32);
    try m.put(gpa, 42, 77);
    try testing.expectEqual(@as(?u32, 77), m.get(42));
    m.clear();
    try testing.expectEqual(@as(u32, 1), m.epoch);
    try testing.expect(m.get(42) == null);
    try m.put(gpa, 42, 88);
    try testing.expectEqual(@as(?u32, 88), m.get(42));
}

test "ProductCursor matches materialized elems in exact TLC canonical order" {
    var t: TestPools = undefined;
    try t.init();
    defer t.deinit();
    const p = &t.pool;
    const gpa = testing.allocator;

    const r13 = try p.mk_interval(1, 3);
    const r24 = try p.mk_interval(2, 4);
    const sub = try p.mk_subset(r13);
    const ksub = try p.mk_k_subset(0, r13);
    const cross = try p.mk_cross(&.{ r13, try p.mk_set(&.{ p.mk_bool(false), p.mk_bool(true) }) });
    const fa = (try t.str("a"));
    const fb = (try t.str("b"));
    const rset = try p.mk_rec_set(&.{ p.str_of(fa), p.str_of(fb) }, &.{ r13, r24 });
    const fset = try p.mk_fcn_set(try p.mk_interval(1, 2), r13);
    const sets = [_]ValueId{ r13, sub, ksub, cross, rset, fset };

    for (sets) |s| {
        var cur = try ProductCursor.init(p, s, none, .{});
        defer cur.deinit(gpa);
        var streamed: std.ArrayList(ValueId) = .empty;
        defer streamed.deinit(gpa);
        while (try cur.next(p)) |v| try streamed.append(gpa, v);
        const mat = try p.elems(s);
        try testing.expectEqual(@as(usize, p.elem_count(mat)), streamed.items.len);
        for (streamed.items, 0..) |sv, idx| {
            try testing.expect(try p.value_eq(sv, p.elem_at(mat, @intCast(idx))));
        }
    }

    // IntPrune: monotonic non-decreasing 4-tuples summing to 10 in 1..10.
    const big_fset = try p.mk_fcn_set(try p.mk_interval(1, 4), try p.mk_interval(1, 10));
    var pcur = try ProductCursor.init(p, big_fset, none, .{
        .active = true,
        .mono = .le,
        .has_sum = true,
        .sum_lo = 10,
        .sum_hi = 10,
    });
    defer pcur.deinit(gpa);
    var count: u32 = 0;
    var prev: ValueId = none;
    while (try pcur.next(p)) |v| {
        const s0 = p.int_of(p.kid(v, 0));
        const s1 = p.int_of(p.kid(v, 1));
        const s2 = p.int_of(p.kid(v, 2));
        const s3 = p.int_of(p.kid(v, 3));
        try testing.expect(s0 <= s1 and s1 <= s2 and s2 <= s3);
        try testing.expectEqual(@as(i64, 10), s0 + s1 + s2 + s3);
        if (prev != none) try testing.expectEqual(std.math.Order.lt, try p.value_cmp(prev, v));
        prev = v;
        count += 1;
    }
    // Partitions of 10 into 4 positive parts: (1,1,1,7),(1,1,2,6),(1,1,3,5),(1,1,4,4),
    // (1,2,2,5),(1,2,3,4),(1,3,3,3),(2,2,2,4),(2,2,3,3) = 9.
    try testing.expectEqual(@as(u32, 9), count);
}

test "has_lazy_above handles wide sets without false positive" {
    var t: TestPools = undefined;
    try t.init();
    defer t.deinit();
    const p = &t.pool;

    var tuples: [300]ValueId = undefined;
    for (&tuples, 0..) |*slot_id, i| {
        const x = try p.mk_int(@intCast(i));
        const y = try p.mk_int(@intCast(i + 1));
        slot_id.* = try p.mk_tuple(&.{ x, y });
    }
    const wide_set = try p.mk_set_sorted(.scratch, &tuples);
    try testing.expect(!p.has_lazy_above(wide_set, 0));

    var mixed: [300]ValueId = tuples;
    const base = try p.mk_interval(1, 3);
    mixed[299] = try p.mk_filter_set(base, 5);
    const lazy_set = try p.mk_set_raw(&mixed);
    try testing.expect(p.has_lazy_above(lazy_set, 0));
    try testing.expect(p.has_lazy_above(lazy_set, 5));
    try testing.expect(!p.has_lazy_above(lazy_set, 6));
}

test "clone_to_scratch_from copies scratch graphs across worker pools" {
    var t: TestPools = undefined;
    try t.init();
    defer t.deinit();
    const gpa = testing.allocator;
    const perm_v = try t.pool.promote(try t.pool.mk_tuple(&.{
        try t.pool.mk_int(10),
        try t.pool.mk_int(20),
    }));

    var w1: ValuePool = undefined;
    try ValuePool.init_worker(&w1, gpa, &t.pool);
    defer w1.deinit();
    var w2: ValuePool = undefined;
    try ValuePool.init_worker(&w2, gpa, &t.pool);
    defer w2.deinit();

    const s_tup = try w1.mk_tuple(&.{ perm_v, try w1.mk_int(7) });
    const s_set = try w1.mk_set(&.{ s_tup, try w1.mk_tuple(&.{ perm_v, try w1.mk_int(3) }) });
    const fp1 = try w1.value_fp(s_set);

    const cloned_perm = try w2.clone_to_scratch_from(&w1, perm_v);
    try testing.expectEqual(perm_v, cloned_perm);
    const cloned = try w2.clone_to_scratch_from(&w1, s_set);
    w1.reset_scratch();
    const fp2 = try w2.value_fp(cloned);
    try testing.expect(fp1.eql(fp2));
    try testing.expectEqual(@as(u32, 2), w2.elem_count(cloned));
}

test "pair_prefix_range handles sorted pairs, wide degrees, mixed sets, and mismatches" {
    var t: TestPools = undefined;
    try t.init();
    defer t.deinit();
    const p = &t.pool;

    var pairs: [8]ValueId = undefined;
    for (0..6) |k| {
        pairs[k] = try p.mk_tuple(&.{ try p.mk_int(1), try p.mk_int(@intCast(k + 10)) });
    }
    pairs[6] = try p.mk_tuple(&.{ try p.mk_int(2), try p.mk_int(99) });
    pairs[7] = try p.mk_tuple(&.{ try p.mk_int(3), try p.mk_int(5) });
    const eset = try p.mk_set(&pairs);

    const r1 = (try p.pair_prefix_range(eset, try p.mk_int(1))).?;
    try testing.expectEqual(@as(u32, 0), r1.lo);
    try testing.expectEqual(@as(u32, 6), r1.hi);
    const r2 = (try p.pair_prefix_range(eset, try p.mk_int(2))).?;
    try testing.expectEqual(@as(u32, 6), r2.lo);
    try testing.expectEqual(@as(u32, 7), r2.hi);
    const r_miss = (try p.pair_prefix_range(eset, try p.mk_int(9))).?;
    try testing.expectEqual(@as(u32, 0), r_miss.hi - r_miss.lo);
    const r_empty = (try p.pair_prefix_range(p.empty_set, try p.mk_int(1))).?;
    try testing.expectEqual(@as(u32, 0), r_empty.hi - r_empty.lo);

    // Incompatible key type returns null with zero err_msg leakage.
    const err_before = p.err_msg.items.len;
    const str_key = try t.str("bad");
    try testing.expectEqual(
        @as(?ValuePool.PairRange, null),
        try p.pair_prefix_range(eset, str_key),
    );
    try testing.expectEqual(err_before, p.err_msg.items.len);

    // Mixed arity tuple set falls back cleanly (returns null).
    const t3 = try p.mk_tuple(&.{ try p.mk_int(1), try p.mk_int(2), try p.mk_int(3) });
    const mixed = try p.mk_set(&.{ pairs[0], t3 });
    try testing.expectEqual(
        @as(?ValuePool.PairRange, null),
        try p.pair_prefix_range(mixed, try p.mk_int(1)),
    );
}

test "wave16: has_lazy_above watermarks track scratch and perm lazy values" {
    var t: TestPools = undefined;
    try t.init();
    defer t.deinit();
    const p = &t.pool;

    const s_plain = try p.mk_set(&.{ try p.mk_int(1), try p.mk_int(2) });
    try testing.expectEqual(@as(u32, 0), p.perm_lazy_end);
    try testing.expectEqual(@as(u32, 0), p.scratch_lazy_end);
    try testing.expect(!p.has_lazy_above(s_plain, 0));

    // Scratch filter_set advances scratch_lazy_end and is found through wrapping containers.
    const f_scr = try p.mk_filter_set(s_plain, 5);
    const wrap = try p.mk_tuple(&.{ try p.mk_int(0), f_scr });
    try testing.expectEqual(@as(u32, 6), p.scratch_lazy_end);
    try testing.expect(p.has_lazy_above(wrap, 0));
    try testing.expect(p.has_lazy_above(wrap, 5));
    try testing.expect(!p.has_lazy_above(wrap, 6));
    try testing.expect(!p.has_lazy_above(p.empty_set, 0));

    // Resetting scratch clears scratch_lazy_end.
    p.reset_scratch();
    try testing.expectEqual(@as(u32, 0), p.scratch_lazy_end);
    try testing.expect(!p.has_lazy_above(p.empty_set, 0));

    // Perm filter_set updates perm_lazy_end and survives reset_scratch.
    const base_p = try p.promote(try p.mk_interval(1, 3));
    const f_scr2 = try p.mk_filter_set(base_p, 3);
    const f_perm = try p.promote_keep_lazy(f_scr2);
    try testing.expect(p.perm_lazy_end >= 4);
    p.reset_scratch();
    try testing.expect(p.has_lazy_above(f_perm, 3));
    try testing.expect(!p.has_lazy_above(f_perm, 4));
}

test "wave18: try_fast_contains handles cup of rec_sets, fcn_set->rec_set, and model_v errors" {
    var t: TestPools = undefined;
    try t.init();
    defer t.deinit();
    const p = &t.pool;
    const f_type = try t.strings.intern(testing.allocator, "type");
    const f_val = try t.strings.intern(testing.allocator, "val");
    const s_a = try t.str("A");
    const s_b = try t.str("B");
    const s_nil = try t.str("nil");
    const mv1 = try p.mk_model(try t.strings.intern(testing.allocator, "w1"));
    const mv2 = try p.mk_model(try t.strings.intern(testing.allocator, "r1"));
    const cmds = try p.mk_binary_set(.cup, try p.mk_set(&.{mv1}), try p.mk_set(&.{mv2}));
    const nil_or_cmd = try p.mk_binary_set(.cup, try p.mk_set(&.{s_nil}), cmds);
    const rec_a = try p.mk_rec_set(&.{ f_type, f_val }, &.{ try p.mk_set(&.{s_a}), nil_or_cmd });
    const rec_b = try p.mk_rec_set(
        &.{ f_type, f_val },
        &.{ try p.mk_set(&.{s_b}), try p.mk_interval(1, 2) },
    );
    const msgs = try p.mk_binary_set(.cup, rec_a, rec_b);
    const m_ok1 = try p.mk_record(&.{ f_type, f_val }, &.{ s_a, mv1 });
    const m_ok2 = try p.mk_record(&.{ f_type, f_val }, &.{ s_b, try p.mk_int(2) });
    const m_bad = try p.mk_record(&.{ f_type, f_val }, &.{ s_b, try p.mk_int(9) });
    try testing.expectEqual(@as(?bool, true), try p.try_fast_contains(msgs, m_ok1));
    try testing.expectEqual(@as(?bool, true), try p.try_fast_contains(msgs, m_ok2));
    try testing.expectEqual(@as(?bool, false), try p.try_fast_contains(msgs, m_bad));
    try testing.expectEqual(true, try p.contains(msgs, m_ok1));
    try testing.expectEqual(false, try p.contains(msgs, m_bad));
    // Left-to-right TLC error order preserved: "A" \in (1..3 \cup {"A"}) must still error.
    const err_cup = try p.mk_binary_set(.cup, try p.mk_interval(1, 3), try p.mk_set(&.{s_a}));
    try testing.expectError(error.EvalFailed, p.contains(err_cup, s_a));
}

test "wave30: has_lazy_above spills cleanly from small stack to deep walk (>8 nesting)" {
    var t: TestPools = undefined;
    try t.init();
    defer t.deinit();
    const p = &t.pool;
    const base = try p.mk_interval(1, 2);
    const f_lazy = try p.mk_filter_set(base, 5);
    // Wrap 12 layers deep in tuples so has_lazy_above_walk spills into has_lazy_above_deep.
    var deep_lazy = f_lazy;
    var deep_plain = try p.mk_int(7);
    for (0..12) |_| {
        deep_lazy = try p.mk_tuple(&.{deep_lazy});
        deep_plain = try p.mk_tuple(&.{deep_plain});
    }
    try testing.expect(p.has_lazy_above(deep_lazy, 5));
    try testing.expect(!p.has_lazy_above(deep_lazy, 6));
    try testing.expect(!p.has_lazy_above(deep_plain, 5));
}

test "fcn_find and fcn_apply on perm functions with lazy keys leave no stale demand" {
    var t: TestPools = undefined;
    try t.init();
    defer t.deinit();
    const p = &t.pool;
    const seven = try p.mk_int(7);
    const perm_iv = try p.promote(try p.mk_fcn_sorted(
        .scratch,
        &.{try p.mk_interval(1, 3)},
        &.{seven},
    ));
    const perm_ks = try p.promote(try p.mk_fcn_sorted(
        .scratch,
        &.{try p.mk_k_subset(2, try p.mk_interval(1, 5))},
        &.{seven},
    ));
    p.reset_scratch();
    try testing.expectEqual(none, p.demand);

    const fresh_iv = try p.mk_interval(1, 3);
    const fresh_ks = try p.mk_k_subset(2, try p.mk_interval(1, 5));
    try testing.expect(ValuePool.is_scratch(fresh_iv));
    try testing.expect(ValuePool.is_scratch(fresh_ks));
    try testing.expectEqual(@as(?u32, 0), try p.fcn_find(perm_iv, fresh_iv));
    try testing.expectEqual(none, p.demand);
    try testing.expectEqual(@as(?u32, 0), try p.fcn_find(perm_ks, fresh_ks));
    try testing.expectEqual(none, p.demand);
    try t.expect_text(try p.fcn_apply(perm_iv, fresh_iv), "7");
    try t.expect_text(try p.fcn_apply(perm_ks, fresh_ks), "7");
    try testing.expectEqual(none, p.demand);
}

test "intern growth preserves structural keys across scratch resets" {
    var t: TestPools = undefined;
    try t.init();
    defer t.deinit();
    const p = &t.pool;
    const initial = p.buckets.items.len;
    var roots: [640]ValueId = undefined;
    for (0..2) |pass| {
        for (&roots, 0..) |*root, i| {
            const n = try p.mk_int(@intCast(i + 5000));
            const set = try p.mk_set(&.{ n, try p.mk_int(0) });
            const tuple = try p.mk_tuple(&.{ n, set });
            const rec = try p.mk_record(&.{p.str_of(try t.str("field"))}, &.{tuple});
            const f = try p.mk_fcn_sorted(.scratch, &.{n}, &.{rec});
            try testing.expectEqual(Tag.fcn, p.get(f).tag);
            const id = try p.promote(try p.mk_tuple(&.{ set, tuple, rec, f }));
            if (pass == 0) root.* = id else try testing.expectEqual(root.*, id);
            p.reset_scratch();
        }
        try testing.expect(p.buckets.items.len >= 4 * initial);
    }
}

const CountingAlloc = struct {
    child: std.mem.Allocator,
    allocs: usize = 0,

    fn allocator(self: *CountingAlloc) std.mem.Allocator {
        assert(self.allocs < std.math.maxInt(usize));
        assert(@sizeOf(CountingAlloc) >= @sizeOf(usize));
        return .{
            .ptr = self,
            .vtable = &.{
                .alloc = alloc_fn,
                .resize = resize_fn,
                .remap = remap_fn,
                .free = free_fn,
            },
        };
    }

    fn alloc_fn(
        ctx: *anyopaque,
        len: usize,
        align_val: std.mem.Alignment,
        ret_addr: usize,
    ) ?[*]u8 {
        const self: *CountingAlloc = @ptrCast(@alignCast(ctx));
        assert(len <= std.math.maxInt(usize));
        assert(self.allocs < std.math.maxInt(usize));
        self.allocs += 1;
        return self.child.rawAlloc(len, align_val, ret_addr);
    }

    fn resize_fn(
        ctx: *anyopaque,
        buf: []u8,
        align_val: std.mem.Alignment,
        new_len: usize,
        ret_addr: usize,
    ) bool {
        const self: *CountingAlloc = @ptrCast(@alignCast(ctx));
        assert(buf.len <= std.math.maxInt(usize));
        assert(new_len <= std.math.maxInt(usize));
        return self.child.rawResize(buf, align_val, new_len, ret_addr);
    }

    fn remap_fn(
        ctx: *anyopaque,
        buf: []u8,
        align_val: std.mem.Alignment,
        new_len: usize,
        ret_addr: usize,
    ) ?[*]u8 {
        const self: *CountingAlloc = @ptrCast(@alignCast(ctx));
        assert(buf.len <= std.math.maxInt(usize));
        assert(new_len <= std.math.maxInt(usize));
        return self.child.rawRemap(buf, align_val, new_len, ret_addr);
    }

    fn free_fn(
        ctx: *anyopaque,
        buf: []u8,
        align_val: std.mem.Alignment,
        ret_addr: usize,
    ) void {
        const self: *CountingAlloc = @ptrCast(@alignCast(ctx));
        assert(buf.len <= std.math.maxInt(usize));
        assert(self.allocs <= std.math.maxInt(usize));
        self.child.rawFree(buf, align_val, ret_addr);
    }
};

test "T1628: SUBSET/k-subset/interval materialization avoids per-subset temp allocs" {
    var ca: CountingAlloc = .{ .child = testing.allocator };
    var strings: intern.StringPool = undefined;
    try strings.init_in_place(testing.allocator);
    defer strings.deinit(testing.allocator);
    var p: ValuePool = undefined;
    try p.init_in_place(ca.allocator(), &strings);
    defer p.deinit();

    // Warm up capacity with a 10-element SUBSET (1024 subsets > 32) and verify canonical order.
    const iv10 = try p.mk_interval(1, 10);
    const sub10 = try p.mk_subset(iv10);
    const en10 = try p.elems(sub10);
    try testing.expectEqual(@as(u32, 1024), p.elem_count(en10));
    try testing.expectEqual(p.empty_set, p.elem_at(en10, 0));
    try testing.expectEqual(@as(u32, 10), p.get(p.elem_at(en10, 1023)).n);
    try testing.expectEqual(@as(usize, 0), p.mat_out.items.len);
    try testing.expectEqual(@as(usize, 0), p.gen_kids.items.len);
    try testing.expect(p.mat_out.capacity >= 1024);
    try testing.expect(p.gen_kids.capacity >= 10);

    // Promote a smaller SUBSET to perm, verify lazy cache + rewind + survival across reset.
    const sub4 = try p.mk_subset(try p.mk_interval(1, 4));
    const perm_sub4 = try p.promote(try p.elems(sub4));
    const mark = p.push_scratch_mark();
    const en10_cached = try p.elems(sub10);
    try testing.expectEqual(en10, en10_cached);
    // Re-materializing after scratch reset with warmed buffers performs zero temp list allocs.
    p.pop_scratch_mark(mark);
    p.reset_scratch();
    const allocs_before = ca.allocs;
    const sub10_b = try p.mk_subset(try p.mk_interval(1, 10));
    const en10_b = try p.elems(sub10_b);
    try testing.expectEqual(@as(u32, 1024), p.elem_count(en10_b));
    // Arenas and producer buffers already have enough capacity for 1024 subsets -> 0 heap allocs.
    try testing.expectEqual(allocs_before, ca.allocs);
    try testing.expectEqual(@as(u32, 16), p.elem_count(perm_sub4));

    // Large interval (> 32 elements) and k-subset materialization clean producer tails.
    const en_iv = try p.elems(try p.mk_interval(1, 200));
    try testing.expectEqual(@as(u32, 200), p.elem_count(en_iv));
    try testing.expectEqual(@as(i64, 1), p.int_of(p.elem_at(en_iv, 0)));
    try testing.expectEqual(@as(i64, 200), p.int_of(p.elem_at(en_iv, 199)));
    const ks = try p.mk_k_subset_enum(try p.mk_interval(1, 8), 3);
    try testing.expectEqual(@as(u32, 56), p.elem_count(ks));
    try testing.expectEqual(@as(usize, 0), p.mat_out.items.len);
    try testing.expectEqual(@as(usize, 0), p.gen_kids.items.len);

    // Empty SUBSET produces {{}} cleanly.
    const empty_sub = try p.elems(try p.mk_subset(p.empty_set));
    try testing.expectEqual(@as(u32, 1), p.elem_count(empty_sub));
    try testing.expectEqual(p.empty_set, p.elem_at(empty_sub, 0));
}

test "T1628: injected OOM during SUBSET materialization cleans mat_out and leaks nothing" {
    var fail_idx: usize = 0;
    while (fail_idx < 24) : (fail_idx += 1) {
        var fa = std.testing.FailingAllocator.init(testing.allocator, .{
            .fail_index = fail_idx,
        });
        var strings: intern.StringPool = undefined;
        strings.init_in_place(fa.allocator()) catch continue;
        defer strings.deinit(fa.allocator());
        var p: ValuePool = undefined;
        p.init_in_place(fa.allocator(), &strings) catch continue;
        defer p.deinit();
        const s = p.mk_subset(p.mk_interval(1, 7) catch continue) catch continue;
        _ = p.elems(s) catch |err| {
            try testing.expectEqual(error.OutOfMemory, err);
            try testing.expectEqual(@as(usize, 0), p.mat_out.items.len);
            try testing.expectEqual(@as(usize, 0), p.gen_kids.items.len);
            continue;
        };
        break;
    }
}
