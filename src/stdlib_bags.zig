//! The Bags module builtins.

const std = @import("std");
const assert = std.debug.assert;
const value = @import("value.zig");
const ValuePool = value.ValuePool;
const ValueId = value.ValueId;
const Error = value.Error;
const none = value.none;
const stdlib = @import("stdlib.zig");
const stdlib_args = @import("stdlib_args.zig");
const stdlib_ext = @import("stdlib_ext.zig");
const stdlib_table = @import("stdlib_table.zig");

const Ctx = stdlib.Ctx;
const set_arg = stdlib_args.set_arg;
const set_elems = stdlib_args.set_elems;
const call_ext = stdlib_ext.call_ext;
const Fn = stdlib_table.Fn;

// ==================================================================== Bags

pub fn bag_arg(p: *ValuePool, b: ValueId, op: []const u8) Error!void {
    assert(p.consistent());
    assert(op.len > 0);
    if (!p.is_fcn_like(b)) return p.fail_value(
        "Attempted to apply the bag operator to the non-bag value:\n",
        b,
        "",
    );
}

pub fn bag_int_val(p: *ValuePool, v: ValueId, op: []const u8) Error!i64 {
    assert(p.consistent());
    assert(v != none);
    if (p.tag(v) != .int_v) return p.fail_value(
        "The argument of " ++ "{s}" ++ " should be a bag, but has non-integer count:\n",
        v,
        op,
    );
    return p.int_of(v);
}

fn bag_pos_val(p: *ValuePool, v: ValueId, op: []const u8) Error!i64 {
    assert(p.consistent());
    assert(op.len > 0);
    const c = try bag_int_val(p, v, op);
    if (c <= 0) return p.fail_value(
        "The argument of a bag operator should be a bag, but has non-positive count:\n",
        v,
        "",
    );
    return c;
}

/// A bag from (element, count) pairs; elements with a count of zero or less are dropped and
/// equal elements are added up.
fn mk_bag(p: *ValuePool, keys: []const ValueId, counts: []const i64) Error!ValueId {
    assert(p.consistent());
    assert(keys.len == counts.len);
    var ks: std.ArrayList(ValueId) = .empty;
    defer ks.deinit(p.gpa);
    var cs: std.ArrayList(i64) = .empty;
    defer cs.deinit(p.gpa);
    outer: for (keys, counts) |k, c| {
        for (ks.items, 0..) |x, i| {
            if (try p.value_eq(x, k)) {
                const sum = cs.items[i] + c;
                if (sum > value.tlc_int_max) {
                    return p.fail("Overflow when computing {d}+{d}", .{ cs.items[i], c });
                }
                cs.items[i] = sum;
                continue :outer;
            }
        }
        try ks.append(p.gpa, k);
        try cs.append(p.gpa, c);
    }
    var fk: std.ArrayList(ValueId) = .empty;
    defer fk.deinit(p.gpa);
    var fv: std.ArrayList(ValueId) = .empty;
    defer fv.deinit(p.gpa);
    for (ks.items, cs.items) |k, c| {
        if (c <= 0) continue;
        try fk.append(p.gpa, k);
        try fv.append(p.gpa, try p.check_int(c, "a bag count {d}", .{c}));
    }
    return p.mk_fcn_pairs(fk.items, fv.items);
}

fn bag_pairs(
    p: *ValuePool,
    b: ValueId,
    keys: *std.ArrayList(ValueId),
    counts: *std.ArrayList(i64),
    require_pos: bool,
    op: []const u8,
) Error!void {
    assert(p.consistent());
    try bag_arg(p, b, op);
    var k: u32 = 0;
    while (k < p.fcn_len(b)) : (k += 1) {
        try keys.append(p.gpa, try p.fcn_dom_at(b, k));
        const c = if (require_pos)
            try bag_pos_val(p, p.fcn_val_at(b, k), op)
        else
            try bag_int_val(p, p.fcn_val_at(b, k), op);
        try counts.append(p.gpa, c);
    }
    assert(keys.items.len == counts.items.len);
}

pub fn call_bags(ctx: *Ctx, id: Fn, args: []const ValueId) Error!ValueId {
    assert(ctx.reg_keys.items.len == ctx.reg_vals.items.len);
    assert(args.len >= 1);
    assert(args.len <= 5);
    const p = ctx.pool;
    return switch (id) {
        .is_a_bag => is_a_bag(p, args[0]),
        .bag_to_set => p.domain(blk: {
            try bag_arg(p, args[0], "BagToSet");
            break :blk args[0];
        }),
        .set_to_bag => set_to_bag(p, args[0]),
        .bag_in => blk: {
            try bag_arg(p, args[1], "BagIn");
            const k = try p.fcn_find(args[1], args[0]) orelse break :blk p.mk_bool(false);
            const c = try bag_int_val(p, p.fcn_val_at(args[1], k), "BagIn");
            break :blk p.mk_bool(c > 0);
        },
        .bag_plus, .bag_minus => bag_arith(p, args[0], args[1], id == .bag_plus),
        .bag_union => bag_union(p, args[0]),
        .sq_subseteq => sq_subseteq(p, args[0], args[1]),
        .sub_bag => sub_bag(p, args[0]),
        .bag_cardinality => bag_cardinality(p, args[0]),
        .copies_in => blk: {
            try bag_arg(p, args[1], "CopiesIn");
            const k = try p.fcn_find(args[1], args[0]) orelse break :blk p.mk_int(0);
            const v = p.fcn_val_at(args[1], k);
            _ = try bag_int_val(p, v, "CopiesIn");
            break :blk v;
        },
        .bag_add => bag_add(p, args[0], args[1]),
        .bag_remove => bag_remove(p, args[0], args[1]),
        .bag_remove_all => bag_remove_all(p, args[0], args[1]),
        else => call_ext(ctx, id, args),
    };
}

pub fn is_a_bag(p: *ValuePool, b: ValueId) Error!ValueId {
    assert(p.consistent());
    if (!p.is_fcn_like(b)) return p.mk_bool(false);
    var k: u32 = 0;
    while (k < p.fcn_len(b)) : (k += 1) {
        const v = p.fcn_val_at(b, k);
        if (p.tag(v) != .int_v or p.int_of(v) <= 0) return p.mk_bool(false);
    }
    assert(k == p.fcn_len(b));
    return p.mk_bool(true);
}

pub fn set_to_bag(p: *ValuePool, s: ValueId) Error!ValueId {
    assert(p.consistent());
    var keys: std.ArrayList(ValueId) = .empty;
    defer keys.deinit(p.gpa);
    try set_elems(p, try set_arg(p, s, "SetToBag", 0), &keys);
    var ones: std.ArrayList(ValueId) = .empty;
    defer ones.deinit(p.gpa);
    for (keys.items) |_| try ones.append(p.gpa, try p.mk_int(1));
    assert(ones.items.len == keys.items.len);
    return p.mk_fcn_sorted(.scratch, keys.items, ones.items);
}

fn bag_arith(p: *ValuePool, a: ValueId, b: ValueId, plus: bool) Error!ValueId {
    assert(p.consistent());
    const op = if (plus) "(+)" else "(-)";
    var ka: std.ArrayList(ValueId) = .empty;
    defer ka.deinit(p.gpa);
    var ca: std.ArrayList(i64) = .empty;
    defer ca.deinit(p.gpa);
    try bag_pairs(p, a, &ka, &ca, plus, op);
    if (!plus) {
        try bag_arg(p, b, op);
        for (ka.items, 0..) |k, i| {
            if (try p.fcn_find(b, k)) |j| {
                ca.items[i] -= try bag_int_val(p, p.fcn_val_at(b, j), op);
            }
        }
        return mk_bag(p, ka.items, ca.items);
    }
    var kb: std.ArrayList(ValueId) = .empty;
    defer kb.deinit(p.gpa);
    var cb: std.ArrayList(i64) = .empty;
    defer cb.deinit(p.gpa);
    try bag_pairs(p, b, &kb, &cb, true, op);
    try ka.appendSlice(p.gpa, kb.items);
    try ca.appendSlice(p.gpa, cb.items);
    assert(ka.items.len == ca.items.len);
    return mk_bag(p, ka.items, ca.items);
}

pub fn bag_union(p: *ValuePool, s: ValueId) Error!ValueId {
    assert(p.consistent());
    var bags: std.ArrayList(ValueId) = .empty;
    defer bags.deinit(p.gpa);
    try set_elems(p, try set_arg(p, s, "BagUnion", 0), &bags);
    if (bags.items.len == 0) return p.empty_tuple;
    if (bags.items.len == 1) return bags.items[0];
    var ks: std.ArrayList(ValueId) = .empty;
    defer ks.deinit(p.gpa);
    var vs: std.ArrayList(ValueId) = .empty;
    defer vs.deinit(p.gpa);
    for (bags.items) |b| {
        try bag_arg(p, b, "BagUnion");
        var k: u32 = 0;
        while (k < p.fcn_len(b)) : (k += 1) {
            const key = try p.fcn_dom_at(b, k);
            const val = p.fcn_val_at(b, k);
            var matched = false;
            for (ks.items, 0..) |x, i| {
                if (!try p.value_eq(x, key)) continue;
                const a_c = try bag_int_val(p, vs.items[i], "BagUnion");
                const b_c = try bag_int_val(p, val, "BagUnion");
                const sum = a_c + b_c;
                if (sum > value.tlc_int_max or sum < value.tlc_int_min) {
                    return p.fail("Overflow when computing {d}+{d}", .{ a_c, b_c });
                }
                vs.items[i] = try p.mk_int(sum);
                matched = true;
                break;
            }
            if (!matched) {
                try ks.append(p.gpa, key);
                try vs.append(p.gpa, val);
            }
        }
    }
    assert(ks.items.len == vs.items.len);
    return p.mk_fcn_pairs(ks.items, vs.items);
}

pub fn sq_subseteq(p: *ValuePool, a: ValueId, b: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(a != none);
    try bag_arg(p, a, "\\sqsubseteq");
    try bag_arg(p, b, "\\sqsubseteq");
    var k: u32 = 0;
    while (k < p.fcn_len(a)) : (k += 1) {
        const key = try p.fcn_dom_at(a, k);
        var rem = try bag_int_val(p, p.fcn_val_at(a, k), "\\sqsubseteq");
        if (try p.fcn_find(b, key)) |j| {
            rem -= try bag_int_val(p, p.fcn_val_at(b, j), "\\sqsubseteq");
        }
        if (rem > 0) return p.mk_bool(false);
    }
    return p.mk_bool(true);
}

/// SubBag(B): every bag below B, by an odometer over the counts of its elements.
pub fn sub_bag(p: *ValuePool, b: ValueId) Error!ValueId {
    assert(p.consistent());
    var keys: std.ArrayList(ValueId) = .empty;
    defer keys.deinit(p.gpa);
    var counts: std.ArrayList(i64) = .empty;
    defer counts.deinit(p.gpa);
    try bag_pairs(p, b, &keys, &counts, false, "SubBag");
    var cur: std.ArrayList(i64) = .empty;
    defer cur.deinit(p.gpa);
    try cur.resize(p.gpa, keys.items.len);
    @memset(cur.items, 0);
    var out: std.ArrayList(ValueId) = .empty;
    defer out.deinit(p.gpa);
    var guard: u64 = 0;
    while (true) : (guard += 1) {
        if (guard > 1_000_000) return p.fail(
            "Attempted to enumerate SubBag of a bag that is too large.",
            .{},
        );
        try out.append(p.gpa, try mk_bag(p, keys.items, cur.items));
        var k: usize = cur.items.len;
        while (k > 0) {
            k -= 1;
            cur.items[k] += 1;
            if (cur.items[k] <= counts.items[k]) break;
            cur.items[k] = 0;
        } else break;
    }
    assert(out.items.len >= 1);
    return p.mk_set(out.items);
}

pub fn bag_cardinality(p: *ValuePool, b: ValueId) Error!ValueId {
    assert(p.consistent());
    try bag_arg(p, b, "BagCardinality");
    var total: i64 = 0;
    var k: u32 = 0;
    while (k < p.fcn_len(b)) : (k += 1) {
        const add = try bag_pos_val(p, p.fcn_val_at(b, k), "BagCardinality");
        const next = total + add;
        if (next > value.tlc_int_max) {
            return p.fail("Overflow when computing {d}+{d}", .{ total, add });
        }
        total = next;
    }
    assert(total >= value.tlc_int_min);
    return p.mk_int(total);
}

// ==================================================================== BagsExt

const BagDomPos = struct { pos: u32, found: bool };

fn bag_dom_lower_bound(p: *ValuePool, b: ValueId, x: ValueId) Error!BagDomPos {
    assert(p.consistent());
    assert(p.is_fcn_like(b));
    const eb = p.get(b);
    const n = eb.n;
    assert(n > 0);
    if (eb.tag == .fcn and eb.deep and n <= 4) {
        const dom = p.kids_slice(b)[0..n];
        for (dom, 0..) |dk, k| {
            if (dk == x) return .{ .pos = @intCast(k), .found = true };
        }
    }
    if (!p.get(x).deep and !p.task_done(.deep, x)) try p.ensure(.deep, x);
    switch (eb.tag) {
        .tuple => {
            const ex = p.get(x);
            if (ex.tag == .int_v) {
                if (ex.i >= 1 and ex.i <= n) {
                    return .{ .pos = @intCast(ex.i - 1), .found = true };
                }
                return .{ .pos = if (ex.i < 1) 0 else n, .found = false };
            }
            const ord = try p.core_cmp(x, try p.mk_int(1));
            assert(ord == .lt);
            return .{ .pos = 0, .found = false };
        },
        .record => {
            const ex = p.get(x);
            if (ex.tag == .str_v) {
                const names = p.kids_slice(b)[0..n];
                var lo: u32 = 0;
                var hi: u32 = n;
                while (lo < hi) {
                    const mid = lo + (hi - lo) / 2;
                    if (names[mid] == ex.a) return .{ .pos = mid, .found = true };
                    if (names[mid] < ex.a) lo = mid + 1 else hi = mid;
                }
                return .{ .pos = lo, .found = false };
            }
            const ord = try p.core_cmp(x, try p.fcn_dom_at(b, 0));
            assert(ord == .lt);
            return .{ .pos = 0, .found = false };
        },
        .fcn => {
            if (!eb.deep and !p.task_done(.deep, b)) {
                var k: u32 = 0;
                while (k < n) : (k += 1) {
                    const dk = p.kid(b, k);
                    if (!p.get(dk).deep and !p.task_done(.deep, dk)) try p.ensure(.deep, dk);
                }
            }
            const dom = p.kids_slice(b)[0..n];
            const r = try p.bsearch_slice_pos(dom, (b & value.scratch_bit) == 0, x);
            return .{ .pos = r.pos, .found = r.found };
        },
        else => unreachable,
    }
}

fn copy_fcn_insert(
    p: *ValuePool,
    b: ValueId,
    pos: u32,
    key: ValueId,
    val: ValueId,
    out_dom: []ValueId,
    out_val: []ValueId,
) Error!void {
    const n = p.fcn_len(b);
    assert(pos <= n);
    assert(out_dom.len == @as(usize, n) + 1);
    assert(out_val.len == @as(usize, n) + 1);
    if (p.tag(b) == .fcn) {
        const kids = p.kids_slice(b);
        const dom = kids[0..n];
        const vals = kids[n .. n * 2];
        @memcpy(out_dom[0..pos], dom[0..pos]);
        out_dom[pos] = key;
        @memcpy(out_dom[pos + 1 ..], dom[pos..n]);
        @memcpy(out_val[0..pos], vals[0..pos]);
        out_val[pos] = val;
        @memcpy(out_val[pos + 1 ..], vals[pos..n]);
        return;
    }
    var k: u32 = 0;
    while (k < pos) : (k += 1) {
        out_dom[k] = try p.fcn_dom_at(b, k);
        out_val[k] = p.fcn_val_at(b, k);
    }
    out_dom[pos] = key;
    out_val[pos] = val;
    while (k < n) : (k += 1) {
        out_dom[k + 1] = try p.fcn_dom_at(b, k);
        out_val[k + 1] = p.fcn_val_at(b, k);
    }
}

fn bag_rebuild_fcn(
    p: *ValuePool,
    b: ValueId,
    pos: u32,
    ins_key: ValueId,
    ins_val: ValueId,
    is_insert: bool,
) Error!ValueId {
    assert(p.consistent());
    const n = p.fcn_len(b);
    assert(if (is_insert) pos <= n else pos < n);
    if (!is_insert and n == 1) return p.empty_tuple;
    const total: usize = if (is_insert) @as(usize, n) + 1 else n - 1;
    if (total <= 64) {
        var ndom: [64]ValueId = undefined;
        var nval: [64]ValueId = undefined;
        if (is_insert) {
            try copy_fcn_insert(p, b, pos, ins_key, ins_val, ndom[0..total], nval[0..total]);
        } else {
            try copy_fcn_remove(p, b, pos, ndom[0..total], nval[0..total]);
        }
        return p.mk_fcn_sorted(.scratch, ndom[0..total], nval[0..total]);
    }
    var ndom: std.ArrayList(ValueId) = .empty;
    defer ndom.deinit(p.gpa);
    var nval: std.ArrayList(ValueId) = .empty;
    defer nval.deinit(p.gpa);
    try ndom.resize(p.gpa, total);
    try nval.resize(p.gpa, total);
    if (is_insert) {
        try copy_fcn_insert(p, b, pos, ins_key, ins_val, ndom.items, nval.items);
    } else {
        try copy_fcn_remove(p, b, pos, ndom.items, nval.items);
    }
    return p.mk_fcn_sorted(.scratch, ndom.items, nval.items);
}

fn bag_insert_at(
    p: *ValuePool,
    b: ValueId,
    pos: u32,
    key: ValueId,
    val: ValueId,
) Error!ValueId {
    return bag_rebuild_fcn(p, b, pos, key, val, true);
}

fn copy_fcn_remove(
    p: *ValuePool,
    b: ValueId,
    pos: u32,
    out_dom: []ValueId,
    out_val: []ValueId,
) Error!void {
    const n = p.fcn_len(b);
    assert(pos < n);
    assert(out_dom.len == n - 1);
    assert(out_val.len == n - 1);
    if (p.tag(b) == .fcn) {
        const kids = p.kids_slice(b);
        const dom = kids[0..n];
        const vals = kids[n .. n * 2];
        @memcpy(out_dom[0..pos], dom[0..pos]);
        @memcpy(out_dom[pos..], dom[pos + 1 .. n]);
        @memcpy(out_val[0..pos], vals[0..pos]);
        @memcpy(out_val[pos..], vals[pos + 1 .. n]);
        return;
    }
    var k: u32 = 0;
    while (k < pos) : (k += 1) {
        out_dom[k] = try p.fcn_dom_at(b, k);
        out_val[k] = p.fcn_val_at(b, k);
    }
    k = pos + 1;
    while (k < n) : (k += 1) {
        out_dom[k - 1] = try p.fcn_dom_at(b, k);
        out_val[k - 1] = p.fcn_val_at(b, k);
    }
}

fn bag_remove_at(p: *ValuePool, b: ValueId, pos: u32) Error!ValueId {
    return bag_rebuild_fcn(p, b, pos, none, none, false);
}

pub fn bag_add(p: *ValuePool, b: ValueId, x: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(x != none);
    try bag_arg(p, b, "BagAdd");
    const n = p.fcn_len(b);
    if (n == 0) {
        if (!p.get(x).deep and !p.task_done(.deep, x)) try p.ensure(.deep, x);
        const one = try p.mk_int(1);
        return p.mk_fcn_sorted(.scratch, &.{x}, &.{one});
    }
    const lb = try bag_dom_lower_bound(p, b, x);
    if (lb.found) {
        const vv = p.fcn_val_at(b, lb.pos);
        const c = if (ValuePool.is_small_int(vv))
            ValuePool.small_int_of(vv)
        else
            try bag_int_val(p, vv, "BagAdd");
        const next = try p.check_int(c + 1, "{d}+1", .{c});
        return p.fcn_replace(b, lb.pos, next);
    }
    const one = try p.mk_int(1);
    return bag_insert_at(p, b, lb.pos, x, one);
}

pub fn bag_remove(p: *ValuePool, b: ValueId, x: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(x != none);
    try bag_arg(p, b, "BagRemove");
    if (p.fcn_len(b) == 0) return b;
    const lb = try bag_dom_lower_bound(p, b, x);
    if (!lb.found) return b;
    const vv = p.fcn_val_at(b, lb.pos);
    const c = if (ValuePool.is_small_int(vv))
        ValuePool.small_int_of(vv)
    else
        try bag_int_val(p, vv, "BagRemove");
    if (c == 1) return bag_remove_at(p, b, lb.pos);
    const next = try p.check_int(c - 1, "{d}-1", .{c});
    return p.fcn_replace(b, lb.pos, next);
}

pub fn bag_remove_all(p: *ValuePool, b: ValueId, x: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(x != none);
    try bag_arg(p, b, "BagRemoveAll");
    if (p.fcn_len(b) == 0) return p.empty_tuple;
    const lb = try bag_dom_lower_bound(p, b, x);
    if (!lb.found) return b;
    return bag_remove_at(p, b, lb.pos);
}

// ==================================================================== tests

const testing = std.testing;
const TestPools = @import("test_support.zig").TestPools;

test "BagsExt!BagAdd, BagRemove, BagRemoveAll match BagsExt.tla on tuple, record, and fcn bags" {
    var tp: TestPools = undefined;
    try tp.init();
    defer tp.deinit();
    const p = &tp.pool;
    const v1 = try p.mk_int(1);
    const v2 = try p.mk_int(2);
    const v3 = try p.mk_int(3);

    // Examples from BagsExt.tla: B = (1 :> 2) @@ (2 :> 1) == <<2, 1>>
    const b12 = try p.mk_fcn_pairs(&.{ v1, v2 }, &.{ v2, v1 });
    try tp.expect(try stdlib.call(&tp.ctx, .bag_add, &.{ b12, v1 }), "<<3, 1>>");
    try tp.expect(try stdlib.call(&tp.ctx, .bag_add, &.{ b12, v3 }), "<<2, 1, 1>>");
    try tp.expect(try stdlib.call(&tp.ctx, .bag_remove, &.{ b12, v1 }), "<<1, 1>>");
    try tp.expect(try stdlib.call(&tp.ctx, .bag_remove, &.{ b12, v3 }), "<<2, 1>>");
    const b11 = try p.mk_fcn_pairs(&.{ v1, v2 }, &.{ v1, v1 });
    const rem_1 = try stdlib.call(&tp.ctx, .bag_remove, &.{ b11, v1 });
    const want_2_1 = try p.mk_fcn_pairs(&.{v2}, &.{v1});
    try testing.expect(try p.value_eq(rem_1, want_2_1));
    const rem_all = try stdlib.call(&tp.ctx, .bag_remove_all, &.{ b12, v1 });
    try testing.expect(try p.value_eq(rem_all, want_2_1));
    try tp.expect(try stdlib.call(&tp.ctx, .bag_remove_all, &.{ b12, v3 }), "<<2, 1>>");

    // EmptyBag transitions and non-1..n -> 1..n canonicalization
    const from_empty = try bag_add(p, p.empty_tuple, v2);
    try testing.expect(try p.value_eq(from_empty, want_2_1));
    const canon_tup = try bag_add(p, from_empty, v1);
    try tp.expect(canon_tup, "<<1, 1>>");
    try testing.expectEqual(p.empty_tuple, try bag_remove(p, p.empty_tuple, v1));
    try testing.expectEqual(p.empty_tuple, try bag_remove_all(p, p.empty_tuple, v1));
    try testing.expectEqual(p.empty_tuple, try bag_remove(p, from_empty, v2));
    try testing.expectEqual(p.empty_tuple, try bag_remove_all(p, from_empty, v2));

    // String-keyed record bags
    const sa = try p.mk_str_text("a");
    const sb = try p.mk_str_text("b");
    const sc = try p.mk_str_text("c");
    const ra = try bag_add(p, p.empty_tuple, sa);
    const rab = try bag_add(p, try bag_add(p, ra, sb), sa);
    const want_ab = try p.mk_fcn_pairs(&.{ sa, sb }, &.{ v2, v1 });
    try testing.expect(try p.value_eq(rab, want_ab));
    const rabc = try bag_add(p, rab, sc);
    const want_abc = try p.mk_fcn_pairs(&.{ sa, sb, sc }, &.{ v2, v1, v1 });
    try testing.expect(try p.value_eq(rabc, want_abc));
    const want_ac = try p.mk_fcn_pairs(&.{ sa, sc }, &.{ v2, v1 });
    try testing.expect(try p.value_eq(try bag_remove(p, rabc, sb), want_ac));
    const want_b = try p.mk_fcn_pairs(&.{sb}, &.{v1});
    try testing.expect(try p.value_eq(try bag_remove_all(p, rab, sa), want_b));

    // Untyped model value in heterogeneous domain + raw set key normalization
    const mv = try p.mk_model(try tp.strings.intern(testing.allocator, "m0"));
    const with_mv = try bag_add(p, b12, mv);
    const want_mv = try p.mk_fcn_pairs(&.{ mv, v1, v2 }, &.{ v1, v2, v1 });
    try testing.expect(try p.value_eq(with_mv, want_mv));
    try testing.expect(try p.value_eq(try bag_remove(p, b12, mv), b12));
    try testing.expect(try p.value_eq(try bag_remove_all(p, b12, mv), b12));
    const raw_s = try p.mk_set_raw(&.{ v2, v1 });
    const norm_s = try p.mk_set(&.{ v1, v2 });
    const sb1 = try bag_add(p, p.empty_tuple, raw_s);
    const sb2 = try bag_add(p, sb1, norm_s);
    try testing.expect(try p.value_eq(sb2, try p.mk_fcn_pairs(&.{norm_s}, &.{v2})));
}

test "BagsExt!BagAdd, BagRemove, BagRemoveAll errors and >64 heap fallback" {
    var tp: TestPools = undefined;
    try tp.init();
    defer tp.deinit();
    const p = &tp.pool;
    const v1 = try p.mk_int(1);
    const v2 = try p.mk_int(2);
    const v3 = try p.mk_int(3);
    const sa = try p.mk_str_text("a");

    // Non-bag first argument
    try testing.expectError(error.EvalFailed, bag_add(p, v1, v1));
    try testing.expectError(error.EvalFailed, bag_remove(p, v1, v1));
    try testing.expectError(error.EvalFailed, bag_remove_all(p, v1, v1));

    // Non-integer count at target key vs untouched non-integer count at other key
    const bad = try p.mk_fcn_pairs(&.{ v1, v2 }, &.{ sa, v2 });
    try testing.expectError(error.EvalFailed, bag_add(p, bad, v1));
    try testing.expectError(error.EvalFailed, bag_remove(p, bad, v1));
    const want_bad_add = try p.mk_fcn_pairs(&.{ v1, v2 }, &.{ sa, v3 });
    try testing.expect(try p.value_eq(try bag_add(p, bad, v2), want_bad_add));
    const want_bad_rem = try p.mk_fcn_pairs(&.{v2}, &.{v2});
    try testing.expect(try p.value_eq(try bag_remove_all(p, bad, v1), want_bad_rem));

    // 32-bit overflow/underflow and incomparable key type
    const max_b = try p.mk_fcn_pairs(&.{v1}, &.{try p.mk_int(value.tlc_int_max)});
    const min_b = try p.mk_fcn_pairs(&.{v1}, &.{try p.mk_int(value.tlc_int_min)});
    try testing.expectError(error.EvalFailed, bag_add(p, max_b, v1));
    try testing.expectError(error.EvalFailed, bag_remove(p, min_b, v1));
    try testing.expectError(error.EvalFailed, bag_add(p, max_b, sa));
    try testing.expectError(error.EvalFailed, bag_remove(p, max_b, sa));
    try testing.expectError(error.EvalFailed, bag_remove_all(p, max_b, sa));

    // Heap fallback (>64 entries) for insert, remove, and remove_all (zero leaks)
    var big = p.empty_tuple;
    var k: i64 = 10;
    while (k < 80) : (k += 1) big = try bag_add(p, big, try p.mk_int(k));
    try testing.expectEqual(@as(u32, 70), p.fcn_len(big));
    big = try bag_add(p, big, try p.mk_int(42));
    try testing.expectEqual(@as(i64, 2), p.int_of(try p.fcn_apply(big, try p.mk_int(42))));
    big = try bag_remove(p, big, try p.mk_int(10));
    try testing.expectEqual(@as(u32, 69), p.fcn_len(big));
    big = try bag_remove_all(p, big, try p.mk_int(42));
    try testing.expectEqual(@as(u32, 68), p.fcn_len(big));
    try testing.expectEqual(@as(?u32, null), try p.fcn_find(big, try p.mk_int(42)));
}

test "T1663: perm op_cache hits perm/scratch record args and invalidates on snapshot restore" {
    var tp: TestPools = undefined;
    try tp.init();
    defer tp.deinit();
    const p = &tp.pool;
    const fk = try tp.strings.intern(testing.allocator, "k");
    const rec_p = try p.promote(try p.mk_record_sorted(.scratch, &.{fk}, &.{try p.mk_int(7)}));
    const b0 = p.empty_tuple;
    const b1_raw = try stdlib.call(&tp.ctx, .bag_add, &.{ b0, rec_p });
    const b1 = try p.promote(b1_raw);
    var snap = try p.capture_perm_snapshot(testing.allocator);
    defer snap.deinit(testing.allocator);
    // Second call populates op_cache; scratch record b matches perm via find_perm_val.
    const hit1 = try stdlib.call(&tp.ctx, .bag_add, &.{ b0, rec_p });
    try testing.expectEqual(b1, hit1);
    const rec_s = try p.mk_record_sorted(.scratch, &.{fk}, &.{try p.mk_int(7)});
    const hit2 = try stdlib.call(&tp.ctx, .bag_add, &.{ b0, rec_s });
    try testing.expectEqual(b1, hit2);
    const rem_hit = try stdlib.call(&tp.ctx, .bag_remove, &.{ b1, rec_s });
    try testing.expectEqual(b0, rem_hit);
    // Growing then restoring perm snapshot invalidates stale op_cache entries.
    const b2 = try p.promote(try stdlib.call(&tp.ctx, .bag_add, &.{ b1, rec_p }));
    try testing.expectEqual(b2, try stdlib.call(&tp.ctx, .bag_add, &.{ b1, rec_p }));
    p.restore_perm_snapshot(&snap);
    const after = try stdlib.call(&tp.ctx, .bag_add, &.{ b1, rec_p });
    try testing.expect(ValuePool.is_scratch(after));
    try testing.expectEqual(@as(i64, 2), p.int_of(try p.fcn_apply(after, rec_p)));
}
