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
