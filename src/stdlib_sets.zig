//! Arithmetic, set algebra, sequence concatenation and function merge builtins.

const std = @import("std");
const assert = std.debug.assert;
const value = @import("value.zig");
const ValuePool = value.ValuePool;
const ValueId = value.ValueId;
const Error = value.Error;
const none = value.none;
const stdlib_args = @import("stdlib_args.zig");
const stdlib_table = @import("stdlib_table.zig");

const arg_err = stdlib_args.arg_err;
const int_arg = stdlib_args.int_arg;
const seq_arg = stdlib_args.seq_arg;
const set_arg = stdlib_args.set_arg;
const set_elems = stdlib_args.set_elems;
const tuple_of = stdlib_args.tuple_of;
const Fn = stdlib_table.Fn;

// ==================================================================== arithmetic and sets

pub fn arith(p: *ValuePool, id: Fn, a: ValueId, b: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(a != none);
    assert(b != none);
    const name = arith_name(id);
    const x = try int_arg(p, a, name, 0);
    const y = try int_arg(p, b, name, 1);
    return switch (id) {
        .plus => p.check_int(x + y, "{d}+{d}", .{ x, y }),
        .minus => p.check_int(x - y, "{d}-{d}", .{ x, y }),
        .times => p.check_int(
            std.math.mul(i64, x, y) catch std.math.maxInt(i64),
            "{d}*{d}",
            .{ x, y },
        ),
        .lt => p.mk_bool(x < y),
        .le => p.mk_bool(x <= y),
        .gt => p.mk_bool(x > y),
        .ge => p.mk_bool(x >= y),
        .div_floor => div_floor(p, x, y),
        .div_real => div_real(p, x, y),
        .mod_op => mod_euclid(p, x, y),
        .pow_op => power(p, x, y),
        .dot_dot => p.mk_interval(x, y),
        else => unreachable,
    };
}

fn arith_name(id: Fn) []const u8 {
    const name: []const u8 = switch (id) {
        .plus => "+",
        .minus => "-",
        .times => "*",
        .lt => "<",
        .le => "<=",
        .gt => ">",
        .ge => ">=",
        .div_floor => "\\div",
        .div_real => "/",
        .mod_op => "%",
        .pow_op => "^",
        .dot_dot => "..",
        else => unreachable,
    };
    assert(name.len > 0);
    return name;
}

/// Floor division (TLC's \div rounds toward negative infinity).
pub fn div_floor(p: *ValuePool, x: i64, y: i64) Error!ValueId {
    assert(p.consistent());
    if (y == 0) return p.fail("The second argument of \\div is 0.", .{});
    if (x == std.math.minInt(i64) and y == -1) {
        return p.fail("Overflow when computing {d} \\div {d}", .{ x, y });
    }
    const q = @divFloor(x, y);
    assert(std.math.mul(i64, q, y) catch x <= x or y < 0);
    return p.check_int(q, "{d} \\div {d}", .{ x, y });
}

pub fn div_real(p: *ValuePool, x: i64, y: i64) Error!ValueId {
    assert(p.consistent());
    if (y == 0) return p.fail("The second argument of / is 0.", .{});
    if (x == std.math.minInt(i64) and y == -1) {
        return p.fail("Overflow when computing {d}/{d}", .{ x, y });
    }
    if (@rem(x, y) != 0) return p.fail(
        "TLC cannot handle real numbers that are not integers.",
        .{},
    );
    assert(@rem(x, y) == 0);
    return p.check_int(@divTrunc(x, y), "{d}/{d}", .{ x, y });
}

/// Euclidean remainder: the result is in 0..y-1 for a positive divisor.
fn mod_euclid(p: *ValuePool, x: i64, y: i64) Error!ValueId {
    if (y <= 0) {
        return p.fail(
            "The second argument of % should be a positive number, but instead it is:\n{d}",
            .{y},
        );
    }
    const r = @mod(x, y);
    assert(r >= 0);
    assert(r < y);
    return p.mk_int(r);
}

fn power(p: *ValuePool, b: i64, x: i64) Error!ValueId {
    assert(p.consistent());
    if (x < 0) {
        return p.fail(
            "The second argument of ^ should be a natural number, but instead it is:\n{d}",
            .{x},
        );
    }
    if (b == 0 and x == 0) {
        return p.fail(
            "The second argument of ^ must be positive when the first argument is 0.",
            .{},
        );
    }
    assert(x >= 0);
    var r: i64 = 1;
    var k: i64 = 0;
    while (k < x) : (k += 1) {
        r = std.math.mul(i64, r, b) catch return p.fail(
            "Overflow when computing {d}^{d}",
            .{ b, x },
        );
        if (r > value.tlc_int_max or r < value.tlc_int_min) return p.fail(
            "Overflow when computing {d}^{d}",
            .{ b, x },
        );
        if (r == 0 or r == 1) break;
    }
    if (r == 1 and b == -1 and @mod(x, 2) == 1) r = -1;
    return p.check_int(r, "{d}^{d}", .{ b, x });
}

pub fn negate(p: *ValuePool, a: ValueId) Error!ValueId {
    assert(p.consistent());
    const x = try int_arg(p, a, "-.", 0);
    assert(x >= std.math.minInt(i64) + 1);
    return p.check_int(-x, "-{d}", .{x});
}

/// S \cup T: zero-alloc sorted merge when both sides are normalized `.set_enum`, lazy otherwise.
pub fn set_union(p: *ValuePool, a: ValueId, b: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(a != none);
    _ = try set_arg(p, a, "\\cup", 0);
    _ = try set_arg(p, b, "\\cup", 1);
    if (p.known_size(a) == 0) return b;
    if (p.known_size(b) == 0) return a;
    if (p.is_sorted_set(a) and p.is_sorted_set(b)) return set_union_sorted(p, a, b);
    if (!reducible(p, a) or !reducible(p, b)) return p.mk_binary_set(.cup, a, b);
    var list: std.ArrayList(ValueId) = .empty;
    defer list.deinit(p.gpa);
    try set_elems(p, a, &list);
    try set_elems(p, b, &list);
    return p.mk_set(list.items);
}

inline fn cmp_deep_fast(p: *ValuePool, va: ValueId, vb: ValueId) Error!std.math.Order {
    assert(va != none);
    assert(vb != none);
    if (va == vb) return .eq;
    if (p.try_cmp_shallow(va, vb)) |o| return o;
    return p.core_cmp_deep(va, vb);
}

fn set_concat_sorted(p: *ValuePool, first: []const ValueId, second: []const ValueId) Error!ValueId {
    assert(first.len > 0);
    assert(second.len > 0);
    assert(p.consistent());
    value.truncate_list(&p.set_scratch, 0);
    try p.set_scratch.ensureTotalCapacity(p.gpa, first.len + second.len);
    p.set_scratch.appendSliceAssumeCapacity(first);
    p.set_scratch.appendSliceAssumeCapacity(second);
    return p.mk_set_sorted(.scratch, p.set_scratch.items);
}

fn set_union_sorted(p: *ValuePool, a: ValueId, b: ValueId) Error!ValueId {
    assert(p.is_sorted_set(a));
    assert(p.is_sorted_set(b));
    if (a == b) return a;
    const ka = p.set_kids_slice(a);
    const kb = p.set_kids_slice(b);
    const na: u32 = @intCast(ka.len);
    const nb: u32 = @intCast(kb.len);
    if (nb == 1) return set_union_singleton(p, a, kb[0]);
    if (na == 1) return set_union_singleton(p, b, ka[0]);
    if (try cmp_deep_fast(p, ka[na - 1], kb[0]) == .lt) return set_concat_sorted(p, ka, kb);
    if (try cmp_deep_fast(p, kb[nb - 1], ka[0]) == .lt) return set_concat_sorted(p, kb, ka);
    value.truncate_list(&p.set_scratch, 0);
    try p.set_scratch.ensureTotalCapacity(p.gpa, @as(usize, na) + nb);
    var i: u32 = 0;
    var j: u32 = 0;
    var took_a_only = false;
    var took_b_only = false;
    if (na >= nb * 4) {
        const lb = try p.set_lower_bound(a, kb[0]);
        i = lb.pos;
        if (i > 0) {
            p.set_scratch.appendSliceAssumeCapacity(ka[0..i]);
            took_a_only = true;
        }
    } else if (nb >= na * 4) {
        const lb = try p.set_lower_bound(b, ka[0]);
        j = lb.pos;
        if (j > 0) {
            p.set_scratch.appendSliceAssumeCapacity(kb[0..j]);
            took_b_only = true;
        }
    }
    while (i < na and j < nb) {
        const va = ka[i];
        const vb = kb[j];
        switch (try cmp_deep_fast(p, va, vb)) {
            .eq => {
                p.set_scratch.appendAssumeCapacity(va);
                i += 1;
                j += 1;
            },
            .lt => {
                p.set_scratch.appendAssumeCapacity(va);
                i += 1;
                took_a_only = true;
            },
            .gt => {
                p.set_scratch.appendAssumeCapacity(vb);
                j += 1;
                took_b_only = true;
            },
        }
    }
    if (i < na) {
        p.set_scratch.appendSliceAssumeCapacity(ka[i..na]);
        took_a_only = true;
    } else if (j < nb) {
        p.set_scratch.appendSliceAssumeCapacity(kb[j..nb]);
        took_b_only = true;
    }
    if (!took_b_only) return a;
    if (!took_a_only) return b;
    return p.mk_set_sorted(.scratch, p.set_scratch.items);
}

/// S \cup {elem}: avoids allocating a throwaway singleton set when `a` is sorted and `elem` deep.
pub fn set_union_elem(p: *ValuePool, a: ValueId, elem: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(a != none);
    assert(elem != none);
    _ = try set_arg(p, a, "\\cup", 0);
    if (p.is_sorted_set(a) and p.is_deep(elem)) return set_union_singleton(p, a, elem);
    const rhs = try p.mk_set(&.{elem});
    return set_union(p, a, rhs);
}

fn set_union_singleton(p: *ValuePool, s: ValueId, x: ValueId) Error!ValueId {
    assert(p.is_sorted_set(s));
    assert(p.is_deep(x));
    const lb = try p.set_lower_bound(s, x);
    if (lb.found) return s;
    const n = p.get(s).n;
    value.truncate_list(&p.set_scratch, 0);
    try p.set_scratch.ensureTotalCapacity(p.gpa, @as(usize, n) + 1);
    const slice = p.set_kids_slice(s);
    p.set_scratch.appendSliceAssumeCapacity(slice[0..lb.pos]);
    p.set_scratch.appendAssumeCapacity(x);
    p.set_scratch.appendSliceAssumeCapacity(slice[lb.pos..n]);
    return p.mk_set_sorted(.scratch, p.set_scratch.items);
}

fn reducible(p: *const ValuePool, s: ValueId) bool {
    assert(p.consistent());
    const t = p.tag(s);
    assert(ValuePool.is_set_tag(t));
    return (t == .set_enum and !p.is_raw_set(s)) or t == .interval;
}

pub fn set_intersect(p: *ValuePool, a: ValueId, b: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(a != none);
    _ = try set_arg(p, a, "\\cap", 0);
    _ = try set_arg(p, b, "\\cap", 1);
    if (p.known_size(a) == 0 or p.known_size(b) == 0) return p.empty_set;
    if (p.is_sorted_set(a) and p.is_sorted_set(b)) return set_intersect_sorted(p, a, b);
    if (!reducible(p, a) or !reducible(p, b)) return p.mk_binary_set(.cap, a, b);
    return filter_by(p, a, b, true);
}

fn set_intersect_small(
    p: *ValuePool,
    small: ValueId,
    ks: []const ValueId,
    large: ValueId,
    nl: u32,
) Error!ValueId {
    assert(p.is_sorted_set(small));
    assert(p.is_sorted_set(large));
    value.truncate_list(&p.set_scratch, 0);
    try p.set_scratch.ensureTotalCapacity(p.gpa, ks.len);
    for (ks) |x| {
        if (try p.bsearch_set_enum_deep(large, nl, x)) p.set_scratch.appendAssumeCapacity(x);
    }
    const out_len = p.set_scratch.items.len;
    if (out_len == 0) return p.empty_set;
    if (out_len == ks.len) return small;
    return p.mk_set_sorted(.scratch, p.set_scratch.items);
}

fn set_intersect_sorted(p: *ValuePool, a: ValueId, b: ValueId) Error!ValueId {
    assert(p.is_sorted_set(a));
    assert(p.is_sorted_set(b));
    if (a == b) return a;
    const ka = p.set_kids_slice(a);
    const kb = p.set_kids_slice(b);
    const na: u32 = @intCast(ka.len);
    const nb: u32 = @intCast(kb.len);
    if (na == 1) return if (try p.bsearch_set_enum_deep(b, nb, ka[0])) a else p.empty_set;
    if (nb == 1) return if (try p.bsearch_set_enum_deep(a, na, kb[0])) b else p.empty_set;
    if (try cmp_deep_fast(p, ka[na - 1], kb[0]) == .lt) return p.empty_set;
    if (try cmp_deep_fast(p, kb[nb - 1], ka[0]) == .lt) return p.empty_set;
    if (na >= nb * 4) return set_intersect_small(p, b, kb, a, na);
    if (nb >= na * 4) return set_intersect_small(p, a, ka, b, nb);
    value.truncate_list(&p.set_scratch, 0);
    try p.set_scratch.ensureTotalCapacity(p.gpa, @min(na, nb));
    var i: u32 = 0;
    var j: u32 = 0;
    while (i < na and j < nb) {
        const va = ka[i];
        const vb = kb[j];
        switch (try cmp_deep_fast(p, va, vb)) {
            .eq => {
                p.set_scratch.appendAssumeCapacity(va);
                i += 1;
                j += 1;
            },
            .lt => i += 1,
            .gt => j += 1,
        }
    }
    const out_len = p.set_scratch.items.len;
    if (out_len == 0) return p.empty_set;
    if (out_len == na) return a;
    if (out_len == nb) return b;
    return p.mk_set_sorted(.scratch, p.set_scratch.items);
}

pub fn set_difference(p: *ValuePool, a: ValueId, b: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(a != none);
    _ = try set_arg(p, a, "\\", 0);
    _ = try set_arg(p, b, "\\", 1);
    if (p.known_size(a) == 0) return p.empty_set;
    if (p.known_size(b) == 0) return a;
    if (p.is_sorted_set(a) and p.is_sorted_set(b)) return set_diff_sorted(p, a, b);
    if (!reducible(p, a) or p.tag(b) == .filter_set) return p.mk_binary_set(.diff, a, b);
    return filter_by(p, a, b, false);
}

fn set_diff_sorted(p: *ValuePool, a: ValueId, b: ValueId) Error!ValueId {
    assert(p.is_sorted_set(a));
    assert(p.is_sorted_set(b));
    if (a == b) return p.empty_set;
    const ka = p.set_kids_slice(a);
    const kb = p.set_kids_slice(b);
    const na: u32 = @intCast(ka.len);
    const nb: u32 = @intCast(kb.len);
    if (nb == 1) return set_diff_singleton(p, a, kb[0]);
    if (try cmp_deep_fast(p, ka[na - 1], kb[0]) == .lt) return a;
    if (try cmp_deep_fast(p, kb[nb - 1], ka[0]) == .lt) return a;
    value.truncate_list(&p.set_scratch, 0);
    try p.set_scratch.ensureTotalCapacity(p.gpa, na);
    var i: u32 = 0;
    var j: u32 = 0;
    if (na >= nb * 4) {
        const lb = try p.set_lower_bound(a, kb[0]);
        i = lb.pos;
        if (i > 0) p.set_scratch.appendSliceAssumeCapacity(ka[0..i]);
    }
    while (i < na and j < nb) {
        const va = ka[i];
        const vb = kb[j];
        switch (try cmp_deep_fast(p, va, vb)) {
            .eq => {
                i += 1;
                j += 1;
            },
            .lt => {
                p.set_scratch.appendAssumeCapacity(va);
                i += 1;
            },
            .gt => j += 1,
        }
    }
    if (i < na) p.set_scratch.appendSliceAssumeCapacity(ka[i..na]);
    const out_len = p.set_scratch.items.len;
    if (out_len == 0) return p.empty_set;
    if (out_len == na) return a;
    return p.mk_set_sorted(.scratch, p.set_scratch.items);
}

/// S \ {elem}: avoids allocating a throwaway singleton set when `a` is sorted and `elem` deep.
pub fn set_diff_elem(p: *ValuePool, a: ValueId, elem: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(a != none);
    assert(elem != none);
    _ = try set_arg(p, a, "\\", 0);
    if (p.known_size(a) == 0) return p.empty_set;
    if (p.is_sorted_set(a) and p.is_deep(elem)) return set_diff_singleton(p, a, elem);
    const rhs = try p.mk_set(&.{elem});
    return set_difference(p, a, rhs);
}

fn set_diff_singleton(p: *ValuePool, s: ValueId, x: ValueId) Error!ValueId {
    assert(p.is_sorted_set(s));
    assert(p.is_deep(x));
    const slice = p.set_kids_slice(s);
    const n: u32 = @intCast(slice.len);
    const pos: u32 = if (n > 0 and slice[0] == x)
        0
    else blk: {
        const lb = try p.set_lower_bound(s, x);
        if (!lb.found) return s;
        break :blk lb.pos;
    };
    if (n == 1) return p.empty_set;
    value.truncate_list(&p.set_scratch, 0);
    try p.set_scratch.ensureTotalCapacity(p.gpa, n - 1);
    p.set_scratch.appendSliceAssumeCapacity(slice[0..pos]);
    p.set_scratch.appendSliceAssumeCapacity(slice[pos + 1 .. n]);
    return p.mk_set_sorted(.scratch, p.set_scratch.items);
}

fn filter_by(p: *ValuePool, a: ValueId, b: ValueId, keep_in: bool) Error!ValueId {
    assert(p.consistent());
    const ca = try p.elems(a);
    if (!p.is_deep(ca)) try p.ensure(.deep, ca);
    const n = p.elem_count(ca);
    if (n <= 64) {
        var out: [64]ValueId = undefined;
        var w: usize = 0;
        var k: u32 = 0;
        while (k < n) : (k += 1) {
            const x = p.elem_at(ca, k);
            if (try p.contains(b, x) == keep_in) {
                out[w] = x;
                w += 1;
            }
        }
        assert(w <= n);
        return p.mk_set_sorted(.scratch, out[0..w]);
    }
    var out: std.ArrayList(ValueId) = .empty;
    defer out.deinit(p.gpa);
    var k: u32 = 0;
    while (k < n) : (k += 1) {
        const x = p.elem_at(ca, k);
        if (try p.contains(b, x) == keep_in) try out.append(p.gpa, x);
    }
    assert(out.items.len <= n);
    return p.mk_set_sorted(.scratch, out.items);
}

/// S \subseteq T (SUBSET A \subseteq SUBSET B iff A \subseteq B).
pub fn subseteq(p: *ValuePool, a0: ValueId, b0: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(a0 != none);
    var a = try set_arg(p, a0, "\\subseteq", 0);
    var b = try set_arg(p, b0, "\\subseteq", 1);
    while (p.tag(a) == .subset and p.tag(b) == .subset) {
        a = p.get(a).a;
        b = p.get(b).a;
    }
    if (!p.enumerable(a)) {
        return p.fail(
            "Attempted to evaluate an expression of form S \\subseteq T, but S was not enumerable.",
            .{},
        );
    }
    if (p.tag(a) == .interval and p.tag(b) == .interval) {
        const l1 = p.get(a).i;
        const h1 = p.interval_hi(a);
        return p.mk_bool(h1 < l1 or (l1 >= p.get(b).i and h1 <= p.interval_hi(b)));
    }
    const ca = try p.elems(a);
    const n = p.elem_count(ca);
    var k: u32 = 0;
    while (k < n) : (k += 1) {
        if (!try p.contains(b, p.elem_at(ca, k))) return p.mk_bool(false);
    }
    return p.mk_bool(true);
}

/// UNION S: lazy unless every element is a normalized enumerated set.
pub fn big_union_parts(p: *ValuePool, parts: []const ValueId) Error!ValueId {
    assert(p.consistent());
    assert(parts.len <= std.math.maxInt(u32));
    var all_enum = true;
    var total: usize = 0;
    var user_v: ValueId = none;
    var other_v: ValueId = none;
    for (parts) |x| {
        if (!p.is_set(x)) return p.fail_value(
            "Attempted to apply UNION to a set containing the non-set value ",
            x,
            "",
        );
        if (ValuePool.is_user_set(p.tag(x))) {
            if (user_v == none) user_v = x;
        } else if (other_v == none) {
            other_v = x;
        }
        if (p.tag(x) != .set_enum or p.is_raw_set(x)) {
            all_enum = false;
        } else {
            total += p.get(x).n;
        }
    }
    if (user_v != none and other_v != none) {
        return p.fail_overridden_cmp(user_v, other_v);
    }
    if (parts.len == 1 and all_enum) return parts[0];
    if (!all_enum) return p.mk_union_set(parts);
    if (total <= 64) {
        var all: [64]ValueId = undefined;
        var w: usize = 0;
        for (parts) |x| {
            const ks = p.set_kids_slice(x);
            @memcpy(all[w .. w + ks.len], ks);
            w += ks.len;
        }
        assert(w == total);
        return p.mk_set(all[0..w]);
    }
    var all: std.ArrayList(ValueId) = .empty;
    defer all.deinit(p.gpa);
    try all.ensureTotalCapacity(p.gpa, total);
    for (parts) |x| all.appendSliceAssumeCapacity(p.set_kids_slice(x));
    return p.mk_set(all.items);
}

pub fn big_union(p: *ValuePool, s: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(s != none);
    _ = try set_arg(p, s, "UNION", 0);
    if (p.tag(s) == .subset) {
        const base = p.get(s).a;
        assert(p.is_set(base));
        return base;
    }
    if (p.tag(s) == .k_subset) {
        const ent = p.get(s);
        if (ent.b == 0) return p.empty_set;
        if (p.enumerable(ent.a)) {
            const sz = try p.set_size(ent.a);
            return if (ent.b > sz) p.empty_set else ent.a;
        }
    }
    const src = if (p.is_raw_set(s)) s else try p.elems(s);
    const n = p.get(src).n;
    if (n <= 32) {
        var parts: [32]ValueId = undefined;
        @memcpy(parts[0..n], p.set_kids_slice(src));
        return big_union_parts(p, parts[0..n]);
    }
    var parts: std.ArrayList(ValueId) = .empty;
    defer parts.deinit(p.gpa);
    try parts.appendSlice(p.gpa, p.set_kids_slice(src));
    return big_union_parts(p, parts.items);
}

pub fn seq_concat(p: *ValuePool, a: ValueId, b: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(a != none);
    if (p.tag(a) == .str_v and p.tag(b) == .str_v) {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(p.gpa);
        try buf.appendSlice(p.gpa, p.text_of(a));
        try buf.appendSlice(p.gpa, p.text_of(b));
        return p.mk_str_text(buf.items);
    }
    const n = try seq_arg(p, a, "\\o", 0);
    const m = try seq_arg(p, b, "\\o", 1);
    if (n == 0) return b;
    if (m == 0) return a;
    const total = @as(usize, n) + m;
    if (total <= 64) {
        var out: [64]ValueId = undefined;
        @memcpy(out[0..n], p.kids_slice(a));
        @memcpy(out[n..total], p.kids_slice(b));
        return tuple_of(p, out[0..total]);
    }
    var out: std.ArrayList(ValueId) = .empty;
    defer out.deinit(p.gpa);
    try out.ensureTotalCapacity(p.gpa, total);
    out.appendSliceAssumeCapacity(p.kids_slice(a));
    out.appendSliceAssumeCapacity(p.kids_slice(b));
    return tuple_of(p, out.items);
}

pub fn colon_gt(p: *ValuePool, a: ValueId, b: ValueId) Error!ValueId {
    assert(p.consistent());
    try p.ensure(.deep, a);
    const f = try p.mk_fcn_sorted(.scratch, &.{a}, &.{b});
    assert(p.is_fcn_like(f));
    return f;
}

/// f @@ g: the first function wins on common points.
pub fn at_at(p: *ValuePool, a: ValueId, b: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(a != none);
    if (!p.is_fcn_like(a)) return arg_err(p, 0, "@@", "function", a);
    if (!p.is_fcn_like(b)) return arg_err(p, 1, "@@", "function", b);
    const na = p.fcn_len(a);
    const nb = p.fcn_len(b);
    if (nb == 0) return a;
    if (na == 0) return b;
    if (nb == 1 and p.tag(a) == .fcn) {
        const kb = try p.fcn_dom_at(b, 0);
        return p.fcn_at_at_singleton(a, kb, p.fcn_val_at(b, 0), false);
    }
    if (na == 1 and p.tag(b) == .fcn) {
        const ka = try p.fcn_dom_at(a, 0);
        return p.fcn_at_at_singleton(b, ka, p.fcn_val_at(a, 0), true);
    }
    const total = @as(usize, na) + nb;
    if (total <= 32) {
        var keys: [32]ValueId = undefined;
        var vals: [32]ValueId = undefined;
        var w: usize = 0;
        for ([_]ValueId{ a, b }) |f| {
            var k: u32 = 0;
            while (k < p.fcn_len(f)) : (k += 1) {
                keys[w] = try p.fcn_dom_at(f, k);
                vals[w] = p.fcn_val_at(f, k);
                w += 1;
            }
        }
        return p.mk_fcn_pairs(keys[0..w], vals[0..w]);
    }
    var keys: std.ArrayList(ValueId) = .empty;
    defer keys.deinit(p.gpa);
    var vals: std.ArrayList(ValueId) = .empty;
    defer vals.deinit(p.gpa);
    for ([_]ValueId{ a, b }) |f| {
        var k: u32 = 0;
        while (k < p.fcn_len(f)) : (k += 1) {
            try keys.append(p.gpa, try p.fcn_dom_at(f, k));
            try vals.append(p.gpa, p.fcn_val_at(f, k));
        }
    }
    return p.mk_fcn_pairs(keys.items, vals.items);
}
