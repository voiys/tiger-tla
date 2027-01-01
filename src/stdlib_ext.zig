//! FiniteSetsExt, SequencesExt, Functions and Bitwise builtins with their dispatch.

const std = @import("std");
const assert = std.debug.assert;
const community = @import("community.zig");
const value = @import("value.zig");
const v_make = @import("value_make.zig");
const ValuePool = value.ValuePool;
const ValueId = value.ValueId;
const Error = value.Error;
const none = value.none;
const stdlib = @import("stdlib.zig");
const stdlib_args = @import("stdlib_args.zig");
const stdlib_json = @import("stdlib_json.zig");
const stdlib_seq = @import("stdlib_seq.zig");
const stdlib_table = @import("stdlib_table.zig");

const Ctx = stdlib.Ctx;
const arg_err = stdlib_args.arg_err;
const fcn_vals = stdlib_args.fcn_vals;
const int_arg = stdlib_args.int_arg;
const one_arg_err = stdlib_args.one_arg_err;
const seq_arg = stdlib_args.seq_arg;
const set_arg = stdlib_args.set_arg;
const set_elems = stdlib_args.set_elems;
const tuple_of = stdlib_args.tuple_of;
const tuple_slice = stdlib_args.tuple_slice;
const to_json = stdlib_json.to_json;
const utf16_to_wtf8 = stdlib_seq.utf16_to_wtf8;
const wtf8_to_utf16 = stdlib_seq.wtf8_to_utf16;
const Fn = stdlib_table.Fn;

// ==================================================================== community modules

pub fn call_ext(ctx: *Ctx, id: Fn, args: []const ValueId) Error!ValueId {
    assert(ctx.reg_keys.items.len == ctx.reg_vals.items.len);
    const p = ctx.pool;
    assert(args.len <= 5);
    return switch (id) {
        .sum_set, .product_set => sum_product(p, args[0], id == .sum_set),
        .max, .min => max_min(p, args[0], id == .max),
        .k_subset => k_subset(p, args[0], args[1]),
        .range => range(p, args[0]),
        .is_injective => is_injective(p, args[0]),
        .anti_function => anti_function(p, args[0]),
        .restrict => restrict(p, args[0], args[1]),
        .to_set => range(p, args[0]),
        .reverse => reverse(p, args[0]),
        .cons => insert_at(p, args[1], 1, args[0], "Cons"),
        .front => front(p, args[0]),
        .last => last(p, args[0]),
        .is_prefix, .is_suffix => is_prefix(p, args[0], args[1], id == .is_suffix),
        .contains => seq_contains(p, args[0], args[1]),
        .set_to_seq => set_to_seq(p, args[0]),
        .remove_first => remove_first(p, args[0], args[1]),
        .insert_at => insert_at(
            p,
            args[0],
            try int_arg(p, args[1], "InsertAt", 1),
            args[2],
            "InsertAt",
        ),
        .remove_at => remove_at(p, args[0], args[1]),
        .replace_at => replace_at(p, args[0], args[1], args[2]),
        .longest_common_prefix => longest_common_prefix(p, args[0]),
        .bounded_seq => bounded_seq(p, args[0], args[1], "BoundedSeq"),
        .seq_of => bounded_seq(p, args[0], args[1], "SeqOf"),
        .replace_all_subseqs => replace_all_subseqs(p, args[0], args[1], args[2]),
        .to_json, .to_json_array, .to_json_object => to_json(p, args[0], id),
        .bit_and, .bit_or, .bit_xor, .shift_r => bitwise(p, id, args[0], args[1]),
        .bit_not => bit_not(p, args[0]),
        else => community.call(ctx, id, args),
    };
}

fn sum_product(p: *ValuePool, s: ValueId, sum: bool) Error!ValueId {
    assert(p.consistent());
    var xs: std.ArrayList(ValueId) = .empty;
    defer xs.deinit(p.gpa);
    try set_elems(p, try set_arg(p, s, if (sum) "SumSet" else "ProductSet", 0), &xs);
    var acc: i64 = if (sum) 0 else 1;
    for (xs.items) |x| {
        const y = try int_arg(p, x, if (sum) "+" else "*", 0);
        acc = if (sum) acc + y else std.math.mul(i64, acc, y) catch std.math.maxInt(i64);
        if (acc > value.tlc_int_max or acc < value.tlc_int_min) {
            return p.fail("Overflow when computing {s}", .{if (sum) "SumSet" else "ProductSet"});
        }
    }
    assert(acc <= value.tlc_int_max);
    return p.mk_int(acc);
}

const no_choice = "Attempted to compute the value of an expression of form\n" ++
    "CHOOSE x \\in S: P, but no " ++
    "element of S satisfied P.";

fn max_min_slice(p: *ValuePool, items: []const ValueId, is_max: bool) Error!ValueId {
    assert(p.consistent());
    if (items.len == 0) return p.fail(no_choice, .{});
    const op = if (is_max) ">=" else "=<";
    var best = try int_arg(p, items[0], op, 0);
    for (items[1..]) |x| {
        const y = try int_arg(p, x, op, 0);
        best = if (is_max) @max(best, y) else @min(best, y);
    }
    assert(items.len > 0);
    return p.mk_int(best);
}

fn max_min(p: *ValuePool, s: ValueId, is_max: bool) Error!ValueId {
    assert(p.consistent());
    const sv = try set_arg(p, s, if (is_max) "Max" else "Min", 0);
    const ent = p.get(sv);
    if (ent.tag == .interval) {
        const hi = p.interval_hi(sv);
        if (hi < ent.i) return p.fail(no_choice, .{});
        return p.mk_int(if (is_max) hi else ent.i);
    }
    if (ent.tag == .set_enum) {
        return max_min_slice(p, p.set_kids_slice(sv), is_max);
    }
    var xs: std.ArrayList(ValueId) = .empty;
    defer xs.deinit(p.gpa);
    try set_elems(p, sv, &xs);
    return max_min_slice(p, xs.items, is_max);
}

pub fn k_subset(p: *ValuePool, kv: ValueId, s: ValueId) Error!ValueId {
    assert(p.consistent());
    const k = try int_arg(p, kv, "kSubset", 0);
    _ = try set_arg(p, s, "kSubset", 1);
    if (k < 0) return p.empty_set;
    if (k == 0 and p.enumerable(s)) return p.mk_set_sorted(.scratch, &.{p.empty_set});
    if (!p.enumerable(s) or k > std.math.maxInt(u32)) return p.mk_k_subset(
        @intCast(@min(k, std.math.maxInt(u32))),
        s,
    );
    const n_i = try p.set_size(s);
    if (k > n_i) return p.empty_set;
    const count = value.binomial(n_i, @intCast(k));
    const too_many = count > 50 or value.sat_mul(count, k) > 4_000_000;
    if (too_many) return p.mk_k_subset(@intCast(k), s);
    const c = try p.elems(s);
    return p.mk_k_subset_enum(c, @intCast(k));
}

pub fn range(p: *ValuePool, f: ValueId) Error!ValueId {
    assert(p.consistent());
    if (!p.is_fcn_like(f)) return one_arg_err(p, "Range", "function", f);
    var vals: std.ArrayList(ValueId) = .empty;
    defer vals.deinit(p.gpa);
    try fcn_vals(p, f, &vals);
    assert(vals.items.len == p.fcn_len(f));
    return p.mk_set(vals.items);
}

pub fn is_injective(p: *ValuePool, f: ValueId) Error!ValueId {
    assert(p.consistent());
    if (p.tag(f) == .rec_set) {
        const n = p.get(f).n;
        var i: u32 = 0;
        while (i < n) : (i += 1) {
            var j = i + 1;
            while (j < n) : (j += 1) {
                if (try p.value_eq(p.kid(f, n + i), p.kid(f, n + j))) return p.mk_bool(false);
            }
        }
        assert(i == n);
        return p.mk_bool(true);
    }
    if (!p.is_fcn_like(f)) return one_arg_err(p, "IsInjective", "function", f);
    const n = p.fcn_len(f);
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        var j = i + 1;
        while (j < n) : (j += 1) {
            if (try p.value_eq(p.fcn_val_at(f, i), p.fcn_val_at(f, j))) return p.mk_bool(false);
        }
    }
    assert(i == n);
    return p.mk_bool(true);
}

pub fn anti_function(p: *ValuePool, f: ValueId) Error!ValueId {
    assert(p.consistent());
    if (!p.is_fcn_like(f)) return one_arg_err(p, "AntiFunction", "functions", f);
    var keys: std.ArrayList(ValueId) = .empty;
    defer keys.deinit(p.gpa);
    var vals: std.ArrayList(ValueId) = .empty;
    defer vals.deinit(p.gpa);
    var k: u32 = 0;
    while (k < p.fcn_len(f)) : (k += 1) {
        try keys.append(p.gpa, p.fcn_val_at(f, k));
        try vals.append(p.gpa, try p.fcn_dom_at(f, k));
    }
    assert(keys.items.len == vals.items.len);
    return p.mk_fcn_pairs(keys.items, vals.items);
}

/// Restrict(f, S) == [x \in S |-> f[x]]
pub fn restrict(p: *ValuePool, f: ValueId, s: ValueId) Error!ValueId {
    assert(p.consistent());
    if (!p.is_fcn_like(f)) return arg_err(p, 0, "Restrict", "function", f);
    var dom: std.ArrayList(ValueId) = .empty;
    defer dom.deinit(p.gpa);
    try set_elems(p, try set_arg(p, s, "Restrict", 1), &dom);
    var vals: std.ArrayList(ValueId) = .empty;
    defer vals.deinit(p.gpa);
    for (dom.items) |x| try vals.append(p.gpa, try p.fcn_apply(f, x));
    assert(vals.items.len == dom.items.len);
    return p.mk_fcn_sorted(.scratch, dom.items, vals.items);
}

pub fn reverse(p: *ValuePool, s: ValueId) Error!ValueId {
    assert(p.consistent());
    if (p.tag(s) == .str_v) {
        var units: std.ArrayList(u16) = .empty;
        defer units.deinit(p.gpa);
        try wtf8_to_utf16(p.gpa, p.text_of(s), &units);
        std.mem.reverse(u16, units.items);
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(p.gpa);
        try utf16_to_wtf8(p.gpa, units.items, &buf);
        return p.mk_str_text(buf.items);
    }
    const n = try seq_arg(p, s, "Reverse", 0);
    var out: std.ArrayList(ValueId) = .empty;
    defer out.deinit(p.gpa);
    try tuple_slice(p, s, 0, n, &out);
    std.mem.reverse(ValueId, out.items);
    assert(out.items.len == n);
    return tuple_of(p, out.items);
}

pub fn front(p: *ValuePool, s: ValueId) Error!ValueId {
    assert(p.consistent());
    if (p.tag(s) == .str_v) {
        var units: std.ArrayList(u16) = .empty;
        defer units.deinit(p.gpa);
        try wtf8_to_utf16(p.gpa, p.text_of(s), &units);
        if (units.items.len == 0) return s;
        var copy: std.ArrayList(u8) = .empty;
        defer copy.deinit(p.gpa);
        try utf16_to_wtf8(p.gpa, units.items[0 .. units.items.len - 1], &copy);
        return p.mk_str_text(copy.items);
    }
    const n = try seq_arg(p, s, "Front", 0);
    var out: std.ArrayList(ValueId) = .empty;
    defer out.deinit(p.gpa);
    if (n > 0) try tuple_slice(p, s, 0, n - 1, &out);
    assert(out.items.len + 1 >= n);
    return tuple_of(p, out.items);
}

pub fn last(p: *ValuePool, s: ValueId) Error!ValueId {
    assert(p.consistent());
    const n = try seq_arg(p, s, "Last", 0);
    if (n == 0) return p.fcn_apply(s, try p.mk_int(0));
    assert(n > 0);
    return p.kid(s, n - 1);
}

pub fn is_prefix(p: *ValuePool, a: ValueId, b: ValueId, suffix: bool) Error!ValueId {
    assert(p.consistent());
    const op: []const u8 = if (suffix) "IsSuffix" else "IsPrefix";
    if (p.tag(a) == .str_v and p.tag(b) == .str_v) {
        const hit = if (suffix)
            std.mem.endsWith(u8, p.text_of(b), p.text_of(a))
        else
            std.mem.startsWith(u8, p.text_of(b), p.text_of(a));
        return p.mk_bool(hit);
    }
    const n = try seq_arg(p, a, op, 0);
    const m = try seq_arg(p, b, op, 1);
    if (n > m) return p.mk_bool(false);
    const off: u32 = if (suffix) m - n else 0;
    var k: u32 = 0;
    while (k < n) : (k += 1) {
        if (!try p.value_eq(p.kid(a, k), p.kid(b, off + k))) return p.mk_bool(false);
    }
    assert(off + n <= m);
    return p.mk_bool(true);
}

/// `SequencesExt!ReplaceAllSubSeqs(r, s, t)` on both strings and sequences.
pub fn replace_all_subseqs(p: *ValuePool, r: ValueId, s: ValueId, t: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(r != none);
    assert(s != none);
    assert(t != none);
    if (p.tag(r) == .str_v and p.tag(s) == .str_v and p.tag(t) == .str_v) {
        return replace_all_strings(p, r, s, t);
    }
    const rn = try seq_arg(p, r, "ReplaceAllSubSeqs", 0);
    const sn = try seq_arg(p, s, "ReplaceAllSubSeqs", 1);
    const tn = try seq_arg(p, t, "ReplaceAllSubSeqs", 2);
    if (try p.value_eq(s, t)) return r;
    if (try p.value_eq(r, s)) return t;
    var out: std.ArrayList(ValueId) = .empty;
    defer out.deinit(p.gpa);
    if (sn == 0) {
        var i: u32 = 0;
        while (i < tn) : (i += 1) {
            try tuple_slice(p, r, 0, rn, &out);
            try out.append(p.gpa, p.kid(t, i));
        }
        return tuple_of(p, out.items);
    }
    var i: u32 = 0;
    while (i < tn) {
        if (i + sn <= tn and try tuple_match_at(p, t, i, s, sn)) {
            try tuple_slice(p, r, 0, rn, &out);
            i += sn;
        } else {
            try out.append(p.gpa, p.kid(t, i));
            i += 1;
        }
    }
    return tuple_of(p, out.items);
}

fn tuple_match_at(p: *ValuePool, t: ValueId, off: u32, s: ValueId, sn: u32) Error!bool {
    assert(off + sn <= p.fcn_len(t));
    assert(sn <= p.fcn_len(s));
    var k: u32 = 0;
    while (k < sn) : (k += 1) {
        if (!try p.value_eq(p.kid(t, off + k), p.kid(s, k))) return false;
    }
    return true;
}

fn replace_all_strings(p: *ValuePool, r: ValueId, s: ValueId, t: ValueId) Error!ValueId {
    assert(p.tag(r) == .str_v);
    assert(p.tag(s) == .str_v);
    assert(p.tag(t) == .str_v);
    if (try p.value_eq(s, t)) return r;
    if (try p.value_eq(r, s)) return t;
    var ru: std.ArrayList(u16) = .empty;
    defer ru.deinit(p.gpa);
    var su: std.ArrayList(u16) = .empty;
    defer su.deinit(p.gpa);
    var tu: std.ArrayList(u16) = .empty;
    defer tu.deinit(p.gpa);
    try wtf8_to_utf16(p.gpa, p.text_of(r), &ru);
    try wtf8_to_utf16(p.gpa, p.text_of(s), &su);
    try wtf8_to_utf16(p.gpa, p.text_of(t), &tu);
    var out_u: std.ArrayList(u16) = .empty;
    defer out_u.deinit(p.gpa);
    if (su.items.len == 0) {
        for (tu.items) |ch| {
            try out_u.appendSlice(p.gpa, ru.items);
            try out_u.append(p.gpa, ch);
        }
    } else {
        var i: usize = 0;
        while (i < tu.items.len) {
            if (i + su.items.len <= tu.items.len and
                std.mem.eql(u16, tu.items[i .. i + su.items.len], su.items))
            {
                try out_u.appendSlice(p.gpa, ru.items);
                i += su.items.len;
            } else {
                try out_u.append(p.gpa, tu.items[i]);
                i += 1;
            }
        }
    }
    var bytes: std.ArrayList(u8) = .empty;
    defer bytes.deinit(p.gpa);
    try utf16_to_wtf8(p.gpa, out_u.items, &bytes);
    assert(out_u.items.len <= std.math.maxInt(u32));
    return p.mk_str_text(bytes.items);
}

/// `LongestCommonPrefix(S)` as TLC's override (`tlc2.overrides.SequencesExt`) computes it: the
/// longest sequence (or string, for a set of strings) that is a prefix of every element of S.
pub fn longest_common_prefix(p: *ValuePool, s: ValueId) Error!ValueId {
    const op = "LongestCommonPrefix";
    assert(p.consistent());
    assert(s != none);
    if (!p.is_set(s) or !p.enumerable(s)) return one_arg_err(p, op, "non-empty set", s);
    var xs: std.ArrayList(ValueId) = .empty;
    defer xs.deinit(p.gpa);
    try set_elems(p, s, &xs);
    if (xs.items.len == 0) return one_arg_err(p, op, "non-empty set", s);
    const first = xs.items[0];
    if (p.tag(first) == .str_v) return common_text_prefix(p, s, xs.items);
    if (p.tag(first) != .tuple) return one_arg_err(p, op, "sequence", s);
    var n = p.fcn_len(first);
    for (xs.items[1..]) |x| {
        if (p.tag(x) != .tuple) return one_arg_err(p, op, "sequence", s);
        n = @min(n, p.fcn_len(x));
        var k: u32 = 0;
        while (k < n and try p.value_eq(p.kid(first, k), p.kid(x, k))) k += 1;
        n = k;
    }
    var out: std.ArrayList(ValueId) = .empty;
    defer out.deinit(p.gpa);
    try tuple_slice(p, first, 0, n, &out);
    assert(out.items.len == n);
    return tuple_of(p, out.items);
}

fn common_text_prefix(p: *ValuePool, s: ValueId, xs: []const ValueId) Error!ValueId {
    assert(xs.len > 0);
    assert(p.tag(xs[0]) == .str_v);
    var n: usize = p.text_of(xs[0]).len;
    for (xs[1..]) |x| {
        if (p.tag(x) != .str_v) return one_arg_err(p, "LongestCommonPrefix", "sequence", s);
        const a = p.text_of(xs[0]);
        const b = p.text_of(x);
        n = @min(n, b.len);
        n = std.mem.indexOfDiff(u8, a[0..n], b[0..n]) orelse n;
    }
    // Copy first: interning the result may move the bytes `text_of` points into.
    var copy: std.ArrayList(u8) = .empty;
    defer copy.deinit(p.gpa);
    try copy.appendSlice(p.gpa, p.text_of(xs[0])[0..n]);
    assert(copy.items.len == n);
    return p.mk_str_text(copy.items);
}

/// `SequencesExt!BoundedSeq(S, n)` / `SeqOf(S, n)`: `UNION {[1..m -> S] : m \in 0..n}`.
pub fn bounded_seq(p: *ValuePool, s: ValueId, n: ValueId, op: []const u8) Error!ValueId {
    assert(p.consistent());
    assert(op.len > 0);
    _ = try set_arg(p, s, op, 0);
    const hi = try int_arg(p, n, op, 1);
    if (hi < 0) return p.empty_set;
    if (hi > 1_000_000) return p.fail("{s} length bound {d} is too large.", .{ op, hi });
    var parts: std.ArrayList(ValueId) = .empty;
    defer parts.deinit(p.gpa);
    const count: usize = @intCast(hi + 1);
    try parts.ensureTotalCapacity(p.gpa, count);
    var m: i64 = 0;
    while (m <= hi) : (m += 1) {
        const dom = try p.mk_interval(1, m);
        parts.appendAssumeCapacity(try p.mk_fcn_set(dom, s));
    }
    assert(parts.items.len == count);
    return p.mk_union_set(parts.items);
}

fn seq_contains(p: *ValuePool, s: ValueId, x: ValueId) Error!ValueId {
    assert(p.consistent());
    if (p.tag(s) != .tuple) return one_arg_err(p, "Contains", "sequence", s);
    var k: u32 = 0;
    while (k < p.fcn_len(s)) : (k += 1) {
        if (try p.value_eq(p.kid(s, k), x)) return p.mk_bool(true);
    }
    assert(k == p.fcn_len(s));
    return p.mk_bool(false);
}

pub fn set_to_seq(p: *ValuePool, s: ValueId) Error!ValueId {
    assert(p.consistent());
    var xs: std.ArrayList(ValueId) = .empty;
    defer xs.deinit(p.gpa);
    try set_elems(p, try set_arg(p, s, "SetToSeq", 0), &xs);
    assert(xs.items.len <= std.math.maxInt(u32));
    return tuple_of(p, xs.items);
}

pub fn remove_first(p: *ValuePool, s: ValueId, x: ValueId) Error!ValueId {
    assert(p.consistent());
    const n = try seq_arg(p, s, "RemoveFirst", 0);
    var k: u32 = 0;
    while (k < n) : (k += 1) {
        if (!try p.value_eq(p.kid(s, k), x)) continue;
        var out: std.ArrayList(ValueId) = .empty;
        defer out.deinit(p.gpa);
        try tuple_slice(p, s, 0, k, &out);
        try tuple_slice(p, s, k + 1, n, &out);
        return tuple_of(p, out.items);
    }
    assert(k == n);
    return s;
}

pub fn insert_at(p: *ValuePool, s: ValueId, i: i64, x: ValueId, op: []const u8) Error!ValueId {
    assert(p.consistent());
    assert(x != none);
    const n = try seq_arg(p, s, op, 0);
    if (i < 1 or i > @as(i64, n) + 1) {
        return p.fail(
            "The second argument of {s} must be in the domain of its first argument (" ++
                "or Len + 1), but instead it is {d}",
            .{ op, i },
        );
    }
    const at: u32 = @intCast(i - 1);
    const total: usize = @as(usize, n) + 1;
    if (total <= 64 and p.tag(s) == .tuple) {
        var buf: [64]ValueId = undefined;
        const src = p.kids_slice(s);
        @memcpy(buf[0..at], src[0..at]);
        buf[at] = x;
        @memcpy(buf[at + 1 .. total], src[at..n]);
        return tuple_of(p, buf[0..total]);
    }
    var out: std.ArrayList(ValueId) = .empty;
    defer out.deinit(p.gpa);
    try tuple_slice(p, s, 0, at, &out);
    try out.append(p.gpa, x);
    try tuple_slice(p, s, at, n, &out);
    assert(out.items.len == total);
    return tuple_of(p, out.items);
}

pub fn remove_at(p: *ValuePool, s: ValueId, iv: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(iv != none);
    const es = p.get(s);
    if (es.tag == .tuple) {
        const i = if (ValuePool.is_small_int(iv))
            ValuePool.small_int_of(iv)
        else
            try int_arg(p, iv, "RemoveAt", 1);
        if (i >= 1 and i <= es.n) {
            return v_make.mk_tuple_remove_at(p, s, @intCast(i - 1));
        }
        return remove_at_oob(p, s, i);
    }
    const n = try seq_arg(p, s, "RemoveAt", 0);
    const i = try int_arg(p, iv, "RemoveAt", 1);
    if (i < 1 or i > n) return remove_at_oob(p, s, i);
    const at: u32 = @intCast(i - 1);
    if (n - 1 <= 64) {
        var buf: [64]ValueId = undefined;
        var w: usize = 0;
        var k: u32 = 0;
        while (k < n) : (k += 1) {
            if (k == at) continue;
            buf[w] = p.fcn_val_at(s, k);
            w += 1;
        }
        assert(w + 1 == n);
        return tuple_of(p, buf[0..w]);
    }
    var out: std.ArrayList(ValueId) = .empty;
    defer out.deinit(p.gpa);
    try tuple_slice(p, s, 0, at, &out);
    try tuple_slice(p, s, at + 1, n, &out);
    assert(out.items.len + 1 == n);
    return tuple_of(p, out.items);
}

noinline fn remove_at_oob(p: *ValuePool, s: ValueId, i: i64) Error {
    assert(p.consistent());
    assert(s != none);
    p.msg_reset();
    try p.msg_text(
        "The second argument of RemoveAt must be in the domain of its first argument:\n",
    );
    try p.msg_val(s);
    try p.msg_print("\n, but instead it is\n{d}", .{i});
    return error.EvalFailed;
}

pub fn replace_at(p: *ValuePool, s: ValueId, iv: ValueId, x: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(x != none);
    const n = try seq_arg(p, s, "ReplaceAt", 0);
    const i = try int_arg(p, iv, "ReplaceAt", 1);
    if (i < 1 or i > n) return p.fail(
        "The second argument of ReplaceAt is out of the domain: {d}",
        .{i},
    );
    const at: usize = @intCast(i - 1);
    if (n <= 64 and p.tag(s) == .tuple) {
        var buf: [64]ValueId = undefined;
        @memcpy(buf[0..n], p.kids_slice(s));
        buf[at] = x;
        return tuple_of(p, buf[0..n]);
    }
    var out: std.ArrayList(ValueId) = .empty;
    defer out.deinit(p.gpa);
    try tuple_slice(p, s, 0, n, &out);
    out.items[at] = x;
    assert(out.items.len == n);
    return tuple_of(p, out.items);
}

/// `&`, `|`, `^^` and `shiftR` as `tlc2.overrides.Bitwise` computes them: on Java's 32-bit ints
/// (`shiftR` is `>>>`, whose shift distance Java takes modulo 32).
fn bitwise(p: *ValuePool, id: Fn, a: ValueId, b: ValueId) Error!ValueId {
    assert(p.consistent());
    const name: []const u8 = switch (id) {
        .bit_and => "&",
        .bit_or => "|",
        .bit_xor => "^^",
        else => "shiftR",
    };
    const x64 = try int_arg(p, a, name, 0);
    const y64 = try int_arg(p, b, name, 1);
    if (x64 < value.tlc_int_min or x64 > value.tlc_int_max or
        y64 < value.tlc_int_min or y64 > value.tlc_int_max)
    {
        return p.fail("Overflow when computing {s}.", .{name});
    }
    const x: i32 = @intCast(x64);
    const y: i32 = @intCast(y64);
    const r: i32 = switch (id) {
        .bit_and => x & y,
        .bit_or => x | y,
        .bit_xor => x ^ y,
        else => @bitCast(@as(u32, @bitCast(x)) >> @intCast(@as(u32, @bitCast(y)) & 31)),
    };
    assert(id != .shift_r or y & 31 != 0 or r == x);
    return p.mk_int(r);
}

/// `Not` as `tlc2.overrides.Bitwise` computes it: the bits of `x` below its highest set bit are
/// flipped (`~x & (Integer.MAX_VALUE >> (numberOfLeadingZeros(x) - 1))`).
pub fn bit_not(p: *ValuePool, a: ValueId) Error!ValueId {
    assert(p.consistent());
    const x64 = try int_arg(p, a, "Not", 0);
    if (x64 < value.tlc_int_min or x64 > value.tlc_int_max) {
        return p.fail("Overflow when computing Not.", .{});
    }
    const x: i32 = @intCast(x64);
    const nlz: i32 = @clz(@as(u32, @bitCast(x)));
    const shift: u5 = @intCast((nlz - 1) & 31);
    const mask: i32 = @as(i32, std.math.maxInt(i32)) >> shift;
    const r = ~x & mask;
    assert(r >= 0);
    return p.mk_int(r);
}

test "T1663: RemoveAt stack buffer, >64 heap fallback, perm op_cache, and errors" {
    const testing = std.testing;
    const TestPools = @import("test_support.zig").TestPools;
    var tp: TestPools = undefined;
    try tp.init();
    defer tp.deinit();
    const p = &tp.pool;
    const v1 = try p.mk_int(1);
    const v2 = try p.mk_int(2);
    const v3 = try p.mk_int(3);
    const s3 = try p.promote(try p.mk_tuple(&.{ v1, v2, v3 }));
    const s13 = try p.promote(try p.mk_tuple(&.{ v1, v3 }));
    try testing.expectEqual(p.empty_tuple, try remove_at(p, try p.mk_tuple(&.{v1}), v1));
    try testing.expect(try p.value_eq(try remove_at(p, s3, v1), try p.mk_tuple(&.{ v2, v3 })));
    try testing.expect(try p.value_eq(try remove_at(p, s3, v2), s13));
    try testing.expect(try p.value_eq(try remove_at(p, s3, v3), try p.mk_tuple(&.{ v1, v2 })));
    try testing.expectEqual(s13, try stdlib.call(&tp.ctx, .remove_at, &.{ s3, v2 }));
    try testing.expectEqual(s13, try stdlib.call(&tp.ctx, .remove_at, &.{ s3, v2 }));
    try testing.expectError(error.EvalFailed, remove_at(p, s3, try p.mk_int(0)));
    try testing.expectError(error.EvalFailed, remove_at(p, s3, try p.mk_int(4)));
    try testing.expectError(error.EvalFailed, remove_at(p, v1, v1));
    try testing.expectError(error.EvalFailed, remove_at(p, s3, try p.mk_str_text("a")));
    // >64-element sequence exercises heap fallback cleanly.
    var elems: [70]ValueId = undefined;
    for (0..70) |k| elems[k] = try p.mk_int(@intCast(k + 1));
    const big = try p.mk_tuple(&elems);
    const out = try remove_at(p, big, try p.mk_int(35));
    try testing.expectEqual(@as(u32, 69), p.fcn_len(out));
    try testing.expectEqual(@as(i64, 34), p.int_of(p.kid(out, 33)));
    try testing.expectEqual(@as(i64, 36), p.int_of(p.kid(out, 34)));
}
