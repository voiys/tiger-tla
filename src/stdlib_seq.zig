//! Sequences, FiniteSets, Cardinality, ToString and Permutations builtins and their dispatch.

const std = @import("std");
const assert = std.debug.assert;
const value = @import("value.zig");
const ValuePool = value.ValuePool;
const ValueId = value.ValueId;
const Error = value.Error;
const none = value.none;
const stdlib = @import("stdlib.zig");
const stdlib_args = @import("stdlib_args.zig");
const stdlib_bags = @import("stdlib_bags.zig");
const stdlib_table = @import("stdlib_table.zig");
const stdlib_tlc = @import("stdlib_tlc.zig");

const Ctx = stdlib.Ctx;
const int_arg = stdlib_args.int_arg;
const seq_arg = stdlib_args.seq_arg;
const set_arg = stdlib_args.set_arg;
const set_elems = stdlib_args.set_elems;
const tuple_of = stdlib_args.tuple_of;
const tuple_slice = stdlib_args.tuple_slice;
const call_bags = stdlib_bags.call_bags;
const Fn = stdlib_table.Fn;
const call_tlc = stdlib_tlc.call_tlc;

pub fn call_modules(ctx: *Ctx, id: Fn, args: []const ValueId) Error!ValueId {
    assert(ctx.reg_keys.items.len == ctx.reg_vals.items.len);
    const p = ctx.pool;
    assert(args.len <= 5);
    return switch (id) {
        .seq => p.mk_seq_set(try set_arg(p, args[0], "Seq", 0)),
        .len => len(p, args[0]),
        .append => append(p, args[0], args[1]),
        .head => head(p, args[0]),
        .tail => tail(p, args[0]),
        .sub_seq => sub_seq(p, args[0], args[1], args[2]),
        .is_finite_set => is_finite_set(p, args[0]),
        .cardinality => cardinality(p, args[0]),
        .print, .print_t, .assert_op, .java_time, .tlc_get, .tlc_set => call_tlc(ctx, id, args),
        .random_element, .assert_eq => call_tlc(ctx, id, args),
        .permutations => permutations(p, args[0]),
        .to_string => to_string(p, args[0]),
        .tlc_eval => tlc_eval(p, args[0]),
        else => call_bags(ctx, id, args),
    };
}

pub fn tlc_eval(p: *ValuePool, v: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(v != none);
    if (p.is_raw_set(v)) return p.elems(v);
    if (p.is_set(v) and p.enumerable(v)) return p.elems(v);
    return v;
}

/// Decodes WTF-8 bytes (UTF-8 plus unpaired surrogate 3-byte sequences) into UTF-16 code units.
pub fn wtf8_to_utf16(
    gpa: std.mem.Allocator,
    text: []const u8,
    out: *std.ArrayList(u16),
) Error!void {
    assert(text.len <= std.math.maxInt(u32));
    assert(out.items.len == 0);
    var i: usize = 0;
    while (i < text.len) {
        const b0 = text[i];
        if (b0 < 0x80) {
            try out.append(gpa, b0);
            i += 1;
        } else if ((b0 & 0xE0) == 0xC0 and i + 1 < text.len) {
            const cp: u21 = (@as(u21, b0 & 0x1F) << 6) | @as(u21, text[i + 1] & 0x3F);
            try out.append(gpa, @intCast(cp));
            i += 2;
        } else if ((b0 & 0xF0) == 0xE0 and i + 2 < text.len) {
            const cp: u21 = (@as(u21, b0 & 0x0F) << 12) |
                (@as(u21, text[i + 1] & 0x3F) << 6) | @as(u21, text[i + 2] & 0x3F);
            try out.append(gpa, @intCast(cp));
            i += 3;
        } else if ((b0 & 0xF8) == 0xF0 and i + 3 < text.len) {
            const cp: u21 = (@as(u21, b0 & 0x07) << 18) |
                (@as(u21, text[i + 1] & 0x3F) << 12) |
                (@as(u21, text[i + 2] & 0x3F) << 6) | @as(u21, text[i + 3] & 0x3F);
            const sub = cp - 0x10000;
            try out.append(gpa, @intCast(0xD800 + (sub >> 10)));
            try out.append(gpa, @intCast(0xDC00 + (sub & 0x3FF)));
            i += 4;
        } else {
            try out.append(gpa, b0);
            i += 1;
        }
    }
}

/// Encodes UTF-16 code units back into WTF-8 bytes (preserving lone surrogates losslessly).
pub fn utf16_to_wtf8(
    gpa: std.mem.Allocator,
    units: []const u16,
    out: *std.ArrayList(u8),
) Error!void {
    assert(units.len <= std.math.maxInt(u32));
    assert(out.items.len == 0);
    var i: usize = 0;
    while (i < units.len) {
        const u = units[i];
        if (u >= 0xD800 and u <= 0xDBFF and i + 1 < units.len and
            units[i + 1] >= 0xDC00 and units[i + 1] <= 0xDFFF)
        {
            const cp: u21 = 0x10000 +
                (@as(u21, u - 0xD800) << 10) + @as(u21, units[i + 1] - 0xDC00);
            try out.appendSlice(gpa, &.{
                @intCast(0xF0 | (cp >> 18)),
                @intCast(0x80 | ((cp >> 12) & 0x3F)),
                @intCast(0x80 | ((cp >> 6) & 0x3F)),
                @intCast(0x80 | (cp & 0x3F)),
            });
            i += 2;
        } else if (u < 0x80) {
            try out.append(gpa, @intCast(u));
            i += 1;
        } else if (u < 0x800) {
            try out.appendSlice(gpa, &.{
                @intCast(0xC0 | (u >> 6)),
                @intCast(0x80 | (u & 0x3F)),
            });
            i += 1;
        } else {
            try out.appendSlice(gpa, &.{
                @intCast(0xE0 | (u >> 12)),
                @intCast(0x80 | ((u >> 6) & 0x3F)),
                @intCast(0x80 | (u & 0x3F)),
            });
            i += 1;
        }
    }
}

fn utf16_len(text: []const u8) u32 {
    assert(text.len <= std.math.maxInt(u32));
    var n: u32 = 0;
    var i: usize = 0;
    while (i < text.len) {
        const b0 = text[i];
        if (b0 < 0x80) {
            n += 1;
            i += 1;
        } else if ((b0 & 0xE0) == 0xC0 and i + 1 < text.len) {
            n += 1;
            i += 2;
        } else if ((b0 & 0xF0) == 0xE0 and i + 2 < text.len) {
            n += 1;
            i += 3;
        } else if ((b0 & 0xF8) == 0xF0 and i + 3 < text.len) {
            n += 2;
            i += 4;
        } else {
            n += 1;
            i += 1;
        }
    }
    assert(n <= text.len);
    return n;
}

pub fn len(p: *ValuePool, s: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(s != none);
    if (p.tag(s) == .str_v) return p.mk_int(utf16_len(p.text_of(s)));
    const n = try seq_arg(p, s, "Len", 0);
    return p.mk_int(n);
}

pub fn append(p: *ValuePool, s: ValueId, x: ValueId) Error!ValueId {
    assert(p.consistent());
    const n = try seq_arg(p, s, "Append", 0);
    if (n < 64) {
        var out: [64]ValueId = undefined;
        if (n > 0) @memcpy(out[0..n], p.kids_slice(s));
        out[n] = x;
        assert(n + 1 <= out.len);
        return tuple_of(p, out[0 .. n + 1]);
    }
    var out: std.ArrayList(ValueId) = .empty;
    defer out.deinit(p.gpa);
    try out.ensureTotalCapacity(p.gpa, @as(usize, n) + 1);
    out.appendSliceAssumeCapacity(p.kids_slice(s));
    out.appendAssumeCapacity(x);
    assert(out.items.len == n + 1);
    return tuple_of(p, out.items);
}

pub fn head(p: *ValuePool, s: ValueId) Error!ValueId {
    assert(p.consistent());
    const n = try seq_arg(p, s, "Head", 0);
    if (n == 0) return p.fail("Attempted to apply Head to the empty sequence.", .{});
    assert(n > 0);
    return p.kid(s, 0);
}

pub fn tail(p: *ValuePool, s: ValueId) Error!ValueId {
    assert(p.consistent());
    if (p.tag(s) == .str_v) {
        var units: std.ArrayList(u16) = .empty;
        defer units.deinit(p.gpa);
        try wtf8_to_utf16(p.gpa, p.text_of(s), &units);
        if (units.items.len == 0) {
            return p.fail("Attempted to apply Tail to the empty sequence.", .{});
        }
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(p.gpa);
        try utf16_to_wtf8(p.gpa, units.items[1..], &buf);
        return p.mk_str_text(buf.items);
    }
    const n = try seq_arg(p, s, "Tail", 0);
    if (n == 0) return p.fail("Attempted to apply Tail to the empty sequence.", .{});
    if (n == 1) return p.empty_tuple;
    const rem = n - 1;
    if (rem <= 64) {
        var out: [64]ValueId = undefined;
        @memcpy(out[0..rem], p.kids_slice(s)[1..n]);
        assert(rem + 1 == n);
        return tuple_of(p, out[0..rem]);
    }
    var out: std.ArrayList(ValueId) = .empty;
    defer out.deinit(p.gpa);
    try tuple_slice(p, s, 1, n, &out);
    assert(out.items.len + 1 == n);
    return tuple_of(p, out.items);
}

pub fn sub_seq(p: *ValuePool, s: ValueId, mv: ValueId, nv: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(s != none);
    const m = try int_arg(p, mv, "SubSeq", 1);
    const n = try int_arg(p, nv, "SubSeq", 2);
    if (p.tag(s) == .str_v) {
        if (m > n) return p.mk_str_text("");
        var units: std.ArrayList(u16) = .empty;
        defer units.deinit(p.gpa);
        try wtf8_to_utf16(p.gpa, p.text_of(s), &units);
        const ulen: i64 = @intCast(units.items.len);
        const lo: usize = @intCast(std.math.clamp(m - 1, 0, ulen));
        const hi: usize = @intCast(std.math.clamp(n, 0, ulen));
        if (lo >= hi) return p.mk_str_text("");
        var copy: std.ArrayList(u8) = .empty;
        defer copy.deinit(p.gpa);
        try utf16_to_wtf8(p.gpa, units.items[lo..hi], &copy);
        return p.mk_str_text(copy.items);
    }
    const len_s = try seq_arg(p, s, "SubSeq", 0);
    if (m > n) return p.empty_tuple;
    if (m < 1 or n > len_s) {
        p.msg_reset();
        const which: []const u8 = if (m < 1) "second" else "third";
        try p.msg_print(
            "The {s} argument of SubSeq must be in the domain of its first argument:\n",
            .{which},
        );
        try p.msg_val(s);
        try p.msg_print("\n, but instead it is\n{d}", .{if (m < 1) m else n});
        return error.EvalFailed;
    }
    const lo: u32 = @intCast(m - 1);
    const hi: u32 = @intCast(n);
    const cnt = hi - lo;
    if (cnt <= 64) {
        var out: [64]ValueId = undefined;
        @memcpy(out[0..cnt], p.kids_slice(s)[lo..hi]);
        return tuple_of(p, out[0..cnt]);
    }
    var out: std.ArrayList(ValueId) = .empty;
    defer out.deinit(p.gpa);
    try tuple_slice(p, s, lo, hi, &out);
    return tuple_of(p, out.items);
}

/// A product, record set or function set that an empty component makes empty although another
/// component is infinite.
fn empty_product(p: *const ValuePool, s: ValueId) bool {
    assert(p.consistent());
    const x = p.get(s);
    assert(ValuePool.is_set_tag(x.tag));
    return switch (x.tag) {
        .cross, .rec_set => blk: {
            const off: u32 = if (x.tag == .rec_set) x.n else 0;
            var k: u32 = 0;
            while (k < x.n) : (k += 1) {
                if (known_empty(p, p.kid(s, off + k))) break :blk true;
            }
            break :blk false;
        },
        .fcn_set => known_empty(p, x.b) and !known_empty(p, x.a),
        else => false,
    };
}

fn known_empty(p: *const ValuePool, s: ValueId) bool {
    assert(p.consistent());
    assert(s != none);
    const x = p.get(s);
    if (!ValuePool.is_set_tag(x.tag)) return false;
    return switch (x.tag) {
        .set_enum => x.n == 0,
        .interval => p.interval_hi(s) < x.i,
        else => false,
    };
}

fn filter_non_finite_base(p: *const ValuePool, root: ValueId) ?ValueId {
    assert(root != none);
    assert(p.consistent());
    var stack: [64]ValueId = undefined;
    var sp: usize = 0;
    stack[sp] = root;
    sp += 1;
    var steps: u32 = 0;
    while (sp > 0 and steps < 256) : (steps += 1) {
        sp -= 1;
        const cur = stack[sp];
        const ent = p.get(cur);
        switch (ent.tag) {
            .filter_set => if (!p.get(ent.a).fin) return ent.a,
            .cup => {
                if (sp + 2 <= stack.len) {
                    stack[sp] = ent.a;
                    stack[sp + 1] = ent.b;
                    sp += 2;
                }
            },
            .union_set => {
                if (sp + ent.n <= stack.len) {
                    var k: u32 = 0;
                    while (k < ent.n) : (k += 1) {
                        stack[sp] = p.kid(cur, k);
                        sp += 1;
                    }
                }
            },
            else => {},
        }
    }
    return null;
}

fn fail_filter_non_finite(p: *ValuePool, base: ValueId) Error {
    assert(p.consistent());
    assert(base != none);
    return p.fail_value(
        "Attempted to check if expression of form {x \\in S : p(x)} is a finite set, " ++
            "but cannot check if S:\n",
        base,
        "\nis finite.",
    );
}

fn is_set_finite_val(p: *ValuePool, root: ValueId) Error!bool {
    assert(p.consistent());
    assert(root != none);
    const Frame = struct { s: ValueId, next: u8 = 0 };
    var frames: [64]Frame = undefined;
    var vals: [64]bool = undefined;
    var fp: usize = 1;
    var vp: usize = 0;
    frames[0] = .{ .s = root };
    var steps: u32 = 0;
    while (fp > 0) : (steps += 1) {
        if (steps >= 1024) {
            return p.fail_value("Attempted to check if the set ", root, "is finite.");
        }
        const f = &frames[fp - 1];
        const ent = p.get(f.s);
        assert(ValuePool.is_set_tag(ent.tag));
        if (ent.tag == .cap or ent.tag == .diff) {
            if (f.next == 0) {
                if (fp >= frames.len) {
                    return p.fail_value("Attempted to check if the set ", f.s, "is finitent.");
                }
                f.next = 1;
                frames[fp] = .{ .s = ent.a };
                fp += 1;
            } else if (f.next == 1) {
                vp -= 1;
                if (vals[vp]) {
                    fp -= 1;
                    vals[vp] = true;
                    vp += 1;
                } else {
                    if (fp >= frames.len) {
                        return p.fail_value("Attempted to check if the set ", f.s, "is finitent.");
                    }
                    f.next = 2;
                    frames[fp] = .{ .s = ent.b };
                    fp += 1;
                }
            } else {
                vp -= 1;
                if (!vals[vp]) {
                    return p.fail_value("Attempted to check if the set ", f.s, "is finitent.");
                }
                fp -= 1;
                vals[vp] = (ent.tag == .cap);
                vp += 1;
            }
            continue;
        }
        if (filter_non_finite_base(p, f.s)) |base| return fail_filter_non_finite(p, base);
        const fin = ent.fin or p.enumerable(f.s) or empty_product(p, f.s) or
            (try p.finite_size(f.s)) != null;
        fp -= 1;
        vals[vp] = fin;
        vp += 1;
    }
    assert(vp == 1);
    return vals[0];
}

pub fn is_finite_set(p: *ValuePool, s: ValueId) Error!ValueId {
    assert(p.consistent());
    const v = try set_arg(p, s, "IsFiniteSet", 0);
    if (filter_non_finite_base(p, v)) |base| return fail_filter_non_finite(p, base);
    const fin = try is_set_finite_val(p, v);
    assert(v != none);
    return p.mk_bool(fin);
}

fn k_subset_card_overflow(p: *ValuePool, s: ValueId) Error {
    const x = p.get(s);
    assert(x.tag == .k_subset);
    const n = p.known_size(x.a);
    assert(n >= 0);
    return p.fail("k={d} and n={d}", .{ x.b, n });
}

pub fn cardinality(p: *ValuePool, s: ValueId) Error!ValueId {
    assert(p.consistent());
    _ = try set_arg(p, s, "Cardinality", 0);
    if (!p.enumerable(s)) {
        if (empty_product(p, s)) return p.mk_int(0);
        const tag = p.tag(s);
        if (tag == .seq_set) {
            return p.fail_value("Attempted to compute cardinality of the value\n", s, "");
        }
        if (tag == .inf_nat or tag == .inf_int or tag == .inf_real or tag == .inf_string) {
            return p.mk_int(try p.set_size(s));
        }
        if (tag == .filter_set or tag == .cup or tag == .cap or tag == .diff or tag == .union_set) {
            return p.not_enumerable(s);
        }
        if (tag == .cross or tag == .rec_set or tag == .fcn_set or tag == .subset) {
            const sz = try p.set_size(s);
            if (sz <= value.tlc_int_max) return p.mk_int(sz);
            return p.fail_value("Overflow when computing the number of elements in:\n", s, "");
        }
        if (try p.finite_size(s)) |ks| {
            if (ks <= value.tlc_int_max) return p.mk_int(ks);
            if (tag == .k_subset) return k_subset_card_overflow(p, s);
            return p.fail_value("Overflow when computing the number of elements in:\n", s, "");
        }
        return p.fail_value("Attempted to compute the cardinality of the infinite set ", s, "");
    }
    const n = try p.set_size(s);
    if (n > value.tlc_int_max) {
        if (p.tag(s) == .k_subset) return k_subset_card_overflow(p, s);
        return p.fail_value("Overflow when computing the number of elements in:\n", s, "");
    }
    assert(n >= 0);
    return p.mk_int(n);
}

pub fn to_string(p: *ValuePool, v: ValueId) Error!ValueId {
    assert(p.consistent());
    var target = v;
    if (p.tag(target) == .k_subset) {
        const ent = p.get(target);
        const ks = (try p.finite_size(target)) orelse -1;
        if (ks > value.tlc_int_max) return k_subset_card_overflow(p, target);
        if (ent.b > 0 and ks > 0 and ks <= 50) {
            target = try p.mk_k_subset_enum(ent.a, ent.b);
        }
    } else if (p.is_raw_set(target)) {
        _ = try p.elems(target);
    }
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(p.gpa);
    try p.format_value(target, &buf);
    assert(buf.items.len > 0);
    return p.mk_str_text(buf.items);
}

/// Permutations(S): every bijection S -> S, in normalized set order.
pub fn permutations(p: *ValuePool, s: ValueId) Error!ValueId {
    assert(p.consistent());
    var elems: std.ArrayList(ValueId) = .empty;
    defer elems.deinit(p.gpa);
    try set_elems(p, try set_arg(p, s, "Permutations", 0), &elems);
    const n = elems.items.len;
    if (n > 10) return p.fail(
        "Attempted to compute Permutations of a set with {d} elements; this is too large.",
        .{n},
    );
    var idx: std.ArrayList(u32) = .empty;
    defer idx.deinit(p.gpa);
    var k: u32 = 0;
    while (k < n) : (k += 1) try idx.append(p.gpa, k);
    var out: std.ArrayList(ValueId) = .empty;
    defer out.deinit(p.gpa);
    var vals: std.ArrayList(ValueId) = .empty;
    defer vals.deinit(p.gpa);
    while (true) {
        vals.clearRetainingCapacity();
        for (idx.items) |ix| try vals.append(p.gpa, elems.items[ix]);
        try out.append(p.gpa, try p.mk_fcn_sorted(.scratch, elems.items, vals.items));
        if (!next_permutation(idx.items)) break;
    }
    assert(out.items.len >= 1);
    return p.mk_set(out.items);
}

/// Lexicographic successor of an index permutation; false after the last one.
fn next_permutation(a: []u32) bool {
    assert(a.len <= std.math.maxInt(u32));
    if (a.len < 2) return false;
    var i: usize = a.len - 1;
    while (i > 0 and a[i - 1] >= a[i]) i -= 1;
    if (i == 0) return false;
    var j: usize = a.len - 1;
    while (a[j] <= a[i - 1]) j -= 1;
    std.mem.swap(u32, &a[i - 1], &a[j]);
    std.mem.reverse(u32, a[i..]);
    assert(i >= 1);
    return true;
}
