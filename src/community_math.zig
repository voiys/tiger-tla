//! Statistics ChiSquare and DyadicRationals builtins.

const std = @import("std");
const assert = std.debug.assert;
const intern = @import("intern.zig");
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");
const ValuePool = value.ValuePool;
const ValueId = value.ValueId;
const Error = value.Error;
const StrId = intern.StrId;
const none = value.none;
const community_graph = @import("community_graph.zig");
const community_util = @import("community_util.zig");

const compatible_tag = community_graph.compatible_tag;
const int_field = community_util.int_field;
const record = community_util.record;

// ==================================================================== Statistics

/// `ChiSquare(expected, actual, alpha)`: FALSE iff Pearson's chi-square test rejects that
/// `actual` follows `expected` at significance `alpha` (Apache Commons Math `chiSquareTest`).
pub fn chi_square(
    p: *ValuePool,
    expected: ValueId,
    actual: ValueId,
    alpha_v: ValueId,
) Error!ValueId {
    const op = "ChiSquare";
    assert(expected != none);
    assert(actual != none);
    assert(alpha_v != none);
    if (!p.is_fcn_like(expected)) return stdlib.arg_err(p, 0, op, "function", expected);
    if (!p.is_fcn_like(actual)) return stdlib.arg_err(p, 1, op, "function", actual);
    if (p.tag(alpha_v) != .str_v) {
        return stdlib.arg_err(p, 2, op, "StringValue representing a double in (0, .5]", alpha_v);
    }
    const alpha = std.fmt.parseFloat(f64, p.text_of(alpha_v)) catch {
        return stdlib.arg_err(p, 2, op, "StringValue representing a double in (0, .5]", alpha_v);
    };
    const n = p.fcn_len(expected);
    if (n < 2 or n != p.fcn_len(actual)) return p.fail("ChiSquare: the functions must have the " ++
        "same domain of at least two elements.", .{});
    if (!(alpha > 0 and alpha <= 0.5)) return p.fail("ChiSquare: alpha must be in (0, 0.5].", .{});
    var sum_e: f64 = 0;
    var sum_o: f64 = 0;
    var k: u32 = 0;
    while (k < n) : (k += 1) {
        const dk_e = try p.fcn_dom_at(expected, k);
        const dk_o = try p.fcn_dom_at(actual, k);
        const same = compatible_tag(p, dk_e, dk_o) and try p.value_eq(dk_e, dk_o);
        if (!same) return p.fail("ChiSquare: the functions must have the same domain.", .{});
        const e = p.fcn_val_at(expected, k);
        const o = p.fcn_val_at(actual, k);
        if (p.tag(e) != .int_v or p.int_of(e) <= 0) return stdlib.arg_err(p, 0, op, "function " ++
            "to positive integers", expected);
        if (p.tag(o) != .int_v or p.int_of(o) < 0) return stdlib.arg_err(p, 1, op, "function " ++
            "to natural numbers", actual);
        sum_e += @floatFromInt(p.int_of(e));
        sum_o += @floatFromInt(p.int_of(o));
    }
    if (sum_o == 0) return p.fail("ChiSquare: observed counts sum to zero.", .{});
    const ratio: f64 = if (@abs(sum_e - sum_o) > 10e-6) sum_o / sum_e else 1.0;
    var stat: f64 = 0;
    k = 0;
    while (k < n) : (k += 1) {
        const e = ratio * @as(f64, @floatFromInt(p.int_of(p.fcn_val_at(expected, k))));
        const dev = @as(f64, @floatFromInt(p.int_of(p.fcn_val_at(actual, k)))) - e;
        stat += dev * dev / e;
    }
    const df: f64 = @floatFromInt(n - 1);
    const p_value = 1.0 - gamma_p(df / 2.0, stat / 2.0);
    assert(!std.math.isNan(p_value));
    return p.mk_bool(!(p_value < alpha));
}

/// The regularized lower incomplete gamma function P(a, x) (series, or continued fraction for
/// x >= a + 1), to about 1e-15.
pub fn gamma_p(a: f64, x: f64) f64 {
    assert(a > 0);
    assert(!std.math.isNan(x));
    if (x <= 0) return 0;
    const ln_pre = a * @log(x) - x - std.math.lgamma(f64, a);
    if (x < a + 1) {
        var term: f64 = 1.0 / a;
        var sum = term;
        var k: f64 = 1;
        while (k < 10_000) : (k += 1) {
            term *= x / (a + k);
            sum += term;
            if (@abs(term) < @abs(sum) * 1e-16) break;
        }
        return std.math.clamp(sum * @exp(ln_pre), 0, 1);
    }
    // Lentz's method for the continued fraction of Q(a, x).
    const tiny: f64 = 1e-300;
    var b = x + 1 - a;
    var c: f64 = 1 / tiny;
    var d = 1 / b;
    var h = d;
    var i: f64 = 1;
    while (i < 10_000) : (i += 1) {
        const an = -i * (i - a);
        b += 2;
        d = an * d + b;
        if (@abs(d) < tiny) d = tiny;
        c = b + an / c;
        if (@abs(c) < tiny) c = tiny;
        d = 1 / d;
        const delta = d * c;
        h *= delta;
        if (@abs(delta - 1) < 1e-16) break;
    }
    return std.math.clamp(1 - @exp(ln_pre) * h, 0, 1);
}

// ==================================================================== DyadicRationals

const DyadicParts = struct {
    num: i64,
    den: i64,
    fnames: [2]StrId = .{ intern.invalid_id, intern.invalid_id },
    den_first: bool = true,
};

fn dyadic_read_fast(p: *const ValuePool, r: ValueId) ?DyadicParts {
    assert(r != none);
    assert(p.consistent());
    const e = p.get(r);
    if (e.tag != .record or e.n != 2) return null;
    const kids = p.kids_slice(r)[0..4];
    const k0 = kids[0];
    const k1 = kids[1];
    const v0 = kids[2];
    const v1 = kids[3];
    if (p.tag(v0) != .int_v or p.tag(v1) != .int_v) return null;
    const t0 = p.strings.get(k0);
    const t1 = p.strings.get(k1);
    if (std.mem.eql(u8, t0, "den") and std.mem.eql(u8, t1, "num")) {
        return .{
            .num = p.int_of(v1),
            .den = p.int_of(v0),
            .fnames = .{ k0, k1 },
            .den_first = true,
        };
    }
    if (std.mem.eql(u8, t0, "num") and std.mem.eql(u8, t1, "den")) {
        return .{
            .num = p.int_of(v0),
            .den = p.int_of(v1),
            .fnames = .{ k0, k1 },
            .den_first = false,
        };
    }
    return null;
}

fn dyadic_read(p: *ValuePool, r: ValueId, op: []const u8) Error!DyadicParts {
    assert(r != none);
    assert(op.len > 0);
    if (dyadic_read_fast(p, r)) |dp| return dp;
    const num = try int_field(p, r, "num", op);
    const den = try int_field(p, r, "den", op);
    return .{ .num = num, .den = den };
}

fn mk_dyadic(p: *ValuePool, num: i64, den: i64, hint: DyadicParts) Error!ValueId {
    assert(p.consistent());
    const v_den = try p.mk_int(den);
    const v_num = try p.mk_int(num);
    if (hint.fnames[0] != intern.invalid_id) {
        const vals = if (hint.den_first)
            [_]ValueId{ v_den, v_num }
        else
            [_]ValueId{ v_num, v_den };
        return p.mk_record_sorted(.scratch, &hint.fnames, &vals);
    }
    const vals = [_]ValueId{ v_den, v_num };
    return record(p, &.{ "den", "num" }, &vals);
}

fn dyadic_reduce_parts(p: *ValuePool, num: i64, den: i64, hint: DyadicParts) Error!ValueId {
    assert(p.consistent());
    if (num == 0 and den == 0) return p.fail("Reduce: division by zero (the gcd of 0 and 0).", .{});
    const g = std.math.gcd(@abs(num), @abs(den));
    const gi = std.math.cast(i64, g) orelse return p.fail("Overflow when reducing dyadic.", .{});
    assert(gi >= 1);
    return mk_dyadic(p, @divTrunc(num, gi), @divTrunc(den, gi), hint);
}

/// `Reduce(p)`: the fraction `[num, den]` divided by the gcd of its parts.
pub fn dyadic_reduce(p: *ValuePool, r: ValueId) Error!ValueId {
    assert(r != none);
    if (p.tag(r) != .record) return stdlib.one_arg_err(p, "Reduce", "record", r);
    const dp = try dyadic_read(p, r, "Reduce");
    if (dp.num == 0 and dp.den == 0) {
        return p.fail("Reduce: division by zero (the gcd of 0 and 0).", .{});
    }
    const g = std.math.gcd(@abs(dp.num), @abs(dp.den));
    if (g == 1) return r;
    const gi = std.math.cast(i64, g) orelse return p.fail("Overflow when reducing dyadic.", .{});
    assert(gi > 1);
    return mk_dyadic(p, @divTrunc(dp.num, gi), @divTrunc(dp.den, gi), dp);
}

fn dyadic_check_mul(p: *ValuePool, a: i64, b: i64) Error!i64 {
    assert(p.consistent());
    const prod = std.math.mul(i64, a, b) catch std.math.maxInt(i64);
    if (prod < value.tlc_int_min or prod > value.tlc_int_max) {
        return p.fail("Overflow when computing {d}*{d}", .{ a, b });
    }
    return prod;
}

/// `Add(p, q)`: exact match for `DyadicRationals!Add`.
pub fn dyadic_add(p: *ValuePool, a: ValueId, b: ValueId) Error!ValueId {
    assert(a != none);
    assert(b != none);
    if (dyadic_read_fast(p, a)) |pa| {
        if (pa.num == 0 and pa.den == 1) return b;
        const pb = try dyadic_read(p, b, "Add");
        return dyadic_add_parts(p, pa, pb);
    }
    const pa = try dyadic_read(p, a, "Add");
    if (p.tag(a) == .record and p.get(a).n == 2 and pa.num == 0 and pa.den == 1) return b;
    const pb = try dyadic_read(p, b, "Add");
    return dyadic_add_parts(p, pa, pb);
}

fn dyadic_add_parts(p: *ValuePool, pa: DyadicParts, pb: DyadicParts) Error!ValueId {
    assert(p.consistent());
    const lcn = @max(pa.den, pb.den);
    if (pa.den == 0 or pb.den == 0) return p.fail("Division by zero.", .{});
    if ((lcn == std.math.minInt(i64) and (pa.den == -1 or pb.den == -1))) {
        return p.fail("Overflow when computing dyadic Add.", .{});
    }
    const qd = @divFloor(lcn, pb.den);
    const pd = @divFloor(lcn, pa.den);
    const qn = try dyadic_check_mul(p, pb.num, qd);
    _ = try dyadic_check_mul(p, pb.den, qd);
    const pn = try dyadic_check_mul(p, pa.num, pd);
    _ = try dyadic_check_mul(p, pa.den, pd);
    const sum = std.math.add(i64, qn, pn) catch {
        return p.fail("Overflow when computing {d}+{d}", .{ qn, pn });
    };
    if (sum < value.tlc_int_min or sum > value.tlc_int_max) {
        return p.fail("Overflow when computing {d}+{d}", .{ qn, pn });
    }
    const hint = if (pa.fnames[0] != intern.invalid_id) pa else pb;
    return dyadic_reduce_parts(p, sum, lcn, hint);
}

/// `Half(p)`: exact match for `DyadicRationals!Half`.
pub fn dyadic_half(p: *ValuePool, r: ValueId) Error!ValueId {
    assert(r != none);
    const dp = try dyadic_read(p, r, "Half");
    const den2 = try dyadic_check_mul(p, dp.den, 2);
    return dyadic_reduce_parts(p, dp.num, den2, dp);
}

/// `IsDyadicRational(r)`: exact match for `\E i \in 0..r.den : 2^i = r.den`.
pub fn dyadic_is_dyadic(p: *ValuePool, r: ValueId) Error!ValueId {
    assert(r != none);
    const den = if (dyadic_read_fast(p, r)) |dp|
        dp.den
    else
        try int_field(p, r, "den", "IsDyadicRational");
    if (den <= 0) return p.mk_bool(false);
    if ((den & (den - 1)) == 0 and den <= (@as(i64, 1) << 30)) return p.mk_bool(true);
    if (den <= 30) return p.mk_bool(false);
    return p.fail("Overflow when computing 2^31", .{});
}
