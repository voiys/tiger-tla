//! Checked `i128` arithmetic and exact rationals (`Rat`) for the CDCL(T) solver.

const std = @import("std");
const assert = std.debug.assert;

pub const ArithError = error{ArithmeticOverflow};

pub fn checked_add(a: i128, b: i128) ArithError!i128 {
    comptime assert(@bitSizeOf(i128) == 128);
    const res = @addWithOverflow(a, b);
    if (res[1] != 0) return error.ArithmeticOverflow;
    assert(res[1] == 0);
    return res[0];
}

pub fn checked_sub(a: i128, b: i128) ArithError!i128 {
    comptime assert(@bitSizeOf(i128) == 128);
    const res = @subWithOverflow(a, b);
    if (res[1] != 0) return error.ArithmeticOverflow;
    assert(res[1] == 0);
    return res[0];
}

pub fn checked_mul(a: i128, b: i128) ArithError!i128 {
    comptime assert(@bitSizeOf(i128) == 128);
    const res = @mulWithOverflow(a, b);
    if (res[1] != 0) return error.ArithmeticOverflow;
    assert(res[1] == 0);
    return res[0];
}

pub fn checked_neg(a: i128) ArithError!i128 {
    comptime assert(std.math.minInt(i128) < 0);
    if (a == std.math.minInt(i128)) return error.ArithmeticOverflow;
    assert(a != std.math.minInt(i128));
    return -a;
}

pub fn abs_i128(a: i128) ArithError!u128 {
    comptime assert(std.math.minInt(i128) < 0);
    if (a == std.math.minInt(i128)) return error.ArithmeticOverflow;
    const out: u128 = if (a < 0) @intCast(-a) else @intCast(a);
    assert(out <= @as(u128, @intCast(std.math.maxInt(i128))));
    return out;
}

pub fn gcd_u128(a_in: u128, b_in: u128) u128 {
    var a = a_in;
    var b = b_in;
    var steps: u32 = 0;
    while (b != 0) : (steps += 1) {
        assert(steps < 256);
        const r = a % b;
        a = b;
        b = r;
    }
    assert(b == 0);
    return a;
}

pub const Rat = struct {
    num: i128,
    den: i128,

    pub const zero: Rat = .{ .num = 0, .den = 1 };
    pub const one: Rat = .{ .num = 1, .den = 1 };

    pub fn from_int(v: i128) Rat {
        const r: Rat = .{ .num = v, .den = 1 };
        assert(r.den == 1);
        assert(r.num == v);
        return r;
    }

    pub fn make(num_in: i128, den_in: i128) ArithError!Rat {
        assert(den_in != 0);
        if (num_in == 0) return zero;
        var num = num_in;
        var den = den_in;
        if (den < 0) {
            num = try checked_neg(num);
            den = try checked_neg(den);
        }
        const g = gcd_u128(try abs_i128(num), @intCast(den));
        assert(g >= 1);
        const gi: i128 = @intCast(g);
        const out: Rat = .{ .num = @divExact(num, gi), .den = @divExact(den, gi) };
        assert(out.den > 0);
        return out;
    }

    pub fn neg(a: Rat) ArithError!Rat {
        assert(a.den > 0);
        const r: Rat = .{ .num = try checked_neg(a.num), .den = a.den };
        assert(r.den == a.den);
        return r;
    }

    pub fn add(a: Rat, b: Rat) ArithError!Rat {
        assert(a.den > 0);
        assert(b.den > 0);
        if (a.num == 0) return b;
        if (b.num == 0) return a;
        if (a.den == 1 and b.den == 1) return from_int(try checked_add(a.num, b.num));
        const g: i128 = @intCast(gcd_u128(@intCast(a.den), @intCast(b.den)));
        const ad = @divExact(a.den, g);
        const bd = @divExact(b.den, g);
        const t1 = try checked_mul(a.num, bd);
        const t2 = try checked_mul(b.num, ad);
        const n = try checked_add(t1, t2);
        const d = try checked_mul(ad, b.den);
        assert(d > 0);
        return make(n, d);
    }

    pub fn sub(a: Rat, b: Rat) ArithError!Rat {
        assert(a.den > 0);
        assert(b.den > 0);
        if (b.num == 0) return a;
        return add(a, try b.neg());
    }

    pub fn mul(a: Rat, b: Rat) ArithError!Rat {
        assert(a.den > 0);
        assert(b.den > 0);
        if (a.num == 0 or b.num == 0) return zero;
        if (a.den == 1 and b.den == 1) return from_int(try checked_mul(a.num, b.num));
        const g1: i128 = @intCast(gcd_u128(try abs_i128(a.num), @intCast(b.den)));
        const g2: i128 = @intCast(gcd_u128(try abs_i128(b.num), @intCast(a.den)));
        const n = try checked_mul(@divExact(a.num, g1), @divExact(b.num, g2));
        const d = try checked_mul(@divExact(a.den, g2), @divExact(b.den, g1));
        assert(d > 0);
        return .{ .num = n, .den = d };
    }

    pub fn div(a: Rat, b: Rat) ArithError!Rat {
        assert(a.den > 0);
        assert(b.den > 0);
        assert(b.num != 0);
        var inv_num = b.den;
        var inv_den = b.num;
        if (inv_den < 0) {
            inv_num = try checked_neg(inv_num);
            inv_den = try checked_neg(inv_den);
        }
        return mul(a, .{ .num = inv_num, .den = inv_den });
    }

    pub fn cmp(a: Rat, b: Rat) ArithError!std.math.Order {
        assert(a.den > 0);
        assert(b.den > 0);
        if (a.num == b.num and a.den == b.den) return .eq;
        if (a.num <= 0 and b.num > 0) return .lt;
        if (a.num >= 0 and b.num < 0) return .gt;
        if (a.den == b.den) return std.math.order(a.num, b.num);
        const g: i128 = @intCast(gcd_u128(@intCast(a.den), @intCast(b.den)));
        const lhs = try checked_mul(a.num, @divExact(b.den, g));
        const rhs = try checked_mul(b.num, @divExact(a.den, g));
        return std.math.order(lhs, rhs);
    }

    pub fn cmp_int(a: Rat, v: i128) ArithError!std.math.Order {
        assert(a.den > 0);
        if (a.den == 1) return std.math.order(a.num, v);
        const rhs = try checked_mul(v, a.den);
        assert(a.den > 1);
        return std.math.order(a.num, rhs);
    }

    pub inline fn is_int(a: Rat) bool {
        assert(a.den > 0);
        return a.den == 1;
    }

    pub fn floor_int(a: Rat) i128 {
        assert(a.den > 0);
        const f = @divFloor(a.num, a.den);
        assert(a.den == 1 or f * a.den < a.num);
        return f;
    }

    pub fn ceil_int(a: Rat) ArithError!i128 {
        assert(a.den > 0);
        if (a.den == 1) return a.num;
        return checked_add(@divFloor(a.num, a.den), 1);
    }

    pub fn frac(a: Rat) Rat {
        assert(a.den > 0);
        const rem = @mod(a.num, a.den);
        assert(rem >= 0);
        assert(rem < a.den);
        return .{ .num = rem, .den = a.den };
    }
};

pub fn lcm_i128(a: i128, b: i128) ArithError!i128 {
    assert(a > 0);
    assert(b > 0);
    const g: i128 = @intCast(gcd_u128(@intCast(a), @intCast(b)));
    assert(g >= 1);
    return checked_mul(@divExact(a, g), b);
}
