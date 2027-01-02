//! Pure bitset word arithmetic and single-pass scatter primitives for packed SYMMETRY+VIEW.
const std = @import("std");
const assert = std.debug.assert;
const row = @import("packed_row.zig");

pub fn word_count(n: usize) usize {
    assert(n >= 1);
    assert(n <= row.max_bitset_elems);
    return (n + 31) / 32;
}

pub fn last_word_mask(n: usize) u32 {
    assert(n >= 1);
    assert(n <= row.max_bitset_elems);
    const shift: u5 = @intCast((0 -% n) & 31);
    return ~@as(u32, 0) >> shift;
}

pub fn count_words(src: []const u32, lmask: u32) u32 {
    assert(src.len >= 1);
    assert(src.len <= row.max_bitset_words);
    var count: u32 = 0;
    for (src[0 .. src.len - 1]) |w| count += @popCount(w);
    count += @popCount(src[src.len - 1] & lmask);
    return count;
}

pub fn cmp_eq_card(a: []const u32, b: []const u32) std.math.Order {
    assert(a.len == b.len);
    assert(a.len >= 1);
    for (a, b) |wa, wb| {
        if (wa != wb) {
            // Equal cardinality: the set containing the first difference wins (.lt).
            return std.math.order(@bitReverse(wb), @bitReverse(wa));
        }
    }
    return .eq;
}

pub fn map_word1(map: []const u16, src: u32) u32 {
    assert(map.len >= 1);
    assert(map.len <= 32);
    var out: u32 = 0;
    var bits = src;
    while (bits != 0) : (bits &= bits - 1) {
        const dst = map[@ctz(bits)];
        assert(dst < map.len);
        out |= @as(u32, 1) << @truncate(dst);
    }
    return out;
}

pub fn scatter_bitset(
    map: []const u16,
    src: []const u32,
    lmask: u32,
    out: []u32,
) void {
    assert(src.len == out.len);
    assert(src.len == word_count(map.len));
    @memset(out, 0);
    for (src, 0..) |raw, w| {
        var bits = if (w + 1 == src.len) raw & lmask else raw;
        const base_bit = w * 32;
        while (bits != 0) : (bits &= bits - 1) {
            const dst = map[base_bit + @ctz(bits)];
            assert(dst < map.len);
            out[dst >> 5] |= @as(u32, 1) << @truncate(dst);
        }
    }
    assert((out[out.len - 1] & ~lmask) == 0);
}
