//! Pure JSON helpers (value extraction, first-value scanning, ordered tallies) shared by
//! the tiger-lint runner modules. Nothing here touches the filesystem or a subprocess.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

pub const Json = std.json.Value;

/// Float bounds that always fit an `i64` (|2^63| is about 9.22e18).
const float_int_limit: f64 = 9.0e18;

/// End offset (exclusive) of the JSON value starting at `text[0]`, or null when `text`
/// does not start with an object/array or is unbalanced (the text is untrusted).
pub fn jsonEnd(text: []const u8) ?usize {
    if (text.len == 0) return null;
    if (text[0] != '{' and text[0] != '[') return null;
    var depth: usize = 0;
    var in_str = false;
    var i: usize = 0;
    while (i < text.len) : (i += 1) {
        const c = text[i];
        if (in_str) {
            if (c == '\\') i += 1 else if (c == '"') in_str = false;
            continue;
        }
        switch (c) {
            '"' => in_str = true,
            '{', '[' => depth += 1,
            '}', ']' => {
                depth -= 1;
                if (depth == 0) return i + 1;
            },
            else => {},
        }
    }
    return null;
}

/// Object member lookup; null for non-objects and missing keys.
pub fn objGet(v: Json, key: []const u8) ?Json {
    assert(key.len > 0);
    return switch (v) {
        .object => |m| m.get(key),
        else => null,
    };
}

pub fn jsonStr(v: ?Json, default: []const u8) []const u8 {
    const val = v orelse return default;
    return switch (val) {
        .string => |s| s,
        else => default,
    };
}

/// Integer value of `v`, else `default`. Never traps: see `optIntStrict`.
pub fn jsonInt(v: ?Json, default: i64) i64 {
    return optIntStrict(v) orelse default;
}

/// Integer value of `v`: an `.integer`, or a `.float` that is integral and in range.
/// Null for anything else (missing, wrong type, fractional, NaN/Inf or out-of-range
/// float), so external JSON can neither trap nor be silently coerced to a number.
pub fn optIntStrict(v: ?Json) ?i64 {
    const val = v orelse return null;
    return switch (val) {
        .integer => |n| n,
        .float => |f| floatToInt(f),
        else => null,
    };
}

fn floatToInt(f: f64) ?i64 {
    // NaN fails both comparisons, so it lands in the null branch too.
    if (!(f >= -float_int_limit and f <= float_int_limit)) return null;
    if (f != @trunc(f)) return null;
    return @intFromFloat(f);
}

pub fn jsonArr(v: ?Json) []const Json {
    const val = v orelse return &.{};
    const items: []const Json = switch (val) {
        .array => |arr| arr.items,
        else => &.{},
    };
    return items;
}

/// Scalar JSON value rendered as text (`?` for null/containers), like Python `str`.
pub fn jsonText(a: Allocator, v: ?Json) ![]const u8 {
    const val = v orelse return "?";
    const text: []const u8 = switch (val) {
        .string => |str| str,
        .integer => |n| try std.fmt.allocPrint(a, "{d}", .{n}),
        .number_string => |str| str,
        else => "?",
    };
    assert(text.len > 0 or val == .string);
    return text;
}

/// Ordered (first-seen) count of `(first, second)` pairs; `sortDesc` is stable.
pub const Tally = struct {
    pub const Row = struct { first: []const u8, second: []const u8, n: usize };

    rows: std.ArrayList(Row) = .empty,

    pub fn add(self: *Tally, a: Allocator, first: []const u8, second: []const u8) !void {
        for (self.rows.items) |*row| {
            if (!std.mem.eql(u8, row.first, first)) continue;
            if (!std.mem.eql(u8, row.second, second)) continue;
            row.n += 1;
            return;
        }
        try self.rows.append(a, .{ .first = first, .second = second, .n = 1 });
    }

    fn more(_: void, lhs: Row, rhs: Row) bool {
        assert(lhs.n > 0);
        assert(rhs.n > 0);
        return lhs.n > rhs.n;
    }

    pub fn sortDesc(self: *Tally) void {
        std.mem.sort(Row, self.rows.items, {}, more);
    }

    pub fn total(self: Tally) usize {
        var sum: usize = 0;
        for (self.rows.items) |row| sum += row.n;
        assert(sum >= self.rows.items.len);
        return sum;
    }
};

test "tally keeps first-seen order for ties and sorts counts descending" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var t: Tally = .{};
    for ([_][]const u8{ "b", "a", "a", "c" }) |rule| try t.add(arena.allocator(), rule, "error");
    t.sortDesc();
    try std.testing.expectEqualStrings("a", t.rows.items[0].first);
    try std.testing.expectEqualStrings("b", t.rows.items[1].first);
    try std.testing.expectEqual(@as(usize, 4), t.total());
}

test "jsonEnd stops after the first balanced value and honours strings" {
    const text = "{\"a\": \"}\\\"{\", \"b\": [1, 2]} trailing {";
    const end = jsonEnd(text).?;
    try std.testing.expectEqualStrings("{\"a\": \"}\\\"{\", \"b\": [1, 2]}", text[0..end]);
    try std.testing.expect(jsonEnd("[1, [2]") == null);
    try std.testing.expect(jsonEnd("garbage {}") == null);
    try std.testing.expect(jsonEnd("") == null);
}

test "optIntStrict never traps and never coerces malformed numbers" {
    const nan = std.math.nan(f64);
    const inf = std.math.inf(f64);
    try std.testing.expectEqual(@as(?i64, 7), optIntStrict(.{ .integer = 7 }));
    try std.testing.expectEqual(@as(?i64, 2), optIntStrict(.{ .float = 2.0 }));
    try std.testing.expectEqual(@as(?i64, -3), optIntStrict(.{ .float = -3.0 }));
    try std.testing.expect(optIntStrict(.{ .float = 2.5 }) == null);
    try std.testing.expect(optIntStrict(.{ .float = nan }) == null);
    try std.testing.expect(optIntStrict(.{ .float = inf }) == null);
    try std.testing.expect(optIntStrict(.{ .float = -inf }) == null);
    try std.testing.expect(optIntStrict(.{ .float = 1.0e30 }) == null);
    try std.testing.expect(optIntStrict(.{ .float = -1.0e19 }) == null);
    try std.testing.expect(optIntStrict(.{ .string = "3" }) == null);
    try std.testing.expect(optIntStrict(.null) == null);
    try std.testing.expect(optIntStrict(null) == null);
    try std.testing.expectEqual(@as(i64, -1), jsonInt(.{ .float = 1.0e30 }, -1));
}

test "json accessors tolerate wrong shapes" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const text = "{\"n\": 3, \"s\": \"x\", \"l\": [1]}";
    const v = try std.json.parseFromSliceLeaky(Json, arena.allocator(), text, .{});
    try std.testing.expectEqual(@as(i64, 3), jsonInt(objGet(v, "n"), 0));
    try std.testing.expectEqualStrings("x", jsonStr(objGet(v, "s"), "?"));
    try std.testing.expectEqual(@as(usize, 1), jsonArr(objGet(v, "l")).len);
    try std.testing.expectEqualStrings("?", jsonStr(objGet(v, "n"), "?"));
    try std.testing.expect(objGet(v, "missing") == null);
}
