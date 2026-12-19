//! Gson-compatible JSON document reader for the Json module.

const std = @import("std");
const assert = std.debug.assert;
const intern = @import("intern.zig");
const value = @import("value.zig");
const ValuePool = value.ValuePool;
const ValueId = value.ValueId;
const Error = value.Error;
const StrId = intern.StrId;
const community_util = @import("community_util.zig");

const io_bytes_max = community_util.io_bytes_max;
const nesting_max = community_util.nesting_max;

// ---------------------------------------------------------------- JSON reader

/// A JSON document as Gson reads it for `tlc2.overrides.Json`: arrays become tuples, objects
/// records, numbers 32-bit integers (`getAsInt`), and `null` is an error.
const JsonReader = struct {
    p: *ValuePool,
    text: []const u8,
    pos: usize = 0,
    /// open containers: whether each is an object, where its values and keys start
    frames: std.ArrayList(struct { object: bool, vals: u32, keys: u32 }) = .empty,
    vals: std.ArrayList(ValueId) = .empty,
    keys: std.ArrayList(StrId) = .empty,
    buf: std.ArrayList(u8) = .empty,

    fn deinit(self: *JsonReader) void {
        const gpa = self.p.gpa;
        assert(self.pos <= self.text.len);
        assert(self.keys.items.len <= self.text.len);
        self.frames.deinit(gpa);
        self.vals.deinit(gpa);
        self.keys.deinit(gpa);
        self.buf.deinit(gpa);
    }

    fn fail(self: *JsonReader, what: []const u8) Error {
        assert(what.len > 0);
        assert(self.pos <= self.text.len);
        return self.p.fail("Cannot parse JSON ({s}) at offset {d}.", .{ what, self.pos });
    }

    fn skip_ws(self: *JsonReader) ?u8 {
        assert(self.pos <= self.text.len);
        while (self.pos < self.text.len) : (self.pos += 1) {
            const c = self.text[self.pos];
            if (c != ' ' and c != '\t' and c != '\n' and c != '\r') return c;
        }
        assert(self.pos == self.text.len);
        return null;
    }

    /// Parses a scalar (pushed on `vals`) or opens a container: `true` when a value is complete.
    fn value(self: *JsonReader) Error!bool {
        const gpa = self.p.gpa;
        assert(self.pos <= self.text.len);
        const c = self.skip_ws() orelse return self.fail("unexpected end");
        if (c == '{' or c == '[') {
            self.pos += 1;
            if (self.frames.items.len >= nesting_max) return self.fail("nesting too deep");
            try self.frames.append(gpa, .{
                .object = c == '{',
                .vals = @intCast(self.vals.items.len),
                .keys = @intCast(self.keys.items.len),
            });
            const closer: u8 = if (c == '{') '}' else ']';
            if (self.skip_ws() == closer) {
                self.pos += 1;
                try self.close();
                return true;
            }
            if (c == '{') try self.key();
            return false;
        }
        const v = switch (c) {
            '"' => try self.p.mk_str_text(try self.string()),
            't', 'f', 'n' => try self.literal(),
            else => try self.number(),
        };
        try self.vals.append(gpa, v);
        assert(self.vals.items.len > 0);
        return true;
    }

    fn literal(self: *JsonReader) Error!ValueId {
        const rest = self.text[self.pos..];
        assert(rest.len > 0);
        if (std.mem.startsWith(u8, rest, "true")) {
            self.pos += 4;
            return self.p.mk_bool(true);
        }
        if (std.mem.startsWith(u8, rest, "false")) {
            self.pos += 5;
            return self.p.mk_bool(false);
        }
        assert(self.pos < self.text.len);
        return self.fail("unsupported JSON value (null or a bare word)");
    }

    /// Gson's `getAsInt`: integers wrap to 32 bits, fractions truncate toward zero.
    fn number(self: *JsonReader) Error!ValueId {
        const start = self.pos;
        assert(start < self.text.len);
        while (self.pos < self.text.len) : (self.pos += 1) {
            const c = self.text[self.pos];
            const ok = std.ascii.isDigit(c) or c == '-' or c == '+' or c == '.' or
                c == 'e' or c == 'E';
            if (!ok) break;
        }
        const t = self.text[start..self.pos];
        if (t.len == 0 or t[0] == '+') return self.fail("expected a value");
        if (std.fmt.parseInt(i64, t, 10)) |n| {
            return self.p.mk_int(@as(i32, @truncate(n)));
        } else |_| {}
        const f = std.fmt.parseFloat(f64, t) catch return self.fail("bad number");
        if (!std.math.isFinite(f) or @abs(f) >= 9.2e18) return self.fail("number out of range");
        assert(start < self.pos);
        return self.p.mk_int(@as(i32, @truncate(@as(i64, @intFromFloat(f)))));
    }

    /// The string at `pos` (after its opening quote is checked), unescaped into `buf`.
    fn string(self: *JsonReader) Error![]const u8 {
        assert(self.text[self.pos] == '"');
        self.pos += 1;
        self.buf.clearRetainingCapacity();
        while (self.pos < self.text.len) {
            const c = self.text[self.pos];
            self.pos += 1;
            if (c == '"') return self.buf.items;
            if (c != '\\') {
                try self.buf.append(self.p.gpa, c);
                continue;
            }
            if (self.pos >= self.text.len) break;
            const e = self.text[self.pos];
            self.pos += 1;
            const plain: ?u8 = switch (e) {
                '"' => '"',
                '\\' => '\\',
                '/' => '/',
                'b' => 8,
                'f' => 12,
                'n' => '\n',
                'r' => '\r',
                't' => '\t',
                'u' => null,
                else => return self.fail("bad escape"),
            };
            if (plain) |x| try self.buf.append(self.p.gpa, x) else try self.unicode();
        }
        assert(self.pos == self.text.len);
        return self.fail("unterminated string");
    }

    fn hex4(self: *JsonReader) Error!u21 {
        assert(self.pos <= self.text.len);
        if (self.pos + 4 > self.text.len) return self.fail("bad \\u escape");
        const digits = self.text[self.pos .. self.pos + 4];
        self.pos += 4;
        const v = std.fmt.parseInt(u16, digits, 16) catch return self.fail("bad \\u escape");
        assert(self.pos <= self.text.len);
        return v;
    }

    fn unicode(self: *JsonReader) Error!void {
        assert(self.pos >= 3);
        assert(self.text[self.pos - 1] == 'u');
        var cp = try self.hex4();
        const high = cp >= 0xD800 and cp < 0xDC00;
        if (high and std.mem.startsWith(u8, self.text[self.pos..], "\\u")) {
            self.pos += 2;
            const low = try self.hex4();
            if (low < 0xDC00 or low >= 0xE000) return self.fail("bad surrogate pair");
            cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
        }
        if (cp >= 0xD800 and cp < 0xE000) cp = 0xFFFD;
        var out: [4]u8 = undefined;
        const n = std.unicode.utf8Encode(cp, &out) catch return self.fail("bad code point");
        assert(n > 0);
        assert(n <= 4);
        try self.buf.appendSlice(self.p.gpa, out[0..n]);
    }

    /// An object key and its colon.
    fn key(self: *JsonReader) Error!void {
        assert(self.frames.items.len > 0);
        if (self.skip_ws() != '"') return self.fail("expected an object key");
        const text = try self.string();
        const sid = self.p.str_of(try self.p.mk_str_text(text));
        try self.keys.append(self.p.gpa, sid);
        if (self.skip_ws() != ':') return self.fail("expected ':'");
        self.pos += 1;
        assert(self.keys.items.len > 0);
    }

    /// Closes the innermost container into one value (a later duplicate key wins, as in Gson).
    fn close(self: *JsonReader) Error!void {
        const gpa = self.p.gpa;
        const f = self.frames.pop() orelse unreachable;
        const items = self.vals.items[f.vals..];
        var v: ValueId = undefined;
        if (!f.object) {
            v = try self.p.mk_tuple(items);
        } else {
            const names = self.keys.items[f.keys..];
            assert(names.len == items.len);
            var n: usize = 0;
            for (names, items) |k, x| {
                const dup = std.mem.indexOfScalar(StrId, names[0..n], k);
                if (dup) |d| items[d] = x else {
                    names[n] = k;
                    items[n] = x;
                    n += 1;
                }
            }
            v = if (n == 0) self.p.empty_tuple else try self.p.mk_record(names[0..n], items[0..n]);
        }
        self.vals.shrinkRetainingCapacity(f.vals);
        self.keys.shrinkRetainingCapacity(f.keys);
        try self.vals.append(gpa, v);
        assert(self.vals.items.len == f.vals + 1);
    }
};

pub fn json_parse(p: *ValuePool, text: []const u8) Error!ValueId {
    assert(text.len <= io_bytes_max);
    var r: JsonReader = .{ .p = p, .text = text };
    defer r.deinit();
    var steps: usize = 0;
    const steps_max = text.len * 2 + 4;
    outer: while (steps <= steps_max) : (steps += 1) {
        if (!try r.value()) continue;
        while (r.frames.items.len > 0) {
            const top = r.frames.items[r.frames.items.len - 1];
            const c = r.skip_ws() orelse return r.fail("unexpected end");
            r.pos += 1;
            if (c == ',') {
                if (top.object) try r.key();
                continue :outer;
            }
            const closer: u8 = if (top.object) '}' else ']';
            if (c != closer) return r.fail("expected ',' or a closing bracket");
            try r.close();
        }
        if (r.skip_ws() != null) return r.fail("trailing characters");
        assert(r.vals.items.len == 1);
        return r.vals.items[0];
    }
    return r.fail("input exceeded parse step bound");
}
