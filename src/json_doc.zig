//! Shared flat JSON document: nodes, child ids and decoded string bytes in three arrays, plus
//! the string-escape decoder and the canonical string-escape writers. The one parser over this
//! document is `json_parse.zig`; callers map its `Failure` to their own diagnostics.
const std = @import("std");
const assert = std.debug.assert;

pub const JsonKind = enum(u8) { null, bool, int, num, str, arr, obj };

/// One JSON value. `str`: bytes `text[a..a+b]`. `arr`: `b` node ids at `kids[a..]`. `obj`: `b`
/// entries at `kids[a..a+2b]`, each a key (a `str` node) then a value. `bool`: `int` 0 or 1.
/// `start..end` is the value's source text, `line` the 1-based line it starts on (0: unknown).
pub const JsonNode = struct {
    kind: JsonKind,
    line: u32 = 0,
    start: u32 = 0,
    end: u32 = 0,
    a: u32 = 0,
    b: u32 = 0,
    int: i64 = 0,
};

pub const JsonDoc = struct {
    src: []const u8 = "",
    nodes: std.ArrayList(JsonNode) = .empty,
    kids: std.ArrayList(u32) = .empty,
    text: std.ArrayList(u8) = .empty,

    pub fn deinit(self: *JsonDoc, gpa: std.mem.Allocator) void {
        assert(self.kids.items.len <= std.math.maxInt(u32));
        assert(self.text.items.len <= std.math.maxInt(u32));
        self.nodes.deinit(gpa);
        self.kids.deinit(gpa);
        self.text.deinit(gpa);
        self.* = .{};
    }

    pub fn clear_retaining_capacity(self: *JsonDoc) void {
        assert(self.kids.items.len <= std.math.maxInt(u32));
        assert(self.text.items.len <= std.math.maxInt(u32));
        self.src = "";
        self.nodes.clearRetainingCapacity();
        self.kids.clearRetainingCapacity();
        self.text.clearRetainingCapacity();
    }

    pub fn node(self: *const JsonDoc, id: u32) JsonNode {
        assert(id < self.nodes.items.len);
        const n = self.nodes.items[id];
        assert(n.start <= self.src.len);
        return n;
    }

    pub fn str(self: *const JsonDoc, id: u32) []const u8 {
        const n = self.node(id);
        assert(n.kind == .str);
        assert(n.a + n.b <= self.text.items.len);
        return self.text.items[n.a .. n.a + n.b];
    }

    /// The source text of a value.
    pub fn raw(self: *const JsonDoc, id: u32) []const u8 {
        const n = self.node(id);
        assert(n.start <= n.end);
        assert(n.end <= self.src.len);
        return self.src[n.start..n.end];
    }

    /// The elements of an array.
    pub fn items(self: *const JsonDoc, id: u32) []const u32 {
        const n = self.node(id);
        assert(n.kind == .arr);
        assert(n.a + n.b <= self.kids.items.len);
        return self.kids.items[n.a .. n.a + n.b];
    }

    pub fn entry_count(self: *const JsonDoc, id: u32) u32 {
        const n = self.node(id);
        assert(n.kind == .obj);
        assert(n.a + 2 * n.b <= self.kids.items.len);
        return n.b;
    }

    pub fn entry_key(self: *const JsonDoc, id: u32, k: u32) []const u8 {
        assert(k < self.entry_count(id));
        const n = self.node(id);
        assert(n.kind == .obj);
        return self.str(self.kids.items[n.a + 2 * k]);
    }

    pub fn entry_val(self: *const JsonDoc, id: u32, k: u32) u32 {
        assert(k < self.entry_count(id));
        const n = self.node(id);
        assert(n.kind == .obj);
        return self.kids.items[n.a + 2 * k + 1];
    }

    /// The value of the first entry with `key`, or null.
    pub fn get(self: *const JsonDoc, id: u32, key: []const u8) ?u32 {
        assert(id < self.nodes.items.len);
        assert(self.node(id).kind == .obj);
        var k: u32 = 0;
        while (k < self.entry_count(id)) : (k += 1) {
            if (std.mem.eql(u8, self.entry_key(id, k), key)) return self.entry_val(id, k);
        }
        return null;
    }
};

/// Why a string escape could not be decoded; each parser maps these to its own message.
pub const EscapeError = error{
    OutOfMemory,
    /// Nothing follows the backslash.
    Unterminated,
    /// A character after the backslash that is no escape.
    BadEscape,
    /// Fewer than four characters follow `\u`.
    ShortHex,
    /// Four characters follow `\u` but they are not hex digits.
    BadHex,
    /// A high surrogate without a following `\u`.
    SurrogateUnpaired,
    /// A high surrogate followed by `\u` and fewer than four more characters.
    SurrogateTruncated,
    /// A high surrogate followed by `\u` and something that is no low surrogate.
    SurrogateLow,
    /// A low surrogate with no high surrogate before it.
    SurrogateLone,
    /// A code point that UTF-8 cannot encode.
    BadCodepoint,
};

/// Decodes one escape into `text`. `pos` is the index just after the backslash; on return it is
/// just after the escape. Only `src[..end]` is read.
pub fn decode_escape(
    gpa: std.mem.Allocator,
    text: *std.ArrayList(u8),
    src: []const u8,
    pos: *usize,
    end: usize,
) EscapeError!void {
    assert(pos.* <= end);
    assert(end <= src.len);
    if (pos.* >= end) return error.Unterminated;
    const c = src[pos.*];
    pos.* += 1;
    const simple: ?u8 = switch (c) {
        '"' => '"',
        '\\' => '\\',
        '/' => '/',
        'b' => 0x08,
        'f' => 0x0c,
        'n' => '\n',
        'r' => '\r',
        't' => '\t',
        'u' => null,
        else => return error.BadEscape,
    };
    if (simple) |s| return text.append(gpa, s);
    const cp = try decode_unicode(src, pos, end);
    var buf: [4]u8 = undefined;
    const len = std.unicode.utf8Encode(cp, &buf) catch return error.BadCodepoint;
    try text.appendSlice(gpa, buf[0..len]);
    assert(pos.* <= end);
}

/// The code point of a `\uXXXX` escape (`pos` just after the `u`), joining a surrogate pair.
fn decode_unicode(src: []const u8, pos: *usize, end: usize) EscapeError!u21 {
    assert(pos.* <= end);
    assert(end <= src.len);
    const hi = try read_hex4(src, pos, end);
    if (hi >= 0xD800 and hi <= 0xDBFF) {
        if (!std.mem.startsWith(u8, src[pos.*..end], "\\u")) return error.SurrogateUnpaired;
        if (end - pos.* < 6) return error.SurrogateTruncated;
        pos.* += 2;
        const lo = try read_hex4(src, pos, end);
        if (lo < 0xDC00 or lo > 0xDFFF) return error.SurrogateLow;
        return 0x10000 + ((@as(u21, hi) - 0xD800) << 10) + (lo - 0xDC00);
    }
    if (hi >= 0xDC00 and hi <= 0xDFFF) return error.SurrogateLone;
    return hi;
}

fn read_hex4(src: []const u8, pos: *usize, end: usize) EscapeError!u16 {
    assert(pos.* <= end);
    assert(end <= src.len);
    if (end - pos.* < 4) return error.ShortHex;
    const digits = src[pos.* .. pos.* + 4];
    // `parseInt` alone would accept a leading sign (`\u+041`); JSON allows only hex digits.
    for (digits) |d| {
        if (!std.ascii.isHex(d)) return error.BadHex;
    }
    const h = std.fmt.parseInt(u16, digits, 16) catch unreachable;
    pos.* += 4;
    assert(pos.* <= end);
    return h;
}

/// How byte `c` is written inside a JSON string, or null when it is written as is. This is the
/// only escape table: `\"`, `\\`, `\n`, `\r`, `\t`, `\b`, `\f`, and `\u00xx` (lowercase hex) for
/// every other byte below 0x20. Bytes 0x20 and up (0x7f, `/`, UTF-8) pass through unescaped.
fn escape_byte(c: u8, buf: *[6]u8) ?[]const u8 {
    const short: ?[]const u8 = switch (c) {
        '"' => "\\\"",
        '\\' => "\\\\",
        '\n' => "\\n",
        '\r' => "\\r",
        '\t' => "\\t",
        0x08 => "\\b",
        0x0c => "\\f",
        else => null,
    };
    if (short != null) return short;
    if (c >= 0x20) return null;
    const hex = "0123456789abcdef";
    buf.* = .{ '\\', 'u', '0', '0', hex[c >> 4], hex[c & 0xf] };
    return buf;
}

/// Writes `s` as a quoted JSON string to `w` (any writer with `writeAll`, e.g. `*std.Io.Writer`).
pub fn write_json_string(w: anytype, s: []const u8) !void {
    var buf: [6]u8 = undefined;
    var run: usize = 0;
    try w.writeAll("\"");
    for (s, 0..) |c, i| {
        const esc = escape_byte(c, &buf) orelse continue;
        assert(esc.len == 2 or esc.len == 6);
        try w.writeAll(s[run..i]);
        try w.writeAll(esc);
        run = i + 1;
    }
    assert(run <= s.len);
    try w.writeAll(s[run..]);
    try w.writeAll("\"");
}

/// Appends `s` as a quoted JSON string to `out`; same bytes as `write_json_string`.
pub fn append_json_string(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    s: []const u8,
) error{OutOfMemory}!void {
    var buf: [6]u8 = undefined;
    var run: usize = 0;
    try out.append(gpa, '"');
    for (s, 0..) |c, i| {
        const esc = escape_byte(c, &buf) orelse continue;
        assert(esc.len == 2 or esc.len == 6);
        try out.appendSlice(gpa, s[run..i]);
        try out.appendSlice(gpa, esc);
        run = i + 1;
    }
    assert(run <= s.len);
    try out.appendSlice(gpa, s[run..]);
    try out.append(gpa, '"');
}

test "decode_escape: simple, unicode and surrogate pairs" {
    const gpa = std.testing.allocator;
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(gpa);
    var pos: usize = 0;
    const src = "n u00e9\\ud83d\\ude00";
    try decode_escape(gpa, &text, src, &pos, src.len);
    try std.testing.expectEqualStrings("\n", text.items);
    pos = 2;
    try decode_escape(gpa, &text, src, &pos, src.len);
    try std.testing.expectEqualStrings("\n\xc3\xa9", text.items);
    try std.testing.expectEqual(@as(usize, 7), pos);
    pos += 1;
    try decode_escape(gpa, &text, src, &pos, src.len);
    try std.testing.expectEqualStrings("\n\xc3\xa9\xf0\x9f\x98\x80", text.items);
    try std.testing.expectEqual(src.len, pos);
}

test "decode_escape: errors" {
    const gpa = std.testing.allocator;
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(gpa);
    const cases = [_]struct { src: []const u8, err: EscapeError }{
        .{ .src = "", .err = error.Unterminated },
        .{ .src = "x", .err = error.BadEscape },
        .{ .src = "u12", .err = error.ShortHex },
        .{ .src = "uzzzz", .err = error.BadHex },
        .{ .src = "ud83d", .err = error.SurrogateUnpaired },
        .{ .src = "ud83d\\u12", .err = error.SurrogateTruncated },
        .{ .src = "ud83d\\u0041", .err = error.SurrogateLow },
        .{ .src = "ude00", .err = error.SurrogateLone },
    };
    for (cases) |c| {
        var pos: usize = 0;
        try std.testing.expectError(c.err, decode_escape(gpa, &text, c.src, &pos, c.src.len));
    }
}

test "json string escaping: canonical bytes" {
    const gpa = std.testing.allocator;
    const cases = [_]struct { src: []const u8, want: []const u8 }{
        .{ .src = "", .want = "\"\"" },
        .{ .src = "plain", .want = "\"plain\"" },
        .{ .src = "a\"b\\c", .want = "\"a\\\"b\\\\c\"" },
        .{ .src = "\n\r\t\x08\x0c", .want = "\"\\n\\r\\t\\b\\f\"" },
        .{ .src = "\x00\x01\x0b\x1f", .want = "\"\\u0000\\u0001\\u000b\\u001f\"" },
        .{ .src = "\x7f/\xc3\xa9", .want = "\"\x7f/\xc3\xa9\"" },
        .{ .src = "ab\ncd\"ef", .want = "\"ab\\ncd\\\"ef\"" },
    };
    for (cases) |c| {
        var buf: [64]u8 = undefined;
        var w: std.Io.Writer = .fixed(&buf);
        try write_json_string(&w, c.src);
        try std.testing.expectEqualStrings(c.want, w.buffered());
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(gpa);
        try append_json_string(gpa, &out, c.src);
        try std.testing.expectEqualStrings(c.want, out.items);
    }
}

test "json string escaping: writer and appender agree on every byte" {
    const gpa = std.testing.allocator;
    var byte: u16 = 0;
    while (byte < 256) : (byte += 1) {
        const s = [_]u8{ 'x', @intCast(byte), 'y' };
        var buf: [16]u8 = undefined;
        var w: std.Io.Writer = .fixed(&buf);
        try write_json_string(&w, &s);
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(gpa);
        try append_json_string(gpa, &out, &s);
        try std.testing.expectEqualStrings(w.buffered(), out.items);
        try std.testing.expect(out.items.len >= s.len + 2);
    }
}

test "decode_escape: rejects a signed hex quad" {
    const gpa = std.testing.allocator;
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(gpa);
    const bad = [_][]const u8{ "u+041", "u-041", "u 041", "u0x41" };
    for (bad) |src| {
        var pos: usize = 0;
        try std.testing.expectError(error.BadHex, decode_escape(gpa, &text, src, &pos, src.len));
    }
    try std.testing.expectEqual(@as(usize, 0), text.items.len);
}
