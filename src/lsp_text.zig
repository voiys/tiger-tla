//! UTF-16 position encoding, line indexing, incremental text edits, and JSON/edit helpers
//! for the tiger-tla LSP 3.17 engine.
const std = @import("std");
const assert = std.debug.assert;
const lexer = @import("lexer.zig");

pub const max_doc_bytes: u32 = lexer.source_size_max;

pub const Position = struct {
    line: u32 = 0,
    character: u32 = 0,
};

pub const Range = struct {
    start: Position = .{},
    end: Position = .{},
};

pub const ByteSpan = struct {
    start: u32 = 0,
    end: u32 = 0,
};

pub const LineIndex = struct {
    /// Byte offset of the start of each 0-based line. Always non-empty after `build`.
    starts: std.ArrayList(u32) = .empty,

    pub fn deinit(self: *LineIndex, gpa: std.mem.Allocator) void {
        assert(self.starts.items.len <= max_doc_bytes + 1);
        assert(self.starts.items.len == 0 or self.starts.items[0] == 0);
        self.starts.deinit(gpa);
        self.* = .{};
    }

    pub fn build(self: *LineIndex, gpa: std.mem.Allocator, text: []const u8) !void {
        assert(text.len <= max_doc_bytes);
        self.starts.clearRetainingCapacity();
        try self.starts.append(gpa, 0);
        var i: u32 = 0;
        const len: u32 = @intCast(text.len);
        while (i < len) : (i += 1) {
            if (text[i] == '\n') {
                try self.starts.append(gpa, i + 1);
            }
        }
        assert(self.starts.items.len >= 1);
        assert(self.starts.items[0] == 0);
    }

    pub fn line_count(self: *const LineIndex) u32 {
        assert(self.starts.items.len >= 1);
        assert(self.starts.items[0] == 0);
        return @intCast(self.starts.items.len);
    }

    /// Exclusive byte end of `line`, excluding any trailing `\r` or `\n`.
    pub fn line_content_end(self: *const LineIndex, text: []const u8, line: u32) u32 {
        assert(self.starts.items.len >= 1);
        assert(line < self.starts.items.len);
        const raw_end: u32 = if (line + 1 < self.starts.items.len)
            self.starts.items[line + 1] - 1
        else
            @intCast(text.len);
        if (raw_end > self.starts.items[line] and text[raw_end - 1] == '\r') {
            return raw_end - 1;
        }
        return raw_end;
    }

    /// Converts a UTF-8 byte offset in `text` to a 0-based LSP UTF-16 `Position`.
    pub fn byte_to_pos(self: *const LineIndex, text: []const u8, raw_offset: u32) Position {
        assert(self.starts.items.len >= 1);
        assert(text.len <= max_doc_bytes);
        const offset: u32 = @min(raw_offset, @as(u32, @intCast(text.len)));
        const line = self.line_for_byte(offset);
        const start = self.starts.items[line];
        const end = @min(offset, self.line_content_end(text, line));
        return .{
            .line = line,
            .character = utf16_len(text[start..end]),
        };
    }

    /// Converts a 0-based LSP UTF-16 `Position` into a clamped UTF-8 byte offset in `text`.
    pub fn pos_to_byte(self: *const LineIndex, text: []const u8, pos: Position) u32 {
        assert(self.starts.items.len >= 1);
        assert(text.len <= max_doc_bytes);
        if (pos.line >= self.starts.items.len) {
            return @intCast(text.len);
        }
        const start = self.starts.items[pos.line];
        const end = self.line_content_end(text, pos.line);
        return start + utf16_to_utf8_offset(text[start..end], pos.character);
    }

    pub fn span_to_range(self: *const LineIndex, text: []const u8, span: ByteSpan) Range {
        assert(self.starts.items.len >= 1);
        assert(span.start <= span.end);
        return .{
            .start = self.byte_to_pos(text, span.start),
            .end = self.byte_to_pos(text, span.end),
        };
    }

    /// Converts 1-based TLC `(line, col)` (8-col tab stops) to a UTF-8 byte offset in `text`.
    pub fn tlc_to_byte(self: *const LineIndex, text: []const u8, line_1: u32, col_1: u32) u32 {
        assert(self.starts.items.len >= 1);
        assert(text.len <= max_doc_bytes);
        if (line_1 == 0) return 0;
        const line = @min(line_1 - 1, @as(u32, @intCast(self.starts.items.len - 1)));
        const start = self.starts.items[line];
        const end = self.line_content_end(text, line);
        const target = if (col_1 > 0) col_1 else 1;
        var col: u32 = 1;
        var i: u32 = start;
        while (i < end and col < target) {
            const b = text[i];
            if (b == '\t') {
                col += 8 - (col - 1) % 8;
                i += 1;
            } else {
                const seq_len = utf8_step(text, i, end);
                col += if (seq_len == 4) @as(u32, 2) else 1;
                i += seq_len;
            }
        }
        return i;
    }

    fn line_for_byte(self: *const LineIndex, offset: u32) u32 {
        assert(self.starts.items.len >= 1);
        assert(self.starts.items[0] == 0);
        var lo: usize = 0;
        var hi: usize = self.starts.items.len;
        while (lo + 1 < hi) {
            const mid = lo + (hi - lo) / 2;
            if (self.starts.items[mid] <= offset) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        return @intCast(lo);
    }
};

fn utf8_step(text: []const u8, index: u32, limit: u32) u32 {
    assert(index < limit);
    assert(limit <= text.len);
    const b = text[index];
    const seq: u32 = if (b < 0x80)
        1
    else if (b & 0xE0 == 0xC0)
        2
    else if (b & 0xF0 == 0xE0)
        3
    else if (b & 0xF8 == 0xF0)
        4
    else
        1;
    return if (index + seq <= limit) seq else 1;
}

/// Number of UTF-16 code units represented by valid or lossy UTF-8 `slice`.
pub fn utf16_len(slice: []const u8) u32 {
    assert(slice.len <= max_doc_bytes);
    var units: u32 = 0;
    var i: u32 = 0;
    const len: u32 = @intCast(slice.len);
    while (i < len) {
        const step = utf8_step(slice, i, len);
        units += if (step == 4) @as(u32, 2) else 1;
        i += step;
    }
    assert(units <= len * 2);
    return units;
}

/// Converts a UTF-16 code-unit offset inside a single line `line_text` into a byte offset.
pub fn utf16_to_utf8_offset(line_text: []const u8, target_units: u32) u32 {
    assert(line_text.len <= max_doc_bytes);
    var units: u32 = 0;
    var i: u32 = 0;
    const len: u32 = @intCast(line_text.len);
    while (i < len and units < target_units) {
        const step = utf8_step(line_text, i, len);
        const add: u32 = if (step == 4) 2 else 1;
        if (units + add > target_units) break;
        units += add;
        i += step;
    }
    assert(i <= len);
    return i;
}

/// Applies either a full document replacement (`range == null`) or an incremental UTF-16 edit.
pub fn apply_change(
    gpa: std.mem.Allocator,
    buf: *std.ArrayList(u8),
    index: *LineIndex,
    range: ?Range,
    new_text: []const u8,
) !void {
    assert(buf.items.len <= max_doc_bytes);
    assert(index.starts.items.len >= 1);
    if (range == null) {
        if (new_text.len > max_doc_bytes) return error.SourceTooLarge;
        buf.clearRetainingCapacity();
        try buf.appendSlice(gpa, new_text);
        try index.build(gpa, buf.items);
        return;
    }
    const r = range.?;
    const raw_start = index.pos_to_byte(buf.items, r.start);
    const raw_end = index.pos_to_byte(buf.items, r.end);
    const start = @min(raw_start, raw_end);
    const end = @max(raw_start, raw_end);
    const del_len = end - start;
    const final_len = buf.items.len - del_len + new_text.len;
    if (final_len > max_doc_bytes) return error.SourceTooLarge;
    try buf.replaceRange(gpa, start, del_len, new_text);
    try index.build(gpa, buf.items);
}

/// Appends `s` as a quoted JSON string to `out`.
pub fn append_json_string(gpa: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    assert(s.len <= max_doc_bytes);
    assert(out.items.len <= max_doc_bytes * 4);
    try out.append(gpa, '"');
    for (s) |c| {
        switch (c) {
            '"' => try out.appendSlice(gpa, "\\\""),
            '\\' => try out.appendSlice(gpa, "\\\\"),
            '\n' => try out.appendSlice(gpa, "\\n"),
            '\r' => try out.appendSlice(gpa, "\\r"),
            '\t' => try out.appendSlice(gpa, "\\t"),
            0x08 => try out.appendSlice(gpa, "\\b"),
            0x0c => try out.appendSlice(gpa, "\\f"),
            else => if (c < 0x20) {
                try out.print(gpa, "\\u{x:0>4}", .{c});
            } else {
                try out.append(gpa, c);
            },
        }
    }
    try out.append(gpa, '"');
}

pub fn append_range_json(gpa: std.mem.Allocator, out: *std.ArrayList(u8), r: Range) !void {
    assert(r.start.line <= r.end.line);
    assert(r.start.line < r.end.line or r.start.character <= r.end.character);
    try out.print(
        gpa,
        "{{\"start\":{{\"line\":{d},\"character\":{d}}}," ++
            "\"end\":{{\"line\":{d},\"character\":{d}}}}}",
        .{ r.start.line, r.start.character, r.end.line, r.end.character },
    );
}

/// Bounded Levenshtein distance capped at 3 (returns 3 when distance > 2). Stack-only, O(|a|*|b|).
pub fn edit_distance_capped(a: []const u8, b: []const u8) u8 {
    assert(a.len <= max_doc_bytes);
    assert(b.len <= max_doc_bytes);
    const max_len: usize = 64;
    if (a.len > max_len or b.len > max_len) return 3;
    const diff = if (a.len >= b.len) a.len - b.len else b.len - a.len;
    if (diff > 2) return 3;
    var prev: [max_len + 1]u8 = undefined;
    var curr: [max_len + 1]u8 = undefined;
    for (0..b.len + 1) |j| prev[j] = @intCast(j);
    for (a, 0..) |ca, i| {
        curr[0] = @intCast(i + 1);
        var row_min: u8 = curr[0];
        for (b, 0..) |cb, j| {
            const cost: u8 = if (std.ascii.toLower(ca) == std.ascii.toLower(cb)) 0 else 1;
            const del = prev[j + 1] + 1;
            const ins = curr[j] + 1;
            const sub = prev[j] + cost;
            const val = @min(@min(del, ins), sub);
            curr[j + 1] = val;
            if (val < row_min) row_min = val;
        }
        if (row_min > 2) return 3;
        @memcpy(prev[0 .. b.len + 1], curr[0 .. b.len + 1]);
    }
    return @min(prev[b.len], 3);
}

/// Clamps `span` so `start <= end <= limit`.
pub fn clamp_span(span: ByteSpan, limit: u32) ByteSpan {
    assert(limit <= max_doc_bytes);
    const s = @min(span.start, limit);
    const e = @min(@max(span.end, s), limit);
    assert(s <= e);
    return .{ .start = s, .end = e };
}

const testing = std.testing;

test "UTF-16 round-trip across ASCII, tabs, math Unicode, emoji surrogate pairs, and CRLF" {
    const gpa = testing.allocator;
    const text = "a\t∧b\r\nx😀y\nz";
    var idx: LineIndex = .{};
    defer idx.deinit(gpa);
    try idx.build(gpa, text);
    try testing.expectEqual(@as(u32, 3), idx.line_count());

    // Line 0: 'a'(1) + '\t'(1) + '∧'(1, 3 UTF-8 bytes) + 'b'(1)
    const b_off: u32 = @intCast(std.mem.indexOfScalar(u8, text, 'b').?);
    const b_pos = idx.byte_to_pos(text, b_off);
    try testing.expectEqual(Position{ .line = 0, .character = 3 }, b_pos);
    try testing.expectEqual(b_off, idx.pos_to_byte(text, b_pos));

    // Line 1: 'x'(1) + '😀'(2 UTF-16 code units, 4 UTF-8 bytes) + 'y'(1)
    const y_off: u32 = @intCast(std.mem.indexOfScalar(u8, text, 'y').?);
    const y_pos = idx.byte_to_pos(text, y_off);
    try testing.expectEqual(Position{ .line = 1, .character = 3 }, y_pos);
    try testing.expectEqual(y_off, idx.pos_to_byte(text, y_pos));

    // TLC tab expansion (8-col tab stop) maps col 9 -> '∧' at byte 2.
    const wedge_off = idx.tlc_to_byte(text, 1, 9);
    try testing.expectEqual(@as(u32, 2), wedge_off);
}

test "incremental UTF-16 edits update text and line index without leaks" {
    const gpa = testing.allocator;
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(gpa);
    try buf.appendSlice(gpa, "x😀 = 1\ny = 2\n");
    var idx: LineIndex = .{};
    defer idx.deinit(gpa);
    try idx.build(gpa, buf.items);

    // Replace "1" at line 0, UTF-16 char 6..7 with "42"
    try apply_change(gpa, &buf, &idx, .{
        .start = .{ .line = 0, .character = 6 },
        .end = .{ .line = 0, .character = 7 },
    }, "42");
    try testing.expectEqualStrings("x😀 = 42\ny = 2\n", buf.items);
    try testing.expectEqual(@as(u8, 1), edit_distance_capped("Init", "Inir"));
    try testing.expectEqual(@as(u8, 3), edit_distance_capped("Init", "CompletelyDifferent"));
}
