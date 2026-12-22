//! Bounded output buffer shared by expression and action generation.
const lx = @import("lexer.zig");
const std = @import("std");
const assert = std.debug.assert;

pub const output_max = 64 * 1024 * 1024;

/// 1-indexed PlusCal source span matching `ast.SrcLoc` line/column fields.
pub const SrcLoc = struct {
    line_start: u32 = 0,
    col_start: u32 = 0,
    line_end: u32 = 0,
    col_end: u32 = 0,
};

/// 1-indexed line and column of `comment.content` in the enclosing TLA+ source.
pub const BasePos = struct {
    line: u32 = 1,
    col: u32 = 1,
};

/// Maps a generated TLA+ line range back to its originating PlusCal statement/label.
pub const SrcMapEntry = struct {
    gen_line_start: u32,
    gen_line_end: u32,
    label_id: usize,
    pcal_loc: SrcLoc,
};

/// Translates a lexer token's relative `(line, col)` (`line >= 1`, `col >= 0`) to file coords.
pub fn map_pcal_loc(base: BasePos, rel_line: usize, rel_col: usize) SrcLoc {
    assert(base.line >= 1);
    assert(base.col >= 1);
    const l: u32 = if (rel_line == 0)
        base.line
    else
        base.line +| @as(u32, @intCast(rel_line - 1));
    const c: u32 = if (rel_line <= 1)
        base.col +| @as(u32, @intCast(rel_col))
    else
        1 +| @as(u32, @intCast(rel_col));
    return .{ .line_start = l, .col_start = c, .line_end = l, .col_end = c };
}

/// 1-indexed `(line, col)` of `comment.content` inside `source`.
pub fn comment_base_pos(source: []const u8, comment: lx.Comment) BasePos {
    assert(comment.start < comment.end);
    assert(comment.end <= source.len);
    const base_ptr = @intFromPtr(source.ptr);
    const content_ptr = @intFromPtr(comment.content.ptr);
    assert(content_ptr >= base_ptr + comment.start);
    assert(content_ptr <= base_ptr + comment.end);
    const offset = content_ptr - base_ptr;
    var line: u32 = 1;
    var line_start: usize = 0;
    for (source[0..offset], 0..) |ch, i| {
        if (ch == '\n') {
            line += 1;
            line_start = i + 1;
        }
    }
    return .{ .line = line, .col = @intCast(offset - line_start + 1) };
}

pub fn unique_prefix(a: lx.Allocator, pre: []const u8, post: []const u8) lx.Error![]const u8 {
    assert(pre.len > 0);
    assert(pre.len + post.len <= lx.source_max);
    for (0..lx.source_max) |i| {
        const candidate = try std.fmt.allocPrint(a, "pcalInternal{d}_", .{i});
        if (std.mem.indexOf(u8, pre, candidate) == null and
            std.mem.indexOf(u8, post, candidate) == null) return candidate;
    }
    return error.TranslationLimit;
}

pub const Text = struct {
    a: lx.Allocator,
    bytes: std.ArrayList(u8) = .empty,

    pub fn put(t: *Text, s: []const u8) lx.Error!void {
        assert(s.len <= output_max);
        assert(t.bytes.items.len <= output_max);
        if (s.len > output_max - t.bytes.items.len) return error.TranslationLimit;
        try t.bytes.appendSlice(t.a, s);
    }

    pub fn print(t: *Text, comptime fmt: []const u8, args: anytype) lx.Error!void {
        comptime assert(fmt.len != 0);
        assert(t.bytes.items.len <= output_max);
        const n = std.fmt.count(fmt, args);
        if (n > output_max - t.bytes.items.len) return error.TranslationLimit;
        try t.bytes.print(t.a, fmt, args);
    }

    pub fn indent(t: *Text, col: usize) lx.Error!void {
        assert(col <= output_max);
        assert(t.bytes.items.len <= output_max);
        if (col + 1 > output_max - t.bytes.items.len) return error.TranslationLimit;
        try t.bytes.append(t.a, '\n');
        const spaces = try t.bytes.addManyAsSlice(t.a, col);
        @memset(spaces, ' ');
    }
};
