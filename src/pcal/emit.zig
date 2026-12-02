//! Bounded output buffer shared by expression and action generation.
const std = @import("std");
const lx = @import("lexer.zig");
const assert = std.debug.assert;

pub const output_max = 64 * 1024 * 1024;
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
