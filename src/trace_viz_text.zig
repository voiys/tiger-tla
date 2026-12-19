//! Text and escaping helpers shared by the trace visualizer exporters.
const std = @import("std");
const assert = std.debug.assert;
const trace_viz_types = @import("trace_viz_types.zig");
const types = @import("types.zig");

const Allocator = std.mem.Allocator;
const max_line_scan = trace_viz_types.max_line_scan;

pub fn is_violation_status(st: types.CheckStatus) bool {
    const viol = switch (st) {
        .invariant, .deadlock, .property, .action_property, .assertion => true,
        else => false,
    };
    assert(st != .ok or !viol);
    return viol;
}

pub fn is_ident_char(c: u8) bool {
    const ok = std.ascii.isAlphanumeric(c) or c == '_';
    assert(!ok or c >= '0');
    return ok;
}

pub fn trim_quotes(s: []const u8) []const u8 {
    assert(s.len <= max_line_scan);
    const t = std.mem.trim(u8, s, " \t");
    if (t.len >= 2 and t[0] == '"' and t[t.len - 1] == '"') {
        assert(t.len - 2 <= t.len);
        return t[1 .. t.len - 1];
    }
    return t;
}

pub fn contains_ascii_ci(haystack: []const u8, needle: []const u8) bool {
    assert(needle.len > 0);
    assert(haystack.len <= max_line_scan);
    if (needle.len > haystack.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

pub fn append_mermaid_id(gpa: Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    assert(s.len > 0);
    const start = out.items.len;
    if (!std.ascii.isAlphabetic(s[0])) try out.append(gpa, 'P');
    for (s) |c| {
        const ch: u8 = if (std.ascii.isAlphanumeric(c) or c == '_') c else '_';
        try out.append(gpa, ch);
    }
    assert(out.items.len > start);
}

pub fn append_mermaid_text(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    s: []const u8,
    max_len: usize,
) !void {
    assert(max_len >= 4);
    const start = out.items.len;
    const lim = @min(s.len, max_len);
    for (s[0..lim]) |c| {
        switch (c) {
            '\n', '\r', '\t' => try out.append(gpa, ' '),
            '"' => try out.append(gpa, '\''),
            ';' => try out.append(gpa, ','),
            else => try out.append(gpa, c),
        }
    }
    if (s.len > max_len) try out.appendSlice(gpa, "...");
    assert(out.items.len >= start);
}

pub fn append_xml_escaped(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    s: []const u8,
    max_len: usize,
) !void {
    assert(max_len >= 4);
    const start = out.items.len;
    const lim = @min(s.len, max_len);
    for (s[0..lim]) |c| {
        switch (c) {
            '&' => try out.appendSlice(gpa, "&amp;"),
            '<' => try out.appendSlice(gpa, "&lt;"),
            '>' => try out.appendSlice(gpa, "&gt;"),
            '"' => try out.appendSlice(gpa, "&quot;"),
            '\'' => try out.appendSlice(gpa, "&#39;"),
            '\n', '\r', '\t' => try out.append(gpa, ' '),
            else => try out.append(gpa, c),
        }
    }
    if (s.len > max_len) try out.appendSlice(gpa, "...");
    assert(out.items.len >= start);
}
