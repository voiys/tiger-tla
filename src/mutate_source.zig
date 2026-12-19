//! Source spans, line indexing, and splice utilities shared by the mutation engines.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const lexer = @import("lexer.zig");
const mt = @import("mutate_types.zig");

const Allocator = std.mem.Allocator;
const cfg_size_max = mt.cfg_size_max;
const snippet_max: usize = 72;

pub const ByteSpan = struct {
    start: u32,
    end: u32,
};

pub const ResolvedPaths = struct {
    spec_path: []u8,
    config_path: []u8,

    pub fn deinit(self: *ResolvedPaths, gpa: Allocator) void {
        assert(self.spec_path.len > 0);
        assert(self.config_path.len > 0);
        gpa.free(self.spec_path);
        gpa.free(self.config_path);
        self.* = undefined;
    }
};

/// `Foo` -> `Foo.tla`; config defaults to `Foo.cfg` next to spec.
pub fn resolve_spec_paths(gpa: Allocator, spec: []const u8, config: ?[]const u8) !ResolvedPaths {
    assert(spec.len > 0);
    if (config) |c| assert(c.len > 0);
    const spec_path = if (std.mem.endsWith(u8, spec, ".tla"))
        try gpa.dupe(u8, spec)
    else
        try std.mem.concat(gpa, u8, &.{ spec, ".tla" });
    errdefer gpa.free(spec_path);
    const config_path = if (config) |c|
        (if (std.mem.endsWith(u8, c, ".cfg"))
            try gpa.dupe(u8, c)
        else
            try std.mem.concat(gpa, u8, &.{ c, ".cfg" }))
    else
        try std.mem.concat(gpa, u8, &.{ spec_path[0 .. spec_path.len - ".tla".len], ".cfg" });
    return .{ .spec_path = spec_path, .config_path = config_path };
}

/// Maps 1-based `(line, col)` coordinates (using TLC's exact tab/UTF-16 column rules) to bytes.
pub const LineIndex = struct {
    source: []const u8 = "",
    line_starts: std.ArrayList(u32) = .empty,

    pub fn init(gpa: Allocator, source: []const u8) !LineIndex {
        assert(source.len <= lexer.source_size_max);
        var idx: LineIndex = .{ .source = source };
        errdefer idx.deinit(gpa);
        try idx.line_starts.append(gpa, 0);
        for (source, 0..) |b, i| {
            if (b == '\n') try idx.line_starts.append(gpa, @intCast(i + 1));
        }
        assert(idx.line_starts.items.len >= 1);
        return idx;
    }

    pub fn deinit(self: *LineIndex, gpa: Allocator) void {
        assert(self.source.len <= lexer.source_size_max);
        assert(self.line_starts.items.len <= self.source.len + 1);
        self.line_starts.deinit(gpa);
        self.* = .{};
    }

    fn line_bounds(self: *const LineIndex, line: u32) ?ByteSpan {
        assert(self.line_starts.items.len >= 1);
        assert(self.source.len <= lexer.source_size_max);
        if (line == 0 or line > self.line_starts.items.len) return null;
        const start = self.line_starts.items[line - 1];
        const end: u32 = if (line < self.line_starts.items.len)
            self.line_starts.items[line]
        else
            @intCast(self.source.len);
        return .{ .start = start, .end = end };
    }

    /// Exact byte offset where 1-based `(line, col)` starts.
    pub fn byte_start(self: *const LineIndex, line: u32, col: u32) ?u32 {
        assert(self.line_starts.items.len >= 1);
        if (col == 0) return null;
        const lb = self.line_bounds(line) orelse return null;
        var pos = lb.start;
        var c: u32 = 1;
        while (pos < lb.end and c < col) {
            step_char(self.source, lb.end, &pos, &c);
        }
        assert(pos <= lb.end);
        return pos;
    }

    /// Exact exclusive byte offset right after 1-based inclusive `(line, col_end)`.
    pub fn byte_end(self: *const LineIndex, line: u32, col_end: u32) ?u32 {
        assert(self.line_starts.items.len >= 1);
        if (col_end == 0) return null;
        const lb = self.line_bounds(line) orelse return null;
        var pos = lb.start;
        var c: u32 = 1;
        while (pos < lb.end and c <= col_end) {
            if (self.source[pos] == '\n') break;
            step_char(self.source, lb.end, &pos, &c);
        }
        assert(pos <= lb.end);
        return pos;
    }

    pub fn span_of(self: *const LineIndex, loc: ast.SrcLoc) ?ByteSpan {
        assert(self.line_starts.items.len >= 1);
        if (loc.line_start == 0 or loc.line_end < loc.line_start) return null;
        const s = self.byte_start(loc.line_start, loc.col_start) orelse return null;
        const e = self.byte_end(loc.line_end, loc.col_end) orelse return null;
        if (s > e or e > self.source.len) return null;
        assert(s <= e);
        return .{ .start = s, .end = e };
    }

    pub fn line_col_of(self: *const LineIndex, byte_offset: u32) struct { line: u32, col: u32 } {
        assert(self.line_starts.items.len >= 1);
        assert(byte_offset <= self.source.len);
        var lo: usize = 0;
        var hi: usize = self.line_starts.items.len;
        while (lo + 1 < hi) {
            const mid = lo + (hi - lo) / 2;
            if (self.line_starts.items[mid] <= byte_offset) lo = mid else hi = mid;
        }
        const line: u32 = @intCast(lo + 1);
        var pos = self.line_starts.items[lo];
        var col: u32 = 1;
        while (pos < byte_offset) {
            step_char(self.source, byte_offset, &pos, &col);
        }
        assert(line >= 1);
        assert(col >= 1);
        return .{ .line = line, .col = col };
    }
};

fn step_char(src: []const u8, limit: u32, pos: *u32, col: *u32) void {
    assert(pos.* < limit);
    assert(limit <= src.len);
    const b = src[pos.*];
    pos.* += 1;
    if (b == '\t') {
        col.* += 8 - (col.* - 1) % 8;
        return;
    }
    while (pos.* < limit and (src[pos.*] & 0xC0) == 0x80) : (pos.* += 1) {}
    col.* += if (b >= 0xF0) @as(u32, 2) else 1;
}

/// Finds an operator token strictly between `left_loc` and `right_loc` whose text equals `op`.
pub fn find_op_token_between(
    tokens: []const lexer.Token,
    idx: *const LineIndex,
    left_loc: ast.SrcLoc,
    right_loc: ast.SrcLoc,
    expected_op: []const u8,
) ?ByteSpan {
    assert(tokens.len > 0);
    assert(expected_op.len > 0);
    const left_end = idx.byte_end(left_loc.line_end, left_loc.col_end) orelse return null;
    const right_start = idx.byte_start(right_loc.line_start, right_loc.col_start) orelse
        return null;
    if (left_end > right_start) return null;
    for (tokens) |tok| {
        if (tok.kind == .eof) break;
        if (tok.line < left_loc.line_end) continue;
        if (tok.line > right_loc.line_start) break;
        if (tok.kind != .op or !tok.is(expected_op)) continue;
        const ts = idx.byte_start(tok.line, tok.col) orelse continue;
        const te = idx.byte_end(tok.line, tok.col_end) orelse continue;
        if (ts >= left_end and te <= right_start and ts < te) {
            return .{ .start = ts, .end = te };
        }
    }
    return null;
}

pub fn splice_source(
    gpa: Allocator,
    src: []const u8,
    start: u32,
    end: u32,
    repl: []const u8,
) ![]u8 {
    assert(start <= end);
    assert(end <= src.len);
    const out = try gpa.alloc(u8, start + repl.len + (src.len - end));
    @memcpy(out[0..start], src[0..start]);
    @memcpy(out[start .. start + repl.len], repl);
    @memcpy(out[start + repl.len ..], src[end..]);
    return out;
}

/// Wraps `expr_text` with `prefix` and `suffix` without breaking TLA+ bullet-list alignment.
pub fn wrap_expr_preserving_cols(
    gpa: Allocator,
    prefix: []const u8,
    expr_text: []const u8,
    suffix: []const u8,
    loc: ast.SrcLoc,
) ![]u8 {
    assert(expr_text.len > 0);
    assert(loc.col_start >= 1);
    if (loc.line_start == loc.line_end) {
        return std.mem.concat(gpa, u8, &.{ prefix, expr_text, suffix });
    }
    const pad_len: usize = @min(@as(usize, loc.col_start - 1), 256);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.appendSlice(gpa, prefix);
    try out.append(gpa, '\n');
    try out.appendNTimes(gpa, ' ', pad_len);
    try out.appendSlice(gpa, expr_text);
    try out.append(gpa, '\n');
    try out.appendNTimes(gpa, ' ', pad_len);
    try out.appendSlice(gpa, suffix);
    return out.toOwnedSlice(gpa);
}

/// Inserts a TLA+ definition line directly before the root module's closing `====`.
pub fn inject_def_before_end(gpa: Allocator, root_src: []const u8, def_line: []const u8) ![]u8 {
    assert(root_src.len > 0);
    assert(def_line.len > 0);
    const tokens = try lexer.lex(gpa, root_src, .module);
    defer gpa.free(tokens);
    var end_tok: ?lexer.Token = null;
    for (tokens) |tok| {
        if (tok.kind == .end) end_tok = tok;
    }
    const tok = end_tok orelse return error.UnterminatedModule;
    var idx = try LineIndex.init(gpa, root_src);
    defer idx.deinit(gpa);
    const pos = idx.byte_start(tok.line, tok.col) orelse return error.UnterminatedModule;
    const block = try std.mem.concat(gpa, u8, &.{ "\n", def_line, "\n" });
    defer gpa.free(block);
    return splice_source(gpa, root_src, pos, pos, block);
}

const cfg_sections = std.StaticStringMap(bool).initComptime(.{
    .{ "CONSTANT", true },
    .{ "CONSTANTS", true },
    .{ "CONSTRAINT", true },
    .{ "CONSTRAINTS", true },
    .{ "ACTION_CONSTRAINT", true },
    .{ "ACTION_CONSTRAINTS", true },
    .{ "SPECIFICATION", true },
    .{ "INIT", true },
    .{ "NEXT", true },
    .{ "SYMMETRY", true },
    .{ "VIEW", true },
    .{ "ALIAS", true },
    .{ "INVARIANT", false },
    .{ "INVARIANTS", false },
    .{ "PROPERTY", false },
    .{ "PROPERTIES", false },
    .{ "POSTCONDITION", false },
    .{ "POSTCONDITIONS", false },
    .{ "_POSSIBLE", false },
    .{ "_RL_REWARD", false },
    .{ "CHECK_DEADLOCK", false },
});

/// Rewrites `cfg_src`, keeping state-space directives while replacing INVARIANT/PROPERTY/DEADLOCK.
pub fn rewrite_cfg_for_probe(
    gpa: Allocator,
    cfg_src: []const u8,
    probe_inv: ?[]const u8,
    check_deadlock: bool,
) ![]u8 {
    assert(cfg_src.len <= cfg_size_max);
    if (probe_inv) |inv| assert(inv.len > 0);
    const tokens = try lexer.lex(gpa, cfg_src, .config);
    defer gpa.free(tokens);
    var idx = try LineIndex.init(gpa, cfg_src);
    defer idx.deinit(gpa);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    var sec_start: u32 = 0;
    var keep_sec = false;
    var have_sec = false;
    for (tokens) |tok| {
        const is_sec = (tok.kind == .ident or tok.kind == .keyword) and
            cfg_sections.has(tok.text);
        if (tok.kind == .eof or is_sec) {
            const cur_pos: u32 = if (tok.kind == .eof)
                @intCast(cfg_src.len)
            else
                idx.byte_start(tok.line, tok.col) orelse @intCast(cfg_src.len);
            if (have_sec and keep_sec and cur_pos >= sec_start) {
                try out.appendSlice(gpa, cfg_src[sec_start..cur_pos]);
                try out.append(gpa, '\n');
            }
            if (tok.kind == .eof) break;
            have_sec = true;
            keep_sec = cfg_sections.get(tok.text).?;
            sec_start = cur_pos;
        }
    }
    const dl_line = if (check_deadlock) "CHECK_DEADLOCK TRUE\n" else "CHECK_DEADLOCK FALSE\n";
    try out.appendSlice(gpa, dl_line);
    if (probe_inv) |inv| {
        try out.appendSlice(gpa, "INVARIANT ");
        try out.appendSlice(gpa, inv);
        try out.append(gpa, '\n');
    }
    return out.toOwnedSlice(gpa);
}

pub fn compact_snippet(gpa: Allocator, raw: []const u8) ![]u8 {
    assert(raw.len <= lexer.source_size_max);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    var prev_space = true;
    for (raw) |c| {
        const is_ws = c == ' ' or c == '\t' or c == '\n' or c == '\r';
        if (is_ws) {
            if (!prev_space and out.items.len < snippet_max) {
                try out.append(gpa, ' ');
                prev_space = true;
            }
            continue;
        }
        if (out.items.len >= snippet_max) {
            try out.appendSlice(gpa, "...");
            break;
        }
        try out.append(gpa, c);
        prev_space = false;
    }
    while (out.items.len > 0 and out.items[out.items.len - 1] == ' ') {
        _ = out.pop();
    }
    assert(out.items.len <= snippet_max + 3);
    return out.toOwnedSlice(gpa);
}
