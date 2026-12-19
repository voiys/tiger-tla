//! Snowcat annotation extraction: scans `\*` and `(* ... *)` comments for `@type:` and
//! `@typeAlias:` annotations and the declaration each one is attached to.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

// ============================================================ Comment & Annotation Scanner

const AnnotKind = enum(u8) { type_annot, type_alias };

pub const RawAnnotation = struct {
    kind: AnnotKind,
    alias_name: []u8 = &.{},
    type_text: []u8,
    line: u32,
    col: u32,
    target_name: []u8 = &.{},
    target_line: u32 = 0,

    pub fn deinit(self: *RawAnnotation, gpa: Allocator) void {
        assert(self.line >= 1);
        assert(self.col >= 1);
        if (self.alias_name.len > 0) gpa.free(self.alias_name);
        gpa.free(self.type_text);
        if (self.target_name.len > 0) gpa.free(self.target_name);
    }
};

const CommentChunk = struct {
    text: []u8,
    line: u32,
    col: u32,
    end_offset: usize,
};

pub fn extract_annotations(gpa: Allocator, src: []const u8) !std.ArrayList(RawAnnotation) {
    assert(src.len <= 1 << 28);
    var out: std.ArrayList(RawAnnotation) = .empty;
    errdefer {
        for (out.items) |*a| a.deinit(gpa);
        out.deinit(gpa);
    }
    var chunks = try scan_comments(gpa, src);
    defer {
        for (chunks.items) |c| gpa.free(c.text);
        chunks.deinit(gpa);
    }
    for (chunks.items) |chunk| {
        try parse_comment_annotations(gpa, src, chunk, &out);
    }
    assert(out.items.len <= 1 << 16);
    return out;
}

fn scan_comments(gpa: Allocator, src: []const u8) !std.ArrayList(CommentChunk) {
    assert(src.len <= 1 << 28);
    var chunks: std.ArrayList(CommentChunk) = .empty;
    errdefer {
        for (chunks.items) |c| gpa.free(c.text);
        chunks.deinit(gpa);
    }
    var pos: usize = 0;
    var line: u32 = 1;
    var col: u32 = 1;
    while (pos < src.len) {
        const ch = src[pos];
        if (ch == '"') {
            skip_tla_string(src, &pos, &line, &col);
        } else if (ch == '\\' and pos + 1 < src.len and src[pos + 1] == '*') {
            try read_line_comment_group(gpa, src, &pos, &line, &col, &chunks);
        } else if (ch == '(' and pos + 1 < src.len and src[pos + 1] == '*') {
            try read_block_comment(gpa, src, &pos, &line, &col, &chunks);
        } else {
            advance_char(ch, &line, &col);
            pos += 1;
        }
    }
    assert(pos == src.len);
    return chunks;
}

fn advance_char(ch: u8, line: *u32, col: *u32) void {
    assert(line.* >= 1);
    assert(col.* >= 1);
    if (ch == '\n') {
        line.* += 1;
        col.* = 1;
    } else {
        col.* += 1;
    }
}

fn skip_tla_string(src: []const u8, pos: *usize, line: *u32, col: *u32) void {
    assert(pos.* < src.len);
    assert(src[pos.*] == '"');
    advance_char('"', line, col);
    pos.* += 1;
    while (pos.* < src.len) {
        const c = src[pos.*];
        advance_char(c, line, col);
        pos.* += 1;
        if (c == '\\' and pos.* < src.len) {
            advance_char(src[pos.*], line, col);
            pos.* += 1;
        } else if (c == '"') {
            break;
        }
    }
    assert(pos.* <= src.len);
}

fn read_line_comment_group(
    gpa: Allocator,
    src: []const u8,
    pos: *usize,
    line: *u32,
    col: *u32,
    chunks: *std.ArrayList(CommentChunk),
) !void {
    assert(pos.* + 1 < src.len);
    assert(src[pos.*] == '\\');
    assert(src[pos.* + 1] == '*');
    const start_line = line.*;
    const start_col = col.*;
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(gpa);
    while (pos.* + 1 < src.len and src[pos.*] == '\\' and src[pos.* + 1] == '*') {
        pos.* += 2;
        col.* += 2;
        const body_start = pos.*;
        while (pos.* < src.len and src[pos.*] != '\n') {
            pos.* += 1;
            col.* += 1;
        }
        try buf.appendSlice(gpa, src[body_start..pos.*]);
        try buf.append(gpa, '\n');
        if (pos.* < src.len and src[pos.*] == '\n') {
            advance_char('\n', line, col);
            pos.* += 1;
        }
        const save_pos = pos.*;
        const save_line = line.*;
        const save_col = col.*;
        while (pos.* < src.len and
            (src[pos.*] == ' ' or src[pos.*] == '\t' or src[pos.*] == '\r'))
        {
            advance_char(src[pos.*], line, col);
            pos.* += 1;
        }
        if (!(pos.* + 1 < src.len and src[pos.*] == '\\' and src[pos.* + 1] == '*')) {
            pos.* = save_pos;
            line.* = save_line;
            col.* = save_col;
            break;
        }
    }
    assert(buf.items.len > 0);
    try chunks.append(gpa, .{
        .text = try buf.toOwnedSlice(gpa),
        .line = start_line,
        .col = start_col,
        .end_offset = pos.*,
    });
}

fn read_block_comment(
    gpa: Allocator,
    src: []const u8,
    pos: *usize,
    line: *u32,
    col: *u32,
    chunks: *std.ArrayList(CommentChunk),
) !void {
    assert(pos.* + 1 < src.len);
    assert(src[pos.*] == '(');
    assert(src[pos.* + 1] == '*');
    const start_line = line.*;
    const start_col = col.*;
    pos.* += 2;
    col.* += 2;
    var depth: u32 = 1;
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(gpa);
    while (pos.* < src.len and depth > 0) {
        if (src[pos.*] == '(' and pos.* + 1 < src.len and src[pos.* + 1] == '*') {
            depth += 1;
            pos.* += 2;
            col.* += 2;
            continue;
        }
        if (src[pos.*] == '*' and pos.* + 1 < src.len and src[pos.* + 1] == ')') {
            depth -= 1;
            pos.* += 2;
            col.* += 2;
            if (depth == 0) break;
            continue;
        }
        const c = src[pos.*];
        try buf.append(gpa, c);
        advance_char(c, line, col);
        pos.* += 1;
    }
    assert(pos.* <= src.len);
    try chunks.append(gpa, .{
        .text = try buf.toOwnedSlice(gpa),
        .line = start_line,
        .col = start_col,
        .end_offset = pos.*,
    });
}

fn parse_comment_annotations(
    gpa: Allocator,
    src: []const u8,
    chunk: CommentChunk,
    out: *std.ArrayList(RawAnnotation),
) !void {
    assert(chunk.line >= 1);
    assert(chunk.end_offset <= src.len);
    const cleaned = try strip_comment_stars(gpa, chunk.text);
    defer gpa.free(cleaned);
    var pos: usize = 0;
    while (pos < cleaned.len) {
        const at_idx = std.mem.indexOfScalarPos(u8, cleaned, pos, '@') orelse break;
        const rest = cleaned[at_idx..];
        if (std.mem.startsWith(u8, rest, "@typeAlias:")) {
            pos = try extract_one_annot(
                gpa,
                src,
                cleaned,
                at_idx + "@typeAlias:".len,
                .type_alias,
                chunk,
                out,
            );
        } else if (std.mem.startsWith(u8, rest, "@type:")) {
            pos = try extract_one_annot(
                gpa,
                src,
                cleaned,
                at_idx + "@type:".len,
                .type_annot,
                chunk,
                out,
            );
        } else {
            pos = at_idx + 1;
        }
    }
}

fn strip_comment_stars(gpa: Allocator, raw: []const u8) ![]u8 {
    assert(raw.len <= 1 << 24);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    var lines = std.mem.splitScalar(u8, raw, '\n');
    while (lines.next()) |line| {
        var s = std.mem.trimEnd(u8, line, "\r");
        const trimmed = std.mem.trimStart(u8, s, " \t");
        if (trimmed.len > 0 and trimmed[0] == '*') {
            s = std.mem.trimStart(u8, trimmed[1..], " \t");
        }
        try out.appendSlice(gpa, s);
        try out.append(gpa, '\n');
    }
    assert(out.items.len <= raw.len + 1);
    return out.toOwnedSlice(gpa);
}

fn extract_one_annot(
    gpa: Allocator,
    src: []const u8,
    cleaned: []const u8,
    start: usize,
    kind: AnnotKind,
    chunk: CommentChunk,
    out: *std.ArrayList(RawAnnotation),
) !usize {
    assert(start <= cleaned.len);
    const semi = std.mem.indexOfScalarPos(u8, cleaned, start, ';') orelse cleaned.len;
    const body = std.mem.trim(u8, cleaned[start..semi], " \t\r\n");
    const next_pos = if (semi < cleaned.len) semi + 1 else cleaned.len;
    const line_delta = count_newlines(cleaned[0..start]);
    const annot_line = chunk.line + line_delta;
    assert(annot_line >= chunk.line);

    if (kind == .type_alias) {
        const eq = std.mem.indexOfScalar(u8, body, '=') orelse {
            try out.append(gpa, .{
                .kind = .type_alias,
                .type_text = try gpa.dupe(u8, body),
                .line = annot_line,
                .col = chunk.col,
            });
            return next_pos;
        };
        const aname = std.mem.trim(u8, body[0..eq], " \t\r\n");
        const ttext = std.mem.trim(u8, body[eq + 1 ..], " \t\r\n");
        try out.append(gpa, .{
            .kind = .type_alias,
            .alias_name = try gpa.dupe(u8, aname),
            .type_text = try gpa.dupe(u8, ttext),
            .line = annot_line,
            .col = chunk.col,
        });
        return next_pos;
    }

    const target = scan_attached_target(src, chunk.end_offset);
    try out.append(gpa, .{
        .kind = .type_annot,
        .type_text = try gpa.dupe(u8, body),
        .line = annot_line,
        .col = chunk.col,
        .target_name = if (target.name.len > 0) try gpa.dupe(u8, target.name) else &.{},
        .target_line = target.line,
    });
    return next_pos;
}

fn count_newlines(s: []const u8) u32 {
    assert(s.len <= 1 << 24);
    var n: u32 = 0;
    for (s) |c| {
        if (c == '\n') n += 1;
    }
    assert(n <= s.len);
    return n;
}

const TargetDecl = struct {
    name: []const u8 = "",
    line: u32 = 0,
};

fn scan_attached_target(src: []const u8, start_offset: usize) TargetDecl {
    assert(start_offset <= src.len);
    var pos = start_offset;
    var guard: u32 = 0;
    while (pos < src.len and guard < 64) : (guard += 1) {
        pos = skip_tla_ws_and_comments(src, pos);
        if (pos >= src.len) return .{};
        const tok = read_ident_at(src, pos);
        if (tok.len == 0) return .{};
        if (is_decl_prefix_kw(tok)) {
            pos += tok.len;
            continue;
        }
        if (std.mem.eql(u8, tok, "RECURSIVE")) {
            pos = skip_to_eol(src, pos + tok.len);
            continue;
        }
        // Handle infix operator definitions like `__x := __e == ...`.
        const after_tok = skip_tla_ws_and_comments(src, pos + tok.len);
        if (after_tok + 1 < src.len and src[after_tok] == ':' and src[after_tok + 1] == '=') {
            return .{ .name = ":=", .line = 1 + count_newlines(src[0..after_tok]) };
        }
        return .{ .name = tok, .line = 1 + count_newlines(src[0..pos]) };
    }
    return .{};
}

fn is_decl_prefix_kw(tok: []const u8) bool {
    assert(tok.len > 0);
    const kws = [_][]const u8{
        "VARIABLE", "VARIABLES", "CONSTANT", "CONSTANTS", "LOCAL", "LET",
    };
    for (kws) |kw| {
        if (std.mem.eql(u8, tok, kw)) return true;
    }
    assert(tok.len < 1 << 20);
    return false;
}

fn skip_tla_ws_and_comments(src: []const u8, start: usize) usize {
    assert(start <= src.len);
    var p = start;
    while (p < src.len) {
        const c = src[p];
        if (c == ' ' or c == '\t' or c == '\r' or c == '\n') {
            p += 1;
        } else if (c == '\\' and p + 1 < src.len and src[p + 1] == '*') {
            p = skip_to_eol(src, p + 2);
        } else if (c == '(' and p + 1 < src.len and src[p + 1] == '*') {
            p += 2;
            var d: u32 = 1;
            while (p < src.len and d > 0) {
                if (src[p] == '(' and p + 1 < src.len and src[p + 1] == '*') {
                    d += 1;
                    p += 2;
                } else if (src[p] == '*' and p + 1 < src.len and src[p + 1] == ')') {
                    d -= 1;
                    p += 2;
                } else {
                    p += 1;
                }
            }
        } else {
            break;
        }
    }
    assert(p <= src.len);
    return p;
}

pub fn skip_to_eol(src: []const u8, start: usize) usize {
    assert(start <= src.len);
    var p = start;
    while (p < src.len and src[p] != '\n') : (p += 1) {}
    if (p < src.len) p += 1;
    assert(p <= src.len);
    return p;
}

fn read_ident_at(src: []const u8, pos: usize) []const u8 {
    assert(pos <= src.len);
    if (pos >= src.len or !is_ident_start(src[pos])) return "";
    var p = pos + 1;
    while (p < src.len and is_ident_cont(src[p])) : (p += 1) {}
    assert(p > pos);
    return src[pos..p];
}

pub fn is_ident_start(c: u8) bool {
    const ok = (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or c == '_';
    assert(!ok or c >= 'A');
    return ok;
}

pub fn is_ident_cont(c: u8) bool {
    const ok = is_ident_start(c) or (c >= '0' and c <= '9');
    assert(!ok or c >= '0');
    return ok;
}
