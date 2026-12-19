//! Locates the algorithm comment and tokenizes PlusCal and its embedded TLA+ expressions.
const std = @import("std");
const assert = std.debug.assert;
const eq = std.mem.eql;

pub const source_max = 16 * 1024 * 1024;
pub const nested_max = 1024;
pub const Allocator = std.mem.Allocator;
pub const Error = Allocator.Error || error{
    SourceTooLarge,
    NestingLimit,
    UnclosedComment,
    UnclosedString,
    UnexpectedToken,
    InvalidExpression,
    MissingStatement,
    DuplicateName,
    UnknownLabel,
    UnknownVariable,
    UnknownMacro,
    UnknownProcedure,
    InvalidMacroArgument,
    WrongArgumentCount,
    MacroCycle,
    InvalidControlFlow,
    InvalidTranslationMarkers,
    TranslationLimit,
};

pub const Token = struct {
    text: []const u8,
    line: usize = 0,
    col: usize = 0,

    pub fn is(t: Token, expected: []const u8) bool {
        assert(t.text.len <= source_max);
        assert(expected.len != 0);
        return eq(u8, t.text, expected);
    }

    pub fn identifier(t: Token) bool {
        if (t.text.len == 0) return false;
        assert(t.text.len <= source_max);
        assert(t.col == 0 or t.line != 0);
        if (std.ascii.isAlphabetic(t.text[0]) or t.text[0] == '_') return true;
        if (!std.ascii.isDigit(t.text[0])) return false;
        for (t.text[1..]) |c| if (std.ascii.isAlphabetic(c) or c == '_') return true;
        return false;
    }
};

pub const Comment = struct { start: usize, end: usize, content: []const u8 };

fn at(src: []const u8, pos: usize, word: []const u8) bool {
    assert(pos <= src.len);
    assert(word.len != 0);
    return std.mem.startsWith(u8, src[pos..], word);
}

fn quoted(src: []const u8, start: usize) Error!usize {
    assert(start < src.len);
    assert(src[start] == '"');
    var i = start + 1;
    while (i < src.len) : (i += 1) {
        switch (src[i]) {
            '"' => return i + 1,
            '\\' => i += 1,
            '\n', '\r' => return error.UnclosedString,
            else => {},
        }
    }
    return error.UnclosedString;
}

fn eol(src: []const u8, start: usize) usize {
    assert(start <= src.len);
    assert(src.len <= source_max);
    return std.mem.indexOfScalarPos(u8, src, start, '\n') orelse src.len;
}

const Scan = struct { end: usize, algorithm: ?usize = null };

fn comment(src: []const u8, start: usize, find_algorithm: bool) Error!Scan {
    assert(start + 1 < src.len);
    assert(at(src, start, "(*"));
    var depth: usize = 1;
    var alg: ?usize = null;
    var i = start + 2;
    while (i < src.len) {
        if (at(src, i, "(*")) {
            depth += 1;
            if (depth > nested_max) return error.NestingLimit;
            i += 2;
        } else if (at(src, i, "*)")) {
            depth -= 1;
            if (depth == 0) return .{ .end = i + 2, .algorithm = alg };
            i += 2;
        } else if (find_algorithm and depth == 1 and at(src, i, "\\*")) {
            i = eol(src, i);
        } else if (find_algorithm and depth == 1 and alg != null and src[i] == '"') {
            // Algorithm strings can contain comment delimiters.
            i = quoted(src, i) catch i + 1;
        } else {
            if (find_algorithm and depth == 1 and alg == null and algorithm_at(src, i)) alg = i;
            i += 1;
        }
    }
    return error.UnclosedComment;
}

fn algorithm_at(src: []const u8, pos: usize) bool {
    assert(pos < src.len);
    assert(src.len <= source_max);
    var i = pos;
    if (at(src, i, "--fair")) {
        i += "--fair".len;
        if (i == src.len or !std.ascii.isWhitespace(src[i])) return false;
        while (i < src.len and std.ascii.isWhitespace(src[i])) : (i += 1) {}
        if (!at(src, i, "algorithm")) return false;
        i += "algorithm".len;
    } else {
        if (!at(src, i, "--algorithm")) return false;
        i += "--algorithm".len;
    }
    return i < src.len and std.ascii.isWhitespace(src[i]);
}

/// Advances the outer TLA+ block-comment depth by one line.
pub fn line_depth(line: []const u8, before: usize) Error!usize {
    assert(line.len <= source_max);
    assert(before <= nested_max);
    var depth = before;
    var i: usize = 0;
    while (i < line.len) {
        if (depth == 0 and at(line, i, "\\*")) break;
        if (depth == 0 and line[i] == '"') {
            i = try quoted(line, i);
        } else if (at(line, i, "(*")) {
            depth += 1;
            if (depth > nested_max) return error.NestingLimit;
            i += 2;
        } else if (depth != 0 and at(line, i, "*)")) {
            depth -= 1;
            i += 2;
        } else {
            i += 1;
        }
    }
    return depth;
}

pub fn find(src: []const u8) Error!?Comment {
    if (src.len > source_max) return error.SourceTooLarge;
    var i: usize = 0;
    while (i < src.len) {
        if (at(src, i, "(*")) {
            const found = try comment(src, i, true);
            assert(found.end >= i + 4);
            if (found.algorithm) |begin| {
                assert(begin >= i + 2);
                assert(begin < found.end - 2);
                return .{ .start = i, .end = found.end, .content = src[begin .. found.end - 2] };
            }
            i = found.end;
        } else if (at(src, i, "\\*")) {
            i = eol(src, i);
        } else if (src[i] == '"') {
            i = try quoted(src, i);
        } else {
            i += 1;
        }
    }
    return null;
}

const symbols = [_][]const u8{
    "--algorithm", "--fair", "|->", "<=>",  "...", "<->", "::=", "::", ":=", "<<", ">>",
    "||",          "==",     "=>",  "..",   "<=",  "=<",  ">=",  "/=", "@@", ":>", "[]",
    "<>",          "!!",     "**",  "%%",   "##",  "&&",  "$$",  "++", "--", "//", "^^",
    "|=",          "|-",     "~>",  "-+->", "<:",  "<-",
};

const Alias = struct { source: []const u8, canonical: []const u8 };
const aliases = [_]Alias{
    .{ .source = "∈", .canonical = "\\in" },
    .{ .source = "≔", .canonical = ":=" },
    .{ .source = "‖", .canonical = "||" },
    .{ .source = "∀", .canonical = "\\A" },
    .{ .source = "∃", .canonical = "\\E" },
};

fn alias(src: []const u8, pos: usize) ?Alias {
    assert(pos < src.len);
    assert(src.len <= source_max);
    if (src[pos] < 128) return null;
    for (aliases) |candidate| if (at(src, pos, candidate.source)) return candidate;
    return null;
}

fn token_end(src: []const u8, start: usize) Error!usize {
    assert(start < src.len);
    assert(!std.ascii.isWhitespace(src[start]));
    if (alias(src, start)) |mapped| return start + mapped.source.len;
    for (symbols) |sym| if (at(src, start, sym)) return start + sym.len;
    const c = src[start];
    if (c == '"') return quoted(src, start);
    var i = start + 1;
    if (c == '\\' and i < src.len and !std.ascii.isWhitespace(src[i])) {
        if (std.ascii.isAlphabetic(src[i])) {
            while (i < src.len and std.ascii.isAlphabetic(src[i])) : (i += 1) {}
            return i;
        }
        if (std.mem.indexOfScalar(u8, "/=", src[i]) != null) return i + 1;
    }
    if (c == '/' and at(src, start, "/\\")) return i + 1;
    if (std.ascii.isAlphanumeric(c) or c == '_' or c >= 128) {
        while (i < src.len and is_word(src[i]) and alias(src, i) == null) : (i += 1) {}
    }
    return i;
}

fn is_word(c: u8) bool {
    const word = std.ascii.isAlphanumeric(c) or c == '_' or c >= 128;
    assert(!word or c != ' ');
    assert(!word or c != '\n');
    return word;
}

pub fn tokenize(a: Allocator, src: []const u8) Error![]const Token {
    assert(src.len <= source_max);
    assert(src.len != 0);
    var tokens: std.ArrayList(Token) = .empty;
    var i: usize = 0;
    var line: usize = 1;
    var line_start: usize = 0;
    while (i < src.len) {
        const start = i;
        if (at(src, i, "(*")) {
            i = (try comment(src, i, false)).end;
        } else if (at(src, i, "\\*")) {
            i = eol(src, i);
        } else if (std.ascii.isWhitespace(src[i])) {
            i += 1;
        } else {
            i = try token_end(src, i);
            try tokens.append(a, .{
                .text = if (alias(src, start)) |mapped| mapped.canonical else src[start..i],
                .line = line,
                .col = start - line_start,
            });
        }
        for (src[start..i], start..) |c, pos| {
            if (c != '\n') continue;
            line += 1;
            line_start = pos + 1;
        }
    }
    return tokens.toOwnedSlice(a);
}
