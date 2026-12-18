//! Zig lexing helpers for the jscpd sweep: a token scanner that skips comments, strings
//! and char literals, brace matching, `test` block detection and blanking, LOC counting,
//! and brace-depth measurement per function.
//!
//! Hand-written equivalents of the regexes the Python ratchet used; same observable
//! behaviour (an unterminated string/char is simply skipped as a stray byte).

const std = @import("std");
const proc = @import("proc.zig");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const kind_test: u8 = 't';
const kind_fn: u8 = 'f';

const Tok = struct {
    kind: u8,
    pos: usize,
};

pub const Span = struct {
    start: usize,
    end: usize,
};

pub const DeepFn = struct {
    name: []const u8,
    line: usize,
    depth: i64,
};

const no_pair: usize = std.math.maxInt(usize);

fn isWordByte(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_' or c >= 0x80;
}

fn isHex(c: u8) bool {
    return std.ascii.isHex(c);
}

fn isSpace(c: u8) bool {
    return c == ' ' or c == '\t' or c == '\n' or c == '\r' or c == 0x0b or c == 0x0c;
}

/// End of a `"..."` literal on one line starting at `start`, else null.
fn stringEnd(text: []const u8, start: usize) ?usize {
    assert(start < text.len);
    assert(text[start] == '"');
    var j = start + 1;
    while (j < text.len) {
        const c = text[j];
        if (c == '"') return j + 1;
        if (c == '\n') return null;
        if (c != '\\') {
            j += 1;
            continue;
        }
        if (j + 1 >= text.len or text[j + 1] == '\n') return null;
        j += 2;
    }
    return null;
}

fn codepointLen(first: u8) usize {
    assert(first != '\n');
    return std.unicode.utf8ByteSequenceLength(first) catch 1;
}

/// End of the `\u{...}` escape body at `p` (pointing at `u`) followed by a quote, else null.
fn unicodeEscapeEnd(text: []const u8, p: usize) ?usize {
    assert(p < text.len);
    assert(text.len < proc.max_file_bytes);
    if (text[p] != 'u' or p + 2 >= text.len or text[p + 1] != '{') return null;
    var k = p + 2;
    while (k < text.len and isHex(text[k])) k += 1;
    if (k == p + 2 or k >= text.len or text[k] != '}') return null;
    if (k + 1 < text.len and text[k + 1] == '\'') return k + 2;
    return null;
}

/// End of a char literal starting at `start` (a quote), else null.
fn charEnd(text: []const u8, start: usize) ?usize {
    assert(start < text.len);
    assert(text[start] == '\'');
    const p = start + 1;
    if (p >= text.len or text[p] == '\n') return null;
    if (text[p] != '\\') {
        if (text[p] == '\'') return null;
        const q = p + codepointLen(text[p]);
        return if (q < text.len and text[q] == '\'') q + 1 else null;
    }
    if (p + 1 >= text.len or text[p + 1] == '\n') return null;
    const e = p + 1;
    const hex2 = e + 3 < text.len and text[e] == 'x' and isHex(text[e + 1]) and isHex(text[e + 2]);
    if (hex2 and text[e + 3] == '\'') return e + 4;
    if (unicodeEscapeEnd(text, e)) |end| return end;
    const q = e + codepointLen(text[e]);
    return if (q < text.len and text[q] == '\'') q + 1 else null;
}

/// `test` / `fn` keyword starting at `pos` with word boundaries on both sides.
fn keywordAt(text: []const u8, pos: usize) ?u8 {
    assert(pos < text.len);
    assert(text.len < proc.max_file_bytes);
    const rest = text[pos..];
    const is_test = std.mem.startsWith(u8, rest, "test");
    const is_fn = std.mem.startsWith(u8, rest, "fn");
    if (!is_test and !is_fn) return null;
    if (pos > 0 and isWordByte(text[pos - 1])) return null;
    const after = pos + @as(usize, if (is_test) 4 else 2);
    if (after < text.len and isWordByte(text[after])) return null;
    return if (is_test) kind_test else kind_fn;
}

fn literalEnd(text: []const u8, i: usize) ?usize {
    assert(i < text.len);
    assert(text.len < proc.max_file_bytes);
    if (text[i] == '"') return stringEnd(text, i);
    if (text[i] == '\'') return charEnd(text, i);
    return null;
}

/// Tokens that matter to the sweep: brackets, `;`, and the `test` / `fn` keywords.
pub fn tokenize(a: Allocator, text: []const u8) ![]const Tok {
    assert(text.len < proc.max_file_bytes);
    var toks: std.ArrayList(Tok) = .empty;
    var i: usize = 0;
    while (i < text.len) {
        const c = text[i];
        const next: u8 = if (i + 1 < text.len) text[i + 1] else 0;
        if ((c == '/' and next == '/') or (c == '\\' and next == '\\')) {
            i = std.mem.indexOfScalarPos(u8, text, i, '\n') orelse text.len;
        } else if (literalEnd(text, i)) |end| {
            i = end;
        } else if (std.mem.indexOfScalar(u8, "{}()[];", c) != null) {
            try toks.append(a, .{ .kind = c, .pos = i });
            i += 1;
        } else if (keywordAt(text, i)) |kind| {
            const dotted = i > 0 and (text[i - 1] == '.' or text[i - 1] == '@');
            if (!dotted) try toks.append(a, .{ .kind = kind, .pos = i });
            i += if (kind == kind_test) 4 else 2;
        } else {
            i += 1;
        }
    }
    return toks.items;
}

fn closerFor(open: u8) u8 {
    assert(open == '(' or open == '[' or open == '{');
    return switch (open) {
        '(' => ')',
        '[' => ']',
        else => '}',
    };
}

/// Map each opener token index to its closer index (`no_pair` elsewhere); fail loud on
/// unbalanced input.
pub fn matchPairs(job: *proc.Job, toks: []const Tok, path: []const u8) ![]const usize {
    assert(path.len > 0);
    assert(toks.len < proc.max_file_bytes);
    const a = job.alloc();
    const out = try a.alloc(usize, toks.len);
    @memset(out, no_pair);
    var stack: std.ArrayList(usize) = .empty;
    for (toks, 0..) |t, i| {
        if (t.kind == '(' or t.kind == '[' or t.kind == '{') {
            try stack.append(a, i);
        } else if (t.kind == ')' or t.kind == ']' or t.kind == '}') {
            const top = if (stack.items.len > 0) stack.items[stack.items.len - 1] else no_pair;
            if (top == no_pair or closerFor(toks[top].kind) != t.kind) {
                return job.fail("jscpd_ratchet: ERROR: {s}: unbalanced '{c}' at offset {d}", .{
                    path, t.kind, t.pos,
                });
            }
            out[stack.pop().?] = i;
        }
    }
    if (stack.items.len > 0) {
        const t = toks[stack.items[stack.items.len - 1]];
        return job.fail("jscpd_ratchet: ERROR: {s}: unclosed '{c}' at offset {d}", .{
            path, t.kind, t.pos,
        });
    }
    return out;
}

/// Skip whitespace and `//` comments (each must end in a newline) from `i`.
fn skipBlank(text: []const u8, start: usize) usize {
    assert(start <= text.len);
    assert(text.len < proc.max_file_bytes);
    var i = start;
    while (i < text.len) {
        if (isSpace(text[i])) {
            i += 1;
        } else if (std.mem.startsWith(u8, text[i..], "//")) {
            const nl = std.mem.indexOfScalarPos(u8, text, i, '\n') orelse return i;
            i = nl + 1;
        } else {
            return i;
        }
    }
    return i;
}

fn identEnd(text: []const u8, start: usize) ?usize {
    assert(start <= text.len);
    assert(text.len < proc.max_file_bytes);
    if (start >= text.len) return null;
    const c = text[start];
    if (!std.ascii.isAlphabetic(c) and c != '_') return null;
    var i = start + 1;
    while (i < text.len and (std.ascii.isAlphanumeric(text[i]) or text[i] == '_')) i += 1;
    return i;
}

/// Brace position when `test` at `pos` has the shape `test [name] {`, else null.
fn testBracePos(text: []const u8, pos: usize) ?usize {
    assert(std.mem.startsWith(u8, text[pos..], "test"));
    assert(pos + 4 <= text.len);
    var i = skipBlank(text, pos + 4);
    if (i < text.len and text[i] == '"') {
        i = stringEnd(text, i) orelse i;
    } else if (i + 1 < text.len and text[i] == '@' and text[i + 1] == '"') {
        i = stringEnd(text, i + 1) orelse i;
    } else if (identEnd(text, i)) |end| {
        i = end;
    }
    i = skipBlank(text, i);
    return if (i < text.len and text[i] == '{') i else null;
}

/// Byte spans of every `test` declaration (keyword through closing brace).
pub fn findTestSpans(
    a: Allocator,
    text: []const u8,
    toks: []const Tok,
    pairs: []const usize,
) ![]const Span {
    assert(toks.len == pairs.len);
    assert(text.len < proc.max_file_bytes);
    var spans: std.ArrayList(Span) = .empty;
    var k: usize = 0;
    while (k < toks.len) {
        const t = toks[k];
        const brace = if (t.kind == kind_test) testBracePos(text, t.pos) else null;
        if (brace == null or k + 1 >= toks.len or toks[k + 1].pos != brace.?) {
            k += 1;
            continue;
        }
        const end = toks[pairs[k + 1]].pos + 1;
        try spans.append(a, .{ .start = t.pos, .end = end });
        while (k < toks.len and toks[k].pos < end) k += 1;
    }
    return spans.items;
}

/// Copy of `text` with every byte inside `spans` (except newlines) replaced by a space.
pub fn blankSpans(a: Allocator, text: []const u8, spans: []const Span) ![]u8 {
    assert(text.len < proc.max_file_bytes);
    const out = try a.dupe(u8, text);
    for (spans) |sp| {
        assert(sp.start <= sp.end);
        assert(sp.end <= out.len);
        for (out[sp.start..sp.end]) |*byte| {
            if (byte.* != '\n') byte.* = ' ';
        }
    }
    return out;
}

/// Non-blank, non-`//` lines.
pub fn countLoc(text: []const u8) usize {
    assert(text.len < proc.max_file_bytes);
    var n: usize = 0;
    var it = std.mem.splitScalar(u8, text, '\n');
    while (it.next()) |line| {
        const s = std.mem.trim(u8, line, " \t\r\x0b\x0c");
        if (s.len > 0 and !std.mem.startsWith(u8, s, "//")) n += 1;
    }
    assert(n <= text.len);
    return n;
}

fn parenGroupEnd(w: []const u8, open: usize) ?usize {
    assert(open < w.len);
    assert(w[open] == '(');
    var i = open + 1;
    while (i < w.len) {
        if (w[i] == ')') return i + 1;
        if (w[i] != '(') {
            i += 1;
            continue;
        }
        var j = i + 1;
        while (j < w.len and w[j] != '(' and w[j] != ')') j += 1;
        if (j >= w.len or w[j] != ')') return null;
        i = j + 1;
    }
    return null;
}

fn tailMatchesAt(w: []const u8, p: usize, kw: []const u8) bool {
    assert(p < w.len);
    assert(kw.len > 0);
    if (!std.mem.startsWith(u8, w[p..], kw)) return false;
    if (p > 0 and isWordByte(w[p - 1])) return false;
    var q = p + kw.len;
    while (q < w.len and isSpace(w[q])) q += 1;
    if (q < w.len and w[q] == '(') {
        q = parenGroupEnd(w, q) orelse return false;
        while (q < w.len and isSpace(w[q])) q += 1;
    }
    return q == w.len;
}

/// True when the 48 bytes before `pos` end in `struct|enum|union|opaque|error [(...)]`.
fn isTypeLiteralBrace(text: []const u8, pos: usize) bool {
    assert(pos <= text.len);
    const w = text[pos -| 48..pos];
    const kws = [_][]const u8{ "error", "struct", "enum", "union", "opaque" };
    for (w, 0..) |_, p| {
        for (kws) |kw| {
            if (tailMatchesAt(w, p, kw)) return true;
        }
    }
    return false;
}

/// Name after `fn` at `pos` (identifier or `@"quoted"`), when followed by `(`.
fn fnName(text: []const u8, pos: usize) ?[]const u8 {
    assert(std.mem.startsWith(u8, text[pos..], "fn"));
    assert(pos + 2 <= text.len);
    var i = pos + 2;
    if (i >= text.len or !isSpace(text[i])) return null;
    while (i < text.len and isSpace(text[i])) i += 1;
    var name: []const u8 = undefined;
    if (i + 1 < text.len and text[i] == '@' and text[i + 1] == '"') {
        const close = std.mem.indexOfScalarPos(u8, text, i + 2, '"') orelse return null;
        if (std.mem.indexOfScalar(u8, text[i + 2 .. close], '\n') != null) return null;
        name = text[i .. close + 1];
        i = close + 1;
    } else {
        const end = identEnd(text, i) orelse return null;
        name = text[i..end];
        i = end;
    }
    while (i < text.len and isSpace(text[i])) i += 1;
    return if (i < text.len and text[i] == '(') name else null;
}

/// Token index of the function body brace after the parameter list at `open`, else null.
fn findBody(text: []const u8, toks: []const Tok, pairs: []const usize, open: usize) ?usize {
    assert(toks[open].kind == '(');
    assert(pairs[open] != no_pair);
    var j = pairs[open] + 1;
    var depth: i64 = 0;
    while (j < toks.len) : (j += 1) {
        switch (toks[j].kind) {
            '(', '[' => depth += 1,
            ')', ']' => depth -= 1,
            ';' => if (depth == 0) return null,
            '{' => if (depth == 0) {
                if (!isTypeLiteralBrace(text, toks[j].pos)) return j;
                j = pairs[j];
            },
            else => {},
        }
    }
    return null;
}

/// Maximum nested-brace depth below the body braces (the body itself is depth 0).
fn maxDepth(text: []const u8, toks: []const Tok, pairs: []const usize, body: usize) i64 {
    assert(toks[body].kind == '{');
    assert(pairs[body] != no_pair);
    var d: i64 = 0;
    var mx: i64 = 0;
    var q = body;
    while (q <= pairs[body]) : (q += 1) {
        if (toks[q].kind == '{') {
            if (q != body and isTypeLiteralBrace(text, toks[q].pos)) {
                q = pairs[q];
            } else {
                d += 1;
                mx = @max(mx, d);
            }
        } else if (toks[q].kind == '}') {
            d -= 1;
        }
    }
    return mx - 1;
}

fn lineOf(newlines: []const usize, pos: usize) usize {
    assert(newlines.len < proc.max_file_bytes);
    assert(newlines.len == 0 or newlines[0] <= newlines[newlines.len - 1]);
    var lo: usize = 0;
    var hi: usize = newlines.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (newlines[mid] < pos) lo = mid + 1 else hi = mid;
    }
    return lo + 1;
}

/// `(name, 1-based line, max brace depth)` for every function that has a body.
pub fn deepFunctions(
    a: Allocator,
    text: []const u8,
    toks: []const Tok,
    pairs: []const usize,
) ![]const DeepFn {
    assert(toks.len == pairs.len);
    assert(text.len < proc.max_file_bytes);
    var newlines: std.ArrayList(usize) = .empty;
    for (text, 0..) |c, i| {
        if (c == '\n') try newlines.append(a, i);
    }
    var out: std.ArrayList(DeepFn) = .empty;
    for (toks, 0..) |t, k| {
        if (t.kind != kind_fn or k + 1 >= toks.len or toks[k + 1].kind != '(') continue;
        const name = fnName(text, t.pos) orelse continue;
        const body = findBody(text, toks, pairs, k + 1) orelse continue;
        try out.append(a, .{
            .name = name,
            .line = lineOf(newlines.items, t.pos),
            .depth = maxDepth(text, toks, pairs, body),
        });
    }
    return out.items;
}

test "tokenizer skips comments strings chars and multiline strings" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const text = "fn a() void { // { fn\n  const s = \"{ test\"; const c = '{'; }\n" ++
        "const m =\n    \\\\ { fn test\n;\n";
    const toks = try tokenize(arena.allocator(), text);
    var braces: usize = 0;
    var fns: usize = 0;
    for (toks) |t| {
        if (t.kind == '{' or t.kind == '}') braces += 1;
        if (t.kind == kind_fn) fns += 1;
    }
    try std.testing.expectEqual(@as(usize, 2), braces);
    try std.testing.expectEqual(@as(usize, 1), fns);
}

test "test blocks are found and blanked while preserving newlines" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const text = "const x = 1;\ntest \"adds\" {\n    try foo();\n}\npub fn f() void {}\n";
    const toks = try tokenize(a, text);
    var env = std.process.Environ.Map.init(a);
    const ctx: proc.Ctx = .{ .gpa = a, .io = std.testing.io, .environ = &env, .root = "/tmp" };
    var job = proc.Job.init(&ctx);
    defer job.deinit();
    const pairs = try matchPairs(&job, toks, "x.zig");
    const spans = try findTestSpans(a, text, toks, pairs);
    try std.testing.expectEqual(@as(usize, 1), spans.len);
    const blanked = try blankSpans(a, text, spans);
    try std.testing.expectEqual(std.mem.count(u8, text, "\n"), std.mem.count(u8, blanked, "\n"));
    try std.testing.expect(std.mem.indexOf(u8, blanked, "foo") == null);
    try std.testing.expect(std.mem.indexOf(u8, blanked, "pub fn f") != null);
    try std.testing.expectEqual(@as(usize, 2), countLoc(blanked));
}

test "type literal braces are recognised from the preceding window" {
    try std.testing.expect(isTypeLiteralBrace("const E = enum(u8) ", 19));
    try std.testing.expect(isTypeLiteralBrace("const S = struct ", 17));
    try std.testing.expect(isTypeLiteralBrace("fn f() error ", 13));
    try std.testing.expect(!isTypeLiteralBrace("fn f() void ", 12));
    try std.testing.expect(!isTypeLiteralBrace("const errors = foo ", 19));
}

test "deep functions report brace depth below the body" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const text = "fn flat() void {}\n\nfn nest() void {\n  if (x) {\n    while (y) {}\n  }\n}\n";
    const toks = try tokenize(a, text);
    var env = std.process.Environ.Map.init(a);
    const ctx: proc.Ctx = .{ .gpa = a, .io = std.testing.io, .environ = &env, .root = "/tmp" };
    var job = proc.Job.init(&ctx);
    defer job.deinit();
    const pairs = try matchPairs(&job, toks, "x.zig");
    const fns = try deepFunctions(a, text, toks, pairs);
    try std.testing.expectEqual(@as(usize, 2), fns.len);
    try std.testing.expectEqualStrings("nest", fns[1].name);
    try std.testing.expectEqual(@as(usize, 3), fns[1].line);
    try std.testing.expectEqual(@as(i64, 2), fns[1].depth);
    try std.testing.expectEqual(@as(i64, 0), fns[0].depth);
}

test "unbalanced braces fail loudly" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const toks = try tokenize(a, "fn f() void { {\n");
    var env = std.process.Environ.Map.init(a);
    const ctx: proc.Ctx = .{ .gpa = a, .io = std.testing.io, .environ = &env, .root = "/tmp" };
    var job = proc.Job.init(&ctx);
    defer job.deinit();
    try std.testing.expectError(error.ToolFailure, matchPairs(&job, toks, "x.zig"));
    try std.testing.expect(std.mem.indexOf(u8, job.out.items, "unclosed '{'") != null);
}
