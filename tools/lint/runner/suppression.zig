//! Inline-suppression audit across Zig / C / JS / TS / Python plus the zlinter
//! `suppressedMessages` audit.
//!
//! The comment lexer ignores string, char, template and JS regex literals and Zig
//! multiline-string lines so only real comments are scanned. Files are scanned as raw bytes
//! (every token we look for is ASCII), so invalid UTF-8 can never skip the audit. Token
//! spellings are built with `++` so this file never trips the scanners it implements.

const std = @import("std");
const proc = @import("proc.zig");
const jsonx = @import("jsonx.zig");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const Job = proc.Job;

pub const ast_grep_token = "ast-grep-" ++ "ignore";
pub const zwanzig_token = "zwanzig-" ++ "disable";

const reason_bare = "bare " ++ zwanzig_token ++ " suppresses all precommit rules";
const reason_empty = zwanzig_token ++ " with empty rule list suppresses all rules";
const reason_forbidden = "inline " ++ ast_grep_token ++ " suppression is forbidden";
const next_line_suffix = "-next-line";
/// Separators between rule names in a directive body (rule ids are `[a-z0-9_-]`).
const word_delims = proc.trim_set ++ ",;:.()[]{}'\"`";

/// File extensions the ast-grep lane (and therefore the suppression audit) covers.
const audit_exts = [_][]const u8{ ".zig", ".h", ".c", ".py", ".ts", ".tsx", ".mjs", ".js" };

/// Rules whose inline suppression is itself a violation in sweep mode.
const non_suppressible_rules = [_][]const u8{
    "require_fmt",
    "file_naming",
    "no_comment_out_code",
    "no_literal_only_bool_expression",
    "no_todo",
    "switch_case_ordering",
    "no_unused",
    "field_naming",
    "no_hidden_allocations",
    "no_empty_block",
};

const Lang = enum { zig, js, c, py };

const Comment = struct {
    line: u32,
    text: []const u8,
};

pub fn isAuditExt(path: []const u8) bool {
    assert(path.len > 0);
    const ext = std.fs.path.extension(path);
    for (audit_exts) |known| {
        if (std.mem.eql(u8, ext, known)) return true;
    }
    return false;
}

fn langOf(path: []const u8) Lang {
    assert(path.len > 0);
    const ext = std.fs.path.extension(path);
    if (std.mem.eql(u8, ext, ".zig")) return .zig;
    if (std.mem.eql(u8, ext, ".py")) return .py;
    const js_exts = [_][]const u8{ ".ts", ".tsx", ".js", ".mjs" };
    for (js_exts) |known| {
        if (std.mem.eql(u8, ext, known)) return .js;
    }
    return .c;
}

// ---------------------------------------------------------------------------
// comment extraction
// ---------------------------------------------------------------------------

fn skipQuoted(text: []const u8, start: usize, line: *u32) usize {
    assert(start < text.len);
    const quote = text[start];
    assert(quote == '"' or quote == '\'' or quote == '`');
    var i = start + 1;
    while (i < text.len) {
        const c = text[i];
        if (c == '\\') {
            if (i + 1 < text.len and text[i + 1] == '\n') line.* += 1;
            i += 2;
            continue;
        }
        if (c == '\n') {
            line.* += 1;
            if (quote != '`') return i + 1;
        }
        if (c == quote) return i + 1;
        i += 1;
    }
    return text.len;
}

fn blockComment(
    a: Allocator,
    text: []const u8,
    start: usize,
    line: *u32,
    out: *std.ArrayList(Comment),
) !usize {
    assert(std.mem.startsWith(u8, text[start..], "/*"));
    assert(line.* > 0);
    const closed = std.mem.indexOfPos(u8, text, start + 2, "*/");
    const stop = if (closed) |e| e + 2 else text.len;
    const chunk = text[start..stop];
    try out.append(a, .{ .line = line.*, .text = chunk });
    line.* += @intCast(std.mem.count(u8, chunk, "\n"));
    return stop;
}

/// Last significant (non-space, non-comment) byte seen and the offset just past it.
const Prev = struct {
    byte: u8 = 0,
    end: usize = 0,
};

/// Keywords after which a `/` starts a regex literal rather than a division.
const regex_keywords = [_][]const u8{
    "return", "typeof", "case", "do",    "else",  "in",    "of",
    "new",    "delete", "void", "throw", "yield", "await", "instanceof",
};

/// Punctuation after which a `/` starts a regex literal (`)`, `]` and `}` mean division).
const regex_prefix = "(,=:[!&|?{;+-*%<>~^";

fn regexAllowed(text: []const u8, prev: Prev) bool {
    assert(prev.end <= text.len);
    if (prev.end == 0) return true;
    if (!isWord(prev.byte)) {
        const postfix = (prev.byte == '+' or prev.byte == '-') and
            prev.end >= 2 and text[prev.end - 2] == prev.byte;
        return !postfix and std.mem.indexOfScalar(u8, regex_prefix, prev.byte) != null;
    }
    var from = prev.end;
    while (from > 0 and isWord(text[from - 1])) from -= 1;
    for (regex_keywords) |kw| {
        if (std.mem.eql(u8, text[from..prev.end], kw)) return true;
    }
    return false;
}

/// End of a JS regex literal starting at the `/` at `start`, else null (division, comment,
/// or a `/` that never closes on its line).
fn jsRegexEnd(text: []const u8, start: usize, prev: Prev) ?usize {
    assert(text[start] == '/');
    if (start + 1 >= text.len or text[start + 1] == '/' or text[start + 1] == '*') return null;
    if (!regexAllowed(text, prev)) return null;
    var in_class = false;
    var i = start + 1;
    while (i < text.len) : (i += 1) {
        const c = text[i];
        if (c == '\n') return null;
        if (c == '\\') {
            if (i + 1 < text.len and text[i + 1] == '\n') return null;
            i += 1;
        } else if (c == '[') {
            in_class = true;
        } else if (c == ']') {
            in_class = false;
        } else if (c == '/' and !in_class) {
            return i + 1;
        }
    }
    return null;
}

/// Comments of a Zig / C / JS / TS source (`//` everywhere, `/* */` outside Zig).
fn scanCLike(a: Allocator, text: []const u8, lang: Lang, out: *std.ArrayList(Comment)) !void {
    assert(lang != .py);
    assert(text.len < proc.max_file_bytes);
    const is_zig = lang == .zig;
    var i: usize = 0;
    var line: u32 = 1;
    var prev: Prev = .{};
    while (i < text.len) {
        const ch = text[i];
        const next: u8 = if (i + 1 < text.len) text[i + 1] else 0;
        const regex_end = if (lang == .js and ch == '/') jsRegexEnd(text, i, prev) else null;
        if (ch == '\n') {
            line += 1;
            i += 1;
        } else if (is_zig and ch == '\\' and next == '\\') {
            i = std.mem.indexOfScalarPos(u8, text, i, '\n') orelse return;
        } else if (ch == '/' and next == '/') {
            const end = std.mem.indexOfScalarPos(u8, text, i, '\n') orelse text.len;
            try out.append(a, .{ .line = line, .text = text[i..end] });
            i = end;
        } else if (!is_zig and ch == '/' and next == '*') {
            i = try blockComment(a, text, i, &line, out);
        } else if (regex_end) |end| {
            i = end;
            prev = .{ .byte = ')', .end = i };
        } else if (ch == '"' or ch == '\'' or (lang == .js and ch == '`')) {
            i = skipQuoted(text, i, &line);
            prev = .{ .byte = ')', .end = i };
        } else {
            if (!std.ascii.isWhitespace(ch)) prev = .{ .byte = ch, .end = i + 1 };
            i += 1;
        }
    }
}

/// Skip a Python string literal starting at `start`; null when a triple quote never closes.
fn skipPyString(text: []const u8, start: usize, line: *u32) ?usize {
    assert(start < text.len);
    const quote = text[start];
    assert(quote == '"' or quote == '\'');
    const triple = std.mem.startsWith(u8, text[start..], &.{ quote, quote, quote });
    if (!triple) return skipQuoted(text, start, line);
    var i = start + 3;
    while (i < text.len) {
        const c = text[i];
        if (c == '\\') {
            if (i + 1 < text.len and text[i + 1] == '\n') line.* += 1;
            i += 2;
            continue;
        }
        if (c == '\n') line.* += 1;
        if (c == quote and std.mem.startsWith(u8, text[i..], &.{ quote, quote, quote })) {
            return i + 3;
        }
        i += 1;
    }
    return null;
}

/// Conservative `#` scan used when the Python lexer gives up (malformed source).
fn pyFallback(a: Allocator, text: []const u8, out: *std.ArrayList(Comment)) !void {
    assert(text.len < proc.max_file_bytes);
    var idx: u32 = 0;
    var it = std.mem.splitScalar(u8, text, '\n');
    while (it.next()) |ln| {
        idx += 1;
        if (std.mem.indexOfScalar(u8, ln, '#')) |pos| {
            try out.append(a, .{ .line = idx, .text = ln[pos..] });
        }
    }
}

fn scanPython(a: Allocator, text: []const u8, out: *std.ArrayList(Comment)) !void {
    assert(text.len < proc.max_file_bytes);
    var i: usize = 0;
    var line: u32 = 1;
    while (i < text.len) {
        const c = text[i];
        if (c == '\n') {
            line += 1;
            i += 1;
        } else if (c == '#') {
            const end = std.mem.indexOfScalarPos(u8, text, i, '\n') orelse text.len;
            try out.append(a, .{ .line = line, .text = text[i..end] });
            i = end;
        } else if (c == '"' or c == '\'') {
            i = skipPyString(text, i, &line) orelse return pyFallback(a, text, out);
        } else {
            i += 1;
        }
    }
}

fn collectComments(a: Allocator, lang: Lang, text: []const u8) ![]const Comment {
    assert(text.len < proc.max_file_bytes);
    var out: std.ArrayList(Comment) = .empty;
    if (lang == .py) try scanPython(a, text, &out) else try scanCLike(a, text, lang, &out);
    assert(out.items.len <= text.len + 1);
    return out.items;
}

// ---------------------------------------------------------------------------
// zwanzig disable-comment policy
// ---------------------------------------------------------------------------

fn isWord(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_';
}

fn boundaryAt(text: []const u8, idx: usize) bool {
    assert(idx > 0);
    assert(idx <= text.len);
    return idx >= text.len or !isWord(text[idx]);
}

fn restOfLine(text: []const u8, from: usize) []const u8 {
    assert(from <= text.len);
    const tail = text[from..];
    const end = std.mem.indexOfScalar(u8, tail, '\n') orelse tail.len;
    return tail[0..end];
}

/// One disable-directive occurrence (plain or next-line): rest of its line, resume offset.
const Directive = struct {
    rest: []const u8,
    next: usize,
};

/// First directive at or after `start`, skipping occurrences glued to a preceding word.
fn nextDirective(comment: []const u8, start: usize) ?Directive {
    assert(comment.len < proc.max_file_bytes);
    assert(start <= comment.len);
    var from = start;
    while (std.mem.indexOfPos(u8, comment, from, zwanzig_token)) |pos| {
        from = pos + 1;
        if (pos > 0 and isWord(comment[pos - 1])) continue;
        const after = pos + zwanzig_token.len;
        const with_suffix = after + next_line_suffix.len;
        if (std.mem.startsWith(u8, comment[after..], next_line_suffix) and
            boundaryAt(comment, with_suffix))
        {
            return .{ .rest = restOfLine(comment, with_suffix), .next = from };
        }
        if (boundaryAt(comment, after)) {
            return .{ .rest = restOfLine(comment, after), .next = from };
        }
    }
    return null;
}

/// Violation reason for one directive's `rest`; every word is checked against the rules.
fn directiveViolation(
    a: Allocator,
    raw: []const u8,
    precommit_rules: []const []const u8,
) !?[]const u8 {
    assert(precommit_rules.len > 0);
    const rest = std.mem.trim(u8, raw, proc.trim_set);
    if (!std.mem.startsWith(u8, rest, ":")) return reason_bare;
    const body = std.mem.trim(u8, rest[1..], proc.trim_set);
    var any_token = false;
    var words = std.mem.tokenizeAny(u8, body, word_delims);
    while (words.next()) |word| {
        any_token = true;
        for (precommit_rules) |rule| {
            if (!std.mem.eql(u8, rule, word)) continue;
            return try std.fmt.allocPrint(
                a,
                zwanzig_token ++ " targets precommit rule `{s}`",
                .{word},
            );
        }
    }
    return if (any_token) null else reason_empty;
}

/// Violation reason when any directive in `comment` suppresses a precommit zwanzig rule
/// (or all rules), else null. Every occurrence and every word of its body is checked.
fn zwanzigViolation(
    a: Allocator,
    comment: []const u8,
    precommit_rules: []const []const u8,
) !?[]const u8 {
    assert(precommit_rules.len > 0);
    assert(precommit_rules[0].len > 0);
    var from: usize = 0;
    while (nextDirective(comment, from)) |d| {
        from = d.next;
        if (try directiveViolation(a, d.rest, precommit_rules)) |reason| return reason;
    }
    return null;
}

/// Append one hit per forbidden suppression comment found in `text`.
fn auditText(
    a: Allocator,
    rel: []const u8,
    text: []const u8,
    precommit_rules: []const []const u8,
    hits: *std.ArrayList([]const u8),
) !void {
    assert(rel.len > 0);
    assert(precommit_rules.len > 0);
    const lang = langOf(rel);
    for (try collectComments(a, lang, text)) |c| {
        if (std.mem.indexOf(u8, c.text, ast_grep_token) != null) {
            try hits.append(a, try std.fmt.allocPrint(a, "{s}:{d}: {s}", .{
                rel, c.line, reason_forbidden,
            }));
        }
        if (lang != .zig) continue;
        const reason = try zwanzigViolation(a, c.text, precommit_rules) orelse continue;
        try hits.append(a, try std.fmt.allocPrint(a, "{s}:{d}: {s}", .{ rel, c.line, reason }));
    }
}

/// Audit `files` (repo-relative to `work_root`); hits land in `job.out`, one per line.
pub fn auditFiles(job: *Job, files: []const []const u8, work_root: []const u8) !bool {
    assert(work_root.len > 0);
    const a = job.alloc();
    const cfg = try proc.resolveCfg(job, work_root, ".zwanzig.precommit.json");
    const rules = try proc.enabledRules(job, cfg);
    var hits: std.ArrayList([]const u8) = .empty;
    for (files) |rel| {
        const text = try proc.readFile(job, try std.fs.path.join(a, &.{ work_root, rel }));
        try auditText(a, rel, text, rules, &hits);
    }
    const joined = try std.mem.join(a, "\n", hits.items);
    try job.out.appendSlice(a, joined);
    return hits.items.len == 0;
}

/// Whole-repo audit over the directories Python scanned (`suppression-audit` sweep tool).
pub fn sweepAudit(job: *Job) !bool {
    assert(job.ctx.root.len > 0);
    assert(!std.mem.endsWith(u8, job.ctx.root, "/"));
    const a = job.alloc();
    const skip = [_][]const u8{ ".zig-cache", "zig-out", "zig-pkg", "node_modules", "dist" };
    const dirs = [_][]const u8{ "src", "tools", "include", "sdk", "site/src" };
    var files: std.ArrayList([]const u8) = .empty;
    for (dirs) |dir| {
        const base = try std.fs.path.join(a, &.{ job.ctx.root, dir });
        const found = try proc.listTree(job, base, &audit_exts, &skip);
        for (found) |abs| try files.append(a, abs[job.ctx.root.len + 1 ..]);
    }
    const build_zig = try std.fs.path.join(a, &.{ job.ctx.root, "build.zig" });
    if (try proc.isFile(job, build_zig)) try files.append(a, "build.zig");
    std.mem.sort([]const u8, files.items, {}, relLess);
    const ok = try auditFiles(job, files.items, job.ctx.root);
    if (!ok) return false;
    job.out.clearRetainingCapacity();
    try job.say("scanned {d} file(s): 0 forbidden suppressions", .{files.items.len});
    return true;
}

fn relLess(_: void, lhs: []const u8, rhs: []const u8) bool {
    assert(lhs.len > 0);
    assert(rhs.len > 0);
    return std.mem.order(u8, lhs, rhs) == .lt;
}

// ---------------------------------------------------------------------------
// zlinter suppressedMessages audit
// ---------------------------------------------------------------------------

const Msg = struct {
    file: []const u8,
    line: ?i64,
    column: ?i64,
    rule: []const u8,
    severity: i64,
    message: []const u8,
};

pub fn isNonSuppressible(rule: []const u8) bool {
    if (std.mem.startsWith(u8, rule, "tiger_")) return true;
    for (non_suppressible_rules) |name| {
        if (std.mem.eql(u8, name, rule)) return true;
    }
    return false;
}

/// Flatten `results[*][key]` into messages (`key` is `messages` or `suppressedMessages`).
fn collectMessages(a: Allocator, results: []const proc.Json, key: []const u8) ![]const Msg {
    assert(key.len > 0);
    var out: std.ArrayList(Msg) = .empty;
    for (results) |r| {
        const file = proc.jsonStr(proc.objGet(r, "filePath"), "?");
        for (proc.jsonArr(proc.objGet(r, key))) |m| {
            try out.append(a, .{
                .file = file,
                .line = jsonx.optIntStrict(proc.objGet(m, "line")),
                .column = jsonx.optIntStrict(proc.objGet(m, "column")),
                .rule = proc.jsonStr(proc.objGet(m, "ruleId"), "?"),
                .severity = proc.jsonInt(proc.objGet(m, "severity"), -1),
                .message = proc.jsonStr(proc.objGet(m, "message"), ""),
            });
        }
    }
    return out.items;
}

fn sortedKeys(a: Allocator, doc: proc.Json) ![]const u8 {
    var names: std.ArrayList([]const u8) = .empty;
    if (doc == .object) {
        for (doc.object.keys()) |k| try names.append(a, try std.fmt.allocPrint(a, "'{s}'", .{k}));
    }
    std.mem.sort([]const u8, names.items, {}, relLess);
    return std.mem.join(a, ", ", names.items);
}

/// Messages from a zlinter `--format json` document; fails loud on a malformed document.
pub fn zlinterMessages(job: *Job, doc: proc.Json, key: []const u8) ![]const Msg {
    assert(key.len > 0);
    const results = proc.objGet(doc, "results");
    if (results == null or results.? != .array) {
        const keys = try sortedKeys(job.alloc(), doc);
        return job.fail("zlinter JSON has no 'results' list: keys=[{s}]", .{keys});
    }
    return collectMessages(job.alloc(), results.?.array.items, key);
}

fn optText(a: Allocator, v: ?i64) ![]const u8 {
    const n = v orelse return "?";
    return std.fmt.allocPrint(a, "{d}", .{n});
}

pub fn fmtMsg(a: Allocator, m: Msg) ![]const u8 {
    const line = try optText(a, m.line);
    const column = try optText(a, m.column);
    return std.fmt.allocPrint(a, "{s}:{s}:{s} [{s}] {s}", .{
        m.file, line, column, m.rule, m.message,
    });
}

/// Lines describing suppressed messages; `all_rules` audits every rule (precommit).
pub fn auditSuppressions(job: *Job, doc: proc.Json, all_rules: bool) ![]const []const u8 {
    const a = job.alloc();
    var out: std.ArrayList([]const u8) = .empty;
    for (try zlinterMessages(job, doc, "suppressedMessages")) |m| {
        if (!all_rules and !isNonSuppressible(m.rule)) continue;
        const text = try fmtMsg(a, m);
        try out.append(a, try std.fmt.allocPrint(
            a,
            "non-suppressible rule suppressed inline: {s}",
            .{text},
        ));
    }
    return out.items;
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

fn expectComments(lang: Lang, text: []const u8, want: []const []const u8) !void {
    assert(text.len > 0);
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const got = try collectComments(arena.allocator(), lang, text);
    try std.testing.expectEqual(want.len, got.len);
    for (want, got) |w, g| try std.testing.expectEqualStrings(w, g.text);
}

test "zig comments skip strings and multiline string lines" {
    try expectComments(.zig, "const s = \"// not\"; // real\n", &.{"// real"});
    try expectComments(.zig, "const m =\n    \\\\// in multiline\n;\n/// doc\n", &.{"/// doc"});
    try expectComments(.zig, "const c = '\"'; // after char\n", &.{"// after char"});
}

test "c and js block comments keep their start line" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const text = "int a;\n/* one\ntwo */ int b; // tail\n";
    const got = try collectComments(arena.allocator(), .c, text);
    try std.testing.expectEqual(@as(usize, 2), got.len);
    try std.testing.expectEqual(@as(u32, 2), got[0].line);
    try std.testing.expectEqual(@as(u32, 3), got[1].line);
    try expectComments(.js, "const t = `a // b ${x}`; // c\n", &.{"// c"});
    try expectComments(.zig, "/* not a comment in zig */\n", &.{});
}

test "js regex literals do not open string or template mode" {
    try expectComments(.js, "const r = /`/; // c\n", &.{"// c"});
    try expectComments(.js, "const r = /'/g; // c\n", &.{"// c"});
    try expectComments(.js, "const r = /[/`]/; // c\n", &.{"// c"});
    try expectComments(.js, "if (/\"/.test(s)) f(); // c\n", &.{"// c"});
    try expectComments(.js, "return /\\//.test(s); // c\n", &.{"// c"});
    try expectComments(.js, "x = a / 2; // c\n", &.{"// c"});
    try expectComments(.js, "x = i++ / 2; // c\n", &.{"// c"});
    try expectComments(.js, "x = (a + b) / 2 / 3; // c\n", &.{"// c"});
    try expectComments(.js, "const t = `a ${b / 2}`; // c\n", &.{"// c"});
}

test "python comments skip strings and docstrings" {
    const text = "x = '# no'\n\"\"\"doc # no\n# no\"\"\"\ny = 1  # yes\n";
    try expectComments(.py, text, &.{"# yes"});
    try expectComments(.py, "# first\nz = 2\n", &.{"# first"});
}

test "python unterminated triple quote falls back to a hash scan" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const got = try collectComments(arena.allocator(), .py, "a = 1  # one\ns = '''oops # two\n");
    try std.testing.expect(got.len >= 2);
    try std.testing.expectEqual(@as(u32, 2), got[got.len - 1].line);
}

test "zwanzig policy flags precommit rules, bare and empty lists only" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const rules = [_][]const u8{ "dupe-import", "unreachable-code" };
    const tok = zwanzig_token;
    try std.testing.expect((try zwanzigViolation(a, "// " ++ tok, &rules)) != null);
    try std.testing.expect((try zwanzigViolation(a, "// " ++ tok ++ ":", &rules)) != null);
    try std.testing.expect((try zwanzigViolation(a, "// " ++ tok ++ ": ,", &rules)) != null);
    const cheat = try zwanzigViolation(a, "// " ++ tok ++ ": dupe-import, - ok", &rules);
    try std.testing.expectEqualStrings(
        tok ++ " targets precommit rule `dupe-import`",
        cheat.?,
    );
    const next_line = "// " ++ tok ++ "-next-line: unreachable-code because";
    try std.testing.expect((try zwanzigViolation(a, next_line, &rules)) != null);
    const ok_rule = try zwanzigViolation(a, "// " ++ tok ++ ": integer-overflow", &rules);
    try std.testing.expect(ok_rule == null);
    try std.testing.expect((try zwanzigViolation(a, "// plain note", &rules)) == null);
    const glued = try zwanzigViolation(a, "// x" ++ tok ++ ": dupe-import", &rules);
    try std.testing.expect(glued == null);
}

test "zwanzig policy checks every directive and every word of a body" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const rules = [_][]const u8{ "dupe-import", "unreachable-code" };
    const tok = zwanzig_token;
    const twice = "// " ++ tok ++ ": integer-overflow " ++ tok ++ ": dupe-import";
    const hit_twice = try zwanzigViolation(a, twice, &rules);
    try std.testing.expectEqualStrings(
        tok ++ " targets precommit rule `dupe-import`",
        hit_twice.?,
    );
    const spaced_text = "// " ++ tok ++ ": integer-overflow dupe-import";
    try std.testing.expect((try zwanzigViolation(a, spaced_text, &rules)) != null);
    const bare_second = "// " ++ tok ++ ": integer-overflow " ++ tok;
    const bare_hit = try zwanzigViolation(a, bare_second, &rules);
    try std.testing.expectEqualStrings(reason_bare, bare_hit.?);
    const next_second = "// " ++ tok ++ ": integer-overflow " ++ tok ++ next_line_suffix ++
        ": dupe-import";
    try std.testing.expect((try zwanzigViolation(a, next_second, &rules)) != null);
    const ok_rule = try zwanzigViolation(a, "// " ++ tok ++ ": integer-overflow", &rules);
    try std.testing.expect(ok_rule == null);
    const ok_two = try zwanzigViolation(a, "// " ++ tok ++ ": integer-overflow, shadowing", &rules);
    try std.testing.expect(ok_two == null);
}

test "audit flags the ast-grep and zwanzig bypasses across languages" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const rules = [_][]const u8{"dupe-import"};
    var hits: std.ArrayList([]const u8) = .empty;
    try auditText(a, "a.zig", "// " ++ ast_grep_token ++ "\n", &rules, &hits);
    try auditText(a, "b.py", "# " ++ ast_grep_token ++ "\nx = 1\n", &rules, &hits);
    try auditText(a, "c.zig", "// " ++ zwanzig_token ++ ": dupe-import, - ok\n", &rules, &hits);
    try auditText(a, "d.zig", "// " ++ zwanzig_token ++ ": integer-overflow\n", &rules, &hits);
    try auditText(a, "e.ts", "/* " ++ ast_grep_token ++ " */\n", &rules, &hits);
    try std.testing.expectEqual(@as(usize, 4), hits.items.len);
    try std.testing.expect(std.mem.startsWith(u8, hits.items[0], "a.zig:1: "));
    try std.testing.expect(std.mem.startsWith(u8, hits.items[3], "e.ts:1: "));
}

test "audit still catches bypasses in files with invalid utf-8 bytes" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const rules = [_][]const u8{"dupe-import"};
    var hits: std.ArrayList([]const u8) = .empty;
    const zig_src = "const s = \"\xff\";\n// " ++ ast_grep_token ++ "\n";
    try auditText(a, "bad.zig", zig_src, &rules, &hits);
    try auditText(a, "bad.py", "x = 1  # \xff " ++ ast_grep_token ++ "\n", &rules, &hits);
    try auditText(a, "bad.ts", "\xff\n// " ++ ast_grep_token ++ "\n", &rules, &hits);
    const zw = "\xff\n// " ++ zwanzig_token ++ ": dupe-import\n";
    try auditText(a, "bad2.zig", zw, &rules, &hits);
    try std.testing.expectEqual(@as(usize, 4), hits.items.len);
    try std.testing.expect(std.mem.startsWith(u8, hits.items[0], "bad.zig:2: "));
}

test "audit catches a suppression after a regex literal holding a backtick" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const rules = [_][]const u8{"dupe-import"};
    var hits: std.ArrayList([]const u8) = .empty;
    try auditText(a, "r.ts", "const r = /`/; // " ++ ast_grep_token ++ "\n", &rules, &hits);
    try std.testing.expectEqual(@as(usize, 1), hits.items.len);
    try std.testing.expect(std.mem.startsWith(u8, hits.items[0], "r.ts:1: "));
}

test "non-suppressible set covers tiger prefixes and named rules" {
    try std.testing.expect(isNonSuppressible("tiger_fn_length"));
    try std.testing.expect(isNonSuppressible("no_unused"));
    try std.testing.expect(!isNonSuppressible("import_ordering"));
    try std.testing.expect(isAuditExt("x/y.tsx"));
    try std.testing.expect(!isAuditExt("x/y.md"));
}

test "zlinter messages flatten with file paths and positions" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const text =
        \\{"results":[{"filePath":"src/a.zig","messages":[
        \\{"ruleId":"tiger_fn_length","severity":2,"line":3,"column":1,"message":"too long"}]}]}
    ;
    const doc = try std.json.parseFromSliceLeaky(proc.Json, a, text, .{});
    const msgs = try collectMessages(a, doc.object.get("results").?.array.items, "messages");
    try std.testing.expectEqual(@as(usize, 1), msgs.len);
    try std.testing.expectEqualStrings(
        "src/a.zig:3:1 [tiger_fn_length] too long",
        try fmtMsg(a, msgs[0]),
    );
    const rows = doc.object.get("results").?.array.items;
    const none = try collectMessages(a, rows, "suppressedMessages");
    try std.testing.expectEqual(@as(usize, 0), none.len);
}
