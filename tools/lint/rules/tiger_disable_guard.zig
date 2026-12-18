//! TigerStyle: a lint suppression must name its rule and say why.
//!
//! Covers ALL three Zig comment styles (`//`, `///`, `//!`) because `zlinter`
//! honors disable directives in doc/file comments too, and covers `zlinter`,
//! `zwanzig`, and `ast-grep` inline suppression directives.
//!
//! Every disable directive must:
//!   - name at least one rule id (never catch-all, including `(`-delimited
//!     directives where `zlinter` parses `rule_ids == null`),
//!   - carry a rationale `- <reason>` (or `-- <reason>`), and
//!   - never target a precommit-enforced `zwanzig` rule or silence `ast-grep`.

/// Config for tiger_disable_guard rule.
pub const Config = struct {
    /// The severity (off, warning, error).
    severity: zlinter.rules.LintProblemSeverity = .@"error",
};

/// Builds and returns the tiger_disable_guard rule.
pub fn buildRule(options: zlinter.rules.RuleOptions) zlinter.rules.LintRule {
    _ = options;

    return zlinter.rules.LintRule{
        .rule_id = "tiger_disable_guard",
        .run = &run,
    };
}

/// What a disable comment says, as far as this rule cares.
const Directive = struct {
    /// The directive word, e.g. `zlinter-disable-next-line`.
    word: []const u8,
    rule_count: usize,
    has_reason: bool,
    forbids_precommit: bool = false,
};

const markers = [_][]const u8{ "zlinter-disable", "zwanzig-disable", "ast-grep-ignore" };

const precommit_zwanzig_rules = [_][]const u8{
    "dupe-import",
    "todo",
    "file-as-struct",
    "empty-defer",
    "empty-errdefer",
    "shadowed-variable",
    "unreachable-code",
    "return-local-ptr",
    "deinit-lifecycle",
    "unused-decl",
};

/// Runs the tiger_disable_guard rule.
fn run(
    rule: zlinter.rules.LintRule,
    session: *zlinter.session.LintSession,
    doc: *const zlinter.session.LintDocument,
    options: zlinter.rules.RunOptions,
) zlinter.rules.RunError!?zlinter.results.LintResult {
    const config = options.getConfig(Config);
    if (config.severity == .off) return null;

    const arena = session.runtime.sessionArena();
    const source = doc.source(session);
    const tokens = doc.comments.tokens;
    var problems: std.ArrayList(zlinter.results.LintProblem) = .empty;

    for (doc.comments.comments) |comment| {
        std.debug.assert(comment.first_token <= comment.last_token);
        const first = tokens[comment.first_token];
        const last = tokens[comment.last_token];
        const text = source[first.first_byte .. last.first_byte + last.len];

        const directive = parseZlinterComment(comment, tokens, source) orelse
            parseDirective(text) orelse
            continue;
        const message = verdict(directive) orelse continue;
        try problems.append(arena, .{
            .rule_id = rule.rule_id,
            .severity = config.severity,
            .start = .startOfComment(doc.comments, comment),
            .end = .endOfComment(doc.comments, comment),
            .message = try arena.print("`{s}` {s}", .{ directive.word, message }),
        });
    }

    return if (problems.items.len > 0)
        try zlinter.results.LintResult.init(doc.file_id, problems.items)
    else
        null;
}

/// Inspects `zlinter`'s own parsed `comment.kind` so `///`, `//!`, and `(`
/// delimiters can never diverge from what `zlinter` actually disables.
fn parseZlinterComment(
    comment: zlinter.comments.Comment,
    tokens: []const zlinter.comments.Token,
    source: []const u8,
) ?Directive {
    const rule_ids = switch (comment.kind) {
        .disable_lint => |d| d.rule_ids,
        .disable_lint_lines => |d| d.rule_ids,
        else => return null,
    };
    const word_tok = comment.first_token + 1;
    std.debug.assert(word_tok <= comment.last_token);
    const word = tokens[word_tok].getSlice(source);
    const rule_count: usize = if (rule_ids) |r| r.last - r.first + 1 else 0;
    const scan_from: usize = if (rule_ids) |r| r.last + 1 else word_tok + 1;
    var in_reason = false;
    var has_reason = false;
    var i = scan_from;
    while (i <= comment.last_token) : (i += 1) {
        const sl = tokens[i].getSlice(source);
        if (in_reason) {
            if (std.mem.trim(u8, sl, &std.ascii.whitespace).len > 0) {
                has_reason = true;
                break;
            }
        } else if (std.mem.eql(u8, sl, "-") or std.mem.eql(u8, sl, "--")) {
            in_reason = true;
        }
    }
    return .{ .word = word, .rule_count = rule_count, .has_reason = has_reason };
}

/// The complaint about `directive`, or null when it is well formed.
fn verdict(directive: Directive) ?[]const u8 {
    if (directive.forbids_precommit) {
        return "suppresses a precommit rule, which is not allowed inline";
    }
    const names_rule = directive.rule_count > 0;
    if (names_rule and directive.has_reason) return null;
    if (!names_rule and directive.has_reason) {
        return "disables every rule: name the rule id(s) it silences";
    }
    if (names_rule) {
        return "needs a rationale: add `- <reason>` after the rule id(s)";
    }
    return "disables every rule and gives no reason: " ++
        "name the rule id(s) and add `- <reason>`";
}

fn isPrecommitZwanzigRule(name: []const u8) bool {
    for (precommit_zwanzig_rules) |r| {
        if (std.mem.eql(u8, name, r)) return true;
    }
    return false;
}

/// Strips `//`, `///`, or `//!` prefix before scanning directive markers.
fn stripCommentPrefix(comment: []const u8) []const u8 {
    std.debug.assert(std.mem.startsWith(u8, comment, "//"));
    var rest = comment[2..];
    if (rest.len > 0 and (rest[0] == '/' or rest[0] == '!')) rest = rest[1..];
    return std.mem.trim(u8, rest, &std.ascii.whitespace);
}

/// Parses `// <directive> <rule ids> - <reason>`; null when `comment` is not
/// a disable directive.
fn parseDirective(comment: []const u8) ?Directive {
    const content = stripCommentPrefix(comment);
    const marker = for (markers) |candidate| {
        if (std.mem.startsWith(u8, content, candidate)) break candidate;
    } else return null;

    var end = marker.len;
    if (end < content.len and content[end] == '-') {
        while (end < content.len and (std.ascii.isAlphabetic(content[end]) or content[end] == '-'))
            end += 1;
    }
    const word = content[0..end];
    if (end < content.len and content[end] == ':') end += 1;
    if (end < content.len and !std.ascii.isWhitespace(content[end]) and content[end] != '(') {
        return null;
    }
    const is_zwanzig = std.mem.eql(u8, marker, "zwanzig-disable");
    const is_ast_grep = std.mem.eql(u8, marker, "ast-grep-ignore");

    var directive: Directive = .{
        .word = word,
        .rule_count = 0,
        .has_reason = false,
        .forbids_precommit = is_ast_grep,
    };
    if (end < content.len and content[end] == '(') return directive;

    var tokens = std.mem.tokenizeAny(u8, content[end..], &std.ascii.whitespace);
    var in_reason = false;
    while (tokens.next()) |token| {
        if (in_reason) {
            directive.has_reason = true;
            break;
        }
        if (std.mem.eql(u8, token, "-") or std.mem.eql(u8, token, "--")) {
            in_reason = true;
            continue;
        }
        const cleaned = std.mem.trim(u8, token, ",:");
        if (cleaned.len > 0) {
            if (is_zwanzig and isPrecommitZwanzigRule(cleaned)) {
                directive.forbids_precommit = true;
            }
            directive.rule_count += 1;
        }
    }
    return directive;
}

fn expectOne(source: [:0]const u8, slice: []const u8, message: []const u8) !void {
    try zlinter.testing.testRunRule(buildRule(.{}), source, .{}, Config{}, &.{.{
        .rule_id = "tiger_disable_guard",
        .severity = .@"error",
        .slice = slice,
        .message = message,
    }});
}

test parseDirective {
    const ok = parseDirective("// zlinter-disable-next-line a b - why").?;
    try std.testing.expectEqualStrings("zlinter-disable-next-line", ok.word);
    try std.testing.expectEqual(@as(usize, 2), ok.rule_count);
    try std.testing.expect(ok.has_reason);

    const wanzig = parseDirective("//zwanzig-disable: x, y -- because").?;
    try std.testing.expectEqual(@as(usize, 2), wanzig.rule_count);
    try std.testing.expect(wanzig.has_reason);

    const bare = parseDirective("// zlinter-disable").?;
    try std.testing.expectEqual(@as(usize, 0), bare.rule_count);
    try std.testing.expect(!bare.has_reason);

    const pre = parseDirective("// zwanzig-disable: dupe-import, - ok").?;
    try std.testing.expect(pre.forbids_precommit);

    const ag = parseDirective("// ast-grep-ignore").?;
    try std.testing.expect(ag.forbids_precommit);

    try std.testing.expectEqual(null, parseDirective("// zlinter-enable"));
    try std.testing.expectEqual(null, parseDirective("// we dislike zlinter-disable"));
    try std.testing.expectEqual(null, parseDirective("// zlinter-disabled by default"));
    try std.testing.expectEqual(null, parseDirective("// plain comment"));
}

test "valid: named rule with a reason" {
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        \\// zlinter-disable-next-line no_todo - legacy parser keeps its marker
        \\const a = 1;
        \\const b = 2; // zlinter-disable-current-line no_todo no_unused - generated
        \\// zlinter-disable no_panic - whole block is a trap table
        \\// zlinter-enable
        \\// zwanzig-disable: empty-catch-engine - best-effort cleanup
        \\
    ,
        .{},
        Config{},
        &.{},
    );
}

test "valid: docs and prose that merely mention a directive" {
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        \\//! Use zlinter-disable sparingly.
        \\/// Mentions `// zlinter-disable` in documentation.
        \\const a = 1;
        \\// we avoid zlinter-disable altogether
        \\// zlinter-disabled-by-default is just a word
        \\
    ,
        .{},
        Config{},
        &.{},
    );
}

test "valid: severity off" {
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        "// zlinter-disable\n",
        .{},
        Config{ .severity = .off },
        &.{},
    );
}

test "invalid: catch-all disable including doc comments and paren delimiter" {
    try expectOne(
        "// zlinter-disable - because\nconst a = 1;\n",
        "// zlinter-disable - because\n",
        "`zlinter-disable` disables every rule: name the rule id(s) it silences",
    );
    try expectOne(
        "/// zlinter-disable\nconst a = 1;\n",
        "/// zlinter-disable\n",
        "`zlinter-disable` disables every rule and gives no reason: " ++
            "name the rule id(s) and add `- <reason>`",
    );
    try expectOne(
        "//! zlinter-disable\nconst a = 1;\n",
        "//! zlinter-disable\n",
        "`zlinter-disable` disables every rule and gives no reason: " ++
            "name the rule id(s) and add `- <reason>`",
    );
    try expectOne(
        "// zlinter-disable(foo)\nconst a = 1;\n",
        "// zlinter-disable(foo)\n",
        "`zlinter-disable` disables every rule and gives no reason: " ++
            "name the rule id(s) and add `- <reason>`",
    );
    try expectOne(
        "// zlinter-disable (foo) - valid\nconst a = 1;\n",
        "// zlinter-disable (foo) - valid\n",
        "`zlinter-disable` disables every rule: name the rule id(s) it silences",
    );
}

test "invalid: ast-grep-ignore and precommit zwanzig-disable" {
    try expectOne(
        "// ast-grep-ignore\nconst a = 1;\n",
        "// ast-grep-ignore\n",
        "`ast-grep-ignore` suppresses a precommit rule, which is not allowed inline",
    );
    try expectOne(
        "// zwanzig-disable: dupe-import, - ok\nconst a = 1;\n",
        "// zwanzig-disable: dupe-import, - ok\n",
        "`zwanzig-disable` suppresses a precommit rule, which is not allowed inline",
    );
}

test "invalid: missing reason" {
    try expectOne(
        "const a = 1; // zlinter-disable-current-line no_todo\n",
        "// zlinter-disable-current-line no_todo\n",
        "`zlinter-disable-current-line` needs a rationale: " ++
            "add `- <reason>` after the rule id(s)",
    );
    try expectOne(
        "// zlinter-disable-next-line no_todo -\nconst a = 1;\n",
        "// zlinter-disable-next-line no_todo -\n",
        "`zlinter-disable-next-line` needs a rationale: " ++
            "add `- <reason>` after the rule id(s)",
    );
}

test "invalid: neither rule nor reason, also for zwanzig" {
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        \\// zlinter-disable-next-line
        \\const a = 1;
        \\// zwanzig-disable: empty-catch-engine
        \\// zwanzig-disable
        \\
    ,
        .{},
        Config{ .severity = .warning },
        &.{
            .{
                .rule_id = "tiger_disable_guard",
                .severity = .warning,
                .slice = "// zlinter-disable-next-line\n",
                .message = "`zlinter-disable-next-line` disables every rule and gives no " ++
                    "reason: name the rule id(s) and add `- <reason>`",
            },
            .{
                .rule_id = "tiger_disable_guard",
                .severity = .warning,
                .slice = "// zwanzig-disable: empty-catch-engine\n",
                .message = "`zwanzig-disable` needs a rationale: " ++
                    "add `- <reason>` after the rule id(s)",
            },
            .{
                .rule_id = "tiger_disable_guard",
                .severity = .warning,
                .slice = "// zwanzig-disable\n",
                .message = "`zwanzig-disable` disables every rule and gives no reason: " ++
                    "name the rule id(s) and add `- <reason>`",
            },
        },
    );
}

const std = @import("std");
const zlinter = @import("zlinter");
