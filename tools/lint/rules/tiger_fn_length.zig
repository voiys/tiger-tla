//! TigerStyle: no function longer than `max_lines` (default 70) lines.
//!
//! Length is measured on the AST, from the first token of the declaration
//! (`pub`, `export`, `inline`, `noinline` or `fn`) to the closing brace of
//! the body, so every function flavour is covered and there is no size
//! threshold above which a function escapes the check.
//!
//! Functions that return `type` are generic factories whose body is the
//! container they build, so the factory itself is not measured. The methods
//! declared inside the returned container are ordinary functions and each is
//! measured on its own.

/// Config for tiger_fn_length rule.
pub const Config = struct {
    /// The severity (off, warning, error).
    severity: zlinter.rules.LintProblemSeverity = .@"error",

    /// Inclusive maximum number of lines of one function.
    max_lines: u32 = 70,
};

/// Builds and returns the tiger_fn_length rule.
pub fn buildRule(options: zlinter.rules.RuleOptions) zlinter.rules.LintRule {
    _ = options;

    return zlinter.rules.LintRule{
        .rule_id = "tiger_fn_length",
        .run = &run,
    };
}

/// Runs the tiger_fn_length rule.
fn run(
    rule: zlinter.rules.LintRule,
    session: *zlinter.session.LintSession,
    doc: *const zlinter.session.LintDocument,
    options: zlinter.rules.RunOptions,
) zlinter.rules.RunError!?zlinter.results.LintResult {
    const config = options.getConfig(Config);
    if (config.severity == .off) return null;
    std.debug.assert(config.max_lines > 0);

    const arena = session.runtime.sessionArena();
    const tree = doc.tree(session);
    var problems: std.ArrayList(zlinter.results.LintProblem) = .empty;
    var fn_buffer: [1]Ast.Node.Index = undefined;

    var index: u32 = 1;
    while (index < tree.nodes.len) : (index += 1) {
        const node: Ast.Node.Index = @fromBackingInt(@intCast(index));
        const decl = zlinter.ast.fnDecl(tree, node, &fn_buffer) orelse continue;
        if (returnsType(tree, decl.proto)) continue;

        const first_token = decl.proto.firstToken();
        const name_token = decl.proto.name_token orelse decl.proto.ast.fn_token;
        const lines = lineSpan(doc, tree, first_token, tree.lastToken(node));
        if (lines <= config.max_lines) continue;

        try problems.append(arena, .{
            .rule_id = rule.rule_id,
            .severity = config.severity,
            .start = .startOfToken(tree, first_token),
            .end = .endOfToken(tree, name_token),
            .message = try arena.print(
                "fn `{s}` spans {d} lines, limit is {d}",
                .{ tree.tokenSlice(name_token), lines, config.max_lines },
            ),
        });
    }

    return if (problems.items.len > 0)
        try zlinter.results.LintResult.init(doc.file_id, problems.items)
    else
        null;
}

/// True for `fn Name(...) type`, the generic container factories.
fn returnsType(tree: Ast, proto: Ast.full.FnProto) bool {
    const return_type = proto.ast.return_type.unwrap() orelse return false;
    if (tree.nodeTag(return_type) != .identifier) return false;
    return std.mem.eql(u8, tree.tokenSlice(tree.nodeMainToken(return_type)), "type");
}

/// Number of source lines covered by `first_token..last_token`, inclusive.
fn lineSpan(
    doc: *const zlinter.session.LintDocument,
    tree: Ast,
    first_token: Ast.TokenIndex,
    last_token: Ast.TokenIndex,
) u32 {
    std.debug.assert(first_token <= last_token);
    const first_line = doc.comments.lineNumber(tree.tokenStart(first_token));
    const last_line = doc.comments.lineNumber(tree.tokenStart(last_token));
    std.debug.assert(last_line >= first_line);
    return @intCast(last_line - first_line + 1);
}

/// Comptime `text` repeated `count` times, for building long test sources.
fn repeat(comptime text: []const u8, comptime count: usize) *const [text.len * count:0]u8 {
    const final = comptime blk: {
        @setEvalBranchQuota(count * 4 + 1000);
        var buffer: [text.len * count:0]u8 = undefined;
        for (0..count) |index| @memcpy(buffer[index * text.len ..][0..text.len], text);
        buffer[text.len * count] = 0;
        break :blk buffer;
    };
    return &final;
}

const body_line = "    _ = 0;\n";

/// A function whose total length is exactly `total_lines` lines.
fn fnSource(comptime header: []const u8, comptime total_lines: usize) [:0]const u8 {
    return header ++ "\n" ++ repeat(body_line, total_lines - 2) ++ "}\n";
}

test "valid: a 70 line function and short functions" {
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        comptime fnSource("fn exact() void {", 70) ++ "fn tiny() void {}\n",
        .{},
        Config{},
        &.{},
    );
}

test "valid: severity off, and a type factory is not measured itself" {
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        comptime fnSource("fn long() void {", 90),
        .{},
        Config{ .severity = .off },
        &.{},
    );
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        comptime fnSource("fn Factory(comptime T: type) type {", 120),
        .{},
        Config{},
        &.{},
    );
}

test "invalid: 71 lines, every fn flavour" {
    inline for (.{
        .{ "fn", "fn plain() void {" },
        .{ "pub fn", "pub fn plain() void {" },
        .{ "noinline fn", "noinline fn plain() void {" },
        .{ "inline fn", "inline fn plain() void {" },
        .{ "export fn", "export fn plain() void {" },
    }) |flavour| {
        try zlinter.testing.testRunRule(
            buildRule(.{}),
            comptime fnSource(flavour[1], 71),
            .{},
            Config{},
            &.{.{
                .rule_id = "tiger_fn_length",
                .severity = .@"error",
                .slice = flavour[0] ++ " plain",
                .message = "fn `plain` spans 71 lines, limit is 70",
            }},
        );
    }
}

test "invalid: no size threshold lets a huge function escape" {
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        comptime fnSource("fn huge() void {", 2100),
        .{},
        Config{ .severity = .warning },
        &.{.{
            .rule_id = "tiger_fn_length",
            .severity = .warning,
            .slice = "fn huge",
            .message = "fn `huge` spans 2100 lines, limit is 70",
        }},
    );
}

test "invalid: methods inside a type factory are still measured" {
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        "fn Factory(comptime T: type) type {\n" ++
            "    _ = T;\n" ++
            "    return struct {\n" ++
            "        fn method() void {\n" ++
            repeat(body_line, 5) ++
            "        }\n" ++
            "    };\n" ++
            "}\n",
        .{},
        Config{ .max_lines = 5 },
        &.{.{
            .rule_id = "tiger_fn_length",
            .severity = .@"error",
            .slice = "fn method",
            .message = "fn `method` spans 7 lines, limit is 5",
        }},
    );
}

test "invalid: multi-line signature counts toward the length" {
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        "pub fn wide(\n" ++
            "    a: u32,\n" ++
            "    b: u32,\n" ++
            ") void {\n" ++
            "    _ = a + b;\n" ++
            "}\n",
        .{},
        Config{ .max_lines = 5 },
        &.{.{
            .rule_id = "tiger_fn_length",
            .severity = .@"error",
            .slice = "pub fn wide",
            .message = "fn `wide` spans 6 lines, limit is 5",
        }},
    );
}

const std = @import("std");
const zlinter = @import("zlinter");
const Ast = std.zig.Ast;
