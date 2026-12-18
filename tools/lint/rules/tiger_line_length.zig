//! TigerStyle: no source line wider than `max_columns` (default 100).
//!
//! Columns are Unicode code points, not bytes, so a box-drawing character in
//! a comment counts once. A trailing `\r` (CRLF files) is not counted. Each
//! offending line yields one problem that spans from the first column past
//! the limit to the end of the line, and reports `line:column` plus the width.

/// Config for tiger_line_length rule.
pub const Config = struct {
    /// The severity (off, warning, error).
    severity: zlinter.rules.LintProblemSeverity = .@"error",

    /// Inclusive maximum width of a line, in columns.
    max_columns: u16 = 100,
};

/// Builds and returns the tiger_line_length rule.
pub fn buildRule(options: zlinter.rules.RuleOptions) zlinter.rules.LintRule {
    _ = options;

    return zlinter.rules.LintRule{
        .rule_id = "tiger_line_length",
        .run = &run,
    };
}

/// Where a too-wide line first exceeds the limit.
const Overflow = struct {
    /// Byte offset, within the line, of the first column past the limit.
    byte_offset: usize,
    /// Total width of the line in columns.
    columns: usize,
};

/// Runs the tiger_line_length rule.
fn run(
    rule: zlinter.rules.LintRule,
    session: *zlinter.session.LintSession,
    doc: *const zlinter.session.LintDocument,
    options: zlinter.rules.RunOptions,
) zlinter.rules.RunError!?zlinter.results.LintResult {
    const config = options.getConfig(Config);
    if (config.severity == .off) return null;
    std.debug.assert(config.max_columns > 0);

    const arena = session.runtime.sessionArena();
    const source = doc.source(session);
    var problems: std.ArrayList(zlinter.results.LintProblem) = .empty;

    var line_start: usize = 0;
    var line_number: usize = 1;
    while (line_start < source.len) : (line_number += 1) {
        const rest = source[line_start..];
        const line_len = std.mem.findScalar(u8, rest, '\n') orelse rest.len;
        const line = trimCarriageReturn(rest[0..line_len]);
        const first_byte = line_start;
        line_start += line_len + 1;

        const overflow = findOverflow(line, config.max_columns) orelse continue;
        const column = config.max_columns + 1;
        try problems.append(arena, .{
            .rule_id = rule.rule_id,
            .severity = config.severity,
            .start = .{ .byte_offset = first_byte + overflow.byte_offset },
            .end = .{ .byte_offset = first_byte + line.len - 1 },
            .message = try arena.print(
                "{d}:{d}: line is {d} columns wide, limit is {d}",
                .{ line_number, column, overflow.columns, config.max_columns },
            ),
        });
    }

    std.debug.assert(problems.items.len < line_number);
    return if (problems.items.len > 0)
        try zlinter.results.LintResult.init(doc.file_id, problems.items)
    else
        null;
}

fn trimCarriageReturn(line: []const u8) []const u8 {
    if (line.len > 0 and line[line.len - 1] == '\r') return line[0 .. line.len - 1];
    return line;
}

/// Returns null when `line` fits in `max_columns`.
fn findOverflow(line: []const u8, max_columns: u16) ?Overflow {
    std.debug.assert(max_columns > 0);
    std.debug.assert(std.mem.findScalar(u8, line, '\n') == null);

    var columns: usize = 0;
    var overflow_offset: ?usize = null;
    for (line, 0..) |byte, offset| {
        const is_continuation = (byte & 0xC0) == 0x80;
        if (is_continuation) continue;
        columns += 1;
        if (columns == max_columns + 1) overflow_offset = offset;
    }
    const byte_offset = overflow_offset orelse return null;
    std.debug.assert(columns > max_columns);
    return .{ .byte_offset = byte_offset, .columns = columns };
}

/// Comptime `text` repeated `count` times, for building long test lines.
fn repeat(comptime text: []const u8, comptime count: usize) *const [text.len * count:0]u8 {
    const final = comptime blk: {
        var buffer: [text.len * count:0]u8 = undefined;
        for (0..count) |index| @memcpy(buffer[index * text.len ..][0..text.len], text);
        buffer[text.len * count] = 0;
        break :blk buffer;
    };
    return &final;
}

test findOverflow {
    try std.testing.expectEqual(null, findOverflow("", 3));
    try std.testing.expectEqual(null, findOverflow("abc", 3));
    try std.testing.expectEqual(
        Overflow{ .byte_offset = 3, .columns = 4 },
        findOverflow("abcd", 3).?,
    );
    // Two-byte code points count once: 3 columns, 6 bytes.
    try std.testing.expectEqual(null, findOverflow("\u{e9}\u{e9}\u{e9}", 3));
    try std.testing.expectEqual(
        Overflow{ .byte_offset = 6, .columns = 4 },
        findOverflow("\u{e9}\u{e9}\u{e9}\u{e9}", 3).?,
    );
}

test "valid: lines at or below the limit" {
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        "const a = 1;\n" ++ "//" ++ repeat("x", 98) ++ "\n" ++ "\n",
        .{},
        Config{},
        &.{},
    );
}

test "valid: width counts code points, not bytes" {
    // 100 two-byte characters are 200 bytes but exactly 100 columns.
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        "// " ++ repeat("\u{e9}", 97) ++ "\n",
        .{},
        Config{},
        &.{},
    );
}

test "valid: severity off and CRLF" {
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        "//" ++ repeat("x", 200) ++ "\n",
        .{},
        Config{ .severity = .off },
        &.{},
    );
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        "//" ++ repeat("x", 98) ++ "\r\nconst a = 1;\r\n",
        .{},
        Config{},
        &.{},
    );
}

test "invalid: one column over reports line and column" {
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        "const a = 1;\n" ++ "//" ++ repeat("x", 98) ++ "Y\n",
        .{},
        Config{},
        &.{.{
            .rule_id = "tiger_line_length",
            .severity = .@"error",
            .slice = "Y",
            .message = "2:101: line is 101 columns wide, limit is 100",
        }},
    );
}

test "invalid: slice spans to end of the line, last line without newline" {
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        "const a = 1;\n" ++ "//" ++ repeat("x", 98) ++ "tail",
        .{},
        Config{ .severity = .warning },
        &.{.{
            .rule_id = "tiger_line_length",
            .severity = .warning,
            .slice = "tail",
            .message = "2:101: line is 104 columns wide, limit is 100",
        }},
    );
}

test "invalid: every long line is reported and max_columns is configurable" {
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        "//abcdef\n//ok\n//abcdefg\n",
        .{},
        Config{ .max_columns = 6 },
        &.{
            .{
                .rule_id = "tiger_line_length",
                .severity = .@"error",
                .slice = "ef",
                .message = "1:7: line is 8 columns wide, limit is 6",
            },
            .{
                .rule_id = "tiger_line_length",
                .severity = .@"error",
                .slice = "efg",
                .message = "3:7: line is 9 columns wide, limit is 6",
            },
        },
    );
}

const std = @import("std");
const zlinter = @import("zlinter");
