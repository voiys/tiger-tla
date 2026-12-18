//! TigerStyle: no file longer than `max_lines` (default 2000) lines.
//!
//! Files that were already over the ceiling when this rule landed are pinned
//! in `legacy_limits` at their exact line count at that time. A pinned file
//! may only shrink: growing it by even one line is an error, and a file
//! under its pin is silently fine. Delete an entry once its file is split
//! below `max_lines`; never raise one.
//!
//! Lines are counted like `wc -l`: newline characters, plus one for a final
//! line without a trailing newline. A pin applies to any path that ends in
//! the pinned repo-relative path on a `/` boundary.
//!
//! Regenerate the table body (shrink-only edits by hand are usually enough):
//! `find src -name '*.zig' | xargs wc -l | awk '$1 > 2000 && $2 != "total"'`

/// A repo-relative file with its pinned legacy line ceiling.
pub const FileLimit = struct {
    path: []const u8,
    max_lines: u32,
};

/// Config for tiger_file_length rule.
pub const Config = struct {
    /// The severity (off, warning, error).
    severity: zlinter.rules.LintProblemSeverity = .@"error",

    /// Inclusive maximum number of lines for files without a pin.
    max_lines: u32 = 2000,

    /// Ratchet pins for files that were over `max_lines` already.
    legacy: []const FileLimit = &legacy_limits,
};

/// Builds and returns the tiger_file_length rule.
pub fn buildRule(options: zlinter.rules.RuleOptions) zlinter.rules.LintRule {
    _ = options;

    return zlinter.rules.LintRule{
        .rule_id = "tiger_file_length",
        .run = &run,
    };
}

/// Runs the tiger_file_length rule.
fn run(
    rule: zlinter.rules.LintRule,
    session: *zlinter.session.LintSession,
    doc: *const zlinter.session.LintDocument,
    options: zlinter.rules.RunOptions,
) zlinter.rules.RunError!?zlinter.results.LintResult {
    const config = options.getConfig(Config);
    if (config.severity == .off) return null;

    const source = doc.source(session);
    const lines = countLines(source);
    const pin = findPin(config.legacy, doc.absPath(session));
    const limit = if (pin) |entry| entry.max_lines else config.max_lines;
    if (lines <= limit) return null;
    std.debug.assert(source.len > 0);

    const arena = session.runtime.sessionArena();
    const message = if (pin != null)
        try arena.print(
            "file has {d} lines, legacy ratchet pins it at {d}: it may only shrink",
            .{ lines, limit },
        )
    else
        try arena.print("file has {d} lines, limit is {d}", .{ lines, limit });

    const problems = try arena.alloc(zlinter.results.LintProblem, 1);
    problems[0] = .{
        .rule_id = rule.rule_id,
        .severity = config.severity,
        .start = .zero,
        .end = .{ .byte_offset = firstLineEnd(source) },
        .message = message,
    };
    return try zlinter.results.LintResult.init(doc.file_id, problems);
}

/// Line count with `wc -l` semantics plus a final unterminated line.
fn countLines(source: []const u8) u32 {
    var lines: u32 = @intCast(std.mem.count(u8, source, "\n"));
    if (source.len > 0 and source[source.len - 1] != '\n') lines += 1;
    return lines;
}

/// Inclusive offset of the last byte of the first line, clamped to `source`.
fn firstLineEnd(source: []const u8) usize {
    std.debug.assert(source.len > 0);
    const first_line_len = std.mem.findScalar(u8, source, '\n') orelse source.len;
    return @min(@max(first_line_len, 2) - 1, source.len - 1);
}

fn findPin(legacy: []const FileLimit, abs_path: []const u8) ?FileLimit {
    for (legacy) |entry| {
        if (!std.mem.endsWith(u8, abs_path, entry.path)) continue;
        const prefix_len = abs_path.len - entry.path.len;
        if (prefix_len == 0 or
            abs_path[prefix_len - 1] == '/' or
            abs_path[prefix_len - 1] == '\\')
        {
            return entry;
        }
    }
    return null;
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

test countLines {
    try std.testing.expectEqual(@as(u32, 0), countLines(""));
    try std.testing.expectEqual(@as(u32, 1), countLines("a\n"));
    try std.testing.expectEqual(@as(u32, 1), countLines("a"));
    try std.testing.expectEqual(@as(u32, 3), countLines("a\n\nb"));
}

test findPin {
    const pins = [_]FileLimit{.{ .path = "src/eval.zig", .max_lines = 9 }};
    try std.testing.expect(findPin(&pins, "/repo/src/eval.zig") != null);
    try std.testing.expect(findPin(&pins, "src/eval.zig") != null);
    try std.testing.expect(findPin(&pins, "/repo/src/my_src/eval.zig") == null);
    try std.testing.expect(findPin(&pins, "/repo/xsrc/eval.zig") == null);
}

test "valid: at the limit, under the limit, and empty" {
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        "const a = 1;\nconst b = 2;\nconst c = 3;\n",
        .{},
        Config{ .max_lines = 3 },
        &.{},
    );
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        "const a = 1;\n",
        .{},
        Config{ .max_lines = 3 },
        &.{},
    );
    try zlinter.testing.testRunRule(buildRule(.{}), "", .{}, Config{}, &.{});
}

test "valid: severity off" {
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        repeat("const a = 1;\n", 5),
        .{},
        Config{ .max_lines = 3, .severity = .off },
        &.{},
    );
}

test "valid: pinned file at or under its pin" {
    const pins = [_]FileLimit{.{ .path = "src/big.zig", .max_lines = 5 }};
    const options: zlinter.testing.TestRunOptions = .{ .filename = "src/big.zig" };
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        repeat("const a = 1;\n", 5),
        options,
        Config{ .max_lines = 2, .legacy = &pins },
        &.{},
    );
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        repeat("const a = 1;\n", 3),
        options,
        Config{ .max_lines = 2, .legacy = &pins },
        &.{},
    );
}

test "invalid: over the default ceiling" {
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        repeat("const a = 1;\n", 4),
        .{},
        Config{ .max_lines = 3 },
        &.{.{
            .rule_id = "tiger_file_length",
            .severity = .@"error",
            .slice = "const a = 1;",
            .message = "file has 4 lines, limit is 3",
        }},
    );
}

test "invalid: a pinned file may not grow past its pin" {
    const pins = [_]FileLimit{.{ .path = "src/big.zig", .max_lines = 5 }};
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        repeat("const a = 1;\n", 5) ++ "const b = 2;",
        .{ .filename = "src/big.zig" },
        Config{ .max_lines = 2, .severity = .warning, .legacy = &pins },
        &.{.{
            .rule_id = "tiger_file_length",
            .severity = .warning,
            .slice = "const a = 1;",
            .message = "file has 6 lines, legacy ratchet pins it at 5: it may only shrink",
        }},
    );
}

test "invalid: a pin does not cover a differently named file" {
    const pins = [_]FileLimit{.{ .path = "src/big.zig", .max_lines = 50 }};
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        repeat("const a = 1;\n", 4),
        .{ .filename = "src/other.zig" },
        Config{ .max_lines = 3, .legacy = &pins },
        &.{.{
            .rule_id = "tiger_file_length",
            .severity = .@"error",
            .slice = "const a = 1;",
            .message = "file has 4 lines, limit is 3",
        }},
    );
}

/// Files over `Config.max_lines` when the rule landed, at their size then.
pub const legacy_limits = [_]FileLimit{
    .{ .path = "src/aot.zig", .max_lines = 2117 },
    .{ .path = "src/aot_c_emit.zig", .max_lines = 2591 },
    .{ .path = "src/auto_symmetry.zig", .max_lines = 2322 },
    .{ .path = "src/bitpack_bfs.zig", .max_lines = 3678 },
    .{ .path = "src/bitpack_infer.zig", .max_lines = 10092 },
    .{ .path = "src/bitpack_ir.zig", .max_lines = 3619 },
    .{ .path = "src/btor2.zig", .max_lines = 6945 },
    .{ .path = "src/cache.zig", .max_lines = 3236 },
    .{ .path = "src/community.zig", .max_lines = 3201 },
    .{ .path = "src/conform.zig", .max_lines = 2450 },
    .{ .path = "src/dap.zig", .max_lines = 2900 },
    .{ .path = "src/disk_store.zig", .max_lines = 2990 },
    .{ .path = "src/eval.zig", .max_lines = 14758 },
    .{ .path = "src/fuzzer.zig", .max_lines = 3975 },
    .{ .path = "src/general_bfs.zig", .max_lines = 24134 },
    .{ .path = "src/general_ir.zig", .max_lines = 33989 },
    .{ .path = "src/gpu_dom_infer.zig", .max_lines = 2176 },
    .{ .path = "src/gpu_jit_a64.zig", .max_lines = 4965 },
    .{ .path = "src/gpu_jit_rt.zig", .max_lines = 2292 },
    .{ .path = "src/gpu_jit_x64.zig", .max_lines = 3643 },
    .{ .path = "src/gpu_lower.zig", .max_lines = 14060 },
    .{ .path = "src/gpu_metal.zig", .max_lines = 2366 },
    .{ .path = "src/gpu_msl.zig", .max_lines = 6600 },
    .{ .path = "src/gpu_sim.zig", .max_lines = 2362 },
    .{ .path = "src/itf.zig", .max_lines = 2066 },
    .{ .path = "src/jit_a64.zig", .max_lines = 6257 },
    .{ .path = "src/jit_x64.zig", .max_lines = 6884 },
    .{ .path = "src/liveness.zig", .max_lines = 5282 },
    .{ .path = "src/main.zig", .max_lines = 5078 },
    .{ .path = "src/mcp.zig", .max_lines = 2169 },
    .{ .path = "src/mutate.zig", .max_lines = 2874 },
    .{ .path = "src/packed_row.zig", .max_lines = 3350 },
    .{ .path = "src/parser.zig", .max_lines = 2733 },
    .{ .path = "src/pipeline.zig", .max_lines = 10671 },
    .{ .path = "src/por.zig", .max_lines = 2818 },
    .{ .path = "src/portfolio.zig", .max_lines = 2065 },
    .{ .path = "src/smt.zig", .max_lines = 3370 },
    .{ .path = "src/stdlib.zig", .max_lines = 4380 },
    .{ .path = "src/symbolic.zig", .max_lines = 15018 },
    .{ .path = "src/trace.zig", .max_lines = 3648 },
    .{ .path = "src/trace_viz.zig", .max_lines = 2336 },
    .{ .path = "src/typecheck.zig", .max_lines = 4330 },
    .{ .path = "src/value.zig", .max_lines = 9100 },
};

const std = @import("std");
const zlinter = @import("zlinter");
