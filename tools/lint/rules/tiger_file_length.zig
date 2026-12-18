//! TigerStyle modularity: no new file longer than `max_lines` (default 1000) lines.
//!
//! New/unpinned files get a soft split-budget warning above `warn_lines` (default 750)
//! and fail hard above `max_lines` (default 1000). Files that were already over
//! `max_lines` are pinned in `legacy_limits` at their exact shrunk line count:
//! - Growing a pinned file by even one line is an error.
//! - Touching a pinned monolith above `monolith_warn_lines` (default 2000) emits a
//!   non-blocking reminder to extract new/changed logic into a <= 1000-line sibling.
//! - Shrinking a pinned file to <= `max_lines` is an error until its stale pin is
//!   deleted from `legacy_limits`, keeping the ratchet strictly monotonic.
//!
//! Lines are counted like `wc -l`: newline characters, plus one for a final
//! line without a trailing newline. A pin applies to any path that ends in
//! the pinned repo-relative path on a `/` boundary.

/// A repo-relative file with its pinned legacy line ceiling.
pub const FileLimit = struct {
    path: []const u8,
    max_lines: u32,
};

/// Config for tiger_file_length rule.
pub const Config = struct {
    /// The severity for hard limit / ratchet breaches (off, warning, error).
    severity: zlinter.rules.LintProblemSeverity = .@"error",

    /// Inclusive hard maximum number of lines for new/unpinned files.
    max_lines: u32 = 1000,

    /// Soft split-budget warning threshold for unpinned files (0 disables).
    warn_lines: u32 = 750,

    /// Emit a non-blocking split reminder when a pinned file exceeds this size (0 disables).
    monolith_warn_lines: u32 = 2000,

    /// Ratchet pins for files that were already over `max_lines`.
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

const Diagnostic = struct {
    severity: zlinter.rules.LintProblemSeverity,
    message: []const u8,
};

fn evaluate(
    arena: std.mem.Allocator,
    config: Config,
    lines: u32,
    pin: ?FileLimit,
) !?Diagnostic {
    std.debug.assert(config.max_lines > 0);
    if (pin) |entry| {
        if (lines > entry.max_lines) {
            return .{
                .severity = config.severity,
                .message = try arena.print(
                    "file has {d} lines, legacy ratchet pins it at {d}: it may only shrink " ++
                        "(extract new logic into a <= {d}-line sibling module)",
                    .{ lines, entry.max_lines, config.max_lines },
                ),
            };
        }
        if (lines <= config.max_lines) {
            return .{
                .severity = config.severity,
                .message = try arena.print(
                    "file shrunk to {d} lines (<= {d}): remove its stale legacy pin from " ++
                        "tools/lint/rules/tiger_file_length.zig",
                    .{ lines, config.max_lines },
                ),
            };
        }
        if (config.monolith_warn_lines > 0 and lines > config.monolith_warn_lines) {
            return .{
                .severity = .warning,
                .message = try arena.print(
                    "legacy monolith has {d} lines (pinned at {d}, target <= {d}): " ++
                        "prefer extracting new/changed logic into a <= {d}-line sibling module",
                    .{ lines, entry.max_lines, config.max_lines, config.max_lines },
                ),
            };
        }
        return null;
    }
    if (lines > config.max_lines) {
        return .{
            .severity = config.severity,
            .message = try arena.print(
                "file has {d} lines, limit is {d}: split cohesive logic into <= {d}-line " ++
                    "sibling modules",
                .{ lines, config.max_lines, config.max_lines },
            ),
        };
    }
    if (config.warn_lines > 0 and config.warn_lines < config.max_lines and
        lines > config.warn_lines)
    {
        return .{
            .severity = .warning,
            .message = try arena.print(
                "file has {d} lines (split budget {d}, hard cap {d}): consider splitting a " ++
                    "sibling module before reaching {d}",
                .{ lines, config.warn_lines, config.max_lines, config.max_lines },
            ),
        };
    }
    return null;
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
    const arena = session.runtime.sessionArena();
    const diag = (try evaluate(arena, config, lines, pin)) orelse return null;
    std.debug.assert(source.len > 0 or pin != null);

    const end_offset: usize = if (source.len > 0) firstLineEnd(source) else 0;
    const problems = try arena.alloc(zlinter.results.LintProblem, 1);
    problems[0] = .{
        .rule_id = rule.rule_id,
        .severity = diag.severity,
        .start = .zero,
        .end = .{ .byte_offset = end_offset },
        .message = diag.message,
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
        Config{ .max_lines = 3, .warn_lines = 0 },
        &.{},
    );
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        "const a = 1;\n",
        .{},
        Config{ .max_lines = 3, .warn_lines = 2 },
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

test "valid: pinned file at or under its pin (below monolith_warn_lines)" {
    const pins = [_]FileLimit{.{ .path = "src/big.zig", .max_lines = 5 }};
    const options: zlinter.testing.TestRunOptions = .{ .filename = "src/big.zig" };
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        repeat("const a = 1;\n", 5),
        options,
        Config{ .max_lines = 2, .monolith_warn_lines = 10, .legacy = &pins },
        &.{},
    );
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        repeat("const a = 1;\n", 3),
        options,
        Config{ .max_lines = 2, .monolith_warn_lines = 10, .legacy = &pins },
        &.{},
    );
}

test "warning: unpinned file over soft split budget" {
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        repeat("const a = 1;\n", 4),
        .{},
        Config{ .max_lines = 5, .warn_lines = 3 },
        &.{.{
            .rule_id = "tiger_file_length",
            .severity = .warning,
            .slice = "const a = 1;",
            .message = "file has 4 lines (split budget 3, hard cap 5): consider splitting a " ++
                "sibling module before reaching 5",
        }},
    );
}

test "warning: pinned legacy monolith emits split reminder" {
    const pins = [_]FileLimit{.{ .path = "src/huge.zig", .max_lines = 10 }};
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        repeat("const a = 1;\n", 8),
        .{ .filename = "src/huge.zig" },
        Config{ .max_lines = 3, .monolith_warn_lines = 5, .legacy = &pins },
        &.{.{
            .rule_id = "tiger_file_length",
            .severity = .warning,
            .slice = "const a = 1;",
            .message = "legacy monolith has 8 lines (pinned at 10, target <= 3): " ++
                "prefer extracting new/changed logic into a <= 3-line sibling module",
        }},
    );
}

test "invalid: over the default ceiling" {
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        repeat("const a = 1;\n", 4),
        .{},
        Config{ .max_lines = 3, .warn_lines = 0 },
        &.{.{
            .rule_id = "tiger_file_length",
            .severity = .@"error",
            .slice = "const a = 1;",
            .message = "file has 4 lines, limit is 3: split cohesive logic into <= 3-line " ++
                "sibling modules",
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
            .message = "file has 6 lines, legacy ratchet pins it at 5: it may only shrink " ++
                "(extract new logic into a <= 2-line sibling module)",
        }},
    );
}

test "invalid: stale pin when pinned file shrinks to or below max_lines" {
    const pins = [_]FileLimit{.{ .path = "src/shrunk.zig", .max_lines = 10 }};
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        repeat("const a = 1;\n", 3),
        .{ .filename = "src/shrunk.zig" },
        Config{ .max_lines = 3, .legacy = &pins },
        &.{.{
            .rule_id = "tiger_file_length",
            .severity = .@"error",
            .slice = "const a = 1;",
            .message = "file shrunk to 3 lines (<= 3): remove its stale legacy pin from " ++
                "tools/lint/rules/tiger_file_length.zig",
        }},
    );
}

test "invalid: a pin does not cover a differently named file" {
    const pins = [_]FileLimit{.{ .path = "src/big.zig", .max_lines = 50 }};
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        repeat("const a = 1;\n", 4),
        .{ .filename = "src/other.zig" },
        Config{ .max_lines = 3, .warn_lines = 0, .legacy = &pins },
        &.{.{
            .rule_id = "tiger_file_length",
            .severity = .@"error",
            .slice = "const a = 1;",
            .message = "file has 4 lines, limit is 3: split cohesive logic into <= 3-line " ++
                "sibling modules",
        }},
    );
}

test "valid: legacy_limits table is strictly sorted and above default max_lines" {
    const default_cfg = Config{};
    try std.testing.expect(default_cfg.warn_lines < default_cfg.max_lines);
    for (legacy_limits, 0..) |entry, idx| {
        try std.testing.expect(entry.max_lines > default_cfg.max_lines);
        if (idx > 0) {
            try std.testing.expect(std.mem.lessThan(u8, legacy_limits[idx - 1].path, entry.path));
        }
    }
}

/// Files already over `Config.max_lines` (1000), pinned at their exact current size.
pub const legacy_limits = [_]FileLimit{
    .{ .path = "src/a64_asm.zig", .max_lines = 1054 },
    .{ .path = "src/aot.zig", .max_lines = 1488 },
    .{ .path = "src/api.zig", .max_lines = 1382 },
    .{ .path = "src/auto_symmetry.zig", .max_lines = 2322 },
    .{ .path = "src/btor2.zig", .max_lines = 6860 },
    .{ .path = "src/c_api.zig", .max_lines = 1352 },
    .{ .path = "src/cache.zig", .max_lines = 3194 },
    .{ .path = "src/cbor.zig", .max_lines = 1007 },
    .{ .path = "src/community.zig", .max_lines = 3201 },
    .{ .path = "src/conform.zig", .max_lines = 2450 },
    .{ .path = "src/dap.zig", .max_lines = 2824 },
    .{ .path = "src/disk_store.zig", .max_lines = 2990 },
    .{ .path = "src/error_codes.zig", .max_lines = 1343 },
    .{ .path = "src/eval.zig", .max_lines = 14755 },
    .{ .path = "src/fuzzer.zig", .max_lines = 3971 },
    .{ .path = "src/general_bfs.zig", .max_lines = 24075 },
    .{ .path = "src/general_ir.zig", .max_lines = 33787 },
    .{ .path = "src/gpu_dom_infer.zig", .max_lines = 2173 },
    .{ .path = "src/gpu_host_rt.zig", .max_lines = 1090 },
    .{ .path = "src/gpu_ir.zig", .max_lines = 1037 },
    .{ .path = "src/gpu_jit_a64.zig", .max_lines = 4529 },
    .{ .path = "src/gpu_jit_common.zig", .max_lines = 1354 },
    .{ .path = "src/gpu_jit_rt.zig", .max_lines = 2206 },
    .{ .path = "src/gpu_jit_x64.zig", .max_lines = 3299 },
    .{ .path = "src/gpu_lower.zig", .max_lines = 13748 },
    .{ .path = "src/gpu_lower_rules.zig", .max_lines = 1974 },
    .{ .path = "src/gpu_metal.zig", .max_lines = 2366 },
    .{ .path = "src/gpu_msl.zig", .max_lines = 6587 },
    .{ .path = "src/gpu_sim.zig", .max_lines = 2136 },
    .{ .path = "src/itf.zig", .max_lines = 2066 },
    .{ .path = "src/jit_a64.zig", .max_lines = 5517 },
    .{ .path = "src/jit_common.zig", .max_lines = 1591 },
    .{ .path = "src/jit_rt.zig", .max_lines = 1443 },
    .{ .path = "src/jit_x64.zig", .max_lines = 6230 },
    .{ .path = "src/liveness.zig", .max_lines = 5266 },
    .{ .path = "src/lsp_analyze.zig", .max_lines = 1456 },
    .{ .path = "src/lsp_features.zig", .max_lines = 1396 },
    .{ .path = "src/main.zig", .max_lines = 4794 },
    .{ .path = "src/mcp.zig", .max_lines = 2107 },
    .{ .path = "src/module_loader.zig", .max_lines = 1051 },
    .{ .path = "src/mutate.zig", .max_lines = 2874 },
    .{ .path = "src/packed_row.zig", .max_lines = 3320 },
    .{ .path = "src/parser.zig", .max_lines = 2733 },
    .{ .path = "src/pipeline.zig", .max_lines = 10120 },
    .{ .path = "src/por.zig", .max_lines = 2818 },
    .{ .path = "src/portfolio.zig", .max_lines = 2044 },
    .{ .path = "src/simulate.zig", .max_lines = 1396 },
    .{ .path = "src/smt.zig", .max_lines = 3366 },
    .{ .path = "src/stdlib.zig", .max_lines = 4380 },
    .{ .path = "src/suite.zig", .max_lines = 1856 },
    .{ .path = "src/symbolic.zig", .max_lines = 14903 },
    .{ .path = "src/trace.zig", .max_lines = 3648 },
    .{ .path = "src/trace_viz.zig", .max_lines = 2308 },
    .{ .path = "src/typecheck.zig", .max_lines = 4325 },
    .{ .path = "src/unicode_norm.zig", .max_lines = 1554 },
    .{ .path = "src/vacuity.zig", .max_lines = 1745 },
    .{ .path = "src/value.zig", .max_lines = 9071 },
};

const std = @import("std");
const zlinter = @import("zlinter");
