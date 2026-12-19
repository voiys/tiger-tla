//! Shared helpers and the fake engine used by the CLI unit tests.

const std = @import("std");
const assert = std.debug.assert;
const tiger_tla = @import("tiger_tla_internal");
const types = tiger_tla.types;

const testing = std.testing;
const cli_env = @import("cli_env.zig");
const cli_opts = @import("cli_opts.zig");
const cli_parse = @import("cli_parse.zig");
const cli_report = @import("cli_report.zig");

const EngineError = cli_env.EngineError;
const EngineRequest = cli_env.EngineRequest;
const EngineRunner = cli_env.EngineRunner;
const CliOptions = cli_opts.CliOptions;
const Diagnostic = cli_opts.Diagnostic;
const ParseError = cli_opts.ParseError;
const parse_command_line = cli_parse.parse_command_line;
const write_report = cli_report.write_report;

pub fn has(haystack: []const u8, needle: []const u8) bool {
    assert(needle.len > 0);
    assert(haystack.len < std.math.maxInt(u32));
    return std.mem.indexOf(u8, haystack, needle) != null;
}

pub fn parse_ok(argv: []const []const u8) !CliOptions {
    var diag: Diagnostic = .{};
    const opts = try parse_command_line("ttla", argv, 8, &diag);
    assert(opts.workers >= 1);
    assert(diag.arg.len == 0);
    return opts;
}

pub fn parse_fails(argv: []const []const u8, expected: ParseError) !Diagnostic {
    var diag: Diagnostic = .{};
    try testing.expectError(expected, parse_command_line("ttla", argv, 8, &diag));
    assert(argv.len < 64);
    return diag;
}

pub fn render_report(gpa: std.mem.Allocator, res: *const types.CheckResult, tool: bool) ![]u8 {
    var aw: std.Io.Writer.Allocating = .init(gpa);
    errdefer aw.deinit();
    try write_report(.{ .w = &aw.writer, .tool = tool }, res, "2026-12-01 10:00:00");
    assert(aw.written().len > 0);
    var list = aw.toArrayList();
    return list.toOwnedSlice(gpa);
}

pub const FakeEngine = struct {
    result: types.CheckResult,

    pub fn runner(self: *FakeEngine) EngineRunner {
        assert(self.result.violated_name == null);
        assert(self.result.distinct <= self.result.generated or self.result.generated == 0);
        return .{ .ctx = self, .run_fn = run };
    }

    fn run(
        ctx: ?*anyopaque,
        gpa: std.mem.Allocator,
        request: *const EngineRequest,
        out: *types.CheckResult,
    ) EngineError!void {
        const self: *FakeEngine = @ptrCast(@alignCast(ctx.?));
        assert(std.mem.endsWith(u8, request.spec_path, ".tla"));
        assert(std.mem.endsWith(u8, request.config_path, ".cfg"));
        out.* = self.result;
        out.violated_name = try gpa.dupe(u8, "Inv");
    }
};
