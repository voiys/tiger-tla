//! Command-line parsing and repo-root discovery for tiger-lint.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

pub const usage =
    \\usage: tiger-lint --mode MODE [options]
    \\  --mode precommit (--staged | --files FILE ...)   fast, scoped to changed files
    \\  --mode sweep                                     whole-repo report
    \\  --mode self-test                                 prove the tooling still works
    \\  --mode jscpd-ratchet (precommit | sweep | --update-baseline)
    \\        [--files FILE ...] [--baseline PATH] [--root DIR] [--json-out PATH]
    \\  --mode ensure-zwanzig [-- ZWANZIG_ARGS ...]      print / run the pinned zwanzig
    \\  --mode zigmax                                    whole-repo non-Zig language policy
    \\
;

const root_marker = "tools/lint/build.zig";
const root_env = "TIGER_LINT_ROOT";

const Mode = enum { precommit, sweep, self_test, jscpd_ratchet, ensure_zwanzig, zigmax };
const JscpdAction = enum { precommit, sweep, update_baseline };

pub const JscpdOpts = struct {
    action: JscpdAction = .sweep,
    files: ?[]const []const u8 = null,
    baseline: ?[]const u8 = null,
    root: ?[]const u8 = null,
    json_out: ?[]const u8 = null,
};

pub const Cli = struct {
    mode: Mode,
    staged: bool = false,
    files: []const []const u8 = &.{},
    jscpd: JscpdOpts = .{},
    passthrough: ?[]const []const u8 = null,
};

const ParseError = error{ Usage, OutOfMemory };

const Raw = struct {
    mode: ?[]const u8 = null,
    staged: bool = false,
    files: ?[]const []const u8 = null,
    words: std.ArrayList([]const u8) = .empty,
    update_baseline: bool = false,
    baseline: ?[]const u8 = null,
    root: ?[]const u8 = null,
    json_out: ?[]const u8 = null,
    passthrough: ?[]const []const u8 = null,
};

fn usageErr(why: *[]const u8, msg: []const u8) ParseError {
    why.* = msg;
    return error.Usage;
}

fn takeValue(argv: []const []const u8, i: *usize, why: *[]const u8) ParseError![]const u8 {
    assert(i.* < argv.len);
    if (i.* + 1 >= argv.len) return usageErr(why, "option is missing its value");
    i.* += 1;
    if (argv[i.*].len == 0) return usageErr(why, "option value must not be empty");
    return argv[i.*];
}

/// Tokens after `--files` up to the next option (argparse `nargs="*"`).
fn takeList(argv: []const []const u8, i: *usize) []const []const u8 {
    assert(i.* < argv.len);
    const start = i.* + 1;
    var end = start;
    while (end < argv.len and !std.mem.startsWith(u8, argv[end], "--")) end += 1;
    i.* = end - 1;
    return argv[start..end];
}

fn collect(a: Allocator, argv: []const []const u8, why: *[]const u8) ParseError!Raw {
    assert(why.*.len == 0);
    var raw: Raw = .{};
    var i: usize = 0;
    while (i < argv.len) : (i += 1) {
        const arg = argv[i];
        if (std.mem.eql(u8, arg, "--")) {
            raw.passthrough = argv[i + 1 ..];
            break;
        } else if (std.mem.eql(u8, arg, "--mode")) {
            raw.mode = try takeValue(argv, &i, why);
        } else if (std.mem.eql(u8, arg, "--staged")) {
            raw.staged = true;
        } else if (std.mem.eql(u8, arg, "--files")) {
            raw.files = takeList(argv, &i);
        } else if (std.mem.eql(u8, arg, "--update-baseline")) {
            raw.update_baseline = true;
        } else if (std.mem.eql(u8, arg, "--baseline")) {
            raw.baseline = try takeValue(argv, &i, why);
        } else if (std.mem.eql(u8, arg, "--root")) {
            raw.root = try takeValue(argv, &i, why);
        } else if (std.mem.eql(u8, arg, "--json-out")) {
            raw.json_out = try takeValue(argv, &i, why);
        } else if (!std.mem.startsWith(u8, arg, "--")) {
            try raw.words.append(a, arg);
        } else {
            return usageErr(why, "unrecognized arguments");
        }
    }
    return raw;
}

fn parseMode(text: []const u8) ?Mode {
    const names = [_]struct { text: []const u8, mode: Mode }{
        .{ .text = "precommit", .mode = .precommit },
        .{ .text = "sweep", .mode = .sweep },
        .{ .text = "self-test", .mode = .self_test },
        .{ .text = "jscpd-ratchet", .mode = .jscpd_ratchet },
        .{ .text = "ensure-zwanzig", .mode = .ensure_zwanzig },
        .{ .text = "zigmax", .mode = .zigmax },
    };
    for (names) |n| {
        if (std.mem.eql(u8, n.text, text)) return n.mode;
    }
    return null;
}

fn jscpdOpts(raw: Raw, why: *[]const u8) ParseError!JscpdOpts {
    assert(why.*.len == 0);
    var opts: JscpdOpts = .{
        .files = raw.files,
        .baseline = raw.baseline,
        .root = raw.root,
        .json_out = raw.json_out,
    };
    const word: ?[]const u8 = if (raw.words.items.len == 1) raw.words.items[0] else null;
    const have_action = word != null;
    const exact_one = if (raw.update_baseline) !have_action else have_action;
    if (!exact_one or raw.words.items.len > 1) {
        return usageErr(why, "pass exactly one of precommit, sweep or --update-baseline");
    }
    opts.action = if (raw.update_baseline) .update_baseline else blk: {
        if (std.mem.eql(u8, word.?, "precommit")) break :blk .precommit;
        if (std.mem.eql(u8, word.?, "sweep")) break :blk .sweep;
        return usageErr(why, "jscpd-ratchet action must be precommit or sweep");
    };
    if (opts.files != null and opts.action != .precommit) {
        return usageErr(why, "--files is only valid with the precommit action");
    }
    if (opts.json_out != null and opts.action != .sweep) {
        return usageErr(why, "--json-out is only valid with the sweep action");
    }
    return opts;
}

/// Parse argv (without the program name). `why` receives a human message on `Usage`.
pub fn parse(a: Allocator, argv: []const []const u8, why: *[]const u8) ParseError!Cli {
    why.* = "";
    const raw = try collect(a, argv, why);
    const mode_text = raw.mode orelse return usageErr(why, "--mode is required");
    const mode = parseMode(mode_text) orelse return usageErr(why, "unknown --mode");
    const scoped = raw.staged or raw.files != null;
    if (mode == .jscpd_ratchet) {
        return .{ .mode = mode, .jscpd = try jscpdOpts(raw, why) };
    }
    if (mode != .precommit and scoped) {
        return usageErr(why, "--staged/--files only apply to --mode precommit");
    }
    if (raw.staged and raw.files != null) {
        return usageErr(why, "--staged and --files are exclusive");
    }
    if (mode == .precommit and !scoped) {
        return usageErr(why, "--mode precommit needs --staged or --files");
    }
    if (mode != .ensure_zwanzig and raw.passthrough != null) {
        return usageErr(why, "unrecognized arguments");
    }
    return .{
        .mode = mode,
        .staged = raw.staged,
        .files = raw.files orelse &.{},
        .passthrough = raw.passthrough,
    };
}

/// `p` when absolute, the repo root for `.`, else `<root>/<p>`.
pub fn resolveAgainst(
    a: Allocator,
    root: []const u8,
    p: []const u8,
) error{ Usage, OutOfMemory }![]const u8 {
    assert(root.len > 0);
    if (p.len == 0) return error.Usage;
    if (std.fs.path.isAbsolute(p)) return p;
    if (std.mem.eql(u8, p, ".")) return root;
    return std.fs.path.join(a, &.{ root, p });
}

/// Repo root: `$TIGER_LINT_ROOT`, else the nearest ancestor of the cwd holding the marker.
pub fn findRoot(a: Allocator, io: std.Io, environ: *const std.process.Environ.Map) ![]const u8 {
    if (environ.get(root_env)) |forced| {
        if (!std.fs.path.isAbsolute(forced)) return error.RootNotAbsolute;
        const trimmed = std.mem.trimEnd(u8, forced, "/");
        if (trimmed.len == 0) return error.RootNotFound;
        return trimmed;
    }
    var dir: []const u8 = try std.process.currentPathAlloc(io, a);
    var depth: usize = 0;
    while (depth < 256) : (depth += 1) {
        const probe = try std.fs.path.join(a, &.{ dir, root_marker });
        const found = std.Io.Dir.cwd().statFile(io, probe, .{});
        if (found) |_| return dir else |err| switch (err) {
            error.FileNotFound, error.NotDir => {},
            else => return err,
        }
        dir = std.fs.path.dirname(dir) orelse return error.RootNotFound;
    }
    return error.RootNotFound;
}

fn expectUsage(argv: []const []const u8, why_has: []const u8) !void {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var why: []const u8 = "";
    try std.testing.expectError(error.Usage, parse(arena.allocator(), argv, &why));
    try std.testing.expect(std.mem.indexOf(u8, why, why_has) != null);
}

test "precommit takes staged or an explicit file list" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var why: []const u8 = "";
    const staged = try parse(arena.allocator(), &.{ "--mode", "precommit", "--staged" }, &why);
    try std.testing.expect(staged.staged and staged.mode == .precommit);
    const listed = [_][]const u8{ "--files", "a.zig", "src/b.zig", "--mode", "precommit" };
    const files = try parse(arena.allocator(), &listed, &why);
    try std.testing.expectEqual(@as(usize, 2), files.files.len);
    const none = try parse(arena.allocator(), &.{ "--mode", "precommit", "--files" }, &why);
    try std.testing.expectEqual(@as(usize, 0), none.files.len);
}

test "argument errors name the offending combination" {
    try expectUsage(&.{}, "--mode is required");
    try expectUsage(&.{ "--mode", "precommit" }, "needs --staged or --files");
    try expectUsage(&.{ "--mode", "sweep", "--staged" }, "only apply to --mode precommit");
    try expectUsage(&.{ "--mode", "nope" }, "unknown --mode");
    try expectUsage(&.{ "--mode", "precommit", "--staged", "--files", "x" }, "exclusive");
    try expectUsage(&.{ "--mode", "sweep", "--bogus" }, "unrecognized");
    try expectUsage(&.{ "--mode", "" }, "must not be empty");
    try expectUsage(&.{ "--mode", "zigmax", "--staged" }, "only apply to --mode precommit");
    try expectUsage(&.{ "--mode", "zigmax", "--files", "a.py" }, "only apply to --mode precommit");
}

test "zigmax mode takes no scope and no passthrough" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var why: []const u8 = "";
    const c = try parse(arena.allocator(), &.{ "--mode", "zigmax" }, &why);
    try std.testing.expect(c.mode == .zigmax and !c.staged and c.files.len == 0);
    try expectUsage(&.{ "--mode", "zigmax", "--", "x" }, "unrecognized");
}

test "jscpd-ratchet needs exactly one action and validates option scope" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var why: []const u8 = "";
    const pre_args = [_][]const u8{
        "--mode", "jscpd-ratchet", "precommit", "--files", "src/a.zig",
    };
    const pre = try parse(arena.allocator(), &pre_args, &why);
    try std.testing.expect(pre.jscpd.action == .precommit and pre.jscpd.files.?.len == 1);
    const upd_args = [_][]const u8{ "--mode", "jscpd-ratchet", "--update-baseline" };
    const upd = try parse(arena.allocator(), &upd_args, &why);
    try std.testing.expect(upd.jscpd.action == .update_baseline);
    try expectUsage(&.{ "--mode", "jscpd-ratchet" }, "exactly one");
    const bad_files = [_][]const u8{ "--mode", "jscpd-ratchet", "sweep", "--files", "x" };
    try expectUsage(&bad_files, "--files is only valid");
    const bad_json = [_][]const u8{ "--mode", "jscpd-ratchet", "precommit", "--json-out", "x" };
    try expectUsage(&bad_json, "--json-out is only valid");
}

test "ensure-zwanzig keeps passthrough arguments verbatim" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var why: []const u8 = "";
    const pass = [_][]const u8{ "--mode", "ensure-zwanzig", "--", "--help", "x.zig" };
    const c = try parse(arena.allocator(), &pass, &why);
    try std.testing.expectEqual(@as(usize, 2), c.passthrough.?.len);
    const bare = try parse(arena.allocator(), &.{ "--mode", "ensure-zwanzig" }, &why);
    try std.testing.expect(bare.passthrough == null);
}

test "resolveAgainst keeps absolute paths and maps dot to the root" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try std.testing.expectEqualStrings("/r", try resolveAgainst(a, "/r", "."));
    try std.testing.expectEqualStrings("/x/y", try resolveAgainst(a, "/r", "/x/y"));
    try std.testing.expectEqualStrings("/r/t/b.json", try resolveAgainst(a, "/r", "t/b.json"));
    try std.testing.expectError(error.Usage, resolveAgainst(a, "/r", ""));
}
