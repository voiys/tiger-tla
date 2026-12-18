//! Pinned zwanzig binary (SHA256-verified download into `.zig-cache/tools`) and the
//! zwanzig precommit / sweep tool runners.
//!
//! Every failure is loud: unsupported platform, network error, checksum mismatch (the bad
//! download is deleted), unsafe archive member, or a missing binary.

const std = @import("std");
const builtin = @import("builtin");
const proc = @import("proc.zig");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const Job = proc.Job;
const Dir = std.Io.Dir;

pub const version = "v0.18.0";
const zig_frontend = "0.17.1";
const base_url = "https://github.com/forketyfork/zwanzig/releases/download/" ++ version;
const download_timeout_s: i64 = 600;
const err_prefix = "ensure_zwanzig: ERROR: ";
const archive_prefix = "zwanzig-" ++ version ++ "-zig-" ++ zig_frontend ++ "-";

const Artifact = struct {
    archive: []const u8,
    sha256: []const u8,
};

/// Pinned artifact for a platform; null when none is published.
fn artifactFor(os: std.Target.Os.Tag, arch: std.Target.Cpu.Arch) ?Artifact {
    if (os == .macos and arch == .aarch64) return .{
        .archive = archive_prefix ++ "macos-aarch64.tar.gz",
        .sha256 = "6fb483159a55e26619da4e5a81a7fabbd5f143110b3cd649cbcb8b247ffc4d86",
    };
    if (os == .linux and arch == .x86_64) return .{
        .archive = archive_prefix ++ "linux-x86_64.tar.gz",
        .sha256 = "9870cd569e3380651c87e5107cc2dd7f341bf12eca8fcd155ef4cea94fc119f7",
    };
    if (os == .windows and arch == .x86_64) return .{
        .archive = archive_prefix ++ "windows-x86_64.zip",
        .sha256 = "ee598cf97e28a52254e36a2e137d6a27b7ed024fe52e44fe9097ab047aec5216",
    };
    return null;
}

fn binaryName() []const u8 {
    return if (builtin.os.tag == .windows) "zwanzig.exe" else "zwanzig";
}

fn die(job: *Job, comptime fmt: []const u8, args: anytype) error{ ToolFailure, OutOfMemory } {
    return job.fail(err_prefix ++ fmt, args);
}

fn sha256Hex(a: Allocator, bytes: []const u8) ![]const u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update(bytes);
    var digest: [32]u8 = undefined;
    h.final(&digest);
    const hex = std.fmt.bytesToHex(digest, .lower);
    return a.dupe(u8, &hex);
}

/// True for archive member names that could escape the destination directory.
fn memberUnsafe(name: []const u8) bool {
    if (name.len == 0) return true;
    if (name[0] == '/' or name[0] == '\\') return true;
    var parts = std.mem.tokenizeAny(u8, name, "/\\");
    var first = true;
    while (parts.next()) |part| {
        if (std.mem.eql(u8, part, "..")) return true;
        if (first and std.mem.indexOfScalar(u8, part, ':') != null) return true;
        first = false;
    }
    return false;
}

/// Reject unsafe member names and anything that is not a regular file or directory.
fn checkArchive(job: *Job, archive: []const u8) !void {
    assert(std.fs.path.isAbsolute(archive));
    const a = job.alloc();
    const names = try proc.run(job, &.{ "tar", "-tf", archive }, .{ .timeout_s = proc.t_med });
    const verbose = try proc.run(job, &.{ "tar", "-tvf", archive }, .{ .timeout_s = proc.t_med });
    if (names.code != 0 or verbose.code != 0) {
        return die(job, "cannot list archive {s}: {s}", .{ archive, try verbose.combined(a) });
    }
    var name_it = std.mem.tokenizeScalar(u8, names.stdout, '\n');
    var kind_it = std.mem.tokenizeScalar(u8, verbose.stdout, '\n');
    while (name_it.next()) |raw_name| {
        const raw_kind = kind_it.next() orelse
            return die(job, "archive listing mismatch for {s}", .{archive});
        const name = std.mem.trimEnd(u8, raw_name, "\r");
        const kind_line = std.mem.trimEnd(u8, raw_kind, "\r");
        if (memberUnsafe(name)) return die(job, "unsafe archive member path: '{s}'", .{name});
        if (kind_line.len == 0 or (kind_line[0] != '-' and kind_line[0] != 'd')) {
            return die(job, "unsupported archive member type for '{s}'", .{name});
        }
    }
    if (kind_it.next() != null) return die(job, "archive listing mismatch for {s}", .{archive});
}

/// The unpacked binary: at the archive root or exactly one directory down.
fn locateBinary(job: *Job, root: []const u8) ![]const u8 {
    assert(std.fs.path.isAbsolute(root));
    const a = job.alloc();
    const name = binaryName();
    const direct = try std.fs.path.join(a, &.{ root, name });
    if (try proc.isFile(job, direct)) return direct;
    var dir = try Dir.cwd().openDir(job.ctx.io, root, .{ .iterate = true });
    defer dir.close(job.ctx.io);
    var found: ?[]const u8 = null;
    var count: usize = 0;
    var it = dir.iterate();
    while (try it.next(job.ctx.io)) |entry| {
        if (entry.kind != .directory) continue;
        const nested = try std.fs.path.join(a, &.{ root, entry.name, name });
        if (!try proc.isFile(job, nested)) continue;
        found = nested;
        count += 1;
    }
    if (count == 1) return found.?;
    return die(job, "archive did not contain exactly one {s} (looked in {s})", .{ name, root });
}

/// Add the execute bits to `path` (no-op where the platform has none).
fn makeExecutable(job: *Job, path: []const u8) !void {
    assert(std.fs.path.isAbsolute(path));
    const Perm = std.Io.File.Permissions;
    if (comptime !Perm.has_executable_bit) return;
    const st = try Dir.cwd().statFile(job.ctx.io, path, .{});
    const mode = st.permissions.toMode() | 0o111;
    try Dir.cwd().setFilePermissions(job.ctx.io, path, Perm.fromMode(mode), .{});
}

fn download(job: *Job, url: []const u8, dest: []const u8) !void {
    assert(std.mem.startsWith(u8, url, "https://"));
    const argv = [_][]const u8{
        "curl",       "-fsSL", "--proto", "=https", "--proto-redir", "=https",
        "--max-time", "600",   "-o",      dest,     url,
    };
    const r = try proc.run(job, &argv, .{ .timeout_s = download_timeout_s + 60 });
    if (r.code != 0) {
        return die(job, "download failed for {s}: {s}", .{ url, try r.combined(job.alloc()) });
    }
}

fn cacheDir(job: *Job) ![]const u8 {
    const rel = ".zig-cache/tools/zwanzig-" ++ version;
    return std.fs.path.join(job.alloc(), &.{ job.ctx.root, rel });
}

/// Download, verify and unpack the pinned archive into the cache directory.
fn install(job: *Job) !void {
    const art = artifactFor(builtin.os.tag, builtin.cpu.arch) orelse return die(
        job,
        "no pinned zwanzig " ++ version ++ " artifact for platform ({s}, {s})",
        .{ @tagName(builtin.os.tag), @tagName(builtin.cpu.arch) },
    );
    const a = job.alloc();
    const cache = try cacheDir(job);
    const parent = std.fs.path.dirname(cache).?;
    try proc.makePath(job, parent);
    const work = try proc.makeTempIn(job, parent, "zwanzig-" ++ version ++ "-");
    defer proc.removeTree(job, work);
    const archive = try std.fs.path.join(a, &.{ work, art.archive });
    const url = try std.fmt.allocPrint(a, "{s}/{s}", .{ base_url, art.archive });
    try proc.logErr(job, "ensure_zwanzig: downloading {s}\n", .{url});
    try download(job, url, archive);
    const actual = try sha256Hex(a, try proc.readFile(job, archive));
    if (!std.mem.eql(u8, actual, art.sha256)) {
        try Dir.cwd().deleteFile(job.ctx.io, archive);
        return die(
            job,
            "SHA256 mismatch for {s}: expected {s}, got {s} (download deleted)",
            .{ art.archive, art.sha256, actual },
        );
    }
    try checkArchive(job, archive);
    const staged = try std.fs.path.join(a, &.{ work, "extracted" });
    try proc.makePath(job, staged);
    const untar = try proc.run(job, &.{ "tar", "-xf", archive, "-C", staged }, .{});
    if (untar.code != 0) return die(job, "extract failed: {s}", .{try untar.combined(a)});
    const binary = try locateBinary(job, staged);
    try makeExecutable(job, binary);
    try publish(job, std.fs.path.dirname(binary).?, cache);
}

/// Atomic publish: rename the directory containing the binary into the cache location.
fn publish(job: *Job, publish_dir: []const u8, cache: []const u8) !void {
    const a = job.alloc();
    const cached_bin = try std.fs.path.join(a, &.{ cache, binaryName() });
    const cache_exists = (try proc.fileKind(job, cache)) != null;
    const cache_complete = try proc.isFile(job, cached_bin);
    if (cache_exists and !cache_complete) {
        Dir.cwd().deleteTree(job.ctx.io, cache) catch |err| {
            return die(job, "cannot clear stale cache {s}: {s}", .{ cache, @errorName(err) });
        };
    }
    Dir.rename(Dir.cwd(), publish_dir, Dir.cwd(), cache, job.ctx.io) catch |err| {
        if (try proc.isFile(job, cached_bin)) return;
        const why = @errorName(err);
        return die(job, "failed to publish {s} -> {s}: {s}", .{ publish_dir, cache, why });
    };
}

/// Absolute path of the pinned zwanzig binary, installing it on first use.
pub fn resolve(job: *Job) ![]const u8 {
    const binary = try std.fs.path.join(job.alloc(), &.{ try cacheDir(job), binaryName() });
    if (!try proc.isFile(job, binary)) try install(job);
    if (!try proc.isFile(job, binary)) {
        return die(job, "install finished but {s} is missing", .{binary});
    }
    Dir.cwd().access(job.ctx.io, binary, .{ .execute = true }) catch {
        try makeExecutable(job, binary);
    };
    return binary;
}

// ---------------------------------------------------------------------------
// tool runners
// ---------------------------------------------------------------------------

fn dropInfoLines(a: Allocator, text: []const u8) ![]const u8 {
    var kept: std.ArrayList([]const u8) = .empty;
    var it = std.mem.splitScalar(u8, text, '\n');
    while (it.next()) |line| {
        if (!std.mem.startsWith(u8, line, "info(")) try kept.append(a, line);
    }
    return std.mem.join(a, "\n", kept.items);
}

/// Precommit lane. More than one partial file would make the cross-file `unused-decl`
/// flag exports used by unstaged files, so it is dropped; `--config` is never mixed with
/// `--skip` (that re-enables disabled rules in v0.18.0), explicit `--do` flags are used.
pub fn precommit(job: *Job, files: []const []const u8, work_root: []const u8) !bool {
    assert(files.len > 0);
    const a = job.alloc();
    const cfg_path = try proc.resolveCfg(job, work_root, ".zwanzig.precommit.json");
    var cmd: std.ArrayList([]const u8) = .empty;
    try cmd.append(a, try resolve(job));
    if (files.len > 1) {
        var rules: usize = 0;
        for (try proc.enabledRules(job, cfg_path)) |rule| {
            if (std.mem.eql(u8, rule, "unused-decl")) continue;
            try cmd.appendSlice(a, &.{ "--do", rule });
            rules += 1;
        }
        if (rules == 0) return job.fail("{s} has no multi-file enabled_rules", .{cfg_path});
    } else {
        try cmd.appendSlice(a, &.{ "--config", cfg_path });
    }
    try cmd.appendSlice(a, files);
    const r = try proc.run(job, cmd.items, .{ .cwd = work_root, .timeout_s = proc.t_short });
    try job.out.appendSlice(a, try dropInfoLines(a, try r.combined(a)));
    return r.code == 0;
}

fn zigFilesIn(job: *Job, rel_dir: []const u8) ![]const []const u8 {
    const a = job.alloc();
    var out: std.ArrayList([]const u8) = .empty;
    var dir = Dir.cwd().openDir(job.ctx.io, rel_dir, .{ .iterate = true }) catch |e| switch (e) {
        error.FileNotFound => return out.items,
        else => return e,
    };
    defer dir.close(job.ctx.io);
    var it = dir.iterate();
    while (try it.next(job.ctx.io)) |entry| {
        if (entry.kind != .file or !std.mem.endsWith(u8, entry.name, ".zig")) continue;
        try out.append(a, try std.fs.path.join(a, &.{ rel_dir, entry.name }));
    }
    std.mem.sort([]const u8, out.items, {}, pathLess);
    return out.items;
}

fn pathLess(_: void, lhs: []const u8, rhs: []const u8) bool {
    return std.mem.order(u8, lhs, rhs) == .lt;
}

/// Sweep lane: full-repo run with `.zwanzig.json`, summarised per (rule, severity).
pub fn sweep(job: *Job) !bool {
    assert(job.out.items.len == 0);
    const a = job.alloc();
    var cmd: std.ArrayList([]const u8) = .empty;
    try cmd.appendSlice(a, &.{ try resolve(job), "--config", ".zwanzig.json" });
    try cmd.appendSlice(a, &.{ "--format", "json", "src", "build.zig" });
    const root_tools = try std.fs.path.join(a, &.{ job.ctx.root, "tools" });
    for (try zigFilesIn(job, root_tools)) |abs| try cmd.append(a, abs[job.ctx.root.len + 1 ..]);
    const r = try proc.run(job, cmd.items, .{ .cwd = job.ctx.root, .timeout_s = proc.t_long });
    if (r.code != 0 and r.code != 1) {
        return job.fail("zwanzig exited {d}:\n{s}", .{ r.code, try r.combined(a) });
    }
    const doc = try proc.parseJsonBlob(job, r.stdout, "zwanzig", r.stderr);
    const diags = proc.objGet(doc, "diagnostics");
    if (diags == null or diags.? != .array) {
        return job.fail("zwanzig JSON has no 'diagnostics' list", .{});
    }
    var tally: proc.Tally = .{};
    for (diags.?.array.items) |d| {
        const rule = try proc.jsonText(a, proc.objGet(d, "rule"));
        try tally.add(a, rule, try proc.jsonText(a, proc.objGet(d, "severity")));
    }
    tally.sortDesc();
    try job.say("{d} diagnostic(s)", .{diags.?.array.items.len});
    for (tally.rows.items) |row| {
        try job.say("\n  {d:>6}  {s:<8} {s}", .{ row.n, row.second, row.first });
    }
    return true;
}

test "artifact table pins the three supported platforms" {
    const mac = artifactFor(.macos, .aarch64).?;
    const want = "zwanzig-v0.18.0-zig-0.17.1-macos-aarch64.tar.gz";
    try std.testing.expectEqualStrings(want, mac.archive);
    try std.testing.expectEqual(@as(usize, 64), mac.sha256.len);
    try std.testing.expect(artifactFor(.linux, .x86_64) != null);
    try std.testing.expect(std.mem.endsWith(u8, artifactFor(.windows, .x86_64).?.archive, ".zip"));
    try std.testing.expect(artifactFor(.linux, .aarch64) == null);
    try std.testing.expect(artifactFor(.macos, .x86_64) == null);
}

test "sha256Hex matches the abc test vector" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const want = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    try std.testing.expectEqualStrings(want, try sha256Hex(arena.allocator(), "abc"));
    try std.testing.expect(!std.mem.eql(u8, want, try sha256Hex(arena.allocator(), "abd")));
}

test "memberUnsafe rejects traversal, absolute and drive paths" {
    try std.testing.expect(memberUnsafe("/etc/passwd"));
    try std.testing.expect(memberUnsafe("a/../../b"));
    try std.testing.expect(memberUnsafe("C:/x"));
    try std.testing.expect(memberUnsafe("..\\x"));
    try std.testing.expect(memberUnsafe(""));
    try std.testing.expect(!memberUnsafe("zwanzig"));
    try std.testing.expect(!memberUnsafe("./zwanzig-dir/zwanzig"));
    try std.testing.expect(!memberUnsafe("dir/..name/x"));
}

test "dropInfoLines removes only info diagnostics" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const text = "info(x): note\nerror(dupe-import): a.zig:1\ninfo(y): note";
    const kept = try dropInfoLines(arena.allocator(), text);
    try std.testing.expectEqualStrings("error(dupe-import): a.zig:1", kept);
}
