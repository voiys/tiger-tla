//! Subprocess, git, filesystem, time and JSON helpers shared by every tiger-lint module.
//!
//! A `Job` owns one arena and one output buffer. Each parallel tool runs inside its own
//! `Job`, so no allocator state is shared between threads (`Ctx` is read-only).

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const Dir = std.Io.Dir;

pub const t_short: i64 = 120;
pub const t_med: i64 = 300;
pub const t_long: i64 = 900;
const git_timeout: i64 = 30;
pub const max_file_bytes: usize = 64 * 1024 * 1024;
pub const trim_set = " \t\r\n";

/// Read-only process context shared (by pointer) with every worker thread.
pub const Ctx = struct {
    gpa: Allocator,
    io: std.Io,
    environ: *const std.process.Environ.Map,
    root: []const u8,
};

const jsonx = @import("jsonx.zig");

pub const Json = jsonx.Json;
pub const Tally = jsonx.Tally;
pub const jsonEnd = jsonx.jsonEnd;
pub const objGet = jsonx.objGet;
pub const jsonStr = jsonx.jsonStr;
pub const jsonInt = jsonx.jsonInt;
pub const jsonArr = jsonx.jsonArr;
pub const jsonText = jsonx.jsonText;

/// One tool run: private arena, accumulated output, and fail-loud error text.
pub const Job = struct {
    ctx: *const Ctx,
    arena: std.heap.ArenaAllocator,
    out: std.ArrayList(u8) = .empty,

    pub fn init(ctx: *const Ctx) Job {
        assert(ctx.root.len > 0);
        assert(std.fs.path.isAbsolute(ctx.root));
        return .{ .ctx = ctx, .arena = .init(ctx.gpa) };
    }

    pub fn deinit(self: *Job) void {
        self.arena.deinit();
    }

    pub fn alloc(self: *Job) Allocator {
        return self.arena.allocator();
    }

    /// Append formatted text to the job output.
    pub fn say(self: *Job, comptime fmt: []const u8, args: anytype) !void {
        try self.out.print(self.alloc(), fmt, args);
    }

    /// Replace the job output with a failure message and return `ToolFailure`.
    pub fn fail(
        self: *Job,
        comptime fmt: []const u8,
        args: anytype,
    ) error{ ToolFailure, OutOfMemory } {
        self.out.clearRetainingCapacity();
        self.out.print(self.alloc(), fmt, args) catch return error.OutOfMemory;
        return error.ToolFailure;
    }
};

/// Captured result of a finished subprocess.
pub const Run = struct {
    code: u8,
    stdout: []const u8,
    stderr: []const u8,

    /// stdout + (newline if both) + stderr, stripped; mirrors the Python `combined`.
    pub fn combined(self: Run, a: Allocator) ![]const u8 {
        const sep: []const u8 = if (self.stdout.len > 0 and self.stderr.len > 0) "\n" else "";
        const joined = try std.fmt.allocPrint(a, "{s}{s}{s}", .{ self.stdout, sep, self.stderr });
        return std.mem.trim(u8, joined, trim_set);
    }
};

pub const RunOpts = struct {
    cwd: ?[]const u8 = null,
    env: ?*const std.process.Environ.Map = null,
    timeout_s: i64 = t_short,
};

fn exitCode(term: std.process.Child.Term) u8 {
    return switch (term) {
        .exited => |c| c,
        else => 255,
    };
}

/// First six argv entries joined, with an ellipsis when truncated.
fn shortCmd(a: Allocator, argv: []const []const u8) ![]const u8 {
    assert(argv.len > 0);
    const shown = @min(argv.len, 6);
    const head = try std.mem.join(a, " ", argv[0..shown]);
    if (argv.len <= shown) return head;
    return std.fmt.allocPrint(a, "{s} ...", .{head});
}

/// Run `argv` to completion capturing stdout/stderr. Missing executables and
/// timeouts become `ToolFailure` with the Python-compatible message.
pub fn run(job: *Job, argv: []const []const u8, opts: RunOpts) !Run {
    assert(argv.len > 0);
    assert(opts.timeout_s > 0);
    const a = job.alloc();
    const res = std.process.run(a, job.ctx.io, .{
        .argv = argv,
        .cwd = if (opts.cwd) |p| .{ .path = p } else .inherit,
        .environ_map = opts.env,
        .timeout = .{ .duration = .{ .raw = .fromSeconds(opts.timeout_s), .clock = .awake } },
    }) catch |err| switch (err) {
        error.FileNotFound => return job.fail("missing executable: {s}", .{argv[0]}),
        error.Timeout => return job.fail(
            "timed out after {d}s: {s}",
            .{ opts.timeout_s, try shortCmd(a, argv) },
        ),
        else => return err,
    };
    return .{ .code = exitCode(res.term), .stdout = res.stdout, .stderr = res.stderr };
}

/// Resolve `name` on PATH (fail loud when absent), returning the full path.
pub fn needTool(job: *Job, name: []const u8) ![]const u8 {
    assert(std.mem.indexOfScalar(u8, name, '/') == null);
    const a = job.alloc();
    const path_env = job.ctx.environ.get("PATH") orelse "";
    var it = std.mem.splitScalar(u8, path_env, std.fs.path.delimiter);
    while (it.next()) |dir| {
        if (dir.len == 0) continue;
        const cand = try std.fs.path.join(a, &.{ dir, name });
        const kind = try fileKind(job, cand);
        if (kind != null and kind.? == .file) {
            Dir.cwd().access(job.ctx.io, cand, .{ .execute = true }) catch |err| switch (err) {
                error.FileNotFound, error.AccessDenied => continue,
                else => return err,
            };
            return cand;
        }
    }
    return job.fail("{s} not found on PATH (install via mise; see mise.toml)", .{name});
}

/// Clone the process environment and add/override one variable.
pub fn envWith(job: *Job, key: []const u8, value: []const u8) !*const std.process.Environ.Map {
    assert(key.len > 0);
    assert(std.mem.indexOfScalar(u8, key, '=') == null);
    const a = job.alloc();
    const map = try a.create(std.process.Environ.Map);
    map.* = try job.ctx.environ.clone(a);
    try map.put(key, value);
    return map;
}

// ---------------------------------------------------------------------------
// filesystem
// ---------------------------------------------------------------------------

/// Kind of `path` (symlinks followed), or null when it does not exist.
pub fn fileKind(job: *Job, path: []const u8) !?std.Io.File.Kind {
    assert(path.len > 0);
    const st = Dir.cwd().statFile(job.ctx.io, path, .{}) catch |e| switch (e) {
        error.FileNotFound, error.NotDir => return null,
        else => return e,
    };
    return st.kind;
}

pub fn isFile(job: *Job, path: []const u8) !bool {
    assert(path.len > 0);
    const kind = try fileKind(job, path);
    return kind != null and kind.? == .file;
}

pub fn isDir(job: *Job, path: []const u8) !bool {
    assert(path.len > 0);
    const kind = try fileKind(job, path);
    return kind != null and kind.? == .directory;
}

pub fn readFile(job: *Job, path: []const u8) ![]u8 {
    assert(path.len > 0);
    return Dir.cwd().readFileAlloc(job.ctx.io, path, job.alloc(), .limited(max_file_bytes));
}

pub fn writeFile(job: *Job, path: []const u8, data: []const u8) !void {
    assert(path.len > 0);
    try Dir.cwd().writeFile(job.ctx.io, .{ .sub_path = path, .data = data });
}

pub fn makePath(job: *Job, path: []const u8) !void {
    assert(path.len > 0);
    if (std.mem.eql(u8, path, ".") or std.mem.eql(u8, path, "/")) return;
    if (Dir.cwd().openDir(job.ctx.io, path, .{})) |opened| {
        opened.close(job.ctx.io);
        return;
    } else |e| switch (e) {
        error.FileNotFound => {},
        else => return e,
    }
    Dir.cwd().createDirPath(job.ctx.io, path) catch |e| switch (e) {
        error.PathAlreadyExists => {},
        else => return e,
    };
}

/// Create the parent directory of `path` (and its ancestors).
pub fn makeParent(job: *Job, path: []const u8) !void {
    assert(path.len > 0);
    const parent = std.fs.path.dirname(path) orelse return;
    try makePath(job, parent);
}

/// Create a fresh unique directory `<parent>/<prefix><random hex>`.
pub fn makeTempIn(job: *Job, parent: []const u8, prefix: []const u8) ![]const u8 {
    assert(prefix.len > 0);
    assert(std.mem.indexOfScalar(u8, prefix, '/') == null);
    var rnd: [8]u8 = undefined;
    job.ctx.io.random(&rnd);
    const hex = std.fmt.bytesToHex(rnd, .lower);
    const trimmed = std.mem.trimEnd(u8, parent, "/");
    const path = try std.fmt.allocPrint(job.alloc(), "{s}/{s}{s}", .{ trimmed, prefix, &hex });
    try makePath(job, path);
    return path;
}

/// Create a fresh unique directory under the system temp dir.
pub fn makeTemp(job: *Job, prefix: []const u8) ![]const u8 {
    assert(prefix.len > 0);
    const env = job.ctx.environ;
    const base = env.get("TMPDIR") orelse env.get("TEMP") orelse "/tmp";
    if (!std.fs.path.isAbsolute(base)) {
        return job.fail("TMPDIR/TEMP must be an absolute path, got '{s}'", .{base});
    }
    return makeTempIn(job, base, prefix);
}

/// Progress/diagnostic line on stderr.
pub fn logErr(job: *Job, comptime fmt: []const u8, args: anytype) !void {
    try printErr(job.ctx.io, fmt, args);
}

/// Best-effort recursive delete for cleanup paths; failure is reported loudly on stderr.
pub fn removeTree(job: *Job, path: []const u8) void {
    assert(path.len > 1);
    assert(std.fs.path.isAbsolute(path));
    Dir.cwd().deleteTree(job.ctx.io, path) catch |err| {
        var buf: [512]u8 = undefined;
        var w = std.Io.File.stderr().writerStreaming(job.ctx.io, &buf);
        w.interface.print("tiger-lint: warning: cannot remove {s}: {s}\n", .{
            path, @errorName(err),
        }) catch return;
        w.interface.flush() catch return;
    };
}

fn strLess(_: void, lhs: []const u8, rhs: []const u8) bool {
    return std.mem.order(u8, lhs, rhs) == .lt;
}

fn hasSuffixAny(name: []const u8, exts: []const []const u8) bool {
    for (exts) |ext| {
        if (std.mem.endsWith(u8, name, ext)) return true;
    }
    return false;
}

fn nameIn(names: []const []const u8, name: []const u8) bool {
    for (names) |n| {
        if (std.mem.eql(u8, n, name)) return true;
    }
    return false;
}

/// Sorted `base/<relative>` paths of regular files under `base` whose names end in one of
/// `exts`; directories named in `skip` are not entered. A missing `base` yields nothing.
pub fn listTree(
    job: *Job,
    base: []const u8,
    exts: []const []const u8,
    skip: []const []const u8,
) ![]const []const u8 {
    assert(base.len > 0);
    assert(exts.len > 0);
    const a = job.alloc();
    const io = job.ctx.io;
    var out: std.ArrayList([]const u8) = .empty;
    var dir = Dir.cwd().openDir(io, base, .{ .iterate = true }) catch |e| switch (e) {
        error.FileNotFound, error.NotDir => return out.items,
        else => return e,
    };
    defer dir.close(io);
    var walker = try dir.walkSelectively(a);
    defer walker.deinit();
    while (try walker.next(io)) |entry| {
        if (entry.kind == .directory) {
            if (!nameIn(skip, entry.basename)) try walker.enter(io, entry);
            continue;
        }
        if (entry.kind != .file or !hasSuffixAny(entry.basename, exts)) continue;
        try out.append(a, try std.fs.path.join(a, &.{ base, entry.path }));
    }
    std.mem.sort([]const u8, out.items, {}, strLess);
    return out.items;
}

// ---------------------------------------------------------------------------
// time + console output
// ---------------------------------------------------------------------------

pub fn nowMs(io: std.Io) i64 {
    return std.Io.Clock.awake.now(io).toMilliseconds();
}

fn writeTo(file: std.Io.File, io: std.Io, comptime fmt: []const u8, args: anytype) !void {
    var buf: [4096]u8 = undefined;
    var w = file.writerStreaming(io, &buf);
    try w.interface.print(fmt, args);
    try w.interface.flush();
}

pub fn printOut(io: std.Io, comptime fmt: []const u8, args: anytype) !void {
    try writeTo(std.Io.File.stdout(), io, fmt, args);
}

pub fn printErr(io: std.Io, comptime fmt: []const u8, args: anytype) !void {
    try writeTo(std.Io.File.stderr(), io, fmt, args);
}

// ---------------------------------------------------------------------------
// git
// ---------------------------------------------------------------------------

/// Split NUL-separated git output into non-empty entries.
fn splitNul(a: Allocator, text: []const u8) ![]const []const u8 {
    var out: std.ArrayList([]const u8) = .empty;
    var it = std.mem.splitScalar(u8, text, 0);
    while (it.next()) |part| {
        if (part.len > 0) try out.append(a, part);
    }
    return out.items;
}

fn git(job: *Job, args: []const []const u8, timeout_s: i64) !Run {
    assert(args.len > 0);
    const a = job.alloc();
    const argv = try std.mem.concat(a, []const u8, &.{ &.{"git"}, args });
    return run(job, argv, .{ .cwd = job.ctx.root, .timeout_s = timeout_s });
}

fn gitFailure(job: *Job, what: []const u8, r: Run) error{ ToolFailure, OutOfMemory } {
    assert(r.code != 0);
    const text = r.combined(job.alloc()) catch return error.OutOfMemory;
    return job.fail("lint_runner: {s} failed:\n{s}", .{ what, text });
}

/// Staged paths (added/copied/modified/renamed), tamper-resistant NUL-delimited.
pub fn gitStaged(job: *Job) ![]const []const u8 {
    const args = [_][]const u8{ "diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z" };
    const r = try git(job, &args, git_timeout);
    if (r.code != 0) return gitFailure(job, "git diff --cached", r);
    return splitNul(job.alloc(), r.stdout);
}

/// Guardrail config/baseline files: an unstaged edit to one must never steer a staged run.
const guardrail_paths = [_][]const u8{
    "tools/hygiene/hygiene-baseline.json",
    "tools/hygiene/jscpd-baseline.json",
    ".zwanzig.precommit.json",
    "sgconfig.yml",
};

/// Directories whose Zig sources feed cross-file checks (`xfile-recursion` reads both).
const zig_scan_dirs = [_][]const u8{ "src", "tools" };

/// True when `ls-files --others` reports any untracked `.zig` under `src/` or `tools/`.
fn untrackedZigExists(job: *Job) !bool {
    assert(std.fs.path.isAbsolute(job.ctx.root));
    const a = job.alloc();
    var args: std.ArrayList([]const u8) = .empty;
    try args.appendSlice(a, &.{ "ls-files", "--others", "--exclude-standard", "-z", "--" });
    try args.appendSlice(a, &zig_scan_dirs);
    const u = try git(job, args.items, git_timeout);
    if (u.code != 0) return gitFailure(job, "git ls-files", u);
    assert(u.code == 0);
    for (try splitNul(a, u.stdout)) |f| {
        if (std.mem.endsWith(u8, f, ".zig")) return true;
    }
    return false;
}

/// True when the working tree differs from the index for `files`, the guardrail
/// config/baseline files, or (with `check_zig`) any Zig under `src/` or `tools/`.
fn workingTreeDiverges(job: *Job, files: []const []const u8, check_zig: bool) !bool {
    assert(files.len > 0);
    assert(zig_scan_dirs.len == 2);
    const a = job.alloc();
    var args: std.ArrayList([]const u8) = .empty;
    try args.appendSlice(a, &.{ "diff", "--name-only", "-z", "--" });
    try args.appendSlice(a, files);
    try args.appendSlice(a, &guardrail_paths);
    if (check_zig) try args.appendSlice(a, &zig_scan_dirs);
    const r = try git(job, args.items, git_timeout);
    if (r.code != 0) return gitFailure(job, "git diff", r);
    if (r.stdout.len > 0) return true;
    if (!check_zig) return false;
    return untrackedZigExists(job);
}

/// Materialize every staged blob under `dest` (an existing directory).
fn checkoutIndex(job: *Job, dest: []const u8) !void {
    assert(std.fs.path.isAbsolute(dest));
    const prefix = try std.fmt.allocPrint(job.alloc(), "--prefix={s}/", .{dest});
    const r = try git(job, &.{ "checkout-index", "--all", prefix }, t_short);
    if (r.code != 0) return gitFailure(job, "git checkout-index", r);
}

/// Staged-blob work root: the repo itself when the tree matches the index, otherwise a
/// temp directory populated with `git checkout-index` (reverting the working file cannot
/// bypass the gate, and unstaged WIP cannot false-fail it).
pub const WorkRoot = struct {
    path: []const u8,
    is_temp: bool,
};

pub fn stagedWorkRoot(job: *Job, files: []const []const u8, check_zig: bool) !WorkRoot {
    assert(files.len > 0);
    if (!try workingTreeDiverges(job, files, check_zig)) {
        return .{ .path = job.ctx.root, .is_temp = false };
    }
    const tmp = try makeTemp(job, "ttla-staged-");
    errdefer removeTree(job, tmp);
    try checkoutIndex(job, tmp);
    return .{ .path = tmp, .is_temp = true };
}

// ---------------------------------------------------------------------------
// JSON
// ---------------------------------------------------------------------------

fn clip(text: []const u8, n: usize) []const u8 {
    return text[0..@min(text.len, n)];
}

/// Parse the first JSON object/array found in tool output (like Python `raw_decode`).
pub fn parseJsonBlob(job: *Job, stdout: []const u8, what: []const u8, stderr: []const u8) !Json {
    const a = job.alloc();
    const o = std.mem.indexOfScalar(u8, stdout, '{');
    const b = std.mem.indexOfScalar(u8, stdout, '[');
    const start = if (o != null and b != null) @min(o.?, b.?) else o orelse b;
    const err_part: []const u8 = if (std.mem.trim(u8, stderr, trim_set).len > 0)
        try std.fmt.allocPrint(a, "\nstderr:\n{s}", .{clip(stderr, 1500)})
    else
        "";
    const detail = try std.fmt.allocPrint(a, "stdout:\n{s}{s}", .{ clip(stdout, 1500), err_part });
    if (start == null) return job.fail("{s}: no JSON in output:\n{s}", .{ what, detail });
    const tail = stdout[start.?..];
    const end = jsonEnd(tail) orelse
        return job.fail("{s}: unparsable JSON (unterminated):\n{s}", .{ what, detail });
    return std.json.parseFromSliceLeaky(Json, a, tail[0..end], .{}) catch |e|
        return job.fail("{s}: unparsable JSON ({s}):\n{s}", .{ what, @errorName(e), detail });
}

/// `<work_root>/<rel>` when present, else `<repo root>/<rel>`; fail loud if neither exists.
pub fn resolveCfg(job: *Job, work_root: []const u8, rel: []const u8) ![]const u8 {
    assert(!std.fs.path.isAbsolute(rel));
    const a = job.alloc();
    const cand = try std.fs.path.join(a, &.{ work_root, rel });
    if (try isFile(job, cand)) return cand;
    const fallback = try std.fs.path.join(a, &.{ job.ctx.root, rel });
    if (try isFile(job, fallback)) return fallback;
    return job.fail("missing config file: {s}", .{rel});
}

/// The `enabled_rules` string list of a zwanzig config; empty lists fail loud.
pub fn enabledRules(job: *Job, cfg_path: []const u8) ![]const []const u8 {
    const a = job.alloc();
    const text = try readFile(job, cfg_path);
    const doc = std.json.parseFromSliceLeaky(Json, a, text, .{}) catch |e|
        return job.fail("{s}: unparsable JSON ({s})", .{ cfg_path, @errorName(e) });
    var rules: std.ArrayList([]const u8) = .empty;
    for (jsonArr(objGet(doc, "enabled_rules"))) |item| {
        switch (item) {
            .string => |name| {
                if (name.len == 0) return job.fail("{s} contains empty rule name", .{cfg_path});
                try rules.append(a, name);
            },
            else => return job.fail("{s}: enabled_rules holds a non-string entry", .{cfg_path}),
        }
    }
    if (rules.items.len == 0) return job.fail("{s} defines no enabled_rules", .{cfg_path});
    return rules.items;
}

test "splitNul drops empties" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const parts = try splitNul(arena.allocator(), "a.zig\x00\x00src/b.zig\x00");
    try std.testing.expectEqual(@as(usize, 2), parts.len);
    try std.testing.expectEqualStrings("src/b.zig", parts[1]);
}

test "combined joins with one newline and trims" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const r: Run = .{ .code = 1, .stdout = "out\n", .stderr = "err\n" };
    try std.testing.expectEqualStrings("out\n\nerr", try r.combined(arena.allocator()));
    const only: Run = .{ .code = 0, .stdout = "", .stderr = "  x \n" };
    try std.testing.expectEqualStrings("x", try only.combined(arena.allocator()));
}

test "shortCmd truncates past six arguments" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const argv = [_][]const u8{ "a", "b", "c", "d", "e", "f", "g" };
    try std.testing.expectEqualStrings("a b c d e f ...", try shortCmd(arena.allocator(), &argv));
    try std.testing.expectEqualStrings("a b", try shortCmd(arena.allocator(), argv[0..2]));
}

test "makeParent accepts a symlinked parent dir and creates nested subdirs" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var env: std.process.Environ.Map = .init(std.testing.allocator);
    defer env.deinit();
    const ctx: Ctx = .{
        .gpa = arena.allocator(),
        .io = std.testing.io,
        .environ = &env,
        .root = "/",
    };
    var job = Job.init(&ctx);
    defer job.deinit();
    const a = job.alloc();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDir(ctx.io, "real", .default_dir);
    try tmp.dir.symLink(ctx.io, "real", "link", .{ .is_directory = true });
    const base = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    const direct = try std.fs.path.join(a, &.{ base, "link", "out.json" });
    const nested = try std.fs.path.join(a, &.{ base, "link", "sub", "out.json" });
    try makeParent(&job, direct);
    try makeParent(&job, nested);
    var d = try tmp.dir.openDir(ctx.io, "real/sub", .{});
    d.close(ctx.io);
    const file_path = try std.fs.path.join(a, &.{ base, "reg.txt" });
    try tmp.dir.writeFile(ctx.io, .{ .sub_path = "reg.txt", .data = "x" });
    const under_file = try std.fs.path.join(a, &.{ base, "reg.txt", "out.json" });
    try std.testing.expectError(error.NotDir, makeParent(&job, under_file));
    try std.testing.expectError(error.NotDir, makePath(&job, file_path));
}
