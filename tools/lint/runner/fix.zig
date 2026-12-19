//! Pure-Zig mechanical autofix orchestrator (`zig build lint-fix`).
//!
//! Runs three bounded passes without any wrapper shell script:
//!   1. `ast-grep scan --config sgconfig.yml -U` (up to 6 passes for chained matches)
//!   2. `zlinter-sweep --fix` (via `tools.zlinterFix`)
//!   3. `zig fmt`
//!
//! Fail loud: missing tools, timeouts, or non-lint exit codes (`>= 2` for ast-grep/zlinter,
//! `!= 0` for `zig fmt`) fail the run immediately.

const std = @import("std");
const assert = std.debug.assert;
const proc = @import("proc.zig");
const tools = @import("tools.zig");
const Allocator = std.mem.Allocator;
const Job = proc.Job;

const max_ast_grep_passes: usize = 6;
const default_targets = [_][]const u8{ "src", "tools", "build.zig" };
const skip_dirs = [_][]const u8{ ".zig-cache", "zig-out", "zig-pkg", "node_modules", ".git" };

fn isZigPath(path: []const u8) bool {
    assert(path.len > 0);
    return std.mem.endsWith(u8, path, ".zig");
}

fn filterZig(a: Allocator, files: []const []const u8) ![]const []const u8 {
    assert(files.len > 0);
    var out: std.ArrayList([]const u8) = .empty;
    for (files) |f| {
        if (isZigPath(f)) try out.append(a, f);
    }
    return out.items;
}

fn strLess(_: void, lhs: []const u8, rhs: []const u8) bool {
    assert(lhs.len > 0);
    assert(rhs.len > 0);
    return std.mem.order(u8, lhs, rhs) == .lt;
}

/// Sorted absolute `.zig` paths under `targets` (directories are walked, files taken as-is).
fn collectZigPaths(job: *Job, targets: []const []const u8) ![]const []const u8 {
    assert(targets.len > 0);
    assert(std.fs.path.isAbsolute(job.ctx.root));
    const a = job.alloc();
    var out: std.ArrayList([]const u8) = .empty;
    for (targets) |t| {
        const abs = if (std.fs.path.isAbsolute(t)) t else try std.fs.path.join(a, &.{
            job.ctx.root, t,
        });
        const kind = try proc.fileKind(job, abs);
        if (kind == null) return job.fail("lint_fix: no such target: {s}", .{t});
        if (kind.? == .directory) {
            try out.appendSlice(a, try proc.listTree(job, abs, &.{".zig"}, &skip_dirs));
        } else if (kind.? == .file and isZigPath(abs)) {
            try out.append(a, abs);
        }
    }
    std.mem.sort([]const u8, out.items, {}, strLess);
    return out.items;
}

/// Content digest of every target `.zig` file (path + bytes), identical for tracked and
/// untracked files and free of git subprocesses.
fn snapshotDigest(job: *Job, targets: []const []const u8) !u64 {
    assert(targets.len > 0);
    var h = std.hash.Wyhash.init(0);
    const paths = try collectZigPaths(job, targets);
    for (paths) |path| {
        const bytes = try proc.readFile(job, path);
        const len: u64 = bytes.len;
        h.update(path);
        h.update(&.{0});
        h.update(std.mem.asBytes(&len));
        h.update(bytes);
    }
    assert(h.total_len >= paths.len);
    return h.final();
}

fn runAstGrepPass(job: *Job, targets: []const []const u8) !usize {
    assert(targets.len > 0);
    assert(max_ast_grep_passes >= 1);
    const a = job.alloc();
    const exe = try proc.needTool(job, "ast-grep");
    const cfg = try proc.resolveCfg(job, job.ctx.root, "sgconfig.yml");
    var argv: std.ArrayList([]const u8) = .empty;
    try argv.appendSlice(a, &.{ exe, "scan", "--config", cfg, "-U" });
    try argv.appendSlice(a, targets);

    var prev = try snapshotDigest(job, targets);
    var passes: usize = 0;
    while (passes < max_ast_grep_passes) {
        passes += 1;
        const r = try proc.run(job, argv.items, .{ .cwd = job.ctx.root, .timeout_s = proc.t_med });
        if (r.code >= 2) {
            return job.fail("lint_fix: ast-grep exited {d}:\n{s}", .{ r.code, try r.combined(a) });
        }
        const after = try snapshotDigest(job, targets);
        if (prev == after) break;
        prev = after;
    }
    assert(passes >= 1);
    assert(passes <= max_ast_grep_passes);
    return passes;
}

fn runZlinterPass(job: *Job, zig_files: []const []const u8) !u8 {
    assert(job.ctx.root.len > 0);
    const a = job.alloc();
    const r = try tools.zlinterFix(job, zig_files);
    if (r.code >= 2) {
        return job.fail("lint_fix: zlinter --fix exited {d}:\n{s}", .{ r.code, try r.combined(a) });
    }
    return r.code;
}

fn runZigFmtPass(job: *Job, targets: []const []const u8) !void {
    assert(targets.len > 0);
    const a = job.alloc();
    const exe = try proc.needTool(job, "zig");
    var argv: std.ArrayList([]const u8) = .empty;
    try argv.appendSlice(a, &.{ exe, "fmt" });
    try argv.appendSlice(a, targets);
    const r = try proc.run(job, argv.items, .{ .cwd = job.ctx.root, .timeout_s = proc.t_med });
    if (r.code != 0) {
        return job.fail("lint_fix: zig fmt exited {d}:\n{s}", .{ r.code, try r.combined(a) });
    }
}

/// Apply mechanical autofixes over `files`, or the whole repo when `files` is empty.
pub fn run(job: *Job, files: []const []const u8) !bool {
    assert(job.ctx.root.len > 0);
    assert(std.fs.path.isAbsolute(job.ctx.root));
    const a = job.alloc();
    const targets: []const []const u8 = if (files.len > 0) files else &default_targets;
    const zig_files: []const []const u8 = if (files.len > 0)
        try filterZig(a, files)
    else
        &.{};
    const fmt_targets: []const []const u8 = if (files.len > 0) zig_files else &default_targets;

    const t0 = proc.nowMs(job.ctx.io);
    const ag_passes = try runAstGrepPass(job, targets);
    const t1 = proc.nowMs(job.ctx.io);

    var zl_note: []const u8 = "skipped (no .zig)";
    if (files.len == 0 or zig_files.len > 0) {
        const zl_code = try runZlinterPass(job, zig_files);
        zl_note = if (zl_code == 0) "ok" else "ok (unfixable errors remain)";
    }
    const t2 = proc.nowMs(job.ctx.io);

    var fmt_note: []const u8 = "skipped (no .zig)";
    if (fmt_targets.len > 0) {
        try runZigFmtPass(job, fmt_targets);
        fmt_note = "ok";
    }
    const t3 = proc.nowMs(job.ctx.io);

    try job.say(
        "lint_fix:\n  ast-grep -U     {d} pass(es)  {d:>6} ms\n" ++
            "  zlinter --fix   {s:<12}  {d:>6} ms\n" ++
            "  zig fmt         {s:<12}  {d:>6} ms\n" ++
            "  wall            {d} ms\n",
        .{
            ag_passes,
            @max(t1 - t0, 0),
            zl_note,
            @max(t2 - t1, 0),
            fmt_note,
            @max(t3 - t2, 0),
            @max(t3 - t0, 0),
        },
    );
    return true;
}

test "filterZig keeps only .zig paths" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const mixed = [_][]const u8{ "src/a.zig", "tools/b.py", "build.zig", "README.md" };
    const got = try filterZig(arena.allocator(), &mixed);
    try std.testing.expectEqual(@as(usize, 2), got.len);
    try std.testing.expectEqualStrings("src/a.zig", got[0]);
    try std.testing.expectEqualStrings("build.zig", got[1]);
}
