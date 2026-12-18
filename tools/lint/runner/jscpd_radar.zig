//! jscpd 5.4.4 radar helpers: complexity summary (informational only), git history trend,
//! and advisory `--baseline-from-ref` new-clone comparison. Never writes `report/` to the
//! repo root: every jscpd call directs `--output` into a temporary directory.

const std = @import("std");
const proc = @import("proc.zig");
const jscpd = @import("jscpd.zig");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const Job = proc.Job;
const Json = proc.Json;
const Strs = []const []const u8;

pub const default_history_range = "origin/main..HEAD";
pub const default_history_limit: u32 = 10;
pub const max_history_limit: u32 = 1000;
const top_complexity: usize = 10;
const max_ref_listed: usize = 15;
const radar_timeout_s: i64 = 180;
const common_zig_flags = [_][]const u8{
    "--format",    "zig",
    "--max-size",  "10mb",
    "--max-lines", "100000",
};

pub const cx_flags = [_][]const u8{
    "--summary",
    "--summary-by",
    "complexity",
} ++ common_zig_flags ++ [_][]const u8{"--no-colors"};

pub const ComplexityRow = struct {
    path: []const u8,
    complexity: i64,
    lines: i64,
    duplicated_lines: i64,
};

pub fn cxPer1k(complexity: i64, lines: i64) f64 {
    assert(complexity >= 0);
    assert(lines >= 0);
    if (lines == 0) return 0.0;
    return (@as(f64, @floatFromInt(complexity)) * 1000.0) / @as(f64, @floatFromInt(lines));
}

pub fn dupPct(dup_lines: i64, lines: i64) f64 {
    assert(dup_lines >= 0);
    assert(lines >= 0);
    if (lines == 0) return 0.0;
    return (@as(f64, @floatFromInt(dup_lines)) * 100.0) / @as(f64, @floatFromInt(lines));
}

fn rowComplexityDesc(_: void, l: ComplexityRow, r: ComplexityRow) bool {
    assert(l.path.len > 0);
    assert(r.path.len > 0);
    if (l.complexity != r.complexity) return l.complexity > r.complexity;
    return std.mem.order(u8, l.path, r.path) == .lt;
}

/// Extract `summary.files` from a `jscpd --summary --summary-by complexity` JSON report.
pub fn parseComplexity(job: *Job, report: Json) ![]const ComplexityRow {
    assert(job.ctx.root.len > 0);
    assert(jscpd.err_prefix.len > 0);
    if (report != .object) {
        return job.fail(jscpd.err_prefix ++ "complexity report: expected JSON object", .{});
    }
    const summary = proc.objGet(report, "summary") orelse
        return job.fail(jscpd.err_prefix ++ "complexity report lacks 'summary'", .{});
    if (summary != .object) {
        return job.fail(jscpd.err_prefix ++ "complexity report: 'summary' is not an object", .{});
    }
    const files = proc.objGet(summary, "files") orelse
        return job.fail(jscpd.err_prefix ++ "complexity report lacks 'summary.files'", .{});
    if (files != .array) {
        return job.fail(
            jscpd.err_prefix ++ "complexity report: 'summary.files' is not an array",
            .{},
        );
    }
    const a = job.alloc();
    var out: std.ArrayList(ComplexityRow) = .empty;
    for (files.array.items) |entry| {
        const what = "complexity summary file";
        if (entry != .object) {
            return job.fail(jscpd.err_prefix ++ "{s}: expected object", .{what});
        }
        const path = proc.jsonStr(proc.objGet(entry, "path"), "");
        if (path.len == 0) {
            return job.fail(jscpd.err_prefix ++ "{s} lacks 'path'", .{what});
        }
        try out.append(a, .{
            .path = try a.dupe(u8, path),
            .complexity = try jscpd.requireField(job, entry, "complexity", what),
            .lines = try jscpd.requireField(job, entry, "lines", what),
            .duplicated_lines = try jscpd.requireField(job, entry, "duplicatedLines", what),
        });
    }
    std.mem.sort(ComplexityRow, out.items, {}, rowComplexityDesc);
    return out.items[0..@min(out.items.len, top_complexity)];
}

pub fn formatCxRow(a: Allocator, row: ComplexityRow) ![]const u8 {
    assert(row.path.len > 0);
    assert(row.lines >= 0);
    const ratio = cxPer1k(row.complexity, row.lines);
    const dup = try std.fmt.allocPrint(a, "{d:.1}%", .{dupPct(row.duplicated_lines, row.lines)});
    const cx_u: u64 = @intCast(@max(row.complexity, 0));
    const loc_u: u64 = @intCast(@max(row.lines, 0));
    return std.fmt.allocPrint(a, "  {s:<34}{d:>8}{d:>9}{d:>8.1}{s:>7}", .{
        row.path, cx_u, loc_u, ratio, dup,
    });
}

pub fn printComplexity(job: *Job, rows: []const ComplexityRow) !void {
    assert(rows.len <= top_complexity);
    assert(job.ctx.root.len > 0);
    try job.say(
        "\nTop {d} files by complexity (informational; jscpd --summary-by complexity)\n",
        .{top_complexity},
    );
    if (rows.len == 0) {
        try job.say("  (none)\n", .{});
        return;
    }
    try job.say("  {s:<34}{s:>8}{s:>9}{s:>8}{s:>7}\n", .{
        "file", "CX", "LOC", "CX/1kL", "DUP%",
    });
    for (rows) |r| {
        try job.say("{s}\n", .{try formatCxRow(job.alloc(), r)});
    }
}

pub fn buildHistoryArgv(
    a: Allocator,
    exe: []const u8,
    range: []const u8,
    limit: u32,
    out_dir: []const u8,
) !Strs {
    assert(exe.len > 0);
    assert(range.len > 0);
    assert(limit > 0);
    assert(out_dir.len > 0);
    var argv: std.ArrayList([]const u8) = .empty;
    try argv.append(a, exe);
    try argv.append(a, try std.fmt.allocPrint(a, "--history={s}", .{range}));
    try argv.appendSlice(a, &.{ "--history-limit", try std.fmt.allocPrint(a, "{d}", .{limit}) });
    try argv.appendSlice(a, &common_zig_flags);
    try argv.appendSlice(a, &.{ "--reporters", "console", "--no-colors", "--no-tips" });
    try argv.appendSlice(a, &.{ "--output", out_dir, jscpd.src_dir });
    return argv.items;
}

/// Run `jscpd --history=<range>` into a temp output dir and emit its console report.
pub fn runHistory(job: *Job, range: []const u8, limit: u32) !bool {
    assert(range.len > 0);
    assert(limit > 0);
    const exe = try proc.needTool(job, "jscpd");
    try jscpd.checkVersion(job, exe);
    const tmp = try proc.makeTemp(job, "hygiene-hist-");
    defer proc.removeTree(job, tmp);
    const argv = try buildHistoryArgv(job.alloc(), exe, range, limit, tmp);
    const r = try proc.run(job, argv, .{ .cwd = job.ctx.root, .timeout_s = radar_timeout_s });
    if (r.code != 0) {
        const cmd = try std.mem.join(job.alloc(), " ", argv);
        return job.fail(jscpd.err_prefix ++ "jscpd history exited {d}: {s}\n{s}{s}", .{
            r.code, cmd, r.stdout, r.stderr,
        });
    }
    try job.say("{s}", .{try r.combined(job.alloc())});
    return true;
}

pub fn buildBaselineRefArgv(
    a: Allocator,
    exe: []const u8,
    ref: []const u8,
    out_dir: []const u8,
) !Strs {
    assert(exe.len > 0);
    assert(ref.len > 0);
    assert(out_dir.len > 0);
    var argv: std.ArrayList([]const u8) = .empty;
    try argv.appendSlice(a, &.{ exe, "--baseline-from-ref", ref, "--new-only" });
    try argv.appendSlice(a, &common_zig_flags);
    try argv.appendSlice(a, &.{ "--reporters", "json", "--output", out_dir, "--no-tips" });
    try argv.append(a, jscpd.src_dir);
    return argv.items;
}

fn formatNewCloneSummary(job: *Job, report: Json, ref: []const u8, scan_root: []const u8) !void {
    assert(ref.len > 0);
    assert(scan_root.len > 0);
    const new_clones = try jscpd.reportTotal(job, report, "newClones");
    const new_lines = try jscpd.reportTotal(job, report, "newDuplicatedLines");
    const hits = try jscpd.hitsFromReport(job, report, scan_root);
    try job.say("\n-- baseline-from-ref advisory (vs {s}) --\n", .{ref});
    try job.say("  new clones: {d}, new duplicated lines: {d}", .{ new_clones, new_lines });
    const shown = @min(hits.len, max_ref_listed);
    for (hits[0..shown]) |h| {
        try job.say("\n  NEW {s}", .{try h.fmt(job.alloc())});
    }
    if (hits.len > max_ref_listed) {
        try job.say("\n  ... +{d} more", .{hits.len - max_ref_listed});
    }
}

/// Advisory `jscpd --baseline-from-ref <ref> --new-only` summary; never alters ratchet pass/fail.
pub fn runBaselineFromRef(job: *Job, ref: []const u8, scan_root: []const u8) !void {
    assert(ref.len > 0);
    assert(scan_root.len > 0);
    assert(std.fs.path.isAbsolute(scan_root));
    const exe = try proc.needTool(job, "jscpd");
    try jscpd.checkVersion(job, exe);
    const a = job.alloc();
    const tmp = try proc.makeTemp(job, "hygiene-bref-");
    defer proc.removeTree(job, tmp);
    const argv = try buildBaselineRefArgv(a, exe, ref, tmp);
    const r = try proc.run(job, argv, .{ .cwd = scan_root, .timeout_s = radar_timeout_s });
    if (r.code != 0) {
        const cmd = try std.mem.join(a, " ", argv);
        return job.fail(jscpd.err_prefix ++ "jscpd baseline-from-ref exited {d}: {s}\n{s}{s}", .{
            r.code, cmd, r.stdout, r.stderr,
        });
    }
    const report_path = try std.fs.path.join(a, &.{ tmp, "jscpd-report.json" });
    if (!try proc.isFile(job, report_path)) {
        return job.fail(jscpd.err_prefix ++ "jscpd produced no report at {s}", .{report_path});
    }
    const raw = try proc.readFile(job, report_path);
    const doc = std.json.parseFromSliceLeaky(Json, a, raw, .{}) catch |e| {
        const msg = jscpd.err_prefix ++ "unparsable {s} ({s})";
        return job.fail(msg, .{ report_path, @errorName(e) });
    };
    const scan_src = try std.fs.path.join(a, &.{ scan_root, jscpd.src_dir });
    try formatNewCloneSummary(job, doc, ref, scan_src);
}

test "complexity ratio and row formatting match compact table columns" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), cxPer1k(10, 0), 0.001);
    try std.testing.expectApproxEqAbs(@as(f64, 213.835), cxPer1k(6133, 28681), 0.01);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), dupPct(5, 0), 0.001);
    try std.testing.expectApproxEqAbs(@as(f64, 0.391), dupPct(112, 28681), 0.01);
    const row = try formatCxRow(arena.allocator(), .{
        .path = "general_ir.zig",
        .complexity = 6133,
        .lines = 28681,
        .duplicated_lines = 112,
    });
    try std.testing.expect(std.mem.indexOf(u8, row, "general_ir.zig") != null);
    try std.testing.expect(std.mem.indexOf(u8, row, "6133") != null);
    try std.testing.expect(std.mem.indexOf(u8, row, "28681") != null);
    try std.testing.expect(std.mem.indexOf(u8, row, "213.8") != null);
    try std.testing.expect(std.mem.indexOf(u8, row, "0.4%") != null);
}

test "parseComplexity sorts descending, caps at 10, and fails loud on malformed JSON" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var env = std.process.Environ.Map.init(a);
    const ctx: proc.Ctx = .{ .gpa = a, .io = std.testing.io, .environ = &env, .root = "/repo" };
    var job = Job.init(&ctx);
    defer job.deinit();
    const text =
        \\{"summary":{"files":[
        \\  {"path":"low.zig","complexity":10,"lines":100,"duplicatedLines":0},
        \\  {"path":"high.zig","complexity":250,"lines":500,"duplicatedLines":25}
        \\]}}
    ;
    const good = try std.json.parseFromSliceLeaky(Json, a, text, .{});
    const rows = try parseComplexity(&job, good);
    try std.testing.expectEqual(@as(usize, 2), rows.len);
    try std.testing.expectEqualStrings("high.zig", rows[0].path);
    try std.testing.expectEqual(@as(i64, 250), rows[0].complexity);
    const bad = try std.json.parseFromSliceLeaky(Json, a, "{}", .{});
    try std.testing.expectError(error.ToolFailure, parseComplexity(&job, bad));
    const no_path = try std.json.parseFromSliceLeaky(
        Json,
        a,
        "{\"summary\":{\"files\":[{\"complexity\":1,\"lines\":2,\"duplicatedLines\":0}]}}",
        .{},
    );
    try std.testing.expectError(error.ToolFailure, parseComplexity(&job, no_path));
}

test "history and baseline-from-ref argv builders pin temp output and flags" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const h = try buildHistoryArgv(a, "jscpd", "origin/main..HEAD", 10, "/tmp/h1");
    try std.testing.expectEqualStrings("--history=origin/main..HEAD", h[1]);
    try std.testing.expectEqualStrings("--history-limit", h[2]);
    try std.testing.expectEqualStrings("10", h[3]);
    try std.testing.expectEqualStrings("--output", h[h.len - 3]);
    try std.testing.expectEqualStrings("/tmp/h1", h[h.len - 2]);
    try std.testing.expectEqualStrings("src", h[h.len - 1]);
    const b = try buildBaselineRefArgv(a, "jscpd", "origin/main", "/tmp/b1");
    try std.testing.expectEqualStrings("--baseline-from-ref", b[1]);
    try std.testing.expectEqualStrings("origin/main", b[2]);
    try std.testing.expectEqualStrings("--new-only", b[3]);
    try std.testing.expectEqualStrings("--output", b[b.len - 4]);
    try std.testing.expectEqualStrings("/tmp/b1", b[b.len - 3]);
    try std.testing.expectEqualStrings("--no-tips", b[b.len - 2]);
    try std.testing.expectEqualStrings("src", b[b.len - 1]);
}

test "formatNewCloneSummary prints counts without needing disk files when zero hits" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var env = std.process.Environ.Map.init(a);
    const ctx: proc.Ctx = .{ .gpa = a, .io = std.testing.io, .environ = &env, .root = "/repo" };
    var job = Job.init(&ctx);
    defer job.deinit();
    const doc = try std.json.parseFromSliceLeaky(
        Json,
        a,
        "{\"duplicates\":[],\"statistics\":{\"total\":{\"newClones\":0,\"newDuplicatedLines\":0}}}",
        .{},
    );
    try formatNewCloneSummary(&job, doc, "HEAD", "/repo/src");
    try std.testing.expect(std.mem.indexOf(u8, job.out.items, "vs HEAD") != null);
    try std.testing.expect(std.mem.indexOf(u8, job.out.items, "new clones: 0") != null);
}
