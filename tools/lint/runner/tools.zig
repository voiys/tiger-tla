//! Tool lanes driven by the runner: ast-grep, zlinter (via `tools/lint/run.sh`), native
//! ast-clones, plus their sweep summaries. zwanzig, jscpd and the suppression audit live in
//! their own modules. Every lane returns `ok` and leaves its report in `job.out`.

const std = @import("std");
const proc = @import("proc.zig");
const suppression = @import("suppression.zig");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const Job = proc.Job;

const err_cap: usize = 25;
const non_suppressible_note = "  <-- NON-SUPPRESSIBLE";

fn runSh(job: *Job, args: []const []const u8, opts: proc.RunOpts) !proc.Run {
    assert(args.len > 0);
    assert(opts.timeout_s > 0);
    const a = job.alloc();
    const script = try std.fs.path.join(a, &.{ job.ctx.root, "tools", "lint", "run.sh" });
    if (!try proc.isFile(job, script)) return job.fail("missing {s}", .{script});
    var argv: std.ArrayList([]const u8) = .empty;
    try argv.appendSlice(a, &.{ "sh", script });
    try argv.appendSlice(a, args);
    return proc.run(job, argv.items, opts);
}

/// Run `zlinter-sweep --fix` over `files`, or the default repo paths when empty.
pub fn zlinterFix(job: *Job, files: []const []const u8) !proc.Run {
    assert(job.ctx.root.len > 0);
    const a = job.alloc();
    var args: std.ArrayList([]const u8) = .empty;
    try args.appendSlice(a, &.{ "sweep", "--fix" });
    if (files.len > 0) {
        try args.append(a, "--include");
        try args.appendSlice(a, files);
    }
    return runSh(job, args.items, .{ .cwd = job.ctx.root, .timeout_s = proc.t_long });
}

fn emit(job: *Job, text: []const u8) !void {
    try job.out.appendSlice(job.alloc(), text);
}

/// ast-grep over the staged files, error severity only.
pub fn astGrepPrecommit(job: *Job, files: []const []const u8, work_root: []const u8) !bool {
    assert(files.len > 0);
    assert(work_root.len > 0);
    const a = job.alloc();
    const exe = try proc.needTool(job, "ast-grep");
    const cfg = try proc.resolveCfg(job, work_root, "sgconfig.yml");
    var argv: std.ArrayList([]const u8) = .empty;
    try argv.appendSlice(a, &.{ exe, "scan", "--config", cfg, "--min-severity", "error" });
    try argv.appendSlice(a, &.{ "--report-style", "short" });
    try argv.appendSlice(a, files);
    const r = try proc.run(job, argv.items, .{ .cwd = work_root, .timeout_s = proc.t_short });
    try emit(job, try r.combined(a));
    return r.code == 0;
}

/// zlinter precommit rules over staged Zig, plus the full suppressedMessages audit.
pub fn zlinterPrecommit(job: *Job, files: []const []const u8, work_root: []const u8) !bool {
    assert(files.len > 0);
    assert(work_root.len > 0);
    const a = job.alloc();
    const env = try proc.envWith(job, "ZLINTER_CWD", work_root);
    var args: std.ArrayList([]const u8) = .empty;
    try args.appendSlice(a, &.{ "precommit", "--format", "json", "--include" });
    try args.appendSlice(a, files);
    const r = try runSh(job, args.items, .{
        .cwd = work_root,
        .env = env,
        .timeout_s = proc.t_long,
    });
    const doc = try proc.parseJsonBlob(job, r.stdout, "zlinter", r.stderr);
    var lines: std.ArrayList([]const u8) = .empty;
    for (try suppression.zlinterMessages(job, doc, "messages")) |m| {
        const level = if (m.severity == 2) "error" else "warn";
        const text = try suppression.fmtMsg(a, m);
        try lines.append(a, try std.fmt.allocPrint(a, "{s} {s}", .{ level, text }));
    }
    const problems = try suppression.auditSuppressions(job, doc, true);
    if (r.code != 0 and lines.items.len == 0) {
        const text = try r.combined(a);
        const note = "zlinter exited {d} without messages:\n{s}";
        try lines.append(a, try std.fmt.allocPrint(a, note, .{ r.code, text }));
    }
    try lines.appendSlice(a, problems);
    try emit(job, try std.mem.join(a, "\n", lines.items));
    return r.code == 0 and problems.len == 0;
}

/// Whole-repo ast-grep: per-(rule, severity) counts; any error-severity match fails.
pub fn astGrepSweep(job: *Job) !bool {
    assert(job.ctx.root.len > 0);
    assert(job.out.items.len == 0);
    const a = job.alloc();
    const exe = try proc.needTool(job, "ast-grep");
    const r = try proc.run(job, &.{ exe, "scan", "--json=stream" }, .{
        .cwd = job.ctx.root,
        .timeout_s = proc.t_med,
    });
    if (r.code != 0 and r.code != 1) {
        return job.fail("ast-grep exited {d}:\n{s}", .{ r.code, try r.combined(a) });
    }
    var tally: proc.Tally = .{};
    var errors: usize = 0;
    var it = std.mem.splitScalar(u8, r.stdout, '\n');
    while (it.next()) |ln| {
        if (std.mem.trim(u8, ln, proc.trim_set).len == 0) continue;
        const m = std.json.parseFromSliceLeaky(proc.Json, a, ln, .{}) catch |e| {
            return job.fail("ast-grep: unparsable stream line ({s}): {s}", .{
                @errorName(e), ln[0..@min(ln.len, 200)],
            });
        };
        const sev = try proc.jsonText(a, proc.objGet(m, "severity"));
        if (std.mem.eql(u8, sev, "error")) errors += 1;
        try tally.add(a, try proc.jsonText(a, proc.objGet(m, "ruleId")), sev);
    }
    tally.sortDesc();
    try job.say("{d} match(es) across {d} rule(s)", .{ tally.total(), tally.rows.items.len });
    for (tally.rows.items) |row| {
        try job.say("\n  {d:>6}  {s:<8} {s}", .{ row.n, row.second, row.first });
    }
    if (errors > 0) try job.say("\nerror-severity matches: {d}", .{errors});
    return errors == 0;
}

fn severityText(a: Allocator, sev: i64) ![]const u8 {
    assert(sev >= -1);
    assert(sev < 1000);
    if (sev < 0) return "?";
    return std.fmt.allocPrint(a, "{d}", .{sev});
}

/// Whole-repo zlinter: message counts, suppressed-message audit, and error messages.
pub fn zlinterSweep(job: *Job) !bool {
    assert(job.ctx.root.len > 0);
    assert(job.out.items.len == 0);
    const a = job.alloc();
    const r = try runSh(job, &.{ "sweep", "--format", "json" }, .{
        .cwd = job.ctx.root,
        .timeout_s = proc.t_long,
    });
    const doc = try proc.parseJsonBlob(job, r.stdout, "zlinter", r.stderr);
    const msgs = try suppression.zlinterMessages(job, doc, "messages");
    var counts: proc.Tally = .{};
    var errors: usize = 0;
    for (msgs) |m| {
        try counts.add(a, m.rule, try severityText(a, m.severity));
        if (m.severity == 2) errors += 1;
    }
    counts.sortDesc();
    try job.say("{d} message(s)", .{msgs.len});
    for (counts.rows.items) |row| {
        try job.say("\n  {d:>6}  sev{s} {s}", .{ row.n, row.second, row.first });
    }
    const problems = try reportSuppressed(job, doc);
    for (problems) |p| try job.say("\n{s}", .{p});
    if (errors == 0) return problems.len == 0;
    try job.say("\nerror-severity messages: {d}", .{errors});
    var shown: usize = 0;
    for (msgs) |m| {
        if (m.severity != 2 or shown == err_cap) continue;
        try job.say("\n  error {s}", .{try suppression.fmtMsg(a, m)});
        shown += 1;
    }
    return false;
}

/// Suppressed-message counts (flagging non-suppressible rules); returns audit problems.
fn reportSuppressed(job: *Job, doc: proc.Json) ![]const []const u8 {
    if (doc != .object) return job.fail("zlinter JSON root is not an object", .{});
    const a = job.alloc();
    const sup = try suppression.zlinterMessages(job, doc, "suppressedMessages");
    var counts: proc.Tally = .{};
    for (sup) |m| try counts.add(a, m.rule, "");
    counts.sortDesc();
    try job.say("\nsuppressed messages: {d}", .{sup.len});
    for (counts.rows.items) |row| {
        const note = if (suppression.isNonSuppressible(row.first)) non_suppressible_note else "";
        try job.say("\n  {d:>6}  {s}{s}", .{ row.n, row.first, note });
    }
    return suppression.auditSuppressions(job, doc, false);
}

/// Native Zig AST Type-3 clone detector over `src`.
pub fn astClonesSweep(job: *Job) !bool {
    assert(job.ctx.root.len > 0);
    assert(job.out.items.len == 0);
    const a = job.alloc();
    const r = try runSh(job, &.{
        "ast-clones", "--min-sim", "0.65", "--min-nodes", "25", "--min-lines", "8", "--top", "50",
        "src",
    }, .{
        .cwd = job.ctx.root,
        .timeout_s = proc.t_med,
    });
    try emit(job, try r.combined(a));
    return r.code == 0;
}

test "severity text maps unknown to a question mark" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    try std.testing.expectEqualStrings("?", try severityText(arena.allocator(), -1));
    try std.testing.expectEqualStrings("2", try severityText(arena.allocator(), 2));
}
