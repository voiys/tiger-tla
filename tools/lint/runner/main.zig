//! tiger-lint: unified lint orchestrator (ast-grep, zlinter, zwanzig, jscpd ratchet).
//!
//!   --mode precommit (--staged | --files f ...)   fast, scoped to changed files
//!   --mode sweep                                  whole-repo report
//!   --mode self-test                              prove the tooling itself still works
//!   --mode jscpd-ratchet (precommit|sweep|--update-baseline) [--baseline-from-ref REF] [...]
//!   --mode jscpd-history [--range RANGE] [--limit N]
//!   --mode ensure-zwanzig [-- zwanzig args ...]
//!   --mode zigmax                                 whole-repo non-Zig language policy
//!
//! Fail loud: a missing tool, a timeout, unparsable output or any violation makes the run
//! exit 1. Nothing is silently skipped except tools with no applicable files.

const std = @import("std");
const proc = @import("proc.zig");
const task = @import("task.zig");
const cli = @import("cli.zig");
const tools = @import("tools.zig");
const zwanzig = @import("zwanzig.zig");
const jscpd = @import("jscpd.zig");
const jscpd_radar = @import("jscpd_radar.zig");
const jscpd_report = @import("jscpd_report.zig");
const suppression = @import("suppression.zig");
const selftest = @import("selftest.zig");
const zigmax = @import("zigmax.zig");
const fix = @import("fix.zig");
const xfile_recursion = @import("xfile_recursion.zig");
const xfile_layers = @import("xfile_layers.zig");
const arch_rules = @import("arch_rules.zig");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const Job = proc.Job;
const Task = task.Task;
const Args = task.Args;

const baseline_rel = "tools/hygiene/jscpd-baseline.json";
const warn_cap: usize = 15;
const zwanzig_timeout_s: i64 = 600;

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const raw_args = try init.minimal.args.toSlice(arena);
    if (raw_args.len == 0) {
        try proc.printErr(init.io, "tiger-lint: error: empty argv\n{s}", .{cli.usage});
        std.process.exit(2);
    }
    const argv = try arena.alloc([]const u8, raw_args.len);
    for (raw_args, argv) |src, *dst| dst.* = src;
    var ctx: proc.Ctx = .{
        .gpa = init.gpa,
        .io = init.io,
        .environ = init.environ_map,
        .root = "",
    };
    var why: []const u8 = "";
    const parsed = cli.parse(arena, argv[1..], &why) catch |err| {
        try proc.printErr(init.io, "tiger-lint: error: {s}\n{s}", .{ why, cli.usage });
        std.process.exit(if (err == error.Usage) 2 else 1);
    };
    ctx.root = cli.findRoot(arena, init.io, init.environ_map) catch |err| {
        try proc.printErr(init.io, "tiger-lint: no repo root: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };
    try std.process.setCurrentPath(init.io, ctx.root);
    const code = dispatch(arena, &ctx, parsed) catch |err| {
        try proc.printErr(init.io, "tiger-lint: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };
    std.process.exit(code);
}

/// Run the selected mode; failures of the orchestration itself print to stderr and exit 1.
fn dispatch(a: Allocator, ctx: *const proc.Ctx, parsed: cli.Cli) !u8 {
    var job = Job.init(ctx);
    defer job.deinit();
    const result = switch (parsed.mode) {
        .precommit => modePrecommit(a, ctx, &job, parsed),
        .sweep => modeSweep(a, ctx),
        .self_test => modeSelfTest(a, ctx),
        .jscpd_ratchet => modeJscpd(&job, parsed.jscpd),
        .jscpd_history => modeJscpdHistory(&job, parsed.history),
        .ensure_zwanzig => modeEnsure(&job, parsed.passthrough),
        .zigmax => modeZigmax(&job),
        .fix => modeFix(&job, parsed),
        .xfile_recursion => modeXfileRecursion(&job),
        .xfile_layers => modeXfileLayers(&job),
        .arch_rules => modeArchRules(&job),
    };
    return result catch |err| {
        if (err != error.ToolFailure) return err;
        try proc.printErr(ctx.io, "{s}\n", .{job.out.items});
        return 1;
    };
}

// ---------------------------------------------------------------------------
// task wrappers
// ---------------------------------------------------------------------------

fn runAstGrep(job: *Job, args: *const Args) anyerror!bool {
    assert(args.files.len > 0);
    return tools.astGrepPrecommit(job, args.files, args.work_root);
}

fn runSuppression(job: *Job, args: *const Args) anyerror!bool {
    assert(args.files.len > 0);
    return suppression.auditFiles(job, args.files, args.work_root);
}

fn runZlinter(job: *Job, args: *const Args) anyerror!bool {
    assert(args.files.len > 0);
    return tools.zlinterPrecommit(job, args.files, args.work_root);
}

fn runZwanzig(job: *Job, args: *const Args) anyerror!bool {
    assert(args.files.len > 0);
    return zwanzig.precommit(job, args.files, args.work_root);
}

/// Baseline under `work_root` when present (so `--staged` reads the staged snapshot),
/// otherwise the live repo copy.
fn baselinePath(job: *Job, work_root: []const u8) ![]const u8 {
    assert(std.fs.path.isAbsolute(work_root));
    const a = job.alloc();
    const staged = try std.fs.path.join(a, &.{ work_root, baseline_rel });
    if (try proc.isFile(job, staged)) return staged;
    return std.fs.path.join(a, &.{ job.ctx.root, baseline_rel });
}

fn runJscpdPrecommit(job: *Job, args: *const Args) anyerror!bool {
    assert(args.files.len > 0);
    const baseline = try baselinePath(job, args.work_root);
    return jscpd.precommit(job, baseline, args.files, args.work_root);
}

fn runJscpdSweep(job: *Job, args: *const Args) anyerror!bool {
    assert(args.files.len == 0);
    return jscpd_report.runSweep(job, try baselinePath(job, job.ctx.root), null);
}

fn runZwanzigSweep(job: *Job, args: *const Args) anyerror!bool {
    assert(args.files.len == 0);
    return zwanzig.sweep(job);
}

fn runAstGrepSweep(job: *Job, args: *const Args) anyerror!bool {
    assert(args.files.len == 0);
    return tools.astGrepSweep(job);
}

fn runZlinterSweep(job: *Job, args: *const Args) anyerror!bool {
    assert(args.files.len == 0);
    return tools.zlinterSweep(job);
}

fn runAstClones(job: *Job, args: *const Args) anyerror!bool {
    assert(args.files.len == 0);
    return tools.astClonesSweep(job);
}

fn runSuppressionSweep(job: *Job, args: *const Args) anyerror!bool {
    assert(args.files.len == 0);
    return suppression.sweepAudit(job);
}

fn runZigmaxPrecommit(job: *Job, args: *const Args) anyerror!bool {
    assert(args.files.len > 0);
    return zigmax.auditFiles(job, args.files, args.work_root);
}

fn runZigmaxSweep(job: *Job, args: *const Args) anyerror!bool {
    assert(args.files.len == 0);
    return zigmax.sweep(job);
}

fn runXfilePrecommit(job: *Job, args: *const Args) anyerror!bool {
    assert(args.files.len > 0);
    return xfile_recursion.run(job, args.work_root);
}

fn runXfileSweep(job: *Job, args: *const Args) anyerror!bool {
    assert(args.files.len == 0);
    return xfile_recursion.run(job, job.ctx.root);
}

fn runLayersPrecommit(job: *Job, args: *const Args) anyerror!bool {
    assert(args.files.len > 0);
    return xfile_layers.run(job, args.work_root);
}

fn runLayersSweep(job: *Job, args: *const Args) anyerror!bool {
    assert(args.files.len == 0);
    return xfile_layers.run(job, job.ctx.root);
}

fn runArchPrecommit(job: *Job, args: *const Args) anyerror!bool {
    assert(args.files.len > 0);
    return arch_rules.run(job, args.work_root);
}

fn runArchSweep(job: *Job, args: *const Args) anyerror!bool {
    assert(args.files.len == 0);
    return arch_rules.run(job, job.ctx.root);
}

// ---------------------------------------------------------------------------
// report text
// ---------------------------------------------------------------------------

fn put(rep: *std.ArrayList(u8), a: Allocator, comptime fmt: []const u8, args: anytype) !void {
    try rep.print(a, fmt, args);
}

/// Tool summary table; returns whether every task passed.
fn summary(a: Allocator, rep: *std.ArrayList(u8), tasks: []const Task, wall_ms: i64) !bool {
    assert(tasks.len > 0);
    assert(wall_ms >= 0);
    try put(rep, a, "\n-- tool summary --\n", .{});
    var bad: std.ArrayList([]const u8) = .empty;
    for (tasks) |t| {
        const mark = if (t.ok) "ok  " else "FAIL";
        const ms: u64 = @intCast(@max(t.ms, 0));
        try put(rep, a, "  {s} {s:<18}{d:>7} ms\n", .{ mark, t.name, ms });
        if (!t.ok) try bad.append(a, t.name);
    }
    try put(rep, a, "  wall {d} ms\n", .{wall_ms});
    if (bad.items.len == 0) {
        try put(rep, a, "lint_runner: all clear\n", .{});
        return true;
    }
    try put(rep, a, "lint_runner: FAILED: {s}\n", .{try std.mem.join(a, ", ", bad.items)});
    return false;
}

/// `warn ` lines of passing tools (first 15 per tool).
fn warnings(a: Allocator, rep: *std.ArrayList(u8), tasks: []const Task) !void {
    for (tasks) |t| {
        if (!t.ok or t.output().len == 0) continue;
        var found: std.ArrayList([]const u8) = .empty;
        var it = std.mem.splitScalar(u8, t.output(), '\n');
        while (it.next()) |ln| {
            if (std.mem.startsWith(u8, ln, "warn ")) try found.append(a, ln);
        }
        if (found.items.len == 0) continue;
        try put(rep, a, "\n== {s} warnings ({d}) ==\n", .{ t.name, found.items.len });
        for (found.items[0..@min(found.items.len, warn_cap)]) |ln| {
            try put(rep, a, "  {s}\n", .{ln});
        }
        if (found.items.len > warn_cap) {
            try put(rep, a, "  ... and {d} more\n", .{found.items.len - warn_cap});
        }
    }
}

fn failures(a: Allocator, rep: *std.ArrayList(u8), tasks: []const Task) !void {
    assert(tasks.len > 0);
    for (tasks) |t| {
        if (t.ok) continue;
        try put(rep, a, "\n== {s} FAILED ==\n", .{t.name});
        if (t.err) |e| try put(rep, a, "error.{s}\n", .{@errorName(e)});
        const text = t.output();
        try put(rep, a, "{s}\n", .{if (text.len > 0) text else "(no output)"});
    }
}

fn flush(ctx: *const proc.Ctx, rep: *const std.ArrayList(u8)) !void {
    try proc.printOut(ctx.io, "{s}", .{rep.items});
}

fn runTasks(ctx: *const proc.Ctx, tasks: []Task) !i64 {
    assert(tasks.len > 0);
    const start = proc.nowMs(ctx.io);
    try task.runAll(tasks);
    return proc.nowMs(ctx.io) - start;
}

// ---------------------------------------------------------------------------
// modes
// ---------------------------------------------------------------------------

/// Repo-relative POSIX paths of `raw`, each required to exist under `work_root`.
fn normalize(job: *Job, raw: []const []const u8, work_root: []const u8) ![]const []const u8 {
    assert(raw.len > 0);
    const a = job.alloc();
    const prefix = try std.fmt.allocPrint(a, "{s}/", .{job.ctx.root});
    var out: std.ArrayList([]const u8) = .empty;
    for (raw) |f| {
        var rel: []const u8 = f;
        if (std.fs.path.isAbsolute(f)) {
            if (!std.mem.startsWith(u8, f, prefix)) {
                return job.fail("lint_runner: file outside repo: {s}", .{f});
            }
            rel = f[prefix.len..];
        }
        while (std.mem.startsWith(u8, rel, "./")) rel = rel[2..];
        if (!try proc.isFile(job, try std.fs.path.join(a, &.{ work_root, rel }))) {
            return job.fail("lint_runner: no such file: {s}", .{f});
        }
        try out.append(a, rel);
    }
    return out.items;
}

const Groups = struct {
    all: []const []const u8,
    ast: []const []const u8,
    zig: []const []const u8,
    src_zig: []const []const u8,
};

fn groupFiles(a: Allocator, files: []const []const u8) !Groups {
    assert(files.len > 0);
    assert(files[0].len > 0);
    var ast: std.ArrayList([]const u8) = .empty;
    var zig: std.ArrayList([]const u8) = .empty;
    var src_zig: std.ArrayList([]const u8) = .empty;
    for (files) |f| {
        const is_zig = std.mem.endsWith(u8, f, ".zig");
        if (suppression.isAuditExt(f)) try ast.append(a, f);
        if (is_zig) try zig.append(a, f);
        if (is_zig and std.mem.startsWith(u8, f, "src/")) try src_zig.append(a, f);
    }
    return .{ .all = files, .ast = ast.items, .zig = zig.items, .src_zig = src_zig.items };
}

fn precommitTasks(a: Allocator, ctx: *const proc.Ctx, g: Groups, work_root: []const u8) ![]Task {
    assert(g.all.len > 0);
    var tasks: std.ArrayList(Task) = .empty;
    const specs = [_]struct { name: []const u8, run: task.RunFn, files: []const []const u8 }{
        .{ .name = "zigmax", .run = runZigmaxPrecommit, .files = g.all },
        .{ .name = "ast-grep", .run = runAstGrep, .files = g.ast },
        .{ .name = "suppression-audit", .run = runSuppression, .files = g.ast },
        .{ .name = "zlinter", .run = runZlinter, .files = g.zig },
        .{ .name = "zwanzig", .run = runZwanzig, .files = g.zig },
        .{ .name = "jscpd-ratchet", .run = runJscpdPrecommit, .files = g.src_zig },
        .{ .name = "xfile-recursion", .run = runXfilePrecommit, .files = g.zig },
        .{ .name = "xfile-layers", .run = runLayersPrecommit, .files = g.src_zig },
        .{ .name = "arch-rules", .run = runArchPrecommit, .files = g.src_zig },
    };
    for (specs) |spec| {
        if (spec.files.len == 0) continue;
        const args = try a.create(Args);
        args.* = .{ .files = spec.files, .work_root = work_root };
        try tasks.append(a, Task.init(ctx, spec.name, spec.run, args));
    }
    return tasks.items;
}

fn modePrecommit(a: Allocator, ctx: *const proc.Ctx, job: *Job, parsed: cli.Cli) !u8 {
    assert(parsed.mode == .precommit);
    const raw = if (parsed.staged) try proc.gitStaged(job) else parsed.files;
    if (raw.len == 0) {
        try proc.printOut(ctx.io, "lint_runner: nothing to check (no staged files)\n", .{});
        return 0;
    }
    var check_zig = false;
    for (raw) |f| {
        if (std.mem.endsWith(u8, f, ".zig")) check_zig = true;
    }
    const wr: proc.WorkRoot = if (parsed.staged)
        try proc.stagedWorkRoot(job, raw, check_zig)
    else
        .{ .path = ctx.root, .is_temp = false };
    defer if (wr.is_temp) proc.removeTree(job, wr.path);
    const files = try normalize(job, raw, wr.path);
    const groups = try groupFiles(a, files);
    const tasks = try precommitTasks(a, ctx, groups, wr.path);
    if (tasks.len == 0) {
        const note = "lint_runner: {d} file(s), none applicable to any tool\n";
        try proc.printOut(ctx.io, note, .{files.len});
        return 0;
    }
    defer for (tasks) |*t| t.deinit();
    const wall = try runTasks(ctx, tasks);
    var rep: std.ArrayList(u8) = .empty;
    try warnings(a, &rep, tasks);
    try failures(a, &rep, tasks);
    const ok = try summary(a, &rep, tasks, wall);
    try flush(ctx, &rep);
    return if (ok) 0 else 1;
}

fn modeSweep(a: Allocator, ctx: *const proc.Ctx) !u8 {
    assert(!std.mem.endsWith(u8, ctx.root, "/"));
    const empty = try a.create(Args);
    empty.* = .{};
    const specs = [_]struct { name: []const u8, run: task.RunFn }{
        .{ .name = "ast-grep", .run = runAstGrepSweep },
        .{ .name = "zlinter", .run = runZlinterSweep },
        .{ .name = "zwanzig", .run = runZwanzigSweep },
        .{ .name = "jscpd-sweep", .run = runJscpdSweep },
        .{ .name = "ast-clones", .run = runAstClones },
        .{ .name = "suppression-audit", .run = runSuppressionSweep },
        .{ .name = "zigmax", .run = runZigmaxSweep },
        .{ .name = "xfile-recursion", .run = runXfileSweep },
        .{ .name = "xfile-layers", .run = runLayersSweep },
        .{ .name = "arch-rules", .run = runArchSweep },
    };
    const tasks = try a.alloc(Task, specs.len);
    for (specs, tasks) |spec, *slot| slot.* = Task.init(ctx, spec.name, spec.run, empty);
    defer for (tasks) |*t| t.deinit();
    const wall = try runTasks(ctx, tasks);
    var rep: std.ArrayList(u8) = .empty;
    for (tasks) |t| {
        const verdict = if (t.ok) "ok" else "FAIL";
        try put(&rep, a, "\n== {s} ({s}, {d} ms) ==\n", .{ t.name, verdict, t.ms });
        if (t.err) |e| try put(&rep, a, "error.{s}\n", .{@errorName(e)});
        try put(&rep, a, "{s}\n", .{if (t.output().len > 0) t.output() else "(no output)"});
    }
    const ok = try summary(a, &rep, tasks, wall);
    try flush(ctx, &rep);
    return if (ok) 0 else 1;
}

fn modeSelfTest(a: Allocator, ctx: *const proc.Ctx) !u8 {
    assert(std.fs.path.isAbsolute(ctx.root));
    const args = try a.create(Args);
    args.* = .{};
    const tasks = try selftest.build(a, ctx, args);
    defer for (tasks) |*t| t.deinit();
    const wall = try runTasks(ctx, tasks);
    var rep: std.ArrayList(u8) = .empty;
    for (tasks) |t| {
        if (!t.ok or t.output().len == 0) continue;
        const last = std.mem.lastIndexOfScalar(u8, std.mem.trimEnd(u8, t.output(), "\n"), '\n');
        const line = std.mem.trimEnd(u8, t.output(), "\n")[if (last) |i| i + 1 else 0..];
        try put(&rep, a, "[{s}] {s}\n", .{ t.name, line });
    }
    try failures(a, &rep, tasks);
    const ok = try summary(a, &rep, tasks, wall);
    try flush(ctx, &rep);
    return if (ok) 0 else 1;
}

fn modeJscpd(job: *Job, opts: cli.JscpdOpts) !u8 {
    assert(opts.files == null or opts.action == .precommit);
    const a = job.alloc();
    const root = job.ctx.root;
    const baseline = try cli.resolveAgainst(a, root, opts.baseline orelse baseline_rel);
    const scan_root = try cli.resolveAgainst(a, root, opts.root orelse ".");
    var json_out: ?[]const u8 = null;
    if (opts.json_out) |p| json_out = try cli.resolveAgainst(a, root, p);
    const ok = switch (opts.action) {
        .update_baseline => try jscpd_report.updateBaseline(job, baseline),
        .precommit => try jscpd.precommit(job, baseline, opts.files, scan_root),
        .sweep => try jscpd_report.runSweep(job, baseline, json_out),
    };
    if (opts.baseline_from_ref) |ref| {
        try jscpd_radar.runBaselineFromRef(job, ref, scan_root);
    }
    const text = std.mem.trimEnd(u8, job.out.items, "\n");
    try proc.printOut(job.ctx.io, "{s}\n", .{text});
    return if (ok) 0 else 1;
}

fn modeJscpdHistory(job: *Job, opts: cli.HistoryOpts) !u8 {
    assert(opts.range.len > 0);
    assert(opts.limit > 0);
    const ok = try jscpd_radar.runHistory(job, opts.range, opts.limit);
    const text = std.mem.trimEnd(u8, job.out.items, "\n");
    try proc.printOut(job.ctx.io, "{s}\n", .{text});
    return if (ok) 0 else 1;
}

/// Whole-repo non-Zig language policy (the sweep's zigmax lane, standalone so CI can call it).
fn modeZigmax(job: *Job) !u8 {
    assert(std.fs.path.isAbsolute(job.ctx.root));
    const ok = try zigmax.sweep(job);
    try proc.printOut(job.ctx.io, "{s}\n", .{std.mem.trimEnd(u8, job.out.items, "\n")});
    return if (ok) 0 else 1;
}

fn modeFix(job: *Job, parsed: cli.Cli) !u8 {
    assert(std.fs.path.isAbsolute(job.ctx.root));
    assert(parsed.mode == .fix);
    const files = if (parsed.staged) try proc.gitStaged(job) else parsed.files;
    if (parsed.staged and files.len == 0) {
        try proc.printOut(job.ctx.io, "lint_fix: nothing to fix (no staged files)\n", .{});
        return 0;
    }
    if (parsed.files_explicit and files.len == 0) {
        try proc.printOut(job.ctx.io, "lint_fix: nothing to fix (no files)\n", .{});
        return 0;
    }
    const ok = try fix.run(job, files);
    try proc.printOut(job.ctx.io, "{s}\n", .{std.mem.trimEnd(u8, job.out.items, "\n")});
    return if (ok) 0 else 1;
}

fn modeXfileRecursion(job: *Job) !u8 {
    assert(std.fs.path.isAbsolute(job.ctx.root));
    const ok = try xfile_recursion.run(job, job.ctx.root);
    try proc.printOut(job.ctx.io, "{s}\n", .{std.mem.trimEnd(u8, job.out.items, "\n")});
    return if (ok) 0 else 1;
}

fn modeXfileLayers(job: *Job) !u8 {
    assert(std.fs.path.isAbsolute(job.ctx.root));
    const ok = try xfile_layers.run(job, job.ctx.root);
    try proc.printOut(job.ctx.io, "{s}\n", .{std.mem.trimEnd(u8, job.out.items, "\n")});
    return if (ok) 0 else 1;
}

fn modeArchRules(job: *Job) !u8 {
    assert(std.fs.path.isAbsolute(job.ctx.root));
    const ok = try arch_rules.run(job, job.ctx.root);
    try proc.printOut(job.ctx.io, "{s}\n", .{std.mem.trimEnd(u8, job.out.items, "\n")});
    return if (ok) 0 else 1;
}

fn modeEnsure(job: *Job, passthrough: ?[]const []const u8) !u8 {
    const a = job.alloc();
    const binary = try zwanzig.resolve(job);
    const rest = passthrough orelse {
        try proc.printOut(job.ctx.io, "{s}\n", .{binary});
        return 0;
    };
    var argv: std.ArrayList([]const u8) = .empty;
    try argv.append(a, binary);
    try argv.appendSlice(a, rest);
    const r = try proc.run(job, argv.items, .{
        .cwd = job.ctx.root,
        .timeout_s = zwanzig_timeout_s,
    });
    try proc.printOut(job.ctx.io, "{s}", .{r.stdout});
    try proc.printErr(job.ctx.io, "{s}", .{r.stderr});
    return r.code;
}

fn testTask(ctx: *const proc.Ctx, name: []const u8, ok: bool, ms: i64, out: []const u8) !Task {
    assert(ms >= 0);
    const args = &Args{};
    var t = Task.init(ctx, name, runAstClones, args);
    t.ok = ok;
    t.ms = ms;
    t.ran = true;
    try t.job.out.appendSlice(t.job.alloc(), out);
    return t;
}

test "summary lists every tool and names the failures" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var env = std.process.Environ.Map.init(a);
    const ctx: proc.Ctx = .{ .gpa = a, .io = std.testing.io, .environ = &env, .root = "/tmp" };
    var tasks = [_]Task{
        try testTask(&ctx, "zlinter", true, 12, ""),
        try testTask(&ctx, "zwanzig", false, 7, "boom"),
    };
    var rep: std.ArrayList(u8) = .empty;
    const ok = try summary(a, &rep, &tasks, 42);
    try std.testing.expect(!ok);
    const want = "\n-- tool summary --\n  ok   zlinter                12 ms\n" ++
        "  FAIL zwanzig                 7 ms\n  wall 42 ms\nlint_runner: FAILED: zwanzig\n";
    try std.testing.expectEqualStrings(want, rep.items);
    var fails: std.ArrayList(u8) = .empty;
    try failures(a, &fails, &tasks);
    try std.testing.expectEqualStrings("\n== zwanzig FAILED ==\nboom\n", fails.items);
}

test "warnings cap at fifteen lines per passing tool" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var env = std.process.Environ.Map.init(a);
    const ctx: proc.Ctx = .{ .gpa = a, .io = std.testing.io, .environ = &env, .root = "/tmp" };
    var many: std.ArrayList(u8) = .empty;
    for (0..17) |i| try many.print(a, "warn src/a.zig:{d}:1 [x] y\n", .{i});
    try many.appendSlice(a, "error src/a.zig:1:1 [x] ignored\n");
    const tasks = [_]Task{try testTask(&ctx, "zlinter", true, 1, many.items)};
    var rep: std.ArrayList(u8) = .empty;
    try warnings(a, &rep, &tasks);
    try std.testing.expect(std.mem.indexOf(u8, rep.items, "== zlinter warnings (17) ==") != null);
    try std.testing.expect(std.mem.indexOf(u8, rep.items, "... and 2 more") != null);
    try std.testing.expect(std.mem.indexOf(u8, rep.items, "ignored") == null);
}

test "groupFiles routes files to the right lanes" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const files = [_][]const u8{ "src/a.zig", "tools/b.zig", "x.py", "README.md" };
    const g = try groupFiles(arena.allocator(), &files);
    try std.testing.expectEqual(@as(usize, 3), g.ast.len);
    try std.testing.expectEqual(@as(usize, 2), g.zig.len);
    try std.testing.expectEqual(@as(usize, 1), g.src_zig.len);
}

test "every runner module is reachable from the test root" {
    _ = @import("proc.zig");
    _ = @import("jsonx.zig");
    _ = @import("task.zig");
    _ = @import("cli.zig");
    _ = @import("tools.zig");
    _ = @import("suppression.zig");
    _ = @import("zwanzig.zig");
    _ = @import("jscpd.zig");
    _ = @import("jscpd_clones.zig");
    _ = @import("jscpd_lex.zig");
    _ = @import("jscpd_radar.zig");
    _ = @import("jscpd_sweep.zig");
    _ = @import("jscpd_report.zig");
    _ = @import("selftest.zig");
    _ = @import("zigmax.zig");
    _ = @import("fix.zig");
    _ = @import("xfile_ast.zig");
    _ = @import("xfile_recursion.zig");
    _ = @import("xfile_scc.zig");
    _ = @import("ast_fence_pins.zig");
    _ = @import("xfile_layers.zig");
    _ = @import("arch_rules.zig");
}
