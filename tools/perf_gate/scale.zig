//! The `scale` tier: 4-class multicore scaling sweep with parity, 500 MiB 1-CPU jail,
//! McSherry COST, parallel efficiency, CPU inflation, RSS cap, and Linux ARM-safe PMU.

const builtin = @import("builtin");
const models = @import("models.zig");
const pmu = @import("pmu.zig");
const proc = @import("proc.zig");
const report = @import("report.zig");
const scale_report = @import("scale_report.zig");
const std = @import("std");
const Allocator = std.mem.Allocator;
const Ctx = proc.Ctx;
const WorkloadClass = scale_report.WorkloadClass;
const WorkerPoint = scale_report.WorkerPoint;
const CaseReport = scale_report.CaseReport;
const RawPoint = scale_report.RawPoint;
const BaseAnchor = scale_report.BaseAnchor;

const default_workers = [_]u32{ 1, 2, 4, 8, 16, 32 };
const jail_rlimit_kb_str = "512000";
const bytes_per_mb: f64 = 1024.0 * 1024.0;

pub const Options = struct {
    bin: []const u8,
    base_bin: ?[]const u8 = null,
    holdout: []const u8,
    examples_dir: ?[]const u8 = null,
    cache_dir: ?[]const u8 = null,
    workers_list: ?[]const u32 = null,
    timeout_s: f64 = 120.0,
    enforce_scale: bool = false,
    record_baseline_path: ?[]const u8 = null,
    target: []const u8 = "unknown",
    build_mode: []const u8 = "unknown",
};

const SpecDef = struct {
    class: WorkloadClass,
    label: []const u8,
    ex_spec: []const u8,
    ex_cfg: []const u8,
    fallback_stem: []const u8,
};

const workload_defs = [_]SpecDef{
    .{
        .class = .wide_bfs,
        .label = "MCCheckpointCoordination",
        .ex_spec = "CheckpointCoordination/MCCheckpointCoordination.tla",
        .ex_cfg = "CheckpointCoordination/MCCheckpointCoordination.cfg",
        .fallback_stem = "LeaseRaftCas",
    },
    .{
        .class = .giant_init,
        .label = "MCBakery",
        .ex_spec = "Bakery-Boulangerie/MCBakery.tla",
        .ex_cfg = "Bakery-Boulangerie/MCBakery.cfg",
        .fallback_stem = "BranchingPlusCal",
    },
    .{
        .class = .deep_narrow,
        .label = "SlidingPuzzles",
        .ex_spec = "SlidingPuzzles/SlidingPuzzles.tla",
        .ex_cfg = "SlidingPuzzles/SlidingPuzzles.cfg",
        .fallback_stem = "TokenBucketRateLimit",
    },
    .{
        .class = .liveness_action,
        .label = "BufferedRandomAccessFile",
        .ex_spec = "braf/BufferedRandomAccessFile.tla",
        .ex_cfg = "braf/BufferedRandomAccessFile.cfg",
        .fallback_stem = "MultiWfFairness",
    },
};

const ResolvedCase = struct {
    class: WorkloadClass,
    name: []const u8,
    spec: []const u8,
    cfg: []const u8,
    source: []const u8,
};

const Fails = std.ArrayList([]const u8);

fn addFail(a: Allocator, fails: *Fails, comptime fmt: []const u8, args: anytype) !void {
    try fails.append(a, try std.fmt.allocPrint(a, fmt, args));
}

/// Python set repr of small integers: `{1, 2}`, or `set()` when empty.
fn setRepr(a: Allocator, vals: []const i64) ![]const u8 {
    if (vals.len == 0) return "set()";
    const sorted = try a.dupe(i64, vals);
    std.mem.sort(i64, sorted, {}, std.sort.asc(i64));
    var buf: std.ArrayList(u8) = .empty;
    try buf.append(a, '{');
    for (sorted, 0..) |v, i| {
        if (i > 0) try buf.appendSlice(a, ", ");
        try buf.print(a, "{d}", .{v});
    }
    try buf.append(a, '}');
    return buf.items;
}

/// Resolve workers list: default `{1,2,4,8,16,32}` clamped to host CPUs, or sorted override
/// with `1` always present as the baseline anchor.
pub fn resolveWorkers(a: Allocator, override: ?[]const u32, host_cpus: usize) ![]const u32 {
    std.debug.assert(host_cpus >= 1);
    const cap: u32 = @intCast(@min(host_cpus, std.math.maxInt(u32)));
    var list: std.ArrayList(u32) = .empty;
    if (override) |custom| {
        for (custom) |w| {
            if (w == 0) continue;
            if (std.mem.indexOfScalar(u32, list.items, w) == null) try list.append(a, w);
        }
    } else {
        for (default_workers) |w| {
            if (w <= cap) try list.append(a, w);
        }
    }
    if (std.mem.indexOfScalar(u32, list.items, 1) == null) try list.append(a, 1);
    std.mem.sort(u32, list.items, {}, std.sort.asc(u32));
    return list.items;
}

fn isBadStatus(status: []const u8) bool {
    return scale_report.isBadStatus(status);
}

fn isEarlyStopStatus(status: []const u8) bool {
    return scale_report.isEarlyStopStatus(status);
}

fn rlimitAsMode() []const u8 {
    return switch (builtin.os.tag) {
        .linux => "enforced_ulimit_v_512000k",
        .macos => "unsupported_on_macos",
        else => "unsupported_on_platform",
    };
}

fn findExamplesSpecs(ctx: *const Ctx, o: Options) !?[]const u8 {
    if (o.examples_dir) |ex| {
        const specs = try std.fs.path.join(ctx.a, &.{ ex, "specifications" });
        if (try proc.exists(ctx, specs)) return specs;
        return null;
    }
    const base = o.cache_dir orelse models.defaultCacheDir(ctx) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
    const specs = try std.fs.path.join(ctx.a, &.{ base, "Examples", "specifications" });
    if (try proc.exists(ctx, specs)) return specs;
    return null;
}

fn resolveWorkloads(ctx: *const Ctx, o: Options) !struct {
    cases: []const ResolvedCase,
    source: []const u8,
} {
    const specs_dir = try findExamplesSpecs(ctx, o);
    var use_examples = specs_dir != null;
    if (specs_dir) |dir| {
        for (workload_defs) |def| {
            const sp = try std.fs.path.join(ctx.a, &.{ dir, def.ex_spec });
            const cf = try std.fs.path.join(ctx.a, &.{ dir, def.ex_cfg });
            if (!try proc.exists(ctx, sp) or !try proc.exists(ctx, cf)) {
                use_examples = false;
                break;
            }
        }
    }
    const out = try ctx.a.alloc(ResolvedCase, workload_defs.len);
    for (workload_defs, out) |def, *slot| {
        if (use_examples) {
            const dir = specs_dir.?;
            slot.* = .{
                .class = def.class,
                .name = try std.fmt.allocPrint(ctx.a, "{s}/{s}", .{ def.class.text(), def.label }),
                .spec = try std.fs.path.join(ctx.a, &.{ dir, def.ex_spec }),
                .cfg = try std.fs.path.join(ctx.a, &.{ dir, def.ex_cfg }),
                .source = "examples",
            };
        } else {
            const files = try models.holdoutFiles(ctx, o.holdout, def.fallback_stem);
            slot.* = .{
                .class = def.class,
                .name = try std.fmt.allocPrint(
                    ctx.a,
                    "{s}/{s}",
                    .{ def.class.text(), def.fallback_stem },
                ),
                .spec = files.spec,
                .cfg = files.cfg,
                .source = "holdout_fallback",
            };
        }
    }
    return .{
        .cases = out,
        .source = if (use_examples) "examples" else "holdout_fallback",
    };
}

fn runOne(
    ctx: *const Ctx,
    bin: []const u8,
    c: ResolvedCase,
    workers: u32,
    timeout_s: f64,
    jail_rlimit: bool,
    pmu_ok: bool,
) !RawPoint {
    const ca: proc.CaseArgs = .{
        .bin = bin,
        .spec = c.spec,
        .cfg = c.cfg,
        .workers = workers,
        .timeout_s = timeout_s,
    };
    const base_argv = try proc.buildArgv(ctx.a, ca);
    const argv = if (jail_rlimit and builtin.os.tag == .linux) blk: {
        const prefix = [_][]const u8{
            "/bin/sh", "-c", "ulimit -v " ++ jail_rlimit_kb_str ++ " && exec \"$@\"", "sh",
        };
        break :blk try std.mem.concat(ctx.a, []const u8, &.{ &prefix, base_argv });
    } else base_argv;
    const cwd = std.fs.path.dirname(c.spec) orelse ".";
    const m = try proc.measure(ctx, argv, cwd, timeout_s);
    const parsed = try proc.parsePerfJson(ctx.a, m.output);
    const p: proc.Json = parsed orelse .null;
    const perf: proc.Json = if (parsed) |obj| (proc.objGet(obj, "perf") orelse .null) else .null;
    const status = if (m.timed_out) "timeout" else proc.strField(p, "status") orelse "crash";
    const distinct = proc.intField(p, "distinct");
    const pmu_res: ?proc.Pmu = if (pmu_ok and !m.timed_out and !isBadStatus(status))
        try pmu.measureScale(ctx, base_argv, cwd, timeout_s, distinct)
    else
        null;
    return .{
        .status = status,
        .distinct = distinct,
        .generated = proc.intField(p, "generated"),
        .depth = proc.intField(p, "depth"),
        .init_distinct = proc.intField(p, "init_distinct"),
        .subtier = proc.strField(perf, "subtier") orelse "?",
        .wall_ms = m.wall_ms,
        .cpu_ms = m.cpu_ms,
        .user_ms = m.user_ms,
        .sys_ms = m.sys_ms,
        .peak_rss_kb = m.peak_rss_kb,
        .rss_mb = @as(f64, @floatFromInt(m.peak_rss_kb * 1024)) / bytes_per_mb,
        .timed_out = m.timed_out,
        .pmu = pmu_res,
    };
}

/// Evaluate a worker point against the 1-worker anchor.
pub const evalPoint = scale_report.evalPoint;

fn formatPmuTag(a: Allocator, maybe_pmu: ?proc.Pmu) ![]const u8 {
    const p = maybe_pmu orelse return "";
    var buf: std.ArrayList(u8) = .empty;
    if (p.context_switches) |v| try buf.print(a, " cs={d}", .{v});
    if (p.llc_misses) |v| try buf.print(a, " llc={d}", .{v});
    if (p.instructions) |v| try buf.print(a, " ins={d}", .{v});
    return buf.items;
}

fn recordUnique(a: Allocator, list: *std.ArrayList(i64), val: i64) !void {
    if (std.mem.indexOfScalar(i64, list.items, val) == null) try list.append(a, val);
}

fn checkParityPoint(
    a: Allocator,
    name: []const u8,
    w: u32,
    anchor: RawPoint,
    raw: RawPoint,
    seen: *ParitySeen,
    hard_fails: *Fails,
) !bool {
    var ok = true;
    if (isBadStatus(raw.status)) {
        ok = false;
        try addFail(a, hard_fails, "{s} w={d}: status={s}", .{ name, w, raw.status });
    } else if (!std.mem.eql(u8, raw.status, anchor.status)) {
        ok = false;
        try addFail(a, hard_fails, "{s} w={d}: status={s} != 1w status={s}", .{
            name, w, raw.status, anchor.status,
        });
    }
    if (raw.distinct) |d| {
        try recordUnique(a, &seen.distinct, d);
    } else {
        ok = false;
        try addFail(a, hard_fails, "{s} w={d}: missing distinct count", .{ name, w });
    }
    if (raw.generated) |g| {
        try recordUnique(a, &seen.generated, g);
    } else {
        ok = false;
        try addFail(a, hard_fails, "{s} w={d}: missing generated count", .{ name, w });
    }
    if (raw.depth) |dp| {
        try recordUnique(a, &seen.depth, dp);
    } else {
        ok = false;
        try addFail(a, hard_fails, "{s} w={d}: missing depth", .{ name, w });
    }
    return ok;
}

fn checkScaleCaps(
    a: Allocator,
    class: WorkloadClass,
    name: []const u8,
    pt: WorkerPoint,
    enforce: bool,
    hard_fails: *Fails,
    advisory_fails: *Fails,
) !void {
    const sink = if (enforce) hard_fails else advisory_fails;
    if (!pt.eff_within_floor) {
        try addFail(a, sink, "{s} w={d}: efficiency={d:.2} < floor {d:.2} (class={s})", .{
            name, pt.workers, pt.efficiency, pt.min_efficiency, class.text(),
        });
    }
    if (!pt.cpu_within_cap) {
        try addFail(a, sink, "{s} w={d}: cpu_inflation={d:.2}x > {d:.2}x", .{
            name, pt.workers, pt.cpu_inflation_ratio.?, scale_report.cpu_inflation_max,
        });
    }
    if (!pt.rss_within_cap) {
        try addFail(a, sink, "{s} w={d}: peak_rss_kb={d} > cap {d:.0}", .{
            name, pt.workers, pt.peak_rss_kb, pt.rss_cap_kb,
        });
    }
}

fn printPointLine(ctx: *const Ctx, pt: WorkerPoint) !void {
    const cpu_s = if (pt.cpu_inflation_ratio) |r|
        try std.fmt.allocPrint(ctx.a, "{d:.2}x", .{r})
    else
        "n/a";
    const pmu_tag = try formatPmuTag(ctx.a, pt.pmu);
    try proc.out(
        ctx,
        "    {d:>2}w wall={d:>7.1}ms user={d:>7.1}ms sys={d:>6.1}ms eff={d:.2} " ++
            "infl={s:>5} rss={d:>6.1}MB ({d}KB) st={s}{s}\n",
        .{
            pt.workers, pt.wall_ms, pt.user_ms,     pt.sys_ms, pt.efficiency,
            cpu_s,      pt.rss_mb,  pt.peak_rss_kb, pt.status, pmu_tag,
        },
    );
}

fn checkParitySummary(
    a: Allocator,
    name: []const u8,
    anchor_status: []const u8,
    seen_distinct: []const i64,
    seen_generated: []const i64,
    seen_depth: []const i64,
    hard_fails: *Fails,
) !bool {
    var ok = true;
    if (seen_depth.len != 1) {
        ok = false;
        try addFail(a, hard_fails, "{s}: depth varied across workers: {s}", .{
            name, try setRepr(a, seen_depth),
        });
    }
    if (isEarlyStopStatus(anchor_status)) return ok;
    if (seen_distinct.len != 1) {
        ok = false;
        try addFail(a, hard_fails, "{s}: distinct varied across workers: {s}", .{
            name, try setRepr(a, seen_distinct),
        });
    }
    if (seen_generated.len != 1) {
        ok = false;
        try addFail(a, hard_fails, "{s}: generated varied across workers: {s}", .{
            name, try setRepr(a, seen_generated),
        });
    }
    return ok;
}

const checkBaseAnchor = scale_report.checkBaseAnchor;

fn checkJailPoint(
    a: Allocator,
    name: []const u8,
    raw: RawPoint,
    hard_fails: *Fails,
    max_jail_rss_kb: *u64,
) !bool {
    max_jail_rss_kb.* = @max(max_jail_rss_kb.*, raw.peak_rss_kb);
    if (raw.peak_rss_kb > scale_report.jail_max_rss_kb) {
        try addFail(a, hard_fails, "{s} 1w jail: peak_rss_kb={d} > {d} (500 MiB)", .{
            name, raw.peak_rss_kb, scale_report.jail_max_rss_kb,
        });
        return false;
    }
    return !isBadStatus(raw.status);
}

fn formatBaseTag(a: Allocator, ba: BaseAnchor) ![]const u8 {
    const bw = ba.wall_ms orelse return "";
    const ratio_s = if (ba.ratio) |r|
        try std.fmt.allocPrint(a, "{d:.2}x", .{r})
    else
        "n/a";
    return std.fmt.allocPrint(a, "  base_1w={d:.1}ms ({s}) base_rss={d:.1}MB", .{
        bw, ratio_s, ba.rss_mb orelse 0.0,
    });
}

const ParitySeen = struct {
    distinct: std.ArrayList(i64) = .empty,
    generated: std.ArrayList(i64) = .empty,
    depth: std.ArrayList(i64) = .empty,
};

fn printCaseSummary(
    ctx: *const Ctx,
    cost_workers: ?u32,
    parity_ok: bool,
    jail_ok: bool,
    ba: BaseAnchor,
) !void {
    const a = ctx.a;
    const cost_s = if (cost_workers) |cw| try std.fmt.allocPrint(a, "{d}w", .{cw}) else "none";
    try proc.out(ctx, "    COST(vs 1w)={s}  parity={s}  jail_500MB={s}{s}\n", .{
        cost_s,
        if (parity_ok) "ok" else "FAIL",
        if (jail_ok) "ok" else "FAIL",
        try formatBaseTag(a, ba),
    });
}

fn runCase(
    ctx: *const Ctx,
    o: Options,
    workers: []const u32,
    pmu_ok: bool,
    c: ResolvedCase,
    hard_fails: *Fails,
    advisory_fails: *Fails,
    max_jail_rss_kb: *u64,
) !CaseReport {
    const a = ctx.a;
    var points: std.ArrayList(WorkerPoint) = .empty;
    var seen: ParitySeen = .{};
    var base: ?RawPoint = null;
    var ba: BaseAnchor = .{};
    var parity_ok = true;
    var jail_ok = true;
    var cost_workers: ?u32 = null;

    try proc.out(ctx, "  [{s}] {s} (source={s})\n", .{ c.class.text(), c.name, c.source });
    for (workers) |w| {
        const raw = try runOne(ctx, o.bin, c, w, o.timeout_s, w == 1, pmu_ok);
        if (w == 1) {
            base = raw;
            if (!try checkJailPoint(a, c.name, raw, hard_fails, max_jail_rss_kb)) jail_ok = false;
            if (o.base_bin) |bb| {
                const b_raw = try runOne(ctx, bb, c, 1, o.timeout_s, true, false);
                ba = try checkBaseAnchor(a, c.name, b_raw, raw, hard_fails);
            }
        }
        const ok = try checkParityPoint(a, c.name, w, base.?, raw, &seen, hard_fails);
        parity_ok = parity_ok and ok;
        const pt = evalPoint(c.class, base.?, raw, w);
        if (w > 1 and cost_workers == null and pt.wall_ms < base.?.wall_ms) cost_workers = w;
        try checkScaleCaps(a, c.class, c.name, pt, o.enforce_scale, hard_fails, advisory_fails);
        try points.append(a, pt);
        try printPointLine(ctx, pt);
    }
    const sum_ok = try checkParitySummary(
        a,
        c.name,
        base.?.status,
        seen.distinct.items,
        seen.generated.items,
        seen.depth.items,
        hard_fails,
    );
    parity_ok = parity_ok and sum_ok;
    try printCaseSummary(ctx, cost_workers, parity_ok, jail_ok, ba);
    return .{
        .class = c.class,
        .name = c.name,
        .spec = c.spec,
        .cfg = c.cfg,
        .source = c.source,
        .base_1w_wall_ms = ba.wall_ms,
        .base_1w_rss_mb = ba.rss_mb,
        .cand_vs_base_1w = ba.ratio,
        .mcsherry_cost_workers = cost_workers,
        .parity_ok = parity_ok,
        .jail_ok = jail_ok,
        .points = points.items,
    };
}

fn formatWorkers(a: Allocator, workers: []const u32) ![]const u8 {
    var buf: std.ArrayList(u8) = .empty;
    try buf.append(a, '[');
    for (workers, 0..) |w, i| {
        if (i > 0) try buf.appendSlice(a, ", ");
        try buf.print(a, "{d}", .{w});
    }
    try buf.append(a, ']');
    return buf.items;
}

fn maybeWriteBaseline(
    ctx: *const Ctx,
    o: Options,
    host_cpus: usize,
    workers: []const u32,
    source: []const u8,
    rlimit_mode: []const u8,
    max_jail_rss_kb: u64,
    hard_fails: usize,
    advisory_fails: usize,
    cases: []const CaseReport,
) !void {
    const out_path = o.record_baseline_path orelse return;
    const json = try scale_report.render(ctx.a, .{
        .target = o.target,
        .build_mode = o.build_mode,
        .git_sha = report.gitSha(ctx),
        .machine = try report.machineString(ctx.a, host_cpus),
        .host_cpus = host_cpus,
        .workers_list = workers,
        .source = source,
        .enforce_scale = o.enforce_scale,
        .jail = .{
            .max_rss_kb = scale_report.jail_max_rss_kb,
            .rlimit_as_mode = rlimit_mode,
            .passed = max_jail_rss_kb <= scale_report.jail_max_rss_kb,
            .max_observed_rss_kb = max_jail_rss_kb,
        },
        .timestamp_utc = try scale_report.timestampUtc(ctx.a, ctx.io),
        .hard_fails = hard_fails,
        .advisory_fails = advisory_fails,
        .cases = cases,
    });
    try proc.writeFile(ctx, out_path, json);
    try proc.out(ctx, "Wrote scale baseline: {s}\n", .{out_path});
}

/// Run the 4-class scaling sweep. Parity and the 500 MiB 1-CPU jail always fail loud;
/// CPU inflation and RSS-cap checks fail only with `--enforce-scale`.
pub fn run(ctx: *const Ctx, o: Options) !u8 {
    const a = ctx.a;
    const host_cpus = std.Thread.getCpuCount() catch |e| {
        return proc.fatal(ctx, "cannot count CPUs: {s}", .{@errorName(e)});
    };
    const workers = try resolveWorkers(a, o.workers_list, host_cpus);
    const resolved = try resolveWorkloads(ctx, o);
    const pmu_ok = try pmu.available(ctx);
    const rlimit_mode = rlimitAsMode();
    var hard_fails: Fails = .empty;
    var advisory_fails: Fails = .empty;
    var case_reports: std.ArrayList(CaseReport) = .empty;
    var max_jail_rss_kb: u64 = 0;

    try proc.out(
        ctx,
        "=== Scale tier ({s}, host_cpus={d}, workers={s}, source={s}, enforce={s}, " ++
            "rlimit_as={s}, pmu={s}) ===\n",
        .{
            o.bin,
            host_cpus,
            try formatWorkers(a, workers),
            resolved.source,
            if (o.enforce_scale) "true" else "false",
            rlimit_mode,
            if (pmu_ok) "on" else "skip",
        },
    );
    for (resolved.cases) |c| {
        try case_reports.append(
            a,
            try runCase(ctx, o, workers, pmu_ok, c, &hard_fails, &advisory_fails, &max_jail_rss_kb),
        );
    }
    try maybeWriteBaseline(
        ctx,
        o,
        host_cpus,
        workers,
        resolved.source,
        rlimit_mode,
        max_jail_rss_kb,
        hard_fails.items.len,
        advisory_fails.items.len,
        case_reports.items,
    );
    for (advisory_fails.items) |msg| try proc.out(ctx, "ADVISORY: {s}\n", .{msg});
    if (hard_fails.items.len == 0) {
        try proc.out(ctx, "PASS: scale tier green ({d} advisory).\n", .{advisory_fails.items.len});
        return 0;
    }
    for (hard_fails.items) |msg| try proc.out(ctx, "FAIL: {s}\n", .{msg});
    return 1;
}

test "setRepr prints Python set literals in ascending order" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try std.testing.expectEqualStrings("set()", try setRepr(a, &.{}));
    try std.testing.expectEqualStrings("{13464}", try setRepr(a, &.{13464}));
    try std.testing.expectEqualStrings("{1, 2}", try setRepr(a, &.{ 2, 1 }));
}

test "resolveWorkers clamps defaults to host CPUs and preserves 1w anchor" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try std.testing.expectEqualSlices(u32, &.{ 1, 2, 4, 8, 16 }, try resolveWorkers(a, null, 16));
    try std.testing.expectEqualSlices(u32, &.{ 1, 2, 4 }, try resolveWorkers(a, null, 6));
    const want_list = &.{ 1, 2, 4, 8 };
    try std.testing.expectEqualSlices(u32, want_list, try resolveWorkers(a, &.{ 8, 2, 4 }, 16));
}

test "evalPoint computes efficiency, CPU inflation, and RSS cap accurately" {
    const base: RawPoint = .{
        .status = "ok",
        .distinct = 100,
        .generated = 200,
        .depth = 10,
        .init_distinct = 1,
        .subtier = "jit_pure",
        .wall_ms = 1000.0,
        .cpu_ms = 1000.0,
        .user_ms = 900.0,
        .sys_ms = 100.0,
        .peak_rss_kb = 100_000,
        .rss_mb = 97.66,
        .timed_out = false,
        .pmu = null,
    };
    var good = base;
    good.wall_ms = 500.0;
    good.user_ms = 1080.0; // 1.20x <= 1.35x
    good.peak_rss_kb = 130_000; // <= 125_000 + 6_144 = 131_144
    const pg = evalPoint(.wide_bfs, base, good, 2);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), pg.speedup_vs_1w, 0.001);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), pg.efficiency, 0.001);
    try std.testing.expect(pg.eff_within_floor and pg.cpu_within_cap and pg.rss_within_cap);

    var bad = base;
    bad.wall_ms = 700.0; // speedup 1.43x, eff 0.71 < 0.75 (wide_bfs 2w)
    bad.user_ms = 1350.0; // 1.50x > 1.35x
    bad.peak_rss_kb = 140_000; // > 131_144
    const pb = evalPoint(.wide_bfs, base, bad, 2);
    try std.testing.expect(!pb.eff_within_floor);
    try std.testing.expect(!pb.cpu_within_cap);
    try std.testing.expect(!pb.rss_within_cap);
}

test "early-stop depth parity, base anchor rejection, and efficiency floor enforcement" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var fails: Fails = .empty;
    var adv: Fails = .empty;
    const r1 = try checkParitySummary(
        a,
        "inv",
        "invariant",
        &.{ 10, 12 },
        &.{ 20, 22 },
        &.{117},
        &fails,
    );
    const r2 = try checkParitySummary(
        a,
        "inv",
        "invariant",
        &.{ 10, 12 },
        &.{ 20, 22 },
        &.{ 117, 118 },
        &fails,
    );
    const r3 = try checkParitySummary(a, "ok", "ok", &.{ 10, 11 }, &.{20}, &.{10}, &fails);
    try std.testing.expect(r1 and !r2 and !r3);
    try std.testing.expectEqual(@as(usize, 2), fails.items.len);

    const b1: RawPoint = .{
        .status = "ok",
        .distinct = 100,
        .generated = 200,
        .depth = 10,
        .init_distinct = 1,
        .subtier = "jit_pure",
        .wall_ms = 100.0,
        .cpu_ms = 100.0,
        .user_ms = 90.0,
        .sys_ms = 10.0,
        .peak_rss_kb = 50_000,
        .rss_mb = 50.0,
        .timed_out = false,
        .pmu = null,
    };
    var c1 = b1;
    c1.wall_ms = 125.0;
    c1.rss_mb = 70.0;
    fails.clearRetainingCapacity();
    _ = try checkBaseAnchor(a, "t", b1, c1, &fails);
    try std.testing.expectEqual(@as(usize, 2), fails.items.len);

    var slow = b1;
    slow.wall_ms = 90.0;
    const pt = evalPoint(.wide_bfs, b1, slow, 2);
    fails.clearRetainingCapacity();
    try checkScaleCaps(a, .wide_bfs, "t", pt, false, &fails, &adv);
    try std.testing.expectEqual(@as(usize, 0), fails.items.len);
    try std.testing.expectEqual(@as(usize, 1), adv.items.len);
    try checkScaleCaps(a, .wide_bfs, "t", pt, true, &fails, &adv);
    try std.testing.expectEqual(@as(usize, 1), fails.items.len);
}
