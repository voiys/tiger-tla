//! Data types and JSON baseline serialization for the `scale` tier.

const proc = @import("proc.zig");
const report = @import("report.zig");
const std = @import("std");
const Allocator = std.mem.Allocator;
const Stringify = std.json.Stringify;

pub const cpu_inflation_max: f64 = 1.35;
pub const rss_cap_factor: f64 = 1.25;
pub const rss_per_extra_worker_kb: f64 = 6.0 * 1024.0;
pub const jail_max_rss_kb: u64 = 500 * 1024;
pub const base_1w_regression_max: f64 = 1.15;
pub const base_1w_floor_ms: f64 = 50.0;
pub const base_1w_rss_factor: f64 = 1.25;
pub const base_1w_rss_add_mb: f64 = 16.0;

pub fn rssCapKb(rss_1w_kb: u64, workers: u32) f64 {
    std.debug.assert(workers >= 1);
    const extra: f64 = @floatFromInt(workers - 1);
    return rss_cap_factor * @as(f64, @floatFromInt(rss_1w_kb)) + rss_per_extra_worker_kb * extra;
}

pub fn isBadStatus(status: []const u8) bool {
    return std.mem.eql(u8, status, "timeout") or
        std.mem.eql(u8, status, "crash") or
        std.mem.eql(u8, status, "runtime_error");
}

pub fn isEarlyStopStatus(status: []const u8) bool {
    return std.mem.eql(u8, status, "invariant") or
        std.mem.eql(u8, status, "deadlock") or
        std.mem.eql(u8, status, "action_property");
}

pub const RawPoint = struct {
    status: []const u8,
    distinct: ?i64,
    generated: ?i64,
    depth: ?i64,
    init_distinct: ?i64,
    subtier: []const u8,
    wall_ms: f64,
    cpu_ms: f64,
    user_ms: f64,
    sys_ms: f64,
    peak_rss_kb: u64,
    rss_mb: f64,
    timed_out: bool,
    pmu: ?proc.Pmu,
};

pub const BaseAnchor = struct {
    wall_ms: ?f64 = null,
    rss_mb: ?f64 = null,
    ratio: ?f64 = null,
};

/// Evaluate a worker point against the 1-worker anchor.
pub fn evalPoint(class: WorkloadClass, base: RawPoint, cur: RawPoint, workers: u32) WorkerPoint {
    std.debug.assert(workers >= 1);
    const speedup = if (cur.wall_ms > 0.0 and base.wall_ms > 0.0)
        base.wall_ms / cur.wall_ms
    else
        0.0;
    const eff = speedup / @as(f64, @floatFromInt(workers));
    const min_eff = minEfficiency(class, workers);
    const eff_ok = workers == 1 or base.wall_ms < base_1w_floor_ms or eff >= min_eff;
    const cpu_ratio: ?f64 = if (workers == 1)
        1.0
    else if (base.user_ms > 0.0)
        cur.user_ms / base.user_ms
    else
        null;
    const cap_kb = rssCapKb(base.peak_rss_kb, workers);
    const rss_ok = workers == 1 or @as(f64, @floatFromInt(cur.peak_rss_kb)) <= cap_kb;
    const cpu_ok = workers == 1 or cpu_ratio == null or cpu_ratio.? <= cpu_inflation_max;
    return .{
        .workers = workers,
        .status = cur.status,
        .distinct = cur.distinct,
        .generated = cur.generated,
        .depth = cur.depth,
        .init_distinct = cur.init_distinct,
        .subtier = cur.subtier,
        .wall_ms = cur.wall_ms,
        .cpu_ms = cur.cpu_ms,
        .user_ms = cur.user_ms,
        .sys_ms = cur.sys_ms,
        .peak_rss_kb = cur.peak_rss_kb,
        .rss_mb = cur.rss_mb,
        .speedup_vs_1w = speedup,
        .efficiency = eff,
        .min_efficiency = min_eff,
        .eff_within_floor = eff_ok,
        .cpu_inflation_ratio = cpu_ratio,
        .rss_cap_kb = cap_kb,
        .rss_within_cap = rss_ok,
        .cpu_within_cap = cpu_ok,
        .pmu = cur.pmu,
    };
}

/// Anchor candidate 1w COST (wall time, RSS, parity) against a `--base` binary's 1w run.
pub fn checkBaseAnchor(
    a: Allocator,
    name: []const u8,
    base: RawPoint,
    cand: RawPoint,
    hard_fails: *std.ArrayList([]const u8),
) !BaseAnchor {
    if (isBadStatus(base.status) or !std.mem.eql(u8, base.status, cand.status)) {
        const msg = try std.fmt.allocPrint(a, "{s} base_1w: status={s} != cand_1w status={s}", .{
            name, base.status, cand.status,
        });
        try hard_fails.append(a, msg);
    } else if (base.depth != cand.depth) {
        const msg = try std.fmt.allocPrint(a, "{s} base_1w: depth={any} != cand_1w depth={any}", .{
            name, base.depth, cand.depth,
        });
        try hard_fails.append(a, msg);
    } else if (!isEarlyStopStatus(cand.status) and base.distinct != cand.distinct) {
        const msg = try std.fmt.allocPrint(
            a,
            "{s} base_1w: distinct={any} != cand_1w distinct={any}",
            .{ name, base.distinct, cand.distinct },
        );
        try hard_fails.append(a, msg);
    }
    const ratio: ?f64 = if (@max(cand.wall_ms, base.wall_ms) >= base_1w_floor_ms and
        base.wall_ms > 0.0)
        cand.wall_ms / base.wall_ms
    else
        null;
    if (ratio) |r| {
        if (r > base_1w_regression_max) {
            const msg = try std.fmt.allocPrint(
                a,
                "{s} base_1w: wall regressed {d:.2}x ({d:.1} -> {d:.1}ms)",
                .{ name, r, base.wall_ms, cand.wall_ms },
            );
            try hard_fails.append(a, msg);
        }
    }
    const rss_cap = @max(base.rss_mb * base_1w_rss_factor, base.rss_mb + base_1w_rss_add_mb);
    if (base.rss_mb > 0.0 and cand.rss_mb > rss_cap) {
        const msg = try std.fmt.allocPrint(a, "{s} base_1w: rss_mb spiked {d:.1}MB -> {d:.1}MB", .{
            name, base.rss_mb, cand.rss_mb,
        });
        try hard_fails.append(a, msg);
    }
    return .{ .wall_ms = base.wall_ms, .rss_mb = base.rss_mb, .ratio = ratio };
}

pub const WorkloadClass = enum {
    wide_bfs,
    giant_init,
    deep_narrow,
    liveness_action,

    pub fn text(self: WorkloadClass) []const u8 {
        return switch (self) {
            .wide_bfs => "wide_bfs",
            .giant_init => "giant_init",
            .deep_narrow => "deep_narrow",
            .liveness_action => "liveness_action",
        };
    }
};

/// Minimum parallel efficiency (`speedup / workers`) required per workload class.
pub fn minEfficiency(class: WorkloadClass, workers: u32) f64 {
    if (workers <= 1) return 0.0;
    if (workers == 2) {
        return switch (class) {
            .wide_bfs => 0.75,
            .giant_init, .liveness_action => 0.65,
            .deep_narrow => 0.55,
        };
    }
    if (workers <= 4) {
        return switch (class) {
            .wide_bfs => 0.70,
            .giant_init, .liveness_action => 0.55,
            .deep_narrow => 0.45,
        };
    }
    return switch (class) {
        .wide_bfs => 0.65,
        .giant_init, .liveness_action => 0.45,
        .deep_narrow => 0.35,
    };
}

pub const WorkerPoint = struct {
    workers: u32,
    status: []const u8,
    distinct: ?i64,
    generated: ?i64,
    depth: ?i64,
    init_distinct: ?i64,
    subtier: []const u8,
    wall_ms: f64,
    cpu_ms: f64,
    user_ms: f64,
    sys_ms: f64,
    peak_rss_kb: u64,
    rss_mb: f64,
    speedup_vs_1w: f64,
    efficiency: f64,
    min_efficiency: f64 = 0.0,
    eff_within_floor: bool = true,
    cpu_inflation_ratio: ?f64,
    rss_cap_kb: f64,
    rss_within_cap: bool,
    cpu_within_cap: bool,
    pmu: ?proc.Pmu = null,
};

pub const CaseReport = struct {
    class: WorkloadClass,
    name: []const u8,
    spec: []const u8,
    cfg: ?[]const u8,
    source: []const u8,
    base_1w_wall_ms: ?f64 = null,
    base_1w_rss_mb: ?f64 = null,
    cand_vs_base_1w: ?f64 = null,
    mcsherry_cost_workers: ?u32,
    parity_ok: bool,
    jail_ok: bool,
    points: []const WorkerPoint,
};

pub const JailSummary = struct {
    max_rss_kb: u64,
    rlimit_as_mode: []const u8,
    passed: bool,
    max_observed_rss_kb: u64,
};

pub const ScaleReport = struct {
    target: []const u8,
    build_mode: []const u8,
    git_sha: []const u8,
    machine: []const u8,
    host_cpus: usize,
    workers_list: []const u32,
    source: []const u8,
    enforce_scale: bool,
    jail: JailSummary,
    timestamp_utc: []const u8,
    hard_fails: usize,
    advisory_fails: usize,
    cases: []const CaseReport,
};

fn field(s: *Stringify, key: []const u8, value: anytype) !void {
    try s.objectField(key);
    try s.write(value);
}

fn writePmu(s: *Stringify, p: proc.Pmu) !void {
    try s.beginObject();
    if (p.context_switches) |v| try field(s, "context_switches", v);
    if (p.llc_misses) |v| try field(s, "llc_misses", v);
    if (p.instructions) |v| try field(s, "instructions", v);
    if (p.cycles) |v| try field(s, "cycles", v);
    if (p.branch_misses) |v| try field(s, "branch_misses", v);
    if (p.ipc) |v| try field(s, "ipc", v);
    if (p.ins_per_distinct) |v| try field(s, "ins_per_distinct", v);
    try s.endObject();
}

fn writePoint(s: *Stringify, pt: WorkerPoint) !void {
    try s.beginObject();
    try field(s, "workers", pt.workers);
    try field(s, "status", pt.status);
    try field(s, "distinct", pt.distinct);
    try field(s, "generated", pt.generated);
    try field(s, "depth", pt.depth);
    try field(s, "init_distinct", pt.init_distinct);
    try field(s, "subtier", pt.subtier);
    try field(s, "wall_ms", proc.roundTo(pt.wall_ms, 3));
    try field(s, "cpu_ms", proc.roundTo(pt.cpu_ms, 3));
    try field(s, "user_ms", proc.roundTo(pt.user_ms, 3));
    try field(s, "sys_ms", proc.roundTo(pt.sys_ms, 3));
    try field(s, "peak_rss_kb", pt.peak_rss_kb);
    try field(s, "rss_mb", proc.roundTo(pt.rss_mb, 2));
    try field(s, "speedup_vs_1w", proc.roundTo(pt.speedup_vs_1w, 3));
    try field(s, "efficiency", proc.roundTo(pt.efficiency, 3));
    try field(s, "min_efficiency", proc.roundTo(pt.min_efficiency, 3));
    try field(s, "eff_within_floor", pt.eff_within_floor);
    try field(
        s,
        "cpu_inflation_ratio",
        if (pt.cpu_inflation_ratio) |r| proc.roundTo(r, 3) else null,
    );
    try field(s, "rss_cap_kb", proc.roundTo(pt.rss_cap_kb, 1));
    try field(s, "rss_within_cap", pt.rss_within_cap);
    try field(s, "cpu_within_cap", pt.cpu_within_cap);
    try s.objectField("pmu");
    if (pt.pmu) |p| try writePmu(s, p) else try s.write(null);
    try s.endObject();
}

fn writeCase(s: *Stringify, c: CaseReport) !void {
    try s.beginObject();
    try field(s, "class", c.class.text());
    try field(s, "name", c.name);
    try field(s, "spec", c.spec);
    try field(s, "cfg", c.cfg);
    try field(s, "source", c.source);
    try field(
        s,
        "base_1w_wall_ms",
        if (c.base_1w_wall_ms) |v| proc.roundTo(v, 3) else null,
    );
    try field(
        s,
        "base_1w_rss_mb",
        if (c.base_1w_rss_mb) |v| proc.roundTo(v, 2) else null,
    );
    try field(
        s,
        "cand_vs_base_1w",
        if (c.cand_vs_base_1w) |v| proc.roundTo(v, 3) else null,
    );
    try field(s, "mcsherry_cost_workers", c.mcsherry_cost_workers);
    try field(s, "parity_ok", c.parity_ok);
    try field(s, "jail_ok", c.jail_ok);
    try s.objectField("points");
    try s.beginArray();
    for (c.points) |pt| try writePoint(s, pt);
    try s.endArray();
    try s.endObject();
}

/// Serialize a `ScaleReport` to pretty-printed, newline-terminated JSON.
pub fn render(a: Allocator, rep: ScaleReport) ![]u8 {
    var aw: std.Io.Writer.Allocating = .init(a);
    var s: Stringify = .{ .writer = &aw.writer, .options = .{ .whitespace = .indent_2 } };
    try s.beginObject();
    try field(&s, "schema_version", 1);
    try field(&s, "tier", "scale");
    try field(&s, "target", rep.target);
    try field(&s, "build_mode", rep.build_mode);
    try field(&s, "git_sha", rep.git_sha);
    try field(&s, "machine", rep.machine);
    try field(&s, "host_cpus", rep.host_cpus);
    try s.objectField("workers_list");
    try s.beginArray();
    for (rep.workers_list) |w| try s.write(w);
    try s.endArray();
    try field(&s, "source", rep.source);
    try field(&s, "enforce_scale", rep.enforce_scale);
    try s.objectField("jail");
    try s.beginObject();
    try field(&s, "max_rss_kb", rep.jail.max_rss_kb);
    try field(&s, "rlimit_as_mode", rep.jail.rlimit_as_mode);
    try field(&s, "passed", rep.jail.passed);
    try field(&s, "max_observed_rss_kb", rep.jail.max_observed_rss_kb);
    try s.endObject();
    try field(&s, "timestamp_utc", rep.timestamp_utc);
    try s.objectField("thresholds");
    try s.beginObject();
    try field(&s, "cpu_inflation_max", cpu_inflation_max);
    try field(&s, "rss_cap_factor", rss_cap_factor);
    try field(&s, "rss_per_extra_worker_kb", rss_per_extra_worker_kb);
    try field(&s, "base_1w_regression_max", base_1w_regression_max);
    try field(&s, "base_1w_floor_ms", base_1w_floor_ms);
    try field(&s, "base_1w_rss_factor", base_1w_rss_factor);
    try field(&s, "base_1w_rss_add_mb", base_1w_rss_add_mb);
    try s.endObject();
    try field(&s, "hard_fails", rep.hard_fails);
    try field(&s, "advisory_fails", rep.advisory_fails);
    try s.objectField("cases");
    try s.beginObject();
    for (rep.cases) |c| {
        try s.objectField(c.name);
        try writeCase(&s, c);
    }
    try s.endObject();
    try s.endObject();
    try aw.writer.writeAll("\n");
    return aw.toOwnedSlice();
}

/// Build the timestamp string used by `scale.zig`.
pub fn timestampUtc(a: Allocator, io: std.Io) ![]const u8 {
    return report.utcStamp(a, std.Io.Clock.real.now(io).toSeconds());
}

test "render produces valid JSON with jail, thresholds, and PMU counters" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const pts = [_]WorkerPoint{.{
        .workers = 1,
        .status = "ok",
        .distinct = 42,
        .generated = 84,
        .depth = 5,
        .init_distinct = 1,
        .subtier = "jit_pure",
        .wall_ms = 10.5,
        .cpu_ms = 9.2,
        .user_ms = 8.0,
        .sys_ms = 1.2,
        .peak_rss_kb = 12345,
        .rss_mb = 12.06,
        .speedup_vs_1w = 1.0,
        .efficiency = 1.0,
        .cpu_inflation_ratio = 1.0,
        .rss_cap_kb = 15431.25,
        .rss_within_cap = true,
        .cpu_within_cap = true,
        .pmu = .{ .context_switches = 3, .llc_misses = 100, .instructions = 9000 },
    }};
    const cases = [_]CaseReport{.{
        .class = .wide_bfs,
        .name = "wide_bfs/Test",
        .spec = "/s/T.tla",
        .cfg = "/s/T.cfg",
        .source = "examples",
        .mcsherry_cost_workers = null,
        .parity_ok = true,
        .jail_ok = true,
        .points = &pts,
    }};
    const text = try render(a, .{
        .target = "aarch64-macos",
        .build_mode = "safe",
        .git_sha = "abc1234",
        .machine = "Darwin arm64, 16 CPUs",
        .host_cpus = 16,
        .workers_list = &.{ 1, 2 },
        .source = "examples",
        .enforce_scale = false,
        .jail = .{
            .max_rss_kb = jail_max_rss_kb,
            .rlimit_as_mode = "unsupported_on_macos",
            .passed = true,
            .max_observed_rss_kb = 12345,
        },
        .timestamp_utc = "2026-12-21T00:00:00Z",
        .hard_fails = 0,
        .advisory_fails = 0,
        .cases = &cases,
    });
    const parsed = try std.json.parseFromSliceLeaky(proc.Json, a, text, .{});
    try std.testing.expectEqualStrings("scale", proc.strField(parsed, "tier").?);
    const jail = proc.objGet(parsed, "jail").?;
    try std.testing.expectEqual(@as(?i64, 512000), proc.intField(jail, "max_rss_kb"));
    const cases_obj = proc.objGet(parsed, "cases").?;
    const c_obj = proc.objGet(cases_obj, "wide_bfs/Test").?;
    try std.testing.expectEqualStrings("wide_bfs", proc.strField(c_obj, "class").?);
}

test "minEfficiency matches per-class worker floors" {
    try std.testing.expectEqual(@as(f64, 0.0), minEfficiency(.wide_bfs, 1));
    try std.testing.expectEqual(@as(f64, 0.75), minEfficiency(.wide_bfs, 2));
    try std.testing.expectEqual(@as(f64, 0.65), minEfficiency(.giant_init, 2));
    try std.testing.expectEqual(@as(f64, 0.55), minEfficiency(.deep_narrow, 2));
    try std.testing.expectEqual(@as(f64, 0.70), minEfficiency(.wide_bfs, 4));
    try std.testing.expectEqual(@as(f64, 0.55), minEfficiency(.liveness_action, 4));
    try std.testing.expectEqual(@as(f64, 0.45), minEfficiency(.deep_narrow, 4));
    try std.testing.expectEqual(@as(f64, 0.65), minEfficiency(.wide_bfs, 8));
    try std.testing.expectEqual(@as(f64, 0.45), minEfficiency(.giant_init, 8));
    try std.testing.expectEqual(@as(f64, 0.35), minEfficiency(.deep_narrow, 8));
}
