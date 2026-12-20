//! Gate findings, median/geomean math, the JSON report, verdict printing and the
//! `--diff-baseline` markdown scorecard.

const std = @import("std");
const assert = std.debug.assert;
const proc = @import("proc.zig");
const Allocator = std.mem.Allocator;
const Json = proc.Json;
const Res = proc.Res;
const Ctx = proc.Ctx;
const Stringify = std.json.Stringify;
const builtin = @import("builtin");

const wins_shown: usize = 15;
const warns_shown: usize = 20;
const fails_shown: usize = 40;
const diff_rows: usize = 10;
const diff_min_cpu_ms: f64 = 25.0;
const diff_min_rss_gain_mb: f64 = 5.0;
const ratio_floor: f64 = 1.0e-6;

const List = std.ArrayList([]const u8);

/// Hard failures, warnings and improvements collected while the gate runs.
pub const Findings = struct {
    a: Allocator,
    fails: List = .empty,
    warns: List = .empty,
    wins: List = .empty,

    pub fn init(a: Allocator) Findings {
        return .{ .a = a };
    }

    fn push(self: *Findings, list: *List, comptime fmt: []const u8, args: anytype) !void {
        try list.append(self.a, try std.fmt.allocPrint(self.a, fmt, args));
    }

    pub fn fail(self: *Findings, comptime fmt: []const u8, args: anytype) !void {
        try self.push(&self.fails, fmt, args);
    }

    pub fn warn(self: *Findings, comptime fmt: []const u8, args: anytype) !void {
        try self.push(&self.warns, fmt, args);
    }

    pub fn win(self: *Findings, comptime fmt: []const u8, args: anytype) !void {
        try self.push(&self.wins, fmt, args);
    }
};

// ---------------------------------------------------------------------------
// math
// ---------------------------------------------------------------------------

/// `statistics.median`: the middle value, or the mean of the two middle values.
pub fn median(a: Allocator, vals: []const f64) !f64 {
    assert(vals.len > 0);
    const sorted = try a.dupe(f64, vals);
    std.mem.sort(f64, sorted, {}, std.sort.asc(f64));
    const mid = sorted.len / 2;
    if (sorted.len % 2 == 1) return sorted[mid];
    return (sorted[mid - 1] + sorted[mid]) / 2.0;
}

/// `int(statistics.median(vals))` for non-negative integers.
pub fn medianU64(a: Allocator, vals: []const u64) !u64 {
    assert(vals.len > 0);
    const sorted = try a.dupe(u64, vals);
    std.mem.sort(u64, sorted, {}, std.sort.asc(u64));
    const mid = sorted.len / 2;
    if (sorted.len % 2 == 1) return sorted[mid];
    return sorted[mid - 1] + (sorted[mid] - sorted[mid - 1]) / 2;
}

/// Geometric mean of ratios (each clamped to 1e-6); 1.0 when there are none.
pub fn geomean(ratios: []const f64) f64 {
    if (ratios.len == 0) return 1.0;
    var sum: f64 = 0.0;
    for (ratios) |r| sum += @log(@max(r, ratio_floor));
    return @exp(sum / @as(f64, @floatFromInt(ratios.len)));
}

/// Index of the 90th percentile in a sorted list of `n` samples (`int(n * 0.9)`).
pub fn p90Index(n: usize) usize {
    return n * 9 / 10;
}

// ---------------------------------------------------------------------------
// report model + JSON
// ---------------------------------------------------------------------------

pub const Named = struct { name: []const u8, res: Res };

pub const Summary = struct {
    cases: usize,
    total_cpu_s: f64,
    total_wall_s: f64,
    median_rss_mb: f64,
    max_rss_mb: f64,
    geomean: f64,
    timed_cases: ?usize = null,
};

pub const ColdRes = struct {
    rounds: u32,
    median_wall_ms: f64,
    median_cpu_ms: f64,
    p90_wall_ms: f64,
    build_mode: []const u8,
    target: []const u8,
};

pub const WasmRes = struct {
    present: bool,
    bytes: ?u64 = null,
    imports: ?i64 = null,
};

pub const ReportIn = struct {
    tier: []const u8,
    holdout_only: bool,
    target: []const u8,
    build_mode: []const u8,
    workers: u32,
    git_sha: []const u8,
    machine: []const u8,
    timestamp_utc: []const u8,
    summary: Summary,
    hard_fails: usize,
    warns: usize,
    wins: usize,
    cold: ?ColdRes,
    wasm: ?WasmRes,
    cases: []const Named,
};

fn field(s: *Stringify, key: []const u8, value: anytype) !void {
    try s.objectField(key);
    try s.write(value);
}

fn writePmu(s: *Stringify, p: proc.Pmu) !void {
    try s.beginObject();
    if (p.instructions) |v| try field(s, "instructions", v);
    if (p.cycles) |v| try field(s, "cycles", v);
    if (p.llc_misses) |v| try field(s, "llc_misses", v);
    if (p.branch_misses) |v| try field(s, "branch_misses", v);
    if (p.ipc) |v| try field(s, "ipc", v);
    if (p.ins_per_distinct) |v| try field(s, "ins_per_distinct", v);
    try s.endObject();
}

/// Byte length of the valid UTF-8 sequence at the start of `s`, or 0 when there is none.
fn validSeqLen(s: []const u8) usize {
    const n = std.unicode.utf8ByteSequenceLength(s[0]) catch return 0;
    if (n > s.len or !std.unicode.utf8ValidateSlice(s[0..n])) return 0;
    return n;
}

/// `s` itself when it is valid UTF-8, else a copy with each bad byte replaced by U+FFFD.
/// `Stringify` writes invalid byte slices as integer arrays, which no baseline reader wants.
pub fn sanitizeUtf8(a: Allocator, s: []const u8) ![]const u8 {
    if (std.unicode.utf8ValidateSlice(s)) return s;
    var out: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    while (i < s.len) {
        const n = validSeqLen(s[i..]);
        try out.appendSlice(a, if (n == 0) "\u{FFFD}" else s[i..][0..n]);
        i += @max(n, 1);
    }
    return out.items;
}

fn writeRes(a: Allocator, s: *Stringify, r: Res) !void {
    try s.beginObject();
    try field(s, "rc", r.rc);
    try field(s, "timed_out", r.timed_out);
    try field(s, "status", r.status);
    try field(s, "distinct", r.distinct);
    try field(s, "generated", r.generated);
    try field(s, "depth", r.depth);
    try field(s, "wall_ms", r.wall_ms);
    try field(s, "cpu_ms", r.cpu_ms);
    try field(s, "rss_mb", r.rss_mb);
    try s.objectField("perf");
    if (r.perf == .object) {
        try s.write(r.perf);
    } else {
        try s.beginObject();
        try s.endObject();
    }
    try field(s, "tail", try sanitizeUtf8(a, r.tail));
    if (r.trials) |v| try field(s, "trials", v);
    if (r.pmu) |p| {
        try s.objectField("pmu");
        try writePmu(s, p);
    }
    if (r.confirmed_cpu_ms) |v| try field(s, "confirmed_cpu_ms", v);
    if (r.confirmed_base_cpu_ms) |v| try field(s, "confirmed_base_cpu_ms", v);
    try s.endObject();
}

fn writeSummary(s: *Stringify, in: ReportIn) !void {
    const sm = in.summary;
    try s.beginObject();
    try field(s, "cases", sm.cases);
    try field(s, "total_cpu_s", sm.total_cpu_s);
    try field(s, "total_wall_s", sm.total_wall_s);
    try field(s, "median_rss_mb", sm.median_rss_mb);
    try field(s, "max_rss_mb", sm.max_rss_mb);
    try field(s, "geomean_vs_base", proc.roundTo(sm.geomean, 3));
    try field(s, "hard_fails", in.hard_fails);
    try field(s, "warns", in.warns);
    try field(s, "wins", in.wins);
    try s.endObject();
}

fn writeCold(s: *Stringify, c: ColdRes) !void {
    try s.beginObject();
    try field(s, "rounds", c.rounds);
    try field(s, "median_wall_ms", c.median_wall_ms);
    try field(s, "median_cpu_ms", c.median_cpu_ms);
    try field(s, "p90_wall_ms", c.p90_wall_ms);
    try field(s, "build_mode", c.build_mode);
    try field(s, "target", c.target);
    try s.endObject();
}

fn writeWasm(s: *Stringify, w: WasmRes) !void {
    try s.beginObject();
    try field(s, "present", w.present);
    if (w.present) {
        try field(s, "bytes", w.bytes);
        try field(s, "imports", w.imports);
    }
    try s.endObject();
}

/// The `schema_version: 1` report document, indented by two spaces, newline-terminated.
pub fn renderReport(a: Allocator, in: ReportIn) ![]u8 {
    var aw: std.Io.Writer.Allocating = .init(a);
    var s: Stringify = .{ .writer = &aw.writer, .options = .{ .whitespace = .indent_2 } };
    try s.beginObject();
    try field(&s, "schema_version", 1);
    try field(&s, "tier", in.tier);
    try field(&s, "holdout_only", in.holdout_only);
    try field(&s, "target", in.target);
    try field(&s, "build_mode", in.build_mode);
    try field(&s, "workers", in.workers);
    try field(&s, "git_sha", in.git_sha);
    try field(&s, "machine", in.machine);
    try field(&s, "timestamp_utc", in.timestamp_utc);
    try s.objectField("summary");
    try writeSummary(&s, in);
    try s.objectField("cold_start");
    if (in.cold) |c| try writeCold(&s, c) else try s.write(null);
    try s.objectField("wasm");
    if (in.wasm) |w| try writeWasm(&s, w) else try s.write(null);
    try s.objectField("cases");
    try s.beginObject();
    for (in.cases) |c| {
        try s.objectField(c.name);
        try writeRes(a, &s, c.res);
    }
    try s.endObject();
    try s.endObject();
    try aw.writer.writeAll("\n");
    return aw.toOwnedSlice();
}

// ---------------------------------------------------------------------------
// baseline documents
// ---------------------------------------------------------------------------

fn numOr(ctx: *const Ctx, v: Json, key: []const u8, default: f64, name: []const u8) !f64 {
    const raw = proc.objGet(v, key) orelse return default;
    return proc.f64Of(raw) orelse
        return proc.fatal(ctx, "baseline case {s}: field {s} is not a number", .{ name, key });
}

/// `key` of a baseline case: null when absent or `null`, fatal unless a strict integer.
fn intOrNull(ctx: *const Ctx, v: Json, key: []const u8, name: []const u8) !?i64 {
    const raw = proc.objGet(v, key) orelse return null;
    if (raw == .null) return null;
    return proc.intOf(raw) orelse
        return proc.fatal(ctx, "baseline case {s}: field {s} is not an integer", .{ name, key });
}

/// A baseline/report case entry as a `Res` (only the fields the gate compares).
pub fn resFromJson(ctx: *const Ctx, name: []const u8, v: Json) !Res {
    const status = proc.strField(v, "status") orelse
        return proc.fatal(ctx, "baseline case {s}: missing string field status", .{name});
    const perf: Json = proc.objGet(v, "perf") orelse .null;
    if (perf != .null and perf != .object) {
        return proc.fatal(ctx, "baseline case {s}: perf is not an object", .{name});
    }
    if (proc.badPerfField(perf)) |bad| {
        return proc.fatal(ctx, "baseline case {s}: perf.{s} is not an integer", .{ name, bad });
    }
    return .{
        .rc = try intOrNull(ctx, v, "rc", name),
        .timed_out = proc.isTrue(proc.objGet(v, "timed_out")),
        .status = status,
        .distinct = try intOrNull(ctx, v, "distinct", name),
        .generated = try intOrNull(ctx, v, "generated", name),
        .depth = try intOrNull(ctx, v, "depth", name),
        .wall_ms = try numOr(ctx, v, "wall_ms", 0.0, name),
        .cpu_ms = try numOr(ctx, v, "cpu_ms", 0.0, name),
        .rss_mb = try numOr(ctx, v, "rss_mb", 0.0, name),
        .perf = perf,
        .tail = "",
    };
}

fn osName() []const u8 {
    return switch (builtin.os.tag) {
        .macos => "Darwin",
        .linux => "Linux",
        .windows => "Windows",
        else => @tagName(builtin.os.tag),
    };
}

fn archName() []const u8 {
    return switch (builtin.cpu.arch) {
        .aarch64 => if (builtin.os.tag == .macos) "arm64" else "aarch64",
        else => @tagName(builtin.cpu.arch),
    };
}

/// `Darwin arm64, 16 CPUs`, like Python `platform` + `os.cpu_count`.
pub fn machineString(a: Allocator, cpus: usize) ![]const u8 {
    return std.fmt.allocPrint(a, "{s} {s}, {d} CPUs", .{ osName(), archName(), cpus });
}

/// Short git sha of the repo, or empty when git or the repo is unavailable (metadata only).
pub fn gitSha(ctx: *const Ctx) []const u8 {
    const argv = [_][]const u8{ "git", "-C", ctx.root, "rev-parse", "--short", "HEAD" };
    const r = proc.runPlain(ctx, &argv, null) catch return "";
    if (r.code != 0) return "";
    return std.mem.trim(u8, r.stdout, proc.trim_set);
}

/// `YYYY-MM-DDTHH:MM:SSZ` for a unix timestamp (clamped to the epoch).
pub fn utcStamp(a: Allocator, unix_secs: i64) ![]const u8 {
    const es: std.time.epoch.EpochSeconds = .{ .secs = @intCast(@max(unix_secs, 0)) };
    const year_day = es.getEpochDay().calculateYearDay();
    const month_day = year_day.calculateMonthDay();
    const day_secs = es.getDaySeconds();
    return std.fmt.allocPrint(a, "{d:0>4}-{d:0>2}-{d:0>2}T{d:0>2}:{d:0>2}:{d:0>2}Z", .{
        year_day.year,
        month_day.month.numeric(),
        month_day.day_index + 1,
        day_secs.getHoursIntoDay(),
        day_secs.getMinutesIntoHour(),
        day_secs.getSecondsIntoMinute(),
    });
}

// ---------------------------------------------------------------------------
// verdict
// ---------------------------------------------------------------------------

fn printCapped(
    ctx: *const Ctx,
    title: []const u8,
    mark: []const u8,
    items: []const []const u8,
    cap: usize,
) !void {
    if (items.len == 0) return;
    try proc.out(ctx, "{s} ({d}):\n", .{ title, items.len });
    for (items[0..@min(items.len, cap)]) |item| {
        try proc.out(ctx, "  {s} {s}\n", .{ mark, item });
    }
}

/// Print improvements, warnings and hard failures; returns the gate exit code (0, 1 or 2).
pub fn printVerdict(ctx: *const Ctx, f: *const Findings) !u8 {
    try printCapped(ctx, "Improvements", "+", f.wins.items, wins_shown);
    try printCapped(ctx, "Warnings", "!", f.warns.items, warns_shown);
    try printCapped(ctx, "HARD FAILS", "X", f.fails.items, fails_shown);
    if (f.fails.items.len > 0) return 1;
    if (f.warns.items.len > 0) return 2;
    try proc.out(ctx, "GATE GREEN.\n", .{});
    return 0;
}

pub fn formatSummary(a: Allocator, sm: Summary) ![]u8 {
    if (sm.timed_cases) |timed| {
        if (timed == 0) {
            return std.fmt.allocPrint(
                a,
                "Summary: cases={d} cpu={d:.2}s wall={d:.2}s med_rss={d:.1}MB max_rss={d:.1}MB " ++
                    "geomean=n/a (0 timed)\n",
                .{ sm.cases, sm.total_cpu_s, sm.total_wall_s, sm.median_rss_mb, sm.max_rss_mb },
            );
        }
    }
    return std.fmt.allocPrint(
        a,
        "Summary: cases={d} cpu={d:.2}s wall={d:.2}s med_rss={d:.1}MB max_rss={d:.1}MB " ++
            "geomean={d:.3}x\n",
        .{ sm.cases, sm.total_cpu_s, sm.total_wall_s, sm.median_rss_mb, sm.max_rss_mb, sm.geomean },
    );
}

pub fn printSummary(ctx: *const Ctx, sm: Summary) !void {
    try proc.out(ctx, "{s}", .{try formatSummary(ctx.a, sm)});
}

// ---------------------------------------------------------------------------
// --diff-baseline scorecard
// ---------------------------------------------------------------------------

const Pair = struct {
    name: []const u8,
    b_cpu: f64,
    c_cpu: f64,
    b_rss: f64,
    c_rss: f64,
};

fn needNum(ctx: *const Ctx, doc: Json, name: []const u8, key: []const u8) !f64 {
    const cases = proc.objGet(doc, "cases") orelse .null;
    const case = proc.objGet(cases, name) orelse .null;
    return proc.f64Of(proc.objGet(case, key)) orelse
        return proc.fatal(ctx, "case {s}: missing numeric field {s}", .{ name, key });
}

fn sharedPairs(ctx: *const Ctx, bdoc: Json, cdoc: Json) ![]Pair {
    const bcases = proc.objGet(bdoc, "cases") orelse .null;
    const ccases = proc.objGet(cdoc, "cases") orelse .null;
    var pairs: std.ArrayList(Pair) = .empty;
    if (bcases != .object or ccases != .object) {
        return proc.fatal(ctx, "diff-baseline: both reports need an object 'cases'", .{});
    }
    for (bcases.object.keys()) |name| {
        if (!ccases.object.contains(name)) continue;
        try pairs.append(ctx.a, .{
            .name = name,
            .b_cpu = try needNum(ctx, bdoc, name, "cpu_ms"),
            .c_cpu = try needNum(ctx, cdoc, name, "cpu_ms"),
            .b_rss = try needNum(ctx, bdoc, name, "rss_mb"),
            .c_rss = try needNum(ctx, cdoc, name, "rss_mb"),
        });
    }
    const Order = struct {
        fn byName(_: void, l: Pair, r: Pair) bool {
            return std.mem.order(u8, l.name, r.name) == .lt;
        }
    };
    std.mem.sort(Pair, pairs.items, {}, Order.byName);
    return pairs.items;
}

fn cpuDeltaLess(_: void, l: Pair, r: Pair) bool {
    return (l.c_cpu - l.b_cpu) < (r.c_cpu - r.b_cpu);
}

fn rssDeltaLess(_: void, l: Pair, r: Pair) bool {
    return (l.c_rss - l.b_rss) < (r.c_rss - r.b_rss);
}

fn cpuRatios(a: Allocator, pairs: []const Pair) ![]f64 {
    var ratios: std.ArrayList(f64) = .empty;
    for (pairs) |p| {
        if (@max(p.b_cpu, p.c_cpu) < diff_min_cpu_ms or p.b_cpu <= 0.0) continue;
        try ratios.append(a, p.c_cpu / p.b_cpu);
    }
    return ratios.items;
}

fn rssStats(a: Allocator, pairs: []const Pair) ![2][2]f64 {
    var b: std.ArrayList(f64) = .empty;
    var c: std.ArrayList(f64) = .empty;
    for (pairs) |p| {
        try b.append(a, p.b_rss);
        try c.append(a, p.c_rss);
    }
    if (pairs.len == 0) return .{ .{ 0.0, 0.0 }, .{ 0.0, 0.0 } };
    return .{
        .{ try median(a, b.items), std.mem.max(f64, b.items) },
        .{ try median(a, c.items), std.mem.max(f64, c.items) },
    };
}

fn printWins(ctx: *const Ctx, pairs: []Pair) !void {
    var big: std.ArrayList(Pair) = .empty;
    for (pairs) |p| if (p.b_cpu >= diff_min_cpu_ms) try big.append(ctx.a, p);
    std.mem.sort(Pair, big.items, {}, cpuDeltaLess);
    try proc.out(ctx, "\nTop CPU wins:\n", .{});
    for (big.items[0..@min(big.items.len, diff_rows)]) |p| {
        if (p.c_cpu >= p.b_cpu) continue;
        const speedup = p.b_cpu / @max(p.c_cpu, 0.1);
        try proc.out(ctx, "  - `{s}`: `{d:.1}ms` -> `{d:.1}ms` (`{d:.2}x`)\n", .{
            p.name, p.b_cpu, p.c_cpu, speedup,
        });
    }
    var ram: std.ArrayList(Pair) = .empty;
    for (pairs) |p| if (p.b_rss - p.c_rss >= diff_min_rss_gain_mb) try ram.append(ctx.a, p);
    if (ram.items.len == 0) return;
    std.mem.sort(Pair, ram.items, {}, rssDeltaLess);
    try proc.out(ctx, "\nTop RAM wins:\n", .{});
    for (ram.items[0..@min(ram.items.len, diff_rows)]) |p| {
        try proc.out(ctx, "  - `{s}`: `{d:.1}MB` -> `{d:.1}MB` (`-{d:.1}MB`)\n", .{
            p.name, p.b_rss, p.c_rss, p.b_rss - p.c_rss,
        });
    }
}

/// Print a concise markdown before/after scorecard between two perf_gate JSON reports.
pub fn diffBaselines(ctx: *const Ctx, base_path: []const u8, cand_path: []const u8) !u8 {
    const bdoc = try proc.parseJsonFile(ctx, base_path);
    const cdoc = try proc.parseJsonFile(ctx, cand_path);
    try proc.requireBaselineShape(ctx, base_path, bdoc);
    try proc.requireBaselineShape(ctx, cand_path, cdoc);
    const pairs = try sharedPairs(ctx, bdoc, cdoc);
    var b_cpu: f64 = 0.0;
    var c_cpu: f64 = 0.0;
    for (pairs) |p| {
        b_cpu += p.b_cpu;
        c_cpu += p.c_cpu;
    }
    b_cpu /= 1000.0;
    c_cpu /= 1000.0;
    const ratios = try cpuRatios(ctx.a, pairs);
    const rss = try rssStats(ctx.a, pairs);
    try proc.out(ctx, "### Perf Gate Diff: `{s}` -> `{s}` ({d} shared)\n", .{
        std.fs.path.basename(base_path), std.fs.path.basename(cand_path), pairs.len,
    });
    try proc.out(ctx, "- **Total CPU:** `{d:.2}s` -> `{d:.2}s` (`{d:.2}x`)\n", .{
        b_cpu, c_cpu, b_cpu / @max(c_cpu, ratio_floor),
    });
    try proc.out(ctx, "- **Geomean (`>=25ms`, n={d}):** `{d:.3}x`\n", .{
        ratios.len, geomean(ratios),
    });
    try proc.out(ctx, "- **RSS (med / max):** `{d:.1} / {d:.1} MB` -> `{d:.1} / {d:.1} MB`\n", .{
        rss[0][0], rss[0][1], rss[1][0], rss[1][1],
    });
    try printWins(ctx, pairs);
    return 0;
}

test "median averages the middle pair and geomean clamps tiny ratios" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try std.testing.expectEqual(@as(f64, 3.0), try median(a, &.{ 5.0, 1.0, 3.0 }));
    try std.testing.expectEqual(@as(f64, 2.5), try median(a, &.{ 4.0, 1.0, 2.0, 3.0 }));
    try std.testing.expectEqual(@as(u64, 7), try medianU64(a, &.{ 9, 7, 1 }));
    try std.testing.expectEqual(@as(u64, 4), try medianU64(a, &.{ 3, 4, 5, 9 }));
    try std.testing.expectEqual(@as(f64, 1.0), geomean(&.{}));
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), geomean(&.{ 2.0, 0.5 }), 1.0e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0e-6), geomean(&.{ 0.0, 0.0 }), 1.0e-15);
    try std.testing.expectEqual(@as(usize, 18), p90Index(20));
}

test "utcStamp formats unix seconds like strftime" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try std.testing.expectEqualStrings("1970-01-01T00:00:00Z", try utcStamp(a, 0));
    try std.testing.expectEqualStrings("2023-11-14T22:13:20Z", try utcStamp(a, 1_700_000_000));
}

test "renderReport emits schema_version first and optional case fields only when set" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const res: Res = .{
        .rc = 0,
        .timed_out = false,
        .status = "ok",
        .distinct = 4,
        .generated = 9,
        .depth = 2,
        .wall_ms = 1.5,
        .cpu_ms = 1.25,
        .rss_mb = 10.0,
        .perf = .null,
        .tail = "",
        .trials = 3,
    };
    const text = try renderReport(arena.allocator(), .{
        .tier = "canary",
        .holdout_only = true,
        .target = "t",
        .build_mode = "safe",
        .workers = 1,
        .git_sha = "",
        .machine = "m",
        .timestamp_utc = "2026-01-01T00:00:00Z",
        .summary = .{
            .cases = 1,
            .total_cpu_s = 0.001,
            .total_wall_s = 0.002,
            .median_rss_mb = 10.0,
            .max_rss_mb = 10.0,
            .geomean = 1.0,
        },
        .hard_fails = 0,
        .warns = 0,
        .wins = 0,
        .cold = null,
        .wasm = .{ .present = false },
        .cases = &.{.{ .name = "holdout/A", .res = res }},
    });
    try std.testing.expect(std.mem.startsWith(u8, text, "{\n  \"schema_version\": 1,\n"));
    try std.testing.expect(std.mem.indexOf(u8, text, "\"cold_start\": null") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "\"trials\": 3") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "\"pmu\"") == null);
    try std.testing.expect(std.mem.endsWith(u8, text, "}\n"));
}

test "sanitizeUtf8 keeps valid text and makes invalid tails serialize as JSON strings" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try std.testing.expectEqualStrings("ok \xc3\xa9", try sanitizeUtf8(a, "ok \xc3\xa9"));
    const clean = try sanitizeUtf8(a, "a\xff\xfeb\xe2\x82");
    try std.testing.expectEqualStrings("a\u{FFFD}\u{FFFD}b\u{FFFD}\u{FFFD}", clean);
    const json = try Stringify.valueAlloc(a, clean, .{});
    try std.testing.expect(json[0] == '"');
    const raw = try Stringify.valueAlloc(a, "a\xff", .{});
    try std.testing.expect(raw[0] == '[');
}

test "resFromJson fails loud on malformed case fields instead of coercing them" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var env: std.process.Environ.Map = .init(std.testing.allocator);
    defer env.deinit();
    const ctx = proc.testCtx(arena.allocator(), &env);
    const head = "{\"status\":\"ok\",";
    const bad = [_][]const u8{
        head ++ "\"perf\":\"corrupt\"}",
        head ++ "\"distinct\":\"bad\"}",
        head ++ "\"generated\":2.5}",
        "{\"distinct\":4}",
    };
    for (bad) |text| {
        const v = try std.json.parseFromSliceLeaky(Json, ctx.a, text, .{});
        try std.testing.expectError(error.Fatal, resFromJson(&ctx, "case", v));
    }
    const ok_text = head ++ "\"distinct\":4,\"generated\":null,\"perf\":null}";
    const ok = try std.json.parseFromSliceLeaky(Json, ctx.a, ok_text, .{});
    const r = try resFromJson(&ctx, "case", ok);
    try std.testing.expectEqual(@as(?i64, 4), r.distinct);
    try std.testing.expect(r.generated == null);
}

test "formatSummary prints n/a when zero cases are timed" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const base: Summary = .{
        .cases = 3,
        .total_cpu_s = 1.0,
        .total_wall_s = 1.2,
        .median_rss_mb = 12.0,
        .max_rss_mb = 20.0,
        .geomean = 1.0,
    };
    var untimed = base;
    untimed.timed_cases = 0;
    const text0 = try formatSummary(a, untimed);
    try std.testing.expect(std.mem.indexOf(u8, text0, "geomean=n/a (0 timed)") != null);
    var timed = base;
    timed.timed_cases = 2;
    timed.geomean = 1.05;
    const text1 = try formatSummary(a, timed);
    try std.testing.expect(std.mem.indexOf(u8, text1, "geomean=1.050x") != null);
}
