//! Optional Linux `perf stat` hardware counters (`--perf-stat`): at most four `:u` events,
//! so the kernel never multiplexes them.

const builtin = @import("builtin");
const proc = @import("proc.zig");
const std = @import("std");
const Ctx = proc.Ctx;
const Pmu = proc.Pmu;

const events = "instructions:u,cycles:u,LLC-load-misses:u,branch-misses:u";
const scale_events_grouped = "context-switches,LLC-load-misses:u,instructions:u";
const scale_events_single = [_][]const u8{
    "context-switches",
    "LLC-load-misses:u",
    "instructions:u",
};

fn isArm() bool {
    return builtin.cpu.arch == .aarch64 or builtin.cpu.arch == .arm;
}

/// `perf` is only usable on Linux with the binary installed; anything else skips cleanly.
pub fn available(ctx: *const Ctx) !bool {
    if (builtin.os.tag != .linux) return false;
    const probe = proc.runPlain(ctx, &.{ "perf", "--version" }, null) catch |e| switch (e) {
        error.FileNotFound => return false,
        else => return proc.fatal(ctx, "cannot run perf: {s}", .{@errorName(e)}),
    };
    return probe.code == 0;
}

fn isDigits(s: []const u8) bool {
    if (s.len == 0) return false;
    for (s) |c| {
        if (c < '0' or c > '9') return false;
    }
    return true;
}

fn ratio(num: i64, den: i64) f64 {
    return @as(f64, @floatFromInt(num)) / @as(f64, @floatFromInt(den));
}

/// Parse `perf stat -x,` CSV lines (`value,unit,event,...`); null when no event matched.
pub fn parseStat(text: []const u8, distinct: ?i64) ?Pmu {
    var p: Pmu = .{};
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        var parts = std.mem.splitScalar(u8, line, ',');
        const val_s = std.mem.trim(u8, parts.next() orelse continue, proc.trim_set);
        _ = parts.next() orelse continue;
        const ev = std.mem.trim(u8, parts.next() orelse continue, proc.trim_set);
        if (!isDigits(val_s)) continue;
        const v = std.fmt.parseInt(i64, val_s, 10) catch continue;
        if (std.mem.startsWith(u8, ev, "instructions")) p.instructions = v;
        if (std.mem.startsWith(u8, ev, "cycles")) p.cycles = v;
        if (std.mem.startsWith(u8, ev, "LLC-load-misses")) p.llc_misses = v;
        if (std.mem.startsWith(u8, ev, "branch-misses")) p.branch_misses = v;
        if (std.mem.startsWith(u8, ev, "context-switches")) p.context_switches = v;
    }
    const any = p.instructions != null or p.cycles != null or
        p.llc_misses != null or p.branch_misses != null or p.context_switches != null;
    if (!any) return null;
    const ins = p.instructions orelse return p;
    if (p.cycles) |cyc| {
        if (cyc > 0) p.ipc = proc.roundTo(ratio(ins, cyc), 3);
    }
    if (distinct) |d| {
        if (d != 0) p.ins_per_distinct = proc.roundTo(ratio(ins, d), 1);
    }
    return p;
}

fn mergePmu(base: *Pmu, next: Pmu) void {
    if (next.instructions) |v| base.instructions = v;
    if (next.cycles) |v| base.cycles = v;
    if (next.llc_misses) |v| base.llc_misses = v;
    if (next.branch_misses) |v| base.branch_misses = v;
    if (next.context_switches) |v| base.context_switches = v;
    if (next.ipc) |v| base.ipc = v;
    if (next.ins_per_distinct) |v| base.ins_per_distinct = v;
}

fn measureEvents(
    ctx: *const Ctx,
    event_spec: []const u8,
    cmd: []const []const u8,
    cwd: []const u8,
    timeout_s: f64,
    distinct: ?i64,
) !?Pmu {
    const head = [_][]const u8{ "perf", "stat", "-x,", "-e", event_spec, "--" };
    const argv = try std.mem.concat(ctx.a, []const u8, &.{ &head, cmd });
    const m = try proc.measure(ctx, argv, cwd, timeout_s);
    if (m.timed_out) return null;
    return parseStat(m.output, distinct);
}

/// Run `cmd` under `perf stat`; null when the run timed out or printed no counters.
pub fn measure(
    ctx: *const Ctx,
    cmd: []const []const u8,
    cwd: []const u8,
    timeout_s: f64,
    distinct: ?i64,
) !?Pmu {
    return measureEvents(ctx, events, cmd, cwd, timeout_s, distinct);
}

/// Measure scale PMU counters (`context-switches`, `LLC-load-misses`, `instructions`).
/// On ARM, each event runs in its own single-counter `perf stat` invocation to avoid
/// event-group/multiplexing corruption (ClickHouse #140382).
pub fn measureScale(
    ctx: *const Ctx,
    cmd: []const []const u8,
    cwd: []const u8,
    timeout_s: f64,
    distinct: ?i64,
) !?Pmu {
    if (!isArm()) return measureEvents(ctx, scale_events_grouped, cmd, cwd, timeout_s, distinct);
    var combined: Pmu = .{};
    var any = false;
    for (scale_events_single) |ev| {
        const one = try measureEvents(ctx, ev, cmd, cwd, timeout_s, distinct) orelse continue;
        mergePmu(&combined, one);
        any = true;
    }
    return if (any) combined else null;
}

test "parseStat reads context-switches and mergePmu combines single-counter runs" {
    const cs = parseStat("17,,context-switches,100,100.00,,\n", null).?;
    const llc = parseStat("2048,,LLC-load-misses:u,100,100.00,,\n", null).?;
    const ins = parseStat("50000,,instructions:u,100,100.00,,\n", 100).?;
    var merged: Pmu = .{};
    mergePmu(&merged, cs);
    mergePmu(&merged, llc);
    mergePmu(&merged, ins);
    try std.testing.expectEqual(@as(?i64, 17), merged.context_switches);
    try std.testing.expectEqual(@as(?i64, 2048), merged.llc_misses);
    try std.testing.expectEqual(@as(?i64, 50_000), merged.instructions);
    try std.testing.expectEqual(@as(?f64, 500.0), merged.ins_per_distinct);
}

test "parseStat reads the four events and derives ipc and instructions per state" {
    const text =
        "{\"status\":\"ok\"}\n" ++
        "1000000,,instructions:u,100,100.00,,\n" ++
        "500000,,cycles:u,100,100.00,,\n" ++
        "<not supported>,,LLC-load-misses:u,0,100.00,,\n" ++
        "42,,branch-misses:u,100,100.00,,\n";
    const p = parseStat(text, 100).?;
    try std.testing.expectEqual(@as(?i64, 1_000_000), p.instructions);
    try std.testing.expectEqual(@as(?i64, 500_000), p.cycles);
    try std.testing.expect(p.llc_misses == null);
    try std.testing.expectEqual(@as(?i64, 42), p.branch_misses);
    try std.testing.expectEqual(@as(?f64, 2.0), p.ipc);
    try std.testing.expectEqual(@as(?f64, 10000.0), p.ins_per_distinct);
    try std.testing.expect(parseStat("nothing useful\n,,\n", 5) == null);
    try std.testing.expect(parseStat("1,,cycles:u\n", null).?.ipc == null);
}
