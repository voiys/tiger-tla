//! Optional Linux `perf stat` hardware counters (`--perf-stat`): at most four `:u` events,
//! so the kernel never multiplexes them.

const std = @import("std");
const builtin = @import("builtin");
const proc = @import("proc.zig");
const Ctx = proc.Ctx;
const Pmu = proc.Pmu;

const events = "instructions:u,cycles:u,LLC-load-misses:u,branch-misses:u";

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
    }
    const any = p.instructions != null or p.cycles != null or
        p.llc_misses != null or p.branch_misses != null;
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

/// Run `cmd` under `perf stat`; null when the run timed out or printed no counters.
pub fn measure(
    ctx: *const Ctx,
    cmd: []const []const u8,
    cwd: []const u8,
    timeout_s: f64,
    distinct: ?i64,
) !?Pmu {
    const head = [_][]const u8{ "perf", "stat", "-x,", "-e", events, "--" };
    const argv = try std.mem.concat(ctx.a, []const u8, &.{ &head, cmd });
    const m = try proc.measure(ctx, argv, cwd, timeout_s);
    if (m.timed_out) return null;
    return parseStat(m.output, distinct);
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
