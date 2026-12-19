//! The engine hook and the run environment the CLI drives checks through.

const std = @import("std");
const assert = std.debug.assert;
const tiger_tla = @import("tiger_tla_internal");
const localtime = @import("localtime.zig");
const types = tiger_tla.types;

// ---- engine hook ----

pub const EngineRequest = struct {
    io: std.Io,
    spec_path: []const u8,
    config_path: []const u8,
    options: types.CheckOptions,
};

pub const EngineError = error{ OutOfMemory, EngineFailed };

/// The checking pipeline. `run_fn` fills `out`; strings it stores in `out` must be allocated with
/// `gpa` (`CheckResult.deinit` frees them).
pub const EngineRunner = struct {
    ctx: ?*anyopaque,
    run_fn: *const fn (
        ctx: ?*anyopaque,
        gpa: std.mem.Allocator,
        request: *const EngineRequest,
        out: *types.CheckResult,
    ) EngineError!void,

    pub fn run(
        self: EngineRunner,
        gpa: std.mem.Allocator,
        request: *const EngineRequest,
        out: *types.CheckResult,
    ) EngineError!void {
        assert(request.spec_path.len > 0);
        assert(request.config_path.len > 0);
        return self.run_fn(self.ctx, gpa, request, out);
    }
};

/// The checking pipeline (`tiger_tla.pipeline.check_file`): loads the spec and its config,
/// runs the safety search and the temporal check, and never fails (errors become results).
pub const pipeline_runner: EngineRunner = .{ .ctx = null, .run_fn = pipeline_run };

fn pipeline_run(
    ctx: ?*anyopaque,
    gpa: std.mem.Allocator,
    request: *const EngineRequest,
    out: *types.CheckResult,
) EngineError!void {
    assert(ctx == null);
    assert(request.options.workers >= 1);
    out.* = tiger_tla.pipeline.check_file(
        gpa,
        request.io,
        request.spec_path,
        request.config_path,
        request.options,
    );
    assert(out.distinct <= out.generated or out.generated == 0);
}

/// `1234567` -> `1,234,567` (TLC's progress-line number format).
pub fn write_commas(w: *std.Io.Writer, value: u64) std.Io.Writer.Error!void {
    var digits: [20]u8 = undefined;
    const text = std.fmt.bufPrint(&digits, "{d}", .{value}) catch unreachable;
    assert(text.len > 0);
    assert(text.len <= digits.len);
    for (text, 0..) |c, i| {
        if (i > 0 and (text.len - i) % 3 == 0) try w.writeByte(',');
        try w.writeByte(c);
    }
}

/// Java's `%.1E`-like rendering of the fingerprint collision estimate (`0.0` for zero).
pub fn write_probability(w: *std.Io.Writer, p: f64) std.Io.Writer.Error!void {
    assert(p >= 0);
    assert(!std.math.isNan(p));
    if (p == 0) return w.writeAll("0.0");
    var exponent: i32 = @intFromFloat(@floor(std.math.log10(p)));
    const scale = std.math.pow(f64, 10, @floatFromInt(exponent));
    var tenths: i64 = @intFromFloat(@round(p / scale * 10));
    if (tenths >= 100) {
        tenths = @divTrunc(tenths, 10);
        exponent += 1;
    }
    try w.print("{d}.{d}E{d}", .{ @divTrunc(tenths, 10), @mod(tenths, 10), exponent });
}

pub fn format_timestamp(buf: *[19]u8, epoch_seconds: u64) []const u8 {
    assert(epoch_seconds < 1 << 40);
    const es: std.time.epoch.EpochSeconds = .{ .secs = epoch_seconds };
    const year_day = es.getEpochDay().calculateYearDay();
    const month_day = year_day.calculateMonthDay();
    const day = es.getDaySeconds();
    const text = std.fmt.bufPrint(buf, "{d:0>4}-{d:0>2}-{d:0>2} {d:0>2}:{d:0>2}:{d:0>2}", .{
        year_day.year,
        month_day.month.numeric(),
        @as(u32, month_day.day_index) + 1,
        day.getHoursIntoDay(),
        day.getMinutesIntoHour(),
        day.getSecondsIntoMinute(),
    }) catch unreachable;
    assert(text.len == buf.len);
    return text;
}

pub fn write_duration(w: *std.Io.Writer, elapsed_ms: u64, tool: bool) std.Io.Writer.Error!void {
    assert(elapsed_ms < 1 << 50);
    const s = elapsed_ms / 1000;
    if (tool) return w.print("{d}ms", .{elapsed_ms});
    if (s < 60) return w.print("{d:0>2}s", .{s});
    if (s < 3600) return w.print("{d:0>2}min {d:0>2}s", .{ s / 60, s % 60 });
    try w.print("{d:0>2}h {d:0>2}min", .{ s / 3600, (s % 3600) / 60 });
}

// ---- driver ----

pub const RunEnv = struct {
    io: std.Io,
    cpu_count: u32,
    prog_name: []const u8,
    skip_teardown: bool = false,
    env_library_dirs: []const []const u8 = &.{},
    env_path: ?[]const u8 = null,
    /// Time zone for printed timestamps. TLC prints local time; tests keep UTC.
    zone: *const localtime.Zone = &localtime.Zone.utc,
};

pub fn now_timestamp(env: RunEnv, buf: *[19]u8) []const u8 {
    const secs = std.Io.Timestamp.now(env.io, .real).toSeconds();
    assert(secs >= 0);
    assert(secs < 1 << 40);
    const local = secs + env.zone.offset(secs);
    assert(local >= 0);
    return format_timestamp(buf, @intCast(local));
}

pub fn elapsed_since(io: std.Io, start: std.Io.Timestamp) u64 {
    const ms = start.durationTo(std.Io.Timestamp.now(io, .awake)).toMilliseconds();
    assert(ms < 1 << 50);
    assert(start.nanoseconds >= 0);
    return @intCast(@max(ms, 0));
}

pub fn write_file_path(io: std.Io, path: []const u8, data: []const u8) !void {
    assert(path.len > 0);
    assert(data.len <= tiger_tla.lexer.source_size_max);
    return tiger_tla.mem_util.write_file_at(io, path, data);
}

pub fn read_file_path(gpa: std.mem.Allocator, io: std.Io, path: []const u8) ![]u8 {
    assert(path.len > 0);
    assert(path.len <= std.fs.max_path_bytes);
    return tiger_tla.mem_util.read_file_capped(gpa, io, path, tiger_tla.lexer.source_size_max);
}
