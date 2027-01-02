//! Subprocess measurement, file IO, console output and strict JSON accessors for perf_gate.
//!
//! One `Ctx` (process-lifetime arena + `Io`) is threaded through every module. External
//! input (files, ttla output, baselines) is never asserted on: problems are reported with
//! `fatal` (exit 1) and numeric JSON fields are read through non-trapping accessors.

const builtin = @import("builtin");
const std = @import("std");
const Allocator = std.mem.Allocator;
const Dir = std.Io.Dir;

pub const Json = std.json.Value;

pub const trim_set = " \t\r\n";
const max_file_bytes: usize = 64 * 1024 * 1024;
const bytes_per_mb: f64 = 1024.0 * 1024.0;
const poll_reserve_bytes: usize = 4096;
/// Hard cap on buffered child stdout + stderr; a runaway child is killed, not buffered.
const max_capture_bytes: usize = 16 * 1024 * 1024;
const ns_per_ms: i96 = 1_000_000;
const tail_lines: usize = 12;
const plain_timeout_s: i64 = 900;
const float_int_limit: f64 = 9.0e18;

/// The reason was already printed to stderr; the process exits with code 1.
pub const Fatal = error{Fatal};

pub const Ctx = struct {
    /// Process-lifetime arena: nothing allocated through it is ever freed individually.
    a: Allocator,
    /// Scratch allocator for pipe buffers that are freed before `measure` returns.
    gpa: Allocator,
    io: std.Io,
    environ: *const std.process.Environ.Map,
    root: []const u8,
};

// ---------------------------------------------------------------------------
// console + filesystem
// ---------------------------------------------------------------------------

fn writeTo(file: std.Io.File, io: std.Io, comptime fmt: []const u8, args: anytype) !void {
    var buf: [4096]u8 = undefined;
    var w = file.writerStreaming(io, &buf);
    try w.interface.print(fmt, args);
    try w.interface.flush();
}

pub fn out(ctx: *const Ctx, comptime fmt: []const u8, args: anytype) !void {
    try writeTo(std.Io.File.stdout(), ctx.io, fmt, args);
}

pub fn errLine(ctx: *const Ctx, comptime fmt: []const u8, args: anytype) !void {
    try writeTo(std.Io.File.stderr(), ctx.io, fmt, args);
}

/// Print `FAIL: <message>` to stderr and return `error.Fatal`.
pub fn fatal(ctx: *const Ctx, comptime fmt: []const u8, args: anytype) Fatal {
    const line = "FAIL: " ++ fmt ++ "\n";
    writeTo(std.Io.File.stderr(), ctx.io, line, args) catch return error.Fatal;
    return error.Fatal;
}

pub fn readFile(ctx: *const Ctx, path: []const u8) ![]u8 {
    return Dir.cwd().readFileAlloc(ctx.io, path, ctx.a, .limited(max_file_bytes)) catch |e|
        return fatal(ctx, "cannot read {s}: {s}", .{ path, @errorName(e) });
}

/// Make `dir_path` exist. Empty, `.` and `/` are no-ops. An existing directory (reached
/// through symlinks such as `/tmp -> /private/tmp`, which `createDirPath` rejects with
/// `NotDir`) is left alone; only `FileNotFound` creates it and any other error is fatal.
pub fn ensureDir(ctx: *const Ctx, dir_path: []const u8) !void {
    if (dir_path.len == 0 or std.mem.eql(u8, dir_path, ".")) return;
    if (std.mem.eql(u8, dir_path, "/")) return;
    if (Dir.cwd().openDir(ctx.io, dir_path, .{})) |opened| {
        opened.close(ctx.io);
        return;
    } else |e| switch (e) {
        error.FileNotFound => {},
        else => return fatal(ctx, "cannot open {s}: {s}", .{ dir_path, @errorName(e) }),
    }
    Dir.cwd().createDirPath(ctx.io, dir_path) catch |e|
        return fatal(ctx, "cannot create {s}: {s}", .{ dir_path, @errorName(e) });
}

pub fn writeFile(ctx: *const Ctx, path: []const u8, data: []const u8) !void {
    if (std.fs.path.dirname(path)) |dir| try ensureDir(ctx, dir);
    Dir.cwd().writeFile(ctx.io, .{ .sub_path = path, .data = data }) catch |e|
        return fatal(ctx, "cannot write {s}: {s}", .{ path, @errorName(e) });
}

/// Read and parse a JSON document; any failure is fatal and names the path.
pub fn parseJsonFile(ctx: *const Ctx, path: []const u8) !Json {
    const text = try readFile(ctx, path);
    return std.json.parseFromSliceLeaky(Json, ctx.a, text, .{}) catch |e|
        return fatal(ctx, "{s}: unparsable JSON ({s})", .{ path, @errorName(e) });
}

/// A baseline document must be an object with an object `cases`; `cold_start` and `wasm`
/// must each be absent, `null` or an object. Anything else is fatal, never "no baseline".
pub fn requireBaselineShape(ctx: *const Ctx, path: []const u8, doc: Json) !void {
    if (doc != .object) return fatal(ctx, "{s}: baseline root is not an object", .{path});
    const cases = doc.object.get("cases") orelse .null;
    if (cases != .object) return fatal(ctx, "{s}: baseline 'cases' is not an object", .{path});
    for ([_][]const u8{ "cold_start", "wasm" }) |key| {
        const v = doc.object.get(key) orelse continue;
        if (v == .null or v == .object) continue;
        return fatal(ctx, "{s}: baseline '{s}' is not an object", .{ path, key });
    }
}

/// Size in bytes of the file at `path`, or null when nothing exists there.
pub fn fileSize(ctx: *const Ctx, path: []const u8) !?u64 {
    const st = Dir.cwd().statFile(ctx.io, path, .{}) catch |e| switch (e) {
        error.FileNotFound, error.NotDir => return null,
        else => return fatal(ctx, "cannot stat {s}: {s}", .{ path, @errorName(e) }),
    };
    return st.size;
}

/// True when something exists at `path`; false only for missing paths, fatal on other stat errors.
pub fn exists(ctx: *const Ctx, path: []const u8) !bool {
    _ = Dir.cwd().statFile(ctx.io, path, .{}) catch |e| switch (e) {
        error.FileNotFound, error.NotDir => return false,
        else => return fatal(ctx, "cannot stat {s}: {s}", .{ path, @errorName(e) }),
    };
    return true;
}

/// Absolute, normalized form of `path` (relative paths resolve against the cwd).
pub fn absPath(ctx: *const Ctx, path: []const u8) ![]const u8 {
    if (std.fs.path.isAbsolute(path)) return std.fs.path.resolve(ctx.a, &.{path});
    const cwd = try std.process.currentPathAlloc(ctx.io, ctx.a);
    return std.fs.path.resolve(ctx.a, &.{ cwd, path });
}

pub fn nowNs(io: std.Io) i96 {
    return std.Io.Clock.awake.now(io).toNanoseconds();
}

/// `round(x, places)` for 0..3 decimal places.
pub fn roundTo(x: f64, comptime places: u2) f64 {
    const scale: f64 = switch (places) {
        0 => 1.0,
        1 => 10.0,
        2 => 100.0,
        3 => 1000.0,
    };
    return @round(x * scale) / scale;
}

// ---------------------------------------------------------------------------
// strict JSON accessors (external JSON can neither trap nor be silently coerced)
// ---------------------------------------------------------------------------

pub fn objGet(v: Json, key: []const u8) ?Json {
    return switch (v) {
        .object => |m| m.get(key),
        else => null,
    };
}

pub fn jsonStr(v: ?Json) ?[]const u8 {
    const val = v orelse return null;
    return switch (val) {
        .string => |s| s,
        else => null,
    };
}

/// An `.integer`, or a `.float` that is integral and in range; null for anything else.
pub fn intOf(v: ?Json) ?i64 {
    const val = v orelse return null;
    return switch (val) {
        .integer => |n| n,
        .float => |f| floatToInt(f),
        else => null,
    };
}

fn floatToInt(f: f64) ?i64 {
    // NaN fails both comparisons, so it lands in the null branch too.
    if (!(f >= -float_int_limit and f <= float_int_limit)) return null;
    if (f != @trunc(f)) return null;
    return @intFromFloat(f);
}

pub fn f64Of(v: ?Json) ?f64 {
    const val = v orelse return null;
    return switch (val) {
        .integer => |n| @floatFromInt(n),
        .float => |f| f,
        else => null,
    };
}

pub fn intField(v: Json, key: []const u8) ?i64 {
    return intOf(objGet(v, key));
}

pub fn strField(v: Json, key: []const u8) ?[]const u8 {
    return jsonStr(objGet(v, key));
}

/// Python truthiness for the scalar flags ttla emits (`true`, non-zero integers).
pub fn isTrue(v: ?Json) bool {
    const val = v orelse return false;
    return switch (val) {
        .bool => |b| b,
        .integer => |n| n != 0,
        else => false,
    };
}

const perf_int_fields = [_][]const u8{
    "ir_actions_compiled", "ir_preds_compiled", "eval_fallbacks",
    "vm_interp_steps",     "peak_table_bytes",  "metal_exec_ms",
    "metal_compile_ms",
};

/// Name of the first counter in `perf` that is present but not a strict integer.
pub fn badPerfField(perf: Json) ?[]const u8 {
    for (perf_int_fields) |key| {
        const v = objGet(perf, key) orelse continue;
        if (v == .null) continue;
        if (intOf(v) == null) return key;
    }
    return null;
}

/// Last line of `output` that is a JSON object holding a `status` key (`--perf-json`).
pub fn parsePerfJson(a: Allocator, output: []const u8) error{OutOfMemory}!?Json {
    var it = std.mem.splitBackwardsScalar(u8, output, '\n');
    while (it.next()) |raw| {
        const s = std.mem.trim(u8, raw, trim_set);
        if (s.len < 2 or s[0] != '{' or s[s.len - 1] != '}') continue;
        const obj = std.json.parseFromSliceLeaky(Json, a, s, .{}) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => continue,
        };
        if (obj == .object and obj.object.contains("status")) return obj;
    }
    return null;
}

/// The last `n` lines of `text` (no allocation).
pub fn lastLines(text: []const u8, n: usize) []const u8 {
    const body = if (std.mem.endsWith(u8, text, "\n")) text[0 .. text.len - 1] else text;
    var seen: usize = 0;
    var i = body.len;
    while (i > 0) : (i -= 1) {
        if (body[i - 1] != '\n') continue;
        seen += 1;
        if (seen == n) return body[i..];
    }
    return body;
}

// ---------------------------------------------------------------------------
// subprocesses
// ---------------------------------------------------------------------------

pub const Measured = struct {
    /// Exit code, `-signal` when killed by a signal, null on timeout.
    rc: ?i64,
    timed_out: bool,
    wall_ms: f64,
    cpu_ms: f64,
    user_ms: f64,
    sys_ms: f64,
    peak_rss_kb: u64,
    rss_mb: f64,
    /// stdout followed by stderr.
    output: []const u8,
};

const Drained = struct {
    stdout: []const u8,
    stderr: []const u8,
    timed_out: bool,
    rc: ?i64,
    rss_bytes: u64,
    user_ms: ?f64,
    sys_ms: ?f64,
};

const RusageTimes = struct {
    user_ms: ?f64 = null,
    sys_ms: ?f64 = null,
};

fn rusageTimes(rus: std.process.Child.ResourceUsageStatistics) RusageTimes {
    switch (builtin.os.tag) {
        .linux,
        .macos,
        .driverkit,
        .ios,
        .maccatalyst,
        .tvos,
        .visionos,
        .watchos,
        .dragonfly,
        .freebsd,
        .netbsd,
        .openbsd,
        .illumos,
        .serenity,
        => {
            const ru = rus.rusage orelse return .{};
            return .{ .user_ms = @max(tvMs(ru.utime), 0.0), .sys_ms = @max(tvMs(ru.stime), 0.0) };
        },
        else => return .{},
    }
}

fn termCode(term: std.process.Child.Term) ?i64 {
    return switch (term) {
        .exited => |c| c,
        .signal => |s| -@as(i64, @intCast(@backingInt(s))),
        else => null,
    };
}

fn timeoutMs(timeout_s: f64) i64 {
    return @intFromFloat(@min(timeout_s * 1000.0, float_int_limit / 1.0e6));
}

fn deadlineIn(io: std.Io, ms: i64) std.Io.Timeout {
    const dur: std.Io.Timeout = .{ .duration = .{
        .raw = .fromMilliseconds(ms),
        .clock = .awake,
    } };
    return dur.toDeadline(io);
}

/// Spawn `argv`, collect stdout+stderr, reap it (the deferred `kill` also fires on timeout,
/// on the output cap and on every error path) and read its peak RSS.
fn spawnAndDrain(
    ctx: *const Ctx,
    argv: []const []const u8,
    cwd: ?[]const u8,
    timeout_s: f64,
    env: ?*const std.process.Environ.Map,
) !Drained {
    const ms = timeoutMs(timeout_s);
    const timeout = deadlineIn(ctx.io, ms);
    const deadline_ns = nowNs(ctx.io) + @as(i96, ms) * ns_per_ms;
    var child = std.process.spawn(ctx.io, .{
        .argv = argv,
        .cwd = if (cwd) |p| .{ .path = p } else .inherit,
        .environ_map = env,
        .stdin = .ignore,
        .stdout = .pipe,
        .stderr = .pipe,
        .request_resource_usage_statistics = true,
    }) catch |e| return fatal(ctx, "cannot execute {s}: {s}", .{ argv[0], @errorName(e) });
    defer child.kill(ctx.io);
    var buf: std.Io.File.MultiReader.Buffer(2) = undefined;
    var mr: std.Io.File.MultiReader = undefined;
    mr.init(ctx.gpa, ctx.io, buf.toStreams(), &.{ child.stdout.?, child.stderr.? });
    defer mr.deinit();
    var timed_out = false;
    // `fill` only reports `Timeout` while idle, so a child that never stops writing must be
    // cut off here: check the deadline and the buffered size after every successful fill.
    while (mr.fill(poll_reserve_bytes, timeout)) |_| {
        if (nowNs(ctx.io) >= deadline_ns) {
            timed_out = true;
            break;
        }
        const buffered = mr.reader(0).bufferedLen() + mr.reader(1).bufferedLen();
        if (buffered > max_capture_bytes) {
            return fatal(ctx, "{s}: output exceeded {d} bytes; killed", .{
                argv[0], max_capture_bytes,
            });
        }
    } else |e| switch (e) {
        error.EndOfStream => {},
        error.Timeout => timed_out = true,
        else => return e,
    }
    const so = try ctx.a.dupe(u8, mr.reader(0).buffered());
    const se = try ctx.a.dupe(u8, mr.reader(1).buffered());
    if (timed_out) {
        return .{
            .stdout = so,
            .stderr = se,
            .timed_out = true,
            .rc = null,
            .rss_bytes = 0,
            .user_ms = null,
            .sys_ms = null,
        };
    }
    try mr.checkAnyError();
    const rc = termCode(try child.wait(ctx.io));
    const rss_bytes: u64 = @intCast(child.resource_usage_statistics.getMaxRss() orelse 0);
    const rt = rusageTimes(child.resource_usage_statistics);
    return .{
        .stdout = so,
        .stderr = se,
        .timed_out = false,
        .rc = rc,
        .rss_bytes = rss_bytes,
        .user_ms = rt.user_ms,
        .sys_ms = rt.sys_ms,
    };
}

fn tvMs(tv: anytype) f64 {
    return @as(f64, @floatFromInt(tv.sec)) * 1000.0 + @as(f64, @floatFromInt(tv.usec)) / 1000.0;
}

/// Run `argv` capturing wall ms, rusage user/sys/CPU ms and peak RSS (KiB & MB).
pub fn measure(
    ctx: *const Ctx,
    argv: []const []const u8,
    cwd: ?[]const u8,
    timeout_s: f64,
) !Measured {
    return measureWithEnv(ctx, argv, cwd, timeout_s, null);
}

/// Like `measure`, with an optional child environment override.
pub fn measureWithEnv(
    ctx: *const Ctx,
    argv: []const []const u8,
    cwd: ?[]const u8,
    timeout_s: f64,
    env: ?*const std.process.Environ.Map,
) !Measured {
    const t0 = nowNs(ctx.io);
    const ru0 = std.posix.getrusage(std.posix.rusage.CHILDREN);
    const d = try spawnAndDrain(ctx, argv, cwd, timeout_s, env);
    const wall_ns = nowNs(ctx.io) - t0;
    const ru1 = std.posix.getrusage(std.posix.rusage.CHILDREN);
    const user_ms = d.user_ms orelse @max(tvMs(ru1.utime) - tvMs(ru0.utime), 0.0);
    const sys_ms = d.sys_ms orelse @max(tvMs(ru1.stime) - tvMs(ru0.stime), 0.0);
    const rss_mb = @as(f64, @floatFromInt(d.rss_bytes)) / bytes_per_mb;
    return .{
        .rc = d.rc,
        .timed_out = d.timed_out,
        .wall_ms = @as(f64, @floatFromInt(wall_ns)) / 1.0e6,
        .cpu_ms = @max(user_ms + sys_ms, 0.0),
        .user_ms = user_ms,
        .sys_ms = sys_ms,
        .peak_rss_kb = d.rss_bytes / 1024,
        .rss_mb = rss_mb,
        .output = try std.mem.concat(ctx.a, u8, &.{ d.stdout, d.stderr }),
    };
}

pub const Plain = struct {
    code: u8,
    stdout: []const u8,
    stderr: []const u8,
};

/// Run to completion capturing output. A missing executable surfaces as `error.FileNotFound`
/// so optional tools (`node`, `perf`) can be told apart from real failures.
pub fn runPlain(ctx: *const Ctx, argv: []const []const u8, cwd: ?[]const u8) !Plain {
    const res = try std.process.run(ctx.a, ctx.io, .{
        .argv = argv,
        .cwd = if (cwd) |p| .{ .path = p } else .inherit,
        .timeout = .{ .duration = .{ .raw = .fromSeconds(plain_timeout_s), .clock = .awake } },
    });
    const code: u8 = switch (res.term) {
        .exited => |c| c,
        else => 255,
    };
    return .{ .code = code, .stdout = res.stdout, .stderr = res.stderr };
}

// ---------------------------------------------------------------------------
// one ttla case run
// ---------------------------------------------------------------------------

/// Hardware counters from `perf stat` (Linux only).
pub const Pmu = struct {
    instructions: ?i64 = null,
    cycles: ?i64 = null,
    llc_misses: ?i64 = null,
    branch_misses: ?i64 = null,
    context_switches: ?i64 = null,
    ipc: ?f64 = null,
    ins_per_distinct: ?f64 = null,
};

/// Result of one measured ttla run (or the median of several).
pub const Res = struct {
    rc: ?i64,
    timed_out: bool,
    status: []const u8,
    distinct: ?i64,
    generated: ?i64,
    depth: ?i64,
    wall_ms: f64,
    cpu_ms: f64,
    user_ms: f64 = 0.0,
    sys_ms: f64 = 0.0,
    peak_rss_kb: u64 = 0,
    rss_mb: f64,
    /// A JSON object, or `.null` when ttla printed no counters.
    perf: Json,
    tail: []const u8,
    trials: ?i64 = null,
    pmu: ?Pmu = null,
    confirmed_cpu_ms: ?f64 = null,
    confirmed_base_cpu_ms: ?f64 = null,
};

pub const CaseArgs = struct {
    bin: []const u8,
    spec: []const u8,
    cfg: ?[]const u8,
    workers: u32 = 1,
    timeout_s: f64 = 120.0,
    extra_args: []const []const u8 = &.{},
    env: ?*const std.process.Environ.Map = null,
};

pub fn buildArgv(a: Allocator, ca: CaseArgs) ![]const []const u8 {
    const workers = try std.fmt.allocPrint(a, "{d}", .{ca.workers});
    var argv: std.ArrayList([]const u8) = .empty;
    try argv.appendSlice(a, &.{ ca.bin, "--perf-json", "-workers", workers });
    try argv.appendSlice(a, ca.extra_args);
    if (ca.cfg) |cfg| try argv.appendSlice(a, &.{ "-config", cfg });
    try argv.append(a, ca.spec);
    return argv.items;
}

fn statusOf(parsed: ?Json, timed_out: bool) []const u8 {
    if (timed_out) return "timeout";
    const p = parsed orelse return "crash";
    return strField(p, "status") orelse "crash";
}

pub fn runCaseOnce(ctx: *const Ctx, ca: CaseArgs) !Res {
    const argv = try buildArgv(ctx.a, ca);
    const run_cwd = std.fs.path.dirname(ca.spec) orelse ".";
    const m = try measureWithEnv(ctx, argv, run_cwd, ca.timeout_s, ca.env);
    const parsed = try parsePerfJson(ctx.a, m.output);
    const perf: Json = if (parsed) |p| (objGet(p, "perf") orelse .null) else .null;
    var status = statusOf(parsed, m.timed_out);
    var tail: []const u8 = if (parsed == null) lastLines(m.output, tail_lines) else "";
    if (badPerfField(perf)) |bad| {
        status = "crash";
        tail = try std.fmt.allocPrint(ctx.a, "malformed perf counter: {s}", .{bad});
    }
    const p: Json = parsed orelse .null;
    return .{
        .rc = m.rc,
        .timed_out = m.timed_out,
        .status = status,
        .distinct = intField(p, "distinct"),
        .generated = intField(p, "generated"),
        .depth = intField(p, "depth"),
        .wall_ms = roundTo(m.wall_ms, 3),
        .cpu_ms = roundTo(m.cpu_ms, 3),
        .user_ms = roundTo(m.user_ms, 3),
        .sys_ms = roundTo(m.sys_ms, 3),
        .peak_rss_kb = m.peak_rss_kb,
        .rss_mb = roundTo(m.rss_mb, 2),
        .perf = perf,
        .tail = tail,
    };
}

test "parsePerfJson takes the last status-bearing JSON object line" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const text =
        "{\"status\":\"ok\",\"distinct\":1}\nnoise {x}\n  {\"nostatus\":1}  \n" ++
        "{\"status\":\"ok\",\"distinct\":4,\"perf\":{\"tier\":\"jit\"}}\r\n{broken}\n";
    const got = (try parsePerfJson(arena.allocator(), text)).?;
    try std.testing.expectEqual(@as(?i64, 4), intField(got, "distinct"));
    try std.testing.expectEqualStrings("jit", strField(objGet(got, "perf").?, "tier").?);
    try std.testing.expect(try parsePerfJson(arena.allocator(), "no json\n{}\n") == null);
}

test "buildArgv puts workers, extra args, config and spec in ttla order" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const ca: CaseArgs = .{
        .bin = "/b/ttla",
        .spec = "/s/A.tla",
        .cfg = "/s/A.cfg",
        .workers = 4,
        .extra_args = &.{"--gpu"},
    };
    const argv = try buildArgv(arena.allocator(), ca);
    const want = [_][]const u8{
        "/b/ttla", "--perf-json", "-workers", "4", "--gpu", "-config", "/s/A.cfg", "/s/A.tla",
    };
    try std.testing.expectEqual(want.len, argv.len);
    for (want, argv) |w, got| try std.testing.expectEqualStrings(w, got);
}

test "intOf never traps and never coerces malformed numbers" {
    try std.testing.expectEqual(@as(?i64, 7), intOf(.{ .integer = 7 }));
    try std.testing.expectEqual(@as(?i64, -3), intOf(.{ .float = -3.0 }));
    try std.testing.expect(intOf(.{ .float = 2.5 }) == null);
    try std.testing.expect(intOf(.{ .float = std.math.nan(f64) }) == null);
    try std.testing.expect(intOf(.{ .float = std.math.inf(f64) }) == null);
    try std.testing.expect(intOf(.{ .float = 1.0e30 }) == null);
    try std.testing.expect(intOf(.{ .string = "3" }) == null);
    try std.testing.expect(intOf(null) == null);
}

test "badPerfField names a counter that is not a strict integer" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const good_text = "{\"eval_fallbacks\":0,\"x\":\"s\"}";
    const good = try std.json.parseFromSliceLeaky(Json, a, good_text, .{});
    const bad = try std.json.parseFromSliceLeaky(Json, a, "{\"vm_interp_steps\":1.5}", .{});
    try std.testing.expect(badPerfField(good) == null);
    try std.testing.expectEqualStrings("vm_interp_steps", badPerfField(bad).?);
    try std.testing.expect(badPerfField(.null) == null);
}

test "lastLines keeps the final n lines and roundTo rounds half away from zero" {
    try std.testing.expectEqualStrings("b\nc", lastLines("a\nb\nc\n", 2));
    try std.testing.expectEqualStrings("a\nb", lastLines("a\nb", 12));
    try std.testing.expectEqual(@as(f64, 1.235), roundTo(1.2346, 3));
    try std.testing.expectEqual(@as(f64, 12.35), roundTo(12.345001, 2));
}

/// Test-only `Ctx` over the testing `Io`; `env` must outlive the returned value.
pub fn testCtx(a: Allocator, env: *const std.process.Environ.Map) Ctx {
    return .{
        .a = a,
        .gpa = std.testing.allocator,
        .io = std.testing.io,
        .environ = env,
        .root = "",
    };
}

test "writeFile writes through a symlinked directory and ensureDir keeps real errors" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var env: std.process.Environ.Map = .init(std.testing.allocator);
    defer env.deinit();
    const ctx = testCtx(arena.allocator(), &env);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDir(ctx.io, "real", .default_dir);
    try tmp.dir.symLink(ctx.io, "real", "link", .{ .is_directory = true });
    const base = try std.fmt.allocPrint(ctx.a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    const direct = try std.fs.path.join(ctx.a, &.{ base, "link", "direct.txt" });
    const nested = try std.fs.path.join(ctx.a, &.{ base, "link", "fresh", "out.txt" });
    try writeFile(&ctx, direct, "one");
    try writeFile(&ctx, nested, "two");
    const one = try tmp.dir.readFileAlloc(ctx.io, "real/direct.txt", ctx.a, .limited(16));
    const two = try tmp.dir.readFileAlloc(ctx.io, "real/fresh/out.txt", ctx.a, .limited(16));
    try std.testing.expectEqualStrings("one", one);
    try std.testing.expectEqualStrings("two", two);
    try ensureDir(&ctx, "/");
    try ensureDir(&ctx, "");
    try ensureDir(&ctx, ".");
    // A regular file where a directory is required is a real error, not "create it".
    try std.testing.expectError(error.Fatal, ensureDir(&ctx, direct));
}

test "measure captures rusage user_ms, sys_ms, and peak_rss_kb" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var env: std.process.Environ.Map = .init(std.testing.allocator);
    defer env.deinit();
    const ctx = testCtx(arena.allocator(), &env);
    const script = "i=0; while [ $i -lt 5000 ]; do i=$((i+1)); done";
    const argv = [_][]const u8{ "/bin/sh", "-c", script };
    const m = try measure(&ctx, &argv, null, 10.0);
    try std.testing.expect(!m.timed_out);
    try std.testing.expectEqual(@as(?i64, 0), m.rc);
    try std.testing.expect(m.user_ms >= 0.0 and m.sys_ms >= 0.0);
    try std.testing.expectApproxEqAbs(m.user_ms + m.sys_ms, m.cpu_ms, 0.001);
    try std.testing.expect(m.peak_rss_kb > 0);
}

test "measure cuts off a child that never stops writing at the deadline" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var env: std.process.Environ.Map = .init(std.testing.allocator);
    defer env.deinit();
    const ctx = testCtx(arena.allocator(), &env);
    const argv = [_][]const u8{ "/bin/sh", "-c", "while :; do echo spam; done" };
    const m = try measure(&ctx, &argv, null, 0.3);
    try std.testing.expect(m.timed_out);
    try std.testing.expectEqual(@as(?i64, null), m.rc);
    try std.testing.expect(m.output.len > 0);
    try std.testing.expect(m.wall_ms < 10_000.0);
}

test "requireBaselineShape rejects every malformed baseline root" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var env: std.process.Environ.Map = .init(std.testing.allocator);
    defer env.deinit();
    const ctx = testCtx(arena.allocator(), &env);
    const good = "{\"cases\":{},\"cold_start\":null,\"wasm\":{\"present\":false}}";
    const bad = [_][]const u8{
        "[]",
        "{}",
        "{\"cases\":[]}",
        "{\"cases\":{},\"wasm\":\"corrupt\"}",
        "{\"cases\":{},\"cold_start\":3}",
    };
    const doc = try std.json.parseFromSliceLeaky(Json, ctx.a, good, .{});
    try requireBaselineShape(&ctx, "good.json", doc);
    for (bad) |text| {
        const parsed = try std.json.parseFromSliceLeaky(Json, ctx.a, text, .{});
        try std.testing.expectError(error.Fatal, requireBaselineShape(&ctx, "bad.json", parsed));
    }
}

/// The parsed baseline lockfile. A missing file is fatal unless optional (e.g. dueling
/// against `--base`); any malformed document is fatal, never a silent green gate.
pub fn loadBaseline(
    ctx: *const Ctx,
    path: []const u8,
    explicit: bool,
    require_default: bool,
) !?Json {
    if (try fileSize(ctx, path) == null) {
        if (explicit) return fatal(ctx, "--baseline file not found: {s}", .{path});
        if (require_default) {
            return fatal(
                ctx,
                "baseline file not found: {s} (pass --update-baseline to create " ++
                    "or --no-baseline to skip baseline locks)",
                .{path},
            );
        }
        return null;
    }
    const doc = try parseJsonFile(ctx, path);
    try requireBaselineShape(ctx, path, doc);
    return doc;
}

test "loadBaseline fails loud on missing required paths and malformed documents" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var env: std.process.Environ.Map = .init(std.testing.allocator);
    defer env.deinit();
    const ctx = testCtx(arena.allocator(), &env);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(ctx.a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    const missing = try std.fs.path.join(ctx.a, &.{ dir, "none.json" });
    const bad = try std.fs.path.join(ctx.a, &.{ dir, "bad.json" });
    const good = try std.fs.path.join(ctx.a, &.{ dir, "good.json" });
    try tmp.dir.writeFile(ctx.io, .{ .sub_path = "bad.json", .data = "{\"cases\": []}" });
    try tmp.dir.writeFile(ctx.io, .{ .sub_path = "good.json", .data = "{\"cases\": {}}" });
    try std.testing.expect(try loadBaseline(&ctx, missing, false, false) == null);
    try std.testing.expectError(error.Fatal, loadBaseline(&ctx, missing, false, true));
    try std.testing.expectError(error.Fatal, loadBaseline(&ctx, missing, true, false));
    try std.testing.expectError(error.Fatal, loadBaseline(&ctx, bad, false, true));
    const doc = (try loadBaseline(&ctx, good, true, true)).?;
    try std.testing.expect(doc.object.get("cases").? == .object);
}
