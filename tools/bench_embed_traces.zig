//! Gating embedding benchmark: 10,000 short execution traces against one multi-module TLA+ spec.
//!
//! Compares:
//!   1. Prepared `tiger_tla.Model` reuse (`prepare` once, `validateTrace` 10,000 times)
//!   2. One-shot `tiger_tla.validateTrace` (re-parses/re-prepares per trace, sampled 200 runs)
//!   3. Subprocess `ttla --trace` (optional `--ttla /path/to/ttla`, sampled 40 runs)
//!
//! Reports wall time, us/trace, divergence verification, and Linux `/proc/self/status` RSS deltas.

const std = @import("std");
const builtin = @import("builtin");
const assert = std.debug.assert;
const ttla = @import("tiger_tla");

const total_traces: u32 = 10_000;
const oneshot_samples: u32 = 200;
const subproc_samples: u32 = 40;

const base_mod =
    \\---- MODULE RingBase ----
    \\EXTENDS Naturals
    \\Nodes == 0..3
    \\NextNode(n) == (n + 1) % 4
    \\MaxSteps == 5
    \\====
;

const helper_mod =
    \\---- MODULE RingGuard ----
    \\EXTENDS Naturals, RingBase
    \\CanPass(s) == s < MaxSteps
    \\====
;

const main_mod =
    \\---- MODULE RingProto ----
    \\EXTENDS Naturals, RingBase, RingGuard
    \\VARIABLES holder, step, ack
    \\Init == holder = 0 /\ step = 0 /\ ack = FALSE
    \\Pass == CanPass(step) /\ holder' = NextNode(holder) /\ step' = step + 1 /\ ack' = ~ack
    \\Done == step = MaxSteps /\ UNCHANGED <<holder, step, ack>>
    \\Next == Pass \/ Done
    \\Safe == holder \in Nodes /\ step <= MaxSteps
    \\====
;

const cfg_text = "INIT Init\nNEXT Next\nINVARIANT Safe\n";

const valid_trace =
    "{\"holder\":0,\"step\":0,\"ack\":false}\n" ++
    "{\"holder\":1,\"step\":1,\"ack\":true}\n" ++
    "{\"holder\":2,\"step\":2,\"ack\":false}\n" ++
    "{\"holder\":3,\"step\":3,\"ack\":true}\n" ++
    "{\"holder\":0,\"step\":4,\"ack\":false}\n" ++
    "{\"holder\":1,\"step\":5,\"ack\":true}\n";

const diverged_trace =
    "{\"holder\":0,\"step\":0,\"ack\":false}\n" ++
    "{\"holder\":1,\"step\":1,\"ack\":true}\n" ++
    "{\"holder\":2,\"step\":2,\"ack\":false}\n" ++
    "{\"holder\":0,\"step\":3,\"ack\":true}\n";

const RssStats = struct {
    vm_rss_kib: u64 = 0,
    vm_hwm_kib: u64 = 0,
};

fn read_linux_rss(io: std.Io) RssStats {
    if (comptime builtin.target.os.tag != .linux) return .{};
    var buf: [4096]u8 = undefined;
    const f = std.Io.Dir.openFileAbsolute(io, "/proc/self/status", .{}) catch return .{};
    defer f.close(io);
    const n = f.readPositionalAll(io, &buf, 0) catch return .{};
    var out: RssStats = .{};
    var it = std.mem.splitScalar(u8, buf[0..n], '\n');
    while (it.next()) |line| {
        if (std.mem.startsWith(u8, line, "VmRSS:")) {
            out.vm_rss_kib = parse_kib(line["VmRSS:".len..]);
        } else if (std.mem.startsWith(u8, line, "VmHWM:")) {
            out.vm_hwm_kib = parse_kib(line["VmHWM:".len..]);
        }
    }
    return out;
}

fn parse_kib(tail: []const u8) u64 {
    const trimmed = std.mem.trim(u8, tail, " \t\r\n");
    var end: usize = 0;
    while (end < trimmed.len and std.ascii.isDigit(trimmed[end])) : (end += 1) {}
    if (end == 0) return 0;
    return std.fmt.parseInt(u64, trimmed[0..end], 10) catch 0;
}

fn bench_prepared(gpa: std.mem.Allocator, io: std.Io, ws: ttla.Workspace) !void {
    assert(total_traces > 0);
    const t_prep0 = std.Io.Timestamp.now(io, .awake);
    const model = switch (try ttla.prepare(gpa, ws)) {
        .ready => |m| m,
        .rejected => |d| {
            var diag = d;
            defer diag.deinit();
            std.debug.print("prepare failed: {s}\n", .{diag.message});
            return error.PrepareFailed;
        },
    };
    defer model.deinit();
    const prep_ns = t_prep0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds;
    const prep_us = @divTrunc(prep_ns, 1000);

    // Warm 10 runs to stabilize allocator slabs before measuring retained RSS delta.
    var w: u32 = 0;
    while (w < 10) : (w += 1) {
        var r = try model.validateTrace(if (w % 2 == 0) valid_trace else diverged_trace, .{});
        r.deinit();
    }
    const rss_before = read_linux_rss(io);
    const t0 = std.Io.Timestamp.now(io, .awake);
    var ok_count: u32 = 0;
    var div_count: u32 = 0;
    var diff_count: u32 = 0;
    var i: u32 = 0;
    while (i < total_traces) : (i += 1) {
        const is_div = (i % 10 == 9);
        var res = try model.validateTrace(if (is_div) diverged_trace else valid_trace, .{});
        defer res.deinit();
        if (is_div) {
            if (res.status != .diverged or res.diverged_line != 4) return error.BadBenchVerdict;
            div_count += 1;
            if (res.diffs.len > 0) diff_count += 1;
        } else {
            if (res.status != .ok or res.states_matched != 6) return error.BadBenchVerdict;
            ok_count += 1;
        }
    }
    const elapsed_ns = t0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds;
    const rss_after = read_linux_rss(io);
    const elapsed_ms: f64 = @as(f64, @floatFromInt(elapsed_ns)) / 1_000_000.0;
    const per_trace_us: f64 = (@as(f64, @floatFromInt(elapsed_ns)) / 1_000.0) /
        @as(f64, @floatFromInt(total_traces));
    const rss_delta: i64 = @as(i64, @intCast(rss_after.vm_rss_kib)) -
        @as(i64, @intCast(rss_before.vm_rss_kib));
    std.debug.print(
        "PREPARED_MODEL: prep={d}us | {d} traces in {d:.2}ms ({d:.2} us/trace) | " ++
            "ok={d} div={d} diffs={d} | " ++
            "rss_before={d}KiB rss_after={d}KiB delta={d}KiB peak={d}KiB\n",
        .{
            prep_us,
            total_traces,
            elapsed_ms,
            per_trace_us,
            ok_count,
            div_count,
            diff_count,
            rss_before.vm_rss_kib,
            rss_after.vm_rss_kib,
            rss_delta,
            rss_after.vm_hwm_kib,
        },
    );
}

fn bench_oneshot(gpa: std.mem.Allocator, io: std.Io, ws: ttla.Workspace) !void {
    assert(oneshot_samples > 0);
    const t0 = std.Io.Timestamp.now(io, .awake);
    var i: u32 = 0;
    while (i < oneshot_samples) : (i += 1) {
        const is_div = (i % 10 == 9);
        var res = try ttla.validateTrace(gpa, ws, if (is_div) diverged_trace else valid_trace, .{});
        defer res.deinit();
        if (is_div and res.status != .diverged) return error.BadBenchVerdict;
        if (!is_div and res.status != .ok) return error.BadBenchVerdict;
    }
    const elapsed_ns = t0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds;
    const per_trace_us: f64 = (@as(f64, @floatFromInt(elapsed_ns)) / 1_000.0) /
        @as(f64, @floatFromInt(oneshot_samples));
    const proj_10k_ms: f64 = per_trace_us * @as(f64, @floatFromInt(total_traces)) / 1_000.0;
    std.debug.print(
        "ONESHOT_API:    {d} samples in {d:.2}ms ({d:.2} us/trace) | 10k projected={d:.2}ms\n",
        .{
            oneshot_samples,
            @as(f64, @floatFromInt(elapsed_ns)) / 1_000_000.0,
            per_trace_us,
            proj_10k_ms,
        },
    );
}

/// Ensure `dir_path` exists, probing `openDir` first so symlinked parents/targets do not
/// trigger Zig's `createDirPath` `NotDir` check on macOS.
fn ensure_dir(io: std.Io, dir_path: []const u8) !void {
    const cwd = std.Io.Dir.cwd();
    if (cwd.openDir(io, dir_path, .{})) |opened| {
        opened.close(io);
        return;
    } else |e| switch (e) {
        error.FileNotFound => {},
        else => return e,
    }
    cwd.createDir(io, dir_path, .default_dir) catch |e| switch (e) {
        error.PathAlreadyExists => {},
        else => return e,
    };
}

fn bench_subprocess(io: std.Io, ttla_path: []const u8) !void {
    assert(ttla_path.len > 0);
    const tmp_dir = "/tmp/ttla-embed-bench";
    try ensure_dir(io, tmp_dir);
    var dir = try std.Io.Dir.cwd().openDir(io, tmp_dir, .{});
    defer dir.close(io);
    try dir.writeFile(io, .{ .sub_path = "RingBase.tla", .data = base_mod });
    try dir.writeFile(io, .{ .sub_path = "RingGuard.tla", .data = helper_mod });
    try dir.writeFile(io, .{ .sub_path = "RingProto.tla", .data = main_mod });
    try dir.writeFile(io, .{ .sub_path = "RingProto.cfg", .data = cfg_text });
    try dir.writeFile(io, .{ .sub_path = "valid.ndjson", .data = valid_trace });
    try dir.writeFile(io, .{ .sub_path = "diverged.ndjson", .data = diverged_trace });

    const t0 = std.Io.Timestamp.now(io, .awake);
    var i: u32 = 0;
    while (i < subproc_samples) : (i += 1) {
        const is_div = (i % 10 == 9);
        const trace_file = if (is_div)
            "/tmp/ttla-embed-bench/diverged.ndjson"
        else
            "/tmp/ttla-embed-bench/valid.ndjson";
        var child = try std.process.spawn(io, .{
            .argv = &.{
                ttla_path,
                "--trace",
                trace_file,
                "-config",
                "/tmp/ttla-embed-bench/RingProto.cfg",
                "/tmp/ttla-embed-bench/RingProto.tla",
            },
            .stdin = .ignore,
            .stdout = .ignore,
            .stderr = .ignore,
        });
        const term = try child.wait(io);
        const expected: u8 = if (is_div) 20 else 0;
        switch (term) {
            .exited => |code| if (code != expected) return error.BadSubprocExit,
            else => return error.BadSubprocExit,
        }
    }
    const elapsed_ns = t0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds;
    const per_trace_us: f64 = (@as(f64, @floatFromInt(elapsed_ns)) / 1_000.0) /
        @as(f64, @floatFromInt(subproc_samples));
    const proj_10k_ms: f64 = per_trace_us * @as(f64, @floatFromInt(total_traces)) / 1_000.0;
    std.debug.print(
        "SUBPROC_CLI:    {d} samples in {d:.2}ms ({d:.2} us/trace) | 10k projected={d:.2}ms\n",
        .{
            subproc_samples,
            @as(f64, @floatFromInt(elapsed_ns)) / 1_000_000.0,
            per_trace_us,
            proj_10k_ms,
        },
    );
}

pub fn main(init: std.process.Init.Minimal) !void {
    const gpa = std.heap.smp_allocator;
    var io_threaded: std.Io.Threaded = .init(gpa, .{});
    defer io_threaded.deinit();
    const io = io_threaded.io();
    var ttla_path: ?[]const u8 = null;
    var args = try init.args.iterateAllocator(gpa);
    defer args.deinit();
    _ = args.next();
    while (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "--ttla")) {
            ttla_path = args.next();
        }
    }
    const ws: ttla.Workspace = .{
        .root = .{ .name = "RingProto", .bytes = main_mod },
        .modules = &.{
            .{ .name = "RingBase", .bytes = base_mod },
            .{ .name = "RingGuard", .bytes = helper_mod },
        },
        .config = cfg_text,
    };
    try bench_prepared(gpa, io, ws);
    try bench_oneshot(gpa, io, ws);
    if (ttla_path) |p| try bench_subprocess(io, p);
}
