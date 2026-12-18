//! `--tier dst-sentinel`: the nightly DST online-oracle throughput floor. Builds and runs
//! `zig build dst-demo -Doptimize=safe` three times, takes the median `pushes/s`, and
//! publishes `median=`, `trials=` and `regressed=` to `$GITHUB_OUTPUT` when it is set.

const std = @import("std");
const proc = @import("proc.zig");
const report = @import("report.zig");
const Ctx = proc.Ctx;

const trials: usize = 3;
const floor_pushes_per_sec: u64 = 50_000;
const marker = "pushes/s";
const stderr_shown: usize = 1500;

fn isSpace(c: u8) bool {
    return c == ' ' or (c >= '\t' and c <= '\r');
}

/// First `<digits><whitespace>pushes/s` figure (the Python regex `(\d+)\s+pushes/s`).
pub fn parsePushesPerSec(text: []const u8) error{Overflow}!?u64 {
    var from: usize = 0;
    while (std.mem.indexOfPos(u8, text, from, marker)) |at| {
        from = at + marker.len;
        var digits_end = at;
        while (digits_end > 0 and isSpace(text[digits_end - 1])) digits_end -= 1;
        if (digits_end == at) continue;
        var digits_start = digits_end;
        while (digits_start > 0 and std.ascii.isDigit(text[digits_start - 1])) digits_start -= 1;
        if (digits_start == digits_end) continue;
        return std.fmt.parseInt(u64, text[digits_start..digits_end], 10) catch error.Overflow;
    }
    return null;
}

fn trialRate(ctx: *const Ctx, n: usize) !u64 {
    const argv = [_][]const u8{ "zig", "build", "dst-demo", "-Doptimize=safe" };
    const r = proc.runPlain(ctx, &argv, ctx.root) catch |e| {
        return proc.fatal(ctx, "dst-sentinel trial {d}: cannot run zig: {s}", .{
            n, @errorName(e),
        });
    };
    if (r.code != 0) {
        const err = std.mem.trim(u8, r.stderr, proc.trim_set);
        const shown = err[0..@min(err.len, stderr_shown)];
        return proc.fatal(ctx, "dst-sentinel trial {d}: zig build exited {d}:\n{s}", .{
            n, r.code, shown,
        });
    }
    const text = try std.mem.concat(ctx.a, u8, &.{ r.stdout, "\n", r.stderr });
    const rate = parsePushesPerSec(text) catch
        return proc.fatal(ctx, "dst-sentinel trial {d}: pushes/s does not fit in 64 bits", .{n});
    return rate orelse return proc.fatal(ctx, "Missing pushes/s in output:\n{s}", .{text});
}

fn listRates(ctx: *const Ctx, rates: []const u64) ![]const u8 {
    var buf: std.ArrayList(u8) = .empty;
    try buf.append(ctx.a, '[');
    for (rates, 0..) |rate, i| {
        if (i > 0) try buf.appendSlice(ctx.a, ", ");
        try buf.print(ctx.a, "{d}", .{rate});
    }
    try buf.append(ctx.a, ']');
    return buf.items;
}

/// `$GITHUB_OUTPUT`, or null when unset or empty (an empty value is local mode too).
fn outputPath(ctx: *const Ctx) ?[]const u8 {
    const value = ctx.environ.get("GITHUB_OUTPUT") orelse return null;
    return if (value.len == 0) null else value;
}

/// Append `text` to the GitHub Actions output file at `path` (created, with its parent
/// directory, when missing). A final line left without `\n` is terminated first.
fn appendOutput(ctx: *const Ctx, path: []const u8, text: []const u8) !void {
    const old: []const u8 = if (try proc.fileSize(ctx, path) != null)
        try proc.readFile(ctx, path)
    else
        "";
    const sep: []const u8 = if (old.len > 0 and old[old.len - 1] != '\n') "\n" else "";
    try proc.writeFile(ctx, path, try std.mem.concat(ctx.a, u8, &.{ old, sep, text }));
}

/// Publish the verdict. A regression exits 0 under `$GITHUB_OUTPUT` (the workflow's next
/// step reads `regressed=`); outside CI it exits 1 so a local run cannot pass silently.
fn finish(ctx: *const Ctx, median: u64, list: []const u8) !u8 {
    const regressed = median < floor_pushes_per_sec;
    const gh_out = outputPath(ctx) orelse {
        if (!regressed) return 0;
        try proc.errLine(ctx, "FAIL: median {d} pushes/s is below the {d} floor\n", .{
            median, floor_pushes_per_sec,
        });
        return 1;
    };
    const lines = try std.fmt.allocPrint(
        ctx.a,
        "median={d}\ntrials={s}\nregressed={s}\n",
        .{ median, list, if (regressed) "true" else "false" },
    );
    try appendOutput(ctx, gh_out, lines);
    return 0;
}

/// Run the sentinel: three trials, then publish the median against the floor.
pub fn run(ctx: *const Ctx) !u8 {
    var rates: [trials]u64 = undefined;
    for (&rates, 0..) |*slot, n| slot.* = try trialRate(ctx, n + 1);
    const median = try report.medianU64(ctx.a, &rates);
    const list = try listRates(ctx, &rates);
    try proc.out(ctx, "DST online oracle pushes/s trials={s} median={d} floor={d}\n", .{
        list, median, floor_pushes_per_sec,
    });
    return finish(ctx, median, list);
}

test "parsePushesPerSec reads the dst_sim_demo report line" {
    const line = "dst_sim_demo: prepare=12 us | 1000 seeds x 10 steps (11000 pushes) in " ++
        "100.44 ms (9.13 us/push, 109518 pushes/s) | RSS 1->2 KiB (delta 1 KiB, HWM 3 KiB)\n";
    try std.testing.expectEqual(@as(?u64, 109518), try parsePushesPerSec(line));
    try std.testing.expectEqual(@as(?u64, 7), try parsePushesPerSec("7\t pushes/s"));
    const many = "x pushes/s 5 pushes/s 9 pushes/s";
    try std.testing.expectEqual(@as(?u64, 5), try parsePushesPerSec(many));
}

test "parsePushesPerSec rejects text the regex would not match" {
    try std.testing.expect(try parsePushesPerSec("") == null);
    try std.testing.expect(try parsePushesPerSec("fast pushes/s") == null);
    try std.testing.expect(try parsePushesPerSec("42pushes/s") == null);
    try std.testing.expect(try parsePushesPerSec("42 pushes") == null);
    const huge = "99999999999999999999 pushes/s";
    try std.testing.expectError(error.Overflow, parsePushesPerSec(huge));
}

test "finish treats an empty GITHUB_OUTPUT as local mode and appends after a missing newline" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var env: std.process.Environ.Map = .init(std.testing.allocator);
    defer env.deinit();
    const ctx = proc.testCtx(arena.allocator(), &env);
    try env.put("GITHUB_OUTPUT", "");
    try std.testing.expectEqual(@as(u8, 1), try finish(&ctx, floor_pushes_per_sec - 1, "[1]"));
    try std.testing.expectEqual(@as(u8, 0), try finish(&ctx, floor_pushes_per_sec, "[1]"));
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(ctx.a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    try tmp.dir.writeFile(ctx.io, .{ .sub_path = "out.txt", .data = "prior=1" });
    try env.put("GITHUB_OUTPUT", try std.fs.path.join(ctx.a, &.{ dir, "out.txt" }));
    try std.testing.expectEqual(@as(u8, 0), try finish(&ctx, 49_999, "[1, 2]"));
    try std.testing.expectEqual(@as(u8, 0), try finish(&ctx, 50_000, "[3]"));
    const got = try tmp.dir.readFileAlloc(ctx.io, "out.txt", ctx.a, .limited(1024));
    const want = "prior=1\nmedian=49999\ntrials=[1, 2]\nregressed=true\n" ++
        "median=50000\ntrials=[3]\nregressed=false\n";
    try std.testing.expectEqualStrings(want, got);
    try env.put("GITHUB_OUTPUT", try std.fs.path.join(ctx.a, &.{ dir, "new", "out.txt" }));
    try std.testing.expectEqual(@as(u8, 0), try finish(&ctx, 60_000, "[4]"));
    const fresh = try tmp.dir.readFileAlloc(ctx.io, "new/out.txt", ctx.a, .limited(1024));
    try std.testing.expectEqualStrings("median=60000\ntrials=[4]\nregressed=false\n", fresh);
}
