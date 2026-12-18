//! The `scale` tier: multicore scaling check (1/4/8 workers) with distinct-state invariance.

const std = @import("std");
const proc = @import("proc.zig");
const models = @import("models.zig");
const Allocator = std.mem.Allocator;
const Ctx = proc.Ctx;

const workers_list = [_]u32{ 1, 4, 8 };
const case_stems = [_][]const u8{ "LeaseRaftCas", "BranchingPlusCal", "TokenBucketRateLimit" };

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

const Fails = std.ArrayList([]const u8);

fn addFail(a: Allocator, fails: *Fails, comptime fmt: []const u8, args: anytype) !void {
    try fails.append(a, try std.fmt.allocPrint(a, fmt, args));
}

fn runCase(
    ctx: *const Ctx,
    bin: []const u8,
    holdout: []const u8,
    timeout_s: f64,
    fails: *Fails,
    stem: []const u8,
) !void {
    const a = ctx.a;
    const files = try models.holdoutFiles(ctx, holdout, stem);
    const name = try std.fmt.allocPrint(a, "holdout/{s}", .{stem});
    var seen: std.ArrayList(i64) = .empty;
    var parts: std.ArrayList(u8) = .empty;
    for (workers_list) |w| {
        const ca: proc.CaseArgs = .{
            .bin = bin,
            .spec = files.spec,
            .cfg = files.cfg,
            .workers = w,
            .timeout_s = timeout_s,
        };
        const r = try proc.runCaseOnce(ctx, ca);
        if (!std.mem.eql(u8, r.status, "ok")) {
            try addFail(a, fails, "{s} w={d}: status={s}", .{ name, w, r.status });
        }
        if (r.distinct) |d| {
            if (std.mem.indexOfScalar(i64, seen.items, d) == null) try seen.append(a, d);
        }
        if (parts.items.len > 0) try parts.appendSlice(a, "  ");
        try parts.print(a, "{d}w={d:.1}ms/{d:.1}MB", .{ w, r.wall_ms, r.rss_mb });
    }
    if (seen.items.len != 1) {
        const shown = try setRepr(a, seen.items);
        try addFail(a, fails, "{s}: distinct varied across workers: {s}", .{ name, shown });
    }
    try proc.out(ctx, "  {s:<30} {s}\n", .{ name, parts.items });
}

/// Run the three scaling cases; exit code 0 when every worker count agrees, else 1.
pub fn run(ctx: *const Ctx, bin: []const u8, holdout: []const u8, timeout_s: f64) !u8 {
    var fails: Fails = .empty;
    try proc.out(ctx, "=== Scale tier ({s}, workers=[1, 4, 8]) ===\n", .{bin});
    for (case_stems) |stem| try runCase(ctx, bin, holdout, timeout_s, &fails, stem);
    if (fails.items.len == 0) {
        try proc.out(ctx, "PASS: scale tier green.\n", .{});
        return 0;
    }
    for (fails.items) |f| try proc.out(ctx, "FAIL: {s}\n", .{f});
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
