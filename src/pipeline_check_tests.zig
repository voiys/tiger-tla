//! End-to-end `pipeline.check_buffers` test helpers shared by `pipeline.zig`, the
//! `pipeline_*_tests.zig` files and `main.zig`.
//!
//! It sits at the pipeline layer (it imports `pipeline.zig`), so lower modules must not import
//! it. Their shared scaffolding is `test_support.zig`. The file name matches the
//! `zig-no-pipeline-cycle` ast-grep allow-list (`src/pipeline_*_tests.zig`).
const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const testing = std.testing;

const pipeline = @import("pipeline.zig");
const test_support = @import("test_support.zig");
const types = @import("types.zig");

/// What a check run must report. Unset counts are not compared.
pub const Expect = struct {
    status: types.CheckStatus = .ok,
    /// Exact distinct-state count.
    distinct: ?u64 = null,
    /// Exact generated-state count.
    generated: ?u64 = null,
    /// Lower bound on the distinct-state count.
    min_distinct: ?u64 = null,
    depth: ?u32 = null,
};

/// One table row for `run_cases`.
pub const CheckCase = struct {
    tla: []const u8,
    cfg: []const u8 = test_support.cfg_init_next_inv,
    opts: types.CheckOptions = .{},
    want: Expect = .{},
};

/// Runs `tla` + `cfg` through `pipeline.check_buffers` on the testing IO. Caller owns the
/// result and frees it with `deinit(gpa)`.
pub fn check_owned(
    gpa: Allocator,
    tla: []const u8,
    cfg: []const u8,
    opts: types.CheckOptions,
) types.CheckResult {
    assert(tla.len > 0);
    assert(opts.workers >= 1);
    return pipeline.check_buffers(gpa, testing.io, tla, cfg, opts);
}

/// Checks with default options and compares the result against `want`.
pub fn expect_check(
    gpa: Allocator,
    tla: []const u8,
    cfg: []const u8,
    want: Expect,
) !void {
    assert(tla.len > 0);
    return expect_check_opts(gpa, tla, cfg, .{}, want);
}

/// Checks with `opts` and compares the result against `want`. On a mismatch the result
/// (status, counts, message) is printed to stderr before the error is returned.
pub fn expect_check_opts(
    gpa: Allocator,
    tla: []const u8,
    cfg: []const u8,
    opts: types.CheckOptions,
    want: Expect,
) !void {
    assert(tla.len > 0);
    assert(opts.workers >= 1);
    var r = check_owned(gpa, tla, cfg, opts);
    defer r.deinit(gpa);
    errdefer print_result(&r);
    try testing.expectEqual(want.status, r.status);
    if (want.distinct) |n| try testing.expectEqual(n, r.distinct);
    if (want.generated) |n| try testing.expectEqual(n, r.generated);
    if (want.depth) |n| try testing.expectEqual(n, r.depth);
    if (want.min_distinct) |n| try testing.expect(r.distinct >= n);
}

/// Runs every case in order. A failing case prints its index before the error is returned.
pub fn run_cases(gpa: Allocator, cases: []const CheckCase) !void {
    assert(cases.len > 0);
    for (cases, 0..) |c, i| {
        assert(c.tla.len > 0);
        expect_check_opts(gpa, c.tla, c.cfg, c.opts, c.want) catch |err| {
            std.debug.print("check case {d} of {d} failed\n", .{ i, cases.len });
            return err;
        };
    }
}

fn print_result(r: *const types.CheckResult) void {
    std.debug.print(
        "check result: status={t} generated={d} distinct={d} depth={d}\n",
        .{ r.status, r.generated, r.distinct, r.depth },
    );
    if (r.violated_name) |name| std.debug.print("  violated: {s}\n", .{name});
    if (r.message) |msg| std.debug.print("  message: {s}\n", .{msg});
}

const count_spec =
    \\---- MODULE Count ----
    \\EXTENDS Naturals
    \\VARIABLE x
    \\Init == x = 0
    \\Next == x < 3 /\ x' = x + 1
    \\Inv == x <= 3
    \\Small == x < 2
    \\====
;

test "expect_check: counter passes with exact distinct count and frees the result" {
    const gpa = testing.allocator;
    try expect_check_opts(
        gpa,
        count_spec,
        test_support.cfg_init_next_inv,
        .{ .check_deadlock = false },
        .{ .distinct = 4, .min_distinct = 1 },
    );
}

test "run_cases: table of pass, invariant violation and deadlock" {
    const gpa = testing.allocator;
    const no_deadlock: types.CheckOptions = .{ .check_deadlock = false };
    try run_cases(gpa, &.{
        .{ .tla = count_spec, .opts = no_deadlock, .want = .{ .distinct = 4 } },
        .{
            .tla = count_spec,
            .cfg = "INIT Init\nNEXT Next\nINVARIANT Small\n",
            .opts = no_deadlock,
            .want = .{ .status = .invariant },
        },
        .{ .tla = count_spec, .want = .{ .status = .deadlock } },
    });
}
