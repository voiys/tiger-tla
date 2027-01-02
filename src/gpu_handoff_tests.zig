//! Protocol soundness, negative-mutant, and leak-free abort tests for `gpu_handoff`.

const std = @import("std");
const assert = std.debug.assert;
const testing = std.testing;
const general_bfs = @import("general_bfs.zig");
const gpu_handoff = @import("gpu_handoff.zig");
const gpu_ir = @import("gpu_ir.zig");
const gpu_lower = @import("gpu_lower.zig");
const mabi = @import("gpu_metal_abi.zig");
const mbufs = @import("gpu_metal_bufs.zig");
const mcache = @import("gpu_metal_cache.zig");
const mseed = @import("gpu_metal_seed.zig");
const gpu_msl = @import("gpu_msl.zig");
const gpu_sim = @import("gpu_sim.zig");

const counter_tla =
    \\---- MODULE HandoffCounter ----
    \\EXTENDS Naturals
    \\VARIABLE x, y
    \\TypeOK == x \in 0..7 /\ y \in 0..7
    \\Init == x = 0 /\ y = 0
    \\Next == \/ (x < 7 /\ x' = x + 1 /\ y' = y)
    \\        \/ (y < 7 /\ y' = y + 1 /\ x' = x)
    \\====
;

const needs_obs_tla =
    \\---- MODULE HandoffNeedsObs ----
    \\EXTENDS Naturals
    \\VARIABLE a, b
    \\Init == a = 0 /\ b = 0
    \\Next == \/ (a < 15 /\ a' = a + 1 /\ b' = b)
    \\        \/ (b < 15 /\ b' = b + 1 /\ a' = a)
    \\====
;

const stale_dom_tla =
    \\---- MODULE HandoffStaleDom ----
    \\EXTENDS Naturals
    \\VARIABLE a, b
    \\Init == a = 0 /\ b = 0
    \\Next == \/ (a < 40 /\ a' = a + 1 /\ b' = b)
    \\        \/ (a = 40 /\ b < 3 /\ b' = b + 1 /\ a' = a)
    \\====
;

fn expect_metal_seed_bails(
    ctx: *mabi.MetalCtx,
    prog: *const gpu_ir.GpuProgram,
    vis: []const gpu_ir.WordVal,
    front: []const gpu_ir.WordVal,
) !void {
    assert(vis.len > 0);
    assert(front.len > 0);
    var bufs = try mbufs.MetalBuffers.init(ctx, prog, .hash, 10, 1024);
    defer bufs.deinit();
    const hs: mseed.HandoffSeed = .{
        .visited_words = vis,
        .frontier_words = front,
        .prior_generated = vis.len + 1,
        .prior_distinct = vis.len,
        .init_generated = 1,
        .init_distinct = 1,
        .prior_depth = 1,
        .prior_peak_frontier = @intCast(front.len),
    };
    var res: gpu_sim.GpuRunResult = .{};
    const seeded = mseed.seed_handoff_into_metal(prog, &bufs, &hs, &res);
    try testing.expectEqual(@as(u32, 0), seeded);
    try testing.expectEqual(gpu_sim.GpuViolationKind.runtime_bail, res.violation);
}

fn expect_obs_handoff_parity(
    tla: []const u8,
    gcfg: gpu_sim.GpuRunConfig,
) !void {
    assert(tla.len > 0);
    assert(gcfg.max_table_pow2 >= gcfg.initial_table_pow2);
    const gpa = testing.allocator;
    const io = testing.io;
    var env_ref: gpu_ir.LoadedEnv = undefined;
    try env_ref.load_buffers(gpa, io, tla, "INIT Init\nNEXT Next\n");
    defer env_ref.deinit(gpa);
    var ref = try general_bfs.run_general_bfs(
        gpa,
        &env_ref.env,
        .{ .check_deadlock = false },
        null,
    );
    defer ref.deinit(gpa);

    var env_gpu: gpu_ir.LoadedEnv = undefined;
    try env_gpu.load_buffers(gpa, io, tla, "INIT Init\nNEXT Next\n");
    defer env_gpu.deinit(gpa);
    var diag: gpu_ir.LowerDiag = .{};
    const low = try gpu_lower.try_lower_extended_mode(gpa, &env_gpu.env, .{
        .check_deadlock = false,
    }, &diag, .{ .allow_prerun = false, .allow_host_regions = false, .want_plan = true });
    const plan = switch (low) {
        .needs_obs => |pl| pl.?,
        .ok => return error.TestUnexpectedResult,
    };
    const out = try gpu_handoff.run_obs_flying_start(
        gpa,
        &env_gpu.env,
        .{ .check_deadlock = false },
        plan,
        gcfg,
        .metal,
        10,
    );
    var r = switch (out) {
        .checked => |cr| cr,
        else => return error.TestUnexpectedResult,
    };
    defer r.deinit(gpa);
    try testing.expectEqual(ref.status, r.status);
    try testing.expectEqual(ref.distinct, r.distinct);
    try testing.expectEqual(ref.generated, r.generated);
    try testing.expectEqual(ref.depth, r.depth);
    try testing.expectEqual(ref.init_distinct, r.init_distinct);
    try testing.expectEqual(ref.init_generated, r.init_generated);
}

test "gpu_handoff: validate_handoff_seed rejects mid-level, empty, and count-mismatch mutants" {
    const w0 = gpu_ir.WordVal{ 1, 0, 0, 0, 0, 0, 0, 0 };
    const w1 = gpu_ir.WordVal{ 2, 0, 0, 0, 0, 0, 0, 0 };
    const vis = [_]gpu_ir.WordVal{ w0, w1 };
    const front = [_]gpu_ir.WordVal{w1};
    const valid: mseed.HandoffSeed = .{
        .visited_words = &vis,
        .frontier_words = &front,
        .prior_generated = 3,
        .prior_distinct = 2,
        .init_generated = 1,
        .init_distinct = 1,
        .prior_depth = 1,
        .prior_peak_frontier = 1,
    };
    try testing.expect(mseed.validate_handoff_seed(&valid));

    var mid = valid;
    mid.handoff_complete_level = false;
    try testing.expect(!mseed.validate_handoff_seed(&mid));

    var no_front = valid;
    no_front.frontier_words = &.{};
    try testing.expect(!mseed.validate_handoff_seed(&no_front));

    var bad_cnt = valid;
    bad_cnt.prior_distinct = 3;
    try testing.expect(!mseed.validate_handoff_seed(&bad_cnt));
}

test "gpu_handoff: Metal seed_handoff rejects duplicate visited seed and orphan frontier row" {
    if (comptime !mabi.is_supported_platform) return;
    if (!mabi.is_available()) return;
    const gpa = testing.allocator;
    const io = testing.io;
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, io, counter_tla, "INIT Init\nNEXT Next\nINVARIANT TypeOK\n");
    defer loaded.deinit(gpa);
    var diag: gpu_ir.LowerDiag = .{};
    var prog = try gpu_ir.lower_env(gpa, &loaded.env, .{}, &diag);
    defer prog.deinit(gpa);

    const src = try gpu_msl.emit_kernel_mode(gpa, &prog, .msl, .hash);
    defer gpa.free(src);
    const ctx = try mcache.create_metal_ctx(gpa, src, .none, null);
    defer mabi.MetalBridge.ttla_metal_destroy(ctx);

    const s0 = prog.init_states[0];
    var s1 = s0;
    s1[0] +%= 1;
    var s2 = s0;
    s2[0] +%= 2;

    try expect_metal_seed_bails(ctx, &prog, &.{ s0, s0 }, &.{s0});
    try expect_metal_seed_bails(ctx, &prog, &.{ s0, s1 }, &.{s2});
}

test "gpu_handoff: exact level-boundary Metal handoff parity + stale-domain CPU resume" {
    if (comptime !mabi.is_supported_platform) return;
    if (!mabi.is_available()) return;
    const gpa = testing.allocator;
    const io = testing.io;
    const gcfg: gpu_sim.GpuRunConfig = .{
        .initial_table_pow2 = 12,
        .max_table_pow2 = 16,
        .check_deadlock = false,
    };

    try expect_obs_handoff_parity(needs_obs_tla, gcfg);
    try expect_obs_handoff_parity(stale_dom_tla, gcfg);

    var env_s: gpu_ir.LoadedEnv = undefined;
    try env_s.load_buffers(gpa, io, counter_tla, "INIT Init\nNEXT Next\nINVARIANT TypeOK\n");
    defer env_s.deinit(gpa);
    const out = try gpu_handoff.run_gpu_flying_start(
        gpa,
        io,
        &env_s.env,
        .{ .check_deadlock = false },
        1,
        gcfg,
        .metal,
    );
    var r = switch (out) {
        .checked => |cr| cr,
        else => return error.TestUnexpectedResult,
    };
    defer r.deinit(gpa);
    try testing.expectEqual(@as(u64, 64), r.distinct);
    try testing.expectEqual(@as(u64, 113), r.generated);
    try testing.expectEqual(@as(u32, 15), r.depth);
}
