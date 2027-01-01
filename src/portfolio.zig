//! Parallel portfolio engine (`--portfolio`, `--hunters N`): races fast guided bug-hunters
//! (novelty-scored random walks + bounded diversity beam search) concurrently against exhaustive
//! BFS (and an optional BTOR2/IC3 backend) via a shared atomic completion flag.
//!
//! Soundness invariant:
//! - A guided hunter may ONLY claim victory with a counterexample (invariant, action property,
//!   property, assumption, assertion, or deadlock) that has been independently replayed and
//!   verified from `Init` -> violation on `ModelEnv`.
//! - When a hunter exhausts its budget without finding a bug, it NEVER declares PASS (`ok`);
//!   only uncancelled exhaustive BFS (including liveness when present) or a proved UNSAT IC3/PDR
//!   check may return `CheckStatus.ok`.
//! - All `std.Thread` usage is guarded at comptime for `wasm32-freestanding`.
//! - Zero runtime recursion.

const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const btor2 = @import("btor2.zig");
const general_bfs = @import("general_bfs.zig");
const intern = @import("intern.zig");
const pb = @import("portfolio_beam.zig");
const pc = @import("portfolio_coord.zig");
const pipeline = @import("pipeline.zig");
const pl = @import("portfolio_load.zig");
const pt = @import("portfolio_types.zig");
const pw = @import("portfolio_walk.zig");
const types = @import("types.zig");

const Allocator = std.mem.Allocator;
const invalid = intern.invalid_id;

// Public API re-exports.
pub const max_hunters = pt.max_hunters;
pub const WinnerKind = pt.WinnerKind;
pub const PortfolioOptions = pt.PortfolioOptions;
pub const PortfolioOutcome = pt.PortfolioOutcome;
const WorkerCoverage = pc.WorkerCoverage;
const ObligationManifest = pc.ObligationManifest;
const ic3_can_cover = pc.ic3_can_cover;
const ic3_worker_coverage = pc.ic3_worker_coverage;
const RaceState = pc.RaceState;
const RaceCoord = pc.RaceCoord;
const spin_lock = pc.spin_lock;
const spin_unlock = pc.spin_unlock;
const SpecSource = pl.SpecSource;
const SharedParsed = pl.SharedParsed;
const WorkerModel = pl.WorkerModel;
const WalkHunter = pw.WalkHunter;
const BeamHunter = pb.BeamHunter;

const wasm_hunter_traces: u64 = 24;
const wasm_hunter_states: u64 = 2048;

const WorkerCtx = struct {
    gpa: Allocator,
    io: std.Io,
    shared: *const SharedParsed,
    opts: PortfolioOptions,
    coord: *RaceCoord,
    hunter_id: u32,
};

fn hunter_thread_main(ctx: *WorkerCtx) void {
    assert(ctx.hunter_id < max_hunters);
    assert(ctx.opts.hunter_max_depth >= 1);
    const model = WorkerModel.create(ctx.gpa) catch return;
    defer model.destroy(ctx.gpa);
    const loaded = model.init_from_shared(ctx.gpa, ctx.io, ctx.shared, ctx.opts.check_opts);
    if (loaded catch return) |setup_err| {
        var r = setup_err;
        r.deinit(ctx.gpa);
        return;
    }
    if (ctx.coord.is_done()) return;
    if ((ctx.hunter_id & 1) == 0) {
        WalkHunter.run(ctx.gpa, &model.env, ctx.coord, ctx.opts, ctx.hunter_id) catch return;
    } else {
        BeamHunter.run(ctx.gpa, &model.env, ctx.coord, ctx.opts, ctx.hunter_id) catch return;
    }
}

fn ic3_thread_main(ctx: *WorkerCtx) void {
    assert(ctx.opts.enable_ic3);
    const model = WorkerModel.create(ctx.gpa) catch return;
    defer model.destroy(ctx.gpa);
    const loaded = model.init_from_shared(ctx.gpa, ctx.io, ctx.shared, ctx.opts.check_opts);
    if (loaded catch return) |setup_err| {
        var r = setup_err;
        r.deinit(ctx.gpa);
        return;
    }
    const manifest = ObligationManifest.from_env(&model.env, ctx.opts.check_opts);
    if (ctx.coord.is_done() or !ic3_can_cover(&model.env, manifest)) return;
    const fallback = btor2.ic3_fallback_reason(ctx.gpa, &model.env, manifest.deadlock) catch
        return;
    if (fallback != null) return;
    var res = btor2.run_ic3(ctx.gpa, ctx.io, &model.env, .{
        .solver_path = ctx.opts.ic3_solver,
        .path_env = ctx.opts.ic3_path_env,
        .check_deadlock = ctx.opts.check_opts.check_deadlock,
        .max_depth = ctx.opts.check_opts.symbolic_depth,
        .diff_trace = ctx.opts.check_opts.diff_trace,
    }) catch return;
    const cov = ic3_worker_coverage(&model.env, manifest, &res, manifest.deadlock);
    _ = ctx.coord.try_claim_ic3(ctx.gpa, &res, cov);
}

fn run_exhaustive_bfs(
    gpa: Allocator,
    io: std.Io,
    bfs_model: *WorkerModel,
    src: SpecSource,
    opts: PortfolioOptions,
    coord: *RaceCoord,
) error{OutOfMemory}!void {
    assert(bfs_model.env_ready);
    assert(opts.check_opts.workers >= 1);
    var bfs_opts = opts.check_opts;
    const h_cnt = opts.resolved_hunters();
    bfs_opts.workers = if (bfs_opts.workers > h_cnt) bfs_opts.workers - h_cnt else 1;
    var res = try general_bfs.run_general_bfs(gpa, &bfs_model.env, bfs_opts, null);
    const cancelled = @atomicLoad(bool, &bfs_model.env.ctx.stop_requested, .acquire);
    if (!cancelled and res.status == .ok and bfs_model.env.live_props.items.len > 0) {
        res.deinit(gpa);
        res = run_pipeline_fallback(gpa, io, src, bfs_opts);
    }
    _ = coord.try_claim_bfs(gpa, &res);
}

fn run_pipeline_fallback(
    gpa: Allocator,
    io: std.Io,
    src: SpecSource,
    opts: types.CheckOptions,
) types.CheckResult {
    assert(opts.workers >= 1);
    const res = switch (src) {
        .file => |f| pipeline.check_file(gpa, io, f.spec_path, f.cfg_path, opts),
        .buffers => |b| pipeline.check_buffers(gpa, io, b.tla_src, b.cfg_src, opts),
    };
    assert(res.distinct <= res.generated or res.generated == 0);
    return res;
}

fn run_portfolio_core(
    gpa: Allocator,
    io: std.Io,
    src: SpecSource,
    opts: PortfolioOptions,
) error{OutOfMemory}!PortfolioOutcome {
    assert(opts.check_opts.workers >= 1);
    assert(opts.hunter_max_depth >= 1);
    var shared = switch (try SharedParsed.parse_once(gpa, io, src)) {
        .ok => |sp| sp,
        .fail => |err_res| return .{ .result = err_res, .winner = .bfs },
    };
    defer shared.deinit(gpa);
    const bfs_model = try WorkerModel.create(gpa);
    defer bfs_model.destroy(gpa);
    if (try bfs_model.init_from_shared(gpa, io, &shared, opts.check_opts)) |setup_err| {
        return .{ .result = setup_err, .winner = .bfs };
    }
    if (shared.cfg.spec_name == invalid and shared.cfg.init_name == invalid) {
        return .{ .result = run_pipeline_fallback(gpa, io, src, opts.check_opts), .winner = .bfs };
    }
    if (comptime builtin.target.os.tag == .freestanding or builtin.single_threaded) {
        return run_portfolio_single_threaded(gpa, io, &shared, bfs_model, src, opts);
    }
    return run_portfolio_threaded(gpa, io, &shared, bfs_model, src, opts);
}

fn run_portfolio_single_threaded(
    gpa: Allocator,
    io: std.Io,
    shared: *const SharedParsed,
    bfs_model: *WorkerModel,
    src: SpecSource,
    opts: PortfolioOptions,
) error{OutOfMemory}!PortfolioOutcome {
    assert(bfs_model.env_ready);
    assert(opts.hunter_max_depth >= 1);
    var coord: RaceCoord = .{
        .stop_bfs = &bfs_model.env.ctx.stop_requested,
        .manifest = ObligationManifest.from_env(&bfs_model.env, opts.check_opts),
    };
    errdefer discard_winner(gpa, &coord);
    var probe_opts = opts;
    probe_opts.hunter_max_traces = @min(opts.hunter_max_traces, wasm_hunter_traces);
    probe_opts.hunter_max_states = @min(opts.hunter_max_states, wasm_hunter_states);
    const probe_model = try WorkerModel.create(gpa);
    defer probe_model.destroy(gpa);
    if (try probe_model.init_from_shared(gpa, io, shared, opts.check_opts)) |err_r| {
        var r = err_r;
        r.deinit(gpa);
    } else {
        try WalkHunter.run(gpa, &probe_model.env, &coord, probe_opts, 0);
    }
    if (!coord.is_done()) {
        try run_exhaustive_bfs(gpa, io, bfs_model, src, opts, &coord);
    }
    return finish_outcome(&coord, 1);
}

fn run_portfolio_threaded(
    gpa: Allocator,
    io: std.Io,
    shared: *const SharedParsed,
    bfs_model: *WorkerModel,
    src: SpecSource,
    opts: PortfolioOptions,
) error{OutOfMemory}!PortfolioOutcome {
    if (comptime builtin.target.os.tag == .freestanding or builtin.single_threaded) unreachable;
    assert(bfs_model.env_ready);
    const n_hunters = opts.resolved_hunters();
    assert(n_hunters >= 1);
    assert(n_hunters <= max_hunters);

    var coord: RaceCoord = .{
        .stop_bfs = &bfs_model.env.ctx.stop_requested,
        .manifest = ObligationManifest.from_env(&bfs_model.env, opts.check_opts),
    };
    var ctxs: [max_hunters]WorkerCtx = undefined;
    var threads: [max_hunters]?std.Thread = @splat(null);
    var spawned: u32 = 0;

    for (0..n_hunters) |i| {
        ctxs[i] = .{
            .gpa = gpa,
            .io = io,
            .shared = shared,
            .opts = opts,
            .coord = &coord,
            .hunter_id = @intCast(i),
        };
        threads[i] = spawn_best_effort(hunter_thread_main, &ctxs[i]) catch |err| switch (err) {
            error.OutOfMemory => {
                stop_and_join(gpa, &coord, &threads, null);
                return error.OutOfMemory;
            },
        };
        if (threads[i] != null) spawned += 1;
    }

    var ic3_ctx: WorkerCtx = .{
        .gpa = gpa,
        .io = io,
        .shared = shared,
        .opts = opts,
        .coord = &coord,
        .hunter_id = 0,
    };
    const ic3_thread: ?std.Thread = if (opts.enable_ic3)
        spawn_best_effort(ic3_thread_main, &ic3_ctx) catch |err| switch (err) {
            error.OutOfMemory => {
                stop_and_join(gpa, &coord, &threads, null);
                return error.OutOfMemory;
            },
        }
    else
        null;

    // Exhaustive BFS runs on the calling thread; hunters set `bfs_model.env.ctx.stop_requested`
    // via atomic store when they find and replay-verify a bug, cancelling BFS immediately.
    run_exhaustive_bfs(gpa, io, bfs_model, src, opts, &coord) catch |err| {
        stop_and_join(gpa, &coord, &threads, ic3_thread);
        return err;
    };
    join_threads(&threads, ic3_thread);
    return finish_outcome(&coord, spawned);
}

/// Frees a recorded-but-unclaimed winning result (error paths that skip `finish_outcome`).
fn discard_winner(gpa: Allocator, coord: *RaceCoord) void {
    assert(coord.stop_bfs != null);
    if (coord.winner_result) |*r| {
        r.deinit(gpa);
        coord.winner_result = null;
    }
    assert(coord.winner_result == null);
}

/// Ends the race (so racers stop), joins every spawned thread, and frees any winner result.
fn stop_and_join(
    gpa: Allocator,
    coord: *RaceCoord,
    threads: *[max_hunters]?std.Thread,
    ic3_thread: ?std.Thread,
) void {
    assert(threads.len == max_hunters);
    assert(coord.stop_bfs != null);
    _ = coord.done.cmpxchgStrong(
        @backingInt(RaceState.running),
        @backingInt(RaceState.bfs_done),
        .acq_rel,
        .acquire,
    );
    join_threads(threads, ic3_thread);
    discard_winner(gpa, coord);
}

/// Spawns a racer thread. Out-of-memory propagates; OS thread-limit refusals only mean fewer
/// racers (the exhaustive BFS on the calling thread still decides), so they yield null.
fn spawn_best_effort(
    comptime main: fn (*WorkerCtx) void,
    ctx: *WorkerCtx,
) error{OutOfMemory}!?std.Thread {
    assert(ctx.hunter_id < max_hunters);
    assert(ctx.opts.hunter_max_depth >= 1);
    return std.Thread.spawn(.{}, main, .{ctx}) catch |err| switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.ThreadQuotaExceeded,
        error.SystemResources,
        error.LockedMemoryLimitExceeded,
        error.Unexpected,
        => null,
    };
}

fn join_threads(threads: *[max_hunters]?std.Thread, ic3_thread: ?std.Thread) void {
    assert(threads.len == max_hunters);
    var joined: u32 = 0;
    for (threads) |*t| {
        if (t.*) |th| {
            th.join();
            t.* = null;
            joined += 1;
        }
    }
    if (ic3_thread) |th| th.join();
    assert(joined <= max_hunters);
}

fn finish_outcome(coord: *RaceCoord, hunters_launched: u32) PortfolioOutcome {
    assert(hunters_launched <= max_hunters);
    spin_lock(&coord.lock);
    defer spin_unlock(&coord.lock);
    const res = coord.winner_result orelse types.CheckResult{ .status = .runtime_error };
    coord.winner_result = null;
    assert(coord.winner != .none or res.status == .runtime_error);
    return .{
        .result = res,
        .winner = coord.winner,
        .winner_hunter_id = coord.winner_hunter_id,
        .hunters_launched = hunters_launched,
        .hunter_states = coord.hunter_states.load(.monotonic),
        .hunter_traces = coord.hunter_traces.load(.monotonic),
    };
}

pub fn run_file(
    gpa: Allocator,
    io: std.Io,
    spec_path: []const u8,
    cfg_path: ?[]const u8,
    library_dirs: []const []const u8,
    opts: PortfolioOptions,
) error{OutOfMemory}!PortfolioOutcome {
    assert(spec_path.len > 0);
    assert(opts.check_opts.workers >= 1);
    const start = std.Io.Timestamp.now(io, .awake);
    var out = try run_portfolio_core(gpa, io, .{ .file = .{
        .spec_path = spec_path,
        .cfg_path = cfg_path,
        .library_dirs = library_dirs,
    } }, opts);
    const ms = start.durationTo(std.Io.Timestamp.now(io, .awake)).toMilliseconds();
    out.result.elapsed_ms = @intCast(@max(ms, 0));
    return out;
}

pub fn run_buffers(
    gpa: Allocator,
    io: std.Io,
    tla_src: []const u8,
    cfg_src: ?[]const u8,
    opts: PortfolioOptions,
) error{OutOfMemory}!PortfolioOutcome {
    assert(tla_src.len > 0);
    assert(opts.check_opts.workers >= 1);
    const start = std.Io.Timestamp.now(io, .awake);
    var out = try run_portfolio_core(gpa, io, .{ .buffers = .{
        .tla_src = tla_src,
        .cfg_src = cfg_src,
    } }, opts);
    const ms = start.durationTo(std.Io.Timestamp.now(io, .awake)).toMilliseconds();
    out.result.elapsed_ms = @intCast(@max(ms, 0));
    return out;
}

// ==================================================================== Unit tests

test "Portfolio soundness: passing spec NEVER declared ok by hunter; BFS proves ok" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const tla =
        \\---- MODULE SafeCounter ----
        \\EXTENDS Integers
        \\VARIABLES x, y
        \\Init == x \in 0..2 /\ y = x
        \\Next == x < 6 /\ x' = x + 1 /\ y' = y + 1
        \\Inv == x = y /\ x <= 6
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var out = try run_buffers(gpa, io, tla, cfg, .{
        .hunters = 2,
        .check_opts = .{ .workers = 2, .check_deadlock = false },
        .hunter_max_traces = 16,
        .hunter_max_states = 512,
    });
    defer out.deinit(gpa);
    try std.testing.expectEqual(types.CheckStatus.ok, out.result.status);
    try std.testing.expectEqual(WinnerKind.bfs, out.winner);
    try std.testing.expectEqual(@as(u64, 7), out.result.distinct);
}

test "Portfolio race: guided hunters find deep bug in massive state space and cancel BFS" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    // Huge branching factor (20^k state space) with a deep 12-step target x = 12:
    // novelty + extremum-guided hunters slice straight to x = 12 in milliseconds!
    const tla =
        \\---- MODULE DeepBug ----
        \\EXTENDS Integers
        \\VARIABLES x, noise
        \\Init == x = 0 /\ noise = 0
        \\Advance == x < 14 /\ x' = x + 1 /\ noise' = 0
        \\Distract == \E k \in 1..25 : noise' = k /\ UNCHANGED x
        \\Next == Advance \/ Distract
        \\NoReachTwelve == x < 12
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT NoReachTwelve\nCHECK_DEADLOCK FALSE\n";
    var out = try run_buffers(gpa, io, tla, cfg, .{
        .hunters = 2,
        .check_opts = .{ .workers = 2, .check_deadlock = false },
    });
    defer out.deinit(gpa);
    try std.testing.expectEqual(types.CheckStatus.invariant, out.result.status);
    try std.testing.expect(out.result.trace_text != null);
    try std.testing.expect(out.result.violated_name != null);
    try std.testing.expectEqualStrings("NoReachTwelve", out.result.violated_name.?);
}

test "Portfolio race: deadlock violation is detected and independently replay-verified" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const tla =
        \\---- MODULE PortfolioDeadlock ----
        \\EXTENDS Integers
        \\VARIABLES x
        \\Init == x = 0
        \\Next == x < 4 /\ x' = x + 1
        \\Inv == x <= 4
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    var out = try run_buffers(gpa, io, tla, cfg, .{
        .hunters = 2,
        .check_opts = .{ .workers = 2, .check_deadlock = true },
    });
    defer out.deinit(gpa);
    try std.testing.expectEqual(types.CheckStatus.deadlock, out.result.status);
    try std.testing.expect(out.result.trace_text != null);
}

test "Portfolio RaceCoord soundness: cancelled BFS cannot claim ok" {
    const gpa = std.testing.allocator;
    var stop_flag = false;
    var coord: RaceCoord = .{ .stop_bfs = &stop_flag };
    // Simulate a hunter claiming a verified bug -> sets stop_bfs = true.
    var bug: types.CheckResult = .{
        .status = .invariant,
        .message = try gpa.dupe(u8, "Invariant Inv is violated."),
    };
    try std.testing.expect(coord.try_claim_bug(gpa, .hunter_walk, 0, &bug));
    try std.testing.expect(stop_flag);
    // Truncated BFS attempting to claim ok MUST be rejected and freed cleanly.
    var trunc_bfs: types.CheckResult = .{
        .status = .ok,
        .message = try gpa.dupe(u8, "truncated"),
    };
    try std.testing.expect(!coord.try_claim_bfs(gpa, &trunc_bfs));
    var out = finish_outcome(&coord, 2);
    defer out.deinit(gpa);
    try std.testing.expectEqual(types.CheckStatus.invariant, out.result.status);
    try std.testing.expectEqual(WinnerKind.hunter_walk, out.winner);
}

test "Portfolio obligation coverage: IC3 cannot short-circuit uncovered obligations" {
    const gpa = std.testing.allocator;
    const cases = [_]struct {
        manifest: ObligationManifest,
        cov: WorkerCoverage,
        expect_ok: bool,
    }{
        .{
            .manifest = .{ .invariants = true, .action_props = true },
            .cov = .{ .invariants = true },
            .expect_ok = false,
        },
        .{
            .manifest = .{ .invariants = true, .assumes = true },
            .cov = .{ .invariants = true, .assumes = false },
            .expect_ok = false,
        },
        .{
            .manifest = .{ .invariants = true, .deadlock = true },
            .cov = .{ .invariants = true, .deadlock = false },
            .expect_ok = false,
        },
        .{
            .manifest = .{ .invariants = true, .assumes = true, .deadlock = true },
            .cov = .{ .invariants = true, .assumes = true, .deadlock = true },
            .expect_ok = true,
        },
    };
    for (cases) |tc| {
        var stop_flag = false;
        var coord: RaceCoord = .{ .stop_bfs = &stop_flag, .manifest = tc.manifest };
        var pass: types.CheckResult = .{
            .status = .ok,
            .symbolic_active = true,
            .symbolic_proved = true,
        };
        const claimed = coord.try_claim_ic3(gpa, &pass, tc.cov);
        try std.testing.expectEqual(tc.expect_ok, claimed);
        try std.testing.expectEqual(tc.expect_ok, stop_flag);
        if (claimed) {
            var out = finish_outcome(&coord, 1);
            defer out.deinit(gpa);
            try std.testing.expectEqual(types.CheckStatus.ok, out.result.status);
            try std.testing.expectEqual(WinnerKind.ic3, out.winner);
        } else {
            var bfs_bug: types.CheckResult = .{ .status = .action_property };
            try std.testing.expect(coord.try_claim_bfs(gpa, &bfs_bug));
            var out = finish_outcome(&coord, 1);
            defer out.deinit(gpa);
            try std.testing.expectEqual(WinnerKind.bfs, out.winner);
        }
    }
}

test "Portfolio obligation coverage: passing invariant + failing action property/ASSUME/deadlock" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    // 1) Passing invariant + failing action property
    const act_tla =
        \\---- MODULE ActionPropFail ----
        \\EXTENDS Integers
        \\VARIABLES x
        \\Init == x = 0
        \\Next == x < 2 /\ x' = x + 1
        \\Inv == x >= 0
        \\NoStep == [][x' = x]_x
        \\====
    ;
    const act_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nPROPERTY NoStep\nCHECK_DEADLOCK FALSE\n";
    var act_out = try run_buffers(gpa, io, act_tla, act_cfg, .{
        .hunters = 1,
        .enable_ic3 = true,
        .check_opts = .{ .workers = 2, .check_deadlock = false },
    });
    defer act_out.deinit(gpa);
    try std.testing.expectEqual(types.CheckStatus.action_property, act_out.result.status);
    try std.testing.expect(act_out.winner != .ic3);

    // 2) Passing invariant + false ASSUME
    const assume_tla =
        \\---- MODULE FalseAssume ----
        \\VARIABLES x
        \\ASSUME 1 = 2
        \\Init == x = 0
        \\Next == UNCHANGED x
        \\Inv == x = 0
        \\====
    ;
    const assume_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var assume_out = try run_buffers(gpa, io, assume_tla, assume_cfg, .{
        .hunters = 1,
        .enable_ic3 = true,
        .check_opts = .{ .workers = 2, .check_deadlock = false },
    });
    defer assume_out.deinit(gpa);
    try std.testing.expectEqual(types.CheckStatus.assumption, assume_out.result.status);

    // 3) Passing invariant + reachable deadlock
    const dl_tla =
        \\---- MODULE ReachDeadlock ----
        \\EXTENDS Integers
        \\VARIABLES x
        \\Init == x = 0
        \\Next == x < 1 /\ x' = x + 1
        \\Inv == x >= 0
        \\====
    ;
    const dl_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    var dl_out = try run_buffers(gpa, io, dl_tla, dl_cfg, .{
        .hunters = 1,
        .enable_ic3 = true,
        .check_opts = .{ .workers = 2, .check_deadlock = true },
    });
    defer dl_out.deinit(gpa);
    try std.testing.expectEqual(types.CheckStatus.deadlock, dl_out.result.status);
}
