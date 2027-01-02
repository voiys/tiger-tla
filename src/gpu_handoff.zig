//! CPU-first GPU flying start with exact BFS level-boundary handoff into Metal/HIP.
//!
//! Static-lowerable specs start immediately on `aot.Engine` so shallow/giant-init specs
//! (e.g. `MCBakery`) finish on CPU with zero compile/seed stall; larger specs overlap
//! background GPU compilation/archive-load with CPU levels and hand off at the first
//! complete level boundary once the GPU pipeline is ready.
//! Specs needing live domain observation (`SlushMedium`, `MCCheckpointCoordination`) run
//! `general_bfs` with `LiveObs` and promote into the GPU at an exact level boundary;
//! any speculative-domain `TTLA_VIOL_BAIL` resumes `general_bfs` deterministically from
//! the exact same boundary with zero lost or repeated states.

const std = @import("std");
const assert = std.debug.assert;
const aot = @import("aot.zig");
const eval = @import("eval.zig");
const general_bfs = @import("general_bfs.zig");
const exec = @import("gpu_handoff_exec.zig");
const hcache = @import("gpu_hip_cache.zig");
const gpu_ir = @import("gpu_ir.zig");
const gpu_jit_a64 = @import("gpu_jit_a64.zig");
const rt_types = @import("gpu_jit_rt_types.zig");
const gpu_jit_x64 = @import("gpu_jit_x64.zig");
const gpu_lower = @import("gpu_lower.zig");
const mabi = @import("gpu_metal_abi.zig");
const mcache = @import("gpu_metal_cache.zig");
const mrun = @import("gpu_metal_run.zig");
const mseed = @import("gpu_metal_seed.zig");
const gpu_msl = @import("gpu_msl.zig");
const gpu_sim = @import("gpu_sim.zig");
const live_obs_mod = @import("live_dom_obs.zig");
const types = @import("types.zig");

const Allocator = std.mem.Allocator;
const BgGpuCompile = exec.BgGpuCompile;
const BgState = exec.BgState;
const GpuProgram = gpu_ir.GpuProgram;
const GpuRunConfig = gpu_sim.GpuRunConfig;
const GpuRunResult = gpu_sim.GpuRunResult;
const HandoffSeed = mseed.HandoffSeed;
const WordVal = gpu_ir.WordVal;

const jit_supported = gpu_jit_x64.supported or gpu_jit_a64.supported;

/// Thresholds governing when Path A spawns background GPU compile/load and hands off.
const warm_wait_distinct: u64 = 4096;
const cold_spawn_elapsed_ms: i64 = 200;
const cold_spawn_min_front: u64 = 512;
const handoff_min_front: u64 = 64;

pub const Backend = exec.Backend;
pub const run_metal_handoff = exec.run_metal_handoff;
pub const run_hip_handoff = exec.run_hip_handoff;
pub const extract_engine_visited = exec.extract_engine_visited;
pub const extract_engine_frontier = exec.extract_engine_frontier;

pub const FlyingOutcome = union(enum) {
    checked: types.CheckResult,
    violation: struct {
        status: types.CheckStatus,
        from_handoff: bool,
    },
    declined: []const u8,
};

pub fn flying_start_disabled() bool {
    assert(cold_spawn_elapsed_ms > 0);
    assert(handoff_min_front >= 1);
    return mcache.env_flag_set(mcache.EnvBridge.get("TTLA_GPU_NO_FLYING_START")) or
        hcache.env_flag_set(hcache.EnvBridge.get("TTLA_GPU_NO_FLYING_START"));
}

fn build_cpu_ok_result(eng: *const aot.Engine, stats: *aot.Stats) types.CheckResult {
    assert(eng.ws.len >= 1);
    assert(eng.tab.len > 0);
    var hist: [aot.deg_cap]u64 = @splat(0);
    var expanded: u64 = 0;
    var deg_sum: u64 = 0;
    for (eng.ws) |w| {
        stats.generated += w.generated;
        stats.distinct += w.distinct;
        expanded += w.expanded;
        deg_sum += w.deg_sum;
        for (&hist, w.deg_hist) |*a, b| a.* += b;
    }
    assert(stats.distinct <= stats.generated);
    stats.outdegree = aot.outdegree_stats(&hist, expanded, deg_sum);
    return .{
        .status = .ok,
        .generated = stats.generated,
        .distinct = stats.distinct,
        .depth = stats.depth,
        .init_generated = stats.init_generated,
        .init_distinct = stats.init_distinct,
        .outdegree = stats.outdegree,
        .used_jit = true,
        .used_bitpack = true,
        .perf = .{
            .subtier = .jit_pure,
            .table_grows = eng.grows,
            .peak_table_bytes = eng.peak_table_bytes,
        },
    };
}

fn engine_violation_status(eng: *const aot.Engine) ?types.CheckStatus {
    assert(eng.ws.len >= 1);
    assert(eng.tab.len > 0);
    for (eng.ws) |w| {
        if (w.status != aot.status_violation) continue;
        return switch (w.viol_kind) {
            aot.viol_invariant => .invariant,
            aot.viol_deadlock => .deadlock,
            aot.viol_implied => .action_property,
            else => null,
        };
    }
    return null;
}

fn compile_static_jit(
    gpa: Allocator,
    prog: *const GpuProgram,
) error{OutOfMemory}!?rt_types.JitProg {
    assert(prog.vars.len > 0);
    assert(prog.host_regions.len == 0);
    if (comptime !jit_supported) return null;
    const Jit = if (gpu_jit_a64.supported) gpu_jit_a64 else gpu_jit_x64;
    if (Jit.program_decline_reason(prog) != null) return null;
    return Jit.compile_with_sym(gpa, prog, null) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Unsupported => null,
    };
}

fn deinit_jit_prog(gpa: Allocator, jp: *rt_types.JitProg) void {
    assert(jp.lanes >= 1);
    assert(jp.lanes <= 8);
    if (comptime gpu_jit_a64.supported) {
        gpu_jit_a64.deinit_prog(jp, gpa);
    } else {
        jp.deinit(gpa);
    }
}

fn finish_static_handoff_to_gpu(
    gpa: Allocator,
    eng: *const aot.Engine,
    prog: *const GpuProgram,
    stats: *const aot.Stats,
    peak_front: u32,
    gpu_cfg: GpuRunConfig,
    backend: Backend,
    bg: *BgGpuCompile,
) error{OutOfMemory}!?FlyingOutcome {
    assert(eng.bags.curr_bag.len > 0);
    assert(bg.load_state() == .ready);
    const vis = try extract_engine_visited(gpa, eng, prog);
    defer gpa.free(vis);
    const front = try extract_engine_frontier(gpa, eng);
    defer gpa.free(front);
    const hs: HandoffSeed = .{
        .visited_words = vis,
        .frontier_words = front,
        .prior_generated = exec.engine_total_generated(eng),
        .prior_distinct = vis.len,
        .init_generated = stats.init_generated,
        .init_distinct = stats.init_distinct,
        .prior_depth = stats.depth,
        .prior_peak_frontier = peak_front,
        .handoff_complete_level = true,
        .expect_unique_visited = true,
        .visited_already_canonical = true,
    };
    const gpu_res = if (backend == .metal) blk: {
        const ctx = bg.take_metal_ctx() orelse return null;
        defer mabi.MetalBridge.ttla_metal_destroy(ctx);
        break :blk run_metal_handoff(
            gpa,
            prog,
            gpu_cfg,
            &hs,
            ctx,
            bg.pick.mode,
            bg.pick.hw_max_pow,
            bg.compile_ms,
        ) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return null,
        };
    } else run_hip_handoff(gpa, prog, gpu_cfg, &hs) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
    return gpu_res_to_flying(gpa, gpu_res, true);
}

fn gpu_res_to_flying(
    gpa: Allocator,
    gpu_res: GpuRunResult,
    from_handoff: bool,
) error{OutOfMemory}!?FlyingOutcome {
    assert(gpu_res.distinct <= gpu_res.generated or gpu_res.generated == 0 or
        gpu_res.status != .ok);
    assert(gpu_res.used_metal or gpu_res.used_hip or gpu_res.status == .runtime_error);
    return switch (gpu_res.status) {
        .ok => .{ .checked = try gpu_res.to_check_result(gpa) },
        .invariant, .deadlock, .action_property => .{ .violation = .{
            .status = gpu_res.status,
            .from_handoff = from_handoff,
        } },
        else => null,
    };
}

fn maybe_prepare_bg_compile(
    gpa: Allocator,
    io: std.Io,
    prog: *const GpuProgram,
    backend: Backend,
    bg: *BgGpuCompile,
    cache_checked: *bool,
    cache_warm: *bool,
    t0: std.Io.Timestamp,
    front_len: u64,
) error{OutOfMemory}!void {
    assert(prog.vars.len > 0);
    assert(front_len > 0);
    if (bg.load_state() != .idle) return;
    if (!cache_checked.*) {
        cache_checked.* = true;
        const target: gpu_msl.Target = if (backend == .metal) .msl else .cuda;
        bg.src = try exec.emit_gpu_kernel_src(gpa, prog, target, bg.pick.mode);
        cache_warm.* = exec.is_disk_cache_warm(
            io,
            backend,
            bg.src,
            bg.pick.gcn_arch[0..bg.pick.gcn_arch_len],
        );
    }
    if (cache_warm.*) {
        bg.spawn();
        return;
    }
    const elapsed_ms = t0.durationTo(std.Io.Timestamp.now(io, .awake)).toMilliseconds();
    if (elapsed_ms >= cold_spawn_elapsed_ms and front_len >= cold_spawn_min_front) {
        bg.spawn();
    }
}

/// Path A: CPU-first `aot.Engine` flying start for static-lowerable GPU programs.
pub fn run_static_flying_start(
    gpa: Allocator,
    io: std.Io,
    prog: *const GpuProgram,
    cpu_workers: u32,
    gpu_cfg: GpuRunConfig,
    backend: Backend,
) error{OutOfMemory}!?FlyingOutcome {
    assert(prog.vars.len > 0);
    assert(cpu_workers >= 1);
    if (!mrun.gpu_prog_supported(prog) or prog.host_regions.len > 0 or !prog.exact_generated) {
        return null;
    }
    var jp = (try compile_static_jit(gpa, prog)) orelse return null;
    defer deinit_jit_prog(gpa, &jp);
    var lib = jp.make_library();
    const inits = prog.init_seed_view();
    // All 1-lane compact modes (`dense_bitmap`/`exact_u32`/`quotient_u32`) are 100% bijective
    // and exact-extractable; multi-lane models stay in exact `.u64_lanes`.
    lib.use_compact_tab = lib.lanes == 1;
    lib.compact_front_u32 = false;
    const workers = aot.worker_count(cpu_workers);
    const deadlock = gpu_cfg.check_deadlock and prog.check_deadlock;
    var eng: aot.Engine = undefined;
    try eng.init(gpa, &lib, workers, deadlock, inits.count);
    defer eng.deinit();
    eng.shared.jit_ctx = @constCast(&jp);
    assert(eng.tab_mode != .fp128);
    assert(eng.tab_mode != .fp_quot64);
    const t0 = std.Io.Timestamp.now(io, .awake);
    var stats: aot.Stats = .{};
    switch (try eng.seed_packed(inits)) {
        .ok => {},
        .state_limit => unreachable,
        .declined => |why| {
            if (engine_violation_status(&eng)) |st| {
                return .{ .violation = .{ .status = st, .from_handoff = true } };
            }
            return .{ .declined = why };
        },
    }
    for (eng.ws) |w| {
        stats.init_generated += w.generated;
        stats.init_distinct += w.distinct;
    }
    var front = try eng.gather();
    if (front.len == 0 and stats.init_generated > 0) stats.depth = 1;
    var peak_front: u32 = @intCast(@min(eng.bags.curr_bag.len, std.math.maxInt(u32)));
    var bg: BgGpuCompile = .{
        .gpa = gpa,
        .backend = backend,
        .pick = exec.pick_gpu_mode(prog, gpu_cfg, backend),
        .prof_on = hcache.env_flag_set(hcache.EnvBridge.get("TTLA_GPU_PROFILE")),
    };
    defer bg.deinit();
    return run_static_level_loop(
        gpa,
        io,
        &eng,
        prog,
        &stats,
        &front,
        &peak_front,
        gpu_cfg,
        backend,
        &bg,
        t0,
    );
}

fn run_static_level_loop(
    gpa: Allocator,
    io: std.Io,
    eng: *aot.Engine,
    prog: *const GpuProgram,
    stats: *aot.Stats,
    front: *[]const u64,
    peak_front: *u32,
    gpu_cfg: GpuRunConfig,
    backend: Backend,
    bg: *BgGpuCompile,
    t0: std.Io.Timestamp,
) error{OutOfMemory}!?FlyingOutcome {
    assert(eng.ws.len >= 1);
    assert(prog.vars.len > 0);
    var cache_checked = false;
    var cache_warm = false;
    while (front.*.len > 0) {
        stats.depth += 1;
        switch (try eng.run_bag_level()) {
            .ok => {},
            .state_limit => return null,
            .declined => |why| {
                if (engine_violation_status(eng)) |st| {
                    return .{ .violation = .{ .status = st, .from_handoff = true } };
                }
                return .{ .declined = why };
            },
        }
        front.* = try eng.gather();
        if (front.*.len == 0) break;
        const flen = eng.bags.curr_bag.len;
        peak_front.* = @max(peak_front.*, @as(u32, @intCast(@min(flen, std.math.maxInt(u32)))));
        try maybe_prepare_bg_compile(
            gpa,
            io,
            prog,
            backend,
            bg,
            &cache_checked,
            &cache_warm,
            t0,
            flen,
        );
        var bg_st = bg.load_state();
        if (cache_warm and bg_st == .running and
            exec.engine_total_distinct(eng) >= warm_wait_distinct)
        {
            bg_st = bg.wait_ready();
        }
        const min_f: u64 = if (cache_warm) 1 else handoff_min_front;
        if (bg_st == .ready and flen >= min_f) {
            if (try finish_static_handoff_to_gpu(
                gpa,
                eng,
                prog,
                stats,
                peak_front.*,
                gpu_cfg,
                backend,
                bg,
            )) |outcome| return outcome;
            bg.state.store(@backingInt(BgState.failed), .release);
        }
    }
    return .{ .checked = build_cpu_ok_result(eng, stats) };
}

const ObsGpuPromoteCtx = struct {
    gpa: Allocator,
    env: *eval.ModelEnv,
    opts: types.CheckOptions,
    gpu_cfg: GpuRunConfig,
    backend: Backend,
    viol_status: ?types.CheckStatus = null,
    bail_resumed: bool = false,
};

fn gpu_obs_promote_cb(
    ctx_raw: ?*anyopaque,
    obs: *live_obs_mod.LiveObs,
    hs: live_obs_mod.HandoffState,
) error{OutOfMemory}!live_obs_mod.PromoteAction {
    const pctx: *ObsGpuPromoteCtx = @ptrCast(@alignCast(ctx_raw orelse unreachable));
    assert(pctx.env.frozen);
    assert(hs.front_first <= hs.front_end);
    obs.attempted = true;
    if (hs.front_end == 0 or hs.front_first >= hs.front_end or
        hs.front_end > gpu_ir.max_init_states)
    {
        obs.set_fallback_reason("GPU live observation: empty or oversized frontier at handoff");
        return .fallback;
    }
    var diag: gpu_ir.LowerDiag = .{};
    var packed_words: []WordVal = &.{};
    const prev_echo = pctx.env.ctx.echo;
    pctx.env.ctx.echo = false;
    defer pctx.env.ctx.echo = prev_echo;
    const lowered = gpu_lower.try_lower_extended_mode(pctx.gpa, pctx.env, pctx.opts, &diag, .{
        .allow_prerun = false,
        .allow_host_regions = false,
        .compact_inits = true,
        .obs_in = .{ .obs = hs.obs, .seq_lens = hs.seq_lens },
        .want_plan = false,
        .pack_rows = hs.visited_rows,
        .out_packed = &packed_words,
    }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.GpuUnsupported => {
            obs.set_fallback_reason(if (diag.reason.len > 0) diag.reason else "GPU lower failed");
            pctx.env.reset_scratch();
            return .fallback;
        },
    };
    var prog = switch (lowered) {
        .ok => |p| p,
        .needs_obs => |pl| {
            if (pl) |p| {
                var pm = p;
                pm.deinit(pctx.gpa);
            }
            obs.set_fallback_reason("GPU live observation: domains still unresolved");
            pctx.env.reset_scratch();
            return .fallback;
        },
    };
    defer prog.deinit(pctx.gpa);
    if (packed_words.len != hs.front_end or prog.has_liveness or !prog.exact_generated or
        !mrun.gpu_prog_supported(&prog))
    {
        obs.set_fallback_reason("GPU live observation: program or packed rows unsupported on GPU");
        pctx.env.reset_scratch();
        return .fallback;
    }
    return execute_obs_gpu_handoff(pctx, &prog, packed_words, obs, hs);
}

fn execute_obs_gpu_handoff(
    pctx: *ObsGpuPromoteCtx,
    prog: *const GpuProgram,
    packed_words: []const WordVal,
    obs: *live_obs_mod.LiveObs,
    hs: live_obs_mod.HandoffState,
) error{OutOfMemory}!live_obs_mod.PromoteAction {
    assert(packed_words.len == hs.front_end);
    assert(hs.front_first < hs.front_end);
    const n_front: u32 = hs.front_end - hs.front_first;
    const seed: HandoffSeed = .{
        .visited_words = packed_words,
        .frontier_words = packed_words[hs.front_first..hs.front_end],
        .prior_generated = hs.generated,
        .prior_distinct = hs.front_end,
        .init_generated = hs.init_generated,
        .init_distinct = hs.init_distinct,
        .prior_depth = if (n_front > 0) hs.depth -| 1 else hs.depth,
        .prior_peak_frontier = n_front,
        .handoff_complete_level = true,
        .expect_unique_visited = true,
        .visited_already_canonical = false,
    };
    const gpu_res = if (pctx.backend == .metal)
        run_metal_handoff(pctx.gpa, prog, pctx.gpu_cfg, &seed, null, null, null, 0) catch |err|
            switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => {
                    obs.set_fallback_reason("GPU live observation: Metal dispatch/compile failed");
                    pctx.env.reset_scratch();
                    return .fallback;
                },
            }
    else
        run_hip_handoff(pctx.gpa, prog, pctx.gpu_cfg, &seed) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {
                obs.set_fallback_reason("GPU live observation: HIP dispatch/compile failed");
                pctx.env.reset_scratch();
                return .fallback;
            },
        };
    switch (gpu_res.status) {
        .ok => {
            obs.promoted_result = try gpu_res.to_check_result(pctx.gpa);
            return .promoted;
        },
        .invariant, .deadlock, .action_property => {
            pctx.viol_status = gpu_res.status;
            obs.promoted_declined = "GPU handoff violation requires full trace replay";
            return .declined;
        },
        else => {
            pctx.bail_resumed = true;
            obs.set_fallback_reason("GPU handoff runtime bail; resumed CPU BFS at boundary");
            pctx.env.reset_scratch();
            return .fallback;
        },
    }
}

/// Path B: CPU-first `general_bfs` + `LiveObs` for `.needs_obs` models (`SlushMedium`,
/// `MCCheckpointCoordination`), promoting into Metal/HIP GPU at an exact BFS level boundary.
pub fn run_obs_flying_start(
    gpa: Allocator,
    env: *eval.ModelEnv,
    opts: types.CheckOptions,
    plan_in: gpu_lower.StaticDomPlan,
    gpu_cfg: GpuRunConfig,
    backend: Backend,
    upgrade_at_steps: u64,
) error{OutOfMemory}!FlyingOutcome {
    assert(env.frozen);
    assert(opts.workers >= 1);
    var pctx: ObsGpuPromoteCtx = .{
        .gpa = gpa,
        .env = env,
        .opts = opts,
        .gpu_cfg = gpu_cfg,
        .backend = backend,
    };
    var plan = plan_in;
    plan.auto_mode = false;
    var obs = try live_obs_mod.LiveObs.init(gpa, env, plan, .{
        .record_rows = true,
        .upgrade_at_steps = upgrade_at_steps,
        .promote_ctx = &pctx,
        .promote_fn = gpu_obs_promote_cb,
    });
    defer obs.deinit();
    var res = try general_bfs.run_general_bfs_with_obs(gpa, env, opts, null, null, &obs);
    if (pctx.viol_status) |st| {
        res.deinit(gpa);
        return .{ .violation = .{ .status = st, .from_handoff = true } };
    }
    return .{ .checked = res };
}

/// Unified entry point for `--gpu` (non-`--gpu-sim`): lowers statically with `allow_prerun=false`
/// and `allow_host_regions=false`, then routes `.ok` to Path A and `.needs_obs` to Path B.
pub fn run_gpu_flying_start(
    gpa: Allocator,
    io: std.Io,
    env: *eval.ModelEnv,
    opts: types.CheckOptions,
    cpu_workers: u32,
    gpu_cfg: GpuRunConfig,
    backend: Backend,
) error{OutOfMemory}!FlyingOutcome {
    assert(env.frozen);
    assert(cpu_workers >= 1);
    var diag: gpu_ir.LowerDiag = .{};
    const prev_echo = env.ctx.echo;
    env.ctx.echo = false;
    defer env.ctx.echo = prev_echo;
    const lowered = gpu_lower.try_lower_extended_mode(gpa, env, opts, &diag, .{
        .allow_prerun = false,
        .allow_host_regions = false,
        .compact_inits = true,
        .want_plan = true,
    }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.GpuUnsupported => return .{ .declined = if (diag.reason.len > 0)
            diag.reason
        else
            "the spec does not lower to the bit-packed transition IR" },
    };
    switch (lowered) {
        .needs_obs => |plan_opt| {
            const plan = plan_opt orelse return .{ .declined = if (diag.reason.len > 0)
                diag.reason
            else
                "extended domain inference needs live observation" };
            var obs_opts = opts;
            obs_opts.workers = cpu_workers;
            return run_obs_flying_start(
                gpa,
                env,
                obs_opts,
                plan,
                gpu_cfg,
                backend,
                live_obs_mod.upgrade_at_steps_default,
            );
        },
        .ok => |prog_in| {
            var prog = prog_in;
            defer prog.deinit(gpa);
            if (prog.has_liveness) return .{ .declined = "spec has liveness properties" };
            if (!mrun.gpu_prog_supported(&prog)) {
                return .{ .declined = "GPU backend does not support SYMMETRY/parts-VIEW/DOMAIN" };
            }
            if (try run_static_flying_start(gpa, io, &prog, cpu_workers, gpu_cfg, backend)) |out| {
                return out;
            }
            return .{ .declined = "GPU static flying start declined; falling back to CPU" };
        },
    }
}

test {
    _ = @import("gpu_handoff_tests.zig");
}
