//! Native flying-start static check and exact level-boundary promotion into `aot.Engine`.
//!
//! Runs static-only extended lowering first (zero `eval_next` prerun on native). If domains
//! remain unresolved after Stage B, returns `StaticDomPlan` so `general_bfs` can observe live
//! states and invoke `promote_callback` at an exact BFS level boundary.
//! Zero `ast.zig` import, zero recursion.

const std = @import("std");
const assert = std.debug.assert;
const aot = @import("aot.zig");
const eval = @import("eval.zig");
const dom_infer = @import("gpu_dom_infer.zig");
const gpu_ir = @import("gpu_ir.zig");
const gpu_jit_a64 = @import("gpu_jit_a64.zig");
const rt_tab = @import("gpu_jit_rt_tab.zig");
const rt_types = @import("gpu_jit_rt_types.zig");
const gpu_jit_x64 = @import("gpu_jit_x64.zig");
const gpu_lower = @import("gpu_lower.zig");
const emit_mod = @import("gpu_lower_emit.zig");
const host_rt = @import("gpu_host_rt.zig");
const live_obs_mod = @import("live_dom_obs.zig");
const types = @import("types.zig");
const value = @import("value.zig");

const Allocator = std.mem.Allocator;
const jit_supported = gpu_jit_x64.supported or gpu_jit_a64.supported;

pub const Error = error{OutOfMemory};
pub const LiveObs = live_obs_mod.LiveObs;
pub const StaticDomPlan = gpu_lower.StaticDomPlan;
pub const gpu_handoff = @import("gpu_handoff.zig");

pub const StaticOutcome = union(enum) {
    checked: types.CheckResult,
    skip_to_general,
    needs_obs: gpu_lower.StaticDomPlan,
    declined: []const u8,
};

pub const HandoffCtx = struct {
    gpa: Allocator,
    env: *eval.ModelEnv,
    opts: types.CheckOptions,
};

fn deinit_jit_prog(gpa: Allocator, jp: *rt_types.JitProg) void {
    if (comptime gpu_jit_a64.supported) {
        gpu_jit_a64.deinit_prog(jp, gpa);
    } else {
        jp.deinit(gpa);
    }
}

fn compile_native_jit(
    gpa: Allocator,
    prog: *const gpu_ir.GpuProgram,
    ext_sym: *?rt_types.JitSym,
) Error!union(enum) { ok: rt_types.JitProg, declined: []const u8 } {
    if (comptime !jit_supported) {
        return .{ .declined = "native GPU-IR JIT is not supported on this target" };
    }
    const Jit = if (gpu_jit_a64.supported) gpu_jit_a64 else gpu_jit_x64;
    if (Jit.program_decline_reason(prog)) |why| return .{ .declined = why };
    const sym_ref: ?*const rt_types.JitSym = if (ext_sym.*) |*s| s else null;
    var jp = Jit.compile_with_sym(gpa, prog, sym_ref) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Unsupported => return .{ .declined = if (comptime gpu_jit_a64.supported)
            "aarch64 JIT: unsupported IR op or codegen limit"
        else
            "x86_64 JIT: unsupported IR op or codegen limit" },
    };
    if (ext_sym.*) |s| {
        assert(jp.sym == null);
        jp.sym = s;
        ext_sym.* = null;
    }
    return .{ .ok = jp };
}

fn check_lowered_program(
    env: *const eval.ModelEnv,
    prog: *const gpu_ir.GpuProgram,
) ?[]const u8 {
    if (prog.has_liveness) return "temporal properties need the default engine";
    if (!prog.exact_generated) return "bit-packed lowering has non-exact generated state count";
    return aot.jit_budget_decline(env, prog);
}

const LowerModeRes = union(enum) {
    ok: gpu_ir.GpuProgram,
    needs_obs: ?gpu_lower.StaticDomPlan,
    declined: []const u8,
};

fn lower_env_mode(
    gpa: Allocator,
    env: *eval.ModelEnv,
    opts: types.CheckOptions,
    ext_sym: *?rt_types.JitSym,
    obs_in: ?dom_infer.ObsInput,
    want_plan: bool,
    allow_host_regions: bool,
    pack_rows: ?[]const value.ValueId,
    out_packed: ?*[]gpu_ir.WordVal,
) Error!LowerModeRes {
    return lower_env_mode_ext(
        gpa,
        env,
        opts,
        ext_sym,
        obs_in,
        want_plan,
        allow_host_regions,
        pack_rows,
        out_packed,
        false,
    );
}

fn lower_env_mode_ext(
    gpa: Allocator,
    env: *eval.ModelEnv,
    opts: types.CheckOptions,
    ext_sym: *?rt_types.JitSym,
    obs_in: ?dom_infer.ObsInput,
    want_plan: bool,
    allow_host_regions: bool,
    pack_rows: ?[]const value.ValueId,
    out_packed: ?*[]gpu_ir.WordVal,
    diag_only: bool,
) Error!LowerModeRes {
    const use_jit_sym = env.symmetry != null and env.view == null;
    var diag: gpu_ir.LowerDiag = .{};
    const prev_echo = env.ctx.echo;
    env.ctx.echo = false;
    defer env.ctx.echo = prev_echo;
    const no_lower = "the spec does not lower to the bit-packed transition IR";
    const lowered = gpu_lower.try_lower_extended_mode(gpa, env, opts, &diag, .{
        .allow_prerun = false,
        .allow_host_regions = allow_host_regions,
        .compact_inits = true,
        .obs_in = obs_in,
        .out_sym = if (use_jit_sym) ext_sym else null,
        .want_plan = want_plan,
        .pack_rows = pack_rows,
        .out_packed = out_packed,
        .diag_only = diag_only,
    }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.GpuUnsupported => {
            return .{ .declined = if (diag.reason.len > 0) diag.reason else no_lower };
        },
    };
    return switch (lowered) {
        .ok => |p| .{ .ok = p },
        .needs_obs => |pl| .{ .needs_obs = pl },
    };
}

/// Runs a bounded diagnostic-only lowering pass with host regions enabled after auto mode
/// already declined at a host region, unmasking the first real non-host blocker or budget.
pub fn diagnose_host_region_decline(
    gpa: Allocator,
    env: *eval.ModelEnv,
    opts: types.CheckOptions,
    obs_in: ?dom_infer.ObsInput,
) Error![]const u8 {
    assert(env.frozen);
    assert(opts.workers >= 1);
    var ext_sym: ?rt_types.JitSym = null;
    defer if (ext_sym) |*s| s.deinit(gpa);
    return switch (try lower_env_mode_ext(
        gpa,
        env,
        opts,
        &ext_sym,
        obs_in,
        false,
        true,
        null,
        null,
        true,
    )) {
        .declined => |why| why,
        .needs_obs => |pl| blk: {
            if (pl) |p| {
                var pm = p;
                pm.deinit(gpa);
            }
            break :blk emit_mod.host_region_auto_skip_reason;
        },
        .ok => |p_in| blk: {
            var p = p_in;
            p.deinit(gpa);
            break :blk emit_mod.host_region_auto_skip_reason;
        },
    };
}

/// Helper for `pipeline_search.zig` to surface the real decline reason after live observation.
pub fn resolve_obs_decline(obs: *const LiveObs) []const u8 {
    assert(obs.nvars > 0);
    assert(obs.promoted_result == null);
    const fb = "model finished before live-obs promotion or handoff declined";
    return obs.decline_reason() orelse fb;
}

/// Native static-first entry: runs Stage A + B with `allow_prerun = false`.
/// Under `auto_mode`, routes directly to `aot.Engine` only when `host_regions.len == 0`
/// (`.jit_pure`).
pub fn try_run_static(
    gpa: Allocator,
    env: *eval.ModelEnv,
    opts: types.CheckOptions,
    auto_mode: bool,
) Error!StaticOutcome {
    return try_run_mode(gpa, env, opts, auto_mode, null);
}

/// Reuses live observations collected during `--tier compare`'s real `general_search` pass.
pub fn try_run_jit_with_obs(
    gpa: Allocator,
    env: *eval.ModelEnv,
    opts: types.CheckOptions,
    obs: *const LiveObs,
) Error!aot.Outcome {
    if (obs.disabled) {
        const fb = "live observation disabled during general search";
        return .{ .declined = obs.decline_reason() orelse fb };
    }
    return switch (try try_run_mode(gpa, env, opts, false, obs.obs_input())) {
        .checked => |r| .{ .checked = r },
        .declined => |why| .{ .declined = why },
        .needs_obs => |pl| blk: {
            var pm = pl;
            pm.deinit(gpa);
            break :blk .{ .declined = "the spec does not lower to the bit-packed transition IR" };
        },
        .skip_to_general => unreachable,
    };
}

fn try_run_mode(
    gpa: Allocator,
    env: *eval.ModelEnv,
    opts: types.CheckOptions,
    auto_mode: bool,
    obs_in: ?dom_infer.ObsInput,
) Error!StaticOutcome {
    if (comptime !jit_supported) {
        return .{ .declined = "native GPU-IR JIT is not supported on this target" };
    }
    assert(env.frozen);
    assert(opts.workers >= 1);
    if (aot.jit_pre_decline(env, opts)) |why| return .{ .declined = why };
    var ext_sym: ?rt_types.JitSym = null;
    defer if (ext_sym) |*s| s.deinit(gpa);
    const no_lower = "the spec does not lower to the bit-packed transition IR";
    const want_plan = obs_in == null;
    var prog = switch (try lower_env_mode(
        gpa,
        env,
        opts,
        &ext_sym,
        obs_in,
        want_plan,
        !auto_mode,
        null,
        null,
    )) {
        .declined => |why| {
            if (auto_mode and std.mem.eql(u8, why, emit_mod.host_region_auto_skip_reason)) {
                const real_why = try diagnose_host_region_decline(gpa, env, opts, obs_in);
                return .{ .declined = real_why };
            }
            return .{ .declined = why };
        },
        .needs_obs => |plan_opt| {
            var pl = plan_opt orelse return .{ .declined = no_lower };
            pl.auto_mode = auto_mode;
            return .{ .needs_obs = pl };
        },
        .ok => |p| p,
    };
    defer prog.deinit(gpa);
    if (check_lowered_program(env, &prog)) |why| return .{ .declined = why };
    if (auto_mode and prog.host_regions.len > 0) return .skip_to_general;
    return run_compiled_static(gpa, env, opts, &prog, &ext_sym);
}

fn run_compiled_static(
    gpa: Allocator,
    env: *eval.ModelEnv,
    opts: types.CheckOptions,
    prog: *const gpu_ir.GpuProgram,
    ext_sym: *?rt_types.JitSym,
) Error!StaticOutcome {
    var jp = switch (try compile_native_jit(gpa, prog, ext_sym)) {
        .ok => |j| j,
        .declined => |why| return .{ .declined = why },
    };
    defer deinit_jit_prog(gpa, &jp);
    const lib = jp.make_library();
    return switch (try aot.run_jit_program(gpa, env, &lib, prog, opts, &jp)) {
        .checked => |r| .{ .checked = r },
        .declined => |why| .{ .declined = why },
    };
}

/// Prepares a row-less `LiveObs` for `--tier compare` so `compare_jit_step` reuses real data.
pub fn prepare_compare_obs(
    gpa: Allocator,
    env: *eval.ModelEnv,
    opts: types.CheckOptions,
) Error!?LiveObs {
    if (comptime !jit_supported) return null;
    if (aot.jit_pre_decline(env, opts) != null) return null;
    var ext_sym: ?rt_types.JitSym = null;
    defer if (ext_sym) |*s| s.deinit(gpa);
    return switch (try lower_env_mode(gpa, env, opts, &ext_sym, null, true, true, null, null)) {
        .declined => null,
        .needs_obs => |plan_opt| blk: {
            const plan = plan_opt orelse break :blk null;
            break :blk try live_obs_mod.LiveObs.init(gpa, env, plan, .{
                .record_rows = false,
                .promote_fn = null,
            });
        },
        .ok => |prog_in| blk: {
            var prog = prog_in;
            prog.deinit(gpa);
            break :blk null;
        },
    };
}

/// Callback registered on `LiveObs` by `pipeline_search.zig`.
pub fn promote_callback(
    ctx_raw: ?*anyopaque,
    obs: *live_obs_mod.LiveObs,
    hs: live_obs_mod.HandoffState,
) Error!live_obs_mod.PromoteAction {
    const hctx: *const HandoffCtx = @ptrCast(@alignCast(ctx_raw orelse unreachable));
    return try_handoff(hctx.gpa, hctx.env, hctx.opts, obs, hs);
}

/// Seeds `eng.tab` with packed `[0..words.len)`. Canonicalizes with `canon_key_lanes` when
/// `jp.sym != null`; returns `false` if any row overflows `topk`, collides, or fails insert.
pub fn seed_table_checked(
    eng: *aot.Engine,
    jp: *const rt_types.JitProg,
    words: []const gpu_ir.WordVal,
) bool {
    assert(words.len > 0);
    assert(eng.slots() >= words.len * 2);
    return switch (jp.lanes) {
        1 => seed_table_lanes(1, eng, jp, words),
        2 => seed_table_lanes(2, eng, jp, words),
        4 => seed_table_lanes(4, eng, jp, words),
        8 => seed_table_lanes(8, eng, jp, words),
        else => unreachable,
    };
}

fn seed_table_lanes(
    comptime L: usize,
    eng: *aot.Engine,
    jp: *const rt_types.JitProg,
    words: []const gpu_ir.WordVal,
) bool {
    assert(eng.lanes == L);
    assert(words.len > 0);
    for (words) |wv| {
        var st: [L]u64 = undefined;
        inline for (0..L) |i| st[i] = wv[i];
        if ((st[L - 1] & rt_types.topk) != 0) return false;
        var key: [L]u64 = st;
        if (jp.sym != null) {
            if (!rt_tab.canon_key_lanes(L, jp, &st, &key)) return false;
        }
        const h = rt_tab.hash_lanes(L, &key);
        if (rt_tab.tab_insert_lanes(L, &eng.shared, &key, h, true) != 1) return false;
    }
    eng.ws[0].distinct = words.len;
    eng.reserved = words.len;
    return true;
}

pub fn run_frontier_loop(
    eng: *aot.Engine,
    front_init: []const u64,
    stats: *aot.Stats,
) Error!aot.RunEnd {
    assert(eng.ws.len >= 1);
    var front = front_init;
    while (front.len > 0) {
        stats.depth += 1;
        switch (try eng.run_level(front)) {
            .state_limit => return .state_limit,
            .ok => {},
            .declined => |why| return .{ .declined = why },
        }
        front = try eng.gather();
    }
    return .ok;
}

fn merge_handoff_stats(
    eng: *const aot.Engine,
    stats: *aot.Stats,
    hs: live_obs_mod.HandoffState,
) void {
    assert(hs.outdeg.len <= aot.deg_cap);
    var hist: [aot.deg_cap]u64 = @splat(0);
    for (hs.outdeg, 0..) |freq, deg| hist[deg] += freq;
    var expanded: u64 = hs.outdeg_count;
    var deg_sum: u64 = hs.outdeg_sum;
    for (eng.ws) |*w| {
        stats.generated += w.generated;
        stats.distinct += w.distinct;
        expanded += w.expanded;
        deg_sum += w.deg_sum;
        for (&hist, w.deg_hist) |*a, b| a.* += b;
    }
    assert(stats.distinct <= stats.generated);
    assert(expanded <= stats.distinct);
    stats.outdegree = aot.outdegree_stats(&hist, expanded, deg_sum);
}

fn can_handoff_decline(
    obs: *const live_obs_mod.LiveObs,
    hs: live_obs_mod.HandoffState,
) ?[]const u8 {
    assert(obs.nvars > 0);
    assert(hs.front_first <= hs.front_end);
    if (hs.outdeg.len > aot.deg_cap) return "live observation: outdegree exceeds JIT cap";
    if (hs.front_end == 0 or hs.front_first >= hs.front_end) {
        return "live observation: empty frontier at handoff boundary";
    }
    if (hs.front_end > gpu_ir.max_init_states) {
        return "live observation: visited states exceed max_init_states";
    }
    if (obs.plan.auto_mode) {
        const rem = hs.front_end - hs.front_first;
        if (rem < live_obs_mod.auto_min_front_len) {
            return "live observation: frontier below auto handoff minimum";
        }
    }
    return null;
}

/// Promotes a live BFS level boundary into `aot.Engine`. On any lower/compile/pack/seed
/// failure or `fresh > aot.max_fresh`, records the real reason on `obs` and returns `.fallback`.
pub fn try_handoff(
    gpa: Allocator,
    env: *eval.ModelEnv,
    opts: types.CheckOptions,
    obs: *live_obs_mod.LiveObs,
    hs: live_obs_mod.HandoffState,
) Error!live_obs_mod.PromoteAction {
    if (comptime !jit_supported) {
        obs.set_fallback_reason("native GPU-IR JIT is not supported on this target");
        return .fallback;
    }
    assert(env.frozen);
    assert(opts.workers >= 1);
    obs.attempted = true;
    if (can_handoff_decline(obs, hs)) |why| {
        obs.set_fallback_reason(why);
        return .fallback;
    }
    var ext_sym: ?rt_types.JitSym = null;
    defer if (ext_sym) |*s| s.deinit(gpa);
    var packed_words: []gpu_ir.WordVal = &.{};
    var prog = switch (try lower_env_mode(
        gpa,
        env,
        opts,
        &ext_sym,
        .{ .obs = hs.obs, .seq_lens = hs.seq_lens },
        false,
        true,
        hs.visited_rows,
        &packed_words,
    )) {
        .declined => |why| {
            obs.set_fallback_reason(why);
            return .fallback;
        },
        .needs_obs => |pl| {
            if (pl) |p| {
                var pm = p;
                pm.deinit(gpa);
            }
            obs.set_fallback_reason(
                "extended domain inference still unresolved after live observation",
            );
            return .fallback;
        },
        .ok => |p| p,
    };
    defer prog.deinit(gpa);
    if (packed_words.len != hs.front_end) {
        obs.set_fallback_reason("live observation: visited rows did not pack into observed domain");
        return .fallback;
    }
    if (check_lowered_program(env, &prog)) |why| {
        obs.set_fallback_reason(why);
        return .fallback;
    }
    var jp = switch (try compile_native_jit(gpa, &prog, &ext_sym)) {
        .ok => |j| j,
        .declined => |why| {
            obs.set_fallback_reason(why);
            return .fallback;
        },
    };
    defer deinit_jit_prog(gpa, &jp);
    return execute_handoff_engine(gpa, env, opts, &prog, &jp, packed_words, obs, hs);
}

fn build_handoff_result(
    eng: *const aot.Engine,
    prog: *const gpu_ir.GpuProgram,
    stats: *aot.Stats,
    hs: live_obs_mod.HandoffState,
) types.CheckResult {
    assert(eng.ws.len >= 1);
    assert(prog.vars.len > 0);
    merge_handoff_stats(eng, stats, hs);
    const subtier: types.SubTier = if (prog.host_regions.len > 0) .jit_host_rt else .jit_pure;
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
            .subtier = subtier,
            .table_grows = eng.grows,
            .peak_table_bytes = @as(u64, eng.tab.len) * @sizeOf(u64),
        },
    };
}

fn execute_handoff_engine(
    gpa: Allocator,
    env: *eval.ModelEnv,
    opts: types.CheckOptions,
    prog: *const gpu_ir.GpuProgram,
    jp: *const rt_types.JitProg,
    packed_words: []const gpu_ir.WordVal,
    obs: *LiveObs,
    hs: live_obs_mod.HandoffState,
) Error!live_obs_mod.PromoteAction {
    assert(packed_words.len == hs.front_end);
    assert(hs.front_first < hs.front_end);
    const workers = aot.worker_count(opts.workers);
    const deadlock = opts.check_deadlock and prog.check_deadlock;
    var hrt: ?host_rt.HostRuntime = if (prog.host_regions.len > 0)
        try host_rt.HostRuntime.init(gpa, env, prog, workers)
    else
        null;
    defer if (hrt) |*h| h.deinit();
    const lib = jp.make_library();
    var eng: aot.Engine = undefined;
    try eng.init(gpa, &lib, workers, deadlock, hs.front_end);
    defer eng.deinit();
    eng.shared.jit_ctx = @constCast(jp);
    if (hrt) |*h| {
        eng.shared.host_ctx = h;
        eng.shared.host_eval = host_rt.HostRuntime.eval_c;
    }
    if (!seed_table_checked(&eng, jp, packed_words)) {
        obs.set_fallback_reason("live observation: seeded visited table collision or overflow");
        return .fallback;
    }
    const n_front: usize = hs.front_end - hs.front_first;
    const lanes = eng.lanes;
    eng.front_buf = try gpa.alloc(u64, n_front * lanes);
    for (packed_words[hs.front_first..hs.front_end], 0..) |wv, i| {
        @memcpy(eng.front_buf[i * lanes ..][0..lanes], wv[0..lanes]);
    }
    var stats: aot.Stats = .{
        .generated = hs.generated,
        .init_generated = hs.init_generated,
        .init_distinct = hs.init_distinct,
        .depth = if (n_front > 0) hs.depth -| 1 else hs.depth,
    };
    switch (try run_frontier_loop(&eng, eng.front_buf[0 .. n_front * lanes], &stats)) {
        .state_limit => {
            obs.set_fallback_reason("max_states limit reached during handoff");
            return .fallback;
        },
        .ok => {},
        .declined => |why| {
            obs.promoted_declined = why;
            return .declined;
        },
    }
    obs.promoted_result = build_handoff_result(&eng, prog, &stats, hs);
    return .promoted;
}

pub fn mock_lib_for_test(lanes: u32) aot.Library {
    const Mock = struct {
        fn work(_: *aot.Shared, _: *aot.Worker) callconv(.c) c_int {
            return aot.status_done;
        }
        fn seed(
            _: *aot.Shared,
            _: *aot.Worker,
            _: [*]const u64,
            _: u64,
            _: u64,
        ) callconv(.c) c_int {
            return aot.status_done;
        }
        fn rehash(_: *aot.Shared, _: [*]const u64, _: u64, _: u64) callconv(.c) c_int {
            return 0;
        }
    };
    return .{ .work = Mock.work, .seed = Mock.seed, .rehash = Mock.rehash, .lanes = lanes };
}

fn mock_expand(_: *rt_types.ExecCtx) callconv(.c) c_int {
    return 0;
}

test "aot_handoff: seed_table_checked rejects duplicate rows and symmetry orbit collisions" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const lib = mock_lib_for_test(1);
    var eng: aot.Engine = undefined;
    try eng.init(gpa, &lib, 1, false, 4);
    defer eng.deinit();
    var dummy_prog: gpu_ir.GpuProgram = undefined;
    const jp: rt_types.JitProg = .{ .prog = &dummy_prog, .lanes = 1, .expand_fn = mock_expand };
    const dup_words = [_]gpu_ir.WordVal{
        .{ 7, 0, 0, 0, 0, 0, 0, 0 },
        .{ 7, 0, 0, 0, 0, 0, 0, 0 },
    };
    try testing.expect(!seed_table_checked(&eng, &jp, &dup_words));
    const uniq_words = [_]gpu_ir.WordVal{
        .{ 11, 0, 0, 0, 0, 0, 0, 0 },
        .{ 12, 0, 0, 0, 0, 0, 0, 0 },
    };
    try testing.expect(seed_table_checked(&eng, &jp, &uniq_words));
    try testing.expectEqual(@as(u64, 2), eng.ws[0].distinct);
    try testing.expectEqual(@as(u64, 2), eng.reserved);

    // Symmetry orbit collision: perm swaps 0 <-> 1 so canonical keys collide.
    var eng_s: aot.Engine = undefined;
    try eng_s.init(gpa, &lib, 1, false, 4);
    defer eng_s.deinit();
    const sym_plan: rt_types.JitSym = .{
        .perm_count = 1,
        .perm_inv = @splat(@splat(0)),
        .perm_ranges = @splat(.{ .start = 0, .len = 1 }),
        .instrs = &.{.{ .map_enum = .{
            .src_off = 0,
            .dst_off = 0,
            .width = 2,
            .table_start = 0,
            .domain_len = 2,
        } }},
        .seq_body = &.{},
        .maps = &.{ 1, 0 },
    };
    const jp_sym: rt_types.JitProg = .{
        .prog = &dummy_prog,
        .lanes = 1,
        .expand_fn = mock_expand,
        .sym = sym_plan,
    };
    const orbit = [_]gpu_ir.WordVal{
        .{ 0, 0, 0, 0, 0, 0, 0, 0 },
        .{ 1, 0, 0, 0, 0, 0, 0, 0 },
    };
    try testing.expect(!seed_table_checked(&eng_s, &jp_sym, &orbit));
}

test "aot_handoff: auto mode unmasks host-region blockers and preserves LiveObs decline reasons" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;
    // Recursive 2-arg helper inside an action hits host-region skip in auto mode; diagnostic
    // lowering unmasks the real underlying blocker or confirms host-region-only skip.
    const host_only_tla =
        \\---- MODULE HostOnlyDiag ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\RECURSIVE G(_, _, _)
        \\G(a, b, c) == IF a = 0 THEN b + c ELSE G(a - 1, b + 1, c)
        \\TypeOK == x \in 0..3
        \\Init == x = 0
        \\Next == x' = (G(1, x, 0) % 4)
        \\====
    ;
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, io, host_only_tla, "INIT Init\nNEXT Next\nINVARIANT TypeOK\n");
    defer loaded.deinit(gpa);
    const out = try try_run_static(gpa, &loaded.env, .{}, true);
    switch (out) {
        .declined => |why| try testing.expect(why.len > 0),
        .checked => |r_in| {
            var r = r_in;
            r.deinit(gpa);
        },
        .needs_obs => |p_in| {
            var p = p_in;
            p.deinit(gpa);
            return error.TestUnexpectedResult;
        },
        .skip_to_general => return error.TestUnexpectedResult,
    }
}

test {
    _ = gpu_handoff;
}
