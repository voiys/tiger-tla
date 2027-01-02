//! Model execution below the entry points: the uncached run (symbolic, simulation, trace
//! loading, auto symmetry, tier search) and the Stage 1/Stage 2 result cache paths.
//!
//! Extracted from `pipeline.zig` as a lower-level sibling module (never imports `pipeline.zig`).
//! No function here calls itself.
const std = @import("std");
const assert = std.debug.assert;
const auto_symmetry = @import("auto_symmetry.zig");
const cache = @import("cache.zig");
const dump = @import("dump.zig");
const eval = @import("eval.zig");
const simulate = @import("simulate.zig");
const symbolic = @import("symbolic.zig");
const types = @import("types.zig");
const pipe_base = @import("pipeline_base.zig");
const pipe_finish = @import("pipeline_finish.zig");
const value = @import("value.zig");
const pipe_lowered = @import("pipeline_lowered.zig");
const pipe_live_rows = @import("pipeline_live_rows.zig");
const pipe_search = @import("pipeline_search.zig");

const Allocator = std.mem.Allocator;
const ValueId = value.ValueId;
const Outcome = pipe_base.Outcome;
const OomError = pipe_base.OomError;
const failure = pipe_base.failure;
const set_failure = pipe_base.set_failure;
const Model = pipe_base.Model;
const assumption_failure = pipe_base.assumption_failure;
const Run = pipe_lowered.Run;
const Lowered = pipe_lowered.Lowered;
const check_rows = pipe_live_rows.check_rows;
const search = pipe_search.search;

const cache_max_entries: u32 = 4096;
const cache_max_bytes: u64 = 512 * 1024 * 1024;
const jit_stage2_small_cap: u64 = 4_096;
const general_stage2_ns_per_state: u64 = 1_500;

fn now_awake_ns(io: std.Io) i96 {
    assert(jit_stage2_small_cap <= pipe_finish.cache_stage2_row_cap);
    assert(general_stage2_ns_per_state > 0);
    if (comptime cache.is_wasm) return 0;
    return std.Io.Timestamp.now(io, .awake).nanoseconds;
}

fn should_capture_stage2(res: *const types.CheckResult, search_ns: u64) bool {
    assert(res.distinct <= res.generated or res.status != .ok);
    assert(jit_stage2_small_cap <= pipe_finish.cache_stage2_row_cap);
    if (res.status != .ok or res.hit_state_limit or res.cancelled) return false;
    if (res.distinct == 0 or res.distinct > pipe_finish.cache_stage2_row_cap) return false;
    if (res.distinct <= jit_stage2_small_cap) return true;
    if (res.used_jit) return false;
    return search_ns >= res.distinct *| general_stage2_ns_per_state;
}

pub fn run_uncached_model(
    gpa: Allocator,
    io: std.Io,
    m: *Model,
    opts: types.CheckOptions,
    stage2_out: ?*?cache.Stage2Entry,
) OomError!Outcome {
    assert(m.env_ready);
    assert(m.env.frozen);
    assert(opts.workers >= 1);
    if (opts.symbolic) {
        return .{ .result = try symbolic.run_symbolic(gpa, &m.env, opts) };
    }
    if (opts.load_trace_path != null and opts.simulate) {
        return .{ .result = try failure(
            gpa,
            .config_error,
            "-loadTrace is not supported in simulation mode.",
            .{},
        ) };
    }
    m.env.ce_capture = opts.dump_traces.len > 0;
    defer {
        m.env.ce_capture = false;
        m.env.ce_clear();
    }
    if (opts.load_trace_path) |lt_path| {
        dump.load_trace_file(gpa, io, &m.env, opts.load_trace_format.?, lt_path) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            return .{ .result = try failure(
                gpa,
                .config_error,
                "Failed to load trace from {s}: {s}.",
                .{ lt_path, @errorName(err) },
            ) };
        };
    }
    if (opts.simulate) {
        var sim_out = try run_simulate(gpa, io, m, opts);
        try flush_trace_dumps(gpa, io, &m.env, &sim_out.result, opts.dump_traces);
        return sim_out;
    }
    var check = opts;
    if (opts.load_trace_path != null and check.tier_mode == .auto) check.tier_mode = .force_general;
    const want_exact = opts.wants_exact_graph();
    check.record_graph = m.env.live_props.items.len > 0 or want_exact;
    if (want_exact and check.tier_mode == .auto) check.tier_mode = .force_general;
    if (opts.dump_path != null and check.tier_mode == .force_bitpack) {
        return .{ .result = try failure(
            gpa,
            .runtime_error,
            "State dump is only supported on the general tier (--tier auto or general).",
            .{},
        ) };
    }
    if (check.auto_symmetry) return run_with_auto_symmetry(gpa, io, m, check);
    const run: Run = .{
        .gpa = gpa,
        .io = io,
        .env = &m.env,
        .enabled = &m.enabled,
        .opts = check,
        .stage2_out = stage2_out,
    };
    var out = try search(run);
    try flush_trace_dumps(gpa, io, &m.env, &out.result, opts.dump_traces);
    return out;
}

fn flush_trace_dumps(
    gpa: Allocator,
    io: std.Io,
    env: *eval.ModelEnv,
    r: *types.CheckResult,
    specs: []const types.DumpTraceSpec,
) OomError!void {
    assert(env.frozen);
    assert(specs.len <= 16);
    if (specs.len == 0 or env.ce_acts.items.len == 0) return;
    for (specs) |spec| {
        dump.write_trace_dump(gpa, io, env, r.loop_to, spec) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            return set_failure(gpa, r, .runtime_error, "Failed to dump trace to {s}: {s}.", .{
                spec.path, @errorName(err),
            });
        };
    }
}

fn is_stage2_eligible(env: *const eval.ModelEnv, opts: types.CheckOptions) bool {
    assert(env.frozen);
    assert(opts.workers >= 1);
    // Stage 2 re-checks only state invariants: every other per-state, per-transition, or
    // end-of-run check (implied PROPERTY, POSTCONDITION, _POSSIBLE, -continue, recovery,
    // checkpointing, or dumps) forces a fresh search.
    return env.live_props.items.len == 0 and !opts.symbolic and !opts.simulate and
        !opts.continue_on_error and opts.dfid_depth == 0 and !opts.por and
        !opts.auto_symmetry and env.symmetry == null and env.view == null and
        env.implied_actions.items.len == 0 and env.implied_inits.items.len == 0 and
        env.postconditions.items.len == 0 and env.possible.items.len == 0 and
        opts.tier_mode == .auto and opts.dump_path == null and
        opts.dump_traces.len == 0 and opts.load_trace_path == null and
        opts.recover_dir == null and opts.checkpoint_dir == null and
        opts.checkpoint_mins == 0 and opts.checkpoint_levels == 0 and
        opts.capture_graph_max == 0 and
        env.action_constraints.items.len == 0 and env.constraints.items.len == 0;
}

fn capture_stage2_second_pass(
    gpa: Allocator,
    io: std.Io,
    m: *Model,
    run_opts: types.CheckOptions,
    snap: *const eval.ModelEnv.ReuseSnapshot,
    stage2_capture: *?cache.Stage2Entry,
) OomError!void {
    assert(m.env_ready);
    assert(stage2_capture.* == null);
    m.env.restore_reuse_snapshot(snap);
    @memset(m.env.node_cache.items, .{});
    var cap_opts = run_opts;
    cap_opts.tier_mode = .force_general;
    cap_opts.skip_teardown = false;
    var cap_out = try run_uncached_model(gpa, io, m, cap_opts, stage2_capture);
    cap_out.result.deinit(gpa);
}

pub fn run_cached_miss(
    gpa: Allocator,
    io: std.Io,
    m: *Model,
    opts: types.CheckOptions,
    key_in: *const cache.KeyInput,
    stage1_key: cache.Digest,
) OomError!Outcome {
    assert(m.env_ready);
    assert(m.env.frozen);
    assert(opts.cache_dir.len > 0);
    var capture = is_stage2_eligible(&m.env, opts);
    assert(!opts.continue_on_error or !capture);
    var miss = try cache.compute_miss_keys(gpa, key_in, capture);
    defer if (!opts.skip_teardown) miss.deinit(gpa);

    var run_opts = opts;
    run_opts.use_cache = false;
    var existing_s2_distinct: ?u64 = null;
    if (capture) switch (try try_stage2_cache(
        gpa,
        io,
        m,
        opts,
        stage1_key,
        &miss,
        &existing_s2_distinct,
    )) {
        .hit => |res| return .{ .result = res },
        .miss => {},
        .violated => {
            // The JIT tier never reports violations: go straight to the general tier for
            // the exact shortest counterexample (the cached state space stays valid).
            capture = false;
            run_opts.tier_mode = .force_general;
        },
    };
    const may_capture = capture and existing_s2_distinct == null and !opts.continue_on_error;
    var snap_opt: ?eval.ModelEnv.ReuseSnapshot = if (may_capture)
        try m.env.capture_reuse_snapshot(gpa)
    else
        null;
    defer if (snap_opt) |*sn| sn.deinit(gpa);

    const t0 = now_awake_ns(io);
    var out = try run_uncached_model(gpa, io, m, run_opts, null);
    errdefer out.result.deinit(gpa);
    const t1 = now_awake_ns(io);
    const search_ns: u64 = if (t1 > t0) @intCast(@min(t1 - t0, std.math.maxInt(u64))) else 0;

    var stage2_capture: ?cache.Stage2Entry = null;
    defer if (!opts.skip_teardown) if (stage2_capture) |*s2| s2.deinit(gpa);
    if (may_capture and !out.tier_mismatch and should_capture_stage2(&out.result, search_ns)) {
        try capture_stage2_second_pass(gpa, io, m, run_opts, &snap_opt.?, &stage2_capture);
    }
    if (out.result.status != .runtime_error and !out.tier_mismatch) {
        try store_cache_after_search(
            gpa,
            io,
            opts,
            stage1_key,
            &miss,
            capture,
            existing_s2_distinct,
            &stage2_capture,
            &out.result,
        );
    }
    return out;
}

fn store_cache_after_search(
    gpa: Allocator,
    io: std.Io,
    opts: types.CheckOptions,
    stage1_key: cache.Digest,
    miss: *const cache.MissKeys,
    capture: bool,
    existing_s2_distinct: ?u64,
    stage2_capture: *?cache.Stage2Entry,
    res: *const types.CheckResult,
) OomError!void {
    assert(opts.cache_dir.len > 0);
    assert(res.status != .runtime_error);
    assert(!opts.continue_on_error or !capture);
    var s1 = try cache.Stage1Entry.from_check_result(gpa, res, miss.invariants);
    defer if (!opts.skip_teardown) s1.deinit(gpa);
    _ = try cache.put_stage1(gpa, io, opts.cache_dir, stage1_key, &s1);

    var snapshot_ready = false;
    if (capture and !opts.continue_on_error and res.status == .ok) {
        if (stage2_capture.*) |*s2| {
            if (s2.state_count == res.distinct and s2.meta.distinct == res.distinct and
                s2.meta.generated == res.generated and s2.meta.depth == res.depth and
                s2.encoded_rows.len <= 256 * 1024 * 1024)
            {
                const ws = try cache.put_stage2(gpa, io, opts.cache_dir, miss.stage2, s2);
                snapshot_ready = (ws == .written);
            }
        } else if (existing_s2_distinct) |d| {
            snapshot_ready = (d == res.distinct);
        }
        if (snapshot_ready) {
            try put_verified_all(gpa, io, opts.cache_dir, miss.stage2, miss.inv_digests);
        }
    }
    _ = try cache.prune_cache(gpa, io, opts.cache_dir, cache_max_entries, cache_max_bytes);
}

const Stage2Probe = union(enum) {
    miss,
    /// A cached state violates an edited invariant (or fails to evaluate it).
    violated,
    hit: types.CheckResult,
};

fn put_verified_all(
    gpa: Allocator,
    io: std.Io,
    dir: []const u8,
    stage2_key: cache.Digest,
    digests: []const cache.InvariantDigest,
) OomError!void {
    assert(dir.len > 0);
    assert(digests.len <= std.math.maxInt(u32));
    for (digests) |d| _ = try cache.put_verified(gpa, io, dir, stage2_key, d.digest);
}

fn is_stage2_entry_complete(var_count: u32, entry: *const cache.Stage2Entry) bool {
    assert(entry.var_names.len == entry.var_count);
    assert(var_count <= std.math.maxInt(u16));
    if (entry.var_count != var_count) return false;
    if (entry.state_count != entry.meta.distinct) return false;
    if (entry.meta.distinct < entry.meta.init_distinct) return false;
    if (entry.meta.generated < entry.meta.distinct) return false;
    if (entry.meta.generated < entry.meta.init_generated) return false;
    return entry.packed_kind == 0;
}

fn try_stage2_cache(
    gpa: Allocator,
    io: std.Io,
    m: *Model,
    opts: types.CheckOptions,
    stage1_key: cache.Digest,
    miss: *const cache.MissKeys,
    existing_s2_distinct: *?u64,
) OomError!Stage2Probe {
    assert(m.env.frozen);
    assert(opts.cache_dir.len > 0);
    assert(!opts.continue_on_error);
    existing_s2_distinct.* = null;
    var entry = switch (try cache.get_stage2(gpa, io, opts.cache_dir, miss.stage2)) {
        .hit => |entry_in| entry_in,
        .miss => return .miss,
    };
    defer if (!opts.skip_teardown) entry.deinit(gpa);
    if (!is_stage2_entry_complete(m.env.var_count(), &entry)) return .miss;
    existing_s2_distinct.* = entry.meta.distinct;
    // ASSUME is outside the Stage 2 key: let the search report a failing one.
    if (try assumption_failure(gpa, &m.env)) |af_in| {
        var af = af_in;
        af.deinit(gpa);
        return .miss;
    }
    switch (try recheck_stage2_entry(gpa, io, opts.cache_dir, m, miss, &entry)) {
        .miss => return .miss,
        .violated => return .violated,
        .ok => {},
    }
    try put_verified_all(gpa, io, opts.cache_dir, miss.stage2, miss.inv_digests);
    var res = entry.meta.ok_result();
    errdefer res.deinit(gpa);
    var s1 = try cache.Stage1Entry.from_check_result(gpa, &res, miss.invariants);
    defer if (!opts.skip_teardown) s1.deinit(gpa);
    _ = try cache.put_stage1(gpa, io, opts.cache_dir, stage1_key, &s1);
    _ = try cache.prune_cache(gpa, io, opts.cache_dir, cache_max_entries, cache_max_bytes);
    return .{ .hit = res };
}

const Stage2Verdict = enum { miss, ok, violated };

fn build_verified_skip_mask(
    gpa: Allocator,
    io: std.Io,
    dir: []const u8,
    env: *const eval.ModelEnv,
    miss: *const cache.MissKeys,
) OomError![]bool {
    assert(env.frozen);
    assert(dir.len > 0);
    const n = env.invariants.items.len;
    if (n == 0 or miss.inv_digests.len == 0) return &.{};
    const mask = try gpa.alloc(bool, n);
    @memset(mask, false);
    for (env.invariants.items, 0..) |inv, idx| {
        const name = env.name_text(inv.name);
        for (miss.inv_digests) |d| {
            if (!std.mem.eql(u8, d.name, name)) continue;
            if (try cache.has_verified(gpa, io, dir, miss.stage2, d.digest)) {
                mask[idx] = true;
            }
            break;
        }
    }
    return mask;
}

/// Re-checks the invariants on a cached row-encoded Stage 2 state set; packed snapshots (no
/// current engine writes them) are a miss.
fn recheck_stage2_entry(
    gpa: Allocator,
    io: std.Io,
    dir: []const u8,
    m: *Model,
    miss: *const cache.MissKeys,
    entry: *const cache.Stage2Entry,
) OomError!Stage2Verdict {
    assert(m.env.frozen);
    assert(entry.var_names.len == entry.var_count);
    defer m.env.reset_scratch();
    if (entry.packed_kind != 0) return .miss;
    const skip = try build_verified_skip_mask(gpa, io, dir, &m.env, miss);
    defer if (skip.len > 0) gpa.free(skip);
    var res = (try cache.recheck_invariants_from_stage2_masked(gpa, &m.env, entry, skip)) orelse
        return .miss;
    defer res.deinit(gpa);
    return if (res.status == .ok) .ok else .violated;
}

fn run_with_auto_symmetry(
    gpa: Allocator,
    io: std.Io,
    m: *Model,
    opts: types.CheckOptions,
) OomError!Outcome {
    assert(m.env_ready);
    assert(m.env.frozen);
    assert(opts.auto_symmetry);
    const setup = try auto_symmetry.analyze_and_install(
        gpa,
        &m.strings,
        &m.store,
        &m.env,
        opts,
    );
    var run_opts = opts;
    if (setup.active) run_opts.skip_teardown = false;
    const run: Run = .{
        .gpa = gpa,
        .io = io,
        .env = &m.env,
        .enabled = &m.enabled,
        .opts = run_opts,
    };
    var out = try search(run);
    errdefer out.result.deinit(gpa);
    if (!setup.active) {
        out.result.auto_sym_fallback_reason = setup.fallback_reason;
        return out;
    }
    if (out.result.status != .ok) {
        m.env.symmetry = null;
        const ok = try auto_symmetry.verify_counterexample_trace(gpa, &m.env, &out.result);
        if (!ok) {
            out.result.deinit(gpa);
            m.env.reset_scratch();
            m.env.ctx.assert_failed = false;
            const fb_run: Run = .{
                .gpa = gpa,
                .io = io,
                .env = &m.env,
                .enabled = &m.enabled,
                .opts = opts,
            };
            var fb = try search(fb_run);
            fb.result.auto_sym_active = false;
            fb.result.auto_sym_fallback_reason = "runtime asymmetry detected during replay";
            return fb;
        }
    }
    out.result.auto_sym_active = true;
    out.result.auto_sym_blocks = setup.block_count;
    out.result.auto_sym_elems = setup.total_elems;
    return out;
}

fn run_simulate(
    gpa: Allocator,
    io: std.Io,
    m: *Model,
    opts: types.CheckOptions,
) OomError!Outcome {
    assert(opts.simulate);
    assert(m.env.frozen);
    var sim_opts: simulate.SimOptions = .{
        .seed = opts.sim_seed,
        .aril = opts.sim_aril,
        .max_depth = opts.sim_depth,
        .num_traces = opts.sim_num,
        .workers = opts.workers,
        .check_deadlock = opts.check_deadlock,
        .stats = opts.sim_stats,
        .trace_file = opts.sim_file,
        .diff_trace = opts.diff_trace,
    };
    var live_opts = opts;
    live_opts.workers = 1;
    const run: Run = .{
        .gpa = gpa,
        .io = io,
        .env = &m.env,
        .enabled = &m.enabled,
        .opts = live_opts,
    };
    var low: Lowered = undefined;
    var has_low = false;
    defer if (has_low and !opts.skip_teardown) low.deinit(gpa);
    var sim_ctx: SimLiveCtx = undefined;
    if (m.env.live_props.items.len > 0) {
        var pre: types.CheckResult = .{ .status = .ok };
        if (!try low.init_in_place(run, &pre, false)) {
            pre.simulated = true;
            return .{ .result = pre };
        }
        has_low = true;
        if (low.is_tautology()) {
            try set_failure(gpa, &pre, .tautology, "The temporal property is a tautology.", .{});
            pre.simulated = true;
            return .{ .result = pre };
        }
        sim_ctx = .{ .run = run, .low = &low };
        sim_opts.live_hook = .{ .ctx = &sim_ctx, .check_trace_fn = SimLiveCtx.check_trace };
    }
    var out = try simulate.run_general(gpa, io, &m.env, sim_opts);
    out.result.simulated = true;
    out.result.sim_traces = out.stats.traces_completed;
    out.result.sim_avg_depth = out.stats.avg_depth;
    out.result.sim_seed = out.stats.seed_used;
    return .{ .result = out.result };
}

const SimLiveCtx = struct {
    run: Run,
    low: *Lowered,

    fn check_trace(
        raw: *anyopaque,
        graph: *const types.CsrGraph,
        rows: []const ValueId,
        result: *types.CheckResult,
    ) simulate.Error!bool {
        const self: *SimLiveCtx = @ptrCast(@alignCast(raw));
        assert(result.status == .ok);
        assert(rows.len == @as(usize, self.run.env.var_count()) * graph.state_count);
        try check_rows(self.run, self.low, graph, rows, result);
        return result.status != .ok;
    }
};

test {
    _ = @import("pipeline_cache_fast_tests.zig");
}
