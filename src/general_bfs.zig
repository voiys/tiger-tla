//! Tier-2 breadth-first model checker over the general evaluator (`eval.ModelEnv`).
//!
//! Semantics follow TLC (and fasttlc's checker): initial states are counted as generated, a
//! state outside the CONSTRAINT is not stored but its invariants are still checked, invariants
//! are checked on every initial state and on every new successor in generation order, and a
//! violation reports the shortest trace (BFS parents) up to the offending state.
//!
//! Safety searches retain two levels of state values and replay the recorded shortest path.
//! Graph searches keep permanent rows for liveness. The search runs on one worker:
//! the evaluator and the value arenas are single-threaded, so `CheckOptions.workers` is accepted
//! but the search does not split across threads.
const std = @import("std");
const assert = std.debug.assert;
const disk_store = @import("disk_store.zig");
const dispatch_mod = @import("general_bfs_dispatch.zig");
const eval = @import("eval.zig");
const fpset_mod = @import("general_bfs_fpset.zig");
const live_obs_mod = @import("live_dom_obs.zig");
const packed_row = @import("packed_row.zig");
const types = @import("types.zig");
const value = @import("value.zig");
const ValueId = value.ValueId;
const ModelEnv = eval.ModelEnv;
const materialize_row_buf = dispatch_mod.materialize_row_buf;
const gb_checker = @import("general_bfs_checker.zig");
const gb_dsym = @import("general_bfs_dsym.zig");
const gb_pool = @import("general_bfs_pool.zig");

pub const DirectSym = gb_dsym.DirectSym;
pub const GeneralWorkerPool = gb_pool.GeneralWorkerPool;
pub const Checker = gb_checker.Checker;

pub const BfsError = fpset_mod.BfsError;

pub const TemporalHit = union(enum) {
    violated: struct {
        prop_name: []const u8,
        states: []u32,
        actions: []i32,
    },
    eval_error: struct { message: []const u8, fault: types.EvalFault },

    pub fn deinit(self: TemporalHit, gpa: std.mem.Allocator) void {
        switch (self) {
            .violated => |v| {
                assert(v.states.len > 0);
                assert(v.states.len == v.actions.len);
                gpa.free(v.prop_name);
                gpa.free(v.states);
                gpa.free(v.actions);
            },
            .eval_error => |e| gpa.free(e.message),
        }
    }
};

/// Packed or disk-backed state-row storage returned from `run_general_bfs_packed`.
pub const PackedGraph = struct {
    schema: packed_row.PackedSchema = .empty,
    leaves: packed_row.PackedLeafPool = .empty,
    store: packed_row.PackedRowStore = .empty,
    disk_rows: ?*disk_store.DiskRowStore = null,
    disk_gpa: ?std.mem.Allocator = null,

    pub const empty: PackedGraph = .{};

    pub fn has_packed(self: *const PackedGraph) bool {
        assert(!self.schema.active or self.schema.total_slots > 0);
        return self.schema.active;
    }

    pub fn has_disk(self: *const PackedGraph) bool {
        assert(self.disk_rows == null or self.disk_gpa != null);
        return self.disk_rows != null;
    }

    pub fn active(self: *const PackedGraph) bool {
        assert(!self.schema.active or self.disk_rows == null);
        return self.schema.active or self.disk_rows != null;
    }

    pub fn deinit(self: *PackedGraph, gpa: std.mem.Allocator) void {
        assert(!self.schema.active or self.schema.total_slots > 0);
        assert(!self.schema.active or self.disk_rows == null);
        if (self.disk_rows) |dr| {
            dr.deinit(gpa);
            gpa.destroy(dr);
        }
        self.store.deinit(gpa);
        self.leaves.deinit(gpa);
        self.schema.deinit(gpa);
        self.* = .empty;
    }

    pub inline fn read_row(
        self: *const PackedGraph,
        s: u32,
        buf: *[packed_row.max_flat_slots]packed_row.LeafId,
    ) []const packed_row.LeafId {
        assert(self.schema.active);
        return self.store.read_row(s, buf);
    }

    pub fn materialize_state(
        self: *const PackedGraph,
        pool: *value.ValuePool,
        s: u32,
        out: *[packed_row.max_vars]ValueId,
    ) value.Error![]const ValueId {
        assert(self.active());
        if (self.disk_rows) |dr| {
            assert(dr.n_vars <= packed_row.max_vars);
            dr.read_row_locked(self.disk_gpa.?, pool, s, out[0..dr.n_vars], null) catch |err| {
                return switch (err) {
                    error.OutOfMemory => error.OutOfMemory,
                    else => pool.fail(
                        "External state store read failed ({s}).",
                        .{@errorName(err)},
                    ),
                };
            };
            return out[0..dr.n_vars];
        }
        var buf: [packed_row.max_flat_slots]packed_row.LeafId = undefined;
        const slots = self.store.read_row(s, &buf);
        return materialize_row_buf(&self.schema, &self.leaves, null, pool, slots, out);
    }
};

pub const LevelView = struct {
    lvl: u32,
    lvl_start: u32,
    lvl_end: u32,
    state_count: u32,
    edge_count: usize,
    edge_deg: []const u32,
    edge_to: []const u32,
    edge_act: []const i32,
    lvl_edge_start: usize,
    all_rows: []const ValueId,
    packed_graph: ?*const PackedGraph,
    n: u32,
};

pub const LevelCommitOutcome = union(enum) {
    ok,
    fallback,
    hit: TemporalHit,
};

pub const TemporalHooks = struct {
    evidence: ?*@import("pipeline_live_enabled_opt.zig").Evidence = null,
    ctx: *anyopaque,
    /// Check a single unseen row without inserting it into the real temporal graph.
    replay_init_fn: ?*const fn (*anyopaque, []const ValueId) value.Error!void = null,
    on_init_fn: ?*const fn (
        ctx: *anyopaque,
        state_id: u32,
        row: []const ValueId,
        all_rows: []const ValueId,
        n: u32,
    ) BfsError!?TemporalHit = null,
    on_step_fn: ?*const fn (
        ctx: *anyopaque,
        src_id: u32,
        dst_id: u32,
        dst_row: []const ValueId,
        act: i32,
        all_rows: []const ValueId,
        n: u32,
    ) BfsError!?TemporalHit = null,
    on_init_done_fn: ?*const fn (hooks: *TemporalHooks) void = null,
    on_source_done_fn: ?*const fn (
        ctx: *anyopaque,
        src_id: u32,
        level_end: u32,
        state_count: u32,
    ) BfsError!?TemporalHit = null,
    on_level_commit_fn: ?*const fn (
        ctx: *anyopaque,
        view: LevelView,
    ) BfsError!LevelCommitOutcome = null,
    periodic_live_fn: ?*const fn (
        ctx: *anyopaque,
        graph: *const types.CsrGraph,
        all_rows: []const ValueId,
        result: *types.CheckResult,
    ) BfsError!bool = null,
    periodic_live_packed_fn: ?*const fn (
        ctx: *anyopaque,
        graph: *const types.CsrGraph,
        packed_graph: *const PackedGraph,
        result: *types.CheckResult,
    ) BfsError!bool = null,
};

pub const FpSet128 = fpset_mod.FpSet128;

pub const FpSet = FpSet128;

pub const sym_group_max: usize = 1 << 16;

pub const max_sym_elems: usize = 64;

/// Runs the general breadth-first search. Evaluation errors are reported in the result (status
/// `runtime_error` or `assertion`); only running out of memory is returned as an error.
/// With `graph`, the reachable state graph is also returned (in-model edges, in generation order).
pub fn run_general_bfs(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    opts: types.CheckOptions,
    graph: ?*types.CsrGraph,
) BfsError!types.CheckResult {
    assert(env.frozen);
    assert(opts.workers >= 1);
    return run_general_bfs_with_rows(gpa, env, opts, graph, null);
}

/// `run_general_bfs`, and with `out_rows` the stored state rows (`var_count` permanent values
/// per state, state `k` at `k * var_count`; the states of `graph`) are appended to it, so the
/// temporal check needs no second expansion.
pub fn run_general_bfs_with_rows(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    opts: types.CheckOptions,
    graph: ?*types.CsrGraph,
    out_rows: ?*std.ArrayList(ValueId),
) BfsError!types.CheckResult {
    return run_general_bfs_ext(gpa, env, opts, graph, out_rows, null);
}

pub fn run_general_bfs_ext(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    opts: types.CheckOptions,
    graph: ?*types.CsrGraph,
    out_rows: ?*std.ArrayList(ValueId),
    hooks: ?TemporalHooks,
) BfsError!types.CheckResult {
    return run_general_bfs_packed(gpa, env, opts, graph, out_rows, null, hooks);
}

pub fn run_general_bfs_packed(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    opts: types.CheckOptions,
    graph: ?*types.CsrGraph,
    out_rows: ?*std.ArrayList(ValueId),
    out_packed: ?*PackedGraph,
    hooks: ?TemporalHooks,
) BfsError!types.CheckResult {
    assert(env.frozen);
    assert(opts.workers >= 1);
    var dummy_cap = false;
    return run_general_bfs_impl(
        gpa,
        env,
        opts,
        graph,
        out_rows,
        out_packed,
        hooks,
        null,
        0,
        &dummy_cap,
        null,
    );
}

/// Runs general BFS with a live domain observer (used by native flying-start and `--tier compare`).
pub fn run_general_bfs_with_obs(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    opts: types.CheckOptions,
    graph: ?*types.CsrGraph,
    out_rows: ?*std.ArrayList(ValueId),
    live_obs: ?*live_obs_mod.LiveObs,
) BfsError!types.CheckResult {
    assert(env.frozen);
    assert(opts.workers >= 1);
    var dummy_cap = false;
    return run_general_bfs_impl(
        gpa,
        env,
        opts,
        graph,
        out_rows,
        null,
        null,
        null,
        0,
        &dummy_cap,
        live_obs,
    );
}

/// Runs a general BFS seeded from explicit promoted rows `seed_rows` instead of `Init`.
/// Stops early and sets `hit_cap_out.* = true` if `max_distinct_cap > 0` is exceeded.
pub fn run_general_bfs_seeds(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    opts: types.CheckOptions,
    graph: ?*types.CsrGraph,
    out_rows: ?*std.ArrayList(ValueId),
    out_packed: ?*PackedGraph,
    seed_rows: []const ValueId,
    max_distinct_cap: u32,
    hit_cap_out: *bool,
) BfsError!types.CheckResult {
    assert(env.frozen);
    assert(seed_rows.len > 0);
    return run_general_bfs_impl(
        gpa,
        env,
        opts,
        graph,
        out_rows,
        out_packed,
        null,
        seed_rows,
        max_distinct_cap,
        hit_cap_out,
        null,
    );
}

fn run_general_bfs_impl(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    opts: types.CheckOptions,
    graph: ?*types.CsrGraph,
    out_rows: ?*std.ArrayList(ValueId),
    out_packed: ?*PackedGraph,
    hooks: ?TemporalHooks,
    seed_rows: ?[]const ValueId,
    max_distinct_cap: u32,
    hit_cap_out: *bool,
    live_obs: ?*live_obs_mod.LiveObs,
) BfsError!types.CheckResult {
    assert(env.frozen);
    assert(opts.workers >= 1);
    if (out_rows) |rows| assert(rows.items.len == 0);
    if (out_packed) |pg| assert(!pg.active());
    hit_cap_out.* = false;
    const record = opts.record_graph or graph != null;
    const ck = try Checker.create(gpa, env, opts, record, record or out_rows != null, hooks);
    defer {
        ck.deinit();
        gpa.destroy(ck);
    }
    ck.allow_packed_record = out_packed != null;
    if (hooks) |h| ck.evidence = h.evidence;
    ck.seed_rows = seed_rows;
    ck.max_distinct_cap = if (max_distinct_cap > 0) max_distinct_cap else opts.max_states;
    ck.live_obs = live_obs;
    defer if (env.drivers.items.len == 0) env.reset_scratch();
    const f = try ck.run();
    if (ck.promoted_to_jit) {
        if (live_obs) |obs| {
            if (obs.promoted_result) |pr| {
                obs.promoted_result = null;
                return pr;
            }
        }
        return .{ .status = .ok };
    }
    hit_cap_out.* = ck.hit_distinct_cap;
    var r = try ck.result(f);
    errdefer r.deinit(gpa);
    r.used_bitpack = false;
    r.hit_state_limit = ck.hit_distinct_cap;
    r.cancelled = ck.cancelled;
    if (out_rows != null or graph != null or out_packed != null) {
        try extract_outputs(gpa, ck, graph, out_rows, out_packed);
    }
    assert(r.generated >= r.distinct or r.status != .ok);
    return r;
}

fn extract_outputs(
    gpa: std.mem.Allocator,
    ck: *Checker,
    graph: ?*types.CsrGraph,
    out_rows: ?*std.ArrayList(ValueId),
    out_packed: ?*PackedGraph,
) BfsError!void {
    assert(out_rows != null or graph != null or out_packed != null);
    const n_states = ck.count();
    ck.release_search_scratch();
    if (graph) |g| try ck.take_graph(n_states, g);
    if (ck.packed_active) {
        if (out_packed) |pg| try ck.take_packed_graph(n_states, pg);
    } else if (ck.disk_rows != null) {
        if (out_packed) |pg| {
            ck.take_disk_row_graph(n_states, pg);
        } else if (out_rows) |rows| {
            try ck.materialize_disk_rows_into(n_states, rows);
        }
    } else if (out_rows) |rows| {
        // Stored rows are promoted (permanent), so they outlive the scratch resets below.
        rows.* = ck.states;
        ck.states = .empty;
        assert(rows.items.len == @as(usize, n_states) * ck.n);
    }
    ck.total_distinct = 0;
    ck.init_distinct = 0;
    ck.head = 0;
    ck.states.clearAndFree(gpa);
    ck.packed_all.deinit(gpa);
    ck.parent.clearAndFree(gpa);
    ck.level.clearAndFree(gpa);
    ck.act.clearAndFree(gpa);
}

// ==================================================================== tests

test {
    _ = packed_row;
    _ = @import("general_bfs_tests_core.zig");
    _ = @import("general_bfs_tests_sym.zig");
    _ = @import("general_bfs_tests_symview.zig");
    _ = @import("general_bfs_tests_bsgs.zig");
    _ = @import("general_bfs_tests_parallel.zig");
    _ = @import("general_bfs_tests_packed_masks.zig");
    _ = @import("wave_p3e_tests.zig");
    _ = @import("general_bfs_tests_history.zig");
    _ = @import("general_bfs_tests_relaxed.zig");
    _ = @import("general_bfs_tests_ckpt.zig");
    _ = @import("general_bfs_tests_waves1.zig");
    _ = @import("general_bfs_tests_waves2.zig");
}
