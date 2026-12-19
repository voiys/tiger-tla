//! Random simulation: TLC's `-simulate` mode on the general evaluator (`eval.ModelEnv`).
//!
//! Instead of enumerating every reachable state, it generates random behaviours of bounded length
//! and checks each of them. One behaviour is generated the way TLC's `SimulationWorker` (and
//! everystate's simulator) does it: pick an admissible initial state at random; then repeatedly
//! pick an action at random, check every one of its successors (invariants, then action
//! properties), drop those outside the CONSTRAINT and ACTION_CONSTRAINT, and move to one of the
//! remaining ones at random. An action without admissible successors is replaced by the next one
//! (in a random stride that visits every action); when no action has one the behaviour ends there.
//!
//! As in everystate (and unlike TLC's simulator), a deadlock is a state without any successor, as
//! in exhaustive checking: a behaviour that only runs into the constraints just ends.
//!
//! The random choices come from a seeded splitmix64 generator identical to everystate's `Rng`, so
//! a run is reproduced by its seed (Java TLC's numbers are not reproduced). The evaluator computes
//! the successors of all actions in one call; only those of the actions tried are counted and
//! checked, so an evaluation error in an action that was never tried is still reported.
//!
//! Memory is O(depth) per behaviour: the current behaviour is a list of promoted rows and the
//! scratch arena is reset after every step. Promoted values are hash-consed, so the permanent
//! arena grows only with the distinct values the run meets. No function here recurses.
const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const eval = @import("eval.zig");
const intern = @import("intern.zig");
const simulate_fmt = @import("simulate_fmt.zig");
const types = @import("types.zig");
const value = @import("value.zig");

const ValueId = value.ValueId;
const ModelEnv = eval.ModelEnv;
const Pred = eval.Pred;
const invalid = intern.invalid_id;

pub const Error = error{OutOfMemory};

/// Behaviours generated when `num_traces` is 0 (everystate's bound for non-interactive runs).
pub const default_traces: u64 = 1000;
/// TLC's default for `-depth`.
pub const default_depth: u32 = 100;

pub const TraceLiveHook = struct {
    ctx: *anyopaque,
    check_trace_fn: *const fn (
        ctx: *anyopaque,
        graph: *const types.CsrGraph,
        rows: []const ValueId,
        result: *types.CheckResult,
    ) Error!bool,
};

pub const SimOptions = struct {
    seed: u64 = 0,
    aril: u64 = 0,
    /// Maximal number of steps of one behaviour (TLC's `-depth`); `maxInt(u32)`: unbounded.
    max_depth: u32 = default_depth,
    /// Number of behaviours to generate; 0: `default_traces`.
    num_traces: u64 = 0,
    /// Stop (status ok) once this many states were generated; 0: no bound.
    max_states: u64 = 0,
    check_deadlock: bool = true,
    /// The caller prints the simulation statistics (TLC's `-simulate stats`).
    stats: bool = false,
    /// TLC's `-simulate file=PREFIX`: every behaviour is written to `PREFIX_0_<n>` as a module.
    trace_file: ?[]const u8 = null,
    /// Per-trace temporal/liveness checker hook (K5).
    live_hook: ?TraceLiveHook = null,
    /// Print only changed variables after State 1 in counterexample traces.
    diff_trace: bool = false,
};

pub const SimStats = struct {
    /// Behaviours that ended without an error.
    traces_completed: u64 = 0,
    /// States generated: the initial states plus every successor of the actions tried.
    states_generated: u64 = 0,
    /// Number of states of the longest behaviour (the failing one included).
    max_depth_reached: u32 = 0,
    /// Mean number of states of the completed behaviours (rounded down).
    avg_depth: u32 = 0,
    seed_used: u64 = 0,
};

pub const SimOutcome = struct {
    result: types.CheckResult,
    stats: SimStats,

    pub fn deinit(self: *SimOutcome, gpa: std.mem.Allocator) void {
        assert(self.result.depth == self.stats.max_depth_reached);
        assert(self.result.generated == self.stats.states_generated);
        self.result.deinit(gpa);
        self.* = undefined;
    }
};

/// splitmix64, seeded as everystate's `Rng::new(seed, aril)`.
pub const Rng = struct {
    state: u64,

    pub fn init(seed: u64, aril: u64) Rng {
        const mixed = std.math.rotl(u64, aril *% 0xD6E8_FEB8_6659_FD93, 29);
        var r: Rng = .{ .state = seed ^ mixed };
        _ = r.next();
        assert(aril != 0 or mixed == 0);
        assert(r.state == (seed ^ mixed) +% 0x9E37_79B9_7F4A_7C15);
        return r;
    }

    pub fn next(self: *Rng) u64 {
        const before = self.state;
        self.state +%= 0x9E37_79B9_7F4A_7C15;
        assert(self.state != before);
        assert(self.state -% before == 0x9E37_79B9_7F4A_7C15);
        var z = self.state;
        z = (z ^ (z >> 30)) *% 0xBF58_476D_1CE4_E5B9;
        z = (z ^ (z >> 27)) *% 0x94D0_49BB_1331_11EB;
        return z ^ (z >> 31);
    }

    /// A number in `0..n` (`n > 0`).
    pub fn below(self: *Rng, n: usize) usize {
        assert(n > 0);
        const wide: u128 = @as(u128, self.next()) * n;
        const r: usize = @intCast(wide >> 64);
        assert(r < n);
        return r;
    }
};

/// Strides for trying the other actions when the chosen one has no successor (everystate's).
const primes = [_]usize{
    2,  3,  5,  7,  11, 13, 17, 19, 23, 29, 31, 37,
    41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89,
};

/// Runs the simulation. Evaluation errors and violations are reported in the result; only running
/// out of memory is returned as an error. `io` is used only to write `trace_file` modules.
pub fn run_general(
    gpa: std.mem.Allocator,
    io: std.Io,
    env: *ModelEnv,
    opts: SimOptions,
) Error!SimOutcome {
    assert(env.frozen);
    assert(opts.max_depth >= 1);
    var sim = Sim.init(gpa, io, env, opts);
    defer sim.deinit();
    var result = try sim.run();
    errdefer result.deinit(gpa);
    if (env.drivers.items.len == 0) env.reset_scratch();
    const stats = sim.final_stats();
    result.generated = stats.states_generated;
    result.depth = stats.max_depth_reached;
    assert(result.distinct == 0);
    return .{ .result = result, .stats = stats };
}

/// What one step of a behaviour did.
const Step = union(enum) {
    /// moved to a successor (appended to the behaviour)
    moved,
    /// no action has an admissible successor and that is not a deadlock
    ended,
    /// the behaviour hit an error; the result is final
    failed: types.CheckResult,
};

/// The result for the first false (exit 10) or failing ASSUME of the frozen `env`, or null when
/// all of them hold. Shared by every engine front end that checks ASSUMEs up front.
pub fn check_assumptions_failure(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
) Error!?types.CheckResult {
    assert(env.frozen);
    assert(env.frames.items.len == 0);
    const got = env.check_assumptions() catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        const msg = try std.fmt.allocPrint(
            gpa,
            "Evaluating the assumptions failed.\n{s}",
            .{env.error_text()},
        );
        return .{ .status = .assumption, .message = msg };
    };
    const fa = got orelse return null;
    var at: std.ArrayList(u8) = .empty;
    defer at.deinit(gpa);
    env.loc_text(fa.node, &at) catch return error.OutOfMemory;
    if (!fa.errored) {
        const msg = try std.fmt.allocPrint(gpa, "Assumption {s} is false.", .{at.items});
        return .{ .status = .assumption, .message = msg };
    }
    const status: types.CheckStatus = if (env.ctx.assert_failed) .assertion else .assumption;
    const msg = try std.fmt.allocPrint(
        gpa,
        "Evaluating assumption {s} failed.\n{s}",
        .{ at.items, env.error_text() },
    );
    return .{ .status = status, .message = msg };
}

/// Evaluates every `POSTCONDITION` of the frozen `env`; a result means one failed. Shared by the
/// simulator and the BFS checker.
pub fn check_postconditions(gpa: std.mem.Allocator, env: *ModelEnv) Error!?types.CheckResult {
    assert(env.pool.consistent());
    assert(env.postconditions.items.len < std.math.maxInt(u32));
    for (env.postconditions.items) |p| {
        const ok = env.eval_pred(p, null, null) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            const status: types.CheckStatus = if (env.ctx.assert_failed)
                .assertion
            else
                .assumption;
            const msg = try std.fmt.allocPrint(
                gpa,
                "Evaluating postcondition {s} failed.\n{s}",
                .{ env.name_text(p.name), env.error_text() },
            );
            return .{ .status = status, .message = msg };
        };
        if (!ok) {
            const msg = try std.fmt.allocPrint(
                gpa,
                "Postcondition {s} is false.",
                .{env.name_text(p.name)},
            );
            return .{ .status = .assumption, .message = msg };
        }
    }
    return null;
}

const Sim = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    env: *ModelEnv,
    opts: SimOptions,
    rng: Rng,
    n: u32,
    generated: u64 = 0,
    completed: u64 = 0,
    depth_sum: u64 = 0,
    longest: u32 = 0,
    /// admissible initial states (promoted rows)
    starts: std.ArrayList(ValueId) = .empty,
    /// the current behaviour: promoted rows and the action into each state (-1: initial)
    trace: std.ArrayList(ValueId) = .empty,
    trace_act: std.ArrayList(i32) = .empty,
    /// successors of the current state (scratch) and their actions
    rows: std.ArrayList(ValueId) = .empty,
    acts: std.ArrayList(u32) = .empty,
    /// indices into `acts` of the admissible successors of the action tried
    keep: std.ArrayList(u32) = .empty,
    distinct_fps: std.AutoHashMapUnmanaged(u64, void) = .empty,
    distinct_vals: std.AutoHashMapUnmanaged(u64, void) = .empty,
    retries: u64 = 0,
    welford_mean: f64 = 0.0,
    welford_m2: f64 = 0.0,
    action_names: std.ArrayList([]const u8) = .empty,
    behavior_actions: std.ArrayList(i64) = .empty,
    total_actions: std.ArrayList(i64) = .empty,

    fn init(gpa: std.mem.Allocator, io: std.Io, env: *ModelEnv, opts: SimOptions) Sim {
        assert(env.frozen);
        assert(env.var_count() <= std.math.maxInt(u16));
        var rng = Rng.init(opts.seed, opts.aril);
        // RandomElement and friends follow the seed too (everystate seeds them the same way).
        env.ctx.rng = rng.next() | 1;
        env.ctx.config.mode = "simulate";
        env.ctx.config.seed = @bitCast(opts.seed);
        env.ctx.config.deadlock = opts.check_deadlock and env.check_deadlock;
        env.ctx.stats.sim_mode = true;
        env.ctx.stats.worker = 0;
        const n = env.var_count();
        return .{ .gpa = gpa, .io = io, .env = env, .opts = opts, .rng = rng, .n = n };
    }

    fn deinit(self: *Sim) void {
        assert(self.trace.items.len == self.trace_act.items.len * self.n);
        assert(self.starts.items.len % @max(self.n, 1) == 0);
        inline for (.{ &self.starts, &self.trace, &self.rows }) |list| list.deinit(self.gpa);
        self.trace_act.deinit(self.gpa);
        self.acts.deinit(self.gpa);
        self.keep.deinit(self.gpa);
        self.distinct_fps.deinit(self.gpa);
        self.distinct_vals.deinit(self.gpa);
        self.action_names.deinit(self.gpa);
        self.behavior_actions.deinit(self.gpa);
        self.total_actions.deinit(self.gpa);
        self.env.ctx.stats.sim_mode = false;
        self.env.ctx.stats.action_names = &.{};
        self.env.ctx.stats.behavior_actions = &.{};
        self.env.ctx.stats.total_actions = &.{};
        self.env.ctx.config.mode = "bfs";
    }

    fn final_stats(self: *const Sim) SimStats {
        assert(self.completed == 0 or self.longest >= 1);
        assert(self.depth_sum >= self.completed or self.n == 0);
        const avg: u64 = if (self.completed == 0) 0 else self.depth_sum / self.completed;
        return .{
            .traces_completed = self.completed,
            .states_generated = self.generated,
            .max_depth_reached = self.longest,
            .avg_depth = @intCast(@min(avg, std.math.maxInt(u32))),
            .seed_used = self.opts.seed,
        };
    }

    fn trace_len(self: *const Sim) u32 {
        assert(self.trace.items.len == self.trace_act.items.len * self.n);
        assert(self.trace_act.items.len <= std.math.maxInt(u32));
        return @intCast(self.trace_act.items.len);
    }

    fn trace_row(self: *const Sim, k: usize) []const ValueId {
        assert(k < self.trace_act.items.len);
        assert(self.trace.items.len == self.trace_act.items.len * self.n);
        return self.trace.items[k * self.n .. (k + 1) * self.n];
    }

    fn budget_left(self: *const Sim) bool {
        assert(self.env.frozen);
        assert(self.opts.max_depth >= 1);
        if (self.env.ctx.stop_requested) return false;
        return self.opts.max_states == 0 or self.generated < self.opts.max_states;
    }

    fn run(self: *Sim) Error!types.CheckResult {
        assert(self.trace_len() == 0);
        assert(self.generated == 0);
        if (try check_assumptions_failure(self.gpa, self.env)) |r| return r;
        if (self.env.init_preds.items.len == 0) return .{ .status = .ok };
        if (self.n == 0) return self.plain_failure(
            .runtime_error,
            "Simulation needs a specification with at least one variable.",
        );
        try self.init_action_stats();
        if (try self.initial()) |r| return r;
        if (self.env.actions.items.len == 0) return self.plain_failure(
            .runtime_error,
            "No next state actions defined to generate successor states from.",
        );
        const limit = if (self.opts.num_traces == 0) std.math.maxInt(u64) else self.opts.num_traces;
        var traces: u64 = 0;
        while (traces < limit and self.budget_left()) : (traces += 1) {
            if (try self.behaviour(traces)) |r| return r;
        }
        assert(traces <= limit);
        self.sync_sim_stats();
        if (try check_postconditions(self.gpa, self.env)) |r| return r;
        return .{ .status = .ok };
    }

    fn init_action_stats(self: *Sim) Error!void {
        assert(self.env.frozen);
        assert(self.action_names.items.len == 0);
        const nact = self.env.actions.items.len;
        try self.action_names.ensureTotalCapacity(self.gpa, nact);
        try self.behavior_actions.appendNTimes(self.gpa, 0, nact);
        try self.total_actions.appendNTimes(self.gpa, 0, nact);
        for (self.env.actions.items) |a| {
            self.action_names.appendAssumeCapacity(self.env.name_text(a.name));
        }
        self.sync_sim_stats();
    }

    fn record_distinct_state(self: *Sim, row: []const ValueId) Error!void {
        assert(row.len == self.n);
        assert(self.env.frozen);
        var state_h: u64 = 0x9E37_79B9_7F4A_7C15;
        for (row) |v| {
            const fp = (self.env.pool.value_fp(v) catch return).fold64();
            state_h = std.hash.Wyhash.hash(state_h, std.mem.asBytes(&fp));
            _ = try self.distinct_vals.getOrPut(self.gpa, fp);
        }
        _ = try self.distinct_fps.getOrPut(self.gpa, state_h);
    }

    fn sync_sim_stats(self: *Sim) void {
        assert(self.behavior_actions.items.len == self.action_names.items.len);
        assert(self.total_actions.items.len == self.action_names.items.len);
        const st = &self.env.ctx.stats;
        st.sim_mode = true;
        st.traces = @intCast(@min(self.completed, std.math.maxInt(i64)));
        st.generated = @intCast(@min(self.generated, std.math.maxInt(i64)));
        st.diameter = self.longest;
        st.distinct = @intCast(self.distinct_fps.count());
        st.distinct_values = @intCast(self.distinct_vals.count());
        st.retries = @intCast(@min(self.retries, std.math.maxInt(i64)));
        st.level_mean = @intFromFloat(@round(self.welford_mean));
        const denom: f64 = @floatFromInt(self.completed + 1);
        st.level_variance = @intFromFloat(@round(self.welford_m2 / denom));
        st.action_names = self.action_names.items;
        st.behavior_actions = self.behavior_actions.items;
        st.total_actions = self.total_actions.items;
    }

    /// One behaviour (number `number`, from 0); a result means it hit an error.
    fn behaviour(self: *Sim, number: u64) Error!?types.CheckResult {
        assert(self.starts.items.len >= self.n);
        assert(number < std.math.maxInt(u64));
        self.trace.clearRetainingCapacity();
        self.trace_act.clearRetainingCapacity();
        const count = self.starts.items.len / self.n;
        const pick = self.rng.below(count);
        const start = self.starts.items[pick * self.n .. (pick + 1) * self.n];
        try self.trace.ensureUnusedCapacity(self.gpa, self.n);
        try self.trace_act.ensureUnusedCapacity(self.gpa, 1);
        self.trace.appendSliceAssumeCapacity(start);
        self.trace_act.appendAssumeCapacity(-1);
        @memset(self.behavior_actions.items, 0);
        self.env.ctx.stats.behavior_id = @intCast(@min(number + 1, std.math.maxInt(i64)));
        try self.record_distinct_state(start);
        self.sync_sim_stats();
        self.longest = @max(self.longest, 1);
        var steps: u32 = 0;
        while (steps < self.opts.max_depth and self.budget_left()) : (steps += 1) {
            self.env.ctx.stats.level = self.trace_len();
            const st = try self.step();
            self.env.reset_scratch();
            switch (st) {
                .moved => self.longest = @max(self.longest, self.trace_len()),
                .ended => break,
                .failed => |r| return r,
            }
        }
        if (self.opts.live_hook) |hook| {
            if (try self.check_trace_liveness(hook)) |r| return r;
        }
        if (self.opts.trace_file) |prefix| {
            if (try self.write_trace(prefix, number)) |r| return r;
        }
        self.completed += 1;
        const tl: f64 = @floatFromInt(@min(self.trace_len(), self.opts.max_depth));
        const delta = tl - self.welford_mean;
        self.welford_mean += delta / @as(f64, @floatFromInt(self.completed));
        self.welford_m2 += delta * (tl - self.welford_mean);
        self.depth_sum += @min(self.trace_len(), @as(u64, self.opts.max_depth) + 1);
        self.sync_sim_stats();
        return null;
    }

    /// Builds a CSR graph of the current simulated trace (collapsing revisited states into a
    /// back-edge cycle) and checks temporal properties via `hook` (K5).
    fn check_trace_liveness(self: *Sim, hook: TraceLiveHook) Error!?types.CheckResult {
        const len = self.trace_len();
        assert(len >= 1);
        var uniq_rows: std.ArrayList(ValueId) = .empty;
        defer uniq_rows.deinit(self.gpa);
        var ids: std.ArrayList(u32) = .empty;
        defer ids.deinit(self.gpa);
        var parent: std.ArrayList(u32) = .empty;
        defer parent.deinit(self.gpa);
        var level: std.ArrayList(u32) = .empty;
        defer level.deinit(self.gpa);
        var in_act: std.ArrayList(i32) = .empty;
        defer in_act.deinit(self.gpa);
        var ucount: u32 = 0;
        var k: u32 = 0;
        while (k < len) : (k += 1) {
            const r = self.trace_row(k);
            var found: ?u32 = null;
            var j: u32 = 0;
            while (j < ucount) : (j += 1) {
                const ur = uniq_rows.items[@as(usize, j) * self.n ..][0..self.n];
                if (try self.same_row(ur, r)) {
                    found = j;
                    break;
                }
            }
            if (found) |id| {
                try ids.append(self.gpa, id);
            } else {
                try uniq_rows.appendSlice(self.gpa, r);
                try parent.append(self.gpa, if (k == 0) invalid else ids.items[k - 1]);
                try level.append(self.gpa, k + 1);
                try in_act.append(self.gpa, self.trace_act.items[k]);
                try ids.append(self.gpa, ucount);
                ucount += 1;
            }
        }
        var graph = try self.build_trace_csr(
            ucount,
            ids.items,
            parent.items,
            level.items,
            in_act.items,
        );
        defer graph.deinit(self.gpa);
        var res: types.CheckResult = .{ .status = .ok };
        errdefer res.deinit(self.gpa);
        if (try hook.check_trace_fn(hook.ctx, &graph, uniq_rows.items, &res)) return res;
        res.deinit(self.gpa);
        return null;
    }

    fn build_trace_csr(
        self: *Sim,
        ucount: u32,
        ids: []const u32,
        parent: []const u32,
        level: []const u32,
        in_act: []const i32,
    ) Error!types.CsrGraph {
        assert(ucount >= 1);
        assert(ids.len >= 1);
        const offsets = try self.gpa.alloc(u32, @as(usize, ucount) + 1);
        errdefer self.gpa.free(offsets);
        @memset(offsets, 0);
        for (0..ids.len - 1) |i| offsets[ids[i] + 1] += 1;
        var s: u32 = 0;
        while (s < ucount) : (s += 1) offsets[s + 1] += offsets[s];
        const ecount = offsets[ucount];
        const edges = try self.gpa.alloc(u32, ecount);
        errdefer self.gpa.free(edges);
        const edge_acts = try self.gpa.alloc(i32, ecount);
        errdefer self.gpa.free(edge_acts);
        const cursor = try self.gpa.dupe(u32, offsets[0..ucount]);
        defer self.gpa.free(cursor);
        for (0..ids.len - 1) |i| {
            const from = ids[i];
            const pos = cursor[from];
            cursor[from] += 1;
            edges[pos] = ids[i + 1];
            edge_acts[pos] = self.trace_act.items[i + 1];
        }
        const inits = try self.gpa.alloc(u32, 1);
        errdefer self.gpa.free(inits);
        inits[0] = ids[0];
        const p_out = try self.gpa.dupe(u32, parent);
        errdefer self.gpa.free(p_out);
        const l_out = try self.gpa.dupe(u32, level);
        errdefer self.gpa.free(l_out);
        const a_out = try self.gpa.dupe(i32, in_act);
        return .{
            .state_count = ucount,
            .init_indices = inits,
            .offsets = offsets,
            .edges = edges,
            .edge_acts = edge_acts,
            .parent = p_out,
            .level = l_out,
            .in_act = a_out,
        };
    }

    // ---------------------------------------------------------------- initial states

    /// Generates the initial states, checks them, keeps the admissible ones in `starts`.
    fn initial(self: *Sim) Error!?types.CheckResult {
        assert(self.starts.items.len == 0);
        self.rows.clearRetainingCapacity();
        self.env.ctx.stats.level = 1;
        self.env.eval_init(&self.rows) catch |err| return try self.eval_failure(err, "", null);
        const n = self.n;
        assert(n > 0);
        assert(self.rows.items.len % n == 0);
        const total = self.rows.items.len / n;
        var k: usize = 0;
        while (k < total) : (k += 1) {
            if (self.env.ctx.stop_requested) break;
            const r = self.rows.items[k * n .. (k + 1) * n];
            self.generated += 1;
            self.sync_sim_stats();
            if (try self.initial_one(r)) |f| return f;
        }
        self.env.reset_scratch();
        self.longest = @intFromBool(total > 0);
        if (self.generated == 0) return try self.plain_failure(
            .runtime_error,
            "There is no state satisfying the initial state predicate.",
        );
        if (self.starts.items.len == 0) return try self.plain_failure(
            .runtime_error,
            "There is no state satisfying the initial state predicate and the " ++
                "state-constraint(s).",
        );
        return null;
    }

    fn initial_one(self: *Sim, r: []const ValueId) Error!?types.CheckResult {
        assert(r.len == self.n);
        assert(self.trace_len() == 0);
        const env = self.env;
        var which: usize = 0;
        const bad = first_false(env, env.invariants.items, r, null, &which) catch |err| {
            return try self.invariant_error(err, env.invariants.items[which], r, -1);
        };
        if (bad) return try self.violation(.invariant, env.invariants.items[which], r, -1);
        const bad_p = first_false(env, env.implied_inits.items, r, null, &which) catch |err| {
            const what = "Evaluating a property failed.\n";
            return try self.eval_failure(err, what, .{ .row = r, .act = -1 });
        };
        if (bad_p) return try self.violation(.property, env.implied_inits.items[which], r, -1);
        const in_model = all_hold(env, env.constraints.items, r, null) catch |err| {
            return try self.eval_failure(err, "", .{ .row = r, .act = -1 });
        };
        if (!in_model) return null;
        const before = self.starts.items.len;
        errdefer self.starts.shrinkRetainingCapacity(before);
        try self.starts.ensureUnusedCapacity(self.gpa, r.len);
        for (r) |v| {
            const p = env.pool.promote(v) catch |err| {
                self.starts.shrinkRetainingCapacity(before);
                return try self.eval_failure(err, "", .{ .row = r, .act = -1 });
            };
            self.starts.appendAssumeCapacity(p);
        }
        return null;
    }

    // ---------------------------------------------------------------- one step

    /// Picks a random action (then the others in a random stride) and moves to a random
    /// admissible successor of the last state of the behaviour.
    fn step(self: *Sim) Error!Step {
        assert(self.trace_len() >= 1);
        const nact = self.env.actions.items.len;
        assert(nact >= 1);
        const s = self.trace_row(self.trace_len() - 1);
        self.rows.clearRetainingCapacity();
        self.acts.clearRetainingCapacity();
        self.env.eval_next(s, &self.rows, &self.acts) catch |err| {
            return .{ .failed = try self.eval_failure(err, "", null) };
        };
        var index = self.rng.below(nact);
        const stride = self.pick_stride(nact);
        var has_successor = false;
        var tried: usize = 0;
        while (tried < nact) : (tried += 1) {
            self.keep.clearRetainingCapacity();
            const failed = try self.try_action(s, @intCast(index), &has_successor);
            if (failed) |r| return .{ .failed = r };
            if (self.keep.items.len > 0) {
                const k = self.keep.items[self.rng.below(self.keep.items.len)];
                const t = self.rows.items[k * self.n .. (k + 1) * self.n];
                if (index < self.behavior_actions.items.len) {
                    self.behavior_actions.items[index] += 1;
                    self.total_actions.items[index] += 1;
                }
                try self.record_distinct_state(t);
                self.sync_sim_stats();
                return try self.advance(t, @intCast(index));
            }
            self.retries += 1;
            index = (index + stride) % nact;
        }
        const deadlock = self.opts.check_deadlock and self.env.check_deadlock;
        if (deadlock and !has_successor) {
            const msg = "Deadlock reached.";
            return .{ .failed = try self.trace_failure(.deadlock, null, msg, null) };
        }
        return .ended;
    }

    /// A prime stride that does not divide the number of actions (so it visits every action).
    fn pick_stride(self: *Sim, nact: usize) usize {
        assert(nact >= 1);
        var pi = self.rng.below(primes.len);
        var stride: usize = 1;
        var k: usize = 0;
        while (k < primes.len) : (k += 1) {
            if (nact % primes[pi] != 0) {
                stride = primes[pi];
                break;
            }
            pi = (pi + 1) % primes.len;
        }
        assert(stride == 1 or nact % stride != 0);
        return stride;
    }

    /// Checks every successor by action `ai`; the admissible ones go to `keep`.
    fn try_action(
        self: *Sim,
        s: []const ValueId,
        ai: u32,
        has_successor: *bool,
    ) Error!?types.CheckResult {
        assert(s.len == self.n);
        assert(ai < self.env.actions.items.len);
        const env = self.env;
        for (self.acts.items, 0..) |a, k| {
            if (a != ai) continue;
            has_successor.* = true;
            const t = self.rows.items[k * self.n .. (k + 1) * self.n];
            self.generated += 1;
            env.ctx.stats.generated = @intCast(@min(self.generated, std.math.maxInt(i64)));
            if (try self.check_successor(s, t, @intCast(ai))) |r| return r;
            const ok = self.admissible(s, t) catch |err| {
                return try self.eval_failure(err, "", .{ .row = t, .act = @intCast(ai) });
            };
            if (ok) try self.keep.append(self.gpa, @intCast(k));
        }
        assert(self.keep.items.len <= self.acts.items.len);
        return null;
    }

    /// Invariants on successor `t`, then the action properties on the step `s -> t`.
    fn check_successor(
        self: *Sim,
        s: []const ValueId,
        t: []const ValueId,
        ai: i32,
    ) Error!?types.CheckResult {
        assert(s.len == self.n);
        assert(t.len == self.n);
        assert(ai >= 0);
        const env = self.env;
        var which: usize = 0;
        env.ctx.stats.level = self.trace_len() + 1;
        const bad = first_false(env, env.invariants.items, t, null, &which) catch |err| {
            return try self.invariant_error(err, env.invariants.items[which], t, ai);
        };
        if (bad) return try self.violation(.invariant, env.invariants.items[which], t, ai);
        env.ctx.stats.level = self.trace_len();
        const acts = env.implied_actions.items;
        const bad_a = first_false(env, acts, s, t, &which) catch |err| {
            const what = "Evaluating an action property failed.\n";
            return try self.eval_failure(err, what, .{ .row = t, .act = ai });
        };
        if (bad_a) return try self.violation(.action_property, acts[which], t, ai);
        return null;
    }

    fn admissible(self: *Sim, s: []const ValueId, t: []const ValueId) value.Error!bool {
        assert(s.len == self.n);
        assert(t.len == self.n);
        const env = self.env;
        if (!try all_hold(env, env.constraints.items, t, null)) return false;
        return all_hold(env, env.action_constraints.items, s, t);
    }

    /// Appends successor `t` (by action `ai`) to the behaviour.
    fn advance(self: *Sim, t: []const ValueId, ai: u32) Error!Step {
        assert(t.len == self.n);
        assert(ai < self.env.actions.items.len);
        const before = self.trace.items.len;
        errdefer self.trace.shrinkRetainingCapacity(before);
        try self.trace.ensureUnusedCapacity(self.gpa, t.len);
        try self.trace_act.ensureUnusedCapacity(self.gpa, 1);
        for (t) |v| {
            const p = self.env.pool.promote(v) catch |err| {
                self.trace.shrinkRetainingCapacity(before);
                const at: Extra = .{ .row = t, .act = @intCast(ai) };
                return .{ .failed = try self.eval_failure(err, "", at) };
            };
            self.trace.appendAssumeCapacity(p);
        }
        self.trace_act.appendAssumeCapacity(@intCast(ai));
        assert(self.trace.items.len == before + self.n);
        return .moved;
    }

    // ---------------------------------------------------------------- results

    /// A state after the behaviour that the failure is about (not stored in `trace`).
    const Extra = struct { row: []const ValueId, act: i32 };

    fn plain_failure(
        self: *Sim,
        status: types.CheckStatus,
        msg: []const u8,
    ) Error!types.CheckResult {
        assert(status != .ok);
        assert(msg.len > 0);
        return .{ .status = status, .message = try self.gpa.dupe(u8, msg) };
    }

    fn violation(
        self: *Sim,
        status: types.CheckStatus,
        p: Pred,
        r: []const ValueId,
        act: i32,
    ) Error!types.CheckResult {
        assert(p.node != invalid);
        assert(r.len == self.n);
        const what: []const u8 = switch (status) {
            .invariant => "Invariant",
            .action_property => "Action property",
            else => "Property",
        };
        const pname = self.env.name_text(p.name);
        const msg = try std.fmt.allocPrint(self.gpa, "{s} {s} is violated.", .{ what, pname });
        defer self.gpa.free(msg);
        return self.trace_failure(status, pname, msg, .{ .row = r, .act = act });
    }

    fn invariant_error(
        self: *Sim,
        err: value.Error,
        p: Pred,
        r: []const ValueId,
        act: i32,
    ) Error!types.CheckResult {
        assert(p.node != invalid);
        if (err == error.OutOfMemory) return error.OutOfMemory;
        const prefix = try std.fmt.allocPrint(
            self.gpa,
            "Evaluating invariant {s} failed.\n",
            .{self.env.name_text(p.name)},
        );
        defer self.gpa.free(prefix);
        var res = try self.eval_failure(err, prefix, .{ .row = r, .act = act });
        if (res.status == .runtime_error) {
            res.eval_code = types.eval_code_invariant;
            res.eval_nested = true;
        }
        assert(res.status != .ok);
        return res;
    }

    /// A failure for an evaluation error (TLC's Assert reports as an assertion failure).
    fn eval_failure(self: *Sim, err: value.Error, pfx: []const u8, ex: ?Extra) !types.CheckResult {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        const msg = try eval_error_msg(self.gpa, self.env, pfx);
        defer self.gpa.free(msg);
        assert(msg.len >= pfx.len);
        return self.trace_failure(.runtime_error, null, msg, ex);
    }

    /// A result with the current behaviour (plus `extra`) as its trace.
    fn trace_failure(
        self: *Sim,
        status: types.CheckStatus,
        name: ?[]const u8,
        msg: []const u8,
        extra: ?Extra,
    ) Error!types.CheckResult {
        assert(status != .ok);
        assert(msg.len > 0);
        const states = self.trace_len() + @intFromBool(extra != null);
        self.longest = @max(self.longest, states);
        const owned_msg = try self.gpa.dupe(u8, msg);
        errdefer self.gpa.free(owned_msg);
        const owned_name: ?[]const u8 = if (name) |nm| try self.gpa.dupe(u8, nm) else null;
        errdefer if (owned_name) |nm| self.gpa.free(nm);
        const text: ?[]const u8 = if (states == 0) null else try self.trace_text(extra);
        return .{
            .status = status,
            .violated_name = owned_name,
            .message = owned_msg,
            .trace_text = text,
        };
    }

    /// The behaviour as TLC prints it; finite stuttering (a step that changes nothing) is left
    /// out, as everystate's simulator does.
    fn trace_text(self: *Sim, extra: ?Extra) Error![]const u8 {
        assert(self.trace_len() + @intFromBool(extra != null) >= 1);
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(self.gpa);
        var prev: ?[]const ValueId = null;
        var num: usize = 0;
        const total = self.trace_len() + @intFromBool(extra != null);
        var k: usize = 0;
        while (k < total) : (k += 1) {
            const is_extra = k == self.trace_len();
            const r = if (is_extra) extra.?.row else self.trace_row(k);
            const act = if (is_extra) extra.?.act else self.trace_act.items[k];
            if (prev) |p| if (try self.same_row(p, r)) continue;
            const nxt: ?[]const ValueId = if (k + 1 < self.trace_len())
                self.trace_row(k + 1)
            else if (k + 1 == self.trace_len() and extra != null) extra.?.row else null;
            num += 1;
            if (num == 1) self.env.ce_clear();
            try self.env.ce_push(act, r);
            const diff_prev: ?[]const ValueId = if (self.opts.diff_trace) prev else null;
            try write_state_diff(self.gpa, self.env, &out, num, act, r, nxt, diff_prev);
            prev = r;
        }
        assert(num >= 1);
        return out.toOwnedSlice(self.gpa);
    }

    fn same_row(self: *Sim, a: []const ValueId, b: []const ValueId) Error!bool {
        assert(a.len == self.n);
        assert(b.len == self.n);
        for (a, b) |x, y| {
            const eq = self.env.pool.value_eq(x, y) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return false,
            };
            if (!eq) return false;
        }
        return true;
    }

    // ---------------------------------------------------------------- trace files

    /// `file=PREFIX`: the behaviour as a TLA+ module `PREFIX_0_<number>`, in TLC's layout.
    fn write_trace(self: *Sim, prefix: []const u8, number: u64) Error!?types.CheckResult {
        assert(prefix.len > 0);
        assert(self.trace_len() >= 1);
        const file = try std.fmt.allocPrint(self.gpa, "{s}_0_{d}", .{ prefix, number });
        defer self.gpa.free(file);
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(self.gpa);
        const base = std.fs.path.basename(file);
        try out.print(self.gpa, "---------------- MODULE {s} -----------------\n", .{base});
        var k: usize = 0;
        while (k < self.trace_len()) : (k += 1) {
            try out.appendSlice(self.gpa, "\\* ");
            try write_label(self.gpa, self.env, &out, self.trace_act.items[k]);
            try out.print(self.gpa, "\nSTATE_{d} == \n", .{k + 1});
            try write_vars(self.gpa, self.env, &out, self.trace_row(k), null);
            try out.append(self.gpa, '\n');
        }
        try out.appendSlice(self.gpa, "=================================================\n");
        if (comptime builtin.target.os.tag == .freestanding) {
            return .{
                .status = .runtime_error,
                .message = try self.gpa.dupe(u8, "Trace files are unavailable on freestanding."),
            };
        }
        std.Io.Dir.cwd().writeFile(self.io, .{ .sub_path = file, .data = out.items }) catch |e| {
            if (e == error.OutOfMemory) return error.OutOfMemory;
            const msg = try std.fmt.allocPrint(
                self.gpa,
                "Failed to write the trace file {s}: {s}",
                .{ file, @errorName(e) },
            );
            return .{ .status = .runtime_error, .message = msg };
        };
        return null;
    }
};

// ==================================================================== shared helpers

/// Formats an evaluation error with `pfx` and source location (if known).
pub fn eval_error_msg(gpa: std.mem.Allocator, env: *const ModelEnv, pfx: []const u8) Error![]u8 {
    assert(pfx.len < std.math.maxInt(u32));
    assert(env.frozen);
    var msg: std.ArrayList(u8) = .empty;
    errdefer msg.deinit(gpa);
    try msg.appendSlice(gpa, pfx);
    try msg.appendSlice(gpa, env.error_text());
    if (env.err_node != invalid) {
        try msg.appendSlice(gpa, "\n(evaluating the expression at ");
        env.loc_text(env.err_node, &msg) catch return error.OutOfMemory;
        try msg.append(gpa, ')');
    }
    assert(msg.items.len >= pfx.len);
    return msg.toOwnedSlice(gpa);
}

fn all_hold(
    env: *ModelEnv,
    preds: []const Pred,
    cur: []const ValueId,
    nxt: ?[]const ValueId,
) value.Error!bool {
    assert(preds.len <= std.math.maxInt(u32));
    assert(cur.len == env.var_count());
    for (preds) |p| {
        if (!try env.eval_pred(p, cur, nxt)) return false;
    }
    return true;
}

/// Whether some predicate is false; `which` is the index of the first false (or failing) one.
fn first_false(
    env: *ModelEnv,
    preds: []const Pred,
    cur: []const ValueId,
    nxt: ?[]const ValueId,
    which: *usize,
) value.Error!bool {
    assert(preds.len <= std.math.maxInt(u32));
    assert(cur.len == env.var_count());
    for (preds, 0..) |p, k| {
        which.* = k;
        if (!try env.eval_pred(p, cur, nxt)) return true;
    }
    return false;
}

pub const stutter_act = simulate_fmt.stutter_act;
pub const write_label = simulate_fmt.write_label;
const write_vars = simulate_fmt.write_vars;
pub const write_state = simulate_fmt.write_state;
pub const write_state_diff = simulate_fmt.write_state_diff;
pub const write_alias = simulate_fmt.write_alias;
pub const TestModel = simulate_fmt.TestModel;

test {
    _ = @import("simulate_tests.zig");
}
