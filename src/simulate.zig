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
//! a run is reproduced by its seed. Eligible models execute on General IR VM / Packed-Row Native
//! JIT with lazy single-action evaluation for statically pure-total specs, gated stats hashing
//! (true O(depth) RAM when stats/`TLCGet` are unused), and deterministic multi-worker scaling.
//! No function here recurses.
const build_options = @import("build_options");
const std = @import("std");
const assert = std.debug.assert;
const eval = @import("eval.zig");
const general_ir = @import("general_ir.zig");
const intern = @import("intern.zig");
const packed_row = @import("packed_row.zig");
const sim_comp = @import("simulate_compiled.zig");
const sim_packed = @import("simulate_packed_step.zig");
const simulate_fmt = @import("simulate_fmt.zig");
const simulate_par = @import("simulate_par.zig");
const types = @import("types.zig");
const value = @import("value.zig");

const ValueId = value.ValueId;
const LeafId = packed_row.LeafId;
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
    /// Number of parallel simulation workers (1 = serial).
    workers: u32 = 1,
    check_deadlock: bool = true,
    /// The caller prints the simulation statistics (TLC's `-simulate stats`).
    stats: bool = false,
    /// TLC's `-simulate file=PREFIX`: every behaviour is written to `PREFIX_0_<n>` as a module.
    trace_file: ?[]const u8 = null,
    /// Per-trace temporal/liveness checker hook (K5).
    live_hook: ?TraceLiveHook = null,
    /// Print only changed variables after State 1 in counterexample traces.
    diff_trace: bool = false,
    /// When false, forces the pure AST reference path (for differential parity testing).
    use_compiled: bool = true,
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
pub const Rng = simulate_fmt.Rng;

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
pub const Step = union(enum) {
    /// moved to a successor (appended to the behaviour)
    moved,
    /// no action has an admissible successor and that is not a deadlock
    ended,
    /// the behaviour hit an error; the result is final
    failed: types.CheckResult,
};

pub const check_assumptions_failure = simulate_fmt.check_assumptions_failure;
pub const check_postconditions = simulate_fmt.check_postconditions;

pub const Sim = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    env: *ModelEnv,
    opts: SimOptions,
    rng: Rng,
    n: u32,
    is_worker: bool = false,
    track_stats: bool = false,
    lazy_actions: bool = false,
    stop_flag: ?*std.atomic.Value(bool) = null,
    generated: u64 = 0,
    completed: u64 = 0,
    depth_sum: u64 = 0,
    longest: u32 = 0,
    /// admissible initial states (promoted rows on master; borrowed via `shared_starts` on worker)
    starts: std.ArrayList(ValueId) = .empty,
    shared_starts: []const ValueId = &.{},
    /// current behaviour (unpacked rows, or materialized on demand from `packed_trace`)
    trace: std.ArrayList(ValueId) = .empty,
    trace_act: std.ArrayList(i32) = .empty,
    /// current behaviour in packed-slot form when `packed_sim != null`
    packed_trace: std.ArrayList(LeafId) = .empty,
    /// successors of the current state (scratch or packed) and their actions
    rows: std.ArrayList(ValueId) = .empty,
    packed_rows: std.ArrayList(LeafId) = .empty,
    acts: std.ArrayList(u32) = .empty,
    act_starts: std.ArrayList(u32) = .empty,
    /// indices into `acts` of the admissible successors of the action tried
    keep: std.ArrayList(u32) = .empty,
    vm: general_ir.VmExec = .{},
    packed_own: sim_comp.PackedSim = .empty,
    packed_sim: ?*const sim_comp.PackedSim = null,
    var_max_depth: [packed_row.max_vars]u8 = @splat(packed_row.max_shape_depth),
    repack_count: u8 = 0,
    wbuf: packed_row.WorkerLeafBuf = .empty,
    op_cache: packed_row.WorkerOpCache = .{},
    retries: u64 = 0,
    tracker: simulate_fmt.SimStatsTracker = .{},

    fn init(gpa: std.mem.Allocator, io: std.Io, env: *ModelEnv, opts: SimOptions) Sim {
        assert(env.frozen);
        assert(env.var_count() <= std.math.maxInt(u16));
        var rng = Rng.init(opts.seed, opts.aril);
        env.ctx.rng = rng.next() | 1;
        env.ctx.config.mode = "simulate";
        env.ctx.config.seed = @bitCast(opts.seed);
        env.ctx.config.deadlock = opts.check_deadlock and env.check_deadlock;
        env.ctx.stats.sim_mode = true;
        env.ctx.stats.worker = 0;
        const track = opts.stats or !env.compiled.parallel_safe or
            simulate_fmt.ast_uses_tlc_get(env);
        return .{
            .gpa = gpa,
            .io = io,
            .env = env,
            .opts = opts,
            .rng = rng,
            .n = env.var_count(),
            .track_stats = track,
        };
    }

    pub fn init_worker(
        gpa: std.mem.Allocator,
        master: *const Sim,
        worker_env: *ModelEnv,
        worker_idx: u32,
        stop_flag: *std.atomic.Value(bool),
    ) Sim {
        assert(master.env.frozen);
        assert(worker_env.is_worker);
        const w_aril = simulate_par.worker_aril(master.opts.aril, worker_idx);
        var rng = Rng.init(master.opts.seed, w_aril);
        worker_env.ctx.rng = rng.next() | 1;
        worker_env.ctx.config.mode = "simulate";
        worker_env.ctx.config.seed = @bitCast(master.opts.seed);
        worker_env.ctx.config.deadlock = master.opts.check_deadlock and worker_env.check_deadlock;
        worker_env.ctx.stats.sim_mode = true;
        worker_env.ctx.stats.worker = worker_idx;
        var sim: Sim = .{
            .gpa = gpa,
            .io = master.io,
            .env = worker_env,
            .opts = master.opts,
            .rng = rng,
            .n = master.n,
            .is_worker = true,
            .track_stats = false,
            .lazy_actions = master.lazy_actions,
            .stop_flag = stop_flag,
            .shared_starts = master.starts.items,
            .packed_sim = master.packed_sim,
        };
        sim.vm.memo_scale_shift = general_ir.VmExec.memo_shift_for_workers(
            @max(master.opts.workers, 1),
            false,
        );
        return sim;
    }

    pub fn deinit(self: *Sim) void {
        assert(self.starts.items.len % @max(self.n, 1) == 0);
        assert(!self.is_worker or !self.packed_own.active);
        inline for (.{ &self.starts, &self.trace, &self.rows }) |list| list.deinit(self.gpa);
        self.packed_trace.deinit(self.gpa);
        self.packed_rows.deinit(self.gpa);
        self.trace_act.deinit(self.gpa);
        self.acts.deinit(self.gpa);
        self.act_starts.deinit(self.gpa);
        self.keep.deinit(self.gpa);
        self.wbuf.deinit(self.gpa);
        self.vm.deinit(self.gpa);
        self.packed_own.deinit(self.gpa);
        self.tracker.deinit(self.gpa);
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

    fn starts_slice(self: *const Sim) []const ValueId {
        assert(self.n > 0);
        assert(!self.is_worker or self.starts.items.len == 0);
        return if (self.is_worker) self.shared_starts else self.starts.items;
    }

    pub fn trace_len(self: *const Sim) u32 {
        assert(self.trace_act.items.len <= std.math.maxInt(u32));
        const expected = self.trace_act.items.len * self.n;
        assert(self.packed_sim != null or self.trace.items.len == expected);
        return @intCast(self.trace_act.items.len);
    }

    pub fn trace_row(self: *const Sim, k: usize) []const ValueId {
        assert(k < self.trace_act.items.len);
        assert(self.trace.items.len == self.trace_act.items.len * self.n);
        return self.trace.items[k * self.n .. (k + 1) * self.n];
    }

    pub fn packed_trace_row(
        self: *const Sim,
        ps: *const sim_comp.PackedSim,
        k: usize,
    ) []const LeafId {
        const stride: usize = ps.schema.total_slots;
        assert(k < self.trace_act.items.len);
        assert(self.packed_trace.items.len == self.trace_act.items.len * stride);
        return self.packed_trace.items[k * stride .. (k + 1) * stride];
    }

    pub fn budget_left(self: *const Sim) bool {
        assert(self.env.frozen);
        assert(self.opts.max_depth >= 1);
        if (self.stop_flag) |sf| if (sf.load(.acquire)) return false;
        if (self.env.ctx.stop_requested) return false;
        return self.opts.max_states == 0 or self.generated < self.opts.max_states;
    }

    fn can_parallel(self: *const Sim, limit: u64) bool {
        assert(self.env.frozen);
        assert(!self.is_worker);
        if (comptime !build_options.enable_threads) return false;
        if (self.opts.workers <= 1 or !self.opts.use_compiled) return false;
        if (!self.env.compiled.parallel_safe or self.track_stats) return false;
        if (self.opts.max_states != 0 or self.opts.trace_file != null) return false;
        if (self.opts.live_hook != null or self.env.ce_capture) return false;
        if (limit < 2) return false;
        return self.packed_sim != null or self.opts.max_depth <= 1024;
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
        if (self.track_stats) try self.init_action_stats();
        if (try self.initial()) |r| return r;
        if (self.env.actions.items.len == 0) return self.plain_failure(
            .runtime_error,
            "No next state actions defined to generate successor states from.",
        );
        try self.setup_compiled();
        const limit = if (self.opts.num_traces == 0) std.math.maxInt(u64) else self.opts.num_traces;
        if (self.can_parallel(limit)) {
            if (self.packed_own.active) {
                try self.packed_own.ensure_jit(self.gpa, self.env);
            } else {
                try self.env.compiled.ensure_jit(self.gpa, &self.env.pool);
            }
            if (try simulate_par.run_parallel(self, limit)) |r| return r;
            if (try check_postconditions(self.gpa, self.env)) |r| return r;
            return .{ .status = .ok };
        }
        var traces: u64 = 0;
        while (traces < limit and self.budget_left()) : (traces += 1) {
            if (try self.behaviour(traces)) |r| return r;
        }
        assert(traces <= limit);
        if (self.track_stats) self.sync_sim_stats();
        if (try check_postconditions(self.gpa, self.env)) |r| return r;
        return .{ .status = .ok };
    }

    fn setup_compiled(self: *Sim) Error!void {
        assert(self.env.frozen);
        assert(!self.is_worker);
        if (!self.opts.use_compiled) return;
        self.lazy_actions = sim_comp.can_lazy_eval_actions(self.env);
        self.packed_own = try sim_comp.PackedSim.init_from_starts(
            self.gpa,
            self.env,
            self.starts.items,
            &self.vm,
            &self.var_max_depth,
        );
        if (self.packed_own.active) self.packed_sim = &self.packed_own;
    }

    pub fn maybe_tier_up_jit(self: *Sim) Error!void {
        assert(self.env.frozen);
        assert(self.n > 0);
        if (self.is_worker or !self.opts.use_compiled) return;
        if (self.vm.interp_steps < sim_comp.jit_step_thresh) return;
        if (self.packed_sim != null) {
            if (!self.packed_own.pcode.jit_tried) {
                try self.packed_own.ensure_jit(self.gpa, self.env);
            }
            return;
        }
        if (!self.env.compiled.jit_tried) {
            try self.env.compiled.ensure_jit(self.gpa, &self.env.pool);
        }
    }

    fn init_action_stats(self: *Sim) Error!void {
        assert(self.env.frozen);
        assert(self.track_stats);
        try self.tracker.init_actions(self.gpa, self.env);
        self.sync_sim_stats();
    }

    pub fn record_distinct_state(self: *Sim, row: []const ValueId) Error!void {
        assert(row.len == self.n);
        assert(self.track_stats);
        return self.tracker.record_distinct(self.gpa, self.env, row);
    }

    pub fn sync_sim_stats(self: *Sim) void {
        assert(self.env.frozen);
        assert(self.track_stats);
        self.tracker.sync(self.env, self.completed, self.generated, self.longest, self.retries);
    }

    /// One behaviour (number `number`, from 0); a result means it hit an error.
    pub fn behaviour(self: *Sim, number: u64) Error!?types.CheckResult {
        assert(self.starts_slice().len >= self.n);
        assert(number < std.math.maxInt(u64));
        if (self.packed_sim != null) return sim_packed.behaviour_packed(self, number);
        return self.behaviour_unpacked(number);
    }

    fn behaviour_unpacked(self: *Sim, number: u64) Error!?types.CheckResult {
        const starts = self.starts_slice();
        assert(starts.len >= self.n);
        assert(number < std.math.maxInt(u64));
        if (self.is_worker) self.env.reset_scratch();
        self.trace.clearRetainingCapacity();
        self.trace_act.clearRetainingCapacity();
        const count = starts.len / self.n;
        const pick = self.rng.below(count);
        const start = starts[pick * self.n .. (pick + 1) * self.n];
        try self.trace.ensureUnusedCapacity(self.gpa, self.n);
        try self.trace_act.ensureUnusedCapacity(self.gpa, 1);
        self.trace.appendSliceAssumeCapacity(start);
        self.trace_act.appendAssumeCapacity(-1);
        if (self.track_stats) {
            @memset(self.tracker.behavior_actions.items, 0);
            self.env.ctx.stats.behavior_id = @intCast(@min(number + 1, std.math.maxInt(i64)));
            try self.record_distinct_state(start);
            self.sync_sim_stats();
        }
        self.longest = @max(self.longest, 1);
        var steps: u32 = 0;
        while (steps < self.opts.max_depth and self.budget_left()) : (steps += 1) {
            if (self.track_stats) self.env.ctx.stats.level = self.trace_len();
            const st = try self.step_unpacked();
            if (!self.is_worker) try self.maybe_compact_unpacked_scratch();
            switch (st) {
                .moved => self.longest = @max(self.longest, self.trace_len()),
                .ended => break,
                .failed => |r| return r,
            }
        }
        try self.maybe_tier_up_jit();
        const done_res = try self.finish_behaviour(number);
        self.env.reset_scratch();
        return done_res;
    }

    pub fn maybe_compact_unpacked_scratch(self: *Sim) Error!void {
        assert(!self.is_worker);
        assert(self.env.frozen);
        const env = self.env;
        const need_reset = env.pool.scratch_count() >= 65_536 or
            env.cells.items.len > env.cells_frozen or
            env.scopes.items.len > env.scopes_frozen or
            env.lazy_fns.items.len > env.lazy_frozen or
            env.pool.err_msg.items.len > 0;
        if (!need_reset) return;
        for (self.trace.items) |*v| {
            if (value.ValuePool.is_scratch(v.*)) {
                v.* = env.pool.promote(v.*) catch |err| {
                    if (err == error.OutOfMemory) return error.OutOfMemory;
                    continue;
                };
            }
        }
        env.reset_scratch();
    }

    pub fn finish_behaviour(self: *Sim, number: u64) Error!?types.CheckResult {
        assert(self.trace_len() >= 1);
        assert(number < std.math.maxInt(u64));
        if (self.opts.live_hook) |hook| {
            if (try sim_packed.check_trace_liveness(self, hook)) |r| return r;
        }
        if (self.opts.trace_file) |prefix| {
            if (try self.write_trace(prefix, number)) |r| return r;
        }
        self.completed += 1;
        self.depth_sum += @min(self.trace_len(), @as(u64, self.opts.max_depth) + 1);
        if (self.track_stats) {
            self.tracker.note_depth(@min(self.trace_len(), self.opts.max_depth), self.completed);
            self.sync_sim_stats();
        }
        return null;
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
            if (self.track_stats) self.sync_sim_stats();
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
        const bad = self.eval_first_false(
            env.invariants.items,
            env.compiled.invariants,
            r,
            null,
            null,
            null,
            &which,
        ) catch |err| {
            return try self.invariant_error(err, env.invariants.items[which], r, -1);
        };
        if (bad) return try self.violation(.invariant, env.invariants.items[which], r, -1);
        const bad_p = first_false(env, env.implied_inits.items, r, null, &which) catch |err| {
            const what = "Evaluating a property failed.\n";
            return try self.eval_failure(err, what, .{ .row = r, .act = -1 });
        };
        if (bad_p) return try self.violation(.property, env.implied_inits.items[which], r, -1);
        const in_model = self.eval_all_hold(
            env.constraints.items,
            env.compiled.constraints,
            r,
            null,
            null,
        ) catch |err| {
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

    // ---------------------------------------------------------------- unpacked step

    pub fn step_unpacked(self: *Sim) Error!Step {
        assert(self.trace_len() >= 1);
        const nact = self.env.actions.items.len;
        assert(nact >= 1);
        const s = self.trace_row(self.trace_len() - 1);
        if (!self.lazy_actions) {
            self.rows.clearRetainingCapacity();
            self.acts.clearRetainingCapacity();
            const exp_res = if (self.opts.use_compiled)
                self.expand_all_unpacked_ranges(s)
            else
                self.env.eval_next(s, &self.rows, &self.acts);
            exp_res catch |err| return .{ .failed = try self.eval_failure(err, "", null) };
        }
        var index = self.rng.below(nact);
        const stride = self.pick_stride(nact);
        var has_successor = false;
        var tried: usize = 0;
        while (tried < nact) : (tried += 1) {
            var start: usize = 0;
            var end: usize = self.acts.items.len;
            if (self.lazy_actions) {
                self.rows.clearRetainingCapacity();
                self.acts.clearRetainingCapacity();
                sim_comp.expand_action_unpacked(
                    &self.vm,
                    self.env,
                    @intCast(index),
                    s,
                    &self.rows,
                    &self.acts,
                ) catch |err| return .{ .failed = try self.eval_failure(err, "", null) };
                end = self.acts.items.len;
            } else if (self.opts.use_compiled) {
                start = self.act_starts.items[index];
                end = self.act_starts.items[index + 1];
            }
            if (start < end) {
                self.keep.clearRetainingCapacity();
                if (try self.try_action_range(s, @intCast(index), start, end, &has_successor)) |r| {
                    return .{ .failed = r };
                }
                if (self.keep.items.len > 0) {
                    return self.move_unpacked_winner(@intCast(index));
                }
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

    fn move_unpacked_winner(self: *Sim, index: u32) Error!Step {
        assert(self.keep.items.len > 0);
        assert(index < self.env.actions.items.len);
        const k = self.keep.items[self.rng.below(self.keep.items.len)];
        const t = self.rows.items[k * self.n .. (k + 1) * self.n];
        if (self.track_stats) {
            self.tracker.note_action(index);
            try self.record_distinct_state(t);
            self.sync_sim_stats();
        }
        return self.advance(t, index);
    }

    fn expand_all_unpacked_ranges(self: *Sim, s: []const ValueId) value.Error!void {
        const nact = self.env.actions.items.len;
        assert(s.len == self.n);
        assert(nact >= 1);
        self.act_starts.clearRetainingCapacity();
        try self.act_starts.ensureTotalCapacity(self.gpa, nact + 1);
        for (0..nact) |ai| {
            self.act_starts.appendAssumeCapacity(@intCast(self.acts.items.len));
            try sim_comp.expand_action_unpacked(
                &self.vm,
                self.env,
                @intCast(ai),
                s,
                &self.rows,
                &self.acts,
            );
        }
        self.act_starts.appendAssumeCapacity(@intCast(self.acts.items.len));
    }

    /// A prime stride that does not divide the number of actions (so it visits every action).
    pub fn pick_stride(self: *Sim, nact: usize) usize {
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

    /// Checks every successor by action `ai` in `[start, end)`; admissible ones go to `keep`.
    fn try_action_range(
        self: *Sim,
        s: []const ValueId,
        ai: u32,
        start: usize,
        end: usize,
        has_successor: *bool,
    ) Error!?types.CheckResult {
        assert(s.len == self.n);
        assert(ai < self.env.actions.items.len);
        const env = self.env;
        var k: usize = start;
        while (k < end) : (k += 1) {
            if (self.acts.items[k] != ai) continue;
            has_successor.* = true;
            const t = self.rows.items[k * self.n .. (k + 1) * self.n];
            self.generated += 1;
            if (self.track_stats) {
                env.ctx.stats.generated = @intCast(@min(self.generated, std.math.maxInt(i64)));
            }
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
        if (self.track_stats) env.ctx.stats.level = self.trace_len() + 1;
        const pins: ?general_ir.CompiledAction = if (self.opts.use_compiled and
            @as(usize, @intCast(ai)) < env.compiled.actions.len)
            env.compiled.actions[@intCast(ai)]
        else
            null;
        const bad = self.eval_first_false(
            env.invariants.items,
            env.compiled.invariants,
            t,
            null,
            s,
            pins,
            &which,
        ) catch |err| {
            return try self.invariant_error(err, env.invariants.items[which], t, ai);
        };
        if (bad) return try self.violation(.invariant, env.invariants.items[which], t, ai);
        if (self.track_stats) env.ctx.stats.level = self.trace_len();
        const acts = env.implied_actions.items;
        const bad_a = self.eval_first_false(
            acts,
            env.compiled.implied_actions,
            s,
            t,
            null,
            null,
            &which,
        ) catch |err| {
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
        if (!try self.eval_all_hold(env.constraints.items, env.compiled.constraints, t, null, s)) {
            return false;
        }
        return self.eval_all_hold(
            env.action_constraints.items,
            env.compiled.action_constraints,
            s,
            t,
            null,
        );
    }

    fn eval_first_false(
        self: *Sim,
        preds: []const Pred,
        compiled: []const general_ir.CompiledPred,
        cur: []const ValueId,
        nxt: ?[]const ValueId,
        s_row: ?[]const ValueId,
        pins: ?general_ir.CompiledAction,
        which: *usize,
    ) value.Error!bool {
        assert(preds.len <= std.math.maxInt(u32));
        assert(cur.len == self.n);
        if (self.opts.use_compiled) {
            return sim_comp.first_false_unpacked(
                &self.vm,
                self.env,
                preds,
                compiled,
                cur,
                nxt,
                s_row,
                pins,
                which,
            );
        }
        return first_false(self.env, preds, cur, nxt, which);
    }

    fn eval_all_hold(
        self: *Sim,
        preds: []const Pred,
        compiled: []const general_ir.CompiledPred,
        cur: []const ValueId,
        nxt: ?[]const ValueId,
        s_row: ?[]const ValueId,
    ) value.Error!bool {
        assert(preds.len <= std.math.maxInt(u32));
        assert(cur.len == self.n);
        if (self.opts.use_compiled) {
            return sim_comp.all_hold_unpacked(&self.vm, self.env, preds, compiled, cur, nxt, s_row);
        }
        return all_hold(self.env, preds, cur, nxt);
    }

    /// Appends successor `t` (by action `ai`) to the behaviour.
    fn advance(self: *Sim, t: []const ValueId, ai: u32) Error!Step {
        assert(t.len == self.n);
        assert(ai < self.env.actions.items.len);
        const before = self.trace.items.len;
        errdefer self.trace.shrinkRetainingCapacity(before);
        try self.trace.ensureUnusedCapacity(self.gpa, t.len);
        try self.trace_act.ensureUnusedCapacity(self.gpa, 1);
        self.trace.appendSliceAssumeCapacity(t);
        self.trace_act.appendAssumeCapacity(@intCast(ai));
        assert(self.trace.items.len == before + self.n);
        return .moved;
    }

    // ---------------------------------------------------------------- results

    /// A state after the behaviour that the failure is about (not stored in `trace`).
    pub const Extra = struct { row: []const ValueId, act: i32 };

    fn plain_failure(
        self: *Sim,
        status: types.CheckStatus,
        msg: []const u8,
    ) Error!types.CheckResult {
        assert(status != .ok);
        assert(msg.len > 0);
        return .{ .status = status, .message = try self.gpa.dupe(u8, msg) };
    }

    pub fn violation(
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

    pub fn invariant_error(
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
    pub fn eval_failure(
        self: *Sim,
        err: value.Error,
        pfx: []const u8,
        ex: ?Extra,
    ) !types.CheckResult {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        const msg = try eval_error_msg(self.gpa, self.env, pfx);
        defer self.gpa.free(msg);
        assert(msg.len >= pfx.len);
        return self.trace_failure(.runtime_error, null, msg, ex);
    }

    /// A result with the current behaviour (plus `extra`) as its trace.
    pub fn trace_failure(
        self: *Sim,
        status: types.CheckStatus,
        name: ?[]const u8,
        msg: []const u8,
        extra: ?Extra,
    ) Error!types.CheckResult {
        assert(status != .ok);
        assert(msg.len > 0);
        if (self.packed_sim) |ps| {
            if (self.trace_len() > 0) try sim_packed.materialize_packed_trace(self, ps, false);
        }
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

    fn trace_text(self: *Sim, extra: ?Extra) Error![]const u8 {
        assert(self.trace_len() + @intFromBool(extra != null) >= 1);
        assert(self.env.frozen);
        return simulate_fmt.format_trace_text(
            self.gpa,
            self.env,
            self.n,
            self.trace.items,
            self.trace_act.items,
            if (extra) |ex| ex.row else null,
            if (extra) |ex| ex.act else -1,
            self.opts.diff_trace,
        );
    }

    pub fn same_row(self: *Sim, a: []const ValueId, b: []const ValueId) Error!bool {
        assert(a.len == self.n);
        assert(b.len == self.n);
        return simulate_fmt.same_row(self.env, self.n, a, b);
    }

    fn write_trace(self: *Sim, prefix: []const u8, number: u64) Error!?types.CheckResult {
        assert(prefix.len > 0);
        assert(self.trace_len() >= 1);
        return simulate_fmt.write_trace_module(
            self.gpa,
            self.io,
            self.env,
            self.n,
            self.trace.items,
            self.trace_act.items,
            prefix,
            number,
        );
    }
};

pub const eval_error_msg = simulate_fmt.eval_error_msg;
const all_hold = simulate_fmt.all_hold;
const first_false = simulate_fmt.first_false;
pub const stutter_act = simulate_fmt.stutter_act;
pub const write_label = simulate_fmt.write_label;
pub const write_state = simulate_fmt.write_state;
pub const write_state_diff = simulate_fmt.write_state_diff;
pub const write_alias = simulate_fmt.write_alias;
pub const TestModel = simulate_fmt.TestModel;

test {
    _ = @import("simulate_tests.zig");
}
