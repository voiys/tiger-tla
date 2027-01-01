//! Native-JIT parallel BFS runtime: frontier, visited table, and worker pool (`Shared`/`Worker`).
//! Lowers via `gpu_ir.lower_env`, compiles to native/WASM code, and runs level-synchronous BFS;
//! declines cleanly with a reason when unsupported or when a violation needs a TLC-exact trace.
const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const bag = @import("aot_frontier_bag.zig");
const eval = @import("eval.zig");
const gpu_ir = @import("gpu_ir.zig");
const gpu_jit_a64 = @import("gpu_jit_a64.zig");
const gpu_jit_rt = @import("gpu_jit_rt.zig");
const gpu_jit_x64 = @import("gpu_jit_x64.zig");
const gpu_lower = @import("gpu_lower.zig");
const host_rt = @import("gpu_host_rt.zig");
const plan = @import("plan.zig");
const simulate = @import("simulate.zig");
const types = @import("types.zig");
const table = @import("aot_table.zig");
const WorkerPool = @import("worker_pool.zig").WorkerPool;

const Allocator = std.mem.Allocator;
const is_wasm_or_freestanding = builtin.target.cpu.arch == .wasm32 or
    builtin.target.os.tag == .freestanding;

pub const LoweredWasm = struct {
    prog: gpu_ir.GpuProgram,
    sym: ?gpu_jit_rt.JitSym = null,
    pub fn deinit(self: *LoweredWasm, gpa: Allocator) void {
        if (self.sym) |*s| s.deinit(gpa);
        self.prog.deinit(gpa);
        self.* = undefined;
    }
};

const LowerOutcome = union(enum) { ok: LoweredWasm, declined: []const u8 };
fn lower_checked_jit(
    gpa: Allocator,
    env: *eval.ModelEnv,
    opts: types.CheckOptions,
) Error!LowerOutcome {
    assert(env.frozen);
    if (jit_pre_decline(env, opts)) |why| return .{ .declined = why };
    var diag: gpu_ir.LowerDiag = .{};
    var ext_sym: ?gpu_jit_rt.JitSym = null;
    defer if (ext_sym) |*s| s.deinit(gpa);
    const prev_echo = env.ctx.echo;
    env.ctx.echo = false;
    defer env.ctx.echo = prev_echo;
    const use_jit_sym = env.symmetry != null and env.view == null;
    const no_lower = "the spec does not lower to the bit-packed transition IR";
    const low_res = gpu_lower.try_lower_extended_mode(gpa, env, opts, &diag, .{
        .out_sym = if (use_jit_sym) &ext_sym else null,
        .compact_inits = true,
    });
    var prog = switch (low_res catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.GpuUnsupported => {
            return .{ .declined = if (diag.reason.len > 0) diag.reason else no_lower };
        },
    }) {
        .ok => |p| p,
        .needs_obs => return .{ .declined = if (diag.reason.len > 0) diag.reason else no_lower },
    };
    var keep = false;
    defer if (!keep) prog.deinit(gpa);
    if (prog.has_liveness) return .{ .declined = "temporal properties need the default engine" };
    if (!prog.exact_generated) {
        return .{ .declined = "bit-packed lowering has non-exact generated state count" };
    }
    if (jit_budget_decline(env, &prog)) |why| return .{ .declined = why };
    const sym_out = ext_sym;
    ext_sym = null;
    keep = true;
    return .{ .ok = .{ .prog = prog, .sym = sym_out } };
}

/// Lowers `env` for dynamic WASM JIT compilation; returns `null` on ASSUME failure or decline.
pub fn lower_for_wasm_jit(
    gpa: Allocator,
    env: *eval.ModelEnv,
    check_deadlock: bool,
) Error!?LoweredWasm {
    assert(env.frozen);
    const opts: types.CheckOptions = .{ .workers = 1, .check_deadlock = check_deadlock };
    if (!env.assumptions_checked) {
        if (try simulate.check_assumptions_failure(gpa, env)) |af_in| {
            var af = af_in;
            af.deinit(gpa);
            return null;
        }
        env.assumptions_checked = false;
    }
    return switch (try lower_checked_jit(gpa, env, opts)) {
        .ok => |lw| lw,
        .declined => null,
    };
}

/// Runs a pre-lowered program with an attached `JitProg`; returns `null` if the JIT bails.
pub fn run_prepared_jit(
    gpa: Allocator,
    env: *eval.ModelEnv,
    prog: *const gpu_ir.GpuProgram,
    sym: ?*const gpu_jit_rt.JitSym,
    jp: *const gpu_jit_rt.JitProg,
    opts: types.CheckOptions,
) Error!?types.CheckResult {
    _ = sym;
    assert(env.frozen);
    assert(jp.prog == prog);
    const lib = jp.make_library();
    return switch (try run_jit_program(gpa, env, &lib, prog, opts, jp)) {
        .checked => |r| r,
        .declined => null,
    };
}

pub const workers_max: u32 = plan.AotThresholds.workers_max;

/// Upper bound of fresh successors per expanded state (a larger fan-out bails to the default).
pub const max_fresh: u32 = plan.AotThresholds.max_fresh;
/// Outdegree histogram length (degrees `0..max_fresh`).
pub const deg_cap: u32 = max_fresh + 1;
/// Distinct-state reservation granule (also the per-state headroom a worker must hold).
pub const reserve_block: u32 = max_fresh;
/// Fixed power-of-two states per frontier segment (`>= 2 * max_fresh`).
pub const seg_cap: u32 = bag.seg_cap;
pub const Morsel = bag.Morsel;
pub const BagPool = bag.BagPool;

comptime {
    assert(seg_cap >= max_fresh * 2);
    assert(std.math.isPowerOfTwo(seg_cap));
}

pub const status_done: i32 = 0;
pub const status_grow: i32 = 1;
pub const status_out_full: i32 = 2;
pub const status_stopped: i32 = 3;
pub const status_violation: i32 = 4;
pub const status_bail: i32 = 5;
pub const status_limit: i32 = 6;

pub const viol_invariant: u32 = 1;
pub const viol_deadlock: u32 = 2;
pub const viol_implied: u32 = 6;

pub const Outcome = union(enum) { checked: types.CheckResult, declined: []const u8 };

pub const Error = error{OutOfMemory};

/// Default-mode JIT auto-tier over `gpu_ir.GpuProgram`; declines on bail/violation/unsupported.
pub fn try_run_jit(
    gpa: Allocator,
    env: *eval.ModelEnv,
    opts: types.CheckOptions,
) Error!Outcome {
    const jit_supported = comptime (gpu_jit_x64.supported or gpu_jit_a64.supported);
    if (comptime !jit_supported) {
        return .{ .declined = "native GPU-IR JIT is not supported on this target" };
    }
    assert(env.frozen);
    assert(opts.workers >= 1);
    var lw = switch (try lower_checked_jit(gpa, env, opts)) {
        .ok => |x| x,
        .declined => |why| return .{ .declined = why },
    };
    defer lw.prog.deinit(gpa);
    defer if (lw.sym) |*s| s.deinit(gpa);
    const Jit = if (gpu_jit_a64.supported) gpu_jit_a64 else gpu_jit_x64;
    if (Jit.program_decline_reason(&lw.prog)) |why| return .{ .declined = why };
    const sym_ref: ?*const gpu_jit_rt.JitSym = if (lw.sym) |*s| s else null;
    var jp = Jit.compile_with_sym(gpa, &lw.prog, sym_ref) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Unsupported => return .{ .declined = if (comptime gpu_jit_a64.supported)
            "aarch64 JIT: unsupported IR op or codegen limit"
        else
            "x86_64 JIT: unsupported IR op or codegen limit" },
    };
    defer if (comptime gpu_jit_a64.supported)
        gpu_jit_a64.deinit_prog(&jp, gpa)
    else
        jp.deinit(gpa);
    if (lw.sym) |s| {
        assert(jp.sym == null);
        jp.sym = s;
        lw.sym = null;
    }
    const lib = jp.make_library();
    return try run_jit_program(gpa, env, &lib, &lw.prog, opts, &jp);
}

pub fn jit_budget_decline(env: *const eval.ModelEnv, prog: *const gpu_ir.GpuProgram) ?[]const u8 {
    assert(env.frozen);
    assert(prog.vars.len > 0);
    const high_host = prog.host_regions.len > 0 and
        (env.actions.items.len >= gpu_lower.max_host_root_actions or
            prog.host_regions.len > gpu_lower.max_host_regions or
            prog.actions.len > plan.AotThresholds.host_rt_max_actions or
            prog.ops.len > plan.AotThresholds.host_rt_max_ops);
    if (high_host) return "JIT lowering budget exceeded (high-action host-runtime spec)";
    if (prog.actions.len > gpu_lower.max_total_branches or prog.ops.len > gpu_lower.max_total_ops)
        return "JIT lowering budget exceeded (IR graph size)";
    return null;
}
pub fn jit_pre_decline(env: *const eval.ModelEnv, opts: types.CheckOptions) ?[]const u8 {
    assert(env.frozen);
    assert(opts.workers >= 1);
    if (opts.record_graph) return "state-graph recording needs the default engine";
    if (opts.force_zero_fp or opts.fp_spill_threshold > 0 or opts.exact_keys)
        return "exact-key, spill, or zero-fp mode needs the default engine";
    if (env.any_shadowed_ops != 0) return "shadowed standard-library operators need default engine";
    return options_decline(opts) orelse env_decline(env);
}
/// Options whose semantics the AOT tier does not reproduce.
pub fn options_decline(opts: types.CheckOptions) ?[]const u8 {
    assert(opts.workers >= 1);
    assert(opts.dump_traces.len <= 64);
    if (opts.simulate) return "-simulate is not compiled ahead of time";
    if (opts.dump_path != null or opts.dump_traces.len > 0 or opts.capture_graph_max > 0)
        return "state-graph and trace dumps need the default engine";
    if (opts.load_trace_path != null) return "-loadTrace needs the default engine";
    if (opts.por or opts.symbolic or opts.auto_symmetry or opts.prove)
        return "--por/--symbolic/--auto-symmetry/--prove need the default engine";
    if (opts.dfid_depth > 0 or opts.store_dir != null or opts.recover_dir != null or
        opts.checkpoint_dir != null or opts.checkpoint_mins > 0 or opts.checkpoint_levels > 0)
        return "-dfid/-store/-checkpoint/-recover need the default engine";
    if (opts.tier_mode != .auto) return "--tier forces a default-engine tier";
    if (opts.continue_on_error or opts.apply_view or opts.use_cache or opts.max_set_size > 0)
        return "-continue/-view/--cache/-maxSetSize need the default engine";
    return null;
}

fn env_decline(env: *const eval.ModelEnv) ?[]const u8 {
    assert(env.frozen);
    assert(env.cfg.invariants.items.len < std.math.maxInt(u32));
    const invalid = @import("intern.zig").invalid_id;
    if (env.cfg.spec_name == invalid and env.cfg.init_name == invalid)
        return "constant-only models need the default engine";
    if (env.var_count() == 0) return "a spec without variables needs the default engine";
    if (env.live_props.items.len != 0) return "temporal properties need the default engine";
    if (env.action_constraints.items.len != 0 or env.postconditions.items.len != 0 or
        env.cfg.postconditions.items.len != 0)
        return "ACTION_CONSTRAINT/POSTCONDITION need the default engine";
    if (env.view != null) return if (env.symmetry != null)
        "SYMMETRY + VIEW need the default engine"
    else
        "VIEW needs the default engine";
    if (env.possible.items.len != 0 or env.rl_reward != null)
        return "POSSIBLE/RL_REWARD need the default engine";
    return null;
}

// ====================================================================== native module

const WorkFn = *const fn (sh: *Shared, w: *Worker) callconv(.c) c_int;
const SeedFn = *const fn (*Shared, *Worker, [*]const u64, u64, u64) callconv(.c) c_int;
const RehashFn = *const fn (sh: *Shared, old: [*]const u64, lo: u64, hi: u64) callconv(.c) c_int;
pub const RollOutFn = *const fn (sh: *Shared, w: *Worker) callconv(.c) c_int;

pub const HostEvalFn = *const fn (
    ?*anyopaque,
    u32,
    u32,
    [*]const u64,
    ?[*]u64,
    ?[*]u64,
    ?*u64,
) callconv(.c) c_int;

/// The C ABI shared with the JIT runtime kernels (`gpu_jit_rt`) and the generated code.
pub const Shared = extern struct {
    tab: [*]u64,
    tab_mask: u64,
    grow_at: u64,
    reserved: *u64,
    stop: *u32,
    front: [*]const u64,
    front_len: u64,
    cursor: *u64,
    chunk: u64,
    host_ctx: ?*anyopaque = null,
    host_eval: ?HostEvalFn = null,
    jit_ctx: ?*anyopaque = null,
    single_worker: u64 = 0,
    roll_ctx: ?*anyopaque = null,
    roll_out: ?RollOutFn = null,
    morsels: ?[*]const Morsel = null,
    morsel_count: u64 = 0,
    segs: ?[*]const [*]const u64 = null,
    seed_min_fail: ?*u64 = null,
    max_states: u64 = 0,
    tab_last_mask: u64 = std.math.maxInt(u63),
};

pub const Worker = extern struct {
    sh: *Shared,
    out: [*]u64,
    out_len: u64,
    out_cap: u64,
    generated: u64,
    distinct: u64,
    expanded: u64,
    deg_sum: u64,
    budget: u64,
    left_lo: u64,
    left_hi: u64,
    status: u32,
    viol_kind: u32,
    viol_inv: i32,
    check_deadlock: u32,
    deg_max: u32,
    worker_id: u32,
    viol_state: [8]u64,
    deg_hist: [deg_cap]u64,
    pad_end: u64,
    left_seg: u32,
    pad_t1a: u32,
    seed_fail_idx: u64,
    pad_end_2: [6]u64,
};

comptime {
    if (@sizeOf(usize) == 8) assert(@sizeOf(Worker) % 64 == 0);
}

/// Entry points of the native kernels one `Engine` drives.
pub const Library = struct {
    work: WorkFn,
    seed: SeedFn,
    rehash: RehashFn,
    tab_last_mask: u64 = std.math.maxInt(u63),
    lanes: u32,
};

// ====================================================================== engine

pub const Stats = @import("aot_stats.zig").Stats;
pub const outdegree_stats = @import("aot_stats.zig").outdegree_stats;

pub const RunEnd = union(enum) { ok, state_limit, declined: []const u8 };

pub fn worker_count(requested: u32) u32 {
    assert(workers_max > 0);
    if (comptime is_wasm_or_freestanding) return 1;
    const count = @min(@max(requested, 1), workers_max);
    assert(count <= workers_max);
    return count;
}

pub fn run_jit_program(
    gpa: Allocator,
    env: *eval.ModelEnv,
    lib: *const Library,
    prog: *const gpu_ir.GpuProgram,
    opts: types.CheckOptions,
    jp: *const gpu_jit_rt.JitProg,
) Error!Outcome {
    const inits = prog.init_seed_view();
    assert(inits.count <= gpu_ir.max_init_states);
    assert(lib.lanes == gpu_ir.kind_lanes(prog.word_kind));
    const workers = worker_count(opts.workers);
    // A cap inside the initial enumeration needs ordered general-engine diagnostics.
    if (opts.max_states != 0 and inits.count > opts.max_states) {
        return .{ .declined = "state limit may interrupt initial enumeration" };
    }
    const deadlock = opts.check_deadlock and prog.check_deadlock;
    var hrt: ?host_rt.HostRuntime = if (prog.host_regions.len > 0)
        try host_rt.HostRuntime.init(gpa, env, prog, workers)
    else
        null;
    defer if (hrt) |*h| h.deinit();
    var eng: Engine = undefined;
    try eng.init(gpa, lib, workers, deadlock, inits.count);
    defer eng.deinit();
    eng.shared.jit_ctx = @constCast(jp);
    eng.shared.max_states = opts.max_states;
    eng.has_sym = jp.sym != null;
    if (hrt) |*h| {
        eng.shared.host_ctx = h;
        eng.shared.host_eval = host_rt.HostRuntime.eval_c;
    }
    var stats: Stats = .{};
    const end = try eng.run_seed(inits, &stats);
    switch (end) {
        .ok => {},
        .state_limit => {
            // The general engine checks the cap at search boundaries. Replay ambiguous
            // levels in its exact order, including predicates on filtered successors.
            if (jp.inv_fns.len != 0 or jp.impl_fns.len != 0 or
                eng.bags.curr_bag.len > 1)
            {
                return .{ .declined = "state limit overlaps a possible violation" };
            }
        },
        .declined => |why| return .{ .declined = why },
    }
    const subtier: types.SubTier = if (prog.host_regions.len > 0) .jit_host_rt else .jit_pure;
    const peak_bytes = @as(u64, eng.tab.len) * @sizeOf(u64);
    return .{ .checked = .{
        .status = .ok,
        .hit_state_limit = end == .state_limit,
        .generated = stats.generated,
        .distinct = stats.distinct,
        .depth = stats.depth,
        .init_generated = stats.init_generated,
        .init_distinct = stats.init_distinct,
        .outdegree = stats.outdegree,
        .used_bitpack = true,
        .perf = .{ .subtier = subtier, .table_grows = eng.grows, .peak_table_bytes = peak_bytes },
    } };
}

const Job = enum { work, seed, rehash };

const rehash_pol = plan.RehashPolicy.for_preset(.aot);
const grow_quad_max_bytes: u64 = plan.AotThresholds.grow_quad_max_bytes;
const rehash_chunk_bytes: u64 = rehash_pol.chunk_bytes;
const rehash_dontneed_min_bytes: u64 = rehash_pol.dontneed_min_bytes;
const dense_load_min_bytes: u64 = plan.AotThresholds.dense_load_min_bytes;
const par_seed_min_inits: usize = plan.AotThresholds.par_seed_min_inits;

pub const Engine = struct {
    gpa: Allocator,
    lib: *const Library,
    lanes: usize,
    shared: Shared,
    tab: []u64,
    reserved: u64 align(64) = 0,
    stop: u32 align(64) = 0,
    cursor: u64 align(64) = 0,
    seed_min_fail: u64 align(64) = std.math.maxInt(u64),
    ws: []align(64) Worker,
    bags: BagPool,
    /// Optional entry buffer owned for `aot_handoff` initial level import.
    front_buf: []u64 = &.{},
    pool: WorkerPool,
    job: Job = .work,
    has_sym: bool = false,
    seed_slice: gpu_ir.InitSeedSlice = .{ .words = &.{}, .count = 0, .stride = 8 },
    old_tab: []u64 = &.{},
    rehash_reclaim: ?*table.ChunkReclaim = null,
    mem: plan.MemAccountant = .init(plan.default_mem_cap_bytes),
    rehash_cursor: std.atomic.Value(u32) = .init(0),
    rehash_failed: std.atomic.Value(u32) = .init(0),
    grows: u32 = 0,

    pub fn init(
        self: *Engine,
        gpa: Allocator,
        lib: *const Library,
        workers: u32,
        deadlock: bool,
        n_init: usize,
    ) Error!void {
        assert(workers >= 1);
        assert(workers <= workers_max);
        assert(lib.lanes >= 1);
        const n_slots = table_slots(workers, n_init);
        self.* = .{
            .gpa = gpa,
            .lib = lib,
            .lanes = lib.lanes,
            .shared = undefined,
            .tab = try table.alloc(gpa, n_slots * lib.lanes),
            .ws = &.{},
            .bags = undefined,
            .pool = undefined,
        };
        errdefer table.free(gpa, self.tab);
        self.shared = .{
            .tab = self.tab.ptr,
            .tab_mask = n_slots - 1,
            .tab_last_mask = lib.tab_last_mask,
            .grow_at = grow_limit(n_slots, lib.lanes),
            .reserved = &self.reserved,
            .stop = &self.stop,
            .front = self.tab.ptr,
            .front_len = 0,
            .cursor = &self.cursor,
            .chunk = 1,
            .roll_ctx = @ptrCast(self),
            .roll_out = roll_out_cb,
            .seed_min_fail = &self.seed_min_fail,
        };
        self.ws = try gpa.alignedAlloc(Worker, .@"64", workers);
        errdefer gpa.free(self.ws);
        self.bags = try BagPool.init(gpa, workers, lib.lanes);
        errdefer self.bags.deinit();
        for (self.ws, 0..) |*w, wid| {
            w.* = std.mem.zeroes(Worker);
            w.sh = &self.shared;
            w.out = self.tab.ptr;
            w.check_deadlock = @intFromBool(deadlock);
            w.worker_id = @intCast(wid);
            w.seed_fail_idx = std.math.maxInt(u64);
        }
        self.pool = try WorkerPool.init(gpa, workers, null, worker_stack_size);
        self.mem.set_usage(.seen, @as(u64, self.tab.len) * @sizeOf(u64));
    }

    pub fn deinit(self: *Engine) void {
        assert(self.ws.len == self.bags.out_bags.len);
        assert(self.tab.len > 0);
        self.pool.deinit();
        self.bags.deinit();
        if (self.front_buf.len > 0) self.gpa.free(self.front_buf);
        self.gpa.free(self.ws);
        table.free(self.gpa, self.tab);
        self.* = undefined;
    }

    pub fn slots(self: *const Engine) u64 {
        assert(self.tab.len % self.lanes == 0);
        assert(std.math.isPowerOfTwo(self.tab.len / self.lanes));
        return self.tab.len / self.lanes;
    }

    fn run_seed(self: *Engine, inits: gpu_ir.InitSeedSlice, stats: *Stats) Error!RunEnd {
        assert(self.ws.len >= 1);
        assert(stats.distinct == 0);
        switch (try self.seed_packed(inits)) {
            .state_limit => unreachable,
            .ok => {},
            .declined => |why| return .{ .declined = why },
        }
        for (self.ws) |w| {
            stats.init_generated += w.generated;
            stats.init_distinct += w.distinct;
        }
        var front = try self.gather();
        if (front.len == 0 and stats.init_generated > 0) stats.depth = 1;
        while (front.len > 0) {
            stats.depth += 1;
            switch (try self.run_bag_level()) {
                .state_limit => {
                    // BFS depth includes the discovered successor that crossed the cap.
                    stats.depth += 1;
                    self.finish_stats(stats);
                    return .state_limit;
                },
                .ok => {},
                .declined => |why| return .{ .declined = why },
            }
            front = try self.gather();
        }
        self.finish_stats(stats);
        return .ok;
    }

    pub fn seed(self: *Engine, inits: []const gpu_ir.WordVal) Error!RunEnd {
        assert(inits.len <= gpu_ir.max_init_states);
        assert(self.ws.len >= 1);
        const words: []const u64 = if (inits.len > 0)
            @as([*]const u64, @ptrCast(inits.ptr))[0 .. inits.len * 8]
        else
            &.{};
        return self.seed_packed(.{ .words = words, .count = inits.len, .stride = 8 });
    }

    pub fn seed_packed(self: *Engine, inits: gpu_ir.InitSeedSlice) Error!RunEnd {
        assert(inits.count <= gpu_ir.max_init_states);
        assert(inits.stride >= self.lanes);
        assert(self.ws.len >= 1);
        const max_u64 = std.math.maxInt(u64);
        defer for (self.ws) |*w| {
            w.budget = 0;
        };
        const ptr: [*]const u64 = if (inits.count > 0) inits.words.ptr else self.tab.ptr;
        const n: u64 = inits.count;
        const active: usize = if (self.ws.len == 1 or n < par_seed_min_inits or self.has_sym)
            1
        else
            self.ws.len;
        self.bags.roll_oom.store(0, .monotonic);
        self.seed_min_fail = max_u64;
        self.shared.front_len = n;
        for (self.ws) |*w| {
            w.budget = max_u64;
            w.status = status_done;
            w.seed_fail_idx = max_u64;
        }
        if (active == 1) {
            if (n > 0) try self.ensure_worker_seg(0);
            self.shared.single_worker = 1;
            self.shared.chunk = @max(n, 1);
            self.cursor = 0;
            const r = self.lib.seed(&self.shared, &self.ws[0], ptr, n, inits.stride);
            if (self.bags.roll_oom.load(.acquire) != 0) return error.OutOfMemory;
            return status_end(r, &self.ws[0]);
        }
        const morsel = bag.seed_morsel(n, active);
        for (0..active) |wid| {
            if (@as(u64, wid) * morsel < n) try self.ensure_worker_seg(wid);
        }
        self.shared.single_worker = 0;
        self.shared.chunk = morsel;
        self.cursor = @as(u64, active) * morsel;
        self.seed_slice = inits;
        try self.dispatch_job(.seed);
        if (self.bags.roll_oom.load(.acquire) != 0) return error.OutOfMemory;
        var best: usize = 0;
        for (self.ws, 0..) |w, i| {
            if (w.seed_fail_idx < self.ws[best].seed_fail_idx) best = i;
        }
        const bw = &self.ws[best];
        return if (bw.seed_fail_idx < max_u64) status_end(@intCast(bw.status), bw) else .ok;
    }

    pub fn ensure_worker_seg(self: *Engine, wid: usize) Error!void {
        assert(wid < self.ws.len);
        const w = &self.ws[wid];
        if (w.out_cap - w.out_len >= max_fresh) return;
        const seg = self.bags.roll_worker_out(wid, w.out_len) catch |err| {
            w.out_len = 0;
            w.out_cap = 0;
            return err;
        };
        w.out = seg.data.ptr;
        w.out_cap = seg_cap;
        w.out_len = 0;
        assert(w.out_cap >= max_fresh);
    }

    fn dispatch_job(self: *Engine, job: Job) Error!void {
        assert(self.pool.worker_count >= 1);
        try self.pool.ensure_threads();
        self.job = job;
        self.pool.dispatch(@ptrCast(self), run_job_cb);
    }

    fn run_job_cb(ctx: *anyopaque, id: u32) void {
        const eng: *Engine = @ptrCast(@alignCast(ctx));
        eng.run_job(id);
    }
    /// Seals active segments, splices all worker `out_bags` zero-copy, and builds morsels.
    pub fn gather(self: *Engine) Error![]const u64 {
        assert(self.ws.len >= 1);
        self.shared.front = self.tab.ptr;
        self.shared.front_len = 0;
        self.shared.morsels = null;
        self.shared.morsel_count = 0;
        self.shared.segs = null;
        self.bags.recycle_curr_capped(
            self.mem.free_pool_cap_for_pressure(bag.free_pool_max_bytes),
        );
        for (self.ws, 0..) |*w, wid| {
            if (self.bags.seal_worker(wid, w.out_len)) {
                w.out = self.tab.ptr;
                w.out_cap = 0;
            }
            w.out_len = 0;
        }
        const total = self.bags.out_len_total();
        return if (total == 0) &.{} else self.bags.gather_bags(self.active_workers(total));
    }

    fn total_distinct(self: *const Engine) u64 {
        var total: u64 = 0;
        for (self.ws) |w| total += w.distinct;
        assert(total <= self.slots());
        assert(self.ws.len >= 1);
        return total;
    }

    pub fn active_workers(self: *const Engine, n_rest: u64) usize {
        assert(self.ws.len >= 1);
        assert(n_rest > 0);
        if (self.ws.len == 1 or n_rest < @max(@as(u64, 256), self.ws.len * 64)) return 1;
        // Only the last partial reservation needs serial ownership. Earlier rounds
        // still use the parallel worker pool without a per-insertion atomic counter.
        const cap = self.shared.max_states;
        if (cap != 0 and cap - self.total_distinct() < self.ws.len * 2 * reserve_block) return 1;
        return self.ws.len;
    }

    /// Runs rounds over `front` (either already loaded in `bags.curr_bag` or imported once).
    pub fn run_level(self: *Engine, front: []const u64) Error!RunEnd {
        assert(front.len % self.lanes == 0);
        assert(front.len > 0);
        const h = self.bags.curr_bag.head;
        if (h == null or front.ptr != h.?.data.ptr) try self.bags.load_flat(front);
        return self.run_bag_level();
    }

    /// Expands every state in `bags.curr_bag` exactly once using zero-copy morsels.
    pub fn run_bag_level(self: *Engine) Error!RunEnd {
        assert(self.bags.curr_bag.len > 0);
        var remaining: u64 = self.bags.curr_bag.len;
        if (self.bags.morsels.items.len == 0) {
            try self.bags.build_morsels(self.active_workers(remaining));
        }
        var rounds: u32 = 0;
        while (remaining > 0) : (rounds += 1) {
            assert(rounds < 1 << 20);
            const active = self.active_workers(remaining);
            try self.prepare_round(active);
            if (active == 1) {
                self.shared.single_worker = 1;
                self.job = .work;
                self.run_job(0);
            } else {
                self.shared.single_worker = 0;
                try self.dispatch_job(.work);
            }
            if (self.bags.roll_oom.load(.acquire) != 0) return error.OutOfMemory;
            if (self.round_failure()) |result| return result;
            remaining = try self.collect_leftovers();
        }
        return .ok;
    }

    pub fn prepare_round(self: *Engine, active: usize) Error!void {
        assert(active >= 1);
        assert(active <= self.ws.len);
        assert(self.bags.morsels.items.len > 0);
        const block: u64 = reserve_block;
        while (self.total_distinct() + @as(u64, active) * 2 * block >
            grow_limit(self.slots(), self.lanes))
        {
            try self.grow();
        }
        for (0..active) |id| try self.ensure_worker_seg(id);
        for (self.ws) |*w| {
            w.budget = 0;
            w.status = status_done;
            w.left_seg = 0;
            w.left_lo = 0;
            w.left_hi = 0;
        }
        self.bags.roll_oom.store(0, .monotonic);
        self.reserved = self.total_distinct();
        self.stop = 0;
        self.cursor = 0;
        self.shared.front = self.bags.seg_ptrs.items[0];
        self.shared.front_len = self.bags.curr_segs.items[0].len;
        self.shared.morsels = self.bags.morsels.items.ptr;
        self.shared.morsel_count = self.bags.morsels.items.len;
        self.shared.segs = self.bags.seg_ptrs.items.ptr;
        self.shared.chunk = 1;
        const cap = self.shared.max_states;
        const threshold = grow_limit(self.slots(), self.lanes);
        self.shared.grow_at = if (cap == 0) threshold else @min(cap, threshold);
        assert(self.shared.grow_at >= self.reserved);
    }

    fn round_failure(self: *const Engine) ?RunEnd {
        assert(self.ws.len >= 1);
        for (self.ws) |*w| {
            const r: c_int = @intCast(w.status);
            if (r == status_limit) {
                assert(self.shared.single_worker != 0);
                assert(self.total_distinct() == self.shared.max_states + 1);
                return .state_limit;
            }
            if (r == status_violation or r == status_bail) {
                return .{ .declined = status_reason(r, w) };
            }
        }
        assert(self.stop <= 2);
        return null;
    }

    fn collect_leftovers(self: *Engine) Error!u64 {
        assert(self.ws.len >= 1);
        self.bags.begin_leftovers();
        for (self.ws) |w| {
            if (w.status == status_done or w.left_lo >= w.left_hi) continue;
            const m: Morsel = .{
                .seg_id = w.left_seg,
                .lo = @intCast(w.left_lo),
                .hi = @intCast(w.left_hi),
            };
            try self.bags.push_leftover(m);
        }
        return self.bags.finish_leftovers(self.cursor);
    }

    /// Grows the table (4x <16 MiB, 2x >=16 MiB) and stream-rehashes (reclaiming old chunks).
    pub fn grow(self: *Engine) Error!void {
        const old = self.tab;
        const old_bytes: u64 = @as(u64, old.len) * @sizeOf(u64);
        const factor = self.mem.grow_factor_for_pressure(old_bytes, grow_quad_max_bytes);
        const new_slots = self.slots() * factor;
        assert(new_slots <= 1 << 40);
        const parallel = self.ws.len > 1 and old.len / self.lanes >= 32768;
        if (parallel) try self.pool.ensure_threads();
        const fresh = try table.alloc(self.gpa, new_slots * self.lanes);
        var reclaim: table.ChunkReclaim = undefined;
        reclaim.init_in_place(self.gpa, old) catch |err| {
            table.free(self.gpa, fresh);
            return err;
        };
        self.tab = fresh;
        self.shared.tab = fresh.ptr;
        self.shared.tab_mask = new_slots - 1;
        self.shared.grow_at = grow_limit(new_slots, self.lanes);
        self.old_tab = old;
        self.rehash_reclaim = &reclaim;
        self.rehash_cursor.store(0, .monotonic);
        self.rehash_failed.store(0, .monotonic);
        {
            defer {
                self.rehash_reclaim = null;
                self.old_tab = &.{};
                reclaim.finish(self.gpa, old);
            }
            if (parallel) {
                self.shared.single_worker = 0;
                try self.dispatch_job(.rehash);
            } else {
                self.shared.single_worker = 1;
                self.job = .rehash;
                self.run_job(0);
            }
        }
        self.mem.set_usage(.seen, @as(u64, self.tab.len) * @sizeOf(u64));
        self.grows += 1;
        assert(self.rehash_failed.load(.monotonic) == 0);
    }

    fn run_job(self: *Engine, id: u32) void {
        assert(id < self.ws.len);
        assert(self.ws.len >= 1);
        switch (self.job) {
            .work => _ = self.lib.work(&self.shared, &self.ws[id]),
            .seed => {
                const s = self.seed_slice;
                _ = self.lib.seed(&self.shared, &self.ws[id], s.words.ptr, s.count, s.stride);
            },
            .rehash => self.run_rehash(id),
        }
    }

    fn run_rehash(self: *Engine, id: u32) void {
        const slots_old: u64 = self.old_tab.len / self.lanes;
        const old_bytes: u64 = @as(u64, self.old_tab.len) * @sizeOf(u64);
        assert(slots_old > 0);
        assert(std.math.isPowerOfTwo(slots_old));
        assert(id < self.ws.len);
        if (old_bytes < rehash_dontneed_min_bytes) {
            const n_w: u64 = if (self.shared.single_worker != 0) 1 else self.ws.len;
            const lo = slots_old * id / n_w;
            const hi = slots_old * (id + 1) / n_w;
            if (self.lib.rehash(&self.shared, self.old_tab.ptr, lo, hi) != 0) {
                self.rehash_failed.store(1, .monotonic);
            }
            return;
        }
        const slot_bytes: u64 = @as(u64, self.lanes) * @sizeOf(u64);
        const chunk_slots: u64 = rehash_chunk_bytes / slot_bytes;
        const n_chunks: u32 = @intCast(old_bytes / rehash_chunk_bytes);
        assert(chunk_slots * n_chunks == slots_old);
        while (true) {
            const c = if (self.shared.single_worker != 0) blk: {
                const v = self.rehash_cursor.load(.monotonic);
                self.rehash_cursor.store(v + 1, .monotonic);
                break :blk v;
            } else self.rehash_cursor.fetchAdd(1, .monotonic);
            if (c >= n_chunks) break;
            const lo = c * chunk_slots;
            const hi = lo + chunk_slots;
            if (self.lib.rehash(&self.shared, self.old_tab.ptr, lo, hi) != 0) {
                self.rehash_failed.store(1, .monotonic);
                return;
            }
            if (self.rehash_reclaim) |rc| {
                rc.mark_done(self.old_tab, c);
            } else {
                table.release_old_chunk(self.old_tab, c);
            }
        }
    }

    fn finish_stats(self: *const Engine, stats: *Stats) void {
        var hist: [deg_cap]u64 = @splat(0);
        var expanded: u64 = 0;
        var deg_sum: u64 = 0;
        for (self.ws) |*w| {
            stats.generated += w.generated;
            stats.distinct += w.distinct;
            expanded += w.expanded;
            deg_sum += w.deg_sum;
            for (&hist, w.deg_hist) |*a, b| a.* += b;
        }
        assert(stats.distinct <= stats.generated);
        assert(expanded <= stats.distinct);
        stats.outdegree = outdegree_stats(&hist, expanded, deg_sum);
    }
};

pub fn roll_out_cb(sh: *Shared, w: *Worker) callconv(.c) c_int {
    const eng: *Engine = @ptrCast(@alignCast(sh.roll_ctx orelse return status_out_full));
    const seg = eng.bags.roll_worker_out(w.worker_id, w.out_len) catch {
        eng.bags.roll_oom.store(1, .release);
        if (sh.single_worker != 0) sh.stop.* = 2 else @atomicStore(u32, sh.stop, 2, .monotonic);
        w.out = eng.tab.ptr;
        w.out_cap = 0;
        w.out_len = 0;
        return status_bail;
    };
    w.out = seg.data.ptr;
    w.out_cap = seg_cap;
    w.out_len = 0;
    assert(w.out_len == 0);
    assert(w.out_cap == seg_cap);
    return 0;
}

fn status_end(r: c_int, w: *const Worker) RunEnd {
    assert(w.generated >= w.distinct);
    if (r == status_done) return .ok;
    assert(r == status_violation or r == status_bail);
    return .{ .declined = status_reason(r, w) };
}

fn status_reason(r: c_int, w: *const Worker) []const u8 {
    assert(r == status_violation or r == status_bail);
    assert(w.viol_kind <= 255);
    if (r == status_bail) {
        return "the compiled module bailed (a runtime value left the bit-packed domain)";
    }
    return switch (w.viol_kind) {
        viol_invariant => "AOT found an invariant violation; " ++
            "the default engine renders the TLC trace",
        viol_deadlock => "AOT found a deadlock; the default engine renders the TLC trace",
        else => "AOT found an action-property violation; the default engine renders the TLC trace",
    };
}

pub fn grow_limit(n_slots: u64, lanes: usize) u64 {
    assert(n_slots >= 8);
    assert(lanes >= 1);
    assert(lanes <= 8);
    assert(std.math.isPowerOfTwo(n_slots));
    const bytes = n_slots * lanes * @sizeOf(u64);
    return if (bytes >= dense_load_min_bytes) (n_slots >> 3) * 5 else n_slots >> 1;
}

pub fn grow_factor(table_bytes: u64) u64 {
    assert(table_bytes > 0);
    assert(table_bytes % @sizeOf(u64) == 0);
    return if (table_bytes < grow_quad_max_bytes) 4 else 2;
}

pub fn table_slots(workers: u32, n_init: usize) u64 {
    assert(workers >= 1);
    assert(n_init <= gpu_ir.max_init_states);
    const per_worker: u64 = @as(u64, workers) * reserve_block * 2;
    const need = @max(@as(u64, 1) << 16, @as(u64, n_init) * 4, per_worker);
    const slots = std.math.ceilPowerOfTwo(u64, need) catch unreachable;
    assert(slots >= need);
    return slots;
}

const worker_stack_size: usize = plan.AotThresholds.worker_stack_size;

test {
    _ = @import("aot_tests.zig");
}
