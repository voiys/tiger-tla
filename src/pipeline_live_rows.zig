//! The final liveness check over a recorded state graph: per-atom bitsets (optionally
//! computed by worker threads), then per-group SCC checks, serial or parallel.
//!
//! Extracted from `pipeline.zig` as a lower-level sibling module (never imports `pipeline.zig`).
//! No function here calls itself.
const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const eval = @import("eval.zig");
const fpset_mod = @import("general_bfs_fpset.zig");
const general_bfs = @import("general_bfs.zig");
const general_ir = @import("general_ir.zig");
const intern = @import("intern.zig");
const liveness = @import("liveness.zig");
const packed_row = @import("packed_row.zig");
const pipe_base = @import("pipeline_base.zig");
const types = @import("types.zig");
const pipe_lowered = @import("pipeline_lowered.zig");
const value = @import("value.zig");
const worker_pool_mod = @import("worker_pool.zig");
const pipe_live_ctx = @import("pipeline_live_ctx.zig");
const pipe_live_report = @import("pipeline_live_report.zig");

const Allocator = std.mem.Allocator;
const ValueId = value.ValueId;
const WorkerPool = worker_pool_mod.WorkerPool;
const max_general_workers = fpset_mod.max_general_workers;
const invalid = intern.invalid_id;
const OomError = pipe_base.OomError;
const set_failure = pipe_base.set_failure;
const live_failure = pipe_base.live_failure;
const Run = pipe_lowered.Run;
const Lowered = pipe_lowered.Lowered;
const UnchFpCache = pipe_live_ctx.UnchFpCache;
const eval_live_plan_bool_packed = pipe_live_ctx.eval_live_plan_bool_packed;
const exec_live_plan_row = pipe_live_ctx.exec_live_plan_row;
const LiveCtx = pipe_live_ctx.LiveCtx;
const ViewSteps = pipe_live_ctx.ViewSteps;
const use_online_safety_mon = pipe_live_report.use_online_safety_mon;
const check_safety_graph = pipe_live_report.check_safety_graph;
const check_safety_graph_ext = pipe_live_report.check_safety_graph_ext;
const report_violation = pipe_live_report.report_violation;

pub fn check_temporal_graph(
    run: Run,
    low: *Lowered,
    graph: *const types.CsrGraph,
    rows: []const ValueId,
    packed_graph: ?*const general_bfs.PackedGraph,
    r: *types.CheckResult,
) OomError!void {
    assert(r.status == .ok);
    assert(packed_graph != null or rows.len == @as(usize, run.env.var_count()) * graph.state_count);
    if (graph.state_count == 0) return;
    if (graph.state_count >= 512) {
        try low.live_ir.ensure_jit(
            run.gpa,
            &run.env.pool,
            if (packed_graph) |pg| &pg.schema else null,
        );
    }
    var pool: ?WorkerPool = null;
    defer if (pool) |*p| p.deinit();
    var atom_bits = try build_live_atom_bits(run, low, graph, rows, packed_graph, &pool);
    defer if (!run.opts.skip_teardown) atom_bits.deinit(run.gpa);
    if (low.safety_mon != null and !use_online_safety_mon(run, low)) {
        try check_safety_graph_ext(run, low, graph, rows, packed_graph, atom_bits.slices, r);
        if (r.status != .ok) return;
    }
    if (low.norm.branch_count() > 0) {
        try check_rows_with_bits(run, low, graph, rows, packed_graph, atom_bits.slices, &pool, r);
    }
}

/// Checks the temporal properties over `graph` (whose states have `rows`); fills `r` on failure.
pub fn check_live(
    run: Run,
    graph: *const types.CsrGraph,
    rows: []const ValueId,
    r: *types.CheckResult,
) OomError!void {
    assert(r.status == .ok);
    assert(rows.len == @as(usize, run.env.var_count()) * graph.state_count);
    var low: Lowered = undefined;
    if (!try low.init_in_place(run, r, true)) return;
    defer low.deinit(run.gpa);
    if (low.is_tautology()) {
        return set_failure(run.gpa, r, .tautology, "The temporal property is a tautology.", .{});
    }
    try check_safety_graph(run, &low, graph, rows, r);
    if (r.status != .ok or low.norm.branch_count() == 0) return;
    try check_rows(run, &low, graph, rows, r);
}

/// Precomputed per-atom bitsets over `0..graph.state_count` states for compiled pure atoms.
const LiveAtomBits = struct {
    slices: [][]u64 = &.{},

    fn deinit(self: *LiveAtomBits, gpa: Allocator) void {
        assert(self.slices.len <= std.math.maxInt(u32));
        for (self.slices) |sl| {
            if (sl.len > 0) gpa.free(sl);
        }
        if (self.slices.len > 0) gpa.free(self.slices);
        self.slices = &.{};
        assert(self.slices.len == 0);
    }
};

const LiveAtomJob = struct {
    gpa: Allocator,
    master_env: *const eval.ModelEnv,
    live_ir: *const general_ir.LiveCompiled,
    rows: []const ValueId,
    packed_graph: ?*const general_bfs.PackedGraph = null,
    n_vars: u32,
    state_count: u32,
    words: u32,
    n_threads: u32,
    memo_shift: u3,
    eligible: []const u32,
    slices: [][]u64,
    atom_failed: []std.atomic.Value(bool),
    aborted: std.atomic.Value(bool) = .init(false),
    oom: std.atomic.Value(bool) = .init(false),

    /// A worker ran out of memory: stop every worker and make the job report it.
    fn record_oom(self: *LiveAtomJob) void {
        assert(self.n_threads >= 1);
        assert(self.words > 0);
        self.oom.store(true, .release);
        self.aborted.store(true, .release);
        assert(self.aborted.load(.acquire));
    }
};

const LiveInternCtx = struct {
    gpa: Allocator,
    leaves: *const packed_row.PackedLeafPool,
    wbuf: *packed_row.WorkerLeafBuf,
};

fn intern_leaf_live_cb(
    ctx_ptr: *anyopaque,
    pool: *value.ValuePool,
    vid: ValueId,
) packed_row.PackError!packed_row.LeafId {
    const ctx: *LiveInternCtx = @ptrCast(@alignCast(ctx_ptr));
    assert(vid != value.none);
    assert(ctx.leaves.val_ids.items.len == ctx.leaves.val_fps.items.len);
    if (try ctx.leaves.lookup_frozen(pool, vid)) |lid| return lid;
    const ev = pool.get(vid);
    if (!ev.fin or ev.tag == .lazy_fcn or ev.tag == .filter_set or ev.tag == .undef) {
        return error.ShapeMismatch;
    }
    const vfp = try pool.value_fp(vid);
    if (try ctx.wbuf.find_ephem(pool, vid, vfp)) |lid| return lid;
    if (ctx.wbuf.ephem_fps.items.len >= 256) return error.ShapeMismatch;
    return ctx.wbuf.append_ephem(ctx.gpa, vid, vfp);
}

fn eval_live_atom_packed(
    job: *const LiveAtomJob,
    pg: *const general_bfs.PackedGraph,
    w_env: *eval.ModelEnv,
    vm: *general_ir.VmExec,
    wbuf: *packed_row.WorkerLeafBuf,
    plan: general_ir.LiveAtomPlan,
    s: u32,
) OomError!?bool {
    assert(s < job.state_count);
    assert(plan.entry != general_ir.invalid_pc);
    if (!plan.is_enabled) {
        return eval_live_plan_bool_packed(
            w_env,
            job.live_ir,
            vm,
            pg,
            plan.entry,
            s,
            null,
            false,
        );
    }
    var s_buf: [packed_row.max_flat_slots]packed_row.LeafId = undefined;
    const ljit = if (job.live_ir.packed_jit.buf.code_ptr != null) &job.live_ir.packed_jit else null;
    defer wbuf.clear_ephem();
    var ictx: LiveInternCtx = .{ .gpa = job.gpa, .leaves = &pg.leaves, .wbuf = wbuf };
    const interner: packed_row.LeafInterner = .{
        .ctx = @ptrCast(&ictx),
        .leaves = &pg.leaves,
        .intern_fn = intern_leaf_live_cb,
    };
    var pctx: general_ir.PackedExecCtx = .{
        .schema = &pg.schema,
        .leaves = &pg.leaves,
        .wbuf = wbuf,
        .interner = interner,
        .cur_slots = pg.read_row(s, &s_buf),
        .live_jit = ljit,
    };
    const res = try vm.exec_enabled_packed(
        &job.live_ir.model,
        plan.entry,
        w_env,
        &pctx,
        job.n_vars,
        plan.changed_vars[0..plan.changed_len],
        plan.enabled_plain,
    );
    if (res == .ok and !pctx.shape_mismatch) return res.ok;
    w_env.pool.err_msg.clearRetainingCapacity();
    return null;
}

fn eval_live_atom_one(
    job: *const LiveAtomJob,
    w_env: *eval.ModelEnv,
    vm: *general_ir.VmExec,
    wbuf: *packed_row.WorkerLeafBuf,
    plan: general_ir.LiveAtomPlan,
    s: u32,
) OomError!?bool {
    assert(s < job.state_count);
    assert(plan.entry != general_ir.invalid_pc);
    var mat_buf: [packed_row.max_vars]ValueId = undefined;
    const row = if (job.packed_graph) |pg| blk: {
        if (try eval_live_atom_packed(job, pg, w_env, vm, wbuf, plan, s)) |ok| return ok;
        break :blk pg.materialize_state(&w_env.pool, s, &mat_buf) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return null,
        };
    } else job.rows[@as(usize, s) * job.n_vars ..][0..job.n_vars];
    return exec_live_plan_row(vm, job.live_ir, plan, w_env, row, job.n_vars, null);
}

fn eval_live_atom_range(
    job: *LiveAtomJob,
    w_env: *eval.ModelEnv,
    vm: *general_ir.VmExec,
    wbuf: *packed_row.WorkerLeafBuf,
    w_start: u32,
    w_end: u32,
) OomError!void {
    assert(w_start <= w_end);
    assert(w_end <= job.words);
    assert(job.n_vars <= general_ir.max_mask_vars);
    var w: u32 = w_start;
    while (w < w_end) : (w += 1) {
        if (job.aborted.load(.acquire)) return;
        const s_base: u32 = w * 64;
        const rem: u32 = @min(64, job.state_count - s_base);
        for (job.eligible) |id| {
            if (job.atom_failed[id].load(.acquire)) continue;
            const plan = job.live_ir.atoms[id];
            var mask: u64 = 0;
            var bit: u32 = 0;
            var ok_all = true;
            while (bit < rem) : (bit += 1) {
                const ok = try eval_live_atom_one(job, w_env, vm, wbuf, plan, s_base + bit) orelse {
                    job.atom_failed[id].store(true, .release);
                    ok_all = false;
                    break;
                };
                if (ok) mask |= (@as(u64, 1) << @intCast(bit));
            }
            if (ok_all) job.slices[id][w] = mask;
        }
        w_env.reset_scratch();
    }
}

fn live_atom_worker(job: *LiveAtomJob, tid: u32) void {
    assert(tid < job.n_threads);
    assert(job.n_threads >= 1);
    const total_w: u64 = job.words;
    const w_start: u32 = @intCast((total_w * tid) / job.n_threads);
    const w_end: u32 = @intCast((total_w * (tid + 1)) / job.n_threads);
    if (w_start >= w_end or job.aborted.load(.acquire)) return;
    var w_env: eval.ModelEnv = undefined;
    eval.ModelEnv.init_worker(&w_env, job.gpa, job.master_env) catch |err| switch (err) {
        error.OutOfMemory => return job.record_oom(),
    };
    defer w_env.deinit_worker();
    var vm: general_ir.VmExec = .{ .memo_scale_shift = job.memo_shift };
    defer vm.deinit(job.gpa);
    var wbuf: packed_row.WorkerLeafBuf = .{};
    defer wbuf.deinit(job.gpa);
    eval_live_atom_range(job, &w_env, &vm, &wbuf, w_start, w_end) catch |err| switch (err) {
        error.OutOfMemory => job.record_oom(),
    };
}

fn live_atom_worker_cb(ctx_ptr: *anyopaque, tid: u32) void {
    const job: *LiveAtomJob = @ptrCast(@alignCast(ctx_ptr));
    if (tid >= job.n_threads) return;
    live_atom_worker(job, tid);
}

fn ensure_live_pool(
    gpa: Allocator,
    io: ?std.Io,
    pool_opt: *?WorkerPool,
    want: u32,
) OomError!bool {
    assert(want >= 2);
    assert(want <= max_general_workers);
    if (pool_opt.* == null) {
        pool_opt.* = try WorkerPool.init(gpa, want, io, worker_pool_mod.default_stack_size);
    }
    const active = try pool_opt.*.?.ensure_threads_best_effort();
    return active >= 1;
}

/// Runs the atom job on the shared `WorkerPool`; `false` when abandoned for non-memory limits.
fn run_live_atom_job(job: *LiveAtomJob, pool_opt: *?WorkerPool) OomError!bool {
    assert(job.n_threads >= 1);
    assert(job.n_threads <= max_general_workers);
    assert(job.words > 0);
    assert(job.eligible.len > 0);
    if (job.n_threads == 1) {
        live_atom_worker(job, 0);
    } else {
        if (!try ensure_live_pool(job.gpa, job.master_env.ctx.io, pool_opt, job.n_threads)) {
            return false;
        }
        const pool = &(pool_opt.*.?);
        job.n_threads = @min(job.n_threads, pool.worker_count);
        pool.dispatch(@ptrCast(job), live_atom_worker_cb);
    }
    if (job.oom.load(.acquire)) return error.OutOfMemory;
    return !job.aborted.load(.acquire);
}

fn build_live_atom_bits(
    run: Run,
    low: *const Lowered,
    graph: *const types.CsrGraph,
    rows: []const ValueId,
    packed_graph: ?*const general_bfs.PackedGraph,
    pool_opt: *?WorkerPool,
) OomError!LiveAtomBits {
    assert(packed_graph != null or rows.len == @as(usize, run.env.var_count()) * graph.state_count);
    assert(run.env.frozen);
    const is_wasm_t = builtin.target.cpu.arch == .wasm32 or builtin.target.os.tag == .freestanding;
    if (comptime is_wasm_t) return .{};
    const n_vars = run.env.var_count();
    const min_states: u32 = if (run.opts.workers > 1) 512 else 4096;
    if (graph.state_count < min_states or run.env.is_worker or
        run.env.view != null or n_vars > general_ir.max_mask_vars or
        low.live_ir.atoms.len == 0)
    {
        return .{};
    }
    var eligible: std.ArrayList(u32) = .empty;
    defer eligible.deinit(run.gpa);
    for (low.lw.atoms.items, 0..) |a, idx| {
        if (idx >= low.live_ir.atoms.len or a.what == .unchanged) continue;
        if (a.kind != .state_pred and a.kind != .enabled_angle) continue;
        if (low.live_ir.atoms[idx].entry == general_ir.invalid_pc) continue;
        try eligible.append(run.gpa, @intCast(idx));
    }
    if (eligible.items.len == 0) return .{};
    const words: u32 = @intCast((graph.state_count + 63) / 64);
    var bits: LiveAtomBits = .{ .slices = try run.gpa.alloc([]u64, low.lw.atoms.items.len) };
    @memset(bits.slices, &.{});
    errdefer bits.deinit(run.gpa);
    for (eligible.items) |id| {
        bits.slices[id] = try run.gpa.alloc(u64, words);
        @memset(bits.slices[id], 0);
    }
    const atom_failed = try run.gpa.alloc(std.atomic.Value(bool), low.lw.atoms.items.len);
    defer run.gpa.free(atom_failed);
    for (atom_failed) |*f| f.* = .init(false);
    run.env.reset_scratch();
    const n_threads: u32 = @intCast(
        @min(@as(u32, run.opts.workers), @min(words, max_general_workers)),
    );
    const memo_shift = general_ir.VmExec.memo_shift_for_workers(
        n_threads,
        run.opts.fp_mem_mib > 0,
    );
    var job: LiveAtomJob = .{
        .gpa = run.gpa,
        .master_env = run.env,
        .live_ir = &low.live_ir,
        .rows = rows,
        .packed_graph = packed_graph,
        .n_vars = n_vars,
        .state_count = graph.state_count,
        .words = words,
        .n_threads = n_threads,
        .memo_shift = memo_shift,
        .eligible = eligible.items,
        .slices = bits.slices,
        .atom_failed = atom_failed,
    };
    if (!try run_live_atom_job(&job, pool_opt)) {
        bits.deinit(run.gpa);
        return .{};
    }
    return prune_failed_atom_bits(run.gpa, &bits, eligible.items, atom_failed);
}

fn prune_failed_atom_bits(
    gpa: Allocator,
    bits: *LiveAtomBits,
    eligible: []const u32,
    atom_failed: []const std.atomic.Value(bool),
) LiveAtomBits {
    assert(bits.slices.len == atom_failed.len);
    assert(eligible.len <= bits.slices.len);
    var kept: usize = 0;
    for (eligible) |id| {
        if (atom_failed[id].load(.acquire)) {
            gpa.free(bits.slices[id]);
            bits.slices[id] = &.{};
        } else {
            kept += 1;
        }
    }
    if (kept == 0) {
        bits.deinit(gpa);
        return .{};
    }
    return bits.*;
}

const LiveGroupJob = struct {
    gpa: Allocator,
    master_env: *const eval.ModelEnv,
    low: *const Lowered,
    graph: *const types.CsrGraph,
    live: *const liveness.LiveGraph,
    rows: []const ValueId,
    packed_graph: ?*const general_bfs.PackedGraph,
    atom_bits: []const []const u64,
    n_vars: u32,
    memo_shift: u3,
    active_threads: u32,
    diameter: i64,
    next_group: std.atomic.Value(u32) = .init(0),
    best_group: std.atomic.Value(u32) = .init(invalid),
    lock: std.atomic.Mutex = .unlocked,
    win_group: u32 = invalid,
    win_cx: ?liveness.Counterexample = null,
    win_err: ?liveness.Error = null,
    win_err_text: []u8 = &.{},

    fn deinit(self: *LiveGroupJob) void {
        assert(self.win_group == invalid or self.win_cx != null or self.win_err != null);
        assert(self.n_vars == self.master_env.var_count());
        if (self.win_cx) |*cx| cx.deinit(self.gpa);
        if (self.win_err_text.len > 0) self.gpa.free(self.win_err_text);
        self.win_cx = null;
        self.win_err_text = &.{};
    }

    fn record_result(
        self: *LiveGroupJob,
        group: u32,
        cx_in: ?liveness.Counterexample,
        err_in: ?liveness.Error,
        err_msg: []const u8,
    ) void {
        assert((cx_in != null) != (err_in != null));
        assert(group < self.low.norm.groups.items.len);
        while (!self.lock.tryLock()) std.atomic.spinLoopHint();
        defer self.lock.unlock();
        if (group >= self.win_group) {
            if (cx_in) |c_in| {
                var c = c_in;
                c.deinit(self.gpa);
            }
            return;
        }
        if (self.win_cx) |*prev| prev.deinit(self.gpa);
        if (self.win_err_text.len > 0) self.gpa.free(self.win_err_text);
        self.win_group = group;
        self.win_cx = cx_in;
        self.win_err = err_in;
        self.win_err_text = if (err_in != null and err_msg.len > 0)
            self.gpa.dupe(u8, err_msg) catch &.{}
        else
            &.{};
        self.best_group.store(group, .release);
    }
};

fn live_group_worker(job: *LiveGroupJob) void {
    const total: u32 = @intCast(job.low.norm.groups.items.len);
    assert(total > 1);
    assert(job.live.state_count == job.graph.state_count);
    var w_env: eval.ModelEnv = undefined;
    eval.ModelEnv.init_worker(&w_env, job.gpa, job.master_env) catch {
        job.record_result(0, null, error.OutOfMemory, &.{});
        return;
    };
    defer w_env.deinit_worker();
    var vm: general_ir.VmExec = .{ .memo_scale_shift = job.memo_shift };
    defer vm.deinit(job.gpa);
    var err_text: std.ArrayList(u8) = .empty;
    defer err_text.deinit(job.gpa);
    var unch_cache: UnchFpCache = .{};
    defer unch_cache.deinit(job.gpa);
    const ctx: LiveCtx = .{
        .gpa = job.gpa,
        .env = &w_env,
        .rows = job.rows,
        .n = job.n_vars,
        .atoms = job.low.lw.atoms.items,
        .err_text = &err_text,
        .steps = null,
        .graph = job.graph,
        .diameter = job.diameter,
        .live_ir = &job.low.live_ir,
        .vm = &vm,
        .atom_bits = job.atom_bits,
        .packed_graph = job.packed_graph,
        .unch_cache = &unch_cache,
    };
    var runner = liveness.GroupRunner.init(
        job.gpa,
        &job.low.pool,
        job.graph,
        job.live,
        ctx.evaluator(),
    ) catch |err| {
        job.record_result(0, null, err, err_text.items);
        return;
    };
    defer runner.deinit();
    while (true) {
        const g = job.next_group.fetchAdd(1, .acq_rel);
        if (g >= total or g >= job.best_group.load(.acquire)) break;
        err_text.clearRetainingCapacity();
        const maybe_cx = runner.check_group(&job.low.norm, g) catch |err| {
            job.record_result(g, null, err, err_text.items);
            break;
        };
        if (maybe_cx) |cx| {
            job.record_result(g, cx, null, &.{});
            break;
        }
    }
}

fn live_group_worker_cb(ctx_ptr: *anyopaque, tid: u32) void {
    const job: *LiveGroupJob = @ptrCast(@alignCast(ctx_ptr));
    if (tid >= job.active_threads) return;
    live_group_worker(job);
}

fn check_rows_parallel(
    run: Run,
    low: *const Lowered,
    graph: *const types.CsrGraph,
    rows: []const ValueId,
    packed_graph: ?*const general_bfs.PackedGraph,
    atom_bits: []const []const u64,
    main_ctx: *const LiveCtx,
    err_text: *std.ArrayList(u8),
    pool_opt: *?WorkerPool,
    r: *types.CheckResult,
) OomError!void {
    assert(r.status == .ok);
    assert(low.norm.groups.items.len > 1);
    assert(run.opts.workers > 1);
    assert(!run.env.is_worker);
    const gpa = run.gpa;
    var live = liveness.LiveGraph.build(gpa, graph) catch |err|
        return live_failure(gpa, err, err_text.items, r);
    defer if (!run.opts.skip_teardown) live.deinit(gpa);
    {
        var pre = liveness.GroupRunner.init(
            gpa,
            &low.pool,
            graph,
            &live,
            main_ctx.evaluator(),
        ) catch |err| return live_failure(gpa, err, err_text.items, r);
        defer pre.deinit();
        pre.precheck_enabled() catch |err| return live_failure(gpa, err, err_text.items, r);
    }
    run.env.reset_scratch();
    const n_threads: u32 = @intCast(@min(
        @as(usize, run.opts.workers),
        @min(low.norm.groups.items.len, max_general_workers),
    ));
    const memo_shift = general_ir.VmExec.memo_shift_for_workers(
        n_threads,
        run.opts.fp_mem_mib > 0,
    );
    var job: LiveGroupJob = .{
        .gpa = gpa,
        .master_env = run.env,
        .low = low,
        .graph = graph,
        .live = &live,
        .rows = rows,
        .packed_graph = packed_graph,
        .atom_bits = atom_bits,
        .n_vars = run.env.var_count(),
        .memo_shift = memo_shift,
        .active_threads = n_threads,
        .diameter = main_ctx.diameter,
    };
    defer job.deinit();
    if (n_threads <= 1) {
        live_group_worker(&job);
    } else {
        _ = try ensure_live_pool(gpa, run.env.ctx.io, pool_opt, n_threads);
        const pool = &(pool_opt.*.?);
        job.active_threads = @min(n_threads, pool.worker_count);
        pool.dispatch(@ptrCast(&job), live_group_worker_cb);
    }
    if (job.win_err) |err| return live_failure(gpa, err, job.win_err_text, r);
    if (job.win_cx) |*cx| try report_violation(run, main_ctx, cx, r);
}

/// Checks the lowered formulas with the evaluator over the permanent state rows.
pub fn check_rows(
    run: Run,
    low: *Lowered,
    graph: *const types.CsrGraph,
    rows: []const ValueId,
    r: *types.CheckResult,
) OomError!void {
    if (graph.state_count >= 512) try low.live_ir.ensure_jit(run.gpa, &run.env.pool, null);
    var pool: ?WorkerPool = null;
    defer if (pool) |*p| p.deinit();
    var atom_bits = try build_live_atom_bits(run, low, graph, rows, null, &pool);
    defer if (!run.opts.skip_teardown) atom_bits.deinit(run.gpa);
    try check_rows_with_bits(run, low, graph, rows, null, atom_bits.slices, &pool, r);
}

fn init_live_vm(opts: types.CheckOptions) general_ir.VmExec {
    const ms = general_ir.VmExec.memo_shift_for_workers(@max(opts.workers, 1), opts.fp_mem_mib > 0);
    return .{ .memo_scale_shift = ms };
}

fn check_rows_with_bits(
    run: Run,
    low: *const Lowered,
    graph: *const types.CsrGraph,
    rows: []const ValueId,
    packed_graph: ?*const general_bfs.PackedGraph,
    atom_bits: []const []const u64,
    pool_opt: *?WorkerPool,
    r: *types.CheckResult,
) OomError!void {
    assert(r.status == .ok);
    assert(packed_graph != null or rows.len == @as(usize, run.env.var_count()) * graph.state_count);
    const gpa = run.gpa;
    var err_text: std.ArrayList(u8) = .empty;
    defer if (!run.opts.skip_teardown) err_text.deinit(gpa);
    var steps: ViewSteps = undefined;
    const has_view = run.env.view != null;
    if (has_view) try steps.init(gpa, run.env, graph, rows);
    defer if (has_view and !run.opts.skip_teardown) steps.deinit();
    var max_lvl: u32 = 0;
    for (graph.level) |lv| max_lvl = @max(max_lvl, lv);
    var vm = init_live_vm(run.opts);
    defer if (!run.opts.skip_teardown) vm.deinit(gpa);
    var unch_cache: UnchFpCache = .{};
    defer if (!run.opts.skip_teardown) unch_cache.deinit(gpa);
    const ctx: LiveCtx = .{
        .gpa = gpa,
        .env = run.env,
        .rows = rows,
        .n = run.env.var_count(),
        .atoms = low.lw.atoms.items,
        .err_text = &err_text,
        .steps = if (has_view) &steps else null,
        .graph = graph,
        .diameter = @intCast(max_lvl),
        .live_ir = &low.live_ir,
        .vm = &vm,
        .atom_bits = atom_bits,
        .packed_graph = packed_graph,
        .unch_cache = &unch_cache,
    };
    if (can_check_rows_parallel(run, low, has_view)) {
        return check_rows_parallel(
            run,
            low,
            graph,
            rows,
            packed_graph,
            atom_bits,
            &ctx,
            &err_text,
            pool_opt,
            r,
        );
    }
    const ev = ctx.evaluator();
    const verdict = liveness.check_liveness(gpa, &low.pool, &low.norm, graph, ev) catch |err|
        return live_failure(gpa, err, err_text.items, r);
    switch (verdict) {
        .satisfied => return,
        .violated => |cx_in| {
            var cx = cx_in;
            defer cx.deinit(gpa);
            try report_violation(run, &ctx, &cx, r);
        },
    }
}

fn can_check_rows_parallel(run: Run, low: *const Lowered, has_view: bool) bool {
    assert(run.env.frozen);
    assert(run.opts.workers >= 1);
    if (comptime (builtin.target.cpu.arch == .wasm32 or builtin.target.os.tag == .freestanding)) {
        return false;
    }
    return run.opts.workers > 1 and low.norm.groups.items.len > 1 and !run.env.is_worker and
        run.env.compiled.parallel_safe and !has_view;
}
