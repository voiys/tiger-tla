//! Parallel liveness atom/action bitset precomputation (dynamic `fetchAdd` morsels)
//! and multi-group parallel checking (`LiveGroupJob`).
//!
//! Extracted from `pipeline_live_rows.zig` as a sibling `.pipeline` module.
//! No function here calls itself.
const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const eval = @import("eval.zig");
const fpset_mod = @import("general_bfs_fpset.zig");
const general_bfs = @import("general_bfs.zig");
const general_ir = @import("general_ir.zig");
const ir_mask = @import("general_ir_mask.zig");
const intern = @import("intern.zig");
const liveness = @import("liveness.zig");
const packed_row = @import("packed_row.zig");
const pipe_base = @import("pipeline_base.zig");
const pipe_live_ctx = @import("pipeline_live_ctx.zig");
const pipe_live_report = @import("pipeline_live_report.zig");
const pipe_lowered = @import("pipeline_lowered.zig");
const types = @import("types.zig");
const value = @import("value.zig");
const worker_pool_mod = @import("worker_pool.zig");

const Allocator = std.mem.Allocator;
const ValueId = value.ValueId;
const WorkerPool = worker_pool_mod.WorkerPool;
const max_general_workers = fpset_mod.max_general_workers;
const invalid = intern.invalid_id;
const OomError = pipe_base.OomError;
const live_failure = pipe_base.live_failure;
const Run = pipe_lowered.Run;
const Lowered = pipe_lowered.Lowered;
const UnchFpCache = pipe_live_ctx.UnchFpCache;
const LiveCtx = pipe_live_ctx.LiveCtx;
const eval_live_plan_one = pipe_live_ctx.eval_live_plan_one;
const report_violation = pipe_live_report.report_violation;

pub const is_wasm_target: bool =
    builtin.target.cpu.arch == .wasm32 or builtin.target.os.tag == .freestanding;

pub fn morsel_words_for(words: u32, n_threads: u32) u32 {
    assert(words > 0);
    assert(n_threads >= 1);
    const nt: u64 = n_threads;
    if (words >= nt * 16) return 8;
    if (words >= nt * 4) return 2;
    return 1;
}

/// Binary-searches monotonic `edge_start[0..state_count + 1]` for the source state of `edge`.
pub fn find_src_for_edge(edge_start: []const u32, edge: u32) u32 {
    assert(edge_start.len >= 2);
    assert(edge < edge_start[edge_start.len - 1]);
    var lo: usize = 0;
    var hi: usize = edge_start.len - 1;
    while (lo + 1 < hi) {
        const mid = lo + (hi - lo) / 2;
        if (edge_start[mid] <= edge) lo = mid else hi = mid;
    }
    assert(edge >= edge_start[lo]);
    assert(edge < edge_start[lo + 1]);
    return @intCast(lo);
}

/// Precomputed per-atom 1-bit-per-state (or per-edge) bitsets indexed by `ext_id`.
pub const LiveBits = struct {
    slices: [][]u64 = &.{},

    pub fn deinit(self: *LiveBits, gpa: Allocator) void {
        assert(self.slices.len <= std.math.maxInt(u32));
        for (self.slices) |sl| if (sl.len > 0) gpa.free(sl);
        if (self.slices.len > 0) gpa.free(self.slices);
        self.slices = &.{};
        assert(self.slices.len == 0);
    }
};

const LiveAtomJob = struct {
    gpa: Allocator,
    master_env: *const eval.ModelEnv,
    live_ir: *const general_ir.LiveCompiled,
    low: ?*const Lowered = null,
    live: ?*const liveness.LiveGraph = null,
    rows: []const ValueId,
    packed_graph: ?*const general_bfs.PackedGraph = null,
    n_vars: u32,
    item_count: u32,
    first_word: u32 = 0,
    first_bit: u32 = 0,
    words: u32,
    n_threads: u32,
    morsel_words: u32,
    memo_shift: u3,
    is_action: bool = false,
    eligible: []const u32,
    slices: [][]u64,
    atom_failed: []std.atomic.Value(bool),
    next_word: std.atomic.Value(u32) align(std.atomic.cache_line) = .init(0),
    aborted: std.atomic.Value(bool) align(std.atomic.cache_line) = .init(false),
    eval_failed: std.atomic.Value(bool) align(std.atomic.cache_line) = .init(false),
    oom: std.atomic.Value(bool) align(std.atomic.cache_line) = .init(false),

    fn record_oom(self: *LiveAtomJob) void {
        assert(self.n_threads >= 1);
        assert(self.words > 0);
        self.oom.store(true, .release);
        self.aborted.store(true, .release);
        assert(self.aborted.load(.acquire));
    }
};

fn eval_safety_atom_one(
    job: *LiveAtomJob,
    w_env: *eval.ModelEnv,
    vm: *general_ir.VmExec,
    wbuf: *packed_row.WorkerLeafBuf,
    id: u32,
    src: u32,
) error{ OutOfMemory, EvalFailed }!bool {
    if (id < job.live_ir.atoms.len) {
        const plan = job.live_ir.atoms[id];
        if (plan.entry != general_ir.invalid_pc) {
            if (try eval_live_plan_one(
                job.gpa,
                job.live_ir,
                vm,
                job.packed_graph,
                job.rows,
                w_env,
                wbuf,
                plan,
                job.n_vars,
                src,
                null,
            )) |ok| return ok;
        }
    }
    const a = job.low.?.lw.atoms.items[id];
    const p: eval.Pred = .{ .name = a.name, .node = a.node, .env = a.env };
    var rbuf: [packed_row.max_vars]ValueId = undefined;
    const sr = if (job.packed_graph) |pg|
        try pg.materialize_state(&w_env.pool, src, &rbuf)
    else
        job.rows[@as(usize, src) * job.n_vars ..][0..job.n_vars];
    return w_env.eval_pred(p, sr, null);
}

fn eval_word_atoms(
    job: *LiveAtomJob,
    w_env: *eval.ModelEnv,
    vm: *general_ir.VmExec,
    wbuf: *packed_row.WorkerLeafBuf,
    w: u32,
    base: u32,
    rem: u32,
    srcs: []const u32,
) OomError!void {
    assert(w < job.words);
    assert(rem <= 64);
    assert(!job.is_action or srcs.len == rem);
    const start_bit: u32 = if (job.low != null and w == job.first_word) job.first_bit else 0;
    const keep: u64 = if (start_bit == 0) 0 else (@as(u64, 1) << @intCast(start_bit)) - 1;
    for (job.eligible) |id| {
        if (job.aborted.load(.acquire)) return;
        if (job.low == null and job.atom_failed[id].load(.acquire)) continue;
        var mask: u64 = if (job.low != null) job.slices[id][w] & keep else 0;
        var bit: u32 = start_bit;
        var ok_all = true;
        while (bit < rem) : (bit += 1) {
            const src = if (job.is_action) srcs[bit] else base + bit;
            const ok = if (job.low != null)
                eval_safety_atom_one(job, w_env, vm, wbuf, id, src) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => {
                        job.eval_failed.store(true, .release);
                        job.aborted.store(true, .release);
                        return;
                    },
                }
            else blk: {
                const dst: ?u32 = if (job.is_action) job.live.?.edge_to[base + bit] else null;
                break :blk try eval_live_plan_one(
                    job.gpa,
                    job.live_ir,
                    vm,
                    job.packed_graph,
                    job.rows,
                    w_env,
                    wbuf,
                    job.live_ir.atoms[id],
                    job.n_vars,
                    src,
                    dst,
                ) orelse {
                    job.atom_failed[id].store(true, .release);
                    ok_all = false;
                    break;
                };
            };
            if (ok) mask |= (@as(u64, 1) << @intCast(bit));
            if (job.low != null and w_env.pool.scratch_count() >= 4096) w_env.reset_scratch();
        }
        if (ok_all) job.slices[id][w] = mask;
    }
}

fn eval_live_range(
    job: *LiveAtomJob,
    w_env: *eval.ModelEnv,
    vm: *general_ir.VmExec,
    wbuf: *packed_row.WorkerLeafBuf,
    w_start: u32,
    w_end: u32,
) OomError!void {
    assert(w_start < w_end);
    assert(w_end <= job.words);
    var src_buf: [64]u32 = undefined;
    var s_cur: u32 = if (job.is_action)
        find_src_for_edge(job.live.?.edge_start, w_start * 64)
    else
        0;
    var w: u32 = w_start;
    while (w < w_end) : (w += 1) {
        if (job.aborted.load(.acquire)) return;
        const base: u32 = w * 64;
        const rem: u32 = @min(64, job.item_count - base);
        if (job.is_action) {
            const es = job.live.?.edge_start;
            var b: u32 = 0;
            while (b < rem) : (b += 1) {
                while (base + b >= es[s_cur + 1]) s_cur += 1;
                src_buf[b] = s_cur;
            }
        }
        try eval_word_atoms(job, w_env, vm, wbuf, w, base, rem, src_buf[0..rem]);
        w_env.reset_scratch();
    }
}

fn live_atom_worker_cb(ctx_ptr: *anyopaque, tid: u32) void {
    const job: *LiveAtomJob = @ptrCast(@alignCast(ctx_ptr));
    if (tid >= job.n_threads or job.aborted.load(.acquire)) return;
    assert(job.morsel_words >= 1);
    var w_env: eval.ModelEnv = undefined;
    eval.ModelEnv.init_worker(&w_env, job.gpa, job.master_env) catch return job.record_oom();
    defer w_env.deinit_worker();
    var vm: general_ir.VmExec = .{ .memo_scale_shift = job.memo_shift };
    defer vm.deinit(job.gpa);
    var wbuf: packed_row.WorkerLeafBuf = .{};
    defer wbuf.deinit(job.gpa);
    while (true) {
        if (job.aborted.load(.acquire)) return;
        const w_start = job.next_word.fetchAdd(job.morsel_words, .monotonic);
        if (w_start >= job.words) return;
        const w_end = @min(w_start + job.morsel_words, job.words);
        eval_live_range(job, &w_env, &vm, &wbuf, w_start, w_end) catch return job.record_oom();
    }
}

pub fn ensure_live_pool(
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
    return (try pool_opt.*.?.ensure_threads_best_effort()) >= 1;
}

fn run_live_bit_job(job: *LiveAtomJob, pool_opt: *?WorkerPool) OomError!bool {
    assert(job.n_threads >= 1);
    assert(job.n_threads <= max_general_workers);
    assert(job.words > 0);
    assert(job.eligible.len > 0);
    if (job.n_threads == 1) {
        live_atom_worker_cb(@ptrCast(job), 0);
    } else {
        if (!try ensure_live_pool(job.gpa, job.master_env.ctx.io, pool_opt, job.n_threads)) {
            return false;
        }
        const pool = &(pool_opt.*.?);
        job.n_threads = @min(job.n_threads, pool.worker_count);
        job.morsel_words = morsel_words_for(job.words - job.first_word, job.n_threads);
        pool.dispatch(@ptrCast(job), live_atom_worker_cb);
    }
    if (job.oom.load(.acquire)) return error.OutOfMemory;
    return !job.aborted.load(.acquire);
}

pub fn collect_safety_atoms(
    gpa: Allocator,
    pool: *const liveness.TempExprPool,
    tab: *const liveness.Tableau,
    slot: []u32,
    ids: *std.ArrayList(u32),
) OomError!void {
    var stk: std.ArrayList(liveness.TempId) = .empty;
    defer stk.deinit(gpa);
    for (0..tab.particles.items.len) |pi| {
        for (tab.preds_of(@intCast(pi))) |root| {
            stk.clearRetainingCapacity();
            try stk.append(gpa, root);
            while (stk.pop()) |id| {
                const nd = pool.node(id);
                switch (nd.kind) {
                    .bool_const => {},
                    .atom => {
                        const eid = pool.atoms.items[nd.a].ext_id;
                        if (slot[eid] == invalid) {
                            slot[eid] = @intCast(ids.items.len);
                            try ids.append(gpa, eid);
                        }
                    },
                    .not_op, .eventually, .always => try stk.append(gpa, nd.a),
                    .and_op, .or_op => try stk.appendSlice(gpa, pool.kids_of(id)),
                }
            }
        }
    }
}

pub fn safety_atoms_parallel_safe(run: Run, low: *const Lowered, ids: []const u32) bool {
    for (ids) |id| {
        if (id >= low.lw.atoms.items.len) return false;
        const a = low.lw.atoms.items[id];
        if (a.what == .unchanged or a.kind == .action_pred) return false;
        const mi = ir_mask.MaskAnalyzer.analyze(run.env, a.node, a.env, false);
        if (!mi.parallel_safe or !mi.closed) return false;
    }
    return true;
}

pub const FillSafetyOutcome = enum { ok, eval_failed, pool_failed };

pub fn fill_safety_atom_bits(
    run: Run,
    low: *const Lowered,
    rows: []const ValueId,
    packed_graph: ?*const general_bfs.PackedGraph,
    pool_opt: *?WorkerPool,
    eligible: []const u32,
    slices: [][]u64,
    prev_states: u32,
    state_count: u32,
) OomError!FillSafetyOutcome {
    assert(state_count > prev_states);
    assert(eligible.len > 0);
    const words: u32 = @intCast((@as(u64, state_count) + 63) / 64);
    const fw: u32 = prev_states >> 6;
    const span: u32 = words - fw;
    const nt: u32 = @intCast(@min(run.opts.workers, @min(span, max_general_workers)));
    run.env.reset_scratch();
    var job: LiveAtomJob = .{
        .gpa = run.gpa,
        .master_env = run.env,
        .live_ir = &low.live_ir,
        .low = low,
        .rows = rows,
        .packed_graph = packed_graph,
        .n_vars = run.env.var_count(),
        .item_count = state_count,
        .first_word = fw,
        .first_bit = prev_states & 63,
        .words = words,
        .n_threads = nt,
        .morsel_words = morsel_words_for(span, nt),
        .memo_shift = general_ir.VmExec.memo_shift_for_workers(nt, run.opts.fp_mem_mib > 0),
        .eligible = eligible,
        .slices = slices,
        .atom_failed = &.{},
        .next_word = .init(fw),
    };
    const ok = try run_live_bit_job(&job, pool_opt);
    if (job.eval_failed.load(.acquire)) return .eval_failed;
    return if (ok) .ok else .pool_failed;
}

fn build_bits_common(
    run: Run,
    low: *const Lowered,
    live: ?*const liveness.LiveGraph,
    rows: []const ValueId,
    packed_graph: ?*const general_bfs.PackedGraph,
    pool_opt: *?WorkerPool,
    item_count: u32,
    is_action: bool,
    eligible: []const u32,
) OomError!LiveBits {
    assert(item_count > 0);
    assert(eligible.len > 0);
    const words: u32 = @intCast((@as(u64, item_count) + 63) / 64);
    var bits: LiveBits = .{ .slices = try run.gpa.alloc([]u64, low.lw.atoms.items.len) };
    @memset(bits.slices, &.{});
    errdefer bits.deinit(run.gpa);
    for (eligible) |id| {
        bits.slices[id] = try run.gpa.alloc(u64, words);
        @memset(bits.slices[id], 0);
    }
    const failed = try run.gpa.alloc(std.atomic.Value(bool), low.lw.atoms.items.len);
    defer run.gpa.free(failed);
    for (failed) |*f| f.* = .init(false);
    run.env.reset_scratch();
    const nt: u32 = @intCast(@min(run.opts.workers, @min(words, max_general_workers)));
    var job: LiveAtomJob = .{
        .gpa = run.gpa,
        .master_env = run.env,
        .live_ir = &low.live_ir,
        .live = live,
        .rows = rows,
        .packed_graph = packed_graph,
        .n_vars = run.env.var_count(),
        .item_count = item_count,
        .words = words,
        .n_threads = nt,
        .morsel_words = morsel_words_for(words, nt),
        .memo_shift = general_ir.VmExec.memo_shift_for_workers(nt, run.opts.fp_mem_mib > 0),
        .is_action = is_action,
        .eligible = eligible,
        .slices = bits.slices,
        .atom_failed = failed,
    };
    if (!try run_live_bit_job(&job, pool_opt)) {
        bits.deinit(run.gpa);
        return .{};
    }
    var kept: usize = 0;
    for (eligible) |id| {
        if (!failed[id].load(.acquire)) {
            kept += 1;
            continue;
        }
        run.gpa.free(bits.slices[id]);
        bits.slices[id] = &.{};
    }
    if (kept == 0) {
        bits.deinit(run.gpa);
        return .{};
    }
    return bits;
}

pub fn build_live_atom_bits(
    run: Run,
    low: *const Lowered,
    graph: *const types.CsrGraph,
    rows: []const ValueId,
    packed_graph: ?*const general_bfs.PackedGraph,
    pool_opt: *?WorkerPool,
) OomError!LiveBits {
    assert(packed_graph != null or rows.len == @as(usize, run.env.var_count()) * graph.state_count);
    assert(run.env.frozen);
    if (comptime is_wasm_target) return .{};
    const min_states: u32 = if (run.opts.workers > 1) 512 else 4096;
    if (graph.state_count < min_states or run.env.is_worker or run.env.view != null or
        run.env.var_count() > general_ir.max_mask_vars or low.live_ir.atoms.len == 0) return .{};
    var eligible: std.ArrayList(u32) = .empty;
    defer eligible.deinit(run.gpa);
    for (low.lw.atoms.items, 0..) |a, idx| {
        if (idx >= low.live_ir.atoms.len or a.what == .unchanged) continue;
        if (a.kind != .state_pred and a.kind != .enabled_angle) continue;
        if (low.live_ir.atoms[idx].entry == general_ir.invalid_pc) continue;
        try eligible.append(run.gpa, @intCast(idx));
    }
    if (eligible.items.len == 0) return .{};
    const sc = graph.state_count;
    const el = eligible.items;
    return build_bits_common(run, low, null, rows, packed_graph, pool_opt, sc, false, el);
}

pub fn build_live_action_bits_min(
    run: Run,
    low: *const Lowered,
    graph: *const types.CsrGraph,
    live: *const liveness.LiveGraph,
    rows: []const ValueId,
    packed_graph: ?*const general_bfs.PackedGraph,
    pool_opt: *?WorkerPool,
    min_edges: u32,
) OomError!LiveBits {
    assert(live.state_count == graph.state_count);
    assert(run.env.frozen);
    const ec = live.edge_count();
    const ok_env = !is_wasm_target and low.norm.branch_count() > 0 and run.env.view == null and
        graph.sym_succ_rows.len == 0 and !run.env.is_worker and
        run.env.var_count() <= general_ir.max_mask_vars and low.live_ir.atoms.len > 0;
    if (!ok_env or ec < min_edges) return .{};
    var eligible: std.ArrayList(u32) = .empty;
    defer eligible.deinit(run.gpa);
    for (low.lw.atoms.items, 0..) |a, idx| {
        if (idx >= low.live_ir.atoms.len or a.what == .unchanged or a.kind != .action_pred) {
            continue;
        }
        const plan = low.live_ir.atoms[idx];
        if (plan.entry == general_ir.invalid_pc or plan.is_enabled or plan.is_value) continue;
        try eligible.append(run.gpa, @intCast(idx));
    }
    if (eligible.items.len == 0) return .{};
    const el = eligible.items;
    return build_bits_common(run, low, live, rows, packed_graph, pool_opt, ec, true, el);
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
    action_bits: []const []const u64,
    n_vars: u32,
    memo_shift: u3,
    active_threads: u32,
    diameter: i64,
    next_group: std.atomic.Value(u32) = .init(0),
    best_group: std.atomic.Value(u32) = .init(invalid),
    win_claim: std.atomic.Value(bool) align(std.atomic.cache_line) = .init(false),
    oom: std.atomic.Value(bool) align(std.atomic.cache_line) = .init(false),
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

    pub fn record_result(
        self: *LiveGroupJob,
        group: u32,
        cx_in: ?liveness.Counterexample,
        err_in: ?liveness.Error,
        err_msg: []const u8,
    ) void {
        assert((cx_in != null) != (err_in != null));
        assert(group < self.low.norm.groups.items.len);
        while (self.win_claim.cmpxchgWeak(false, true, .acq_rel, .acquire) != null) {
            std.atomic.spinLoopHint();
        }
        defer self.win_claim.store(false, .release);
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
            self.gpa.dupe(u8, err_msg) catch blk: {
                self.oom.store(true, .release);
                break :blk &.{};
            }
        else
            &.{};
        self.best_group.store(group, .release);
    }
};

fn live_group_worker_cb(ctx_ptr: *anyopaque, tid: u32) void {
    const job: *LiveGroupJob = @ptrCast(@alignCast(ctx_ptr));
    if (tid >= job.active_threads) return;
    const total: u32 = @intCast(job.low.norm.groups.items.len);
    assert(total > 1);
    assert(job.live.state_count == job.graph.state_count);
    var w_env: eval.ModelEnv = undefined;
    eval.ModelEnv.init_worker(&w_env, job.gpa, job.master_env) catch
        return job.record_result(0, null, error.OutOfMemory, &.{});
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
        .graph = job.graph,
        .diameter = job.diameter,
        .live_ir = &job.low.live_ir,
        .vm = &vm,
        .atom_bits = job.atom_bits,
        .action_bits = job.action_bits,
        .packed_graph = job.packed_graph,
        .unch_cache = &unch_cache,
    };
    var runner = liveness.GroupRunner.init(
        job.gpa,
        &job.low.pool,
        job.graph,
        job.live,
        ctx.evaluator(),
    ) catch |err| return job.record_result(0, null, err, err_text.items);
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

pub fn check_rows_parallel(
    run: Run,
    low: *const Lowered,
    graph: *const types.CsrGraph,
    live: *const liveness.LiveGraph,
    rows: []const ValueId,
    packed_graph: ?*const general_bfs.PackedGraph,
    atom_bits: []const []const u64,
    action_bits: []const []const u64,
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
    const ev = main_ctx.evaluator();
    var pre = liveness.GroupRunner.init(gpa, &low.pool, graph, live, ev) catch |err|
        return live_failure(gpa, err, err_text.items, r);
    pre.precheck_atoms(&low.norm) catch |err| {
        pre.deinit();
        return live_failure(gpa, err, err_text.items, r);
    };
    pre.deinit();
    run.env.reset_scratch();
    const max_w = max_general_workers;
    const nt: u32 = @intCast(@min(run.opts.workers, @min(low.norm.groups.items.len, max_w)));
    var job: LiveGroupJob = .{
        .gpa = gpa,
        .master_env = run.env,
        .low = low,
        .graph = graph,
        .live = live,
        .rows = rows,
        .packed_graph = packed_graph,
        .atom_bits = atom_bits,
        .action_bits = action_bits,
        .n_vars = run.env.var_count(),
        .memo_shift = general_ir.VmExec.memo_shift_for_workers(nt, run.opts.fp_mem_mib > 0),
        .active_threads = nt,
        .diameter = main_ctx.diameter,
    };
    defer job.deinit();
    if (nt <= 1) {
        live_group_worker_cb(@ptrCast(&job), 0);
    } else {
        _ = try ensure_live_pool(gpa, run.env.ctx.io, pool_opt, nt);
        const pool = &(pool_opt.*.?);
        job.active_threads = @min(nt, pool.worker_count);
        pool.dispatch(@ptrCast(&job), live_group_worker_cb);
    }
    if (job.oom.load(.acquire)) return error.OutOfMemory;
    if (job.win_err) |err| return live_failure(gpa, err, job.win_err_text, r);
    if (job.win_cx) |*cx| try report_violation(run, main_ctx, cx, r);
}
