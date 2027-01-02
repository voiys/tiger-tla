//! Parallel liveness atom/action bitset precomputation (dynamic `fetchAdd` morsels)
//! and multi-group parallel checking (`LiveGroupJob`).
//!
//! Extracted from `pipeline_live_rows.zig` as a sibling `.pipeline` module.
//! No function here calls itself.
const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const Projection = @import("pipeline_live_enabled_opt.zig").Projection;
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
    return find_src(edge_start, edge, false);
}

fn find_src(edge_start: []const u32, edge: u32, borrowed: bool) u32 {
    assert(edge_start.len >= 2);
    assert(edge < edge_start[edge_start.len - 1] + if (borrowed) edge_start.len - 1 else 0);
    var lo: usize = 0;
    var hi: usize = edge_start.len - 1;
    while (lo + 1 < hi) {
        const mid = lo + (hi - lo) / 2;
        if (edge_start[mid] + (if (borrowed) mid else 0) <= edge) lo = mid else hi = mid;
    }
    assert(edge >= edge_start[lo]);
    assert(edge < edge_start[lo + 1] + if (borrowed) lo + 1 else 0);
    return @intCast(lo);
}

/// Precomputed per-atom 1-bit-per-state (or per-edge) bitsets indexed by `ext_id`.
pub const LiveBits = struct {
    slices: [][]u64 = &.{},
    word_valid: [][]u64 = &.{},

    partial: []liveness.BitTable.Partial = &.{},

    pub fn view(self: *const LiveBits) liveness.BitTable {
        assert(self.slices.len <= std.math.maxInt(u32));
        assert(self.partial.len == 0 or self.partial.len == self.slices.len);
        return .{ .slices = self.slices, .partial = self.partial };
    }

    pub fn deinit(self: *LiveBits, gpa: Allocator) void {
        assert(self.slices.len <= std.math.maxInt(u32));
        for (self.slices) |sl| gpa.free(sl);
        for (self.word_valid) |sl| gpa.free(sl);
        for (self.partial) |row| gpa.free(row.bits);
        gpa.free(self.partial);
        gpa.free(self.slices);
        gpa.free(self.word_valid);
        self.* = .{};
        assert(self.slices.len == 0);
    }

    pub fn init(gpa: Allocator, n: usize, eligible: []const u32, words: u32) OomError!LiveBits {
        assert(words > 0);
        assert(eligible.len <= n);
        var bits: LiveBits = .{ .slices = try gpa.alloc([]u64, n) };
        @memset(bits.slices, &.{});
        errdefer bits.deinit(gpa);
        bits.word_valid = try gpa.alloc([]u64, n);
        @memset(bits.word_valid, &.{});
        for (eligible) |id| {
            bits.slices[id] = try gpa.alloc(u64, words);
            bits.word_valid[id] = try gpa.alloc(u64, (words + 63) / 64);
            // The table is private until all workers join. A successful job visited every
            // word, so only null results need a shared write. Aborted jobs are discarded.
            const valid = bits.word_valid[id];
            @memset(valid, std.math.maxInt(u64));
            valid[valid.len - 1] >>= @truncate(0 -% words);
        }
        return bits;
    }

    pub fn finish(self: *LiveBits, gpa: Allocator, eligible: []const u32) OomError!void {
        assert(self.word_valid.len == self.slices.len);
        var kept = false;
        for (eligible) |id| {
            var completed: usize = 0;
            for (self.word_valid[id]) |v| completed += @popCount(v);
            assert(completed <= self.slices[id].len);
            if (completed != 0) kept = true;
            if (completed == 0 or completed == self.slices[id].len) {
                gpa.free(self.word_valid[id]);
                self.word_valid[id] = &.{};
            } else {
                if (self.partial.len == 0) {
                    self.partial = try gpa.alloc(liveness.BitTable.Partial, self.slices.len);
                    @memset(self.partial, .{});
                }
                self.partial[id] = .{ .bits = self.slices[id], .valid = self.word_valid[id] };
                self.slices[id] = &.{};
            }
            if (completed == 0) {
                gpa.free(self.slices[id]);
                self.slices[id] = &.{};
            }
        }
        if (self.partial.len == 0) {
            gpa.free(self.word_valid);
            self.word_valid = &.{};
        }
        if (!kept) self.deinit(gpa);
    }
};

pub fn mark_incomplete(valid: []u64, word: u32, parallel: bool) void {
    assert(valid.len > 0);
    assert(word >> 6 < valid.len);
    const ptr = &valid[word >> 6];
    const bit = @as(u64, 1) << @truncate(word);
    if (is_wasm_target or !parallel) {
        ptr.* &= ~bit;
    } else {
        _ = @atomicRmw(u64, ptr, .And, ~bit, .release);
    }
}

const atom_bail_fails: u32 = 4;
const atom_has_pass: u32 = 0x8000_0000;
pub const atom_abandoned: u32 = 0x4000_0000;

pub fn note_atom_word_pass(state: *std.atomic.Value(u32)) void {
    assert(atom_has_pass != atom_abandoned);
    assert(atom_bail_fails < atom_abandoned);
    if ((state.load(.monotonic) & atom_has_pass) == 0) {
        _ = state.fetchOr(atom_has_pass, .monotonic);
    }
}

pub fn note_atom_word_fail(state: *std.atomic.Value(u32)) void {
    assert(atom_bail_fails >= 1);
    assert(atom_has_pass != 0);
    var cur = state.load(.monotonic);
    while ((cur & (atom_has_pass | atom_abandoned)) == 0) {
        const next = if (cur + 1 >= atom_bail_fails) atom_abandoned else cur + 1;
        cur = state.cmpxchgWeak(cur, next, .acq_rel, .monotonic) orelse return;
    }
}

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
    word_valid: [][]u64 = &.{},
    atom_state: []std.atomic.Value(u32) = &.{},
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
                null,
                id,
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

const Endpoints = struct { src: u32, dst: u32 };

fn eval_word_atoms(
    ids: []const u32,
    cache: ?*Projection,
    job: *LiveAtomJob,
    w_env: *eval.ModelEnv,
    vm: *general_ir.VmExec,
    wbuf: *packed_row.WorkerLeafBuf,
    w: u32,
    base: u32,
    rem: u32,
    edges: []const Endpoints,
) OomError!void {
    assert(w < job.words);
    assert(rem <= 64);
    assert(!job.is_action or edges.len == rem);
    const start_bit: u32 = if (job.low != null and w == job.first_word) job.first_bit else 0;
    const keep: u64 = if (start_bit == 0) 0 else (@as(u64, 1) << @intCast(start_bit)) - 1;
    for (ids) |id| {
        if (job.aborted.load(.acquire)) return;
        if (job.low == null and (job.atom_state[id].load(.acquire) & atom_abandoned) != 0) continue;
        var mask: u64 = if (job.low != null) job.slices[id][w] & keep else 0;
        var bit: u32 = start_bit;
        var ok_all = true;
        while (bit < rem) : (bit += 1) {
            const src = if (job.is_action) edges[bit].src else base + bit;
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
                const dst: ?u32 = if (job.is_action) edges[bit].dst else null;
                break :blk try eval_live_plan_one(
                    cache,
                    id,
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
                    ok_all = false;
                    break;
                };
            };
            if (ok) mask |= (@as(u64, 1) << @intCast(bit));
            if (job.low != null and w_env.pool.scratch_count() >= 4096) w_env.reset_scratch();
        }
        if (ok_all) {
            job.slices[id][w] = mask;
            if (job.low == null) note_atom_word_pass(&job.atom_state[id]);
        } else {
            assert(job.low == null);
            mark_incomplete(job.word_valid[id], w, job.n_threads > 1);
            note_atom_word_fail(&job.atom_state[id]);
        }
    }
}

fn eval_live_range(
    cache: ?*Projection,
    job: *LiveAtomJob,
    w_env: *eval.ModelEnv,
    vm: *general_ir.VmExec,
    wbuf: *packed_row.WorkerLeafBuf,
    w_start: u32,
    w_end: u32,
) OomError!void {
    assert(w_start < w_end);
    assert(w_end <= job.words);
    var edges: [64]Endpoints = undefined;
    var s_cur: u32 = if (job.is_action)
        find_src(job.live.?.edge_start, w_start * 64, job.live.?.borrowed)
    else
        0;
    var w: u32 = w_start;
    while (w < w_end) : (w += 1) {
        if (job.aborted.load(.acquire)) return;
        const base: u32 = w * 64;
        const rem: u32 = @min(64, job.item_count - base);
        if (job.is_action) {
            const live = job.live.?;
            var b: u32 = 0;
            while (b < rem) : (b += 1) {
                while (base + b >= live.edge_begin(s_cur + 1)) s_cur += 1;
                // Resolve virtual stutters once per edge across all eligible predicates.
                edges[b] = .{ .src = s_cur, .dst = live.edge_dst(s_cur, base + b) };
            }
        }
        try eval_word_atoms(
            job.eligible,
            cache,
            job,
            w_env,
            vm,
            wbuf,
            w,
            base,
            rem,
            edges[0..rem],
        );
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
    var cache: Projection = .{};
    defer cache.deinit(job.gpa);
    var wbuf: packed_row.WorkerLeafBuf = .{};
    defer wbuf.deinit(job.gpa);
    while (true) {
        // With many obligations give each worker contiguous rows of the same
        // atom. This keeps independent projections from evicting each other.
        if (job.low == null and !job.is_action and job.packed_graph != null and
            job.eligible.len >= @max(32, 4 * job.n_threads))
        {
            const i = job.next_word.fetchAdd(1, .monotonic);
            if (i >= job.eligible.len) return;
            const ids = job.eligible[i..][0..1];
            for (0..job.words) |word| {
                const w: u32 = @intCast(word);
                const base = w * 64;
                const rem = @min(64, job.item_count - base);
                eval_word_atoms(ids, &cache, job, &w_env, &vm, &wbuf, w, base, rem, &.{}) catch
                    return job.record_oom();
                if (job.aborted.load(.acquire)) return;
                if ((job.atom_state[ids[0]].load(.acquire) & atom_abandoned) != 0) break;
                if (w_env.pool.scratch_count() >= 4096) w_env.reset_scratch();
            }
            w_env.reset_scratch();
            continue;
        }
        if (job.aborted.load(.acquire)) return;
        const w_start = job.next_word.fetchAdd(job.morsel_words, .monotonic);
        if (w_start >= job.words) return;
        const w_end = @min(w_start + job.morsel_words, job.words);
        const proj: ?*Projection = if (job.eligible.len >= 16 or
            job.live_ir.packed_jit.buf.code_ptr == null) &cache else null;
        eval_live_range(proj, job, &w_env, &vm, &wbuf, w_start, w_end) catch
            return job.record_oom();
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

pub fn live_memo_shift(nt: u32, state_count: u32, bounded_mem: bool) u3 {
    assert(nt >= 1);
    const base = general_ir.VmExec.memo_shift_for_workers(nt, bounded_mem);
    // On small graphs, 4K-slot worker memos already exceed the full state space while
    // avoiding multi-MiB per-worker RSS spikes across parallel liveness & ENABLED VMs.
    const small: u3 = if (nt >= 2 and state_count <= 8192) 3 else 0;
    assert(base <= 7);
    return @max(base, small);
}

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
        .memo_shift = live_memo_shift(nt, state_count, run.opts.fp_mem_mib > 0),
        .eligible = eligible,
        .slices = slices,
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
    var bits = try LiveBits.init(run.gpa, low.lw.atoms.items.len, eligible, words);
    errdefer bits.deinit(run.gpa);
    const atom_state = try run.gpa.alloc(std.atomic.Value(u32), low.lw.atoms.items.len);
    defer run.gpa.free(atom_state);
    for (atom_state) |*st| st.* = .init(0);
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
        .memo_shift = live_memo_shift(
            nt,
            if (live) |lv| lv.state_count else item_count,
            run.opts.fp_mem_mib > 0,
        ),
        .is_action = is_action,
        .eligible = eligible,
        .slices = bits.slices,
        .word_valid = bits.word_valid,
        .atom_state = atom_state,
    };
    if (!try run_live_bit_job(&job, pool_opt)) {
        bits.deinit(run.gpa);
        return .{};
    }
    for (eligible) |id| {
        if ((atom_state[id].load(.acquire) & atom_abandoned) != 0) {
            @memset(bits.word_valid[id], 0);
        }
    }
    try bits.finish(run.gpa, eligible);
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
    if (packed_graph != null and packed_graph.?.has_disk()) {
        return @import("pipeline_live_disk.zig").build_disk_atom_bits(
            run,
            low,
            graph,
            packed_graph.?,
            pool_opt,
        );
    }
    const min_states: u32 = if (run.opts.workers > 1) 512 else 4096;
    if ((graph.state_count < min_states and run.evidence == null) or
        run.env.is_worker or run.env.view != null or
        run.env.var_count() > general_ir.max_mask_vars or low.live_ir.atoms.len == 0) return .{};
    var eligible: std.ArrayList(u32) = .empty;
    defer eligible.deinit(run.gpa);
    for (low.lw.atoms.items, 0..) |a, idx| {
        if (run.evidence) |e| if (e.atom == idx or graph.state_count < min_states) continue;
        if (idx >= low.live_ir.atoms.len or a.what == .unchanged) continue;
        if (a.kind != .state_pred and a.kind != .enabled_angle) continue;
        if (low.live_ir.atoms[idx].entry == general_ir.invalid_pc) continue;
        try eligible.append(run.gpa, @intCast(idx));
    }
    const sc = graph.state_count;
    const ids = eligible.items;
    var bits: LiveBits = if (ids.len == 0)
        .{}
    else
        try build_bits_common(run, low, null, rows, packed_graph, pool_opt, sc, false, ids);
    errdefer bits.deinit(run.gpa);
    if (run.evidence) |e| {
        assert(e.published);
        if (bits.slices.len == 0) {
            bits.slices = try run.gpa.alloc([]u64, low.lw.atoms.items.len);
            @memset(bits.slices, &.{});
        }
        assert(bits.slices[e.atom].len == 0);
        bits.slices[e.atom] = try run.gpa.dupe(u64, e.words.items);
    }
    return bits;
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
    atom_bits: liveness.BitTable,
    enabled_bits: liveness.BitTable,
    action_bits: liveness.BitTable,
    n_vars: u32,
    memo_shift: u3,
    active_threads: u32,
    all_reachable: bool = false,
    diameter: i64,
    next_group: std.atomic.Value(u32) = .init(0),
    best_group: std.atomic.Value(u32) = .init(invalid),
    win_claim: std.atomic.Value(bool) align(std.atomic.cache_line) = .init(false),
    oom: std.atomic.Value(bool) align(std.atomic.cache_line) = .init(false),
    win_group: u32 = invalid,
    win_cx: ?liveness.Counterexample = null,
    win_err: ?liveness.Error = null,
    win_err_text: []u8 = &.{},
    win_fault: types.EvalFault = .{},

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
        pool: ?*const value.ValuePool,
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
        self.win_fault = if (pool) |p| p.fault(.final_liveness) else .{};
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
        return job.record_result(0, null, error.OutOfMemory, &.{}, null);
    defer w_env.deinit_worker();
    var vm: general_ir.VmExec = .{ .memo_scale_shift = job.memo_shift };
    defer vm.deinit(job.gpa);
    var err_text: std.ArrayList(u8) = .empty;
    defer err_text.deinit(job.gpa);
    var unch_cache: UnchFpCache = .{};
    defer unch_cache.deinit(job.gpa);
    var disk_ring: @import("disk_store_rows.zig").DiskPageRing = .{};
    defer disk_ring.deinit(job.gpa);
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
        .enabled_bits = job.enabled_bits,
        .action_bits = job.action_bits,
        .packed_graph = job.packed_graph,
        .disk_ring = &disk_ring,
        .unch_cache = &unch_cache,
    };
    var runner = liveness.GroupRunner.init(
        job.gpa,
        &job.low.pool,
        job.graph,
        job.live,
        ctx.evaluator(),
    ) catch |err| return job.record_result(0, null, err, err_text.items, &w_env.pool);
    defer runner.deinit();
    runner.chk.all_reachable = job.all_reachable;
    while (true) {
        const g = job.next_group.fetchAdd(1, .acq_rel);
        if (g >= total or g >= job.best_group.load(.acquire)) break;
        err_text.clearRetainingCapacity();
        const maybe_cx = runner.check_group(&job.low.norm, g) catch |err| {
            job.record_result(g, null, err, err_text.items, &w_env.pool);
            break;
        };
        if (maybe_cx) |cx| {
            job.record_result(g, cx, null, &.{}, null);
            break;
        }
    }
}

fn dispatch_group_job(
    gpa: Allocator,
    io: ?std.Io,
    pool_opt: *?WorkerPool,
    nt: u32,
    job: *LiveGroupJob,
) OomError!void {
    assert(nt >= 1);
    assert(job.active_threads == nt);
    if (nt <= 1) {
        live_group_worker_cb(@ptrCast(job), 0);
        return;
    }
    _ = try ensure_live_pool(gpa, io, pool_opt, nt);
    const pool = &(pool_opt.*.?);
    job.active_threads = @min(nt, pool.worker_count);
    pool.dispatch(@ptrCast(job), live_group_worker_cb);
}

pub fn check_rows_parallel(
    run: Run,
    low: *const Lowered,
    graph: *const types.CsrGraph,
    live: *const liveness.LiveGraph,
    rows: []const ValueId,
    packed_graph: ?*const general_bfs.PackedGraph,
    atom_bits: liveness.BitTable,
    action_bits: liveness.BitTable,
    main_ctx: *const LiveCtx,
    all_reachable: bool,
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
    var shared_en: liveness.SharedEnabledBits = .{ .base = ev.enabled_bits };
    defer shared_en.deinit(gpa);
    var pre = liveness.GroupRunner.init(gpa, &low.pool, graph, live, ev) catch |err|
        return live_failure(gpa, err, err_text.items, r, run.env.pool.fault(.final_liveness));
    pipe_live_ctx.precheck_with_shared_enabled(
        gpa,
        run.env,
        low.pool.atoms.items,
        low.lw.atoms.items,
        &low.norm,
        &pre.chk,
        &shared_en,
    ) catch |err| {
        pre.deinit();
        return live_failure(gpa, err, err_text.items, r, run.env.pool.fault(.final_liveness));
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
        .enabled_bits = shared_en.view(),
        .action_bits = action_bits,
        .n_vars = run.env.var_count(),
        .memo_shift = live_memo_shift(nt, graph.state_count, run.opts.fp_mem_mib > 0),
        .active_threads = nt,
        .all_reachable = all_reachable,
        .diameter = main_ctx.diameter,
    };
    defer job.deinit();
    try dispatch_group_job(gpa, run.env.ctx.io, pool_opt, nt, &job);
    if (job.oom.load(.acquire)) return error.OutOfMemory;
    if (job.win_err) |err| return live_failure(gpa, err, job.win_err_text, r, job.win_fault);
    if (job.win_cx) |*cx| try report_violation(run, main_ctx, cx, r);
}

test "partial ENABLED coverage retains completed words and matches uncached liveness" {
    const Fixture = struct {
        calls: u32 = 0,

        fn enabled(raw: *const anyopaque, s: u32, id: u32) liveness.EvalError!bool {
            assert(id == 0);
            assert(s < 193);
            const self: *@This() = @ptrCast(@alignCast(@constCast(raw)));
            self.calls += 1;
            return s != 128;
        }
    };
    const core = @import("liveness_tests_core.zig");
    const testing = std.testing;
    const gpa = testing.allocator;
    var pool = try liveness.TempExprPool.init(gpa);
    defer pool.deinit(gpa);
    const enabled = try pool.add_atom(gpa, .enabled_angle, 0);
    const prop = try pool.eventually(gpa, enabled);
    var norm = try liveness.normalize_temporal(gpa, &pool, &.{}, &.{prop});
    defer norm.deinit(gpa);
    var graph = try core.test_graph(gpa, 193, &.{128}, &.{});
    defer graph.deinit(gpa);
    var counter: Fixture = .{};
    const dummy: core.TestModel = .{
        .state_truth = &.{},
        .enabled_truth = &.{},
        .angle_act = &.{},
    };
    var ev = dummy.evaluator();
    ev.ctx = &counter;
    ev.enabled_angle_fn = Fixture.enabled;
    var ref = try core.expect_violation(try liveness.check_liveness(gpa, &pool, &norm, &graph, ev));
    defer ref.deinit(gpa);
    try testing.expectEqual(193, counter.calls);
    counter.calls = 0;
    const eligible = [_]u32{ 0, 1, 2 };
    var bits = try LiveBits.init(gpa, 3, &eligible, 4);
    defer bits.deinit(gpa);
    // Word 2 bails before publication. Word 3 is a successful partial final word.
    for (0..4) |w| {
        bits.slices[1][w] = 0;
        mark_incomplete(bits.word_valid[2], @intCast(w), false);
        if (w == 2) {
            mark_incomplete(bits.word_valid[0], @intCast(w), true);
            continue;
        }
        bits.slices[0][w] = std.math.maxInt(u64);
    }
    try bits.finish(gpa, &eligible);
    ev.enabled_bits = bits.view();
    try testing.expect(ev.enabled_bits.all_valid(1));
    try testing.expectEqual(4, bits.partial[0].bits.len);
    try testing.expect(!ev.enabled_bits.all_valid(0));
    try testing.expectEqual(0, bits.slices[2].len);
    try testing.expectEqual(0, bits.word_valid[2].len);
    try testing.expectEqual(true, ev.enabled_bits.lookup(0, 127).?);
    try testing.expectEqual(null, ev.enabled_bits.lookup(0, 128));
    try testing.expectEqual(true, ev.enabled_bits.lookup(0, 192).?);
    const result = try liveness.check_liveness(gpa, &pool, &norm, &graph, ev);
    var cx = try core.expect_violation(result);
    defer cx.deinit(gpa);
    try testing.expectEqual(64, counter.calls);
    try testing.expectEqualSlices(u32, ref.states, cx.states);
    try testing.expectEqualSlices(i32, ref.actions, cx.actions);
    try testing.expectEqual(ref.loop_to, cx.loop_to);
    try testing.expectEqual(ref.loop_action, cx.loop_action);
}

test "bulk atom state abandons after consecutive failures without a prior pass" {
    const testing = std.testing;
    var never_passed = std.atomic.Value(u32).init(0);
    for (0..atom_bail_fails - 1) |_| {
        note_atom_word_fail(&never_passed);
        try testing.expectEqual(@as(u32, 0), never_passed.load(.acquire) & atom_abandoned);
    }
    note_atom_word_fail(&never_passed);
    try testing.expect((never_passed.load(.acquire) & atom_abandoned) != 0);

    var partial = std.atomic.Value(u32).init(0);
    note_atom_word_fail(&partial);
    note_atom_word_pass(&partial);
    for (0..atom_bail_fails * 2) |_| note_atom_word_fail(&partial);
    try testing.expectEqual(@as(u32, 0), partial.load(.acquire) & atom_abandoned);
}
