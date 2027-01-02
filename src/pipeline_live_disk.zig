//! Sequential and windowed disk-backed liveness atom/action bitset prepasses (`DiskRowStore`).
//!
//! Streams `rows.tgrd` once in ID order for all pure state/ENABLED atoms, and uses a
//! windowed `(dst, src)`-sorted pass with a dedicated `DiskPageCursor` (or sequential `src`
//! stream under `sym_succ_rows`) for pure action & `UNCHANGED` atoms. Any evaluation fault
//! leaves that 64-item word incomplete so `liveness.Checker` replays it in exact TLC order.
//!
//! Zero recursion; `wasm32-freestanding` safe.
const std = @import("std");
const assert = std.debug.assert;
const disk_store_rows = @import("disk_store_rows.zig");
const eval = @import("eval.zig");
const fpset_mod = @import("general_bfs_fpset.zig");
const general_bfs = @import("general_bfs.zig");
const general_ir = @import("general_ir.zig");
const intern = @import("intern.zig");
const ir_mask = @import("general_ir_mask.zig");
const live_lower = @import("pipeline_live_lower.zig");
const liveness = @import("liveness.zig");
const packed_row = @import("packed_row.zig");
const pipe_base = @import("pipeline_base.zig");
const pipe_live_ctx = @import("pipeline_live_ctx.zig");
const pipe_live_morsels = @import("pipeline_live_morsels.zig");
const pipe_lowered = @import("pipeline_lowered.zig");
const types = @import("types.zig");
const value = @import("value.zig");
const worker_pool_mod = @import("worker_pool.zig");

const Allocator = std.mem.Allocator;
const Atom = live_lower.Atom;
const DiskPageCursor = disk_store_rows.DiskPageCursor;
const DiskPageRing = disk_store_rows.DiskPageRing;
const DiskRowStore = disk_store_rows.DiskRowStore;
const LiveBits = pipe_live_morsels.LiveBits;
const Lowered = pipe_lowered.Lowered;
const OomError = pipe_base.OomError;
const Run = pipe_lowered.Run;
const ValueId = value.ValueId;
const WorkerPool = worker_pool_mod.WorkerPool;
const atom_abandoned = pipe_live_morsels.atom_abandoned;
const ensure_live_pool = pipe_live_morsels.ensure_live_pool;
const invalid = intern.invalid_id;
const is_wasm_target = pipe_live_morsels.is_wasm_target;
const live_memo_shift = pipe_live_morsels.live_memo_shift;
const mark_incomplete = pipe_live_morsels.mark_incomplete;
const max_general_workers = fpset_mod.max_general_workers;
const note_atom_word_fail = pipe_live_morsels.note_atom_word_fail;
const note_atom_word_pass = pipe_live_morsels.note_atom_word_pass;

const action_window_words: u32 = 128;
const scratch_reset_limit: usize = 4096;

/// Memory ceiling for precomputed 1-bit disk liveness bitsets, accounted against `-fpmem`.
/// 1-bit precomputed bitsets replace 2-bit lazy caches in `liveness.Checker` (halving RAM).
pub fn disk_bitset_budget(fp_mem_mib: u32) u64 {
    assert(action_window_words >= 1);
    assert(scratch_reset_limit >= 64);
    if (fp_mem_mib == 0) return 16 * 1024 * 1024;
    return @max(@as(u64, 8) << 20, @as(u64, fp_mem_mib) << 20);
}

fn bitset_bytes_per_atom(words: u32) u64 {
    assert(words > 0);
    assert(words <= std.math.maxInt(u32));
    const valid_words: u64 = (@as(u64, words) + 63) / 64;
    return (@as(u64, words) + valid_words) * @sizeOf(u64);
}

fn is_pure_disk_atom(env: *eval.ModelEnv, a: Atom) OomError!bool {
    assert(env.frozen);
    assert(a.node != invalid);
    const mi = ir_mask.MaskAnalyzer.analyze(env, a.node, a.env, false);
    if (mi.oom or !mi.parallel_safe) return false;
    const mod = env.scopes.items[env.scope_of(a.env)].module;
    const li = env.eval_level(a.node, a.env, mod, &.{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return false,
    };
    return !li.impure;
}

fn atom_has_compiled_state(low: *const Lowered, idx: usize) bool {
    assert(idx < low.lw.atoms.items.len);
    assert(low.live_ir.atoms.len <= low.lw.atoms.items.len);
    if (idx >= low.live_ir.atoms.len) return false;
    const plan = low.live_ir.atoms[idx];
    return plan.entry != general_ir.invalid_pc and !plan.is_value;
}

fn atom_has_compiled_action(low: *const Lowered, idx: usize) bool {
    assert(idx < low.lw.atoms.items.len);
    assert(low.live_ir.atoms.len <= low.lw.atoms.items.len);
    if (idx >= low.live_ir.atoms.len) return false;
    const plan = low.live_ir.atoms[idx];
    return plan.entry != general_ir.invalid_pc and !plan.is_enabled and !plan.is_value;
}

fn eval_disk_state_atom(
    vm: *general_ir.VmExec,
    low: *const Lowered,
    w_env: *eval.ModelEnv,
    allow_ast: []const bool,
    id: u32,
    row: []const ValueId,
    n_vars: u32,
) OomError!?bool {
    assert(id < low.lw.atoms.items.len);
    assert(row.len == n_vars);
    if (atom_has_compiled_state(low, id)) {
        if (try pipe_live_ctx.exec_live_plan_row(
            vm,
            &low.live_ir,
            low.live_ir.atoms[id],
            w_env,
            row,
            n_vars,
            null,
        )) |ok| return ok;
    }
    if (!allow_ast[id]) return null;
    const a = low.lw.atoms.items[id];
    const p: eval.Pred = .{ .name = a.name, .node = a.node, .env = a.env };
    return w_env.eval_pred(p, row, null) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => blk: {
            w_env.pool.err_msg.clearRetainingCapacity();
            break :blk null;
        },
    };
}

fn eval_disk_unchanged(
    pool: *value.ValuePool,
    a: Atom,
    sr: []const ValueId,
    tr: []const ValueId,
) OomError!?bool {
    assert(a.what == .unchanged);
    assert(a.has_unchanged_vars);
    if (sr.ptr == tr.ptr) return true;
    for (a.unchanged_vars[0..a.unchanged_len]) |vi| {
        if (sr[vi] == tr[vi]) continue;
        const same = pool.value_eq(sr[vi], tr[vi]) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => {
                pool.err_msg.clearRetainingCapacity();
                return null;
            },
        };
        if (!same) return false;
    }
    return true;
}

fn eval_disk_action_atom(
    vm: *general_ir.VmExec,
    low: *const Lowered,
    w_env: *eval.ModelEnv,
    allow_ast: []const bool,
    id: u32,
    sr: []const ValueId,
    tr: []const ValueId,
    n_vars: u32,
) OomError!?bool {
    assert(id < low.lw.atoms.items.len);
    assert(sr.len == n_vars);
    const a = low.lw.atoms.items[id];
    if (a.what == .unchanged) {
        return eval_disk_unchanged(&w_env.pool, a, sr, tr);
    }
    if (atom_has_compiled_action(low, id)) {
        if (try pipe_live_ctx.exec_live_plan_row(
            vm,
            &low.live_ir,
            low.live_ir.atoms[id],
            w_env,
            sr,
            n_vars,
            tr,
        )) |ok| return ok;
    }
    if (!allow_ast[id]) return null;
    const p: eval.Pred = .{ .name = a.name, .node = a.node, .env = a.env };
    return w_env.eval_pred(p, sr, tr) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => blk: {
            w_env.pool.err_msg.clearRetainingCapacity();
            break :blk null;
        },
    };
}

// ============================================================ Shared Job Control & Atom Collection

const DiskJobCtrl = struct {
    next_word: std.atomic.Value(u32) align(std.atomic.cache_line) = .init(0),
    aborted: std.atomic.Value(bool) align(std.atomic.cache_line) = .init(false),
    oom: std.atomic.Value(bool) align(std.atomic.cache_line) = .init(false),

    fn record_oom(self: *DiskJobCtrl) void {
        assert(!is_wasm_target);
        self.oom.store(true, .release);
        self.aborted.store(true, .release);
        assert(self.aborted.load(.acquire));
    }

    fn record_io_abort(self: *DiskJobCtrl) void {
        assert(!is_wasm_target);
        self.aborted.store(true, .release);
        assert(self.aborted.load(.acquire));
    }
};

fn make_disk_worker_cb(
    JobT: type,
    comptime run_fn: fn (*JobT, *eval.ModelEnv) OomError!void,
) fn (*anyopaque, u32) void {
    return struct {
        fn cb(ctx_ptr: *anyopaque, tid: u32) void {
            const job: *JobT = @ptrCast(@alignCast(ctx_ptr));
            assert(job.n_threads >= 1);
            assert(job.words > 0);
            if (tid >= job.n_threads or job.ctrl.aborted.load(.acquire)) return;
            var w_env: eval.ModelEnv = undefined;
            eval.ModelEnv.init_worker(&w_env, job.gpa, job.master_env) catch
                return job.ctrl.record_oom();
            defer w_env.deinit_worker();
            run_fn(job, &w_env) catch return job.ctrl.record_oom();
        }
    }.cb;
}

const DiskAtomKind = enum { state, action };

fn collect_disk_atoms(
    comptime kind: DiskAtomKind,
    run: Run,
    low: *const Lowered,
    words: u32,
    eligible: *std.ArrayList(u32),
    allow_ast: []bool,
) OomError!void {
    assert(words > 0);
    assert(allow_ast.len == low.lw.atoms.items.len);
    const budget = disk_bitset_budget(run.opts.fp_mem_mib);
    const per_atom = bitset_bytes_per_atom(words);
    var used_bytes: u64 = 0;
    for (low.lw.atoms.items, 0..) |a, idx| {
        const ok = switch (kind) {
            .state => blk: {
                if (run.evidence) |e| if (e.atom == idx) break :blk false;
                if (a.what == .unchanged) break :blk false;
                if (a.kind != .state_pred and a.kind != .enabled_angle) break :blk false;
                const has_ir = atom_has_compiled_state(low, idx);
                const pure = try is_pure_disk_atom(run.env, a);
                allow_ast[idx] = pure;
                break :blk has_ir or pure;
            },
            .action => blk: {
                if (a.kind != .action_pred) break :blk false;
                if (!want_disk_action_atom(low, idx)) break :blk false;
                if (a.what == .unchanged) break :blk a.has_unchanged_vars;
                const has_ir = atom_has_compiled_action(low, idx);
                const pure = try is_pure_disk_atom(run.env, a);
                allow_ast[idx] = pure;
                break :blk has_ir or pure;
            },
        };
        if (!ok) continue;
        if (used_bytes + per_atom > budget) break;
        try eligible.append(run.gpa, @intCast(idx));
        used_bytes += per_atom;
    }
}

// ============================================================ Sequential State/ENABLED Prepass

const DiskStateJob = struct {
    gpa: Allocator,
    master_env: *const eval.ModelEnv,
    low: *const Lowered,
    store: *const DiskRowStore,
    n_vars: u32,
    state_count: u32,
    words: u32,
    n_threads: u32,
    morsel_words: u32,
    memo_shift: u3,
    eligible: []const u32,
    allow_ast: []const bool,
    slices: [][]u64,
    word_valid: [][]u64,
    atom_state: []std.atomic.Value(u32),
    ctrl: DiskJobCtrl = .{},
};

fn run_state_word(
    job: *DiskStateJob,
    w_env: *eval.ModelEnv,
    vm: *general_ir.VmExec,
    cursor: *DiskPageCursor,
    masks: []u64,
    ok_all: []bool,
    w: u32,
) OomError!bool {
    assert(w < job.words);
    assert(masks.len == job.eligible.len);
    const base: u32 = w * 64;
    const rem: u32 = @min(64, job.state_count - base);
    @memset(masks, 0);
    for (job.eligible, 0..) |id, ai| {
        ok_all[ai] = (job.atom_state[id].load(.acquire) & atom_abandoned) == 0;
    }
    var row_buf: [packed_row.max_vars]ValueId = undefined;
    const row = row_buf[0..job.n_vars];
    var bit: u32 = 0;
    while (bit < rem) : (bit += 1) {
        if (job.ctrl.aborted.load(.acquire)) return false;
        cursor.read_row(job.gpa, job.store, &w_env.pool, base + bit, row) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            job.ctrl.record_io_abort();
            return false;
        };
        for (job.eligible, 0..) |id, ai| {
            if (!ok_all[ai]) continue;
            const res = try eval_disk_state_atom(
                vm,
                job.low,
                w_env,
                job.allow_ast,
                id,
                row,
                job.n_vars,
            );
            if (res) |ok| {
                if (ok) masks[ai] |= (@as(u64, 1) << @intCast(bit));
            } else {
                ok_all[ai] = false;
            }
        }
        if (w_env.pool.scratch_count() >= scratch_reset_limit) w_env.reset_scratch();
    }
    for (job.eligible, 0..) |id, ai| {
        if (ok_all[ai]) {
            job.slices[id][w] = masks[ai];
            note_atom_word_pass(&job.atom_state[id]);
        } else {
            mark_incomplete(job.word_valid[id], w, job.n_threads > 1);
            note_atom_word_fail(&job.atom_state[id]);
        }
    }
    w_env.reset_scratch();
    return true;
}

fn run_state_stream_on_env(job: *DiskStateJob, w_env: *eval.ModelEnv) OomError!void {
    assert(job.words > 0);
    assert(job.eligible.len > 0);
    var vm: general_ir.VmExec = .{ .memo_scale_shift = job.memo_shift };
    defer vm.deinit(job.gpa);
    var cursor: DiskPageCursor = .{};
    defer cursor.deinit(job.gpa);
    const masks = try job.gpa.alloc(u64, job.eligible.len);
    defer job.gpa.free(masks);
    const ok_all = try job.gpa.alloc(bool, job.eligible.len);
    defer job.gpa.free(ok_all);
    while (!job.ctrl.aborted.load(.acquire)) {
        const w_start = job.ctrl.next_word.fetchAdd(job.morsel_words, .monotonic);
        if (w_start >= job.words) return;
        const w_end = @min(w_start + job.morsel_words, job.words);
        var w = w_start;
        while (w < w_end) : (w += 1) {
            if (!try run_state_word(job, w_env, &vm, &cursor, masks, ok_all, w)) return;
        }
    }
}

const disk_state_worker_cb = make_disk_worker_cb(DiskStateJob, run_state_stream_on_env);

fn splice_evidence_bits(
    gpa: Allocator,
    n_atoms: usize,
    run: Run,
    bits: *LiveBits,
) OomError!void {
    assert(n_atoms > 0);
    const e = run.evidence orelse return;
    assert(e.published);
    if (bits.slices.len == 0) {
        bits.slices = try gpa.alloc([]u64, n_atoms);
        @memset(bits.slices, &.{});
    }
    assert(bits.slices[e.atom].len == 0);
    bits.slices[e.atom] = try gpa.dupe(u64, e.words.items);
}

fn finish_disk_bits(
    gpa: Allocator,
    bits: *LiveBits,
    eligible: []const u32,
    atom_state: []const std.atomic.Value(u32),
) OomError!void {
    assert(eligible.len > 0);
    assert(bits.slices.len == atom_state.len);
    for (eligible) |id| {
        if ((atom_state[id].load(.acquire) & atom_abandoned) != 0) {
            @memset(bits.word_valid[id], 0);
        }
    }
    try bits.finish(gpa, eligible);
}

/// Builds 1-bit state & ENABLED bitsets for a `has_disk` graph in a single sequential pass
/// over `rows.tgrd`, decoding each state once for all eligible atoms.
pub fn build_disk_atom_bits(
    run: Run,
    low: *const Lowered,
    graph: *const types.CsrGraph,
    pg: *const general_bfs.PackedGraph,
    pool_opt: *?WorkerPool,
) OomError!LiveBits {
    assert(pg.has_disk());
    assert(run.env.frozen);
    if (comptime is_wasm_target) return .{};
    const sc = graph.state_count;
    if (sc == 0 or run.env.is_worker or run.env.view != null or
        run.env.var_count() > packed_row.max_vars or low.lw.atoms.items.len == 0)
    {
        return .{};
    }
    const gpa = run.gpa;
    const words: u32 = @intCast((@as(u64, sc) + 63) / 64);
    var eligible: std.ArrayList(u32) = .empty;
    defer eligible.deinit(gpa);
    const allow_ast = try gpa.alloc(bool, low.lw.atoms.items.len);
    defer gpa.free(allow_ast);
    @memset(allow_ast, false);
    try collect_disk_atoms(.state, run, low, words, &eligible, allow_ast);
    var bits: LiveBits = .{};
    errdefer bits.deinit(gpa);
    if (eligible.items.len > 0) {
        bits = try run_disk_state_job(
            run,
            low,
            pg.disk_rows.?,
            sc,
            words,
            eligible.items,
            allow_ast,
            pool_opt,
        );
    }
    try splice_evidence_bits(gpa, low.lw.atoms.items.len, run, &bits);
    return bits;
}

fn run_disk_state_job(
    run: Run,
    low: *const Lowered,
    store: *const DiskRowStore,
    sc: u32,
    words: u32,
    eligible: []const u32,
    allow_ast: []const bool,
    pool_opt: *?WorkerPool,
) OomError!LiveBits {
    assert(words > 0);
    assert(eligible.len > 0);
    const gpa = run.gpa;
    var bits = try LiveBits.init(gpa, low.lw.atoms.items.len, eligible, words);
    errdefer bits.deinit(gpa);
    const atom_state = try gpa.alloc(std.atomic.Value(u32), low.lw.atoms.items.len);
    defer gpa.free(atom_state);
    for (atom_state) |*st| st.* = .init(0);
    run.env.reset_scratch();
    const want_nt: u32 = if (sc < 2048) 1 else @intCast(@min(
        run.opts.workers,
        @min(words, max_general_workers),
    ));
    var job: DiskStateJob = .{
        .gpa = gpa,
        .master_env = run.env,
        .low = low,
        .store = store,
        .n_vars = run.env.var_count(),
        .state_count = sc,
        .words = words,
        .n_threads = want_nt,
        .morsel_words = if (want_nt == 1) words else @max(@as(u32, 16), @min(
            @as(u32, 64),
            (words + want_nt * 4 - 1) / (want_nt * 4),
        )),
        .memo_shift = live_memo_shift(want_nt, sc, run.opts.fp_mem_mib > 0),
        .eligible = eligible,
        .allow_ast = allow_ast,
        .slices = bits.slices,
        .word_valid = bits.word_valid,
        .atom_state = atom_state,
    };
    const ok = try dispatch_disk_state_job(&job, run.env, pool_opt);
    if (!ok) {
        bits.deinit(gpa);
        return .{};
    }
    try finish_disk_bits(gpa, &bits, eligible, atom_state);
    return bits;
}

fn dispatch_disk_state_job(
    job: *DiskStateJob,
    main_env: *eval.ModelEnv,
    pool_opt: *?WorkerPool,
) OomError!bool {
    assert(job.n_threads >= 1);
    assert(job.words > 0);
    if (job.n_threads == 1) {
        try run_state_stream_on_env(job, main_env);
        main_env.reset_scratch();
    } else {
        if (!try ensure_live_pool(job.gpa, main_env.ctx.io, pool_opt, job.n_threads)) {
            return false;
        }
        const pool = &(pool_opt.*.?);
        job.n_threads = @min(job.n_threads, pool.worker_count);
        pool.dispatch(@ptrCast(job), disk_state_worker_cb);
    }
    if (job.ctrl.oom.load(.acquire)) return error.OutOfMemory;
    return !job.ctrl.aborted.load(.acquire);
}

// ============================================================ Action & UNCHANGED Prepass

fn want_disk_action_atom(low: *const Lowered, ext_id: usize) bool {
    assert(ext_id < low.lw.atoms.items.len);
    assert(low.pool.atoms.items.len < invalid);
    // Multi-PEM specs share fairness action atoms across many PEM checks, so a single
    // windowed pass avoids Nx redundant random-order disk reads; small 1-2 PEM DAG specs
    // skip fairness-only actions because SCC checks touch only a tiny fraction of edges.
    if (low.norm.pems.items.len >= 3) return true;
    for (low.pool.atoms.items) |info| {
        if (info.kind == .action_pred and info.ext_id == ext_id and !info.from_fairness) {
            return true;
        }
    }
    return false;
}

/// True when every `action_pred` atom in `low.pool` is completely covered by `action_bits`.
pub fn all_action_atoms_cached(low: *const Lowered, action_bits: liveness.BitTable) bool {
    assert(low.pool.atoms.items.len < invalid);
    assert(low.lw.atoms.items.len < invalid);
    for (low.pool.atoms.items) |info| {
        if (info.kind != .action_pred) continue;
        if (!action_bits.all_valid(info.ext_id)) return false;
    }
    return true;
}

pub fn can_build_disk_action_bits(
    run: Run,
    low: *const Lowered,
    graph: *const types.CsrGraph,
    has_view: bool,
) bool {
    assert(run.env.frozen);
    assert(run.opts.workers >= 1);
    if (comptime is_wasm_target) return false;
    if (low.norm.branch_count() == 0 or has_view or run.env.is_worker or
        run.env.var_count() > packed_row.max_vars or graph.state_count == 0)
    {
        return false;
    }
    for (low.lw.atoms.items, 0..) |a, idx| {
        if (a.kind != .action_pred) continue;
        if (!want_disk_action_atom(low, idx)) continue;
        if (a.what == .pred or (a.what == .unchanged and a.has_unchanged_vars)) return true;
    }
    return false;
}

const WinEdge = struct {
    dst: u32,
    src: u32,
    edge: u32,
};

fn less_win_edge(_: void, a: WinEdge, b: WinEdge) bool {
    assert(a.edge != b.edge or (a.src == b.src and a.dst == b.dst));
    assert(a.dst < invalid);
    if (a.dst != b.dst) return a.dst < b.dst;
    if (a.src != b.src) return a.src < b.src;
    return a.edge < b.edge;
}

const ActionEvalCtx = struct {
    low: *const Lowered,
    eligible: []const u32,
    allow_ast: []const bool,
    slices: [][]u64,
    word_valid: [][]u64,
    atom_state: []std.atomic.Value(u32),
    n_vars: u32,
    parallel: bool,

    fn eval_edge(
        self: *const ActionEvalCtx,
        w_env: *eval.ModelEnv,
        vm: *general_ir.VmExec,
        sr: []const ValueId,
        tr: []const ValueId,
        edge: u32,
    ) OomError!void {
        assert(sr.len == self.n_vars);
        assert(tr.len == self.n_vars);
        const w: u32 = edge >> 6;
        const bit: u64 = @as(u64, 1) << @truncate(edge);
        for (self.eligible) |id| {
            if ((self.atom_state[id].load(.acquire) & atom_abandoned) != 0) continue;
            if ((self.word_valid[id][w >> 6] & (@as(u64, 1) << @truncate(w))) == 0) continue;
            const res = try eval_disk_action_atom(
                vm,
                self.low,
                w_env,
                self.allow_ast,
                id,
                sr,
                tr,
                self.n_vars,
            );
            if (res) |ok| {
                if (ok) self.slices[id][w] |= bit;
            } else {
                mark_incomplete(self.word_valid[id], w, self.parallel);
            }
        }
    }
};

const DiskActionJob = struct {
    gpa: Allocator,
    master_env: *const eval.ModelEnv,
    live: *const liveness.LiveGraph,
    store: *DiskRowStore,
    eval_ctx: ActionEvalCtx,
    edge_count: u32,
    words: u32,
    n_threads: u32,
    memo_shift: u3,
    ctrl: DiskJobCtrl = .{},
};

fn fill_window_edges(
    live: *const liveness.LiveGraph,
    w_start: u32,
    w_end: u32,
    edge_count: u32,
    out: *std.ArrayList(WinEdge),
) void {
    assert(w_start < w_end);
    assert(edge_count > 0);
    const e_lo: u32 = w_start * 64;
    const e_hi: u32 = @min(w_end * 64, edge_count);
    out.clearRetainingCapacity();
    var s_cur: u32 = find_src_live(live, e_lo);
    var e: u32 = e_lo;
    while (e < e_hi) : (e += 1) {
        while (e >= live.edge_begin(s_cur + 1)) s_cur += 1;
        out.appendAssumeCapacity(.{ .dst = live.edge_dst(s_cur, e), .src = s_cur, .edge = e });
    }
    std.mem.sort(WinEdge, out.items, {}, less_win_edge);
}

fn find_src_live(live: *const liveness.LiveGraph, edge: u32) u32 {
    assert(live.state_count > 0);
    assert(edge < live.edge_count());
    var lo: u32 = 0;
    var hi: u32 = live.state_count;
    while (lo + 1 < hi) {
        const mid = lo + (hi - lo) / 2;
        if (live.edge_begin(mid) <= edge) lo = mid else hi = mid;
    }
    assert(edge >= live.edge_begin(lo));
    assert(edge < live.edge_begin(lo + 1));
    return lo;
}

fn note_window_atom_states(ec: *const ActionEvalCtx, w_start: u32, w_end: u32) void {
    assert(w_start < w_end);
    assert(ec.eligible.len > 0);
    for (ec.eligible) |id| {
        if ((ec.atom_state[id].load(.acquire) & atom_abandoned) != 0) continue;
        var w = w_start;
        while (w < w_end) : (w += 1) {
            if ((ec.word_valid[id][w >> 6] & (@as(u64, 1) << @truncate(w))) != 0) {
                note_atom_word_pass(&ec.atom_state[id]);
            } else {
                note_atom_word_fail(&ec.atom_state[id]);
            }
        }
    }
}

fn read_src_row(
    job: *DiskActionJob,
    w_env: *eval.ModelEnv,
    src_ring: *DiskPageRing,
    src_id: u32,
    src_row: []ValueId,
) OomError!bool {
    assert(src_id < job.store.total_count);
    assert(src_row.len == job.eval_ctx.n_vars);
    const rd = if (job.n_threads == 1)
        job.store.read_row(job.gpa, &w_env.pool, src_id, src_row)
    else
        src_ring.read_row(job.gpa, job.store, &w_env.pool, src_id, src_row);
    rd catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        job.ctrl.record_io_abort();
        return false;
    };
    return true;
}

fn run_action_window(
    job: *DiskActionJob,
    w_env: *eval.ModelEnv,
    vm: *general_ir.VmExec,
    dst_cur: *DiskPageCursor,
    src_ring: *DiskPageRing,
    win: []const WinEdge,
    w_start: u32,
    w_end: u32,
) OomError!bool {
    assert(win.len > 0);
    assert(w_end <= job.words);
    var dst_buf: [packed_row.max_vars]ValueId = undefined;
    var src_buf: [packed_row.max_vars]ValueId = undefined;
    const dst_row = dst_buf[0..job.eval_ctx.n_vars];
    const src_row = src_buf[0..job.eval_ctx.n_vars];
    var cur_dst: u32 = invalid;
    var cur_src: u32 = invalid;
    for (win) |we| {
        if (job.ctrl.aborted.load(.acquire)) return false;
        if (we.dst != cur_dst) {
            if (w_env.pool.scratch_count() >= scratch_reset_limit) {
                w_env.reset_scratch();
                cur_src = invalid;
            }
            dst_cur.read_row(job.gpa, job.store, &w_env.pool, we.dst, dst_row) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                job.ctrl.record_io_abort();
                return false;
            };
            cur_dst = we.dst;
        }
        const sr: []const ValueId = if (we.src == we.dst) dst_row else blk: {
            if (we.src != cur_src) {
                if (!try read_src_row(job, w_env, src_ring, we.src, src_row)) return false;
                cur_src = we.src;
            }
            break :blk src_row;
        };
        try job.eval_ctx.eval_edge(w_env, vm, sr, dst_row, we.edge);
        if (w_env.pool.scratch_count() >= scratch_reset_limit * 4) {
            w_env.reset_scratch();
            cur_dst = invalid;
            cur_src = invalid;
        }
    }
    w_env.reset_scratch();
    note_window_atom_states(&job.eval_ctx, w_start, w_end);
    return true;
}

fn run_action_windows_on_env(job: *DiskActionJob, w_env: *eval.ModelEnv) OomError!void {
    assert(job.words > 0);
    assert(job.eval_ctx.eligible.len > 0);
    var vm: general_ir.VmExec = .{ .memo_scale_shift = job.memo_shift };
    defer vm.deinit(job.gpa);
    var dst_cur: DiskPageCursor = .{};
    defer dst_cur.deinit(job.gpa);
    var src_ring: DiskPageRing = .{};
    defer src_ring.deinit(job.gpa);
    var win: std.ArrayList(WinEdge) = .empty;
    defer win.deinit(job.gpa);
    try win.ensureTotalCapacity(job.gpa, @as(usize, action_window_words) * 64);
    while (!job.ctrl.aborted.load(.acquire)) {
        const w_start = job.ctrl.next_word.fetchAdd(action_window_words, .monotonic);
        if (w_start >= job.words) return;
        const w_end = @min(w_start + action_window_words, job.words);
        fill_window_edges(job.live, w_start, w_end, job.edge_count, &win);
        if (!try run_action_window(
            job,
            w_env,
            &vm,
            &dst_cur,
            &src_ring,
            win.items,
            w_start,
            w_end,
        )) return;
    }
}

const disk_action_worker_cb = make_disk_worker_cb(DiskActionJob, run_action_windows_on_env);

fn eval_sym_state_edges(
    run: Run,
    ec: *const ActionEvalCtx,
    graph: *const types.CsrGraph,
    live: *const liveness.LiveGraph,
    store: *const DiskRowStore,
    cursor: *DiskPageCursor,
    vm: *general_ir.VmExec,
    s: u32,
    sr: []ValueId,
) OomError!bool {
    assert(s < graph.state_count);
    assert(sr.len == ec.n_vars);
    var e = live.edge_begin(s);
    const e_hi = live.edge_begin(s + 1);
    while (e < e_hi) : (e += 1) {
        const act = live.edge_act_at(s, e);
        const tr: []const ValueId = if (act < 0 or live.edge_csr.len == 0 or
            live.edge_csr[e] == invalid) sr else blk: {
            const csr_e = live.edge_csr[e];
            break :blk graph.sym_succ_rows[@as(usize, csr_e) * ec.n_vars ..][0..ec.n_vars];
        };
        try ec.eval_edge(run.env, vm, sr, tr, e);
        if (run.env.pool.scratch_count() >= scratch_reset_limit * 4) {
            run.env.reset_scratch();
            cursor.read_row(run.gpa, store, &run.env.pool, s, sr) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                return false;
            };
        }
    }
    return true;
}

fn run_disk_action_sym(
    run: Run,
    ec: *const ActionEvalCtx,
    graph: *const types.CsrGraph,
    live: *const liveness.LiveGraph,
    store: *const DiskRowStore,
) OomError!bool {
    assert(graph.sym_succ_rows.len > 0);
    assert(ec.eligible.len > 0);
    var vm: general_ir.VmExec = .{
        .memo_scale_shift = live_memo_shift(1, graph.state_count, run.opts.fp_mem_mib > 0),
    };
    defer vm.deinit(run.gpa);
    var cursor: DiskPageCursor = .{};
    defer cursor.deinit(run.gpa);
    var src_buf: [packed_row.max_vars]ValueId = undefined;
    const sr = src_buf[0..ec.n_vars];
    var s: u32 = 0;
    while (s < graph.state_count) : (s += 1) {
        if (live.edge_begin(s) == live.edge_begin(s + 1)) continue;
        cursor.read_row(run.gpa, store, &run.env.pool, s, sr) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            return false;
        };
        if (!try eval_sym_state_edges(run, ec, graph, live, store, &cursor, &vm, s, sr)) {
            return false;
        }
        if (run.env.pool.scratch_count() >= scratch_reset_limit) run.env.reset_scratch();
    }
    run.env.reset_scratch();
    return true;
}

/// Builds 1-bit action & `UNCHANGED` bitsets for a `has_disk` graph.
pub fn build_disk_action_bits(
    run: Run,
    low: *const Lowered,
    graph: *const types.CsrGraph,
    live: *const liveness.LiveGraph,
    pg: *const general_bfs.PackedGraph,
    pool_opt: *?WorkerPool,
) OomError!LiveBits {
    assert(pg.has_disk());
    assert(live.state_count == graph.state_count);
    if (comptime is_wasm_target) return .{};
    const ec = live.edge_count();
    if (ec == 0 or !can_build_disk_action_bits(run, low, graph, run.env.view != null)) return .{};
    const gpa = run.gpa;
    const words: u32 = @intCast((@as(u64, ec) + 63) / 64);
    var eligible: std.ArrayList(u32) = .empty;
    defer eligible.deinit(gpa);
    const allow_ast = try gpa.alloc(bool, low.lw.atoms.items.len);
    defer gpa.free(allow_ast);
    @memset(allow_ast, false);
    try collect_disk_atoms(.action, run, low, words, &eligible, allow_ast);
    if (eligible.items.len == 0) return .{};
    var bits = try LiveBits.init(gpa, low.lw.atoms.items.len, eligible.items, words);
    errdefer bits.deinit(gpa);
    for (eligible.items) |id| @memset(bits.slices[id], 0);
    const atom_state = try gpa.alloc(std.atomic.Value(u32), low.lw.atoms.items.len);
    defer gpa.free(atom_state);
    for (atom_state) |*st| st.* = .init(0);
    run.env.reset_scratch();
    const eval_ctx: ActionEvalCtx = .{
        .low = low,
        .eligible = eligible.items,
        .allow_ast = allow_ast,
        .slices = bits.slices,
        .word_valid = bits.word_valid,
        .atom_state = atom_state,
        .n_vars = run.env.var_count(),
        .parallel = false,
    };
    const ok = if (graph.sym_succ_rows.len > 0)
        try run_disk_action_sym(run, &eval_ctx, graph, live, pg.disk_rows.?)
    else
        try run_disk_action_windowed(run, eval_ctx, live, pg.disk_rows.?, ec, words, pool_opt);
    if (!ok) {
        bits.deinit(gpa);
        return .{};
    }
    try finish_disk_bits(gpa, &bits, eligible.items, atom_state);
    return bits;
}

fn run_disk_action_windowed(
    run: Run,
    eval_ctx_in: ActionEvalCtx,
    live: *const liveness.LiveGraph,
    store: *DiskRowStore,
    ec: u32,
    words: u32,
    pool_opt: *?WorkerPool,
) OomError!bool {
    assert(words > 0);
    assert(eval_ctx_in.eligible.len > 0);
    const n_wins = (words + action_window_words - 1) / action_window_words;
    const want_nt: u32 = if (n_wins <= 1) 1 else @intCast(@min(
        run.opts.workers,
        @min(n_wins, max_general_workers),
    ));
    var eval_ctx = eval_ctx_in;
    eval_ctx.parallel = want_nt > 1;
    var job: DiskActionJob = .{
        .gpa = run.gpa,
        .master_env = run.env,
        .live = live,
        .store = store,
        .eval_ctx = eval_ctx,
        .edge_count = ec,
        .words = words,
        .n_threads = want_nt,
        .memo_shift = live_memo_shift(want_nt, live.state_count, run.opts.fp_mem_mib > 0),
    };
    if (job.n_threads == 1) {
        try run_action_windows_on_env(&job, run.env);
        run.env.reset_scratch();
    } else {
        if (!try ensure_live_pool(run.gpa, run.env.ctx.io, pool_opt, job.n_threads)) {
            return false;
        }
        const pool = &(pool_opt.*.?);
        job.n_threads = @min(job.n_threads, pool.worker_count);
        job.eval_ctx.parallel = job.n_threads > 1;
        pool.dispatch(@ptrCast(&job), disk_action_worker_cb);
    }
    if (job.ctrl.oom.load(.acquire)) return error.OutOfMemory;
    return !job.ctrl.aborted.load(.acquire);
}
