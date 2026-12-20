//! Parallel worker runner for compact record-mode BFS over `CompactIdTable`.
//!
//! Reuses `Checker.worker_pool`'s `GeneralWorker` buffers without spawning `GeneralWorkerPool`'s
//! own threads, keeping one persistent thread team across all BFS levels with zero `owner_sids`.
const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const dispatch_mod = @import("general_bfs_dispatch.zig");
const fpset_mod = @import("general_bfs_fpset.zig");
const general_ir = @import("general_ir.zig");
const packed_row = @import("packed_row.zig");
const spin_barrier = @import("spin_barrier.zig");
const value = @import("value.zig");
const gb_checker = @import("general_bfs_checker.zig");
const gb_common = @import("general_bfs_common.zig");
const gb_compact_par_commit = @import("general_bfs_compact_par_commit.zig");
const gb_compact_tbl = @import("general_bfs_compact_tbl.zig");
const gb_pool = @import("general_bfs_pool.zig");
const gb_shared_eval = @import("general_bfs_shared_eval.zig");
const gb_worker = @import("general_bfs_worker.zig");
const general_bfs = @import("general_bfs.zig");

const Checker = gb_checker.Checker;
const BfsError = general_bfs.BfsError;
const ChunkMeta = gb_common.ChunkMeta;
const CompactIdTable = gb_compact_tbl.CompactIdTable;
const GeneralWorker = gb_worker.GeneralWorker;
const GeneralWorkerPool = gb_pool.GeneralWorkerPool;
const LeafId = packed_row.LeafId;
const PackedFpKey = dispatch_mod.PackedFpKey;
const SharedEval = gb_shared_eval.SharedEval;
const SpinBarrier = spin_barrier.SpinBarrier;
const ThreadGate = spin_barrier.ThreadGate;
const WorkerThread = gb_common.WorkerThread;
const max_general_workers = fpset_mod.max_general_workers;
const maybe_reset_packed_scratch_env = gb_common.maybe_reset_packed_scratch_env;
const no_parent = fpset_mod.no_parent;
const worker_spin_limit = gb_common.worker_spin_limit;

const ParTask = enum(u8) { expand, commit_count, commit_scatter_states, commit_scatter_edges };

pub const LevelOutcome = enum(u8) { ok, fail_sid, overflow, high_deg, mismatch, cancelled };

pub const CompactParRunner = struct {
    gpa: std.mem.Allocator,
    pool: *GeneralWorkerPool,
    ck: *const Checker,
    tbl: *CompactIdTable,
    threads: [max_general_workers - 1]WorkerThread = undefined,
    thread_count: u32 = 0,
    thread_gate: std.atomic.Value(ThreadGate) = .init(.pending),
    start: SpinBarrier,
    done: SpinBarrier,
    stopping: bool = false,
    task: ParTask = .expand,
    level_start: u32 = 0,
    level_end: u32 = 0,
    chunk_size: u32 = 256,
    num_chunks: u32 = 0,
    deadlock: bool = false,
    has_invs: bool = false,
    has_imp: bool = false,
    chunks: std.ArrayList(ChunkMeta) = .empty,
    next_chunk: std.atomic.Value(u32) = .init(0),
    min_fail_parent: std.atomic.Value(u32) = .init(no_parent),
    overflow_flag: std.atomic.Value(bool) = .init(false),
    high_deg_flag: std.atomic.Value(bool) = .init(false),
    mismatch_flag: std.atomic.Value(bool) = .init(false),
    mismatch_var_lo: std.atomic.Value(u32) = .init(0),
    mismatch_var_hi: std.atomic.Value(u32) = .init(0),
    oom_flag: std.atomic.Value(bool) = .init(false),
    cancelled_flag: std.atomic.Value(bool) = .init(false),
    commit_packed_all: ?*packed_row.PackedRowStore = null,
    commit_state_base: u32 = 0,
    commit_lvl: u32 = 0,
    commit_parent: []u32 = &.{},
    commit_level: []u32 = &.{},
    commit_act: []i32 = &.{},
    commit_edge_to: []u32 = &.{},
    commit_edge_act: []i32 = &.{},
    commit_edge_deg: []u32 = &.{},

    pub fn create(ck: *Checker, tbl: *CompactIdTable) BfsError!*CompactParRunner {
        assert(ck.packed_active);
        assert(ck.opts.workers >= 2);
        const wcount: u32 = @min(ck.opts.workers, max_general_workers);
        if (ck.worker_pool == null) {
            ck.worker_pool = try GeneralWorkerPool.create(ck.gpa, ck, wcount);
        }
        const pool = ck.worker_pool.?;
        assert(pool.thread_count == 0);
        const self = try ck.gpa.create(CompactParRunner);
        self.* = .{
            .gpa = ck.gpa,
            .pool = pool,
            .ck = ck,
            .tbl = tbl,
            .start = SpinBarrier.init(@intCast(pool.workers.len), ck.env.ctx.io),
            .done = SpinBarrier.init(@intCast(pool.workers.len), ck.env.ctx.io),
        };
        self.start.spin_limit = worker_spin_limit;
        self.done.spin_limit = worker_spin_limit;
        return self;
    }

    pub fn deinit(self: *CompactParRunner) void {
        assert(self.pool.workers.len >= 1);
        assert(self.pool.workers.len <= max_general_workers);
        self.stop_threads();
        self.chunks.deinit(self.gpa);
        const gpa = self.gpa;
        gpa.destroy(self);
    }

    fn ensure_threads(self: *CompactParRunner) BfsError!void {
        assert(self.pool.workers.len >= 1);
        assert(!self.stopping);
        if (comptime builtin.target.os.tag == .freestanding) return;
        if (self.pool.workers.len <= 1 or self.thread_count > 0) return;
        self.thread_gate.store(.pending, .monotonic);
        errdefer {
            self.thread_gate.store(.cancelled, .release);
            for (self.threads[0..self.thread_count]) |t| t.join();
            self.thread_count = 0;
        }
        while (self.thread_count + 1 < self.pool.workers.len) : (self.thread_count += 1) {
            const id: u32 = self.thread_count + 1;
            self.threads[self.thread_count] = std.Thread.spawn(
                .{},
                thread_main,
                .{ self, id },
            ) catch return error.OutOfMemory;
        }
        self.thread_gate.store(.running, .release);
    }

    fn stop_threads(self: *CompactParRunner) void {
        if (comptime builtin.target.os.tag == .freestanding) return;
        if (self.thread_count == 0) return;
        assert(self.thread_count + 1 == self.pool.workers.len);
        assert(!self.stopping);
        self.stopping = true;
        self.start.wait();
        for (self.threads[0..self.thread_count]) |t| t.join();
        self.thread_count = 0;
    }

    fn thread_main(self: *CompactParRunner, id: u32) void {
        if (comptime builtin.target.os.tag == .freestanding) return;
        assert(id > 0);
        assert(id < self.pool.workers.len);
        while (self.thread_gate.load(.acquire) == .pending) std.atomic.spinLoopHint();
        if (self.thread_gate.load(.acquire) == .cancelled) return;
        while (true) {
            self.start.wait();
            if (self.stopping) return;
            self.run_task(id);
            self.done.wait();
        }
    }

    pub fn dispatch(self: *CompactParRunner, task: ParTask) void {
        assert(self.pool.workers.len >= 1);
        assert(!self.stopping);
        self.task = task;
        if (self.pool.workers.len > 1) {
            self.start.wait();
            self.run_task(0);
            self.done.wait();
        } else {
            self.run_task(0);
        }
    }

    fn run_task(self: *CompactParRunner, id: u32) void {
        assert(id < self.pool.workers.len);
        assert(self.chunks.items.len == self.num_chunks);
        switch (self.task) {
            .expand => self.run_expand(id),
            .commit_count => gb_compact_par_commit.run_commit_count(self, id),
            .commit_scatter_states => gb_compact_par_commit.run_commit_scatter_states(self, id),
            .commit_scatter_edges => gb_compact_par_commit.run_commit_scatter_edges(self, id),
        }
    }

    fn prepare_level(
        self: *CompactParRunner,
        ck: *Checker,
        level_start: u32,
        level_end: u32,
        deadlock: bool,
    ) BfsError!void {
        assert(level_start < level_end);
        assert(ck.packed_active);
        const wcount: u32 = @intCast(self.pool.workers.len);
        const level_len = level_end - level_start;
        const per_w: usize = (level_len + wcount - 1) / wcount;
        for (self.pool.workers) |*w| {
            w.reset_level();
            try w.reserve_packed_level(per_w, ck.packed_schema.total_slots);
            try w.env.sync_worker(ck.env, null);
        }
        try self.tbl.prepare_atomic(ck.gpa, level_len);
        const target_chunks = wcount * 16;
        const per_chunk = (level_len + target_chunks - 1) / target_chunks;
        const chunk_size: u32 = @intCast(@max(64, @min(1024, per_chunk)));
        const num_chunks: u32 = (level_len + chunk_size - 1) / chunk_size;
        try self.chunks.resize(self.gpa, num_chunks);
        @memset(self.chunks.items, .{});
        self.ck = ck;
        self.level_start = level_start;
        self.level_end = level_end;
        self.chunk_size = chunk_size;
        self.num_chunks = num_chunks;
        self.deadlock = deadlock;
        self.has_invs = ck.env.invariants.items.len > 0;
        self.has_imp = ck.env.implied_actions.items.len > 0;
        self.next_chunk.store(0, .monotonic);
        self.min_fail_parent.store(no_parent, .monotonic);
        self.overflow_flag.store(false, .monotonic);
        self.high_deg_flag.store(false, .monotonic);
        self.mismatch_flag.store(false, .monotonic);
        self.mismatch_var_lo.store(0, .monotonic);
        self.mismatch_var_hi.store(0, .monotonic);
        self.oom_flag.store(false, .monotonic);
        self.cancelled_flag.store(false, .monotonic);
    }

    pub fn run_level(
        self: *CompactParRunner,
        ck: *Checker,
        level_start: u32,
        level_end: u32,
        lvl: u32,
        deadlock: bool,
    ) BfsError!LevelOutcome {
        assert(level_start < level_end);
        assert(ck.head == level_start);
        try self.prepare_level(ck, level_start, level_end, deadlock);
        try self.ensure_threads();
        self.dispatch(.expand);
        ck.fold_worker_interp_steps(self.pool);
        if (self.oom_flag.load(.acquire)) return error.OutOfMemory;
        const out = self.classify_expand_outcome(ck);
        if (out != .ok) {
            self.reset_workers();
            return out;
        }
        if (!try gb_compact_par_commit.commit_par_level(self, ck, lvl)) {
            self.reset_workers();
            return .overflow;
        }
        self.reset_workers();
        assert(ck.head == level_end);
        return .ok;
    }

    fn classify_expand_outcome(self: *CompactParRunner, ck: *Checker) LevelOutcome {
        assert(self.chunks.items.len == self.num_chunks);
        assert(ck.packed_active);
        if (self.cancelled_flag.load(.acquire)) return .cancelled;
        if (self.mismatch_flag.load(.acquire)) {
            const lo: u64 = self.mismatch_var_lo.load(.acquire);
            const hi: u64 = self.mismatch_var_hi.load(.acquire);
            ck.packed_mismatch_mask |= lo | (hi << 32);
            return .mismatch;
        }
        if (self.overflow_flag.load(.acquire)) return .overflow;
        if (self.high_deg_flag.load(.acquire)) return .high_deg;
        if (self.min_fail_parent.load(.acquire) != no_parent) return .fail_sid;
        return .ok;
    }

    fn reset_workers(self: *CompactParRunner) void {
        assert(self.pool.workers.len >= 1);
        assert(self.pool.workers.len <= max_general_workers);
        for (self.pool.workers) |*w| w.reset_level();
    }

    fn stop_expand(self: *const CompactParRunner) bool {
        assert(self.num_chunks > 0);
        assert(self.chunk_size > 0);
        return self.oom_flag.load(.acquire) or
            self.overflow_flag.load(.acquire) or
            self.high_deg_flag.load(.acquire) or
            self.mismatch_flag.load(.acquire) or
            self.cancelled_flag.load(.acquire);
    }

    fn run_expand(self: *CompactParRunner, id: u32) void {
        assert(id < self.pool.workers.len);
        assert(self.chunk_size > 0);
        const w = &self.pool.workers[id];
        defer w.env.reset_scratch();
        var local_ins: u32 = 0;
        while (true) {
            if (self.stop_expand()) break;
            if (self.ck.is_cancelled()) {
                self.cancelled_flag.store(true, .release);
                break;
            }
            const cid = self.next_chunk.fetchAdd(1, .monotonic);
            if (cid >= self.num_chunks) break;
            const p_start = self.level_start + cid * self.chunk_size;
            const p_end = @min(self.level_end, p_start + self.chunk_size);
            if (p_start >= self.min_fail_parent.load(.acquire)) break;
            const parent_start: u32 = @intCast(w.parents.items.len);
            if (!self.expand_chunk(w, p_start, p_end, &local_ins)) return;
            const p_count: u32 = @as(u32, @intCast(w.parents.items.len)) - parent_start;
            self.chunks.items[cid] = .{
                .worker_id = @intCast(id),
                .parent_start = parent_start,
                .parent_count = p_count,
            };
        }
        if (local_ins > 0) _ = self.tbl.atomic_size.fetchAdd(local_ins, .monotonic);
    }

    fn expand_chunk(
        self: *CompactParRunner,
        w: *GeneralWorker,
        p_start: u32,
        p_end: u32,
        local_ins: *u32,
    ) bool {
        assert(p_start <= p_end);
        assert(self.ck.packed_active);
        const ck = self.ck;
        const stride: usize = ck.packed_schema.total_slots;
        const cm = &w.env.compiled;
        const n_acts = w.env.actions.items.len;
        const p_entries = ck.packed_code.action_entries;
        var ictx: GeneralWorker.WorkerInternCtx = .{ .w = w, .leaves = &ck.packed_leaves };
        const interner: packed_row.LeafInterner = .{
            .ctx = @ptrCast(&ictx),
            .leaves = &ck.packed_leaves,
            .intern_fn = GeneralWorker.intern_leaf_worker_cb,
        };
        var pctx = ck.make_pred_pctx(w.cur_slots_buf[0..stride], null, &w.leaf_buf, &w.op_cache);
        pctx.interner = interner;
        pctx.out_packed_rows = &w.packed_rows;
        pctx.out_packed_gpa = w.gpa;
        var batch_opt = w.vm.prepare_action_batch(cm, w.env, &pctx, w.n, &w.acts, false);
        const bp_opt: ?*general_ir.VmExec.PackedActionBatch =
            if (batch_opt != null) &batch_opt.? else null;
        var sid = p_start;
        while (sid < p_end) : (sid += 1) {
            if (sid >= self.min_fail_parent.load(.acquire) or self.stop_expand()) break;
            if (!self.expand_parent(
                w,
                sid,
                stride,
                cm,
                n_acts,
                p_entries,
                interner,
                &pctx,
                bp_opt,
                local_ins,
            )) return false;
        }
        return true;
    }

    fn expand_parent(
        self: *CompactParRunner,
        w: *GeneralWorker,
        sid: u32,
        stride: usize,
        cm: *const general_ir.CompiledModel,
        n_acts: usize,
        p_entries: []const u32,
        interner: packed_row.LeafInterner,
        pctx: *general_ir.PackedExecCtx,
        bp_opt: ?*general_ir.VmExec.PackedActionBatch,
        local_ins: *u32,
    ) bool {
        assert(self.ck.packed_active);
        assert(sid < self.level_end);
        const ck = self.ck;
        w.leaf_buf.next_parent();
        defer {
            w.leaf_buf.clear_ephem();
            w.reset_temp_stage();
            maybe_reset_packed_scratch_env(w.env);
        }
        const cur_slots = ck.packed_all.read_row(sid, &w.cur_slots_buf);
        value.truncate_list(&w.packed_rows, 0);
        value.truncate_list(&w.acts, 0);
        w.stutter_count = 0;
        pctx.cur_slots = cur_slots;
        if (bp_opt) |bp| {
            bp.orig_cur_slots = cur_slots;
            bp.vm.jit_ctx.cur_ptr = @intFromPtr(cur_slots.ptr);
        }
        const ex: SharedEval.PackedExpCtx = .{
            .ck = ck,
            .cm = cm,
            .sid = sid,
            .cur_slots = cur_slots,
            .interner = interner,
            .pctx = pctx,
            .stutter_out = &w.stutter_count,
        };
        const exp_ok = SharedEval.run_actions_packed_loop(
            w,
            ex,
            p_entries,
            n_acts,
            bp_opt,
        ) catch |err| return self.handle_worker_err(w, sid, err);
        if (!exp_ok) return self.record_worker_fail(w, sid);
        if (w.acts.items.len == 0 and self.deadlock) return self.record_worker_fail(w, sid);
        return self.process_parent_succs(w, sid, stride, cur_slots, local_ins);
    }

    fn process_parent_succs(
        self: *CompactParRunner,
        w: *GeneralWorker,
        sid: u32,
        stride: usize,
        cur_slots: []const LeafId,
        local_ins: *u32,
    ) bool {
        assert(cur_slots.len == stride);
        assert(self.ck.packed_active);
        const succ_start: u32 = @intCast(w.packed_succs.items.len);
        const old_start: u32 = @intCast(w.packed_old_edges.items.len);
        const total = w.acts.items.len;
        var k: usize = 0;
        while (k < total) : (k += 1) {
            const t_slots = w.packed_rows.items[k * stride ..][0..stride];
            const ai: i32 = @intCast(w.acts.items[k]);
            const ok = self.process_one_succ(
                w,
                sid,
                cur_slots,
                t_slots,
                ai,
                @intCast(k),
                succ_start,
                old_start,
                local_ins,
            ) catch |err| return self.handle_worker_err(w, sid, err);
            if (!ok) return false;
        }
        const slen: u32 = @as(u32, @intCast(w.packed_succs.items.len)) - succ_start;
        const olen: u32 = @as(u32, @intCast(w.packed_old_edges.items.len)) - old_start;
        if (olen > 64 or slen > 64) {
            self.high_deg_flag.store(true, .release);
            return false;
        }
        w.parents.append(w.gpa, .{
            .sid = sid,
            .gen_count = @as(u32, @intCast(total)) + w.stutter_count +
                w.env.cdot_extra_generated,
            .succ_start = succ_start,
            .succ_len = slen,
            .old_start = old_start,
            .old_len = olen,
        }) catch {
            self.oom_flag.store(true, .release);
            return false;
        };
        return true;
    }

    fn process_one_succ(
        self: *CompactParRunner,
        w: *GeneralWorker,
        sid: u32,
        s_slots: []const LeafId,
        t_slots: []const LeafId,
        ai: i32,
        ordinal: u32,
        succ_start: u32,
        old_start: u32,
        local_ins: *u32,
    ) value.Error!bool {
        assert(s_slots.len == t_slots.len);
        assert(self.ck.packed_active);
        const key = self.tbl.encode_key(t_slots) orelse {
            self.overflow_flag.store(true, .release);
            return false;
        };
        const res = self.tbl.atomic_insert_level(key, sid, local_ins);
        if (res == .table_full) {
            self.overflow_flag.store(true, .release);
            return false;
        }
        const unseen = res == .inserted;
        var dmask = packed_row.slot_mask_empty;
        if ((unseen and self.has_invs) or self.has_imp) {
            const cm = gb_compact_par_commit.diff_masks(self.ck, s_slots, t_slots, &dmask);
            const need_inv = unseen and self.has_invs and (cm & self.ck.packed_inv_read_mask) != 0;
            if (need_inv or self.has_imp) {
                if (!try w.check_succ_preds_packed(
                    self.ck,
                    s_slots,
                    t_slots,
                    cm,
                    dmask,
                    need_inv,
                )) {
                    _ = self.min_fail_parent.fetchMin(sid, .acq_rel);
                    return false;
                }
            }
        }
        return self.stage_succ_res(
            w,
            t_slots,
            key,
            res,
            dmask,
            ai,
            ordinal,
            succ_start,
            old_start,
        );
    }

    fn stage_succ_res(
        self: *CompactParRunner,
        w: *GeneralWorker,
        t_slots: []const LeafId,
        key: u32,
        res: gb_compact_tbl.AtomicInsert,
        dmask: packed_row.SlotMask,
        ai: i32,
        ordinal: u32,
        succ_start: u32,
        old_start: u32,
    ) BfsError!bool {
        assert(self.ck.packed_active);
        assert(res != .table_full);
        switch (res) {
            .old_level => |old_id| {
                if (!w.parent_has_old_edge(old_start, old_id)) {
                    try w.packed_old_edges.append(w.gpa, .{ .to = old_id, .ai = ai });
                }
                return true;
            },
            .cur_level => |cl| {
                const fp_key: PackedFpKey = .{
                    .fp = .{ .lo = cl.slot, .hi = key },
                    .acc = value.Fp128.zero,
                };
                if (!cl.need_stage) {
                    return w.stage_packed_edge_only(ordinal, ai, succ_start, key, fp_key);
                }
                return w.stage_packed_succ(self.ck, t_slots, dmask, ai, ordinal, key, fp_key);
            },
            .inserted => |slot| {
                const fp_key: PackedFpKey = .{
                    .fp = .{ .lo = slot, .hi = key },
                    .acc = value.Fp128.zero,
                };
                return w.stage_packed_succ(self.ck, t_slots, dmask, ai, ordinal, key, fp_key);
            },
            .table_full => unreachable,
        }
    }

    fn handle_worker_err(
        self: *CompactParRunner,
        w: *GeneralWorker,
        sid: u32,
        err: value.Error,
    ) bool {
        assert(w.initialized);
        assert(sid < self.level_end);
        if (err == error.OutOfMemory) {
            self.oom_flag.store(true, .release);
        } else {
            _ = self.min_fail_parent.fetchMin(sid, .acq_rel);
        }
        return false;
    }

    fn record_worker_fail(self: *CompactParRunner, w: *GeneralWorker, sid: u32) bool {
        assert(w.initialized);
        assert(sid < self.level_end);
        if (w.packed_shape_mismatch) {
            const lo: u32 = @truncate(w.packed_mismatch_mask);
            const hi: u32 = @truncate(w.packed_mismatch_mask >> 32);
            _ = self.mismatch_var_lo.fetchOr(lo, .acq_rel);
            _ = self.mismatch_var_hi.fetchOr(hi, .acq_rel);
            self.mismatch_flag.store(true, .release);
        } else {
            _ = self.min_fail_parent.fetchMin(sid, .acq_rel);
        }
        return false;
    }
};
