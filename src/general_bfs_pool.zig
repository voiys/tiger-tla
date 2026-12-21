//! Parallel BFS worker pool: thread gates, level tasks and chunked commits.
const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const disk_store = @import("disk_store.zig");
const dst_yield = @import("dst_yield.zig");
const fpset_mod = @import("general_bfs_fpset.zig");
const frontier_mod = @import("general_bfs_frontier.zig");
const intern = @import("intern.zig");
const packed_row = @import("packed_row.zig");
const spin_barrier = @import("spin_barrier.zig");
const value = @import("value.zig");
const invalid = intern.invalid_id;
const no_parent = fpset_mod.no_parent;
const max_general_workers = fpset_mod.max_general_workers;
const ThreadGate = spin_barrier.ThreadGate;
const SpinBarrier = spin_barrier.SpinBarrier;
const AtomicLevelSet = frontier_mod.AtomicLevelSet;

const gb_checker = @import("general_bfs_checker.zig");
const gb_common = @import("general_bfs_common.zig");
const gb_worker = @import("general_bfs_worker.zig");
const general_bfs = @import("general_bfs.zig");
const Checker = gb_checker.Checker;
const ChunkMeta = gb_common.ChunkMeta;
const PoolTask = gb_common.PoolTask;
const WorkerThread = gb_common.WorkerThread;
const encode_store_err = gb_common.encode_store_err;
const worker_spin_limit = gb_common.worker_spin_limit;
const BfsError = general_bfs.BfsError;
const FpSet128 = general_bfs.FpSet128;
const GeneralWorker = gb_worker.GeneralWorker;

pub const GeneralWorkerPool = struct {
    gpa: std.mem.Allocator,
    workers: []GeneralWorker,
    threads: [max_general_workers - 1]WorkerThread = undefined,
    thread_count: u32 = 0,
    thread_gate: std.atomic.Value(ThreadGate) = .init(.pending),
    start: SpinBarrier,
    done: SpinBarrier,
    stopping: bool = false,
    task: PoolTask = .expand,
    checker: *const Checker = undefined,
    atomic_fps: ?*FpSet128 = null,
    packed_mode: bool = false,
    shape_mismatch_flag: std.atomic.Value(bool) = .init(false),
    mismatch_var_lo: std.atomic.Value(u32) = .init(0),
    mismatch_var_hi: std.atomic.Value(u32) = .init(0),
    level_start: u32 = 0,
    level_end: u32 = 0,
    full_level_end: u32 = 0,
    chunk_size: u32 = 32,
    num_chunks: u32 = 0,
    deadlock: bool = false,
    chunks: std.ArrayList(ChunkMeta) = .empty,
    level_set: AtomicLevelSet = .{},
    next_chunk: std.atomic.Value(u32) = .init(0),
    min_fail_parent: std.atomic.Value(u32) = .init(no_parent),
    need_serial_flag: std.atomic.Value(bool) = .init(false),
    oom_flag: std.atomic.Value(bool) = .init(false),
    dedup_store: ?*const disk_store.DiskFpStore = null,
    dedup_queries: []const disk_store.BatchQuery = &.{},
    dedup_starts: [disk_store.fp_num_partitions + 1]usize = @splat(0),
    dedup_hits: []bool = &.{},
    next_part: std.atomic.Value(u32) = .init(0),
    dedup_err: std.atomic.Value(u8) = .init(0),
    commit_next_packed: []packed_row.LeafId = &.{},
    commit_next_accs: []value.Fp128 = &.{},
    commit_parent: []u32 = &.{},
    commit_step: []u32 = &.{},
    commit_packed_all: ?*packed_row.PackedRowStore = null,
    commit_state_base: u32 = 0,
    commit_lvl: u32 = 0,
    commit_level: []u32 = &.{},
    commit_act: []i32 = &.{},
    commit_edge_to: []u32 = &.{},
    commit_edge_act: []i32 = &.{},
    commit_edge_deg: []u32 = &.{},

    pub fn create(
        gpa: std.mem.Allocator,
        ck: *const Checker,
        count: u32,
    ) BfsError!*GeneralWorkerPool {
        assert(count >= 1);
        assert(count <= max_general_workers);
        assert(ck.env.frozen);
        const pool = try gpa.create(GeneralWorkerPool);
        errdefer gpa.destroy(pool);
        const workers = try gpa.alloc(GeneralWorker, count);
        errdefer gpa.free(workers);
        for (workers) |*w| w.initialized = false;
        pool.* = .{
            .gpa = gpa,
            .workers = workers,
            .start = SpinBarrier.init(count, ck.env.ctx.io),
            .done = SpinBarrier.init(count, ck.env.ctx.io),
        };
        pool.start.spin_limit = worker_spin_limit;
        pool.done.spin_limit = worker_spin_limit;
        errdefer pool.deinit();
        for (pool.workers) |*w| try w.init_in_place(gpa, ck);
        return pool;
    }

    pub fn ensure_threads(self: *GeneralWorkerPool) BfsError!void {
        assert(self.workers.len >= 1);
        assert(self.workers.len <= max_general_workers);
        assert(!self.stopping);
        if (comptime builtin.target.os.tag == .freestanding) return;
        if (self.workers.len <= 1 or self.thread_count > 0) return;
        try self.start_threads();
    }

    pub fn deinit(self: *GeneralWorkerPool) void {
        assert(self.workers.len >= 1);
        assert(self.workers.len <= max_general_workers);
        self.stop_threads();
        for (self.workers) |*w| w.deinit();
        const gpa = self.gpa;
        self.level_set.deinit(gpa);
        self.chunks.deinit(gpa);
        gpa.free(self.workers);
        gpa.destroy(self);
    }

    pub fn start_threads(self: *GeneralWorkerPool) BfsError!void {
        assert(self.thread_count == 0);
        assert(self.workers.len >= 1);
        if (comptime builtin.target.os.tag == .freestanding) return;
        if (self.workers.len == 1) return;
        self.stopping = false;
        self.thread_gate.store(.pending, .monotonic);
        errdefer {
            dst_yield.yield_point(.pool_before_gate_cancel);
            self.thread_gate.store(.cancelled, .release);
            for (self.threads[0..self.thread_count]) |t| t.join();
            self.thread_count = 0;
        }
        while (self.thread_count + 1 < self.workers.len) : (self.thread_count += 1) {
            const id: u32 = self.thread_count + 1;
            self.threads[self.thread_count] = std.Thread.spawn(
                .{},
                thread_main,
                .{ self, id },
            ) catch return error.OutOfMemory;
        }
        dst_yield.yield_point(.pool_after_spawn);
        self.thread_gate.store(.running, .release);
    }

    pub fn stop_threads(self: *GeneralWorkerPool) void {
        if (comptime builtin.target.os.tag == .freestanding) return;
        if (self.thread_count == 0) return;
        assert(self.thread_count + 1 == self.workers.len);
        assert(!self.stopping);
        self.stopping = true;
        self.start.wait();
        for (self.threads[0..self.thread_count]) |t| t.join();
        self.thread_count = 0;
    }

    pub fn dispatch(self: *GeneralWorkerPool, task: PoolTask) void {
        assert(self.workers.len >= 1);
        assert(!self.stopping);
        if (comptime builtin.target.os.tag != .freestanding) {
            assert(self.workers.len == 1 or self.thread_count + 1 == self.workers.len);
        }
        self.task = task;
        if (self.workers.len > 1) {
            self.start.wait();
            self.run_task(0);
            self.done.wait();
        } else {
            self.run_task(0);
        }
    }

    pub fn thread_main(self: *GeneralWorkerPool, id: u32) void {
        if (comptime builtin.target.os.tag == .freestanding) return;
        assert(id > 0);
        assert(id < self.workers.len);
        while (self.thread_gate.load(.acquire) == .pending) std.atomic.spinLoopHint();
        dst_yield.yield_point(.pool_worker_after_gate);
        if (self.thread_gate.load(.acquire) == .cancelled) return;
        while (true) {
            dst_yield.yield_point(.pool_worker_before_start);
            self.start.wait();
            if (self.stopping) return;
            self.run_task(id);
            self.done.wait();
        }
    }

    pub fn run_task(self: *GeneralWorkerPool, id: u32) void {
        assert(id < self.workers.len);
        assert(self.workers.len <= max_general_workers);
        switch (self.task) {
            .expand => self.run_worker(id),
            .dedup_disk => self.run_dedup_worker(id),
            .commit_count_packed => self.run_commit_count_packed(id),
            .commit_scatter_packed => self.run_commit_scatter_packed(id),
            .commit_count_packed_record => self.run_commit_count_packed_record(id),
            .commit_scatter_record_states => self.run_commit_scatter_record_states(id),
            .commit_scatter_record_edges => self.run_commit_scatter_record_edges(id),
        }
    }

    pub fn run_dedup_worker(self: *GeneralWorkerPool, id: u32) void {
        assert(id < self.workers.len);
        const store = self.dedup_store.?;
        const w = &self.workers[id];
        if (w.dedup_scratch == null) {
            w.dedup_scratch = disk_store.LookupScratch.init(w.gpa) catch {
                self.oom_flag.store(true, .release);
                return;
            };
        }
        while (true) {
            if (self.oom_flag.load(.acquire) or self.dedup_err.load(.acquire) != 0) break;
            const pid = self.next_part.fetchAdd(1, .monotonic);
            if (pid >= disk_store.fp_num_partitions) break;
            const s = self.dedup_starts[pid];
            const e = self.dedup_starts[pid + 1];
            if (s == e) continue;
            store.lookup_partition_queries(
                w.gpa,
                @intCast(pid),
                self.dedup_queries[s..e],
                self.dedup_hits,
                &w.dedup_scratch.?,
            ) catch |err| {
                if (err == error.OutOfMemory) {
                    self.oom_flag.store(true, .release);
                } else {
                    _ = self.dedup_err.cmpxchgStrong(0, encode_store_err(err), .acq_rel, .acquire);
                }
                return;
            };
        }
    }

    pub fn commit_chunk_range(
        self: *const GeneralWorkerPool,
        id: u32,
    ) struct { s: usize, e: usize } {
        const wcount: usize = self.workers.len;
        const nc: usize = self.chunks.items.len;
        assert(wcount > 0);
        assert(id < wcount);
        const s = (nc * id) / wcount;
        const e = (nc * (id + 1)) / wcount;
        return .{ .s = s, .e = e };
    }

    pub inline fn run_commit_count_mode(
        self: *GeneralWorkerPool,
        id: u32,
        comptime record: bool,
    ) void {
        assert(id < self.workers.len);
        const afps = self.atomic_fps.?;
        const rng = self.commit_chunk_range(id);
        const my_w = &self.workers[id];
        for (self.chunks.items[rng.s..rng.e]) |*cm| {
            if (cm.parent_count == 0) continue;
            const w = &self.workers[cm.worker_id];
            const ps_slice = w.parents.items[cm.parent_start..][0..cm.parent_count];
            const last_p = ps_slice[ps_slice.len - 1];
            const end_s = last_p.succ_start + last_p.succ_len;
            var chunk_won: u32 = 0;
            var chunk_gen: u64 = 0;
            var chunk_edges: u32 = 0;
            for (ps_slice) |pp| {
                chunk_gen += pp.gen_count;
                if (record) chunk_edges += pp.old_len + pp.succ_len;
                var fresh: u32 = 0;
                const ss = w.packed_succs.items[pp.succ_start..][0..pp.succ_len];
                for (ss, 0..) |*ps, s_idx| {
                    const pf_idx = pp.succ_start + s_idx + 24;
                    if (pf_idx < end_s) {
                        const pf = w.packed_succs.items[pf_idx];
                        const ok_pf = (!record or pf.row_start != invalid) and
                            pf.fp_slot != no_parent;
                        if (ok_pf) {
                            @prefetch(&afps.owner_sids[pf.fp_slot], .{
                                .rw = .read,
                                .locality = 1,
                                .cache = .data,
                            });
                            @prefetch(&afps.groups[pf.fp_slot / fpset_mod.group_width], .{
                                .rw = .write,
                                .locality = 1,
                                .cache = .data,
                            });
                        }
                    }
                    assert(ps.fp_slot != no_parent);
                    dst_yield.yield_point(.pool_before_commit_slot);
                    const won = (!record or ps.row_start != invalid) and
                        afps.commit_slot_parallel(ps.fp_slot, pp.sid);
                    if (won) {
                        if (record) ps.old_id = 1;
                        fresh += 1;
                    } else if (!record) {
                        ps.fp_slot = no_parent;
                    }
                }
                chunk_won += fresh;
                my_w.record_outdeg_local(fresh) catch {
                    self.oom_flag.store(true, .release);
                    return;
                };
            }
            cm.won_count = chunk_won;
            cm.gen_count = chunk_gen;
            if (record) cm.edge_count = chunk_edges;
        }
    }

    pub fn run_commit_count_packed(self: *GeneralWorkerPool, id: u32) void {
        self.run_commit_count_mode(id, false);
    }

    pub inline fn copy_remapped_packed(
        dst: []packed_row.LeafId,
        src: []const packed_row.LeafId,
        raw: *const [packed_row.max_flat_slots]bool,
        remap: []const packed_row.LeafId,
        has_local: bool,
    ) void {
        if (!has_local) {
            @memcpy(dst, src);
            return;
        }
        for (src, 0..) |lid, si| {
            dst[si] = if (!raw[si] and (lid & packed_row.local_leaf_bit) != 0)
                remap[lid & ~packed_row.local_leaf_bit]
            else
                lid;
        }
    }

    pub fn run_commit_scatter_packed(self: *GeneralWorkerPool, id: u32) void {
        assert(id < self.workers.len);
        const save_accs = !self.checker.packed_sym.active;
        const rng = self.commit_chunk_range(id);
        for (self.chunks.items[rng.s..rng.e]) |cm| {
            if (cm.won_count == 0) continue;
            self.scatter_packed_chunk(cm, save_accs);
        }
    }

    pub inline fn scatter_packed_chunk(
        self: *GeneralWorkerPool,
        cm: ChunkMeta,
        save_accs: bool,
    ) void {
        assert(cm.won_count > 0);
        assert(cm.worker_id < self.workers.len);
        const ck = self.checker;
        const stride: usize = ck.packed_schema.total_slots;
        const raw = &ck.packed_schema.slot_is_raw;
        const w = &self.workers[cm.worker_id];
        const ps_slice = w.parents.items[cm.parent_start..][0..cm.parent_count];
        var out_idx: usize = cm.dst_offset;
        for (ps_slice) |pp| {
            const ss = w.packed_succs.items[pp.succ_start..][0..pp.succ_len];
            for (ss) |ps| {
                if (ps.fp_slot == no_parent) continue;
                const src = w.staged_packed.items[ps.row_start..][0..stride];
                const dst = self.commit_next_packed[out_idx * stride ..][0..stride];
                copy_remapped_packed(dst, src, raw, w.leaf_buf.remap.items, ps.has_local_leaf);
                if (save_accs) self.commit_next_accs[out_idx] = ps.acc;
                self.commit_parent[out_idx] = pp.sid;
                self.commit_step[out_idx] = ps.ordinal;
                out_idx += 1;
            }
        }
        assert(out_idx == cm.dst_offset + cm.won_count);
    }

    pub fn run_commit_count_packed_record(self: *GeneralWorkerPool, id: u32) void {
        self.run_commit_count_mode(id, true);
    }

    pub fn run_commit_scatter_record_states(self: *GeneralWorkerPool, id: u32) void {
        assert(id < self.workers.len);
        assert(self.atomic_fps != null);
        assert(self.commit_packed_all != null);
        const rng = self.commit_chunk_range(id);
        for (self.chunks.items[rng.s..rng.e]) |cm| {
            if (cm.won_count == 0) continue;
            self.scatter_record_chunk(cm);
        }
    }

    pub inline fn scatter_record_chunk(self: *GeneralWorkerPool, cm: ChunkMeta) void {
        assert(cm.won_count > 0);
        assert(cm.worker_id < self.workers.len);
        const ck = self.checker;
        const afps = self.atomic_fps.?;
        const store = self.commit_packed_all.?;
        const stride: usize = ck.packed_schema.total_slots;
        const raw = &ck.packed_schema.slot_is_raw;
        var tmp: [packed_row.max_flat_slots]packed_row.LeafId = undefined;
        const w = &self.workers[cm.worker_id];
        const ps_slice = w.parents.items[cm.parent_start..][0..cm.parent_count];
        var out_idx: u32 = cm.dst_offset;
        for (ps_slice) |pp| {
            const ss = w.packed_succs.items[pp.succ_start..][0..pp.succ_len];
            for (ss) |ps| {
                if (ps.old_id != 1) continue;
                const new_id = self.commit_state_base + out_idx;
                const src = w.staged_packed.items[ps.row_start..][0..stride];
                const row = if (!ps.has_local_leaf) src else blk: {
                    copy_remapped_packed(tmp[0..stride], src, raw, w.leaf_buf.remap.items, true);
                    break :blk tmp[0..stride];
                };
                store.write_row(new_id, row);
                self.commit_next_accs[out_idx] = ps.acc;
                self.commit_parent[out_idx] = pp.sid;
                self.commit_level[out_idx] = self.commit_lvl;
                self.commit_act[out_idx] = ps.ai;
                afps.ids[ps.fp_slot] = new_id;
                out_idx += 1;
            }
        }
        assert(out_idx == cm.dst_offset + cm.won_count);
    }

    pub fn run_commit_scatter_record_edges(self: *GeneralWorkerPool, id: u32) void {
        assert(id < self.workers.len);
        const afps = self.atomic_fps.?;
        const rng = self.commit_chunk_range(id);
        for (self.chunks.items[rng.s..rng.e]) |cm| {
            if (cm.parent_count == 0) continue;
            const w = &self.workers[cm.worker_id];
            const ps_slice = w.parents.items[cm.parent_start..][0..cm.parent_count];
            const end_s = ps_slice[ps_slice.len - 1].succ_start +
                ps_slice[ps_slice.len - 1].succ_len;
            var e_idx: usize = cm.edge_offset;
            for (ps_slice) |pp| {
                const olds = w.packed_old_edges.items[pp.old_start..][0..pp.old_len];
                for (olds) |oe| {
                    self.commit_edge_to[e_idx] = oe.to;
                    self.commit_edge_act[e_idx] = oe.ai;
                    e_idx += 1;
                }
                const ss = w.packed_succs.items[pp.succ_start..][0..pp.succ_len];
                for (ss, 0..) |ps, s_idx| {
                    const pf_idx = pp.succ_start + s_idx + 24;
                    if (pf_idx < end_s) {
                        const pf_slot = w.packed_succs.items[pf_idx].fp_slot;
                        @prefetch(&afps.ids[pf_slot], .{ .rw = .read, .locality = 1 });
                    }
                    const dst_id = afps.ids[ps.fp_slot];
                    assert(dst_id >= self.commit_state_base);
                    self.commit_edge_to[e_idx] = dst_id;
                    self.commit_edge_act[e_idx] = ps.ai;
                    e_idx += 1;
                }
                self.commit_edge_deg[pp.sid] = pp.old_len + pp.succ_len;
            }
            assert(e_idx == cm.edge_offset + cm.edge_count);
        }
    }

    pub fn run_worker_chunk(
        self: *GeneralWorkerPool,
        w: *GeneralWorker,
        ck: *const Checker,
        p_start: u32,
        p_end: u32,
    ) bool {
        assert(p_start <= p_end);
        assert(w.initialized);
        var sid = p_start;
        while (sid < p_end) : (sid += 1) {
            if (sid >= self.min_fail_parent.load(.acquire)) break;
            const ok = (if (self.packed_mode)
                w.process_parent_packed(ck, self.atomic_fps, &self.level_set, sid, self.deadlock)
            else
                w.process_parent(
                    ck,
                    self.atomic_fps,
                    &self.level_set,
                    sid,
                    self.full_level_end,
                    self.deadlock,
                )) catch {
                self.oom_flag.store(true, .release);
                return false;
            };
            if (w.packed_shape_mismatch) {
                const lo: u32 = @truncate(w.packed_mismatch_mask);
                const hi: u32 = @truncate(w.packed_mismatch_mask >> 32);
                _ = self.mismatch_var_lo.fetchOr(lo, .acq_rel);
                _ = self.mismatch_var_hi.fetchOr(hi, .acq_rel);
                self.shape_mismatch_flag.store(true, .release);
                return false;
            }
            if (w.env.pool.need_serial) {
                self.need_serial_flag.store(true, .release);
                return false;
            }
            if (!ok) {
                _ = self.min_fail_parent.fetchMin(sid, .acq_rel);
                break;
            }
        }
        return true;
    }

    pub fn run_worker(self: *GeneralWorkerPool, id: u32) void {
        assert(id < self.workers.len);
        assert(self.chunk_size > 0);
        const w = &self.workers[id];
        defer w.env.reset_scratch();
        const ck = self.checker;
        while (true) {
            if (self.oom_flag.load(.acquire) or self.need_serial_flag.load(.acquire) or
                self.shape_mismatch_flag.load(.acquire)) break;
            dst_yield.yield_point(.pool_before_chunk_fetch);
            const cid = self.next_chunk.fetchAdd(1, .monotonic);
            if (cid >= self.num_chunks) break;
            const p_start = self.level_start + cid * self.chunk_size;
            const p_end = @min(self.level_end, p_start + self.chunk_size);
            if (p_start >= self.min_fail_parent.load(.acquire)) break;
            const parent_start: u32 = @intCast(w.parents.items.len);
            if (!self.run_worker_chunk(w, ck, p_start, p_end)) return;
            const p_count: u32 = @as(u32, @intCast(w.parents.items.len)) - parent_start;
            self.chunks.items[cid] = .{
                .worker_id = @intCast(id),
                .parent_start = parent_start,
                .parent_count = p_count,
            };
        }
        if (self.atomic_fps) |afps| {
            if (w.local_atomic_ins > 0) {
                dst_yield.yield_point(.pool_before_final_flush);
                const old_sz = afps.atomic_size.fetchAdd(w.local_atomic_ins, .monotonic);
                dst_yield.record_u32(&afps.atomic_size.raw, old_sz +% w.local_atomic_ins);
                w.local_atomic_ins = 0;
            }
        }
    }
};
