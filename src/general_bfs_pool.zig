//! Parallel BFS worker pool: thread gates, level tasks and chunked commits.
const std = @import("std");
const assert = std.debug.assert;
const disk_store = @import("disk_store.zig");
const dst_yield = @import("dst_yield.zig");
const fast_fpset_mod = @import("general_bfs_fast_fpset.zig");
const fpset_mod = @import("general_bfs_fpset.zig");
const frontier_mod = @import("general_bfs_frontier.zig");
const intern = @import("intern.zig");
const packed_row = @import("packed_row.zig");
const value = @import("value.zig");
const worker_pool_mod = @import("worker_pool.zig");
const invalid = intern.invalid_id;
const no_parent = fpset_mod.no_parent;
const max_general_workers = fpset_mod.max_general_workers;
const FastFpSet128 = fast_fpset_mod.FastFpSet128;
const AtomicLevelSet = frontier_mod.AtomicLevelSet;
const WorkerPool = worker_pool_mod.WorkerPool;

const gb_checker = @import("general_bfs_checker.zig");
const gb_common = @import("general_bfs_common.zig");
const gb_rej_cache = @import("general_bfs_rej_cache.zig");
const gb_worker = @import("general_bfs_worker.zig");
const general_bfs = @import("general_bfs.zig");
const Checker = gb_checker.Checker;
const ChunkMeta = gb_common.ChunkMeta;
const PoolTask = gb_common.PoolTask;
const encode_store_err = gb_common.encode_store_err;
const worker_spin_limit = gb_common.worker_spin_limit;
const BfsError = general_bfs.BfsError;
const FpSet128 = general_bfs.FpSet128;
const GeneralWorker = gb_worker.GeneralWorker;

pub const ClaimLog = struct {
    pub const max_cap: usize = 16_384;

    slots: std.ArrayList(u32) align(64) = .empty,
    overflow: bool = false,

    pub fn deinit(self: *ClaimLog, gpa: std.mem.Allocator) void {
        assert(self.slots.items.len <= self.slots.capacity);
        assert(self.slots.items.len <= max_cap);
        self.slots.deinit(gpa);
        self.* = .{};
    }

    pub fn reset(self: *ClaimLog, gpa: std.mem.Allocator) void {
        assert(self.slots.items.len <= self.slots.capacity);
        assert(self.slots.items.len <= max_cap);
        if (self.slots.capacity > max_cap) {
            self.slots.clearAndFree(gpa);
        } else {
            self.slots.clearRetainingCapacity();
        }
        self.overflow = false;
    }

    pub fn append(self: *ClaimLog, gpa: std.mem.Allocator, slot: u32) void {
        assert(slot != no_parent);
        assert(self.slots.items.len <= max_cap);
        if (self.overflow) return;
        if (self.slots.items.len >= max_cap) {
            self.overflow = true;
            return;
        }
        self.slots.append(gpa, slot) catch {
            self.overflow = true;
        };
    }
};

pub const GeneralWorkerPool = struct {
    gpa: std.mem.Allocator,
    workers: []align(64) GeneralWorker,
    team: WorkerPool,
    task: PoolTask = .expand,
    checker: *const Checker = undefined,
    atomic_fps: ?*FpSet128 = null,
    fast_fps: ?*FastFpSet128 = null,
    packed_mode: bool = false,
    shape_mismatch_flag: std.atomic.Value(bool) align(64) = .init(false),
    mismatch_var_lo: std.atomic.Value(u32) = .init(0),
    mismatch_var_hi: std.atomic.Value(u32) = .init(0),
    level_start: u32 = 0,
    level_end: u32 = 0,
    full_level_end: u32 = 0,
    chunk_size: u32 = 32,
    num_chunks: u32 = 0,
    deadlock: bool = false,
    packed_growth: struct {
        end: u32 = 0,
        parents: u32 = 0,
        fresh: u32 = 0,
        had_overflow: bool = false,
        overflow_unique: u32 = 0,
    } = .{},
    chunks: std.ArrayList(ChunkMeta) = .empty,
    level_set: AtomicLevelSet = .{},
    ovf_fps: FastFpSet128 = .{},
    active_workers: u32 = 1,
    rehash_src: []const fast_fpset_mod.FastFpBucket = &.{},
    rehash_dst: ?*FastFpSet128 = null,
    rehash_chunk_buckets: usize = 0,
    rehash_dontneed: bool = false,
    rehash_cursor: std.atomic.Value(usize) align(64) = .init(0),
    rehash_moved: std.atomic.Value(u32) align(64) = .init(0),
    next_chunk: std.atomic.Value(u32) align(64) = .init(0),
    min_fail_parent: std.atomic.Value(u32) align(64) = .init(no_parent),
    need_serial_flag: std.atomic.Value(bool) align(64) = .init(false),
    leaf_grow_flag: std.atomic.Value(bool) align(64) = .init(false),
    oom_flag: std.atomic.Value(bool) align(64) = .init(false),
    dedup_store: ?*const disk_store.DiskFpStore = null,
    dedup_queries: []const disk_store.BatchQuery = &.{},
    dedup_starts: [disk_store.fp_num_partitions + 1]usize = @splat(0),
    dedup_hits: []bool = &.{},
    next_part: std.atomic.Value(u32) align(64) = .init(0),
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
    worker_rej_caches: []gb_rej_cache.RejectedInvCache = &.{},
    can_cache_rej_invs: bool = false,
    claim_logs: []align(64) ClaimLog = &.{},
    claim_logs_active: bool = false,

    pub fn create(
        gpa: std.mem.Allocator,
        ck: *const Checker,
        count: u32,
    ) BfsError!*GeneralWorkerPool {
        assert(count >= 1);
        assert(count <= max_general_workers);
        assert(ck.env.frozen);
        const pool = try gpa.create(GeneralWorkerPool);
        var owned_by_pool = false;
        errdefer if (!owned_by_pool) gpa.destroy(pool);
        const workers = try gpa.alignedAlloc(GeneralWorker, .@"64", count);
        errdefer if (!owned_by_pool) gpa.free(workers);
        for (workers) |*w| w.initialized = false;
        const rej_caches = try gpa.alloc(gb_rej_cache.RejectedInvCache, count);
        errdefer if (!owned_by_pool) gpa.free(rej_caches);
        for (rej_caches) |*rc| rc.* = gb_rej_cache.RejectedInvCache.for_workers(count);
        const claim_logs = try gpa.alignedAlloc(ClaimLog, .@"64", count);
        errdefer if (!owned_by_pool) gpa.free(claim_logs);
        for (claim_logs) |*cl| cl.* = .{};
        var team = try WorkerPool.init(
            gpa,
            count,
            ck.env.ctx.io,
            worker_pool_mod.default_stack_size,
        );
        team.set_spin_limit(worker_spin_limit);
        pool.* = .{
            .gpa = gpa,
            .workers = workers,
            .worker_rej_caches = rej_caches,
            .claim_logs = claim_logs,
            .team = team,
        };
        owned_by_pool = true;
        errdefer pool.deinit();
        for (pool.workers) |*w| {
            try w.init_in_place(gpa, ck);
            w.worker_count = count;
        }
        return pool;
    }

    pub fn ensure_threads(self: *GeneralWorkerPool) BfsError!void {
        assert(self.workers.len >= 1);
        assert(self.workers.len <= max_general_workers);
        try self.team.ensure_threads();
    }

    pub fn deinit(self: *GeneralWorkerPool) void {
        assert(self.workers.len >= 1);
        assert(self.workers.len <= max_general_workers);
        self.team.deinit();
        for (self.workers) |*w| w.deinit();
        const gpa = self.gpa;
        for (self.worker_rej_caches) |*rc| rc.deinit(gpa);
        if (self.worker_rej_caches.len > 0) gpa.free(self.worker_rej_caches);
        for (self.claim_logs) |*cl| cl.deinit(gpa);
        if (self.claim_logs.len > 0) gpa.free(self.claim_logs);
        self.ovf_fps.deinit(gpa);
        self.level_set.deinit(gpa);
        self.chunks.deinit(gpa);
        gpa.free(self.workers);
        gpa.destroy(self);
    }

    pub fn stop_threads(self: *GeneralWorkerPool) void {
        self.team.stop_threads();
    }

    pub inline fn worker_index(self: *const GeneralWorkerPool, w: *const GeneralWorker) usize {
        assert(self.workers.len > 0);
        const base = @intFromPtr(self.workers.ptr);
        const addr = @intFromPtr(w);
        assert(addr >= base);
        const wi = (addr - base) / @sizeOf(GeneralWorker);
        assert(wi < self.workers.len);
        return wi;
    }

    pub inline fn worker_rej_cache(
        self: *GeneralWorkerPool,
        w: *const GeneralWorker,
    ) *gb_rej_cache.RejectedInvCache {
        assert(self.worker_rej_caches.len == self.workers.len);
        const wi = self.worker_index(w);
        return &self.worker_rej_caches[wi];
    }

    pub fn reset_claim_logs(self: *GeneralWorkerPool, active: bool) void {
        assert(self.claim_logs.len == self.workers.len);
        assert(self.workers.len >= 1);
        for (self.claim_logs) |*cl| cl.reset(self.gpa);
        self.claim_logs_active = active;
    }

    pub inline fn log_claimed_slot(
        self: *GeneralWorkerPool,
        w: *const GeneralWorker,
        slot: u32,
    ) void {
        assert(self.claim_logs.len == self.workers.len);
        assert(slot != no_parent);
        if (!self.claim_logs_active) return;
        const wi = self.worker_index(w);
        self.claim_logs[wi].append(w.gpa, slot);
    }

    pub fn undo_atomic_fps_provisional(self: *GeneralWorkerPool) void {
        assert(self.workers.len >= 1);
        const afps = self.atomic_fps orelse return;
        assert(afps.provisional_epoch_open);
        const cur_sz = afps.atomic_size.load(.acquire);
        assert(cur_sz >= afps.size);
        const claimed = cur_sz - afps.size;
        if (claimed == 0) {
            afps.close_provisional_epoch();
            return;
        }
        if (self.claim_logs_active) {
            var any_ovf = false;
            var total_logged: usize = 0;
            for (self.claim_logs) |*cl| {
                if (cl.overflow) {
                    any_ovf = true;
                    break;
                }
                total_logged += cl.slots.items.len;
            }
            if (!any_ovf) {
                assert(total_logged == claimed);
                for (self.claim_logs) |*cl| {
                    if (cl.slots.items.len > 0) afps.undo_claimed_slots(cl.slots.items);
                }
                afps.finish_undo_provisional();
                return;
            }
        }
        afps.strip_uncommitted_in_place();
    }

    fn run_task_cb(ctx: *anyopaque, id: u32) void {
        const self: *GeneralWorkerPool = @ptrCast(@alignCast(ctx));
        self.run_task(id);
    }

    pub fn dispatch(self: *GeneralWorkerPool, task: PoolTask) void {
        self.dispatch_subset(task, @intCast(self.workers.len));
    }

    pub fn dispatch_subset(self: *GeneralWorkerPool, task: PoolTask, active: u32) void {
        assert(self.workers.len >= 1);
        assert(self.workers.len <= max_general_workers);
        const eff: u32 = @min(@as(u32, @intCast(self.workers.len)), @max(active, 1));
        self.task = task;
        self.active_workers = eff;
        self.team.dispatch_subset(@ptrCast(self), run_task_cb, eff);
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
            .rehash_fast_fps => self.run_rehash_fast_fps(id),
        }
    }

    pub fn run_rehash_fast_fps(self: *GeneralWorkerPool, id: u32) void {
        assert(id < self.workers.len);
        assert(self.rehash_dst != null);
        const src = self.rehash_src;
        const dst = self.rehash_dst.?;
        const step = self.rehash_chunk_buckets;
        assert(step > 0);
        var local_moved: u32 = 0;
        while (true) {
            const start = self.rehash_cursor.fetchAdd(step, .monotonic);
            if (start >= src.len) break;
            const end = @min(src.len, start + step);
            for (src[start..end]) |*bkt| {
                for (bkt.fps) |e| {
                    assert(e.lo != fast_fpset_mod.slot_claiming);
                    if (e.lo >= 2) {
                        dst.place_winner(e);
                        local_moved += 1;
                    }
                }
            }
            if (self.rehash_dontneed) {
                FastFpSet128.madvise_source_chunk(src, start, end - start);
            }
        }
        if (local_moved > 0) _ = self.rehash_moved.fetchAdd(local_moved, .acq_rel);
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
        const wcount: usize = self.active_workers;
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
        assert(id < self.workers.len);
        if (self.fast_fps == null) return self.run_commit_count_mode(id, false);
        assert(self.level_set.active);
        const rng = self.commit_chunk_range(id);
        const mine = &self.workers[id];
        for (self.chunks.items[rng.s..rng.e]) |*cm| {
            const w = &self.workers[cm.worker_id];
            var won: u32 = 0;
            var gen: u64 = 0;
            for (w.parents.items[cm.parent_start..][0..cm.parent_count]) |pp| {
                gen += pp.gen_count;
                var fresh: u32 = 0;
                for (w.packed_succs.items[pp.succ_start..][0..pp.succ_len]) |*ps| {
                    if (ps.fp_slot == no_parent) continue;
                    if (ps.fp_slot == gb_common.ovf_winner_slot or
                        ps.fp_slot == gb_common.special_winner_slot)
                    {
                        fresh += 1;
                        continue;
                    }
                    const owner = self.level_set.slots[ps.fp_slot].min_sid.raw;
                    assert(owner <= pp.sid);
                    if (owner == pp.sid) {
                        fresh += 1;
                    } else {
                        ps.fp_slot = no_parent;
                    }
                }
                won += fresh;
                mine.record_outdeg_local(fresh) catch {
                    self.oom_flag.store(true, .release);
                    return;
                };
            }
            cm.won_count = won;
            cm.gen_count = gen;
        }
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
        const use_remap = !ck.packed_leaves.sharded_active();
        const ps_slice = w.parents.items[cm.parent_start..][0..cm.parent_count];
        var out_idx: usize = cm.dst_offset;
        for (ps_slice) |pp| {
            const ss = w.packed_succs.items[pp.succ_start..][0..pp.succ_len];
            for (ss, 0..) |ps, si| {
                if (ps.fp_slot == no_parent) continue;
                if (self.fast_fps) |fps| {
                    if (ps.fp_slot != gb_common.special_winner_slot) {
                        const ahead = pp.succ_start + si + 16;
                        if (ahead < w.packed_succs.items.len) {
                            fps.prefetch(w.packed_succs.items[ahead].fp);
                        }
                        fps.place_winner(ps.fp);
                    }
                }
                const src = w.staged_packed.items[ps.row_start..][0..stride];
                const dst = self.commit_next_packed[out_idx * stride ..][0..stride];
                copy_remapped_packed(
                    dst,
                    src,
                    raw,
                    w.leaf_buf.remap.items,
                    use_remap and ps.has_local_leaf,
                );
                if (save_accs) self.commit_next_accs[out_idx] = ps.acc;
                self.commit_parent[out_idx] = pp.sid;
                self.commit_step[out_idx] = Checker.packed_trace_tag(dst);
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
        const use_remap = !ck.packed_leaves.sharded_active();
        const ps_slice = w.parents.items[cm.parent_start..][0..cm.parent_count];
        var out_idx: u32 = cm.dst_offset;
        for (ps_slice) |pp| {
            const ss = w.packed_succs.items[pp.succ_start..][0..pp.succ_len];
            for (ss) |ps| {
                if (ps.old_id != 1) continue;
                const new_id = self.commit_state_base + out_idx;
                const src = w.staged_packed.items[ps.row_start..][0..stride];
                const row = if (!use_remap or !ps.has_local_leaf) src else blk: {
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
                w.process_parent_packed(
                    ck,
                    self.atomic_fps,
                    self.fast_fps,
                    &self.level_set,
                    sid,
                    self.deadlock,
                )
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
            if (w.had_leaf_index_full) {
                self.leaf_grow_flag.store(true, .release);
                return false;
            }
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

    fn flush_worker_atomic_ins(self: *GeneralWorkerPool, w: *GeneralWorker) void {
        if (self.packed_mode and self.checker.packed_leaves.sharded_active()) {
            self.checker.packed_leaves.flush_worker_leaf_ins(&w.local_leaf_ins);
        }
        if (w.local_atomic_ins == 0) return;
        if (self.atomic_fps) |afps| {
            const sz = &afps.atomic_size;
            dst_yield.yield_point(.pool_before_final_flush);
            const old_sz = sz.fetchAdd(w.local_atomic_ins, .monotonic);
            dst_yield.record_u32(&sz.raw, old_sz +% w.local_atomic_ins);
            w.local_atomic_ins = 0;
        }
    }

    pub fn run_worker(self: *GeneralWorkerPool, id: u32) void {
        assert(id < self.workers.len);
        assert(self.chunk_size > 0);
        const w = &self.workers[id];
        defer w.env.reset_scratch();
        defer self.flush_worker_atomic_ins(w);
        const ck = self.checker;
        while (true) {
            if (self.oom_flag.load(.acquire) or self.need_serial_flag.load(.acquire) or
                self.shape_mismatch_flag.load(.acquire) or
                self.leaf_grow_flag.load(.acquire)) break;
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
    }
};
