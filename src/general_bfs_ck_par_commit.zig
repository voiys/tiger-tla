//! Checker parallel unpacked level commit and arena merging.
const std = @import("std");
const assert = std.debug.assert;
const disk_store = @import("disk_store.zig");
const fpset_mod = @import("general_bfs_fpset.zig");
const frontier_mod = @import("general_bfs_frontier.zig");
const intern = @import("intern.zig");
const packed_row = @import("packed_row.zig");
const value = @import("value.zig");
const invalid = intern.invalid_id;
const no_parent = fpset_mod.no_parent;
const disk_seen_id = fpset_mod.disk_seen_id;
const ValueArena = frontier_mod.ValueArena;
const StoredValue = frontier_mod.StoredValue;
const Frontier = frontier_mod.Frontier;
const max_general_workers = fpset_mod.max_general_workers;

const gb_checker = @import("general_bfs_checker.zig");
const gb_common = @import("general_bfs_common.zig");
const gb_pool = @import("general_bfs_pool.zig");
const gb_sym_util = @import("general_bfs_sym_util.zig");
const gb_worker = @import("general_bfs_worker.zig");
const general_bfs = @import("general_bfs.zig");
const Checker = gb_checker.Checker;
const PackedPendingSucc = gb_common.PackedPendingSucc;
const PendingSucc = gb_common.PendingSucc;
const decode_store_err = gb_common.decode_store_err;
const max_flat_curr_stage = gb_common.max_flat_curr_stage;
const BfsError = general_bfs.BfsError;
const GeneralWorkerPool = gb_pool.GeneralWorkerPool;
const Failure = gb_sym_util.Failure;
const GeneralWorker = gb_worker.GeneralWorker;

const disk_batch_max = Checker.disk_batch_max;

pub fn commit_one_packed_succ_record(
    self: *Checker,
    w: *const GeneralWorker,
    sid: u32,
    ps: PackedPendingSucc,
    stride: usize,
    lvl: u32,
    fast_edges: bool,
) BfsError!bool {
    assert(self.packed_active);
    assert(self.record);
    assert(sid < self.head);
    if (ps.row_start == invalid) {
        const eid = self.fps.get(ps.fp).?;
        try self.append_edge_fast(sid, eid, ps.ai, fast_edges);
        return false;
    }
    const existing = try self.fps.put(self.gpa, ps.fp, self.count());
    if (existing) |eid| {
        try self.append_edge_fast(sid, eid, ps.ai, fast_edges);
        return false;
    }
    const id = self.count();
    var tmp: [packed_row.max_flat_slots]packed_row.LeafId = undefined;
    const row_slots = if (self.packed_leaves.sharded_active())
        w.staged_packed.items[ps.row_start..][0..stride]
    else
        self.remap_packed_row(w, ps, stride, &tmp);
    try self.packed_all.append_row(self.gpa, row_slots);
    try self.record_next_accs.append(self.gpa, ps.acc);
    try self.parent.append(self.gpa, sid);
    try self.level.append(self.gpa, lvl + 1);
    try self.act.append(self.gpa, ps.ai);
    self.total_distinct += 1;
    self.depth = @max(self.depth, lvl + 1);
    try self.append_edge_fast(sid, id, ps.ai, fast_edges);
    return true;
}

pub fn commit_chunks_packed_record(
    self: *Checker,
    pool: *GeneralWorkerPool,
    fail_sid: u32,
    lvl: u32,
) BfsError!void {
    assert(self.packed_active);
    assert(self.record);
    assert(pool.num_chunks == pool.chunks.items.len);
    const stride: usize = self.packed_schema.total_slots;
    for (pool.chunks.items) |cm| {
        if (cm.parent_count == 0) continue;
        const w = &pool.workers[cm.worker_id];
        const ps_slice = w.parents.items[cm.parent_start..][0..cm.parent_count];
        const first_p = ps_slice[0];
        const last_p = ps_slice[ps_slice.len - 1];
        const end_s = last_p.succ_start + last_p.succ_len;
        const chunk_edges = (end_s - first_p.succ_start) +
            ((last_p.old_start + last_p.old_len) - first_p.old_start);
        if (chunk_edges > 0) {
            try self.edge_to.ensureUnusedCapacity(self.gpa, chunk_edges);
            try self.edge_act.ensureUnusedCapacity(self.gpa, chunk_edges);
        }
        const want_deg = @as(usize, last_p.sid) + 1;
        if (want_deg > self.edge_deg.items.len) {
            try self.edge_deg.appendNTimes(self.gpa, 0, want_deg - self.edge_deg.items.len);
        }
        for (ps_slice) |pp| {
            if (pp.sid >= fail_sid) return;
            assert(pp.sid == self.head);
            self.head += 1;
            self.generated += pp.gen_count;
            const fast_edges = pp.old_len <= 64 and pp.succ_len <= 64;
            const olds = w.packed_old_edges.items[pp.old_start..][0..pp.old_len];
            if (fast_edges) {
                self.last_edge_from = pp.sid;
                self.last_edge_start = self.edge_to.items.len;
                for (olds) |oe| {
                    self.edge_to.appendAssumeCapacity(oe.to);
                    self.edge_act.appendAssumeCapacity(oe.ai);
                }
                self.edge_deg.items[pp.sid] += pp.old_len;
            } else {
                for (olds) |oe| _ = try self.append_edge_meta(pp.sid, oe.to, oe.ai);
            }
            var fresh: u32 = 0;
            const ss = w.packed_succs.items[pp.succ_start..][0..pp.succ_len];
            for (ss, 0..) |ps, s_idx| {
                const pf_idx = pp.succ_start + s_idx + 16;
                if (pf_idx < end_s) {
                    const gi: usize = @intCast(
                        w.packed_succs.items[pf_idx].fp.lo & self.fps.group_mask,
                    );
                    @prefetch(&self.fps.groups[gi], .{ .rw = .write, .locality = 1 });
                }
                const add = try self.commit_one_packed_succ_record(
                    w,
                    pp.sid,
                    ps,
                    stride,
                    lvl,
                    fast_edges,
                );
                fresh += @intFromBool(add);
            }
            try self.record_outdegree(fresh);
        }
    }
}

pub fn run_parallel_level(
    self: *Checker,
    batch_end: u32,
    level_end: u32,
    lvl: u32,
    deadlock: bool,
) BfsError!?Failure {
    assert(batch_end > self.head);
    assert(batch_end <= level_end);
    assert(self.can_parallel_level(batch_end - self.head));
    if (self.fast_fps_active) try self.migrate_fast_fps_to_fps();
    const wcount: u32 = @min(self.opts.workers, max_general_workers);
    if (self.worker_pool == null) {
        self.worker_pool = try GeneralWorkerPool.create(self.gpa, self, wcount);
    }
    const pool = self.worker_pool.?;
    if (self.frontier) |*front| try front.prepare_parallel(self.env);
    const curr_arena: ?*const ValueArena = if (self.frontier) |*front|
        (if (front.level > 1) &self.env.pool.arenas[1] else null)
    else
        null;
    for (pool.workers) |*w| {
        w.reset_level();
        try w.env.sync_worker(self.env, curr_arena);
        w.curr_stage_flat = w.env.pool.curr_entries <= max_flat_curr_stage;
    }
    const batch_len = batch_end - self.head;
    const use_atomic_fp = !disk_store.is_wasm and self.env.view == null and
        (!self.has_symmetry() or self.direct_sym.active()) and
        !self.exact_keys_active() and !self.record and !self.por_plan.active() and
        self.fp_spill_limit == 0 and !self.has_spilled_fps() and self.hooks == null;
    if (use_atomic_fp) try self.fps.prepare_atomic(self.gpa, batch_len, wcount);
    const use_lset = !use_atomic_fp and self.env.view == null and
        (!self.has_symmetry() or (self.direct_sym.active() and !self.record)) and
        !self.exact_keys_active() and !self.por_plan.active();
    try pool.level_set.prepare(self.gpa, batch_len, use_lset);
    pool.atomic_fps = if (use_atomic_fp) &self.fps else null;
    try self.setup_unpacked_pool(pool, wcount, batch_len, batch_end, level_end, deadlock);
    try pool.ensure_threads();
    pool.dispatch(.expand);
    self.fold_worker_interp_steps(pool);
    if (pool.oom_flag.load(.acquire)) return error.OutOfMemory;
    if (pool.need_serial_flag.load(.acquire)) {
        if (use_atomic_fp) try self.fps.strip_uncommitted(self.gpa);
        self.parallel_disabled = true;
        return null;
    }
    return self.commit_parallel_level(pool, batch_end, level_end, lvl, deadlock);
}

pub fn dedup_parallel_batch_on_disk(
    self: *Checker,
    pool: *GeneralWorkerPool,
    fail_sid: u32,
) disk_store.StoreError!void {
    assert(self.has_spilled_fps());
    assert(pool.num_chunks == pool.chunks.items.len);
    const dfp = &(self.disk_fp.?);
    self.dedup_queries.clearRetainingCapacity();
    self.dedup_refs.clearRetainingCapacity();
    for (pool.chunks.items) |cm| {
        if (cm.parent_count == 0) continue;
        const w = &pool.workers[cm.worker_id];
        const ps_slice = w.parents.items[cm.parent_start..][0..cm.parent_count];
        for (ps_slice) |pp| {
            if (pp.sid >= fail_sid) break;
            var si: u32 = 0;
            while (si < pp.succ_len) : (si += 1) {
                const sidx = pp.succ_start + si;
                const ps = w.succs.items[sidx];
                if (ps.old_id != no_parent or ps.row_start == invalid) continue;
                if (!dfp.bloom_may_contain(ps.fp)) continue;
                if (self.fps.get(ps.fp) != null) continue;
                const qi: u32 = @intCast(self.dedup_queries.items.len);
                try self.dedup_queries.append(self.gpa, .{ .fp = ps.fp, .out_idx = qi });
                try self.dedup_refs.append(self.gpa, .{
                    .worker_id = cm.worker_id,
                    .succ_idx = sidx,
                });
            }
        }
    }
    const nq = self.dedup_queries.items.len;
    if (nq == 0) return;
    try self.dedup_hits.resize(self.gpa, nq);
    @memset(self.dedup_hits.items, false);
    disk_store.sort_and_bucket_queries(self.dedup_queries.items, &pool.dedup_starts);
    pool.dedup_store = dfp;
    pool.dedup_queries = self.dedup_queries.items;
    pool.dedup_hits = self.dedup_hits.items;
    pool.next_part.store(0, .monotonic);
    pool.dedup_err.store(0, .monotonic);
    pool.oom_flag.store(false, .monotonic);
    pool.dispatch(.dedup_disk);
    if (pool.oom_flag.load(.acquire)) return error.OutOfMemory;
    const err_code = pool.dedup_err.load(.acquire);
    if (err_code != 0) return decode_store_err(err_code);
    for (self.dedup_hits.items, 0..) |hit, qi| {
        if (!hit) continue;
        const ref = self.dedup_refs.items[qi];
        pool.workers[ref.worker_id].succs.items[ref.succ_idx].old_id = disk_seen_id;
    }
}

pub fn commit_parallel_level(
    self: *Checker,
    pool: *GeneralWorkerPool,
    batch_end: u32,
    level_end: u32,
    lvl: u32,
    deadlock: bool,
) BfsError!?Failure {
    assert(batch_end > self.head);
    assert(batch_end <= level_end);
    assert(pool.num_chunks == pool.chunks.items.len);
    const fail_sid = pool.min_fail_parent.load(.acquire);
    if (self.has_spilled_fps()) {
        self.dedup_parallel_batch_on_disk(pool, fail_sid) catch |err| {
            return try self.store_failure("Disk fingerprint read failed", err);
        };
    }
    if (try self.commit_parallel_chunks_phase(pool, fail_sid, lvl)) |f| return f;
    if (fail_sid != no_parent) {
        if (pool.atomic_fps != null) try self.fps.strip_uncommitted(self.gpa);
        return self.finish_parallel_fail_sid(fail_sid, level_end, lvl, deadlock);
    }
    assert(self.head == batch_end);
    return self.finish_parallel_batch_end(level_end);
}

pub fn commit_parallel_chunks_phase(
    self: *Checker,
    pool: *GeneralWorkerPool,
    fail_sid: u32,
    lvl: u32,
) BfsError!?Failure {
    assert(pool.num_chunks == pool.chunks.items.len);
    if (self.frontier) |*front| {
        const entry_bases = try self.gpa.alloc(u32, pool.workers.len);
        defer self.gpa.free(entry_bases);
        @memset(entry_bases, 0);
        defer {
            for (pool.workers) |*w| w.reset_level();
            self.env.pool.pro_map.clear();
            front.temp_remap.clear();
        }
        try self.bulk_merge_worker_arenas(front, pool, entry_bases);
        self.commit_chunks(pool, fail_sid, lvl, entry_bases) catch |err| {
            return try self.store_failure("Disk store write failed", err);
        };
    } else {
        for (pool.workers) |*w| {
            std.mem.swap(ValueArena, &w.env.pool.arenas[1], &w.kept_arena);
            w.env.pool.shared_curr = null;
            w.env.pool.curr_entries = 0;
        }
        defer {
            for (pool.workers) |*w| {
                std.mem.swap(ValueArena, &w.env.pool.arenas[1], &w.kept_arena);
                w.reset_level();
            }
            self.env.pool.pro_map.clear();
        }
        self.commit_chunks(pool, fail_sid, lvl, null) catch |err| {
            return try self.store_failure("Disk store write failed", err);
        };
    }
    assert(self.metadata_valid());
    return null;
}

pub fn finish_parallel_fail_sid(
    self: *Checker,
    fail_sid: u32,
    level_end: u32,
    lvl: u32,
    deadlock: bool,
) BfsError!?Failure {
    assert(self.head == fail_sid);
    assert(fail_sid < level_end);
    self.head += 1;
    self.sync_stats(lvl);
    if (try self.expand(fail_sid, lvl, level_end)) |f| return f;
    if (self.acts.items.len == 0 and deadlock) {
        return .{
            .status = .deadlock,
            .message = try self.gpa.dupe(u8, "Deadlock reached."),
            .trace_to = fail_sid,
        };
    }
    self.perm_memo.clear();
    if (self.frontier) |*front| {
        front.reset_expansion(self.env);
        return self.advance_or_flush_frontier(front, level_end, front.end, true);
    }
    self.env.reset_scratch();
    return null;
}

pub fn advance_or_flush_frontier(
    self: *Checker,
    front: *Frontier,
    level_end: u32,
    mem_end: u32,
    force_flush: bool,
) BfsError!?Failure {
    if (self.disk_frontier_active()) {
        if (self.head == level_end) {
            self.disk_advance(front, self.count()) catch |err| {
                return try self.store_failure("Disk frontier advance failed", err);
            };
        } else if (force_flush or front.next_rows.items.len >=
            @as(usize, disk_batch_max) * @max(self.n, 1))
        {
            self.disk_flush_next(front) catch |err| {
                return try self.store_failure("Disk frontier spill failed", err);
            };
        }
    } else if (self.head == mem_end) {
        try front.advance(self.env, self.gpa, self.count());
        self.direct_sym.begin_level();
    }
    return null;
}

pub fn finish_parallel_batch_end(self: *Checker, level_end: u32) BfsError!?Failure {
    assert(self.head <= level_end);
    assert(level_end <= self.count());
    if (self.frontier) |*front| {
        if (try self.advance_or_flush_frontier(front, level_end, level_end, true)) |f| return f;
    }
    assert(self.metadata_valid());
    return null;
}

pub fn bulk_merge_worker_arenas(
    self: *Checker,
    front: *Frontier,
    pool: *GeneralWorkerPool,
    entry_bases: []u32,
) BfsError!void {
    assert(!self.exact_keys_active());
    assert(!self.record);
    assert(pool.workers.len <= max_general_workers);
    assert(entry_bases.len == pool.workers.len);
    const next = &front.next_level_arena;
    var total_entries: usize = next.entries.items.len;
    var total_ids: usize = next.ids.items.len;
    for (pool.workers) |*w| {
        total_entries += w.kept_arena.entries.items.len;
        total_ids += w.kept_arena.ids.items.len;
    }
    if (total_entries >= value.arena_entries_max or total_ids > std.math.maxInt(u32)) {
        return error.OutOfMemory;
    }
    const alloc = self.env.gpa;
    try next.entries.ensureTotalCapacity(alloc, total_entries);
    try next.fps.ensureTotalCapacity(alloc, total_entries);
    try next.enums.ensureTotalCapacity(alloc, total_entries);
    try next.ids.ensureTotalCapacity(alloc, total_ids);
    for (pool.workers, 0..) |*w, wi| {
        const eb: u32 = @intCast(next.entries.items.len);
        const kb: u32 = @intCast(next.ids.items.len);
        entry_bases[wi] = eb;
        const src = &w.kept_arena;
        if (src.entries.items.len == 0) continue;
        if (w.has_shallow) front.next_has_shallow = true;
        next.entries.appendSliceAssumeCapacity(src.entries.items);
        next.fps.appendSliceAssumeCapacity(src.fps.items);
        next.enums.appendSliceAssumeCapacity(src.enums.items);
        next.ids.appendSliceAssumeCapacity(src.ids.items);
        if (eb != 0 or kb != 0) rebase_merged_entries(next, eb, kb);
    }
}

pub fn rebase_merged_entries(next: *ValueArena, eb: u32, kb: u32) void {
    assert(eb <= next.entries.items.len);
    assert(kb <= next.ids.items.len);
    for (next.entries.items[eb..]) |*e| {
        if (value.ValuePool.has_kids(e.tag)) {
            e.a += kb;
            if (eb != 0) {
                const kcount = StoredValue.kid_count(e.*);
                const first = if (e.tag == .record or e.tag == .rec_set) e.n else 0;
                for (next.ids.items[e.a + first .. e.a + kcount]) |*kid| {
                    if (value.ValuePool.is_scratch(kid.*)) kid.* += eb;
                }
            }
        } else if (eb != 0) {
            switch (e.tag) {
                .subset, .seq_set, .k_subset => {
                    if (value.ValuePool.is_scratch(e.a)) e.a += eb;
                },
                .fcn_set, .cup, .cap, .diff => {
                    if (value.ValuePool.is_scratch(e.a)) e.a += eb;
                    if (value.ValuePool.is_scratch(e.b)) e.b += eb;
                },
                else => {},
            }
        }
    }
}

pub fn commit_chunks(
    self: *Checker,
    pool: *GeneralWorkerPool,
    fail_sid: u32,
    lvl: u32,
    bulk_bases: ?[]const u32,
) disk_store.StoreError!void {
    assert(pool.num_chunks == pool.chunks.items.len);
    assert((bulk_bases != null) == (self.frontier != null));
    var last_worker: u16 = std.math.maxInt(u16);
    var spilled_mid_batch = false;
    const atomic_fp = pool.atomic_fps != null;
    var atomic_grew = false;
    for (pool.chunks.items) |cm| {
        if (cm.parent_count == 0) continue;
        if (bulk_bases == null and cm.worker_id != last_worker) {
            self.env.pool.pro_map.clear();
            last_worker = cm.worker_id;
        }
        const w = &pool.workers[cm.worker_id];
        const bulk_base: ?u32 = if (bulk_bases) |bb| bb[cm.worker_id] else null;
        const ps_slice = w.parents.items[cm.parent_start..][0..cm.parent_count];
        const first_s = ps_slice[0].succ_start;
        const last_p = ps_slice[ps_slice.len - 1];
        const end_s = last_p.succ_start + last_p.succ_len;
        assert(end_s <= w.succs.items.len);
        assert(first_s <= end_s);
        const chunk_succs = end_s - first_s;
        if (chunk_succs > 0) try self.reserve_chunk_storage(chunk_succs);
        for (ps_slice) |pp| {
            if (pp.sid >= fail_sid) return;
            assert(pp.sid == self.head);
            self.head += 1;
            self.generated += pp.gen_count;
            if (pp.por_ample) self.por_ample_commits += 1;
            var fresh: u32 = 0;
            const ss = w.succs.items[pp.succ_start..][0..pp.succ_len];
            for (ss, 0..) |ps, s_idx| {
                const pf_idx = pp.succ_start + s_idx + 12;
                if (pf_idx < end_s) {
                    self.prefetch_commit_succ(w.succs.items[pf_idx], atomic_fp, atomic_grew);
                }
                try self.commit_one_succ(
                    w,
                    pp.sid,
                    ps,
                    lvl,
                    bulk_base,
                    &fresh,
                    &spilled_mid_batch,
                    atomic_fp,
                    &atomic_grew,
                );
            }
            try self.record_outdegree(fresh);
        }
    }
}

pub inline fn prefetch_commit_succ(
    self: *const Checker,
    pf_s: PendingSucc,
    atomic_fp: bool,
    atomic_grew: bool,
) void {
    assert(self.fps.groups.len == self.fps.group_mask + 1);
    assert(!atomic_fp or self.fps.owner_sids.len == self.fps.capacity());
    if (atomic_fp and !atomic_grew and pf_s.fp_slot != no_parent) {
        @prefetch(&self.fps.owner_sids[pf_s.fp_slot], .{
            .rw = .write,
            .locality = 1,
            .cache = .data,
        });
        @prefetch(&self.fps.groups[pf_s.fp_slot / fpset_mod.group_width], .{
            .rw = .write,
            .locality = 1,
            .cache = .data,
        });
        return;
    }
    if (!atomic_fp) {
        const gi: usize = @intCast(pf_s.fp.lo & self.fps.group_mask);
        @prefetch(&self.fps.groups[gi], .{ .rw = .write, .locality = 1, .cache = .data });
    }
}

pub fn reserve_chunk_storage(self: *Checker, chunk_succs: u32) BfsError!void {
    assert(chunk_succs > 0);
    assert(self.n == self.env.var_count());
    if (self.trace_log == null) try self.parent.ensureUnusedCapacity(self.gpa, chunk_succs);
    if (self.perms.items.len > 0) {
        try self.state_perm.ensureUnusedCapacity(self.gpa, chunk_succs);
    }
    if (self.frontier) |*front| {
        if (self.trace_log == null) {
            try self.step.ensureUnusedCapacity(self.gpa, chunk_succs);
            if (self.por_plan.active()) {
                try self.step_act.ensureUnusedCapacity(self.gpa, chunk_succs);
            }
        }
        if (self.can_delta_fp()) {
            try front.next_accs.ensureUnusedCapacity(self.gpa, chunk_succs);
        }
        try front.next_rows.ensureUnusedCapacity(self.gpa, @as(usize, chunk_succs) * self.n);
    }
}

pub fn commit_one_succ(
    self: *Checker,
    w: *GeneralWorker,
    sid: u32,
    ps: PendingSucc,
    lvl: u32,
    bulk_base: ?u32,
    fresh: *u32,
    spilled_mid_batch: *bool,
    atomic_fp: bool,
    atomic_grew: *bool,
) disk_store.StoreError!void {
    assert(sid < self.head);
    assert(lvl >= 1);
    if (atomic_fp) {
        assert(!self.record);
        assert(!self.exact_keys_active());
        const won = if (ps.fp_slot != no_parent)
            (if (atomic_grew.*)
                self.fps.commit_by_fp(ps.fp, sid)
            else
                self.fps.commit_slot(ps.fp_slot, sid))
        else
            try self.fps.commit_or_put(self.gpa, ps.fp, sid, atomic_grew);
        if (!won) return;
        const cand = w.staged_rows.items[ps.row_start..][0..self.n];
        _ = try self.store_state_from_worker(w, cand, sid, lvl + 1, ps, bulk_base);
        fresh.* += 1;
        return;
    }
    if (ps.old_id != no_parent) {
        assert(!self.record or ps.old_id != disk_seen_id);
        if (self.record) try self.add_edge_from_worker(sid, ps.old_id, ps.ai, w, ps.row_start);
        return;
    }
    if (ps.row_start == invalid) {
        assert(self.record);
        assert(!self.has_symmetry());
        assert(!self.exact_keys_active());
        const eid = self.fps.get(ps.fp).?;
        try self.add_edge_from_worker(sid, eid, ps.ai, w, 0);
        return;
    }
    const cand = w.staged_rows.items[ps.row_start..][0..self.n];
    const prev_spills: u64 = if (self.disk_fp) |*dfp| dfp.spill_count else 0;
    const existing = if (self.exact_keys_active())
        try self.find_existing_exact_worker(w, cand, ps)
    else
        try self.put_fp(ps.fp, self.count(), spilled_mid_batch.*);
    if (self.disk_fp) |*dfp| {
        if (dfp.spill_count > prev_spills) spilled_mid_batch.* = true;
    }
    var id: u32 = undefined;
    if (existing) |eid| {
        id = eid;
    } else {
        id = try self.store_state_from_worker(w, cand, sid, lvl + 1, ps, bulk_base);
        if (self.exact_keys_active()) try self.fps.insert_new(self.gpa, ps.fp, id);
        fresh.* += 1;
    }
    if (self.record) try self.add_edge_from_worker(sid, id, ps.ai, w, ps.row_start);
}

pub fn migrate_fast_excluding(
    self: *Checker,
    excluded: *const std.AutoHashMapUnmanaged(value.Fp128, void),
) BfsError!void {
    assert(self.fast_fps_active);
    var keep: std.ArrayList(value.Fp128) = .empty;
    defer keep.deinit(self.gpa);
    for (self.fast_fps.special) |*sl| {
        const fp: value.Fp128 = .{ .lo = sl.tag.raw -| 2, .hi = sl.hi };
        if (sl.tag.raw >= 2 and !excluded.contains(fp)) try keep.append(self.gpa, fp);
    }
    for (self.fast_fps.buckets) |*bkt| {
        for (bkt.fps) |fp| {
            if (fp.lo >= 2 and !excluded.contains(fp)) try keep.append(self.gpa, fp);
        }
    }
    var cap: u64 = @max(@as(u64, self.fast_fps.buckets.len) * 4, 8192);
    while ((cap / 4) * 3 <= keep.items.len + 16) {
        if (cap > std.math.maxInt(u64) / 2) return error.OutOfMemory;
        cap *= 2;
    }
    var next = try fpset_mod.FpSet128.init_mode(self.gpa, cap, false);
    errdefer next.deinit(self.gpa);
    for (keep.items) |fp| next.place_empty(fp, 0);
    next.table_grows = self.fps.table_grows + self.fast_fps.table_grows;
    self.fast_fps.deinit(self.gpa);
    self.fps = next;
    self.fast_fps_active = false;
}

pub fn collect_uncommitted_fast_fps(
    gpa: std.mem.Allocator,
    pool: *const GeneralWorkerPool,
    commit_stop: u32,
    out: *std.AutoHashMapUnmanaged(value.Fp128, void),
) error{OutOfMemory}!void {
    assert(commit_stop != no_parent);
    for (pool.workers) |*w| {
        for (w.parents.items) |pp| {
            if (pp.sid < commit_stop) continue;
            for (w.packed_succs.items[pp.succ_start..][0..pp.succ_len]) |ps| {
                if (ps.fp_slot == gb_common.fast_fp_won) try out.put(gpa, ps.fp, {});
            }
        }
        for (w.failed_inserted_fps.items) |fp| try out.put(gpa, fp, {});
    }
}

pub fn handle_leaf_grow_retry(
    self: *Checker,
    pool: *GeneralWorkerPool,
    wcount: u32,
) BfsError!bool {
    self.packed_leaves.promote_new_shard_leaves(self.gpa, &self.env.pool) catch |err| {
        return if (err == error.OutOfMemory) error.OutOfMemory else false;
    };
    if (self.fast_fps_active) {
        var excl: std.AutoHashMapUnmanaged(value.Fp128, void) = .empty;
        defer excl.deinit(self.gpa);
        try collect_uncommitted_fast_fps(self.gpa, pool, 0, &excl);
        try migrate_fast_excluding(self, &excl);
    } else if (pool.atomic_fps != null) {
        try self.fps.strip_uncommitted(self.gpa);
    }
    for (pool.workers) |*w| {
        w.reset_level();
        w.invalidate_seen_cache();
    }
    return try self.packed_leaves.grow_sharded_index(self.gpa, wcount);
}

pub fn finish_parallel_level_fail_packed(
    self: *Checker,
    pool: *GeneralWorkerPool,
    level_fail_sid: u32,
    lvl: u32,
    deadlock: bool,
) BfsError!?Failure {
    assert(self.packed_active);
    assert(level_fail_sid != no_parent);
    var uncommitted_fps: std.AutoHashMapUnmanaged(value.Fp128, void) = .empty;
    defer uncommitted_fps.deinit(self.gpa);
    if (self.fast_fps_active) {
        try collect_uncommitted_fast_fps(self.gpa, pool, 0, &uncommitted_fps);
    }
    for (pool.workers) |*w| {
        w.reset_level();
        w.invalidate_seen_cache();
    }
    if (pool.atomic_fps != null) try self.fps.strip_uncommitted(self.gpa);
    defer self.env.reset_scratch();
    if (self.fast_fps_active) self.replay_uncommitted_fps = &uncommitted_fps;
    defer self.replay_uncommitted_fps = null;
    self.direct_sym.orbit_parent_sid = no_parent;
    if (self.record or self.hooks != null) {
        while (self.head <= level_fail_sid) {
            const sid = self.head;
            self.head += 1;
            self.sync_stats(lvl);
            switch (try self.expand_packed(sid, lvl, deadlock)) {
                .ok => {},
                .failure => |f| return f,
                .fallback_unpacked => {
                    self.need_restart_unpacked = true;
                    return null;
                },
            }
        }
        self.need_restart_unpacked = true;
        return null;
    }
    self.head = level_fail_sid + 1;
    self.sync_stats(lvl);
    return switch (try self.expand_packed(level_fail_sid, lvl, deadlock)) {
        .failure => |f| f,
        .fallback_unpacked, .ok => blk: {
            self.need_restart_unpacked = true;
            break :blk null;
        },
    };
}

pub fn commit_parallel_packed_chunks(
    self: *Checker,
    pool: *GeneralWorkerPool,
    commit_stop: u32,
    lvl: u32,
) BfsError!void {
    if (self.record) {
        if (commit_stop == no_parent and pool.workers.len > 1 and
            self.can_parallel_commit_packed_record(pool))
        {
            try self.commit_chunks_packed_record_parallel(pool, lvl);
        } else {
            if (pool.atomic_fps != null) try self.fps.strip_uncommitted(self.gpa);
            try self.commit_chunks_packed_record(pool, commit_stop, lvl);
        }
    } else if (commit_stop == no_parent and pool.workers.len > 1 and
        self.can_parallel_commit_packed(pool))
    {
        try self.commit_chunks_packed_parallel(pool, lvl);
    } else {
        try self.commit_chunks_packed(pool, commit_stop, lvl);
    }
}
