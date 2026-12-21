//! Checker parallel packed level expansion and chunk commits.
const std = @import("std");
const assert = std.debug.assert;
const fpset_mod = @import("general_bfs_fpset.zig");
const frontier_mod = @import("general_bfs_frontier.zig");
const intern = @import("intern.zig");
const packed_row = @import("packed_row.zig");
const value = @import("value.zig");
const invalid = intern.invalid_id;
const no_parent = fpset_mod.no_parent;
const ValueArena = frontier_mod.ValueArena;
const Frontier = frontier_mod.Frontier;
const max_general_workers = fpset_mod.max_general_workers;

const gb_checker = @import("general_bfs_checker.zig");
const gb_common = @import("general_bfs_common.zig");
const gb_pool = @import("general_bfs_pool.zig");
const gb_sym_util = @import("general_bfs_sym_util.zig");
const gb_worker = @import("general_bfs_worker.zig");
const general_bfs = @import("general_bfs.zig");

pub fn prepare_parallel_packed_pool(
    self: *gb_checker.Checker,
    batch_end: u32,
    level_end: u32,
    deadlock: bool,
) general_bfs.BfsError!*gb_pool.GeneralWorkerPool {
    assert(self.packed_active);
    assert(batch_end > self.head);
    assert(batch_end <= level_end);
    const wcount: u32 = @min(self.opts.workers, max_general_workers);
    if (self.worker_pool == null) {
        self.worker_pool = try gb_pool.GeneralWorkerPool.create(self.gpa, self, wcount);
    }
    const pool = self.worker_pool.?;
    const batch_len = batch_end - self.head;
    const per_w: usize = (batch_len + wcount - 1) / wcount;
    for (pool.workers) |*w| {
        w.reset_level();
        try w.reserve_packed_level(per_w, self.packed_schema.total_slots);
        try w.env.sync_worker(self.env, null);
    }
    if (self.fast_fps_active) {
        assert(!self.record);
        try self.fast_fps.prepare_atomic(self.gpa, batch_len, wcount);
        pool.atomic_fast_fps = &self.fast_fps;
        pool.atomic_fps = null;
        try pool.level_set.prepare(self.gpa, batch_len, false);
    } else if (!self.record or self.can_use_atomic_record()) {
        try self.fps.prepare_atomic(self.gpa, batch_len, wcount);
        pool.atomic_fps = &self.fps;
        pool.atomic_fast_fps = null;
        try pool.level_set.prepare(self.gpa, batch_len, false);
    } else {
        pool.atomic_fps = null;
        pool.atomic_fast_fps = null;
        try pool.level_set.prepare(self.gpa, batch_len, true);
    }
    pool.fast_fps_reordered = self.fast_fps_reordered;
    const min_chunk: u32 = if (batch_len >= wcount * 64) 32 else 8;
    try self.setup_pool_batch(
        pool,
        wcount,
        batch_len,
        batch_end,
        level_end,
        deadlock,
        min_chunk,
        256,
        true,
    );
    return pool;
}

pub fn run_parallel_level_packed(
    self: *gb_checker.Checker,
    batch_end: u32,
    level_end: u32,
    lvl: u32,
    deadlock: bool,
) general_bfs.BfsError!?gb_sym_util.Failure {
    assert(self.packed_active);
    assert(batch_end > self.head);
    assert(batch_end <= level_end);
    if (!try self.sync_leaf_range_cache()) {
        self.need_restart_unpacked = true;
        return null;
    }
    if (!self.record and !self.dense_active and self.can_use_fast_fps()) {
        try self.ensure_fast_fps_mode(true);
    } else if (self.fast_fps_active) {
        try self.migrate_fast_fps_to_fps();
    }
    const pool = try self.prepare_parallel_packed_pool(batch_end, level_end, deadlock);
    try pool.ensure_threads();
    pool.dispatch(.expand);
    pool.packed_mode = false;
    if (pool.atomic_fast_fps) |ffps| ffps.finish_parallel();
    self.fold_worker_interp_steps(pool);
    if (pool.oom_flag.load(.acquire)) return error.OutOfMemory;
    if (pool.shape_mismatch_flag.load(.acquire) or pool.need_serial_flag.load(.acquire)) {
        if (pool.shape_mismatch_flag.load(.acquire) and !pool.need_serial_flag.load(.acquire)) {
            const lo: u64 = pool.mismatch_var_lo.load(.acquire);
            const hi: u64 = pool.mismatch_var_hi.load(.acquire);
            self.packed_mismatch_mask |= lo | (hi << 32);
        }
        self.need_restart_unpacked = true;
        return null;
    }
    return self.commit_parallel_packed_level(pool, batch_end, level_end, lvl, deadlock);
}

pub fn mark_used_worker_leaves(
    self: *const gb_checker.Checker,
    w: *gb_worker.GeneralWorker,
) general_bfs.BfsError!bool {
    assert(self.packed_active);
    const n_new = w.leaf_buf.vals.items.len;
    assert(n_new > 0);
    try w.leaf_buf.remap.resize(self.gpa, n_new);
    @memset(w.leaf_buf.remap.items, packed_row.leaf_none);
    try w.leaf_buf.var_masks.resize(self.gpa, n_new);
    @memset(w.leaf_buf.var_masks.items, 0);
    const stride: usize = self.packed_schema.total_slots;
    const raw = &self.packed_schema.slot_is_raw;
    const vidx = &self.packed_schema.slot_var_idx;
    var any_used = false;
    for (w.packed_succs.items) |ps| {
        if (!ps.has_local_leaf or ps.row_start == invalid) continue;
        const src = w.staged_packed.items[ps.row_start..][0..stride];
        for (src, 0..) |lid, si| {
            if (!raw[si] and (lid & packed_row.local_leaf_bit) != 0) {
                const li = lid & ~packed_row.local_leaf_bit;
                w.leaf_buf.remap.items[li] = 1;
                w.leaf_buf.var_masks.items[li] |= (@as(u64, 1) << @intCast(vidx[si]));
                any_used = true;
            }
        }
    }
    return any_used;
}

pub fn merge_worker_leaves(
    self: *gb_checker.Checker,
    pool: *gb_pool.GeneralWorkerPool,
) general_bfs.BfsError!bool {
    assert(self.packed_active);
    assert(pool.workers.len <= max_general_workers);
    for (pool.workers) |*w| {
        if (w.leaf_buf.vals.items.len == 0) continue;
        if (!try self.mark_used_worker_leaves(w)) continue;
        self.env.pool.pro_map.clear();
        std.mem.swap(ValueArena, &w.env.pool.arenas[1], &w.kept_arena);
        w.env.pool.shared_curr = null;
        w.env.pool.curr_entries = 0;
        defer {
            std.mem.swap(ValueArena, &w.env.pool.arenas[1], &w.kept_arena);
            self.env.pool.pro_map.clear();
        }
        for (w.leaf_buf.vals.items, 0..) |sv, li| {
            if (w.leaf_buf.remap.items[li] == packed_row.leaf_none) continue;
            const vfp = w.leaf_buf.fps.items[li];
            const hit = self.packed_leaves.lookup_frozen_fp(
                &w.env.pool,
                sv,
                vfp,
            ) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return false,
            };
            if (hit) |existing| {
                self.packed_leaves.mark_var_mask(existing, w.leaf_buf.var_masks.items[li]);
                w.leaf_buf.remap.items[li] = existing;
                continue;
            }
            const pvid = self.env.pool.promote_from(
                &w.env.pool,
                sv,
            ) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return false,
            };
            const glid = self.packed_leaves.intern_perm(
                self.gpa,
                &self.env.pool,
                pvid,
            ) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.ShapeMismatch, error.LeafTableFull, error.EvalFailed => return false,
            };
            assert(self.packed_leaves.fp_of(glid).eql(vfp));
            if (self.packed_sym.active and glid == self.packed_sym.synced_leaves) {
                try self.packed_sym.copy_from_worker(self.gpa, &w.local_sym, li);
            }
            self.packed_leaves.mark_var_mask(glid, w.leaf_buf.var_masks.items[li]);
            w.leaf_buf.remap.items[li] = glid;
        }
    }
    return true;
}

fn collect_uncommitted_fast_fps(
    gpa: std.mem.Allocator,
    pool: *const gb_pool.GeneralWorkerPool,
    commit_stop: u32,
    out: *std.AutoHashMapUnmanaged(value.Fp128, void),
) error{OutOfMemory}!void {
    assert(commit_stop != no_parent);
    for (pool.workers) |*w| {
        for (w.parents.items) |pp| {
            if (pp.sid < commit_stop) continue;
            const ss = w.packed_succs.items[pp.succ_start..][0..pp.succ_len];
            for (ss) |ps| {
                if (ps.fp_slot == gb_common.fast_fp_won) try out.put(gpa, ps.fp, {});
            }
        }
        for (w.failed_inserted_fps.items) |fp| try out.put(gpa, fp, {});
    }
}

fn finish_parallel_level_fail_packed(
    self: *gb_checker.Checker,
    pool: *gb_pool.GeneralWorkerPool,
    level_fail_sid: u32,
    lvl: u32,
    deadlock: bool,
) general_bfs.BfsError!?gb_sym_util.Failure {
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
    self.head = level_fail_sid + 1;
    self.sync_stats(lvl);
    switch (try self.expand_packed(level_fail_sid, lvl, deadlock)) {
        .failure => |f| return f,
        .fallback_unpacked, .ok => {
            self.need_restart_unpacked = true;
            return null;
        },
    }
}

fn commit_parallel_packed_chunks(
    self: *gb_checker.Checker,
    pool: *gb_pool.GeneralWorkerPool,
    commit_stop: u32,
    lvl: u32,
) general_bfs.BfsError!void {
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

pub fn commit_parallel_packed_level(
    self: *gb_checker.Checker,
    pool: *gb_pool.GeneralWorkerPool,
    batch_end: u32,
    level_end: u32,
    lvl: u32,
    deadlock: bool,
) general_bfs.BfsError!?gb_sym_util.Failure {
    assert(self.packed_active);
    assert(batch_end > self.head);
    assert(batch_end <= level_end);
    const level_fail_sid = pool.min_level_fail_parent.load(.acquire);
    const fail_sid = pool.min_fail_parent.load(.acquire);
    if (level_fail_sid != no_parent) {
        return finish_parallel_level_fail_packed(self, pool, level_fail_sid, lvl, deadlock);
    }
    const merged = try self.merge_worker_leaves(pool);
    if (!merged) {
        self.need_restart_unpacked = true;
        return null;
    }
    try commit_parallel_packed_chunks(self, pool, fail_sid, lvl);
    var uncommitted_fps: std.AutoHashMapUnmanaged(value.Fp128, void) = .empty;
    defer uncommitted_fps.deinit(self.gpa);
    if (fail_sid != no_parent and self.fast_fps_active) {
        try collect_uncommitted_fast_fps(self.gpa, pool, fail_sid, &uncommitted_fps);
    }
    var any_full = false;
    for (pool.workers) |*w| {
        if (w.had_table_full) any_full = true;
        w.reset_level();
    }
    if (fail_sid != no_parent or any_full) {
        for (pool.workers) |*w| w.invalidate_seen_cache();
    }
    if (fail_sid != no_parent) {
        if (!self.record and !self.fast_fps_active) try self.fps.strip_uncommitted(self.gpa);
        if (self.fast_fps_active) self.replay_uncommitted_fps = &uncommitted_fps;
        defer self.replay_uncommitted_fps = null;
        return self.finish_parallel_fail_sid_packed(fail_sid, level_end, lvl, deadlock);
    }
    if (self.fast_fps_active and pool.workers.len > 1) self.fast_fps_reordered = true;
    assert(self.head == batch_end);
    if (self.head == level_end) {
        if (self.frontier) |*front| {
            front.advance_packed(self.gpa, self.count());
            self.direct_sym.begin_level();
        } else {
            self.advance_record_accs(level_end);
        }
    }
    return null;
}

pub fn finish_parallel_fail_sid_packed(
    self: *gb_checker.Checker,
    fail_sid: u32,
    level_end: u32,
    lvl: u32,
    deadlock: bool,
) general_bfs.BfsError!?gb_sym_util.Failure {
    assert(self.packed_active);
    assert(fail_sid < level_end);
    assert(self.head <= fail_sid);
    defer self.env.reset_scratch();
    self.direct_sym.orbit_parent_sid = no_parent;
    while (self.head <= fail_sid) {
        const sid = self.head;
        self.head += 1;
        self.sync_stats(lvl);
        switch (try self.expand_packed(sid, lvl, deadlock)) {
            .ok => self.advance_packed_level_if_done(level_end),
            .failure => |f| return f,
            .fallback_unpacked => {
                self.need_restart_unpacked = true;
                return null;
            },
        }
    }
    if (self.fast_fps_active) self.need_restart_unpacked = true;
    return null;
}

pub inline fn prefetch_packed_slot(self: *const gb_checker.Checker, pf_slot: u32) void {
    assert(self.packed_active);
    assert(self.fps.owner_sids.len == self.fps.capacity());
    if (pf_slot == no_parent) return;
    @prefetch(&self.fps.owner_sids[pf_slot], .{ .rw = .read, .locality = 1, .cache = .data });
    @prefetch(&self.fps.groups[pf_slot / fpset_mod.group_width], .{
        .rw = .write,
        .locality = 1,
        .cache = .data,
    });
}

pub inline fn commit_one_packed_succ(
    self: *gb_checker.Checker,
    front: *Frontier,
    w: *const gb_worker.GeneralWorker,
    sid: u32,
    ps: gb_common.PackedPendingSucc,
    stride: usize,
    lvl: u32,
    atomic_grew: *bool,
) general_bfs.BfsError!bool {
    assert(self.packed_active);
    assert(sid < self.head);
    const won = if (self.fast_fps_active) blk: {
        if (ps.fp_slot == gb_common.fast_fp_won) break :blk true;
        assert(ps.fp_slot == no_parent);
        break :blk !(try self.fast_fps.put(self.gpa, ps.fp));
    } else if (ps.fp_slot != no_parent)
        (if (atomic_grew.*)
            self.fps.commit_by_fp(ps.fp, sid)
        else
            self.fps.commit_slot(ps.fp_slot, sid))
    else
        try self.fps.commit_or_put(self.gpa, ps.fp, sid, atomic_grew);
    if (!won) return false;
    const src = w.staged_packed.items[ps.row_start..][0..stride];
    if (!ps.has_local_leaf) {
        front.next_packed.appendSliceAssumeCapacity(src);
    } else {
        for (src, 0..) |lid, si| {
            const glid = if (!self.packed_schema.slot_is_raw[si] and
                (lid & packed_row.local_leaf_bit) != 0)
            blk: {
                const g = w.leaf_buf.remap.items[lid & ~packed_row.local_leaf_bit];
                self.packed_leaves.mark_var(g, self.packed_schema.slot_var_idx[si]);
                break :blk g;
            } else lid;
            front.next_packed.appendAssumeCapacity(glid);
        }
    }
    if (!self.packed_sym.active) front.next_accs.appendAssumeCapacity(ps.acc);
    self.parent.appendAssumeCapacity(sid);
    self.step.appendAssumeCapacity(ps.ordinal);
    self.total_distinct += 1;
    self.depth = @max(self.depth, lvl + 1);
    return true;
}

pub fn can_parallel_commit_packed(
    self: *const gb_checker.Checker,
    pool: *const gb_pool.GeneralWorkerPool,
) bool {
    assert(self.packed_active);
    assert(!self.record);
    if (self.trace_log != null or pool.num_chunks < 2) return false;
    var staged_total: usize = 0;
    for (pool.workers) |*w| {
        if (w.had_table_full) return false;
        staged_total += w.packed_succs.items.len;
    }
    const default_min = gb_common.parallel_frontier_min_default;
    const min_staged: usize = if (self.parallel_min_frontier == default_min)
        gb_common.parallel_commit_min_staged
    else
        256;
    return staged_total >= min_staged;
}

pub fn can_parallel_commit_packed_record(
    self: *const gb_checker.Checker,
    pool: *const gb_pool.GeneralWorkerPool,
) bool {
    assert(self.packed_active);
    assert(self.record);
    assert(pool.workers.len >= 1);
    if (pool.atomic_fps == null or pool.num_chunks < 2) return false;
    if (self.trace_log != null or
        (self.hooks != null and self.hooks.?.on_step_fn != null) or
        self.opts.capture_graph_max > 0)
    {
        return false;
    }
    var total_work: usize = 0;
    for (pool.workers) |*w| {
        if (w.had_table_full or w.had_high_deg) return false;
        total_work += w.packed_succs.items.len + w.packed_old_edges.items.len;
    }
    const default_min = gb_common.parallel_frontier_min_default;
    const min_work: usize = if (self.parallel_min_frontier == default_min)
        gb_common.parallel_commit_min_staged
    else
        256;
    return total_work >= min_work;
}

pub const RecordStateScatter = struct {
    parent: []u32,
    level: []u32,
    act: []i32,
    commit_lvl: u32,
};

pub fn reserve_record_state_scatter(
    self: *gb_checker.Checker,
    won: u32,
    lvl: u32,
) general_bfs.BfsError!RecordStateScatter {
    assert(self.packed_active);
    assert(won > 0);
    assert(self.packed_all.count == self.count());
    if (self.packed_leaves.count() > 0) {
        try self.packed_all.ensure_width(self.gpa, @intCast(self.packed_leaves.count() - 1));
    }
    const old_parent = self.parent.items.len;
    const old_level = self.level.items.len;
    const old_act = self.act.items.len;
    try self.parent.resize(self.gpa, old_parent + won);
    errdefer self.parent.shrinkRetainingCapacity(old_parent);
    try self.level.resize(self.gpa, old_level + won);
    errdefer self.level.shrinkRetainingCapacity(old_level);
    try self.act.resize(self.gpa, old_act + won);
    errdefer self.act.shrinkRetainingCapacity(old_act);
    try self.packed_all.reserve_rows(self.gpa, won);
    self.total_distinct += won;
    self.depth = @max(self.depth, lvl + 1);
    return .{
        .parent = self.parent.items[old_parent..],
        .level = self.level.items[old_level..],
        .act = self.act.items[old_act..],
        .commit_lvl = lvl + 1,
    };
}

pub fn scatter_packed_record_states(
    self: *gb_checker.Checker,
    pool: *gb_pool.GeneralWorkerPool,
    total_won: u32,
    lvl: u32,
) general_bfs.BfsError!void {
    assert(self.packed_active);
    assert(self.record);
    assert(total_won > 0);
    assert(self.packed_all.count == self.count());
    const old_states = self.count();
    const old_accs = self.record_next_accs.items.len;
    try self.record_next_accs.resize(self.gpa, old_accs + total_won);
    errdefer self.record_next_accs.shrinkRetainingCapacity(old_accs);
    const dst = try reserve_record_state_scatter(self, total_won, lvl);
    pool.commit_packed_all = &self.packed_all;
    pool.commit_state_base = old_states;
    pool.commit_lvl = dst.commit_lvl;
    pool.commit_next_accs = self.record_next_accs.items[old_accs..];
    pool.commit_parent = dst.parent;
    pool.commit_level = dst.level;
    pool.commit_act = dst.act;
    self.fps.size += total_won;
    pool.dispatch(.commit_scatter_record_states);
}

pub fn dispatch_and_sum_commit_chunks(
    self: *gb_checker.Checker,
    pool: *gb_pool.GeneralWorkerPool,
    task: gb_common.PoolTask,
) general_bfs.BfsError!struct { won: u32, edges: usize } {
    pool.oom_flag.store(false, .monotonic);
    pool.dispatch(task);
    if (pool.oom_flag.load(.acquire)) return error.OutOfMemory;
    var won: u32 = 0;
    var edges: usize = 0;
    var gen: u64 = 0;
    var parents: u32 = 0;
    for (pool.chunks.items) |*cm| {
        cm.dst_offset = won;
        cm.edge_offset = edges;
        won += cm.won_count;
        edges += cm.edge_count;
        gen += cm.gen_count;
        parents += cm.parent_count;
    }
    self.head += parents;
    self.generated += gen;
    try self.merge_worker_outdegrees(pool);
    return .{ .won = won, .edges = edges };
}

pub fn commit_chunks_packed_record_parallel(
    self: *gb_checker.Checker,
    pool: *gb_pool.GeneralWorkerPool,
    lvl: u32,
) general_bfs.BfsError!void {
    assert(self.packed_active);
    assert(self.record);
    assert(pool.atomic_fps != null);
    assert(pool.num_chunks == pool.chunks.items.len);
    const sum = try self.dispatch_and_sum_commit_chunks(pool, .commit_count_packed_record);
    const total_won = sum.won;
    const total_edges = sum.edges;
    pool.commit_state_base = self.count();
    if (total_won > 0) try self.scatter_packed_record_states(pool, total_won, lvl);
    if (self.head > self.edge_deg.items.len) {
        try self.edge_deg.appendNTimes(self.gpa, 0, self.head - self.edge_deg.items.len);
    }
    if (total_edges > 0) {
        const old_edges = self.edge_to.items.len;
        try self.edge_to.resize(self.gpa, old_edges + total_edges);
        try self.edge_act.resize(self.gpa, old_edges + total_edges);
        pool.commit_edge_to = self.edge_to.items[old_edges..];
        pool.commit_edge_act = self.edge_act.items[old_edges..];
        pool.commit_edge_deg = self.edge_deg.items;
        pool.dispatch(.commit_scatter_record_edges);
    }
    if (self.head > 0) {
        self.last_edge_from = self.head - 1;
        self.last_edge_start = self.edge_to.items.len;
    }
}

pub fn merge_worker_outdegrees(
    self: *gb_checker.Checker,
    pool: *const gb_pool.GeneralWorkerPool,
) general_bfs.BfsError!void {
    assert(pool.workers.len <= max_general_workers);
    var max_len = self.outdeg.items.len;
    for (pool.workers) |*w| {
        var hi = w.outdeg.items.len;
        while (hi > 0 and w.outdeg.items[hi - 1] == 0) hi -= 1;
        if (hi > max_len) max_len = hi;
    }
    if (max_len > self.outdeg.items.len) {
        const old = self.outdeg.items.len;
        try self.outdeg.resize(self.gpa, max_len);
        @memset(self.outdeg.items[old..], 0);
    }
    for (pool.workers) |*w| {
        self.outdeg_count += w.outdeg_count;
        self.outdeg_sum += w.outdeg_sum;
        for (w.outdeg.items, 0..) |cnt, deg| {
            if (cnt > 0) self.outdeg.items[deg] += cnt;
        }
    }
    assert(self.outdeg_count <= self.head);
}

fn sum_fast_commit_chunks(
    self: *gb_checker.Checker,
    pool: *gb_pool.GeneralWorkerPool,
) u32 {
    assert(self.fast_fps_active);
    var won: u32 = 0;
    var gen: u64 = 0;
    var parents: u32 = 0;
    for (pool.chunks.items) |*cm| {
        if (cm.parent_count == 0) continue;
        const w = &pool.workers[cm.worker_id];
        const ps_slice = w.parents.items[cm.parent_start..][0..cm.parent_count];
        var chunk_won: u32 = 0;
        var chunk_gen: u64 = 0;
        for (ps_slice) |pp| {
            chunk_gen += pp.gen_count;
            chunk_won += pp.succ_len;
        }
        cm.won_count = chunk_won;
        cm.gen_count = chunk_gen;
        cm.dst_offset = won;
        won += chunk_won;
        gen += chunk_gen;
        parents += cm.parent_count;
    }
    self.head += parents;
    self.generated += gen;
    return won;
}

fn record_fast_outdegrees(
    self: *gb_checker.Checker,
    pool: *const gb_pool.GeneralWorkerPool,
) general_bfs.BfsError!void {
    assert(self.fast_fps_active);
    for (pool.chunks.items) |cm| {
        if (cm.parent_count == 0) continue;
        const w = &pool.workers[cm.worker_id];
        const ps_slice = w.parents.items[cm.parent_start..][0..cm.parent_count];
        for (ps_slice) |pp| try self.record_outdegree(pp.succ_len);
    }
    assert(self.outdeg_count <= self.head);
}

pub fn commit_chunks_packed_parallel(
    self: *gb_checker.Checker,
    pool: *gb_pool.GeneralWorkerPool,
    lvl: u32,
) general_bfs.BfsError!void {
    assert(self.packed_active);
    assert(!self.record);
    assert(pool.num_chunks == pool.chunks.items.len);
    const is_fast = pool.atomic_fast_fps != null;
    const total_won = if (is_fast)
        sum_fast_commit_chunks(self, pool)
    else
        (try self.dispatch_and_sum_commit_chunks(pool, .commit_count_packed)).won;
    if (total_won == 0) {
        if (is_fast) try record_fast_outdegrees(self, pool);
        return;
    }
    const front = &(self.frontier.?);
    const stride: usize = self.packed_schema.total_slots;
    const old_next = front.next_packed.items.len / stride;
    const old_parent = self.parent.items.len;
    const old_step = self.step.items.len;
    try front.next_packed.resize(self.gpa, (old_next + total_won) * stride);
    if (!self.packed_sym.active) {
        try front.next_accs.resize(self.gpa, old_next + total_won);
        pool.commit_next_accs = front.next_accs.items[old_next..];
    } else {
        pool.commit_next_accs = &.{};
    }
    try self.parent.resize(self.gpa, old_parent + total_won);
    try self.step.resize(self.gpa, old_step + total_won);
    pool.commit_next_packed = front.next_packed.items[old_next * stride ..];
    pool.commit_parent = self.parent.items[old_parent..];
    pool.commit_step = self.step.items[old_step..];
    if (!is_fast) self.fps.size += total_won;
    self.total_distinct += total_won;
    self.depth = @max(self.depth, lvl + 1);
    // Record outdegrees only after parent/step resize and total_distinct update keep count() valid.
    if (is_fast) try record_fast_outdegrees(self, pool);
    pool.dispatch(.commit_scatter_packed);
}

pub fn commit_chunks_packed(
    self: *gb_checker.Checker,
    pool: *gb_pool.GeneralWorkerPool,
    fail_sid: u32,
    lvl: u32,
) general_bfs.BfsError!void {
    assert(self.packed_active);
    assert(pool.num_chunks == pool.chunks.items.len);
    const front = &(self.frontier.?);
    const stride: usize = self.packed_schema.total_slots;
    var atomic_grew = false;
    for (pool.chunks.items) |cm| {
        if (cm.parent_count == 0) continue;
        const w = &pool.workers[cm.worker_id];
        const ps_slice = w.parents.items[cm.parent_start..][0..cm.parent_count];
        const first_s = ps_slice[0].succ_start;
        const last_p = ps_slice[ps_slice.len - 1];
        const end_s = last_p.succ_start + last_p.succ_len;
        const chunk_succs = end_s - first_s;
        if (chunk_succs > 0) {
            try self.parent.ensureUnusedCapacity(self.gpa, chunk_succs);
            try self.step.ensureUnusedCapacity(self.gpa, chunk_succs);
            if (!self.packed_sym.active) {
                try front.next_accs.ensureUnusedCapacity(self.gpa, chunk_succs);
            }
            try front.next_packed.ensureUnusedCapacity(self.gpa, chunk_succs * stride);
        }
        for (ps_slice) |pp| {
            if (pp.sid >= fail_sid) return;
            assert(pp.sid == self.head);
            self.head += 1;
            self.generated += pp.gen_count;
            var fresh: u32 = 0;
            const ss = w.packed_succs.items[pp.succ_start..][0..pp.succ_len];
            for (ss, 0..) |ps, s_idx| {
                const pf_idx = pp.succ_start + s_idx + 24;
                if (pf_idx < end_s and !atomic_grew and !self.fast_fps_active) {
                    self.prefetch_packed_slot(w.packed_succs.items[pf_idx].fp_slot);
                }
                if (try self.commit_one_packed_succ(
                    front,
                    w,
                    pp.sid,
                    ps,
                    stride,
                    lvl,
                    &atomic_grew,
                )) fresh += 1;
            }
            try self.record_outdegree(fresh);
        }
    }
}

pub inline fn remap_packed_row(
    self: *gb_checker.Checker,
    w: *const gb_worker.GeneralWorker,
    ps: gb_common.PackedPendingSucc,
    stride: usize,
    buf: *[packed_row.max_flat_slots]packed_row.LeafId,
) []const packed_row.LeafId {
    assert(self.packed_active);
    assert(ps.row_start + stride <= w.staged_packed.items.len);
    const src = w.staged_packed.items[ps.row_start..][0..stride];
    if (!ps.has_local_leaf) return src;
    for (src, 0..) |lid, si| {
        buf[si] = if (!self.packed_schema.slot_is_raw[si] and
            (lid & packed_row.local_leaf_bit) != 0)
        blk: {
            const g = w.leaf_buf.remap.items[lid & ~packed_row.local_leaf_bit];
            self.packed_leaves.mark_var(g, self.packed_schema.slot_var_idx[si]);
            break :blk g;
        } else lid;
    }
    return buf[0..stride];
}

pub inline fn append_edge_fast(
    self: *gb_checker.Checker,
    sid: u32,
    dst: u32,
    ai: i32,
    fast: bool,
) general_bfs.BfsError!void {
    assert(sid < self.count());
    assert(dst < self.count());
    if (fast) {
        self.edge_to.appendAssumeCapacity(dst);
        self.edge_act.appendAssumeCapacity(ai);
        self.edge_deg.items[sid] += 1;
        return;
    }
    _ = try self.append_edge_meta(sid, dst, ai);
}
