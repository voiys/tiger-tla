//! Permanent leaf pool and per-worker leaf staging buffers for `packed_row.zig`.

const std = @import("std");
const assert = std.debug.assert;
const dst_yield = @import("dst_yield.zig");
const mem_util = @import("mem_util.zig");
const pr_types = @import("packed_row_types.zig");
const value = @import("value.zig");
const pr_leaf_shard = @import("packed_row_leaf_shard.zig");

const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const Fp128 = value.Fp128;
const none = value.none;
const LeafId = pr_types.LeafId;
const leaf_none = pr_types.leaf_none;
const local_leaf_bit = pr_types.local_leaf_bit;
const ephem_leaf_bit = pr_types.ephem_leaf_bit;
const leaf_idx_mask = pr_types.leaf_idx_mask;
const max_global_leaves = pr_types.max_global_leaves;
const max_local_leaves = pr_types.max_local_leaves;
const max_vars = pr_types.max_vars;
const PackError = pr_types.PackError;
const ShardedLeafPool = pr_leaf_shard.ShardedLeafPool;

// ==================================================================== leaf interning

fn FpBucketTable(Id: type, comptime init_cap: usize, comptime max_id: u32) type {
    return struct {
        const Self = @This();
        buckets: []Id = &.{},
        mask: usize = 0,

        inline fn deinit(self: *Self, gpa: std.mem.Allocator) void {
            assert(self.buckets.len == 0 or std.math.isPowerOfTwo(self.buckets.len));
            assert(self.buckets.len == 0 or self.mask == self.buckets.len - 1);
            if (self.buckets.len > 0) gpa.free(self.buckets);
            self.* = .{};
        }

        inline fn insert(self: *Self, fp: Fp128, id: Id) void {
            assert(self.buckets.len > 0);
            assert(std.math.isPowerOfTwo(self.buckets.len));
            assert(id < max_id);
            var slot: usize = @intCast(fp.lo & self.mask);
            while (self.buckets[slot] != leaf_none) {
                slot = (slot + 1) & self.mask;
            }
            self.buckets[slot] = id;
        }

        fn grow(
            self: *Self,
            gpa: std.mem.Allocator,
            fps: []const Fp128,
        ) error{OutOfMemory}!void {
            assert(fps.len <= max_id);
            const cap: usize = if (self.buckets.len == 0) init_cap else self.buckets.len * 2;
            assert(std.math.isPowerOfTwo(cap));
            const next = try gpa.alloc(Id, cap);
            @memset(next, leaf_none);
            if (self.buckets.len > 0) gpa.free(self.buckets);
            self.buckets = next;
            self.mask = cap - 1;
            for (fps, 0..) |fp, idx| {
                self.insert(fp, @intCast(idx));
            }
        }
    };
}

/// Global permanent leaf table owned by `Checker`. Immutable/read-only during parallel worker
/// expansion; newly discovered leaves are staged in each worker `WorkerLeafBuf` and merged once
/// per level before commit.
pub const PackedLeafPool = struct {
    val_ids: std.ArrayList(ValueId) = .empty,
    val_fps: std.ArrayList(Fp128) = .empty,
    var_masks: std.ArrayList(u64) = .empty,
    perm_to_leaf: std.ArrayList(LeafId) = .empty,
    fp_table: FpBucketTable(LeafId, 256, max_global_leaves) = .{},
    sharded: ?*ShardedLeafPool = null,

    pub const empty: PackedLeafPool = .{};

    pub fn deinit(self: *PackedLeafPool, gpa: std.mem.Allocator) void {
        assert(self.val_ids.items.len == self.val_fps.items.len);
        assert(self.val_ids.items.len == self.var_masks.items.len);
        if (self.sharded) |sh| sh.deinit(gpa);
        self.sharded = null;
        mem_util.deinit_fields(self, gpa);
        self.fp_table.deinit(gpa);
        self.* = .empty;
    }

    pub inline fn sharded_active(self: *const PackedLeafPool) bool {
        return self.sharded != null;
    }

    pub inline fn has_shard_leaves(self: *const PackedLeafPool) bool {
        const sh = self.sharded orelse return false;
        return sh.total_shard_leaves() > 0;
    }

    pub inline fn is_shared_leaf(self: *const PackedLeafPool, lid: LeafId) bool {
        return (lid & local_leaf_bit) == 0 or
            (self.sharded != null and !pr_types.is_ephem_leaf(lid));
    }

    pub inline fn mark_var(self: *PackedLeafPool, lid: LeafId, vi: u16) void {
        assert(vi < max_vars);
        if (pr_types.is_shard_leaf(lid)) {
            const sh = self.sharded.?;
            sh.shards[pr_types.leaf_shard_id(lid)].mark_var_atomic(
                pr_types.leaf_shard_slot(lid),
                vi,
            );
            return;
        }
        assert((lid & local_leaf_bit) == 0);
        assert(lid < self.var_masks.items.len);
        self.var_masks.items[lid] |= (@as(u64, 1) << @intCast(vi));
    }

    pub inline fn mark_var_atomic(self: *const PackedLeafPool, lid: LeafId, vi: u16) void {
        assert(vi < max_vars);
        assert(pr_types.is_shard_leaf(lid));
        const sh = self.sharded.?;
        sh.shards[pr_types.leaf_shard_id(lid)].mark_var_atomic(
            pr_types.leaf_shard_slot(lid),
            vi,
        );
    }

    pub inline fn mark_var_mask(self: *PackedLeafPool, lid: LeafId, mask: u64) void {
        if (pr_types.is_shard_leaf(lid)) {
            const sh = self.sharded.?;
            sh.shards[pr_types.leaf_shard_id(lid)].mark_var_mask_atomic(
                pr_types.leaf_shard_slot(lid),
                mask,
            );
            return;
        }
        assert((lid & local_leaf_bit) == 0);
        assert(lid < self.var_masks.items.len);
        self.var_masks.items[lid] |= mask;
    }

    pub inline fn var_mask_of(self: *const PackedLeafPool, lid: LeafId) u64 {
        if (pr_types.is_shard_leaf(lid)) {
            const sh = self.sharded.?;
            const e = sh.shards[pr_types.leaf_shard_id(lid)].get_acq(
                pr_types.leaf_shard_slot(lid),
            );
            return if (comptime pr_leaf_shard.can_atomic64)
                e.var_mask.load(.monotonic)
            else
                e.var_mask.raw;
        }
        assert((lid & local_leaf_bit) == 0);
        assert(lid < self.var_masks.items.len);
        return self.var_masks.items[lid];
    }

    pub inline fn count(self: *const PackedLeafPool) u32 {
        assert(self.val_ids.items.len == self.val_fps.items.len);
        assert(self.val_ids.items.len <= max_global_leaves);
        return @intCast(self.val_ids.items.len);
    }

    pub fn shard_val_or_none(self: *const PackedLeafPool, lid: LeafId) ValueId {
        assert(pr_types.is_shard_leaf(lid));
        const sh = self.sharded.?;
        const e = sh.shards[pr_types.leaf_shard_id(lid)].get_acq(pr_types.leaf_shard_slot(lid));
        return if (comptime pr_leaf_shard.can_atomic64) e.val_id.load(.acquire) else e.val_id.raw;
    }

    pub fn shard_fp_of(self: *const PackedLeafPool, lid: LeafId) Fp128 {
        assert(pr_types.is_shard_leaf(lid));
        const sh = self.sharded.?;
        return sh.shards[pr_types.leaf_shard_id(lid)].get_acq(pr_types.leaf_shard_slot(lid)).fp;
    }

    pub inline fn val_of(self: *const PackedLeafPool, lid: LeafId) ValueId {
        if (pr_types.is_shard_leaf(lid)) {
            const pv = self.shard_val_or_none(lid);
            assert(pv != none);
            return pv;
        }
        assert((lid & local_leaf_bit) == 0);
        assert(lid < self.val_ids.items.len);
        return self.val_ids.items[lid];
    }

    pub inline fn fp_of(self: *const PackedLeafPool, lid: LeafId) Fp128 {
        if (pr_types.is_shard_leaf(lid)) return self.shard_fp_of(lid);
        assert((lid & local_leaf_bit) == 0);
        assert(lid < self.val_fps.items.len);
        return self.val_fps.items[lid];
    }

    pub fn ensure_sharded(
        self: *PackedLeafPool,
        gpa: std.mem.Allocator,
        wcount: u32,
        expected_new: u64,
    ) error{OutOfMemory}!void {
        if (comptime !pr_leaf_shard.can_atomic64) return;
        assert(wcount >= 1);
        assert(wcount <= pr_types.max_leaf_shards);
        if (self.sharded == null) self.sharded = try ShardedLeafPool.create(gpa);
        const sh = self.sharded.?;
        const guard: u64 = @as(u64, wcount) * (pr_leaf_shard.atomic_batch_sz + 1);
        const n_base: u64 = self.val_fps.items.len;
        const n_all: u64 = n_base + sh.total_shard_leaves();
        const need: u64 = @max(guard * 2 + 16, n_all + expected_new + guard + 16);
        if (sh.index.buckets.len == 0) {
            try sh.rebuild_index(gpa, self.val_fps.items, @max(need, 4096));
            return;
        }
        const max_l: u64 = sh.index.max_load();
        if (max_l <= guard * 2 or n_all + expected_new + guard >= max_l) {
            try sh.rebuild_index(gpa, self.val_fps.items, @max(need, max_l * 2));
            return;
        }
        if (sh.base_indexed < n_base) {
            var lid: u32 = sh.base_indexed;
            while (lid < n_base) : (lid += 1) {
                sh.index.place_empty(self.val_fps.items[lid], lid);
            }
            sh.base_indexed = @intCast(n_base);
            sh.index.atomic_size.store(sh.index.size, .monotonic);
            dst_yield.record_u32(&sh.index.atomic_size.raw, sh.index.size);
        }
    }

    pub fn grow_sharded_index(
        self: *PackedLeafPool,
        gpa: std.mem.Allocator,
        wcount: u32,
    ) error{OutOfMemory}!bool {
        assert(wcount >= 1);
        assert(wcount <= pr_types.max_leaf_shards);
        const sh = self.sharded orelse return false;
        const cur_cap = sh.index.capacity();
        if (cur_cap > std.math.maxInt(u32) / 2) return false;
        const guard: u64 = @as(u64, wcount) * (pr_leaf_shard.atomic_batch_sz + 1);
        const n_all: u64 = self.val_fps.items.len + sh.total_shard_leaves();
        const target: u64 = @max(@as(u64, sh.index.max_load()) * 2, n_all + guard * 2 + 256);
        try sh.rebuild_index(gpa, self.val_fps.items, target);
        return true;
    }

    pub fn has_unpromoted_shards(self: *const PackedLeafPool) bool {
        const sh = self.sharded orelse return false;
        return sh.has_unpromoted();
    }

    pub fn promote_new_shard_leaves(
        self: *PackedLeafPool,
        gpa: std.mem.Allocator,
        master_pool: *ValuePool,
    ) value.Error!void {
        const sh = self.sharded orelse return;
        try sh.promote_new(gpa, master_pool);
    }

    pub fn value_eq_any(
        self: *const PackedLeafPool,
        pool: *ValuePool,
        vid: ValueId,
        lid: LeafId,
    ) value.Error!bool {
        if (pr_types.is_base_leaf(lid)) return pool.value_eq(vid, self.val_ids.items[lid]);
        const sh = self.sharded.?;
        const shard = &sh.shards[pr_types.leaf_shard_id(lid)];
        const e = shard.get_acq(pr_types.leaf_shard_slot(lid));
        const pv = if (comptime pr_leaf_shard.can_atomic64)
            e.val_id.load(.acquire)
        else
            e.val_id.raw;
        if (pv != none) return pool.value_eq(vid, pv);
        return pr_leaf_shard.value_eq_shard(pool, vid, &shard.nodes, e.node_root);
    }

    pub fn intern_sharded_worker(
        self: *const PackedLeafPool,
        gpa: std.mem.Allocator,
        pool: *ValuePool,
        shard_id: u6,
        vid: ValueId,
        vfp: Fp128,
        wcount: u32,
        local_ins: *u32,
    ) (PackError || error{IndexFull})!LeafId {
        const sh = self.sharded.?;
        const Ctx = struct {
            leaves: *const PackedLeafPool,
            sh: *ShardedLeafPool,

            pub inline fn fp_of(c: @This(), lid: LeafId) Fp128 {
                return c.leaves.fp_of(lid);
            }
            pub inline fn eql(c: @This(), p: *ValuePool, v: ValueId, lid: LeafId) value.Error!bool {
                return c.leaves.value_eq_any(p, v, lid);
            }
            pub inline fn append(
                c: @This(),
                a: std.mem.Allocator,
                p: *ValuePool,
                v: ValueId,
                fp: Fp128,
                sid: u6,
            ) PackError!LeafId {
                return c.sh.shards[sid].append_value(a, p, v, fp, sid, &c.sh.total_rss_bytes);
            }
        };
        return sh.index.get_or_insert(
            gpa,
            pool,
            vid,
            vfp,
            shard_id,
            wcount,
            local_ins,
            Ctx{ .leaves = self, .sh = sh },
        );
    }

    pub fn flush_worker_leaf_ins(self: *const PackedLeafPool, local_ins: *u32) void {
        const sh = self.sharded orelse return;
        sh.index.flush_local_ins(local_ins);
    }

    pub fn finish_sharded_parallel(self: *const PackedLeafPool) void {
        const sh = self.sharded orelse return;
        sh.index.size = if (comptime pr_leaf_shard.can_atomic64)
            sh.index.atomic_size.load(.acquire)
        else
            sh.index.atomic_size.raw;
    }

    pub inline fn fast_perm_leaf(self: *const PackedLeafPool, vid: ValueId) ?LeafId {
        assert(vid != none);
        assert(self.val_ids.items.len <= max_global_leaves);
        if (!ValuePool.is_scratch(vid) and vid < self.perm_to_leaf.items.len) {
            const lid = self.perm_to_leaf.items[vid];
            if (lid != leaf_none) return lid;
        }
        return null;
    }

    /// Lock-free read-only lookup of a `ValueId` with a precomputed `vfp`.
    pub fn lookup_frozen_fp(
        self: *const PackedLeafPool,
        pool: *ValuePool,
        vid: ValueId,
        vfp: Fp128,
    ) value.Error!?LeafId {
        assert(vid != none);
        assert(self.val_ids.items.len == self.val_fps.items.len);
        if (!ValuePool.is_scratch(vid) and vid < self.perm_to_leaf.items.len) {
            const lid = self.perm_to_leaf.items[vid];
            if (lid != leaf_none) return lid;
        }
        if (self.fp_table.buckets.len == 0) return null;
        var slot: usize = @intCast(vfp.lo & self.fp_table.mask);
        while (true) {
            const lid = self.fp_table.buckets[slot];
            if (lid == leaf_none) return null;
            if (self.val_fps.items[lid].eql(vfp)) {
                if (try pool.value_eq(vid, self.val_ids.items[lid])) return lid;
            }
            slot = (slot + 1) & self.fp_table.mask;
        }
    }

    /// Lock-free read-only lookup of a `ValueId` in the frozen global leaf table.
    pub fn lookup_frozen(
        self: *const PackedLeafPool,
        pool: *ValuePool,
        vid: ValueId,
    ) value.Error!?LeafId {
        assert(vid != none);
        assert(self.val_ids.items.len == self.val_fps.items.len);
        if (!ValuePool.is_scratch(vid) and vid < self.perm_to_leaf.items.len) {
            const lid = self.perm_to_leaf.items[vid];
            if (lid != leaf_none) return lid;
        }
        if (self.fp_table.buckets.len == 0) return null;
        const vfp = try pool.value_fp(vid);
        return self.lookup_frozen_fp(pool, vid, vfp);
    }

    fn lookup_fp_table(
        self: *const PackedLeafPool,
        pool: *ValuePool,
        vid: ValueId,
        vfp: Fp128,
    ) value.Error!?LeafId {
        if (self.fp_table.buckets.len == 0) return null;
        var slot: usize = @intCast(vfp.lo & self.fp_table.mask);
        while (true) {
            const lid = self.fp_table.buckets[slot];
            if (lid == leaf_none) return null;
            if (self.val_fps.items[lid].eql(vfp) and
                try pool.value_eq(vid, self.val_ids.items[lid]))
            {
                return lid;
            }
            slot = (slot + 1) & self.fp_table.mask;
        }
    }

    fn insert_new_base_perm(
        self: *PackedLeafPool,
        gpa: std.mem.Allocator,
        pvid: ValueId,
        vfp: Fp128,
    ) PackError!LeafId {
        if (self.val_ids.items.len >= max_global_leaves) return error.LeafTableFull;
        if (self.fp_table.buckets.len == 0 or
            (self.val_ids.items.len + 1) * 2 > self.fp_table.buckets.len)
        {
            try self.fp_table.grow(gpa, self.val_fps.items);
        }
        const lid: LeafId = @intCast(self.val_ids.items.len);
        try self.val_ids.ensureUnusedCapacity(gpa, 1);
        try self.val_fps.ensureUnusedCapacity(gpa, 1);
        try self.var_masks.ensureUnusedCapacity(gpa, 1);
        self.val_ids.appendAssumeCapacity(pvid);
        self.val_fps.appendAssumeCapacity(vfp);
        self.var_masks.appendAssumeCapacity(0);
        self.fp_table.insert(vfp, lid);
        try self.set_perm_map(gpa, pvid, lid);
        return lid;
    }

    /// Promotes `vid` to master permanent arena (`arenas[0]`) and interns its `LeafId`.
    /// Checks `self.sharded` before promoting/allocating a base leaf, keeping `perm_to_leaf`
    /// shard-0 pure for JIT `p2l_ptr`.
    pub fn intern_master(
        self: *PackedLeafPool,
        gpa: std.mem.Allocator,
        pool: *ValuePool,
        vid: ValueId,
    ) PackError!LeafId {
        assert(vid != none);
        assert(pool.shared_perm == null);
        const ev = pool.get(vid);
        if (!ev.fin or ev.tag == .lazy_fcn or ev.tag == .filter_set or ev.tag == .undef) {
            return error.ShapeMismatch;
        }
        if (!ValuePool.is_scratch(vid) and vid < self.perm_to_leaf.items.len) {
            const existing = self.perm_to_leaf.items[vid];
            if (existing != leaf_none) return existing;
        }
        if (self.sharded) |sh| {
            const vfp = try pool.value_fp(vid);
            if (try self.lookup_fp_table(pool, vid, vfp)) |lid| {
                if (!ValuePool.is_scratch(vid)) try self.set_perm_map(gpa, vid, lid);
                return lid;
            }
            if (try sh.lookup_existing(self, pool, vid, vfp)) |slid| return slid;
            const pvid = try pool.promote(vid);
            return self.insert_new_base_perm(gpa, pvid, vfp);
        }
        const pvid = try pool.promote(vid);
        return self.intern_perm(gpa, pool, pvid);
    }

    /// Interns an already-permanent `ValueId` (in `master.arenas[0]`).
    /// Never writes shard `LeafId`s into `perm_to_leaf` (kept shard-0 pure for JIT `p2l_ptr`).
    pub fn intern_perm(
        self: *PackedLeafPool,
        gpa: std.mem.Allocator,
        pool: *ValuePool,
        pvid: ValueId,
    ) PackError!LeafId {
        assert(pvid != none);
        assert(!ValuePool.is_scratch(pvid));
        assert(pool.shared_perm == null);
        if (pvid < self.perm_to_leaf.items.len) {
            const existing = self.perm_to_leaf.items[pvid];
            if (existing != leaf_none) return existing;
        }
        const vfp = try pool.value_fp(pvid);
        if (try self.lookup_fp_table(pool, pvid, vfp)) |lid| {
            try self.set_perm_map(gpa, pvid, lid);
            return lid;
        }
        if (self.sharded) |sh| {
            if (try sh.lookup_existing(self, pool, pvid, vfp)) |slid| return slid;
        }
        return self.insert_new_base_perm(gpa, pvid, vfp);
    }

    fn set_perm_map(
        self: *PackedLeafPool,
        gpa: std.mem.Allocator,
        pvid: ValueId,
        lid: LeafId,
    ) error{OutOfMemory}!void {
        assert(!ValuePool.is_scratch(pvid));
        assert(lid < max_global_leaves);
        if (pvid >= self.perm_to_leaf.items.len) {
            const old = self.perm_to_leaf.items.len;
            const want = @max(@as(usize, pvid) + 1, old * 2 + 256);
            try self.perm_to_leaf.resize(gpa, want);
            @memset(self.perm_to_leaf.items[old..], leaf_none);
        }
        self.perm_to_leaf.items[pvid] = lid;
    }
};

/// Per-worker staging buffer for brand-new leaf values discovered during a parallel level.
/// Leaves already in `PackedLeafPool` resolve lock-free with `lid < local_leaf_bit`; only newly
/// seen leaf values are appended here and merged into `PackedLeafPool` once per level.
pub const WorkerLeafBuf = struct {
    /// Staged ValueIds residing in the worker `kept_arena` (or perm arena), for commit merge.
    vals: std.ArrayList(ValueId) = .empty,
    /// Live ValueIds in the worker `pool.arenas[1]` (or perm arena) valid for `cur_epoch`.
    live_vals: std.ArrayList(ValueId) = .empty,
    live_epochs: std.ArrayList(u32) = .empty,
    fps: std.ArrayList(Fp128) = .empty,
    remap: std.ArrayList(LeafId) = .empty,
    var_masks: std.ArrayList(u64) = .empty,
    fp_table: FpBucketTable(u32, 64, max_local_leaves) = .{},
    cur_epoch: u32 = 1,
    /// Per-parent ephemeral scratch leaves; promoted to `vals` only when a succ is unseen.
    ephem_live_vals: std.ArrayList(ValueId) = .empty,
    ephem_fps: std.ArrayList(Fp128) = .empty,
    ephem_promoted: std.ArrayList(LeafId) = .empty,
    /// Per-parent live ValueIds for unpromoted shard leaves touched during this parent.
    live_shard_lids: std.ArrayList(LeafId) = .empty,
    live_shard_vids: std.ArrayList(ValueId) = .empty,

    pub const empty: WorkerLeafBuf = .{};
    /// Bound the linear search for equivalent scratch values within a parent.
    pub const ephem_limit = 256;

    pub fn deinit(self: *WorkerLeafBuf, gpa: std.mem.Allocator) void {
        assert(self.vals.items.len == self.fps.items.len);
        assert(self.vals.items.len == self.live_vals.items.len);
        mem_util.deinit_fields(self, gpa);
        self.fp_table.deinit(gpa);
        self.* = .empty;
    }

    pub fn reset(self: *WorkerLeafBuf) void {
        assert(self.vals.items.len == self.fps.items.len);
        assert(self.vals.items.len == self.live_vals.items.len);
        if (self.vals.items.len > 0 and self.fp_table.buckets.len > 0) {
            @memset(self.fp_table.buckets, leaf_none);
        }
        value.truncate_list(&self.vals, 0);
        value.truncate_list(&self.live_vals, 0);
        value.truncate_list(&self.live_epochs, 0);
        value.truncate_list(&self.fps, 0);
        value.truncate_list(&self.remap, 0);
        value.truncate_list(&self.var_masks, 0);
        self.clear_ephem();
        self.cur_epoch = 1;
    }

    pub fn clear_ephem(self: *WorkerLeafBuf) void {
        assert(self.ephem_live_vals.items.len == self.ephem_fps.items.len);
        assert(self.ephem_live_vals.items.len == self.ephem_promoted.items.len);
        assert(self.live_shard_lids.items.len == self.live_shard_vids.items.len);
        value.truncate_list(&self.ephem_live_vals, 0);
        value.truncate_list(&self.ephem_fps, 0);
        value.truncate_list(&self.ephem_promoted, 0);
        value.truncate_list(&self.live_shard_lids, 0);
        value.truncate_list(&self.live_shard_vids, 0);
    }

    pub fn record_live_shard(
        self: *WorkerLeafBuf,
        gpa: std.mem.Allocator,
        lid: LeafId,
        vid: ValueId,
    ) error{OutOfMemory}!void {
        assert(pr_types.is_shard_leaf(lid));
        assert(vid != none);
        for (self.live_shard_lids.items, 0..) |cur, i| {
            if (cur == lid) {
                self.live_shard_vids.items[i] = vid;
                return;
            }
        }
        try self.live_shard_lids.append(gpa, lid);
        try self.live_shard_vids.append(gpa, vid);
    }

    pub inline fn find_live_shard(self: *const WorkerLeafBuf, lid: LeafId) ?ValueId {
        for (self.live_shard_lids.items, 0..) |cur, i| {
            if (cur == lid) return self.live_shard_vids.items[i];
        }
        return null;
    }

    pub fn next_parent(self: *WorkerLeafBuf) void {
        assert(self.vals.items.len == self.live_epochs.items.len);
        self.clear_ephem();
        self.cur_epoch +%= 1;
        if (self.cur_epoch == 0) {
            @memset(self.live_epochs.items, 0);
            self.cur_epoch = 1;
        }
        assert(self.cur_epoch != 0);
    }

    /// Resolves a `LeafId` (global, shard, worker-local, or parent-ephemeral) to its `Fp128`.
    pub inline fn fp_of(
        leaves: *const PackedLeafPool,
        wbuf: ?*const WorkerLeafBuf,
        lid: LeafId,
    ) Fp128 {
        assert(lid != leaf_none);
        if ((lid & local_leaf_bit) == 0) return leaves.fp_of(lid);
        if (leaves.sharded_active() and !pr_types.is_ephem_leaf(lid)) {
            return leaves.shard_fp_of(lid);
        }
        const wb = wbuf.?;
        const li: usize = lid & leaf_idx_mask;
        if ((lid & ephem_leaf_bit) != 0) {
            assert(li < wb.ephem_fps.items.len);
            return wb.ephem_fps.items[li];
        }
        assert(li < wb.fps.items.len);
        return wb.fps.items[li];
    }

    /// Resolves a `LeafId` (global, shard, worker-local, or parent-ephemeral) to live `ValueId`.
    pub inline fn val_of(
        leaves: *const PackedLeafPool,
        wbuf: ?*const WorkerLeafBuf,
        lid: LeafId,
    ) ValueId {
        assert(lid != leaf_none);
        if ((lid & local_leaf_bit) == 0) return leaves.val_of(lid);
        if (leaves.sharded_active() and !pr_types.is_ephem_leaf(lid)) {
            const pv = leaves.shard_val_or_none(lid);
            if (pv != none) return pv;
            return wbuf.?.find_live_shard(lid).?;
        }
        const wb = wbuf.?;
        const li: usize = lid & leaf_idx_mask;
        if ((lid & ephem_leaf_bit) != 0) {
            assert(li < wb.ephem_live_vals.items.len);
            return wb.ephem_live_vals.items[li];
        }
        assert(li < wb.live_vals.items.len);
        assert(wb.live_epochs.items[li] == wb.cur_epoch);
        return wb.live_vals.items[li];
    }

    pub inline fn val_of_opt(
        leaves: *const PackedLeafPool,
        wbuf: ?*const WorkerLeafBuf,
        lid: LeafId,
    ) ?ValueId {
        if (lid == leaf_none) return null;
        if ((lid & local_leaf_bit) == 0) return leaves.val_of(lid);
        if (leaves.sharded_active() and !pr_types.is_ephem_leaf(lid)) {
            const pv = leaves.shard_val_or_none(lid);
            if (pv != none) return pv;
            const wb = wbuf orelse return null;
            return wb.find_live_shard(lid);
        }
        const wb = wbuf orelse return null;
        const li: usize = lid & leaf_idx_mask;
        if ((lid & ephem_leaf_bit) != 0) {
            if (li >= wb.ephem_live_vals.items.len) return null;
            return wb.ephem_live_vals.items[li];
        }
        if (li >= wb.live_epochs.items.len or wb.live_epochs.items[li] != wb.cur_epoch) return null;
        return wb.live_vals.items[li];
    }

    pub fn find_ephem(
        self: *const WorkerLeafBuf,
        pool: *ValuePool,
        vid: ValueId,
        vfp: Fp128,
    ) value.Error!?LeafId {
        assert(self.ephem_live_vals.items.len == self.ephem_fps.items.len);
        assert(!vfp.is_zero());
        for (self.ephem_fps.items, 0..) |efp, ei| {
            if (!efp.eql(vfp)) continue;
            if (try pool.value_eq(vid, self.ephem_live_vals.items[ei])) {
                const prom = self.ephem_promoted.items[ei];
                if (prom != leaf_none) return prom;
                return local_leaf_bit | ephem_leaf_bit | @as(LeafId, @intCast(ei));
            }
        }
        return null;
    }

    pub fn append_ephem(
        self: *WorkerLeafBuf,
        gpa: std.mem.Allocator,
        live_vid: ValueId,
        vfp: Fp128,
    ) error{OutOfMemory}!LeafId {
        assert(self.ephem_live_vals.items.len == self.ephem_fps.items.len);
        assert(!vfp.is_zero());
        const ei: LeafId = @intCast(self.ephem_live_vals.items.len);
        try self.ephem_live_vals.ensureUnusedCapacity(gpa, 1);
        try self.ephem_fps.ensureUnusedCapacity(gpa, 1);
        try self.ephem_promoted.ensureUnusedCapacity(gpa, 1);
        self.ephem_live_vals.appendAssumeCapacity(live_vid);
        self.ephem_fps.appendAssumeCapacity(vfp);
        self.ephem_promoted.appendAssumeCapacity(leaf_none);
        return local_leaf_bit | ephem_leaf_bit | ei;
    }

    /// Looks up `vid` in `self.vals`; on hit refreshes `live_vals[idx] = vid` for `cur_epoch`.
    pub fn find_local(
        self: *WorkerLeafBuf,
        pool: *ValuePool,
        staged_arena: *const value.Arena,
        vid: ValueId,
        vfp: Fp128,
    ) value.Error!?LeafId {
        assert(self.vals.items.len == self.fps.items.len);
        assert(!vfp.is_zero());
        if (self.fp_table.buckets.len == 0) return null;
        var slot: usize = @intCast(vfp.lo & self.fp_table.mask);
        while (true) : (slot = (slot + 1) & self.fp_table.mask) {
            const idx = self.fp_table.buckets[slot];
            if (idx == leaf_none) return null;
            if (!self.fps.items[idx].eql(vfp)) continue;
            const sv = self.vals.items[idx];
            const eq = if (!ValuePool.is_scratch(sv))
                try pool.value_eq(vid, sv)
            else
                try value_eq_kept(pool, staged_arena, vid, sv & ~value.scratch_bit);
            if (eq) {
                self.live_vals.items[idx] = vid;
                self.live_epochs.items[idx] = self.cur_epoch;
                return local_leaf_bit | @as(LeafId, @intCast(idx));
            }
        }
    }

    pub fn append_local(
        self: *WorkerLeafBuf,
        gpa: std.mem.Allocator,
        staged_vid: ValueId,
        live_vid: ValueId,
        vfp: Fp128,
    ) PackError!LeafId {
        assert(self.vals.items.len == self.fps.items.len);
        assert(!vfp.is_zero());
        if (self.vals.items.len >= max_local_leaves) return error.LeafTableFull;
        if (self.fp_table.buckets.len == 0 or
            (self.vals.items.len + 1) * 2 > self.fp_table.buckets.len)
        {
            try self.fp_table.grow(gpa, self.fps.items);
        }
        const idx: LeafId = @intCast(self.vals.items.len);
        try self.vals.ensureUnusedCapacity(gpa, 1);
        try self.live_vals.ensureUnusedCapacity(gpa, 1);
        try self.live_epochs.ensureUnusedCapacity(gpa, 1);
        try self.fps.ensureUnusedCapacity(gpa, 1);
        self.vals.appendAssumeCapacity(staged_vid);
        self.live_vals.appendAssumeCapacity(live_vid);
        self.live_epochs.appendAssumeCapacity(self.cur_epoch);
        self.fps.appendAssumeCapacity(vfp);
        self.fp_table.insert(vfp, idx);
        return local_leaf_bit | idx;
    }
};

/// Structural equality between a live `ValueId` in `pool` and an entry in `kept_arena`.
fn value_eq_kept(
    pool: *ValuePool,
    kept: *const value.Arena,
    vid: ValueId,
    kept_slot: u32,
) value.Error!bool {
    assert(vid != none);
    assert(kept_slot < kept.entries.items.len);
    var stack: [32]struct { a: ValueId, b_slot: u32, is_perm_b: bool } = undefined;
    var sp: usize = 1;
    stack[0] = .{ .a = vid, .b_slot = kept_slot, .is_perm_b = false };
    while (sp > 0) {
        sp -= 1;
        const cur = stack[sp];
        if (cur.is_perm_b) {
            if (!try pool.value_eq(cur.a, cur.b_slot)) return false;
            continue;
        }
        const ea = pool.get(cur.a);
        const eb = kept.entries.items[cur.b_slot];
        if (ea.tag != eb.tag or ea.n != eb.n) return false;
        switch (ea.tag) {
            .bool_v, .int_v => if (ea.i != eb.i) return false,
            .str_v => if (ea.a != eb.a) return false,
            .model_v => if (ea.a != eb.a or ea.b != eb.b) return false,
            .tuple, .set_enum, .record, .fcn => {
                if (ea.tag == .set_enum and (ea.b != 0 or eb.b != 0)) return false;
                const ak = pool.kids_slice(cur.a);
                const kcount: usize = if (ea.tag == .record or ea.tag == .fcn)
                    @as(usize, eb.n) * 2
                else
                    eb.n;
                const bk = kept.ids.items[eb.a..][0..kcount];
                const first: usize = if (ea.tag == .record) eb.n else 0;
                if (first > 0 and !std.mem.eql(u32, ak[0..first], bk[0..first])) return false;
                if (sp + (kcount - first) > stack.len) return false;
                var k: usize = first;
                while (k < kcount) : (k += 1) {
                    const bkid = bk[k];
                    if (ValuePool.is_scratch(bkid)) {
                        stack[sp] = .{
                            .a = ak[k],
                            .b_slot = bkid & ~value.scratch_bit,
                            .is_perm_b = false,
                        };
                    } else {
                        stack[sp] = .{ .a = ak[k], .b_slot = bkid, .is_perm_b = true };
                    }
                    sp += 1;
                }
            },
            else => return false,
        }
    }
    return true;
}
