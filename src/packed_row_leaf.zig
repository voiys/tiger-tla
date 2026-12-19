//! Permanent leaf pool and per-worker leaf staging buffers for `packed_row.zig`.

const std = @import("std");
const assert = std.debug.assert;
const mem_util = @import("mem_util.zig");
const pr_types = @import("packed_row_types.zig");
const value = @import("value.zig");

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

    pub const empty: PackedLeafPool = .{};

    pub fn deinit(self: *PackedLeafPool, gpa: std.mem.Allocator) void {
        assert(self.val_ids.items.len == self.val_fps.items.len);
        assert(self.val_ids.items.len == self.var_masks.items.len);
        mem_util.deinit_fields(self, gpa);
        self.fp_table.deinit(gpa);
        self.* = .empty;
    }

    pub inline fn mark_var(self: *PackedLeafPool, lid: LeafId, vi: u16) void {
        assert((lid & local_leaf_bit) == 0);
        assert(lid < self.var_masks.items.len);
        assert(vi < max_vars);
        self.var_masks.items[lid] |= (@as(u64, 1) << @intCast(vi));
    }

    pub inline fn mark_var_mask(self: *PackedLeafPool, lid: LeafId, mask: u64) void {
        assert((lid & local_leaf_bit) == 0);
        assert(lid < self.var_masks.items.len);
        self.var_masks.items[lid] |= mask;
    }

    pub inline fn var_mask_of(self: *const PackedLeafPool, lid: LeafId) u64 {
        assert((lid & local_leaf_bit) == 0);
        assert(lid < self.var_masks.items.len);
        return self.var_masks.items[lid];
    }

    pub inline fn count(self: *const PackedLeafPool) u32 {
        assert(self.val_ids.items.len == self.val_fps.items.len);
        assert(self.val_ids.items.len <= max_global_leaves);
        return @intCast(self.val_ids.items.len);
    }

    pub inline fn val_of(self: *const PackedLeafPool, lid: LeafId) ValueId {
        assert((lid & local_leaf_bit) == 0);
        assert(lid < self.val_ids.items.len);
        return self.val_ids.items[lid];
    }

    pub inline fn fp_of(self: *const PackedLeafPool, lid: LeafId) Fp128 {
        assert((lid & local_leaf_bit) == 0);
        assert(lid < self.val_fps.items.len);
        return self.val_fps.items[lid];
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

    /// Promotes `vid` to master permanent arena (`arenas[0]`) and interns its `LeafId`.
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
        const pvid = try pool.promote(vid);
        return self.intern_perm(gpa, pool, pvid);
    }

    /// Interns an already-permanent `ValueId` (in `master.arenas[0]`).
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
        if (self.fp_table.buckets.len > 0) {
            var slot: usize = @intCast(vfp.lo & self.fp_table.mask);
            while (true) {
                const lid = self.fp_table.buckets[slot];
                if (lid == leaf_none) break;
                if (self.val_fps.items[lid].eql(vfp) and
                    try pool.value_eq(pvid, self.val_ids.items[lid]))
                {
                    try self.set_perm_map(gpa, pvid, lid);
                    return lid;
                }
                slot = (slot + 1) & self.fp_table.mask;
            }
        }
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

    pub const empty: WorkerLeafBuf = .{};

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
        value.truncate_list(&self.ephem_live_vals, 0);
        value.truncate_list(&self.ephem_fps, 0);
        value.truncate_list(&self.ephem_promoted, 0);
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

    /// Resolves a `LeafId` (global, worker-local, or parent-ephemeral) to its `Fp128`.
    pub inline fn fp_of(
        leaves: *const PackedLeafPool,
        wbuf: ?*const WorkerLeafBuf,
        lid: LeafId,
    ) Fp128 {
        assert(lid != leaf_none);
        if ((lid & local_leaf_bit) == 0) return leaves.fp_of(lid);
        const wb = wbuf.?;
        const li: usize = lid & leaf_idx_mask;
        if ((lid & ephem_leaf_bit) != 0) {
            assert(li < wb.ephem_fps.items.len);
            return wb.ephem_fps.items[li];
        }
        assert(li < wb.fps.items.len);
        return wb.fps.items[li];
    }

    /// Resolves a `LeafId` (global, worker-local, or parent-ephemeral) to its live `ValueId`.
    pub inline fn val_of(
        leaves: *const PackedLeafPool,
        wbuf: ?*const WorkerLeafBuf,
        lid: LeafId,
    ) ValueId {
        assert(lid != leaf_none);
        if ((lid & local_leaf_bit) == 0) return leaves.val_of(lid);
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
