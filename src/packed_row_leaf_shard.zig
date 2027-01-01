//! Append-only immutable 64-shard `LeafShard` slabs and lock-free `ShardedLeafIndex`.
//! Zero mutexes, zero `@import("ast.zig")`. Single writer per shard `wid`, lock-free multi-reader
//! forever via geometric slabs (`256 << k`, 16 slabs, O(1) `@clz` lookup) that never move.
const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const dst_yield = @import("dst_yield.zig");
const pr_arena = @import("packed_row_leaf_arena.zig");
const pr_types = @import("packed_row_types.zig");
const plan = @import("plan.zig");
const value = @import("value.zig");

const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const Fp128 = value.Fp128;
const none = value.none;
const LeafId = pr_types.LeafId;
const PackError = pr_types.PackError;

pub const can_mmap: bool = builtin.target.os.tag == .linux or builtin.target.os.tag == .macos;
pub const can_atomic64: bool = pr_arena.can_atomic64;
pub const max_leaf_shards: usize = pr_types.max_leaf_shards;
pub const max_shard_slabs: usize = pr_arena.max_shard_slabs;
pub const slab_base_cap: usize = pr_arena.slab_base_cap;
pub const total_slab_cap: u32 = pr_arena.total_slab_cap;
pub const pool_rss_limit_bytes: usize = pr_arena.pool_rss_limit_bytes;
pub const node_none: u32 = pr_arena.node_none;
pub const bucket_ways: usize = 8;
pub const bucket_load_num: usize = 6;
pub const max_slot_id: u32 = pr_types.max_indexed_leaf_id;
pub const slot_empty: u64 = 0;
pub const slot_claiming: u64 = 1;
pub const atomic_batch_sz: u32 = 128;
const rehash_pol = plan.RehashPolicy.for_preset(.leaf_shard);
const rehash_chunk_bytes: usize = @intCast(rehash_pol.chunk_bytes);
const rehash_dontneed_min_bytes: usize = @intCast(rehash_pol.dontneed_min_bytes);
const hugepage_min_bytes: usize = plan.AotThresholds.hugepage_min_bytes;

pub const SlabLoc = pr_arena.SlabLoc;
pub const slab_cap = pr_arena.slab_cap;
pub const slab_start = pr_arena.slab_start;
pub const slab_loc = pr_arena.slab_loc;
pub const SlabList = pr_arena.SlabList;
pub const StageRes = pr_arena.StageRes;
pub const LeafNodeArena = pr_arena.LeafNodeArena;
pub const value_eq_shard = pr_arena.value_eq_shard;
pub const materialize_shard_to_scratch = pr_arena.materialize_shard_to_scratch;
pub const promote_shard_node = pr_arena.promote_shard_node;

comptime {
    assert(max_leaf_shards == 64);
    assert(total_slab_cap <= pr_types.max_shard_leaves);
    assert(@sizeOf(LeafIdxSlot) == 8);
    assert(@sizeOf(LeafIdxBucket) == 64);
    assert(@alignOf(LeafIdxBucket) == 64);
    assert(bucket_ways == 8);
    assert(bucket_load_num * 4 == bucket_ways * 3);
    assert(max_slot_id <= std.math.maxInt(u32) - 2);
}

pub inline fn fp_tag(fp_hi: u64) u32 {
    comptime assert(@bitSizeOf(u64) == 64);
    comptime assert(@bitSizeOf(u32) == 32);
    return @truncate(fp_hi >> 32);
}

pub inline fn encode_slot(id: u32, fp_hi: u64) u64 {
    assert(id <= max_slot_id);
    const tag: u64 = fp_tag(fp_hi);
    const word: u64 = (tag << 32) | (@as(u64, id) + 2);
    assert(word >= 2);
    return word;
}

pub inline fn slot_tag(word: u64) u32 {
    assert(word >= 2);
    assert(@as(u32, @truncate(word)) >= 2);
    return @truncate(word >> 32);
}

pub inline fn slot_id(word: u64) u32 {
    assert(word >= 2);
    const lo: u32 = @truncate(word);
    assert(lo >= 2);
    return lo - 2;
}

pub fn cap_for_min_keys(min_keys: u64, init_cap: u64) error{OutOfMemory}!u64 {
    assert(std.math.isPowerOfTwo(init_cap));
    assert(init_cap >= bucket_ways);
    var cap: u64 = init_cap;
    while ((cap / bucket_ways) * bucket_load_num < min_keys) {
        if (cap > std.math.maxInt(u32) / 2) return error.OutOfMemory;
        cap *= 2;
    }
    return cap;
}

pub const ld_acq = pr_arena.ld_acq;
pub const st_rel = pr_arena.st_rel;
pub inline fn ld_mono(T: type, v: *const std.atomic.Value(T)) T {
    return if (comptime can_atomic64) v.load(.monotonic) else v.raw;
}
pub inline fn st_mono(T: type, v: *std.atomic.Value(T), val: T) void {
    if (comptime can_atomic64) v.store(val, .monotonic) else v.raw = val;
}
pub inline fn cas_claim(v: *std.atomic.Value(u64)) bool {
    if (comptime !can_atomic64) {
        if (v.raw != slot_empty) return false;
        v.raw = slot_claiming;
        return true;
    }
    return v.cmpxchgStrong(slot_empty, slot_claiming, .acq_rel, .acquire) == null;
}

pub const LeafShardEntry = struct {
    fp: Fp128,
    val_id: std.atomic.Value(ValueId),
    node_root: u32,
    var_mask: std.atomic.Value(u64),
};

/// One cache-line-aligned per-worker immutable leaf shard.
pub const LeafShard = struct {
    len: std.atomic.Value(u32) = .init(0),
    has_unpromoted: std.atomic.Value(bool) = .init(false),
    slots: SlabList(LeafShardEntry) = .{},
    nodes: LeafNodeArena = .{},

    pub fn deinit(self: *LeafShard, gpa: std.mem.Allocator) void {
        self.slots.deinit(gpa);
        self.nodes.deinit(gpa);
        self.* = .{};
    }
    pub fn append_value(
        self: *LeafShard,
        gpa: std.mem.Allocator,
        pool: *ValuePool,
        vid: ValueId,
        fp: Fp128,
        shard_id: u6,
        rss: *std.atomic.Value(usize),
    ) PackError!LeafId {
        assert(vid != none);
        assert(!fp.is_zero());
        const slot_idx = self.len.raw;
        if (slot_idx >= total_slab_cap) return error.LeafTableFull;
        var init_vid: ValueId = vid;
        var node_root: u32 = node_none;
        if (ValuePool.is_scratch(vid)) {
            switch (try self.nodes.stage_scratch(gpa, pool, vid, rss)) {
                .perm => |pvid| init_vid = pvid,
                .node => |nidx| {
                    init_vid = none;
                    node_root = nidx;
                },
            }
        }
        const dst = try self.slots.ensure_slot(gpa, slot_idx, rss);
        dst.* = .{
            .fp = fp,
            .val_id = .init(init_vid),
            .node_root = node_root,
            .var_mask = .init(0),
        };
        if (init_vid == none) st_rel(bool, &self.has_unpromoted, true);
        dst_yield.yield_point(.leaf_shard_publish);
        st_rel(u32, &self.len, slot_idx + 1);
        return pr_types.make_shard_leaf(shard_id, @intCast(slot_idx));
    }
    pub fn get_acq(self: *const LeafShard, slot_idx: u24) *const LeafShardEntry {
        assert(slot_idx < ld_acq(u32, &self.len));
        return self.slots.get_acq(slot_idx);
    }
    pub fn get_var_acq(self: *const LeafShard, slot_idx: u24) *LeafShardEntry {
        assert(slot_idx < ld_acq(u32, &self.len));
        return self.slots.get_var_acq(slot_idx);
    }
    pub inline fn mark_var_mask_atomic(self: *LeafShard, slot_idx: u24, mask: u64) void {
        const e = self.get_var_acq(slot_idx);
        if (comptime !can_atomic64) {
            e.var_mask.raw |= mask;
            return;
        }
        if ((e.var_mask.load(.monotonic) & mask) == mask) return;
        _ = e.var_mask.fetchOr(mask, .monotonic);
    }
    pub inline fn mark_var_atomic(self: *LeafShard, slot_idx: u24, vi: u16) void {
        assert(vi < pr_types.max_vars);
        self.mark_var_mask_atomic(slot_idx, @as(u64, 1) << @intCast(vi));
    }
};

pub const LeafIdxSlot = struct {
    meta: std.atomic.Value(u64) = .init(slot_empty),
};
pub const LeafIdxBucket = struct { slots: [bucket_ways]LeafIdxSlot align(64) = @splat(.{}) };

inline fn wait_past_claiming(meta: *const std.atomic.Value(u64), initial: u64) u64 {
    var cur = initial;
    while (cur == slot_claiming) {
        std.atomic.spinLoopHint();
        dst_yield.yield_point(.leaf_idx_spin_claiming);
        cur = ld_acq(u64, meta);
    }
    return cur;
}

/// Global lock-free 64B cache-line 8-way index mapping `Fp128 -> LeafId`.
pub const ShardedLeafIndex = struct {
    buckets: []align(64) LeafIdxBucket = &.{},
    mask: usize = 0,
    size: u32 = 0,
    mmap_len: usize = 0,
    _pad_atomic: [std.atomic.cache_line]u8 = undefined,
    atomic_size: std.atomic.Value(u32) = .init(0),
    _pad_tail: [std.atomic.cache_line]u8 = undefined,

    fn mmap_zeroed(bytes: usize) error{OutOfMemory}!?[]align(std.heap.page_size_min) u8 {
        if (comptime !can_mmap) return null;
        if (bytes < 65536) return null;
        const flags: std.posix.MAP = .{ .TYPE = .PRIVATE, .ANONYMOUS = true };
        const prot: std.posix.PROT = .{ .READ = true, .WRITE = true };
        const mem = std.posix.mmap(null, bytes, prot, flags, -1, 0) catch {
            return error.OutOfMemory;
        };
        if (comptime builtin.target.os.tag == .linux) {
            if (bytes >= hugepage_min_bytes) {
                std.posix.madvise(mem.ptr, mem.len, std.posix.MADV.HUGEPAGE) catch {};
            }
        }
        return mem;
    }

    pub fn alloc_buckets(cap: u64, gpa: std.mem.Allocator) error{OutOfMemory}!ShardedLeafIndex {
        assert(std.math.isPowerOfTwo(cap));
        assert(cap >= bucket_ways * 2);
        const nb_u64 = cap / bucket_ways;
        if (nb_u64 > std.math.maxInt(u32) / bucket_ways) return error.OutOfMemory;
        if (nb_u64 > std.math.maxInt(usize) / @sizeOf(LeafIdxBucket)) return error.OutOfMemory;
        const nb: usize = @intCast(nb_u64);
        const bytes = nb * @sizeOf(LeafIdxBucket);
        if (try mmap_zeroed(bytes)) |mem| {
            const ptr: [*]align(64) LeafIdxBucket = @ptrCast(@alignCast(mem.ptr));
            return .{ .buckets = ptr[0..nb], .mask = nb - 1, .mmap_len = mem.len };
        }
        const buckets = try gpa.alignedAlloc(LeafIdxBucket, .@"64", nb);
        @memset(buckets, .{});
        return .{ .buckets = buckets, .mask = nb - 1, .mmap_len = 0 };
    }
    pub fn deinit(self: *ShardedLeafIndex, gpa: std.mem.Allocator) void {
        if (self.buckets.len == 0) return;
        if (comptime can_mmap) {
            if (self.mmap_len > 0) {
                const raw: []align(std.heap.page_size_min) u8 =
                    @alignCast(std.mem.sliceAsBytes(self.buckets)[0..self.mmap_len]);
                std.posix.munmap(raw);
                self.* = .{};
                return;
            }
        }
        gpa.free(self.buckets);
        self.* = .{};
    }
    pub inline fn capacity(self: *const ShardedLeafIndex) u64 {
        assert(self.buckets.len == 0 or self.buckets.len == self.mask + 1);
        assert(@sizeOf(LeafIdxBucket) == 64);
        return @as(u64, self.buckets.len) * bucket_ways;
    }
    pub inline fn max_load(self: *const ShardedLeafIndex) u32 {
        assert(self.buckets.len > 0);
        assert(self.buckets.len == self.mask + 1);
        return @intCast(self.buckets.len * bucket_load_num);
    }
    pub fn place_empty(self: *ShardedLeafIndex, fp: Fp128, lid: LeafId) void {
        assert(self.buckets.len > 0);
        assert(self.size < self.buckets.len * bucket_ways);
        assert(lid <= max_slot_id);
        const encoded = encode_slot(lid, fp.hi);
        var b: usize = @intCast(fp.lo & self.mask);
        var step: usize = 0;
        while (true) {
            const bkt = &self.buckets[b];
            inline for (0..bucket_ways) |lane| {
                if (bkt.slots[lane].meta.raw == slot_empty) {
                    bkt.slots[lane].meta.raw = encoded;
                    self.size += 1;
                    return;
                }
            }
            step += 1;
            assert(step <= self.mask);
            b = (b + step) & self.mask;
        }
    }
    pub fn bump_local_ins(self: *ShardedLeafIndex, local_ins: *u32) void {
        local_ins.* += 1;
        if (local_ins.* >= atomic_batch_sz) self.flush_local_ins(local_ins);
    }
    pub fn flush_local_ins(self: *ShardedLeafIndex, local_ins: *u32) void {
        if (local_ins.* == 0) return;
        const batch = local_ins.*;
        const old = self.atomic_size.fetchAdd(batch, .monotonic);
        dst_yield.record_u32(&self.atomic_size.raw, old +% batch);
        local_ins.* = 0;
    }
    pub fn discard_old_chunked(self: *ShardedLeafIndex, gpa: std.mem.Allocator) void {
        const old_bytes = self.buckets.len * @sizeOf(LeafIdxBucket);
        if (comptime builtin.target.os.tag == .linux) {
            if (self.mmap_len > 0 and old_bytes >= rehash_dontneed_min_bytes) {
                var off: usize = 0;
                while (off < old_bytes) : (off += rehash_chunk_bytes) {
                    const chunk = @min(rehash_chunk_bytes, old_bytes - off);
                    const ptr: [*]align(std.heap.page_size_min) u8 =
                        @alignCast(@as([*]u8, @ptrCast(self.buckets.ptr)) + off);
                    _ = std.os.linux.madvise(ptr, chunk, std.os.linux.MADV.DONTNEED);
                }
            }
        }
        self.deinit(gpa);
    }
    fn probe_or_claim_lane(
        self: *ShardedLeafIndex,
        sl: *LeafIdxSlot,
        gpa: std.mem.Allocator,
        pool: *ValuePool,
        vid: ValueId,
        fp: Fp128,
        shard_id: u6,
        limit: usize,
        guard: usize,
        local_ins: *u32,
        ctx: anytype,
    ) (PackError || error{IndexFull})!?LeafId {
        assert(!fp.is_zero());
        assert(limit <= self.capacity());
        const want_tag = fp_tag(fp.hi);
        while (true) {
            const cur = wait_past_claiming(&sl.meta, ld_acq(u64, &sl.meta));
            if (cur >= 2) {
                if (slot_tag(cur) == want_tag) {
                    const lid: LeafId = slot_id(cur);
                    if (ctx.fp_of(lid).eql(fp) and try ctx.eql(pool, vid, lid)) return lid;
                }
                return null;
            }
            const seen_sz = dst_yield.maybe_stale_u32_ordered(
                .leaf_idx_cap_guard,
                &self.atomic_size.raw,
                self.atomic_size.load(.monotonic),
                .non_decreasing,
            );
            if (limit <= guard or @as(usize, seen_sz) >= limit - guard) return error.IndexFull;
            if (!cas_claim(&sl.meta)) continue;
            dst_yield.yield_point(.leaf_idx_after_claim);
            errdefer {
                dst_yield.yield_point(.leaf_idx_abort_claim);
                st_rel(u64, &sl.meta, slot_empty);
            }
            const lid = try ctx.append(gpa, pool, vid, fp, shard_id);
            dst_yield.yield_point(.leaf_idx_before_publish);
            st_rel(u64, &sl.meta, encode_slot(lid, fp.hi));
            self.bump_local_ins(local_ins);
            return lid;
        }
    }
    pub fn get_or_insert(
        self: *ShardedLeafIndex,
        gpa: std.mem.Allocator,
        pool: *ValuePool,
        vid: ValueId,
        fp: Fp128,
        shard_id: u6,
        wcount: u32,
        local_ins: *u32,
        ctx: anytype,
    ) (PackError || error{IndexFull})!LeafId {
        assert(self.buckets.len > 0);
        assert(wcount >= 1);
        assert(!fp.is_zero());
        const limit: usize = self.max_load();
        const guard: usize = @as(usize, wcount) * (atomic_batch_sz + 1);
        var b: usize = @intCast(fp.lo & self.mask);
        var step: usize = 0;
        while (true) {
            const bkt = &self.buckets[b];
            inline for (0..bucket_ways) |lane| {
                if (try self.probe_or_claim_lane(
                    &bkt.slots[lane],
                    gpa,
                    pool,
                    vid,
                    fp,
                    shard_id,
                    limit,
                    guard,
                    local_ins,
                    ctx,
                )) |lid| return lid;
            }
            step += 1;
            if (step > self.mask) return error.IndexFull;
            b = (b + step) & self.mask;
        }
    }
};

/// Container attached lazily to `PackedLeafPool` only on parallel non-`packed_sym` runs.
pub const ShardedLeafPool = struct {
    shards: [max_leaf_shards]LeafShard align(64) = @splat(.{}),
    promoted_lens: [max_leaf_shards]u32 = @splat(0),
    total_rss_bytes: std.atomic.Value(usize) = .init(0),
    index: ShardedLeafIndex = .{},
    base_indexed: u32 = 0,

    pub fn create(gpa: std.mem.Allocator) error{OutOfMemory}!*ShardedLeafPool {
        const p = try gpa.create(ShardedLeafPool);
        p.* = .{};
        return p;
    }
    pub fn deinit(self: *ShardedLeafPool, gpa: std.mem.Allocator) void {
        for (&self.shards) |*s| s.deinit(gpa);
        self.index.deinit(gpa);
        gpa.destroy(self);
    }
    pub fn total_shard_leaves(self: *const ShardedLeafPool) u64 {
        var total: u64 = 0;
        for (&self.shards) |*s| total += ld_acq(u32, &s.len);
        return total;
    }
    /// Read-only lookup. A concurrent unpublished bucket is a conservative miss.
    pub fn lookup_existing(
        self: *const ShardedLeafPool,
        leaves: anytype,
        pool: *ValuePool,
        vid: ValueId,
        vfp: Fp128,
    ) value.Error!?LeafId {
        assert(vid != none);
        assert(!vfp.is_zero());
        if (self.index.buckets.len == 0) return null;
        const want_tag = fp_tag(vfp.hi);
        var b: usize = @intCast(vfp.lo & self.index.mask);
        var step: usize = 0;
        while (true) {
            const bkt = &self.index.buckets[b];
            inline for (0..bucket_ways) |lane| {
                const cur = ld_acq(u64, &bkt.slots[lane].meta);
                if (cur == slot_claiming or cur == slot_empty) return null;
                if (slot_tag(cur) == want_tag) {
                    const lid: LeafId = slot_id(cur);
                    if (leaves.fp_of(lid).eql(vfp) and try leaves.value_eq_any(pool, vid, lid)) {
                        return lid;
                    }
                }
            }
            step += 1;
            if (step > self.index.mask) return null;
            b = (b + step) & self.index.mask;
        }
    }
    pub fn rebuild_index(
        self: *ShardedLeafPool,
        gpa: std.mem.Allocator,
        base_fps: []const Fp128,
        min_cap: u64,
    ) error{OutOfMemory}!void {
        assert(base_fps.len <= pr_types.max_global_leaves);
        const cap = try cap_for_min_keys(min_cap, 256);
        assert(std.math.isPowerOfTwo(cap));
        var next = try ShardedLeafIndex.alloc_buckets(cap, gpa);
        errdefer next.deinit(gpa);
        for (base_fps, 0..) |fp, lid| next.place_empty(fp, @intCast(lid));
        for (&self.shards, 0..) |*s, sid| {
            const n = ld_acq(u32, &s.len);
            for (0..n) |i| {
                const e = s.get_acq(@intCast(i));
                next.place_empty(e.fp, pr_types.make_shard_leaf(@intCast(sid), @intCast(i)));
            }
        }
        self.index.discard_old_chunked(gpa);
        self.index = next;
        self.index.atomic_size.store(self.index.size, .monotonic);
        dst_yield.record_u32(&self.index.atomic_size.raw, self.index.size);
        self.base_indexed = @intCast(base_fps.len);
    }
    pub fn has_unpromoted(self: *const ShardedLeafPool) bool {
        for (&self.shards) |*s| {
            if (ld_acq(bool, &s.has_unpromoted)) return true;
        }
        return false;
    }
    pub fn promote_new(
        self: *ShardedLeafPool,
        gpa: std.mem.Allocator,
        master_pool: *ValuePool,
    ) value.Error!void {
        assert(master_pool.shared_perm == null);
        for (&self.shards, 0..) |*s, sid| {
            if (!ld_acq(bool, &s.has_unpromoted)) continue;
            const n = ld_acq(u32, &s.len);
            var i: u32 = self.promoted_lens[sid];
            while (i < n) : (i += 1) {
                const e = s.get_var_acq(@intCast(i));
                if (ld_acq(ValueId, &e.val_id) == none) {
                    const p = try promote_shard_node(gpa, master_pool, &s.nodes, e.node_root, e.fp);
                    st_rel(ValueId, &e.val_id, p);
                    e.node_root = node_none;
                }
                self.promoted_lens[sid] = i + 1;
            }
            st_rel(bool, &s.has_unpromoted, false);
            s.nodes.reset_free(gpa, &self.total_rss_bytes);
        }
    }
};
