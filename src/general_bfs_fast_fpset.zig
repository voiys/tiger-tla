//! Single-cache-line 4-way 128-bit fingerprint set (serial + lock-free parallel) and mixers.
//!
//! Main table stores `fp.lo >= 2` with 2-sentinel 64-bit-only release/acquire publishing:
//! `0 = empty`, `1 = claiming`, `lo >= 2 = published`. Keys with `fp.lo <= 1` live in a
//! lock-free lossless special table (`tag`: `0 = empty`, `1 = claiming`, `2 = lo=0`, `3 = lo=1`).
const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const dst_yield = @import("dst_yield.zig");
const fpset = @import("general_bfs_fpset.zig");
const plan = @import("plan.zig");
const value = @import("value.zig");

const BfsError = fpset.BfsError;
const can_mmap = builtin.target.os.tag == .linux or builtin.target.os.tag == .macos;
pub const can_atomic64 =
    builtin.target.cpu.arch != .wasm32 and builtin.target.os.tag != .freestanding;

pub const slot_empty: u64 = 0;
pub const slot_claiming: u64 = 1;
pub const special_init_cap: usize = 16;
pub const atomic_batch_sz: u32 = 128;
const rehash_pol = plan.RehashPolicy.for_preset(.fast_fp);
pub const rehash_chunk_bytes: usize = @intCast(rehash_pol.chunk_bytes);
pub const rehash_dontneed_min_bytes: usize = @intCast(rehash_pol.dontneed_min_bytes);
const hugepage_min_bytes: usize = plan.AotThresholds.hugepage_min_bytes;

pub const AtomicLookupResult = enum(u8) { hit, miss };
pub const AtomicInsertResult = enum(u8) { inserted, hit, table_full };

pub const SpecialSlot = struct {
    tag: std.atomic.Value(u64) = .init(slot_empty),
    hi: u64 = 0,
};

pub const FastFpBucket = struct {
    fps: [4]value.Fp128 align(64) = @splat(value.Fp128.zero),
};

comptime {
    assert(@sizeOf(FastFpBucket) == 64);
    assert(@alignOf(FastFpBucket) == 64);
    assert(@sizeOf(SpecialSlot) == 16);
}

inline fn load_u64_acq(ptr: *const u64) u64 {
    return if (comptime can_atomic64) @atomicLoad(u64, ptr, .acquire) else ptr.*;
}

inline fn load_u64_mono(ptr: *const u64) u64 {
    return if (comptime can_atomic64) @atomicLoad(u64, ptr, .monotonic) else ptr.*;
}

inline fn store_u64_mono(ptr: *u64, val: u64) void {
    if (comptime can_atomic64) {
        @atomicStore(u64, ptr, val, .monotonic);
    } else {
        ptr.* = val;
    }
}

inline fn store_u64_rel(ptr: *u64, val: u64) void {
    if (comptime can_atomic64) {
        @atomicStore(u64, ptr, val, .release);
    } else {
        ptr.* = val;
    }
}

inline fn cas_claim_u64(ptr: *u64) bool {
    if (comptime !can_atomic64) {
        if (ptr.* != slot_empty) return false;
        ptr.* = slot_claiming;
        return true;
    }
    return @cmpxchgStrong(u64, ptr, slot_empty, slot_claiming, .acq_rel, .acquire) == null;
}

inline fn wait_past_claiming(ptr: *const u64, initial: u64) u64 {
    var cur = initial;
    while (cur == slot_claiming) {
        std.atomic.spinLoopHint();
        dst_yield.yield_point(.fast_fps_spin_claiming);
        cur = load_u64_acq(ptr);
    }
    return cur;
}

/// Single-cache-line 4-way open-addressing 128-bit fingerprint set for `1w` and `Nw` packed BFS.
/// Uses 64-bit atomics only (no 128-bit CAS, no mutexes, no `ast.zig` import).
pub const FastFpSet128 = struct {
    buckets: []align(64) FastFpBucket = &.{},
    mask: usize = 0,
    size: u32 = 0,
    mmap_len: usize = 0,
    special: []SpecialSlot = &.{},
    special_size: u32 = 0,
    table_grows: u32 = 0,
    _pad_atomic: [std.atomic.cache_line]u8 = undefined,
    atomic_size: std.atomic.Value(u32) = .init(0),
    _pad_atomic_tail: [std.atomic.cache_line]u8 = undefined,

    pub fn init(gpa: std.mem.Allocator, cap: u64) BfsError!FastFpSet128 {
        assert(std.math.isPowerOfTwo(cap));
        assert(cap >= 16);
        const special = try gpa.alloc(SpecialSlot, special_init_cap);
        errdefer gpa.free(special);
        @memset(special, .{});
        var out = try alloc_buckets(gpa, cap);
        out.special = special;
        return out;
    }

    fn alloc_buckets(gpa: std.mem.Allocator, cap: u64) BfsError!FastFpSet128 {
        assert(std.math.isPowerOfTwo(cap));
        assert(cap >= 16);
        const nb_u64 = cap / 4;
        if (nb_u64 > std.math.maxInt(u32) / 4 or
            nb_u64 > std.math.maxInt(usize) / @sizeOf(FastFpBucket))
        {
            return error.OutOfMemory;
        }
        const nb: usize = @intCast(nb_u64);
        assert(nb >= 4);
        assert(@as(u64, nb) * 4 == cap);
        const bytes = nb * @sizeOf(FastFpBucket);
        if (comptime can_mmap) {
            if (bytes >= 65536) {
                const mem = std.posix.mmap(
                    null,
                    bytes,
                    .{ .READ = true, .WRITE = true },
                    .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
                    -1,
                    0,
                ) catch return error.OutOfMemory;
                if (comptime builtin.target.os.tag == .linux) {
                    if (bytes >= hugepage_min_bytes) {
                        std.posix.madvise(mem.ptr, mem.len, std.posix.MADV.HUGEPAGE) catch {};
                    }
                }
                const ptr: [*]align(64) FastFpBucket = @ptrCast(@alignCast(mem.ptr));
                return .{ .buckets = ptr[0..nb], .mask = nb - 1, .mmap_len = mem.len };
            }
        }
        const buckets = try gpa.alignedAlloc(FastFpBucket, .@"64", nb);
        @memset(buckets, .{});
        return .{ .buckets = buckets, .mask = nb - 1, .mmap_len = 0 };
    }

    fn free_buckets(self: *FastFpSet128, gpa: std.mem.Allocator) void {
        assert(self.buckets.len == 0 or self.buckets.len == self.mask + 1);
        assert(self.size <= self.buckets.len * 4);
        if (self.buckets.len == 0) return;
        if (comptime can_mmap) {
            if (self.mmap_len > 0) {
                const raw: []align(std.heap.page_size_min) u8 =
                    @alignCast(std.mem.sliceAsBytes(self.buckets)[0..self.mmap_len]);
                std.posix.munmap(raw);
                return;
            }
        }
        gpa.free(self.buckets);
    }

    pub fn deinit(self: *FastFpSet128, gpa: std.mem.Allocator) void {
        assert(self.buckets.len == 0 or self.buckets.len == self.mask + 1);
        assert(self.special_size <= self.special.len);
        self.free_buckets(gpa);
        if (self.special.len > 0) gpa.free(self.special);
        self.* = .{};
    }

    pub inline fn max_load(self: *const FastFpSet128) u32 {
        assert(self.buckets.len > 0);
        assert(self.buckets.len == self.mask + 1);
        assert(self.buckets.len <= std.math.maxInt(u32) / 4);
        assert(self.size <= self.buckets.len * 4);
        return @intCast(self.buckets.len * 3);
    }

    pub inline fn count(self: *const FastFpSet128) u32 {
        assert(self.buckets.len == 0 or self.buckets.len == self.mask + 1);
        assert(self.special_size <= self.special.len);
        return self.size + self.special_size;
    }

    pub fn clear(self: *FastFpSet128) void {
        assert(self.buckets.len == 0 or self.buckets.len == self.mask + 1);
        assert(self.special_size <= self.special.len);
        if (self.buckets.len > 0) @memset(self.buckets, .{});
        if (self.special.len > 0) @memset(self.special, .{});
        self.size = 0;
        self.special_size = 0;
        self.atomic_size.store(0, .monotonic);
        assert(self.count() == 0);
    }

    pub inline fn contains(self: *const FastFpSet128, fp: value.Fp128) bool {
        assert(self.buckets.len == 0 or self.buckets.len == self.mask + 1);
        assert(self.special_size <= self.special.len);
        if (fp.lo <= 1) return self.contains_special(fp);
        if (self.buckets.len == 0) return false;
        var b: usize = @intCast(fp.lo & self.mask);
        var step: usize = 0;
        while (true) {
            const bkt = &self.buckets[b];
            inline for (0..4) |lane| {
                const e = bkt.fps[lane];
                if (e.lo == fp.lo and e.hi == fp.hi) return true;
                if (e.lo == slot_empty) return false;
            }
            step += 1;
            assert(step <= self.mask);
            b = (b + step) & self.mask;
        }
    }

    fn contains_special(self: *const FastFpSet128, fp: value.Fp128) bool {
        assert(fp.lo <= 1);
        const want_tag: u64 = fp.lo + 2;
        for (self.special) |*sl| {
            const t = sl.tag.raw;
            assert(t != slot_claiming);
            if (t == want_tag and sl.hi == fp.hi) return true;
        }
        return false;
    }

    pub inline fn prefetch(self: *const FastFpSet128, fp: value.Fp128) void {
        assert(self.buckets.len == 0 or self.buckets.len == self.mask + 1);
        if (fp.lo <= 1 or self.buckets.len == 0) return;
        const b: usize = @intCast(fp.lo & self.mask);
        @prefetch(&self.buckets[b], .{ .rw = .read, .locality = 3 });
    }

    /// Inserts `fp`. Returns `true` if already present, `false` if newly inserted.
    pub inline fn put(self: *FastFpSet128, gpa: std.mem.Allocator, fp: value.Fp128) BfsError!bool {
        assert(self.buckets.len == 0 or self.buckets.len == self.mask + 1);
        assert(self.size <= self.buckets.len * 4);
        if (fp.lo <= 1) return self.put_special(gpa, fp);
        if (self.buckets.len == 0) try self.ensureTotalCapacity(gpa, 16);
        assert(self.buckets.len > 0);
        assert(self.size < self.buckets.len * 4);
        const limit = self.max_load();
        var b: usize = @intCast(fp.lo & self.mask);
        var step: usize = 0;
        while (true) {
            const bkt = &self.buckets[b];
            inline for (0..4) |lane| {
                const e = bkt.fps[lane];
                if (e.lo == fp.lo and e.hi == fp.hi) return true;
                if (e.lo == slot_empty) {
                    if (self.size >= limit) {
                        try self.grow(gpa);
                        self.place_empty(fp);
                    } else {
                        bkt.fps[lane] = fp;
                        self.size += 1;
                    }
                    return false;
                }
            }
            step += 1;
            assert(step <= self.mask);
            b = (b + step) & self.mask;
        }
    }

    fn put_special(self: *FastFpSet128, gpa: std.mem.Allocator, fp: value.Fp128) BfsError!bool {
        assert(fp.lo <= 1);
        const want_tag: u64 = fp.lo + 2;
        if (self.special.len == 0) try self.grow_special(gpa);
        var empty_idx: ?usize = null;
        for (self.special, 0..) |*sl, idx| {
            const t = sl.tag.raw;
            assert(t != slot_claiming);
            if (t == want_tag and sl.hi == fp.hi) return true;
            if (t == slot_empty and empty_idx == null) empty_idx = idx;
        }
        const dst = empty_idx orelse blk: {
            const old_len = self.special.len;
            try self.grow_special(gpa);
            break :blk old_len;
        };
        assert(self.special[dst].tag.raw == slot_empty);
        self.special[dst].hi = fp.hi;
        self.special[dst].tag.raw = want_tag;
        self.special_size += 1;
        return false;
    }

    pub fn grow_special(self: *FastFpSet128, gpa: std.mem.Allocator) BfsError!void {
        assert(self.special_size <= self.special.len);
        const new_cap = if (self.special.len == 0) special_init_cap else self.special.len * 2;
        const next = try gpa.alloc(SpecialSlot, new_cap);
        @memset(next, .{});
        var dst: usize = 0;
        for (self.special) |*sl| {
            const t = sl.tag.raw;
            assert(t != slot_claiming);
            if (t >= 2) {
                next[dst] = .{ .tag = .init(t), .hi = sl.hi };
                dst += 1;
            }
        }
        assert(dst == self.special_size);
        if (self.special.len > 0) gpa.free(self.special);
        self.special = next;
    }

    /// Inserts `fp`. Returns `true` if newly inserted, `false` if already present.
    pub inline fn insert(
        self: *FastFpSet128,
        gpa: std.mem.Allocator,
        fp: value.Fp128,
    ) BfsError!bool {
        assert(self.buckets.len == 0 or self.buckets.len == self.mask + 1);
        assert(self.size <= self.buckets.len * 4);
        return !(try self.put(gpa, fp));
    }

    pub fn place_empty(self: *FastFpSet128, fp: value.Fp128) void {
        assert(self.buckets.len == 0 or self.buckets.len == self.mask + 1);
        assert(self.size <= self.buckets.len * 4);
        if (fp.lo <= 1) {
            assert(self.special_size < self.special.len);
            const want_tag: u64 = fp.lo + 2;
            for (self.special) |*sl| {
                if (sl.tag.raw == slot_empty) {
                    sl.hi = fp.hi;
                    sl.tag.raw = want_tag;
                    self.special_size += 1;
                    return;
                }
            }
            unreachable;
        }
        assert(self.buckets.len > 0);
        assert(self.size < self.buckets.len * 4);
        var b: usize = @intCast(fp.lo & self.mask);
        var step: usize = 0;
        while (true) {
            const bkt = &self.buckets[b];
            inline for (0..4) |lane| {
                if (bkt.fps[lane].lo == slot_empty) {
                    bkt.fps[lane] = fp;
                    self.size += 1;
                    return;
                }
            }
            step += 1;
            assert(step <= self.mask);
            b = (b + step) & self.mask;
        }
    }

    /// Scatter only. Winners have disjoint keys and reserved capacity. No worker
    /// reads a high word until the join, so a single CAS can claim the low word.
    pub inline fn place_winner(self: *FastFpSet128, fp: value.Fp128) void {
        if (comptime !can_atomic64) unreachable;
        assert(fp.lo > slot_claiming);
        assert(self.size <= self.max_load());
        var b: usize = @intCast(fp.lo & self.mask);
        for (1..self.buckets.len + 1) |step| {
            const bucket = &self.buckets[b];
            inline for (&bucket.fps) |*lane| {
                if (load_u64_mono(&lane.lo) == slot_empty and
                    @cmpxchgStrong(u64, &lane.lo, slot_empty, fp.lo, .acq_rel, .acquire) == null)
                {
                    lane.hi = fp.hi;
                    return;
                }
            }
            b = (b + step) & self.mask;
        }
        unreachable;
    }

    pub fn atomic_lookup(self: *const FastFpSet128, fp: value.Fp128) AtomicLookupResult {
        assert(self.buckets.len == 0 or self.buckets.len == self.mask + 1);
        if (fp.lo <= 1) return self.atomic_lookup_special(fp);
        if (self.buckets.len == 0) return .miss;
        var b: usize = @intCast(fp.lo & self.mask);
        var step: usize = 0;
        while (true) {
            const bkt = &self.buckets[b];
            inline for (0..4) |lane| {
                const cur_lo = wait_past_claiming(
                    &bkt.fps[lane].lo,
                    load_u64_acq(&bkt.fps[lane].lo),
                );
                if (cur_lo == fp.lo and load_u64_mono(&bkt.fps[lane].hi) == fp.hi) return .hit;
                if (cur_lo == slot_empty) return .miss;
            }
            step += 1;
            if (step > self.mask) return .miss;
            b = (b + step) & self.mask;
        }
    }

    fn atomic_lookup_special(self: *const FastFpSet128, fp: value.Fp128) AtomicLookupResult {
        assert(fp.lo <= 1);
        const want_tag: u64 = fp.lo + 2;
        for (self.special) |*sl| {
            const cur_tag = wait_past_claiming(&sl.tag.raw, load_u64_acq(&sl.tag.raw));
            if (cur_tag == want_tag and load_u64_mono(&sl.hi) == fp.hi) return .hit;
            if (cur_tag == slot_empty) return .miss;
        }
        return .miss;
    }

    pub fn prepare_atomic(
        self: *FastFpSet128,
        gpa: std.mem.Allocator,
        batch_len: u32,
        wcount: u32,
    ) BfsError!void {
        assert(self.buckets.len == 0 or self.buckets.len == self.mask + 1);
        assert(wcount >= 1);
        while (self.special.len < special_init_cap or self.special_size >= self.special.len) {
            try self.grow_special(gpa);
        }
        const guard: usize = @as(usize, wcount) * (atomic_batch_sz + 1);
        const headroom: usize = @min(@as(usize, batch_len) / 4, 8192) + guard;
        const min_load: u64 = @max(@as(u64, guard) * 2 + 1, @as(u64, self.size) + headroom + 1);
        if (self.buckets.len == 0) {
            try self.ensureTotalCapacity(gpa, min_load);
        } else {
            while (self.max_load() <= guard * 2 or
                @as(usize, self.size) + headroom >= self.max_load())
            {
                try self.grow(gpa);
            }
        }
        self.atomic_size.store(self.size, .monotonic);
        dst_yield.record_u32(&self.atomic_size.raw, self.size);
    }

    pub fn finish_parallel(self: *FastFpSet128) void {
        assert(self.buckets.len == 0 or self.buckets.len == self.mask + 1);
        self.size = self.atomic_size.load(.acquire);
        assert(self.size <= self.buckets.len * 4);
        var sc: u32 = 0;
        for (self.special) |*sl| {
            const t = load_u64_acq(&sl.tag.raw);
            assert(t != slot_claiming);
            if (t >= 2) sc += 1;
        }
        self.special_size = sc;
        assert(self.special_size <= self.special.len);
    }

    pub fn atomic_insert(
        self: *FastFpSet128,
        fp: value.Fp128,
        wcount: u32,
        local_ins: *u32,
    ) AtomicInsertResult {
        assert(self.buckets.len == 0 or self.buckets.len == self.mask + 1);
        assert(wcount >= 1);
        if (fp.lo <= 1) return self.atomic_insert_special(fp);
        if (self.buckets.len == 0) return .table_full;
        const limit: usize = self.max_load();
        const guard: usize = @as(usize, wcount) * (atomic_batch_sz + 1);
        var b: usize = @intCast(fp.lo & self.mask);
        var step: usize = 0;
        while (true) {
            if (self.atomic_insert_bucket(&self.buckets[b], fp, limit, guard, local_ins)) |res| {
                return res;
            }
            step += 1;
            if (step > self.mask) return .table_full;
            b = (b + step) & self.mask;
        }
    }

    fn atomic_insert_bucket(
        self: *FastFpSet128,
        bkt: *FastFpBucket,
        fp: value.Fp128,
        limit: usize,
        guard: usize,
        local_ins: *u32,
    ) ?AtomicInsertResult {
        assert(fp.lo >= 2);
        inline for (0..4) |lane| {
            const lo_ptr = &bkt.fps[lane].lo;
            const hi_ptr = &bkt.fps[lane].hi;
            var cur_lo = wait_past_claiming(lo_ptr, load_u64_acq(lo_ptr));
            if (cur_lo == fp.lo and load_u64_mono(hi_ptr) == fp.hi) return .hit;
            if (cur_lo == slot_empty) {
                const seen_sz = dst_yield.maybe_stale_u32_ordered(
                    .fast_fps_cap_guard,
                    &self.atomic_size.raw,
                    self.atomic_size.load(.monotonic),
                    .non_decreasing,
                );
                if (limit <= guard or @as(usize, seen_sz) >= limit - guard) return .table_full;
                if (cas_claim_u64(lo_ptr)) {
                    dst_yield.yield_point(.fast_fps_after_claim_lo);
                    store_u64_mono(hi_ptr, fp.hi);
                    dst_yield.yield_point(.fast_fps_before_publish_lo);
                    store_u64_rel(lo_ptr, fp.lo);
                    self.bump_local_ins(local_ins);
                    return .inserted;
                }
                cur_lo = wait_past_claiming(lo_ptr, load_u64_acq(lo_ptr));
                if (cur_lo == fp.lo and load_u64_mono(hi_ptr) == fp.hi) return .hit;
            }
        }
        return null;
    }

    fn bump_local_ins(self: *FastFpSet128, local_ins: *u32) void {
        local_ins.* += 1;
        if (local_ins.* >= atomic_batch_sz) {
            dst_yield.yield_point(.fast_fps_before_batch_flush);
            const batch = local_ins.*;
            const old_sz = self.atomic_size.fetchAdd(batch, .monotonic);
            dst_yield.record_u32(&self.atomic_size.raw, old_sz +% batch);
            local_ins.* = 0;
        }
    }

    fn atomic_insert_special(self: *FastFpSet128, fp: value.Fp128) AtomicInsertResult {
        assert(fp.lo <= 1);
        const want_tag: u64 = fp.lo + 2;
        for (self.special) |*sl| {
            var cur = wait_past_claiming(&sl.tag.raw, load_u64_acq(&sl.tag.raw));
            if (cur == want_tag and load_u64_mono(&sl.hi) == fp.hi) return .hit;
            if (cur == slot_empty) {
                if (cas_claim_u64(&sl.tag.raw)) {
                    dst_yield.yield_point(.fast_fps_after_claim_lo);
                    store_u64_mono(&sl.hi, fp.hi);
                    dst_yield.yield_point(.fast_fps_before_publish_lo);
                    store_u64_rel(&sl.tag.raw, want_tag);
                    return .inserted;
                }
                cur = wait_past_claiming(&sl.tag.raw, load_u64_acq(&sl.tag.raw));
                if (cur == want_tag and load_u64_mono(&sl.hi) == fp.hi) return .hit;
            }
        }
        return .table_full;
    }

    fn rehash_chunked(self: *const FastFpSet128, next: *FastFpSet128, old_bytes: usize) void {
        assert(old_bytes >= rehash_dontneed_min_bytes);
        assert(old_bytes % rehash_chunk_bytes == 0);
        const chunk_buckets = rehash_chunk_bytes / @sizeOf(FastFpBucket);
        var off: usize = 0;
        while (off < self.buckets.len) : (off += chunk_buckets) {
            const end = @min(self.buckets.len, off + chunk_buckets);
            for (self.buckets[off..end]) |*bkt| {
                for (bkt.fps) |e| {
                    assert(e.lo != slot_claiming);
                    if (e.lo >= 2) next.place_empty(e);
                }
            }
            if (comptime builtin.target.os.tag == .linux) {
                const base: [*]u8 = @ptrCast(self.buckets.ptr);
                const ptr: [*]align(std.heap.page_size_min) u8 = @alignCast(
                    base + off * @sizeOf(FastFpBucket),
                );
                _ = std.os.linux.madvise(ptr, rehash_chunk_bytes, std.os.linux.MADV.DONTNEED);
            }
        }
    }

    fn rehash_to(self: *FastFpSet128, gpa: std.mem.Allocator, new_cap: u64) BfsError!void {
        assert(std.math.isPowerOfTwo(new_cap));
        assert(new_cap >= 16);
        assert(self.size < new_cap);
        var next = try alloc_buckets(gpa, new_cap);
        errdefer next.free_buckets(gpa);
        const old_bytes = self.buckets.len * @sizeOf(FastFpBucket);
        if (self.mmap_len > 0 and old_bytes >= rehash_dontneed_min_bytes) {
            self.rehash_chunked(&next, old_bytes);
        } else {
            for (self.buckets) |*bkt| {
                for (bkt.fps) |e| {
                    assert(e.lo != slot_claiming);
                    if (e.lo >= 2) next.place_empty(e);
                }
            }
        }
        assert(next.size == self.size);
        next.special = self.special;
        next.special_size = self.special_size;
        next.table_grows = self.table_grows;
        self.free_buckets(gpa);
        self.* = next;
    }

    pub fn byte_len(self: *const FastFpSet128) u64 {
        assert(self.buckets.len == 0 or self.buckets.len == self.mask + 1);
        assert(self.special.len == 0 or self.special_size <= self.special.len);
        const b_bytes: u64 = @as(u64, self.buckets.len) * @sizeOf(FastFpBucket);
        const s_bytes: u64 = @as(u64, self.special.len) * @sizeOf(SpecialSlot);
        return b_bytes + s_bytes;
    }

    pub fn ensureTotalCapacity(
        self: *FastFpSet128,
        gpa: std.mem.Allocator,
        min_keys: u64,
    ) BfsError!void {
        assert(self.buckets.len == 0 or self.buckets.len == self.mask + 1);
        assert(self.size <= self.buckets.len * 4);
        const target_entries = @max(min_keys, @as(u64, self.size) + 1);
        var cap: u64 = 16;
        while ((cap / 4) * 3 < target_entries) {
            if (cap > std.math.maxInt(u32) / 2) return error.OutOfMemory;
            cap *= 2;
        }
        if (self.buckets.len > 0 and self.max_load() >= target_entries) return;
        if (self.buckets.len == 0) {
            if (self.special.len == 0) try self.grow_special(gpa);
            var next = try alloc_buckets(gpa, cap);
            next.special = self.special;
            next.special_size = self.special_size;
            self.* = next;
            return;
        }
        try self.rehash_to(gpa, cap);
    }

    noinline fn grow(self: *FastFpSet128, gpa: std.mem.Allocator) BfsError!void {
        assert(self.buckets.len == self.mask + 1);
        assert(self.buckets.len >= 4);
        assert(self.size <= self.buckets.len * 4);
        const cur_cap: u64 = @as(u64, self.buckets.len) * 4;
        if (cur_cap > std.math.maxInt(u32) / 2) return error.OutOfMemory;
        try self.rehash_to(gpa, cur_cap * 2);
        self.table_grows += 1;
    }

    pub fn begin_parallel_rehash(
        self: *const FastFpSet128,
        gpa: std.mem.Allocator,
        min_keys: u64,
    ) BfsError!?FastFpSet128 {
        assert(self.buckets.len == 0 or self.buckets.len == self.mask + 1);
        assert(self.size <= self.buckets.len * 4);
        if (self.buckets.len == 0) return null;
        const target_entries = @max(min_keys, @as(u64, self.size) + 1);
        if (self.max_load() >= target_entries) return null;
        var cap: u64 = 16;
        while ((cap / 4) * 3 < target_entries) {
            if (cap > std.math.maxInt(u32) / 2) return error.OutOfMemory;
            cap *= 2;
        }
        return try alloc_buckets(gpa, cap);
    }

    pub fn discard_parallel_rehash(next: *FastFpSet128, gpa: std.mem.Allocator) void {
        assert(next.buckets.len == 0 or next.buckets.len == next.mask + 1);
        assert(next.special.len == 0);
        next.free_buckets(gpa);
        next.* = .{};
    }

    pub fn finish_parallel_rehash(
        self: *FastFpSet128,
        gpa: std.mem.Allocator,
        next: *FastFpSet128,
        moved: u32,
    ) void {
        assert(moved == self.size);
        assert(next.buckets.len > self.buckets.len);
        next.size = moved;
        next.special = self.special;
        next.special_size = self.special_size;
        next.table_grows = self.table_grows;
        self.free_buckets(gpa);
        self.* = next.*;
    }

    pub fn madvise_source_chunk(
        src: []const FastFpBucket,
        start: usize,
        count_b: usize,
    ) void {
        assert(start <= src.len);
        assert(start + count_b <= src.len);
        if (comptime builtin.target.os.tag == .linux) {
            const bytes = count_b * @sizeOf(FastFpBucket);
            const off_bytes = start * @sizeOf(FastFpBucket);
            if (bytes >= std.heap.page_size_min and (off_bytes % std.heap.page_size_min) == 0 and
                (bytes % std.heap.page_size_min) == 0)
            {
                const base: [*]const u8 = @ptrCast(src.ptr);
                const ptr: [*]align(std.heap.page_size_min) u8 = @alignCast(
                    @constCast(base + off_bytes),
                );
                _ = std.os.linux.madvise(ptr, bytes, std.os.linux.MADV.DONTNEED);
            }
        }
    }

    pub fn allocated_bytes(self: *const FastFpSet128) u64 {
        assert(self.buckets.len == 0 or self.buckets.len == self.mask + 1);
        assert(self.special_size <= self.special.len);
        return @as(u64, self.buckets.len) * @sizeOf(FastFpBucket) +
            @as(u64, self.special.len) * @sizeOf(SpecialSlot);
    }
};

inline fn mix64_core(
    x0: u64,
    comptime s1: u6,
    comptime mult_a: u64,
    comptime s2: u6,
    comptime mult_b: u64,
    comptime s3: u6,
) u64 {
    comptime {
        assert(mult_a & 1 == 1);
        assert(mult_b & 1 == 1);
    }
    var x = x0;
    x ^= x >> s1;
    x *%= mult_a;
    x ^= x >> s2;
    x *%= mult_b;
    return x ^ (x >> s3);
}

pub fn mix64(x0: u64) u64 {
    return mix64_core(x0, 30, 0xBF58_476D_1CE4_E5B9, 27, 0x94D0_49BB_1331_11EB, 31);
}

pub fn mix64_b(x0: u64) u64 {
    return mix64_core(x0, 32, 0xD6E8_FEB8_6659_FD93, 29, 0xA076_1D64_78BD_642F, 32);
}

pub fn var_term128(i: u32, vfp: value.Fp128) value.Fp128 {
    assert(i < std.math.maxInt(u32));
    assert(!vfp.is_zero());
    const idx: u64 = @as(u64, i) + 1;
    return .{
        .lo = mix64(vfp.lo ^ (idx *% 0x9E37_79B9_7F4A_7C15)),
        .hi = mix64_b(vfp.hi ^ (idx *% 0x517C_C1B7_2722_0A95)),
    };
}

pub inline fn fp128_to_u128(fp: value.Fp128) u128 {
    comptime assert(@sizeOf(value.Fp128) == @sizeOf(u128));
    comptime assert(@bitSizeOf(u64) * 2 == @bitSizeOf(u128));
    return (@as(u128, fp.hi) << 64) | @as(u128, fp.lo);
}

pub inline fn fp128_from_u128(v: u128) value.Fp128 {
    comptime assert(@sizeOf(value.Fp128) == @sizeOf(u128));
    comptime assert(@bitSizeOf(u64) * 2 == @bitSizeOf(u128));
    return .{ .lo = @truncate(v), .hi = @truncate(v >> 64) };
}

pub inline fn fp128_add(a: value.Fp128, b: value.Fp128) value.Fp128 {
    comptime assert(@sizeOf(value.Fp128) == 16);
    comptime assert(@bitSizeOf(u128) == 128);
    return fp128_from_u128(fp128_to_u128(a) +% fp128_to_u128(b));
}

pub inline fn fp128_delta(acc: value.Fp128, old_t: value.Fp128, new_t: value.Fp128) value.Fp128 {
    comptime assert(@sizeOf(value.Fp128) == 16);
    comptime assert(@bitSizeOf(u128) == 128);
    return fp128_from_u128(fp128_to_u128(acc) -% fp128_to_u128(old_t) +% fp128_to_u128(new_t));
}

pub fn mix128(acc: value.Fp128) value.Fp128 {
    const seed_a: u64 = 0x243F_6A88_85A3_08D3;
    const seed_b: u64 = 0x1319_8A2E_0370_7344;
    comptime {
        assert(seed_a != seed_b);
        assert(seed_a != 0);
        assert(seed_b != 0);
    }
    const a = mix64(acc.lo ^ seed_a);
    const b = mix64_b(acc.hi ^ seed_b);
    const u = a ^ std.math.rotl(u64, b, 29);
    const v = b ^ std.math.rotl(u64, u, 37);
    return .{ .lo = mix64(u), .hi = mix64_b(v) };
}
