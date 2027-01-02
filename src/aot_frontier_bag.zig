//! Zero-copy chunked frontier bags and epoch-recycled segment pool for `aot.Engine`.
//!
//! Each worker appends newly discovered states into a private fixed-capacity `Seg`
//! (`seg_cap = 32768` states, power of 2, `>= 2 * aot.max_fresh`). When a segment fills,
//! `roll_worker_out` seals it into that worker's disjoint `SegBag` and acquires a recycled
//! or newly allocated `Seg` without halting peer workers.
//!
//! Segments return to `free_segs` only at the single-threaded level barrier in `gather`,
//! so `acquire_seg` is a pop-only atomic fetch-add with zero ABA and zero mutexes.
//! Excess free segments above `free_pool_max_bytes` (4 MiB) are freed at the barrier.

const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const plan = @import("plan.zig");
const wasm_pool = @import("aot_wasm_pool.zig");

const Allocator = std.mem.Allocator;
const is_wasm_or_freestanding = builtin.target.cpu.arch == .wasm32 or
    builtin.target.os.tag == .freestanding;

/// Fixed power-of-two states per segment (`>= 2 * aot.max_fresh`, asserted in `aot.zig`).
pub const seg_cap: u32 = plan.AotThresholds.seg_cap;
/// Maximum retained free-pool bytes across levels before excess segments are freed.
pub const free_pool_max_bytes: usize =
    plan.for_target(if (is_wasm_or_freestanding) .wasm else .cpu).free_pool_max_bytes;

pub fn seg_bytes(lanes: usize) usize {
    assert(lanes >= 1);
    assert(lanes <= 8);
    return @as(usize, seg_cap) * lanes * @sizeOf(u64);
}

pub fn seg_bytes_mode(lanes: usize, compact_u32: bool) usize {
    assert(lanes >= 1);
    assert(lanes <= 8);
    assert(!compact_u32 or lanes == 1);
    return if (compact_u32) @as(usize, seg_cap) * @sizeOf(u32) else seg_bytes(lanes);
}

pub const Morsel = extern struct {
    seg_id: u32,
    lo: u32,
    hi: u32,
};

pub const Seg = struct {
    data: []u64,
    len: u32 = 0,
    next: ?*Seg = null,
};

/// Singly linked list of non-empty sealed `Seg`s with O(1) append and O(1) splice.
pub const SegBag = struct {
    head: ?*Seg = null,
    tail: ?*Seg = null,
    len: u64 = 0,
    seg_count: u32 = 0,

    pub fn is_empty(self: *const SegBag) bool {
        const empty = self.head == null;
        assert(empty == (self.tail == null and self.len == 0 and self.seg_count == 0));
        return empty;
    }

    pub fn append_seg(self: *SegBag, seg: *Seg) void {
        assert(seg.next == null);
        assert(seg.len > 0);
        assert(seg.len <= seg_cap);
        if (self.tail) |t| {
            t.next = seg;
        } else {
            self.head = seg;
        }
        self.tail = seg;
        self.len += seg.len;
        self.seg_count += 1;
    }

    /// Moves every segment of `other` onto the tail of `self` in O(1), emptying `other`.
    pub fn splice(self: *SegBag, other: *SegBag) void {
        if (other.is_empty()) return;
        assert(other.tail != null);
        if (self.tail) |t| {
            t.next = other.head;
        } else {
            self.head = other.head;
        }
        self.tail = other.tail;
        self.len += other.len;
        self.seg_count += other.seg_count;
        other.* = .{};
        assert(other.is_empty());
    }
};

pub fn seed_morsel(n: u64, active: usize) u64 {
    assert(n >= 1);
    assert(active >= 1);
    return std.math.clamp(n / (@as(u64, active) * 8), 256, 1024);
}

/// Epoch-recycled segment pool, per-worker output bags, and current-level morsel table.
pub const BagPool = struct {
    gpa: Allocator,
    lanes: usize,
    compact_u32: bool = false,
    active_segs: []?*Seg,
    out_bags: []SegBag,
    curr_bag: SegBag = .{},
    curr_segs: std.ArrayList(*Seg) = .empty,
    seg_ptrs: std.ArrayList([*]const u64) = .empty,
    morsels: std.ArrayList(Morsel) = .empty,
    next_morsels: std.ArrayList(Morsel) = .empty,
    free_segs: std.ArrayList(*Seg) = .empty,
    free_cursor: std.atomic.Value(usize) = .init(0),
    roll_oom: std.atomic.Value(u32) = .init(0),
    alloc_lock: std.atomic.Value(u8) = .init(0),

    pub fn init(gpa: Allocator, workers: usize, lanes: usize) error{OutOfMemory}!BagPool {
        return init_mode(gpa, workers, lanes, false);
    }

    pub fn init_mode(
        gpa: Allocator,
        workers: usize,
        lanes: usize,
        compact_u32: bool,
    ) error{OutOfMemory}!BagPool {
        assert(workers >= 1);
        assert(lanes >= 1);
        assert(lanes <= 8);
        assert(!compact_u32 or lanes == 1);
        const active = try gpa.alloc(?*Seg, workers);
        errdefer gpa.free(active);
        @memset(active, null);
        const bags = try gpa.alloc(SegBag, workers);
        errdefer gpa.free(bags);
        @memset(bags, .{});
        return .{
            .gpa = gpa,
            .lanes = lanes,
            .compact_u32 = compact_u32,
            .active_segs = active,
            .out_bags = bags,
        };
    }

    pub fn deinit(self: *BagPool) void {
        assert(self.active_segs.len == self.out_bags.len);
        assert(self.lanes >= 1);
        assert(self.lanes <= 8);
        const used = @min(self.free_cursor.load(.acquire), self.free_segs.items.len);
        for (self.free_segs.items[used..]) |seg| self.destroy_seg(seg);
        self.free_segs.deinit(self.gpa);
        self.free_bag(&self.curr_bag);
        self.curr_segs.deinit(self.gpa);
        self.seg_ptrs.deinit(self.gpa);
        self.morsels.deinit(self.gpa);
        self.next_morsels.deinit(self.gpa);
        for (self.active_segs) |seg_opt| {
            if (seg_opt) |seg| self.destroy_seg(seg);
        }
        for (self.out_bags) |*b| self.free_bag(b);
        self.gpa.free(self.active_segs);
        self.gpa.free(self.out_bags);
        self.* = undefined;
    }

    pub fn free_pool_bytes(self: *const BagPool) usize {
        assert(self.lanes >= 1);
        assert(self.lanes <= 8);
        const used = @min(self.free_cursor.load(.acquire), self.free_segs.items.len);
        return (self.free_segs.items.len - used) * seg_bytes_mode(self.lanes, self.compact_u32);
    }

    fn seg_word_cap(self: *const BagPool) usize {
        assert(self.lanes >= 1);
        assert(self.lanes <= 8);
        return if (self.compact_u32)
            @as(usize, seg_cap) / 2
        else
            @as(usize, seg_cap) * self.lanes;
    }

    fn alloc_seg(self: *BagPool) error{OutOfMemory}!*Seg {
        assert(self.lanes >= 1);
        assert(self.lanes <= 8);
        while (self.alloc_lock.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {
            std.atomic.spinLoopHint();
        }
        defer self.alloc_lock.store(0, .release);
        const seg = try self.gpa.create(Seg);
        errdefer self.gpa.destroy(seg);
        const data = if (comptime is_wasm_or_freestanding)
            try wasm_pool.alloc_uninit(self.gpa, self.seg_word_cap())
        else
            try self.gpa.alloc(u64, self.seg_word_cap());
        seg.* = .{ .data = data, .len = 0, .next = null };
        return seg;
    }

    fn destroy_seg(self: *BagPool, seg: *Seg) void {
        assert(seg.data.len == self.seg_word_cap());
        assert(self.lanes >= 1);
        if (comptime is_wasm_or_freestanding) {
            wasm_pool.free(self.gpa, seg.data);
        } else {
            self.gpa.free(seg.data);
        }
        self.gpa.destroy(seg);
    }

    fn free_bag(self: *BagPool, bag: *SegBag) void {
        assert(self.lanes >= 1);
        assert(self.lanes <= 8);
        var cur = bag.head;
        while (cur) |seg| {
            const next = seg.next;
            self.destroy_seg(seg);
            cur = next;
        }
        bag.* = .{};
        assert(bag.is_empty());
    }

    /// Pop-only lock-free acquisition from the current epoch's recycled segment pool.
    /// Zero ABA because segments are pushed exclusively at the `gather` barrier.
    fn acquire_seg(self: *BagPool) error{OutOfMemory}!*Seg {
        assert(self.lanes >= 1);
        assert(self.lanes <= 8);
        if (comptime is_wasm_or_freestanding) {
            const idx = self.free_cursor.load(.monotonic);
            if (idx < self.free_segs.items.len) {
                self.free_cursor.store(idx + 1, .monotonic);
                const seg = self.free_segs.items[idx];
                assert(seg.next == null);
                seg.len = 0;
                return seg;
            }
        } else if (self.free_cursor.load(.acquire) < self.free_segs.items.len) {
            const idx = self.free_cursor.fetchAdd(1, .acq_rel);
            if (idx < self.free_segs.items.len) {
                const seg = self.free_segs.items[idx];
                assert(seg.next == null);
                seg.len = 0;
                return seg;
            }
        }
        return self.alloc_seg();
    }

    /// Seals worker `wid`'s active segment (when non-empty) into `out_bags[wid]` and returns
    /// a fresh writable segment of `seg_cap` states. Reuses an empty active segment in place.
    pub fn roll_worker_out(self: *BagPool, wid: usize, out_len: u64) error{OutOfMemory}!*Seg {
        assert(wid < self.active_segs.len);
        assert(out_len <= seg_cap);
        if (self.active_segs[wid]) |seg| {
            if (out_len == 0) {
                seg.len = 0;
                return seg;
            }
            seg.len = @intCast(out_len);
            self.out_bags[wid].append_seg(seg);
            self.active_segs[wid] = null;
        } else {
            assert(out_len == 0);
        }
        const fresh = try self.acquire_seg();
        self.active_segs[wid] = fresh;
        assert(fresh.len == 0);
        return fresh;
    }

    /// Seals worker `wid`'s active segment at the level barrier. Returns `true` if sealed
    /// (caller clears `w.out`/`w.out_cap`/`w.out_len`), or `false` if kept empty for reuse.
    pub fn seal_worker(self: *BagPool, wid: usize, out_len: u64) bool {
        assert(wid < self.active_segs.len);
        assert(out_len <= seg_cap);
        const seg = self.active_segs[wid] orelse {
            assert(out_len == 0);
            return false;
        };
        if (out_len == 0) {
            seg.len = 0;
            return false;
        }
        seg.len = @intCast(out_len);
        self.out_bags[wid].append_seg(seg);
        self.active_segs[wid] = null;
        return true;
    }

    /// Barrier-only: compacts remaining free pool entries, returns `curr_bag` segments up to
    /// `free_pool_max_bytes` (freeing excess), and clears current-level indices/morsels.
    pub fn recycle_curr(self: *BagPool) void {
        self.recycle_curr_capped(free_pool_max_bytes);
    }

    pub fn recycle_curr_capped(self: *BagPool, cap_bytes: usize) void {
        assert(self.active_segs.len == self.out_bags.len);
        const used = @min(self.free_cursor.load(.acquire), self.free_segs.items.len);
        const rem = self.free_segs.items.len - used;
        if (used > 0 and rem > 0) {
            std.mem.copyForwards(*Seg, self.free_segs.items[0..rem], self.free_segs.items[used..]);
        }
        self.free_segs.items.len = rem;
        self.free_cursor.store(0, .release);
        const max_segs = cap_bytes / seg_bytes_mode(self.lanes, self.compact_u32);
        while (self.free_segs.items.len > max_segs) {
            self.destroy_seg(self.free_segs.pop().?);
        }
        var cur = self.curr_bag.head;
        while (cur) |seg| {
            const next = seg.next;
            seg.next = null;
            seg.len = 0;
            if (self.free_segs.items.len < max_segs) {
                self.free_segs.append(self.gpa, seg) catch self.destroy_seg(seg);
            } else {
                self.destroy_seg(seg);
            }
            cur = next;
        }
        self.curr_bag = .{};
        self.curr_segs.clearRetainingCapacity();
        self.seg_ptrs.clearRetainingCapacity();
        self.morsels.clearRetainingCapacity();
        assert(self.free_segs.items.len <= max_segs);
    }

    /// Splices all worker `out_bags` into `curr_bag` in O(workers) and indexes segment pointers.
    pub fn splice_out_bags(self: *BagPool) error{OutOfMemory}!u64 {
        assert(self.curr_bag.is_empty());
        assert(self.curr_segs.items.len == 0);
        for (self.out_bags) |*b| self.curr_bag.splice(b);
        const n_segs: usize = self.curr_bag.seg_count;
        if (n_segs == 0) return 0;
        try self.curr_segs.ensureTotalCapacity(self.gpa, n_segs);
        try self.seg_ptrs.ensureTotalCapacity(self.gpa, n_segs);
        var cur = self.curr_bag.head;
        while (cur) |seg| {
            assert(seg.len > 0);
            assert(seg.len <= seg_cap);
            self.curr_segs.appendAssumeCapacity(seg);
            self.seg_ptrs.appendAssumeCapacity(seg.data.ptr);
            cur = seg.next;
        }
        assert(self.curr_segs.items.len == n_segs);
        return self.curr_bag.len;
    }

    /// Slices `curr_segs` into morsels without copying state words.
    pub fn build_morsels(self: *BagPool, active: usize) error{OutOfMemory}!void {
        assert(active >= 1);
        assert(self.curr_segs.items.len == self.curr_bag.seg_count);
        self.morsels.clearRetainingCapacity();
        const total = self.curr_bag.len;
        if (total == 0) return;
        if (active == 1) {
            for (self.curr_segs.items, 0..) |seg, sid_usize| {
                try self.morsels.append(self.gpa, .{
                    .seg_id = @intCast(sid_usize),
                    .lo = 0,
                    .hi = seg.len,
                });
            }
            assert(self.morsels.items.len == self.curr_segs.items.len);
            return;
        }
        const chunk: u32 = @intCast(std.math.clamp(total / (@as(u64, active) * 8), 64, 2048));
        for (self.curr_segs.items, 0..) |seg, sid_usize| {
            const sid: u32 = @intCast(sid_usize);
            var lo: u32 = 0;
            while (lo < seg.len) {
                const hi: u32 = @min(lo + chunk, seg.len);
                try self.morsels.append(self.gpa, .{ .seg_id = sid, .lo = lo, .hi = hi });
                lo = hi;
            }
        }
        assert(self.morsels.items.len > 0);
    }

    pub fn out_len_total(self: *const BagPool) u64 {
        var total: u64 = 0;
        for (self.out_bags) |b| total += b.len;
        return total;
    }

    pub fn gather_bags(self: *BagPool, active: usize) error{OutOfMemory}![]const u64 {
        assert(active >= 1);
        const total = try self.splice_out_bags();
        if (total == 0) return &.{};
        try self.build_morsels(active);
        return self.first_front_slice();
    }

    /// Imports an external flat frontier slice (used by `aot_handoff` on its entry level).
    pub fn load_flat(self: *BagPool, flat: []const u64) error{OutOfMemory}!void {
        assert(flat.len > 0);
        assert(flat.len % self.lanes == 0);
        self.recycle_curr();
        const total_states: usize = flat.len / self.lanes;
        var at: usize = 0;
        while (at < total_states) {
            const take: u32 = @intCast(@min(@as(usize, seg_cap), total_states - at));
            const seg = try self.acquire_seg();
            errdefer self.destroy_seg(seg);
            if (self.compact_u32) {
                assert(self.lanes == 1);
                const dst32: [*]u32 = @ptrCast(seg.data.ptr);
                for (0..take) |j| {
                    assert((flat[at + j] >> 32) == 0);
                    dst32[j] = @truncate(flat[at + j]);
                }
            } else {
                const n_words: usize = @as(usize, take) * self.lanes;
                @memcpy(seg.data[0..n_words], flat[at * self.lanes ..][0..n_words]);
            }
            seg.len = take;
            try self.curr_segs.append(self.gpa, seg);
            errdefer _ = self.curr_segs.pop();
            try self.seg_ptrs.append(self.gpa, seg.data.ptr);
            self.curr_bag.append_seg(seg);
            at += take;
        }
        assert(self.curr_bag.len == total_states);
    }

    pub fn first_front_slice(self: *const BagPool) []const u64 {
        assert(self.curr_segs.items.len == self.curr_bag.seg_count);
        const head = self.curr_bag.head orelse return &.{};
        const words: usize = if (self.compact_u32)
            (@as(usize, head.len) + 1) / 2
        else
            @as(usize, head.len) * self.lanes;
        assert(words > 0);
        return head.data[0..words];
    }

    pub fn begin_leftovers(self: *BagPool) void {
        assert(self.curr_segs.items.len == self.curr_bag.seg_count);
        self.next_morsels.clearRetainingCapacity();
    }

    pub fn push_leftover(self: *BagPool, m: Morsel) error{OutOfMemory}!void {
        assert(m.seg_id < self.curr_segs.items.len);
        assert(m.lo < m.hi);
        assert(m.hi <= self.curr_segs.items[m.seg_id].len);
        try self.next_morsels.append(self.gpa, m);
    }

    /// Appends unclaimed morsels `[cursor..)` to `next_morsels`, swaps zero-copy, and returns
    /// the exact count of remaining states.
    pub fn finish_leftovers(self: *BagPool, cursor: u64) error{OutOfMemory}!u64 {
        const len: usize = self.morsels.items.len;
        const tail_lo: usize = @intCast(@min(cursor, @as(u64, len)));
        if (tail_lo < len) {
            try self.next_morsels.appendSlice(self.gpa, self.morsels.items[tail_lo..]);
        }
        std.mem.swap(std.ArrayList(Morsel), &self.morsels, &self.next_morsels);
        self.next_morsels.clearRetainingCapacity();
        var rem: u64 = 0;
        for (self.morsels.items) |m| rem += m.hi - m.lo;
        return rem;
    }
};

test "aot_frontier_bag: SegBag append, splice, recycle cap, and zero-copy morsels" {
    const t = std.testing;
    var pool = try BagPool.init(t.allocator, 2, 1);
    defer pool.deinit();

    const s0 = try pool.roll_worker_out(0, 0);
    s0.data[0] = 10;
    s0.data[1] = 20;
    const s1 = try pool.roll_worker_out(0, 2);
    try t.expect(s0 != s1);
    s1.data[0] = 30;
    try t.expect(pool.seal_worker(0, 1));
    const s2 = try pool.roll_worker_out(1, 0);
    s2.data[0] = 40;
    try t.expect(pool.seal_worker(1, 1));
    try t.expectEqual(@as(u64, 4), try pool.splice_out_bags());
    try t.expectEqual(@as(usize, 3), pool.curr_segs.items.len);
    try pool.build_morsels(2);
    try t.expectEqual(@as(usize, 3), pool.morsels.items.len);
    try t.expectEqual(@as(u64, 10), pool.first_front_slice()[0]);

    pool.begin_leftovers();
    try pool.push_leftover(.{ .seg_id = 0, .lo = 1, .hi = 2 });
    try t.expectEqual(@as(u64, 2), try pool.finish_leftovers(2));
    try t.expectEqual(@as(usize, 2), pool.morsels.items.len);
    try t.expectEqual(@as(u32, 0), pool.morsels.items[0].seg_id);
    try t.expectEqual(@as(u32, 1), pool.morsels.items[0].lo);
    try t.expectEqual(@as(u32, 2), pool.morsels.items[1].seg_id);

    pool.recycle_curr();
    try t.expectEqual(3 * seg_bytes(1), pool.free_pool_bytes());
    const reused = try pool.roll_worker_out(0, 0);
    try t.expect(reused == s0 or reused == s1 or reused == s2);
    try t.expectEqual(2 * seg_bytes(1), pool.free_pool_bytes());

    // Pressure drop from ok -> hard (cap=0) must destroy retained unconsumed free_segs.
    pool.recycle_curr_capped(0);
    try t.expectEqual(@as(usize, 0), pool.free_segs.items.len);
    try t.expectEqual(@as(usize, 0), pool.free_pool_bytes());
}

test "aot_frontier_bag: build_morsels uses whole segs at 1w and clamps 64..2048 at >1w" {
    const t = std.testing;
    var pool = try BagPool.init(t.allocator, 1, 1);
    defer pool.deinit();

    const s0 = try pool.roll_worker_out(0, 0);
    for (0..1000) |i| s0.data[i] = @intCast(i);
    try t.expect(pool.seal_worker(0, 1000));
    try t.expectEqual(@as(u64, 1000), try pool.splice_out_bags());

    try pool.build_morsels(1);
    try t.expectEqual(@as(usize, 1), pool.morsels.items.len);
    try t.expectEqual(@as(u32, 0), pool.morsels.items[0].lo);
    try t.expectEqual(@as(u32, 1000), pool.morsels.items[0].hi);

    // total=1000, active=4 -> 1000/32=31 -> clamped to 64 -> ceil(1000/64)=16 morsels.
    try pool.build_morsels(4);
    try t.expectEqual(@as(usize, 16), pool.morsels.items.len);
    try t.expectEqual(@as(u32, 64), pool.morsels.items[0].hi - pool.morsels.items[0].lo);

    pool.recycle_curr();
    const s1 = try pool.roll_worker_out(0, 0);
    for (0..seg_cap) |i| s1.data[i] = @intCast(i);
    try t.expect(pool.seal_worker(0, seg_cap));
    try t.expectEqual(@as(u64, seg_cap), try pool.splice_out_bags());
    // total=32768, active=2 -> 32768/16=2048 -> capped at 2048 -> 16 morsels.
    try pool.build_morsels(2);
    try t.expectEqual(@as(usize, seg_cap / 2048), pool.morsels.items.len);
    try t.expectEqual(@as(u32, 2048), pool.morsels.items[0].hi - pool.morsels.items[0].lo);
}
