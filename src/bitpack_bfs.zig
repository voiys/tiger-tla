const std = @import("std");
const builtin = @import("builtin");
const assert = std.debug.assert;
const ir = @import("bitpack_ir.zig");
const spin_barrier = @import("spin_barrier.zig");
const types = @import("types.zig");

const Bail = ir.Bail;
const ExpandError = Bail || Allocator.Error || error{ScatterFull};
const Allocator = std.mem.Allocator;
const invalid_id: u32 = types.invalid_id;
const is_wasm = builtin.target.cpu.arch == .wasm32;

pub const batch_capacity: u32 = 128;
pub const prefetch_distance: u32 = 16;
pub const direct_bits_max: u32 = 22;
pub const workers_max: u32 = 32;
const parallel_level_min_default: u32 = 512;
const parallel_spawn_min_default: u32 = 2048;
const parallel_direct_level_min: u32 = 2048;
const parallel_direct_spawn_min: u32 = 8192;
const barrier_spin_limit: u32 = 65536;
const worker_stack_size: usize = 1024 * 1024;
const state_capacity_max: u32 = 1 << 26;
const edge_capacity_max: u32 = 1 << 28;
const scatter_capacity_max: u32 = 1 << 20;
const uncommitted: u32 = invalid_id - 1;
const fib_multiplier: u64 = 0x9E3779B97F4A7C15;

pub const Options = struct {
    check: types.CheckOptions = .{},
    /// Zero uses the global limit. The table grows as reachable states are discovered.
    state_capacity: u32 = 0,
    /// Zero uses the global edge limit when recording a graph.
    edge_capacity: u32 = 0,
    scatter_capacity: u32 = 8192,
    /// Optional explicit frontier threshold override (0 uses adaptive work-aware defaults).
    parallel_frontier_min: u32 = 0,
    /// Return every reachable packed state in `Result.all_states` even without a graph
    /// (the `--cache` Stage 2 state-space snapshot).
    keep_states: bool = false,
};

pub const DirectBitSet = struct {
    buckets: []u64,
    domain_size: u32,

    pub fn init(gpa: Allocator, total_bits: u32) !DirectBitSet {
        if (total_bits > direct_bits_max) return error.Bail;
        assert(total_bits < 32);
        const domain_size = @as(u32, 1) << @intCast(total_bits);
        const buckets = try gpa.alloc(u64, (domain_size + 63) / 64);
        @memset(buckets, 0);
        assert(buckets.len > 0);
        return .{ .buckets = buckets, .domain_size = domain_size };
    }

    pub fn deinit(self: *DirectBitSet, gpa: Allocator) void {
        assert(self.domain_size > 0);
        assert(self.buckets.len == (self.domain_size + 63) / 64);
        gpa.free(self.buckets);
        self.* = undefined;
    }

    pub inline fn insert(self: *DirectBitSet, key: u32, parallel: bool) Bail!bool {
        if (key >= self.domain_size) return error.Bail;
        assert(key / 64 < self.buckets.len);
        const bucket = &self.buckets[key / 64];
        const bit = @as(u64, 1) << @as(u6, @truncate(key));
        assert(@popCount(bit) == 1);
        return visit_bucket(bucket, bit, parallel);
    }
};

inline fn spin_lock(lock: ?*std.atomic.Mutex) void {
    if (comptime !is_wasm) {
        if (lock) |mutex| {
            var spins: u32 = 0;
            while (!mutex.tryLock()) {
                if (spins < 1024) {
                    std.atomic.spinLoopHint();
                    spins += 1;
                } else {
                    std.Thread.yield() catch {};
                }
            }
        }
    }
}

inline fn spin_unlock(lock: ?*std.atomic.Mutex) void {
    if (comptime !is_wasm) {
        if (lock) |mutex| mutex.unlock();
    }
}

fn SlabPool(comptime T: type, comptime init_cap: u32, comptime max_cap: u32) type {
    return struct {
        const Pool = @This();
        const Node = struct { items: []T, next: ?*Node };
        head: ?*Node = null,
        used: u32 = 0,
        next_cap: u32 = init_cap,

        fn deinit(self: *Pool, gpa: Allocator) void {
            assert(self.next_cap >= init_cap and self.next_cap <= max_cap);
            var cur = self.head;
            while (cur) |node| {
                const next = node.next;
                gpa.free(node.items);
                gpa.destroy(node);
                cur = next;
            }
            self.* = .{};
        }

        inline fn take(self: *Pool, gpa: Allocator, lock: ?*std.atomic.Mutex) Allocator.Error!*T {
            assert(self.next_cap >= init_cap);
            if (self.head) |node| if (self.used < node.items.len) {
                const ptr = &node.items[self.used];
                self.used += 1;
                ptr.* = std.mem.zeroes(T);
                return ptr;
            };
            return self.refill(gpa, lock);
        }

        inline fn put_back(self: *Pool) void {
            assert(self.head != null and self.used > 0);
            self.used -= 1;
        }

        noinline fn refill(
            self: *Pool,
            gpa: Allocator,
            lock: ?*std.atomic.Mutex,
        ) Allocator.Error!*T {
            assert(self.next_cap >= init_cap and self.next_cap <= max_cap);
            const count = self.next_cap;
            const node, const items = blk: {
                spin_lock(lock);
                defer spin_unlock(lock);
                const n = try gpa.create(Node);
                errdefer gpa.destroy(n);
                break :blk .{ n, try gpa.alloc(T, count) };
            };
            items[0] = std.mem.zeroes(T);
            node.* = .{ .items = items, .next = self.head };
            self.head = node;
            self.used = 1;
            self.next_cap = @min(max_cap, count * 2);
            assert(self.used <= node.items.len);
            return &items[0];
        }
    };
}

// Lock-free slab-backed paged bitmap: per-worker bump pools + CAS install, zero deinit scan.
const PagedBitSet = struct {
    const page_bits = 13;
    const page_slots = 1 << page_bits;
    const group_bits = 8;
    const group_slots = 1 << group_bits;
    const Page = [page_slots / 64]u64;
    const Group = [group_slots]?*Page;
    const flat_bits_max = 28;
    const max_bits = 35;

    const PagePool = SlabPool(Page, 16, 256);
    const GroupPool = SlabPool(Group, 4, 64);

    const WorkerPools = struct {
        // Pad to a full 64-byte cache line so worker bump pointers never false-share.
        _align: [0]u8 align(64) = .{},
        pages: PagePool = .{},
        groups: GroupPool = .{},

        fn deinit(self: *WorkerPools, gpa: Allocator) void {
            assert(self.pages.next_cap >= 16);
            assert(self.groups.next_cap >= 4);
            self.pages.deinit(gpa);
            self.groups.deinit(gpa);
        }
    };

    pages: []?*Page = &.{},
    groups: []?*Group = &.{},
    pools: [workers_max]WorkerPools = @splat(.{}),

    fn init(gpa: Allocator, total_bits: u32) !PagedBitSet {
        assert(total_bits > direct_bits_max);
        assert(total_bits <= max_bits);
        if (total_bits <= flat_bits_max) {
            const pages = try gpa.alloc(?*Page, @as(u32, 1) << @intCast(total_bits - page_bits));
            @memset(pages, null);
            return .{ .pages = pages };
        }
        const groups = try gpa.alloc(
            ?*Group,
            @as(u32, 1) << @intCast(total_bits - page_bits - group_bits),
        );
        @memset(groups, null);
        return .{ .groups = groups };
    }

    fn deinit(self: *PagedBitSet, gpa: Allocator) void {
        assert(self.pages.len == 0 or self.groups.len == 0);
        assert(std.math.isPowerOfTwo(@max(self.pages.len, self.groups.len)));
        for (&self.pools) |*pool| pool.deinit(gpa);
        gpa.free(self.pages);
        gpa.free(self.groups);
    }

    fn allocated_bytes(self: *const PagedBitSet) u64 {
        assert(self.pages.len == 0 or self.groups.len == 0);
        var total: u64 = @as(u64, self.pages.len) * @sizeOf(?*Page) +
            @as(u64, self.groups.len) * @sizeOf(?*Group);
        for (&self.pools) |*pool| {
            total += slab_bytes(Page, pool.pages.head) + slab_bytes(Group, pool.groups.head);
        }
        assert(total > 0);
        return total;
    }

    fn slab_bytes(comptime T: type, head: anytype) u64 {
        assert(@sizeOf(T) > 0);
        var total: u64 = 0;
        var cur = head;
        while (cur) |node| {
            total += @as(u64, node.items.len) * @sizeOf(T);
            cur = node.next;
        }
        assert(head != null or total == 0);
        return total;
    }

    inline fn insert(
        self: *PagedBitSet,
        gpa: Allocator,
        worker_id: u32,
        key: u64,
        lock: ?*std.atomic.Mutex,
    ) Allocator.Error!bool {
        const index: u32 = @intCast(key >> page_bits);
        assert(key < @as(u64, 1) << max_bits);
        assert(worker_id < workers_max);
        const pools = &self.pools[worker_id];
        const entry = if (self.pages.len != 0) &self.pages[index] else group: {
            const slot = index >> group_bits;
            assert(slot < self.groups.len);
            const group = try lookup(Group, gpa, &self.groups[slot], &pools.groups, lock);
            break :group &group[index & (group_slots - 1)];
        };
        const page = try lookup(Page, gpa, entry, &pools.pages, lock);
        const offset = key & (page_slots - 1);
        assert(offset / 64 < page.len);
        const bucket = &page[offset / 64];
        const bit = @as(u64, 1) << @as(u6, @truncate(key));
        return visit_bucket(bucket, bit, lock != null);
    }

    inline fn lookup(
        comptime T: type,
        gpa: Allocator,
        entry: *?*T,
        pool: anytype,
        lock: ?*std.atomic.Mutex,
    ) Allocator.Error!*T {
        comptime assert(T == Group or T == Page);
        const cached = if (comptime !is_wasm)
            (if (lock != null) @atomicLoad(?*T, entry, .acquire) else entry.*)
        else
            entry.*;
        return cached orelse try install(T, gpa, entry, pool, lock);
    }

    noinline fn install(
        comptime T: type,
        gpa: Allocator,
        entry: *?*T,
        pool: anytype,
        lock: ?*std.atomic.Mutex,
    ) Allocator.Error!*T {
        comptime assert(T == Group or T == Page);
        const ptr = try pool.take(gpa, lock);
        if (comptime !is_wasm) {
            if (lock != null) {
                if (@cmpxchgStrong(?*T, entry, null, ptr, .release, .acquire)) |existing| {
                    pool.put_back();
                    return existing.?;
                }
                assert(@atomicLoad(?*T, entry, .monotonic) == ptr);
                return ptr;
            }
        }
        entry.* = ptr;
        assert(entry.* == ptr);
        return ptr;
    }
};

inline fn visit_bucket(bucket: *u64, bit: u64, parallel: bool) bool {
    assert(@popCount(bit) == 1);
    assert(bit != 0);
    if (comptime !is_wasm) {
        if (parallel) {
            if (@atomicLoad(u64, bucket, .monotonic) & bit != 0) return false;
            return @atomicRmw(u64, bucket, .Or, bit, .monotonic) & bit == 0;
        }
    }
    const present = bucket.*;
    if (present & bit != 0) return false;
    bucket.* = present | bit;
    return true;
}

const InsertStatus = enum { existing, fresh, full };

// Lock-free open-addressed hash table for u32/u64 packed states beyond PagedBitSet bit widths
// (36..63 bits) and quotient (view/symmetry) models, with Fibonacci multiply-shift prefetching.
// The factory is comptime-only. Its methods count individually in the style checker.
pub noinline fn AtomicWordSet(comptime Word: type) type {
    comptime assert(Word == u32 or Word == u64);
    return struct {
        const Self = @This();
        const Ops = ir.PackedOps(Word);
        const shard_bits: u5 = 3;
        const num_shards: usize = 1 << shard_bits;
        const shard_slot_mask: u32 = (@as(u32, 1) << 29) - 1;

        shards: [num_shards][]Word,
        mask: u32,
        shift: u6,
        threshold: u32,
        grows: u32 = 0,

        pub fn init(gpa: Allocator, estimate: u32) !Self {
            if (estimate == 0 or estimate > state_capacity_max) return error.Bail;
            assert(estimate <= state_capacity_max);
            const target = @min(state_capacity_max * 2, @max(@as(u32, 512), estimate *| 2));
            const total_size = std.math.ceilPowerOfTwo(u32, target) catch unreachable;
            const shard_size: u32 = total_size >> shard_bits;
            assert(std.math.isPowerOfTwo(shard_size) and shard_size >= 64);
            var shards: [num_shards][]Word = undefined;
            var created: usize = 0;
            errdefer for (shards[0..created]) |sh| gpa.free(sh);
            while (created < num_shards) : (created += 1) {
                const sh = try gpa.alloc(Word, shard_size);
                @memset(sh, Ops.empty);
                shards[created] = sh;
            }
            const log2_shard: u6 = @intCast(@ctz(shard_size));
            assert(log2_shard >= 6 and log2_shard <= 24);
            const shift: u6 = @intCast(64 - @as(u32, log2_shard));
            return .{
                .shards = shards,
                .mask = shard_size - 1,
                .shift = shift,
                .threshold = total_size / 2 + total_size / 8,
            };
        }

        pub fn deinit(self: *Self, gpa: Allocator) void {
            assert(self.threshold < self.capacity());
            assert(std.math.isPowerOfTwo(self.mask + 1));
            for (self.shards) |sh| gpa.free(sh);
            self.* = undefined;
        }

        pub inline fn capacity(self: *const Self) u32 {
            assert(self.mask <= shard_slot_mask);
            assert(self.shards[0].len == @as(usize, self.mask) + 1);
            return (self.mask + 1) << shard_bits;
        }

        pub inline fn slot_for(self: *const Self, key: Word) u32 {
            assert(key != Ops.empty);
            assert(self.mask <= shard_slot_mask);
            const mixed: u64 = if (Word == u32) key else key ^ (key >> 32);
            const h = mixed *% fib_multiplier;
            const sid: u32 = @intCast(h >> @as(u6, 64 - @as(u32, shard_bits)));
            const slot: u32 = @intCast((h << shard_bits) >> self.shift);
            return (sid << 29) | slot;
        }

        pub inline fn prefetch_slot(
            self: *const Self,
            packed_slot: u32,
            comptime parallel: bool,
        ) void {
            const sid: usize = packed_slot >> 29;
            const slot: u32 = packed_slot & shard_slot_mask;
            assert(sid < num_shards and slot <= self.mask);
            assert(self.shards[sid].len == @as(usize, self.mask) + 1);
            @prefetch(&self.shards[sid][slot], .{
                .rw = if (parallel) .read else .write,
                .locality = 1,
            });
        }

        pub inline fn contains_at(
            self: *const Self,
            key: Word,
            packed_slot: u32,
            comptime parallel: bool,
        ) bool {
            const sid: usize = packed_slot >> 29;
            var slot: u32 = packed_slot & shard_slot_mask;
            assert(key != Ops.empty);
            assert(sid < num_shards and slot <= self.mask);
            const keys = self.shards[sid];
            var probes: u32 = 0;
            while (probes <= self.mask) : (probes += 1) {
                const cur = if (comptime !is_wasm and parallel)
                    @atomicLoad(Word, &keys[slot], .monotonic)
                else
                    keys[slot];
                if (cur == key) return true;
                if (cur == Ops.empty) return false;
                slot = (slot + 1) & self.mask;
            }
            return false;
        }

        pub inline fn insert_at(
            self: *Self,
            key: Word,
            packed_slot: u32,
            comptime parallel: bool,
        ) InsertStatus {
            const sid: usize = packed_slot >> 29;
            var slot: u32 = packed_slot & shard_slot_mask;
            assert(key != Ops.empty);
            assert(sid < num_shards and slot <= self.mask);
            const keys = self.shards[sid];
            var probes: u32 = 0;
            while (probes <= self.mask) : (probes += 1) {
                if (comptime !is_wasm and parallel) {
                    const cur = @atomicLoad(Word, &keys[slot], .monotonic);
                    if (cur == key) return .existing;
                    if (cur == Ops.empty) {
                        const prev = @cmpxchgStrong(
                            Word,
                            &keys[slot],
                            Ops.empty,
                            key,
                            .monotonic,
                            .monotonic,
                        ) orelse return .fresh;
                        if (prev == key) return .existing;
                    }
                } else {
                    const cur = keys[slot];
                    if (cur == key) return .existing;
                    if (cur == Ops.empty) {
                        keys[slot] = key;
                        return .fresh;
                    }
                }
                slot = (slot + 1) & self.mask;
            }
            return .full;
        }

        fn insert_rehash(keys: []Word, mask: u32, key: Word, start_slot: u32) void {
            assert(key != Ops.empty and start_slot <= mask);
            assert(keys.len == @as(usize, mask) + 1);
            var slot = start_slot;
            var probes: u32 = 0;
            while (probes <= mask) : (probes += 1) {
                if (keys[slot] == Ops.empty) {
                    keys[slot] = key;
                    return;
                }
                assert(keys[slot] != key);
                slot = (slot + 1) & mask;
            }
            unreachable;
        }

        /// Doubles all shards sequentially (freeing each old shard before allocating the next)
        /// so transient resize memory overhead is `1 / num_shards` instead of `1 / 2`.
        pub fn grow(self: *Self, gpa: Allocator) !void {
            const old_total = self.capacity();
            assert(std.math.isPowerOfTwo(old_total));
            if (old_total > state_capacity_max) return error.Bail;
            const new_shard_len: u32 = (self.mask + 1) * 2;
            const new_mask: u32 = new_shard_len - 1;
            const new_shift: u6 = self.shift - 1;
            var ring: [prefetch_distance]Word = undefined;
            var slots: [prefetch_distance]u32 = undefined;
            for (&self.shards) |*sh_ptr| {
                const old_sh = sh_ptr.*;
                const new_sh = try gpa.alloc(Word, new_shard_len);
                @memset(new_sh, Ops.empty);
                var cursor: u32 = 0;
                var pending: u32 = 0;
                for (old_sh) |key| {
                    if (key == Ops.empty) continue;
                    const mixed: u64 = if (Word == u32) key else key ^ (key >> 32);
                    const h = mixed *% fib_multiplier;
                    const slot: u32 = @intCast((h << shard_bits) >> new_shift);
                    @prefetch(&new_sh[slot], .{ .rw = .write, .locality = 1 });
                    if (pending == prefetch_distance) {
                        insert_rehash(new_sh, new_mask, ring[cursor], slots[cursor]);
                        cursor = (cursor + 1) % prefetch_distance;
                        pending -= 1;
                    }
                    const pos = (cursor + pending) % prefetch_distance;
                    ring[pos] = key;
                    slots[pos] = slot;
                    pending += 1;
                }
                while (pending != 0) : (pending -= 1) {
                    insert_rehash(new_sh, new_mask, ring[cursor], slots[cursor]);
                    cursor = (cursor + 1) % prefetch_distance;
                }
                gpa.free(old_sh);
                sh_ptr.* = new_sh;
            }
            const new_total = old_total * 2;
            self.mask = new_mask;
            self.shift = new_shift;
            self.threshold = new_total / 2 + new_total / 8;
            self.grows += 1;
        }
    };
}

const Probe = struct { slot: u32, fresh: bool };

// The factory is comptime-only. Its methods count individually in the style checker.
pub noinline fn StaticHashSet(comptime Word: type) type {
    return struct {
        const Self = @This();
        const Ops = ir.PackedOps(Word);

        keys: []Word,
        ids: []u32,
        mask: u32,
        threshold: u32,
        count: u32 = 0,
        grows: u32 = 0,

        pub fn init(gpa: Allocator, estimate: u32) !Self {
            const table = try init_indexed(gpa, estimate, true);
            assert(table.count == 0);
            assert(table.keys.len == table.ids.len);
            return table;
        }

        fn init_indexed(gpa: Allocator, estimate: u32, indexed: bool) !Self {
            if (estimate == 0 or estimate > state_capacity_max) return error.Bail;
            assert(estimate * 2 <= state_capacity_max * 2);
            const size = std.math.ceilPowerOfTwo(u32, @max(16, estimate * 2)) catch unreachable;
            const keys = try gpa.alloc(Word, size);
            errdefer gpa.free(keys);
            const ids: []u32 = if (indexed) try gpa.alloc(u32, size) else &.{};
            @memset(keys, Ops.empty);
            assert(std.math.isPowerOfTwo(size));
            // The unindexed table can retain more keys without moving graph metadata.
            const threshold = if (indexed) size / 2 else size / 2 + size / 8;
            return .{ .keys = keys, .ids = ids, .mask = size - 1, .threshold = threshold };
        }

        pub fn deinit(self: *Self, gpa: Allocator) void {
            assert(self.ids.len == 0 or self.keys.len == self.ids.len);
            assert(self.keys.len == @as(u64, self.mask) + 1);
            gpa.free(self.ids);
            gpa.free(self.keys);
            self.* = undefined;
        }

        pub inline fn insert(self: *Self, key: Word, hash: u32) Bail!Probe {
            if (Ops.eql(key, Ops.empty)) return error.Bail;
            assert(self.keys.len == @as(u64, self.mask) + 1);
            assert(self.count <= self.threshold);
            var slot = hash & self.mask;
            var probes: u32 = 0;
            while (probes <= self.mask) : (probes += 1) {
                if (Ops.eql(self.keys[slot], key)) return .{ .slot = slot, .fresh = false };
                if (Ops.eql(self.keys[slot], Ops.empty)) {
                    if (self.count == self.threshold) return error.Bail;
                    self.keys[slot] = key;
                    if (self.ids.len != 0) self.ids[slot] = uncommitted;
                    self.count += 1;
                    return .{ .slot = slot, .fresh = true };
                }
                slot = (slot + 1) & self.mask;
            }
            unreachable;
        }

        fn find(self: *const Self, key: Word, hash: u32) u32 {
            assert(self.count <= self.threshold);
            assert(!Ops.eql(key, Ops.empty));
            var slot = hash & self.mask;
            while (!Ops.eql(self.keys[slot], key)) {
                if (Ops.eql(self.keys[slot], Ops.empty)) return invalid_id;
                slot = (slot + 1) & self.mask;
            }
            return slot;
        }

        inline fn insert_growing(
            self: *Self,
            gpa: Allocator,
            key: Word,
            hash: u32,
            lock: ?*std.atomic.Mutex,
        ) !Probe {
            assert(self.count <= self.threshold);
            assert(!Ops.eql(key, Ops.empty));
            if (self.count == self.threshold) {
                const slot = self.find(key, hash);
                if (slot != invalid_id) return .{ .slot = slot, .fresh = false };
                if (self.count >= state_capacity_max or self.keys.len > state_capacity_max) {
                    return error.Bail;
                }
                spin_lock(lock);
                defer spin_unlock(lock);
                try self.grow(gpa);
            }
            return self.insert(key, hash);
        }

        fn grow(self: *Self, gpa: Allocator) !void {
            assert(self.count == self.threshold);
            assert(self.count < state_capacity_max);
            const indexed = self.ids.len != 0;
            var larger = try init_indexed(gpa, @intCast(self.keys.len), indexed);
            errdefer larger.deinit(gpa);
            for (self.keys, 0..) |key, i| {
                if (Ops.eql(key, Ops.empty)) continue;
                const entry = try larger.insert(key, ir.hash_word(Word, key));
                if (indexed) larger.ids[entry.slot] = self.ids[i];
            }
            assert(larger.count == self.count);
            const next_grows = self.grows + 1;
            self.deinit(gpa);
            self.* = larger;
            self.grows = next_grows;
        }

        fn prefetch(self: *const Self, hash: u32) void {
            assert(self.keys.len == @as(u64, self.mask) + 1);
            const slot = hash & self.mask;
            assert(slot < self.keys.len);
            @prefetch(&self.keys[slot], .{ .rw = .write, .locality = 3 });
        }
    };
}

const ThreadGate = spin_barrier.ThreadGate;
const SpinBarrier = spin_barrier.SpinBarrier;

fn barrier_init(total: u32) SpinBarrier {
    assert(total > 0);
    assert(total <= workers_max);
    var barrier = SpinBarrier.init(total, null);
    barrier.spin_limit = barrier_spin_limit;
    return barrier;
}

const OutdegreeAcc = struct {
    hist: [64]u32 = @splat(0),
    count: u32 = 0,
    min: u32 = std.math.maxInt(u32),
    max: u32 = 0,
    total: u64 = 0,
    overflow: std.ArrayList(u32) = .empty,

    fn deinit(self: *OutdegreeAcc, gpa: Allocator) void {
        assert(self.count <= state_capacity_max);
        assert(self.count == 0 or self.min <= self.max);
        self.overflow.deinit(gpa);
        self.* = .{};
    }

    fn add_zeros(self: *OutdegreeAcc, n: u32) void {
        assert(n <= state_capacity_max);
        assert(self.count + n <= state_capacity_max);
        if (n == 0) return;
        self.count += n;
        self.min = 0;
        self.hist[0] += n;
    }

    inline fn record(
        self: *OutdegreeAcc,
        gpa: Allocator,
        lock: ?*std.atomic.Mutex,
        deg: u32,
    ) Allocator.Error!void {
        assert(self.count < state_capacity_max);
        self.count += 1;
        self.total += deg;
        self.min = @min(self.min, deg);
        self.max = @max(self.max, deg);
        if (deg < self.hist.len) {
            self.hist[deg] += 1;
            return;
        }
        return self.record_overflow(gpa, lock, deg);
    }

    noinline fn record_overflow(
        self: *OutdegreeAcc,
        gpa: Allocator,
        lock: ?*std.atomic.Mutex,
        deg: u32,
    ) Allocator.Error!void {
        assert(deg >= self.hist.len);
        assert(self.count <= state_capacity_max);
        spin_lock(lock);
        defer spin_unlock(lock);
        try self.overflow.append(gpa, deg);
    }

    fn merge(self: *OutdegreeAcc, gpa: Allocator, other: *const OutdegreeAcc) Allocator.Error!void {
        if (other.count == 0) return;
        assert(other.min <= other.max);
        assert(self.count + other.count <= state_capacity_max);
        self.count += other.count;
        self.total += other.total;
        self.min = @min(self.min, other.min);
        self.max = @max(self.max, other.max);
        for (&self.hist, other.hist) |*dst, src| dst.* += src;
        if (other.overflow.items.len != 0) {
            try self.overflow.appendSlice(gpa, other.overflow.items);
        }
    }

    fn finish(self: *OutdegreeAcc) types.OutdegreeStats {
        if (self.count == 0) return .{};
        assert(self.min <= self.max);
        const rank = (@as(usize, self.count) * 95 + 99) / 100 - 1;
        assert(rank < self.count);
        var before: usize = 0;
        const p95: u32 = p95: {
            for (self.hist, 0..) |freq, i| {
                before += freq;
                if (before > rank) break :p95 @intCast(i);
            }
            assert(before + self.overflow.items.len == self.count);
            std.sort.heap(u32, self.overflow.items, {}, std.sort.asc(u32));
            break :p95 self.overflow.items[rank - before];
        };
        return .{
            .min = self.min,
            .avg = @intCast((self.total + self.count / 2) / self.count),
            .p95 = p95,
            .max = self.max,
        };
    }
};

const GraphStorage = struct {
    offsets: []u32,
    edges: []u32,
    edge_acts: []i32,
    parent: []u32,
    level: []u32,
    in_act: []i32,
    init_indices: []u32,
    edge_count: u32 = 0,

    fn init(gpa: Allocator, state_capacity: u32, edge_capacity: u32) !GraphStorage {
        assert(state_capacity > 0 and state_capacity <= state_capacity_max);
        assert(edge_capacity <= edge_capacity_max);
        const offsets = try gpa.alloc(u32, state_capacity + 1);
        errdefer gpa.free(offsets);
        const edges = try gpa.alloc(u32, edge_capacity);
        errdefer gpa.free(edges);
        const edge_acts = try gpa.alloc(i32, edge_capacity);
        errdefer gpa.free(edge_acts);
        const parent = try gpa.alloc(u32, state_capacity);
        errdefer gpa.free(parent);
        const level = try gpa.alloc(u32, state_capacity);
        errdefer gpa.free(level);
        const in_act = try gpa.alloc(i32, state_capacity);
        errdefer gpa.free(in_act);
        const init_indices = try gpa.alloc(u32, state_capacity);
        offsets[0] = 0;
        return .{
            .offsets = offsets,
            .edges = edges,
            .edge_acts = edge_acts,
            .parent = parent,
            .level = level,
            .in_act = in_act,
            .init_indices = init_indices,
        };
    }

    fn deinit(self: *GraphStorage, gpa: Allocator) void {
        assert(self.edge_count <= self.edges.len or self.edges.len == 0);
        assert(self.parent.len == 0 or self.parent.len + 1 <= self.offsets.len);
        gpa.free(self.init_indices);
        gpa.free(self.in_act);
        gpa.free(self.level);
        gpa.free(self.parent);
        gpa.free(self.edge_acts);
        gpa.free(self.edges);
        gpa.free(self.offsets);
        self.* = undefined;
    }

    fn grow_states(self: *GraphStorage, gpa: Allocator, cap: u32) Allocator.Error!void {
        assert(cap > self.parent.len and cap <= state_capacity_max);
        assert(self.offsets.len == self.parent.len + 1);
        self.offsets = try gpa.realloc(self.offsets, cap + 1);
        self.level = try gpa.realloc(self.level, cap);
        self.in_act = try gpa.realloc(self.in_act, cap);
        self.init_indices = try gpa.realloc(self.init_indices, cap);
        self.parent = try gpa.realloc(self.parent, cap);
    }

    fn append_edge(self: *GraphStorage, gpa: Allocator, cap: u32, dst: u32, act: i32) !void {
        assert(self.edge_count <= cap);
        assert(self.edge_count <= self.edges.len);
        if (self.edge_count == self.edges.len) {
            if (self.edge_count == cap) return error.Bail;
            const next = @min(cap, @max(1, self.edge_count * 2));
            self.edges = try gpa.realloc(self.edges, next);
            self.edge_acts = try gpa.realloc(self.edge_acts, next);
        }
        self.edges[self.edge_count] = dst;
        self.edge_acts[self.edge_count] = act;
        self.edge_count += 1;
    }

    fn take_slice(comptime T: type, gpa: Allocator, slot: *[]T, len: usize) Allocator.Error![]T {
        assert(len <= slot.len);
        assert(slot.len <= edge_capacity_max + 1);
        const shrunk = try gpa.realloc(slot.*, len);
        slot.* = &.{};
        return shrunk;
    }

    fn finish_take(self: *GraphStorage, gpa: Allocator, states: u32, inits: u32) !types.CsrGraph {
        assert(states > 0 and states <= self.parent.len);
        assert(inits <= states and self.offsets[states] == self.edge_count);
        const offsets = try take_slice(u32, gpa, &self.offsets, @as(usize, states) + 1);
        errdefer gpa.free(offsets);
        const edges = try take_slice(u32, gpa, &self.edges, self.edge_count);
        errdefer gpa.free(edges);
        const edge_acts = try take_slice(i32, gpa, &self.edge_acts, self.edge_count);
        errdefer gpa.free(edge_acts);
        const parent = try take_slice(u32, gpa, &self.parent, states);
        errdefer gpa.free(parent);
        const level = try take_slice(u32, gpa, &self.level, states);
        errdefer gpa.free(level);
        const in_act = try take_slice(i32, gpa, &self.in_act, states);
        errdefer gpa.free(in_act);
        const init_indices = try take_slice(u32, gpa, &self.init_indices, inits);
        const graph: types.CsrGraph = .{
            .state_count = states,
            .offsets = offsets,
            .edges = edges,
            .edge_acts = edge_acts,
            .parent = parent,
            .level = level,
            .in_act = in_act,
            .init_indices = init_indices,
        };
        graph.validate();
        return graph;
    }
};

pub fn Result(comptime Word: type) type {
    return struct {
        stats: types.CheckResult,
        graph: ?types.CsrGraph,
        all_states: []Word,

        pub fn deinit(self: *@This(), gpa: Allocator) void {
            assert(self.stats.used_bitpack);
            assert(self.all_states.len == 0 or self.all_states.len == self.stats.distinct);
            assert(self.graph == null or self.all_states.len == self.stats.distinct);
            if (self.graph) |*graph| graph.deinit(gpa);
            gpa.free(self.all_states);
            self.stats.deinit(gpa);
            self.* = undefined;
        }
    };
}

pub fn worker_count(check: types.CheckOptions) !u32 {
    if (comptime is_wasm) return 1;
    if (!check.auto_workers and check.workers <= 1) return 1;
    const available = @min(try cpu_count(), workers_max);
    if (available == 0) return error.Bail;
    const requested = if (check.auto_workers) available else @min(check.workers, available);
    const count: u32 = @intCast(requested);
    assert(count >= 1);
    assert(count <= workers_max);
    return count;
}

fn shard_index(hash: u32, count: u32) u32 {
    assert(count >= 1 and count <= workers_max);
    const idx: u32 = @intCast((@as(u64, hash) * count) >> 32);
    assert(idx < count);
    return idx;
}

fn cpu_count() !usize {
    if (comptime is_wasm) return 1;
    if (comptime builtin.target.os.tag == .macos and builtin.target.cpu.arch == .aarch64) {
        var count: u32 = 0;
        var count_len: usize = @sizeOf(u32);
        const status = std.posix.system.sysctlbyname(
            "hw.perflevel0.physicalcpu",
            &count,
            &count_len,
            null,
            0,
        );
        if (status != 0 or count_len != @sizeOf(u32) or count == 0) return error.Bail;
        assert(count_len == @sizeOf(u32));
        assert(count > 0);
        return count;
    }
    return std.Thread.getCpuCount();
}

fn capacity_for(total_bits: u32, options: *const Options) Bail!u32 {
    const requested = if (options.state_capacity == 0)
        state_capacity_max
    else
        options.state_capacity;
    if (requested > state_capacity_max) return error.Bail;
    assert(requested > 0);
    const cap = if (total_bits < 27)
        @min(requested, @as(u32, 1) << @intCast(total_bits))
    else
        requested;
    assert(cap <= requested);
    return cap;
}

pub fn run(
    comptime Word: type,
    gpa: Allocator,
    model: *const ir.CompiledModel(Word),
    options: Options,
) !Result(Word) {
    comptime assert(ir.PackedOps(Word).bits <= 512);
    return ShardedBfs(Word).run(gpa, model, options);
}

pub noinline fn ShardedBfs(comptime Word: type) type {
    return struct {
        const Self = @This();
        const Ops = ir.PackedOps(Word);
        const Model = ir.CompiledModel(Word);
        const Transition = ir.Transition(Word);
        const HashSet = StaticHashSet(Word);
        const has_atomic_word = Word == u32 or Word == u64;
        const AtomicSet = if (has_atomic_word) AtomicWordSet(Word) else void;
        const ThreadSlot = if (is_wasm) void else std.Thread;

        const Candidate = struct {
            transition: Transition,
            hash: u32,
            source: u32,
            probe: Probe = undefined,
        };

        const AtomicItem = struct {
            transition: Transition,
            slot: u32,
            source: u32,
        };

        const Chunk = struct {
            _align: [0]u8 align(64) = .{},
            candidates: []Candidate,
            radix: []u32,
            keys: []Word = &.{},
            offsets: [workers_max + 1]u32 = undefined,
            len: u32 = 0,
            source_start: u32 = 0,
            source_end: u32 = 0,
            resume_source: u32 = 0,
            partial_resume: bool = false,
            partial_deg: u32 = 0,
            soft_limit: u32 = std.math.maxInt(u32),
            hard_limit: u32 = std.math.maxInt(u32),
            generated: u64 = 0,
            expand_error: ?ExpandError = null,
            scatter_full: bool = false,
            table_full: bool = false,
            merge_error: ?(Bail || Allocator.Error) = null,
            fresh: std.ArrayList(Word) = .empty,
            outdegree_acc: OutdegreeAcc = .{},
        };

        const Emitter = struct {
            engine: *Self,
            chunk: *Chunk,
            worker_id: u32 = 0,
            source: u32,
            current: Word = Ops.empty,
            current_key: Word = Ops.empty,
            mode: enum { serial, scatter, atomic },
            ring: [prefetch_distance]Candidate = undefined,
            atomic_ring: [prefetch_distance]AtomicItem = undefined,
            ring_keys: [prefetch_distance]Word = undefined,
            recent: [64]Word = @splat(Ops.empty),
            cursor: u32 = 0,
            pending: u32 = 0,
            outdeg_cursor: u32 = 0,
            outdeg_cur: u32 = 0,
            out_of_memory: bool = false,

            fn emit(self: *Emitter, transition: Transition) Bail!void {
                assert(self.mode != .scatter or self.pending == 0);
                assert(self.mode == .serial or self.source != invalid_id);
                return self.accept(transition) catch |err| switch (err) {
                    error.Bail => error.Bail,
                    error.OutOfMemory => {
                        self.out_of_memory = true;
                        return error.Bail;
                    },
                };
            }

            fn accept(self: *Emitter, transition: Transition) (Bail || Allocator.Error)!void {
                const engine = self.engine;
                const chunk = self.chunk;
                const is_init = self.source == invalid_id;
                assert(is_init or self.source < engine.state_count);
                assert(!Ops.eql(transition.state, Ops.empty));
                assert(Ops.eql(Ops.bit_and(transition.state, engine.state_mask), transition.state));
                chunk.generated = std.math.add(u64, chunk.generated, 1) catch return error.Bail;
                if (engine.dense_seed) return;
                if (!try self.check_domain_and_constraints(transition, is_init)) return;
                const quotient = engine.has_quotient();
                const key = if (quotient)
                    try engine.state_key(transition.state)
                else
                    transition.state;
                if (engine.graph == null and Ops.eql(key, self.current_key)) return;
                if (try self.accept_atomic(transition, key)) return;
                const candidate: Candidate = .{
                    .transition = transition,
                    .hash = if (engine.direct != null and self.mode == .serial)
                        0
                    else
                        ir.hash_word(Word, key),
                    .source = self.source,
                };
                if (self.mode == .serial) return self.enqueue(candidate, key);
                if (chunk.len == chunk.candidates.len) {
                    chunk.scatter_full = true;
                    return error.Bail;
                }
                chunk.candidates[chunk.len] = candidate;
                if (quotient) chunk.keys[chunk.len] = key;
                chunk.len += 1;
            }

            fn check_domain_and_constraints(
                self: *Emitter,
                transition: Transition,
                is_init: bool,
            ) (Bail || Allocator.Error)!bool {
                const engine = self.engine;
                assert(is_init or self.source < engine.state_count);
                assert(!Ops.eql(transition.state, Ops.empty));
                if (!engine.model.trusted_domains) {
                    try ir.validate_state(Word, engine.model, transition.state);
                } else if (engine.model.state_domain) |domain| {
                    if (!try ir.eval_predicate(Word, engine.model, transition.state, domain)) {
                        return error.Bail;
                    }
                }
                if (engine.model.constraints) |constraint| {
                    const allowed = if (engine.model.constraints_fast) |*fast|
                        try fast.eval(engine.model, transition.state)
                    else
                        try ir.eval_predicate(Word, engine.model, transition.state, constraint);
                    if (!allowed) {
                        try engine.check_candidate(transition, is_init);
                        if (!is_init and engine.model.implied_actions.len != 0) {
                            try ir.check_implied_actions(
                                Word,
                                engine.model,
                                self.current,
                                transition.state,
                            );
                        }
                        return false;
                    }
                }
                if (!is_init and engine.model.implied_actions.len != 0) {
                    try ir.check_implied_actions(
                        Word,
                        engine.model,
                        self.current,
                        transition.state,
                    );
                }
                return true;
            }

            inline fn accept_atomic(self: *Emitter, transition: Transition, key: Word) !bool {
                const engine = self.engine;
                if (self.mode == .scatter or engine.graph != null) return false;
                assert(self.mode != .atomic or self.source != invalid_id);
                assert(!Ops.eql(transition.state, Ops.empty));
                if (engine.direct != null or engine.paged != null) {
                    if (self.mode == .atomic) {
                        try self.insert_bitmap(transition, true);
                    } else {
                        try self.insert_bitmap(transition, false);
                    }
                    return true;
                }
                if (!engine.has_atomic_hash()) return false;
                if (self.mode == .atomic) {
                    try self.enqueue_atomic(transition, key, true);
                } else {
                    try self.enqueue_atomic(transition, key, false);
                }
                return true;
            }

            inline fn insert_bitmap(
                self: *Emitter,
                transition: Transition,
                comptime parallel: bool,
            ) !void {
                const engine = self.engine;
                assert(engine.model.total_bits <= PagedBitSet.max_bits);
                assert(!parallel or self.source != invalid_id);
                const key = Ops.get_field(transition.state, 0, @min(Ops.bits, 64));
                const fresh = if (engine.direct) |*direct|
                    try direct.insert(@intCast(key), parallel)
                else
                    try engine.paged.?.insert(
                        engine.gpa,
                        self.worker_id,
                        key,
                        if (parallel) &engine.alloc_lock else null,
                    );
                if (!fresh) return;
                if (parallel) {
                    if (transition.inv_mask != 0) try engine.check_candidate(transition, false);
                    try engine.append_worker(self.chunk, transition.state);
                } else {
                    try engine.append_serial(transition, self.source);
                }
            }

            inline fn enqueue_atomic(
                self: *Emitter,
                transition: Transition,
                key: Word,
                comptime parallel: bool,
            ) !void {
                comptime assert(has_atomic_word);
                const engine = self.engine;
                const set = &engine.atomic_set.?;
                assert(self.pending <= prefetch_distance);
                const slot = set.slot_for(key);
                const rslot = slot & (self.recent.len - 1);
                if (self.recent[rslot] == key) return;
                self.recent[rslot] = key;
                set.prefetch_slot(slot, parallel);
                const old_mask = set.mask;
                if (self.pending == prefetch_distance) try self.pop_atomic(parallel);
                const final_slot = if (comptime !parallel)
                    (if (engine.atomic_set.?.mask != old_mask)
                        engine.atomic_set.?.slot_for(key)
                    else
                        slot)
                else
                    slot;
                const pos = (self.cursor + self.pending) % prefetch_distance;
                self.atomic_ring[pos] = .{
                    .transition = transition,
                    .slot = final_slot,
                    .source = self.source,
                };
                if (engine.has_quotient()) self.ring_keys[pos] = key;
                self.pending += 1;
            }

            fn pop_atomic(self: *Emitter, comptime parallel: bool) !void {
                comptime assert(has_atomic_word);
                const engine = self.engine;
                assert(self.pending > 0 and self.pending <= prefetch_distance);
                assert(self.cursor < prefetch_distance);
                const item = self.atomic_ring[self.cursor];
                const key = if (engine.has_quotient())
                    self.ring_keys[self.cursor]
                else
                    item.transition.state;
                const fresh = try self.insert_atomic_word(key, item.slot, parallel);
                self.cursor = (self.cursor + 1) % prefetch_distance;
                self.pending -= 1;
                if (!fresh) return;
                if (parallel) {
                    try engine.check_candidate(item.transition, false);
                    try engine.append_worker(self.chunk, item.transition.state);
                    try self.record_parallel_outdeg(item.source);
                } else {
                    try engine.append_serial(item.transition, item.source);
                }
            }

            fn record_parallel_outdeg(self: *Emitter, source: u32) Allocator.Error!void {
                assert(self.mode == .atomic and source >= self.outdeg_cursor);
                assert(self.engine.use_outdegree_acc());
                if (source > self.outdeg_cursor) {
                    const acc = &self.chunk.outdegree_acc;
                    const lock = &self.engine.alloc_lock;
                    try acc.record(self.engine.gpa, lock, self.outdeg_cur);
                    const zeros = source - self.outdeg_cursor - 1;
                    if (zeros != 0) acc.add_zeros(zeros);
                    self.outdeg_cursor = source;
                    self.outdeg_cur = 0;
                }
                self.outdeg_cur += 1;
            }

            fn flush_parallel_outdeg(self: *Emitter, stop: u32) Allocator.Error!void {
                assert(self.mode == .atomic and self.outdeg_cursor <= stop);
                assert(self.engine.use_outdegree_acc());
                if (self.outdeg_cursor < stop) {
                    const acc = &self.chunk.outdegree_acc;
                    const lock = &self.engine.alloc_lock;
                    try acc.record(self.engine.gpa, lock, self.outdeg_cur);
                    const zeros = stop - self.outdeg_cursor - 1;
                    if (zeros != 0) acc.add_zeros(zeros);
                    self.outdeg_cursor = stop;
                    self.outdeg_cur = 0;
                }
            }

            fn insert_atomic_word(
                self: *Emitter,
                key: Word,
                slot: u32,
                comptime parallel: bool,
            ) !bool {
                comptime assert(has_atomic_word);
                const engine = self.engine;
                const set = &engine.atomic_set.?;
                assert((slot & AtomicSet.shard_slot_mask) <= set.mask);
                if (parallel) {
                    if (self.chunk.fresh.items.len >= self.chunk.hard_limit) {
                        if (set.contains_at(key, slot, true)) return false;
                        self.chunk.table_full = true;
                        return error.Bail;
                    }
                    const status = set.insert_at(key, slot, true);
                    if (status == .full) {
                        self.chunk.table_full = true;
                        return error.Bail;
                    }
                    return status == .fresh;
                }
                if (engine.total_distinct() >= set.threshold) {
                    if (set.contains_at(key, slot, false)) return false;
                    try engine.grow_atomic();
                    self.rehash_atomic_ring();
                    const new_slot = engine.atomic_set.?.slot_for(key);
                    const status = engine.atomic_set.?.insert_at(key, new_slot, false);
                    assert(status != .full);
                    return status == .fresh;
                }
                const status = set.insert_at(key, slot, false);
                if (status == .full) {
                    try engine.grow_atomic();
                    self.rehash_atomic_ring();
                    const new_slot = engine.atomic_set.?.slot_for(key);
                    const retry = engine.atomic_set.?.insert_at(key, new_slot, false);
                    assert(retry != .full);
                    return retry == .fresh;
                }
                return status == .fresh;
            }

            fn rehash_atomic_ring(self: *Emitter) void {
                comptime assert(has_atomic_word);
                const engine = self.engine;
                const set = &engine.atomic_set.?;
                assert(self.pending <= prefetch_distance);
                assert(self.cursor < prefetch_distance);
                var i: u32 = 0;
                while (i < self.pending) : (i += 1) {
                    const pos = (self.cursor + i) % prefetch_distance;
                    const key = if (engine.has_quotient())
                        self.ring_keys[pos]
                    else
                        self.atomic_ring[pos].transition.state;
                    self.atomic_ring[pos].slot = set.slot_for(key);
                }
            }

            fn drain_atomic(self: *Emitter, comptime parallel: bool) !void {
                assert(self.engine.atomic_seen());
                assert(self.pending <= prefetch_distance);
                if (comptime has_atomic_word) {
                    while (self.pending != 0) try self.pop_atomic(parallel);
                }
            }

            fn drain_atomic_before(self: *Emitter, cutoff_source: u32) !void {
                assert(self.mode == .atomic and self.engine.has_atomic_hash());
                assert(self.pending <= prefetch_distance);
                if (comptime has_atomic_word) {
                    while (self.pending != 0) {
                        if (self.atomic_ring[self.cursor].source >= cutoff_source) {
                            self.pending = 0;
                            return;
                        }
                        try self.pop_atomic(true);
                    }
                }
            }

            fn emit_bitmap(comptime parallel: bool, comptime has_fast_constraint: bool) type {
                return struct {
                    fn emit(self: *Emitter, transition: Transition) Bail!void {
                        const engine = self.engine;
                        assert(if (parallel) self.mode == .atomic else self.mode == .serial);
                        assert(self.source != invalid_id and self.source < engine.state_count);
                        assert(!engine.dense_seed);
                        self.chunk.generated += 1;
                        if (has_fast_constraint) {
                            const allowed = try engine.model.constraints_fast.?.eval(
                                engine.model,
                                transition.state,
                            );
                            if (!allowed) {
                                try engine.check_candidate(transition, false);
                                return;
                            }
                        }
                        if (Ops.eql(transition.state, self.current)) return;
                        self.insert_bitmap(transition, parallel) catch |err| switch (err) {
                            error.Bail => return error.Bail,
                            error.OutOfMemory => {
                                self.out_of_memory = true;
                                return error.Bail;
                            },
                        };
                    }
                };
            }

            fn emit_atomic_hash(comptime parallel: bool, comptime has_fast_constraint: bool) type {
                return struct {
                    fn emit(self: *Emitter, transition: Transition) Bail!void {
                        const engine = self.engine;
                        assert(if (parallel) self.mode == .atomic else self.mode == .serial);
                        assert(self.source != invalid_id and self.source < engine.state_count);
                        assert(!engine.dense_seed);
                        self.chunk.generated += 1;
                        if (has_fast_constraint) {
                            const allowed = try engine.model.constraints_fast.?.eval(
                                engine.model,
                                transition.state,
                            );
                            if (!allowed) {
                                try engine.check_candidate(transition, false);
                                return;
                            }
                        }
                        if (Ops.eql(transition.state, self.current)) return;
                        if (comptime has_atomic_word) {
                            self.enqueue_atomic(
                                transition,
                                transition.state,
                                parallel,
                            ) catch |err| {
                                switch (err) {
                                    error.Bail => return error.Bail,
                                    error.OutOfMemory => {
                                        self.out_of_memory = true;
                                        return error.Bail;
                                    },
                                }
                            };
                        }
                    }
                };
            }

            fn enqueue(self: *Emitter, candidate: Candidate, key: Word) !void {
                const engine = self.engine;
                assert(self.mode == .serial);
                assert(self.pending <= prefetch_distance);
                if (engine.direct != null or
                    (engine.graph != null and engine.state_count <= 16384))
                {
                    return engine.insert_serial(candidate, key);
                }
                if (engine.graph == null) {
                    const slot = candidate.hash & (self.recent.len - 1);
                    if (Ops.eql(self.recent[slot], key)) return;
                    self.recent[slot] = key;
                }
                engine.shards[engine.shard_for(candidate.hash)].prefetch(candidate.hash);
                if (self.pending == prefetch_distance) try self.pop();
                const pos = (self.cursor + self.pending) % prefetch_distance;
                self.ring[pos] = candidate;
                if (engine.has_quotient()) self.ring_keys[pos] = key;
                self.pending += 1;
            }

            fn pop(self: *Emitter) !void {
                assert(self.pending > 0 and self.pending <= prefetch_distance);
                assert(self.cursor < prefetch_distance);
                const candidate = self.ring[self.cursor];
                const key = if (self.engine.has_quotient())
                    self.ring_keys[self.cursor]
                else
                    candidate.transition.state;
                try self.engine.insert_serial(candidate, key);
                self.cursor = (self.cursor + 1) % prefetch_distance;
                self.pending -= 1;
            }

            fn emit_graph_serial(self: *Emitter, transition: Transition) Bail!void {
                const engine = self.engine;
                assert(self.mode == .serial and engine.graph != null);
                assert(self.source < engine.state_count);
                self.chunk.generated += 1;
                const state = transition.state;
                const hash = ir.hash_word(Word, state);
                const shard = &engine.shards[engine.shard_for(hash)];
                const probe_ = shard.insert_growing(engine.gpa, state, hash, null) catch |err| {
                    if (err == error.OutOfMemory) self.out_of_memory = true;
                    return error.Bail;
                };
                const target = if (probe_.fresh) blk: {
                    if (transition.inv_mask != 0) {
                        try ir.check_successor(Word, engine.model, transition);
                    }
                    engine.outdegree[self.source] += 1;
                    const id = engine.state_count;
                    if (id == engine.states.len) {
                        engine.ensure_states(id + 1) catch |err| {
                            if (err == error.OutOfMemory) self.out_of_memory = true;
                            return error.Bail;
                        };
                    }
                    assert(id < uncommitted);
                    engine.states[id] = state;
                    engine.state_count = id + 1;
                    shard.ids[probe_.slot] = id;
                    const g = &engine.graph.?;
                    g.parent[id] = self.source;
                    g.level[id] = engine.depth + 1;
                    g.in_act[id] = @intCast(transition.action_id);
                    break :blk id;
                } else shard.ids[probe_.slot];
                const g = &engine.graph.?;
                g.append_edge(
                    engine.gpa,
                    engine.edge_cap,
                    target,
                    @intCast(transition.action_id),
                ) catch |err| {
                    if (err == error.OutOfMemory) self.out_of_memory = true;
                    return error.Bail;
                };
            }

            fn drain(self: *Emitter) !void {
                assert(self.mode == .serial);
                assert(self.pending <= prefetch_distance);
                if (self.engine.has_atomic_hash()) return self.drain_atomic(false);
                while (self.pending != 0) try self.pop();
            }
        };

        gpa: Allocator,
        alloc_lock: std.atomic.Mutex = .unlocked,
        model: *const Model,
        state_mask: Word,
        state_cap: u32,
        edge_cap: u32,
        scatter_capacity: u32,
        scatter_grain: u32,
        workers: u32,
        parallel_level_min: u32,
        parallel_spawn_min: u32,
        check_deadlock: bool,
        rolling_frontier: bool,
        states: []Word,
        next_states: []Word = &.{},
        outdegree: []u32 = &.{},
        outdegree_acc: OutdegreeAcc = .{},
        state_count: u32 = 0,
        next_count: u32 = 0,
        discarded_states: u32 = 0,
        serial_outdeg_cursor: u32 = 0,
        serial_outdeg_cur: u32 = 0,
        init_count: u32 = 0,
        depth: u32 = 0,
        generated: u64 = 0,
        init_generated: u64 = 0,
        dense_seed: bool = false,
        graph: ?GraphStorage = null,
        direct: ?DirectBitSet = null,
        paged: ?PagedBitSet = null,
        atomic_set: ?AtomicSet = null,
        direct_ids: []u32 = &.{},
        shards: [workers_max]HashSet = undefined,
        shard_count: u32 = 0,
        chunks: [workers_max]Chunk = undefined,
        candidates: []Candidate = &.{},
        radix: []u32 = &.{},
        candidate_keys: []Word = &.{},
        threads: [workers_max - 1]ThreadSlot = undefined,
        thread_count: u32 = 0,
        thread_gate: std.atomic.Value(ThreadGate) = .init(.pending),
        start: SpinBarrier,
        expanded: SpinBarrier,
        merged: SpinBarrier,
        stopping: bool = false,
        level_cursor: std.atomic.Value(u32) align(64) = .init(0),
        level_end: u32 = 0,
        level_batch: u32 = 256,

        pub fn run(gpa: Allocator, model: *const Model, options: Options) !Result(Word) {
            try ir.validate_model(Word, model);
            try validate_quotient(model);
            var engine: Self = undefined;
            try engine.init(gpa, model, &options);
            var completed = false;
            defer {
                if (!completed or !options.check.skip_teardown) {
                    engine.deinit(gpa);
                } else {
                    engine.stop_threads();
                }
            }
            try engine.search();
            engine.stop_threads();
            const distinct = engine.total_distinct();
            assert(engine.state_count <= engine.states.len);
            assert(engine.init_count <= distinct);
            const outdegree = if (engine.use_outdegree_acc()) blk: {
                for (engine.chunks[0..engine.workers]) |*chunk| {
                    try engine.outdegree_acc.merge(gpa, &chunk.outdegree_acc);
                }
                assert(engine.outdegree_acc.count == distinct);
                break :blk engine.outdegree_acc.finish();
            } else outdegree_stats(engine.outdegree[0..engine.state_count]);
            const states: []Word = if (engine.graph != null or options.keep_states) states: {
                assert(engine.discarded_states == 0);
                const taken = try gpa.realloc(engine.states, engine.state_count);
                engine.states = &.{};
                break :states taken;
            } else &.{};
            errdefer gpa.free(states);
            const graph = if (engine.graph) |*graph| value: {
                assert(engine.discarded_states == 0);
                if (engine.state_count == 0) break :value types.CsrGraph.init_empty();
                break :value try graph.finish_take(gpa, engine.state_count, engine.init_count);
            } else null;
            completed = true;
            return .{
                .stats = .{
                    .used_bitpack = true,
                    .generated = engine.generated,
                    .distinct = distinct,
                    .depth = engine.depth,
                    .init_generated = engine.init_generated,
                    .init_distinct = engine.init_count,
                    .outdegree = outdegree,
                    .perf = engine.visited_perf(),
                },
                .graph = graph,
                .all_states = states,
            };
        }

        fn visited_perf(self: *const Self) types.PerfStats {
            assert(self.workers >= 1 and self.workers <= workers_max);
            assert(self.shard_count <= self.workers);
            if (self.direct) |direct| {
                return .{
                    .subtier = .bitpack_direct,
                    .peak_table_bytes = @as(u64, direct.buckets.len) * @sizeOf(u64) +
                        @as(u64, self.direct_ids.len) * @sizeOf(u32),
                };
            }
            if (self.paged) |*paged| {
                return .{
                    .subtier = .bitpack_paged,
                    .peak_table_bytes = paged.allocated_bytes(),
                };
            }
            if (comptime has_atomic_word) {
                if (self.atomic_set) |set| {
                    return .{
                        .subtier = .bitpack_atomic,
                        .table_grows = set.grows,
                        .peak_table_bytes = @as(u64, set.capacity()) * @sizeOf(Word),
                    };
                }
            }
            var grows: u32 = 0;
            var bytes: u64 = 0;
            for (self.shards[0..self.shard_count]) |shard| {
                grows += shard.grows;
                bytes += @as(u64, shard.keys.len) * @sizeOf(Word) +
                    @as(u64, shard.ids.len) * @sizeOf(u32);
            }
            return .{
                .subtier = .bitpack_sharded,
                .table_grows = grows,
                .peak_table_bytes = bytes,
            };
        }

        fn parallel_thresholds(
            model: *const Model,
            options: *const Options,
        ) struct { level_min: u32, spawn_min: u32 } {
            assert(model.total_bits < Ops.bits);
            assert(parallel_spawn_min_default >= parallel_level_min_default);
            if (options.parallel_frontier_min > 0) {
                return .{
                    .level_min = options.parallel_frontier_min,
                    .spawn_min = options.parallel_frontier_min,
                };
            }
            const fast_direct = !options.check.record_graph and
                model.total_bits <= direct_bits_max and model.ops.len == 0;
            return .{
                .level_min = if (fast_direct)
                    parallel_direct_level_min
                else
                    parallel_level_min_default,
                .spawn_min = if (fast_direct)
                    parallel_direct_spawn_min
                else
                    parallel_spawn_min_default,
            };
        }

        fn init(self: *Self, gpa: Allocator, model: *const Model, options: *const Options) !void {
            const state_cap = try capacity_for(model.total_bits, options);
            const limits = parallel_thresholds(model, options);
            const workers = if (state_cap < limits.spawn_min)
                @as(u32, 1)
            else
                try worker_count(options.check);
            const scratch = options.scatter_capacity;
            if (scratch == 0 or scratch > scatter_capacity_max) return error.Bail;
            assert(workers <= workers_max);
            assert(state_cap <= state_capacity_max);
            const edge_cap = if (options.edge_capacity == 0)
                edge_capacity_max
            else
                options.edge_capacity;
            if (edge_cap > edge_capacity_max) return error.Bail;
            const indexed = options.check.record_graph;
            const rolling = !indexed and !options.keep_states;
            const estimate = @min(state_cap, if (indexed) @as(u32, 4096) else 16384);
            const states = try gpa.alloc(Word, estimate);
            errdefer gpa.free(states);
            const next_states: []Word = if (rolling) try gpa.alloc(Word, estimate) else &.{};
            errdefer if (rolling) gpa.free(next_states);
            self.* = .{
                .gpa = gpa,
                .model = model,
                .state_mask = Ops.low_mask(model.total_bits),
                .state_cap = state_cap,
                .edge_cap = edge_cap,
                .scatter_capacity = scratch,
                .scatter_grain = scratch,
                .workers = workers,
                .parallel_level_min = limits.level_min,
                .parallel_spawn_min = limits.spawn_min,
                .check_deadlock = options.check.check_deadlock,
                .rolling_frontier = rolling,
                .states = states,
                .next_states = next_states,
                .start = barrier_init(workers),
                .expanded = barrier_init(workers),
                .merged = barrier_init(workers),
            };
            for (self.chunks[0..workers]) |*chunk| chunk.* = .{ .candidates = &.{}, .radix = &.{} };
            errdefer self.deinit_seen(gpa);
            try self.init_seen(gpa, indexed);
            if (indexed) {
                self.graph = try GraphStorage.init(gpa, estimate, @min(edge_cap, 16384));
            }
            errdefer if (self.graph) |*graph| graph.deinit(gpa);
            if (!self.use_outdegree_acc()) {
                self.outdegree = try gpa.alloc(u32, estimate);
            }
        }

        fn init_scatter(self: *Self) !void {
            assert(self.workers > 1);
            assert(self.candidates.len == 0 and self.radix.len == 0);
            if (self.atomic_seen()) {
                const init_fresh = @min(self.state_cap, @as(u32, 4096));
                for (self.chunks[0..self.workers]) |*chunk| {
                    try chunk.fresh.ensureTotalCapacity(self.gpa, init_fresh);
                }
                return;
            }
            if (self.direct == null and self.shard_count == 1) try self.split_shards();
            const scratch = self.scatter_capacity;
            const candidates = try self.gpa.alloc(Candidate, self.workers * scratch);
            errdefer self.gpa.free(candidates);
            const radix = try self.gpa.alloc(u32, self.workers * scratch);
            errdefer self.gpa.free(radix);
            const keys: []Word = if (self.has_quotient())
                try self.gpa.alloc(Word, self.workers * scratch)
            else
                &.{};
            self.candidates = candidates;
            self.radix = radix;
            self.candidate_keys = keys;
            for (self.chunks[0..self.workers], 0..) |*chunk, id| {
                chunk.candidates = candidates[id * scratch ..][0..scratch];
                chunk.radix = radix[id * scratch ..][0..scratch];
                chunk.keys = if (keys.len != 0) keys[id * scratch ..][0..scratch] else &.{};
            }
        }

        fn split_shards(self: *Self) !void {
            assert(self.shard_count == 1 and self.workers > 1);
            assert(self.direct == null and !self.atomic_seen());
            const indexed = self.graph != null;
            const old = self.shards[0];
            const per = @max(@as(u32, 16), (old.count + self.workers - 1) / self.workers);
            const headroom = @min(state_capacity_max, per + per / 4);
            var built: [workers_max]HashSet = undefined;
            var created: u32 = 0;
            errdefer for (built[0..created]) |*s| s.deinit(self.gpa);
            while (created < self.workers) : (created += 1) {
                built[created] = try HashSet.init_indexed(self.gpa, headroom, indexed);
            }
            for (old.keys, 0..) |key, i| {
                if (Ops.eql(key, Ops.empty)) continue;
                const hash = ir.hash_word(Word, key);
                const id = shard_index(hash, self.workers);
                const probe_ = try built[id].insert_growing(self.gpa, key, hash, null);
                assert(probe_.fresh);
                if (indexed) built[id].ids[probe_.slot] = old.ids[i];
            }
            self.shards[0].deinit(self.gpa);
            for (0..self.workers) |id| self.shards[id] = built[id];
            self.shard_count = self.workers;
        }

        inline fn has_atomic_hash(self: *const Self) bool {
            assert(self.model.total_bits < Ops.bits);
            assert(self.workers > 0 and self.workers <= workers_max);
            return if (comptime has_atomic_word) self.atomic_set != null else false;
        }

        inline fn atomic_seen(self: *const Self) bool {
            assert(self.workers > 0 and self.workers <= workers_max);
            assert(self.model.total_bits < Ops.bits);
            return (self.direct != null or self.paged != null or self.has_atomic_hash()) and
                self.graph == null;
        }

        inline fn use_outdegree_acc(self: *const Self) bool {
            assert(self.workers > 0 and self.workers <= workers_max);
            assert(self.model.total_bits < Ops.bits);
            return self.graph == null;
        }

        inline fn total_distinct(self: *const Self) u32 {
            assert(self.discarded_states <= self.state_cap);
            assert(self.state_count <= self.state_cap - self.discarded_states);
            assert(self.next_count <= self.state_cap - self.discarded_states - self.state_count);
            return self.discarded_states + self.state_count + self.next_count;
        }

        fn record_serial_outdeg(self: *Self, source: u32) Allocator.Error!void {
            assert(self.use_outdegree_acc());
            assert(source >= self.serial_outdeg_cursor);
            if (source > self.serial_outdeg_cursor) {
                try self.outdegree_acc.record(self.gpa, null, self.serial_outdeg_cur);
                const zeros = source - self.serial_outdeg_cursor - 1;
                if (zeros != 0) self.outdegree_acc.add_zeros(zeros);
                self.serial_outdeg_cursor = source;
                self.serial_outdeg_cur = 0;
            }
            self.serial_outdeg_cur += 1;
        }

        fn flush_serial_outdeg(self: *Self, stop: u32) Allocator.Error!void {
            assert(self.use_outdegree_acc());
            assert(self.serial_outdeg_cursor <= stop);
            if (self.serial_outdeg_cursor < stop) {
                try self.outdegree_acc.record(self.gpa, null, self.serial_outdeg_cur);
                const zeros = stop - self.serial_outdeg_cursor - 1;
                if (zeros != 0) self.outdegree_acc.add_zeros(zeros);
                self.serial_outdeg_cursor = stop;
                self.serial_outdeg_cur = 0;
            }
        }

        inline fn has_quotient(self: *const Self) bool {
            assert(self.model.total_bits < Ops.bits);
            assert(self.workers > 0 and self.workers <= workers_max);
            return self.model.view != null or self.model.symmetry != null;
        }

        fn validate_quotient(model: *const Model) Bail!void {
            assert(model.total_bits < Ops.bits);
            const sym = model.symmetry orelse return;
            const vw = model.view orelse return;
            assert(model.symmetry != null and model.view != null);
            // Only symmetry-invariant mask views satisfy view(canon(s)) == min_g view(g(s)).
            // General SYMMETRY + VIEW compositions bail cleanly to general BFS.
            switch (vw) {
                .mask => |m| {
                    if (!Ops.eql(Ops.bit_and(m, sym.invariant_mask), m)) return error.Bail;
                },
                .parts => return error.Bail,
            }
        }

        fn state_key(self: *const Self, state: Word) Bail!Word {
            assert(self.model.total_bits < Ops.bits);
            assert(!Ops.eql(state, Ops.empty));
            if (!self.has_quotient()) return state;
            if (self.model.view != null and self.model.symmetry != null) {
                const vw = self.model.view.?;
                assert(vw == .mask);
                const viewed = try ir.eval_view(Word, self.model, state);
                assert(Ops.eql(Ops.bit_and(viewed, self.model.symmetry.?.invariant_mask), viewed));
                return viewed;
            }
            const canon = try ir.canonicalize_word(Word, self.model, state);
            return ir.eval_view(Word, self.model, canon);
        }

        fn init_seen(self: *Self, gpa: Allocator, indexed: bool) !void {
            assert(self.shard_count == 0);
            assert(self.states.len <= state_capacity_max);
            if (!self.has_quotient()) {
                if (self.model.total_bits <= direct_bits_max) {
                    self.direct = try DirectBitSet.init(gpa, self.model.total_bits);
                    if (indexed) self.direct_ids = try gpa.alloc(u32, self.direct.?.domain_size);
                    return;
                }
                if (!indexed and self.model.total_bits <= PagedBitSet.max_bits) {
                    self.paged = try PagedBitSet.init(gpa, self.model.total_bits);
                    return;
                }
            }
            if (comptime has_atomic_word) {
                if (!indexed) {
                    const est = @min(self.state_cap, 32768);
                    self.atomic_set = try AtomicSet.init(gpa, est);
                    return;
                }
            }
            // Start with one compact shard; split only if a level reaches parallel threshold.
            const estimate: u32 = @intCast(@min(self.state_cap, self.states.len));
            self.shards[0] = try HashSet.init_indexed(gpa, estimate, indexed);
            self.shard_count = 1;
        }

        fn deinit_seen(self: *Self, gpa: Allocator) void {
            assert(self.shard_count <= self.workers);
            assert(self.direct == null or self.shard_count == 0);
            for (self.shards[0..self.shard_count]) |*shard| shard.deinit(gpa);
            if (self.direct) |*direct| direct.deinit(gpa);
            if (self.paged) |*paged| paged.deinit(gpa);
            if (comptime has_atomic_word) {
                if (self.atomic_set) |*set| set.deinit(gpa);
            }
            gpa.free(self.direct_ids);
        }

        fn deinit(self: *Self, gpa: Allocator) void {
            assert(self.thread_count < self.workers);
            self.stop_threads();
            if (self.graph) |*graph| graph.deinit(gpa);
            self.deinit_seen(gpa);
            self.outdegree_acc.deinit(gpa);
            for (self.chunks[0..self.workers]) |*chunk| {
                chunk.fresh.deinit(gpa);
                chunk.outdegree_acc.deinit(gpa);
            }
            gpa.free(self.candidate_keys);
            gpa.free(self.radix);
            gpa.free(self.candidates);
            gpa.free(self.outdegree);
            gpa.free(self.next_states);
            gpa.free(self.states);
            assert(self.thread_count == 0);
        }

        fn grow_atomic(self: *Self) !void {
            comptime assert(has_atomic_word);
            assert(self.atomic_set != null);
            assert(self.graph == null);
            try self.atomic_set.?.grow(self.gpa);
        }

        fn search(self: *Self) !void {
            assert(self.state_count == 0);
            assert(self.depth == 0);
            self.dense_seed = try self.seed_dense();
            if (!self.dense_seed) try self.seed_streaming();
            self.init_generated = self.generated;
            if (self.dense_seed) {
                if (self.dense_successors()) |count| {
                    self.depth = 1;
                    self.generated += count;
                    if (self.use_outdegree_acc()) {
                        self.outdegree_acc.add_zeros(self.state_count);
                    } else {
                        @memset(self.outdegree[0..self.state_count], 0);
                    }
                    return;
                }
                self.fill_dense();
            }
            if (self.state_count == 0 and self.generated > 0) self.depth = 1;
            var level_start: u32 = 0;
            while (level_start < self.state_count) {
                const level_end = self.state_count;
                assert(level_end <= self.states.len);
                self.depth += 1;
                try self.search_level(level_start, level_end);
                if (self.rolling_frontier) {
                    assert(self.state_count == level_end);
                    std.mem.swap([]Word, &self.states, &self.next_states);
                    self.discarded_states += level_end;
                    self.state_count = self.next_count;
                    self.next_count = 0;
                    level_start = 0;
                } else {
                    level_start = level_end;
                }
            }
        }

        fn seed_streaming(self: *Self) !void {
            assert(self.depth == 0);
            assert(self.state_count == 0 and self.init_count == 0);
            var init_emitter: Emitter = .{
                .engine = self,
                .chunk = &self.chunks[0],
                .source = invalid_id,
                .mode = .serial,
            };
            ir.initial_states(Word, self.model, &init_emitter, Emitter.emit) catch |err| {
                return if (init_emitter.out_of_memory) error.OutOfMemory else err;
            };
            try init_emitter.drain();
            self.generated = init_emitter.chunk.generated;
        }

        fn seed_dense(self: *Self) !bool {
            assert(self.state_count == 0);
            assert(self.depth == 0 and self.init_count == 0);
            if (self.graph != null or !self.model.trusted_domains or
                self.has_quotient() or self.model.implied_actions.len != 0 or
                self.model.constraints != null or self.model.state_domain != null or
                self.model.invariants.len != 0 or self.model.implied_inits.len != 0 or
                self.model.init_states != null or self.model.init_ops != null) return false;
            const direct = if (self.direct) |*direct| direct else return false;
            const product = self.model.init_product orelse return false;
            var mask = Ops.zero;
            for (product.fields) |field| {
                if (field.width >= 32 or field.codes != null or field.first != 0 or
                    field.count != @as(u32, 1) << @intCast(field.width)) return false;
                const bits = Ops.set_field(Ops.zero, field.offset, field.width, field.count - 1);
                if (!Ops.eql(Ops.bit_and(mask, bits), Ops.zero)) return false;
                mask = Ops.bit_or(mask, bits);
            }
            if (!Ops.eql(mask, self.state_mask)) return false;
            const count = direct.domain_size;
            try self.ensure_states(count);
            self.state_count = count;
            self.init_count = count;
            self.generated = count;
            return true;
        }

        fn fill_dense(self: *Self) void {
            assert(self.dense_seed and self.state_count == self.init_count);
            const direct = &self.direct.?;
            assert(self.state_count == direct.domain_size);
            for (self.states[0..self.state_count], 0..) |*word, key| {
                word.* = Ops.set_field(Ops.zero, 0, self.model.total_bits, key);
            }
            @memset(direct.buckets, std.math.maxInt(u64));
        }

        fn dense_successors(self: *const Self) ?u64 {
            const model = self.model;
            assert(self.dense_seed and self.state_count == self.init_count);
            assert(model.total_bits <= direct_bits_max);
            if (model.delta_rules.len != 0) return null;
            var count: u64 = 0;
            var always_enabled = false;
            const rules = &model.bit_rules;
            for (0..rules.len) |i| {
                const fixed = Ops.popcount(self.state_mask, rules.guard_masks[i]);
                count += @as(u64, self.state_count) >> @intCast(fixed);
                always_enabled = always_enabled or fixed == 0;
            }
            for (model.det_actions, 0..) |action, idx| {
                const grid = action.pop_grid orelse return null;
                const guarded = action.guard != null or (model.det_guards.len != 0 and
                    (!Ops.eql(model.det_guards.guard_masks[idx], Ops.zero) or
                        model.det_guards.ranges[idx].len != 0));
                if (guarded or grid.len != model.total_bits or
                    grid.start > model.pop_grid_cells.len or
                    grid.len > model.pop_grid_cells.len - grid.start) return null;
                if (!self.dense_grid(action, grid)) return null;
                // The dense seed already contains every result of the total grid update.
                count += self.state_count;
                always_enabled = true;
            }
            if (self.check_deadlock and !always_enabled) return null;
            return count;
        }

        fn dense_grid(self: *const Self, action: ir.DetAction, grid: ir.Range) bool {
            const model = self.model;
            assert(grid.start + grid.len <= model.pop_grid_cells.len);
            assert(model.total_bits <= direct_bits_max);
            if (Word == u32 or Word == u64) {
                if (action.pop_blocks) |blocks| {
                    if (blocks.len == 0 or blocks.start > model.pop_grid_blocks.len or
                        blocks.len > model.pop_grid_blocks.len - blocks.start) return false;
                    for (model.pop_grid_blocks[blocks.start..][0..blocks.len]) |*block| {
                        for (block.output_bits) |bits| {
                            if (!Ops.eql(Ops.bit_and(bits, self.state_mask), bits)) return false;
                        }
                    }
                    return true;
                }
            }
            if (grid.len == 0) return false;
            for (model.pop_grid_cells[grid.start..][0..grid.len]) |*cell| {
                if (cell.rule.self_bit >= Ops.bits or cell.output_bit >= model.total_bits) {
                    return false;
                }
            }
            return true;
        }

        fn search_level(self: *Self, first: u32, end: u32) !void {
            assert(first < end);
            assert(end <= self.state_count);
            if (comptime is_wasm) return self.serial_level(first, end);
            const threshold = if (self.thread_count == 0)
                self.parallel_spawn_min
            else
                self.parallel_level_min;
            if (self.workers == 1 or end - first < threshold) {
                return self.serial_level(first, end);
            }
            if (self.thread_count == 0) {
                try self.init_scatter();
                try self.start_threads();
            }
            if (self.atomic_seen()) return self.search_level_atomic(first, end);
            const share = (end - first + self.workers - 1) / self.workers;
            var grain = @min(@max(1024, share), self.scatter_grain);
            var source = first;
            while (source < end) {
                const next = self.prepare_chunks(source, end, grain);
                self.process_parallel() catch |err| switch (err) {
                    error.ScatterFull => {
                        if (grain == 1) return error.Bail;
                        grain /= 2;
                        self.scatter_grain = grain;
                        continue;
                    },
                    else => |e| return e,
                };
                source = next;
            }
        }

        fn search_level_atomic(self: *Self, first: u32, end: u32) !void {
            assert(self.atomic_seen() and self.workers > 1);
            assert(first < end and end <= self.state_count);
            self.level_cursor.store(first, .release);
            self.level_end = end;
            self.level_batch = @max(@as(u32, 128), (end - first) / (self.workers * 4));
            for (self.chunks[0..self.workers]) |*chunk| {
                chunk.source_start = 0;
                chunk.source_end = 0;
                chunk.resume_source = 0;
                chunk.partial_resume = false;
                chunk.partial_deg = 0;
                chunk.len = 0;
                chunk.generated = 0;
                chunk.expand_error = null;
                chunk.scatter_full = false;
                chunk.table_full = false;
                chunk.merge_error = null;
                chunk.fresh.clearRetainingCapacity();
            }
            while (true) {
                try self.set_atomic_limits();
                try self.process_parallel();
                if (!self.has_atomic_hash()) return;
                var remaining = self.level_cursor.load(.acquire) < self.level_end;
                for (self.chunks[0..self.workers]) |*chunk| {
                    chunk.source_start = chunk.resume_source;
                    chunk.generated = 0;
                    chunk.expand_error = null;
                    chunk.table_full = false;
                    chunk.fresh.clearRetainingCapacity();
                    if (chunk.source_start < chunk.source_end) remaining = true;
                }
                if (!remaining) return;
                if (comptime has_atomic_word) try self.grow_atomic();
            }
        }

        fn set_atomic_limits(self: *Self) !void {
            assert(self.atomic_seen() and self.workers > 1);
            const total = self.total_distinct();
            assert(total <= self.state_cap);
            if (comptime !has_atomic_word) return;
            const set = if (self.atomic_set) |*s| s else return;
            const min_avail = self.workers * (prefetch_distance * 4 + 256);
            while (set.threshold -| total < min_avail) {
                try self.grow_atomic();
            }
            const refreshed = &self.atomic_set.?;
            const soft = (refreshed.threshold - total) / self.workers;
            const cap_safe = refreshed.capacity() - refreshed.capacity() / 8;
            const hard = (cap_safe - total) / self.workers - prefetch_distance;
            assert(soft >= prefetch_distance and hard > soft);
            for (self.chunks[0..self.workers]) |*chunk| {
                chunk.soft_limit = @intCast(soft);
                chunk.hard_limit = @intCast(hard);
            }
        }

        fn graph_serial_fast(self: *const Self) bool {
            assert(self.model.total_bits < Ops.bits);
            assert(self.workers > 0 and self.workers <= workers_max);
            return self.graph != null and self.direct == null and !self.dense_seed and
                self.model.trusted_domains and !self.has_quotient() and
                self.model.implied_actions.len == 0 and self.model.constraints == null and
                self.model.state_domain == null;
        }

        fn atomic_fast(self: *const Self) bool {
            assert(self.model.total_bits < Ops.bits);
            assert(self.workers > 0 and self.workers <= workers_max);
            const ok_constraint = self.model.constraints == null or
                self.model.constraints_fast != null;
            return self.atomic_seen() and !self.dense_seed and self.model.trusted_domains and
                !self.has_quotient() and self.model.implied_actions.len == 0 and
                ok_constraint and self.model.state_domain == null;
        }

        inline fn dispatch_successors(
            self: *Self,
            state: Word,
            emitter: *Emitter,
            fast: bool,
            fast_con: bool,
            comptime parallel: bool,
        ) Bail!void {
            assert(self.model.total_bits < Ops.bits);
            assert(!Ops.eql(state, Ops.empty));
            if (fast) {
                if (self.has_atomic_hash()) {
                    return if (!fast_con)
                        ir.successors(
                            Word,
                            self.model,
                            state,
                            emitter,
                            Emitter.emit_atomic_hash(parallel, false).emit,
                        )
                    else
                        ir.successors(
                            Word,
                            self.model,
                            state,
                            emitter,
                            Emitter.emit_atomic_hash(parallel, true).emit,
                        );
                }
                return if (!fast_con)
                    ir.successors(
                        Word,
                        self.model,
                        state,
                        emitter,
                        Emitter.emit_bitmap(parallel, false).emit,
                    )
                else
                    ir.successors(
                        Word,
                        self.model,
                        state,
                        emitter,
                        Emitter.emit_bitmap(parallel, true).emit,
                    );
            }
            return ir.successors(Word, self.model, state, emitter, Emitter.emit);
        }

        fn serial_level(self: *Self, first: u32, end: u32) !void {
            assert(first < end);
            assert(end <= self.state_count);
            const chunk = &self.chunks[0];
            chunk.generated = 0;
            var emitter: Emitter = .{
                .engine = self,
                .chunk = chunk,
                .worker_id = 0,
                .source = first,
                .mode = .serial,
            };
            const fast = self.atomic_fast();
            const graph_fast = self.graph_serial_fast();
            const fast_con = self.model.constraints != null;
            const quotient = self.has_quotient();
            const acc_outdeg = self.use_outdegree_acc();
            if (acc_outdeg) {
                self.serial_outdeg_cursor = first;
                self.serial_outdeg_cur = 0;
            }
            while (emitter.source < end) : (emitter.source += 1) {
                const source = emitter.source;
                const state = self.states[source];
                emitter.current = state;
                if (!fast and !graph_fast) {
                    emitter.current_key = if (quotient) try self.state_key(state) else state;
                }
                if (!acc_outdeg) self.outdegree[source] = 0;
                const generated_before = chunk.generated;
                const emitted = if (graph_fast)
                    ir.successors(Word, self.model, state, &emitter, Emitter.emit_graph_serial)
                else
                    self.dispatch_successors(state, &emitter, fast, fast_con, false);
                emitted catch |err| {
                    return if (emitter.out_of_memory) error.OutOfMemory else err;
                };
                if (self.check_deadlock and chunk.generated == generated_before) return error.Bail;
                if (self.graph) |*graph| {
                    if (!graph_fast) try emitter.drain();
                    graph.offsets[source + 1] = graph.edge_count;
                }
            }
            try emitter.drain();
            if (acc_outdeg) try self.flush_serial_outdeg(end);
            self.generated = std.math.add(u64, self.generated, chunk.generated) catch
                return error.Bail;
        }

        fn prepare_chunks(self: *Self, first: u32, end: u32, grain: u32) u32 {
            assert(first < end and end <= self.state_count);
            assert(self.workers > 1 and grain > 0);
            const block_end = first + @min(end - first, grain * self.workers);
            const share = (block_end - first + self.workers - 1) / self.workers;
            var source = first;
            for (self.chunks[0..self.workers]) |*chunk| {
                chunk.source_start = source;
                source = @min(source + share, block_end);
                chunk.source_end = source;
                chunk.resume_source = source;
                chunk.partial_resume = false;
                chunk.len = 0;
                chunk.generated = 0;
                chunk.expand_error = null;
                chunk.scatter_full = false;
                chunk.table_full = false;
                chunk.merge_error = null;
                chunk.fresh.clearRetainingCapacity();
            }
            return source;
        }

        fn start_threads(self: *Self) !void {
            if (comptime is_wasm) unreachable;
            assert(self.thread_count == 0);
            assert(self.workers > 1);
            self.stopping = false;
            self.thread_gate.store(.pending, .monotonic);
            errdefer {
                self.thread_gate.store(.cancelled, .release);
                for (self.threads[0..self.thread_count]) |thread| thread.join();
                self.thread_count = 0;
            }
            while (self.thread_count + 1 < self.workers) : (self.thread_count += 1) {
                const id = self.thread_count + 1;
                self.threads[self.thread_count] = try std.Thread.spawn(
                    .{ .stack_size = worker_stack_size },
                    thread_main,
                    .{ self, id },
                );
            }
            self.thread_gate.store(.running, .release);
        }

        fn stop_threads(self: *Self) void {
            if (comptime is_wasm) return;
            if (self.thread_count == 0) return;
            assert(self.thread_count + 1 == self.workers);
            assert(!self.stopping);
            self.stopping = true;
            self.start.wait();
            for (self.threads[0..self.thread_count]) |thread| thread.join();
            self.thread_count = 0;
        }

        fn thread_main(self: *Self, id: u32) void {
            assert(id > 0);
            assert(id < self.workers);
            while (self.thread_gate.load(.acquire) == .pending) std.atomic.spinLoopHint();
            if (self.thread_gate.load(.acquire) == .cancelled) return;
            while (true) {
                self.start.wait();
                if (self.stopping) return;
                self.process_worker(id);
            }
        }

        fn process_worker(self: *Self, id: u32) void {
            assert(self.workers > 1);
            assert(id < self.workers);
            self.expand(id) catch |err| {
                self.chunks[id].expand_error = err;
            };
            self.expanded.wait();
            if (self.atomic_seen()) return;
            if (self.expansion_ok()) {
                self.merge(id) catch |err| {
                    self.chunks[id].merge_error = err;
                };
            }
            self.merged.wait();
        }

        fn expansion_ok(self: *const Self) bool {
            assert(self.workers > 0);
            assert(self.workers <= self.chunks.len);
            for (self.chunks[0..self.workers]) |*chunk| {
                if (chunk.expand_error != null) return false;
            }
            return true;
        }

        fn process_parallel(self: *Self) ExpandError!void {
            assert(self.workers > 1);
            assert(self.thread_count + 1 == self.workers);
            self.start.wait();
            self.process_worker(0);
            var scatter_full = false;
            for (self.chunks[0..self.workers]) |*chunk| {
                if (chunk.merge_error) |err| return err;
                if (chunk.expand_error) |err| switch (err) {
                    error.ScatterFull => scatter_full = true,
                    else => |e| return e,
                };
            }
            if (scatter_full) return error.ScatterFull;
            if (self.atomic_seen()) {
                var total_fresh: u32 = 0;
                for (self.chunks[0..self.workers]) |*chunk| {
                    total_fresh = std.math.add(
                        u32,
                        total_fresh,
                        @intCast(chunk.fresh.items.len),
                    ) catch return error.Bail;
                }
                if (self.rolling_frontier) {
                    const need = std.math.add(u32, self.next_count, total_fresh) catch
                        return error.Bail;
                    try self.ensure_next_states(need);
                } else {
                    const need = std.math.add(u32, self.state_count, total_fresh) catch
                        return error.Bail;
                    try self.ensure_states(need);
                }
                for (self.chunks[0..self.workers]) |*chunk| try self.commit_fresh(chunk);
            } else {
                for (self.chunks[0..self.workers]) |*chunk| try self.commit(chunk);
            }
        }

        fn append_worker(self: *Self, chunk: *Chunk, state: Word) !void {
            assert(self.atomic_seen());
            assert(!Ops.eql(state, Ops.empty));
            const fresh = &chunk.fresh;
            if (self.total_distinct() + fresh.items.len >= self.state_cap) return error.Bail;
            if (fresh.items.len == fresh.capacity) {
                const capacity = @min(self.state_cap, @max(64, 2 * fresh.capacity));
                spin_lock(&self.alloc_lock);
                defer spin_unlock(&self.alloc_lock);
                try fresh.ensureTotalCapacityPrecise(self.gpa, capacity);
            }
            fresh.appendAssumeCapacity(state);
        }

        fn commit_fresh(self: *Self, chunk: *const Chunk) !void {
            assert(self.atomic_seen());
            assert(chunk.source_end <= self.state_count);
            const added: u32 = @intCast(chunk.fresh.items.len);
            if (self.rolling_frontier) {
                const end = self.next_count + added;
                try self.ensure_next_states(end);
                @memcpy(self.next_states[self.next_count..end], chunk.fresh.items);
                self.next_count = end;
            } else {
                const end = self.state_count + added;
                try self.ensure_states(end);
                @memcpy(self.states[self.state_count..end], chunk.fresh.items);
                self.state_count = end;
            }
            self.generated = std.math.add(u64, self.generated, chunk.generated) catch
                return error.Bail;
        }

        fn expand(self: *Self, id: u32) ExpandError!void {
            assert(id < self.workers);
            if (self.atomic_seen()) return self.expand_atomic(id);
            const chunk = &self.chunks[id];
            assert(chunk.source_end <= self.state_count);
            var emitter: Emitter = .{
                .engine = self,
                .chunk = chunk,
                .worker_id = id,
                .source = chunk.source_start,
                .mode = .scatter,
            };
            const quotient = self.has_quotient();
            while (emitter.source < chunk.source_end) : (emitter.source += 1) {
                const generated_before = chunk.generated;
                const state = self.states[emitter.source];
                emitter.current = state;
                emitter.current_key = if (quotient) try self.state_key(state) else state;
                ir.successors(Word, self.model, state, &emitter, Emitter.emit) catch |err| {
                    if (emitter.out_of_memory) return error.OutOfMemory;
                    return if (chunk.scatter_full) error.ScatterFull else err;
                };
                if (self.check_deadlock and chunk.generated == generated_before) return error.Bail;
            }
            self.partition(chunk);
        }

        fn expand_atomic(self: *Self, id: u32) ExpandError!void {
            assert(self.atomic_seen() and id < self.workers);
            const chunk = &self.chunks[id];
            var emitter: Emitter = .{
                .engine = self,
                .chunk = chunk,
                .worker_id = id,
                .source = 0,
                .mode = .atomic,
            };
            const fast = self.atomic_fast();
            const fast_con = self.model.constraints != null;
            const quotient = self.has_quotient();
            const has_hash = self.has_atomic_hash();
            if (chunk.source_start < chunk.source_end) {
                const done = try self.expand_atomic_range(
                    &emitter,
                    chunk,
                    chunk.source_start,
                    chunk.source_end,
                    chunk.partial_resume,
                    fast,
                    fast_con,
                    quotient,
                    has_hash,
                );
                if (!done) return;
            }
            while (true) {
                if (has_hash and chunk.fresh.items.len >= chunk.soft_limit) {
                    try emitter.drain_atomic(true);
                    chunk.source_end = 0;
                    chunk.resume_source = 0;
                    chunk.partial_resume = false;
                    return;
                }
                const batch = self.level_batch;
                const start = self.level_cursor.fetchAdd(batch, .monotonic);
                if (start >= self.level_end) break;
                const stop = @min(start + batch, self.level_end);
                const done = try self.expand_atomic_range(
                    &emitter,
                    chunk,
                    start,
                    stop,
                    false,
                    fast,
                    fast_con,
                    quotient,
                    has_hash,
                );
                if (!done) return;
            }
            if (has_hash) try emitter.drain_atomic(true);
            chunk.source_end = 0;
            chunk.resume_source = 0;
            chunk.partial_resume = false;
        }

        fn expand_atomic_range(
            self: *Self,
            emitter: *Emitter,
            chunk: *Chunk,
            start: u32,
            stop: u32,
            partial_resume: bool,
            fast: bool,
            fast_con: bool,
            quotient: bool,
            has_hash: bool,
        ) ExpandError!bool {
            assert(start < stop and stop <= self.state_count);
            assert(emitter.mode == .atomic);
            if (has_hash) {
                emitter.outdeg_cursor = start;
                emitter.outdeg_cur = if (partial_resume) chunk.partial_deg else 0;
                chunk.partial_deg = 0;
            }
            emitter.source = start;
            while (emitter.source < stop) : (emitter.source += 1) {
                if (has_hash and chunk.fresh.items.len >= chunk.soft_limit) {
                    try self.finish_atomic_drain(emitter, chunk, emitter.source);
                    chunk.source_end = stop;
                    chunk.resume_source = emitter.source;
                    chunk.partial_resume = false;
                    return false;
                }
                const generated_before = chunk.generated;
                const distinct_before = chunk.fresh.items.len;
                const state = self.states[emitter.source];
                emitter.current = state;
                if (!fast) {
                    emitter.current_key = if (quotient) try self.state_key(state) else state;
                }
                self.dispatch_successors(state, emitter, fast, fast_con, true) catch |err| {
                    if (emitter.out_of_memory) return error.OutOfMemory;
                    if (chunk.table_full) {
                        chunk.source_end = stop;
                        try self.pause_partial(emitter, chunk, generated_before);
                        return false;
                    }
                    return err;
                };
                if (self.check_deadlock and chunk.generated == generated_before) return error.Bail;
                if (!has_hash) {
                    const fresh = chunk.fresh.items.len - distinct_before;
                    try chunk.outdegree_acc.record(self.gpa, &self.alloc_lock, @intCast(fresh));
                }
            }
            if (has_hash) try self.finish_atomic_drain(emitter, chunk, stop);
            return true;
        }

        fn finish_atomic_drain(
            self: *Self,
            emitter: *Emitter,
            chunk: *Chunk,
            stop: u32,
        ) ExpandError!void {
            assert(self.has_atomic_hash() and emitter.mode == .atomic);
            assert(stop <= self.state_count);
            const saved_hard = chunk.hard_limit;
            chunk.hard_limit +|= prefetch_distance;
            defer chunk.hard_limit = saved_hard;
            try emitter.drain_atomic(true);
            try emitter.flush_parallel_outdeg(stop);
        }

        fn pause_partial(
            self: *Self,
            emitter: *Emitter,
            chunk: *Chunk,
            generated_before: u64,
        ) ExpandError!void {
            assert(chunk.table_full and emitter.mode == .atomic);
            assert(emitter.source < chunk.source_end);
            _ = self;
            chunk.table_full = false;
            chunk.hard_limit +|= prefetch_distance;
            try emitter.drain_atomic_before(emitter.source);
            try emitter.flush_parallel_outdeg(emitter.source);
            chunk.partial_deg = emitter.outdeg_cur;
            emitter.outdeg_cur = 0;
            chunk.generated = generated_before;
            chunk.resume_source = emitter.source;
            chunk.partial_resume = true;
        }

        fn shard_for(self: *const Self, hash: u32) u32 {
            assert(self.workers >= 1 and self.workers <= workers_max);
            if (self.shard_count == 1) return 0;
            assert(self.shard_count == 0 or self.shard_count == self.workers);
            return shard_index(hash, self.workers);
        }

        fn partition(self: *const Self, chunk: *Chunk) void {
            assert(chunk.len <= chunk.candidates.len);
            assert(chunk.len <= chunk.radix.len);
            var counts: [workers_max]u32 = @splat(0);
            for (chunk.candidates[0..chunk.len]) |*candidate| {
                counts[self.shard_for(candidate.hash)] += 1;
            }
            chunk.offsets[0] = 0;
            for (0..self.workers) |id| chunk.offsets[id + 1] = chunk.offsets[id] + counts[id];
            assert(chunk.offsets[self.workers] == chunk.len);
            var next = chunk.offsets;
            for (chunk.candidates[0..chunk.len], 0..) |*candidate, index| {
                const id = self.shard_for(candidate.hash);
                chunk.radix[next[id]] = @intCast(index);
                next[id] += 1;
            }
        }

        fn merge(self: *Self, id: u32) !void {
            assert(id < self.workers);
            assert(self.workers > 1);
            for (self.chunks[0..self.workers]) |*chunk| {
                var cursor = chunk.offsets[id];
                const end = chunk.offsets[id + 1];
                while (cursor < end) {
                    const len = @min(end - cursor, batch_capacity);
                    try self.merge_batch(id, chunk, chunk.radix[cursor..][0..len]);
                    cursor += len;
                }
            }
        }

        fn merge_batch(self: *Self, id: u32, chunk: *Chunk, indices: []const u32) !void {
            assert(id < self.workers);
            assert(indices.len <= batch_capacity);
            if (self.direct == null) {
                for (indices[0..@min(indices.len, prefetch_distance)]) |index| {
                    self.shards[id].prefetch(chunk.candidates[index].hash);
                }
            }
            for (indices, 0..) |index, position| {
                const next = position + prefetch_distance;
                if (self.direct == null and next < indices.len) {
                    self.shards[id].prefetch(chunk.candidates[indices[next]].hash);
                }
                const candidate = &chunk.candidates[index];
                const key = if (self.has_quotient())
                    chunk.keys[index]
                else
                    candidate.transition.state;
                candidate.probe = try self.probe(id, candidate, key, true);
                if (candidate.probe.fresh) try self.check_candidate(candidate.transition, false);
            }
        }

        fn check_candidate(self: *const Self, transition: Transition, initial: bool) Bail!void {
            assert(self.model.total_bits < Ops.bits);
            assert(!Ops.eql(transition.state, Ops.empty));
            if (initial) return ir.check_initial(Word, self.model, transition.state);
            return ir.check_successor(Word, self.model, transition);
        }

        fn probe(
            self: *Self,
            id: u32,
            candidate: *const Candidate,
            key: Word,
            parallel: bool,
        ) !Probe {
            assert(id < self.workers);
            assert(self.direct != null or self.shard_for(candidate.hash) == id);
            if (self.direct) |*direct| {
                const slot: u32 = @intCast(Ops.get_field(
                    candidate.transition.state,
                    0,
                    self.model.total_bits,
                ));
                return .{ .slot = slot, .fresh = try direct.insert(slot, parallel) };
            }
            return self.shards[id].insert_growing(
                self.gpa,
                key,
                candidate.hash,
                if (parallel) &self.alloc_lock else null,
            );
        }

        inline fn append_serial(self: *Self, transition: Transition, source: u32) !void {
            const initial = source == invalid_id;
            assert(initial == (self.depth == 0));
            assert(initial or source < self.state_count);
            if (initial or transition.inv_mask != 0) {
                try self.check_candidate(transition, initial);
            }
            if (self.rolling_frontier and !initial) {
                const id = self.next_count;
                if (id >= self.state_cap - self.discarded_states - self.state_count) {
                    return error.Bail;
                }
                if (id == self.next_states.len) try self.ensure_next_states(id + 1);
                self.next_states[id] = transition.state;
                self.next_count = id + 1;
            } else {
                const id = self.state_count;
                if (id >= self.state_cap - self.discarded_states) return error.Bail;
                if (id == self.states.len) try self.ensure_states(id + 1);
                self.states[id] = transition.state;
                self.state_count = id + 1;
            }
            if (initial) {
                self.init_count += 1;
            } else if (self.use_outdegree_acc()) {
                try self.record_serial_outdeg(source);
            } else if (self.outdegree.len != 0) {
                self.outdegree[source] += 1;
            }
        }

        fn insert_serial(self: *Self, value_: Candidate, key: Word) !void {
            var candidate = value_;
            const initial = candidate.source == invalid_id;
            assert(initial == (self.depth == 0));
            assert(!initial or self.state_count == self.init_count);
            const shard = if (self.direct != null) 0 else self.shard_for(candidate.hash);
            if (self.graph == null) {
                assert(self.direct == null);
                const probe_ = try self.shards[shard].insert_growing(
                    self.gpa,
                    key,
                    candidate.hash,
                    null,
                );
                if (probe_.fresh) try self.append_serial(candidate.transition, candidate.source);
                return;
            }
            candidate.probe = try self.probe(shard, &candidate, key, false);
            if (candidate.probe.fresh) {
                try self.check_candidate(candidate.transition, initial);
                if (!initial) self.outdegree[candidate.source] += 1;
            }
            try self.record_candidate(&candidate, key, initial, true);
        }

        fn record_candidate(
            self: *Self,
            candidate: *const Candidate,
            key: Word,
            initial: bool,
            trusted_slot: bool,
        ) !void {
            assert(initial or candidate.source < self.state_count);
            assert(!initial or candidate.source == invalid_id);
            const target = if (candidate.probe.fresh)
                try self.commit_state(candidate, key, initial, trusted_slot)
            else if (!initial and self.graph != null)
                self.state_id(candidate, key, trusted_slot)
            else
                return;
            if (!initial) {
                if (self.graph) |*graph| {
                    const action_id: i32 = @intCast(candidate.transition.action_id);
                    try graph.append_edge(self.gpa, self.edge_cap, target, action_id);
                }
            }
        }

        fn commit(self: *Self, chunk: *const Chunk) !void {
            assert(chunk.len <= chunk.candidates.len);
            assert(chunk.source_end <= self.state_count);
            self.generated = std.math.add(u64, self.generated, chunk.generated) catch
                return error.Bail;
            const quotient = self.has_quotient();
            var cursor: u32 = 0;
            var source = chunk.source_start;
            while (source < chunk.source_end) : (source += 1) {
                const before = self.total_distinct();
                while (cursor < chunk.len and chunk.candidates[cursor].source == source) {
                    const key = if (quotient)
                        chunk.keys[cursor]
                    else
                        chunk.candidates[cursor].transition.state;
                    try self.record_candidate(&chunk.candidates[cursor], key, false, false);
                    cursor += 1;
                }
                const after = self.total_distinct();
                assert(after >= before);
                if (self.use_outdegree_acc()) {
                    try self.outdegree_acc.record(self.gpa, null, after - before);
                } else {
                    self.outdegree[source] = after - before;
                }
                if (self.graph) |*graph| graph.offsets[source + 1] = graph.edge_count;
            }
            assert(cursor == chunk.len);
        }

        fn ensure_states(self: *Self, needed: u32) !void {
            assert(self.states.len <= self.state_cap);
            assert(needed >= self.state_count);
            const rem = self.state_cap - self.discarded_states;
            if (needed > rem) return error.Bail;
            if (needed <= self.states.len) return;
            const cap = @min(rem, @max(needed, 2 * @as(u32, @intCast(self.states.len))));
            self.states = try self.gpa.realloc(self.states, cap);
            if (self.outdegree.len != 0) {
                self.outdegree = try self.gpa.realloc(self.outdegree, cap);
            }
            if (self.graph) |*graph| try graph.grow_states(self.gpa, cap);
        }

        fn ensure_next_states(self: *Self, needed: u32) !void {
            assert(self.rolling_frontier and self.graph == null);
            assert(needed >= self.next_count);
            const rem = self.state_cap - self.discarded_states - self.state_count;
            if (needed > rem) return error.Bail;
            if (needed <= self.next_states.len) return;
            const cap = @min(rem, @max(needed, 2 * @as(u32, @intCast(self.next_states.len))));
            self.next_states = try self.gpa.realloc(self.next_states, cap);
        }

        fn commit_state(
            self: *Self,
            candidate: *const Candidate,
            key: Word,
            initial: bool,
            trusted_slot: bool,
        ) !u32 {
            assert(candidate.probe.fresh);
            assert(initial == (candidate.source == invalid_id));
            if (self.rolling_frontier and !initial) {
                assert(self.graph == null);
                const id = self.next_count;
                try self.ensure_next_states(id + 1);
                self.next_states[id] = candidate.transition.state;
                self.next_count += 1;
                return id;
            }
            const id = self.state_count;
            try self.ensure_states(id + 1);
            assert(id < uncommitted);
            self.states[id] = candidate.transition.state;
            self.state_count += 1;
            if (self.graph) |*graph| {
                self.save_id(candidate, key, id, trusted_slot);
                graph.parent[id] = candidate.source;
                graph.level[id] = self.depth + 1;
                graph.in_act[id] = if (initial) -1 else @intCast(candidate.transition.action_id);
                if (initial) graph.init_indices[self.init_count] = id;
            }
            self.init_count += @intFromBool(initial);
            return id;
        }

        fn save_id(
            self: *Self,
            candidate: *const Candidate,
            key: Word,
            id: u32,
            trusted_slot: bool,
        ) void {
            assert(self.graph != null and candidate.probe.fresh);
            assert(id < self.state_count);
            if (self.direct != null) {
                self.direct_ids[candidate.probe.slot] = id;
            } else {
                const shard = &self.shards[self.shard_for(candidate.hash)];
                const slot = if (trusted_slot)
                    candidate.probe.slot
                else
                    shard.find(key, candidate.hash);
                assert(slot < shard.ids.len and shard.ids[slot] == uncommitted);
                shard.ids[slot] = id;
            }
        }

        fn state_id(
            self: *const Self,
            candidate: *const Candidate,
            key: Word,
            trusted_slot: bool,
        ) u32 {
            assert(!candidate.probe.fresh);
            assert(self.graph != null);
            const id = if (self.direct != null)
                self.direct_ids[candidate.probe.slot]
            else id: {
                const shard = &self.shards[self.shard_for(candidate.hash)];
                const slot = if (trusted_slot)
                    candidate.probe.slot
                else
                    shard.find(key, candidate.hash);
                assert(slot < shard.ids.len);
                break :id shard.ids[slot];
            };
            assert(id < self.state_count);
            return id;
        }
    };
}

fn outdegree_stats(counts: []u32) types.OutdegreeStats {
    if (counts.len == 0) return .{};
    assert(counts.len <= state_capacity_max);
    var histogram: [64]u32 = @splat(0);
    var total: u64 = 0;
    var min: u32 = std.math.maxInt(u32);
    var max: u32 = 0;
    for (counts) |count| {
        total += count;
        min = @min(min, count);
        max = @max(max, count);
        if (count < histogram.len) histogram[count] += 1;
    }
    const percentile = (counts.len * 95 + 99) / 100 - 1;
    assert(percentile < counts.len);
    return .{
        .min = min,
        .avg = @intCast((total + counts.len / 2) / counts.len),
        .p95 = outdegree_percentile(counts, &histogram, percentile),
        .max = max,
    };
}

fn outdegree_percentile(counts: []u32, histogram: []const u32, rank: usize) u32 {
    assert(histogram.len > 0);
    assert(rank < counts.len);
    var before: usize = 0;
    for (histogram, 0..) |frequency, i| {
        before += frequency;
        if (before > rank) return @intCast(i);
    }
    // Only the tail can contain values outside the small fixed histogram.
    var len: usize = 0;
    for (counts) |count| {
        if (count < histogram.len) continue;
        counts[len] = count;
        len += 1;
    }
    assert(before + len == counts.len);
    std.sort.heap(u32, counts[0..len], {}, std.sort.asc(u32));
    return counts[rank - before];
}

test "direct bit set inserts across buckets and rejects out-of-domain keys" {
    const gpa = std.testing.allocator;
    var set = try DirectBitSet.init(gpa, 7);
    defer set.deinit(gpa);
    try std.testing.expect(try set.insert(63, false));
    try std.testing.expect(try set.insert(64, true));
    try std.testing.expect(try set.insert(65, true));
    try std.testing.expect(!try set.insert(63, true));
    try std.testing.expect(!try set.insert(64, false));
    try std.testing.expectError(error.Bail, set.insert(128, true));
    try std.testing.expectError(error.Bail, DirectBitSet.init(gpa, 23));
}

test "direct mixed BFS preserves duplicate edges, action ids and shortest parents" {
    const Word = u32;
    const gpa = std.testing.allocator;
    const ops = [_]ir.BytecodeOp(Word){
        .{ .read_bit = 0 },
        .bool_not,
        .guard_bail_if_false,
        .{ .or_bit = 0 },
        .emit_state,
    };
    const model: ir.CompiledModel(Word) = .{
        .total_bits = 1,
        .init_states = &.{ 0, 0 },
        .ops = &ops,
        .bit_rules = .{
            .len = 1,
            .guard_masks = &.{ 0, 0, 0, 0 },
            .guard_vals = &.{ 0, 0, 0, 0 },
            .write_keeps = &.{ 1, 0, 0, 0 },
            .write_sets = &.{ 1, 0, 0, 0 },
            .action_ids = &.{ 5, 0, 0, 0 },
            .inv_masks = &.{ ir.all_invariants, 0, 0, 0 },
        },
        .det_actions = &.{.{ .ops = .{ .len = ops.len }, .action_id = 7 }},
    };
    var result = try run(Word, gpa, &model, .{ .check = .{ .record_graph = true } });
    defer result.deinit(gpa);
    const graph = result.graph.?;
    try std.testing.expectEqualSlices(Word, &.{ 0, 1 }, result.all_states);
    try std.testing.expectEqualSlices(u32, &.{0}, graph.init_indices);
    try std.testing.expectEqualSlices(u32, &.{ 0, 2, 3 }, graph.offsets);
    try std.testing.expectEqualSlices(u32, &.{ 1, 1, 1 }, graph.edges);
    try std.testing.expectEqualSlices(i32, &.{ 5, 7, 5 }, graph.edge_acts);
    try std.testing.expectEqualSlices(u32, &.{ invalid_id, 0 }, graph.parent);
    try std.testing.expectEqualSlices(u32, &.{ 1, 2 }, graph.level);
    try std.testing.expectEqualSlices(i32, &.{ -1, 5 }, graph.in_act);
    try std.testing.expectEqual(@as(u64, 5), result.stats.generated);
    try std.testing.expectEqual(@as(u64, 2), result.stats.init_generated);
    try std.testing.expectEqual(@as(u32, 2), result.stats.depth);
}

fn parallel_model(comptime Word: type, total_bits: u32) !void {
    assert(total_bits >= 11);
    assert(total_bits < ir.PackedOps(Word).bits);
    const Ops = ir.PackedOps(Word);
    const ops = [_]ir.BytecodeOp(Word){
        // Init emits consecutive keys, exercising repeated flushes of the initial slab.
        .{ .push = 0 },
        .{ .push = 1023 },
        .{ .loop_int = .{ .mode = .emit, .slot = 0, .end = 9 } },
        .{ .load_local = 0 },
        .{ .assign_field = .{ .offset = 0, .width = 11 } },
        .{ .push = 0 },
        .{ .assign_field = .{ .offset = 11, .width = @intCast(total_bits - 11) } },
        .emit_state,
        .loop_end,
    };
    const model: ir.CompiledModel(Word) = .{
        .total_bits = total_bits,
        .init_ops = .{ .len = ops.len },
        .ops = &ops,
        .bit_rules = .{
            .len = 3,
            .guard_masks = &.{ Ops.zero, Ops.zero, Ops.zero, Ops.zero },
            .guard_vals = &.{ Ops.zero, Ops.zero, Ops.zero, Ops.zero },
            .write_keeps = &.{ Ops.low_mask(10), Ops.low_mask(10), Ops.zero, Ops.zero },
            .write_sets = &.{ Ops.set_bit(Ops.zero, 10), Ops.zero, Ops.zero, Ops.zero },
            .action_ids = &.{ 4, 5, 6, 0 },
            .inv_masks = &.{ 0, 0, 0, 0 },
        },
    };
    try parallel_compare(Word, &model);
}

fn parallel_compare(comptime Word: type, model: *const ir.CompiledModel(Word)) !void {
    const gpa = std.testing.allocator;
    assert(model.total_bits < ir.PackedOps(Word).bits);
    assert(model.bit_rules.len == 3);
    const options: Options = .{
        .check = .{ .record_graph = true },
        .state_capacity = 4096,
        .scatter_capacity = 128,
        .parallel_frontier_min = 512,
    };
    var serial = try run(Word, gpa, model, options);
    defer serial.deinit(gpa);
    try std.testing.expectEqual(@as(u64, 7168), serial.stats.generated);
    try std.testing.expectEqual(@as(u64, 2048), serial.stats.distinct);
    try std.testing.expectEqual(@as(u32, 2), serial.stats.depth);
    for ([_]u32{ 4, 8 }) |workers| {
        var parallel_options = options;
        parallel_options.check.workers = workers;
        var parallel = try run(Word, gpa, model, parallel_options);
        defer parallel.deinit(gpa);
        try expect_stats_equal(serial.stats, parallel.stats);
        try std.testing.expect(parallel.stats.perf.peak_table_bytes > 0);
        try std.testing.expectEqualDeep(serial.all_states, parallel.all_states);
        try std.testing.expectEqualDeep(serial.graph.?, parallel.graph.?);
    }
    if (model.total_bits <= direct_bits_max) {
        var no_graph = options;
        no_graph.check.record_graph = false;
        no_graph.check.workers = 4;
        var direct = try run(Word, gpa, model, no_graph);
        defer direct.deinit(gpa);
        try expect_stats_equal(serial.stats, direct.stats);
        try std.testing.expectEqual(types.SubTier.bitpack_direct, direct.stats.perf.subtier);
        try std.testing.expectEqual(@as(usize, 0), direct.all_states.len);
        try std.testing.expect(direct.graph == null);
    }
}

fn expect_stats_equal(expected: types.CheckResult, actual: types.CheckResult) !void {
    assert(expected.distinct <= expected.generated or expected.generated == 0);
    assert(actual.distinct <= actual.generated or actual.generated == 0);
    var lhs = expected;
    var rhs = actual;
    lhs.perf = .{};
    rhs.perf = .{};
    try std.testing.expectEqualDeep(lhs, rhs);
}

test "radix shards preserve deterministic BFS on hash and atomic direct backends" {
    try parallel_model(u64, 23);
    try parallel_model(u32, 11);
}

fn wide_graph(comptime Word: type) !void {
    const Ops = ir.PackedOps(Word);
    const key = Ops.set_bit(Ops.zero, Ops.bits - 2);
    const gpa = std.testing.allocator;
    assert(!Ops.eql(key, Ops.zero));
    assert(!Ops.eql(key, Ops.empty));
    const model: ir.CompiledModel(Word) = .{
        .total_bits = Ops.bits - 1,
        .init_states = &.{ key, Ops.zero, key },
        .bit_rules = .{
            .len = 1,
            .guard_masks = &.{ Ops.zero, Ops.zero, Ops.zero, Ops.zero },
            .guard_vals = &.{ Ops.zero, Ops.zero, Ops.zero, Ops.zero },
            .write_keeps = &.{ Ops.zero, Ops.zero, Ops.zero, Ops.zero },
            .write_sets = &.{ key, Ops.zero, Ops.zero, Ops.zero },
            .action_ids = &.{ 0, 0, 0, 0 },
            .inv_masks = &.{ 0, 0, 0, 0 },
        },
    };
    const options: Options = .{ .check = .{ .record_graph = true }, .state_capacity = 4 };
    var result = try run(Word, gpa, &model, options);
    defer result.deinit(gpa);
    try std.testing.expectEqual(@as(u64, 5), result.stats.generated);
    try std.testing.expectEqualDeep(@as([]const Word, &.{ key, Ops.zero }), result.all_states);
    try std.testing.expectEqualSlices(u32, &.{ 0, 0 }, result.graph.?.edges);
}

test "wide hash exploration keeps high bits in rule evaluation and identity" {
    try wide_graph(u128);
    try wide_graph([4]u64);
    try wide_graph([8]u64);
}

test "BFS bails on deadlock, overflow, invalid domains and partial assignments" {
    const Word = u32;
    const gpa = std.testing.allocator;
    const ops = [_]ir.BytecodeOp(Word){
        .{ .push = std.math.maxInt(i32) },
        .{ .push = 1 },
        .int_add,
        .{ .assign_field = .{ .offset = 0, .width = 2 } },
        .emit_state,
        .{ .or_bit = 0 },
        .emit_state,
    };
    var model: ir.CompiledModel(Word) = .{ .total_bits = 2, .init_states = &.{0}, .ops = &ops };
    try std.testing.expectError(error.Bail, run(Word, gpa, &model, .{}));
    model.det_actions = &.{.{ .ops = .{ .len = 5 }, .action_id = 0 }};
    try std.testing.expectError(error.Bail, run(Word, gpa, &model, .{}));
    model.det_actions = &.{.{ .ops = .{ .start = 5, .len = 2 }, .action_id = 0 }};
    try std.testing.expectError(error.Bail, run(Word, gpa, &model, .{}));
    model.init_states = &.{3};
    model.state_fields = &.{.{ .offset = 0, .width = 2, .max_code = 2 }};
    try std.testing.expectError(error.Bail, run(Word, gpa, &model, .{}));
}

test "successor invariants also run on states excluded by constraints" {
    const Word = u32;
    const gpa = std.testing.allocator;
    const ops = [_]ir.BytecodeOp(Word){
        .{ .or_bit = 0 },
        .emit_state,
        .{ .read_bit = 0 },
        .bool_not,
        .{ .push = 1 },
    };
    var model: ir.CompiledModel(Word) = .{
        .total_bits = 1,
        .init_states = &.{0},
        .ops = &ops,
        .det_actions = &.{.{ .ops = .{ .len = 2 }, .action_id = 0 }},
        .constraints = .{ .start = 2, .len = 2 },
        .invariants = &.{ .{ .start = 4, .len = 1 }, .{ .start = 2, .len = 2 } },
        .action_inv_indices = &.{.{ .len = 1 }},
        .inv_indices = &.{1},
    };
    try std.testing.expectError(error.Bail, run(Word, gpa, &model, .{}));
    model.constraints = null;
    try std.testing.expectError(error.Bail, run(Word, gpa, &model, .{}));
    model.invariants = &.{};
    model.action_inv_indices = &.{};
    model.implied_inits = &.{.{ .start = 2, .len = 2 }};
    model.init_states = &.{1};
    try std.testing.expectError(error.Bail, run(Word, gpa, &model, .{}));
}

test "parallel invariant bailout joins workers and releases graph storage" {
    const Word = u64;
    const gpa = std.testing.allocator;
    var inits: [512]Word = undefined;
    for (&inits, 0..) |*state, index| state.* = index;
    const model: ir.CompiledModel(Word) = .{
        .total_bits = 23,
        .init_states = &inits,
        .ops = &.{ .{ .read_bit = 9 }, .bool_not },
        .invariants = &.{.{ .len = 2 }},
        .bit_rules = .{
            .len = 1,
            .guard_masks = &.{ 0, 0, 0, 0 },
            .guard_vals = &.{ 0, 0, 0, 0 },
            .write_keeps = &.{ 511, 0, 0, 0 },
            .write_sets = &.{ 512, 0, 0, 0 },
            .action_ids = &.{ 0, 0, 0, 0 },
            .inv_masks = &.{ 1, 0, 0, 0 },
        },
    };
    try std.testing.expectError(error.Bail, run(Word, gpa, &model, .{
        .check = .{ .workers = 4, .record_graph = true },
        .state_capacity = 2048,
        .parallel_frontier_min = 512,
    }));
}

test "state and graph capacity limits bail cleanly" {
    const Word = u32;
    const gpa = std.testing.allocator;
    const model: ir.CompiledModel(Word) = .{
        .total_bits = 1,
        .init_states = &.{0},
        .bit_rules = .{
            .len = 1,
            .guard_masks = &.{ 0, 0, 0, 0 },
            .guard_vals = &.{ 0, 0, 0, 0 },
            .write_keeps = &.{ 0, 0, 0, 0 },
            .write_sets = &.{ 1, 0, 0, 0 },
            .action_ids = &.{ 0, 0, 0, 0 },
            .inv_masks = &.{ 0, 0, 0, 0 },
        },
    };
    try std.testing.expectError(error.Bail, run(Word, gpa, &model, .{ .state_capacity = 1 }));
    try std.testing.expectError(error.Bail, run(Word, gpa, &model, .{
        .check = .{ .record_graph = true },
        .edge_capacity = 1,
    }));
}

test "growing indexed hash shards retain assigned state ids" {
    const gpa = std.testing.allocator;
    var table = try StaticHashSet(u64).init(gpa, 1);
    defer table.deinit(gpa);
    for (0..256) |i| {
        const key: u64 = i * 8191;
        const hash = ir.hash_word(u64, key);
        const probe_ = try table.insert_growing(gpa, key, hash, null);
        try std.testing.expect(probe_.fresh);
        table.ids[probe_.slot] = @intCast(i);
    }
    for (0..256) |i| {
        const key: u64 = i * 8191;
        const slot = table.find(key, ir.hash_word(u64, key));
        try std.testing.expectEqual(@as(u32, @intCast(i)), table.ids[slot]);
    }
    try std.testing.expectEqual(@as(u32, 256), table.count);
}

test "static hash collisions retain slots and report saturation" {
    const Word = [4]u64;
    const gpa = std.testing.allocator;
    var table = try StaticHashSet(Word).init(gpa, 1);
    defer table.deinit(gpa);
    const hash = table.mask;
    for (0..8) |index| {
        const key: Word = .{ @intCast(index), 0, 0, 1 };
        const inserted = try table.insert(key, hash);
        try std.testing.expect(inserted.fresh);
        try std.testing.expectEqual((hash + @as(u32, @intCast(index))) & hash, inserted.slot);
        const duplicate = try table.insert(key, hash);
        try std.testing.expect(!duplicate.fresh);
        try std.testing.expectEqual(inserted.slot, duplicate.slot);
    }
    try std.testing.expectError(error.Bail, table.insert(.{ 8, 0, 0, 1 }, hash));
    try std.testing.expectError(error.Bail, table.insert(ir.PackedOps(Word).empty, hash));
    try std.testing.expectEqual(@as(u32, 8), table.count);
}

test "AtomicWordSet inserts, deduplicates, and grows across u32 and u64" {
    const gpa = std.testing.allocator;
    inline for (.{ u32, u64 }) |Word| {
        var set = try AtomicWordSet(Word).init(gpa, 8);
        defer set.deinit(gpa);
        var inserted: u32 = 0;
        for (0..300) |i| {
            const key: Word = @intCast((i * 2654435761) & 0x7fff_ffff);
            if (inserted >= set.threshold) try set.grow(gpa);
            const slot = set.slot_for(key);
            if (i % 2 == 0) set.prefetch_slot(slot, true) else set.prefetch_slot(slot, false);
            const first = if (i % 2 == 0)
                set.insert_at(key, slot, true)
            else
                set.insert_at(key, slot, false);
            try std.testing.expectEqual(InsertStatus.fresh, first);
            inserted += 1;
            const dup = if (i % 2 != 0)
                set.insert_at(key, set.slot_for(key), true)
            else
                set.insert_at(key, set.slot_for(key), false);
            try std.testing.expectEqual(InsertStatus.existing, dup);
        }
        for (0..300) |i| {
            const key: Word = @intCast((i * 2654435761) & 0x7fff_ffff);
            const slot = set.slot_for(key);
            try std.testing.expectEqual(InsertStatus.existing, set.insert_at(key, slot, false));
        }
    }
}

test "parallel AtomicWordSet BFS matches serial across mid-level growth and quotient view" {
    const gpa = std.testing.allocator;
    var inits: [600]u64 = undefined;
    for (&inits, 0..) |*s, i| s.* = @as(u64, i) | (@as(u64, 1) << 39);
    const model: ir.CompiledModel(u64) = .{
        .total_bits = 40,
        .trusted_domains = true,
        .init_states = &inits,
        .bit_rules = .{
            .len = 2,
            .guard_masks = &.{ 1 << 10, 1 << 11, 0, 0 },
            .guard_vals = &.{ 0, 0, 0, 0 },
            .write_keeps = &.{ (@as(u64, 1) << 40) - 1, (@as(u64, 1) << 40) - 1, 0, 0 },
            .write_sets = &.{ 1 << 10, 1 << 11, 0, 0 },
            .action_ids = &.{ 0, 1, 0, 0 },
            .inv_masks = &.{ 0, 0, 0, 0 },
        },
    };
    var serial = try run(u64, gpa, &model, .{
        .check = .{ .workers = 1, .check_deadlock = false },
        .state_capacity = 4096,
    });
    defer serial.deinit(gpa);
    var parallel = try run(u64, gpa, &model, .{
        .check = .{ .workers = 4, .check_deadlock = false },
        .state_capacity = 4096,
        .parallel_frontier_min = 512,
    });
    defer parallel.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 2400), serial.stats.distinct);
    try std.testing.expectEqual(serial.stats.distinct, parallel.stats.distinct);
    try std.testing.expectEqual(serial.stats.generated, parallel.stats.generated);
    try std.testing.expectEqual(serial.stats.depth, parallel.stats.depth);

    var q_inits: [600]u32 = undefined;
    for (&q_inits, 0..) |*s, i| s.* = @intCast(i);
    const q_model: ir.CompiledModel(u32) = .{
        .total_bits = 12,
        .trusted_domains = true,
        .init_states = &q_inits,
        .view = .{ .mask = 0x3ff },
        .bit_rules = .{
            .len = 2,
            .guard_masks = &.{ 1 << 10, 1 << 11, 0, 0 },
            .guard_vals = &.{ 0, 0, 0, 0 },
            .write_keeps = &.{ 0xfff, 0xfff, 0, 0 },
            .write_sets = &.{ 1 << 10, 1 << 11, 0, 0 },
            .action_ids = &.{ 0, 1, 0, 0 },
            .inv_masks = &.{ 0, 0, 0, 0 },
        },
    };
    var qs = try run(u32, gpa, &q_model, .{
        .check = .{ .workers = 1, .check_deadlock = false },
        .state_capacity = 4096,
    });
    defer qs.deinit(gpa);
    var qp = try run(u32, gpa, &q_model, .{
        .check = .{ .workers = 4, .check_deadlock = false },
        .state_capacity = 4096,
        .parallel_frontier_min = 512,
    });
    defer qp.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 600), qs.stats.distinct);
    try std.testing.expectEqual(qs.stats.distinct, qp.stats.distinct);
    try std.testing.expectEqual(qs.stats.generated, qp.stats.generated);
    try std.testing.expectEqual(qs.stats.depth, qp.stats.depth);
}

test "paged bitmap BFS matches serial across parallel workers and outdegree accumulator" {
    const gpa = std.testing.allocator;
    var inits: [700]u32 = undefined;
    for (&inits, 0..) |*s, i| s.* = @as(u32, @intCast(i)) | (@as(u32, 1) << 28);
    const model: ir.CompiledModel(u32) = .{
        .total_bits = 29,
        .trusted_domains = true,
        .init_states = &inits,
        .bit_rules = .{
            .len = 2,
            .guard_masks = &.{ 1 << 10, 1 << 11, 0, 0 },
            .guard_vals = &.{ 0, 0, 0, 0 },
            .write_keeps = &.{ (@as(u32, 1) << 29) - 1, (@as(u32, 1) << 29) - 1, 0, 0 },
            .write_sets = &.{ 1 << 10, 1 << 11, 0, 0 },
            .action_ids = &.{ 0, 1, 0, 0 },
            .inv_masks = &.{ 0, 0, 0, 0 },
        },
    };
    var serial = try run(u32, gpa, &model, .{
        .check = .{ .workers = 1, .check_deadlock = false },
        .state_capacity = 4096,
    });
    defer serial.deinit(gpa);
    var parallel = try run(u32, gpa, &model, .{
        .check = .{ .workers = 4, .check_deadlock = false },
        .state_capacity = 4096,
        .parallel_frontier_min = 512,
    });
    defer parallel.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 2800), serial.stats.distinct);
    try std.testing.expectEqual(serial.stats.distinct, parallel.stats.distinct);
    try std.testing.expectEqual(serial.stats.generated, parallel.stats.generated);
    try std.testing.expectEqual(serial.stats.depth, parallel.stats.depth);
    try std.testing.expectEqual(serial.stats.outdegree.min, parallel.stats.outdegree.min);
    try std.testing.expectEqual(serial.stats.outdegree.max, parallel.stats.outdegree.max);
}

test "adaptive thresholds avoid spawning workers on tiny frontiers while matching serial" {
    const gpa = std.testing.allocator;
    var inits: [600]u32 = undefined;
    for (&inits, 0..) |*s, i| s.* = @intCast(i);
    const model: ir.CompiledModel(u32) = .{
        .total_bits = 12,
        .trusted_domains = true,
        .init_states = &inits,
        .bit_rules = .{
            .len = 2,
            .guard_masks = &.{ 1 << 10, 1 << 11, 0, 0 },
            .guard_vals = &.{ 0, 0, 0, 0 },
            .write_keeps = &.{ 0xfff, 0xfff, 0, 0 },
            .write_sets = &.{ 1 << 10, 1 << 11, 0, 0 },
            .action_ids = &.{ 0, 1, 0, 0 },
            .inv_masks = &.{ 0, 0, 0, 0 },
        },
    };
    var serial = try run(u32, gpa, &model, .{
        .check = .{ .workers = 1, .check_deadlock = false },
        .state_capacity = 4096,
    });
    defer serial.deinit(gpa);
    var auto_res = try run(u32, gpa, &model, .{
        .check = .{ .workers = 4, .auto_workers = true, .check_deadlock = false },
        .state_capacity = 4096,
    });
    defer auto_res.deinit(gpa);
    try std.testing.expectEqual(@as(u64, 2400), serial.stats.distinct);
    try expect_stats_equal(serial.stats, auto_res.stats);
}

test "wave30: rolling frontier matches keep_states outdegree and enforces state_capacity" {
    const gpa = std.testing.allocator;
    var inits = [_]u64{@as(u64, 1) << 39};
    const model: ir.CompiledModel(u64) = .{
        .total_bits = 40,
        .trusted_domains = true,
        .init_states = &inits,
        .bit_rules = .{
            .len = 2,
            .guard_masks = &.{ 0xff, 0xff, 0, 0 },
            .guard_vals = &.{ 0, 1, 1, 1 },
            .write_keeps = &.{
                ((@as(u64, 1) << 40) - 1) & ~@as(u64, 0xff),
                ((@as(u64, 1) << 40) - 1) & ~@as(u64, 0xff),
                0,
                0,
            },
            .write_sets = &.{ 1, 2, 0, 0 },
            .action_ids = &.{ 0, 1, 0, 0 },
            .inv_masks = &.{ 0, 0, 0, 0 },
        },
    };
    const no_dl: types.CheckOptions = .{ .check_deadlock = false };
    var kept = try run(u64, gpa, &model, .{ .keep_states = true, .check = no_dl });
    defer kept.deinit(gpa);
    var rolled = try run(u64, gpa, &model, .{ .keep_states = false, .check = no_dl });
    defer rolled.deinit(gpa);
    try std.testing.expectEqual(kept.stats.distinct, rolled.stats.distinct);
    try std.testing.expectEqual(kept.stats.generated, rolled.stats.generated);
    try std.testing.expectEqual(kept.stats.outdegree.min, rolled.stats.outdegree.min);
    try std.testing.expectEqual(kept.stats.outdegree.max, rolled.stats.outdegree.max);
    try std.testing.expectEqual(@as(usize, 0), rolled.all_states.len);
    try std.testing.expectError(
        error.Bail,
        run(u64, gpa, &model, .{ .state_capacity = 2, .check = no_dl }),
    );
}

test "AtomicWordSet duplicate-at-threshold avoids spurious grow and Bail" {
    const gpa = std.testing.allocator;
    var set = try AtomicWordSet(u64).init(gpa, 256);
    defer set.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 320), set.threshold);
    for (0..set.threshold) |i| {
        const key: u64 = (@as(u64, 1) << 39) | @as(u64, @intCast(i));
        const slot = set.slot_for(key);
        try std.testing.expect(!set.contains_at(key, slot, false));
        try std.testing.expectEqual(InsertStatus.fresh, set.insert_at(key, slot, false));
        try std.testing.expect(set.contains_at(key, slot, false));
    }
    try std.testing.expectEqual(@as(u32, 0), set.grows);

    // Model with exactly 320 distinct states (= initial AtomicWordSet threshold for state_cap=320):
    // every transition produces duplicates once all 320 states are reached.
    var inits: [320]u64 = undefined;
    for (&inits, 0..) |*s, i| s.* = (@as(u64, 1) << 39) | @as(u64, @intCast(i));
    const model: ir.CompiledModel(u64) = .{
        .total_bits = 40,
        .trusted_domains = true,
        .init_states = &inits,
        .bit_rules = .{
            .len = 2,
            .guard_masks = &.{ 0, 0, 0, 0 },
            .guard_vals = &.{ 0, 0, 0, 0 },
            .write_keeps = &.{ 0, 0, 0, 0 },
            .write_sets = &.{ inits[0], inits[319], 0, 0 },
            .action_ids = &.{ 0, 1, 0, 0 },
            .inv_masks = &.{ 0, 0, 0, 0 },
        },
    };
    var res = try run(u64, gpa, &model, .{
        .check = .{ .workers = 1, .check_deadlock = false },
        .state_capacity = 320,
    });
    defer res.deinit(gpa);
    try std.testing.expectEqual(@as(u64, 320), res.stats.distinct);
    try std.testing.expectEqual(types.SubTier.bitpack_atomic, res.stats.perf.subtier);
    try std.testing.expectEqual(@as(u32, 0), res.stats.perf.table_grows);
}

test "SYMMETRY + VIEW bails on non-invariant or parts view and allows invariant mask view" {
    const gpa = std.testing.allocator;
    // Bit 0..1: symmetric 2-element field {0, 1}; bit 2..3: symmetry-invariant counter {0..3}.
    const sym_ops = [_]ir.SymOp{
        .{ .enum_field = .{
            .field = .{ .offset = 0, .width = 2, .max_code = 1 },
            .table_start = 0,
            .domain_len = 2,
        } },
    };
    const sym_maps = [_]u16{ 1, 0 };
    const sym: ir.SymmetrySpec(u32) = .{
        .invariant_mask = 0b1100,
        .perm_count = 1,
        .ops = &sym_ops,
        .maps = &sym_maps,
    };
    const base_model: ir.CompiledModel(u32) = .{
        .total_bits = 4,
        .trusted_domains = true,
        .init_states = &.{ 0b0000, 0b0001, 0b0100, 0b0101 },
        .symmetry = sym,
        .bit_rules = .{
            .len = 1,
            .guard_masks = &.{ 0, 0, 0, 0 },
            .guard_vals = &.{ 0, 0, 0, 0 },
            .write_keeps = &.{ 0b1111, 0, 0, 0 },
            .write_sets = &.{ 0, 0, 0, 0 },
            .action_ids = &.{ 0, 0, 0, 0 },
            .inv_masks = &.{ 0, 0, 0, 0 },
        },
    };
    // 1. Invariant mask view (bits 2..3 only) is sound: 4 states collapse to 2 distinct keys.
    var inv_view = base_model;
    inv_view.view = .{ .mask = 0b1100 };
    var ok_res = try run(u32, gpa, &inv_view, .{ .check = .{ .check_deadlock = false } });
    defer ok_res.deinit(gpa);
    try std.testing.expectEqual(@as(u64, 2), ok_res.stats.distinct);

    // 2. Non-invariant mask view (touches symmetric bits 0..1) bails cleanly to general BFS.
    var non_inv = base_model;
    non_inv.view = .{ .mask = 0b0011 };
    try std.testing.expectError(
        error.Bail,
        run(u32, gpa, &non_inv, .{ .check = .{ .check_deadlock = false } }),
    );

    // 3. Composite `.parts` view with SYMMETRY bails cleanly to general BFS.
    const view_ops = [_]ir.BytecodeOp(u32){.{ .push = 0 }};
    const parts = [_]ir.ViewPart{.{
        .ops = .{ .start = 0, .len = 1 },
        .field = .{ .offset = 0, .width = 2, .max_code = 3 },
    }};
    var parts_view = base_model;
    parts_view.ops = &view_ops;
    parts_view.view = .{ .parts = &parts };
    try std.testing.expectError(
        error.Bail,
        run(u32, gpa, &parts_view, .{ .check = .{ .check_deadlock = false } }),
    );
}

test "non-power-of-two workers (3 and 12) match serial across sharded, atomic, and rolling" {
    const gpa = std.testing.allocator;
    if (comptime !is_wasm) {
        const cpus = try cpu_count();
        if (cpus >= 3) {
            try std.testing.expectEqual(@as(u32, 3), try worker_count(.{ .workers = 3 }));
        }
        if (cpus >= 12) {
            try std.testing.expectEqual(@as(u32, 12), try worker_count(.{ .workers = 12 }));
        }
    }

    // 1. Atomic u64 (40 bits, multi-level ping-pong rolling vs keep_states) with w=3 and w=12.
    var inits64: [600]u64 = undefined;
    for (&inits64, 0..) |*s, i| s.* = @as(u64, i) | (@as(u64, 1) << 39);
    const model64: ir.CompiledModel(u64) = .{
        .total_bits = 40,
        .trusted_domains = true,
        .init_states = &inits64,
        .bit_rules = .{
            .len = 2,
            .guard_masks = &.{ 1 << 10, 1 << 11, 0, 0 },
            .guard_vals = &.{ 0, 0, 0, 0 },
            .write_keeps = &.{ (@as(u64, 1) << 40) - 1, (@as(u64, 1) << 40) - 1, 0, 0 },
            .write_sets = &.{ 1 << 10, 1 << 11, 0, 0 },
            .action_ids = &.{ 0, 1, 0, 0 },
            .inv_masks = &.{ 0, 0, 0, 0 },
        },
    };
    var s64 = try run(u64, gpa, &model64, .{
        .check = .{ .workers = 1, .check_deadlock = false },
        .state_capacity = 4096,
        .keep_states = true,
    });
    defer s64.deinit(gpa);
    for ([_]u32{ 3, 12 }) |w| {
        var p64 = try run(u64, gpa, &model64, .{
            .check = .{ .workers = w, .check_deadlock = false },
            .state_capacity = 4096,
            .parallel_frontier_min = 512,
        });
        defer p64.deinit(gpa);
        try expect_stats_equal(s64.stats, p64.stats);
        try std.testing.expectEqual(@as(usize, 0), p64.all_states.len);
    }

    // 2. Sharded StaticHashSet with record_graph=true (deterministic graph) & u128 rolling mode.
    var inits128: [600]u128 = undefined;
    for (&inits128, 0..) |*s, i| s.* = @as(u128, i) | (@as(u128, 1) << 80);
    const mask128: u128 = (@as(u128, 1) << 81) - 1;
    const model128: ir.CompiledModel(u128) = .{
        .total_bits = 81,
        .trusted_domains = true,
        .init_states = &inits128,
        .bit_rules = .{
            .len = 2,
            .guard_masks = &.{ 1 << 10, 1 << 11, 0, 0 },
            .guard_vals = &.{ 0, 0, 0, 0 },
            .write_keeps = &.{ mask128, mask128, 0, 0 },
            .write_sets = &.{ 1 << 10, 1 << 11, 0, 0 },
            .action_ids = &.{ 0, 1, 0, 0 },
            .inv_masks = &.{ 0, 0, 0, 0 },
        },
    };
    var sg = try run(u128, gpa, &model128, .{
        .check = .{ .workers = 1, .record_graph = true, .check_deadlock = false },
        .state_capacity = 4096,
        .scatter_capacity = 256,
        .parallel_frontier_min = 512,
    });
    defer sg.deinit(gpa);
    for ([_]u32{ 3, 12 }) |w| {
        var pg = try run(u128, gpa, &model128, .{
            .check = .{ .workers = w, .record_graph = true, .check_deadlock = false },
            .state_capacity = 4096,
            .scatter_capacity = 256,
            .parallel_frontier_min = 512,
        });
        defer pg.deinit(gpa);
        try expect_stats_equal(sg.stats, pg.stats);
        try std.testing.expectEqualDeep(sg.all_states, pg.all_states);
        try std.testing.expectEqualDeep(sg.graph.?, pg.graph.?);

        var pr = try run(u128, gpa, &model128, .{
            .check = .{ .workers = w, .check_deadlock = false },
            .state_capacity = 4096,
            .scatter_capacity = 256,
            .parallel_frontier_min = 512,
        });
        defer pr.deinit(gpa);
        try expect_stats_equal(sg.stats, pr.stats);
        try std.testing.expectEqual(@as(usize, 0), pr.all_states.len);
    }
}
