//! Pool lifecycle: init/deinit, worker clones, scratch marks, snapshots, error text.
const std = @import("std");
const assert = std.debug.assert;
const intern = @import("intern.zig");
const mem_util = @import("mem_util.zig");
const value = @import("value.zig");

const ValuePool = value.ValuePool;
const truncate_list = value.truncate_list;
const ValueId = value.ValueId;
const none = value.none;
const arena_entries_max = value.arena_entries_max;
const small_int_min = value.small_int_min;
const small_int_count = value.small_int_count;
const false_id = value.false_id;
const true_id = value.true_id;
const empty_tuple_id = value.empty_tuple_id;
const empty_set_id = value.empty_set_id;
const small_int_base = value.small_int_base;
const small_int_end = value.small_int_end;
const Error = value.Error;
const Tag = value.Tag;
const Entry = value.Entry;
const Fp128 = value.Fp128;
const Arena = value.Arena;
const PoolScratchMark = value.PoolScratchMark;
const int_fp = ValuePool.int_fp;
const is_scratch = ValuePool.is_scratch;

/// Flat open-addressed hash map with O(1) epoch-stamped reset (zero `@memset` on clear).
pub noinline fn EpochMap(K: type, V: type) type {
    return struct {
        const Self = @This();
        const Slot = struct {
            key: K = undefined,
            val: V = undefined,
            epoch: u32 = 0,
        };

        pub const EntryItem = struct {
            key: K,
            val: V,
        };

        pub const Iterator = struct {
            slots: []const Slot,
            epoch: u32,
            idx: usize = 0,

            pub fn next(self: *Iterator) ?EntryItem {
                assert(self.epoch != 0);
                assert(self.idx <= self.slots.len);
                while (self.idx < self.slots.len) {
                    const s = self.slots[self.idx];
                    self.idx += 1;
                    if (s.epoch == self.epoch) return .{ .key = s.key, .val = s.val };
                }
                return null;
            }
        };

        slots: []Slot = &.{},
        mask: usize = 0,
        epoch: u32 = 1,
        len: u32 = 0,

        pub const empty: Self = .{};

        pub fn deinit(self: *Self, gpa: std.mem.Allocator) void {
            assert(self.slots.len == 0 or self.mask + 1 == self.slots.len);
            assert(self.len <= self.slots.len);
            if (self.slots.len > 0) gpa.free(self.slots);
            self.* = .empty;
        }

        pub fn clear(self: *Self) void {
            assert(self.slots.len == 0 or self.mask + 1 == self.slots.len);
            assert(self.len <= self.slots.len);
            if (self.len == 0) return;
            self.len = 0;
            if (self.epoch == std.math.maxInt(u32)) {
                for (self.slots) |*s| s.epoch = 0;
                self.epoch = 1;
            } else {
                self.epoch += 1;
            }
        }

        pub fn count(self: *const Self) u32 {
            assert(self.slots.len == 0 or self.mask + 1 == self.slots.len);
            assert(self.len <= self.slots.len);
            return self.len;
        }

        pub fn allocated_bytes(self: *const Self) usize {
            assert(self.slots.len == 0 or self.mask + 1 == self.slots.len);
            assert(self.len <= self.slots.len);
            return self.slots.len * @sizeOf(Slot);
        }

        pub fn trim_if_over(self: *Self, gpa: std.mem.Allocator, max_bytes: usize) void {
            assert(self.slots.len == 0 or self.mask + 1 == self.slots.len);
            assert(self.len == 0);
            if (self.allocated_bytes() > max_bytes) self.deinit(gpa);
        }

        pub fn iterator(self: *const Self) Iterator {
            assert(self.epoch != 0);
            assert(self.len <= self.slots.len);
            return .{ .slots = self.slots, .epoch = self.epoch };
        }

        inline fn slot_index(key: K, mask: usize) usize {
            assert(mask >= 15);
            comptime assert(@bitSizeOf(u64) == 64);
            var h: u64 = 0x9E37_79B9_7F4A_7C15;
            switch (@typeInfo(K)) {
                .int => h = @as(u64, @intCast(key)),
                .@"struct" => |st| {
                    inline for (st.field_names) |fname| {
                        const fv: u64 = @intCast(@field(key, fname));
                        h = (h ^ fv) *% 0xBF58_476D_1CE4_E5B9;
                        h ^= h >> 27;
                    }
                },
                else => @compileError("EpochMap requires integer or integer-field struct key"),
            }
            h ^= h >> 30;
            h *%= 0xBF58_476D_1CE4_E5B9;
            h ^= h >> 27;
            return @intCast(h & mask);
        }

        pub inline fn get(self: *const Self, key: K) ?V {
            assert(self.epoch != 0);
            if (self.len == 0) return null;
            const mask = self.mask;
            assert(mask + 1 == self.slots.len);
            var i = slot_index(key, mask);
            var probes: usize = 0;
            while (probes < self.slots.len) : (probes += 1) {
                const s = self.slots[i];
                if (s.epoch != self.epoch) return null;
                if (std.meta.eql(s.key, key)) return s.val;
                i = (i + 1) & mask;
            }
            return null;
        }

        pub inline fn contains(self: *const Self, key: K) bool {
            assert(self.epoch != 0);
            assert(self.len <= self.slots.len);
            return self.get(key) != null;
        }

        pub fn put(self: *Self, gpa: std.mem.Allocator, key: K, val: V) error{OutOfMemory}!void {
            assert(self.epoch != 0);
            assert(self.len <= self.slots.len);
            if (self.slots.len == 0 or (@as(usize, self.len) + 1) * 5 > self.slots.len * 3) {
                try self.grow(gpa);
            }
            const mask = self.mask;
            var i = slot_index(key, mask);
            var probes: usize = 0;
            while (probes < self.slots.len) : (probes += 1) {
                const s = &self.slots[i];
                if (s.epoch != self.epoch) {
                    s.* = .{ .key = key, .val = val, .epoch = self.epoch };
                    self.len += 1;
                    return;
                }
                if (std.meta.eql(s.key, key)) {
                    s.val = val;
                    return;
                }
                i = (i + 1) & mask;
            }
            unreachable;
        }

        fn grow(self: *Self, gpa: std.mem.Allocator) error{OutOfMemory}!void {
            assert(self.slots.len == 0 or std.math.isPowerOfTwo(self.slots.len));
            assert(self.len <= self.slots.len);
            const new_cap: usize = if (self.slots.len == 0) 16 else self.slots.len * 2;
            const new_slots = try gpa.alloc(Slot, new_cap);
            for (new_slots) |*s| s.epoch = 0;
            const mask = new_cap - 1;
            var copied: u32 = 0;
            for (self.slots) |old| {
                if (old.epoch != self.epoch) continue;
                var i = slot_index(old.key, mask);
                while (new_slots[i].epoch != 0) i = (i + 1) & mask;
                new_slots[i] = .{ .key = old.key, .val = old.val, .epoch = 1 };
                copied += 1;
            }
            assert(copied == self.len);
            if (self.slots.len > 0) gpa.free(self.slots);
            self.slots = new_slots;
            self.mask = mask;
            self.epoch = 1;
        }
    };
}

pub fn init_in_place(
    target: *ValuePool,
    gpa: std.mem.Allocator,
    strings: *intern.StringPool,
) !void {
    assert(strings.buckets.items.len == @as(usize, strings.mask) + 1);
    reset_blank(target, gpa, strings);
    errdefer target.deinit();
    try target.buckets.resize(gpa, 1024);
    @memset(target.buckets.items, none);
    try init_constants(target);
    assert(target.empty_set != none);
    assert(target.consistent());
}

/// Overwrites `target` with an empty pool (no entries, buckets, constants) bound to `strings`.
fn reset_blank(target: *ValuePool, gpa: std.mem.Allocator, strings: *intern.StringPool) void {
    assert(strings.buckets.items.len == @as(usize, strings.mask) + 1);
    assert(std.math.isPowerOfTwo(strings.buckets.items.len));
    target.* = .{
        .gpa = gpa,
        .strings = strings,
        .arenas = .{ .{}, .{} },
        .buckets = .empty,
        .bucket_used = 0,
        .small_ints = .empty,
        .str_vals = .empty,
        .model_vals = .empty,
        .str_hashes = .empty,
        .bool_ids = .{ none, none },
        .inf_ids = .{ none, none, none, none, none },
        .empty_tuple = none,
        .empty_set = none,
        .err_msg = .empty,
        .cmp_stack = .empty,
        .eq_stack = .empty,
        .mem_stack = .empty,
        .ens_stack = .empty,
        .fp_stack = .empty,
        .fmt_stack = .empty,
        .pro_stack = .empty,
        .pro_map = .empty,
        .sort_tmp = .empty,
        .sort_buf = .empty,
        .gen_idx = .empty,
        .gen_kids = .empty,
        .mat_out = .empty,
        .kid_buf = .empty,
        .set_scratch = .empty,
    };
}

fn init_constants(self: *ValuePool) Error!void {
    assert(self.arenas[0].entries.items.len == 0);
    const t: Entry = .{ .tag = .bool_v, .deep = true, .prep = true };
    self.bool_ids[0] = try self.alloc(.perm, t, &.{});
    self.bool_ids[1] = try self.alloc(
        .perm,
        .{ .tag = .bool_v, .i = 1, .deep = true, .prep = true },
        &.{},
    );
    self.empty_tuple = try self.alloc(
        .perm,
        .{ .tag = .tuple, .deep = true, .prep = true },
        &.{},
    );
    self.empty_set = try self.alloc(
        .perm,
        .{ .tag = .set_enum, .deep = true, .prep = true },
        &.{},
    );
    for (&self.inf_ids, 0..) |*slot_id, k| {
        const tags = [_]Tag{ .inf_nat, .inf_int, .inf_real, .inf_string, .any_set };
        slot_id.* = try self.alloc(
            .perm,
            .{ .tag = tags[k], .fin = false, .deep = true, .prep = true },
            &.{},
        );
    }
    try self.small_ints.resize(self.gpa, small_int_count);
    var k: u32 = 0;
    while (k < small_int_count) : (k += 1) {
        const v: i64 = small_int_min + @as(i64, k);
        const e: Entry = .{ .tag = .int_v, .i = v, .deep = true, .prep = true };
        const id = try self.alloc(.perm, e, &.{});
        self.small_ints.items[k] = id;
        self.arenas[0].fps.items[id] = int_fp(v);
    }
    self.arenas[0].fps.items[self.bool_ids[0]] = .{ .lo = 2, .hi = 0x9E37_79B9_7F4A_7C15 };
    self.arenas[0].fps.items[self.bool_ids[1]] = .{ .lo = 3, .hi = 0xB7E1_5162_8AED_2A6B };
    self.arenas[0].fps.items[self.empty_tuple] = try self.fp_compute(self.empty_tuple);
    self.arenas[0].fps.items[self.empty_set] = try self.fp_compute(self.empty_set);
    assert(self.bool_ids[0] == false_id);
    assert(self.bool_ids[1] == true_id);
    assert(self.empty_tuple == empty_tuple_id);
    assert(self.empty_set == empty_set_id);
    assert(self.small_ints.items.len == small_int_count);
    assert(self.small_ints.items[0] == small_int_base);
    assert(self.small_ints.items[small_int_count - 1] + 1 == small_int_end);
}

pub fn deinit(self: *ValuePool) void {
    assert(self.consistent());
    assert(self.buckets.items.len == 0 or std.math.isPowerOfTwo(self.buckets.items.len));
    const gpa = self.gpa;
    self.arenas[0].deinit(gpa);
    deinit_local(self);
}

/// Frees everything a pool owns besides the permanent arena (a worker pool's buckets and
/// small ints are empty, so freeing them here is a no-op for it).
fn deinit_local(self: *ValuePool) void {
    const gpa = self.gpa;
    assert(self.arenas[1].entries.items.len <= arena_entries_max);
    assert(self.small_ints_ro.len == 0 or self.shared_perm != null);
    self.arenas[1].deinit(gpa);
    mem_util.deinit_fields(self, gpa);
    inline for (.{
        &self.pro_map, &self.worker_enums, &self.worker_fps, &self.worker_flags,
    }) |map| map.deinit(gpa);
}

/// Initializes a thread-local worker `ValuePool` sharing `master`'s permanent arena read-only.
pub fn init_worker(
    target: *ValuePool,
    gpa: std.mem.Allocator,
    master: *const ValuePool,
) error{OutOfMemory}!void {
    assert(master.consistent());
    assert(master.shared_perm == null);
    reset_blank(target, gpa, master.strings);
    target.bool_ids = master.bool_ids;
    target.inf_ids = master.inf_ids;
    target.empty_tuple = master.empty_tuple;
    target.empty_set = master.empty_set;
    target.shared_perm = &master.arenas[0];
    target.shared_perm_pool = master;
    target.small_ints_ro = master.small_ints.items;
    target.perm_lazy_end = master.perm_lazy_end;
    errdefer target.deinit_worker();
    try target.str_vals.appendSlice(gpa, master.str_vals.items);
    try target.model_vals.appendSlice(gpa, master.model_vals.items);
    try target.str_hashes.appendSlice(gpa, master.str_hashes.items);
    assert(target.consistent());
}

pub fn deinit_worker(self: *ValuePool) void {
    assert(self.shared_perm != null);
    assert(self.arenas[0].entries.items.len == 0);
    deinit_local(self);
}

/// Re-binds read-only arenas before a parallel BFS level.
pub fn sync_worker(
    self: *ValuePool,
    master: *const ValuePool,
    curr: ?*const Arena,
) error{OutOfMemory}!void {
    assert(self.shared_perm != null);
    assert(master.shared_perm == null);
    self.shared_perm = &master.arenas[0];
    self.shared_perm_pool = master;
    self.shared_curr = curr;
    self.curr_entries = if (curr) |c| @intCast(c.entries.items.len) else 0;
    self.perm_lazy_end = master.perm_lazy_end;
    self.need_serial = false;
    self.demand = none;
    self.scratch_epoch +%= 1;
    if (master.str_vals.items.len > self.str_vals.items.len) {
        self.str_vals.clearRetainingCapacity();
        try self.str_vals.appendSlice(self.gpa, master.str_vals.items);
    }
    if (master.model_vals.items.len > self.model_vals.items.len) {
        self.model_vals.clearRetainingCapacity();
        try self.model_vals.appendSlice(self.gpa, master.model_vals.items);
    }
    if (master.str_hashes.items.len > self.str_hashes.items.len) {
        self.str_hashes.clearRetainingCapacity();
        try self.str_hashes.appendSlice(self.gpa, master.str_hashes.items);
    }
}

/// The parallel arrays of both arenas agree (checked at every function boundary).
pub fn consistent(self: *const ValuePool) bool {
    comptime assert(@typeInfo(@TypeOf(self.arenas)).array.len == 2);
    assert(self.arenas[0].entries.items.len <= arena_entries_max);
    assert(self.arenas[1].entries.items.len <= arena_entries_max);
    for (self.arenas) |ar| {
        if (ar.entries.items.len != ar.fps.items.len) return false;
        if (ar.entries.items.len != ar.enums.items.len) return false;
    }
    return self.err_msg.items.len <= std.math.maxInt(u32);
}

/// Forgets every scratch value. Ids of scratch values become invalid.
pub fn reset_scratch(self: *ValuePool) void {
    assert(self.cmp_stack.items.len == 0);
    assert(self.ens_stack.items.len == 0);
    assert(self.mem_stack.items.len == 0);
    self.demand = none;
    self.scratch_epoch +%= 1;
    self.scratch_lazy_end = 0;
    self.scratch_rewind_depth = 0;
    self.scratch_mark_entries = 0;
    truncate_list(&self.scratch_enum_dirty, 0);
    self.arenas[1].reset();
    self.worker_enums.clear();
    self.worker_fps.clear();
    self.worker_flags.clear();
}

/// Captures a scratch-arena watermark so a loop body can reclaim temporary allocations.
pub fn push_scratch_mark(self: *ValuePool) PoolScratchMark {
    assert(self.shared_curr == null or self.shared_perm != null);
    assert(self.arenas[1].entries.items.len <= arena_entries_max);
    const entries: u32 = @intCast(self.arenas[1].entries.items.len);
    const mark: PoolScratchMark = .{
        .entries = entries,
        .ids = @intCast(self.arenas[1].ids.items.len),
        .lazy_end = self.scratch_lazy_end,
        .dirty_len = @intCast(self.scratch_enum_dirty.items.len),
        .prev_mark_entries = self.scratch_mark_entries,
    };
    self.scratch_rewind_depth += 1;
    self.scratch_mark_entries = entries;
    return mark;
}

/// Advances an active scratch watermark forward to keep newly built values alive.
pub fn advance_scratch_mark(self: *ValuePool, mark: *PoolScratchMark) void {
    assert(self.shared_perm == null);
    assert(self.scratch_rewind_depth > 0);
    const entries: u32 = @intCast(self.arenas[1].entries.items.len);
    assert(entries >= mark.entries);
    mark.entries = entries;
    mark.ids = @intCast(self.arenas[1].ids.items.len);
    mark.lazy_end = self.scratch_lazy_end;
    mark.dirty_len = @intCast(self.scratch_enum_dirty.items.len);
    self.scratch_mark_entries = entries;
}

/// Pops an active scratch watermark without rewinding.
pub fn pop_scratch_mark(self: *ValuePool, mark: PoolScratchMark) void {
    assert(self.shared_curr == null or self.shared_perm != null);
    assert(self.scratch_rewind_depth > 0);
    self.scratch_rewind_depth -= 1;
    self.scratch_mark_entries = mark.prev_mark_entries;
    if (self.scratch_rewind_depth == 0) truncate_list(&self.scratch_enum_dirty, 0);
}

/// Rewinds scratch arena allocations back to `mark`, restoring any pre-mark lazy flags/enums.
pub fn rewind_scratch(self: *ValuePool, mark: PoolScratchMark) void {
    assert(self.shared_curr == null or self.shared_perm != null);
    assert(mark.entries <= self.arenas[1].entries.items.len);
    assert(mark.ids <= self.arenas[1].ids.items.len);
    assert(mark.dirty_len <= self.scratch_enum_dirty.items.len);
    const ar = &self.arenas[1];
    truncate_list(&ar.entries, mark.entries);
    truncate_list(&ar.fps, mark.entries);
    truncate_list(&ar.enums, mark.entries);
    truncate_list(&ar.ids, mark.ids);
    var i = self.scratch_enum_dirty.items.len;
    while (i > mark.dirty_len) {
        i -= 1;
        const rec = self.scratch_enum_dirty.items[i];
        if (rec.slot < mark.entries) {
            ar.entries.items[rec.slot].deep = rec.deep;
            ar.entries.items[rec.slot].prep = rec.prep;
            const ev = ar.enums.items[rec.slot];
            if (ev != none and is_scratch(ev) and self.local_slot(ev) >= mark.entries) {
                ar.enums.items[rec.slot] = none;
            }
        }
    }
    truncate_list(&self.scratch_enum_dirty, mark.dirty_len);
    self.scratch_lazy_end = mark.lazy_end;
    self.scratch_mark_entries = mark.entries;
    // A worker can cache enumerations of read-only inputs in its private arena.
    // Invalidate those overlays before a recycled scratch ID can be observed.
    if (self.shared_perm != null) {
        self.worker_enums.clear();
        self.worker_flags.clear();
        self.worker_fps.clear();
    }
    self.scratch_epoch +%= 1;
}

pub fn note_scratch_dirty(self: *ValuePool, x: ValueId) error{OutOfMemory}!void {
    assert(x != none);
    if (self.scratch_rewind_depth == 0 or !is_scratch(x)) return;
    assert(!self.is_readonly_id(x));
    const slot_idx = self.local_slot(x);
    if (slot_idx >= self.scratch_mark_entries) return;
    const e = self.arenas[1].entries.items[slot_idx];
    try self.scratch_enum_dirty.append(self.gpa, .{
        .slot = slot_idx,
        .deep = e.deep,
        .prep = e.prep,
    });
}

pub fn scratch_count(self: *const ValuePool) u32 {
    assert(self.arenas[1].entries.items.len <= arena_entries_max);
    assert(self.arenas[1].entries.items.len == self.arenas[1].fps.items.len);
    return @intCast(self.arenas[1].entries.items.len);
}

pub fn perm_count(self: *const ValuePool) u32 {
    assert(self.arenas[0].entries.items.len <= arena_entries_max);
    assert(self.arenas[0].entries.items.len >= 4);
    return @intCast(self.arenas[0].entries.items.len);
}

/// Frozen snapshot of the permanent arena taken once at model preparation time so repeated
/// runs against one prepared `Model` can restore bit-identical state without allocating.
pub const PermSnapshot = struct {
    entries: []Entry,
    fps: []Fp128,
    enums: []ValueId,
    ids_len: u32,
    buckets: []u32,
    bucket_used: u32,
    str_vals: []ValueId,
    model_vals: []ValueId,
    str_hashes: []Fp128,
    perm_lazy_end: u32,

    pub fn deinit(self: *PermSnapshot, gpa: std.mem.Allocator) void {
        assert(self.entries.len == self.fps.len);
        assert(self.entries.len == self.enums.len);
        gpa.free(self.entries);
        gpa.free(self.fps);
        gpa.free(self.enums);
        gpa.free(self.buckets);
        gpa.free(self.str_vals);
        gpa.free(self.model_vals);
        gpa.free(self.str_hashes);
        self.* = undefined;
    }
};

/// Captures the frozen permanent arena and lookup tables for infallible repeated reuse.
pub fn capture_perm_snapshot(
    self: *const ValuePool,
    gpa: std.mem.Allocator,
) error{OutOfMemory}!PermSnapshot {
    assert(self.consistent());
    assert(self.shared_perm == null);
    const perm = &self.arenas[0];
    const entries = try gpa.dupe(Entry, perm.entries.items);
    errdefer gpa.free(entries);
    const fps = try gpa.dupe(Fp128, perm.fps.items);
    errdefer gpa.free(fps);
    const enums = try gpa.dupe(ValueId, perm.enums.items);
    errdefer gpa.free(enums);
    const buckets = try gpa.dupe(u32, self.buckets.items);
    errdefer gpa.free(buckets);
    const str_vals = try gpa.dupe(ValueId, self.str_vals.items);
    errdefer gpa.free(str_vals);
    const model_vals = try gpa.dupe(ValueId, self.model_vals.items);
    errdefer gpa.free(model_vals);
    const str_hashes = try gpa.dupe(Fp128, self.str_hashes.items);
    return .{
        .entries = entries,
        .fps = fps,
        .enums = enums,
        .ids_len = @intCast(perm.ids.items.len),
        .buckets = buckets,
        .bucket_used = self.bucket_used,
        .str_vals = str_vals,
        .model_vals = model_vals,
        .str_hashes = str_hashes,
        .perm_lazy_end = self.perm_lazy_end,
    };
}

/// Infallibly restores the permanent arena, hash table, and scratch buffers to `snap`.
pub fn restore_perm_snapshot(self: *ValuePool, snap: *const PermSnapshot) void {
    assert(self.shared_perm == null);
    assert(snap.entries.len <= self.arenas[0].entries.items.len);
    assert(snap.buckets.len <= self.buckets.items.len);
    truncate_list(&self.cmp_stack, 0);
    truncate_list(&self.eq_stack, 0);
    truncate_list(&self.mem_stack, 0);
    truncate_list(&self.ens_stack, 0);
    truncate_list(&self.fp_stack, 0);
    truncate_list(&self.fmt_stack, 0);
    truncate_list(&self.pro_stack, 0);
    self.pro_map.clear();
    self.fault_origin = .ordinary;
    self.fault_operator = null;
    self.fault_wrapper = .direct;
    self.err_msg.clearRetainingCapacity();
    self.demand = none;
    self.reset_scratch();
    const perm = &self.arenas[0];
    truncate_list(&perm.entries, snap.entries.len);
    truncate_list(&perm.fps, snap.fps.len);
    truncate_list(&perm.enums, snap.enums.len);
    truncate_list(&perm.ids, snap.ids_len);
    @memcpy(perm.entries.items, snap.entries);
    @memcpy(perm.fps.items, snap.fps);
    @memcpy(perm.enums.items, snap.enums);
    truncate_list(&self.buckets, snap.buckets.len);
    @memcpy(self.buckets.items, snap.buckets);
    self.bucket_used = snap.bucket_used;
    truncate_list(&self.str_vals, snap.str_vals.len);
    @memcpy(self.str_vals.items, snap.str_vals);
    truncate_list(&self.model_vals, snap.model_vals.len);
    @memcpy(self.model_vals.items, snap.model_vals);
    truncate_list(&self.str_hashes, snap.str_hashes.len);
    @memcpy(self.str_hashes.items, snap.str_hashes);
    self.perm_lazy_end = snap.perm_lazy_end;
    self.enum_cap = 0;
    self.need_serial = false;
    assert(self.consistent());
}

pub fn fail(self: *ValuePool, comptime fmt: []const u8, args: anytype) Error {
    assert(fmt.len > 0);
    self.fault_origin = .ordinary;
    self.fault_operator = null;
    self.fault_wrapper = .direct;
    self.err_msg.clearRetainingCapacity();
    try self.err_msg.print(self.gpa, fmt, args);
    assert(self.err_msg.items.len > 0);
    return error.EvalFailed;
}

/// `prefix`, the value printed in TLC format, then `suffix`, as the current error.
pub fn fail_value(self: *ValuePool, prefix: []const u8, v: ValueId, suffix: []const u8) Error {
    assert(v != none);
    self.msg_reset();
    try self.msg_text(prefix);
    try self.msg_val(v);
    try self.msg_text(suffix);
    assert(self.err_msg.items.len >= prefix.len);
    return error.EvalFailed;
}

pub fn msg_reset(self: *ValuePool) void {
    assert(self.consistent());
    assert(self.err_msg.items.len <= std.math.maxInt(u32));
    self.fault_origin = .ordinary;
    self.fault_operator = null;
    self.fault_wrapper = .direct;
    self.err_msg.clearRetainingCapacity();
}

pub fn msg_text(self: *ValuePool, text: []const u8) Error!void {
    assert(self.consistent());
    assert(text.len <= std.math.maxInt(u32));
    try self.err_msg.appendSlice(self.gpa, text);
}

pub fn msg_print(self: *ValuePool, comptime fmt: []const u8, args: anytype) Error!void {
    assert(fmt.len <= std.math.maxInt(u32));
    assert(fmt.len > 0);
    try self.err_msg.print(self.gpa, fmt, args);
}

pub fn msg_val(self: *ValuePool, v: ValueId) Error!void {
    assert(self.consistent());
    assert(v != none);
    var tmp: std.ArrayList(u8) = .empty;
    defer tmp.deinit(self.gpa);
    try self.format_value(v, &tmp);
    try self.err_msg.appendSlice(self.gpa, tmp.items);
}

pub fn error_text(self: *const ValuePool) []const u8 {
    assert(self.consistent());
    assert(self.err_msg.items.len <= std.math.maxInt(u32));
    return self.err_msg.items;
}

/// Restores `err_msg` after a speculative check; `fail`/`msg_reset` may have cleared
/// and written a shorter message than `saved_len`, so clamp before shrinking.
pub inline fn restore_err_len(self: *ValuePool, saved_len: usize) void {
    assert(self.err_msg.items.len <= std.math.maxInt(u32));
    assert(saved_len <= std.math.maxInt(u32));
    self.err_msg.shrinkRetainingCapacity(@min(saved_len, self.err_msg.items.len));
}
