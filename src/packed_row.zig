//! Tier-2 static shape inference, sub-slot flattening, leaf interning, and packed-ID state rows.
//! Infers fixed variable shapes (scalars, fixed-domain functions, records, fixed tuples) after
//! Init, flattens them into compact `LeafId` (`u32`) rows, computes slot-level 128-bit row
//! fingerprints directly over the flat row, and triggers sound fallback on shape changes.

const std = @import("std");
const assert = std.debug.assert;
const mem_util = @import("mem_util.zig");
const pr_leaf = @import("packed_row_leaf.zig");
const pr_pack = @import("packed_row_pack.zig");
const pr_schema = @import("packed_row_schema.zig");
const pr_types = @import("packed_row_types.zig");
const value = @import("value.zig");

const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const none = value.none;

pub const LeafId = pr_types.LeafId;
pub const leaf_none = pr_types.leaf_none;
pub const local_leaf_bit = pr_types.local_leaf_bit;
pub const shard_leaf_bit = pr_types.shard_leaf_bit;
pub const ephem_leaf_bit = pr_types.ephem_leaf_bit;
pub const leaf_tag_mask = pr_types.leaf_tag_mask;
pub const leaf_idx_mask = pr_types.leaf_idx_mask;
pub const max_global_leaves = pr_types.max_global_leaves;
pub const max_local_leaves = pr_types.max_local_leaves;
pub const max_leaf_shards = pr_types.max_leaf_shards;
pub const max_shard_leaves = pr_types.max_shard_leaves;
pub const is_base_leaf = pr_types.is_base_leaf;
pub const is_shard_leaf = pr_types.is_shard_leaf;
pub const is_ephem_leaf = pr_types.is_ephem_leaf;
pub const make_shard_leaf = pr_types.make_shard_leaf;
pub const leaf_shard_id = pr_types.leaf_shard_id;
pub const leaf_shard_slot = pr_types.leaf_shard_slot;
pub const max_leaf_cache_entries = pr_types.max_leaf_cache_entries;
pub const max_flat_slots = pr_types.max_flat_slots;
pub const SlotMask = pr_types.SlotMask;
pub const slot_mask_empty = pr_types.slot_mask_empty;
pub const slot_mask_all = pr_types.slot_mask_all;
pub const slot_mask_set = pr_types.slot_mask_set;
pub const slot_mask_has = pr_types.slot_mask_has;
pub const slot_mask_disjoint = pr_types.slot_mask_disjoint;
pub const slot_mask_is_all = pr_types.slot_mask_is_all;
pub const slot_mask_single = pr_types.slot_mask_single;
pub const slot_mask_add_range = pr_types.slot_mask_add_range;
pub const max_shape_nodes = pr_types.max_shape_nodes;
pub const max_shape_depth = pr_types.max_shape_depth;
pub const max_dom_len = pr_types.max_dom_len;
pub const max_rec_fields = pr_types.max_rec_fields;
pub const max_vars = pr_types.max_vars;
pub const max_bitset_elems = pr_types.max_bitset_elems;
pub const max_bitset_words = pr_types.max_bitset_words;
pub const max_bitset_univs = pr_types.max_bitset_univs;
pub const PackError = pr_types.PackError;
pub const DomainKind = pr_types.DomainKind;
pub const ShapeKind = pr_types.ShapeKind;
pub const RecBitSlot = pr_types.RecBitSlot;
pub const RecShape = pr_types.RecShape;
pub const BitsetUniv = pr_types.BitsetUniv;
pub const ShapeNode = pr_types.ShapeNode;
pub const ChildStep = pr_types.ChildStep;
pub const pack_bitset_words = pr_types.pack_bitset_words;
pub const materialize_bitset_words = pr_types.materialize_bitset_words;
pub const raw_word_fp = pr_pack.raw_word_fp;

pub const PackedSchema = pr_schema.PackedSchema;

pub const PackedLeafPool = pr_leaf.PackedLeafPool;
pub const WorkerLeafBuf = pr_leaf.WorkerLeafBuf;

pub const pack_node_master = pr_pack.pack_node_master;
pub const LeafInterner = pr_pack.LeafInterner;
pub const pack_node = pr_pack.pack_node;
pub const materialize_node = pr_pack.materialize_node;
pub const slot_term_lo = pr_pack.slot_term_lo;
pub const slot_term_hi = pr_pack.slot_term_hi;
pub const slot_term_u128 = pr_pack.slot_term_u128;
pub const slot_fp_full = pr_pack.slot_fp_full;
pub const SlotStepFp = pr_pack.SlotStepFp;
pub const slot_fp_delta = pr_pack.slot_fp_delta;
pub const slot_fp_delta_plain = pr_pack.slot_fp_delta_plain;

pub fn slot_mask_from_var_mask(schema: *const PackedSchema, vmask: u64) SlotMask {
    assert(schema.active);
    assert(schema.total_slots <= max_flat_slots);
    var out = slot_mask_empty;
    var rem = vmask;
    while (rem != 0) {
        const vi: usize = @intCast(@ctz(rem));
        rem &= rem - 1;
        if (vi >= schema.n_vars) continue;
        slot_mask_add_range(&out, schema.var_slot_start[vi], schema.var_slot_count[vi]);
    }
    return out;
}

// ==================================================================== worker op cache

/// Tiny per-worker L1-resident direct-mapped memo cache for pure permanent-ID leaf operations
/// (`Tail`, `Append`, `SetCup`, `SetDiff`). Entries map `(perm_a, perm_b) -> perm_res` and are
/// strictly read-only safe because permanent IDs in `arenas[0]` are immutable.
pub const WorkerOpCache = struct {
    pub const size: usize = 512;
    pub const mask: usize = size - 1;
    pub const hash_mul_a: u32 = 0x9E37_79B1;
    pub const hash_mul_b: u32 = 0x85EB_CA77;
    pub const hash_mul_op: u32 = 0xC2B2_AE3D;

    pub const Entry = extern struct {
        a: ValueId = none,
        b: ValueId = none,
        res: ValueId = none,
        op: u8 = 0,
        _pad: [3]u8 = .{ 0, 0, 0 },
    };

    comptime {
        assert(@sizeOf(Entry) == 16);
    }

    entries: [size]Entry = @splat(Entry{}),

    pub const op_tail: u8 = 1;
    pub const op_append: u8 = 2;
    pub const op_cup: u8 = 3;
    pub const op_diff: u8 = 4;
    pub const op_cup_elem: u8 = 5;
    pub const op_diff_elem: u8 = 6;

    pub inline fn get(self: *const WorkerOpCache, op: u8, a: ValueId, b: ValueId) ?ValueId {
        assert(op >= 1);
        assert(op <= 6);
        assert(!ValuePool.is_scratch(a));
        const idx = hash_key(op, a, b);
        const e = self.entries[idx];
        if (e.op == op and e.a == a and e.b == b) return e.res;
        return null;
    }

    pub inline fn put(self: *WorkerOpCache, op: u8, a: ValueId, b: ValueId, res: ValueId) void {
        assert(op >= 1);
        assert(op <= 6);
        assert(!ValuePool.is_scratch(a));
        assert(!ValuePool.is_scratch(res));
        const idx = hash_key(op, a, b);
        self.entries[idx] = .{ .op = op, .a = a, .b = b, .res = res };
    }

    pub fn clear(self: *WorkerOpCache) void {
        assert(self.entries.len == size);
        assert(std.math.isPowerOfTwo(size));
        @memset(&self.entries, .{});
    }

    inline fn hash_key(op: u8, a: ValueId, b: ValueId) usize {
        assert(op >= 1);
        assert(op <= 6);
        assert(size == mask + 1);
        const h: u32 = (a *% hash_mul_a) ^ (b *% hash_mul_b) ^ (@as(u32, op) *% hash_mul_op);
        return @intCast((h ^ (h >> 16)) & mask);
    }
};

/// Pure membership test `val in set`; returns `null` when a `filter_set` requires fallback.
pub fn fast_set_mem(pool: *ValuePool, val: ValueId, set: ValueId) value.Error!?bool {
    assert(val != none);
    assert(set != none);
    assert(pool.empty_set != none);
    if (try pool.try_fast_contains(set, val)) |yes| return yes;
    const base = try pool.mem_begin(set, val);
    while (true) {
        switch (try pool.mem_step(base, null)) {
            .done => |b| return b,
            .filter => {
                value.truncate_list(&pool.mem_stack, base);
                return null;
            },
        }
    }
}

pub const max_range_caches: usize = 64;

/// Per-range-set membership cache indexed by global `LeafId`.
/// Populated on the master thread before parallel levels so workers read lock-free.
pub const LeafRangeCache = struct {
    pub const unknown: u8 = 0;
    pub const not_member: u8 = 1;
    pub const is_member: u8 = 2;
    pub const fallback: u8 = 3;

    rows: [max_range_caches]std.ArrayList(u8) = @splat(std.ArrayList(u8).empty),
    num_sets: usize = 0,

    pub const empty: LeafRangeCache = .{};

    pub fn deinit(self: *LeafRangeCache, gpa: std.mem.Allocator) void {
        assert(self.num_sets <= max_range_caches);
        for (&self.rows) |*r| r.deinit(gpa);
        self.* = .empty;
        assert(self.num_sets == 0);
    }

    pub inline fn query(self: *const LeafRangeCache, cache_idx: u16, lid: LeafId) u8 {
        assert(self.num_sets <= max_range_caches);
        if (!pr_types.is_base_leaf(lid)) return unknown;
        if (cache_idx >= self.num_sets) return unknown;
        const row = self.rows[cache_idx].items;
        if (lid >= row.len) return unknown;
        return row[lid];
    }

    /// Populates membership entries for all newly interned global leaves.
    pub fn sync(
        self: *LeafRangeCache,
        gpa: std.mem.Allocator,
        pool: *ValuePool,
        leaves: *const PackedLeafPool,
        range_sets: []const ValueId,
        range_var_masks: *const [max_range_caches]u64,
    ) error{OutOfMemory}!void {
        assert(pool.shared_perm == null);
        assert(range_sets.len <= max_range_caches);
        const n_sets = @min(range_sets.len, max_range_caches);
        const n_leaves: usize = @min(leaves.count(), max_leaf_cache_entries);
        self.num_sets = n_sets;
        if (n_sets == 0 or n_leaves == 0) return;
        const err_len = pool.err_msg.items.len;
        defer pool.restore_err_len(err_len);
        var ri: usize = 0;
        while (ri < n_sets) : (ri += 1) {
            const rset = range_sets[ri];
            const vmask = range_var_masks[ri];
            const row = &self.rows[ri];
            if (row.items.len >= n_leaves) continue;
            const start = row.items.len;
            try row.ensureTotalCapacity(gpa, n_leaves);
            const check_all = n_leaves <= 512;
            var lid: usize = start;
            while (lid < n_leaves) : (lid += 1) {
                if (!check_all and vmask != 0 and
                    (leaves.var_mask_of(@intCast(lid)) & vmask) == 0)
                {
                    row.appendAssumeCapacity(unknown);
                    continue;
                }
                const lvid = leaves.val_of(@intCast(lid));
                const st: u8 = blk: {
                    const m = fast_set_mem(pool, lvid, rset) catch |err| switch (err) {
                        error.OutOfMemory => return error.OutOfMemory,
                        error.EvalFailed => {
                            pool.restore_err_len(err_len);
                            break :blk fallback;
                        },
                    };
                    break :blk if (m) |b| (if (b) is_member else not_member) else fallback;
                };
                row.appendAssumeCapacity(st);
            }
        }
    }
};

/// Adaptive-width flat storage for all recorded packed state rows (`u8` -> `u16` -> `u32`).
/// Stores `1 B/slot` while all leaves fit in `0..255`, widening lazily only if larger IDs arrive.
pub const PackedRowStore = struct {
    pub const Width = enum(u8) { w8, w16, w32 };

    width: Width = .w8,
    stride: u16 = 0,
    count: u32 = 0,
    b8: std.ArrayList(u8) = .empty,
    b16: std.ArrayList(u16) = .empty,
    b32: std.ArrayList(LeafId) = .empty,

    pub const empty: PackedRowStore = .{};

    pub fn init(stride: u16, has_raw_slots: bool) PackedRowStore {
        assert(stride > 0);
        assert(stride <= max_flat_slots);
        return .{
            .width = if (has_raw_slots) .w32 else .w8,
            .stride = stride,
        };
    }

    pub fn deinit(self: *PackedRowStore, gpa: std.mem.Allocator) void {
        assert(self.count == 0 or self.stride > 0);
        mem_util.deinit_fields(self, gpa);
        self.* = .empty;
        assert(self.count == 0);
    }

    pub fn clear(self: *PackedRowStore) void {
        assert(self.count == 0 or self.stride > 0);
        self.b8.clearRetainingCapacity();
        self.b16.clearRetainingCapacity();
        self.b32.clearRetainingCapacity();
        self.count = 0;
        assert(self.count == 0);
    }

    pub fn ensure_width(
        self: *PackedRowStore,
        gpa: std.mem.Allocator,
        max_lid: LeafId,
    ) error{OutOfMemory}!void {
        assert(self.stride > 0);
        const want: Width = if (max_lid > 0xFFFF)
            .w32
        else if (max_lid > 0xFF)
            .w16
        else
            .w8;
        if (@backingInt(want) <= @backingInt(self.width)) return;
        try self.widen_to(gpa, want);
        assert(self.width == want);
    }

    fn widen_to(
        self: *PackedRowStore,
        gpa: std.mem.Allocator,
        target: Width,
    ) error{OutOfMemory}!void {
        assert(@backingInt(target) > @backingInt(self.width));
        const total = @as(usize, self.count) * self.stride;
        switch (target) {
            .w16 => {
                assert(self.width == .w8);
                assert(self.b8.items.len == total);
                var dst: std.ArrayList(u16) = .empty;
                errdefer dst.deinit(gpa);
                try dst.ensureTotalCapacityPrecise(gpa, total);
                for (self.b8.items) |v| dst.appendAssumeCapacity(v);
                self.b8.clearAndFree(gpa);
                self.b16 = dst;
            },
            .w32 => {
                var dst: std.ArrayList(LeafId) = .empty;
                errdefer dst.deinit(gpa);
                try dst.ensureTotalCapacityPrecise(gpa, total);
                if (self.width == .w8) {
                    assert(self.b8.items.len == total);
                    for (self.b8.items) |v| dst.appendAssumeCapacity(v);
                    self.b8.clearAndFree(gpa);
                } else {
                    assert(self.width == .w16);
                    assert(self.b16.items.len == total);
                    for (self.b16.items) |v| dst.appendAssumeCapacity(v);
                    self.b16.clearAndFree(gpa);
                }
                self.b32 = dst;
            },
            .w8 => unreachable,
        }
        self.width = target;
    }

    pub fn append_row(
        self: *PackedRowStore,
        gpa: std.mem.Allocator,
        slots: []const LeafId,
    ) error{OutOfMemory}!void {
        assert(slots.len == self.stride);
        assert(self.stride > 0);
        if (self.width != .w32) {
            var hi: LeafId = 0;
            for (slots) |v| hi |= v;
            try self.ensure_width(gpa, hi);
        }
        switch (self.width) {
            .w8 => {
                try self.b8.ensureUnusedCapacity(gpa, slots.len);
                for (slots) |v| self.b8.appendAssumeCapacity(@intCast(v));
            },
            .w16 => {
                try self.b16.ensureUnusedCapacity(gpa, slots.len);
                for (slots) |v| self.b16.appendAssumeCapacity(@intCast(v));
            },
            .w32 => try self.b32.appendSlice(gpa, slots),
        }
        self.count += 1;
        assert(self.len_slots() == @as(usize, self.count) * self.stride);
    }

    /// Reserves `extra` rows at the current width for parallel disjoint writes via `write_row`.
    pub fn reserve_rows(
        self: *PackedRowStore,
        gpa: std.mem.Allocator,
        extra: u32,
    ) error{OutOfMemory}!void {
        assert(self.stride > 0);
        assert(self.stride <= max_flat_slots);
        if (extra == 0) return;
        const next_count = self.count + extra;
        const total = @as(usize, next_count) * self.stride;
        switch (self.width) {
            .w8 => try self.b8.resize(gpa, total),
            .w16 => try self.b16.resize(gpa, total),
            .w32 => try self.b32.resize(gpa, total),
        }
        self.count = next_count;
        assert(self.len_slots() == total);
    }

    /// Writes `slots` into reserved row `sid`. Safe for concurrent writes to distinct `sid`s.
    pub inline fn write_row(self: *PackedRowStore, sid: u32, slots: []const LeafId) void {
        assert(sid < self.count);
        assert(slots.len == self.stride);
        assert(self.stride > 0);
        assert(self.stride <= max_flat_slots);
        const off = @as(usize, sid) * self.stride;
        switch (self.width) {
            .w8 => {
                const dst = self.b8.items[off..][0..self.stride];
                for (slots, 0..) |v, i| dst[i] = @intCast(v);
            },
            .w16 => {
                const dst = self.b16.items[off..][0..self.stride];
                for (slots, 0..) |v, i| dst[i] = @intCast(v);
            },
            .w32 => @memcpy(self.b32.items[off..][0..self.stride], slots),
        }
    }

    pub inline fn len_slots(self: *const PackedRowStore) usize {
        assert(self.stride <= max_flat_slots);
        assert(self.count == 0 or self.stride > 0);
        return switch (self.width) {
            .w8 => self.b8.items.len,
            .w16 => self.b16.items.len,
            .w32 => self.b32.items.len,
        };
    }

    pub inline fn read_row(
        self: *const PackedRowStore,
        sid: u32,
        buf: *[max_flat_slots]LeafId,
    ) []const LeafId {
        assert(sid < self.count);
        assert(self.stride > 0);
        const off = @as(usize, sid) * self.stride;
        switch (self.width) {
            .w8 => {
                const src = self.b8.items[off..][0..self.stride];
                for (src, 0..) |v, i| buf[i] = v;
                return buf[0..self.stride];
            },
            .w16 => {
                const src = self.b16.items[off..][0..self.stride];
                for (src, 0..) |v, i| buf[i] = v;
                return buf[0..self.stride];
            },
            .w32 => return self.b32.items[off..][0..self.stride],
        }
    }
};

// ==================================================================== tests

test {
    _ = @import("packed_row_tests.zig");
}
