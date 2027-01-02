//! Bounded caches for rejected-state invariants (T1658) and `forall_set_grow` elements (T1671).
const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const fpset_mod = @import("general_bfs_fpset.zig");
const packed_row = @import("packed_row.zig");
const value = @import("value.zig");

const BfsError = fpset_mod.BfsError;
const LeafId = packed_row.LeafId;
const ValueId = value.ValueId;

const can_atomic64 =
    builtin.target.cpu.arch != .wasm32 and builtin.target.os.tag != .freestanding;

pub const serial_rej_cache_cap: usize = 262_144;
const worker_rej_total_bytes: usize = 4 * 1024 * 1024;
const worker_rej_min_cap: usize = 2048;
const worker_rej_max_cap: usize = 65_536;

/// Bounded direct-mapped cache of raw `Fp128` packed states that passed all pure invariants
/// while rejected by a state/action constraint. Never enters `fps` or `recent_fps`.
/// All scalar fields default to zero for WASM zero-fill init parity.
pub const RejectedInvCache = struct {
    entries: []value.Fp128 = &.{},
    mask: usize = 0,
    cap: usize = 0,
    last_sid: u32 = 0,
    last_ord: u32 = 0,
    last_off: usize = 0,
    has_last: bool = false,

    pub fn for_workers(wcount: u32) RejectedInvCache {
        assert(wcount >= 1);
        assert(wcount <= fpset_mod.max_general_workers);
        const per_bytes = worker_rej_total_bytes / @as(usize, wcount);
        const raw_cap = per_bytes / @sizeOf(value.Fp128);
        var cap: usize = worker_rej_min_cap;
        while (cap * 2 <= raw_cap and cap * 2 <= worker_rej_max_cap) : (cap *= 2) {}
        assert(std.math.isPowerOfTwo(cap));
        return .{ .cap = cap };
    }

    inline fn target_cap(self: *const RejectedInvCache) usize {
        assert(self.cap == 0 or std.math.isPowerOfTwo(self.cap));
        assert(std.math.isPowerOfTwo(serial_rej_cache_cap));
        return if (self.cap == 0) serial_rej_cache_cap else self.cap;
    }

    pub fn deinit(self: *RejectedInvCache, gpa: std.mem.Allocator) void {
        assert(self.entries.len == 0 or self.mask + 1 == self.entries.len);
        assert(self.cap == 0 or std.math.isPowerOfTwo(self.cap));
        if (self.entries.len > 0) gpa.free(self.entries);
        self.* = .{ .cap = self.cap };
    }

    pub inline fn reset_parent(self: *RejectedInvCache) void {
        assert(self.entries.len == 0 or self.mask + 1 == self.entries.len);
        assert(self.cap == 0 or std.math.isPowerOfTwo(self.cap));
        self.has_last = false;
        self.last_sid = 0;
        self.last_ord = 0;
        self.last_off = 0;
    }

    pub inline fn contains(self: *const RejectedInvCache, fp: value.Fp128) bool {
        assert(self.entries.len == 0 or self.mask + 1 == self.entries.len);
        assert(self.cap == 0 or std.math.isPowerOfTwo(self.cap));
        if (self.entries.len == 0 or fp.is_zero()) return false;
        const idx: usize = @intCast((fp.hi ^ (fp.lo >> 17)) & self.mask);
        return self.entries[idx].eql(fp);
    }

    pub fn put(self: *RejectedInvCache, gpa: std.mem.Allocator, fp: value.Fp128) BfsError!void {
        assert(self.entries.len == 0 or self.mask + 1 == self.entries.len);
        assert(self.cap == 0 or std.math.isPowerOfTwo(self.cap));
        if (fp.is_zero()) return;
        if (self.entries.len == 0) {
            const c = self.target_cap();
            const buf = try gpa.alloc(value.Fp128, c);
            @memset(buf, value.Fp128.zero);
            self.entries = buf;
            self.mask = c - 1;
        }
        const idx: usize = @intCast((fp.hi ^ (fp.lo >> 17)) & self.mask);
        self.entries[idx] = fp;
    }

    pub inline fn matches_last_rej(
        self: *const RejectedInvCache,
        sid: u32,
        ord: u32,
        rows: []const LeafId,
        stride: usize,
        t_slots: []const LeafId,
    ) bool {
        assert(stride > 0);
        assert(t_slots.len == stride);
        if (!self.has_last or self.last_sid != sid or ord <= self.last_ord) return false;
        if (self.last_off + stride > rows.len) return false;
        return std.mem.eql(LeafId, rows[self.last_off..][0..stride], t_slots);
    }

    pub inline fn note_last_rej(
        self: *RejectedInvCache,
        sid: u32,
        ord: u32,
        off: usize,
    ) void {
        assert(self.entries.len == 0 or self.mask + 1 == self.entries.len);
        assert(self.cap == 0 or std.math.isPowerOfTwo(self.cap));
        self.has_last = true;
        self.last_sid = sid;
        self.last_ord = ord;
        self.last_off = off;
    }
};

/// Lock-free exact direct-mapped cache of `(clause_id, perm_elem_id)` pairs that passed a pure
/// closed `forall_set_grow` clause (`other_read_mask == 0`). Stores only `.hold` entries;
/// violations/errors are never cached. Zero collision risk: full 64-bit `(clause_id+1, elem)`.
pub const SetGrowElemMemo = struct {
    pub const default_cap: usize = 4096;

    slots: []std.atomic.Value(u64) = &.{},
    mask: usize = 0,

    pub fn init(gpa: std.mem.Allocator) BfsError!SetGrowElemMemo {
        assert(std.math.isPowerOfTwo(default_cap));
        assert(default_cap >= 64);
        const buf = try gpa.alloc(std.atomic.Value(u64), default_cap);
        for (buf) |*sl| sl.* = .init(0);
        return .{ .slots = buf, .mask = default_cap - 1 };
    }

    pub fn deinit(self: *SetGrowElemMemo, gpa: std.mem.Allocator) void {
        assert(self.slots.len == 0 or self.mask + 1 == self.slots.len);
        assert(self.slots.len == 0 or std.math.isPowerOfTwo(self.slots.len));
        if (self.slots.len > 0) gpa.free(self.slots);
        self.* = .{};
    }

    inline fn pack_key(clause_id: u32, elem: ValueId) u64 {
        assert(clause_id < std.math.maxInt(u32));
        assert(!value.ValuePool.is_scratch(elem));
        return (@as(u64, clause_id + 1) << 32) | @as(u64, elem);
    }

    inline fn slot_idx(self: *const SetGrowElemMemo, clause_id: u32, elem: ValueId) usize {
        assert(self.slots.len > 0);
        assert(self.mask + 1 == self.slots.len);
        const h = (@as(u64, clause_id + 1) *% 0x9E37_79B9_7F4A_7C15) ^
            (@as(u64, elem) *% 0xBF58_476D_1CE4_E5B9);
        return @intCast((h ^ (h >> 16)) & self.mask);
    }

    pub inline fn contains(self: *const SetGrowElemMemo, clause_id: u32, elem: ValueId) bool {
        assert(self.slots.len == 0 or self.mask + 1 == self.slots.len);
        assert(elem != value.none);
        if (self.slots.len == 0 or value.ValuePool.is_scratch(elem)) return false;
        const key = pack_key(clause_id, elem);
        const idx = self.slot_idx(clause_id, elem);
        const cur = if (comptime can_atomic64)
            @atomicLoad(u64, &self.slots[idx].raw, .monotonic)
        else
            self.slots[idx].raw;
        return cur == key;
    }

    pub inline fn put_hold(self: *const SetGrowElemMemo, clause_id: u32, elem: ValueId) void {
        assert(self.slots.len == 0 or self.mask + 1 == self.slots.len);
        assert(elem != value.none);
        if (self.slots.len == 0 or value.ValuePool.is_scratch(elem)) return;
        const key = pack_key(clause_id, elem);
        const idx = self.slot_idx(clause_id, elem);
        if (comptime can_atomic64) {
            @atomicStore(u64, &self.slots[idx].raw, key, .monotonic);
        } else {
            self.slots[idx].raw = key;
        }
    }
};
