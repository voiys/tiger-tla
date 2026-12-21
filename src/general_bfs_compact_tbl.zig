//! Exact compact state-ID table for packed record-mode BFS (direct u32 or packed u64 hash).
//!
//! Value word encoding (low 32 bits): `0` = empty, `1..0x7FFF_FFFF` = committed `sid + 1`,
//! `0x8000_0000` = claimed winner during commit, `0x8000_0001..0xFFFF_FFFE` = current-level
//! owner `sid + 1`. Zero-filled mmap backing avoids upfront memset on large tables.
const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const dst_yield = @import("dst_yield.zig");
const fast_fpset_mod = @import("general_bfs_fast_fpset.zig");
const fpset_mod = @import("general_bfs_fpset.zig");
const packed_row = @import("packed_row.zig");
const gb_checker = @import("general_bfs_checker.zig");
const general_bfs = @import("general_bfs.zig");

const Checker = gb_checker.Checker;
const BfsError = general_bfs.BfsError;
const FpSet128 = fpset_mod.FpSet128;
const LeafId = packed_row.LeafId;
const mix128 = fast_fpset_mod.mix128;
const max_general_workers = fpset_mod.max_general_workers;

pub const max_compact_slots: usize = 8;
pub const direct_max_bits: u32 = 22;
pub const direct_min_inits: u32 = 4096;
pub const cur_level_bit: u32 = 0x8000_0000;
pub const claimed_val: u32 = 0x8000_0000;
pub const max_state_id: u32 = 0x7FFF_FFFD;
pub const atomic_batch_sz: u32 = 128;
const rehash_chunk_bytes: usize = 4 * 1024 * 1024;
const rehash_dontneed_min_bytes: usize = 16 * 1024 * 1024;
const can_mmap = builtin.target.os.tag == .linux or builtin.target.os.tag == .macos;
const can_atomic64 =
    builtin.target.cpu.arch != .wasm32 and builtin.target.os.tag != .freestanding;

pub const Mode = enum(u8) { direct, hash64 };

pub const SerialPut = union(enum) {
    inserted,
    hit: u32,
};

pub const AtomicCur = struct {
    slot: u32,
    need_stage: bool,
};

pub const AtomicInsert = union(enum) {
    inserted: u32,
    old_level: u32,
    cur_level: AtomicCur,
    table_full,
};

pub inline fn bits_for_max(max_val: LeafId) u5 {
    assert(max_val < std.math.maxInt(LeafId));
    if (max_val == 0) return 1;
    const b: u32 = 32 - @clz(max_val);
    assert(b >= 1);
    assert(b <= 32);
    return @intCast(@min(b, 31));
}

pub inline fn hash32(key: u32) u32 {
    comptime {
        assert(max_compact_slots == 8);
        assert(cur_level_bit == 0x8000_0000);
    }
    var x = key;
    x ^= x >> 16;
    x *%= 0x7FEB_352D;
    x ^= x >> 15;
    x *%= 0x846C_A68B;
    x ^= x >> 16;
    return x;
}

pub inline fn can_fit_slots(n_slots: u16) bool {
    assert(packed_row.max_flat_slots >= max_compact_slots);
    assert(direct_max_bits <= 24);
    return n_slots >= 1 and n_slots <= max_compact_slots;
}

pub fn slot_bits_for_hash(n_slots: u16, has_raw_slots: bool) u6 {
    assert(n_slots >= 1);
    assert(n_slots <= max_compact_slots);
    if (n_slots == 1) return if (has_raw_slots) 32 else 31;
    return @intCast(32 / n_slots);
}

fn madvise_huge(mem: []align(std.heap.page_size_min) u8) void {
    assert(mem.len > 0);
    assert(can_mmap);
    if (comptime builtin.target.os.tag == .linux) {
        if (mem.len >= 2 * 1024 * 1024) {
            std.posix.madvise(mem.ptr, mem.len, std.posix.MADV.HUGEPAGE) catch {};
        }
    }
}

fn alloc_zero_words(T: type, gpa: std.mem.Allocator, len: usize) BfsError!struct {
    slice: []T,
    mmap_len: usize,
} {
    assert(len > 0);
    assert(len <= std.math.maxInt(usize) / @sizeOf(T));
    const bytes = len * @sizeOf(T);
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
            madvise_huge(mem);
            const ptr: [*]T = @ptrCast(@alignCast(mem.ptr));
            return .{ .slice = ptr[0..len], .mmap_len = mem.len };
        }
    }
    const slice = try gpa.alloc(T, len);
    @memset(slice, 0);
    return .{ .slice = slice, .mmap_len = 0 };
}

fn free_words(T: type, gpa: std.mem.Allocator, slice: []T, mmap_len: usize) void {
    assert(mmap_len == 0 or slice.len > 0);
    if (slice.len == 0) return;
    if (comptime can_mmap) {
        if (mmap_len > 0) {
            const raw: []align(std.heap.page_size_min) u8 =
                @alignCast(std.mem.sliceAsBytes(slice)[0..mmap_len]);
            std.posix.munmap(raw);
            return;
        }
    }
    assert(mmap_len == 0);
    gpa.free(slice);
}

pub const CompactIdTable = struct {
    mode: Mode = .direct,
    n_slots: u16 = 0,
    slot_bits: u6 = 0,
    slot_limit: u32 = 0,
    mask: usize = 0,
    size: u32 = 0,
    table_grows: u32 = 0,
    mmap_len: usize = 0,
    direct: []u32 = &.{},
    entries: []u64 = &.{},
    _pad_atomic: [std.atomic.cache_line]u8 = undefined,
    atomic_size: std.atomic.Value(u32) = .init(0),
    _pad_atomic_tail: [std.atomic.cache_line]u8 = undefined,

    pub fn init_for_inits(
        gpa: std.mem.Allocator,
        n_slots: u16,
        has_raw_slots: bool,
        max_slot_val: LeafId,
        n_inits: u32,
    ) BfsError!?CompactIdTable {
        assert(can_fit_slots(n_slots));
        assert(n_inits > 0);
        if (max_slot_val == std.math.maxInt(LeafId)) return null;
        if (!has_raw_slots and n_inits >= direct_min_inits) {
            const bits = bits_for_max(max_slot_val);
            const total_bits: u32 = @as(u32, bits) * @as(u32, n_slots);
            if (total_bits <= direct_max_bits) {
                const cap: u64 = @as(u64, 1) << @intCast(total_bits);
                const max_allow: u64 = @max(@as(u64, n_inits) * 4, 65_536);
                if (cap <= max_allow) {
                    const buf = try alloc_zero_words(u32, gpa, @intCast(cap));
                    const lim: u32 = (@as(u32, 1) << bits) - 1;
                    return .{
                        .mode = .direct,
                        .n_slots = n_slots,
                        .slot_bits = bits,
                        .slot_limit = lim,
                        .mask = @intCast(cap - 1),
                        .mmap_len = buf.mmap_len,
                        .direct = buf.slice,
                    };
                }
            }
        }
        const hbits = slot_bits_for_hash(n_slots, has_raw_slots);
        const hlim: u32 = if (hbits == 32)
            std.math.maxInt(u32)
        else
            (@as(u32, 1) << @as(u5, @intCast(hbits))) - 1;
        if (max_slot_val > hlim) return null;
        const min_cap: u64 = @max(@as(u64, n_inits) * 2, 1024);
        const cap: u64 = std.math.ceilPowerOfTwo(u64, min_cap) catch return error.OutOfMemory;
        const buf = try alloc_zero_words(u64, gpa, @intCast(cap));
        return .{
            .mode = .hash64,
            .n_slots = n_slots,
            .slot_bits = hbits,
            .slot_limit = hlim,
            .mask = @intCast(cap - 1),
            .mmap_len = buf.mmap_len,
            .entries = buf.slice,
        };
    }

    pub fn deinit(self: *CompactIdTable, gpa: std.mem.Allocator) void {
        assert(self.n_slots >= 1);
        assert(self.n_slots <= max_compact_slots);
        if (self.mode == .direct) {
            free_words(u32, gpa, self.direct, self.mmap_len);
        } else {
            free_words(u64, gpa, self.entries, self.mmap_len);
        }
        self.* = undefined;
    }

    pub inline fn allocated_bytes(self: *const CompactIdTable) u64 {
        assert(self.n_slots >= 1);
        assert(self.n_slots <= max_compact_slots);
        return if (self.mode == .direct)
            @as(u64, self.direct.len) * @sizeOf(u32)
        else
            @as(u64, self.entries.len) * @sizeOf(u64);
    }

    pub inline fn max_load(self: *const CompactIdTable) usize {
        assert(self.mode == .hash64);
        assert(self.entries.len == self.mask + 1);
        return (self.entries.len / 4) * 3;
    }

    pub inline fn encode_key(self: *const CompactIdTable, slots: []const LeafId) ?u32 {
        assert(slots.len == self.n_slots);
        assert(self.n_slots <= max_compact_slots);
        const lim = self.slot_limit;
        const bits = self.slot_bits;
        if (self.n_slots == 1) {
            const s0 = slots[0];
            if (s0 > lim) return null;
            return s0;
        }
        if (self.n_slots == 2) {
            const s0 = slots[0];
            const s1 = slots[1];
            if ((s0 | s1) > lim) return null;
            return s0 | (s1 << @as(u5, @intCast(bits)));
        }
        var key: u32 = 0;
        var shift: u32 = 0;
        for (slots) |lid| {
            if (lid > lim) return null;
            key |= lid << @intCast(shift);
            shift += bits;
        }
        return key;
    }

    pub inline fn put_serial(
        self: *CompactIdTable,
        gpa: std.mem.Allocator,
        key: u32,
        new_id: u32,
    ) BfsError!SerialPut {
        assert(new_id <= max_state_id);
        assert(self.n_slots >= 1);
        if (self.mode == .direct) {
            assert(key < self.direct.len);
            const cur = self.direct[key];
            if (cur != 0) return .{ .hit = cur - 1 };
            self.direct[key] = new_id + 1;
            self.size += 1;
            return .inserted;
        }
        return self.put_hash_serial(gpa, key, new_id);
    }

    fn put_hash_serial(
        self: *CompactIdTable,
        gpa: std.mem.Allocator,
        key: u32,
        new_id: u32,
    ) BfsError!SerialPut {
        assert(self.mode == .hash64);
        assert(new_id <= max_state_id);
        var idx: usize = @as(usize, hash32(key)) & self.mask;
        while (true) {
            const cur = self.entries[idx];
            const cur_val: u32 = @truncate(cur);
            if (cur_val == 0) {
                if (self.size >= self.max_load()) {
                    try self.grow_hash(gpa);
                    self.place_hash_empty(key, new_id + 1);
                } else {
                    self.entries[idx] = (@as(u64, key) << 32) | (new_id + 1);
                    self.size += 1;
                }
                return .inserted;
            }
            if (@as(u32, @truncate(cur >> 32)) == key) return .{ .hit = cur_val - 1 };
            idx = (idx + 1) & self.mask;
        }
    }

    fn place_hash_empty(self: *CompactIdTable, key: u32, stored_val: u32) void {
        assert(self.mode == .hash64);
        assert(stored_val != 0);
        var idx: usize = @as(usize, hash32(key)) & self.mask;
        while (true) {
            const cur_val: u32 = @truncate(self.entries[idx]);
            if (cur_val == 0) {
                self.entries[idx] = (@as(u64, key) << 32) | stored_val;
                self.size += 1;
                return;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    noinline fn grow_hash(self: *CompactIdTable, gpa: std.mem.Allocator) BfsError!void {
        assert(self.mode == .hash64);
        assert(self.entries.len == self.mask + 1);
        const cap: u64 = @as(u64, self.entries.len) * 2;
        if (cap > std.math.maxInt(usize) / @sizeOf(u64)) return error.OutOfMemory;
        const buf = try alloc_zero_words(u64, gpa, @intCast(cap));
        const old = self.entries;
        const old_mmap = self.mmap_len;
        const old_bytes = old.len * @sizeOf(u64);
        self.entries = buf.slice;
        self.mmap_len = buf.mmap_len;
        self.mask = @intCast(cap - 1);
        self.size = 0;
        const stream = old_mmap > 0 and old_bytes >= rehash_dontneed_min_bytes;
        if (stream) {
            self.rehash_hash_chunked(old, old_bytes);
        } else {
            for (old) |e| {
                const v: u32 = @truncate(e);
                if (v == 0) continue;
                self.place_hash_empty(@truncate(e >> 32), v);
            }
        }
        free_words(u64, gpa, old, old_mmap);
        self.table_grows += 1;
    }

    fn rehash_hash_chunked(self: *CompactIdTable, old: []u64, old_bytes: usize) void {
        assert(old_bytes >= rehash_dontneed_min_bytes);
        assert(old_bytes % rehash_chunk_bytes == 0);
        const chunk_words = rehash_chunk_bytes / @sizeOf(u64);
        var off: usize = 0;
        while (off < old.len) : (off += chunk_words) {
            const end = @min(old.len, off + chunk_words);
            for (old[off..end]) |e| {
                const v: u32 = @truncate(e);
                if (v == 0) continue;
                self.place_hash_empty(@truncate(e >> 32), v);
            }
            if (comptime builtin.target.os.tag == .linux) {
                const base: [*]u8 = @ptrCast(old.ptr);
                const ptr: [*]align(std.heap.page_size_min) u8 = @alignCast(
                    base + off * @sizeOf(u64),
                );
                _ = std.os.linux.madvise(ptr, rehash_chunk_bytes, std.os.linux.MADV.DONTNEED);
            }
        }
    }

    pub fn prepare_atomic(
        self: *CompactIdTable,
        gpa: std.mem.Allocator,
        batch_len: u32,
        wcount: u32,
    ) BfsError!void {
        assert(self.n_slots >= 1);
        assert(batch_len > 0);
        assert(wcount >= 1);
        assert(wcount <= max_general_workers);
        if (self.mode == .direct) {
            self.atomic_size.store(self.size, .monotonic);
            dst_yield.record_u32(&self.atomic_size.raw, self.size);
            return;
        }
        const guard: usize = @as(usize, wcount) * (atomic_batch_sz + 1);
        const headroom: usize = @min(@as(usize, batch_len) * 2, 131_072) + guard;
        while (self.max_load() <= guard * 2 or
            @as(usize, self.size) + headroom >= self.max_load())
        {
            try self.grow_hash(gpa);
        }
        self.atomic_size.store(self.size, .monotonic);
        dst_yield.record_u32(&self.atomic_size.raw, self.size);
    }

    pub inline fn atomic_insert_level(
        self: *CompactIdTable,
        key: u32,
        sid: u32,
        wcount: u32,
        local_ins: *u32,
    ) AtomicInsert {
        assert(sid <= max_state_id);
        assert(self.n_slots >= 1);
        assert(wcount >= 1);
        assert(wcount <= max_general_workers);
        if (self.mode == .direct) return self.atomic_insert_direct(key, sid);
        return self.atomic_insert_hash(key, sid, wcount, local_ins);
    }

    inline fn atomic_insert_direct(self: *CompactIdTable, key: u32, sid: u32) AtomicInsert {
        assert(key < self.direct.len);
        assert(sid <= max_state_id);
        const slot = &self.direct[key];
        const want: u32 = cur_level_bit | (sid + 1);
        var cur = @atomicLoad(u32, slot, .monotonic);
        while (cur == 0) {
            const prev = @cmpxchgWeak(u32, slot, 0, want, .monotonic, .monotonic);
            dst_yield.yield_point(.compact_after_cas);
            if (prev == null) return .{ .inserted = key };
            cur = prev.?;
        }
        if ((cur & cur_level_bit) == 0) return .{ .old_level = cur - 1 };
        const owner = (cur & ~cur_level_bit) - 1;
        if (sid >= owner) return .{ .cur_level = .{ .slot = key, .need_stage = false } };
        dst_yield.yield_point(.compact_before_min);
        const prev = @atomicRmw(u32, slot, .Min, want, .monotonic);
        return .{ .cur_level = .{ .slot = key, .need_stage = sid < (prev & ~cur_level_bit) - 1 } };
    }

    fn match_hash_slot(
        self: *CompactIdTable,
        idx: usize,
        cur: u64,
        want_e: u64,
        sid: u32,
    ) AtomicInsert {
        assert(idx <= self.mask);
        assert(sid <= max_state_id);
        const cv: u32 = @truncate(cur);
        if ((cv & cur_level_bit) == 0) return .{ .old_level = cv - 1 };
        const owner = (cv & ~cur_level_bit) - 1;
        if (sid >= owner) return .{ .cur_level = .{ .slot = @intCast(idx), .need_stage = false } };
        dst_yield.yield_point(.compact_before_min);
        const prev = if (comptime can_atomic64)
            @atomicRmw(u64, &self.entries[idx], .Min, want_e, .monotonic)
        else blk: {
            const old = self.entries[idx];
            if (want_e < old) self.entries[idx] = want_e;
            break :blk old;
        };
        const pv: u32 = @truncate(prev);
        const need = sid < (pv & ~cur_level_bit) - 1;
        return .{ .cur_level = .{ .slot = @intCast(idx), .need_stage = need } };
    }

    fn claim_empty_hash_slot(
        self: *CompactIdTable,
        idx: usize,
        want_e: u64,
        limit: usize,
        guard: usize,
        local_ins: *u32,
        cur_out: *u64,
    ) ?AtomicInsert {
        assert(idx <= self.mask);
        assert(want_e != 0);
        const slot = &self.entries[idx];
        var cur = if (comptime can_atomic64) @atomicLoad(u64, slot, .monotonic) else slot.*;
        while (@as(u32, @truncate(cur)) == 0) {
            const seen_sz = dst_yield.maybe_stale_u32_ordered(
                .compact_cap_guard,
                &self.atomic_size.raw,
                self.atomic_size.load(.monotonic),
                .non_decreasing,
            );
            if (limit <= guard or @as(usize, seen_sz) >= limit - guard) {
                return .table_full;
            }
            const prev: ?u64 = if (comptime can_atomic64)
                @cmpxchgWeak(u64, slot, 0, want_e, .monotonic, .monotonic)
            else if (slot.* == 0) blk: {
                slot.* = want_e;
                break :blk null;
            } else slot.*;
            dst_yield.yield_point(.compact_after_cas);
            if (prev == null) {
                local_ins.* += 1;
                if (local_ins.* >= atomic_batch_sz) {
                    dst_yield.yield_point(.compact_before_batch_flush);
                    const batch = local_ins.*;
                    const old_sz = self.atomic_size.fetchAdd(batch, .monotonic);
                    dst_yield.record_u32(&self.atomic_size.raw, old_sz +% batch);
                    local_ins.* = 0;
                }
                return .{ .inserted = @intCast(idx) };
            }
            cur = prev.?;
        }
        cur_out.* = cur;
        return null;
    }

    fn atomic_insert_hash(
        self: *CompactIdTable,
        key: u32,
        sid: u32,
        wcount: u32,
        local_ins: *u32,
    ) AtomicInsert {
        assert(self.mode == .hash64);
        assert(sid <= max_state_id);
        assert(wcount >= 1);
        const limit = self.max_load();
        const guard: usize = @as(usize, wcount) * (atomic_batch_sz + 1);
        const want_e: u64 = (@as(u64, key) << 32) | (cur_level_bit | (sid + 1));
        var idx: usize = @as(usize, hash32(key)) & self.mask;
        var step: usize = 0;
        while (step <= self.mask) : (step += 1) {
            var cur: u64 = 0;
            if (self.claim_empty_hash_slot(
                idx,
                want_e,
                limit,
                guard,
                local_ins,
                &cur,
            )) |done| return done;
            if (@as(u32, @truncate(cur >> 32)) == key) {
                return self.match_hash_slot(idx, cur, want_e, sid);
            }
            idx = (idx + 1) & self.mask;
        }
        return .table_full;
    }

    pub inline fn commit_slot_parallel(
        self: *CompactIdTable,
        slot_idx: u32,
        key: u32,
        sid: u32,
    ) bool {
        assert(sid <= max_state_id);
        assert(self.n_slots >= 1);
        dst_yield.yield_point(.compact_commit_slot);
        if (self.mode == .direct) {
            assert(slot_idx == key);
            const want: u32 = cur_level_bit | (sid + 1);
            return @cmpxchgStrong(
                u32,
                &self.direct[key],
                want,
                claimed_val,
                .monotonic,
                .monotonic,
            ) == null;
        }
        const want: u64 = (@as(u64, key) << 32) | (cur_level_bit | (sid + 1));
        const repl: u64 = (@as(u64, key) << 32) | claimed_val;
        if (comptime !can_atomic64) {
            if (self.entries[slot_idx] != want) return false;
            self.entries[slot_idx] = repl;
            return true;
        }
        return @cmpxchgStrong(
            u64,
            &self.entries[slot_idx],
            want,
            repl,
            .monotonic,
            .monotonic,
        ) == null;
    }

    pub inline fn write_committed_slot(
        self: *CompactIdTable,
        slot_idx: u32,
        key: u32,
        new_id: u32,
    ) void {
        assert(new_id <= max_state_id);
        assert(self.n_slots >= 1);
        if (self.mode == .direct) {
            assert(slot_idx == key);
            self.direct[key] = new_id + 1;
            return;
        }
        self.entries[slot_idx] = (@as(u64, key) << 32) | (new_id + 1);
    }

    pub inline fn get_committed(self: *const CompactIdTable, slot_idx: u32, key: u32) u32 {
        assert(self.n_slots >= 1);
        if (self.mode == .direct) {
            assert(slot_idx == key);
            const v = self.direct[key];
            assert(v != 0);
            assert((v & cur_level_bit) == 0);
            return v - 1;
        }
        const e = self.entries[slot_idx];
        assert(@as(u32, @truncate(e >> 32)) == key);
        const v: u32 = @truncate(e);
        assert(v != 0);
        assert((v & cur_level_bit) == 0);
        return v - 1;
    }

    pub fn strip_or_rebuild(self: *CompactIdTable, ck: *const Checker) void {
        assert(ck.packed_active);
        assert(self.n_slots == ck.packed_schema.total_slots);
        if (self.mode == .direct) {
            for (self.direct) |*v| {
                if ((v.* & cur_level_bit) != 0) v.* = 0;
            }
            return;
        }
        @memset(self.entries, 0);
        self.size = 0;
        var buf: [packed_row.max_flat_slots]LeafId = undefined;
        var sid: u32 = 0;
        while (sid < ck.total_distinct) : (sid += 1) {
            const slots = ck.packed_all.read_row(sid, &buf);
            const key = self.encode_key(slots).?;
            self.place_hash_empty(key, sid + 1);
        }
        self.atomic_size.store(self.size, .monotonic);
    }

    pub fn migrate_to_fps(
        self: *CompactIdTable,
        ck: *Checker,
        level_start: u32,
        level_end: u32,
    ) BfsError!void {
        assert(ck.packed_active);
        assert(level_start <= level_end);
        const total = ck.count();
        assert(level_end <= total);
        const min_cap: u64 = @max(@as(u64, total) * 2, 1024);
        const cap: u64 = std.math.ceilPowerOfTwo(u64, min_cap) catch return error.OutOfMemory;
        var fresh = try FpSet128.init_mode(ck.gpa, cap, true);
        errdefer fresh.deinit(ck.gpa);
        const curr_len = level_end - level_start;
        const next_len = total - level_end;
        try ck.record_curr_accs.resize(ck.gpa, curr_len);
        try ck.record_next_accs.resize(ck.gpa, next_len);
        var buf: [packed_row.max_flat_slots]LeafId = undefined;
        var sid: u32 = 0;
        while (sid < total) : (sid += 1) {
            const slots = ck.packed_all.read_row(sid, &buf);
            const acc = packed_row.slot_fp_full(&ck.packed_schema, &ck.packed_leaves, slots);
            _ = try fresh.put(ck.gpa, mix128(acc), sid);
            if (sid >= level_start and sid < level_end) {
                ck.record_curr_accs.items[sid - level_start] = acc;
            } else if (sid >= level_end) {
                ck.record_next_accs.items[sid - level_end] = acc;
            }
        }
        fresh.table_grows = self.table_grows;
        fresh.compact_bytes = 0;
        ck.record_accs_first = level_start;
        ck.fps.deinit(ck.gpa);
        ck.fps = fresh;
    }
};
