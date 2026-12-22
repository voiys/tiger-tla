//! Lock-free Chase-Lev work-stealing deque (Le et al., PPoPP 2013).
//! Zero mutexes, zero `@import("ast.zig")`. Uses 64-bit packed items, cache-line isolated
//! `top`/`bottom`/`buf`, power-of-2 growth, and a grow-only buffer graveyard freed only
//! after worker join (zero ABA, zero hazard pointers).
const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const dst_yield = @import("dst_yield.zig");

const can_atomic64: bool =
    builtin.target.cpu.arch != .wasm32 and builtin.target.os.tag != .freestanding;

pub const min_cap: usize = 64;

/// 64-bit packed work item: trace node id + path depth.
pub const Item = packed struct(u64) {
    sid: u32,
    depth: u32,

    pub inline fn to_u64(self: Item) u64 {
        return @bitCast(self);
    }

    pub inline fn from_u64(raw: u64) Item {
        return @bitCast(raw);
    }
};

pub const StealResult = union(enum) {
    empty,
    abort,
    item: Item,
};

pub const CircularBuf = struct {
    cap: usize,
    mask: usize,
    slots: []std.atomic.Value(u64),
    prev: ?*CircularBuf = null,

    fn create(gpa: std.mem.Allocator, cap: usize) error{OutOfMemory}!*CircularBuf {
        assert(cap >= min_cap);
        assert(std.math.isPowerOfTwo(cap));
        const slots = try gpa.alloc(std.atomic.Value(u64), cap);
        errdefer gpa.free(slots);
        @memset(std.mem.sliceAsBytes(slots), 0);
        const cb = try gpa.create(CircularBuf);
        cb.* = .{ .cap = cap, .mask = cap - 1, .slots = slots, .prev = null };
        return cb;
    }

    fn destroy(self: *CircularBuf, gpa: std.mem.Allocator) void {
        assert(self.cap == self.slots.len);
        assert(self.mask == self.cap - 1);
        gpa.free(self.slots);
        gpa.destroy(self);
    }
};

inline fn ld_i64(ptr: *const std.atomic.Value(i64), comptime ord: std.builtin.AtomicOrder) i64 {
    return if (comptime can_atomic64) ptr.load(ord) else ptr.raw;
}

inline fn st_i64(
    ptr: *std.atomic.Value(i64),
    val: i64,
    comptime ord: std.builtin.AtomicOrder,
) void {
    if (comptime can_atomic64) ptr.store(val, ord) else ptr.raw = val;
}

inline fn swap_i64(ptr: *std.atomic.Value(i64), val: i64) i64 {
    if (comptime can_atomic64) return ptr.swap(val, .seq_cst);
    const old = ptr.raw;
    ptr.raw = val;
    return old;
}

inline fn cas_top(ptr: *std.atomic.Value(i64), expected: i64, desired: i64) bool {
    if (comptime !can_atomic64) {
        if (ptr.raw != expected) return false;
        ptr.raw = desired;
        return true;
    }
    return ptr.cmpxchgStrong(expected, desired, .seq_cst, .monotonic) == null;
}

inline fn ld_buf(
    ptr: *const std.atomic.Value(*CircularBuf),
    comptime ord: std.builtin.AtomicOrder,
) *CircularBuf {
    return if (comptime can_atomic64) ptr.load(ord) else ptr.raw;
}

inline fn st_buf_rel(ptr: *std.atomic.Value(*CircularBuf), val: *CircularBuf) void {
    if (comptime can_atomic64) ptr.store(val, .release) else ptr.raw = val;
}

inline fn put_slot(buf: *CircularBuf, idx: i64, item: Item) void {
    assert(idx >= 0);
    const pos: usize = @intCast(@as(u64, @intCast(idx)) & buf.mask);
    assert(pos < buf.slots.len);
    if (comptime can_atomic64) {
        buf.slots[pos].store(item.to_u64(), .monotonic);
    } else {
        buf.slots[pos].raw = item.to_u64();
    }
}

inline fn get_slot(buf: *const CircularBuf, idx: i64) Item {
    assert(idx >= 0);
    const pos: usize = @intCast(@as(u64, @intCast(idx)) & buf.mask);
    assert(pos < buf.slots.len);
    const raw = if (comptime can_atomic64)
        buf.slots[pos].load(.monotonic)
    else
        buf.slots[pos].raw;
    return Item.from_u64(raw);
}

/// Single-owner (LIFO push/pop), multi-thief (FIFO steal) deque matching
/// `proofs/tla/WorkerPoolChaseLev.tla`.
pub const ChaseLevDeque = struct {
    top: std.atomic.Value(i64) align(64) = .init(0),
    bottom: std.atomic.Value(i64) align(64) = .init(0),
    buf: std.atomic.Value(*CircularBuf) align(64),
    gpa: std.mem.Allocator,

    pub fn init(gpa: std.mem.Allocator, init_cap: usize) error{OutOfMemory}!ChaseLevDeque {
        const want = @max(init_cap, min_cap);
        const cap = std.math.ceilPowerOfTwo(usize, want) catch return error.OutOfMemory;
        const cb = try CircularBuf.create(gpa, cap);
        assert(std.math.isPowerOfTwo(cb.cap));
        assert(cb.prev == null);
        return .{ .buf = .init(cb), .gpa = gpa };
    }

    /// Frees the active buffer and every retired buffer in the graveyard.
    /// Caller must ensure all thief threads have joined.
    pub fn deinit(self: *ChaseLevDeque) void {
        var cur: ?*CircularBuf = self.buf.raw;
        assert(cur != null);
        while (cur) |cb| {
            const prev = cb.prev;
            cb.destroy(self.gpa);
            cur = prev;
        }
        self.* = undefined;
    }

    /// Owner-only push. Retires old buffers onto `next.prev` instead of freeing them.
    pub fn push(self: *ChaseLevDeque, item: Item) error{OutOfMemory}!void {
        const b = ld_i64(&self.bottom, .monotonic);
        const t = ld_i64(&self.top, .acquire);
        assert(b >= 0);
        assert(t >= 0);
        var cur_buf = ld_buf(&self.buf, .monotonic);
        if (b - t > @as(i64, @intCast(cur_buf.cap)) - 1) {
            cur_buf = try self.grow(cur_buf, b, t);
        }
        put_slot(cur_buf, b, item);
        dst_yield.yield_point(.cl_push_before_bottom);
        st_i64(&self.bottom, b + 1, .release);
    }

    fn grow(
        self: *ChaseLevDeque,
        old: *CircularBuf,
        b: i64,
        t: i64,
    ) error{OutOfMemory}!*CircularBuf {
        assert(std.math.isPowerOfTwo(old.cap));
        assert(b >= t);
        const new_cap = std.math.mul(usize, old.cap, 2) catch return error.OutOfMemory;
        const next = try CircularBuf.create(self.gpa, new_cap);
        next.prev = old;
        var i: i64 = t;
        while (i < b) : (i += 1) {
            put_slot(next, i, get_slot(old, i));
        }
        dst_yield.yield_point(.cl_grow_before_publish);
        st_buf_rel(&self.buf, next);
        return next;
    }

    /// Owner-only LIFO pop. Returns `null` when empty or when a thief won the last item.
    pub fn pop(self: *ChaseLevDeque) ?Item {
        const b = ld_i64(&self.bottom, .monotonic) - 1;
        const cur_buf = ld_buf(&self.buf, .monotonic);
        assert(b >= -1);
        _ = swap_i64(&self.bottom, b);
        dst_yield.yield_point(.cl_pop_after_fence);
        const t = ld_i64(&self.top, .seq_cst);
        var out: ?Item = null;
        if (t <= b) {
            out = get_slot(cur_buf, b);
            if (t == b) {
                dst_yield.yield_point(.cl_pop_before_cas);
                if (!cas_top(&self.top, t, t + 1)) out = null;
                st_i64(&self.bottom, b + 1, .monotonic);
            }
        } else {
            st_i64(&self.bottom, b + 1, .monotonic);
        }
        return out;
    }

    /// Thief-safe FIFO steal. Uses `.seq_cst` ordering matching Le et al. (PPoPP 2013).
    pub fn steal(self: *ChaseLevDeque) StealResult {
        const t = ld_i64(&self.top, .seq_cst);
        dst_yield.yield_point(.cl_steal_after_top);
        const b = ld_i64(&self.bottom, .seq_cst);
        if (t >= b) return .empty;
        const cur_buf = ld_buf(&self.buf, .acquire);
        const x = get_slot(cur_buf, t);
        dst_yield.yield_point(.cl_steal_before_cas);
        if (!cas_top(&self.top, t, t + 1)) return .abort;
        return .{ .item = x };
    }

    pub fn approx_len(self: *const ChaseLevDeque) usize {
        const b = ld_i64(&self.bottom, .acquire);
        const t = ld_i64(&self.top, .acquire);
        assert(b >= -1);
        assert(t >= 0);
        return if (b > t) @intCast(b - t) else 0;
    }
};

comptime {
    assert(@sizeOf(Item) == 8);
    assert(@bitSizeOf(Item) == 64);
    assert(@alignOf(ChaseLevDeque) == 64);
    assert(@offsetOf(ChaseLevDeque, "bottom") - @offsetOf(ChaseLevDeque, "top") >= 64);
    assert(@offsetOf(ChaseLevDeque, "buf") - @offsetOf(ChaseLevDeque, "bottom") >= 64);
}
