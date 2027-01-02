//! Lock-free shared implied-action projection memo table for parallel packed BFS.
//!
//! Each 4-way cache-line bucket (64 bytes) stores write-once immutable `(Fp128 -> bool)` entries:
//!   - `meta == 0`: empty
//!   - `meta == 1`: claimed by one writer publishing `key_lo`
//!   - `meta & 3 == 2`: published `false` (bits `2..63` hold `key.hi & ~3`)
//!   - `meta & 3 == 3`: published `true`  (bits `2..63` hold `key.hi & ~3`)
//!
//! Readers perform wait-free `.acquire` loads of `meta` and only read `key_lo` once published
//! (`(meta & 3) >= 2`). Because entries never transition out of published state during a parallel
//! level or run, readers never observe torn keys. When a 4-way bucket fills up, `put` returns
//! `false` and the caller falls back to its worker-local `imp_memo` ring.
const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const value = @import("value.zig");

const Allocator = std.mem.Allocator;

pub const SharedImpMemo = struct {
    pub const supported: bool =
        builtin.target.cpu.arch != .wasm32 and builtin.target.os.tag != .freestanding;

    pub const table_slots: usize = 131072;
    pub const bucket_ways: usize = 4;

    const state_mask: u64 = 3;
    const state_empty: u64 = 0;
    const state_writing: u64 = 1;
    const state_false: u64 = 2;
    const state_true: u64 = 3;
    const hi_mask: u64 = ~state_mask;

    pub const Slot = struct {
        meta: std.atomic.Value(u64) = .init(0),
        key_lo: u64 = 0,
    };

    comptime {
        assert(@sizeOf(Slot) == 16);
        assert(@sizeOf(Slot) * bucket_ways == 64);
        assert(std.math.isPowerOfTwo(table_slots));
        assert(table_slots >= bucket_ways);
    }

    slots: []Slot = &.{},

    pub inline fn active(self: *const SharedImpMemo) bool {
        assert(self.slots.len == 0 or std.math.isPowerOfTwo(self.slots.len));
        assert(self.slots.len == 0 or self.slots.len >= bucket_ways);
        return (comptime supported) and self.slots.len > 0;
    }

    pub fn init(self: *SharedImpMemo, gpa: Allocator) error{OutOfMemory}!void {
        assert(self.slots.len == 0);
        if (comptime !supported) return;
        const mem = try gpa.alloc(Slot, table_slots);
        @memset(mem, .{});
        self.slots = mem;
        assert(self.slots.len == table_slots);
    }

    pub fn deinit(self: *SharedImpMemo, gpa: Allocator) void {
        assert(self.slots.len == 0 or self.slots.len == table_slots);
        if (self.slots.len > 0) {
            gpa.free(self.slots);
            self.slots = &.{};
        }
        assert(self.slots.len == 0);
    }

    pub inline fn probe(self: *const SharedImpMemo, key: value.Fp128) ?bool {
        if (comptime !supported) return null;
        if (self.slots.len == 0) return null;
        assert(std.math.isPowerOfTwo(self.slots.len));
        assert(self.slots.len >= bucket_ways);
        const mask = self.slots.len - 1;
        const base: usize = @intCast((key.lo & mask) & ~@as(usize, bucket_ways - 1));
        const want_hi = key.hi & hi_mask;
        var w: usize = 0;
        while (w < bucket_ways) : (w += 1) {
            const sl = &self.slots[base + w];
            const m = sl.meta.load(.acquire);
            const st = m & state_mask;
            if (st == state_empty) return null;
            if (st >= state_false and (m & hi_mask) == want_hi and sl.key_lo == key.lo) {
                return st == state_true;
            }
        }
        return null;
    }

    pub fn put(self: *const SharedImpMemo, key: value.Fp128, result: bool) bool {
        if (comptime !supported) return false;
        if (self.slots.len == 0) return false;
        assert(std.math.isPowerOfTwo(self.slots.len));
        assert(self.slots.len >= bucket_ways);
        const mask = self.slots.len - 1;
        const base: usize = @intCast((key.lo & mask) & ~@as(usize, bucket_ways - 1));
        const want_hi = key.hi & hi_mask;
        const pub_meta = want_hi | @as(u64, if (result) state_true else state_false);
        var w: usize = 0;
        while (w < bucket_ways) : (w += 1) {
            const sl = &self.slots[base + w];
            const m = sl.meta.load(.acquire);
            const st = m & state_mask;
            if (st >= state_false and (m & hi_mask) == want_hi and sl.key_lo == key.lo) {
                return true;
            }
            if (st == state_empty) {
                if (sl.meta.cmpxchgStrong(
                    state_empty,
                    state_writing,
                    .acquire,
                    .monotonic,
                ) == null) {
                    sl.key_lo = key.lo;
                    sl.meta.store(pub_meta, .release);
                    return true;
                }
                const after = sl.meta.load(.acquire);
                const ast = after & state_mask;
                if (ast >= state_false and (after & hi_mask) == want_hi and sl.key_lo == key.lo) {
                    return true;
                }
            }
        }
        return false;
    }
};

test "SharedImpMemo: 4-way bucket publish, lookup, idempotence, and full-bucket fallback" {
    const testing = std.testing;
    var memo: SharedImpMemo = .{};
    try memo.init(testing.allocator);
    defer memo.deinit(testing.allocator);
    if (comptime !SharedImpMemo.supported) return;

    const k0: value.Fp128 = .{ .lo = 0x100, .hi = 0xABCD_0000 };
    const k1: value.Fp128 = .{ .lo = 0x101, .hi = 0xABCD_0004 };
    const k2: value.Fp128 = .{ .lo = 0x102, .hi = 0xABCD_0008 };
    const k3: value.Fp128 = .{ .lo = 0x103, .hi = 0xABCD_000C };
    const k4: value.Fp128 = .{ .lo = 0x100, .hi = 0xBEEF_0010 };

    try testing.expectEqual(@as(?bool, null), memo.probe(k0));
    try testing.expect(memo.put(k0, true));
    try testing.expect(memo.put(k1, false));
    try testing.expect(memo.put(k2, true));
    try testing.expect(memo.put(k3, false));
    try testing.expect(memo.put(k0, true));
    try testing.expect(!memo.put(k4, true));

    try testing.expectEqual(@as(?bool, true), memo.probe(k0));
    try testing.expectEqual(@as(?bool, false), memo.probe(k1));
    try testing.expectEqual(@as(?bool, true), memo.probe(k2));
    try testing.expectEqual(@as(?bool, false), memo.probe(k3));
    try testing.expectEqual(@as(?bool, null), memo.probe(k4));
}

test "SharedImpMemo: concurrent 4-thread publish and probe consistency" {
    const testing = std.testing;
    if (comptime !SharedImpMemo.supported) return;
    var memo: SharedImpMemo = .{};
    try memo.init(testing.allocator);
    defer memo.deinit(testing.allocator);

    const Ctx = struct {
        memo: *const SharedImpMemo,
        ok: std.atomic.Value(bool) = .init(true),

        fn run(ctx: *@This(), tid: usize) void {
            var i: u64 = 0;
            while (i < 4096) : (i += 1) {
                const idx = (i *% 37 +% tid) & 2047;
                const key: value.Fp128 = .{
                    .lo = idx *% 0x9E37_79B9_7F4A_7C15,
                    .hi = (idx +% 1) *% 0xBF58_476D_1CE4_E5B9,
                };
                const expected = (idx & 1) == 0;
                if (ctx.memo.probe(key)) |got| {
                    if (got != expected) ctx.ok.store(false, .release);
                } else {
                    _ = ctx.memo.put(key, expected);
                }
            }
        }
    };
    var ctx: Ctx = .{ .memo = &memo };
    var threads: [4]std.Thread = undefined;
    for (&threads, 0..) |*t, i| t.* = try std.Thread.spawn(.{}, Ctx.run, .{ &ctx, i });
    for (&threads) |*t| t.join();
    try testing.expect(ctx.ok.load(.acquire));
}
