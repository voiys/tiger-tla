//! Independent-block adaptive-width (`u8`/`u16`/`u32`) FIFO level storage for packed frontiers.
//!
//! Stores each 4096-row block at the narrowest width (`1`, `2`, or `4` B/slot) required by its
//! own `LeafId` range. Widening one block never reallocates or widens earlier completed blocks.
const std = @import("std");
const assert = std.debug.assert;
const packed_row = @import("packed_row.zig");
const value = @import("value.zig");

const Allocator = std.mem.Allocator;
const LeafId = packed_row.LeafId;
const max_flat_slots = packed_row.max_flat_slots;

pub const narrow_cand_cap: usize = 64;

pub const NarrowCand = struct {
    fp: value.Fp128,
    acc: value.Fp128,
    changed_mask: u64,
    dirty_lo: u64,
    k: u32,
    parent_idx: u8,
    _pad: [11]u8 = @splat(0),
};

comptime {
    assert(@sizeOf(NarrowCand) == 64);
    assert(@alignOf(NarrowCand) <= 64);
}

pub const Width = enum(u8) {
    w8 = 1,
    w16 = 2,
    w32 = 4,

    pub inline fn elem_bytes(self: Width) usize {
        assert(@backingInt(self) == 1 or @backingInt(self) == 2 or @backingInt(self) == 4);
        assert(@sizeOf(LeafId) == 4);
        return @backingInt(self);
    }
};

pub const block_shift: u5 = 12;
pub const block_rows: usize = 1 << block_shift;
pub const block_mask: usize = block_rows - 1;
pub const init_block_cap: u16 = 64;
pub const max_batch_parents: usize = 16;

comptime {
    assert(block_rows == 4096);
    assert(init_block_cap <= block_rows);
    assert(std.math.isPowerOfTwo(block_rows));
}

pub const Block = struct {
    width: Width = .w8,
    count: u16 = 0,
    cap: u16 = 0,
    data: []align(@alignOf(LeafId)) u8 = &.{},

    fn alloc(gpa: Allocator, width: Width, cap: u16, stride: u16) error{OutOfMemory}!Block {
        assert(cap > 0);
        assert(cap <= block_rows);
        assert(stride > 0);
        assert(stride <= max_flat_slots);
        const nbytes = @as(usize, cap) * stride * width.elem_bytes();
        const data = try gpa.alignedAlloc(u8, .fromByteUnits(@alignOf(LeafId)), nbytes);
        return .{ .width = width, .count = 0, .cap = cap, .data = data };
    }

    fn deinit(self: *Block, gpa: Allocator) void {
        assert(self.count <= self.cap);
        assert(self.cap <= block_rows);
        if (self.data.len > 0) gpa.free(self.data);
        self.* = .{};
    }

    fn grow_or_widen(
        self: *Block,
        gpa: Allocator,
        target_w: Width,
        target_cap: u16,
        stride: u16,
    ) error{OutOfMemory}!void {
        assert(target_cap >= self.count);
        assert(target_cap <= block_rows);
        assert(@backingInt(target_w) >= @backingInt(self.width));
        assert(stride > 0);
        var next = try Block.alloc(gpa, target_w, target_cap, stride);
        const n_slots = @as(usize, self.count) * stride;
        if (self.width == target_w) {
            const copy_bytes = n_slots * self.width.elem_bytes();
            @memcpy(next.data[0..copy_bytes], self.data[0..copy_bytes]);
        } else {
            widen_slots(self.width, target_w, self.data, next.data, n_slots);
        }
        next.count = self.count;
        self.deinit(gpa);
        self.* = next;
    }

    inline fn write_narrow_slice(T: type, dst: []T, slots: []const LeafId) void {
        assert(dst.len == slots.len);
        assert(@sizeOf(T) < @sizeOf(LeafId));
        var i: usize = 0;
        while (i + 8 <= slots.len) : (i += 8) {
            const v: @Vector(8, u32) = slots[i..][0..8].*;
            const narrow: @Vector(8, T) = @truncate(v);
            dst[i..][0..8].* = narrow;
        }
        while (i < slots.len) : (i += 1) dst[i] = @intCast(slots[i]);
    }

    inline fn decode_narrow_slice(T: type, src: []const T, dst: []LeafId) void {
        assert(src.len == dst.len);
        assert(@sizeOf(T) < @sizeOf(LeafId));
        var i: usize = 0;
        while (i + 8 <= dst.len) : (i += 8) {
            const v: @Vector(8, T) = src[i..][0..8].*;
            dst[i..][0..8].* = v;
        }
        while (i < dst.len) : (i += 1) dst[i] = src[i];
    }

    inline fn write_at(self: *Block, row_idx: usize, stride: usize, slots: []const LeafId) void {
        assert(row_idx < self.cap);
        assert(slots.len == stride);
        const off = row_idx * stride;
        switch (self.width) {
            .w8 => write_narrow_slice(u8, self.data[off..][0..stride], slots),
            .w16 => {
                const words: [*]u16 = @ptrCast(@alignCast(self.data.ptr));
                write_narrow_slice(u16, words[off..][0..stride], slots);
            },
            .w32 => {
                const words: [*]LeafId = @ptrCast(@alignCast(self.data.ptr));
                @memcpy(words[off..][0..stride], slots);
            },
        }
    }

    inline fn decode_into(self: *const Block, row_idx: usize, stride: usize, dst: []LeafId) void {
        assert(row_idx < self.count);
        assert(dst.len == stride);
        const off = row_idx * stride;
        switch (self.width) {
            .w8 => decode_narrow_slice(u8, self.data[off..][0..stride], dst),
            .w16 => {
                const words: [*]const u16 = @ptrCast(@alignCast(self.data.ptr));
                decode_narrow_slice(u16, words[off..][0..stride], dst);
            },
            .w32 => {
                const words: [*]const LeafId = @ptrCast(@alignCast(self.data.ptr));
                @memcpy(dst, words[off..][0..stride]);
            },
        }
    }

    inline fn read_slice(
        self: *const Block,
        row_idx: usize,
        stride: usize,
        buf: *[max_flat_slots]LeafId,
    ) []const LeafId {
        assert(row_idx < self.count);
        assert(stride <= max_flat_slots);
        if (self.width == .w32) {
            const words: [*]const LeafId = @ptrCast(@alignCast(self.data.ptr));
            return words[row_idx * stride ..][0..stride];
        }
        self.decode_into(row_idx, stride, buf[0..stride]);
        return buf[0..stride];
    }
};

fn widen_slots(
    src_w: Width,
    dst_w: Width,
    src_bytes: []align(@alignOf(LeafId)) const u8,
    dst_bytes: []align(@alignOf(LeafId)) u8,
    n_slots: usize,
) void {
    assert(@backingInt(dst_w) > @backingInt(src_w));
    assert(dst_bytes.len >= n_slots * dst_w.elem_bytes());
    switch (dst_w) {
        .w16 => {
            assert(src_w == .w8);
            const dst: [*]u16 = @ptrCast(@alignCast(dst_bytes.ptr));
            for (src_bytes[0..n_slots], 0..) |v, i| dst[i] = v;
        },
        .w32 => {
            const dst: [*]LeafId = @ptrCast(@alignCast(dst_bytes.ptr));
            if (src_w == .w8) {
                for (src_bytes[0..n_slots], 0..) |v, i| dst[i] = v;
            } else {
                assert(src_w == .w16);
                const src: [*]const u16 = @ptrCast(@alignCast(src_bytes.ptr));
                for (src[0..n_slots], 0..) |v, i| dst[i] = v;
            }
        },
        .w8 => unreachable,
    }
}

pub inline fn width_for_row(slots: []const LeafId) Width {
    assert(slots.len > 0);
    assert(slots.len <= max_flat_slots);
    var hi: LeafId = 0;
    for (slots) |v| hi |= v;
    if (hi <= 0xFF) return .w8;
    if (hi <= 0xFFFF) return .w16;
    return .w32;
}

/// Adaptive-width blocked FIFO level storing packed `LeafId` rows in insertion order.
pub const NarrowPackedLevel = struct {
    stride: u16 = 0,
    count: u32 = 0,
    blocks: std.ArrayList(Block) = .empty,

    pub fn deinit(self: *NarrowPackedLevel, gpa: Allocator) void {
        assert(self.count == 0 or self.stride > 0);
        assert(self.stride <= max_flat_slots);
        for (self.blocks.items) |*blk| blk.deinit(gpa);
        self.blocks.deinit(gpa);
        self.* = .{};
    }

    pub inline fn is_active(self: *const NarrowPackedLevel) bool {
        assert(self.count == 0 or self.stride > 0);
        assert(self.stride <= max_flat_slots);
        return self.count > 0;
    }

    pub fn byte_len(self: *const NarrowPackedLevel) u64 {
        assert(self.count == 0 or self.stride > 0);
        assert(self.stride <= max_flat_slots);
        var total: u64 = 0;
        for (self.blocks.items) |*blk| total += blk.data.len;
        return total;
    }

    pub inline fn append_row_bounded(
        self: *NarrowPackedLevel,
        gpa: Allocator,
        slots: []const LeafId,
        n_leaves: usize,
    ) error{OutOfMemory}!void {
        assert(slots.len > 0);
        assert(slots.len <= max_flat_slots);
        if (self.blocks.items.len > 0) {
            const blk = &self.blocks.items[self.blocks.items.len - 1];
            if (blk.count < blk.cap) {
                const fits = (n_leaves <= 256 and blk.width == .w8) or
                    (n_leaves <= 65536 and blk.width == .w16) or
                    blk.width == .w32;
                if (fits) {
                    assert(self.stride == slots.len);
                    blk.write_at(blk.count, slots.len, slots);
                    blk.count += 1;
                    self.count += 1;
                    return;
                }
            }
        }
        return self.append_row_slow(gpa, slots, n_leaves);
    }

    pub fn append_row(
        self: *NarrowPackedLevel,
        gpa: Allocator,
        slots: []const LeafId,
    ) error{OutOfMemory}!void {
        assert(slots.len > 0);
        assert(slots.len <= max_flat_slots);
        return self.append_row_slow(gpa, slots, std.math.maxInt(usize));
    }

    noinline fn append_row_slow(
        self: *NarrowPackedLevel,
        gpa: Allocator,
        slots: []const LeafId,
        n_leaves: usize,
    ) error{OutOfMemory}!void {
        assert(slots.len > 0);
        assert(slots.len <= max_flat_slots);
        const stride: u16 = @intCast(slots.len);
        if (self.stride == 0) self.stride = stride;
        assert(self.stride == stride);
        const need_w: Width = if (n_leaves <= 256) .w8 else width_for_row(slots);
        const need_new = self.blocks.items.len == 0 or
            self.blocks.items[self.blocks.items.len - 1].count == block_rows;
        if (need_new) {
            const cap: u16 = if (self.blocks.items.len == 0)
                init_block_cap
            else
                @intCast(block_rows);
            var blk = try Block.alloc(gpa, need_w, cap, stride);
            errdefer blk.deinit(gpa);
            try self.blocks.append(gpa, blk);
        } else {
            const blk = &self.blocks.items[self.blocks.items.len - 1];
            const next_w: Width = if (@backingInt(need_w) > @backingInt(blk.width))
                need_w
            else
                blk.width;
            const next_cap: u16 = if (blk.count == blk.cap)
                @intCast(@min(block_rows, @as(usize, blk.cap) * 4))
            else
                blk.cap;
            if (next_w != blk.width or next_cap != blk.cap) {
                try blk.grow_or_widen(gpa, next_w, next_cap, stride);
            }
        }
        const blk = &self.blocks.items[self.blocks.items.len - 1];
        blk.write_at(blk.count, stride, slots);
        blk.count += 1;
        self.count += 1;
    }

    pub inline fn read_row(
        self: *const NarrowPackedLevel,
        local_idx: u32,
        buf: *[max_flat_slots]LeafId,
    ) []const LeafId {
        assert(local_idx < self.count);
        assert(self.stride > 0);
        const bi: usize = local_idx >> block_shift;
        const ri: usize = local_idx & block_mask;
        return self.blocks.items[bi].read_slice(ri, self.stride, buf);
    }

    pub inline fn decode_row_into(
        self: *const NarrowPackedLevel,
        local_idx: u32,
        dst: []LeafId,
    ) void {
        assert(local_idx < self.count);
        assert(dst.len == self.stride);
        const bi: usize = local_idx >> block_shift;
        const ri: usize = local_idx & block_mask;
        self.blocks.items[bi].decode_into(ri, self.stride, dst);
    }

    pub fn append_all_to_wide(
        self: *const NarrowPackedLevel,
        gpa: Allocator,
        dst: *std.ArrayList(LeafId),
    ) error{OutOfMemory}!void {
        assert(self.count == 0 or self.stride > 0);
        assert(self.stride <= max_flat_slots);
        if (self.count == 0) return;
        const stride: usize = self.stride;
        const add_slots: usize = @as(usize, self.count) * stride;
        const base = dst.items.len;
        try dst.resize(gpa, base + add_slots);
        var out_idx: usize = 0;
        for (self.blocks.items) |*blk| {
            var r: usize = 0;
            while (r < blk.count) : (r += 1) {
                blk.decode_into(r, stride, dst.items[base + out_idx * stride ..][0..stride]);
                out_idx += 1;
            }
        }
        assert(out_idx == self.count);
    }
};

test "narrow_frontier: 255/256 and 65535/65536 boundaries, independent blocks, and wide export" {
    const t = std.testing;
    const gpa = t.allocator;
    var lvl: NarrowPackedLevel = .{};
    defer lvl.deinit(gpa);
    // Block 0: all <= 255 -> stays w8 even after block 1 widens to w16 and block 2 widens to w32.
    var row: [4]LeafId = undefined;
    for (0..block_rows) |i| {
        row = .{ @intCast(i & 255), 255, @intCast((i * 7) & 255), 0 };
        try lvl.append_row(gpa, &row);
    }
    try t.expectEqual(Width.w8, lvl.blocks.items[0].width);
    // Block 1: starts w8, crosses 255->256 boundary mid-block -> widens only block 1 to w16.
    for (0..block_rows) |i| {
        const v: LeafId = if (i == 0) 255 else if (i == 1) 256 else @intCast((i * 13) & 0xFFFF);
        row = .{ v, 65535, @intCast(i & 255), 1 };
        try lvl.append_row(gpa, &row);
    }
    try t.expectEqual(Width.w8, lvl.blocks.items[0].width);
    try t.expectEqual(Width.w16, lvl.blocks.items[1].width);
    // Block 2: crosses 65535->65536 and max_indexed_leaf_id.
    const b2_rows = [_][4]LeafId{
        .{ 0, 255, 256, 65535 },
        .{ 65535, 65536, 0x00FF_FFFF, 0xBFFF_FFFF },
    };
    for (b2_rows) |r| try lvl.append_row(gpa, &r);
    try t.expectEqual(Width.w8, lvl.blocks.items[0].width);
    try t.expectEqual(Width.w16, lvl.blocks.items[1].width);
    try t.expectEqual(Width.w32, lvl.blocks.items[2].width);
    try t.expectEqual(@as(u32, block_rows * 2 + 2), lvl.count);
    // Verify reads across block boundaries and exact FIFO round-trip to wide slice.
    var buf: [max_flat_slots]LeafId = undefined;
    const r_last0 = lvl.read_row(block_rows - 1, &buf);
    try t.expectEqual(@as(LeafId, 255), r_last0[1]);
    const r_b1_1 = lvl.read_row(block_rows + 1, &buf);
    try t.expectEqual(@as(LeafId, 256), r_b1_1[0]);
    const r_b2_1 = lvl.read_row(block_rows * 2 + 1, &buf);
    try t.expectEqualSlices(LeafId, &b2_rows[1], r_b2_1);
    var wide: std.ArrayList(LeafId) = .empty;
    defer wide.deinit(gpa);
    try lvl.append_all_to_wide(gpa, &wide);
    try t.expectEqual(@as(usize, lvl.count) * 4, wide.items.len);
    try t.expectEqualSlices(LeafId, &b2_rows[0], wide.items[(block_rows * 2) * 4 ..][0..4]);
    try t.expectEqualSlices(LeafId, &b2_rows[1], wide.items[(block_rows * 2 + 1) * 4 ..][0..4]);
    // Block 0 (4096 rows * 4 slots * 1B) is 4x smaller than w32 (65536 B).
    try t.expectEqual(@as(usize, block_rows * 4), lvl.blocks.items[0].data.len);
}
