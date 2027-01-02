//! Unified exact-page extent pool and allocator for `wasm32-freestanding`.
//!
//! `std.heap.BrkAllocator` appends an intrusive word to every allocation, rounding exact
//! power-of-two tables and frontier segments (256 KiB..256 MiB) up to 2x pages, and isolates
//! its free-lists from visited-table slabs. This pool manages linear memory in exact 64 KiB
//! page extents with left/right coalescing, best-fit splitting, top-of-memory delta growth,
//! in-place page resize, and a zero-overhead small-object slab layer sharing the same pages.

const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const Alignment = std.mem.Alignment;
const Allocator = std.mem.Allocator;

const is_wasm_freestanding = builtin.target.cpu.arch == .wasm32 or
    builtin.target.os.tag == .freestanding;

pub const wasm_page_bytes: usize = 65536;
pub const wasm_page_u64s: usize = wasm_page_bytes / @sizeOf(u64);
/// Orders `0..15` span `1` page (64 KiB) through `32768` pages (2 GiB).
pub const max_order: usize = 16;

const max_extents: usize = 512;
const min_small_shift: u6 = 3; // 8 B (>= @sizeOf(usize) on both 32- and 64-bit)
const max_small_bytes: usize = wasm_page_bytes / 2; // 32 KiB
const max_small_shift: u6 = 15;
const small_class_count: usize = (max_small_shift - min_small_shift) + 1;

comptime {
    assert(wasm_page_bytes == 65536);
    assert((@as(usize, 1) << min_small_shift) >= @sizeOf(usize));
    assert((@as(usize, 1) << max_small_shift) == max_small_bytes);
}

pub fn order_for_len(n: usize) ?usize {
    if (n < wasm_page_u64s or !std.math.isPowerOfTwo(n)) return null;
    const pages = n / wasm_page_u64s;
    assert(pages >= 1);
    assert(std.math.isPowerOfTwo(pages));
    const order: usize = @ctz(pages);
    if (order >= max_order) return null;
    return order;
}

pub const Extent = struct {
    base_page: usize,
    num_pages: usize,
    seq: u32,
};

const OverflowNode = extern struct {
    next: usize,
    num_pages: usize,
};

pub const Pool = struct {
    extents: [max_extents]Extent = undefined,
    ext_len: usize = 0,
    overflow_head: usize = 0,
    seq: u32 = 0,
    pooled_bytes: usize = 0,
    grow_calls: u64 = 0,
    reuse_hits: u64 = 0,

    fn lower_bound(self: *const Pool, base_page: usize) usize {
        assert(self.ext_len <= max_extents);
        var lo: usize = 0;
        var hi: usize = self.ext_len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (self.extents[mid].base_page < base_page) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        assert(lo <= self.ext_len);
        return lo;
    }

    fn remove_extent(self: *Pool, idx: usize) void {
        assert(idx < self.ext_len);
        assert(self.ext_len <= max_extents);
        const rem = self.ext_len - idx - 1;
        if (rem > 0) {
            std.mem.copyForwards(
                Extent,
                self.extents[idx .. idx + rem],
                self.extents[idx + 1 .. self.ext_len],
            );
        }
        self.ext_len -= 1;
    }

    fn insert_extent(self: *Pool, idx: usize, ext: Extent) void {
        assert(idx <= self.ext_len);
        assert(self.ext_len < max_extents);
        const rem = self.ext_len - idx;
        if (rem > 0) {
            std.mem.copyBackwards(
                Extent,
                self.extents[idx + 1 .. self.ext_len + 1],
                self.extents[idx..self.ext_len],
            );
        }
        self.extents[idx] = ext;
        self.ext_len += 1;
    }

    pub fn free_pages(self: *Pool, addr: usize, pages: usize) void {
        if (addr == 0 or (addr & (wasm_page_bytes - 1)) != 0 or pages == 0) @trap();
        const byte_len = std.math.mul(usize, pages, wasm_page_bytes) catch @trap();
        const base = addr / wasm_page_bytes;
        const end = std.math.add(usize, base, pages) catch @trap();
        self.seq +%= 1;
        self.pooled_bytes += byte_len;

        const idx = self.lower_bound(base);
        const merge_left = idx > 0 and
            self.extents[idx - 1].base_page + self.extents[idx - 1].num_pages == base;
        const merge_right = idx < self.ext_len and self.extents[idx].base_page == end;
        if (merge_left and merge_right) {
            self.extents[idx - 1].num_pages += pages + self.extents[idx].num_pages;
            self.extents[idx - 1].seq = self.seq;
            self.remove_extent(idx);
            return;
        }
        if (merge_left) {
            self.extents[idx - 1].num_pages += pages;
            self.extents[idx - 1].seq = self.seq;
            return;
        }
        if (merge_right) {
            self.extents[idx].base_page = base;
            self.extents[idx].num_pages += pages;
            self.extents[idx].seq = self.seq;
            return;
        }
        if (self.ext_len < max_extents) {
            self.insert_extent(idx, .{ .base_page = base, .num_pages = pages, .seq = self.seq });
            return;
        }
        const node: *OverflowNode = @ptrFromInt(addr);
        node.* = .{ .next = self.overflow_head, .num_pages = pages };
        self.overflow_head = addr;
    }

    fn take_from_extent(self: *Pool, idx: usize, pages: usize, zero: bool) [*]u8 {
        assert(idx < self.ext_len);
        assert(self.extents[idx].num_pages >= pages);
        const byte_len = pages * wasm_page_bytes;
        const take_base = self.extents[idx].base_page;
        if (self.extents[idx].num_pages == pages) {
            self.remove_extent(idx);
        } else {
            // Carve from the low end so an extent at top-of-memory stays top-adjacent.
            self.extents[idx].base_page += pages;
            self.extents[idx].num_pages -= pages;
        }
        if (self.pooled_bytes < byte_len) @trap();
        self.pooled_bytes -= byte_len;
        self.reuse_hits += 1;
        const ptr: [*]u8 = @ptrFromInt(take_base * wasm_page_bytes);
        if (zero) @memset(ptr[0..byte_len], 0);
        return ptr;
    }

    fn pop_overflow(self: *Pool, pages: usize, zero: bool) ?[*]u8 {
        assert(pages >= 1);
        assert(self.ext_len <= max_extents);
        var prev_ptr: *usize = &self.overflow_head;
        var cur = self.overflow_head;
        while (cur != 0) {
            const node: *OverflowNode = @ptrFromInt(cur);
            if (node.num_pages >= pages) {
                const total_pages = node.num_pages;
                prev_ptr.* = node.next;
                const byte_len = pages * wasm_page_bytes;
                if (self.pooled_bytes < byte_len) @trap();
                self.pooled_bytes -= byte_len;
                self.reuse_hits += 1;
                if (total_pages > pages) {
                    const rem_addr = cur + byte_len;
                    const rem_pages = total_pages - pages;
                    self.pooled_bytes -= rem_pages * wasm_page_bytes;
                    self.free_pages(rem_addr, rem_pages);
                }
                const ptr: [*]u8 = @ptrFromInt(cur);
                if (zero) @memset(ptr[0..byte_len], 0);
                return ptr;
            }
            prev_ptr = &node.next;
            cur = node.next;
        }
        return null;
    }

    pub fn pop_pages(self: *Pool, pages: usize, zero: bool) ?[*]u8 {
        if (pages == 0) return null;
        assert(self.ext_len <= max_extents);
        var best_idx: ?usize = null;
        var best_pages: usize = std.math.maxInt(usize);
        var best_seq: u32 = 0;
        for (self.extents[0..self.ext_len], 0..) |ext, i| {
            if (ext.num_pages < pages) continue;
            const better_fit = ext.num_pages < best_pages;
            const tie_lifo = ext.num_pages == best_pages and ext.seq >= best_seq;
            if (better_fit or tie_lifo) {
                best_idx = i;
                best_pages = ext.num_pages;
                best_seq = ext.seq;
            }
        }
        if (best_idx) |idx| return self.take_from_extent(idx, pages, zero);
        if (self.overflow_head != 0) return self.pop_overflow(pages, zero);
        return null;
    }

    pub fn push(self: *Pool, tab: []u64) void {
        if (tab.len < wasm_page_u64s or (tab.len % wasm_page_u64s) != 0) @trap();
        const pages = tab.len / wasm_page_u64s;
        assert(pages >= 1);
        assert((@intFromPtr(tab.ptr) & (wasm_page_bytes - 1)) == 0);
        self.free_pages(@intFromPtr(tab.ptr), pages);
    }

    pub fn pop(self: *Pool, n: usize) ?[]u64 {
        if (n < wasm_page_u64s or (n % wasm_page_u64s) != 0) return null;
        const pages = n / wasm_page_u64s;
        assert(pages >= 1);
        assert(pages * wasm_page_u64s == n);
        const ptr = self.pop_pages(pages, true) orelse return null;
        return @as([*]u64, @ptrCast(@alignCast(ptr)))[0..n];
    }

    fn try_extend_top_wasm(self: *Pool, pages: usize, zero: bool) ?[*]u8 {
        if (comptime !is_wasm_freestanding) return null;
        if (self.ext_len == 0) return null;
        const last_idx = self.ext_len - 1;
        const last = self.extents[last_idx];
        const mem_pages: usize = @wasmMemorySize(0);
        if (last.base_page + last.num_pages != mem_pages) return null;
        assert(last.num_pages < pages);
        const delta = pages - last.num_pages;
        const prev = @wasmMemoryGrow(0, delta);
        if (prev < 0) return null;
        if (@as(usize, @intCast(prev)) != mem_pages) return null;
        const have = last.num_pages;
        const have_bytes = have * wasm_page_bytes;
        self.ext_len -= 1;
        if (self.pooled_bytes < have_bytes) @trap();
        self.pooled_bytes -= have_bytes;
        self.reuse_hits += 1;
        self.grow_calls += 1;
        const ptr: [*]u8 = @ptrFromInt(last.base_page * wasm_page_bytes);
        // Only the reused prefix may be dirty; freshly grown WASM pages are guaranteed zero.
        if (zero) @memset(ptr[0..have_bytes], 0);
        return ptr;
    }

    pub fn alloc_wasm_pages_opt(self: *Pool, pages: usize, zero: bool) ?[*]u8 {
        if (pages == 0) return null;
        if (pages > std.math.maxInt(usize) / wasm_page_bytes) return null;
        const byte_len = pages * wasm_page_bytes;
        if (self.pop_pages(pages, zero)) |reused| return reused;
        if (self.try_extend_top_wasm(pages, zero)) |extended| return extended;
        if (comptime !is_wasm_freestanding) return null;
        const prev = @wasmMemoryGrow(0, pages);
        if (prev < 0) return null;
        const prev_pages: usize = @intCast(prev);
        if (prev_pages > std.math.maxInt(usize) / wasm_page_bytes) return null;
        const addr = prev_pages * wasm_page_bytes;
        if (addr == 0 or byte_len - 1 > std.math.maxInt(usize) - addr) return null;
        assert((addr & (wasm_page_bytes - 1)) == 0);
        self.grow_calls += 1;
        return @ptrFromInt(addr);
    }

    pub fn alloc_wasm_pages(
        self: *Pool,
        pages: usize,
        zero: bool,
    ) error{OutOfMemory}![*]u8 {
        assert(self.ext_len <= max_extents);
        const ptr = self.alloc_wasm_pages_opt(pages, zero) orelse return error.OutOfMemory;
        assert((@intFromPtr(ptr) & (wasm_page_bytes - 1)) == 0);
        return ptr;
    }

    pub fn try_resize_pages(
        self: *Pool,
        addr: usize,
        old_pages: usize,
        new_pages: usize,
    ) bool {
        assert(addr != 0);
        assert((addr & (wasm_page_bytes - 1)) == 0);
        if (new_pages == 0 or old_pages == 0) return false;
        if (new_pages == old_pages) return true;
        const base = addr / wasm_page_bytes;
        if (new_pages < old_pages) {
            const tail_addr = (base + new_pages) * wasm_page_bytes;
            self.free_pages(tail_addr, old_pages - new_pages);
            return true;
        }
        const end_page = base + old_pages;
        const need = new_pages - old_pages;
        const idx = self.lower_bound(end_page);
        if (idx < self.ext_len and self.extents[idx].base_page == end_page) {
            const avail = self.extents[idx].num_pages;
            if (avail >= need) {
                _ = self.take_from_extent(idx, need, false);
                return true;
            }
            if (comptime is_wasm_freestanding) {
                const mem_pages: usize = @wasmMemorySize(0);
                if (end_page + avail == mem_pages) {
                    const delta = need - avail;
                    const prev = @wasmMemoryGrow(0, delta);
                    if (prev >= 0 and @as(usize, @intCast(prev)) == mem_pages) {
                        _ = self.take_from_extent(idx, avail, false);
                        self.grow_calls += 1;
                        return true;
                    }
                }
            }
            return false;
        }
        if (comptime is_wasm_freestanding) {
            const mem_pages: usize = @wasmMemorySize(0);
            if (end_page == mem_pages) {
                const prev = @wasmMemoryGrow(0, need);
                if (prev >= 0 and @as(usize, @intCast(prev)) == mem_pages) {
                    self.grow_calls += 1;
                    return true;
                }
            }
        }
        return false;
    }
};

const SmallSlabs = struct {
    next_addrs: [small_class_count]usize = @splat(0),
    frees: [small_class_count]usize = @splat(0),

    fn class_for(len: usize, align_bytes: usize) ?usize {
        assert(len > 0);
        assert(std.math.isPowerOfTwo(align_bytes));
        const req = @max(@max(len, align_bytes), @as(usize, 1) << min_small_shift);
        if (req > max_small_bytes) return null;
        const slot_size = std.math.ceilPowerOfTwoAssert(usize, req);
        return @ctz(slot_size) - min_small_shift;
    }

    fn alloc_small(self: *SmallSlabs, pool: *Pool, class: usize) ?[*]u8 {
        assert(class < small_class_count);
        const slot_size: usize = @as(usize, 1) << @intCast(class + min_small_shift);
        assert(slot_size <= max_small_bytes);
        if (self.frees[class] != 0) {
            const addr = self.frees[class];
            const next_ptr: *const usize = @ptrFromInt(addr);
            self.frees[class] = next_ptr.*;
            return @ptrFromInt(addr);
        }
        const cur = self.next_addrs[class];
        if ((cur & (wasm_page_bytes - 1)) == 0) {
            const page = pool.alloc_wasm_pages_opt(1, false) orelse return null;
            const addr = @intFromPtr(page);
            self.next_addrs[class] = addr + slot_size;
            return page;
        }
        self.next_addrs[class] = cur + slot_size;
        return @ptrFromInt(cur);
    }

    fn free_small(self: *SmallSlabs, addr: usize, class: usize) void {
        assert(class < small_class_count);
        assert(addr != 0);
        const node: *usize = @ptrFromInt(addr);
        node.* = self.frees[class];
        self.frees[class] = addr;
    }
};

var global_pool: Pool = .{};
var global_small: SmallSlabs = .{};

fn pages_for_bytes(len: usize) ?usize {
    assert(wasm_page_bytes == 65536);
    if (len == 0 or len > std.math.maxInt(usize) - (wasm_page_bytes - 1)) return null;
    const pages = (len + wasm_page_bytes - 1) / wasm_page_bytes;
    assert(pages >= 1);
    return pages;
}

fn wasm_alloc_impl(_: *anyopaque, len: usize, alignment: Alignment, _: usize) ?[*]u8 {
    assert(len > 0);
    const align_bytes = alignment.toByteUnits();
    assert(std.math.isPowerOfTwo(align_bytes));
    if (SmallSlabs.class_for(len, align_bytes)) |class| {
        return global_small.alloc_small(&global_pool, class);
    }
    if (align_bytes > wasm_page_bytes) return null;
    const pages = pages_for_bytes(len) orelse return null;
    return global_pool.alloc_wasm_pages_opt(pages, false);
}

fn wasm_resize_impl(
    _: *anyopaque,
    buf: []u8,
    alignment: Alignment,
    new_len: usize,
    _: usize,
) bool {
    assert(buf.len > 0);
    const align_bytes = alignment.toByteUnits();
    assert(std.math.isPowerOfTwo(align_bytes));
    const old_class = SmallSlabs.class_for(buf.len, align_bytes);
    const new_class = if (new_len > 0) SmallSlabs.class_for(new_len, align_bytes) else null;
    if (old_class != null) {
        return new_class != null and old_class.? == new_class.?;
    }
    if (new_class != null or new_len == 0) return false;
    const old_pages = pages_for_bytes(buf.len) orelse return false;
    const new_pages = pages_for_bytes(new_len) orelse return false;
    return global_pool.try_resize_pages(@intFromPtr(buf.ptr), old_pages, new_pages);
}

fn wasm_remap_impl(
    ctx: *anyopaque,
    buf: []u8,
    alignment: Alignment,
    new_len: usize,
    ret_addr: usize,
) ?[*]u8 {
    assert(buf.len > 0);
    assert(alignment.toByteUnits() >= 1);
    return if (wasm_resize_impl(ctx, buf, alignment, new_len, ret_addr)) buf.ptr else null;
}

fn wasm_free_impl(_: *anyopaque, buf: []u8, alignment: Alignment, _: usize) void {
    assert(buf.len > 0);
    const align_bytes = alignment.toByteUnits();
    assert(std.math.isPowerOfTwo(align_bytes));
    if (SmallSlabs.class_for(buf.len, align_bytes)) |class| {
        global_small.free_small(@intFromPtr(buf.ptr), class);
        return;
    }
    const pages = std.math.divCeil(usize, buf.len, wasm_page_bytes) catch @trap();
    global_pool.free_pages(@intFromPtr(buf.ptr), pages);
}

const wasm_allocator_vtable: Allocator.VTable = .{
    .alloc = wasm_alloc_impl,
    .resize = wasm_resize_impl,
    .remap = wasm_remap_impl,
    .free = wasm_free_impl,
};

/// Unified `wasm32-freestanding` allocator sharing `global_pool` with visited tables & frontiers.
pub const wasm_allocator: Allocator = .{
    .ptr = undefined,
    .vtable = &wasm_allocator_vtable,
};

pub fn alloc(gpa: Allocator, len: u64) error{OutOfMemory}![]u64 {
    if (len == 0) @trap();
    if (len > std.math.maxInt(usize) / @sizeOf(u64)) return error.OutOfMemory;
    const n: usize = @intCast(len);
    assert(n > 0);
    if (comptime is_wasm_freestanding) {
        if (n >= wasm_page_u64s and (n % wasm_page_u64s) == 0) {
            const ptr = try global_pool.alloc_wasm_pages(n / wasm_page_u64s, true);
            return @as([*]u64, @ptrCast(@alignCast(ptr)))[0..n];
        }
    }
    const buf = try gpa.alloc(u64, n);
    @memset(buf, 0);
    return buf;
}

/// Allocates a page-aligned `u64` buffer without zeroing reused WASM pages (for frontier bags).
pub fn alloc_uninit(gpa: Allocator, len: u64) error{OutOfMemory}![]u64 {
    if (len == 0) @trap();
    if (len > std.math.maxInt(usize) / @sizeOf(u64)) return error.OutOfMemory;
    const n: usize = @intCast(len);
    assert(n > 0);
    if (comptime is_wasm_freestanding) {
        if (n >= wasm_page_u64s and (n % wasm_page_u64s) == 0) {
            const ptr = try global_pool.alloc_wasm_pages(n / wasm_page_u64s, false);
            return @as([*]u64, @ptrCast(@alignCast(ptr)))[0..n];
        }
    }
    return gpa.alloc(u64, n);
}

pub fn free(gpa: Allocator, tab: []u64) void {
    if (tab.len == 0) @trap();
    assert(tab.len > 0);
    if (comptime is_wasm_freestanding) {
        if (tab.len >= wasm_page_u64s and (tab.len % wasm_page_u64s) == 0) {
            global_pool.push(tab);
            return;
        }
    }
    gpa.free(tab);
}

pub fn pooled_bytes_total() usize {
    assert(global_pool.ext_len <= max_extents);
    assert((global_pool.pooled_bytes & (wasm_page_bytes - 1)) == 0);
    return global_pool.pooled_bytes;
}

test "aot_wasm_pool: order calculation and bounds" {
    const t = std.testing;
    try t.expectEqual(@as(?usize, null), order_for_len(0));
    try t.expectEqual(@as(?usize, null), order_for_len(wasm_page_u64s - 1));
    try t.expectEqual(@as(?usize, null), order_for_len(wasm_page_u64s + 1));
    try t.expectEqual(@as(?usize, 0), order_for_len(wasm_page_u64s));
    try t.expectEqual(@as(?usize, 1), order_for_len(wasm_page_u64s * 2));
    try t.expectEqual(@as(?usize, 8), order_for_len(wasm_page_u64s * 256));
    try t.expectEqual(@as(?usize, 15), order_for_len(wasm_page_u64s * 32768));
    if (@sizeOf(usize) >= 8) {
        try t.expectEqual(@as(?usize, null), order_for_len(wasm_page_u64s * 65536));
    }
}

test "aot_wasm_pool: coalescing, splitting, in-place resize, and full zeroing" {
    const t = std.testing;
    const align64k: Alignment = comptime .fromByteUnits(wasm_page_bytes);
    const backing = try t.allocator.alignedAlloc(u64, align64k, wasm_page_u64s * 8);
    defer t.allocator.free(backing);
    @memset(backing, 0xAAAA_BBBB_CCCC_DDDD);

    var pool: Pool = .{};
    // Push 3 adjacent slabs out of order: pages [0..2), [4..8), [2..4) -> coalesce into [0..8).
    pool.push(backing[0 .. wasm_page_u64s * 2]);
    pool.push(backing[wasm_page_u64s * 4 .. wasm_page_u64s * 8]);
    try t.expectEqual(@as(usize, 2), pool.ext_len);
    pool.push(backing[wasm_page_u64s * 2 .. wasm_page_u64s * 4]);
    try t.expectEqual(@as(usize, 1), pool.ext_len);
    try t.expectEqual(@as(usize, wasm_page_bytes * 8), pool.pooled_bytes);

    // Pop 3 pages (splitting the 8-page extent into [0..3) returned + [3..8) remaining).
    const s3 = pool.pop(wasm_page_u64s * 3).?;
    try t.expectEqual(backing.ptr, s3.ptr);
    for (s3) |w| try t.expectEqual(@as(u64, 0), w);
    try t.expectEqual(@as(usize, wasm_page_bytes * 5), pool.pooled_bytes);

    // In-place grow [0..3) -> [0..6) using adjacent free extent [3..8).
    try t.expect(pool.try_resize_pages(@intFromPtr(s3.ptr), 3, 6));
    try t.expectEqual(@as(usize, wasm_page_bytes * 2), pool.pooled_bytes);

    // In-place shrink [0..6) -> [0..4) returns [4..6) and coalesces with [6..8) -> [4..8).
    try t.expect(pool.try_resize_pages(@intFromPtr(s3.ptr), 6, 4));
    try t.expectEqual(@as(usize, 1), pool.ext_len);
    try t.expectEqual(@as(usize, wasm_page_bytes * 4), pool.pooled_bytes);

    // Pop remaining 4 pages -> exact fit, pool empty.
    const s4 = pool.pop(wasm_page_u64s * 4).?;
    try t.expectEqual(backing[wasm_page_u64s * 4 ..].ptr, s4.ptr);
    for (s4) |w| try t.expectEqual(@as(u64, 0), w);
    try t.expectEqual(@as(usize, 0), pool.pooled_bytes);
    try t.expectEqual(@as(usize, 0), pool.ext_len);
    try t.expectEqual(@as(?[]u64, null), pool.pop(wasm_page_u64s));
}

test "aot_wasm_pool: small slab class sizing avoids power-of-two doubling" {
    const t = std.testing;
    // Exact power-of-two sizes must stay in their own class (unlike BrkAllocator's +sizeof(usize)).
    try t.expectEqual(@as(?usize, 0), SmallSlabs.class_for(8, 8));
    try t.expectEqual(@as(?usize, 1), SmallSlabs.class_for(16, 8));
    try t.expectEqual(@as(?usize, 9), SmallSlabs.class_for(4096, 8));
    try t.expectEqual(@as(?usize, 12), SmallSlabs.class_for(32768, 8));
    try t.expectEqual(@as(?usize, null), SmallSlabs.class_for(32769, 8));
    try t.expectEqual(@as(?usize, null), SmallSlabs.class_for(65536, 8));

    const align64k: Alignment = comptime .fromByteUnits(wasm_page_bytes);
    const backing = try t.allocator.alignedAlloc(u64, align64k, wasm_page_u64s * 2);
    defer t.allocator.free(backing);
    var pool: Pool = .{};
    pool.push(backing);
    var small: SmallSlabs = .{};
    const p1 = small.alloc_small(&pool, 0).?;
    const p2 = small.alloc_small(&pool, 0).?;
    try t.expectEqual(@intFromPtr(p1) + 8, @intFromPtr(p2));
    small.free_small(@intFromPtr(p1), 0);
    const p3 = small.alloc_small(&pool, 0).?;
    try t.expectEqual(p1, p3);
}

test "aot_wasm_pool: overflow propagates OutOfMemory" {
    const t = std.testing;
    try t.expectError(error.OutOfMemory, alloc(t.allocator, std.math.maxInt(u64)));
    try t.expectError(error.OutOfMemory, alloc_uninit(t.allocator, std.math.maxInt(u64)));
    const small = try alloc(t.allocator, 16);
    defer free(t.allocator, small);
    for (small) |w| try t.expectEqual(@as(u64, 0), w);
}
