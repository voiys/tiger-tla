//! Exact-page table allocator pool for `wasm32-freestanding`.
//!
//! `std.heap.BrkAllocator` appends an intrusive word to every allocation, which turns an exact
//! power-of-two table (e.g. 16 MiB) into a 2x page request (32 MiB) plus a redundant zero-fill.
//! This pool grows WebAssembly linear memory directly in exact 64 KiB page powers of two (skipping
//! `@memset` on freshly grown pages, which the WebAssembly spec guarantees are zero-initialized)
//! and keeps freed slabs in per-order intrusive free-lists so subsequent checks reuse them with
//! zero new `@wasmMemoryGrow` calls.

const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const is_wasm_freestanding = builtin.target.cpu.arch == .wasm32 or
    builtin.target.os.tag == .freestanding;

pub const wasm_page_bytes: usize = 65536;
pub const wasm_page_u64s: usize = wasm_page_bytes / @sizeOf(u64);
/// Orders `0..15` span `1` page (64 KiB) through `32768` pages (2 GiB).
pub const max_order: usize = 16;

pub fn order_for_len(n: usize) ?usize {
    if (n < wasm_page_u64s or !std.math.isPowerOfTwo(n)) return null;
    const pages = n / wasm_page_u64s;
    assert(pages >= 1);
    assert(std.math.isPowerOfTwo(pages));
    const order: usize = @ctz(pages);
    if (order >= max_order) return null;
    return order;
}

pub const Pool = struct {
    heads: [max_order]usize = @splat(0),
    pooled_bytes: usize = 0,
    grow_calls: u64 = 0,
    reuse_hits: u64 = 0,

    pub fn push(self: *Pool, tab: []u64) void {
        if (tab.len < wasm_page_u64s) @trap();
        const order = order_for_len(tab.len) orelse @trap();
        const addr = @intFromPtr(tab.ptr);
        const byte_len = tab.len * @sizeOf(u64);
        if (addr == 0 or (addr & (wasm_page_bytes - 1)) != 0) @trap();
        tab[0] = self.heads[order];
        self.heads[order] = addr;
        self.pooled_bytes += byte_len;
    }

    pub fn pop(self: *Pool, n: usize) ?[]u64 {
        const order = order_for_len(n) orelse return null;
        const addr = self.heads[order];
        if (addr == 0) return null;
        const byte_len = n * @sizeOf(u64);
        if ((addr & (wasm_page_bytes - 1)) != 0) @trap();
        const head_word: *const u64 = @ptrFromInt(addr);
        self.heads[order] = @intCast(head_word.*);
        if (self.pooled_bytes < byte_len) @trap();
        self.pooled_bytes -= byte_len;
        self.reuse_hits += 1;
        const buf = @as([*]u64, @ptrFromInt(addr))[0..n];
        @memset(buf, 0);
        return buf;
    }

    fn alloc_wasm_pages(self: *Pool, n: usize) error{OutOfMemory}![]u64 {
        if (order_for_len(n) == null) return error.OutOfMemory;
        if (self.pop(n)) |reused| return reused;
        const pages = n / wasm_page_u64s;
        const byte_len = pages * wasm_page_bytes;
        const prev = @wasmMemoryGrow(0, pages);
        if (prev < 0) return error.OutOfMemory;
        const prev_pages: usize = @intCast(prev);
        const addr = std.math.mul(usize, prev_pages, wasm_page_bytes) catch
            return error.OutOfMemory;
        if (addr == 0 or byte_len - 1 > std.math.maxInt(usize) - addr) {
            return error.OutOfMemory;
        }
        if ((addr & (wasm_page_bytes - 1)) != 0) return error.OutOfMemory;
        self.grow_calls += 1;
        // WebAssembly guarantees freshly grown linear memory pages are zero-initialized.
        return @as([*]u64, @ptrFromInt(addr))[0..n];
    }
};

var global_pool: Pool = .{};

pub fn alloc(gpa: Allocator, len: u64) error{OutOfMemory}![]u64 {
    if (len == 0) @trap();
    if (len > std.math.maxInt(usize) / @sizeOf(u64)) return error.OutOfMemory;
    const n: usize = @intCast(len);
    if (comptime is_wasm_freestanding) {
        if (n >= wasm_page_u64s and std.math.isPowerOfTwo(n)) {
            return global_pool.alloc_wasm_pages(n);
        }
    }
    const buf = try gpa.alloc(u64, n);
    @memset(buf, 0);
    return buf;
}

pub fn free(gpa: Allocator, tab: []u64) void {
    if (tab.len == 0) @trap();
    if (comptime is_wasm_freestanding) {
        if (tab.len >= wasm_page_u64s and std.math.isPowerOfTwo(tab.len)) {
            global_pool.push(tab);
            return;
        }
    }
    gpa.free(tab);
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

test "aot_wasm_pool: lifo reuse and full zeroing of dirty slabs" {
    const t = std.testing;
    const align64k: std.mem.Alignment = comptime .fromByteUnits(wasm_page_bytes);
    const backing_a = try t.allocator.alignedAlloc(u64, align64k, wasm_page_u64s * 2);
    defer t.allocator.free(backing_a);
    const backing_b = try t.allocator.alignedAlloc(u64, align64k, wasm_page_u64s * 2);
    defer t.allocator.free(backing_b);
    @memset(backing_a, 0xAAAA_BBBB_CCCC_DDDD);
    @memset(backing_b, 0x1111_2222_3333_4444);

    var pool: Pool = .{};
    try t.expectEqual(@as(?[]u64, null), pool.pop(wasm_page_u64s * 2));
    pool.push(backing_a);
    pool.push(backing_b);
    try t.expectEqual(@as(usize, wasm_page_bytes * 4), pool.pooled_bytes);

    const got_b = pool.pop(wasm_page_u64s * 2).?;
    try t.expectEqual(backing_b.ptr, got_b.ptr);
    for (got_b) |w| try t.expectEqual(@as(u64, 0), w);

    const got_a = pool.pop(wasm_page_u64s * 2).?;
    try t.expectEqual(backing_a.ptr, got_a.ptr);
    for (got_a) |w| try t.expectEqual(@as(u64, 0), w);

    try t.expectEqual(@as(usize, 0), pool.pooled_bytes);
    try t.expectEqual(@as(u64, 2), pool.reuse_hits);
    try t.expectEqual(@as(?[]u64, null), pool.pop(wasm_page_u64s * 2));
}

test "aot_wasm_pool: overflow propagates OutOfMemory" {
    const t = std.testing;
    try t.expectError(error.OutOfMemory, alloc(t.allocator, std.math.maxInt(u64)));
    const small = try alloc(t.allocator, 16);
    defer free(t.allocator, small);
    for (small) |w| try t.expectEqual(@as(u64, 0), w);
}
