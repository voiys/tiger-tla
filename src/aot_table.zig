//! Virtual memory for visited tables, including chunk release during parallel rehash.
const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const plan = @import("plan.zig");
const wasm_pool = @import("aot_wasm_pool.zig");
const is_wasm_or_freestanding = builtin.target.cpu.arch == .wasm32 or
    builtin.target.os.tag == .freestanding;
const use_posix_mmap = !is_wasm_or_freestanding and builtin.os.tag != .windows;
const hugepage_min_bytes = plan.AotThresholds.hugepage_min_bytes;
const rehash_pol = plan.RehashPolicy.for_preset(.aot);
const rehash_chunk_bytes = rehash_pol.chunk_bytes;
const rehash_dontneed_min_bytes = rehash_pol.dontneed_min_bytes;

/// Zero-filled table mapping (all-zero = empty slot, no init pass needed on mmap).
pub fn alloc(gpa: Allocator, len: u64) error{OutOfMemory}![]u64 {
    assert(len > 0);
    if (comptime is_wasm_or_freestanding) return wasm_pool.alloc(gpa, len);
    assert(len <= std.math.maxInt(usize) / 8);
    if (comptime !use_posix_mmap) {
        const words = try gpa.alloc(u64, @intCast(len));
        @memset(words, 0);
        return words;
    }
    const mem = std.posix.mmap(null, len * 8, .{ .READ = true, .WRITE = true }, .{
        .TYPE = .PRIVATE,
        .ANONYMOUS = true,
    }, -1, 0) catch return error.OutOfMemory;
    if (comptime builtin.os.tag == .linux) {
        if (len * 8 >= hugepage_min_bytes) {
            _ = std.os.linux.madvise(mem.ptr, len * 8, std.os.linux.MADV.HUGEPAGE);
        }
    }
    const words: [*]u64 = @ptrCast(@alignCast(mem.ptr));
    return words[0..len];
}

pub fn free(gpa: Allocator, tab: []u64) void {
    assert(tab.len > 0);
    if (comptime is_wasm_or_freestanding) return wasm_pool.free(gpa, tab);
    if (comptime !use_posix_mmap) {
        gpa.free(tab);
        return;
    }
    const bytes: []align(std.heap.page_size_min) u8 = @alignCast(std.mem.sliceAsBytes(tab));
    assert(bytes.len == tab.len * 8);
    std.posix.munmap(bytes);
}

pub fn release_old_chunk(old_tab: []u64, chunk_idx: u64) void {
    const old_bytes: u64 = @as(u64, old_tab.len) * @sizeOf(u64);
    assert(old_bytes >= rehash_dontneed_min_bytes);
    assert((chunk_idx + 1) * rehash_chunk_bytes <= old_bytes);
    if (comptime builtin.os.tag == .linux) {
        const base: [*]u8 = @ptrCast(old_tab.ptr);
        const ptr: [*]align(std.heap.page_size_min) u8 = @alignCast(
            base + @as(usize, @intCast(chunk_idx * rehash_chunk_bytes)),
        );
        _ = std.os.linux.madvise(ptr, rehash_chunk_bytes, std.os.linux.MADV.DONTNEED);
    }
}

fn unmap_chunk_range(old_tab: []u64, start_chunk: u32, end_chunk: u32) void {
    assert(start_chunk < end_chunk);
    const old_bytes: usize = old_tab.len * @sizeOf(u64);
    const start_byte: usize = @as(usize, start_chunk) * rehash_chunk_bytes;
    const end_byte: usize = @as(usize, end_chunk) * rehash_chunk_bytes;
    assert(end_byte <= old_bytes);
    assert(start_byte % std.heap.page_size_min == 0);
    assert((end_byte - start_byte) % std.heap.page_size_min == 0);
    const base: [*]u8 = @ptrCast(old_tab.ptr);
    const slice: []align(std.heap.page_size_min) u8 = @alignCast(base[start_byte..end_byte]);
    std.posix.munmap(slice);
}

/// Exact-once contiguous-prefix chunk unmapper for large Darwin anonymous table rehashes.
/// Workers claim disjoint chunks via `rehash_cursor`, mark completion, and at most one thread
/// advances `unmapped_head` to coalesce consecutive completed chunks into one `munmap`.
/// On Linux/WASM or tables below `rehash_dontneed_min_bytes`, falls back to existing cleanup.
pub const ChunkReclaim = struct {
    const inline_cap: usize = 2048;

    active: bool = false,
    n_chunks: u32 = 0,
    unmapped_head: u32 = 0,
    busy: std.atomic.Value(u32) = .init(0),
    done_buf: [inline_cap]u8 = undefined,
    done_heap: ?[]u8 = null,

    pub fn init_in_place(
        self: *ChunkReclaim,
        gpa: Allocator,
        old_tab: []u64,
    ) Allocator.Error!void {
        assert(old_tab.len > 0);
        comptime assert(rehash_chunk_bytes % std.heap.page_size_min == 0);
        self.active = false;
        self.n_chunks = 0;
        self.unmapped_head = 0;
        self.busy = .init(0);
        self.done_heap = null;
        if (comptime builtin.os.tag != .macos) return;
        const old_bytes: u64 = @as(u64, old_tab.len) * @sizeOf(u64);
        if (old_bytes < rehash_dontneed_min_bytes) return;
        if (old_bytes % rehash_chunk_bytes != 0) return;
        const n: u32 = @intCast(old_bytes / rehash_chunk_bytes);
        assert(n >= 1);
        try self.init_tracker(gpa, n);
    }

    fn init_tracker(self: *ChunkReclaim, gpa: Allocator, n_chunks: u32) Allocator.Error!void {
        assert(n_chunks >= 1);
        assert(!self.active);
        if (n_chunks <= inline_cap) {
            @memset(self.done_buf[0..n_chunks], 0);
        } else {
            const h = try gpa.alloc(u8, n_chunks);
            @memset(h, 0);
            self.done_heap = h;
        }
        self.n_chunks = n_chunks;
        self.unmapped_head = 0;
        self.busy = .init(0);
        self.active = true;
    }

    fn done_slice(self: *ChunkReclaim) []u8 {
        assert(self.active);
        assert(self.n_chunks > 0);
        if (self.done_heap) |h| return h[0..self.n_chunks];
        return self.done_buf[0..self.n_chunks];
    }

    fn advance_with(
        self: *ChunkReclaim,
        ctx: anytype,
        comptime release_fn: fn (@TypeOf(ctx), u32, u32) void,
    ) void {
        assert(self.active);
        assert(self.n_chunks > 0);
        const done = self.done_slice();
        var steps: u32 = 0;
        while (steps <= self.n_chunks) : (steps += 1) {
            if (self.busy.cmpxchgStrong(0, 1, .seq_cst, .seq_cst) != null) return;
            const start = self.unmapped_head;
            var end = start;
            while (end < self.n_chunks and @atomicLoad(u8, &done[end], .acquire) != 0) {
                end += 1;
            }
            self.unmapped_head = end;
            if (end > start) release_fn(ctx, start, end);
            self.busy.store(0, .seq_cst);
            if (end >= self.n_chunks or @atomicLoad(u8, &done[end], .seq_cst) == 0) return;
        }
    }

    fn mark_done_with(
        self: *ChunkReclaim,
        chunk_idx: u32,
        ctx: anytype,
        comptime release_fn: fn (@TypeOf(ctx), u32, u32) void,
    ) void {
        assert(self.active);
        assert(chunk_idx < self.n_chunks);
        const done = self.done_slice();
        assert(@atomicLoad(u8, &done[chunk_idx], .monotonic) == 0);
        @atomicStore(u8, &done[chunk_idx], 1, .seq_cst);
        self.advance_with(ctx, release_fn);
    }

    fn finish_with(
        self: *ChunkReclaim,
        gpa: Allocator,
        ctx: anytype,
        comptime release_fn: fn (@TypeOf(ctx), u32, u32) void,
    ) void {
        assert(self.active);
        assert(self.busy.load(.acquire) == 0);
        const head = self.unmapped_head;
        assert(head <= self.n_chunks);
        if (head < self.n_chunks) release_fn(ctx, head, self.n_chunks);
        if (self.done_heap) |h| {
            gpa.free(h);
            self.done_heap = null;
        }
        self.active = false;
    }

    pub fn mark_done(self: *ChunkReclaim, old_tab: []u64, chunk_idx: u64) void {
        assert(old_tab.len > 0);
        const old_bytes: u64 = @as(u64, old_tab.len) * @sizeOf(u64);
        assert((chunk_idx + 1) * rehash_chunk_bytes <= old_bytes);
        if (comptime builtin.os.tag == .macos) {
            if (!self.active) return;
            self.mark_done_with(@intCast(chunk_idx), old_tab, unmap_chunk_range);
            return;
        }
        release_old_chunk(old_tab, chunk_idx);
    }

    pub fn finish(self: *ChunkReclaim, gpa: Allocator, old_tab: []u64) void {
        assert(old_tab.len > 0);
        assert(self.busy.load(.acquire) == 0);
        if (comptime builtin.os.tag == .macos) {
            if (self.active) {
                self.finish_with(gpa, old_tab, unmap_chunk_range);
                return;
            }
        }
        free(gpa, old_tab);
    }
};

test "ChunkReclaim unmaps every chunk exactly once under out-of-order and partial failure" {
    const testing = std.testing;
    const Rec = struct {
        counts: []u32,
        calls: u32 = 0,
        fn on_unmap(self: *@This(), lo: u32, hi: u32) void {
            assert(lo < hi);
            assert(hi <= self.counts.len);
            self.calls += 1;
            for (lo..hi) |i| self.counts[i] += 1;
        }
    };

    // 1. Out-of-order reverse completion coalesces into one unmap when chunk 0 completes.
    var counts1: [8]u32 = @splat(0);
    var rec1: Rec = .{ .counts = &counts1 };
    var cr1: ChunkReclaim = undefined;
    cr1.active = false;
    cr1.done_heap = null;
    try cr1.init_tracker(testing.allocator, 8);
    var idx: u32 = 7;
    while (idx > 0) : (idx -= 1) cr1.mark_done_with(idx, &rec1, Rec.on_unmap);
    try testing.expectEqual(@as(u32, 0), rec1.calls);
    cr1.mark_done_with(0, &rec1, Rec.on_unmap);
    try testing.expectEqual(@as(u32, 1), rec1.calls);
    cr1.finish_with(testing.allocator, &rec1, Rec.on_unmap);
    try testing.expectEqual(@as(u32, 1), rec1.calls);
    for (counts1) |c| try testing.expectEqual(@as(u32, 1), c);

    // 2. Simulated failure at chunk 3 stops online unmap at 3; finish unmaps [3..8) once.
    var counts2: [8]u32 = @splat(0);
    var rec2: Rec = .{ .counts = &counts2 };
    var cr2: ChunkReclaim = undefined;
    cr2.active = false;
    cr2.done_heap = null;
    try cr2.init_tracker(testing.allocator, 8);
    for ([_]u32{ 0, 1, 2, 4, 5, 7 }) |c| cr2.mark_done_with(c, &rec2, Rec.on_unmap);
    try testing.expectEqual(@as(u32, 3), cr2.unmapped_head);
    for (counts2[0..3]) |c| try testing.expectEqual(@as(u32, 1), c);
    for (counts2[3..8]) |c| try testing.expectEqual(@as(u32, 0), c);
    cr2.finish_with(testing.allocator, &rec2, Rec.on_unmap);
    for (counts2) |c| try testing.expectEqual(@as(u32, 1), c);
}

test "ChunkReclaim parallel 8-thread stress unmaps every chunk exactly once" {
    if (comptime is_wasm_or_freestanding) return;
    const testing = std.testing;
    const n_chunks: u32 = 64;
    const Rec = struct {
        counts: [n_chunks]std.atomic.Value(u32) = @splat(.init(0)),
        fn on_unmap(self: *@This(), lo: u32, hi: u32) void {
            assert(lo < hi);
            assert(hi <= n_chunks);
            for (lo..hi) |i| _ = self.counts[i].fetchAdd(1, .monotonic);
        }
    };
    const WorkerCtx = struct {
        cr: *ChunkReclaim,
        rec: *Rec,
        cursor: *std.atomic.Value(u32),
        fn run(self: *@This()) void {
            assert(self.cr.n_chunks == n_chunks);
            assert(self.cr.active);
            while (true) {
                const c = self.cursor.fetchAdd(1, .monotonic);
                if (c >= n_chunks) break;
                self.cr.mark_done_with(c, self.rec, Rec.on_unmap);
            }
        }
    };
    var rec: Rec = .{};
    var cursor: std.atomic.Value(u32) = .init(0);
    var cr: ChunkReclaim = undefined;
    cr.active = false;
    cr.done_heap = null;
    try cr.init_tracker(testing.allocator, n_chunks);
    var wctx: WorkerCtx = .{ .cr = &cr, .rec = &rec, .cursor = &cursor };
    var threads: [8]std.Thread = undefined;
    for (&threads) |*t| t.* = try std.Thread.spawn(.{}, WorkerCtx.run, .{&wctx});
    for (threads) |t| t.join();
    cr.finish_with(testing.allocator, &rec, Rec.on_unmap);
    for (rec.counts) |c| try testing.expectEqual(@as(u32, 1), c.load(.acquire));
}

test "ChunkReclaim real anonymous mmap subrange unmap across 4 threads" {
    if (comptime is_wasm_or_freestanding) return;
    const testing = std.testing;
    const n_chunks: u32 = 8; // 16 MiB (>= 8 MiB threshold)
    const words_per_chunk: usize = rehash_chunk_bytes / @sizeOf(u64);
    const tab = try alloc(testing.allocator, @as(u64, n_chunks) * words_per_chunk);
    for (0..n_chunks) |c| {
        tab[c * words_per_chunk] = 0xCAFE_0000 + c;
        tab[(c + 1) * words_per_chunk - 1] = 0xBEEF_0000 + c;
    }
    var cr: ChunkReclaim = undefined;
    try cr.init_in_place(testing.allocator, tab);
    const W = struct {
        cr: *ChunkReclaim,
        tab: []u64,
        cursor: *std.atomic.Value(u32),
        bad: *std.atomic.Value(u32),
        fn run(self: *@This()) void {
            assert(self.tab.len == @as(usize, n_chunks) * words_per_chunk);
            assert(words_per_chunk > 1);
            while (true) {
                const c = self.cursor.fetchAdd(1, .monotonic);
                if (c >= n_chunks) break;
                const lo = @as(usize, c) * words_per_chunk;
                if (self.tab[lo] != 0xCAFE_0000 + c or
                    self.tab[lo + words_per_chunk - 1] != 0xBEEF_0000 + c)
                {
                    self.bad.store(1, .release);
                }
                self.cr.mark_done(self.tab, c);
            }
        }
    };
    var cursor: std.atomic.Value(u32) = .init(0);
    var bad: std.atomic.Value(u32) = .init(0);
    var w: W = .{ .cr = &cr, .tab = tab, .cursor = &cursor, .bad = &bad };
    var threads: [4]std.Thread = undefined;
    for (&threads) |*t| t.* = try std.Thread.spawn(.{}, W.run, .{&w});
    for (threads) |t| t.join();
    cr.finish(testing.allocator, tab);
    try testing.expectEqual(@as(u32, 0), bad.load(.acquire));
}
