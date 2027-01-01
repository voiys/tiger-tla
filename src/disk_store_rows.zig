//! Checksummed append-only ID-ordered external row store (`rows.tgrd`) for Step 5B.
//!
//! Stores serialized TLA+ state rows (`disk_store_codec.encode_row`) in 64 KiB `TGRD0001`
//! chunks with a sparse per-page directory (`page_first_id`, `page_off`, `page_len`) and a
//! fixed-size verified page cache (16 × 64 KiB = 1 MiB RAM). Recent states in the active
//! tail page are served directly from RAM with zero disk I/O.

const std = @import("std");
const assert = std.debug.assert;
const disk_store_codec = @import("disk_store_codec.zig");
const disk_store_format = @import("disk_store_format.zig");
const disk_store_io = @import("disk_store_io.zig");
const mem_util = @import("mem_util.zig");
const value = @import("value.zig");

const Allocator = std.mem.Allocator;
const Cursor = disk_store_format.Cursor;
const StoreError = disk_store_format.StoreError;
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const chunk_checksum = disk_store_format.chunk_checksum;
const chunk_header_len = disk_store_format.chunk_header_len;
const chunk_payload_max = disk_store_format.chunk_payload_max;
const chunk_size = disk_store_format.chunk_size;
const file_header_len = disk_store_format.file_header_len;
const format_chunk_header = disk_store_format.format_chunk_header;
const format_file_header = disk_store_format.format_file_header;
const is_wasm = disk_store_format.is_wasm;
const join_path = disk_store_io.join_path;

pub const row_cache_slots: usize = 16;
pub const row_page_max_bytes: usize = chunk_payload_max;
pub const max_single_row_bytes: usize = row_page_max_bytes - 8;

const PageMeta = struct {
    first_id: u32,
    row_count: u32,
    file_off: u64,
    payload_len: u32,
};

const RowCacheSlot = struct {
    valid: bool = false,
    page_idx: u32 = 0,
    row_count: u32 = 0,
    frame: []u8 = &.{},
    offsets: std.ArrayList(u32) = .empty,

    fn deinit(self: *RowCacheSlot, gpa: Allocator) void {
        assert(self.frame.len == 0 or self.frame.len == chunk_size);
        if (self.frame.len > 0) gpa.free(self.frame);
        self.offsets.deinit(gpa);
        self.* = .{};
    }

    fn payload(self: *const RowCacheSlot) []const u8 {
        assert(self.frame.len == chunk_size);
        assert(self.valid);
        return self.frame[chunk_header_len..];
    }
};

/// Append-only paged external row store mapping contiguous `state_id: 0..total_count-1` to rows.
pub const DiskRowStore = struct {
    io: std.Io,
    file: std.Io.File,
    path: []u8,
    n_vars: u32,
    total_count: u32 = 0,
    file_off: u64 = file_header_len,
    pages: std.ArrayList(PageMeta) = .empty,
    active_first_id: u32 = 0,
    active_frame: []u8,
    active_len: usize = 4,
    active_offsets: std.ArrayList(u32) = .empty,
    scratch_row: std.ArrayList(u8) = .empty,
    cache: [row_cache_slots]RowCacheSlot = @splat(.{}),
    open: bool = false,

    pub fn init(
        gpa: Allocator,
        io_opt: ?std.Io,
        dir_path: []const u8,
        file_name: []const u8,
        n_vars: u32,
    ) StoreError!DiskRowStore {
        assert(dir_path.len > 0);
        assert(file_name.len > 0);
        if (comptime is_wasm) return error.Unsupported;
        const io = io_opt orelse return error.Unsupported;
        mem_util.ensure_dir_path(io, dir_path) catch return error.IoError;
        const path = try join_path(gpa, dir_path, file_name);
        errdefer gpa.free(path);
        var file = std.Io.Dir.cwd().createFile(
            io,
            path,
            .{ .read = true, .truncate = true },
        ) catch return error.IoError;
        errdefer file.close(io);
        const hdr = format_file_header(.row_store);
        file.writePositionalAll(io, &hdr, 0) catch return error.IoError;
        const active_frame = try gpa.alloc(u8, chunk_size);
        errdefer gpa.free(active_frame);
        @memset(active_frame[chunk_header_len..][0..4], 0);
        return .{
            .io = io,
            .file = file,
            .path = path,
            .n_vars = n_vars,
            .active_frame = active_frame,
            .open = true,
        };
    }

    pub fn deinit(self: *DiskRowStore, gpa: Allocator) void {
        assert(self.path.len > 0);
        assert(self.active_frame.len == chunk_size);
        if (comptime !is_wasm) {
            if (self.open) {
                self.file.close(self.io);
                self.open = false;
            }
            std.Io.Dir.cwd().deleteFile(self.io, self.path) catch {};
        }
        for (&self.cache) |*sl| sl.deinit(gpa);
        self.pages.deinit(gpa);
        self.active_offsets.deinit(gpa);
        self.scratch_row.deinit(gpa);
        gpa.free(self.active_frame);
        gpa.free(self.path);
        self.* = undefined;
    }

    /// Appends one state row for the next sequential `state_id` (`self.total_count`).
    pub fn append_row(
        self: *DiskRowStore,
        gpa: Allocator,
        pool: *const ValuePool,
        row_vals: []const ValueId,
    ) StoreError!u32 {
        assert(self.open);
        assert(row_vals.len == self.n_vars);
        self.scratch_row.clearRetainingCapacity();
        disk_store_codec.encode_row(gpa, pool, row_vals, &self.scratch_row) catch |err| {
            return switch (err) {
                error.OutOfMemory => error.OutOfMemory,
                else => error.Unsupported,
            };
        };
        const rlen = self.scratch_row.items.len;
        if (rlen > max_single_row_bytes) return error.Unsupported;
        if (self.active_offsets.items.len > 0 and
            self.active_len + 4 + rlen > row_page_max_bytes)
        {
            try self.flush_active_page(gpa);
        }
        const id = self.total_count;
        const off: u32 = @intCast(self.active_len);
        try self.active_offsets.append(gpa, off);
        const body = self.active_frame[chunk_header_len..];
        const len_dst = body[self.active_len..][0..4];
        std.mem.writeInt(u32, len_dst, @intCast(rlen), .little);
        self.active_len += 4;
        @memcpy(body[self.active_len..][0..rlen], self.scratch_row.items);
        self.active_len += rlen;
        self.total_count += 1;
        assert(self.active_first_id + self.active_offsets.items.len == self.total_count);
        return id;
    }

    fn flush_active_page(self: *DiskRowStore, gpa: Allocator) StoreError!void {
        assert(self.open);
        assert(self.active_offsets.items.len > 0);
        const cnt: u32 = @intCast(self.active_offsets.items.len);
        const body = self.active_frame[chunk_header_len..];
        std.mem.writeInt(u32, body[0..4], cnt, .little);
        const payload = body[0..self.active_len];
        const page_idx: u32 = @intCast(self.pages.items.len);
        const ch = format_chunk_header(
            @intCast(payload.len),
            page_idx,
            chunk_checksum(page_idx, payload),
        );
        @memcpy(self.active_frame[0..chunk_header_len], &ch);
        const total = chunk_header_len + payload.len;
        const start_off = self.file_off;
        self.file.writePositionalAll(self.io, self.active_frame[0..total], start_off) catch
            return error.IoError;
        self.file_off = start_off + total;
        try self.pages.append(gpa, .{
            .first_id = self.active_first_id,
            .row_count = cnt,
            .file_off = start_off,
            .payload_len = @intCast(payload.len),
        });
        self.active_first_id = self.total_count;
        self.active_offsets.clearRetainingCapacity();
        self.active_len = 4;
        @memset(body[0..4], 0);
    }

    fn find_page(self: *const DiskRowStore, id: u32) u32 {
        assert(self.pages.items.len > 0);
        assert(id < self.active_first_id);
        var lo: usize = 0;
        var hi: usize = self.pages.items.len;
        while (lo + 1 < hi) {
            const mid = lo + (hi - lo) / 2;
            if (id < self.pages.items[mid].first_id) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        const meta = self.pages.items[lo];
        assert(id >= meta.first_id);
        assert(id < meta.first_id + meta.row_count);
        return @intCast(lo);
    }

    fn load_page_cached(
        self: *DiskRowStore,
        gpa: Allocator,
        page_idx: u32,
    ) StoreError!*const RowCacheSlot {
        assert(self.open);
        assert(page_idx < self.pages.items.len);
        const si: usize = page_idx % row_cache_slots;
        const sl = &self.cache[si];
        if (sl.valid and sl.page_idx == page_idx) return sl;
        if (sl.frame.len == 0) sl.frame = try gpa.alloc(u8, chunk_size);
        sl.valid = false;
        const meta = self.pages.items[page_idx];
        const want_bytes: usize = chunk_header_len + meta.payload_len;
        const got = self.file.readPositionalAll(
            self.io,
            sl.frame[0..want_bytes],
            meta.file_off,
        ) catch return error.IoError;
        if (got < chunk_header_len) return error.TruncatedStream;
        const ch = sl.frame[0..chunk_header_len];
        const blen = std.mem.readInt(u32, ch[0..4], .little);
        const idx = std.mem.readInt(u32, ch[4..8], .little);
        const want = std.mem.readInt(u64, ch[8..16], .little);
        if (idx != page_idx or blen != meta.payload_len or blen < 4 or blen > row_page_max_bytes) {
            return error.CorruptChunk;
        }
        if (got < want_bytes) return error.TruncatedStream;
        const payload = sl.frame[chunk_header_len..want_bytes];
        if (chunk_checksum(page_idx, payload) != want) return error.CorruptChunk;
        const cnt = std.mem.readInt(u32, payload[0..4], .little);
        if (cnt != meta.row_count) return error.CorruptChunk;
        sl.offsets.clearRetainingCapacity();
        try sl.offsets.ensureTotalCapacity(gpa, cnt);
        var pos: usize = 4;
        var i: u32 = 0;
        while (i < cnt) : (i += 1) {
            if (pos + 4 > blen) return error.CorruptChunk;
            sl.offsets.appendAssumeCapacity(@intCast(pos));
            const rlen = std.mem.readInt(u32, payload[pos..][0..4], .little);
            pos += 4;
            if (rlen > blen - pos) return error.CorruptChunk;
            pos += rlen;
        }
        if (pos != blen) return error.CorruptChunk;
        sl.page_idx = page_idx;
        sl.row_count = cnt;
        sl.valid = true;
        return sl;
    }

    fn slice_row_bytes(
        self: *DiskRowStore,
        gpa: Allocator,
        id: u32,
    ) StoreError![]const u8 {
        assert(id < self.total_count);
        assert(self.open);
        if (id >= self.active_first_id) {
            const local: usize = id - self.active_first_id;
            assert(local < self.active_offsets.items.len);
            const off = self.active_offsets.items[local];
            const body = self.active_frame[chunk_header_len..];
            const rlen = std.mem.readInt(u32, body[off..][0..4], .little);
            return body[off + 4 ..][0..rlen];
        }
        const pidx = self.find_page(id);
        const meta = self.pages.items[pidx];
        const sl = try self.load_page_cached(gpa, pidx);
        const local: usize = id - meta.first_id;
        assert(local < sl.offsets.items.len);
        const off = sl.offsets.items[local];
        const body = sl.payload();
        const rlen = std.mem.readInt(u32, body[off..][0..4], .little);
        return body[off + 4 ..][0..rlen];
    }

    /// Decodes state `id` into `out_row[0..n_vars]` inside `pool` (scratch-safe).
    pub fn read_row(
        self: *DiskRowStore,
        gpa: Allocator,
        pool: *ValuePool,
        id: u32,
        out_row: []ValueId,
    ) StoreError!void {
        assert(id < self.total_count);
        assert(out_row.len == self.n_vars);
        const bytes = try self.slice_row_bytes(gpa, id);
        var cur: Cursor = .{ .data = bytes };
        try disk_store_codec.decode_row(gpa, pool, &cur, self.n_vars, out_row);
        if (cur.pos != bytes.len) return error.CorruptData;
    }
};

test "disk_store_rows: multi-page append/read, page cache eviction, and bit-flip detection" {
    if (comptime is_wasm) return;
    const testing = std.testing;
    const gpa = testing.allocator;
    const intern = @import("intern.zig");

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer gpa.free(dir_path);

    var strings: intern.StringPool = undefined;
    try strings.init_in_place(gpa);
    defer strings.deinit(gpa);
    var pool: ValuePool = undefined;
    try pool.init_in_place(gpa, &strings);
    defer pool.deinit();

    var store = try DiskRowStore.init(gpa, testing.io, dir_path, "rows.tgrd", 2);
    defer store.deinit(gpa);

    // Append > 2 full 64 KiB pages (~2,400 rows with 64-byte string payloads -> ~170 KiB).
    var sbuf: [64]u8 = @splat('x');
    const n_rows: u32 = 2400;
    var i: u32 = 0;
    while (i < n_rows) : (i += 1) {
        std.mem.writeInt(u32, sbuf[0..4], i, .little);
        const v0 = try pool.mk_int(@intCast(i));
        const v1 = try pool.mk_str_text(&sbuf);
        const id = try store.append_row(gpa, &pool, &.{ v0, v1 });
        try testing.expectEqual(i, id);
        pool.reset_scratch();
    }
    try testing.expect(store.pages.items.len >= 2);

    // Read across first page, middle pages, and active tail page.
    var out: [2]ValueId = undefined;
    for ([_]u32{ 0, 1, 500, 1200, n_rows - 2, n_rows - 1 }) |id| {
        try store.read_row(gpa, &pool, id, &out);
        const exp_i = try pool.mk_int(@intCast(id));
        try testing.expect(try pool.value_eq(out[0], exp_i));
        pool.reset_scratch();
    }

    // Flip 1 bit in page 0 on disk, invalidate cache, and confirm CorruptChunk detection.
    const meta0 = store.pages.items[0];
    var byte: [1]u8 = undefined;
    _ = try store.file.readPositionalAll(testing.io, &byte, meta0.file_off + chunk_header_len + 12);
    byte[0] ^= 0x80;
    try store.file.writePositionalAll(testing.io, &byte, meta0.file_off + chunk_header_len + 12);
    store.cache[0].valid = false;
    try testing.expectError(error.CorruptChunk, store.read_row(gpa, &pool, 0, &out));
}
