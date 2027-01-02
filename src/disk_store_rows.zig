//! Checksummed append-only ID-ordered external row store (`rows.tgrd`) for Step 5B.
//!
//! Stores serialized TLA+ state rows (`disk_store_codec.encode_row_scratch` + per-file string
//! dictionary) in 64 KiB `TGRD0001` chunks with a sparse per-page directory, budget-sized
//! CLOCK-replacement verified page cache, and lock-free `DiskPageCursor` sequential streaming.

const std = @import("std");
const assert = std.debug.assert;
const disk_store_codec = @import("disk_store_codec.zig");
const disk_store_format = @import("disk_store_format.zig");
const disk_store_io = @import("disk_store_io.zig");
const mem_util = @import("mem_util.zig");
const value = @import("value.zig");

const Allocator = std.mem.Allocator;
const CodecScratch = disk_store_codec.CodecScratch;
const Cursor = disk_store_format.Cursor;
const RowStringDict = disk_store_codec.RowStringDict;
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
pub const row_cache_slots_max: usize = 256;
pub const row_page_max_bytes: usize = chunk_payload_max;
pub const max_single_row_bytes: usize = row_page_max_bytes - 8;
const no_slot: u16 = std.math.maxInt(u16);

pub fn cache_slots_for_mem(fp_mem_mib: u32) usize {
    assert(row_cache_slots >= 16);
    assert(row_cache_slots_max <= no_slot);
    if (fp_mem_mib <= 4) return row_cache_slots;
    return @min(row_cache_slots_max, @as(usize, fp_mem_mib) * 4);
}

const PageMeta = struct {
    first_id: u32,
    row_count: u32,
    file_off: u64,
    payload_len: u32,
};

const RowCacheSlot = struct {
    valid: bool = false,
    ref: bool = false,
    page_idx: u32 = 0,
    row_count: u32 = 0,
    frame: []u8 = &.{},
    offsets: std.ArrayList(u32) = .empty,

    fn deinit(self: *RowCacheSlot, gpa: Allocator) void {
        assert(self.frame.len == 0 or self.frame.len == chunk_size);
        assert(self.offsets.items.len <= row_page_max_bytes);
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

fn verify_and_index_page(
    gpa: Allocator,
    io: std.Io,
    file: std.Io.File,
    page_idx: u32,
    meta: PageMeta,
    frame: []u8,
    offsets: *std.ArrayList(u32),
) StoreError!void {
    assert(frame.len == chunk_size);
    assert(meta.payload_len <= row_page_max_bytes);
    const want_bytes: usize = chunk_header_len + meta.payload_len;
    const got = file.readPositionalAll(io, frame[0..want_bytes], meta.file_off) catch
        return error.IoError;
    if (got < chunk_header_len) return error.TruncatedStream;
    const ch = frame[0..chunk_header_len];
    const blen = std.mem.readInt(u32, ch[0..4], .little);
    const idx = std.mem.readInt(u32, ch[4..8], .little);
    const want = std.mem.readInt(u64, ch[8..16], .little);
    if (idx != page_idx or blen != meta.payload_len or blen < 4 or blen > row_page_max_bytes) {
        return error.CorruptChunk;
    }
    if (got < want_bytes) return error.TruncatedStream;
    const payload = frame[chunk_header_len..want_bytes];
    if (chunk_checksum(page_idx, payload) != want) return error.CorruptChunk;
    const cnt = std.mem.readInt(u32, payload[0..4], .little);
    if (cnt != meta.row_count) return error.CorruptChunk;
    offsets.clearRetainingCapacity();
    try offsets.ensureTotalCapacity(gpa, cnt);
    var pos: usize = 4;
    var i: u32 = 0;
    while (i < cnt) : (i += 1) {
        if (pos + 4 > blen) return error.CorruptChunk;
        offsets.appendAssumeCapacity(@intCast(pos));
        const rlen = std.mem.readInt(u32, payload[pos..][0..4], .little);
        pos += 4;
        if (rlen > blen - pos) return error.CorruptChunk;
        pos += rlen;
    }
    if (pos != blen) return error.CorruptChunk;
}

/// Private lock-free sequential page cursor over a read-only `DiskRowStore`.
/// Holds one verified 64 KiB page buffer and reusable `CodecScratch` (zero per-row allocs).
pub const DiskPageCursor = struct {
    valid: bool = false,
    page_idx: u32 = 0,
    frame: []u8 = &.{},
    offsets: std.ArrayList(u32) = .empty,
    scratch: CodecScratch = .{},

    pub fn deinit(self: *DiskPageCursor, gpa: Allocator) void {
        assert(self.frame.len == 0 or self.frame.len == chunk_size);
        assert(self.offsets.items.len <= row_page_max_bytes);
        if (self.frame.len > 0) gpa.free(self.frame);
        self.offsets.deinit(gpa);
        self.scratch.deinit(gpa);
        self.* = .{};
    }

    fn resolve_page_idx(self: *const DiskPageCursor, store: *const DiskRowStore, id: u32) u32 {
        assert(id < store.active_first_id);
        assert(store.pages.items.len > 0);
        if (self.valid and self.page_idx < store.pages.items.len) {
            const cur = store.pages.items[self.page_idx];
            if (id >= cur.first_id and id < cur.first_id + cur.row_count) return self.page_idx;
            const next_idx = self.page_idx + 1;
            if (next_idx < store.pages.items.len) {
                const nxt = store.pages.items[next_idx];
                if (id >= nxt.first_id and id < nxt.first_id + nxt.row_count) return next_idx;
            }
        }
        return store.find_page(id);
    }

    pub fn read_row(
        self: *DiskPageCursor,
        gpa: Allocator,
        store: *const DiskRowStore,
        pool: *ValuePool,
        id: u32,
        out_row: []ValueId,
    ) StoreError!void {
        assert(id < store.total_count);
        assert(out_row.len == store.n_vars);
        const bytes = try self.slice_row_bytes(gpa, store, id);
        var cur: Cursor = .{ .data = bytes };
        try disk_store_codec.decode_row_scratch(
            gpa,
            pool,
            &cur,
            store.n_vars,
            out_row,
            &self.scratch,
            &store.str_dict,
        );
        if (cur.pos != bytes.len) return error.CorruptData;
    }

    fn slice_row_bytes(
        self: *DiskPageCursor,
        gpa: Allocator,
        store: *const DiskRowStore,
        id: u32,
    ) StoreError![]const u8 {
        assert(id < store.total_count);
        assert(store.open);
        if (id >= store.active_first_id) return store.slice_active_row(id);
        const pidx = self.resolve_page_idx(store, id);
        const meta = store.pages.items[pidx];
        if (!self.valid or self.page_idx != pidx) {
            if (self.frame.len == 0) self.frame = try gpa.alloc(u8, chunk_size);
            self.valid = false;
            try verify_and_index_page(
                gpa,
                store.io,
                store.file,
                pidx,
                meta,
                self.frame,
                &self.offsets,
            );
            self.page_idx = pidx;
            self.valid = true;
        }
        const local: usize = id - meta.first_id;
        assert(local < self.offsets.items.len);
        const off = self.offsets.items[local];
        const body = self.frame[chunk_header_len..];
        const rlen = std.mem.readInt(u32, body[off..][0..4], .little);
        return body[off + 4 ..][0..rlen];
    }
};

/// Private lock-free 4-slot CLOCK page cache for parallel workers reading a local ID window.
/// Lazily allocates frames only as needed (at most 256 KiB total per worker).
pub const DiskPageRing = struct {
    pub const slot_count: usize = 4;

    slots: [slot_count]RowCacheSlot = @splat(.{}),
    hand: usize = 0,
    scratch: CodecScratch = .{},

    pub fn deinit(self: *DiskPageRing, gpa: Allocator) void {
        assert(self.hand < slot_count);
        assert(self.slots.len == slot_count);
        for (&self.slots) |*sl| sl.deinit(gpa);
        self.scratch.deinit(gpa);
        self.* = .{};
    }

    fn load_page(
        self: *DiskPageRing,
        gpa: Allocator,
        store: *const DiskRowStore,
        pidx: u32,
    ) StoreError!*const RowCacheSlot {
        assert(store.open);
        assert(pidx < store.pages.items.len);
        for (&self.slots) |*sl| {
            if (sl.valid and sl.page_idx == pidx) {
                sl.ref = true;
                return sl;
            }
        }
        var picked: usize = 0;
        var scan: usize = 0;
        while (scan < slot_count * 2 + 1) : (scan += 1) {
            const idx = self.hand;
            self.hand = (self.hand + 1) % slot_count;
            if (!self.slots[idx].valid or !self.slots[idx].ref) {
                picked = idx;
                break;
            }
            self.slots[idx].ref = false;
        }
        const sl = &self.slots[picked];
        if (sl.frame.len == 0) sl.frame = try gpa.alloc(u8, chunk_size);
        sl.valid = false;
        const meta = store.pages.items[pidx];
        try verify_and_index_page(gpa, store.io, store.file, pidx, meta, sl.frame, &sl.offsets);
        sl.page_idx = pidx;
        sl.row_count = meta.row_count;
        sl.valid = true;
        sl.ref = true;
        return sl;
    }

    pub fn read_row(
        self: *DiskPageRing,
        gpa: Allocator,
        store: *const DiskRowStore,
        pool: *ValuePool,
        id: u32,
        out_row: []ValueId,
    ) StoreError!void {
        assert(id < store.total_count);
        assert(out_row.len == store.n_vars);
        const bytes: []const u8 = if (id >= store.active_first_id)
            store.slice_active_row(id)
        else blk: {
            const pidx = store.find_page(id);
            const meta = store.pages.items[pidx];
            const sl = try self.load_page(gpa, store, pidx);
            const local: usize = id - meta.first_id;
            assert(local < sl.offsets.items.len);
            const off = sl.offsets.items[local];
            const body = sl.payload();
            const rlen = std.mem.readInt(u32, body[off..][0..4], .little);
            break :blk body[off + 4 ..][0..rlen];
        };
        var cur: Cursor = .{ .data = bytes };
        try disk_store_codec.decode_row_scratch(
            gpa,
            pool,
            &cur,
            store.n_vars,
            out_row,
            &self.scratch,
            &store.str_dict,
        );
        if (cur.pos != bytes.len) return error.CorruptData;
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
    page_slot: std.ArrayList(u16) = .empty,
    active_first_id: u32 = 0,
    active_frame: []u8,
    active_len: usize = 4,
    active_offsets: std.ArrayList(u32) = .empty,
    scratch_row: std.ArrayList(u8) = .empty,
    codec_scratch: CodecScratch = .{},
    str_dict: RowStringDict = .{},
    cache: []RowCacheSlot,
    clock_hand: usize = 0,
    read_mu: std.atomic.Mutex = .unlocked,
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
        return init_budget(gpa, io_opt, dir_path, file_name, n_vars, 0);
    }

    pub fn init_budget(
        gpa: Allocator,
        io_opt: ?std.Io,
        dir_path: []const u8,
        file_name: []const u8,
        n_vars: u32,
        fp_mem_mib: u32,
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
        const slots = cache_slots_for_mem(fp_mem_mib);
        const cache = try gpa.alloc(RowCacheSlot, slots);
        @memset(cache, .{});
        return .{
            .io = io,
            .file = file,
            .path = path,
            .n_vars = n_vars,
            .active_frame = active_frame,
            .cache = cache,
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
        for (self.cache) |*sl| sl.deinit(gpa);
        gpa.free(self.cache);
        self.pages.deinit(gpa);
        self.page_slot.deinit(gpa);
        self.active_offsets.deinit(gpa);
        self.scratch_row.deinit(gpa);
        self.codec_scratch.deinit(gpa);
        self.str_dict.deinit(gpa);
        gpa.free(self.active_frame);
        gpa.free(self.path);
        self.* = undefined;
    }

    pub fn invalidate_cache(self: *DiskRowStore) void {
        assert(self.cache.len >= row_cache_slots);
        assert(self.page_slot.items.len == self.pages.items.len);
        for (self.cache) |*sl| {
            sl.valid = false;
            sl.ref = false;
        }
        @memset(self.page_slot.items, no_slot);
        self.clock_hand = 0;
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
        disk_store_codec.encode_row_scratch(
            gpa,
            pool,
            row_vals,
            &self.scratch_row,
            &self.codec_scratch,
            &self.str_dict,
        ) catch |err| {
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
        try self.pages.ensureUnusedCapacity(gpa, 1);
        try self.page_slot.ensureUnusedCapacity(gpa, 1);
        self.pages.appendAssumeCapacity(.{
            .first_id = self.active_first_id,
            .row_count = cnt,
            .file_off = start_off,
            .payload_len = @intCast(payload.len),
        });
        self.page_slot.appendAssumeCapacity(no_slot);
        self.active_first_id = self.total_count;
        self.active_offsets.clearRetainingCapacity();
        self.active_len = 4;
        @memset(body[0..4], 0);
    }

    pub fn find_page(self: *const DiskRowStore, id: u32) u32 {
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

    fn select_clock_slot(self: *DiskRowStore) usize {
        assert(self.cache.len >= row_cache_slots);
        assert(self.clock_hand < self.cache.len);
        var scanned: usize = 0;
        const max_scan = self.cache.len * 2 + 1;
        while (scanned < max_scan) : (scanned += 1) {
            const si = self.clock_hand;
            self.clock_hand += 1;
            if (self.clock_hand == self.cache.len) self.clock_hand = 0;
            const sl = &self.cache[si];
            if (!sl.valid) return si;
            if (!sl.ref) {
                assert(sl.page_idx < self.page_slot.items.len);
                self.page_slot.items[sl.page_idx] = no_slot;
                sl.valid = false;
                return si;
            }
            sl.ref = false;
        }
        unreachable;
    }

    fn load_page_cached(
        self: *DiskRowStore,
        gpa: Allocator,
        page_idx: u32,
    ) StoreError!*const RowCacheSlot {
        assert(self.open);
        assert(page_idx < self.pages.items.len);
        const existing = self.page_slot.items[page_idx];
        if (existing != no_slot) {
            const hit = &self.cache[existing];
            assert(hit.valid);
            assert(hit.page_idx == page_idx);
            hit.ref = true;
            return hit;
        }
        const si = self.select_clock_slot();
        const sl = &self.cache[si];
        if (sl.frame.len == 0) sl.frame = try gpa.alloc(u8, chunk_size);
        sl.valid = false;
        const meta = self.pages.items[page_idx];
        try verify_and_index_page(
            gpa,
            self.io,
            self.file,
            page_idx,
            meta,
            sl.frame,
            &sl.offsets,
        );
        sl.page_idx = page_idx;
        sl.row_count = meta.row_count;
        sl.valid = true;
        sl.ref = true;
        self.page_slot.items[page_idx] = @intCast(si);
        return sl;
    }

    fn slice_active_row(self: *const DiskRowStore, id: u32) []const u8 {
        assert(id >= self.active_first_id);
        assert(id < self.total_count);
        const local: usize = id - self.active_first_id;
        assert(local < self.active_offsets.items.len);
        const off = self.active_offsets.items[local];
        const body = self.active_frame[chunk_header_len..];
        const rlen = std.mem.readInt(u32, body[off..][0..4], .little);
        return body[off + 4 ..][0..rlen];
    }

    fn slice_row_bytes(
        self: *DiskRowStore,
        gpa: Allocator,
        id: u32,
    ) StoreError![]const u8 {
        assert(id < self.total_count);
        assert(self.open);
        if (id >= self.active_first_id) return self.slice_active_row(id);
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

    /// Decodes state `id` into `out_row[0..n_vars]` inside `pool` (single-threaded fast path).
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
        try disk_store_codec.decode_row_scratch(
            gpa,
            pool,
            &cur,
            self.n_vars,
            out_row,
            &self.codec_scratch,
            &self.str_dict,
        );
        if (cur.pos != bytes.len) return error.CorruptData;
    }

    /// Thread-safe row decode for concurrent liveness workers (copies row bytes under lock,
    /// then decodes lock-free using caller-owned or stack-fallback scratch).
    pub fn read_row_locked(
        self: *DiskRowStore,
        gpa: Allocator,
        pool: *ValuePool,
        id: u32,
        out_row: []ValueId,
        caller_scratch: ?*CodecScratch,
    ) StoreError!void {
        assert(id < self.total_count);
        assert(out_row.len == self.n_vars);
        var stack_bytes: [128]u8 = undefined;
        var heap_bytes: []u8 = &.{};
        defer if (heap_bytes.len > 0) gpa.free(heap_bytes);
        const raw: []const u8 = blk: {
            while (!self.read_mu.tryLock()) std.atomic.spinLoopHint();
            defer self.read_mu.unlock();
            const src = try self.slice_row_bytes(gpa, id);
            if (src.len <= stack_bytes.len) {
                @memcpy(stack_bytes[0..src.len], src);
                break :blk stack_bytes[0..src.len];
            }
            heap_bytes = try gpa.dupe(u8, src);
            break :blk heap_bytes;
        };
        var cur: Cursor = .{ .data = raw };
        if (caller_scratch) |sc| {
            try disk_store_codec.decode_row_scratch(
                gpa,
                pool,
                &cur,
                self.n_vars,
                out_row,
                sc,
                &self.str_dict,
            );
        } else {
            var local_sc: CodecScratch = .{};
            defer local_sc.deinit(gpa);
            try disk_store_codec.decode_row_scratch(
                gpa,
                pool,
                &cur,
                self.n_vars,
                out_row,
                &local_sc,
                &self.str_dict,
            );
        }
        if (cur.pos != raw.len) return error.CorruptData;
    }
};

test "disk_store_rows: multi-page append/read, CLOCK eviction, cursor, and bit-flip detection" {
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

    var store = try DiskRowStore.init_budget(gpa, testing.io, dir_path, "rows.tgrd", 3, 1);
    defer store.deinit(gpa);
    try testing.expectEqual(row_cache_slots, store.cache.len);
    try testing.expectEqual(@as(usize, 64), cache_slots_for_mem(16));
    try testing.expectEqual(row_cache_slots_max, cache_slots_for_mem(128));

    // Append enough rows to span > row_cache_slots (16) flushed 64 KiB pages for CLOCK eviction.
    const f_a = try strings.intern(gpa, "alpha");
    const f_b = try strings.intern(gpa, "beta");
    var sbuf: [64]u8 = @splat('x');
    const n_rows: u32 = 30_000;
    var i: u32 = 0;
    while (i < n_rows) : (i += 1) {
        std.mem.writeInt(u32, sbuf[0..4], i, .little);
        const v0 = try pool.mk_int(@as(i64, @intCast(i)) - 50);
        const v1 = try pool.mk_str_text(&sbuf);
        const big = try pool.mk_int(@as(i64, @intCast(i)) * 100_000 + 70_000);
        const tup = try pool.mk_tuple(&.{ big, big, big, big });
        const v2 = try pool.mk_record(&.{ f_a, f_b }, &.{ v0, tup });
        const id = try store.append_row(gpa, &pool, &.{ v0, v1, v2 });
        try testing.expectEqual(i, id);
        pool.reset_scratch();
    }
    try testing.expect(store.pages.items.len > row_cache_slots);

    // Touch every page in reverse to exercise CLOCK eviction, then verify all 3 readers match.
    var cursor: DiskPageCursor = .{};
    defer cursor.deinit(gpa);
    var out: [3]ValueId = undefined;
    var out_cur: [3]ValueId = undefined;
    var out_lk: [3]ValueId = undefined;
    var p = store.pages.items.len;
    while (p > 0) {
        p -= 1;
        const pid = store.pages.items[p].first_id;
        try store.read_row(gpa, &pool, pid, &out);
        const exp_i = try pool.mk_int(@as(i64, @intCast(pid)) - 50);
        try testing.expect(try pool.value_eq(out[0], exp_i));
        pool.reset_scratch();
    }
    for ([_]u32{ 0, 1, 500, 12_000, n_rows - 2, n_rows - 1 }) |id| {
        try store.read_row(gpa, &pool, id, &out);
        try cursor.read_row(gpa, &store, &pool, id, &out_cur);
        try store.read_row_locked(gpa, &pool, id, &out_lk, null);
        const exp_i = try pool.mk_int(@as(i64, @intCast(id)) - 50);
        try testing.expect(try pool.value_eq(out[0], exp_i));
        try testing.expect(try pool.value_eq(out[0], out_cur[0]));
        try testing.expect(try pool.value_eq(out[1], out_cur[1]));
        try testing.expect(try pool.value_eq(out[2], out_cur[2]));
        try testing.expect(try pool.value_eq(out[2], out_lk[2]));
        pool.reset_scratch();
    }

    // Flip 1 bit in page 0 on disk, invalidate cache, and confirm CorruptChunk detection.
    const meta0 = store.pages.items[0];
    var byte: [1]u8 = undefined;
    _ = try store.file.readPositionalAll(testing.io, &byte, meta0.file_off + chunk_header_len + 12);
    byte[0] ^= 0x80;
    try store.file.writePositionalAll(testing.io, &byte, meta0.file_off + chunk_header_len + 12);
    store.invalidate_cache();
    try testing.expectError(error.CorruptChunk, store.read_row(gpa, &pool, 0, &out));
}
