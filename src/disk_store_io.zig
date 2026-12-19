const std = @import("std");
const assert = std.debug.assert;
const disk_store_codec = @import("disk_store_codec.zig");
const disk_store_format = @import("disk_store_format.zig");
const mem_util = @import("mem_util.zig");
const value = @import("value.zig");

const ValuePool = value.ValuePool;
const ValueId = value.ValueId;
const decode_row = disk_store_codec.decode_row;
const encode_row = disk_store_codec.encode_row;
const Cursor = disk_store_format.Cursor;
const FileKind = disk_store_format.FileKind;
const StoreError = disk_store_format.StoreError;
const chunk_checksum = disk_store_format.chunk_checksum;
const chunk_header_len = disk_store_format.chunk_header_len;
const chunk_payload_max = disk_store_format.chunk_payload_max;
const chunk_size = disk_store_format.chunk_size;
const decode_chunks = disk_store_format.decode_chunks;
const eof_checksum = disk_store_format.eof_checksum;
const file_header_len = disk_store_format.file_header_len;
const format_chunk_header = disk_store_format.format_chunk_header;
const format_file_header = disk_store_format.format_file_header;
const is_wasm = disk_store_format.is_wasm;
const max_file_bytes = disk_store_format.max_file_bytes;
const parse_file_header = disk_store_format.parse_file_header;

// ==================================================================== Atomic File & Streaming I/O

pub fn join_path(
    gpa: std.mem.Allocator,
    dir: []const u8,
    name: []const u8,
) error{OutOfMemory}![]u8 {
    assert(dir.len > 0);
    assert(name.len > 0);
    const sep: []const u8 = if (dir[dir.len - 1] == '/') "" else "/";
    const out = try std.fmt.allocPrint(gpa, "{s}{s}{s}", .{ dir, sep, name });
    assert(out.len >= dir.len + name.len);
    return out;
}

/// Atomically streams a `TGRD0001` 64 KiB checksummed file via a bounded chunk buffer and fsync.
pub fn write_atomic_file(
    gpa: std.mem.Allocator,
    io_opt: ?std.Io,
    dir_path: []const u8,
    file_name: []const u8,
    kind: FileKind,
    payload: []const u8,
) StoreError!void {
    assert(dir_path.len > 0);
    assert(file_name.len > 0);
    if (comptime is_wasm) return error.Unsupported;
    const io = io_opt orelse return error.Unsupported;
    const cwd = std.Io.Dir.cwd();
    mem_util.ensure_dir_path(io, dir_path) catch return error.IoError;
    const final_path = try join_path(gpa, dir_path, file_name);
    defer gpa.free(final_path);
    const tmp_path = try std.fmt.allocPrint(gpa, "{s}.tmp", .{final_path});
    defer gpa.free(tmp_path);
    const frame_buf = try gpa.create([chunk_size]u8);
    defer gpa.destroy(frame_buf);
    var file = cwd.createFile(io, tmp_path, .{ .truncate = true }) catch return error.IoError;
    var open = true;
    errdefer if (open) file.close(io);
    const hdr = format_file_header(kind);
    file.writePositionalAll(io, &hdr, 0) catch return error.IoError;
    var file_off: u64 = hdr.len;
    var off: usize = 0;
    var idx: u32 = 0;
    while (off < payload.len) {
        const take_n = @min(chunk_payload_max, payload.len - off);
        const slice = payload[off .. off + take_n];
        const ch = format_chunk_header(@intCast(take_n), idx, chunk_checksum(idx, slice));
        @memcpy(frame_buf[0..chunk_header_len], &ch);
        @memcpy(frame_buf[chunk_header_len..][0..take_n], slice);
        const total = chunk_header_len + take_n;
        file.writePositionalAll(io, frame_buf[0..total], file_off) catch return error.IoError;
        file_off += total;
        off += take_n;
        idx += 1;
    }
    const eof = format_chunk_header(0, idx, eof_checksum(idx));
    file.writePositionalAll(io, &eof, file_off) catch return error.IoError;
    file.sync(io) catch return error.IoError;
    file.close(io);
    open = false;
    std.Io.Dir.rename(cwd, tmp_path, cwd, final_path, io) catch return error.IoError;
    assert(file_off >= file_header_len);
}

/// Reads and checksum-verifies every 64 KiB chunk of `<dir>/<name>`.
pub fn read_verified_file(
    gpa: std.mem.Allocator,
    io_opt: ?std.Io,
    dir_path: []const u8,
    file_name: []const u8,
    kind: FileKind,
) StoreError![]u8 {
    assert(dir_path.len > 0);
    assert(file_name.len > 0);
    if (comptime is_wasm) return error.Unsupported;
    const io = io_opt orelse return error.Unsupported;
    const full = try join_path(gpa, dir_path, file_name);
    defer gpa.free(full);
    const raw = std.Io.Dir.cwd().readFileAlloc(io, full, gpa, .limited(max_file_bytes)) catch
        return error.IoError;
    defer gpa.free(raw);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try decode_chunks(gpa, kind, raw, &out);
    assert(raw.len >= file_header_len);
    return out.toOwnedSlice(gpa);
}

pub fn level_filename(buf: *[32]u8, lvl: u32) []const u8 {
    assert(lvl <= 999_999);
    const name = std.fmt.bufPrint(buf, "level_{d:0>6}.tgrd", .{lvl}) catch unreachable;
    assert(name.len == 17);
    return name;
}

pub fn delete_level_file(
    gpa: std.mem.Allocator,
    io_opt: ?std.Io,
    dir_path: []const u8,
    lvl: u32,
) void {
    assert(dir_path.len > 0);
    if (comptime is_wasm) return;
    const io = io_opt orelse return;
    var nb: [32]u8 = undefined;
    const path = join_path(gpa, dir_path, level_filename(&nb, lvl)) catch return;
    defer gpa.free(path);
    std.Io.Dir.cwd().deleteFile(io, path) catch {};
    assert(path.len > dir_path.len);
}

/// Streaming writer that buffers up to 64 KiB and flushes checksummed chunks to disk.
pub const DiskLevelWriter = struct {
    io: std.Io,
    file: std.Io.File,
    file_off: u64 = 0,
    chunk_idx: u32 = 0,
    row_count: u32 = 0,
    buf: std.ArrayList(u8) = .empty,
    open: bool = false,

    pub fn init(
        gpa: std.mem.Allocator,
        io_opt: ?std.Io,
        dir_path: []const u8,
        lvl: u32,
    ) StoreError!DiskLevelWriter {
        assert(dir_path.len > 0);
        if (comptime is_wasm) return error.Unsupported;
        const io = io_opt orelse return error.Unsupported;
        const cwd = std.Io.Dir.cwd();
        mem_util.ensure_dir_path(io, dir_path) catch return error.IoError;
        var nb: [32]u8 = undefined;
        const full = try join_path(gpa, dir_path, level_filename(&nb, lvl));
        defer gpa.free(full);
        var file = cwd.createFile(io, full, .{ .truncate = true }) catch return error.IoError;
        const hdr = format_file_header(.frontier_level);
        file.writePositionalAll(io, &hdr, 0) catch {
            file.close(io);
            return error.IoError;
        };
        assert(hdr.len == file_header_len);
        return .{ .io = io, .file = file, .file_off = file_header_len, .open = true };
    }

    pub fn deinit(self: *DiskLevelWriter, gpa: std.mem.Allocator) void {
        assert(self.buf.items.len <= max_file_bytes);
        if (self.open) {
            self.file.close(self.io);
            self.open = false;
        }
        self.buf.deinit(gpa);
        assert(!self.open);
    }

    pub fn append_row(
        self: *DiskLevelWriter,
        gpa: std.mem.Allocator,
        pool: *const ValuePool,
        row: []const ValueId,
    ) StoreError!void {
        assert(self.open);
        assert(pool.consistent());
        try encode_row(gpa, pool, row, &self.buf);
        self.row_count += 1;
        while (self.buf.items.len >= chunk_payload_max) {
            try self.flush_chunk(self.buf.items[0..chunk_payload_max]);
            const rem = self.buf.items.len - chunk_payload_max;
            if (rem > 0) {
                std.mem.copyForwards(
                    u8,
                    self.buf.items[0..rem],
                    self.buf.items[chunk_payload_max..],
                );
            }
            self.buf.shrinkRetainingCapacity(rem);
        }
    }

    pub fn flush_chunk(self: *DiskLevelWriter, slice: []const u8) StoreError!void {
        assert(self.open);
        assert(slice.len > 0);
        assert(slice.len <= chunk_payload_max);
        const ch = format_chunk_header(
            @intCast(slice.len),
            self.chunk_idx,
            chunk_checksum(self.chunk_idx, slice),
        );
        self.file.writePositionalAll(self.io, &ch, self.file_off) catch return error.IoError;
        self.file_off += ch.len;
        self.file.writePositionalAll(self.io, slice, self.file_off) catch return error.IoError;
        self.file_off += slice.len;
        self.chunk_idx += 1;
    }

    pub fn finish(self: *DiskLevelWriter) StoreError!void {
        assert(self.open);
        if (self.buf.items.len > 0) {
            try self.flush_chunk(self.buf.items);
            self.buf.clearRetainingCapacity();
        }
        const eof = format_chunk_header(0, self.chunk_idx, eof_checksum(self.chunk_idx));
        self.file.writePositionalAll(self.io, &eof, self.file_off) catch return error.IoError;
        self.file_off += eof.len;
        self.file.close(self.io);
        self.open = false;
        assert(!self.open);
    }
};

/// Streaming reader that reads and Wyhash-verifies one 64 KiB chunk at a time.
pub const DiskLevelReader = struct {
    io: std.Io,
    file: std.Io.File,
    file_off: u64 = 0,
    chunk_idx: u32 = 0,
    eof_reached: bool = false,
    open: bool = false,
    buf: std.ArrayList(u8) = .empty,
    pos: usize = 0,

    pub fn init(
        gpa: std.mem.Allocator,
        io_opt: ?std.Io,
        dir_path: []const u8,
        lvl: u32,
    ) StoreError!DiskLevelReader {
        assert(dir_path.len > 0);
        if (comptime is_wasm) return error.Unsupported;
        const io = io_opt orelse return error.Unsupported;
        var nb: [32]u8 = undefined;
        const full = try join_path(gpa, dir_path, level_filename(&nb, lvl));
        defer gpa.free(full);
        var file = std.Io.Dir.cwd().openFile(io, full, .{}) catch return error.IoError;
        var hdr: [file_header_len]u8 = undefined;
        const got = file.readPositionalAll(io, &hdr, 0) catch {
            file.close(io);
            return error.IoError;
        };
        if (got < file_header_len) {
            file.close(io);
            return error.TruncatedStream;
        }
        parse_file_header(&hdr, .frontier_level) catch |err| {
            file.close(io);
            return err;
        };
        assert(got == file_header_len);
        return .{
            .io = io,
            .file = file,
            .file_off = file_header_len,
            .open = true,
        };
    }

    pub fn deinit(self: *DiskLevelReader, gpa: std.mem.Allocator) void {
        assert(self.pos <= self.buf.items.len);
        if (self.open) {
            self.file.close(self.io);
            self.open = false;
        }
        self.buf.deinit(gpa);
        assert(!self.open);
    }

    pub fn pull_chunk(self: *DiskLevelReader, gpa: std.mem.Allocator) StoreError!bool {
        assert(self.open);
        if (self.eof_reached) return false;
        var ch: [chunk_header_len]u8 = undefined;
        const got = self.file.readPositionalAll(self.io, &ch, self.file_off) catch
            return error.IoError;
        if (got < chunk_header_len) return error.TruncatedStream;
        self.file_off += chunk_header_len;
        const len = std.mem.readInt(u32, ch[0..4], .little);
        const idx = std.mem.readInt(u32, ch[4..8], .little);
        const want = std.mem.readInt(u64, ch[8..16], .little);
        if (idx != self.chunk_idx or len > chunk_payload_max) return error.CorruptChunk;
        if (len == 0) {
            if (want != eof_checksum(self.chunk_idx)) return error.CorruptChunk;
            self.eof_reached = true;
            return false;
        }
        if (self.pos > 0) {
            const rem = self.buf.items.len - self.pos;
            if (rem > 0) {
                std.mem.copyForwards(u8, self.buf.items[0..rem], self.buf.items[self.pos..]);
            }
            self.buf.shrinkRetainingCapacity(rem);
            self.pos = 0;
        }
        const start = self.buf.items.len;
        try self.buf.resize(gpa, start + len);
        const rlen = self.file.readPositionalAll(
            self.io,
            self.buf.items[start..],
            self.file_off,
        ) catch return error.IoError;
        if (rlen < len) return error.TruncatedStream;
        self.file_off += len;
        if (chunk_checksum(idx, self.buf.items[start .. start + len]) != want) {
            return error.CorruptChunk;
        }
        self.chunk_idx += 1;
        assert(self.buf.items.len >= len);
        return true;
    }

    /// Reads the next state row into `out_row`; returns false cleanly at verified EOF.
    pub fn next_row(
        self: *DiskLevelReader,
        gpa: std.mem.Allocator,
        pool: *ValuePool,
        n_vars: u32,
        out_row: []ValueId,
    ) StoreError!bool {
        assert(self.open);
        assert(out_row.len == n_vars);
        while (self.pos == self.buf.items.len) {
            if (!try self.pull_chunk(gpa)) return false;
        }
        while (true) {
            var cur: Cursor = .{ .data = self.buf.items, .pos = self.pos };
            if (decode_row(gpa, pool, &cur, n_vars, out_row)) {
                self.pos = cur.pos;
                return true;
            } else |err| {
                if (err != error.CorruptData or self.eof_reached) return err;
                if (!try self.pull_chunk(gpa)) return error.TruncatedStream;
            }
        }
    }
};
