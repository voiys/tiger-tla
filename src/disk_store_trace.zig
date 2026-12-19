const std = @import("std");
const assert = std.debug.assert;
const disk_store_format = @import("disk_store_format.zig");
const disk_store_fp_util = @import("disk_store_fp_util.zig");
const disk_store_io = @import("disk_store_io.zig");
const mem_util = @import("mem_util.zig");

const StoreError = disk_store_format.StoreError;
const chunk_checksum = disk_store_format.chunk_checksum;
const chunk_header_len = disk_store_format.chunk_header_len;
const chunk_payload_max = disk_store_format.chunk_payload_max;
const chunk_size = disk_store_format.chunk_size;
const eof_checksum = disk_store_format.eof_checksum;
const file_header_len = disk_store_format.file_header_len;
const format_chunk_header = disk_store_format.format_chunk_header;
const format_file_header = disk_store_format.format_file_header;
const is_wasm = disk_store_format.is_wasm;
const trace_per_chunk = disk_store_format.trace_per_chunk;
const trace_rec_bytes = disk_store_format.trace_rec_bytes;
const open_verified_file = disk_store_fp_util.open_verified_file;
const join_path = disk_store_io.join_path;

// ==================================================================== DiskTraceLog (Bounded Trace)

pub const TraceRec = struct {
    parent: u32,
    ordinal: u32,
    step_act: u16 = 0,
};

pub fn encode_trace_rec(dst: []u8, rec: TraceRec) void {
    assert(dst.len == trace_rec_bytes);
    assert(trace_rec_bytes == 12);
    std.mem.writeInt(u32, dst[0..4], rec.parent, .little);
    std.mem.writeInt(u32, dst[4..8], rec.ordinal, .little);
    std.mem.writeInt(u16, dst[8..10], rec.step_act, .little);
    std.mem.writeInt(u16, dst[10..12], 0, .little);
}

pub fn decode_trace_rec(src: []const u8) TraceRec {
    assert(src.len == trace_rec_bytes);
    assert(trace_rec_bytes == 12);
    return .{
        .parent = std.mem.readInt(u32, src[0..4], .little),
        .ordinal = std.mem.readInt(u32, src[4..8], .little),
        .step_act = std.mem.readInt(u16, src[8..10], .little),
    };
}

/// Append-only checksummed 64 KiB trace-parent log (`trace.tgrd`) enabling O(1)-RAM BFS
/// and O(depth) checksum-verified counterexample reconstruction for billion-state runs.
pub const DiskTraceLog = struct {
    io: std.Io,
    dir_path: []u8,
    file_name: []u8,
    file: std.Io.File = undefined,
    file_open: bool = false,
    flushed_chunks: u32 = 0,
    total_count: u32 = 0,
    tail: std.ArrayList(TraceRec) = .empty,
    raw_buf: *[chunk_payload_max]u8,

    pub fn init(
        gpa: std.mem.Allocator,
        io_opt: ?std.Io,
        dir_path: []const u8,
        file_name: []const u8,
    ) StoreError!DiskTraceLog {
        assert(dir_path.len > 0);
        assert(file_name.len > 0);
        if (comptime is_wasm) return error.Unsupported;
        const io = io_opt orelse return error.Unsupported;
        const d = try gpa.dupe(u8, dir_path);
        errdefer gpa.free(d);
        const f = try gpa.dupe(u8, file_name);
        errdefer gpa.free(f);
        const raw = try gpa.create([chunk_payload_max]u8);
        return .{ .io = io, .dir_path = d, .file_name = f, .raw_buf = raw };
    }

    pub fn deinit(self: *DiskTraceLog, gpa: std.mem.Allocator) void {
        assert(self.dir_path.len > 0);
        assert(self.file_name.len > 0);
        if (comptime !is_wasm) {
            if (self.file_open) {
                self.file.close(self.io);
                self.file_open = false;
            }
            // Stack path: deinit cannot report OOM. A path past the OS limit was never creatable.
            var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
            const sep: []const u8 = if (self.dir_path[self.dir_path.len - 1] == '/') "" else "/";
            const parts = .{ self.dir_path, sep, self.file_name };
            const full = std.fmt.bufPrint(&path_buf, "{s}{s}{s}", parts) catch null;
            if (full) |p| std.Io.Dir.cwd().deleteFile(self.io, p) catch {};
        }
        self.tail.deinit(gpa);
        gpa.destroy(self.raw_buf);
        gpa.free(self.dir_path);
        gpa.free(self.file_name);
        self.* = undefined;
    }

    fn ensure_file_open(self: *DiskTraceLog, gpa: std.mem.Allocator) StoreError!void {
        assert(self.dir_path.len > 0);
        if (self.file_open) return;
        const cwd = std.Io.Dir.cwd();
        mem_util.ensure_dir_path(self.io, self.dir_path) catch return error.IoError;
        const full = try join_path(gpa, self.dir_path, self.file_name);
        defer gpa.free(full);
        var file = cwd.createFile(self.io, full, .{ .read = true, .truncate = true }) catch
            return error.IoError;
        const hdr = format_file_header(.trace_log);
        file.writePositionalAll(self.io, &hdr, 0) catch {
            file.close(self.io);
            return error.IoError;
        };
        self.file = file;
        self.file_open = true;
        assert(self.flushed_chunks == 0);
    }

    pub fn append(self: *DiskTraceLog, gpa: std.mem.Allocator, rec: TraceRec) StoreError!void {
        assert(self.tail.items.len < trace_per_chunk);
        if (comptime is_wasm) return error.Unsupported;
        try self.tail.append(gpa, rec);
        self.total_count += 1;
        if (self.tail.items.len == trace_per_chunk) try self.flush_tail_chunk(gpa);
        assert(self.total_count == self.flushed_chunks * @as(u32, trace_per_chunk) +
            @as(u32, @intCast(self.tail.items.len)));
    }

    fn flush_tail_chunk(self: *DiskTraceLog, gpa: std.mem.Allocator) StoreError!void {
        assert(self.tail.items.len == trace_per_chunk);
        try self.ensure_file_open(gpa);
        for (self.tail.items, 0..) |rec, i| {
            encode_trace_rec(self.raw_buf[i * trace_rec_bytes ..][0..trace_rec_bytes], rec);
        }
        const payload = self.raw_buf[0..chunk_payload_max];
        const ch = format_chunk_header(
            chunk_payload_max,
            self.flushed_chunks,
            chunk_checksum(self.flushed_chunks, payload),
        );
        const off: u64 = file_header_len + @as(u64, self.flushed_chunks) * chunk_size;
        self.file.writePositionalAll(self.io, &ch, off) catch return error.IoError;
        self.file.writePositionalAll(self.io, payload, off + chunk_header_len) catch
            return error.IoError;
        self.flushed_chunks += 1;
        self.tail.clearRetainingCapacity();
        assert(self.tail.items.len == 0);
    }

    pub fn get(self: *const DiskTraceLog, sid: u32) StoreError!TraceRec {
        assert(sid < self.total_count);
        if (comptime is_wasm) return error.Unsupported;
        const flushed_recs: u32 = self.flushed_chunks * @as(u32, trace_per_chunk);
        if (sid >= flushed_recs) return self.tail.items[sid - flushed_recs];
        assert(self.file_open);
        const cidx = sid / @as(u32, trace_per_chunk);
        const slot = sid % @as(u32, trace_per_chunk);
        const off: u64 = file_header_len + @as(u64, cidx) * chunk_size;
        var ch: [chunk_header_len]u8 = undefined;
        const got = self.file.readPositionalAll(self.io, &ch, off) catch return error.IoError;
        if (got < chunk_header_len) return error.TruncatedStream;
        const len = std.mem.readInt(u32, ch[0..4], .little);
        const idx = std.mem.readInt(u32, ch[4..8], .little);
        const want = std.mem.readInt(u64, ch[8..16], .little);
        if (idx != cidx or len != chunk_payload_max) return error.CorruptChunk;
        const payload = self.raw_buf[0..chunk_payload_max];
        const rlen = self.file.readPositionalAll(self.io, payload, off + chunk_header_len) catch
            return error.IoError;
        if (rlen < chunk_payload_max) return error.TruncatedStream;
        if (chunk_checksum(cidx, payload) != want) return error.CorruptChunk;
        return decode_trace_rec(payload[slot * trace_rec_bytes ..][0..trace_rec_bytes]);
    }

    /// Atomically snapshots all records (flushed + tail) into a verified EOF-terminated file.
    pub fn write_checkpoint_snapshot(
        self: *const DiskTraceLog,
        gpa: std.mem.Allocator,
        ckpt_dir: []const u8,
        ckpt_name: []const u8,
    ) StoreError!void {
        assert(ckpt_dir.len > 0);
        assert(ckpt_name.len > 0);
        if (comptime is_wasm) return error.Unsupported;
        const cwd = std.Io.Dir.cwd();
        mem_util.ensure_dir_path(self.io, ckpt_dir) catch return error.IoError;
        const final_path = try join_path(gpa, ckpt_dir, ckpt_name);
        defer gpa.free(final_path);
        const tmp_path = try std.fmt.allocPrint(gpa, "{s}.tmp", .{final_path});
        defer gpa.free(tmp_path);
        var dst = cwd.createFile(self.io, tmp_path, .{ .truncate = true }) catch
            return error.IoError;
        var dst_open = true;
        errdefer if (dst_open) dst.close(self.io);
        const hdr = format_file_header(.trace_log);
        dst.writePositionalAll(self.io, &hdr, 0) catch return error.IoError;
        var dst_off: u64 = file_header_len;
        var cidx: u32 = 0;
        while (cidx < self.flushed_chunks) : (cidx += 1) {
            try self.copy_verified_trace_chunk(cidx, dst, &dst_off);
        }
        if (self.tail.items.len > 0) {
            const n_bytes: u32 = @intCast(self.tail.items.len * trace_rec_bytes);
            for (self.tail.items, 0..) |rec, i| {
                encode_trace_rec(self.raw_buf[i * trace_rec_bytes ..][0..trace_rec_bytes], rec);
            }
            const tail_bytes = self.raw_buf[0..n_bytes];
            const ch = format_chunk_header(n_bytes, cidx, chunk_checksum(cidx, tail_bytes));
            dst.writePositionalAll(self.io, &ch, dst_off) catch return error.IoError;
            dst_off += ch.len;
            dst.writePositionalAll(self.io, self.raw_buf[0..n_bytes], dst_off) catch
                return error.IoError;
            dst_off += n_bytes;
            cidx += 1;
        }
        const eof = format_chunk_header(0, cidx, eof_checksum(cidx));
        dst.writePositionalAll(self.io, &eof, dst_off) catch return error.IoError;
        dst.close(self.io);
        dst_open = false;
        std.Io.Dir.rename(cwd, tmp_path, cwd, final_path, self.io) catch return error.IoError;
    }

    fn copy_verified_trace_chunk(
        self: *const DiskTraceLog,
        cidx: u32,
        dst: std.Io.File,
        dst_off: *u64,
    ) StoreError!void {
        assert(self.file_open);
        assert(cidx < self.flushed_chunks);
        const src_off: u64 = file_header_len + @as(u64, cidx) * chunk_size;
        var ch: [chunk_header_len]u8 = undefined;
        const got = self.file.readPositionalAll(self.io, &ch, src_off) catch return error.IoError;
        if (got < chunk_header_len) return error.TruncatedStream;
        const len = std.mem.readInt(u32, ch[0..4], .little);
        const idx = std.mem.readInt(u32, ch[4..8], .little);
        const want = std.mem.readInt(u64, ch[8..16], .little);
        if (idx != cidx or len != chunk_payload_max) return error.CorruptChunk;
        const payload = self.raw_buf[0..chunk_payload_max];
        const rlen = self.file.readPositionalAll(self.io, payload, src_off + chunk_header_len) catch
            return error.IoError;
        if (rlen < chunk_payload_max) return error.TruncatedStream;
        if (chunk_checksum(cidx, payload) != want) return error.CorruptChunk;
        dst.writePositionalAll(self.io, &ch, dst_off.*) catch return error.IoError;
        dst_off.* += ch.len;
        dst.writePositionalAll(self.io, payload, dst_off.*) catch return error.IoError;
        dst_off.* += payload.len;
    }

    /// Streams & checksum-verifies `<ckpt_dir>/<ckpt_name>` into a live `DiskTraceLog`.
    pub fn load_from_checkpoint(
        gpa: std.mem.Allocator,
        io_opt: ?std.Io,
        ckpt_dir: []const u8,
        ckpt_name: []const u8,
        work_dir: []const u8,
        work_name: []const u8,
        expected_count: u32,
    ) StoreError!DiskTraceLog {
        assert(ckpt_dir.len > 0);
        assert(work_dir.len > 0);
        if (comptime is_wasm) return error.Unsupported;
        const io = io_opt orelse return error.Unsupported;
        const src_path = try join_path(gpa, ckpt_dir, ckpt_name);
        defer gpa.free(src_path);
        var src = try open_verified_file(io, src_path, .trace_log);
        defer src.close(io);
        var log = try DiskTraceLog.init(gpa, io, work_dir, work_name);
        errdefer log.deinit(gpa);
        const read_buf = try gpa.create([chunk_payload_max]u8);
        defer gpa.destroy(read_buf);
        var off: u64 = file_header_len;
        var cidx: u32 = 0;
        while (try read_next_trace_chunk(io, src, &off, cidx, read_buf)) |n_recs| : (cidx += 1) {
            var i: usize = 0;
            while (i < n_recs) : (i += 1) {
                const rec = decode_trace_rec(read_buf[i * trace_rec_bytes ..][0..trace_rec_bytes]);
                try log.append(gpa, rec);
            }
        }
        if (log.total_count != expected_count) return error.CorruptData;
        return log;
    }

    /// Streams & verifies `<ckpt_dir>/<ckpt_name>` into RAM `parent`/`step`/`step_act` arrays.
    pub fn load_checkpoint_into_ram(
        gpa: std.mem.Allocator,
        io_opt: ?std.Io,
        ckpt_dir: []const u8,
        ckpt_name: []const u8,
        expected_count: u32,
        init_distinct: u64,
        has_por: bool,
        parent_out: *std.ArrayList(u32),
        step_out: *std.ArrayList(u32),
        step_act_out: *std.ArrayList(u16),
    ) StoreError!void {
        assert(ckpt_dir.len > 0);
        assert(parent_out.items.len == 0);
        if (comptime is_wasm) return error.Unsupported;
        const io = io_opt orelse return error.Unsupported;
        const src_path = try join_path(gpa, ckpt_dir, ckpt_name);
        defer gpa.free(src_path);
        var src = try open_verified_file(io, src_path, .trace_log);
        defer src.close(io);
        const read_buf = try gpa.create([chunk_payload_max]u8);
        defer gpa.destroy(read_buf);
        var off: u64 = file_header_len;
        var cidx: u32 = 0;
        var idx: u64 = 0;
        while (try read_next_trace_chunk(io, src, &off, cidx, read_buf)) |n_recs| : (cidx += 1) {
            var i: usize = 0;
            while (i < n_recs) : (i += 1) {
                const rec = decode_trace_rec(read_buf[i * trace_rec_bytes ..][0..trace_rec_bytes]);
                try parent_out.append(gpa, rec.parent);
                if (idx >= init_distinct) {
                    try step_out.append(gpa, rec.ordinal);
                    if (has_por) try step_act_out.append(gpa, rec.step_act);
                }
                idx += 1;
            }
        }
        if (idx != expected_count) return error.CorruptData;
    }
};

pub fn read_next_trace_chunk(
    io: std.Io,
    file: std.Io.File,
    file_off: *u64,
    expected_idx: u32,
    raw_buf: *[chunk_payload_max]u8,
) StoreError!?usize {
    assert(file_off.* >= file_header_len);
    var ch: [chunk_header_len]u8 = undefined;
    const got = file.readPositionalAll(io, &ch, file_off.*) catch return error.IoError;
    if (got < chunk_header_len) return error.TruncatedStream;
    file_off.* += chunk_header_len;
    const len = std.mem.readInt(u32, ch[0..4], .little);
    const idx = std.mem.readInt(u32, ch[4..8], .little);
    const want = std.mem.readInt(u64, ch[8..16], .little);
    if (idx != expected_idx or len > chunk_payload_max or (len % trace_rec_bytes) != 0) {
        return error.CorruptChunk;
    }
    if (len == 0) {
        if (want != eof_checksum(expected_idx)) return error.CorruptChunk;
        var extra: [1]u8 = undefined;
        const tail = file.readPositionalAll(io, &extra, file_off.*) catch return error.IoError;
        if (tail != 0) return error.CorruptChunk;
        return null;
    }
    const payload = raw_buf[0..len];
    const rlen = file.readPositionalAll(io, payload, file_off.*) catch return error.IoError;
    if (rlen < len) return error.TruncatedStream;
    file_off.* += len;
    if (chunk_checksum(idx, payload) != want) return error.CorruptChunk;
    assert(len / trace_rec_bytes > 0);
    return len / trace_rec_bytes;
}
