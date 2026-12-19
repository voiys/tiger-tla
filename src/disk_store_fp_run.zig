const std = @import("std");
const assert = std.debug.assert;
const disk_store_format = @import("disk_store_format.zig");
const disk_store_fp_util = @import("disk_store_fp_util.zig");
const disk_store_io = @import("disk_store_io.zig");
const mem_util = @import("mem_util.zig");
const value = @import("value.zig");

const StoreError = disk_store_format.StoreError;
const chunk_checksum = disk_store_format.chunk_checksum;
const chunk_header_len = disk_store_format.chunk_header_len;
const eof_checksum = disk_store_format.eof_checksum;
const file_header_len = disk_store_format.file_header_len;
const format_chunk_header = disk_store_format.format_chunk_header;
const format_file_header = disk_store_format.format_file_header;
const fp_chunk_payload_max = disk_store_format.fp_chunk_payload_max;
const fp_chunk_size = disk_store_format.fp_chunk_size;
const fp_max_levels = disk_store_format.fp_max_levels;
const fp_num_partitions = disk_store_format.fp_num_partitions;
const fp_per_chunk = disk_store_format.fp_per_chunk;
const decode_fp_payload = disk_store_fp_util.decode_fp_payload;
const encode_fp_at = disk_store_fp_util.encode_fp_at;
const fp_lt = disk_store_fp_util.fp_lt;
const fp_partition = disk_store_fp_util.fp_partition;
const fp_run_filename = disk_store_fp_util.fp_run_filename;
const open_verified_file = disk_store_fp_util.open_verified_file;
const join_path = disk_store_io.join_path;

pub const FpRunMeta = struct {
    gen: u64 = 0,
    count: u64 = 0,
    min_fp: value.Fp128 = .zero,
    max_fp: value.Fp128 = .zero,
    chunk_mins: std.ArrayList(value.Fp128) = .empty,

    pub fn deinit(self: *FpRunMeta, gpa: std.mem.Allocator) void {
        assert(self.count == 0 or self.chunk_mins.items.len > 0);
        assert(self.gen > 0 or self.count == 0);
        self.chunk_mins.deinit(gpa);
        self.* = .{};
    }

    pub fn num_chunks(self: *const FpRunMeta) u32 {
        assert(self.count > 0);
        assert(self.chunk_mins.items.len > 0);
        return @intCast(self.chunk_mins.items.len);
    }
};

pub const FpRunWriter = struct {
    io: std.Io,
    file: std.Io.File,
    tmp_path: []u8,
    final_path: []u8,
    raw_buf: *[fp_chunk_size]u8,
    file_off: u64 = file_header_len,
    chunk_idx: u32 = 0,
    buf_count: u16 = 0,
    count: u64 = 0,
    min_fp: value.Fp128 = .zero,
    last_fp: value.Fp128 = .zero,
    chunk_mins: std.ArrayList(value.Fp128) = .empty,
    open: bool = false,

    pub fn init(
        gpa: std.mem.Allocator,
        io: std.Io,
        dir_path: []const u8,
        part: u8,
        gen: u64,
    ) StoreError!FpRunWriter {
        assert(dir_path.len > 0);
        assert(part < fp_num_partitions);
        assert(gen > 0);
        const cwd = std.Io.Dir.cwd();
        mem_util.ensure_dir_path(io, dir_path) catch return error.IoError;
        var nb: [32]u8 = undefined;
        const final_path = try join_path(gpa, dir_path, fp_run_filename(&nb, part, gen));
        errdefer gpa.free(final_path);
        const tmp_path = try std.fmt.allocPrint(gpa, "{s}.tmp", .{final_path});
        errdefer gpa.free(tmp_path);
        const raw_buf = try gpa.create([fp_chunk_size]u8);
        errdefer gpa.destroy(raw_buf);
        var file = cwd.createFile(io, tmp_path, .{ .truncate = true }) catch return error.IoError;
        const hdr = format_file_header(.fp_partition);
        file.writePositionalAll(io, &hdr, 0) catch {
            file.close(io);
            return error.IoError;
        };
        return .{
            .io = io,
            .file = file,
            .tmp_path = tmp_path,
            .final_path = final_path,
            .raw_buf = raw_buf,
            .open = true,
        };
    }

    pub fn deinit(self: *FpRunWriter, gpa: std.mem.Allocator) void {
        assert(self.tmp_path.len > 0);
        if (self.open) {
            self.file.close(self.io);
            std.Io.Dir.cwd().deleteFile(self.io, self.tmp_path) catch {};
            self.open = false;
        }
        self.chunk_mins.deinit(gpa);
        gpa.destroy(self.raw_buf);
        gpa.free(self.tmp_path);
        gpa.free(self.final_path);
        assert(!self.open);
    }

    fn push(self: *FpRunWriter, gpa: std.mem.Allocator, fp: value.Fp128) StoreError!void {
        assert(self.open);
        if (self.count > 0) {
            if (fp.eql(self.last_fp)) return;
            assert(fp_lt(self.last_fp, fp));
        } else {
            self.min_fp = fp;
        }
        if (self.buf_count == 0) try self.chunk_mins.append(gpa, fp);
        encode_fp_at(self.raw_buf[chunk_header_len..], self.buf_count, fp);
        self.buf_count += 1;
        self.last_fp = fp;
        self.count += 1;
        if (self.buf_count == fp_per_chunk) try self.flush_chunk();
    }

    pub fn flush_chunk(self: *FpRunWriter) StoreError!void {
        assert(self.open);
        assert(self.buf_count > 0);
        assert(self.buf_count <= fp_per_chunk);
        const n_bytes: u32 = @as(u32, self.buf_count) * 16;
        const payload = self.raw_buf[chunk_header_len..][0..n_bytes];
        const ch = format_chunk_header(
            n_bytes,
            self.chunk_idx,
            chunk_checksum(self.chunk_idx, payload),
        );
        @memcpy(self.raw_buf[0..chunk_header_len], &ch);
        const total = chunk_header_len + n_bytes;
        self.file.writePositionalAll(self.io, self.raw_buf[0..total], self.file_off) catch
            return error.IoError;
        self.file_off += total;
        self.chunk_idx += 1;
        self.buf_count = 0;
    }

    pub fn finish(self: *FpRunWriter, gen: u64) StoreError!FpRunMeta {
        assert(self.open);
        assert(self.count > 0);
        assert(gen > 0);
        if (self.buf_count > 0) try self.flush_chunk();
        const eof = format_chunk_header(0, self.chunk_idx, eof_checksum(self.chunk_idx));
        self.file.writePositionalAll(self.io, &eof, self.file_off) catch return error.IoError;
        self.file_off += eof.len;
        self.file.sync(self.io) catch return error.IoError;
        self.file.close(self.io);
        self.open = false;
        const cwd = std.Io.Dir.cwd();
        std.Io.Dir.rename(cwd, self.tmp_path, cwd, self.final_path, self.io) catch
            return error.IoError;
        const mins = self.chunk_mins;
        self.chunk_mins = .empty;
        return .{
            .gen = gen,
            .count = self.count,
            .min_fp = self.min_fp,
            .max_fp = self.last_fp,
            .chunk_mins = mins,
        };
    }
};

pub const FpRunReader = struct {
    io: std.Io,
    file: std.Io.File,
    raw_buf: *[fp_chunk_payload_max]u8,
    fps_buf: *[fp_per_chunk]value.Fp128,
    file_off: u64 = file_header_len,
    chunk_idx: u32 = 0,
    pos: u16 = 0,
    len: u16 = 0,
    eof: bool = false,
    open: bool = false,

    pub fn init(
        gpa: std.mem.Allocator,
        io: std.Io,
        dir_path: []const u8,
        part: u8,
        gen: u64,
    ) StoreError!FpRunReader {
        assert(dir_path.len > 0);
        assert(part < fp_num_partitions);
        assert(gen > 0);
        var nb: [32]u8 = undefined;
        const full = try join_path(gpa, dir_path, fp_run_filename(&nb, part, gen));
        defer gpa.free(full);
        var file = try open_verified_file(io, full, .fp_partition);
        errdefer file.close(io);
        const raw_buf = try gpa.create([fp_chunk_payload_max]u8);
        errdefer gpa.destroy(raw_buf);
        const fps_buf = try gpa.create([fp_per_chunk]value.Fp128);
        errdefer gpa.destroy(fps_buf);
        var r: FpRunReader = .{
            .io = io,
            .file = file,
            .raw_buf = raw_buf,
            .fps_buf = fps_buf,
            .open = true,
        };
        _ = try r.pull_chunk();
        return r;
    }

    pub fn deinit(self: *FpRunReader, gpa: std.mem.Allocator) void {
        assert(self.pos <= self.len);
        if (self.open) {
            self.file.close(self.io);
            self.open = false;
        }
        gpa.destroy(self.raw_buf);
        gpa.destroy(self.fps_buf);
        assert(!self.open);
    }

    pub fn pull_chunk(self: *FpRunReader) StoreError!bool {
        assert(self.open);
        if (self.eof) return false;
        var ch: [chunk_header_len]u8 = undefined;
        const got = self.file.readPositionalAll(self.io, &ch, self.file_off) catch
            return error.IoError;
        if (got < chunk_header_len) return error.TruncatedStream;
        self.file_off += chunk_header_len;
        const blen = std.mem.readInt(u32, ch[0..4], .little);
        const idx = std.mem.readInt(u32, ch[4..8], .little);
        const want = std.mem.readInt(u64, ch[8..16], .little);
        if (idx != self.chunk_idx or blen > fp_chunk_payload_max or (blen % 16) != 0) {
            return error.CorruptChunk;
        }
        if (blen == 0) {
            if (want != eof_checksum(self.chunk_idx)) return error.CorruptChunk;
            var extra: [1]u8 = undefined;
            const tail = self.file.readPositionalAll(self.io, &extra, self.file_off) catch
                return error.IoError;
            if (tail != 0) return error.CorruptChunk;
            self.eof = true;
            self.pos = 0;
            self.len = 0;
            return false;
        }
        const payload = self.raw_buf[0..blen];
        const rlen = self.file.readPositionalAll(self.io, payload, self.file_off) catch
            return error.IoError;
        if (rlen < blen) return error.TruncatedStream;
        self.file_off += blen;
        if (chunk_checksum(idx, payload) != want) return error.CorruptChunk;
        const cnt: u16 = @intCast(blen / 16);
        decode_fp_payload(payload, self.fps_buf[0..cnt]);
        self.chunk_idx += 1;
        self.pos = 0;
        self.len = cnt;
        assert(self.len > 0);
        return true;
    }

    pub fn peek(self: *const FpRunReader) ?value.Fp128 {
        assert(self.pos <= self.len);
        assert(self.len <= fp_per_chunk);
        if (self.pos >= self.len) return null;
        return self.fps_buf[self.pos];
    }

    pub fn advance(self: *FpRunReader) StoreError!void {
        assert(self.pos < self.len);
        self.pos += 1;
        if (self.pos == self.len) _ = try self.pull_chunk();
        assert(self.pos <= self.len);
    }
};

pub const BatchQuery = struct {
    fp: value.Fp128,
    out_idx: u32,
};

pub fn batch_query_lt(_: void, a: BatchQuery, b: BatchQuery) bool {
    assert(@sizeOf(BatchQuery) >= 20);
    assert(fp_num_partitions == 64);
    return fp_lt(a.fp, b.fp);
}

pub const LookupScratch = struct {
    raw: *[fp_chunk_size]u8,
    fps: *[fp_per_chunk]value.Fp128,

    pub fn init(gpa: std.mem.Allocator) error{OutOfMemory}!LookupScratch {
        const raw = try gpa.create([fp_chunk_size]u8);
        errdefer gpa.destroy(raw);
        const fps = try gpa.create([fp_per_chunk]value.Fp128);
        assert(raw.len == fp_chunk_size);
        assert(fps.len == fp_per_chunk);
        return .{ .raw = raw, .fps = fps };
    }

    pub fn deinit(self: *LookupScratch, gpa: std.mem.Allocator) void {
        assert(self.raw.len == fp_chunk_size);
        assert(self.fps.len == fp_per_chunk);
        gpa.destroy(self.raw);
        gpa.destroy(self.fps);
    }
};

pub const FpCacheSlot = struct {
    valid: bool = false,
    part: u8 = 0,
    gen: u64 = 0,
    chunk_idx: u32 = 0,
    count: u16 = 0,
    fps: [fp_per_chunk]value.Fp128 = undefined,
};

pub const FpPartition = struct {
    runs: [fp_max_levels]FpRunMeta = @splat(.{}),
    active_mask: u16 = 0,
    count: u64 = 0,
    bloom: []u64 = &.{},
};

pub const ObsoleteRun = struct { part: u8, gen: u64 };

pub fn kway_merge_runs(
    gpa: std.mem.Allocator,
    sorted_in: []const value.Fp128,
    readers: []FpRunReader,
    writer: *FpRunWriter,
) StoreError!void {
    assert(sorted_in.len > 0);
    assert(readers.len <= fp_max_levels);
    var in_pos: usize = 0;
    while (true) {
        var have = false;
        var best: value.Fp128 = .zero;
        if (in_pos < sorted_in.len) {
            best = sorted_in[in_pos];
            have = true;
        }
        for (readers) |*rd| {
            if (rd.peek()) |v| {
                if (!have or fp_lt(v, best)) {
                    best = v;
                    have = true;
                }
            }
        }
        if (!have) break;
        try writer.push(gpa, best);
        while (in_pos < sorted_in.len and sorted_in[in_pos].eql(best)) : (in_pos += 1) {}
        for (readers) |*rd| {
            if (rd.peek()) |v| {
                if (v.eql(best)) try rd.advance();
            }
        }
    }
}

/// Sorts `queries` by canonical `(hi, lo)` order and computes per-partition slice boundaries.
pub fn sort_and_bucket_queries(
    queries: []BatchQuery,
    starts: *[fp_num_partitions + 1]usize,
) void {
    assert(fp_num_partitions == 64);
    assert(starts.len == fp_num_partitions + 1);
    std.sort.heap(BatchQuery, queries, {}, batch_query_lt);
    var p: usize = 0;
    var i: usize = 0;
    while (p < fp_num_partitions) : (p += 1) {
        starts[p] = i;
        while (i < queries.len and fp_partition(queries[i].fp) == p) : (i += 1) {}
    }
    starts[fp_num_partitions] = i;
    assert(i == queries.len);
}
