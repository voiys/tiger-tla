const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const fmt = @import("disk_store_format.zig");
const io_mod = @import("disk_store_io.zig");
const mem_util = @import("mem_util.zig");
const plan = @import("plan.zig");
const value = @import("value.zig");

const StoreError = fmt.StoreError;
const fp_chunk_size = fmt.fp_chunk_size;
const fp_num_partitions = fmt.fp_num_partitions;
const fp_per_chunk = fmt.fp_per_chunk;

// ==================================================================== DiskFpStore (Issue #3)

pub const FpBudget = struct {
    hot_cap: u64,
    hot_limit: u32,
    bloom_words_per_part: usize,
    cache_slots: usize,
};

/// Computes bounded RAM limits for hot `FpSet128`, Bloom filters, and chunk cache.
pub fn compute_fp_budget(fp_mem_mib: u32, fp_spill_threshold: u32) FpBudget {
    assert(fp_mem_mib > 0 or fp_spill_threshold > 0);
    assert(fp_num_partitions == plan.FpBudgetPolicy.num_partitions);
    const spec = plan.compute_fp_budget(fp_mem_mib, fp_spill_threshold, fp_chunk_size);
    return .{
        .hot_cap = spec.hot_cap,
        .hot_limit = spec.hot_limit,
        .bloom_words_per_part = spec.bloom_words_per_part,
        .cache_slots = spec.cache_slots,
    };
}

pub inline fn fp_partition(fp: value.Fp128) u8 {
    comptime assert(fp_num_partitions == 64);
    const p: u8 = @intCast(fp.hi >> 58);
    assert(p < fp_num_partitions);
    return p;
}

pub inline fn fp_lt(a: value.Fp128, b: value.Fp128) bool {
    comptime assert(@sizeOf(value.Fp128) == 16);
    if (a.hi != b.hi) return a.hi < b.hi;
    return a.lo < b.lo;
}

pub fn fp_less_ctx(_: void, a: value.Fp128, b: value.Fp128) bool {
    assert(@sizeOf(value.Fp128) == 16);
    assert(fp_num_partitions == 64);
    return fp_lt(a, b);
}

pub fn fp_run_filename(buf: *[32]u8, part: u8, gen: u64) []const u8 {
    assert(part < fp_num_partitions);
    assert(gen > 0);
    const name = std.fmt.bufPrint(
        buf,
        "fp_p{d:0>2}_g{d:0>8}.tgrd",
        .{ part, gen },
    ) catch unreachable;
    assert(name.len >= 21);
    return name;
}

pub fn bloom_bits(fp: value.Fp128, mask: u64) [3]usize {
    assert(mask > 0);
    assert(((mask + 1) & mask) == 0);
    var h3 = (fp.lo ^ fp.hi) *% 0x9E37_79B9_7F4A_7C15;
    h3 ^= h3 >> 30;
    h3 *%= 0xBF58_476D_1CE4_E5B9;
    h3 ^= h3 >> 27;
    return .{
        @intCast(fp.lo & mask),
        @intCast(fp.hi & mask),
        @intCast(h3 & mask),
    };
}

pub fn bloom_set(words: []u64, fp: value.Fp128, mask: u64) void {
    assert(words.len > 0);
    assert(mask + 1 == words.len * 64);
    for (bloom_bits(fp, mask)) |bit| {
        words[bit >> 6] |= @as(u64, 1) << @as(u6, @truncate(bit));
    }
}

pub fn bloom_test(words: []const u64, fp: value.Fp128, mask: u64) bool {
    assert(words.len > 0);
    assert(mask + 1 == words.len * 64);
    for (bloom_bits(fp, mask)) |bit| {
        if ((words[bit >> 6] & (@as(u64, 1) << @as(u6, @truncate(bit)))) == 0) return false;
    }
    return true;
}

pub fn bsearch_chunk_min(mins: []const value.Fp128, fp: value.Fp128) u32 {
    assert(mins.len > 0);
    assert(!fp_lt(fp, mins[0]));
    var lo: usize = 0;
    var hi: usize = mins.len;
    while (lo + 1 < hi) {
        const mid = lo + (hi - lo) / 2;
        if (fp_lt(fp, mins[mid])) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    return @intCast(lo);
}

pub fn bsearch_fp_slice(fps: []const value.Fp128, fp: value.Fp128) bool {
    assert(fps.len <= fp_per_chunk);
    assert(fps.len > 0);
    var lo: usize = 0;
    var hi: usize = fps.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const v = fps[mid];
        if (v.eql(fp)) return true;
        if (fp_lt(v, fp)) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return false;
}

pub fn decode_fp_payload(raw: []const u8, out: []value.Fp128) void {
    assert(raw.len == out.len * 16);
    assert(out.len <= fp_per_chunk);
    for (out, 0..) |*dst, i| {
        const off = i * 16;
        dst.* = .{
            .lo = std.mem.readInt(u64, raw[off..][0..8], .little),
            .hi = std.mem.readInt(u64, raw[off + 8 ..][0..8], .little),
        };
    }
}

pub fn encode_fp_at(raw: []u8, slot: usize, fp: value.Fp128) void {
    assert(slot < fp_per_chunk);
    assert((slot + 1) * 16 <= raw.len);
    const off = slot * 16;
    std.mem.writeInt(u64, raw[off..][0..8], fp.lo, .little);
    std.mem.writeInt(u64, raw[off + 8 ..][0..8], fp.hi, .little);
}

pub fn chunk_item_count(per_chunk: usize, count: u64, chunk_idx: u32, num_chunks: u32) u16 {
    assert(count > 0);
    assert(chunk_idx < num_chunks);
    if (chunk_idx + 1 < num_chunks) return @intCast(per_chunk);
    const full = @as(u64, chunk_idx) * per_chunk;
    assert(count > full);
    assert(count - full <= per_chunk);
    return @intCast(count - full);
}

pub fn run_chunk_count(count: u64, chunk_idx: u32, num_chunks: u32) u16 {
    return chunk_item_count(fp_per_chunk, count, chunk_idx, num_chunks);
}

pub fn compute_open_fd_cap() u32 {
    comptime assert(fp_num_partitions * fmt.fp_max_levels == 768);
    const max_runs: u32 = fp_num_partitions * fmt.fp_max_levels;
    if (comptime fmt.is_wasm) return 0;
    const default_cap: u32 = 128;
    const has_rlimit = comptime switch (builtin.os.tag) {
        .linux, .macos, .freebsd, .netbsd, .openbsd, .dragonfly => true,
        else => false,
    };
    if (!has_rlimit) return default_cap;
    const lim = std.posix.getrlimit(.NOFILE) catch return default_cap;
    const soft: u64 = lim.cur;
    if (soft <= 80) return @intCast(@max(@as(u64, 16), soft / 2));
    const usable = soft - 64;
    const capped = @min(usable, @as(u64, max_runs));
    assert(capped >= 16);
    assert(capped <= max_runs);
    return @intCast(capped);
}

pub fn read_verified_chunk_payload_mode(
    io: std.Io,
    file: std.Io.File,
    chunk_idx: u32,
    num_chunks: u32,
    expect_bytes: usize,
    raw_buf: *[fp_chunk_size]u8,
    verify_eof: bool,
) StoreError![]const u8 {
    assert(chunk_idx < num_chunks);
    assert(expect_bytes > 0);
    assert(expect_bytes <= fmt.fp_chunk_payload_max);
    const off: u64 = fmt.file_header_len + @as(u64, chunk_idx) * fp_chunk_size;
    const read_bytes = fmt.chunk_header_len + expect_bytes;
    const got = file.readPositionalAll(io, raw_buf[0..read_bytes], off) catch return error.IoError;
    if (got < fmt.chunk_header_len) return error.TruncatedStream;
    const len = std.mem.readInt(u32, raw_buf[0..4], .little);
    const idx = std.mem.readInt(u32, raw_buf[4..8], .little);
    const want = std.mem.readInt(u64, raw_buf[8..16], .little);
    if (idx != chunk_idx or len != expect_bytes) return error.CorruptChunk;
    if (got < read_bytes) return error.TruncatedStream;
    const payload = raw_buf[fmt.chunk_header_len..read_bytes];
    if (fmt.chunk_checksum(chunk_idx, payload) != want) return error.CorruptChunk;
    if (verify_eof and chunk_idx + 1 == num_chunks) {
        try verify_eof_at(io, file, off + read_bytes, num_chunks);
    }
    return payload;
}

pub fn read_verified_chunk_payload(
    io: std.Io,
    file: std.Io.File,
    chunk_idx: u32,
    num_chunks: u32,
    expect_bytes: usize,
    raw_buf: *[fp_chunk_size]u8,
) StoreError![]const u8 {
    assert(chunk_idx < num_chunks);
    assert(expect_bytes > 0);
    return read_verified_chunk_payload_mode(
        io,
        file,
        chunk_idx,
        num_chunks,
        expect_bytes,
        raw_buf,
        true,
    );
}

pub fn read_verified_fp_chunk(
    io: std.Io,
    file: std.Io.File,
    chunk_idx: u32,
    num_chunks: u32,
    expect_n: u16,
    raw_buf: *[fp_chunk_size]u8,
    out_fps: *[fp_per_chunk]value.Fp128,
) StoreError!void {
    assert(chunk_idx < num_chunks);
    assert(expect_n > 0);
    assert(expect_n <= fp_per_chunk);
    const payload = try read_verified_chunk_payload(
        io,
        file,
        chunk_idx,
        num_chunks,
        @as(usize, expect_n) * 16,
        raw_buf,
    );
    decode_fp_payload(payload, out_fps[0..expect_n]);
}

pub fn verify_eof_at(
    io: std.Io,
    file: std.Io.File,
    off: u64,
    expected_chunks: u32,
) StoreError!void {
    assert(off >= fmt.file_header_len);
    assert(expected_chunks <= std.math.maxInt(u32) - 1);
    var eof_ch: [fmt.chunk_header_len]u8 = undefined;
    const got = file.readPositionalAll(io, &eof_ch, off) catch return error.IoError;
    if (got < fmt.chunk_header_len) return error.TruncatedStream;
    const len = std.mem.readInt(u32, eof_ch[0..4], .little);
    const idx = std.mem.readInt(u32, eof_ch[4..8], .little);
    const want = std.mem.readInt(u64, eof_ch[8..16], .little);
    if (len != 0 or idx != expected_chunks or want != fmt.eof_checksum(expected_chunks)) {
        return error.CorruptChunk;
    }
    var extra: [1]u8 = undefined;
    const tail = file.readPositionalAll(io, &extra, off + fmt.chunk_header_len) catch
        return error.IoError;
    if (tail != 0) return error.CorruptChunk;
}

pub fn open_verified_file(
    io: std.Io,
    path: []const u8,
    expected_kind: fmt.FileKind,
) StoreError!std.Io.File {
    assert(path.len > 0);
    assert(@backingInt(expected_kind) >= 1);
    var file = std.Io.Dir.cwd().openFile(io, path, .{}) catch return error.IoError;
    var hdr: [fmt.file_header_len]u8 = undefined;
    const got = file.readPositionalAll(io, &hdr, 0) catch {
        file.close(io);
        return error.IoError;
    };
    if (got < fmt.file_header_len) {
        file.close(io);
        return error.TruncatedStream;
    }
    fmt.parse_file_header(&hdr, expected_kind) catch |err| {
        file.close(io);
        return err;
    };
    return file;
}

pub fn verify_run_eof(
    io: std.Io,
    file: std.Io.File,
    per_chunk: usize,
    rec_bytes: usize,
    count: u64,
    num_chunks: u32,
) StoreError!void {
    assert(count > 0);
    assert(num_chunks > 0);
    const last_idx = num_chunks - 1;
    const last_n = chunk_item_count(per_chunk, count, last_idx, num_chunks);
    const eof_off: u64 = fmt.file_header_len +
        @as(u64, last_idx) * fp_chunk_size +
        fmt.chunk_header_len +
        @as(u64, last_n) * rec_bytes;
    try verify_eof_at(io, file, eof_off, num_chunks);
}

pub fn open_verified_run_file(
    io: std.Io,
    path: []const u8,
    expected_kind: fmt.FileKind,
    per_chunk: usize,
    rec_bytes: usize,
    count: u64,
    num_chunks: u32,
    already_eof_verified: bool,
) StoreError!std.Io.File {
    assert(path.len > 0);
    assert(count > 0);
    var file = try open_verified_file(io, path, expected_kind);
    if (!already_eof_verified) {
        verify_run_eof(io, file, per_chunk, rec_bytes, count, num_chunks) catch |err| {
            file.close(io);
            return err;
        };
    }
    return file;
}

pub fn sync_file_at(
    gpa: std.mem.Allocator,
    io: std.Io,
    dir_path: []const u8,
    file_name: []const u8,
) StoreError!void {
    assert(dir_path.len > 0);
    assert(file_name.len > 0);
    const full = try io_mod.join_path(gpa, dir_path, file_name);
    defer gpa.free(full);
    var file = std.Io.Dir.cwd().openFile(io, full, .{}) catch return error.IoError;
    defer file.close(io);
    file.sync(io) catch return error.IoError;
}

/// 64 KiB read-ahead sequential reader used by LSM run merges and manifest verification.
pub const BufferedFileReader = struct {
    io: std.Io,
    file: std.Io.File,
    buf: *[fmt.chunk_size]u8,
    buf_pos: usize = 0,
    buf_len: usize = 0,
    file_off: u64 = 0,
    owned_file: bool = true,
    open: bool = false,

    pub fn init_open(
        gpa: std.mem.Allocator,
        io: std.Io,
        path: []const u8,
        expected_kind: fmt.FileKind,
    ) StoreError!BufferedFileReader {
        assert(path.len > 0);
        assert(@backingInt(expected_kind) >= 1);
        var file = std.Io.Dir.cwd().openFile(io, path, .{}) catch return error.IoError;
        errdefer file.close(io);
        const buf = try gpa.create([fmt.chunk_size]u8);
        errdefer gpa.destroy(buf);
        const got = file.readPositionalAll(io, buf, 0) catch return error.IoError;
        if (got < fmt.file_header_len) return error.TruncatedStream;
        try fmt.parse_file_header(buf[0..fmt.file_header_len], expected_kind);
        return .{
            .io = io,
            .file = file,
            .buf = buf,
            .buf_pos = fmt.file_header_len,
            .buf_len = got,
            .file_off = got,
            .owned_file = true,
            .open = true,
        };
    }

    pub fn init_borrowed(
        gpa: std.mem.Allocator,
        io: std.Io,
        file: std.Io.File,
    ) StoreError!BufferedFileReader {
        const buf = try gpa.create([fmt.chunk_size]u8);
        assert(buf.len == fmt.chunk_size);
        assert(fmt.file_header_len == 16);
        return .{
            .io = io,
            .file = file,
            .buf = buf,
            .file_off = fmt.file_header_len,
            .owned_file = false,
            .open = true,
        };
    }

    pub fn take_file(self: *BufferedFileReader) ?std.Io.File {
        assert(self.buf_pos <= self.buf_len);
        assert(self.buf_len <= fmt.chunk_size);
        if (!self.open or !self.owned_file) return null;
        self.owned_file = false;
        self.open = false;
        return self.file;
    }

    pub fn deinit(self: *BufferedFileReader, gpa: std.mem.Allocator) void {
        assert(self.buf_pos <= self.buf_len);
        if (self.open and self.owned_file) {
            self.file.close(self.io);
        }
        self.open = false;
        gpa.destroy(self.buf);
        assert(!self.open);
    }

    pub fn read_exact(self: *BufferedFileReader, dst: []u8) StoreError!usize {
        assert(self.open);
        assert(self.buf_pos <= self.buf_len);
        var filled: usize = 0;
        while (filled < dst.len) {
            const avail = self.buf_len - self.buf_pos;
            if (avail > 0) {
                const take = @min(avail, dst.len - filled);
                @memcpy(dst[filled..][0..take], self.buf[self.buf_pos..][0..take]);
                self.buf_pos += take;
                filled += take;
                continue;
            }
            const got = self.file.readPositionalAll(self.io, self.buf, self.file_off) catch
                return error.IoError;
            if (got == 0) break;
            self.buf_pos = 0;
            self.buf_len = got;
            self.file_off += got;
        }
        return filled;
    }

    pub fn at_eof(self: *BufferedFileReader) StoreError!bool {
        assert(self.open);
        assert(self.buf_pos <= self.buf_len);
        if (self.buf_pos < self.buf_len) return false;
        var extra: [1]u8 = undefined;
        const got = self.file.readPositionalAll(self.io, &extra, self.file_off) catch
            return error.IoError;
        return got == 0;
    }
};

/// 64 KiB write-coalescing sequential writer used by LSM run creation.
pub const BufferedFileWriter = struct {
    io: std.Io,
    file: std.Io.File,
    buf: *[fmt.chunk_size]u8,
    buf_len: usize = 0,
    file_off: u64 = 0,
    open: bool = false,

    pub fn init(
        gpa: std.mem.Allocator,
        io: std.Io,
        path: []const u8,
        kind: fmt.FileKind,
        read_back: bool,
    ) StoreError!BufferedFileWriter {
        assert(path.len > 0);
        assert(@backingInt(kind) >= 1);
        const buf = try gpa.create([fmt.chunk_size]u8);
        errdefer gpa.destroy(buf);
        const file = std.Io.Dir.cwd().createFile(
            io,
            path,
            .{ .read = read_back, .truncate = true },
        ) catch return error.IoError;
        const hdr = fmt.format_file_header(kind);
        @memcpy(buf[0..fmt.file_header_len], &hdr);
        return .{
            .io = io,
            .file = file,
            .buf = buf,
            .buf_len = fmt.file_header_len,
            .open = true,
        };
    }

    pub fn write_bytes(self: *BufferedFileWriter, data: []const u8) StoreError!void {
        assert(self.open);
        assert(data.len <= fmt.chunk_size);
        if (self.buf_len + data.len > fmt.chunk_size) try self.flush();
        @memcpy(self.buf[self.buf_len..][0..data.len], data);
        self.buf_len += data.len;
    }

    pub fn flush(self: *BufferedFileWriter) StoreError!void {
        assert(self.open);
        assert(self.buf_len <= fmt.chunk_size);
        if (self.buf_len == 0) return;
        self.file.writePositionalAll(self.io, self.buf[0..self.buf_len], self.file_off) catch
            return error.IoError;
        self.file_off += self.buf_len;
        self.buf_len = 0;
    }

    pub fn take_file(self: *BufferedFileWriter) std.Io.File {
        assert(self.open);
        assert(self.buf_len == 0);
        self.open = false;
        return self.file;
    }

    pub fn close(self: *BufferedFileWriter) void {
        assert(self.buf_len <= fmt.chunk_size);
        if (self.open) {
            self.file.close(self.io);
            self.open = false;
        }
        assert(!self.open);
    }

    pub fn deinit(self: *BufferedFileWriter, gpa: std.mem.Allocator) void {
        assert(self.buf_len <= fmt.chunk_size);
        self.close();
        gpa.destroy(self.buf);
        assert(!self.open);
    }
};

pub fn stream_copy_atomic(
    gpa: std.mem.Allocator,
    io: std.Io,
    src_dir: []const u8,
    dst_dir: []const u8,
    file_name: []const u8,
    buf: []u8,
) StoreError!void {
    assert(src_dir.len > 0);
    assert(dst_dir.len > 0);
    assert(buf.len >= 4096);
    const cwd = std.Io.Dir.cwd();
    mem_util.ensure_dir_path(io, dst_dir) catch return error.IoError;
    const src_path = try io_mod.join_path(gpa, src_dir, file_name);
    defer gpa.free(src_path);
    const dst_path = try io_mod.join_path(gpa, dst_dir, file_name);
    defer gpa.free(dst_path);
    const tmp_path = try std.fmt.allocPrint(gpa, "{s}.tmp", .{dst_path});
    defer gpa.free(tmp_path);
    var src = cwd.openFile(io, src_path, .{}) catch return error.IoError;
    defer src.close(io);
    var dst = cwd.createFile(io, tmp_path, .{ .truncate = true }) catch return error.IoError;
    var dst_open = true;
    errdefer if (dst_open) dst.close(io);
    var off: u64 = 0;
    while (true) {
        const n = src.readPositionalAll(io, buf, off) catch return error.IoError;
        if (n == 0) break;
        dst.writePositionalAll(io, buf[0..n], off) catch return error.IoError;
        off += n;
    }
    dst.sync(io) catch return error.IoError;
    dst.close(io);
    dst_open = false;
    std.Io.Dir.rename(cwd, tmp_path, cwd, dst_path, io) catch return error.IoError;
}
