const std = @import("std");
const assert = std.debug.assert;
const disk_store_format = @import("disk_store_format.zig");
const disk_store_io = @import("disk_store_io.zig");
const mem_util = @import("mem_util.zig");
const value = @import("value.zig");

const FileKind = disk_store_format.FileKind;
const StoreError = disk_store_format.StoreError;
const chunk_checksum = disk_store_format.chunk_checksum;
const chunk_header_len = disk_store_format.chunk_header_len;
const eof_checksum = disk_store_format.eof_checksum;
const file_header_len = disk_store_format.file_header_len;
const fp_chunk_size = disk_store_format.fp_chunk_size;
const fp_num_partitions = disk_store_format.fp_num_partitions;
const fp_per_chunk = disk_store_format.fp_per_chunk;
const parse_file_header = disk_store_format.parse_file_header;
const join_path = disk_store_io.join_path;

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
    assert(fp_num_partitions == 64);
    if (fp_spill_threshold > 0) {
        const min_slots = @max(@as(u64, 64), (@as(u64, fp_spill_threshold) * 4 + 2) / 3);
        const cap = std.math.ceilPowerOfTwo(u64, min_slots) catch (@as(u64, 1) << 26);
        return .{
            .hot_cap = cap,
            .hot_limit = fp_spill_threshold,
            .bloom_words_per_part = 64,
            .cache_slots = 4,
        };
    }
    const budget_bytes: u64 = @as(u64, fp_mem_mib) * 1024 * 1024;
    const hot_budget = budget_bytes / 2;
    var hot_cap: u64 = 1024;
    while (hot_cap < (@as(u64, 1) << 27) and hot_cap * 2 * 29 <= hot_budget) : (hot_cap *= 2) {}
    const hot_limit: u32 = @intCast((hot_cap / 4) * 3);
    const bloom_quarter = @max(@as(u64, 32 * 1024), budget_bytes / 4);
    const bloom_total = @min(@as(u64, 64 * 1024 * 1024), bloom_quarter);
    const per_part_cap = bloom_total / fp_num_partitions;
    var bloom_bytes: usize = 512;
    while (bloom_bytes * 2 <= per_part_cap) : (bloom_bytes *= 2) {}
    var cache_slots: usize = 4;
    while (cache_slots < 4096 and @as(u64, cache_slots * 2) * fp_chunk_size <= budget_bytes / 8) {
        cache_slots *= 2;
    }
    return .{
        .hot_cap = hot_cap,
        .hot_limit = hot_limit,
        .bloom_words_per_part = bloom_bytes / 8,
        .cache_slots = cache_slots,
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

pub fn run_chunk_count(count: u64, chunk_idx: u32, num_chunks: u32) u16 {
    assert(count > 0);
    assert(chunk_idx < num_chunks);
    if (chunk_idx + 1 < num_chunks) return @intCast(fp_per_chunk);
    const full = @as(u64, chunk_idx) * fp_per_chunk;
    assert(count > full);
    assert(count - full <= fp_per_chunk);
    return @intCast(count - full);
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
    const off: u64 = file_header_len + @as(u64, chunk_idx) * fp_chunk_size;
    const expect_bytes: usize = @as(usize, expect_n) * 16;
    const read_bytes = chunk_header_len + expect_bytes;
    const got = file.readPositionalAll(io, raw_buf[0..read_bytes], off) catch return error.IoError;
    if (got < chunk_header_len) return error.TruncatedStream;
    const len = std.mem.readInt(u32, raw_buf[0..4], .little);
    const idx = std.mem.readInt(u32, raw_buf[4..8], .little);
    const want = std.mem.readInt(u64, raw_buf[8..16], .little);
    if (idx != chunk_idx or len != expect_bytes) return error.CorruptChunk;
    if (got < read_bytes) return error.TruncatedStream;
    const payload = raw_buf[chunk_header_len..read_bytes];
    if (chunk_checksum(chunk_idx, payload) != want) return error.CorruptChunk;
    if (chunk_idx + 1 == num_chunks) {
        try verify_eof_at(io, file, off + read_bytes, num_chunks);
    }
    decode_fp_payload(payload, out_fps[0..expect_n]);
}

pub fn verify_eof_at(
    io: std.Io,
    file: std.Io.File,
    off: u64,
    expected_chunks: u32,
) StoreError!void {
    assert(off >= file_header_len);
    assert(expected_chunks <= std.math.maxInt(u32) - 1);
    var eof_ch: [chunk_header_len]u8 = undefined;
    const got = file.readPositionalAll(io, &eof_ch, off) catch return error.IoError;
    if (got < chunk_header_len) return error.TruncatedStream;
    const len = std.mem.readInt(u32, eof_ch[0..4], .little);
    const idx = std.mem.readInt(u32, eof_ch[4..8], .little);
    const want = std.mem.readInt(u64, eof_ch[8..16], .little);
    if (len != 0 or idx != expected_chunks or want != eof_checksum(expected_chunks)) {
        return error.CorruptChunk;
    }
    var extra: [1]u8 = undefined;
    const tail = file.readPositionalAll(io, &extra, off + chunk_header_len) catch
        return error.IoError;
    if (tail != 0) return error.CorruptChunk;
}

pub fn open_verified_file(
    io: std.Io,
    path: []const u8,
    expected_kind: FileKind,
) StoreError!std.Io.File {
    assert(path.len > 0);
    assert(@backingInt(expected_kind) >= 1);
    var file = std.Io.Dir.cwd().openFile(io, path, .{}) catch return error.IoError;
    var hdr: [file_header_len]u8 = undefined;
    const got = file.readPositionalAll(io, &hdr, 0) catch {
        file.close(io);
        return error.IoError;
    };
    if (got < file_header_len) {
        file.close(io);
        return error.TruncatedStream;
    }
    parse_file_header(&hdr, expected_kind) catch |err| {
        file.close(io);
        return err;
    };
    return file;
}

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
    const src_path = try join_path(gpa, src_dir, file_name);
    defer gpa.free(src_path);
    const dst_path = try join_path(gpa, dst_dir, file_name);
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
