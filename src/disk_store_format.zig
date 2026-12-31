const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;

pub const is_wasm = builtin.target.os.tag == .freestanding;

pub const file_magic: [8]u8 = "TGRD0001".*;
pub const file_header_len: usize = 16;
pub const chunk_size: usize = 65536;
pub const chunk_header_len: usize = 16;
pub const chunk_payload_max: usize = chunk_size - chunk_header_len;
pub const chunk_seed: u64 = 0x5447_5244_3030_3031;
pub const max_codec_depth: usize = 1024;
pub const max_codec_items: usize = 1 << 22;
pub const max_file_bytes: usize = 512 * 1024 * 1024;

pub const FileKind = enum(u32) {
    checkpoint = 1,
    frontier_level = 2,
    fp_partition = 3,
    fp_manifest = 4,
    trace_log = 5,
    row_store = 6,
    fp_id_partition = 7,
};

pub const fp_num_partitions: usize = 64;
pub const fp_max_levels: usize = 12;
pub const fp_chunk_size: usize = 4096;
pub const fp_chunk_payload_max: usize = fp_chunk_size - chunk_header_len;
pub const fp_per_chunk: usize = fp_chunk_payload_max / 16;
pub const trace_rec_bytes: usize = 12;
pub const trace_per_chunk: usize = chunk_payload_max / trace_rec_bytes;
pub const fp_manifest_version: u32 = 2;
pub const invalid_chunk_idx: u32 = std.math.maxInt(u32);

comptime {
    assert(chunk_payload_max == 65520);
    assert(fp_chunk_payload_max == 4080);
    assert(fp_per_chunk * 16 == fp_chunk_payload_max);
    assert(trace_per_chunk * trace_rec_bytes == chunk_payload_max);
    assert(std.math.isPowerOfTwo(fp_num_partitions));
    assert(fp_max_levels <= 15);
}

pub const StoreError = error{
    OutOfMemory,
    CorruptChunk,
    BadMagic,
    TruncatedStream,
    CorruptData,
    SignatureMismatch,
    Unsupported,
    IoError,
};

// ==================================================================== Little-endian helpers

pub fn put_u8(gpa: std.mem.Allocator, out: *std.ArrayList(u8), v: u8) error{OutOfMemory}!void {
    assert(out.items.len < std.math.maxInt(usize));
    assert(@sizeOf(u8) == 1);
    try out.append(gpa, v);
}

pub fn put_u32(gpa: std.mem.Allocator, out: *std.ArrayList(u8), v: u32) error{OutOfMemory}!void {
    assert(@sizeOf(u32) == 4);
    var buf: [4]u8 = undefined;
    std.mem.writeInt(u32, &buf, v, .little);
    try out.appendSlice(gpa, &buf);
    assert(out.items.len >= 4);
}

pub fn put_i32(gpa: std.mem.Allocator, out: *std.ArrayList(u8), v: i32) error{OutOfMemory}!void {
    assert(@sizeOf(i32) == 4);
    try put_u32(gpa, out, @bitCast(v));
    assert(out.items.len >= 4);
}

pub fn put_u64(gpa: std.mem.Allocator, out: *std.ArrayList(u8), v: u64) error{OutOfMemory}!void {
    assert(@sizeOf(u64) == 8);
    var buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &buf, v, .little);
    try out.appendSlice(gpa, &buf);
    assert(out.items.len >= 8);
}

pub fn put_i64(gpa: std.mem.Allocator, out: *std.ArrayList(u8), v: i64) error{OutOfMemory}!void {
    assert(@sizeOf(i64) == 8);
    try put_u64(gpa, out, @bitCast(v));
    assert(out.items.len >= 8);
}

pub fn put_bytes(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    bytes: []const u8,
) error{OutOfMemory}!void {
    assert(bytes.len <= std.math.maxInt(u32));
    const before = out.items.len;
    try put_u32(gpa, out, @intCast(bytes.len));
    try out.appendSlice(gpa, bytes);
    assert(out.items.len == before + 4 + bytes.len);
}

pub const Cursor = struct {
    data: []const u8,
    pos: usize = 0,

    pub fn take(self: *Cursor, n: usize) StoreError![]const u8 {
        assert(self.pos <= self.data.len);
        if (n > self.data.len - self.pos) return error.CorruptData;
        const sl = self.data[self.pos .. self.pos + n];
        self.pos += n;
        assert(self.pos <= self.data.len);
        return sl;
    }

    pub fn read_u8(self: *Cursor) StoreError!u8 {
        assert(self.pos <= self.data.len);
        const sl = try self.take(1);
        assert(sl.len == 1);
        return sl[0];
    }

    pub fn read_u32(self: *Cursor) StoreError!u32 {
        assert(self.pos <= self.data.len);
        const sl = try self.take(4);
        assert(sl.len == 4);
        return std.mem.readInt(u32, sl[0..4], .little);
    }

    pub fn read_i32(self: *Cursor) StoreError!i32 {
        assert(self.pos <= self.data.len);
        const u = try self.read_u32();
        assert(@sizeOf(i32) == 4);
        return @bitCast(u);
    }

    pub fn read_u64(self: *Cursor) StoreError!u64 {
        assert(self.pos <= self.data.len);
        const sl = try self.take(8);
        assert(sl.len == 8);
        return std.mem.readInt(u64, sl[0..8], .little);
    }

    pub fn read_i64(self: *Cursor) StoreError!i64 {
        assert(self.pos <= self.data.len);
        const u = try self.read_u64();
        assert(@sizeOf(i64) == 8);
        return @bitCast(u);
    }

    pub fn read_bytes(self: *Cursor) StoreError![]const u8 {
        assert(self.pos <= self.data.len);
        const len = try self.read_u32();
        if (len > max_file_bytes) return error.CorruptData;
        return self.take(len);
    }
};

// ==================================================================== 64 KiB checksummed chunks

pub fn eof_checksum(total_chunks: u32) u64 {
    assert(chunk_seed != 0);
    var buf: [12]u8 = undefined;
    @memcpy(buf[0..8], "TGRD_EOF");
    std.mem.writeInt(u32, buf[8..12], total_chunks, .little);
    const h = std.hash.Wyhash.hash(chunk_seed, &buf);
    assert(buf[0] == 'T');
    return h;
}

pub fn chunk_checksum(chunk_index: u32, payload: []const u8) u64 {
    assert(payload.len <= chunk_payload_max);
    var hasher = std.hash.Wyhash.init(chunk_seed);
    var idx_le: [4]u8 = undefined;
    std.mem.writeInt(u32, &idx_le, chunk_index, .little);
    hasher.update(&idx_le);
    hasher.update(payload);
    const h = hasher.final();
    assert(idx_le.len == 4);
    return h;
}

pub fn format_file_header(kind: FileKind) [file_header_len]u8 {
    assert(@backingInt(kind) >= 1);
    var hdr: [file_header_len]u8 = undefined;
    @memcpy(hdr[0..8], &file_magic);
    std.mem.writeInt(u32, hdr[8..12], @backingInt(kind), .little);
    std.mem.writeInt(u32, hdr[12..16], 0, .little);
    assert(std.mem.eql(u8, hdr[0..8], &file_magic));
    return hdr;
}

pub fn parse_file_header(bytes: []const u8, expected_kind: FileKind) StoreError!void {
    assert(@backingInt(expected_kind) >= 1);
    if (bytes.len < file_header_len) return error.TruncatedStream;
    if (!std.mem.eql(u8, bytes[0..8], &file_magic)) return error.BadMagic;
    const kind = std.mem.readInt(u32, bytes[8..12], .little);
    const flags = std.mem.readInt(u32, bytes[12..16], .little);
    if (kind != @backingInt(expected_kind) or flags != 0) return error.BadMagic;
    assert(kind == @backingInt(expected_kind));
}

pub fn format_chunk_header(payload_len: u32, chunk_index: u32, checksum: u64) [chunk_header_len]u8 {
    assert(payload_len <= chunk_payload_max);
    var hdr: [chunk_header_len]u8 = undefined;
    std.mem.writeInt(u32, hdr[0..4], payload_len, .little);
    std.mem.writeInt(u32, hdr[4..8], chunk_index, .little);
    std.mem.writeInt(u64, hdr[8..16], checksum, .little);
    assert(std.mem.readInt(u32, hdr[0..4], .little) == payload_len);
    return hdr;
}

/// Frames `payload` into `TGRD0001` 64 KiB checksummed chunks plus verified EOF chunk.
pub fn encode_chunks(
    gpa: std.mem.Allocator,
    kind: FileKind,
    payload: []const u8,
    out: *std.ArrayList(u8),
) error{OutOfMemory}!void {
    assert(@backingInt(kind) >= 1);
    assert(out.items.len == 0);
    const hdr = format_file_header(kind);
    try out.appendSlice(gpa, &hdr);
    var off: usize = 0;
    var idx: u32 = 0;
    while (off < payload.len) : (idx += 1) {
        const take_n = @min(chunk_payload_max, payload.len - off);
        const slice = payload[off .. off + take_n];
        const ch = format_chunk_header(@intCast(take_n), idx, chunk_checksum(idx, slice));
        try out.appendSlice(gpa, &ch);
        try out.appendSlice(gpa, slice);
        off += take_n;
    }
    const eof = format_chunk_header(0, idx, eof_checksum(idx));
    try out.appendSlice(gpa, &eof);
    assert(out.items.len >= file_header_len + chunk_header_len);
}

/// Verifies every 64 KiB chunk checksum and EOF marker, appending raw bytes to `out`.
pub fn decode_chunks(
    gpa: std.mem.Allocator,
    kind: FileKind,
    framed: []const u8,
    out: *std.ArrayList(u8),
) StoreError!void {
    assert(@backingInt(kind) >= 1);
    try parse_file_header(framed, kind);
    var pos: usize = file_header_len;
    var expected_idx: u32 = 0;
    while (true) {
        if (framed.len - pos < chunk_header_len) return error.TruncatedStream;
        const ch = framed[pos .. pos + chunk_header_len];
        pos += chunk_header_len;
        const len = std.mem.readInt(u32, ch[0..4], .little);
        const idx = std.mem.readInt(u32, ch[4..8], .little);
        const want = std.mem.readInt(u64, ch[8..16], .little);
        if (idx != expected_idx or len > chunk_payload_max) return error.CorruptChunk;
        if (len == 0) {
            if (want != eof_checksum(expected_idx)) return error.CorruptChunk;
            if (pos != framed.len) return error.CorruptChunk;
            assert(pos == framed.len);
            return;
        }
        if (framed.len - pos < len) return error.TruncatedStream;
        const slice = framed[pos .. pos + len];
        pos += len;
        if (chunk_checksum(idx, slice) != want) return error.CorruptChunk;
        try out.appendSlice(gpa, slice);
        expected_idx += 1;
    }
}
