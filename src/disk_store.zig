//! Pure-TigerStyle checksummed 64 KiB disk store, iterative TLA+ value codec,
//! disk-backed BFS frontier streaming (`-store`), and atomic checkpoint/recovery
//! (`-checkpoint` / `-recover`).
//!
//! Zero external dependencies. Zero recursion (bounded explicit stacks only).
//! Filesystem I/O is cleanly gated out on `wasm32-freestanding` (0 host imports),
//! while the chunk framing and value codec remain usable and testable everywhere.
const std = @import("std");
const builtin = @import("builtin");
const assert = std.debug.assert;
const value = @import("value.zig");
const intern = @import("intern.zig");

const ValuePool = value.ValuePool;
const ValueId = value.ValueId;
const none = value.none;

pub const is_wasm = builtin.os.tag == .freestanding;

pub const file_magic: [8]u8 = "TGRD0001".*;
pub const file_header_len: usize = 16;
pub const chunk_size: usize = 65536;
pub const chunk_header_len: usize = 16;
pub const chunk_payload_max: usize = chunk_size - chunk_header_len;
const chunk_seed: u64 = 0x5447_5244_3030_3031;
const max_codec_depth: usize = 1024;
const max_codec_items: usize = 1 << 22;
const max_file_bytes: usize = 512 * 1024 * 1024;

pub const FileKind = enum(u32) {
    checkpoint = 1,
    frontier_level = 2,
    fp_partition = 3,
    fp_manifest = 4,
    trace_log = 5,
};

pub const fp_num_partitions: usize = 64;
pub const fp_max_levels: usize = 12;
pub const fp_chunk_size: usize = 4096;
pub const fp_chunk_payload_max: usize = fp_chunk_size - chunk_header_len;
pub const fp_per_chunk: usize = fp_chunk_payload_max / 16;
pub const trace_rec_bytes: usize = 12;
pub const trace_per_chunk: usize = chunk_payload_max / trace_rec_bytes;
const fp_manifest_version: u32 = 2;
const invalid_chunk_idx: u32 = std.math.maxInt(u32);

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

fn eof_checksum(total_chunks: u32) u64 {
    assert(chunk_seed != 0);
    var buf: [12]u8 = undefined;
    @memcpy(buf[0..8], "TGRD_EOF");
    std.mem.writeInt(u32, buf[8..12], total_chunks, .little);
    const h = std.hash.Wyhash.hash(chunk_seed, &buf);
    assert(buf[0] == 'T');
    return h;
}

fn chunk_checksum(chunk_index: u32, payload: []const u8) u64 {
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

fn format_file_header(kind: FileKind) [file_header_len]u8 {
    assert(@intFromEnum(kind) >= 1);
    var hdr: [file_header_len]u8 = undefined;
    @memcpy(hdr[0..8], &file_magic);
    std.mem.writeInt(u32, hdr[8..12], @intFromEnum(kind), .little);
    std.mem.writeInt(u32, hdr[12..16], 0, .little);
    assert(std.mem.eql(u8, hdr[0..8], &file_magic));
    return hdr;
}

fn parse_file_header(bytes: []const u8, expected_kind: FileKind) StoreError!void {
    assert(@intFromEnum(expected_kind) >= 1);
    if (bytes.len < file_header_len) return error.TruncatedStream;
    if (!std.mem.eql(u8, bytes[0..8], &file_magic)) return error.BadMagic;
    const kind = std.mem.readInt(u32, bytes[8..12], .little);
    const flags = std.mem.readInt(u32, bytes[12..16], .little);
    if (kind != @intFromEnum(expected_kind) or flags != 0) return error.BadMagic;
    assert(kind == @intFromEnum(expected_kind));
}

fn format_chunk_header(payload_len: u32, chunk_index: u32, checksum: u64) [chunk_header_len]u8 {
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
    assert(@intFromEnum(kind) >= 1);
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
    assert(@intFromEnum(kind) >= 1);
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

// ==================================================================== Iterative Value Codec

const ValTag = enum(u8) {
    int_v = 1,
    bool_v = 2,
    str_v = 3,
    model_v = 4,
    tuple = 5,
    record = 6,
    fcn = 7,
    set_enum = 8,
    interval = 9,
    subset = 10,
    fcn_set = 11,
    rec_set = 12,
    cross = 13,
    seq_set = 14,
    k_subset = 15,
    inf_nat = 16,
    inf_int = 17,
    inf_real = 18,
    inf_string = 19,
    any_set = 20,
    cup = 21,
    cap = 22,
    diff = 23,
    union_set = 24,
};

const EncWork = struct {
    id: ValueId,
    depth: u16,
};

/// Encodes one TLA+ value iteratively (zero recursion) into `out`.
pub fn encode_value(
    gpa: std.mem.Allocator,
    pool: *const ValuePool,
    root: ValueId,
    out: *std.ArrayList(u8),
) StoreError!void {
    assert(pool.consistent());
    assert(root != none);
    var stack: std.ArrayList(EncWork) = .empty;
    defer stack.deinit(gpa);
    try stack.append(gpa, .{ .id = root, .depth = 0 });
    while (stack.pop()) |w| {
        if (w.depth >= max_codec_depth) return error.CorruptData;
        try encode_one(gpa, pool, w, &stack, out);
    }
    assert(stack.items.len == 0);
}

fn push_enc_kids_rev(
    gpa: std.mem.Allocator,
    pool: *const ValuePool,
    id: ValueId,
    start: u32,
    end: u32,
    depth: u16,
    stack: *std.ArrayList(EncWork),
) error{OutOfMemory}!void {
    assert(start <= end);
    assert(depth < max_codec_depth);
    var k = end;
    while (k > start) {
        k -= 1;
        try stack.append(gpa, .{ .id = pool.kid(id, k), .depth = depth + 1 });
    }
}

fn encode_one(
    gpa: std.mem.Allocator,
    pool: *const ValuePool,
    w: EncWork,
    stack: *std.ArrayList(EncWork),
    out: *std.ArrayList(u8),
) StoreError!void {
    assert(w.id != none);
    const e = pool.get(w.id);
    switch (e.tag) {
        .int_v => {
            try put_u8(gpa, out, @intFromEnum(ValTag.int_v));
            try put_i64(gpa, out, e.i);
        },
        .bool_v => {
            try put_u8(gpa, out, @intFromEnum(ValTag.bool_v));
            try put_u8(gpa, out, @intFromBool(e.i != 0));
        },
        .str_v => {
            try put_u8(gpa, out, @intFromEnum(ValTag.str_v));
            try put_bytes(gpa, out, pool.strings.get(e.a));
        },
        .model_v => {
            try put_u8(gpa, out, @intFromEnum(ValTag.model_v));
            try put_u8(gpa, out, @intFromBool(e.b != 0));
            try put_bytes(gpa, out, pool.strings.get(e.a));
        },
        .interval => {
            try put_u8(gpa, out, @intFromEnum(ValTag.interval));
            try put_i64(gpa, out, e.i);
            try put_i64(gpa, out, pool.interval_hi(w.id));
        },
        .inf_nat => try put_u8(gpa, out, @intFromEnum(ValTag.inf_nat)),
        .inf_int => try put_u8(gpa, out, @intFromEnum(ValTag.inf_int)),
        .inf_real => try put_u8(gpa, out, @intFromEnum(ValTag.inf_real)),
        .inf_string => try put_u8(gpa, out, @intFromEnum(ValTag.inf_string)),
        .any_set => try put_u8(gpa, out, @intFromEnum(ValTag.any_set)),
        else => try encode_compound(gpa, pool, w, e, stack, out),
    }
}

fn encode_compound(
    gpa: std.mem.Allocator,
    pool: *const ValuePool,
    w: EncWork,
    e: value.Entry,
    stack: *std.ArrayList(EncWork),
    out: *std.ArrayList(u8),
) StoreError!void {
    assert(w.depth < max_codec_depth);
    const d = w.depth;
    switch (e.tag) {
        .tuple, .cross, .union_set => {
            const vt: ValTag = switch (e.tag) {
                .tuple => .tuple,
                .cross => .cross,
                else => .union_set,
            };
            try put_u8(gpa, out, @intFromEnum(vt));
            try put_u32(gpa, out, e.n);
            try push_enc_kids_rev(gpa, pool, w.id, 0, e.n, d, stack);
        },
        .set_enum => {
            try put_u8(gpa, out, @intFromEnum(ValTag.set_enum));
            try put_u8(gpa, out, @intFromBool(e.b != 0));
            try put_u32(gpa, out, e.n);
            try push_enc_kids_rev(gpa, pool, w.id, 0, e.n, d, stack);
        },
        .record, .rec_set => {
            const vt: ValTag = if (e.tag == .record) .record else .rec_set;
            try put_u8(gpa, out, @intFromEnum(vt));
            try put_u32(gpa, out, e.n);
            var k: u32 = 0;
            while (k < e.n) : (k += 1) {
                try put_bytes(gpa, out, pool.strings.get(pool.kid(w.id, k)));
            }
            try push_enc_kids_rev(gpa, pool, w.id, e.n, e.n * 2, d, stack);
        },
        .fcn => {
            try put_u8(gpa, out, @intFromEnum(ValTag.fcn));
            try put_u32(gpa, out, e.n);
            try push_enc_kids_rev(gpa, pool, w.id, 0, e.n * 2, d, stack);
        },
        .subset, .seq_set => {
            const vt: ValTag = if (e.tag == .subset) .subset else .seq_set;
            try put_u8(gpa, out, @intFromEnum(vt));
            try stack.append(gpa, .{ .id = e.a, .depth = d + 1 });
        },
        .k_subset => {
            try put_u8(gpa, out, @intFromEnum(ValTag.k_subset));
            try put_u32(gpa, out, e.b);
            try stack.append(gpa, .{ .id = e.a, .depth = d + 1 });
        },
        .fcn_set, .cup, .cap, .diff => {
            const vt: ValTag = switch (e.tag) {
                .fcn_set => .fcn_set,
                .cup => .cup,
                .cap => .cap,
                else => .diff,
            };
            try put_u8(gpa, out, @intFromEnum(vt));
            try stack.append(gpa, .{ .id = e.b, .depth = d + 1 });
            try stack.append(gpa, .{ .id = e.a, .depth = d + 1 });
        },
        else => return error.Unsupported,
    }
    assert(out.items.len > 0);
}

const DecFrame = struct {
    tag: ValTag,
    flag: u32 = 0,
    need: u32 = 0,
    val_base: usize = 0,
    name_base: usize = 0,
};

/// Decodes one TLA+ value iteratively (zero recursion) from `cur` into `pool` scratch.
pub fn decode_value(
    gpa: std.mem.Allocator,
    pool: *ValuePool,
    cur: *Cursor,
) StoreError!ValueId {
    assert(pool.consistent());
    assert(cur.pos <= cur.data.len);
    var frames: std.ArrayList(DecFrame) = .empty;
    defer frames.deinit(gpa);
    var vals: std.ArrayList(ValueId) = .empty;
    defer vals.deinit(gpa);
    var names: std.ArrayList(intern.StrId) = .empty;
    defer names.deinit(gpa);
    try decode_push_next(gpa, pool, cur, &frames, &vals, &names);
    while (frames.items.len > 0) {
        const top = frames.items[frames.items.len - 1];
        const have = vals.items.len - top.val_base;
        if (have < top.need) {
            try decode_push_next(gpa, pool, cur, &frames, &vals, &names);
            continue;
        }
        assert(have == top.need);
        const built = try finish_dec_frame(
            pool,
            top,
            vals.items[top.val_base..],
            names.items[top.name_base..],
        );
        vals.shrinkRetainingCapacity(top.val_base);
        names.shrinkRetainingCapacity(top.name_base);
        _ = frames.pop();
        try vals.append(gpa, built);
    }
    if (vals.items.len != 1) return error.CorruptData;
    assert(vals.items[0] != none);
    return vals.items[0];
}

fn intern_str(pool: *ValuePool, text: []const u8) StoreError!intern.StrId {
    assert(pool.consistent());
    assert(text.len <= std.math.maxInt(u32));
    if (pool.strings.lookup(text)) |sid| return sid;
    if (pool.strings.read_only) return error.CorruptData;
    return pool.strings.intern(pool.gpa, text) catch return error.OutOfMemory;
}

fn decode_push_next(
    gpa: std.mem.Allocator,
    pool: *ValuePool,
    cur: *Cursor,
    frames: *std.ArrayList(DecFrame),
    vals: *std.ArrayList(ValueId),
    names: *std.ArrayList(intern.StrId),
) StoreError!void {
    if (frames.items.len >= max_codec_depth) return error.CorruptData;
    const raw_tag = try cur.read_u8();
    const tag = std.enums.fromInt(ValTag, raw_tag) orelse return error.CorruptData;
    switch (tag) {
        .int_v => {
            const v = pool.mk_int(try cur.read_i64()) catch return error.OutOfMemory;
            try vals.append(gpa, v);
        },
        .bool_v => {
            const b = try cur.read_u8();
            if (b > 1) return error.CorruptData;
            try vals.append(gpa, pool.mk_bool(b != 0));
        },
        .str_v => {
            const txt = try cur.read_bytes();
            const v = pool.mk_str_text(txt) catch return error.OutOfMemory;
            try vals.append(gpa, v);
        },
        .model_v => {
            const typed = try cur.read_u8();
            if (typed > 1) return error.CorruptData;
            const txt = try cur.read_bytes();
            const sid = try intern_str(pool, txt);
            const v = pool.mk_model(sid) catch return error.OutOfMemory;
            try vals.append(gpa, v);
        },
        .interval => {
            const lo = try cur.read_i64();
            const hi = try cur.read_i64();
            const v = pool.mk_interval(lo, hi) catch return error.OutOfMemory;
            try vals.append(gpa, v);
        },
        .inf_nat => try vals.append(gpa, pool.inf_ids[0]),
        .inf_int => try vals.append(gpa, pool.inf_ids[1]),
        .inf_real => try vals.append(gpa, pool.inf_ids[2]),
        .inf_string => try vals.append(gpa, pool.inf_ids[3]),
        .any_set => try vals.append(gpa, pool.inf_ids[4]),
        else => try decode_push_compound(gpa, pool, cur, tag, frames, vals, names),
    }
    assert(frames.items.len <= max_codec_depth);
}

fn decode_push_compound(
    gpa: std.mem.Allocator,
    pool: *ValuePool,
    cur: *Cursor,
    tag: ValTag,
    frames: *std.ArrayList(DecFrame),
    vals: *std.ArrayList(ValueId),
    names: *std.ArrayList(intern.StrId),
) StoreError!void {
    assert(frames.items.len < max_codec_depth);
    var fr: DecFrame = .{
        .tag = tag,
        .val_base = vals.items.len,
        .name_base = names.items.len,
    };
    switch (tag) {
        .tuple, .cross, .union_set => {
            const n = try cur.read_u32();
            if (n > max_codec_items) return error.CorruptData;
            fr.need = n;
        },
        .set_enum => {
            const raw = try cur.read_u8();
            if (raw > 1) return error.CorruptData;
            const n = try cur.read_u32();
            if (n > max_codec_items) return error.CorruptData;
            fr.flag = raw;
            fr.need = n;
        },
        .record, .rec_set => {
            const n = try cur.read_u32();
            if (n > max_codec_items) return error.CorruptData;
            var k: u32 = 0;
            while (k < n) : (k += 1) {
                const nm = try cur.read_bytes();
                const sid = try intern_str(pool, nm);
                try names.append(gpa, sid);
            }
            fr.need = n;
        },
        .fcn => {
            const n = try cur.read_u32();
            if (n > max_codec_items / 2) return error.CorruptData;
            fr.need = n * 2;
        },
        .subset, .seq_set => fr.need = 1,
        .k_subset => {
            fr.flag = try cur.read_u32();
            fr.need = 1;
        },
        .fcn_set, .cup, .cap, .diff => fr.need = 2,
        else => unreachable,
    }
    try frames.append(gpa, fr);
    assert(frames.items.len > 0);
}

fn finish_dec_frame(
    pool: *ValuePool,
    fr: DecFrame,
    kids: []const ValueId,
    fnames: []const intern.StrId,
) StoreError!ValueId {
    assert(kids.len == fr.need);
    const res: value.Error!ValueId = switch (fr.tag) {
        .tuple => pool.mk_tuple(kids),
        .record => pool.mk_record(fnames, kids),
        .fcn => blk: {
            const n = kids.len / 2;
            break :blk pool.mk_fcn_pairs(kids[0..n], kids[n..]);
        },
        .set_enum => if (fr.flag != 0) pool.mk_set_raw(kids) else pool.mk_set_filtered(kids),
        .subset => pool.mk_subset(kids[0]),
        .seq_set => pool.mk_seq_set(kids[0]),
        .k_subset => pool.mk_k_subset(fr.flag, kids[0]),
        .fcn_set => pool.mk_fcn_set(kids[0], kids[1]),
        .rec_set => pool.mk_rec_set(fnames, kids),
        .cross => pool.mk_cross(kids),
        .cup => pool.mk_binary_set(.cup, kids[0], kids[1]),
        .cap => pool.mk_binary_set(.cap, kids[0], kids[1]),
        .diff => pool.mk_binary_set(.diff, kids[0], kids[1]),
        .union_set => pool.mk_union_set(kids),
        else => unreachable,
    };
    const v = res catch |err| return if (err == error.OutOfMemory)
        error.OutOfMemory
    else
        error.CorruptData;
    assert(v != none);
    return v;
}

pub fn encode_row(
    gpa: std.mem.Allocator,
    pool: *const ValuePool,
    row: []const ValueId,
    out: *std.ArrayList(u8),
) StoreError!void {
    assert(pool.consistent());
    assert(row.len <= std.math.maxInt(u16));
    for (row) |v| try encode_value(gpa, pool, v, out);
}

pub fn decode_row(
    gpa: std.mem.Allocator,
    pool: *ValuePool,
    cur: *Cursor,
    n_vars: u32,
    out: []ValueId,
) StoreError!void {
    assert(pool.consistent());
    assert(out.len == n_vars);
    for (out) |*slot| slot.* = try decode_value(gpa, pool, cur);
}

// ==================================================================== Atomic File & Streaming I/O

fn join_path(gpa: std.mem.Allocator, dir: []const u8, name: []const u8) error{OutOfMemory}![]u8 {
    assert(dir.len > 0 and name.len > 0);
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
    assert(dir_path.len > 0 and file_name.len > 0);
    if (comptime is_wasm) return error.Unsupported;
    const io = io_opt orelse return error.Unsupported;
    const cwd = std.Io.Dir.cwd();
    cwd.createDirPath(io, dir_path) catch return error.IoError;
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
    assert(dir_path.len > 0 and file_name.len > 0);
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
        cwd.createDirPath(io, dir_path) catch return error.IoError;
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
        return .{
            .io = io,
            .file = file,
            .file_off = file_header_len,
            .open = true,
        };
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

    fn flush_chunk(self: *DiskLevelWriter, slice: []const u8) StoreError!void {
        assert(self.open);
        assert(slice.len > 0 and slice.len <= chunk_payload_max);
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

    fn pull_chunk(self: *DiskLevelReader, gpa: std.mem.Allocator) StoreError!bool {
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

fn fp_less_ctx(_: void, a: value.Fp128, b: value.Fp128) bool {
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

fn bloom_bits(fp: value.Fp128, mask: u64) [3]usize {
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

fn bloom_set(words: []u64, fp: value.Fp128, mask: u64) void {
    assert(words.len > 0);
    assert(mask + 1 == words.len * 64);
    for (bloom_bits(fp, mask)) |bit| {
        words[bit >> 6] |= @as(u64, 1) << @as(u6, @truncate(bit));
    }
}

fn bloom_test(words: []const u64, fp: value.Fp128, mask: u64) bool {
    assert(words.len > 0);
    assert(mask + 1 == words.len * 64);
    for (bloom_bits(fp, mask)) |bit| {
        if ((words[bit >> 6] & (@as(u64, 1) << @as(u6, @truncate(bit)))) == 0) return false;
    }
    return true;
}

fn bsearch_chunk_min(mins: []const value.Fp128, fp: value.Fp128) u32 {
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

fn bsearch_fp_slice(fps: []const value.Fp128, fp: value.Fp128) bool {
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

fn decode_fp_payload(raw: []const u8, out: []value.Fp128) void {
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

fn encode_fp_at(raw: []u8, slot: usize, fp: value.Fp128) void {
    assert(slot < fp_per_chunk);
    assert((slot + 1) * 16 <= raw.len);
    const off = slot * 16;
    std.mem.writeInt(u64, raw[off..][0..8], fp.lo, .little);
    std.mem.writeInt(u64, raw[off + 8 ..][0..8], fp.hi, .little);
}

fn run_chunk_count(count: u64, chunk_idx: u32, num_chunks: u32) u16 {
    assert(count > 0);
    assert(chunk_idx < num_chunks);
    if (chunk_idx + 1 < num_chunks) return @intCast(fp_per_chunk);
    const full = @as(u64, chunk_idx) * fp_per_chunk;
    assert(count > full and count - full <= fp_per_chunk);
    return @intCast(count - full);
}

fn read_verified_fp_chunk(
    io: std.Io,
    file: std.Io.File,
    chunk_idx: u32,
    num_chunks: u32,
    expect_n: u16,
    raw_buf: *[fp_chunk_size]u8,
    out_fps: *[fp_per_chunk]value.Fp128,
) StoreError!void {
    assert(chunk_idx < num_chunks);
    assert(expect_n > 0 and expect_n <= fp_per_chunk);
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

fn verify_eof_at(io: std.Io, file: std.Io.File, off: u64, expected_chunks: u32) StoreError!void {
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

fn open_verified_file(
    io: std.Io,
    path: []const u8,
    expected_kind: FileKind,
) StoreError!std.Io.File {
    assert(path.len > 0);
    assert(@intFromEnum(expected_kind) >= 1);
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

fn stream_copy_atomic(
    gpa: std.mem.Allocator,
    io: std.Io,
    src_dir: []const u8,
    dst_dir: []const u8,
    file_name: []const u8,
    buf: []u8,
) StoreError!void {
    assert(src_dir.len > 0 and dst_dir.len > 0);
    assert(buf.len >= 4096);
    const cwd = std.Io.Dir.cwd();
    cwd.createDirPath(io, dst_dir) catch return error.IoError;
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

pub const FpRunMeta = struct {
    gen: u64 = 0,
    count: u64 = 0,
    min_fp: value.Fp128 = .zero,
    max_fp: value.Fp128 = .zero,
    chunk_mins: std.ArrayList(value.Fp128) = .empty,

    fn deinit(self: *FpRunMeta, gpa: std.mem.Allocator) void {
        assert(self.count == 0 or self.chunk_mins.items.len > 0);
        assert(self.gen > 0 or self.count == 0);
        self.chunk_mins.deinit(gpa);
        self.* = .{};
    }

    fn num_chunks(self: *const FpRunMeta) u32 {
        assert(self.count > 0);
        assert(self.chunk_mins.items.len > 0);
        return @intCast(self.chunk_mins.items.len);
    }
};

const FpRunWriter = struct {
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

    fn init(
        gpa: std.mem.Allocator,
        io: std.Io,
        dir_path: []const u8,
        part: u8,
        gen: u64,
    ) StoreError!FpRunWriter {
        assert(dir_path.len > 0);
        assert(part < fp_num_partitions and gen > 0);
        const cwd = std.Io.Dir.cwd();
        cwd.createDirPath(io, dir_path) catch return error.IoError;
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

    fn deinit(self: *FpRunWriter, gpa: std.mem.Allocator) void {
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

    fn flush_chunk(self: *FpRunWriter) StoreError!void {
        assert(self.open);
        assert(self.buf_count > 0 and self.buf_count <= fp_per_chunk);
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

    fn finish(self: *FpRunWriter, gen: u64) StoreError!FpRunMeta {
        assert(self.open and self.count > 0);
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

const FpRunReader = struct {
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

    fn init(
        gpa: std.mem.Allocator,
        io: std.Io,
        dir_path: []const u8,
        part: u8,
        gen: u64,
    ) StoreError!FpRunReader {
        assert(dir_path.len > 0);
        assert(part < fp_num_partitions and gen > 0);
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

    fn deinit(self: *FpRunReader, gpa: std.mem.Allocator) void {
        assert(self.pos <= self.len);
        if (self.open) {
            self.file.close(self.io);
            self.open = false;
        }
        gpa.destroy(self.raw_buf);
        gpa.destroy(self.fps_buf);
        assert(!self.open);
    }

    fn pull_chunk(self: *FpRunReader) StoreError!bool {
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

    fn peek(self: *const FpRunReader) ?value.Fp128 {
        assert(self.pos <= self.len);
        assert(self.len <= fp_per_chunk);
        if (self.pos >= self.len) return null;
        return self.fps_buf[self.pos];
    }

    fn advance(self: *FpRunReader) StoreError!void {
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

fn batch_query_lt(_: void, a: BatchQuery, b: BatchQuery) bool {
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

const FpCacheSlot = struct {
    valid: bool = false,
    part: u8 = 0,
    gen: u64 = 0,
    chunk_idx: u32 = 0,
    count: u16 = 0,
    fps: [fp_per_chunk]value.Fp128 = undefined,
};

const FpPartition = struct {
    runs: [fp_max_levels]FpRunMeta = @splat(.{}),
    active_mask: u16 = 0,
    count: u64 = 0,
    bloom: []u64 = &.{},
};

const ObsoleteRun = struct { part: u8, gen: u64 };

/// Partitioned (64-bucket) binary-carry LSM disk fingerprint store using checksummed 64 KiB
/// `TGRD0001` chunks, fixed-RAM per-partition Bloom filters, and bounded verified chunk cache.
pub const DiskFpStore = struct {
    io: std.Io,
    dir_path: []u8,
    budget: FpBudget,
    parts: [fp_num_partitions]FpPartition = @splat(.{}),
    next_gen: u64 = 1,
    on_disk_count: u64 = 0,
    spill_count: u64 = 0,
    bloom_bit_mask: u64 = 0,
    cache: []FpCacheSlot = &.{},
    cache_mask: usize = 0,
    pinned_gens: std.AutoHashMapUnmanaged(u64, u8) = .empty,
    scratch: LookupScratch,

    pub fn init(
        gpa: std.mem.Allocator,
        io_opt: ?std.Io,
        dir_path: []const u8,
        budget: FpBudget,
    ) StoreError!DiskFpStore {
        assert(dir_path.len > 0);
        assert(std.math.isPowerOfTwo(budget.bloom_words_per_part));
        if (comptime is_wasm) return error.Unsupported;
        const io = io_opt orelse return error.Unsupported;
        std.Io.Dir.cwd().createDirPath(io, dir_path) catch return error.IoError;
        const owned_dir = try gpa.dupe(u8, dir_path);
        errdefer gpa.free(owned_dir);
        const cache = try gpa.alloc(FpCacheSlot, budget.cache_slots);
        errdefer gpa.free(cache);
        for (cache) |*sl| sl.valid = false;
        var scratch = try LookupScratch.init(gpa);
        errdefer scratch.deinit(gpa);
        var store: DiskFpStore = .{
            .io = io,
            .dir_path = owned_dir,
            .budget = budget,
            .bloom_bit_mask = @as(u64, budget.bloom_words_per_part) * 64 - 1,
            .cache = cache,
            .cache_mask = budget.cache_slots - 1,
            .scratch = scratch,
        };
        var alloc_i: usize = 0;
        errdefer for (store.parts[0..alloc_i]) |*p| gpa.free(p.bloom);
        while (alloc_i < fp_num_partitions) : (alloc_i += 1) {
            const b = try gpa.alloc(u64, budget.bloom_words_per_part);
            @memset(b, 0);
            store.parts[alloc_i].bloom = b;
        }
        return store;
    }

    pub fn deinit(self: *DiskFpStore, gpa: std.mem.Allocator) void {
        assert(self.dir_path.len > 0);
        assert(self.cache.len == self.cache_mask + 1);
        if (comptime !is_wasm) {
            self.delete_file_name(gpa, "fp_manifest.tgrd");
            for (&self.parts, 0..) |*p, pi| {
                for (&p.runs) |*r| {
                    if (r.count > 0 and !self.pinned_gens.contains(r.gen)) {
                        var nb: [32]u8 = undefined;
                        self.delete_file_name(gpa, fp_run_filename(&nb, @intCast(pi), r.gen));
                    }
                    r.deinit(gpa);
                }
                if (p.bloom.len > 0) gpa.free(p.bloom);
            }
        }
        self.pinned_gens.deinit(gpa);
        self.scratch.deinit(gpa);
        gpa.free(self.cache);
        gpa.free(self.dir_path);
        self.* = undefined;
    }

    fn delete_file_name(self: *const DiskFpStore, gpa: std.mem.Allocator, name: []const u8) void {
        assert(name.len > 0);
        assert(self.dir_path.len > 0);
        if (comptime is_wasm) return;
        const full = join_path(gpa, self.dir_path, name) catch return;
        defer gpa.free(full);
        std.Io.Dir.cwd().deleteFile(self.io, full) catch {};
    }

    pub fn clear_cache(self: *DiskFpStore) void {
        assert(self.cache.len == self.cache_mask + 1);
        assert(self.cache.len > 0);
        for (self.cache) |*sl| sl.valid = false;
    }

    pub fn bloom_may_contain(self: *const DiskFpStore, fp: value.Fp128) bool {
        assert(self.bloom_bit_mask > 0);
        if (self.on_disk_count == 0) return false;
        const p = fp_partition(fp);
        if (self.parts[p].active_mask == 0) return false;
        return bloom_test(self.parts[p].bloom, fp, self.bloom_bit_mask);
    }

    fn cache_index(self: *const DiskFpStore, part: u8, gen: u64, cidx: u32) usize {
        assert(self.cache.len == self.cache_mask + 1);
        assert(part < fp_num_partitions);
        const key = (@as(u64, part) << 56) ^ (gen *% 0x9E37_79B9_7F4A_7C15) ^ cidx;
        return @intCast(key & self.cache_mask);
    }

    fn load_chunk_cached(
        self: *DiskFpStore,
        gpa: std.mem.Allocator,
        part: u8,
        run: *const FpRunMeta,
        cidx: u32,
    ) StoreError!*const FpCacheSlot {
        assert(part < fp_num_partitions and run.count > 0);
        const si = self.cache_index(part, run.gen, cidx);
        const sl = &self.cache[si];
        if (sl.valid and sl.part == part and sl.gen == run.gen and sl.chunk_idx == cidx) {
            return sl;
        }
        var nb: [32]u8 = undefined;
        const full = try join_path(gpa, self.dir_path, fp_run_filename(&nb, part, run.gen));
        defer gpa.free(full);
        var file = try open_verified_file(self.io, full, .fp_partition);
        defer file.close(self.io);
        const n_chunks = run.num_chunks();
        const expect_n = run_chunk_count(run.count, cidx, n_chunks);
        sl.valid = false;
        try read_verified_fp_chunk(
            self.io,
            file,
            cidx,
            n_chunks,
            expect_n,
            self.scratch.raw,
            &sl.fps,
        );
        sl.part = part;
        sl.gen = run.gen;
        sl.chunk_idx = cidx;
        sl.count = expect_n;
        sl.valid = true;
        return sl;
    }

    /// Single-key lookup with Bloom + range + chunk-index pruning and verified chunk cache.
    pub fn contains(self: *DiskFpStore, gpa: std.mem.Allocator, fp: value.Fp128) StoreError!bool {
        assert(self.dir_path.len > 0);
        if (comptime is_wasm) return error.Unsupported;
        if (!self.bloom_may_contain(fp)) return false;
        const p = fp_partition(fp);
        const part = &self.parts[p];
        var mask = part.active_mask;
        assert(mask != 0);
        while (mask != 0) {
            const lvl: usize = @intCast(@ctz(mask));
            mask &= mask - 1;
            const run = &part.runs[lvl];
            if (fp_lt(fp, run.min_fp) or fp_lt(run.max_fp, fp)) continue;
            const cidx = bsearch_chunk_min(run.chunk_mins.items, fp);
            const sl = try self.load_chunk_cached(gpa, p, run, cidx);
            if (bsearch_fp_slice(sl.fps[0..sl.count], fp)) return true;
        }
        return false;
    }

    /// Read-only thread-safe batch probe for one partition (`sorted_queries` sorted by `fp_lt`).
    pub fn lookup_partition_queries(
        self: *const DiskFpStore,
        gpa: std.mem.Allocator,
        part_id: u8,
        sorted_queries: []const BatchQuery,
        hits: []bool,
        scratch: *LookupScratch,
    ) StoreError!void {
        assert(part_id < fp_num_partitions);
        if (comptime is_wasm) return error.Unsupported;
        if (sorted_queries.len == 0) return;
        const part = &self.parts[part_id];
        var mask = part.active_mask;
        if (mask == 0) return;
        const q_min = sorted_queries[0].fp;
        const q_max = sorted_queries[sorted_queries.len - 1].fp;
        assert(!fp_lt(q_max, q_min));
        while (mask != 0) {
            const lvl: usize = @intCast(@ctz(mask));
            mask &= mask - 1;
            const run = &part.runs[lvl];
            if (fp_lt(q_max, run.min_fp) or fp_lt(run.max_fp, q_min)) continue;
            try self.probe_run_sorted(gpa, part_id, run, sorted_queries, hits, scratch);
        }
    }

    fn probe_run_sorted(
        self: *const DiskFpStore,
        gpa: std.mem.Allocator,
        part_id: u8,
        run: *const FpRunMeta,
        sorted_queries: []const BatchQuery,
        hits: []bool,
        scratch: *LookupScratch,
    ) StoreError!void {
        assert(run.count > 0 and sorted_queries.len > 0);
        var nb: [32]u8 = undefined;
        const full = try join_path(gpa, self.dir_path, fp_run_filename(&nb, part_id, run.gen));
        defer gpa.free(full);
        var file = try open_verified_file(self.io, full, .fp_partition);
        defer file.close(self.io);
        const n_chunks = run.num_chunks();
        var loaded_chunk: u32 = invalid_chunk_idx;
        var loaded_cnt: u16 = 0;
        for (sorted_queries) |q| {
            assert(q.out_idx < hits.len);
            if (hits[q.out_idx]) continue;
            if (fp_lt(q.fp, run.min_fp)) continue;
            if (fp_lt(run.max_fp, q.fp)) break;
            const cidx = bsearch_chunk_min(run.chunk_mins.items, q.fp);
            if (cidx != loaded_chunk) {
                loaded_cnt = run_chunk_count(run.count, cidx, n_chunks);
                try read_verified_fp_chunk(
                    self.io,
                    file,
                    cidx,
                    n_chunks,
                    loaded_cnt,
                    scratch.raw,
                    scratch.fps,
                );
                loaded_chunk = cidx;
            }
            if (bsearch_fp_slice(scratch.fps[0..loaded_cnt], q.fp)) hits[q.out_idx] = true;
        }
    }

    /// Single-threaded batched lookup across all partitions (sorts queries iteratively).
    pub fn lookup_batch(
        self: *DiskFpStore,
        gpa: std.mem.Allocator,
        queries: []BatchQuery,
        hits: []bool,
    ) StoreError!void {
        assert(hits.len >= queries.len);
        if (comptime is_wasm) return error.Unsupported;
        if (queries.len == 0 or self.on_disk_count == 0) return;
        std.sort.heap(BatchQuery, queries, {}, batch_query_lt);
        var i: usize = 0;
        while (i < queries.len) {
            const p = fp_partition(queries[i].fp);
            var end = i + 1;
            while (end < queries.len and fp_partition(queries[end].fp) == p) : (end += 1) {}
            try self.lookup_partition_queries(gpa, p, queries[i..end], hits, &self.scratch);
            i = end;
        }
        assert(i == queries.len);
    }

    /// Radix-partitions, sorts, and streaming-merge-compacts `incoming` into checksummed runs.
    pub fn spill_unsorted(
        self: *DiskFpStore,
        gpa: std.mem.Allocator,
        incoming: []const value.Fp128,
    ) StoreError!void {
        assert(self.dir_path.len > 0);
        if (comptime is_wasm) return error.Unsupported;
        if (incoming.len == 0) return;
        var counts: [fp_num_partitions]u32 = @splat(0);
        for (incoming) |fp| counts[fp_partition(fp)] += 1;
        var starts: [fp_num_partitions + 1]usize = undefined;
        starts[0] = 0;
        for (0..fp_num_partitions) |p| starts[p + 1] = starts[p] + counts[p];
        assert(starts[fp_num_partitions] == incoming.len);
        const bucketed = try gpa.alloc(value.Fp128, incoming.len);
        defer gpa.free(bucketed);
        var cursors: [fp_num_partitions]usize = starts[0..fp_num_partitions].*;
        for (incoming) |fp| {
            const p = fp_partition(fp);
            bucketed[cursors[p]] = fp;
            cursors[p] += 1;
        }
        var obsolete: std.ArrayList(ObsoleteRun) = .empty;
        defer obsolete.deinit(gpa);
        for (0..fp_num_partitions) |p| {
            const slice = bucketed[starts[p]..starts[p + 1]];
            if (slice.len == 0) continue;
            std.sort.heap(value.Fp128, slice, {}, fp_less_ctx);
            try self.merge_partition(gpa, @intCast(p), slice, &obsolete);
        }
        try self.write_manifest_file(gpa, self.dir_path, "fp_manifest.tgrd");
        self.cleanup_obsolete(gpa, obsolete.items);
        self.spill_count += 1;
    }

    fn merge_partition(
        self: *DiskFpStore,
        gpa: std.mem.Allocator,
        part_id: u8,
        sorted_in: []const value.Fp128,
        obsolete: *std.ArrayList(ObsoleteRun),
    ) StoreError!void {
        assert(part_id < fp_num_partitions and sorted_in.len > 0);
        const part = &self.parts[part_id];
        for (sorted_in) |fp| bloom_set(part.bloom, fp, self.bloom_bit_mask);
        var target: usize = 0;
        while (target + 1 < fp_max_levels and
            (part.active_mask & (@as(u16, 1) << @intCast(target))) != 0) : (target += 1)
        {}
        const merge_limit: usize = if ((part.active_mask & (@as(u16, 1) << @intCast(target))) != 0)
            target + 1
        else
            target;
        var readers: [fp_max_levels]FpRunReader = undefined;
        var reader_count: usize = 0;
        defer for (readers[0..reader_count]) |*rd| rd.deinit(gpa);
        var merged_levels: [fp_max_levels]u8 = undefined;
        for (0..merge_limit) |lvl| {
            if ((part.active_mask & (@as(u16, 1) << @intCast(lvl))) == 0) continue;
            readers[reader_count] = try FpRunReader.init(
                gpa,
                self.io,
                self.dir_path,
                part_id,
                part.runs[lvl].gen,
            );
            merged_levels[reader_count] = @intCast(lvl);
            reader_count += 1;
        }
        const new_gen = self.next_gen;
        self.next_gen += 1;
        var writer = try FpRunWriter.init(gpa, self.io, self.dir_path, part_id, new_gen);
        defer writer.deinit(gpa);
        try kway_merge_runs(gpa, sorted_in, readers[0..reader_count], &writer);
        const new_meta = try writer.finish(new_gen);
        for (merged_levels[0..reader_count]) |lvl| {
            const old = &part.runs[lvl];
            try obsolete.append(gpa, .{ .part = part_id, .gen = old.gen });
            part.count -= old.count;
            self.on_disk_count -= old.count;
            part.active_mask &= ~(@as(u16, 1) << @intCast(lvl));
            old.deinit(gpa);
        }
        assert(part.runs[target].count == 0);
        part.runs[target] = new_meta;
        part.active_mask |= @as(u16, 1) << @intCast(target);
        part.count += new_meta.count;
        self.on_disk_count += new_meta.count;
    }

    fn cleanup_obsolete(
        self: *DiskFpStore,
        gpa: std.mem.Allocator,
        obsolete: []const ObsoleteRun,
    ) void {
        assert(self.cache.len == self.cache_mask + 1);
        assert(self.dir_path.len > 0);
        for (obsolete) |ob| {
            for (self.cache) |*sl| {
                if (sl.valid and sl.part == ob.part and sl.gen == ob.gen) sl.valid = false;
            }
            if (!self.pinned_gens.contains(ob.gen)) {
                var nb: [32]u8 = undefined;
                self.delete_file_name(gpa, fp_run_filename(&nb, ob.part, ob.gen));
            }
        }
    }

    fn write_manifest_file(
        self: *const DiskFpStore,
        gpa: std.mem.Allocator,
        dir_path: []const u8,
        file_name: []const u8,
    ) StoreError!void {
        assert(dir_path.len > 0 and file_name.len > 0);
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(gpa);
        var run_count: u32 = 0;
        for (self.parts) |p| run_count += @popCount(p.active_mask);
        try put_u32(gpa, &out, fp_manifest_version);
        try put_u32(gpa, &out, fp_num_partitions);
        try put_u32(gpa, &out, fp_max_levels);
        try put_u64(gpa, &out, self.next_gen);
        try put_u64(gpa, &out, self.on_disk_count);
        try put_u32(gpa, &out, run_count);
        for (self.parts, 0..) |p, pi| {
            var mask = p.active_mask;
            while (mask != 0) {
                const lvl: usize = @intCast(@ctz(mask));
                mask &= mask - 1;
                const r = p.runs[lvl];
                try put_u8(gpa, &out, @intCast(pi));
                try put_u8(gpa, &out, @intCast(lvl));
                try put_u64(gpa, &out, r.gen);
                try put_u64(gpa, &out, r.count);
                try put_u64(gpa, &out, r.min_fp.lo);
                try put_u64(gpa, &out, r.min_fp.hi);
                try put_u64(gpa, &out, r.max_fp.lo);
                try put_u64(gpa, &out, r.max_fp.hi);
            }
        }
        try write_atomic_file(gpa, self.io, dir_path, file_name, .fp_manifest, out.items);
    }

    /// Saves atomic `ckpt_fp_manifest.tgrd` and pins or copies active run files into `ckpt_dir`.
    pub fn save_checkpoint(
        self: *DiskFpStore,
        gpa: std.mem.Allocator,
        ckpt_dir: []const u8,
    ) StoreError!void {
        assert(ckpt_dir.len > 0);
        if (comptime is_wasm) return error.Unsupported;
        const same_dir = std.mem.eql(u8, ckpt_dir, self.dir_path);
        if (same_dir) {
            try self.repin_active_runs(gpa);
        } else {
            for (self.parts, 0..) |p, pi| {
                var mask = p.active_mask;
                while (mask != 0) {
                    const lvl: usize = @intCast(@ctz(mask));
                    mask &= mask - 1;
                    var nb: [32]u8 = undefined;
                    const fname = fp_run_filename(&nb, @intCast(pi), p.runs[lvl].gen);
                    try stream_copy_atomic(
                        gpa,
                        self.io,
                        self.dir_path,
                        ckpt_dir,
                        fname,
                        self.scratch.raw,
                    );
                }
            }
        }
        try self.write_manifest_file(gpa, ckpt_dir, "ckpt_fp_manifest.tgrd");
    }

    fn repin_active_runs(self: *DiskFpStore, gpa: std.mem.Allocator) StoreError!void {
        assert(self.dir_path.len > 0);
        var next_pins: std.AutoHashMapUnmanaged(u64, u8) = .empty;
        errdefer next_pins.deinit(gpa);
        for (self.parts, 0..) |p, pi| {
            var mask = p.active_mask;
            while (mask != 0) {
                const lvl: usize = @intCast(@ctz(mask));
                mask &= mask - 1;
                try next_pins.put(gpa, p.runs[lvl].gen, @intCast(pi));
            }
        }
        var old_it = self.pinned_gens.iterator();
        while (old_it.next()) |ent| {
            const old_gen = ent.key_ptr.*;
            if (next_pins.contains(old_gen)) continue;
            var nb: [32]u8 = undefined;
            self.delete_file_name(gpa, fp_run_filename(&nb, ent.value_ptr.*, old_gen));
        }
        self.pinned_gens.deinit(gpa);
        self.pinned_gens = next_pins;
        assert(self.pinned_gens.count() <= fp_num_partitions * fp_max_levels);
    }

    /// Loads & checksum-verifies manifest + every chunk of every referenced partition run file.
    pub fn open_from_manifest(
        gpa: std.mem.Allocator,
        io_opt: ?std.Io,
        manifest_dir: []const u8,
        manifest_name: []const u8,
        work_dir: []const u8,
        budget: FpBudget,
        pin_loaded: bool,
    ) StoreError!DiskFpStore {
        assert(manifest_dir.len > 0 and manifest_name.len > 0);
        if (comptime is_wasm) return error.Unsupported;
        const io = io_opt orelse return error.Unsupported;
        const payload = try read_verified_file(gpa, io, manifest_dir, manifest_name, .fp_manifest);
        defer gpa.free(payload);
        var cur: Cursor = .{ .data = payload };
        const ver = try cur.read_u32();
        const n_parts = try cur.read_u32();
        const n_lvls = try cur.read_u32();
        if (ver != fp_manifest_version or n_parts != fp_num_partitions or n_lvls != fp_max_levels) {
            return error.CorruptData;
        }
        const next_gen = try cur.read_u64();
        const want_total = try cur.read_u64();
        const run_count = try cur.read_u32();
        if (run_count > fp_num_partitions * fp_max_levels) return error.CorruptData;
        var store = try DiskFpStore.init(gpa, io, work_dir, budget);
        errdefer store.deinit(gpa);
        store.next_gen = @max(next_gen, 1);
        const same_dir = std.mem.eql(u8, manifest_dir, work_dir);
        try store.load_manifest_runs(gpa, &cur, run_count, manifest_dir, same_dir, pin_loaded);
        if (cur.pos != payload.len or store.on_disk_count != want_total) return error.CorruptData;
        return store;
    }

    fn load_manifest_runs(
        self: *DiskFpStore,
        gpa: std.mem.Allocator,
        cur: *Cursor,
        run_count: u32,
        manifest_dir: []const u8,
        same_dir: bool,
        pin_loaded: bool,
    ) StoreError!void {
        assert(run_count <= fp_num_partitions * fp_max_levels);
        var i: u32 = 0;
        while (i < run_count) : (i += 1) {
            const p = try cur.read_u8();
            const lvl = try cur.read_u8();
            const gen = try cur.read_u64();
            const cnt = try cur.read_u64();
            const min_fp: value.Fp128 = .{ .lo = try cur.read_u64(), .hi = try cur.read_u64() };
            const max_fp: value.Fp128 = .{ .lo = try cur.read_u64(), .hi = try cur.read_u64() };
            if (p >= fp_num_partitions or lvl >= fp_max_levels or gen == 0 or cnt == 0) {
                return error.CorruptData;
            }
            if ((self.parts[p].active_mask & (@as(u16, 1) << @intCast(lvl))) != 0) {
                return error.CorruptData;
            }
            if (!same_dir) {
                var nb: [32]u8 = undefined;
                const fname = fp_run_filename(&nb, p, gen);
                try stream_copy_atomic(
                    gpa,
                    self.io,
                    manifest_dir,
                    self.dir_path,
                    fname,
                    self.scratch.raw,
                );
            }
            const meta = try self.verify_and_index_run(gpa, p, gen, cnt, min_fp, max_fp);
            self.parts[p].runs[lvl] = meta;
            self.parts[p].active_mask |= @as(u16, 1) << @intCast(lvl);
            self.parts[p].count += cnt;
            self.on_disk_count += cnt;
            if (gen >= self.next_gen) self.next_gen = gen + 1;
            if (pin_loaded) try self.pinned_gens.put(gpa, gen, p);
        }
        assert(i == run_count);
    }

    fn verify_and_index_run(
        self: *DiskFpStore,
        gpa: std.mem.Allocator,
        part_id: u8,
        gen: u64,
        want_count: u64,
        want_min: value.Fp128,
        want_max: value.Fp128,
    ) StoreError!FpRunMeta {
        assert(part_id < fp_num_partitions and want_count > 0);
        var rd = try FpRunReader.init(gpa, self.io, self.dir_path, part_id, gen);
        defer rd.deinit(gpa);
        var mins: std.ArrayList(value.Fp128) = .empty;
        errdefer mins.deinit(gpa);
        var seen: u64 = 0;
        var prev: value.Fp128 = .zero;
        var first: value.Fp128 = .zero;
        var prev_chunk_len: u16 = @intCast(fp_per_chunk);
        const part = &self.parts[part_id];
        while (rd.peek()) |fp| {
            if (fp_partition(fp) != part_id) return error.CorruptData;
            if (seen == 0) {
                first = fp;
            } else if (!fp_lt(prev, fp)) {
                return error.CorruptData;
            }
            if (rd.pos == 0) {
                if (seen > 0 and prev_chunk_len != fp_per_chunk) return error.CorruptChunk;
                prev_chunk_len = rd.len;
                try mins.append(gpa, fp);
            }
            bloom_set(part.bloom, fp, self.bloom_bit_mask);
            prev = fp;
            seen += 1;
            try rd.advance();
        }
        if (seen != want_count or !first.eql(want_min) or !prev.eql(want_max)) {
            return error.CorruptData;
        }
        return .{
            .gen = gen,
            .count = seen,
            .min_fp = first,
            .max_fp = prev,
            .chunk_mins = mins,
        };
    }

    /// Streams & checksum-verifies every active partition file; returns total verified count.
    pub fn verify_all(self: *const DiskFpStore, gpa: std.mem.Allocator) StoreError!u64 {
        assert(self.dir_path.len > 0);
        if (comptime is_wasm) return error.Unsupported;
        var total: u64 = 0;
        for (self.parts, 0..) |p, pi| {
            var mask = p.active_mask;
            while (mask != 0) {
                const lvl: usize = @intCast(@ctz(mask));
                mask &= mask - 1;
                const r = p.runs[lvl];
                var rd = try FpRunReader.init(gpa, self.io, self.dir_path, @intCast(pi), r.gen);
                defer rd.deinit(gpa);
                var n: u64 = 0;
                while (rd.peek() != null) : (n += 1) try rd.advance();
                if (n != r.count) return error.CorruptData;
                total += n;
            }
        }
        assert(total == self.on_disk_count);
        return total;
    }
};

fn kway_merge_runs(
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

// ==================================================================== DiskTraceLog (Bounded Trace)

pub const TraceRec = struct {
    parent: u32,
    ordinal: u32,
    step_act: u16 = 0,
};

fn encode_trace_rec(dst: []u8, rec: TraceRec) void {
    assert(dst.len == trace_rec_bytes);
    assert(trace_rec_bytes == 12);
    std.mem.writeInt(u32, dst[0..4], rec.parent, .little);
    std.mem.writeInt(u32, dst[4..8], rec.ordinal, .little);
    std.mem.writeInt(u16, dst[8..10], rec.step_act, .little);
    std.mem.writeInt(u16, dst[10..12], 0, .little);
}

fn decode_trace_rec(src: []const u8) TraceRec {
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
        assert(dir_path.len > 0 and file_name.len > 0);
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
        assert(self.dir_path.len > 0 and self.file_name.len > 0);
        if (comptime !is_wasm) {
            if (self.file_open) {
                self.file.close(self.io);
                self.file_open = false;
            }
            const full = join_path(gpa, self.dir_path, self.file_name) catch null;
            if (full) |p| {
                defer gpa.free(p);
                std.Io.Dir.cwd().deleteFile(self.io, p) catch {};
            }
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
        cwd.createDirPath(self.io, self.dir_path) catch return error.IoError;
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
        assert(ckpt_dir.len > 0 and ckpt_name.len > 0);
        if (comptime is_wasm) return error.Unsupported;
        const cwd = std.Io.Dir.cwd();
        cwd.createDirPath(self.io, ckpt_dir) catch return error.IoError;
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
        assert(self.file_open and cidx < self.flushed_chunks);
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
        assert(ckpt_dir.len > 0 and work_dir.len > 0);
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
        assert(ckpt_dir.len > 0 and parent_out.items.len == 0);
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

fn read_next_trace_chunk(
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

// ==================================================================== Unit tests

test "disk_store: 64 KiB chunk framing round-trips and detects bit flips & truncation" {
    const testing = std.testing;
    const gpa = testing.allocator;
    // Span > 2 full 64 KiB chunks (~150 KiB).
    const payload = try gpa.alloc(u8, 150_000);
    defer gpa.free(payload);
    for (payload, 0..) |*b, i| b.* = @truncate(i *% 131 +% 7);

    var framed: std.ArrayList(u8) = .empty;
    defer framed.deinit(gpa);
    try encode_chunks(gpa, .checkpoint, payload, &framed);

    var decoded: std.ArrayList(u8) = .empty;
    defer decoded.deinit(gpa);
    try decode_chunks(gpa, .checkpoint, framed.items, &decoded);
    try testing.expectEqualSlices(u8, payload, decoded.items);

    // Wrong kind rejected.
    decoded.clearRetainingCapacity();
    try testing.expectError(
        error.BadMagic,
        decode_chunks(gpa, .frontier_level, framed.items, &decoded),
    );

    // Single-bit flip in chunk 1 payload rejected.
    framed.items[chunk_size + 50] ^= 0x04;
    decoded.clearRetainingCapacity();
    try testing.expectError(
        error.CorruptChunk,
        decode_chunks(gpa, .checkpoint, framed.items, &decoded),
    );
    framed.items[chunk_size + 50] ^= 0x04;

    // Truncated stream rejected.
    decoded.clearRetainingCapacity();
    try testing.expectError(
        error.TruncatedStream,
        decode_chunks(gpa, .checkpoint, framed.items[0 .. framed.items.len - 4], &decoded),
    );
}

test "disk_store: iterative value codec round-trips nested TLA+ values without leaks" {
    const testing = std.testing;
    const gpa = testing.allocator;
    var strings: intern.StringPool = undefined;
    try strings.init_in_place(gpa);
    defer strings.deinit(gpa);
    var pool: ValuePool = undefined;
    try pool.init_in_place(gpa, &strings);
    defer pool.deinit();

    const s_a = try strings.intern(gpa, "alpha");
    const s_b = try strings.intern(gpa, "beta");
    const m1 = try pool.mk_model(try strings.intern(gpa, "p1"));
    const tm1 = try pool.mk_model(try strings.intern(gpa, "T_1"));
    const iv = try pool.mk_interval(-5, 10);
    const sub = try pool.mk_subset(iv);
    const tup = try pool.mk_tuple(&.{
        try pool.mk_int(-42),
        pool.mk_bool(true),
        try pool.mk_str_text("hello-世界"),
        m1,
        tm1,
    });
    const rec = try pool.mk_record(&.{ s_a, s_b }, &.{ tup, sub });
    const fcn = try pool.mk_fcn_pairs(
        &.{ try pool.mk_int(1), try pool.mk_int(2) },
        &.{ rec, try pool.mk_set(&.{ try pool.mk_int(7), try pool.mk_int(3) }) },
    );

    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(gpa);
    try encode_value(gpa, &pool, fcn, &buf);
    var cur: Cursor = .{ .data = buf.items };
    const dec = try decode_value(gpa, &pool, &cur);
    try testing.expectEqual(buf.items.len, cur.pos);
    try testing.expect(try pool.value_eq(fcn, dec));
}

test "disk_store: streaming DiskLevelWriter and DiskLevelReader cross 64 KiB boundary" {
    if (comptime is_wasm) return;
    const testing = std.testing;
    const gpa = testing.allocator;
    var threaded = std.Io.Threaded.init(gpa, .{});
    defer threaded.deinit();
    const io = threaded.io();

    var strings: intern.StringPool = undefined;
    try strings.init_in_place(gpa);
    defer strings.deinit(gpa);
    var pool: ValuePool = undefined;
    try pool.init_in_place(gpa, &strings);
    defer pool.deinit();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer gpa.free(dir);
    var writer = try DiskLevelWriter.init(gpa, io, dir, 3);
    errdefer writer.deinit(gpa);
    const total_rows: u32 = 2500;
    var i: u32 = 0;
    while (i < total_rows) : (i += 1) {
        const s = try std.fmt.allocPrint(gpa, "state-payload-{d:0>6}-abcdefghijklmno", .{i});
        defer gpa.free(s);
        const row = [_]ValueId{
            try pool.mk_int(@intCast(i)),
            try pool.mk_str_text(s),
        };
        try writer.append_row(gpa, &pool, &row);
    }
    try writer.finish();
    try testing.expect(writer.chunk_idx >= 2);
    writer.deinit(gpa);

    var reader = try DiskLevelReader.init(gpa, io, dir, 3);
    defer reader.deinit(gpa);
    var read_n: u32 = 0;
    var out_row: [2]ValueId = undefined;
    while (try reader.next_row(gpa, &pool, 2, &out_row)) : (read_n += 1) {
        try testing.expectEqual(@as(i64, @intCast(read_n)), pool.int_of(out_row[0]));
    }
    try testing.expectEqual(total_rows, read_n);
    delete_level_file(gpa, io, dir, 3);
}

test "disk_store: DiskFpStore spill, LSM merge-compaction, fp == 0, and batch lookup" {
    if (comptime is_wasm) return;
    const testing = std.testing;
    const gpa = testing.allocator;
    var threaded = std.Io.Threaded.init(gpa, .{});
    defer threaded.deinit();
    const io = threaded.io();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer gpa.free(dir);

    const budget = compute_fp_budget(0, 64);
    var store = try DiskFpStore.init(gpa, io, dir, budget);
    defer store.deinit(gpa);

    // Spill 7 rounds (triggers L0, L1, L2 binary-carry merges) including Fp128.zero & duplicates,
    // plus > 4095 entries in partition 0 to span multiple 64 KiB chunks.
    var all: std.ArrayList(value.Fp128) = .empty;
    defer all.deinit(gpa);
    var prng = std.Random.DefaultPrng.init(0x5eed_cafe);
    const rng = prng.random();

    var round: usize = 0;
    while (round < 7) : (round += 1) {
        var batch: std.ArrayList(value.Fp128) = .empty;
        defer batch.deinit(gpa);
        if (round == 0 or round == 3) try batch.append(gpa, .zero);
        var j: usize = 0;
        while (j < 800) : (j += 1) {
            const fp: value.Fp128 = .{
                .lo = rng.int(u64),
                // Half into partition 0 (> 4095 total to cross 64 KiB chunk boundary), half random.
                .hi = if (j < 650) rng.int(u64) & ((@as(u64, 1) << 58) - 1) else rng.int(u64),
            };
            try batch.append(gpa, fp);
            try all.append(gpa, fp);
        }
        // Inject intentional duplicate from earlier round.
        if (all.items.len > 10) try batch.append(gpa, all.items[5]);
        try store.spill_unsorted(gpa, batch.items);
    }

    try testing.expect(store.parts[0].count > fp_per_chunk);
    try testing.expect(try store.contains(gpa, .zero));
    try testing.expectEqual(store.on_disk_count, try store.verify_all(gpa));

    // Verify every spilled fingerprint hits via both point contains and lookup_batch.
    const queries = try gpa.alloc(BatchQuery, all.items.len + 201);
    defer gpa.free(queries);
    const hits = try gpa.alloc(bool, queries.len);
    defer gpa.free(hits);
    @memset(hits, false);
    for (all.items, 0..) |fp, idx| {
        queries[idx] = .{ .fp = fp, .out_idx = @intCast(idx) };
    }
    queries[all.items.len] = .{ .fp = .zero, .out_idx = @intCast(all.items.len) };
    for (0..200) |k| {
        const miss_fp: value.Fp128 = .{ .lo = 0xdead_beef_0000 +% k, .hi = 0xfeed_face_0000 +% k };
        queries[all.items.len + 1 + k] = .{
            .fp = miss_fp,
            .out_idx = @intCast(all.items.len + 1 + k),
        };
    }
    try store.lookup_batch(gpa, queries, hits);
    for (0..all.items.len + 1) |idx| try testing.expect(hits[idx]);
    for (0..200) |k| {
        try testing.expect(!hits[all.items.len + 1 + k]);
        const miss_fp: value.Fp128 = .{ .lo = 0xdead_beef_0000 +% k, .hi = 0xfeed_face_0000 +% k };
        try testing.expect(!try store.contains(gpa, miss_fp));
    }
    store.clear_cache();
    try testing.expect(try store.contains(gpa, all.items[0]));
    try testing.expect(try store.contains(gpa, .zero));
}

test "disk_store: DiskFpStore detects single-bit flip & truncation on partition and manifest" {
    if (comptime is_wasm) return;
    const testing = std.testing;
    const gpa = testing.allocator;
    var threaded = std.Io.Threaded.init(gpa, .{});
    defer threaded.deinit();
    const io = threaded.io();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer gpa.free(dir);

    const budget = compute_fp_budget(0, 32);
    var store = try DiskFpStore.init(gpa, io, dir, budget);
    var batch: [128]value.Fp128 = undefined;
    batch[0] = .zero;
    for (1..batch.len) |i| {
        batch[i] = .{ .lo = @as(u64, i) *% 11400714819323198485, .hi = @as(u64, i) };
    }
    try store.spill_unsorted(gpa, &batch);
    try store.save_checkpoint(gpa, dir);
    const part0_gen = store.parts[0].runs[0].gen;
    store.deinit(gpa);

    // Clean recovery from checkpoint manifest succeeds.
    var rec = try DiskFpStore.open_from_manifest(
        gpa,
        io,
        dir,
        "ckpt_fp_manifest.tgrd",
        dir,
        budget,
        true,
    );
    try testing.expect(try rec.contains(gpa, .zero));
    try testing.expect(try rec.contains(gpa, batch[42]));
    rec.deinit(gpa);

    // Single-bit flip in partition 0 run file -> error.CorruptChunk on open_from_manifest.
    var nb: [32]u8 = undefined;
    const p0_path = try join_path(gpa, dir, fp_run_filename(&nb, 0, part0_gen));
    defer gpa.free(p0_path);
    const p0_orig = try std.Io.Dir.cwd().readFileAlloc(io, p0_path, gpa, .limited(4 << 20));
    defer gpa.free(p0_orig);
    const p0_corrupt = try gpa.dupe(u8, p0_orig);
    defer gpa.free(p0_corrupt);
    p0_corrupt[file_header_len + chunk_header_len + 8] ^= 0x01;
    {
        var f = try std.Io.Dir.cwd().createFile(io, p0_path, .{ .truncate = true });
        try f.writePositionalAll(io, p0_corrupt, 0);
        f.close(io);
    }
    try testing.expectError(
        error.CorruptChunk,
        DiskFpStore.open_from_manifest(gpa, io, dir, "ckpt_fp_manifest.tgrd", dir, budget, true),
    );

    // Truncation in partition 0 run file -> error.TruncatedStream.
    {
        var f = try std.Io.Dir.cwd().createFile(io, p0_path, .{ .truncate = true });
        try f.writePositionalAll(io, p0_orig[0 .. p0_orig.len - 6], 0);
        f.close(io);
    }
    try testing.expectError(
        error.TruncatedStream,
        DiskFpStore.open_from_manifest(gpa, io, dir, "ckpt_fp_manifest.tgrd", dir, budget, true),
    );
    // Restore p0, then flip bit and truncate manifest itself.
    {
        var f = try std.Io.Dir.cwd().createFile(io, p0_path, .{ .truncate = true });
        try f.writePositionalAll(io, p0_orig, 0);
        f.close(io);
    }
    const mf_path = try join_path(gpa, dir, "ckpt_fp_manifest.tgrd");
    defer gpa.free(mf_path);
    const mf_orig = try std.Io.Dir.cwd().readFileAlloc(io, mf_path, gpa, .limited(4 << 20));
    defer gpa.free(mf_orig);
    const mf_corrupt = try gpa.dupe(u8, mf_orig);
    defer gpa.free(mf_corrupt);
    mf_corrupt[mf_corrupt.len / 2] ^= 0x10;
    {
        var f = try std.Io.Dir.cwd().createFile(io, mf_path, .{ .truncate = true });
        try f.writePositionalAll(io, mf_corrupt, 0);
        f.close(io);
    }
    try testing.expectError(
        error.CorruptChunk,
        DiskFpStore.open_from_manifest(gpa, io, dir, "ckpt_fp_manifest.tgrd", dir, budget, true),
    );
    {
        var f = try std.Io.Dir.cwd().createFile(io, mf_path, .{ .truncate = true });
        try f.writePositionalAll(io, mf_orig[0 .. mf_orig.len - 5], 0);
        f.close(io);
    }
    try testing.expectError(
        error.TruncatedStream,
        DiskFpStore.open_from_manifest(gpa, io, dir, "ckpt_fp_manifest.tgrd", dir, budget, true),
    );
}

test "disk_store: 4 KiB FP chunk geometry and streaming write_atomic_file across >64 KiB" {
    if (comptime is_wasm) return;
    const testing = std.testing;
    const gpa = testing.allocator;
    try testing.expectEqual(@as(usize, 4096), fp_chunk_size);
    try testing.expectEqual(@as(usize, 255), fp_per_chunk);
    var threaded = std.Io.Threaded.init(gpa, .{});
    defer threaded.deinit();
    const io = threaded.io();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer gpa.free(dir);

    const payload = try gpa.alloc(u8, chunk_payload_max * 2 + 12345);
    defer gpa.free(payload);
    for (payload, 0..) |*b, i| b.* = @truncate(i *% 31 +% 7);
    try write_atomic_file(gpa, io, dir, "stream_big.tgrd", .checkpoint, payload);
    const got = try read_verified_file(gpa, io, dir, "stream_big.tgrd", .checkpoint);
    defer gpa.free(got);
    try testing.expectEqualSlices(u8, payload, got);
}

test "disk_store: DiskTraceLog spans 64 KiB chunks, round-trips checkpoints, detects corruption" {
    if (comptime is_wasm) return;
    const testing = std.testing;
    const gpa = testing.allocator;
    var threaded = std.Io.Threaded.init(gpa, .{});
    defer threaded.deinit();
    const io = threaded.io();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer gpa.free(dir);

    var log = try DiskTraceLog.init(gpa, io, dir, "trace.tgrd");
    const total: u32 = trace_per_chunk + 250;
    var i: u32 = 0;
    while (i < total) : (i += 1) {
        try log.append(gpa, .{ .parent = i *% 3, .ordinal = i % 17, .step_act = @intCast(i % 7) });
    }
    try testing.expectEqual(@as(u32, 1), log.flushed_chunks);
    const r0 = try log.get(0);
    try testing.expectEqual(@as(u32, 0), r0.parent);
    const r_mid = try log.get(3000);
    try testing.expectEqual(@as(u32, 9000), r_mid.parent);
    try testing.expectEqual(@as(u32, 3000 % 17), r_mid.ordinal);
    const r_tail = try log.get(total - 1);
    try testing.expectEqual((total - 1) *% 3, r_tail.parent);

    try log.write_checkpoint_snapshot(gpa, dir, "ckpt_trace.tgrd");
    log.deinit(gpa);

    var reloaded = try DiskTraceLog.load_from_checkpoint(
        gpa,
        io,
        dir,
        "ckpt_trace.tgrd",
        dir,
        "trace.tgrd",
        total,
    );
    try testing.expectEqual(@as(u32, 9000), (try reloaded.get(3000)).parent);
    try testing.expectEqual((total - 1) *% 3, (try reloaded.get(total - 1)).parent);
    reloaded.deinit(gpa);

    // Bit-flip on checkpoint trace file detected.
    const tpath = try join_path(gpa, dir, "ckpt_trace.tgrd");
    defer gpa.free(tpath);
    const orig = try std.Io.Dir.cwd().readFileAlloc(io, tpath, gpa, .limited(4 << 20));
    defer gpa.free(orig);
    orig[file_header_len + chunk_header_len + 100] ^= 0x02;
    {
        var f = try std.Io.Dir.cwd().createFile(io, tpath, .{ .truncate = true });
        try f.writePositionalAll(io, orig, 0);
        f.close(io);
    }
    try testing.expectError(
        error.CorruptChunk,
        DiskTraceLog.load_from_checkpoint(
            gpa,
            io,
            dir,
            "ckpt_trace.tgrd",
            dir,
            "trace.tgrd",
            total,
        ),
    );
}
