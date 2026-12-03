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
};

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

/// Atomically writes a `TGRD0001` 64 KiB checksummed file (`<dir>/<name>.tmp` -> `<dir>/<name>`).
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
    var framed: std.ArrayList(u8) = .empty;
    defer framed.deinit(gpa);
    try encode_chunks(gpa, kind, payload, &framed);
    var file = cwd.createFile(io, tmp_path, .{ .truncate = true }) catch return error.IoError;
    file.writePositionalAll(io, framed.items, 0) catch {
        file.close(io);
        return error.IoError;
    };
    file.close(io);
    std.Io.Dir.rename(cwd, tmp_path, cwd, final_path, io) catch return error.IoError;
    assert(framed.items.len >= file_header_len + chunk_header_len);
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
