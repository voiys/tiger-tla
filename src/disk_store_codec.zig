const std = @import("std");
const assert = std.debug.assert;
const disk_store_format = @import("disk_store_format.zig");
const intern = @import("intern.zig");
const value = @import("value.zig");

const ValuePool = value.ValuePool;
const ValueId = value.ValueId;
const none = value.none;
const Cursor = disk_store_format.Cursor;
const StoreError = disk_store_format.StoreError;
const max_codec_depth = disk_store_format.max_codec_depth;
const max_codec_items = disk_store_format.max_codec_items;
const put_bytes = disk_store_format.put_bytes;
const put_i64 = disk_store_format.put_i64;
const put_u32 = disk_store_format.put_u32;
const put_u8 = disk_store_format.put_u8;

// ==================================================================== Iterative Value Codec

pub const ValTag = enum(u8) {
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
    small_int = 25,
    med_int = 26,
};

pub const EncWork = struct {
    id: ValueId,
    depth: u16,
};

/// Ephemeral per-file string dictionary mapping `StrId` <-> compact varint index.
/// Mutated only during single-threaded writes; read-only across liveness workers.
pub const RowStringDict = struct {
    sid_to_idx: std.AutoHashMapUnmanaged(intern.StrId, u32) = .empty,
    idx_to_sid: std.ArrayList(intern.StrId) = .empty,

    pub fn deinit(self: *RowStringDict, gpa: std.mem.Allocator) void {
        assert(self.sid_to_idx.count() == self.idx_to_sid.items.len);
        assert(self.idx_to_sid.items.len <= std.math.maxInt(u32));
        self.sid_to_idx.deinit(gpa);
        self.idx_to_sid.deinit(gpa);
        self.* = .{};
    }

    pub fn intern_sid(
        self: *RowStringDict,
        gpa: std.mem.Allocator,
        sid: intern.StrId,
    ) error{OutOfMemory}!u32 {
        assert(sid != intern.invalid_id);
        assert(self.sid_to_idx.count() == self.idx_to_sid.items.len);
        const gop = try self.sid_to_idx.getOrPut(gpa, sid);
        if (gop.found_existing) return gop.value_ptr.*;
        const idx: u32 = @intCast(self.idx_to_sid.items.len);
        errdefer _ = self.sid_to_idx.remove(sid);
        try self.idx_to_sid.append(gpa, sid);
        gop.value_ptr.* = idx;
        return idx;
    }

    pub fn lookup(self: *const RowStringDict, idx: u32) StoreError!intern.StrId {
        assert(self.sid_to_idx.count() == self.idx_to_sid.items.len);
        assert(self.idx_to_sid.items.len <= std.math.maxInt(u32));
        if (idx >= self.idx_to_sid.items.len) return error.CorruptData;
        return self.idx_to_sid.items[idx];
    }
};

/// Caller-owned reusable worklists for allocation-free value and row codecs.
pub const CodecScratch = struct {
    enc_stack: std.ArrayList(EncWork) = .empty,
    dec_frames: std.ArrayList(DecFrame) = .empty,
    dec_vals: std.ArrayList(ValueId) = .empty,
    dec_names: std.ArrayList(intern.StrId) = .empty,

    pub fn deinit(self: *CodecScratch, gpa: std.mem.Allocator) void {
        assert(self.dec_frames.items.len <= max_codec_depth);
        assert(self.enc_stack.items.len <= max_codec_items);
        self.enc_stack.deinit(gpa);
        self.dec_frames.deinit(gpa);
        self.dec_vals.deinit(gpa);
        self.dec_names.deinit(gpa);
        self.* = .{};
    }
};

fn put_varint_u32(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    val_in: u32,
) error{OutOfMemory}!void {
    assert(out.items.len < std.math.maxInt(usize));
    var val = val_in;
    var buf: [5]u8 = undefined;
    var n: usize = 0;
    while (val >= 0x80) : (n += 1) {
        buf[n] = @as(u8, @truncate(val)) | 0x80;
        val >>= 7;
    }
    buf[n] = @truncate(val);
    n += 1;
    assert(n <= buf.len);
    try out.appendSlice(gpa, buf[0..n]);
}

fn read_varint_u32(cur: *Cursor) StoreError!u32 {
    assert(cur.pos <= cur.data.len);
    var res: u32 = 0;
    var shift: u5 = 0;
    var i: u32 = 0;
    while (i < 5) : (i += 1) {
        const b = try cur.read_u8();
        if (i == 4 and (b & 0xf0) != 0) return error.CorruptData;
        res |= @as(u32, b & 0x7f) << shift;
        if ((b & 0x80) == 0) {
            assert(cur.pos <= cur.data.len);
            return res;
        }
        shift += 7;
    }
    return error.CorruptData;
}

fn put_count(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    n: u32,
    dict: ?*RowStringDict,
) error{OutOfMemory}!void {
    assert(out.items.len < std.math.maxInt(usize));
    assert(n <= std.math.maxInt(u32));
    if (dict != null) return put_varint_u32(gpa, out, n);
    return put_u32(gpa, out, n);
}

fn read_count(cur: *Cursor, dict: ?*const RowStringDict) StoreError!u32 {
    assert(cur.pos <= cur.data.len);
    const n = if (dict != null) try read_varint_u32(cur) else try cur.read_u32();
    assert(cur.pos <= cur.data.len);
    return n;
}

fn put_str_ref(
    gpa: std.mem.Allocator,
    pool: *const ValuePool,
    sid: intern.StrId,
    out: *std.ArrayList(u8),
    dict: ?*RowStringDict,
) error{OutOfMemory}!void {
    assert(pool.consistent());
    assert(sid != intern.invalid_id);
    if (dict) |d| {
        const idx = try d.intern_sid(gpa, sid);
        return put_varint_u32(gpa, out, idx);
    }
    return put_bytes(gpa, out, pool.strings.get(sid));
}

fn read_str_ref(
    pool: *ValuePool,
    cur: *Cursor,
    dict: ?*const RowStringDict,
) StoreError!intern.StrId {
    assert(pool.consistent());
    assert(cur.pos <= cur.data.len);
    if (dict) |d| return d.lookup(try read_varint_u32(cur));
    return intern_str(pool, try cur.read_bytes());
}

fn encode_int_scalar(
    gpa: std.mem.Allocator,
    v: i64,
    out: *std.ArrayList(u8),
    dict: ?*RowStringDict,
) error{OutOfMemory}!void {
    assert(out.items.len < std.math.maxInt(usize));
    if (dict != null and v >= std.math.minInt(i8) and v <= std.math.maxInt(i8)) {
        try put_u8(gpa, out, @backingInt(ValTag.small_int));
        const b: i8 = @intCast(v);
        try put_u8(gpa, out, @bitCast(b));
        assert(out.items.len >= 2);
        return;
    }
    if (dict != null and v >= std.math.minInt(i16) and v <= std.math.maxInt(i16)) {
        try put_u8(gpa, out, @backingInt(ValTag.med_int));
        var buf: [2]u8 = undefined;
        std.mem.writeInt(i16, &buf, @intCast(v), .little);
        try out.appendSlice(gpa, &buf);
        assert(out.items.len >= 3);
        return;
    }
    try put_u8(gpa, out, @backingInt(ValTag.int_v));
    try put_i64(gpa, out, v);
    assert(out.items.len >= 9);
}

fn encode_scalar(
    gpa: std.mem.Allocator,
    pool: *const ValuePool,
    id: ValueId,
    out: *std.ArrayList(u8),
    dict: ?*RowStringDict,
) StoreError!bool {
    assert(pool.consistent());
    assert(id != none);
    const e = pool.get(id);
    switch (e.tag) {
        .int_v => try encode_int_scalar(gpa, e.i, out, dict),
        .bool_v => {
            try put_u8(gpa, out, @backingInt(ValTag.bool_v));
            try put_u8(gpa, out, @intFromBool(e.i != 0));
        },
        .str_v => {
            try put_u8(gpa, out, @backingInt(ValTag.str_v));
            try put_str_ref(gpa, pool, e.a, out, dict);
        },
        .model_v => {
            try put_u8(gpa, out, @backingInt(ValTag.model_v));
            try put_u8(gpa, out, @intFromBool(e.b != 0));
            try put_str_ref(gpa, pool, e.a, out, dict);
        },
        .interval => {
            try put_u8(gpa, out, @backingInt(ValTag.interval));
            try put_i64(gpa, out, e.i);
            try put_i64(gpa, out, pool.interval_hi(id));
        },
        .inf_nat => try put_u8(gpa, out, @backingInt(ValTag.inf_nat)),
        .inf_int => try put_u8(gpa, out, @backingInt(ValTag.inf_int)),
        .inf_real => try put_u8(gpa, out, @backingInt(ValTag.inf_real)),
        .inf_string => try put_u8(gpa, out, @backingInt(ValTag.inf_string)),
        .any_set => try put_u8(gpa, out, @backingInt(ValTag.any_set)),
        else => return false,
    }
    return true;
}

/// Encodes one TLA+ value iteratively (zero recursion) into `out`.
pub fn encode_value(
    gpa: std.mem.Allocator,
    pool: *const ValuePool,
    root: ValueId,
    out: *std.ArrayList(u8),
) StoreError!void {
    assert(pool.consistent());
    assert(root != none);
    if (try encode_scalar(gpa, pool, root, out, null)) return;
    var stack: std.ArrayList(EncWork) = .empty;
    defer stack.deinit(gpa);
    try encode_value_with_stack(gpa, gpa, pool, root, out, &stack, null);
}

/// Encodes one TLA+ value reusing caller-owned `scratch` (zero per-value allocations).
pub fn encode_value_scratch(
    gpa: std.mem.Allocator,
    pool: *const ValuePool,
    root: ValueId,
    out: *std.ArrayList(u8),
    scratch: *CodecScratch,
    dict: ?*RowStringDict,
) StoreError!void {
    assert(pool.consistent());
    assert(root != none);
    if (try encode_scalar(gpa, pool, root, out, dict)) return;
    scratch.enc_stack.clearRetainingCapacity();
    try encode_value_with_stack(gpa, gpa, pool, root, out, &scratch.enc_stack, dict);
}

fn encode_value_with_stack(
    out_gpa: std.mem.Allocator,
    stack_gpa: std.mem.Allocator,
    pool: *const ValuePool,
    root: ValueId,
    out: *std.ArrayList(u8),
    stack: *std.ArrayList(EncWork),
    dict: ?*RowStringDict,
) StoreError!void {
    assert(pool.consistent());
    assert(stack.items.len == 0);
    try stack.append(stack_gpa, .{ .id = root, .depth = 0 });
    while (stack.pop()) |w| {
        if (w.depth >= max_codec_depth) return error.CorruptData;
        try encode_one_ext(out_gpa, stack_gpa, pool, w, stack, out, dict);
    }
    assert(stack.items.len == 0);
}

pub fn push_enc_kids_rev(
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

pub fn encode_one(
    gpa: std.mem.Allocator,
    pool: *const ValuePool,
    w: EncWork,
    stack: *std.ArrayList(EncWork),
    out: *std.ArrayList(u8),
) StoreError!void {
    assert(w.id != none);
    assert(w.depth < max_codec_depth);
    return encode_one_ext(gpa, gpa, pool, w, stack, out, null);
}

fn encode_one_ext(
    out_gpa: std.mem.Allocator,
    stack_gpa: std.mem.Allocator,
    pool: *const ValuePool,
    w: EncWork,
    stack: *std.ArrayList(EncWork),
    out: *std.ArrayList(u8),
    dict: ?*RowStringDict,
) StoreError!void {
    assert(w.id != none);
    assert(w.depth < max_codec_depth);
    if (try encode_scalar(out_gpa, pool, w.id, out, dict)) return;
    try encode_compound_ext(out_gpa, stack_gpa, pool, w, pool.get(w.id), stack, out, dict);
}

pub fn encode_compound(
    gpa: std.mem.Allocator,
    pool: *const ValuePool,
    w: EncWork,
    e: value.Entry,
    stack: *std.ArrayList(EncWork),
    out: *std.ArrayList(u8),
) StoreError!void {
    assert(w.depth < max_codec_depth);
    assert(w.id != none);
    return encode_compound_ext(gpa, gpa, pool, w, e, stack, out, null);
}

fn encode_compound_ext(
    out_gpa: std.mem.Allocator,
    stack_gpa: std.mem.Allocator,
    pool: *const ValuePool,
    w: EncWork,
    e: value.Entry,
    stack: *std.ArrayList(EncWork),
    out: *std.ArrayList(u8),
    dict: ?*RowStringDict,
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
            try put_u8(out_gpa, out, @backingInt(vt));
            try put_count(out_gpa, out, e.n, dict);
            try push_enc_kids_rev(stack_gpa, pool, w.id, 0, e.n, d, stack);
        },
        .set_enum => {
            try put_u8(out_gpa, out, @backingInt(ValTag.set_enum));
            try put_u8(out_gpa, out, @intFromBool(e.b != 0));
            try put_count(out_gpa, out, e.n, dict);
            try push_enc_kids_rev(stack_gpa, pool, w.id, 0, e.n, d, stack);
        },
        .record, .rec_set => {
            const vt: ValTag = if (e.tag == .record) .record else .rec_set;
            try put_u8(out_gpa, out, @backingInt(vt));
            try put_count(out_gpa, out, e.n, dict);
            var k: u32 = 0;
            while (k < e.n) : (k += 1) {
                try put_str_ref(out_gpa, pool, pool.kid(w.id, k), out, dict);
            }
            try push_enc_kids_rev(stack_gpa, pool, w.id, e.n, e.n * 2, d, stack);
        },
        .fcn => {
            try put_u8(out_gpa, out, @backingInt(ValTag.fcn));
            try put_count(out_gpa, out, e.n, dict);
            try push_enc_kids_rev(stack_gpa, pool, w.id, 0, e.n * 2, d, stack);
        },
        .subset, .seq_set => {
            const vt: ValTag = if (e.tag == .subset) .subset else .seq_set;
            try put_u8(out_gpa, out, @backingInt(vt));
            try stack.append(stack_gpa, .{ .id = e.a, .depth = d + 1 });
        },
        .k_subset => {
            try put_u8(out_gpa, out, @backingInt(ValTag.k_subset));
            try put_count(out_gpa, out, e.b, dict);
            try stack.append(stack_gpa, .{ .id = e.a, .depth = d + 1 });
        },
        .fcn_set, .cup, .cap, .diff => {
            const vt: ValTag = switch (e.tag) {
                .fcn_set => .fcn_set,
                .cup => .cup,
                .cap => .cap,
                else => .diff,
            };
            try put_u8(out_gpa, out, @backingInt(vt));
            try stack.append(stack_gpa, .{ .id = e.b, .depth = d + 1 });
            try stack.append(stack_gpa, .{ .id = e.a, .depth = d + 1 });
        },
        else => return error.Unsupported,
    }
    assert(out.items.len > 0);
}

pub const DecFrame = struct {
    tag: ValTag,
    flag: u32 = 0,
    need: u32 = 0,
    val_base: usize = 0,
    name_base: usize = 0,
};

fn read_val_tag(cur: *Cursor) StoreError!ValTag {
    assert(cur.pos <= cur.data.len);
    const raw_tag = try cur.read_u8();
    const tag = std.enums.fromInt(ValTag, raw_tag) orelse return error.CorruptData;
    assert(@backingInt(tag) >= 1);
    return tag;
}

fn decode_scalar(
    pool: *ValuePool,
    cur: *Cursor,
    tag: ValTag,
    dict: ?*const RowStringDict,
) StoreError!?ValueId {
    assert(pool.consistent());
    assert(cur.pos <= cur.data.len);
    return switch (tag) {
        .small_int => blk: {
            const b: i8 = @bitCast(try cur.read_u8());
            break :blk pool.mk_int(b) catch return error.OutOfMemory;
        },
        .med_int => blk: {
            const sl = try cur.take(2);
            const v = std.mem.readInt(i16, sl[0..2], .little);
            break :blk pool.mk_int(v) catch return error.OutOfMemory;
        },
        .int_v => pool.mk_int(try cur.read_i64()) catch return error.OutOfMemory,
        .bool_v => blk: {
            const b = try cur.read_u8();
            if (b > 1) return error.CorruptData;
            break :blk pool.mk_bool(b != 0);
        },
        .str_v => if (dict != null) blk: {
            const sid = try read_str_ref(pool, cur, dict);
            break :blk pool.mk_str(sid) catch return error.OutOfMemory;
        } else pool.mk_str_text(try cur.read_bytes()) catch return error.OutOfMemory,
        .model_v => blk: {
            const typed = try cur.read_u8();
            if (typed > 1) return error.CorruptData;
            const sid = try read_str_ref(pool, cur, dict);
            break :blk pool.mk_model(sid) catch return error.OutOfMemory;
        },
        .interval => blk: {
            const lo = try cur.read_i64();
            const hi = try cur.read_i64();
            break :blk pool.mk_interval(lo, hi) catch return error.OutOfMemory;
        },
        .inf_nat => pool.inf_ids[0],
        .inf_int => pool.inf_ids[1],
        .inf_real => pool.inf_ids[2],
        .inf_string => pool.inf_ids[3],
        .any_set => pool.inf_ids[4],
        else => null,
    };
}

/// Decodes one TLA+ value iteratively (zero recursion) from `cur` into `pool` scratch.
pub fn decode_value(
    gpa: std.mem.Allocator,
    pool: *ValuePool,
    cur: *Cursor,
) StoreError!ValueId {
    assert(pool.consistent());
    assert(cur.pos <= cur.data.len);
    const first_tag = try read_val_tag(cur);
    if (try decode_scalar(pool, cur, first_tag, null)) |v| return v;
    var scratch: CodecScratch = .{};
    defer scratch.deinit(gpa);
    return decode_compound_loop(gpa, pool, cur, first_tag, &scratch, null);
}

/// Decodes one TLA+ value reusing caller-owned `scratch` (zero per-value allocations).
pub fn decode_value_scratch(
    gpa: std.mem.Allocator,
    pool: *ValuePool,
    cur: *Cursor,
    scratch: *CodecScratch,
    dict: ?*const RowStringDict,
) StoreError!ValueId {
    assert(pool.consistent());
    assert(cur.pos <= cur.data.len);
    const first_tag = try read_val_tag(cur);
    if (try decode_scalar(pool, cur, first_tag, dict)) |v| return v;
    return decode_compound_loop(gpa, pool, cur, first_tag, scratch, dict);
}

fn decode_compound_loop(
    gpa: std.mem.Allocator,
    pool: *ValuePool,
    cur: *Cursor,
    first_tag: ValTag,
    scratch: *CodecScratch,
    dict: ?*const RowStringDict,
) StoreError!ValueId {
    assert(pool.consistent());
    assert(cur.pos <= cur.data.len);
    scratch.dec_frames.clearRetainingCapacity();
    scratch.dec_vals.clearRetainingCapacity();
    scratch.dec_names.clearRetainingCapacity();
    const frames = &scratch.dec_frames;
    const vals = &scratch.dec_vals;
    const names = &scratch.dec_names;
    try decode_push_compound_ext(gpa, pool, cur, first_tag, frames, vals, names, dict);
    while (frames.items.len > 0) {
        const top = frames.items[frames.items.len - 1];
        const have = vals.items.len - top.val_base;
        if (have < top.need) {
            try decode_push_next_ext(gpa, pool, cur, frames, vals, names, dict);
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

pub fn intern_str(pool: *ValuePool, text: []const u8) StoreError!intern.StrId {
    assert(pool.consistent());
    assert(text.len <= std.math.maxInt(u32));
    if (pool.strings.lookup(text)) |sid| return sid;
    if (pool.strings.read_only) return error.CorruptData;
    return pool.strings.intern(pool.gpa, text) catch return error.OutOfMemory;
}

pub fn decode_push_next(
    gpa: std.mem.Allocator,
    pool: *ValuePool,
    cur: *Cursor,
    frames: *std.ArrayList(DecFrame),
    vals: *std.ArrayList(ValueId),
    names: *std.ArrayList(intern.StrId),
) StoreError!void {
    assert(pool.consistent());
    assert(cur.pos <= cur.data.len);
    return decode_push_next_ext(gpa, pool, cur, frames, vals, names, null);
}

fn decode_push_next_ext(
    gpa: std.mem.Allocator,
    pool: *ValuePool,
    cur: *Cursor,
    frames: *std.ArrayList(DecFrame),
    vals: *std.ArrayList(ValueId),
    names: *std.ArrayList(intern.StrId),
    dict: ?*const RowStringDict,
) StoreError!void {
    assert(pool.consistent());
    if (frames.items.len >= max_codec_depth) return error.CorruptData;
    const tag = try read_val_tag(cur);
    if (try decode_scalar(pool, cur, tag, dict)) |v| {
        try vals.append(gpa, v);
    } else {
        try decode_push_compound_ext(gpa, pool, cur, tag, frames, vals, names, dict);
    }
    assert(frames.items.len <= max_codec_depth);
}

pub fn decode_push_compound(
    gpa: std.mem.Allocator,
    pool: *ValuePool,
    cur: *Cursor,
    tag: ValTag,
    frames: *std.ArrayList(DecFrame),
    vals: *std.ArrayList(ValueId),
    names: *std.ArrayList(intern.StrId),
) StoreError!void {
    assert(pool.consistent());
    assert(frames.items.len < max_codec_depth);
    return decode_push_compound_ext(gpa, pool, cur, tag, frames, vals, names, null);
}

fn decode_push_compound_ext(
    gpa: std.mem.Allocator,
    pool: *ValuePool,
    cur: *Cursor,
    tag: ValTag,
    frames: *std.ArrayList(DecFrame),
    vals: *std.ArrayList(ValueId),
    names: *std.ArrayList(intern.StrId),
    dict: ?*const RowStringDict,
) StoreError!void {
    assert(frames.items.len < max_codec_depth);
    var fr: DecFrame = .{
        .tag = tag,
        .val_base = vals.items.len,
        .name_base = names.items.len,
    };
    switch (tag) {
        .tuple, .cross, .union_set => {
            const n = try read_count(cur, dict);
            if (n > max_codec_items) return error.CorruptData;
            fr.need = n;
        },
        .set_enum => {
            const raw = try cur.read_u8();
            if (raw > 1) return error.CorruptData;
            const n = try read_count(cur, dict);
            if (n > max_codec_items) return error.CorruptData;
            fr.flag = raw;
            fr.need = n;
        },
        .record, .rec_set => {
            const n = try read_count(cur, dict);
            if (n > max_codec_items) return error.CorruptData;
            var k: u32 = 0;
            while (k < n) : (k += 1) {
                const sid = try read_str_ref(pool, cur, dict);
                try names.append(gpa, sid);
            }
            fr.need = n;
        },
        .fcn => {
            const n = try read_count(cur, dict);
            if (n > max_codec_items / 2) return error.CorruptData;
            fr.need = n * 2;
        },
        .subset, .seq_set => fr.need = 1,
        .k_subset => {
            fr.flag = try read_count(cur, dict);
            fr.need = 1;
        },
        .fcn_set, .cup, .cap, .diff => fr.need = 2,
        else => unreachable,
    }
    try frames.append(gpa, fr);
    assert(frames.items.len > 0);
}

pub fn finish_dec_frame(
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
    var scratch: CodecScratch = .{};
    defer scratch.deinit(gpa);
    return encode_row_scratch(gpa, pool, row, out, &scratch, null);
}

pub fn encode_row_scratch(
    gpa: std.mem.Allocator,
    pool: *const ValuePool,
    row: []const ValueId,
    out: *std.ArrayList(u8),
    scratch: *CodecScratch,
    dict: ?*RowStringDict,
) StoreError!void {
    assert(pool.consistent());
    assert(row.len <= std.math.maxInt(u16));
    for (row) |v| try encode_value_scratch(gpa, pool, v, out, scratch, dict);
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
    var scratch: CodecScratch = .{};
    defer scratch.deinit(gpa);
    return decode_row_scratch(gpa, pool, cur, n_vars, out, &scratch, null);
}

pub fn decode_row_scratch(
    gpa: std.mem.Allocator,
    pool: *ValuePool,
    cur: *Cursor,
    n_vars: u32,
    out: []ValueId,
    scratch: *CodecScratch,
    dict: ?*const RowStringDict,
) StoreError!void {
    assert(pool.consistent());
    assert(out.len == n_vars);
    for (out) |*slot| slot.* = try decode_value_scratch(gpa, pool, cur, scratch, dict);
}

test "disk_store_codec: RowStringDict, small/med int tags, and scratch reuse round-trip" {
    const testing = std.testing;
    const gpa = testing.allocator;
    var scratch: CodecScratch = .{};
    defer scratch.deinit(gpa);
    var dict: RowStringDict = .{};
    defer dict.deinit(gpa);
    var strings: intern.StringPool = undefined;
    try strings.init_in_place(gpa);
    defer strings.deinit(gpa);
    var pool: ValuePool = undefined;
    try pool.init_in_place(gpa, &strings);
    defer pool.deinit();

    const int_edges = [_]i64{
        -128,                 127,                  -129,   128,
        -32768,               32767,                -32769, 32768,
        std.math.minInt(i64), std.math.maxInt(i64),
    };
    const s_a = try strings.intern(gpa, "alpha_state");
    const s_m = try strings.intern(gpa, "m_proc_1");
    var vals: [int_edges.len + 3]ValueId = undefined;
    for (int_edges, 0..) |n, idx| vals[idx] = try pool.mk_int(n);
    vals[int_edges.len] = try pool.mk_str(s_a);
    vals[int_edges.len + 1] = try pool.mk_model(s_m);
    vals[int_edges.len + 2] = try pool.mk_record(
        &.{ s_a, s_m },
        &.{ vals[0], vals[int_edges.len] },
    );

    var raw_dict: std.ArrayList(u8) = .empty;
    defer raw_dict.deinit(gpa);
    var raw_plain: std.ArrayList(u8) = .empty;
    defer raw_plain.deinit(gpa);
    try encode_row_scratch(gpa, &pool, &vals, &raw_dict, &scratch, &dict);
    try encode_row_scratch(gpa, &pool, &vals, &raw_plain, &scratch, null);
    try testing.expect(raw_dict.items.len < raw_plain.items.len);
    try testing.expectEqual(@backingInt(ValTag.small_int), raw_dict.items[0]);
    try testing.expectEqual(@backingInt(ValTag.int_v), raw_plain.items[0]);

    for ([_]struct { bytes: []const u8, d: ?*const RowStringDict }{
        .{ .bytes = raw_dict.items, .d = &dict },
        .{ .bytes = raw_plain.items, .d = null },
    }) |case| {
        var decoded: [vals.len]ValueId = undefined;
        var cur: Cursor = .{ .data = case.bytes };
        try decode_row_scratch(gpa, &pool, &cur, vals.len, &decoded, &scratch, case.d);
        try testing.expectEqual(case.bytes.len, cur.pos);
        for (vals, decoded) |exp, got| try testing.expect(try pool.value_eq(exp, got));
    }
}
