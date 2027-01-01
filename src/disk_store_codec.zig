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
};

pub const EncWork = struct {
    id: ValueId,
    depth: u16,
};

fn encode_scalar(
    gpa: std.mem.Allocator,
    pool: *const ValuePool,
    id: ValueId,
    out: *std.ArrayList(u8),
) StoreError!bool {
    assert(pool.consistent());
    assert(id != none);
    const e = pool.get(id);
    switch (e.tag) {
        .int_v => {
            try put_u8(gpa, out, @backingInt(ValTag.int_v));
            try put_i64(gpa, out, e.i);
        },
        .bool_v => {
            try put_u8(gpa, out, @backingInt(ValTag.bool_v));
            try put_u8(gpa, out, @intFromBool(e.i != 0));
        },
        .str_v => {
            try put_u8(gpa, out, @backingInt(ValTag.str_v));
            try put_bytes(gpa, out, pool.strings.get(e.a));
        },
        .model_v => {
            try put_u8(gpa, out, @backingInt(ValTag.model_v));
            try put_u8(gpa, out, @intFromBool(e.b != 0));
            try put_bytes(gpa, out, pool.strings.get(e.a));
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
    if (try encode_scalar(gpa, pool, root, out)) return;
    var stack: std.ArrayList(EncWork) = .empty;
    defer stack.deinit(gpa);
    try stack.append(gpa, .{ .id = root, .depth = 0 });
    while (stack.pop()) |w| {
        if (w.depth >= max_codec_depth) return error.CorruptData;
        try encode_one(gpa, pool, w, &stack, out);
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
    if (try encode_scalar(gpa, pool, w.id, out)) return;
    try encode_compound(gpa, pool, w, pool.get(w.id), stack, out);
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
    const d = w.depth;
    switch (e.tag) {
        .tuple, .cross, .union_set => {
            const vt: ValTag = switch (e.tag) {
                .tuple => .tuple,
                .cross => .cross,
                else => .union_set,
            };
            try put_u8(gpa, out, @backingInt(vt));
            try put_u32(gpa, out, e.n);
            try push_enc_kids_rev(gpa, pool, w.id, 0, e.n, d, stack);
        },
        .set_enum => {
            try put_u8(gpa, out, @backingInt(ValTag.set_enum));
            try put_u8(gpa, out, @intFromBool(e.b != 0));
            try put_u32(gpa, out, e.n);
            try push_enc_kids_rev(gpa, pool, w.id, 0, e.n, d, stack);
        },
        .record, .rec_set => {
            const vt: ValTag = if (e.tag == .record) .record else .rec_set;
            try put_u8(gpa, out, @backingInt(vt));
            try put_u32(gpa, out, e.n);
            var k: u32 = 0;
            while (k < e.n) : (k += 1) {
                try put_bytes(gpa, out, pool.strings.get(pool.kid(w.id, k)));
            }
            try push_enc_kids_rev(gpa, pool, w.id, e.n, e.n * 2, d, stack);
        },
        .fcn => {
            try put_u8(gpa, out, @backingInt(ValTag.fcn));
            try put_u32(gpa, out, e.n);
            try push_enc_kids_rev(gpa, pool, w.id, 0, e.n * 2, d, stack);
        },
        .subset, .seq_set => {
            const vt: ValTag = if (e.tag == .subset) .subset else .seq_set;
            try put_u8(gpa, out, @backingInt(vt));
            try stack.append(gpa, .{ .id = e.a, .depth = d + 1 });
        },
        .k_subset => {
            try put_u8(gpa, out, @backingInt(ValTag.k_subset));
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
            try put_u8(gpa, out, @backingInt(vt));
            try stack.append(gpa, .{ .id = e.b, .depth = d + 1 });
            try stack.append(gpa, .{ .id = e.a, .depth = d + 1 });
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

fn decode_scalar(pool: *ValuePool, cur: *Cursor, tag: ValTag) StoreError!?ValueId {
    assert(pool.consistent());
    assert(cur.pos <= cur.data.len);
    return switch (tag) {
        .int_v => pool.mk_int(try cur.read_i64()) catch return error.OutOfMemory,
        .bool_v => blk: {
            const b = try cur.read_u8();
            if (b > 1) return error.CorruptData;
            break :blk pool.mk_bool(b != 0);
        },
        .str_v => pool.mk_str_text(try cur.read_bytes()) catch return error.OutOfMemory,
        .model_v => blk: {
            const typed = try cur.read_u8();
            if (typed > 1) return error.CorruptData;
            const sid = try intern_str(pool, try cur.read_bytes());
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
    if (try decode_scalar(pool, cur, first_tag)) |v| return v;
    var frames: std.ArrayList(DecFrame) = .empty;
    defer frames.deinit(gpa);
    var vals: std.ArrayList(ValueId) = .empty;
    defer vals.deinit(gpa);
    var names: std.ArrayList(intern.StrId) = .empty;
    defer names.deinit(gpa);
    try decode_push_compound(gpa, pool, cur, first_tag, &frames, &vals, &names);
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
    if (frames.items.len >= max_codec_depth) return error.CorruptData;
    const tag = try read_val_tag(cur);
    if (try decode_scalar(pool, cur, tag)) |v| {
        try vals.append(gpa, v);
    } else {
        try decode_push_compound(gpa, pool, cur, tag, frames, vals, names);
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
