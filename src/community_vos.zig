//! TLC's VOS binary value format and gzip streams for IOSerialize and IODeserialize.

const std = @import("std");
const assert = std.debug.assert;
const value = @import("value.zig");
const intern = @import("intern.zig");
const ValuePool = value.ValuePool;
const ValueId = value.ValueId;
const Error = value.Error;
const StrId = intern.StrId;
const none = value.none;
const community_util = @import("community_util.zig");

const io_bytes_max = community_util.io_bytes_max;
const nesting_max = community_util.nesting_max;
const record = community_util.record;

// ==================================================================== VOS binary IO

const VosHandle = union(enum) { empty, val: ValueId, str: StrId };

const VosReader = struct {
    data: []const u8,
    pos: usize = 0,

    fn read_u8(self: *VosReader, p: *ValuePool) Error!u8 {
        assert(self.pos <= self.data.len);
        assert(p.consistent());
        if (self.pos >= self.data.len) {
            return p.fail("IODeserialize: unexpected end of stream.", .{});
        }
        const b = self.data[self.pos];
        self.pos += 1;
        return b;
    }

    fn read_u16(self: *VosReader, p: *ValuePool) Error!u16 {
        assert(self.pos <= self.data.len);
        assert(p.consistent());
        if (self.pos + 2 > self.data.len) {
            return p.fail("IODeserialize: unexpected end of stream.", .{});
        }
        const v = std.mem.readInt(u16, self.data[self.pos..][0..2], .big);
        self.pos += 2;
        return v;
    }

    fn read_i32(self: *VosReader, p: *ValuePool) Error!i32 {
        assert(self.pos <= self.data.len);
        assert(p.consistent());
        if (self.pos + 4 > self.data.len) {
            return p.fail("IODeserialize: unexpected end of stream.", .{});
        }
        const v = std.mem.readInt(i32, self.data[self.pos..][0..4], .big);
        self.pos += 4;
        return v;
    }

    fn read_nat(self: *VosReader, p: *ValuePool) Error!u32 {
        assert(self.pos <= self.data.len);
        assert(p.consistent());
        const hi: i16 = @bitCast(try self.read_u16(p));
        if (hi >= 0) return @intCast(hi);
        const lo: u16 = try self.read_u16(p);
        const full: i32 = (@as(i32, hi) << 16) | @as(i32, lo);
        if (full > 0) return p.fail("IODeserialize: invalid nat.", .{});
        return @intCast(-@as(i64, full));
    }

    fn read_unique_str(self: *VosReader, p: *ValuePool) Error![]const u8 {
        assert(self.pos <= self.data.len);
        assert(p.consistent());
        _ = try self.read_i32(p);
        _ = try self.read_i32(p);
        const n = try self.read_i32(p);
        if (n < 0 or self.pos + @as(usize, @intCast(n)) > self.data.len) {
            return p.fail("IODeserialize: invalid string length.", .{});
        }
        const slice = self.data[self.pos..][0..@intCast(n)];
        self.pos += @intCast(n);
        return slice;
    }
};

const VosFrameKind = enum { tuple, set_enum, record, fcn_int, fcn_pairs };

const VosFrame = struct {
    kind: VosFrameKind,
    handle: u32,
    rem: u32,
    base: usize,
    kbase: usize,
    lo: i32 = 0,
    expect_val: bool = false,
};

fn vos_alloc_handle(gpa: std.mem.Allocator, hs: *std.ArrayList(VosHandle)) Error!u32 {
    assert(hs.items.len <= std.math.maxInt(u32));
    const idx: u32 = @intCast(hs.items.len);
    try hs.append(gpa, .empty);
    assert(hs.items.len == idx + 1);
    return idx;
}

fn vos_read_start(
    p: *ValuePool,
    r: *VosReader,
    hs: *std.ArrayList(VosHandle),
    frames: *std.ArrayList(VosFrame),
    vals: *std.ArrayList(ValueId),
    keys: *std.ArrayList(StrId),
) Error!?ValueId {
    assert(r.pos <= r.data.len);
    assert(p.consistent());
    const tag = try r.read_u8(p);
    switch (tag) {
        0 => return p.mk_bool((try r.read_u8(p)) != 0),
        1 => return try p.mk_int(try r.read_i32(p)),
        3 => {
            const txt = try r.read_unique_str(p);
            const v = try p.mk_str_text(txt);
            const h = try vos_alloc_handle(p.gpa, hs);
            hs.items[h] = .{ .val = v };
            return v;
        },
        23 => {
            const lo = try r.read_i32(p);
            const hi = try r.read_i32(p);
            return try p.mk_interval(lo, hi);
        },
        26 => {
            const h = try r.read_nat(p);
            if (h >= hs.items.len or hs.items[h] != .val) {
                return p.fail("IODeserialize: invalid value handle {d}.", .{h});
            }
            return hs.items[h].val;
        },
        4, 5, 7, 9 => {
            if (frames.items.len >= nesting_max) {
                return p.fail("IODeserialize: too deeply nested.", .{});
            }
            try vos_push_container(p, r, tag, hs, frames, vals.items.len, keys.items.len);
            return null;
        },
        else => return p.fail("IODeserialize: unsupported value tag {d}.", .{tag}),
    }
}

fn vos_push_container(
    p: *ValuePool,
    r: *VosReader,
    tag: u8,
    hs: *std.ArrayList(VosHandle),
    frames: *std.ArrayList(VosFrame),
    base: usize,
    kbase: usize,
) Error!void {
    assert(tag == 4 or tag == 5 or tag == 7 or tag == 9);
    const h = try vos_alloc_handle(p.gpa, hs);
    if (tag == 7) {
        const n = try r.read_nat(p);
        try frames.append(p.gpa, .{
            .kind = .tuple,
            .handle = h,
            .rem = n,
            .base = base,
            .kbase = kbase,
        });
    } else if (tag == 5 or tag == 4) {
        const raw = try r.read_i32(p);
        const n: u32 = @intCast(@abs(@as(i64, raw)));
        const k: VosFrameKind = if (tag == 5) .set_enum else .record;
        try frames.append(p.gpa, .{
            .kind = k,
            .handle = h,
            .rem = n,
            .base = base,
            .kbase = kbase,
        });
    } else {
        const n = try r.read_nat(p);
        const fkind = try r.read_u8(p);
        if (fkind == 0) {
            const lo = try r.read_i32(p);
            _ = try r.read_i32(p);
            try frames.append(p.gpa, .{
                .kind = .fcn_int,
                .handle = h,
                .rem = n,
                .base = base,
                .kbase = kbase,
                .lo = lo,
            });
        } else {
            try frames.append(p.gpa, .{
                .kind = .fcn_pairs,
                .handle = h,
                .rem = n * 2,
                .base = base,
                .kbase = kbase,
            });
        }
    }
    assert(frames.items.len > 0);
}

fn vos_finish_frame(
    p: *ValuePool,
    f: VosFrame,
    hs: *std.ArrayList(VosHandle),
    vals: *std.ArrayList(ValueId),
    keys: *std.ArrayList(StrId),
) Error!ValueId {
    assert(f.handle < hs.items.len);
    const vs = vals.items[f.base..];
    const v: ValueId = switch (f.kind) {
        .tuple => try p.mk_tuple(vs),
        .set_enum => try p.mk_set(vs),
        .record => blk: {
            const ks = keys.items[f.kbase..];
            assert(ks.len == vs.len);
            break :blk try p.mk_record(ks, vs);
        },
        .fcn_int => blk: {
            var doms: std.ArrayList(ValueId) = .empty;
            defer doms.deinit(p.gpa);
            for (0..vs.len) |i| {
                try doms.append(p.gpa, try p.mk_int(@as(i64, f.lo) + @as(i64, @intCast(i))));
            }
            break :blk try p.mk_fcn_pairs(doms.items, vs);
        },
        .fcn_pairs => blk: {
            var doms: std.ArrayList(ValueId) = .empty;
            defer doms.deinit(p.gpa);
            var rngs: std.ArrayList(ValueId) = .empty;
            defer rngs.deinit(p.gpa);
            var i: usize = 0;
            while (i + 1 < vs.len) : (i += 2) {
                try doms.append(p.gpa, vs[i]);
                try rngs.append(p.gpa, vs[i + 1]);
            }
            break :blk try p.mk_fcn_pairs(doms.items, rngs.items);
        },
    };
    vals.shrinkRetainingCapacity(f.base);
    keys.shrinkRetainingCapacity(f.kbase);
    hs.items[f.handle] = .{ .val = v };
    assert(v != none);
    return v;
}

fn vos_read_rec_key(p: *ValuePool, r: *VosReader, hs: *std.ArrayList(VosHandle)) Error!StrId {
    assert(r.pos <= r.data.len);
    const b = try r.read_u8(p);
    if (b == 26) {
        const h = try r.read_nat(p);
        if (h >= hs.items.len) return p.fail("IODeserialize: invalid string handle {d}.", .{h});
        return switch (hs.items[h]) {
            .str => |s| s,
            .val => |v| if (p.tag(v) == .str_v) p.get(v).a else p.fail(
                "IODeserialize: expected string handle.",
                .{},
            ),
            .empty => p.fail("IODeserialize: empty string handle.", .{}),
        };
    }
    const h = try vos_alloc_handle(p.gpa, hs);
    const txt = try r.read_unique_str(p);
    const sid = try p.strings.intern(p.gpa, txt);
    hs.items[h] = .{ .str = sid };
    assert(sid != intern.invalid_id);
    return sid;
}

pub fn vos_decode(p: *ValuePool, bytes: []const u8) Error!ValueId {
    assert(p.consistent());
    var r: VosReader = .{ .data = bytes };
    var hs: std.ArrayList(VosHandle) = .empty;
    defer hs.deinit(p.gpa);
    var frames: std.ArrayList(VosFrame) = .empty;
    defer frames.deinit(p.gpa);
    var vals: std.ArrayList(ValueId) = .empty;
    defer vals.deinit(p.gpa);
    var keys: std.ArrayList(StrId) = .empty;
    defer keys.deinit(p.gpa);
    if (try vos_read_start(p, &r, &hs, &frames, &vals, &keys)) |v| return v;
    while (frames.items.len > 0) {
        const top = &frames.items[frames.items.len - 1];
        if (top.rem == 0) {
            const f = frames.pop().?;
            const v = try vos_finish_frame(p, f, &hs, &vals, &keys);
            if (frames.items.len == 0) return v;
            try vals.append(p.gpa, v);
            continue;
        }
        if (top.kind == .record and !top.expect_val) {
            try keys.append(p.gpa, try vos_read_rec_key(p, &r, &hs));
            top.expect_val = true;
        }
        top.rem -= 1;
        top.expect_val = false;
        if (try vos_read_start(p, &r, &hs, &frames, &vals, &keys)) |v| {
            try vals.append(p.gpa, v);
        }
    }
    assert(frames.items.len == 0);
    return p.fail("IODeserialize: empty value stream.", .{});
}

fn vos_put_u16(gpa: std.mem.Allocator, out: *std.ArrayList(u8), v: u16) Error!void {
    assert(out.items.len <= io_bytes_max);
    var b: [2]u8 = undefined;
    std.mem.writeInt(u16, &b, v, .big);
    try out.appendSlice(gpa, &b);
    assert(out.items.len >= 2);
}

fn vos_put_i32(gpa: std.mem.Allocator, out: *std.ArrayList(u8), v: i32) Error!void {
    assert(out.items.len <= io_bytes_max);
    var b: [4]u8 = undefined;
    std.mem.writeInt(i32, &b, v, .big);
    try out.appendSlice(gpa, &b);
    assert(out.items.len >= 4);
}

fn vos_put_nat(gpa: std.mem.Allocator, out: *std.ArrayList(u8), n: u32) Error!void {
    assert(n <= std.math.maxInt(i32));
    if (n <= std.math.maxInt(i16)) {
        try vos_put_u16(gpa, out, @intCast(n));
        return;
    }
    const neg: i32 = -@as(i32, @intCast(n));
    try vos_put_i32(gpa, out, neg);
    assert(out.items.len >= 4);
}

fn vos_put_unique_str(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    text: []const u8,
) Error!void {
    assert(text.len <= std.math.maxInt(i32));
    try vos_put_i32(gpa, out, -1);
    try vos_put_i32(gpa, out, 0);
    try vos_put_i32(gpa, out, @intCast(text.len));
    try out.appendSlice(gpa, text);
    assert(out.items.len >= text.len + 12);
}

const VosWriteItem = union(enum) { val: ValueId, key: StrId };

pub fn vos_encode(p: *ValuePool, root: ValueId, out: *std.ArrayList(u8)) Error!void {
    assert(p.consistent());
    assert(root != none);
    var stack: std.ArrayList(VosWriteItem) = .empty;
    defer stack.deinit(p.gpa);
    try stack.append(p.gpa, .{ .val = root });
    while (stack.pop()) |item| {
        if (item == .key) {
            try out.append(p.gpa, 3);
            try vos_put_unique_str(p.gpa, out, p.strings.get(item.key));
            continue;
        }
        try vos_encode_val(p, item.val, out, &stack);
    }
}

fn vos_encode_val(
    p: *ValuePool,
    v0: ValueId,
    out: *std.ArrayList(u8),
    stack: *std.ArrayList(VosWriteItem),
) Error!void {
    assert(v0 != none);
    assert(p.consistent());
    const v = if ((p.is_set(v0) and p.tag(v0) != .interval and p.tag(v0) != .set_enum) or
        p.is_raw_set(v0))
        try p.elems(v0)
    else
        v0;
    const e = p.get(v);
    switch (e.tag) {
        .bool_v => try out.appendSlice(p.gpa, &.{ 0, if (e.i != 0) 1 else 0 }),
        .int_v => {
            try out.append(p.gpa, 1);
            try vos_put_i32(p.gpa, out, @intCast(e.i));
        },
        .str_v => {
            try out.append(p.gpa, 3);
            try vos_put_unique_str(p.gpa, out, p.text_of(v));
        },
        .interval => {
            try out.append(p.gpa, 23);
            try vos_put_i32(p.gpa, out, @intCast(e.i));
            try vos_put_i32(p.gpa, out, @intCast(p.interval_hi(v)));
        },
        .tuple, .set_enum, .record, .fcn => try vos_encode_compound(p, v, e, out, stack),
        else => return p.fail_value("IOSerialize: cannot serialize value ", v, ""),
    }
}

fn vos_encode_compound(
    p: *ValuePool,
    v: ValueId,
    e: value.Entry,
    out: *std.ArrayList(u8),
    stack: *std.ArrayList(VosWriteItem),
) Error!void {
    assert(v != none);
    assert(e.tag == .tuple or e.tag == .set_enum or e.tag == .record or e.tag == .fcn);
    var k: u32 = e.n;
    switch (e.tag) {
        .tuple => {
            try out.append(p.gpa, 7);
            try vos_put_nat(p.gpa, out, e.n);
            while (k > 0) : (k -= 1) try stack.append(p.gpa, .{ .val = p.kid(v, k - 1) });
        },
        .set_enum => {
            try out.append(p.gpa, 5);
            try vos_put_i32(p.gpa, out, -@as(i32, @intCast(e.n)));
            while (k > 0) : (k -= 1) try stack.append(p.gpa, .{ .val = p.kid(v, k - 1) });
        },
        .record => {
            try out.append(p.gpa, 4);
            try vos_put_i32(p.gpa, out, -@as(i32, @intCast(e.n)));
            while (k > 0) : (k -= 1) {
                try stack.append(p.gpa, .{ .val = p.kid(v, e.n + k - 1) });
                try stack.append(p.gpa, .{ .key = p.kid(v, k - 1) });
            }
        },
        .fcn => {
            try out.append(p.gpa, 9);
            try vos_put_nat(p.gpa, out, e.n);
            try out.append(p.gpa, 1);
            while (k > 0) : (k -= 1) {
                try stack.append(p.gpa, .{ .val = p.kid(v, e.n + k - 1) });
                try stack.append(p.gpa, .{ .val = p.kid(v, k - 1) });
            }
        },
        else => unreachable,
    }
}

pub fn gzip_decompress(p: *ValuePool, raw: []const u8) Error![]u8 {
    assert(p.consistent());
    assert(raw.len <= io_bytes_max);
    const win = try p.gpa.alloc(u8, std.compress.flate.max_window_len);
    defer p.gpa.free(win);
    var in_r = std.Io.Reader.fixed(raw);
    var dec = std.compress.flate.Decompress.init(&in_r, .gzip, win);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(p.gpa);
    var chunk: [4096]u8 = undefined;
    while (true) {
        const n = dec.reader.readSliceShort(&chunk) catch {
            return p.fail("IODeserialize: gzip decompression failed.", .{});
        };
        if (n == 0) break;
        if (out.items.len + n > io_bytes_max) {
            return p.fail("IODeserialize: decompressed data exceeds limit.", .{});
        }
        try out.appendSlice(p.gpa, chunk[0..n]);
    }
    return out.toOwnedSlice(p.gpa);
}

pub fn gzip_compress(gpa: std.mem.Allocator, raw: []const u8) Error![]u8 {
    assert(raw.len <= io_bytes_max);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.appendSlice(gpa, &.{ 0x1f, 0x8b, 0x08, 0, 0, 0, 0, 0, 0, 0xff });
    var off: usize = 0;
    while (true) {
        const rem = raw.len - off;
        const n: u16 = @intCast(@min(rem, 65535));
        const last = (off + n == raw.len);
        try out.append(gpa, if (last) 1 else 0);
        var hdr: [4]u8 = undefined;
        std.mem.writeInt(u16, hdr[0..2], n, .little);
        std.mem.writeInt(u16, hdr[2..4], ~n, .little);
        try out.appendSlice(gpa, &hdr);
        try out.appendSlice(gpa, raw[off..][0..n]);
        off += n;
        if (last) break;
    }
    var trl: [8]u8 = undefined;
    std.mem.writeInt(u32, trl[0..4], std.hash.Crc32.hash(raw), .little);
    std.mem.writeInt(u32, trl[4..8], @truncate(raw.len), .little);
    try out.appendSlice(gpa, &trl);
    assert(out.items.len >= 18);
    return out.toOwnedSlice(gpa);
}
