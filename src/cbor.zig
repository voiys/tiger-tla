//! Pure-Zig RFC 8949 canonical CBOR encoder and decoder for the `CBOR` community module.
//!
//! Strictly iterative (bounded explicit stacks, zero recursion, zero external dependencies,
//! WASM-safe). Implements canonical deterministic bytewise key/element ordering matching
//! CommunityModules `tlc2.overrides.CBOR`:
//!   - integers, booleans, UTF-8 text strings
//!   - tag 39: existing model value name
//!   - tag 258: finite set (array of bytewise-sorted unique elements)
//!   - arrays: sequences / tuples / empty functions (`1..n`)
//!   - maps: records / nonempty string-domain functions
//!   - tag 33000: general functions as an array of `[key, value]` pairs

const std = @import("std");
const assert = std.debug.assert;
const intern = @import("intern.zig");
const value = @import("value.zig");

const ValuePool = value.ValuePool;
const ValueId = value.ValueId;
const Error = value.Error;
const none = value.none;

const major_unsigned: u8 = 0;
const major_negative: u8 = 1;
const major_bytes: u8 = 2;
const major_text: u8 = 3;
const major_array: u8 = 4;
const major_map: u8 = 5;
const major_tag: u8 = 6;
const major_simple: u8 = 7;

const tag_model_value: u64 = 39;
const tag_set: u64 = 258;
const tag_function: u64 = 33000;

const max_nesting: usize = 4096;

comptime {
    assert(tag_model_value == 39);
    assert(tag_set == 258);
    assert(tag_function == 33000);
}

// ==================================================================== Encoder

const EncItem = struct {
    start: usize,
    len: usize,
    val: ValueId,
};

const EncKind = enum(u8) { seq, set, map_keys, map_vals, fcn_keys, fcn_vals };

const EncFrame = struct {
    kind: EncKind,
    buf_base: usize,
    item_base: usize,
    val_base: usize,
    val_len: usize,
    idx: usize = 0,
    cur_item_start: usize = 0,
    expect_item: bool = false,
    key_blob: ?[]u8 = null,
};

const Encoder = struct {
    p: *ValuePool,
    op: []const u8,
    buf: *std.ArrayList(u8),
    frames: std.ArrayList(EncFrame) = .empty,
    vals: std.ArrayList(ValueId) = .empty,
    items: std.ArrayList(EncItem) = .empty,

    fn deinit(self: *Encoder) void {
        assert(self.op.len > 0);
        assert(self.p.consistent());
        for (self.frames.items) |fr| {
            if (fr.key_blob) |kb| self.p.gpa.free(kb);
        }
        self.frames.deinit(self.p.gpa);
        self.vals.deinit(self.p.gpa);
        self.items.deinit(self.p.gpa);
    }

    fn run(self: *Encoder, root: ValueId) Error!void {
        assert(root != none);
        assert(self.frames.items.len == 0);
        try self.emit_or_push(root);
        while (self.frames.items.len > 0) {
            try self.step_frame();
        }
        assert(self.vals.items.len == 0);
        assert(self.items.items.len == 0);
    }

    fn step_frame(self: *Encoder) Error!void {
        assert(self.frames.items.len > 0);
        const top = &self.frames.items[self.frames.items.len - 1];
        assert(top.val_base + top.val_len <= self.vals.items.len);
        if (top.expect_item) {
            const start = top.cur_item_start;
            assert(start <= self.buf.items.len);
            const v = if (top.kind == .set) none else self.vals.items[top.val_base + top.idx - 1];
            try self.items.append(self.p.gpa, .{
                .start = start - top.buf_base,
                .len = self.buf.items.len - start,
                .val = v,
            });
            top.expect_item = false;
        }
        switch (top.kind) {
            .seq => try self.step_seq(),
            .set => try self.step_set(),
            .map_keys, .fcn_keys => try self.step_keys(),
            .map_vals, .fcn_vals => try self.step_vals(),
        }
    }

    fn step_seq(self: *Encoder) Error!void {
        assert(self.frames.items.len > 0);
        const top = &self.frames.items[self.frames.items.len - 1];
        assert(top.kind == .seq);
        if (top.idx < top.val_len) {
            const v = self.vals.items[top.val_base + top.idx];
            top.idx += 1;
            try self.emit_or_push(v);
            return;
        }
        self.vals.shrinkRetainingCapacity(top.val_base);
        _ = self.frames.pop();
    }

    fn step_set(self: *Encoder) Error!void {
        assert(self.frames.items.len > 0);
        const top = &self.frames.items[self.frames.items.len - 1];
        assert(top.kind == .set);
        if (top.idx < top.val_len) {
            const v = self.vals.items[top.val_base + top.idx];
            top.idx += 1;
            top.cur_item_start = self.buf.items.len;
            top.expect_item = true;
            try self.emit_or_push(v);
            return;
        }
        const gpa = self.p.gpa;
        const raw = try gpa.dupe(u8, self.buf.items[top.buf_base..]);
        defer gpa.free(raw);
        self.buf.shrinkRetainingCapacity(top.buf_base);
        const sl = self.items.items[top.item_base..];
        sort_enc_items(raw, sl);
        var unique: usize = 0;
        for (sl) |it| {
            if (unique == 0 or !std.mem.eql(
                u8,
                raw[it.start..][0..it.len],
                raw[sl[unique - 1].start..][0..sl[unique - 1].len],
            )) {
                sl[unique] = it;
                unique += 1;
            }
        }
        try write_head(gpa, self.buf, major_tag, tag_set);
        try write_head(gpa, self.buf, major_array, unique);
        for (sl[0..unique]) |it| {
            try self.buf.appendSlice(gpa, raw[it.start..][0..it.len]);
        }
        self.items.shrinkRetainingCapacity(top.item_base);
        self.vals.shrinkRetainingCapacity(top.val_base);
        _ = self.frames.pop();
    }

    fn step_keys(self: *Encoder) Error!void {
        assert(self.frames.items.len > 0);
        const top = &self.frames.items[self.frames.items.len - 1];
        assert(top.kind == .map_keys or top.kind == .fcn_keys);
        const n = top.val_len / 2;
        if (top.idx < n) {
            const k = self.vals.items[top.val_base + n + top.idx];
            top.idx += 1;
            top.cur_item_start = self.buf.items.len;
            top.expect_item = true;
            try self.emit_or_push(k);
            return;
        }
        const gpa = self.p.gpa;
        const blob = try gpa.dupe(u8, self.buf.items[top.buf_base..]);
        errdefer gpa.free(blob);
        self.buf.shrinkRetainingCapacity(top.buf_base);
        const sl = self.items.items[top.item_base..];
        sort_enc_items(blob, sl);
        if (top.kind == .map_keys) {
            try write_head(gpa, self.buf, major_map, sl.len);
            top.kind = .map_vals;
        } else {
            try write_head(gpa, self.buf, major_tag, tag_function);
            try write_head(gpa, self.buf, major_array, sl.len);
            top.kind = .fcn_vals;
        }
        top.key_blob = blob;
        top.idx = 0;
    }

    fn step_vals(self: *Encoder) Error!void {
        assert(self.frames.items.len > 0);
        const top = &self.frames.items[self.frames.items.len - 1];
        assert(top.kind == .map_vals or top.kind == .fcn_vals);
        const sl = self.items.items[top.item_base..];
        if (top.idx < sl.len) {
            const it = sl[top.idx];
            const blob = top.key_blob.?;
            top.idx += 1;
            if (top.kind == .fcn_vals) {
                try write_head(self.p.gpa, self.buf, major_array, 2);
            }
            try self.buf.appendSlice(self.p.gpa, blob[it.start..][0..it.len]);
            try self.emit_or_push(it.val);
            return;
        }
        if (top.key_blob) |kb| self.p.gpa.free(kb);
        top.key_blob = null;
        self.items.shrinkRetainingCapacity(top.item_base);
        self.vals.shrinkRetainingCapacity(top.val_base);
        _ = self.frames.pop();
    }

    fn emit_or_push(self: *Encoder, v: ValueId) Error!void {
        assert(v != none);
        const p = self.p;
        const e = p.get(v);
        if (self.frames.items.len >= max_nesting) {
            return p.fail("{s}: value is too deeply nested.", .{self.op});
        }
        switch (e.tag) {
            .int_v => try self.emit_int(e.i),
            .bool_v => try self.buf.append(p.gpa, if (e.i != 0) 0xf5 else 0xf4),
            .str_v => try self.emit_text(p.strings.get(e.a)),
            .model_v => {
                try write_head(p.gpa, self.buf, major_tag, tag_model_value);
                try self.emit_text(p.strings.get(e.a));
            },
            .tuple => try self.push_tuple(v, e.n),
            .record => try self.push_record(v, e.n),
            .fcn => try self.push_fcn(v, e.n),
            .lazy_fcn => {
                const dom: ValueId = @intCast(e.i);
                return self.cannot_encode(
                    "a function with the infinite domain",
                    if (dom != none) dom else v,
                );
            },
            .inf_nat, .inf_int, .inf_real, .inf_string, .any_set => {
                return self.cannot_encode("a special set constant", v);
            },
            else => try self.push_set(v),
        }
    }

    fn emit_int(self: *Encoder, n: i64) Error!void {
        assert(self.op.len > 0);
        if (n < value.tlc_int_min or n > value.tlc_int_max) {
            return self.p.fail(
                "{s} cannot encode integer {d} outside TLC's range.",
                .{ self.op, n },
            );
        }
        if (n >= 0) {
            try write_head(self.p.gpa, self.buf, major_unsigned, @intCast(n));
        } else {
            const neg: u64 = @intCast(-1 - n);
            try write_head(self.p.gpa, self.buf, major_negative, neg);
        }
    }

    fn emit_text(self: *Encoder, text: []const u8) Error!void {
        assert(self.op.len > 0);
        if (!std.unicode.utf8ValidateSlice(text)) {
            return self.p.fail(
                "{s} cannot encode a string that contains an unpaired UTF-16 surrogate.",
                .{self.op},
            );
        }
        try write_head(self.p.gpa, self.buf, major_text, text.len);
        try self.buf.appendSlice(self.p.gpa, text);
    }

    fn push_tuple(self: *Encoder, v: ValueId, n: u32) Error!void {
        assert(self.p.tag(v) == .tuple);
        assert(n == self.p.get(v).n);
        try write_head(self.p.gpa, self.buf, major_array, n);
        if (n == 0) return;
        const vbase = self.vals.items.len;
        try self.vals.appendSlice(self.p.gpa, self.p.kids_slice(v)[0..n]);
        try self.frames.append(self.p.gpa, .{
            .kind = .seq,
            .buf_base = self.buf.items.len,
            .item_base = self.items.items.len,
            .val_base = vbase,
            .val_len = n,
        });
    }

    fn push_record(self: *Encoder, v: ValueId, n: u32) Error!void {
        assert(self.p.tag(v) == .record);
        assert(n == self.p.get(v).n);
        if (n == 0) {
            try write_head(self.p.gpa, self.buf, major_array, 0);
            return;
        }
        const vbase = self.vals.items.len;
        try self.vals.ensureUnusedCapacity(self.p.gpa, @as(usize, n) * 2);
        for (0..n) |k| self.vals.appendAssumeCapacity(self.p.kid(v, n + @as(u32, @intCast(k))));
        for (0..n) |k| {
            const nm = try self.p.mk_str(self.p.kid(v, @intCast(k)));
            self.vals.appendAssumeCapacity(nm);
        }
        try self.frames.append(self.p.gpa, .{
            .kind = .map_keys,
            .buf_base = self.buf.items.len,
            .item_base = self.items.items.len,
            .val_base = vbase,
            .val_len = @as(usize, n) * 2,
        });
    }

    fn push_fcn(self: *Encoder, v: ValueId, n: u32) Error!void {
        assert(self.p.tag(v) == .fcn);
        assert(n == self.p.get(v).n);
        if (n == 0) {
            try write_head(self.p.gpa, self.buf, major_array, 0);
            return;
        }
        const dom = self.p.kids_slice(v)[0..n];
        const rng = self.p.kids_slice(v)[n .. 2 * n];
        if (try self.try_push_seq_fcn(dom, rng, n)) return;
        var all_str = true;
        for (dom) |dk| {
            if (self.p.tag(dk) != .str_v) {
                all_str = false;
                break;
            }
        }
        const vbase = self.vals.items.len;
        try self.vals.ensureUnusedCapacity(self.p.gpa, @as(usize, n) * 2);
        self.vals.appendSliceAssumeCapacity(rng);
        self.vals.appendSliceAssumeCapacity(dom);
        try self.frames.append(self.p.gpa, .{
            .kind = if (all_str) .map_keys else .fcn_keys,
            .buf_base = self.buf.items.len,
            .item_base = self.items.items.len,
            .val_base = vbase,
            .val_len = @as(usize, n) * 2,
        });
    }

    fn try_push_seq_fcn(
        self: *Encoder,
        dom: []const ValueId,
        rng: []const ValueId,
        n: u32,
    ) Error!bool {
        assert(dom.len == n and rng.len == n);
        assert(n > 0);
        const vbase = self.vals.items.len;
        try self.vals.resize(self.p.gpa, vbase + n);
        @memset(self.vals.items[vbase..], none);
        var ok = true;
        for (dom, rng) |dk, rv| {
            const de = self.p.get(dk);
            if (de.tag != .int_v or de.i < 1 or de.i > n) {
                ok = false;
                break;
            }
            const pos: usize = @intCast(de.i - 1);
            if (self.vals.items[vbase + pos] != none) {
                ok = false;
                break;
            }
            self.vals.items[vbase + pos] = rv;
        }
        if (!ok) {
            self.vals.shrinkRetainingCapacity(vbase);
            return false;
        }
        try write_head(self.p.gpa, self.buf, major_array, n);
        try self.frames.append(self.p.gpa, .{
            .kind = .seq,
            .buf_base = self.buf.items.len,
            .item_base = self.items.items.len,
            .val_base = vbase,
            .val_len = n,
        });
        return true;
    }

    fn push_set(self: *Encoder, v: ValueId) Error!void {
        const p = self.p;
        const e = p.get(v);
        if (!ValuePool.is_set_tag(e.tag)) return self.cannot_encode("a value", v);
        assert(ValuePool.is_set_tag(e.tag));
        const src = if (e.tag == .set_enum) v else blk: {
            if (!e.fin) return self.cannot_encode("an infinite set", v);
            break :blk try p.elems(v);
        };
        const n = p.get(src).n;
        if (n == 0) {
            try write_head(p.gpa, self.buf, major_tag, tag_set);
            try write_head(p.gpa, self.buf, major_array, 0);
            return;
        }
        const vbase = self.vals.items.len;
        try self.vals.appendSlice(p.gpa, p.kids_slice(src)[0..n]);
        try self.frames.append(p.gpa, .{
            .kind = .set,
            .buf_base = self.buf.items.len,
            .item_base = self.items.items.len,
            .val_base = vbase,
            .val_len = n,
        });
    }

    fn cannot_encode(self: *Encoder, kind: []const u8, v: ValueId) Error {
        assert(kind.len > 0);
        assert(v != none);
        const p = self.p;
        p.msg_reset();
        try p.msg_print("{s} cannot encode {s}:\n", .{ self.op, kind });
        try p.msg_val(v);
        return error.EvalFailed;
    }
};

fn sort_enc_items(blob: []const u8, items: []EncItem) void {
    assert(items.len <= std.math.maxInt(u32));
    assert(blob.len <= std.math.maxInt(u32));
    const Ctx = struct {
        b: []const u8,
        pub fn lessThan(c: @This(), a: EncItem, b: EncItem) bool {
            return std.mem.order(
                u8,
                c.b[a.start..][0..a.len],
                c.b[b.start..][0..b.len],
            ) == .lt;
        }
    };
    std.mem.sort(EncItem, items, Ctx{ .b = blob }, Ctx.lessThan);
}

fn write_head(gpa: std.mem.Allocator, out: *std.ArrayList(u8), major: u8, n: u64) Error!void {
    assert(major <= 7);
    const ib: u8 = major << 5;
    if (n < 24) {
        try out.append(gpa, ib | @as(u8, @intCast(n)));
    } else if (n <= 0xff) {
        try out.appendSlice(gpa, &.{ ib | 24, @intCast(n) });
    } else if (n <= 0xffff) {
        try out.appendSlice(gpa, &.{ ib | 25, @intCast(n >> 8), @intCast(n & 0xff) });
    } else if (n <= 0xffff_ffff) {
        try out.appendSlice(gpa, &.{
            ib | 26,
            @intCast((n >> 24) & 0xff),
            @intCast((n >> 16) & 0xff),
            @intCast((n >> 8) & 0xff),
            @intCast(n & 0xff),
        });
    } else {
        var b: [9]u8 = undefined;
        b[0] = ib | 27;
        std.mem.writeInt(u64, b[1..9], n, .big);
        try out.appendSlice(gpa, &b);
    }
    assert(out.items.len > 0);
}

/// Encodes `v` into canonical RFC 8949 CBOR bytes appended to `out`.
pub fn encode_bytes(
    p: *ValuePool,
    v: ValueId,
    op: []const u8,
    out: *std.ArrayList(u8),
) Error!void {
    assert(v != none);
    assert(op.len > 0);
    var enc: Encoder = .{ .p = p, .op = op, .buf = out };
    defer enc.deinit();
    try enc.run(v);
}

// ==================================================================== Decoder

const DecKind = enum(u8) { array, set, map, fcn33000 };

const DecFrame = struct {
    kind: DecKind,
    start_byte: usize,
    val_base: usize,
    expected: usize,
    read: usize = 0,
    need_pair_head: bool = false,
};

const Decoder = struct {
    p: *ValuePool,
    in: []const u8,
    prefix: []const u8,
    pos: usize = 0,
    owed: usize = 0,
    frames: std.ArrayList(DecFrame) = .empty,
    vals: std.ArrayList(ValueId) = .empty,

    const fcn_complaint = "tag 33000 must enclose an array of [key, value] arrays";

    fn deinit(self: *Decoder) void {
        assert(self.prefix.len > 0);
        assert(self.p.consistent());
        self.frames.deinit(self.p.gpa);
        self.vals.deinit(self.p.gpa);
    }

    fn run(self: *Decoder) Error!ValueId {
        assert(self.frames.items.len == 0);
        assert(self.vals.items.len == 0);
        if (try self.read_item()) |leaf| {
            try self.vals.append(self.p.gpa, leaf);
        }
        while (self.frames.items.len > 0) {
            try self.step_frame();
        }
        assert(self.vals.items.len == 1);
        if (self.pos != self.in.len) {
            return self.err(self.pos, "there are bytes after the first CBOR data item");
        }
        return self.vals.items[0];
    }

    fn step_frame(self: *Decoder) Error!void {
        assert(self.frames.items.len > 0);
        const top = &self.frames.items[self.frames.items.len - 1];
        assert(top.read <= top.expected);
        if (top.read == top.expected) {
            const built = try self.finish_frame(top.*);
            self.vals.shrinkRetainingCapacity(top.val_base);
            _ = self.frames.pop();
            try self.vals.append(self.p.gpa, built);
            return;
        }
        if (top.kind == .fcn33000 and top.need_pair_head) {
            self.owed -= 1;
            const pair_n = try self.array_head(top.start_byte, fcn_complaint);
            if (pair_n != 2) return self.err(top.start_byte, fcn_complaint);
            self.owed += 2;
            top.need_pair_head = false;
        }
        self.owed -= 1;
        top.read += 1;
        if (top.kind == .fcn33000 and (top.read % 2) == 0 and top.read < top.expected) {
            top.need_pair_head = true;
        }
        if (try self.read_item()) |leaf| {
            try self.vals.append(self.p.gpa, leaf);
        }
    }

    fn read_item(self: *Decoder) Error!?ValueId {
        assert(self.pos <= self.in.len);
        const start = self.pos;
        const ib = try self.initial();
        const major = ib >> 5;
        const ai = ib & 0x1f;
        if (major == major_simple) return try self.decode_simple(start, ai);
        const arg = try self.argument(start, major, ai);
        return switch (major) {
            major_unsigned, major_negative => try self.decode_int(
                start,
                arg,
                major == major_negative,
            ),
            major_bytes => self.err(start, "a byte string has no TLA+ counterpart"),
            major_text => try self.p.mk_str_text(try self.decode_text(start, arg)),
            major_array => blk: {
                const n = try self.count(start, arg, 1);
                if (n == 0) break :blk self.p.empty_tuple;
                try self.push_frame(.array, start, n);
                self.owed += n;
                break :blk null;
            },
            major_map => blk: {
                const n = try self.count(start, arg, 2);
                if (n == 0) break :blk self.p.empty_tuple;
                try self.push_frame(.map, start, n * 2);
                self.owed += n * 2;
                break :blk null;
            },
            major_tag => try self.decode_tag(start, arg),
            else => unreachable,
        };
    }

    fn push_frame(self: *Decoder, kind: DecKind, start: usize, expected: usize) Error!void {
        assert(expected > 0);
        if (self.frames.items.len >= max_nesting) {
            return self.err(start, "CBOR nesting is too deep");
        }
        try self.frames.append(self.p.gpa, .{
            .kind = kind,
            .start_byte = start,
            .val_base = self.vals.items.len,
            .expected = expected,
            .need_pair_head = kind == .fcn33000,
        });
    }

    fn decode_simple(self: *Decoder, start: usize, ai: u8) Error!ValueId {
        assert(start < self.in.len);
        assert(ai <= 31);
        return switch (ai) {
            20 => self.p.mk_bool(false),
            21 => self.p.mk_bool(true),
            22 => self.err(start, "null has no TLA+ counterpart"),
            23 => self.err(start, "undefined has no TLA+ counterpart"),
            25, 26, 27 => self.err(start, "TLC cannot represent a floating-point number"),
            28, 29, 30, 31 => self.not_well_formed(start),
            else => self.err(start, "a CBOR simple value has no TLA+ counterpart"),
        };
    }

    fn decode_int(self: *Decoder, start: usize, arg: u64, negative: bool) Error!ValueId {
        assert(start < self.in.len);
        assert(self.prefix.len > 0);
        if (arg > @as(u64, @intCast(value.tlc_int_max))) {
            if (negative) {
                const mag: u128 = @as(u128, arg) + 1;
                return self.p.fail(
                    "{s}: the integer -{d} is outside TLC's range " ++
                        "-2147483648..2147483647 at byte {d}.",
                    .{ self.prefix, mag, start },
                );
            }
            return self.p.fail(
                "{s}: the integer {d} is outside TLC's range " ++
                    "-2147483648..2147483647 at byte {d}.",
                .{ self.prefix, arg, start },
            );
        }
        const v: i64 = if (negative) -1 - @as(i64, @intCast(arg)) else @intCast(arg);
        return self.p.mk_int(v);
    }

    fn decode_text(self: *Decoder, start: usize, len_arg: u64) Error![]const u8 {
        assert(start < self.in.len);
        const n = try self.count(start, len_arg, 1);
        const slice = self.in[self.pos..][0..n];
        if (!std.unicode.utf8ValidateSlice(slice)) {
            return self.err(start, "a text string is not valid UTF-8");
        }
        self.pos += n;
        assert(self.pos <= self.in.len);
        return slice;
    }

    fn decode_tag(self: *Decoder, start: usize, tag: u64) Error!?ValueId {
        assert(start < self.in.len);
        if (tag == tag_model_value) {
            const at = self.pos;
            const ib = try self.initial();
            if ((ib >> 5) != major_text) {
                return self.err(start, "tag 39 must enclose a text string");
            }
            const name = try self.decode_text(at, try self.argument(at, major_text, ib & 0x1f));
            return try self.lookup_model_value(start, name);
        }
        if (tag == tag_set) {
            const n = try self.array_head(start, "tag 258 must enclose an array");
            if (n == 0) return self.p.empty_set;
            try self.push_frame(.set, start, n);
            self.owed += n;
            return null;
        }
        if (tag == tag_function) {
            const n = try self.array_head(start, fcn_complaint);
            if (n == 0) return self.p.empty_tuple;
            try self.push_frame(.fcn33000, start, n * 2);
            self.owed += n;
            return null;
        }
        return self.p.fail(
            "{s}: tag {d} has no TLA+ counterpart at byte {d}.",
            .{ self.prefix, tag, start },
        );
    }

    fn lookup_model_value(self: *Decoder, start: usize, name: []const u8) Error!ValueId {
        assert(start < self.in.len);
        const p = self.p;
        if (p.strings.lookup(name)) |sid| {
            if (sid < p.model_vals.items.len and p.model_vals.items[sid] != none) {
                return p.model_vals.items[sid];
            }
        }
        return p.fail(
            "{s}: the model value {s} is not defined in the model at byte {d}. " ++
                "Declare it in the .cfg or create it with TLCExt!TLCModelValue(\"{s}\").",
            .{ self.prefix, name, start, name },
        );
    }

    fn finish_frame(self: *Decoder, fr: DecFrame) Error!ValueId {
        assert(fr.read == fr.expected);
        const sl = self.vals.items[fr.val_base..][0..fr.expected];
        return switch (fr.kind) {
            .array => self.p.mk_tuple(sl),
            .set => self.build_set(fr.start_byte, sl),
            .map, .fcn33000 => self.build_fcn(fr.start_byte, sl),
        };
    }

    fn build_set(self: *Decoder, start: usize, items: []const ValueId) Error!ValueId {
        assert(items.len > 0);
        const order = try self.distinct_order(start, items, "element");
        defer self.p.gpa.free(order);
        const sorted = try self.p.gpa.alloc(ValueId, items.len);
        defer self.p.gpa.free(sorted);
        for (order, 0..) |ix, k| sorted[k] = items[ix];
        return self.p.mk_set_sorted(.scratch, sorted);
    }

    fn build_fcn(self: *Decoder, start: usize, pairs: []const ValueId) Error!ValueId {
        assert(pairs.len > 0 and (pairs.len % 2) == 0);
        const n = pairs.len / 2;
        const gpa = self.p.gpa;
        const keys = try gpa.alloc(ValueId, n);
        defer gpa.free(keys);
        const vals = try gpa.alloc(ValueId, n);
        defer gpa.free(vals);
        for (0..n) |i| {
            keys[i] = pairs[2 * i];
            vals[i] = pairs[2 * i + 1];
        }
        const order = try self.distinct_order(start, keys, "key");
        defer gpa.free(order);
        const skeys = try gpa.alloc(ValueId, n);
        defer gpa.free(skeys);
        const svals = try gpa.alloc(ValueId, n);
        defer gpa.free(svals);
        for (order, 0..) |ix, k| {
            skeys[k] = keys[ix];
            svals[k] = vals[ix];
        }
        return canonical_fcn_value(self.p, skeys, svals);
    }

    fn distinct_order(
        self: *Decoder,
        start: usize,
        items: []const ValueId,
        what: []const u8,
    ) Error![]u32 {
        assert(items.len > 0);
        assert(what.len > 0);
        const gpa = self.p.gpa;
        const order = try gpa.alloc(u32, items.len);
        errdefer gpa.free(order);
        for (order, 0..) |*slot, i| slot.* = @intCast(i);
        try self.sort_indices(start, items, order, what);
        var k: usize = 1;
        while (k < order.len) : (k += 1) {
            const cmp = try self.cmp_checked(start, items, order[k - 1], order[k], what);
            if (cmp == .eq) {
                return self.dup_err(start, what, items[order[k]]);
            }
        }
        return order;
    }

    fn sort_indices(
        self: *Decoder,
        start: usize,
        items: []const ValueId,
        order: []u32,
        what: []const u8,
    ) Error!void {
        assert(order.len == items.len);
        const n = order.len;
        if (n < 2) return;
        const tmp = try self.p.gpa.alloc(u32, n);
        defer self.p.gpa.free(tmp);
        var width: usize = 1;
        while (width < n) : (width *= 2) {
            var lo: usize = 0;
            while (lo < n) : (lo += 2 * width) {
                const mid = @min(lo + width, n);
                const hi = @min(lo + 2 * width, n);
                var i = lo;
                var j = mid;
                var o = lo;
                while (i < mid and j < hi) : (o += 1) {
                    const ord = try self.cmp_checked(start, items, order[j], order[i], what);
                    if (ord == .lt) {
                        tmp[o] = order[j];
                        j += 1;
                    } else {
                        tmp[o] = order[i];
                        i += 1;
                    }
                }
                while (i < mid) : (i += 1) {
                    tmp[o] = order[i];
                    o += 1;
                }
                while (j < hi) : (j += 1) {
                    tmp[o] = order[j];
                    o += 1;
                }
            }
            @memcpy(order, tmp);
        }
        assert(width >= n);
    }

    fn cmp_checked(
        self: *Decoder,
        start: usize,
        items: []const ValueId,
        i: u32,
        j: u32,
        what: []const u8,
    ) Error!std.math.Order {
        assert(i < items.len and j < items.len);
        return self.p.value_cmp(items[i], items[j]) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => {
                const lo = @min(i, j);
                const hi = @max(i, j);
                self.p.msg_reset();
                try self.p.msg_print("{s}: TLC cannot compare the {s}s ", .{ self.prefix, what });
                try self.p.msg_val(items[lo]);
                try self.p.msg_text(" and ");
                try self.p.msg_val(items[hi]);
                try self.p.msg_print(" at byte {d}.", .{start});
                return error.EvalFailed;
            },
        };
    }

    fn dup_err(self: *Decoder, start: usize, what: []const u8, v: ValueId) Error {
        assert(v != none);
        assert(what.len > 0);
        self.p.msg_reset();
        try self.p.msg_print("{s}: the {s} ", .{ self.prefix, what });
        try self.p.msg_val(v);
        try self.p.msg_print(" occurs twice at byte {d}.", .{start});
        return error.EvalFailed;
    }

    fn array_head(self: *Decoder, start: usize, complaint: []const u8) Error!usize {
        assert(complaint.len > 0);
        const at = self.pos;
        const ib = try self.initial();
        if ((ib >> 5) != major_array) return self.err(start, complaint);
        return self.count(at, try self.argument(at, major_array, ib & 0x1f), 1);
    }

    fn initial(self: *Decoder) Error!u8 {
        assert(self.pos <= self.in.len);
        if (self.pos == self.in.len) {
            return self.err(self.pos, "the input ends inside a CBOR data item");
        }
        const b = self.in[self.pos];
        self.pos += 1;
        return b;
    }

    fn argument(self: *Decoder, start: usize, major: u8, ai: u8) Error!u64 {
        assert(major <= 7 and ai <= 31);
        if (ai < 24) return ai;
        if (ai == 31 and major >= major_bytes and major <= major_map) {
            return self.err(start, "indefinite-length items are not supported");
        }
        if (ai > 27) return self.not_well_formed(start);
        const size: usize = @as(usize, 1) << @intCast(ai - 24);
        if (self.in.len - self.pos < size) {
            return self.err(start, "the input ends inside a CBOR data item");
        }
        var arg: u64 = 0;
        for (self.in[self.pos..][0..size]) |b| arg = (arg << 8) | b;
        self.pos += size;
        return arg;
    }

    fn count(self: *Decoder, start: usize, n: u64, min_bytes: usize) Error!usize {
        assert(min_bytes >= 1);
        assert(self.pos <= self.in.len);
        const rem = self.in.len - self.pos;
        if (self.owed > rem or n > (rem - self.owed) / min_bytes) {
            return self.err(start, "the input ends inside a CBOR data item");
        }
        return @intCast(n);
    }

    fn not_well_formed(self: *Decoder, start: usize) Error {
        assert(start < self.in.len);
        return self.p.fail(
            "{s}: the initial byte 0x{x:0>2} is not well-formed at byte {d}.",
            .{ self.prefix, self.in[start], start },
        );
    }

    fn err(self: *Decoder, offset: usize, problem: []const u8) Error {
        assert(problem.len > 0);
        return self.p.fail("{s}: {s} at byte {d}.", .{ self.prefix, problem, offset });
    }
};

fn canonical_fcn_value(
    p: *ValuePool,
    keys: []const ValueId,
    vals: []const ValueId,
) Error!ValueId {
    assert(keys.len == vals.len);
    assert(keys.len > 0);
    var is_seq = true;
    for (keys, 0..) |k, idx| {
        const ke = p.get(k);
        if (ke.tag != .int_v or ke.i != @as(i64, @intCast(idx + 1))) {
            is_seq = false;
            break;
        }
    }
    if (is_seq) return p.mk_tuple(vals);
    var all_str = true;
    for (keys) |k| {
        if (p.tag(k) != .str_v) {
            all_str = false;
            break;
        }
    }
    if (all_str) {
        const names = try p.gpa.alloc(intern.StrId, keys.len);
        defer p.gpa.free(names);
        for (keys, 0..) |k, i| names[i] = p.str_of(k);
        return p.mk_record_sorted(.scratch, names, vals);
    }
    return p.mk_fcn_sorted(.scratch, keys, vals);
}

/// Decodes a single RFC 8949 CBOR data item from `in` into a normalized TLA+ value.
pub fn decode_bytes(p: *ValuePool, in: []const u8, prefix: []const u8) Error!ValueId {
    assert(p.consistent());
    assert(prefix.len > 0);
    var dec: Decoder = .{ .p = p, .in = in, .prefix = prefix };
    defer dec.deinit();
    return dec.run();
}

// ==================================================================== tests

const testing = std.testing;

test "cbor: canonical RFC 8949 golden round-trip and error checks" {
    var strings: intern.StringPool = undefined;
    try strings.init_in_place(testing.allocator);
    defer strings.deinit(testing.allocator);
    var pool: ValuePool = undefined;
    try pool.init_in_place(testing.allocator, &strings);
    defer pool.deinit();

    const mv = try pool.mk_model(try strings.intern(testing.allocator, "ModelValue"));
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(testing.allocator);

    // Set {100, -1, 10} -> bytewise order 10 (0a), 100 (18 64), -1 (20)
    const s = try pool.mk_set(&.{
        try pool.mk_int(100),
        try pool.mk_int(-1),
        try pool.mk_int(10),
    });
    try encode_bytes(&pool, s, "ToCBOR", &buf);
    const want_set = [_]u8{ 0xd9, 0x01, 0x02, 0x83, 0x0a, 0x18, 0x64, 0x20 };
    try testing.expectEqualSlices(u8, &want_set, buf.items);
    const dec_s = try decode_bytes(&pool, buf.items, "FromCBOR");
    try testing.expect(try pool.value_eq(s, dec_s));

    // Model value tag 39
    buf.clearRetainingCapacity();
    try encode_bytes(&pool, mv, "ToCBOR", &buf);
    const dec_mv = try decode_bytes(&pool, buf.items, "FromCBOR");
    try testing.expect(try pool.value_eq(mv, dec_mv));

    // Deeply nested array (513 levels) with zero recursion
    var deep: std.ArrayList(u8) = .empty;
    defer deep.deinit(testing.allocator);
    try deep.appendNTimes(testing.allocator, 0x81, 513);
    try deep.append(testing.allocator, 0x00);
    const dec_deep = try decode_bytes(&pool, deep.items, "FromCBOR");
    buf.clearRetainingCapacity();
    try encode_bytes(&pool, dec_deep, "ToCBOR", &buf);
    try testing.expectEqualSlices(u8, deep.items, buf.items);

    // Malformed giant array rejected before allocating
    try testing.expectError(
        error.EvalFailed,
        decode_bytes(&pool, &.{ 0x9a, 0x7f, 0xff, 0xff, 0xff }, "FromCBOR"),
    );
    try testing.expectEqualStrings(
        "FromCBOR: the input ends inside a CBOR data item at byte 0.",
        pool.error_text(),
    );
}
