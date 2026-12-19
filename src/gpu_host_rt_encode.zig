//! Domain-encoding helpers for `gpu_host_rt.zig`.

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const gpu_ir = @import("gpu_ir.zig");
const value = @import("value.zig");

const Id = value.ValueId;
const none = ast.invalid_id;
const WordVal = gpu_ir.WordVal;
const HostDom = gpu_ir.HostDom;

pub const CodecErr = error{ Bail, EvalFailed, OutOfMemory };

pub fn find_val_idx(p: *value.ValuePool, xs: []const Id, needle: Id) CodecErr!u64 {
    assert(needle != none);
    assert(xs.len <= 512);
    for (xs, 0..) |x, i| {
        if (x == needle or try p.value_eq(x, needle)) return @intCast(i);
    }
    return error.Bail;
}

fn push_encode(stk: anytype, sp: *usize, dom: u32, off: u16, val: Id) CodecErr!void {
    assert(sp.* <= stk.len);
    assert(val != none);
    if (sp.* >= stk.len) return error.Bail;
    stk[sp.*] = .{ .dom = dom, .off = off, .val = val };
    sp.* += 1;
}

fn push_encode_rec(
    p: *value.ValuePool,
    stk: anytype,
    sp: *usize,
    fields: []const gpu_ir.HostRecField,
    off: u16,
    val: Id,
) CodecErr!void {
    assert(fields.len > 0);
    if (p.tag(val) != .record) return error.Bail;
    const re = p.get(val);
    if (re.n != fields.len) return error.Bail;
    for (fields, 0..) |rf, i| {
        if (p.kid(val, @intCast(i)) != rf.name) return error.Bail;
        try push_encode(stk, sp, rf.dom, off + rf.rel_off, p.kid(val, @intCast(re.n + i)));
    }
    assert(sp.* <= stk.len);
}

fn push_encode_fcn(
    p: *value.ValuePool,
    stk: anytype,
    sp: *usize,
    fd: anytype,
    off: u16,
    val: Id,
) CodecErr!void {
    assert(fd.keys.len > 0);
    if (p.tag(val) != .fcn) return error.Bail;
    const fe = p.get(val);
    if (fe.n != fd.keys.len) return error.Bail;
    for (fd.keys, 0..) |k, ki| {
        var found: ?Id = null;
        for (0..fe.n) |j| {
            if (try p.value_eq(p.kid(val, @intCast(j)), k)) {
                found = p.kid(val, @intCast(fe.n + j));
                break;
            }
        }
        const fv = found orelse return error.Bail;
        try push_encode(stk, sp, fd.elem, off + @as(u16, @intCast(ki)) * fd.elem_bits, fv);
    }
    assert(sp.* <= stk.len);
}

pub fn encode_dom(
    p: *value.ValuePool,
    doms: []const HostDom,
    kind: gpu_ir.WordKind,
    root_dom: u32,
    root_off: u16,
    root_val: Id,
    word: *WordVal,
) CodecErr!void {
    assert(root_dom < doms.len);
    assert(root_val != none);
    const Task = struct { dom: u32, off: u16, val: Id };
    var stk: [256]Task = undefined;
    var sp: usize = 1;
    stk[0] = .{ .dom = root_dom, .off = root_off, .val = root_val };

    while (sp > 0) {
        sp -= 1;
        const t = stk[sp];
        const node = doms[t.dom];
        switch (node.kind) {
            .boolean => {
                if (p.tag(t.val) != .bool_v) return error.Bail;
                const b: u64 = @intFromBool(p.get(t.val).i != 0);
                word.* = gpu_ir.word_set_field(kind, word.*, t.off, 1, b);
            },
            .integer => |r| {
                if (p.tag(t.val) != .int_v) return error.Bail;
                const iv = p.int_of(t.val);
                if (iv < r.lo or iv > r.hi) return error.Bail;
                const code: u64 = @intCast(iv - r.lo);
                word.* = gpu_ir.word_set_field(kind, word.*, t.off, node.bits, code);
            },
            .enumeration => |xs| {
                const idx = try find_val_idx(p, xs, t.val);
                word.* = gpu_ir.word_set_field(kind, word.*, t.off, node.bits, idx);
            },
            .subset => |xs| {
                if (!p.is_set(t.val) or !p.enumerable(t.val)) return error.Bail;
                const set = try p.elems(t.val);
                const cnt = p.elem_count(set);
                for (0..cnt) |i| {
                    const idx = try find_val_idx(p, xs, p.elem_at(set, @intCast(i)));
                    word.* = gpu_ir.word_set_bit(kind, word.*, t.off + @as(u32, @intCast(idx)));
                }
            },
            .sequence => |sd| {
                if (p.tag(t.val) != .tuple) return error.Bail;
                const te = p.get(t.val);
                if (te.n > sd.capacity) return error.Bail;
                word.* = gpu_ir.word_set_field(kind, word.*, t.off, sd.len_bits, te.n);
                for (0..te.n) |ei| {
                    const el_off = t.off + sd.len_bits + @as(u16, @intCast(ei)) * sd.elem_bits;
                    try push_encode(&stk, &sp, sd.elem, el_off, p.kid(t.val, @intCast(ei)));
                }
            },
            .record => |fields| try push_encode_rec(p, &stk, &sp, fields, t.off, t.val),
            .function => |fd| try push_encode_fcn(p, &stk, &sp, fd, t.off, t.val),
        }
    }
}
