//! Argument checking helpers shared by every builtin implementation.

const std = @import("std");
const assert = std.debug.assert;
const value = @import("value.zig");
const ValuePool = value.ValuePool;
const ValueId = value.ValueId;
const Error = value.Error;
const none = value.none;

// ==================================================================== argument helpers

const ord_names = [_][]const u8{ "first", "second", "third", "fourth", "fifth" };

fn indefinite_article(what: []const u8) []const u8 {
    assert(what.len > 0);
    assert(what[0] != 0);
    return switch (what[0]) {
        'a', 'e', 'i', 'o', 'u', 'A', 'E', 'I', 'O', 'U' => "an",
        else => "a",
    };
}

pub fn arg_err(p: *ValuePool, i: u32, op: []const u8, what: []const u8, v: ValueId) Error {
    assert(i < ord_names.len);
    assert(v != none);
    p.msg_reset();
    try p.msg_print(
        "The {s} argument of {s} should be {s} {s}, but instead it is:\n",
        .{ ord_names[i], op, indefinite_article(what), what },
    );
    try p.msg_val(v);
    return error.EvalFailed;
}

pub fn one_arg_err(p: *ValuePool, op: []const u8, what: []const u8, v: ValueId) Error {
    assert(op.len > 0);
    assert(v != none);
    p.msg_reset();
    try p.msg_print(
        "The argument of {s} should be {s} {s}, but instead it is:\n",
        .{ op, indefinite_article(what), what },
    );
    try p.msg_val(v);
    return error.EvalFailed;
}

pub fn int_arg(p: *ValuePool, v: ValueId, op: []const u8, i: u32) Error!i64 {
    assert(p.consistent());
    assert(v != none);
    if (p.tag(v) != .int_v) return arg_err(p, i, op, "integer", v);
    return p.int_of(v);
}

pub fn seq_arg(p: *ValuePool, v: ValueId, op: []const u8, i: u32) Error!u32 {
    assert(p.consistent());
    assert(v != none);
    if (p.tag(v) != .tuple) return arg_err(p, i, op, "sequence", v);
    return p.fcn_len(v);
}

pub fn set_arg(p: *ValuePool, v: ValueId, op: []const u8, i: u32) Error!ValueId {
    assert(p.consistent());
    assert(v != none);
    if (!p.is_set(v)) return arg_err(p, i, op, "set", v);
    return v;
}

pub fn bool_arg(p: *ValuePool, v: ValueId, op: []const u8, i: u32) Error!bool {
    assert(p.consistent());
    assert(v != none);
    if (p.tag(v) != .bool_v) return arg_err(p, i, op, "boolean", v);
    return p.bool_of(v);
}

pub fn tuple_of(p: *ValuePool, items: []const ValueId) Error!ValueId {
    assert(items.len <= std.math.maxInt(u32));
    const t = try p.mk_tuple(items);
    assert(p.tag(t) == .tuple);
    return t;
}

/// The elements of tuple `t` from `lo` (inclusive) to `hi` (exclusive) into `out`.
pub fn tuple_slice(
    p: *ValuePool,
    t: ValueId,
    lo: u32,
    hi: u32,
    out: *std.ArrayList(ValueId),
) Error!void {
    assert(lo <= hi);
    assert(hi <= p.fcn_len(t));
    if (lo == hi) return;
    try out.appendSlice(p.gpa, p.kids_slice(t)[lo..hi]);
}

pub fn set_elems(p: *ValuePool, s: ValueId, out: *std.ArrayList(ValueId)) Error!void {
    assert(p.consistent());
    const c = try p.elems(s);
    assert(p.tag(c) == .set_enum);
    if (p.elem_count(c) == 0) return;
    try out.appendSlice(p.gpa, p.set_kids_slice(c));
}

pub fn fcn_vals(p: *ValuePool, f: ValueId, out: *std.ArrayList(ValueId)) Error!void {
    assert(p.is_fcn_like(f));
    var k: u32 = 0;
    while (k < p.fcn_len(f)) : (k += 1) try out.append(p.gpa, p.fcn_val_at(f, k));
    assert(out.items.len >= p.fcn_len(f));
}
