//! Constants and value helpers shared by the community builtins (records, fields, text append).

const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const build_options = @import("build_options");
const intern = @import("intern.zig");
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");
const ValuePool = value.ValuePool;
const ValueId = value.ValueId;
const Error = value.Error;
const StrId = intern.StrId;
const none = value.none;

/// Files, processes and the environment exist only on a hosted CLI/test build (not SDK/WASM);
/// elsewhere the IO operators are compiled out and fail when called.
pub const hosted = builtin.target.os.tag != .freestanding and !builtin.target.cpu.arch.isWasm() and
    build_options.enable_hosted_io;

/// Bytes an IO operator reads from one file or one process stream.
pub const io_bytes_max: usize = 64 << 20;

/// Nesting depth of a JSON document or an SVG element tree.
pub const nesting_max: u32 = 1 << 16;

/// Simple paths `SimplePath` may produce.
pub const simple_paths_max: u32 = 1 << 22;

/// Arguments of one process an IOExec operator starts.
pub const argv_max: u32 = 1 << 12;

comptime {
    assert(io_bytes_max <= std.math.maxInt(u32));
    assert(nesting_max < simple_paths_max);
}

// ==================================================================== value helpers

pub fn str_arg(p: *ValuePool, v: ValueId, op: []const u8, i: u32) Error![]const u8 {
    assert(p.consistent());
    assert(v != none);
    if (p.tag(v) != .str_v) return stdlib.arg_err(p, i, op, "string", v);
    return p.text_of(v);
}

pub fn name_id(p: *ValuePool, text: []const u8) Error!StrId {
    assert(text.len > 0);
    const sid = p.str_of(try p.mk_str_text(text));
    assert(std.mem.eql(u8, p.strings.get(sid), text));
    return sid;
}

/// A record from field names and values in any order.
pub fn record(p: *ValuePool, names: []const []const u8, vals: []const ValueId) Error!ValueId {
    assert(names.len == vals.len);
    assert(names.len > 0);
    assert(names.len <= 8);
    var ids: [8]StrId = undefined;
    for (names, 0..) |n, k| ids[k] = try name_id(p, n);
    return p.mk_record(ids[0..names.len], vals);
}

/// Field `name` of record (or string-keyed function) `rec`, or null.
pub fn field(p: *ValuePool, rec: ValueId, name: []const u8) Error!?ValueId {
    assert(rec != none);
    assert(name.len > 0);
    if (!p.is_fcn_like(rec)) return null;
    const sid = p.strings.lookup(name) orelse return null;
    const k = try p.fcn_find(rec, try p.mk_str(sid)) orelse return null;
    return p.fcn_val_at(rec, k);
}

pub fn int_field(p: *ValuePool, rec: ValueId, name: []const u8, op: []const u8) Error!i64 {
    assert(rec != none);
    assert(op.len > 0);
    const v = try field(p, rec, name) orelse none;
    if (v != none and p.tag(v) == .int_v) return p.int_of(v);
    p.msg_reset();
    try p.msg_print("{s} needs a record with an integer field {s}, but got:\n", .{ op, name });
    try p.msg_val(rec);
    return error.EvalFailed;
}

/// `[exitValue |-> code, stdout |-> out, stderr |-> err]`, as IOUtils reports a command.
pub fn exec_record(p: *ValuePool, code: i64, out: []const u8, err: []const u8) Error!ValueId {
    assert(out.len <= io_bytes_max);
    assert(err.len <= io_bytes_max);
    const vals = [_]ValueId{ try p.mk_int(code), try p.mk_str_text(out), try p.mk_str_text(err) };
    return record(p, &.{ "exitValue", "stdout", "stderr" }, &vals);
}

/// TLC's `toString` of a value (strings keep their quotes), appended to `out`.
pub fn append_value(p: *ValuePool, v: ValueId, out: *std.ArrayList(u8)) Error!void {
    assert(v != none);
    const start = out.items.len;
    try p.format_value(v, out);
    assert(out.items.len > start);
}

/// TLC's `toUnquotedString`: a string's text, any other value's TLA+ form.
pub fn append_unquoted(p: *ValuePool, v: ValueId, out: *std.ArrayList(u8)) Error!void {
    assert(v != none);
    assert(p.consistent());
    if (p.tag(v) == .str_v) return out.appendSlice(p.gpa, p.text_of(v));
    return append_value(p, v, out);
}
