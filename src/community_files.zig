//! IOSerialize/IODeserialize, CSV, Json and CBOR file builtins.

const std = @import("std");
const assert = std.debug.assert;
const cbor = @import("cbor.zig");
const intern = @import("intern.zig");
const mem_util = @import("mem_util.zig");
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");
const ValuePool = value.ValuePool;
const ValueId = value.ValueId;
const Error = value.Error;
const StrId = intern.StrId;
const Fn = stdlib.Fn;
const Ctx = stdlib.Ctx;
const none = value.none;
const community_io = @import("community_io.zig");
const community_json = @import("community_json.zig");
const community_util = @import("community_util.zig");
const community_vos = @import("community_vos.zig");

const exec_argv = community_io.exec_argv;
const io_of = community_io.io_of;
const java_format = community_io.java_format;
const java_io_error = community_io.java_io_error;
const latin1_charset = community_io.latin1_charset;
const latin1_to_utf8 = community_io.latin1_to_utf8;
const read_file = community_io.read_file;
const utf8_charset = community_io.utf8_charset;
const write_file = community_io.write_file;
const json_parse = community_json.json_parse;
const append_value = community_util.append_value;
const exec_record = community_util.exec_record;
const field = community_util.field;
const io_bytes_max = community_util.io_bytes_max;
const name_id = community_util.name_id;
const str_arg = community_util.str_arg;
const gzip_compress = community_vos.gzip_compress;
const gzip_decompress = community_vos.gzip_decompress;
const vos_decode = community_vos.vos_decode;
const vos_encode = community_vos.vos_encode;

pub fn io_serialize(ctx: *Ctx, val: ValueId, path_v: ValueId, compress_v: ValueId) Error!ValueId {
    const p = ctx.pool;
    assert(val != none);
    assert(path_v != none);
    assert(compress_v != none);
    const io = try io_of(ctx, "IOSerialize");
    if (p.tag(path_v) != .str_v) {
        return p.fail_value("IOSerialize path must be a string, got ", path_v, "");
    }
    if (p.tag(compress_v) != .bool_v) {
        return p.fail_value("IOSerialize compress flag must be BOOLEAN, got ", compress_v, "");
    }
    var raw: std.ArrayList(u8) = .empty;
    defer raw.deinit(p.gpa);
    try vos_encode(p, val, &raw);
    const compress = p.bool_of(compress_v);
    const payload = if (compress) try gzip_compress(p.gpa, raw.items) else raw.items;
    defer if (compress) p.gpa.free(payload);
    write_file(io, p.text_of(path_v), payload, .truncate) catch |err| {
        return p.fail("IOSerialize failed on {s}: {s}", .{ p.text_of(path_v), @errorName(err) });
    };
    return p.mk_bool(true);
}

pub fn io_deserialize(ctx: *Ctx, path_v: ValueId, compress_v: ValueId) Error!ValueId {
    const p = ctx.pool;
    assert(path_v != none);
    assert(compress_v != none);
    const io = try io_of(ctx, "IODeserialize");
    if (p.tag(path_v) != .str_v) {
        return p.fail_value("IODeserialize path must be a string, got ", path_v, "");
    }
    if (p.tag(compress_v) != .bool_v) {
        return p.fail_value("IODeserialize compress flag must be BOOLEAN, got ", compress_v, "");
    }
    const raw = read_file(io, p.gpa, p.text_of(path_v)) catch |err| {
        return p.fail("IODeserialize failed on {s}: {s}", .{ p.text_of(path_v), @errorName(err) });
    };
    defer p.gpa.free(raw);
    const compress = p.bool_of(compress_v);
    const data = if (compress) try gzip_decompress(p, raw) else raw;
    defer if (compress) p.gpa.free(data);
    return vos_decode(p, data);
}

/// `Deserialize(path, [format |-> "TXT", charset |-> c])`.
pub fn deserialize_txt(ctx: *Ctx, path: ValueId, opts: ValueId) Error!ValueId {
    const p = ctx.pool;
    assert(path != none);
    assert(opts != none);
    const io = try io_of(ctx, "Deserialize");
    const bad = "Deserialize error invalid parameters: ";
    const format = try field(p, opts, "format") orelse return exec_record(p, 1, "", bad);
    if (p.tag(format) != .str_v or !std.mem.eql(u8, p.text_of(format), "TXT")) {
        return p.fail("Deserialize: only the \"TXT\" format is supported (TLC falls back to " ++
            "the TLA+ definition, which it cannot evaluate).", .{});
    }
    const charset = try field(p, opts, "charset") orelse return exec_record(p, 1, "", bad);
    if (p.tag(path) != .str_v or p.tag(charset) != .str_v) {
        return exec_record(p, 1, "", bad ++ "java.lang.ClassCastException");
    }
    var msg: std.ArrayList(u8) = .empty;
    defer msg.deinit(p.gpa);
    try msg.appendSlice(p.gpa, "Deserialize error reading from the file: ");
    const cs_name = p.text_of(charset);
    const is_latin1 = latin1_charset(cs_name);
    if (!utf8_charset(cs_name) and !is_latin1) {
        try msg.print(p.gpa, "java.nio.charset.UnsupportedCharsetException: {s}", .{cs_name});
        return exec_record(p, 1, "", msg.items);
    }
    const bytes = read_file(io, p.gpa, p.text_of(path)) catch |err| {
        try java_io_error(p, err, p.text_of(path), &msg);
        return exec_record(p, 1, "", msg.items);
    };
    defer p.gpa.free(bytes);
    assert(bytes.len <= io_bytes_max);
    if (is_latin1) {
        const text = try latin1_to_utf8(p.gpa, bytes);
        defer p.gpa.free(text);
        return exec_record(p, 0, text, "");
    }
    return exec_record(p, 0, bytes, "");
}

// ==================================================================== CSV

/// `CSVWrite(template, params, path)`: appends `String.format(template, params)` and a newline
/// (each parameter in its TLA+ form, strings quoted).
pub fn csv_write(ctx: *Ctx, template: ValueId, params: ValueId, path: ValueId) Error!ValueId {
    const p = ctx.pool;
    assert(template != none);
    assert(params != none);
    assert(path != none);
    const io = try io_of(ctx, "CSVWrite");
    const tmpl = try str_arg(p, template, "CSVWrite", 0);
    const file = try str_arg(p, path, "CSVWrite", 2);
    if (p.tag(params) != .tuple and params != p.empty_tuple) {
        return stdlib.one_arg_err(p, "CSVWrite", "sequence", params);
    }
    var arena = std.heap.ArenaAllocator.init(p.gpa);
    defer arena.deinit();
    var texts: std.ArrayList([]const u8) = .empty;
    defer texts.deinit(p.gpa);
    const n = if (params == p.empty_tuple) 0 else p.fcn_len(params);
    var k: u32 = 0;
    while (k < n) : (k += 1) {
        var one: std.ArrayList(u8) = .empty;
        defer one.deinit(p.gpa);
        try append_value(p, p.kid(params, k), &one);
        try texts.append(p.gpa, try arena.allocator().dupe(u8, one.items));
    }
    var line: std.ArrayList(u8) = .empty;
    defer line.deinit(p.gpa);
    try java_format(p, tmpl, texts.items, &line);
    try line.append(p.gpa, '\n');
    try append_or_fail(p, io, file, line.items, "CSVWrite");
    assert(line.items.len > 0);
    return p.mk_bool(true);
}

fn append_or_fail(
    p: *ValuePool,
    io: std.Io,
    path: []const u8,
    bytes: []const u8,
    op: []const u8,
) Error!void {
    assert(op.len > 0);
    assert(bytes.len > 0);
    if (path.len == 0) return p.fail("{s}: the file name is empty.", .{op});
    write_file(io, path, bytes, .append) catch |err| {
        var msg: std.ArrayList(u8) = .empty;
        defer msg.deinit(p.gpa);
        try java_io_error(p, err, path, &msg);
        return p.fail("{s} failed: {s}", .{ op, msg.items });
    };
}

/// `CSVWriteRecord(record, delim, headers, path)`.
pub fn csv_write_record(ctx: *Ctx, args: []const ValueId) Error!ValueId {
    assert(args.len == 4);
    const p = ctx.pool;
    const io = try io_of(ctx, "CSVWriteRecord");
    const rec = args[0];
    if (p.tag(rec) != .record) return stdlib.one_arg_err(p, "CSVWriteRecord", "record", rec);
    const delim = try str_arg(p, args[1], "CSVWriteRecord", 1);
    const headers = try stdlib.bool_arg(p, args[2], "CSVWriteRecord", 2);
    const path = try str_arg(p, args[3], "CSVWriteRecord", 3);
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(p.gpa);
    const n = p.fcn_len(rec);
    if (headers) {
        var k: u32 = 0;
        while (k < n) : (k += 1) {
            if (k > 0) try text.appendSlice(p.gpa, delim);
            try text.appendSlice(p.gpa, p.strings.get(p.kid(rec, k)));
        }
        try text.append(p.gpa, '\n');
    }
    var k: u32 = 0;
    while (k < n) : (k += 1) {
        if (k > 0) try text.appendSlice(p.gpa, delim);
        try append_value(p, p.fcn_val_at(rec, k), &text);
    }
    try text.append(p.gpa, '\n');
    assert(text.items.len > 0);
    try append_or_fail(p, io, path, text.items, "CSVWriteRecord");
    return p.mk_bool(true);
}

/// `CSVRead(columns, delim, path)`: one record per line, fields named by `columns`; `<<>>` when
/// the file does not exist.
pub fn csv_read(ctx: *Ctx, columns: ValueId, delim_v: ValueId, path_v: ValueId) Error!ValueId {
    const p = ctx.pool;
    assert(columns != none);
    assert(delim_v != none);
    assert(path_v != none);
    const io = try io_of(ctx, "CSVRead");
    var arena = std.heap.ArenaAllocator.init(p.gpa);
    defer arena.deinit();
    // Copies: the cells interned below may move the string pool's text.
    const names = try exec_argv(p, arena.allocator(), columns, none, "CSVRead");
    const delim = try arena.allocator().dupe(u8, try str_arg(p, delim_v, "CSVRead", 1));
    const path = try arena.allocator().dupe(u8, try str_arg(p, path_v, "CSVRead", 2));
    if (delim.len == 0) return p.fail("CSVRead: the delimiter is empty.", .{});
    const bytes = read_file(io, p.gpa, path) catch |err| switch (err) {
        error.FileNotFound => return p.empty_tuple,
        error.OutOfMemory => return error.OutOfMemory,
        else => return p.fail("CSVRead failed on {s}: {s}", .{ path, @errorName(err) }),
    };
    defer p.gpa.free(bytes);
    var rows: std.ArrayList(ValueId) = .empty;
    defer rows.deinit(p.gpa);
    var ids: std.ArrayList(StrId) = .empty;
    defer ids.deinit(p.gpa);
    for (names) |n| try ids.append(p.gpa, try name_id(p, n));
    var vals: std.ArrayList(ValueId) = .empty;
    defer vals.deinit(p.gpa);
    var lines = std.mem.splitScalar(u8, bytes, '\n');
    while (lines.next()) |raw| {
        if (lines.peek() == null and raw.len == 0) break;
        const line = std.mem.trimEnd(u8, raw, "\r");
        vals.clearRetainingCapacity();
        var cells = std.mem.splitSequence(u8, line, delim);
        while (cells.next()) |cell| try vals.append(p.gpa, try p.mk_str_text(cell));
        if (vals.items.len != ids.items.len or ids.items.len == 0) return p.fail(
            "CSVRead: a line of {s} has {d} fields, but {d} columns are named.",
            .{ path, vals.items.len, ids.items.len },
        );
        try rows.append(p.gpa, try p.mk_record(ids.items, vals.items));
    }
    assert(rows.items.len <= bytes.len + 1);
    return p.mk_tuple(rows.items);
}

/// `CSVRecords(path)`: the number of lines of the file (0 when it does not exist).
pub fn csv_records(ctx: *Ctx, path_v: ValueId) Error!ValueId {
    const p = ctx.pool;
    assert(path_v != none);
    const io = try io_of(ctx, "CSVRecords");
    const path = try str_arg(p, path_v, "CSVRecords", 0);
    const bytes = read_file(io, p.gpa, path) catch |err| switch (err) {
        error.FileNotFound => return p.mk_int(0),
        error.OutOfMemory => return error.OutOfMemory,
        else => return p.fail("CSVRecords failed on {s}: {s}", .{ path, @errorName(err) }),
    };
    defer p.gpa.free(bytes);
    var lines: i64 = @intCast(std.mem.count(u8, bytes, "\n"));
    if (bytes.len > 0 and bytes[bytes.len - 1] != '\n') lines += 1;
    assert(bytes.len == 0 or lines >= 1);
    return p.mk_int(lines);
}

// ==================================================================== Json

/// `JsonSerialize(path, v)` writes `ToJson(v)`; `ndJsonSerialize(path, seq)` one `ToJson` line
/// per element.
pub fn json_serialize(ctx: *Ctx, id: Fn, path_v: ValueId, v: ValueId) Error!ValueId {
    const p = ctx.pool;
    assert(id == .json_serialize or id == .nd_json_serialize);
    assert(path_v != none);
    assert(v != none);
    const op: []const u8 = if (id == .json_serialize) "JsonSerialize" else "ndJsonSerialize";
    const io = try io_of(ctx, op);
    // A copy: `to_json` interns its result, which may move the string pool's text.
    const path = try p.gpa.dupe(u8, try str_arg(p, path_v, op, 0));
    defer p.gpa.free(path);
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(p.gpa);
    if (id == .json_serialize) {
        if (!p.is_fcn_like(v)) return stdlib.arg_err(p, 1, op, "sequence or record", v);
        try text.appendSlice(p.gpa, p.text_of(try stdlib.to_json(p, v, .to_json)));
    } else {
        if (p.tag(v) != .tuple and v != p.empty_tuple) {
            return stdlib.arg_err(p, 1, op, "sequence", v);
        }
        const n = if (v == p.empty_tuple) 0 else p.fcn_len(v);
        var k: u32 = 0;
        while (k < n) : (k += 1) {
            try text.appendSlice(p.gpa, p.text_of(try stdlib.to_json(p, p.kid(v, k), .to_json)));
            try text.append(p.gpa, '\n');
        }
    }
    if (std.fs.path.dirname(path)) |parent| mem_util.ensure_dir_path(io, parent) catch |err|
        return p.fail("{s} failed on {s}: {s}", .{ op, path, @errorName(err) });
    write_file(io, path, text.items, .truncate) catch |err|
        return p.fail("{s} failed on {s}: {s}", .{ op, path, @errorName(err) });
    return p.mk_bool(true);
}

/// `JsonDeserialize(path)` / `ndJsonDeserialize(path)` (one document per non-blank line).
pub fn json_deserialize(ctx: *Ctx, id: Fn, path_v: ValueId) Error!ValueId {
    const p = ctx.pool;
    assert(id == .json_deserialize or id == .nd_json_deserialize);
    const op: []const u8 = if (id == .json_deserialize) "JsonDeserialize" else "ndJsonDeserialize";
    const io = try io_of(ctx, op);
    const path = try str_arg(p, path_v, op, 0);
    const bytes = read_file(io, p.gpa, path) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        return p.fail("{s} failed on {s}: {s}", .{ op, path, @errorName(err) });
    };
    defer p.gpa.free(bytes);
    if (id == .json_deserialize) return json_parse(p, bytes);
    var docs: std.ArrayList(ValueId) = .empty;
    defer docs.deinit(p.gpa);
    var lines = std.mem.splitScalar(u8, bytes, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0) continue;
        try docs.append(p.gpa, try json_parse(p, line));
    }
    assert(docs.items.len <= bytes.len);
    return p.mk_tuple(docs.items);
}

// ==================================================================== CBOR

pub fn to_cbor(p: *ValuePool, v: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(v != none);
    var bytes: std.ArrayList(u8) = .empty;
    defer bytes.deinit(p.gpa);
    try cbor.encode_bytes(p, v, "ToCBOR", &bytes);
    const elems = try p.gpa.alloc(ValueId, bytes.items.len);
    defer p.gpa.free(elems);
    for (bytes.items, 0..) |b, i| elems[i] = try p.mk_int(b);
    return p.mk_tuple(elems);
}

fn cbor_extract_bytes(p: *ValuePool, v: ValueId, out: *std.ArrayList(u8)) Error!bool {
    assert(p.consistent());
    assert(v != none);
    const e = p.get(v);
    if (e.tag == .tuple) {
        try out.ensureUnusedCapacity(p.gpa, e.n);
        for (p.kids_slice(v)[0..e.n]) |el| {
            const ee = p.get(el);
            if (ee.tag != .int_v or ee.i < 0 or ee.i > 255) return false;
            out.appendAssumeCapacity(@intCast(ee.i));
        }
        return true;
    }
    if (e.tag == .record and e.n == 0) return true;
    if (e.tag == .fcn) {
        if (e.n == 0) return true;
        try out.resize(p.gpa, e.n);
        var seen = try p.gpa.alloc(bool, e.n);
        defer p.gpa.free(seen);
        @memset(seen, false);
        const dom = p.kids_slice(v)[0..e.n];
        const rng = p.kids_slice(v)[e.n .. 2 * e.n];
        for (dom, rng) |dk, rv| {
            const de = p.get(dk);
            const re = p.get(rv);
            if (de.tag != .int_v or de.i < 1 or de.i > e.n) return false;
            if (re.tag != .int_v or re.i < 0 or re.i > 255) return false;
            const pos: usize = @intCast(de.i - 1);
            if (seen[pos]) return false;
            seen[pos] = true;
            out.items[pos] = @intCast(re.i);
        }
        return true;
    }
    return false;
}

pub fn from_cbor(p: *ValuePool, v: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(v != none);
    var bytes: std.ArrayList(u8) = .empty;
    defer bytes.deinit(p.gpa);
    if (!try cbor_extract_bytes(p, v, &bytes)) {
        return stdlib.one_arg_err(p, "FromCBOR", "sequence of integers in 0..255", v);
    }
    return cbor.decode_bytes(p, bytes.items, "FromCBOR");
}

pub fn cbor_serialize(ctx: *Ctx, path_v: ValueId, v: ValueId) Error!ValueId {
    const p = ctx.pool;
    assert(path_v != none);
    assert(v != none);
    const io = try io_of(ctx, "CBORSerialize");
    if (p.tag(path_v) != .str_v) {
        return stdlib.arg_err(p, 0, "CBORSerialize", "string", path_v);
    }
    const path = try p.gpa.dupe(u8, p.text_of(path_v));
    defer p.gpa.free(path);
    var bytes: std.ArrayList(u8) = .empty;
    defer bytes.deinit(p.gpa);
    // Encode the entire value before touching the filesystem so refused values leave files intact.
    try cbor.encode_bytes(p, v, "CBORSerialize", &bytes);
    if (std.fs.path.dirname(path)) |parent| mem_util.ensure_dir_path(io, parent) catch |err|
        return p.fail("CBORSerialize failed on {s}: {s}", .{ path, @errorName(err) });
    write_file(io, path, bytes.items, .truncate) catch |err|
        return p.fail("CBORSerialize could not write {s}: {s}.", .{ path, @errorName(err) });
    return p.mk_bool(true);
}

pub fn cbor_deserialize(ctx: *Ctx, path_v: ValueId) Error!ValueId {
    const p = ctx.pool;
    assert(path_v != none);
    const io = try io_of(ctx, "CBORDeserialize");
    if (p.tag(path_v) != .str_v) {
        return stdlib.one_arg_err(p, "CBORDeserialize", "string", path_v);
    }
    const path = try p.gpa.dupe(u8, p.text_of(path_v));
    defer p.gpa.free(path);
    const bytes = read_file(io, p.gpa, path) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        if (err == error.FileNotFound) {
            return p.fail("CBORDeserialize could not read {s}: the file does not exist.", .{path});
        }
        return p.fail("CBORDeserialize could not read {s}: {s}.", .{ path, @errorName(err) });
    };
    defer p.gpa.free(bytes);
    const prefix = try std.fmt.allocPrint(p.gpa, "CBORDeserialize could not read {s}", .{path});
    defer p.gpa.free(prefix);
    return cbor.decode_bytes(p, bytes, prefix);
}
