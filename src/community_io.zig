//! IOUtils builtins: environment, process execution, `Serialize` and Java `String.format`.

const std = @import("std");
const assert = std.debug.assert;
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");
const ValuePool = value.ValuePool;
const ValueId = value.ValueId;
const Error = value.Error;
const Ctx = stdlib.Ctx;
const none = value.none;
const community_util = @import("community_util.zig");

const append_unquoted = community_util.append_unquoted;
const argv_max = community_util.argv_max;
const exec_record = community_util.exec_record;
const field = community_util.field;
const hosted = community_util.hosted;
const io_bytes_max = community_util.io_bytes_max;

// ==================================================================== IOUtils

/// Java's `Integer.parseInt`, as IOUtils!atoi applies it.
pub fn atoi(p: *ValuePool, v: ValueId) Error!ValueId {
    assert(v != none);
    assert(p.consistent());
    if (p.tag(v) == .str_v) {
        const text = p.text_of(v);
        // Java accepts one optional sign and decimal digits only (Zig would also take `1_0`).
        const signed = text.len > 0 and (text[0] == '+' or text[0] == '-');
        const digits = text[@intFromBool(signed)..];
        var ok = digits.len > 0;
        for (digits) |c| ok = ok and std.ascii.isDigit(c);
        if (ok) {
            if (std.fmt.parseInt(i32, text, 10)) |n| return p.mk_int(n) else |_| {}
        }
    }
    return stdlib.one_arg_err(p, "atoi", "string", v);
}

/// The Io for file access: the host's, else the process-wide one Zig's start code set up
/// (an evaluator built without `init_in_place_io` still reads and writes files).
pub fn io_of(ctx: *Ctx, op: []const u8) Error!std.Io {
    comptime assert(hosted);
    assert(op.len > 0);
    return ctx.io orelse std.Io.Threaded.global_single_threaded.io();
}

/// The process environment that Zig's start code recorded (main's own Io may not carry it).
fn environ_map(gpa: std.mem.Allocator) error{OutOfMemory}!?std.process.Environ.Map {
    comptime assert(hosted);
    const t = std.Options.debug_threaded_io orelse return null;
    const env = t.environ.process_environ;
    const map = std.process.Environ.createMap(env, gpa) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
    assert(map.count() <= std.math.maxInt(u32));
    return map;
}

/// `IOEnv`: the environment as a record from variable names to strings.
pub fn io_env(ctx: *Ctx) Error!ValueId {
    const p = ctx.pool;
    assert(p.consistent());
    var map = try environ_map(p.gpa) orelse return p.fail("IOEnv: the process environment " ++
        "is not available on this platform.", .{});
    defer map.deinit();
    var keys: std.ArrayList(ValueId) = .empty;
    defer keys.deinit(p.gpa);
    var vals: std.ArrayList(ValueId) = .empty;
    defer vals.deinit(p.gpa);
    var it = map.iterator();
    while (it.next()) |entry| {
        try keys.append(p.gpa, try p.mk_str_text(entry.key_ptr.*));
        try vals.append(p.gpa, try p.mk_str_text(entry.value_ptr.*));
    }
    assert(keys.items.len == map.count());
    return p.mk_fcn_pairs(keys.items, vals.items);
}

/// Java's `String.format` for the specifiers TLC's IO operators meet: `%s`, `%S`, `%n$s`, `%%`
/// and `%n` (every argument is already a string).
pub fn java_format(
    p: *ValuePool,
    template: []const u8,
    params: []const []const u8,
    out: *std.ArrayList(u8),
) Error!void {
    assert(params.len <= argv_max);
    var next: usize = 0;
    var i: usize = 0;
    while (i < template.len) : (i += 1) {
        const c = template[i];
        if (c != '%') {
            try out.append(p.gpa, c);
            continue;
        }
        if (i + 1 >= template.len) return p.fail("Bad format string \"{s}\".", .{template});
        var j = i + 1;
        while (j < template.len and std.ascii.isDigit(template[j])) j += 1;
        var index: ?usize = null;
        if (j > i + 1 and j < template.len and template[j] == '$') {
            index = std.fmt.parseInt(usize, template[i + 1 .. j], 10) catch null;
            j += 1;
        } else j = i + 1;
        if (j >= template.len) return p.fail("Bad format string \"{s}\".", .{template});
        switch (template[j]) {
            '%' => try out.append(p.gpa, '%'),
            'n' => try out.append(p.gpa, '\n'),
            's', 'S' => {
                const k = if (index) |x| x -| 1 else blk: {
                    next += 1;
                    break :blk next - 1;
                };
                if (k >= params.len or index == @as(?usize, 0)) return p.fail(
                    "Format specifier '{s}' has no argument.",
                    .{template[i .. j + 1]},
                );
                const start = out.items.len;
                try out.appendSlice(p.gpa, params[k]);
                const text = out.items[start..];
                if (template[j] == 'S') _ = std.ascii.upperString(text, text);
            },
            else => return p.fail(
                "Unsupported format specifier '{s}' in \"{s}\".",
                .{ template[i .. j + 1], template },
            ),
        }
        i = j;
    }
    assert(i >= template.len);
}

/// The strings of sequence `seq` (`IOExec`'s command): every element must be a string.
fn string_items(
    p: *ValuePool,
    seq: ValueId,
    op: []const u8,
    out: *std.ArrayList([]const u8),
) Error!void {
    assert(seq != none);
    assert(op.len > 0);
    if (p.tag(seq) != .tuple and seq != p.empty_tuple) {
        return stdlib.one_arg_err(p, op, "sequence", seq);
    }
    const n = if (seq == p.empty_tuple) 0 else p.fcn_len(seq);
    if (n > argv_max) return p.fail("{s}: more than {d} arguments.", .{ op, argv_max });
    var k: u32 = 0;
    while (k < n) : (k += 1) {
        const item = p.kid(seq, k);
        if (p.tag(item) != .str_v) return stdlib.one_arg_err(p, op, "sequence", item);
        try out.append(p.gpa, p.text_of(item));
    }
}

/// IOExec, IOEnvExec, IOExecTemplate and IOEnvExecTemplate: runs a command (each template
/// element formatted with `params`), with `env` (a record, or none) added to the environment.
pub fn io_exec(
    ctx: *Ctx,
    env: ValueId,
    cmd: ValueId,
    params: ValueId,
    op: []const u8,
) Error!ValueId {
    const p = ctx.pool;
    assert(cmd != none);
    assert(op.len > 0);
    _ = try io_of(ctx, op);
    var arena = std.heap.ArenaAllocator.init(p.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const argv = try exec_argv(p, a, cmd, params, op);
    var map = try environ_map(a) orelse std.process.Environ.Map.init(a);
    if (env != none) try add_env(p, env, op, &map);
    // The host's Io may not be able to spawn processes (main's single-threaded one has no
    // allocator), so a process gets an Io of its own, with the environment to search PATH.
    const parent: std.process.Environ = if (std.Options.debug_threaded_io) |t|
        t.environ.process_environ
    else
        .empty;
    var threaded = std.Io.Threaded.init(p.gpa, .{ .async_limit = .nothing, .environ = parent });
    defer threaded.deinit();
    const run = std.process.run(a, threaded.io(), .{
        .argv = argv,
        .environ_map = &map,
        .stdout_limit = .limited(io_bytes_max),
        .stderr_limit = .limited(io_bytes_max),
    }) catch |err| return p.fail(
        "{s}: Cannot run program \"{s}\": {s}",
        .{ op, argv[0], @errorName(err) },
    );
    const code: i64 = switch (run.term) {
        .exited => |c| c,
        .signal => |sig| 128 + @as(i64, @backingInt(sig)),
        .stopped => |sig| 128 + @as(i64, @backingInt(sig)),
        .unknown => |u| u,
    };
    return exec_record(p, code, run.stdout, run.stderr);
}

/// The command line of an IOExec operator in `a` (copied: string pool text moves when the pool
/// grows), each element formatted with `params` when there are any.
pub fn exec_argv(
    p: *ValuePool,
    a: std.mem.Allocator,
    cmd: ValueId,
    params: ValueId,
    op: []const u8,
) Error![]const []const u8 {
    assert(cmd != none);
    assert(op.len > 0);
    var items: std.ArrayList([]const u8) = .empty;
    defer items.deinit(p.gpa);
    try string_items(p, cmd, op, &items);
    if (items.items.len == 0) return p.fail("{s}: the sequence is empty.", .{op});
    var values: std.ArrayList([]const u8) = .empty;
    defer values.deinit(p.gpa);
    if (params != none) try string_items(p, params, op, &values);
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(p.gpa);
    const argv = try a.alloc([]const u8, items.items.len);
    for (items.items, argv) |item, *arg| {
        text.clearRetainingCapacity();
        if (params == none) {
            try text.appendSlice(p.gpa, item);
        } else try java_format(p, item, values.items, &text);
        arg.* = try a.dupe(u8, text.items);
    }
    return argv;
}

/// Adds the fields of record `env` to `map` (values as TLC's `toUnquotedString`).
fn add_env(p: *ValuePool, env: ValueId, op: []const u8, map: *std.process.Environ.Map) Error!void {
    assert(env != none);
    assert(op.len > 0);
    if (p.tag(env) != .record) return stdlib.one_arg_err(p, op, "record", env);
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(p.gpa);
    var k: u32 = 0;
    while (k < p.fcn_len(env)) : (k += 1) {
        text.clearRetainingCapacity();
        try append_unquoted(p, p.fcn_val_at(env, k), &text);
        try map.put(p.strings.get(p.kid(env, k)), text.items);
    }
}

const WriteMode = enum { truncate, append, create_new, overwrite };

/// Why writing or reading `path` failed, as the Java exception TLC reports would read.
pub fn java_io_error(
    p: *ValuePool,
    err: anyerror,
    path: []const u8,
    out: *std.ArrayList(u8),
) Error!void {
    assert(p.consistent());
    const start = out.items.len;
    const text = switch (err) {
        error.FileNotFound => "java.nio.file.NoSuchFileException: ",
        error.PathAlreadyExists => "java.nio.file.FileAlreadyExistsException: ",
        error.AccessDenied, error.PermissionDenied => "java.nio.file.AccessDeniedException: ",
        else => "java.io.IOException: ",
    };
    try out.appendSlice(p.gpa, text);
    try out.appendSlice(p.gpa, path);
    if (std.mem.eql(u8, text, "java.io.IOException: ")) {
        try out.print(p.gpa, " ({s})", .{@errorName(err)});
    }
    assert(out.items.len > start);
}

/// Writes `bytes` to `path` (relative to the working directory, as for TLC's JVM).
pub fn write_file(io: std.Io, path: []const u8, bytes: []const u8, mode: WriteMode) !void {
    if (path.len == 0) return error.FileNotFound;
    assert(path.len > 0);
    assert(bytes.len <= std.math.maxInt(u32));
    const dir = std.Io.Dir.cwd();
    var file = switch (mode) {
        .truncate => try dir.createFile(io, path, .{ .truncate = true }),
        .append, .overwrite => try dir.createFile(io, path, .{ .truncate = false }),
        .create_new => try dir.createFile(io, path, .{ .exclusive = true }),
    };
    defer file.close(io);
    const offset: u64 = if (mode == .append) try file.length(io) else 0;
    try file.writePositionalAll(io, bytes, offset);
}

pub fn read_file(io: std.Io, gpa: std.mem.Allocator, path: []const u8) ![]u8 {
    if (path.len == 0) return error.FileNotFound;
    assert(path.len > 0);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(io_bytes_max));
    assert(bytes.len <= io_bytes_max);
    return bytes;
}

/// The Java `StandardOpenOption`s of IOUtils!Serialize as one write mode.
fn open_mode(p: *ValuePool, options: ValueId) Error!?WriteMode {
    assert(options != none);
    if (options == p.empty_tuple) return .truncate;
    if (p.tag(options) != .tuple) return null;
    var truncate = false;
    var append = false;
    var create_new = false;
    var k: u32 = 0;
    while (k < p.fcn_len(options)) : (k += 1) {
        const o = p.kid(options, k);
        if (p.tag(o) != .str_v) return null;
        const t = p.text_of(o);
        if (std.mem.eql(u8, t, "TRUNCATE_EXISTING")) truncate = true;
        if (std.mem.eql(u8, t, "APPEND")) append = true;
        if (std.mem.eql(u8, t, "CREATE_NEW")) create_new = true;
    }
    assert(k == p.fcn_len(options));
    if (create_new) return .create_new;
    if (append) return .append;
    return if (truncate) .truncate else .overwrite;
}

pub fn utf8_charset(text: []const u8) bool {
    assert(text.len <= std.math.maxInt(u32));
    const names = [_][]const u8{ "UTF-8", "UTF8", "US-ASCII", "ASCII" };
    for (names) |n| {
        assert(n.len > 0);
        if (std.ascii.eqlIgnoreCase(n, text)) return true;
    }
    return false;
}

pub fn latin1_charset(text: []const u8) bool {
    assert(text.len <= std.math.maxInt(u32));
    const names = [_][]const u8{ "ISO-8859-1", "ISO8859-1", "ISO8859_1", "LATIN1", "LATIN-1" };
    for (names) |n| {
        assert(n.len > 0);
        if (std.ascii.eqlIgnoreCase(n, text)) return true;
    }
    return false;
}

pub fn latin1_to_utf8(gpa: std.mem.Allocator, raw: []const u8) ![]u8 {
    assert(raw.len <= io_bytes_max);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.ensureTotalCapacity(gpa, raw.len);
    for (raw) |b| {
        if (b < 0x80) {
            try out.append(gpa, b);
        } else {
            try out.append(gpa, 0xC0 | (b >> 6));
            try out.append(gpa, 0x80 | (b & 0x3F));
        }
    }
    assert(out.items.len >= raw.len);
    return out.toOwnedSlice(gpa);
}

/// `Serialize(payload, path, [format |-> "TXT", charset |-> c, openOptions |-> o])`.
pub fn serialize_txt(ctx: *Ctx, payload: ValueId, path: ValueId, opts: ValueId) Error!ValueId {
    const p = ctx.pool;
    assert(payload != none);
    assert(path != none);
    assert(opts != none);
    const io = try io_of(ctx, "Serialize");
    const bad = "Serialize error invalid parameters: ";
    const format = try field(p, opts, "format") orelse return exec_record(p, 1, "", bad);
    if (p.tag(format) != .str_v or !std.mem.eql(u8, p.text_of(format), "TXT")) {
        return p.fail("Serialize: only the \"TXT\" format is supported (TLC falls back to " ++
            "the TLA+ definition, which it cannot evaluate).", .{});
    }
    const charset = try field(p, opts, "charset") orelse return exec_record(p, 1, "", bad);
    const options = try field(p, opts, "openOptions") orelse return exec_record(p, 1, "", bad);
    const mode = try open_mode(p, options);
    const types_ok = p.tag(payload) == .str_v and p.tag(path) == .str_v and
        p.tag(charset) == .str_v and mode != null;
    if (!types_ok) return exec_record(p, 1, "", bad ++ "java.lang.ClassCastException");
    var msg: std.ArrayList(u8) = .empty;
    defer msg.deinit(p.gpa);
    try msg.appendSlice(p.gpa, "Serialize error writing to the file: ");
    if (!utf8_charset(p.text_of(charset))) {
        try msg.print(p.gpa, "java.nio.charset.UnsupportedCharsetException: {s}", .{
            p.text_of(charset),
        });
        return exec_record(p, 1, "", msg.items);
    }
    assert(p.text_of(path).len <= std.math.maxInt(u32));
    write_file(io, p.text_of(path), p.text_of(payload), mode.?) catch |err| {
        try java_io_error(p, err, p.text_of(path), &msg);
        return exec_record(p, 1, "", msg.items);
    };
    return exec_record(p, 0, "Finish writing to the file with success!", "");
}
