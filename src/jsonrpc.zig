//! Shared JSON-RPC 2.0 plumbing for the LSP, DAP and MCP servers: `Content-Length` framing and
//! the tolerant accessors for `std.json.Value` request parameters. Pure memory/reader/writer
//! code (WASM-safe, zero host I/O).
const std = @import("std");
const assert = std.debug.assert;
const lsp_text = @import("lsp_text.zig");

/// Largest accepted message body.
pub const max_message_bytes: usize = 16 * 1024 * 1024;
/// Most header lines read before the blank line that ends them.
pub const max_headers: u32 = 64;
/// Longest accepted header line.
pub const max_header_len: usize = 4096;

const content_length_header = "Content-Length:";

/// Reads one `Content-Length` framed message body. `first`, when set, is a byte of the first
/// header line that the caller already consumed while sniffing the framing.
pub fn read_content_length_message(
    gpa: std.mem.Allocator,
    reader: *std.Io.Reader,
    first: ?u8,
) ![]u8 {
    assert(first == null or (first.? != '\r' and first.? != '\n'));
    var content_len: ?usize = null;
    var header_line: std.ArrayList(u8) = .empty;
    defer header_line.deinit(gpa);
    var headers_seen: u32 = 0;
    while (headers_seen < max_headers) : (headers_seen += 1) {
        header_line.clearRetainingCapacity();
        if (headers_seen == 0) {
            if (first) |b| try header_line.append(gpa, b);
        }
        var saw_nl = false;
        while (header_line.items.len < max_header_len) {
            const b = try reader.takeByte();
            if (b == '\n') {
                saw_nl = true;
                break;
            }
            if (b != '\r') try header_line.append(gpa, b);
        }
        if (!saw_nl) return error.InvalidHeader;
        if (header_line.items.len == 0) break;
        if (std.ascii.startsWithIgnoreCase(header_line.items, content_length_header)) {
            const raw = std.mem.trim(u8, header_line.items[content_length_header.len..], " \t");
            content_len = std.fmt.parseUnsigned(usize, raw, 10) catch return error.InvalidHeader;
        }
    }
    const len = content_len orelse return error.MissingContentLength;
    assert(headers_seen <= max_headers);
    if (len == 0 or len > max_message_bytes) return error.MessageTooLarge;
    const buf = try gpa.alloc(u8, len);
    errdefer gpa.free(buf);
    try reader.readSliceAll(buf);
    assert(buf.len == len);
    return buf;
}

/// Reads one `Content-Length` framed message body from the start of a message.
pub fn read_framed_message(gpa: std.mem.Allocator, reader: *std.Io.Reader) ![]u8 {
    assert(reader.seek <= reader.end);
    const buf = try read_content_length_message(gpa, reader, null);
    assert(buf.len > 0);
    assert(buf.len <= max_message_bytes);
    return buf;
}

/// Writes `msg` with a `Content-Length` header (the caller flushes).
pub fn write_framed_message(writer: *std.Io.Writer, msg: []const u8) !void {
    assert(msg.len <= max_message_bytes);
    assert(msg.len > 0);
    try writer.print("Content-Length: {d}\r\n\r\n", .{msg.len});
    try writer.writeAll(msg);
}

/// The JSON body of `raw`, which may still carry a `Content-Length` header block.
pub fn strip_content_length(raw: []const u8) []const u8 {
    assert(raw.len <= max_message_bytes);
    const trimmed = std.mem.trimStart(u8, raw, " \t\r\n");
    if (!std.ascii.startsWithIgnoreCase(trimmed, content_length_header)) return trimmed;
    const sep = std.mem.indexOf(u8, trimmed, "\r\n\r\n") orelse
        (std.mem.indexOf(u8, trimmed, "\n\n") orelse return trimmed);
    const off: usize = if (trimmed[sep] == '\r') sep + 4 else sep + 2;
    assert(off <= trimmed.len);
    return trimmed[off..];
}

/// Appends a success response for request `id` (nothing for a notification without one).
pub fn push_result(
    gpa: std.mem.Allocator,
    id: ?std.json.Value,
    result_json: []const u8,
    out_msgs: *std.ArrayList([]u8),
) !void {
    assert(result_json.len > 0);
    assert(out_msgs.items.len <= 1024);
    const req_id = id orelse return;
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(gpa);
    try buf.appendSlice(gpa, "{\"jsonrpc\":\"2.0\",\"id\":");
    try append_json_id(gpa, &buf, req_id);
    try buf.appendSlice(gpa, ",\"result\":");
    try buf.appendSlice(gpa, result_json);
    try buf.append(gpa, '}');
    try out_msgs.append(gpa, try buf.toOwnedSlice(gpa));
}

/// Appends an error response with `code` and `msg` (`id` is null when the request had none).
pub fn push_error(
    gpa: std.mem.Allocator,
    id: ?std.json.Value,
    code: i32,
    msg: []const u8,
    out_msgs: *std.ArrayList([]u8),
) !void {
    assert(msg.len > 0);
    assert(code < 0);
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(gpa);
    try buf.appendSlice(gpa, "{\"jsonrpc\":\"2.0\",\"id\":");
    try append_json_id(gpa, &buf, id orelse .null);
    try buf.print(gpa, ",\"error\":{{\"code\":{d},\"message\":", .{code});
    try lsp_text.append_json_string(gpa, &buf, msg);
    try buf.appendSlice(gpa, "}}");
    try out_msgs.append(gpa, try buf.toOwnedSlice(gpa));
}

/// Parses one JSON-RPC 2.0 request from `raw_input` (bare or `Content-Length` framed) and hands
/// it to `server.dispatch(id, method, params, out_msgs)`; protocol errors are answered with
/// `push_error`. `server` also provides `gpa`.
pub fn handle_request(
    server: anytype,
    raw_input: []const u8,
    out_msgs: *std.ArrayList([]u8),
) !void {
    assert(raw_input.len <= max_message_bytes);
    assert(out_msgs.items.len <= 1024);
    const body = strip_content_length(raw_input);
    var parsed = std.json.parseFromSlice(std.json.Value, server.gpa, body, .{}) catch {
        try push_error(server.gpa, null, -32700, "Parse error", out_msgs);
        return;
    };
    defer parsed.deinit();
    if (parsed.value != .object) {
        try push_error(server.gpa, null, -32600, "Invalid Request", out_msgs);
        return;
    }
    const obj = parsed.value.object;
    const id = obj.get("id");
    const method_val = obj.get("method") orelse {
        if (id != null) try push_error(server.gpa, id, -32600, "Missing method", out_msgs);
        return;
    };
    if (method_val != .string or method_val.string.len == 0) {
        try push_error(server.gpa, id, -32600, "Invalid method", out_msgs);
        return;
    }
    try server.dispatch(id, method_val.string, obj.get("params"), out_msgs);
}

/// Serves `Content-Length` framed messages: each payload read from `reader` goes to
/// `handle(ctx, payload, &out_msgs)` and every message it produces is written back framed.
/// Returns at end of input or once `exit_flag` (a field of `ctx`) is set.
pub fn serve_framed(
    gpa: std.mem.Allocator,
    ctx: anytype,
    comptime handle: anytype,
    exit_flag: *const bool,
    reader: *std.Io.Reader,
    writer: *std.Io.Writer,
) !void {
    assert(!exit_flag.*);
    var out_msgs: std.ArrayList([]u8) = .empty;
    defer out_msgs.deinit(gpa);
    while (!exit_flag.*) {
        const payload = read_framed_message(gpa, reader) catch |err| switch (err) {
            error.EndOfStream => break,
            else => return err,
        };
        defer gpa.free(payload);
        out_msgs.clearRetainingCapacity();
        defer {
            for (out_msgs.items) |m| gpa.free(m);
            out_msgs.clearRetainingCapacity();
        }
        try handle(ctx, payload, &out_msgs);
        for (out_msgs.items) |msg| try write_framed_message(writer, msg);
        try writer.flush();
    }
}

/// Runs `handle(server, raw_input, &msgs)` and returns every message it produced as one JSON
/// array `[...]` (owned by the caller). `server` provides `gpa`; used by the WASM and test
/// entry points of the LSP and DAP servers.
pub fn handle_batch(server: anytype, comptime handle: anytype, raw_input: []const u8) ![]u8 {
    assert(raw_input.len <= max_message_bytes);
    var msgs: std.ArrayList([]u8) = .empty;
    defer {
        for (msgs.items) |m| server.gpa.free(m);
        msgs.deinit(server.gpa);
    }
    try handle(server, raw_input, &msgs);
    assert(msgs.items.len <= 1024);
    return join_json_array(server.gpa, msgs.items);
}

/// `msgs` joined as a JSON array `[a,b,...]` (owned by the caller).
pub fn join_json_array(gpa: std.mem.Allocator, msgs: []const []u8) ![]u8 {
    assert(msgs.len <= 1024);
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(gpa);
    try buf.append(gpa, '[');
    for (msgs, 0..) |m, i| {
        if (i > 0) try buf.append(gpa, ',');
        try buf.appendSlice(gpa, m);
    }
    try buf.append(gpa, ']');
    assert(buf.items.len >= 2);
    return buf.toOwnedSlice(gpa);
}

/// Appends a request id (integer, string, or `null` for anything else) as JSON.
pub fn append_json_id(gpa: std.mem.Allocator, out: *std.ArrayList(u8), id: std.json.Value) !void {
    assert(out.items.len <= max_message_bytes);
    switch (id) {
        .integer => |n| try out.print(gpa, "{d}", .{n}),
        .string => |s| try lsp_text.append_json_string(gpa, out, s),
        else => try out.appendSlice(gpa, "null"),
    }
    assert(out.items.len > 0);
}

/// Field `key` of `val` when `val` is an object that has it.
pub fn get_field(val: ?std.json.Value, key: []const u8) ?std.json.Value {
    assert(key.len > 0);
    assert(key.len <= 64);
    const v = val orelse return null;
    if (v != .object) return null;
    return v.object.get(key);
}

pub fn get_str(val: ?std.json.Value, key: []const u8) ?[]const u8 {
    assert(key.len > 0);
    assert(key.len <= 64);
    const f = get_field(val, key) orelse return null;
    return if (f == .string) f.string else null;
}

pub fn get_int(val: ?std.json.Value, key: []const u8) ?i64 {
    assert(key.len > 0);
    assert(key.len <= 64);
    const f = get_field(val, key) orelse return null;
    return if (f == .integer) f.integer else null;
}

pub fn get_bool(val: ?std.json.Value, key: []const u8) ?bool {
    assert(key.len > 0);
    assert(key.len <= 64);
    const f = get_field(val, key) orelse return null;
    return if (f == .bool) f.bool else null;
}

pub fn get_arr(val: ?std.json.Value, key: []const u8) ?[]const std.json.Value {
    assert(key.len > 0);
    assert(key.len <= 64);
    const f = get_field(val, key) orelse return null;
    return if (f == .array) f.array.items else null;
}

test "strip_content_length drops a header block and keeps bare JSON" {
    try std.testing.expectEqualStrings("{}", strip_content_length("Content-Length: 2\r\n\r\n{}"));
    try std.testing.expectEqualStrings("{}", strip_content_length("  {}"));
}

test "read_framed_message reads a framed body and rejects a missing length" {
    const gpa = std.testing.allocator;
    var ok: std.Io.Reader = .fixed("Content-Length: 2\r\n\r\n{}");
    const body = try read_framed_message(gpa, &ok);
    defer gpa.free(body);
    try std.testing.expectEqualStrings("{}", body);
    var bad: std.Io.Reader = .fixed("X: 1\r\n\r\n");
    try std.testing.expectError(error.MissingContentLength, read_framed_message(gpa, &bad));
}

test "get accessors are tolerant of wrong shapes" {
    const gpa = std.testing.allocator;
    var parsed = try std.json.parseFromSlice(
        std.json.Value,
        gpa,
        "{\"s\":\"x\",\"i\":3,\"b\":true,\"a\":[1]}",
        .{},
    );
    defer parsed.deinit();
    const v = parsed.value;
    try std.testing.expectEqualStrings("x", get_str(v, "s").?);
    try std.testing.expectEqual(@as(i64, 3), get_int(v, "i").?);
    try std.testing.expectEqual(true, get_bool(v, "b").?);
    try std.testing.expectEqual(@as(usize, 1), get_arr(v, "a").?.len);
    try std.testing.expect(get_int(v, "s") == null);
    try std.testing.expect(get_str(null, "s") == null);
}
