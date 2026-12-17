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
