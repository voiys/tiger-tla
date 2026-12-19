//! The one non-recursive JSON parser over `json_doc.JsonDoc` (explicit frame stack). It formats
//! no messages: on failure it fills a `Failure` and each caller maps that to its own diagnostic;
//! per-caller policy lives in `ParseOpts`. Duplicate keys are kept (`JsonDoc.get` finds the
//! first), string bytes are copied without UTF-8 validation, leading zeros are rejected.
const json_doc = @import("json_doc.zig");
const std = @import("std");
const assert = std.debug.assert;

const JsonDoc = json_doc.JsonDoc;
const JsonKind = json_doc.JsonKind;

pub const ParseError = error{ OutOfMemory, InvalidJson };

/// Named after the rule broken; `bad_separator` is a missing `,` or closer (see `in_obj`).
pub const FailureKind = enum(u8) {
    none,
    unexpected_end,
    bad_value,
    bad_literal,
    unterminated_container,
    bad_separator,
    expected_key,
    expected_colon,
    unterminated_string,
    control_char,
    bad_escape,
    bad_number,
    bad_fraction,
    bad_exponent,
    int_overflow,
    trailing,
    depth,
    node_limit,
    too_large,
};

/// Where and why a parse stopped. `line` is the 1-based line at the failure (0 when tracking is
/// off), `pos` the byte offset in `doc.src` (of the backslash for `bad_escape`).
pub const Failure = struct {
    kind: FailureKind = .none,
    line: u32 = 0,
    pos: usize = 0,
    escape: ?json_doc.EscapeError = null,
    /// The innermost open container is an object.
    in_obj: bool = false,
};

pub const ParseOpts = struct {
    /// Containers open at once; opening one more fails (empty ones included).
    max_depth: u32 = 128,
    /// Nodes in the whole doc, earlier spans included.
    max_nodes: u32 = 1 << 22,
    /// Line of the span's first byte; 0 turns line tracking off (`node.line` stays 0).
    start_line: u32 = 1,
    /// A whole-number float token (`1.0`, `1e3`) becomes `.int` when |value| <= 2^53 (`exact`)
    /// or <= 9.2e18 (`wide`); otherwise it is `.num`.
    float_ints: enum { never, exact, wide } = .never,
    /// An integer token outside i64 becomes a `.num` node, or fails with `int_overflow`.
    int_overflow: enum { num, fail } = .num,
};

const Frame = struct { node: u32, base: u32, is_obj: bool };

/// Reusable parser state: the frame stack and the pending child ids survive across spans.
pub const Parser = struct {
    gpa: std.mem.Allocator,
    frames: std.ArrayList(Frame) = .empty,
    pending: std.ArrayList(u32) = .empty,
    doc: *JsonDoc = undefined,
    src: []const u8 = "",
    pos: usize = 0,
    end: usize = 0,
    line: u32 = 0,
    opts: ParseOpts = .{},
    failure: ?*Failure = null,

    pub fn init(gpa: std.mem.Allocator) Parser {
        return .{ .gpa = gpa };
    }

    pub fn deinit(p: *Parser) void {
        assert(p.pos <= p.end);
        p.frames.deinit(p.gpa);
        p.pending.deinit(p.gpa);
    }

    /// Parses `doc.src[start..end]` as one value, appending its nodes to `doc` (nothing is
    /// cleared, so one doc takes many spans); `opts.start_line` is the line of `start`.
    /// Returns the root id. After a failure `doc` holds partial nodes: drop it.
    pub fn parse_span(
        p: *Parser,
        doc: *JsonDoc,
        start: usize,
        end: usize,
        opts: ParseOpts,
        failure: ?*Failure,
    ) ParseError!u32 {
        assert(start <= end);
        assert(end <= doc.src.len);
        p.doc = doc;
        p.src = doc.src;
        p.pos = start;
        p.end = end;
        p.line = opts.start_line;
        p.opts = opts;
        p.failure = failure;
        p.frames.clearRetainingCapacity();
        p.pending.clearRetainingCapacity();
        if (end >= std.math.maxInt(u32)) return p.fail(.too_large);
        const root = try p.run();
        assert(p.frames.items.len == 0);
        assert(p.pending.items.len == 0);
        p.skip_ws();
        if (p.pos < p.end) return p.fail(.trailing);
        return root;
    }

    fn fail(p: *Parser, kind: FailureKind) ParseError {
        assert(kind != .none);
        assert(p.pos <= p.end);
        const in_obj = p.frames.items.len > 0 and p.frames.items[p.frames.items.len - 1].is_obj;
        if (p.failure) |f| f.* = .{ .kind = kind, .line = p.line, .pos = p.pos, .in_obj = in_obj };
        return error.InvalidJson;
    }

    fn peek(p: *const Parser) ?u8 {
        assert(p.pos <= p.end);
        assert(p.end <= p.src.len);
        return if (p.pos < p.end) p.src[p.pos] else null;
    }

    fn skip_ws(p: *Parser) void {
        assert(p.pos <= p.end);
        while (p.pos < p.end) : (p.pos += 1) {
            switch (p.src[p.pos]) {
                '\n' => p.line +|= @intFromBool(p.line != 0),
                ' ', '\t', '\r' => {},
                else => break,
            }
        }
        assert(p.pos <= p.end);
    }

    fn add_node(p: *Parser, kind: JsonKind) ParseError!u32 {
        assert(p.pos <= p.end);
        if (p.doc.nodes.items.len >= p.opts.max_nodes) return p.fail(.node_limit);
        const id: u32 = @intCast(p.doc.nodes.items.len);
        try p.doc.nodes.append(p.gpa, .{ .kind = kind, .line = p.line, .start = @intCast(p.pos) });
        assert(p.doc.nodes.items.len == id + 1);
        return id;
    }

    /// One complete value starting at `pos`. Each pass consumes at least one byte.
    fn run(p: *Parser) ParseError!u32 {
        assert(p.frames.items.len == 0);
        assert(p.pending.items.len == 0);
        const guard_max = p.end - p.pos + 1;
        var guard: usize = 0;
        while (true) : (guard += 1) {
            assert(guard <= guard_max);
            p.skip_ws();
            const c = p.peek() orelse return p.fail(.unexpected_end);
            const done: u32 = switch (c) {
                '[', '{' => try p.open(c == '{') orelse continue,
                '"' => try p.string(),
                't' => try p.literal("true", .bool, 1),
                'f' => try p.literal("false", .bool, 0),
                'n' => try p.literal("null", .null, 0),
                '-', '0'...'9' => try p.number(),
                else => return p.fail(.bad_value),
            };
            if (try p.climb(done)) |root| return root;
        }
    }

    /// Starts an array or object; returns its node when it is empty (already closed).
    fn open(p: *Parser, is_obj: bool) ParseError!?u32 {
        assert(p.peek() == @as(u8, if (is_obj) '{' else '['));
        if (p.frames.items.len >= p.opts.max_depth) return p.fail(.depth);
        const id = try p.add_node(if (is_obj) .obj else .arr);
        p.pos += 1;
        const base: u32 = @intCast(p.pending.items.len);
        try p.frames.append(p.gpa, .{ .node = id, .base = base, .is_obj = is_obj });
        p.skip_ws();
        if (p.peek() == @as(u8, if (is_obj) '}' else ']')) {
            p.pos += 1;
            return try p.close_top();
        }
        if (is_obj) try p.key();
        assert(p.frames.items.len <= p.opts.max_depth);
        return null;
    }

    fn close_top(p: *Parser) ParseError!u32 {
        assert(p.frames.items.len > 0);
        const top = p.frames.pop().?;
        const kids = p.pending.items[top.base..];
        assert(!top.is_obj or kids.len % 2 == 0);
        const n = &p.doc.nodes.items[top.node];
        n.a = @intCast(p.doc.kids.items.len);
        n.b = @intCast(if (top.is_obj) kids.len / 2 else kids.len);
        n.end = @intCast(p.pos);
        try p.doc.kids.appendSlice(p.gpa, kids);
        p.pending.shrinkRetainingCapacity(top.base);
        assert(p.pending.items.len == top.base);
        return top.node;
    }

    /// Hands a finished value to the enclosing containers, closing those that end after it;
    /// returns the value when it is the root, null when more input is needed.
    fn climb(p: *Parser, done: u32) ParseError!?u32 {
        assert(done < p.doc.nodes.items.len);
        assert(p.frames.items.len <= p.opts.max_depth);
        var v = done;
        var guard: u32 = 0;
        while (guard <= p.opts.max_depth) : (guard += 1) {
            if (p.frames.items.len == 0) return v;
            const is_obj = p.frames.items[p.frames.items.len - 1].is_obj;
            try p.pending.append(p.gpa, v);
            p.skip_ws();
            const c = p.peek() orelse return p.fail(.unterminated_container);
            if (c == ',') {
                p.pos += 1;
                p.skip_ws();
                if (is_obj) try p.key();
                return null;
            }
            if (c != @as(u8, if (is_obj) '}' else ']')) return p.fail(.bad_separator);
            p.pos += 1;
            v = try p.close_top();
        }
        unreachable;
    }

    /// An object key and its colon; the key's string node goes to `pending`.
    fn key(p: *Parser) ParseError!void {
        assert(p.frames.items.len > 0);
        assert(p.frames.items[p.frames.items.len - 1].is_obj);
        p.skip_ws();
        if (p.peek() != '"') return p.fail(.expected_key);
        const k = try p.string();
        try p.pending.append(p.gpa, k);
        p.skip_ws();
        if (p.peek() != ':') return p.fail(.expected_colon);
        p.pos += 1;
    }

    fn literal(p: *Parser, word: []const u8, kind: JsonKind, int: i64) ParseError!u32 {
        assert(kind == .bool or kind == .null);
        assert(word.len > 0);
        if (!std.mem.startsWith(u8, p.src[p.pos..p.end], word)) return p.fail(.bad_literal);
        const id = try p.add_node(kind);
        p.pos += word.len;
        p.doc.nodes.items[id].int = int;
        p.doc.nodes.items[id].end = @intCast(p.pos);
        assert(p.pos <= p.end);
        return id;
    }

    fn string(p: *Parser) ParseError!u32 {
        assert(p.peek() == '"');
        const id = try p.add_node(.str);
        p.pos += 1;
        const a: u32 = @intCast(p.doc.text.items.len);
        while (p.pos < p.end) {
            const c = p.src[p.pos];
            if (c == '"') {
                p.pos += 1;
                const n = &p.doc.nodes.items[id];
                n.a = a;
                n.b = @intCast(p.doc.text.items.len - a);
                n.end = @intCast(p.pos);
                assert(n.a + n.b == p.doc.text.items.len);
                return id;
            }
            if (c < 0x20) return p.fail(.control_char);
            if (c != '\\') {
                try p.doc.text.append(p.gpa, c);
                p.pos += 1;
                continue;
            }
            const at = p.pos;
            p.pos += 1;
            json_doc.decode_escape(p.gpa, &p.doc.text, p.src, &p.pos, p.end) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                p.pos = at;
                const e = p.fail(.bad_escape);
                if (p.failure) |f| f.escape = err;
                return e;
            };
        }
        return p.fail(.unterminated_string);
    }

    fn digits(p: *Parser) usize {
        assert(p.pos <= p.end);
        const start = p.pos;
        while (p.pos < p.end and std.ascii.isDigit(p.src[p.pos])) p.pos += 1;
        assert(p.pos >= start);
        assert(p.pos <= p.end);
        return p.pos - start;
    }

    /// `-? (0 | [1-9][0-9]*) (. [0-9]+)? ([eE] [+-]? [0-9]+)?`. Integer tokens are `.int` unless
    /// they overflow i64; float tokens are `.num` unless `opts.float_ints` makes them `.int`.
    fn number(p: *Parser) ParseError!u32 {
        assert(p.peek() == '-' or std.ascii.isDigit(p.peek().?));
        const id = try p.add_node(.int);
        const start = p.pos;
        if (p.peek() == '-') p.pos += 1;
        const lead = p.peek() orelse return p.fail(.bad_number);
        if (lead == '0') {
            p.pos += 1;
        } else if (lead >= '1' and lead <= '9') {
            _ = p.digits();
        } else {
            return p.fail(.bad_number);
        }
        var integral = true;
        if (p.peek() == '.') {
            p.pos += 1;
            integral = false;
            if (p.digits() == 0) return p.fail(.bad_fraction);
        }
        if (p.peek() == 'e' or p.peek() == 'E') {
            p.pos += 1;
            integral = false;
            if (p.peek() == '+' or p.peek() == '-') p.pos += 1;
            if (p.digits() == 0) return p.fail(.bad_exponent);
        }
        const tok = p.src[start..p.pos];
        const n = &p.doc.nodes.items[id];
        n.end = @intCast(p.pos);
        if (integral) {
            n.int = std.fmt.parseInt(i64, tok, 10) catch |err| switch (err) {
                error.InvalidCharacter => return p.fail(.bad_number),
                error.Overflow => {
                    if (p.opts.int_overflow == .fail) return p.fail(.int_overflow);
                    n.kind = .num;
                    return id;
                },
            };
        } else if (p.opts.float_ints != .never) {
            const limit: f64 = if (p.opts.float_ints == .exact) 9007199254740992.0 else 9.2e18;
            const f = std.fmt.parseFloat(f64, tok) catch return p.fail(.bad_number);
            const whole = std.math.isFinite(f) and @trunc(f) == f and @abs(f) <= limit;
            if (whole) n.int = @intFromFloat(f) else n.kind = .num;
        } else {
            n.kind = .num;
        }
        assert(p.pos > start);
        assert(p.pos <= p.end);
        return id;
    }
};

/// Parses `src` as one JSON value into `doc` (cleared first; `doc.src` becomes `src`).
pub fn parse(
    gpa: std.mem.Allocator,
    doc: *JsonDoc,
    src: []const u8,
    opts: ParseOpts,
    failure: ?*Failure,
) ParseError!u32 {
    assert(opts.max_depth > 0);
    doc.clear_retaining_capacity();
    doc.src = src;
    var p = Parser.init(gpa);
    defer p.deinit();
    const root = try p.parse_span(doc, 0, src.len, opts, failure);
    assert(root < doc.nodes.items.len);
    return root;
}

// ----------------------------------------------------------------------------------- tests

const testing = std.testing;

fn ok(doc: *JsonDoc, src: []const u8, opts: ParseOpts) !u32 {
    return parse(testing.allocator, doc, src, opts, null);
}

fn fails(src: []const u8, opts: ParseOpts) !Failure {
    var doc: JsonDoc = .{};
    defer doc.deinit(testing.allocator);
    var f: Failure = .{};
    try testing.expectError(error.InvalidJson, parse(testing.allocator, &doc, src, opts, &f));
    return f;
}

test "parse: primitives, nesting, empty containers, duplicate keys" {
    var doc: JsonDoc = .{};
    defer doc.deinit(testing.allocator);
    const t = doc.node(try ok(&doc, "  true ", .{}));
    try testing.expectEqual(JsonKind.bool, t.kind);
    try testing.expectEqual(@as(i64, 1), t.int);
    try testing.expectEqualStrings("hi", doc.str(try ok(&doc, "\"hi\"", .{})));
    const src = "{\"a\" : [1, {\"b\":null}, []], \"c\":{}, \"a\":\"x\"}";
    const root = try ok(&doc, src, .{});
    try testing.expectEqual(@as(u32, 3), doc.entry_count(root));
    const a = doc.get(root, "a").?;
    try testing.expectEqualStrings("[1, {\"b\":null}, []]", doc.raw(a));
    try testing.expectEqualStrings("null", doc.raw(doc.get(doc.items(a)[1], "b").?));
    try testing.expectEqual(@as(u32, 0), doc.entry_count(doc.get(root, "c").?));
    try testing.expectEqualStrings("x", doc.str(doc.entry_val(root, 2)));
}

test "parse: numbers follow float_ints and int_overflow" {
    var doc: JsonDoc = .{};
    defer doc.deinit(testing.allocator);
    const exact: ParseOpts = .{ .float_ints = .exact };
    const wide: ParseOpts = .{ .float_ints = .wide };
    const cases = [_]struct { []const u8, ParseOpts, JsonKind, i64 }{
        .{ "-9223372036854775808", .{}, .int, std.math.minInt(i64) },
        .{ "9223372036854775808", .{}, .num, 0 },
        .{ "1e3", .{}, .num, 0 },
        .{ "1e3", exact, .int, 1000 },
        .{ "1e17", exact, .num, 0 },
        .{ "1e18", wide, .int, 1_000_000_000_000_000_000 },
        .{ "1e19", wide, .num, 0 },
    };
    for (cases) |c| {
        const n = doc.node(try ok(&doc, c[0], c[1]));
        try testing.expectEqual(c[2], n.kind);
        try testing.expectEqual(c[3], n.int);
    }
    const f = try fails("9223372036854775808", .{ .int_overflow = .fail });
    try testing.expectEqual(FailureKind.int_overflow, f.kind);
}

test "parse: string escapes decode; escape failures name the cause" {
    var doc: JsonDoc = .{};
    defer doc.deinit(testing.allocator);
    const src = "\"a\\n\\\"\\\\\\/\\b\\u00e9\\ud83d\\ude00\"";
    const want = "a\n\"\\/\x08\xc3\xa9\xf0\x9f\x98\x80";
    try testing.expectEqualStrings(want, doc.str(try ok(&doc, src, .{})));
    const bad = [_]struct { []const u8, json_doc.EscapeError }{
        .{ "\"\\ud83d\"", error.SurrogateUnpaired },
        .{ "\"\\x\"", error.BadEscape },
        .{ "\"\\u12\"", error.ShortHex },
        .{ "\"\\", error.Unterminated },
    };
    for (bad) |c| {
        const f = try fails(c[0], .{});
        try testing.expectEqual(FailureKind.bad_escape, f.kind);
        try testing.expectEqual(c[1], f.escape.?);
        try testing.expectEqual(@as(usize, 1), f.pos);
    }
}

test "parse: malformed input reports kind and byte offset" {
    const cases = [_]struct { []const u8, FailureKind, usize }{
        .{ "", .unexpected_end, 0 },
        .{ "[1,", .unexpected_end, 3 },
        .{ "+1", .bad_value, 0 },
        .{ "tru", .bad_literal, 0 },
        .{ "[1", .unterminated_container, 2 },
        .{ "[1 2]", .bad_separator, 3 },
        .{ "{\"a\":1,}", .expected_key, 7 },
        .{ "{\"a\"}", .expected_colon, 4 },
        .{ "\"a\x01\"", .control_char, 2 },
        .{ "-", .bad_number, 1 },
        .{ "1.", .bad_fraction, 2 },
        .{ "01", .trailing, 1 },
    };
    for (cases) |c| {
        const f = try fails(c[0], .{});
        try testing.expectEqual(c[1], f.kind);
        try testing.expectEqual(c[2], f.pos);
    }
    try testing.expect((try fails("{\"a\":1 2}", .{})).in_obj);
    try testing.expect(!(try fails("[1 2]", .{})).in_obj);
}

test "parse: lines count from start_line, limits hold" {
    var doc: JsonDoc = .{};
    defer doc.deinit(testing.allocator);
    const src = "{\n  \"a\": [1,\n 2],\r\n  \"b\": true\n}";
    const root = try ok(&doc, src, .{ .start_line = 5 });
    const a = doc.get(root, "a").?;
    try testing.expectEqual(@as(u32, 5), doc.node(root).line);
    try testing.expectEqual(@as(u32, 6), doc.node(a).line);
    try testing.expectEqual(@as(u32, 7), doc.node(doc.items(a)[1]).line);
    try testing.expectEqual(@as(u32, 8), doc.node(doc.get(root, "b").?).line);
    _ = try ok(&doc, src, .{ .start_line = 0 });
    try testing.expectEqual(@as(u32, 0), doc.node(doc.get(0, "b").?).line);
    try testing.expectEqual(@as(u32, 3), (try fails("[1,\n\n  ?]", .{})).line);
    var buf: [2 * 129 + 1]u8 = undefined;
    @memset(buf[0..129], '[');
    buf[129] = '1';
    @memset(buf[130..], ']');
    _ = try ok(&doc, buf[1..258], .{});
    const deep = try fails(&buf, .{});
    try testing.expectEqual(FailureKind.depth, deep.kind);
    try testing.expectEqual(@as(usize, 128), deep.pos);
    const empty = try fails("[[[[]]]]", .{ .max_depth = 3 });
    try testing.expectEqual(FailureKind.depth, empty.kind);
    const many = try fails("[1,2,3]", .{ .max_nodes = 3 });
    try testing.expectEqual(FailureKind.node_limit, many.kind);
}

test "parse_span: one doc takes many NDJSON lines through a reused parser" {
    var doc: JsonDoc = .{};
    defer doc.deinit(testing.allocator);
    doc.src = "{\"a\":1}\n[true]\n{\"a\":";
    var p = Parser.init(testing.allocator);
    defer p.deinit();
    const r0 = try p.parse_span(&doc, 0, 7, .{ .start_line = 1 }, null);
    const r1 = try p.parse_span(&doc, 8, 14, .{ .start_line = 2 }, null);
    try testing.expectEqual(@as(u32, 2), doc.node(r1).line);
    try testing.expectEqualStrings("[true]", doc.raw(r1));
    try testing.expectEqual(@as(i64, 1), doc.node(doc.get(r0, "a").?).int);
    var f: Failure = .{};
    const bad = p.parse_span(&doc, 15, doc.src.len, .{ .start_line = 3 }, &f);
    try testing.expectError(error.InvalidJson, bad);
    try testing.expectEqual(@as(u32, 3), f.line);
}
