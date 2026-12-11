//! Trace conformance (`tiger-tla conform`): is a recorded run of the real system a behaviour of
//! the specification? Semantics follow everystate's `conform`.
//!
//! The trace is JSON Lines (one JSON object per line, blank lines skipped) or one JSON array of
//! objects. An entry is either everystate's observation `{"action": "Send", "state": {"x": 1}}`
//! (both keys optional, other keys ignored, an entry with neither is ignored) or a bare state
//! `{"x": 1, "y": [1, 2]}` whose keys are all variables of the spec. Variables left out of an
//! observation are unconstrained (`strict` requires all of them).
//!
//! The check tracks the set of all spec states consistent with the observations so far: the
//! initial states matching the first observation (or, when the first observation names an action,
//! the successors of the initial states by it), then for every further observation the successors
//! of the current set that match it. The trace conforms when the set never becomes empty. JSON is
//! matched against the candidate state's actual TLA+ value (`matches`), never converted on a guess:
//!
//! | JSON | matches |
//! |---|---|
//! | `true` / `false` | the boolean |
//! | number | the integer of that value (`1.0` is 1; `1.5` matches nothing) |
//! | string | the string, or the model value of that name |
//! | array | a sequence (element by element), or a set (paired one to one in any order) |
//! | object | a record, or a function keyed by strings / model values / integers, or a sequence |
//! |        | keyed `"1"`, `"2"`, ..; the key `"..."` leaves further keys unconstrained |
//! | `null` | nothing |
//!
//! The run is also held to the configuration's INVARIANTs on the matched states and to its
//! PROPERTY entries that are initial predicates or action properties `[][A]_v`. A trace can match
//! several behaviours, so a violation is a verdict only when every match has one; otherwise the
//! trace conforms with a note. Unobserved (hidden) steps are not supported.
//!
//! JSON is parsed by an iterative parser into a flat node array, and matching runs on an explicit
//! stack with a memo; no function in this file recurses.
const std = @import("std");
const assert = std.debug.assert;
const types = @import("types.zig");
const value = @import("value.zig");
const eval = @import("eval.zig");
const intern = @import("intern.zig");
const simulate = @import("simulate.zig");

const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const ModelEnv = eval.ModelEnv;
const Pred = eval.Pred;
const invalid = intern.invalid_id;
const none_u32: u32 = std.math.maxInt(u32);

pub const Error = error{OutOfMemory};

/// Exit status when the trace is not a behaviour of the spec.
pub const exit_mismatch: u8 = 20;
/// Exit status when the trace file cannot be read or is malformed.
pub const exit_trace_error: u8 = 21;
/// Exit status when too many spec states are consistent with the trace to continue.
pub const exit_limit: u8 = 22;

// ==================================================================== JSON

pub const JsonKind = enum(u8) { null, bool, int, num, str, arr, obj };

/// One JSON value. `str`: bytes `text[a..a+b]`. `arr`: `b` node ids at `kids[a..]`. `obj`: `b`
/// entries at `kids[a..a+2b]`, each a key (a `str` node) then a value. `bool`: `int` 0 or 1.
/// `start..end` is the value's source text, `line` the 1-based line it starts on.
pub const JsonNode = struct {
    kind: JsonKind,
    line: u32,
    start: u32,
    end: u32 = 0,
    a: u32 = 0,
    b: u32 = 0,
    int: i64 = 0,
};

pub const json_depth_max: u32 = 256;

/// Key of a JSON object meaning "the record or function may have further keys".
pub const rest_key = "...";

pub const JsonDoc = struct {
    src: []const u8 = "",
    nodes: std.ArrayList(JsonNode) = .empty,
    kids: std.ArrayList(u32) = .empty,
    text: std.ArrayList(u8) = .empty,

    pub fn deinit(self: *JsonDoc, gpa: std.mem.Allocator) void {
        assert(self.kids.items.len <= std.math.maxInt(u32));
        assert(self.text.items.len <= std.math.maxInt(u32));
        self.nodes.deinit(gpa);
        self.kids.deinit(gpa);
        self.text.deinit(gpa);
        self.* = .{};
    }

    pub fn node(self: *const JsonDoc, id: u32) JsonNode {
        assert(id < self.nodes.items.len);
        const n = self.nodes.items[id];
        assert(n.start <= self.src.len);
        return n;
    }

    pub fn str(self: *const JsonDoc, id: u32) []const u8 {
        const n = self.node(id);
        assert(n.kind == .str);
        assert(n.a + n.b <= self.text.items.len);
        return self.text.items[n.a .. n.a + n.b];
    }

    /// The elements of an array.
    pub fn items(self: *const JsonDoc, id: u32) []const u32 {
        const n = self.node(id);
        assert(n.kind == .arr);
        assert(n.a + n.b <= self.kids.items.len);
        return self.kids.items[n.a .. n.a + n.b];
    }

    pub fn entry_count(self: *const JsonDoc, id: u32) u32 {
        const n = self.node(id);
        assert(n.kind == .obj);
        assert(n.a + 2 * n.b <= self.kids.items.len);
        return n.b;
    }

    pub fn entry_key(self: *const JsonDoc, id: u32, k: u32) []const u8 {
        assert(k < self.entry_count(id));
        const n = self.node(id);
        assert(n.kind == .obj);
        return self.str(self.kids.items[n.a + 2 * k]);
    }

    pub fn entry_val(self: *const JsonDoc, id: u32, k: u32) u32 {
        assert(k < self.entry_count(id));
        const n = self.node(id);
        assert(n.kind == .obj);
        return self.kids.items[n.a + 2 * k + 1];
    }

    /// The value of the first entry with `key`, or null.
    pub fn get(self: *const JsonDoc, id: u32, key: []const u8) ?u32 {
        assert(self.node(id).kind == .obj);
        assert(key.len > 0);
        var k: u32 = 0;
        while (k < self.entry_count(id)) : (k += 1) {
            if (std.mem.eql(u8, self.entry_key(id, k), key)) return self.entry_val(id, k);
        }
        return null;
    }

    /// The source text of a value.
    pub fn raw(self: *const JsonDoc, id: u32) []const u8 {
        const n = self.node(id);
        assert(n.end >= n.start);
        assert(n.end <= self.src.len);
        return self.src[n.start..n.end];
    }
};

/// A JSON syntax error: message and 1-based line.
pub const JsonDiag = struct {
    message: []const u8 = "",
    line: u32 = 0,
};

pub const JsonError = error{ OutOfMemory, InvalidJson };

const Open = struct {
    node: u32,
    pending_base: u32,
    is_obj: bool,
    want_key: bool,
};

const Parser = struct {
    gpa: std.mem.Allocator,
    doc: *JsonDoc,
    diag: *JsonDiag,
    src: []const u8,
    pos: u32,
    end: u32,
    line: u32,
    open: std.ArrayList(Open) = .empty,
    pending: std.ArrayList(u32) = .empty,

    fn deinit(p: *Parser) void {
        assert(p.pos <= p.end);
        assert(p.end <= p.src.len);
        p.open.deinit(p.gpa);
        p.pending.deinit(p.gpa);
    }

    fn fail(p: *Parser, message: []const u8) JsonError {
        assert(message.len > 0);
        assert(p.line >= 1);
        p.diag.* = .{ .message = message, .line = p.line };
        return error.InvalidJson;
    }

    fn peek(p: *const Parser) ?u8 {
        assert(p.pos <= p.end);
        assert(p.end <= p.src.len);
        return if (p.pos < p.end) p.src[p.pos] else null;
    }

    fn ws(p: *Parser) void {
        assert(p.pos <= p.end);
        const before = p.pos;
        while (p.pos < p.end) : (p.pos += 1) {
            switch (p.src[p.pos]) {
                '\n' => p.line += 1,
                ' ', '\t', '\r' => {},
                else => break,
            }
        }
        assert(p.pos >= before);
    }

    fn add_node(p: *Parser, kind: JsonKind) Error!u32 {
        assert(p.pos <= p.end);
        assert(p.doc.nodes.items.len < none_u32);
        const id: u32 = @intCast(p.doc.nodes.items.len);
        try p.doc.nodes.append(p.gpa, .{ .kind = kind, .line = p.line, .start = p.pos });
        return id;
    }

    /// One complete JSON value starting at `pos` (an explicit stack holds the open containers).
    fn value(p: *Parser) JsonError!u32 {
        assert(p.open.items.len == 0);
        assert(p.pending.items.len == 0);
        var guard: u64 = 0;
        while (true) : (guard += 1) {
            assert(guard <= 4 * @as(u64, p.src.len) + 8);
            if (p.open.items.len > 0 and p.open.items[p.open.items.len - 1].want_key) {
                try p.key();
            }
            p.ws();
            const c = p.peek() orelse return p.fail("unexpected end of JSON");
            var done: u32 = undefined;
            if (c == '[' or c == '{') {
                if (p.open.items.len >= json_depth_max) return p.fail("JSON is nested too deeply");
                done = try p.open_container(c == '{') orelse continue;
            } else {
                done = try p.scalar(c);
            }
            if (try p.climb(done)) |root| return root;
        }
    }

    /// Starts an array or object; returns its node when it is empty (already closed).
    fn open_container(p: *Parser, is_obj: bool) JsonError!?u32 {
        assert(p.peek() == @as(u8, if (is_obj) '{' else '['));
        const id = try p.add_node(if (is_obj) .obj else .arr);
        p.pos += 1;
        const base: u32 = @intCast(p.pending.items.len);
        try p.open.append(p.gpa, .{
            .node = id,
            .pending_base = base,
            .is_obj = is_obj,
            .want_key = is_obj,
        });
        p.ws();
        if (p.peek() == @as(u8, if (is_obj) '}' else ']')) {
            p.pos += 1;
            return try p.close_top();
        }
        assert(p.open.items.len >= 1);
        return null;
    }

    fn close_top(p: *Parser) Error!u32 {
        assert(p.open.items.len > 0);
        const top = p.open.pop().?;
        const kids = p.pending.items[top.pending_base..];
        assert(!top.is_obj or kids.len % 2 == 0);
        const n = &p.doc.nodes.items[top.node];
        n.a = @intCast(p.doc.kids.items.len);
        n.b = @intCast(if (top.is_obj) kids.len / 2 else kids.len);
        n.end = p.pos;
        try p.doc.kids.appendSlice(p.gpa, kids);
        p.pending.shrinkRetainingCapacity(top.pending_base);
        return top.node;
    }

    /// Hands a finished value to the enclosing containers; returns it when it is the root.
    fn climb(p: *Parser, done: u32) JsonError!?u32 {
        assert(done < p.doc.nodes.items.len);
        assert(p.open.items.len <= json_depth_max);
        var v = done;
        var guard: u32 = 0;
        while (guard <= json_depth_max) : (guard += 1) {
            if (p.open.items.len == 0) return v;
            const top = &p.open.items[p.open.items.len - 1];
            try p.pending.append(p.gpa, v);
            p.ws();
            const close: u8 = if (top.is_obj) '}' else ']';
            const c = p.peek();
            if (c == ',') {
                p.pos += 1;
                top.want_key = top.is_obj;
                return null;
            }
            if (c != close) return p.fail(if (top.is_obj)
                "expected ',' or '}' in a JSON object"
            else
                "expected ',' or ']' in a JSON array");
            p.pos += 1;
            v = try p.close_top();
        }
        unreachable;
    }

    fn key(p: *Parser) JsonError!void {
        assert(p.open.items.len > 0);
        assert(p.open.items[p.open.items.len - 1].is_obj);
        p.ws();
        if (p.peek() != '"') return p.fail("expected a string key in a JSON object");
        const k = try p.string_node();
        try p.pending.append(p.gpa, k);
        p.ws();
        if (p.peek() != ':') return p.fail("expected ':' after a key in a JSON object");
        p.pos += 1;
        p.open.items[p.open.items.len - 1].want_key = false;
    }

    fn scalar(p: *Parser, c: u8) JsonError!u32 {
        assert(p.peek() == c);
        assert(c != '[' and c != '{');
        return switch (c) {
            '"' => p.string_node(),
            't' => p.literal("true", .bool, 1),
            'f' => p.literal("false", .bool, 0),
            'n' => p.literal("null", .null, 0),
            '-', '0'...'9' => p.number(),
            else => p.fail("invalid JSON value"),
        };
    }

    fn literal(p: *Parser, word: []const u8, kind: JsonKind, int: i64) JsonError!u32 {
        assert(word.len >= 4);
        assert(kind == .bool or kind == .null);
        if (!std.mem.startsWith(u8, p.src[p.pos..p.end], word)) return p.fail("invalid JSON value");
        const id = try p.add_node(kind);
        p.pos += @intCast(word.len);
        p.doc.nodes.items[id].int = int;
        p.doc.nodes.items[id].end = p.pos;
        return id;
    }

    fn digits(p: *Parser) u32 {
        assert(p.pos <= p.end);
        const start = p.pos;
        while (p.pos < p.end and std.ascii.isDigit(p.src[p.pos])) p.pos += 1;
        assert(p.pos >= start);
        return p.pos - start;
    }

    fn number(p: *Parser) JsonError!u32 {
        assert(p.peek() == '-' or std.ascii.isDigit(p.peek().?));
        const id = try p.add_node(.int);
        const start = p.pos;
        if (p.peek() == '-') p.pos += 1;
        if (p.digits() == 0) return p.fail("invalid JSON number");
        var integral = true;
        if (p.peek() == '.') {
            p.pos += 1;
            integral = false;
            if (p.digits() == 0) return p.fail("invalid JSON number");
        }
        if (p.peek() == 'e' or p.peek() == 'E') {
            p.pos += 1;
            integral = false;
            if (p.peek() == '+' or p.peek() == '-') p.pos += 1;
            if (p.digits() == 0) return p.fail("invalid JSON number");
        }
        const text = p.src[start..p.pos];
        const n = &p.doc.nodes.items[id];
        n.end = p.pos;
        if (integral) {
            if (std.fmt.parseInt(i64, text, 10)) |i| {
                n.int = i;
                return id;
            } else |_| {}
        }
        const f = std.fmt.parseFloat(f64, text) catch return p.fail("invalid JSON number");
        const fits = @floor(f) == f and f >= -9.2e18 and f <= 9.2e18;
        if (fits) n.int = @intFromFloat(f) else n.kind = .num;
        assert(n.end > n.start);
        return id;
    }

    fn string_node(p: *Parser) JsonError!u32 {
        assert(p.peek() == '"');
        const id = try p.add_node(.str);
        p.pos += 1;
        const a: u32 = @intCast(p.doc.text.items.len);
        var closed = false;
        while (p.pos < p.end) {
            const c = p.src[p.pos];
            p.pos += 1;
            switch (c) {
                '"' => {
                    closed = true;
                    break;
                },
                '\\' => try p.escape(),
                0...0x1f => return p.fail("control character in a JSON string"),
                else => try p.doc.text.append(p.gpa, c),
            }
        }
        if (!closed) return p.fail("unterminated JSON string");
        const n = &p.doc.nodes.items[id];
        n.a = a;
        n.b = @intCast(p.doc.text.items.len - a);
        n.end = p.pos;
        assert(n.end > n.start);
        return id;
    }

    fn escape(p: *Parser) JsonError!void {
        assert(p.pos > 0);
        assert(p.src[p.pos - 1] == '\\');
        const c = p.peek() orelse return p.fail("unterminated JSON string");
        p.pos += 1;
        const simple: ?u8 = switch (c) {
            '"' => '"',
            '\\' => '\\',
            '/' => '/',
            'b' => 0x08,
            'f' => 0x0c,
            'n' => '\n',
            'r' => '\r',
            't' => '\t',
            'u' => null,
            else => return p.fail("invalid escape in a JSON string"),
        };
        if (simple) |s| return p.doc.text.append(p.gpa, s);
        var cp: u21 = try p.hex4();
        if (cp >= 0xD800 and cp <= 0xDBFF) {
            if (!std.mem.startsWith(u8, p.src[p.pos..p.end], "\\u")) {
                return p.fail("unpaired surrogate in a JSON string");
            }
            p.pos += 2;
            const lo = try p.hex4();
            if (lo < 0xDC00 or lo > 0xDFFF) return p.fail("unpaired surrogate in a JSON string");
            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
        } else if (cp >= 0xDC00 and cp <= 0xDFFF) {
            return p.fail("unpaired surrogate in a JSON string");
        }
        var buf: [4]u8 = undefined;
        const len = std.unicode.utf8Encode(cp, &buf) catch return p.fail("invalid \\u escape");
        try p.doc.text.appendSlice(p.gpa, buf[0..len]);
    }

    fn hex4(p: *Parser) JsonError!u21 {
        assert(p.pos <= p.end);
        if (p.end - p.pos < 4) return p.fail("invalid \\u escape in a JSON string");
        const h = std.fmt.parseInt(u16, p.src[p.pos .. p.pos + 4], 16) catch {
            return p.fail("invalid \\u escape in a JSON string");
        };
        p.pos += 4;
        assert(p.pos <= p.end);
        return h;
    }
};

/// Parses `src[start..end]` as one JSON value (only whitespace may follow it).
fn parse_span(
    gpa: std.mem.Allocator,
    doc: *JsonDoc,
    diag: *JsonDiag,
    start: u32,
    end: u32,
    line: u32,
) JsonError!u32 {
    assert(start <= end);
    assert(end <= doc.src.len);
    var p: Parser = .{
        .gpa = gpa,
        .doc = doc,
        .diag = diag,
        .src = doc.src,
        .pos = start,
        .end = end,
        .line = line,
    };
    defer p.deinit();
    const root = try p.value();
    p.ws();
    if (p.pos < p.end) return p.fail("unexpected text after the JSON value");
    return root;
}

/// Parses one complete JSON document into `doc` (which keeps a reference to `src`).
pub fn parse_json(
    gpa: std.mem.Allocator,
    src: []const u8,
    doc: *JsonDoc,
    diag: *JsonDiag,
) JsonError!u32 {
    assert(src.len < none_u32);
    assert(doc.nodes.items.len == 0);
    doc.src = src;
    return parse_span(gpa, doc, diag, 0, @intCast(src.len), 1);
}

/// Splits a trace into its entries (node ids, in order): a document whose first non-blank
/// character is `[` is one JSON array, anything else is JSON Lines (blank lines skipped).
pub fn parse_trace(
    gpa: std.mem.Allocator,
    src0: []const u8,
    doc: *JsonDoc,
    entries: *std.ArrayList(u32),
    diag: *JsonDiag,
) JsonError!void {
    assert(src0.len < none_u32);
    assert(entries.items.len == 0);
    const bom = "\xEF\xBB\xBF";
    const src = if (std.mem.startsWith(u8, src0, bom)) src0[bom.len..] else src0;
    doc.src = src;
    const trimmed = std.mem.trimStart(u8, src, " \t\r\n");
    if (std.mem.startsWith(u8, trimmed, "[")) {
        const root = try parse_span(gpa, doc, diag, 0, @intCast(src.len), 1);
        try entries.appendSlice(gpa, doc.items(root));
        return;
    }
    var start: u32 = 0;
    var line: u32 = 1;
    while (start < src.len) : (line += 1) {
        const nl = std.mem.indexOfScalarPos(u8, src, start, '\n');
        const end: u32 = @intCast(nl orelse src.len);
        const blank = std.mem.trim(u8, src[start..end], " \t\r").len == 0;
        if (!blank) try entries.append(gpa, try parse_span(gpa, doc, diag, start, end, line));
        start = end + 1;
    }
    assert(start >= src.len);
}

// ==================================================================== matching JSON to values

/// Decides whether JSON values denote TLA+ values. Pairs (JSON node, value) are decided bottom-up
/// on an explicit stack with a memo; sets use a bipartite matching (augmenting paths, iterative).
pub const Matcher = struct {
    gpa: std.mem.Allocator,
    doc: *const JsonDoc,
    pool: *ValuePool,
    memo: std.AutoHashMapUnmanaged(u64, bool) = .empty,
    stack: std.ArrayList(u64) = .empty,
    adj: std.ArrayList(bool) = .empty,
    used: std.ArrayList(bool) = .empty,
    owner: std.ArrayList(u32) = .empty,
    mate: std.ArrayList(u32) = .empty,
    via: std.ArrayList(u32) = .empty,
    seen: std.ArrayList(bool) = .empty,
    walk: std.ArrayList([2]u32) = .empty,
    missing: bool = false,

    pub fn init(gpa: std.mem.Allocator, doc: *const JsonDoc, pool: *ValuePool) Matcher {
        assert(pool.consistent());
        assert(doc.nodes.items.len < none_u32);
        return .{ .gpa = gpa, .doc = doc, .pool = pool };
    }

    pub fn deinit(m: *Matcher) void {
        assert(m.stack.items.len == 0);
        assert(m.walk.items.len == 0);
        m.memo.deinit(m.gpa);
        inline for (.{ &m.stack, &m.adj, &m.used, &m.owner, &m.mate, &m.via, &m.seen }) |l| {
            l.deinit(m.gpa);
        }
        m.walk.deinit(m.gpa);
    }

    fn pair(j: u32, v: ValueId) u64 {
        assert(v != value.none);
        assert(j != none_u32);
        return (@as(u64, j) << 32) | v;
    }

    /// Does JSON node `j` denote value `v`? (The memo is dropped: value ids may be scratch.)
    pub fn matches(m: *Matcher, j: u32, v: ValueId) value.Error!bool {
        assert(m.stack.items.len == 0);
        assert(j < m.doc.nodes.items.len);
        m.memo.clearRetainingCapacity();
        try m.stack.append(m.gpa, pair(j, v));
        var guard: u64 = 0;
        while (m.stack.items.len > 0) : (guard += 1) {
            assert(guard < 1 << 40);
            const len = m.stack.items.len;
            const top = m.stack.items[len - 1];
            if (m.memo.contains(top)) {
                _ = m.stack.pop();
                continue;
            }
            m.missing = false;
            const got = m.step(@intCast(top >> 32), @truncate(top)) catch |err| {
                m.stack.clearRetainingCapacity();
                return err;
            };
            if (got) |b| {
                try m.memo.put(m.gpa, top, b);
                m.stack.shrinkRetainingCapacity(len - 1);
            } else assert(m.stack.items.len > len);
        }
        return m.memo.get(pair(j, v)).?;
    }

    /// The decided result of a child pair, or null (it is scheduled).
    fn child(m: *Matcher, j: u32, v: ValueId) Error!?bool {
        assert(j < m.doc.nodes.items.len);
        assert(v != value.none);
        if (m.memo.get(pair(j, v))) |b| return b;
        try m.stack.append(m.gpa, pair(j, v));
        m.missing = true;
        return null;
    }

    /// Decides one pair, or schedules its undecided children and returns null.
    fn step(m: *Matcher, j: u32, v: ValueId) value.Error!?bool {
        const jn = m.doc.node(j);
        const p = m.pool;
        const t = p.tag(v);
        assert(t != .undef);
        assert(jn.end >= jn.start);
        switch (jn.kind) {
            .bool => return t == .bool_v and p.bool_of(v) == (jn.int != 0),
            .int => return t == .int_v and p.int_of(v) == jn.int,
            .str => return (t == .str_v or t == .model_v) and
                std.mem.eql(u8, p.text_of(v), m.doc.str(j)),
            .null, .num => return false,
            .arr => {
                if (t == .tuple) return m.tuple_step(j, v);
                if (p.is_set(v)) return m.set_step(j, v);
                return false;
            },
            .obj => {
                if (t == .tuple or t == .record or t == .fcn) return m.obj_step(j, v);
                return false;
            },
        }
    }

    fn tuple_step(m: *Matcher, j: u32, v: ValueId) value.Error!?bool {
        const xs = m.doc.items(j);
        assert(m.pool.tag(v) == .tuple);
        if (xs.len != m.pool.fcn_len(v)) return false;
        for (xs, 0..) |x, k| {
            const got = try m.child(x, m.pool.fcn_val_at(v, @intCast(k)));
            if (got == false) return false;
        }
        assert(m.missing or xs.len == m.pool.fcn_len(v));
        return if (m.missing) null else true;
    }

    fn set_step(m: *Matcher, j: u32, v: ValueId) value.Error!?bool {
        const xs = m.doc.items(j);
        assert(m.pool.is_set(v));
        assert(m.doc.node(j).kind == .arr);
        if (!m.pool.enumerable(v)) return false;
        const es = try m.pool.elems(v);
        const n = m.pool.elem_count(es);
        if (xs.len != n) return false;
        const area = std.math.mul(usize, xs.len, n) catch return error.OutOfMemory;
        try m.adj.resize(m.gpa, area);
        for (xs, 0..) |x, i| {
            var row_any = false;
            var e: u32 = 0;
            while (e < n) : (e += 1) {
                const got = try m.child(x, m.pool.elem_at(es, e));
                m.adj.items[i * n + e] = got orelse false;
                row_any = row_any or (got orelse true);
            }
            if (!row_any) return false;
        }
        if (m.missing) return null;
        return try m.perfect_matching(xs.len);
    }

    /// Whether the `k` x `k` adjacency in `adj` has a perfect matching (Kuhn, iterative).
    fn perfect_matching(m: *Matcher, k: usize) Error!bool {
        assert(m.adj.items.len == k * k);
        assert(m.walk.items.len == 0);
        try m.owner.resize(m.gpa, k);
        try m.mate.resize(m.gpa, k);
        try m.via.resize(m.gpa, k);
        try m.seen.resize(m.gpa, k);
        @memset(m.owner.items, none_u32);
        @memset(m.mate.items, none_u32);
        var left: u32 = 0;
        while (left < k) : (left += 1) {
            @memset(m.seen.items, false);
            if (!try m.augment(left, k)) return false;
        }
        return true;
    }

    /// Finds an augmenting path from the free left vertex `start` and flips it.
    fn augment(m: *Matcher, start: u32, k: usize) Error!bool {
        assert(start < k);
        assert(m.mate.items[start] == none_u32);
        defer m.walk.clearRetainingCapacity();
        try m.walk.append(m.gpa, .{ start, 0 });
        while (m.walk.items.len > 0) {
            const top = &m.walk.items[m.walk.items.len - 1];
            const u = top[0];
            var e = top[1];
            while (e < k and (!m.adj.items[u * k + e] or m.seen.items[e])) e += 1;
            if (e == k) {
                _ = m.walk.pop();
                continue;
            }
            top[1] = e + 1;
            m.seen.items[e] = true;
            m.via.items[e] = u;
            if (m.owner.items[e] == none_u32) {
                m.flip(start, e);
                return true;
            }
            try m.walk.append(m.gpa, .{ m.owner.items[e], 0 });
        }
        return false;
    }

    fn flip(m: *Matcher, start: u32, free_e: u32) void {
        assert(m.owner.items[free_e] == none_u32);
        var e = free_e;
        var guard: usize = 0;
        while (guard <= m.owner.items.len) : (guard += 1) {
            const u = m.via.items[e];
            const old = m.mate.items[u];
            m.mate.items[u] = e;
            m.owner.items[e] = u;
            if (u == start) break;
            e = old;
        }
        assert(m.mate.items[start] != none_u32);
    }

    /// The object key that stands for point `k` of a tuple, record or function (null: none).
    fn key_at(m: *Matcher, v: ValueId, k: u32, buf: *[24]u8) value.Error!?[]const u8 {
        const p = m.pool;
        assert(k < p.fcn_len(v));
        assert(p.is_fcn_like(v));
        switch (p.tag(v)) {
            .tuple => return std.fmt.bufPrint(buf, "{d}", .{k + 1}) catch unreachable,
            .record => return p.strings.get(p.kid(v, k)),
            else => {
                const d = try p.fcn_dom_at(v, k);
                return switch (p.tag(d)) {
                    .str_v, .model_v => p.text_of(d),
                    .int_v => std.fmt.bufPrint(buf, "{d}", .{p.int_of(d)}) catch unreachable,
                    else => null,
                };
            },
        }
    }

    fn obj_step(m: *Matcher, j: u32, v: ValueId) value.Error!?bool {
        assert(m.doc.node(j).kind == .obj);
        assert(m.pool.is_fcn_like(v));
        const n = m.pool.fcn_len(v);
        const count = m.doc.entry_count(j);
        var partial = false;
        var k: u32 = 0;
        while (k < count) : (k += 1) partial = partial or eql(m.doc.entry_key(j, k), rest_key);
        const entries = count - @as(u32, if (partial) m.rest_count(j) else 0);
        if (entries > n or (!partial and entries != n)) return false;
        var buf: [24]u8 = undefined;
        k = 0;
        while (k < count) : (k += 1) {
            const key = m.doc.entry_key(j, k);
            if (eql(key, rest_key)) continue;
            var found = false;
            var i: u32 = 0;
            while (i < n) : (i += 1) {
                const ki = try m.key_at(v, i, &buf) orelse continue;
                if (!eql(ki, key)) continue;
                found = true;
                _ = try m.child(m.doc.entry_val(j, k), m.pool.fcn_val_at(v, i));
            }
            if (!found) return false;
        }
        if (m.missing) return null;
        return try m.obj_greedy(j, v);
    }

    fn rest_count(m: *const Matcher, j: u32) u32 {
        var c: u32 = 0;
        var k: u32 = 0;
        while (k < m.doc.entry_count(j)) : (k += 1) {
            c += @intFromBool(eql(m.doc.entry_key(j, k), rest_key));
        }
        assert(c <= m.doc.entry_count(j));
        assert(c >= 1);
        return c;
    }

    /// Every entry takes the first unused point with its key and a matching value.
    fn obj_greedy(m: *Matcher, j: u32, v: ValueId) value.Error!bool {
        const n = m.pool.fcn_len(v);
        assert(!m.missing);
        try m.used.resize(m.gpa, n);
        @memset(m.used.items, false);
        var buf: [24]u8 = undefined;
        var k: u32 = 0;
        outer: while (k < m.doc.entry_count(j)) : (k += 1) {
            const key = m.doc.entry_key(j, k);
            if (eql(key, rest_key)) continue;
            var i: u32 = 0;
            while (i < n) : (i += 1) {
                if (m.used.items[i]) continue;
                const ki = try m.key_at(v, i, &buf) orelse continue;
                if (!eql(ki, key)) continue;
                const val = m.pool.fcn_val_at(v, i);
                if (m.memo.get(pair(m.doc.entry_val(j, k), val)).?) {
                    m.used.items[i] = true;
                    continue :outer;
                }
            }
            return false;
        }
        assert(k == m.doc.entry_count(j));
        return true;
    }
};

fn eql(a: []const u8, b: []const u8) bool {
    assert(a.len < none_u32);
    assert(b.len < none_u32);
    return std.mem.eql(u8, a, b);
}

fn less_text(_: void, a: []const u8, b: []const u8) bool {
    assert(a.len < none_u32);
    assert(b.len < none_u32);
    return std.mem.lessThan(u8, a, b);
}

// ==================================================================== JSON to values

/// Converts a JSON value to a TLA+ value: booleans, integers, strings, arrays as sequences,
/// objects as records (`{}` is `<<>>`), and the tagged forms `{"$set": [..]}` (a set),
/// `{"$model": "a"}` (the model value `a`) and `{"$fn": [[k, v], ..]}` (a function).
/// `null` and non-integral numbers are errors (`pool.error_text()` says why).
pub fn json_to_value(
    gpa: std.mem.Allocator,
    doc: *const JsonDoc,
    j0: u32,
    pool: *ValuePool,
) value.Error!ValueId {
    assert(j0 < doc.nodes.items.len);
    assert(pool.consistent());
    const out = try gpa.alloc(ValueId, doc.nodes.items.len);
    defer gpa.free(out);
    @memset(out, value.none);
    var stack: std.ArrayList(u32) = .empty;
    defer stack.deinit(gpa);
    try stack.append(gpa, j0);
    var scratch: std.ArrayList(ValueId) = .empty;
    defer scratch.deinit(gpa);
    var guard: u64 = 0;
    while (stack.items.len > 0) : (guard += 1) {
        assert(guard < 4 * @as(u64, doc.nodes.items.len) + 4);
        const j = stack.items[stack.items.len - 1];
        if (out[j] != value.none) {
            _ = stack.pop();
            continue;
        }
        const before = stack.items.len;
        for (convert_kids(doc, j)) |kid| {
            if (out[kid] == value.none) try stack.append(gpa, kid);
        }
        if (stack.items.len > before) continue;
        out[j] = try convert_one(doc, j, pool, out, &scratch);
        _ = stack.pop();
    }
    return out[j0];
}

/// The nodes a value is built from (keys of plain objects are read as text, not converted).
fn convert_kids(doc: *const JsonDoc, j: u32) []const u32 {
    const n = doc.node(j);
    assert(n.end >= n.start);
    assert(n.kind != .obj or n.a + 2 * n.b <= doc.kids.items.len);
    switch (n.kind) {
        .arr => return doc.items(j),
        .obj => {
            if (n.b == 1) {
                const key = doc.entry_key(j, 0);
                const val = doc.entry_val(j, 0);
                if (eql(key, "$set") and doc.node(val).kind == .arr) return doc.items(val);
                if (eql(key, "$fn") and doc.node(val).kind == .arr) return doc.items(val);
                if (eql(key, "$model")) return &.{};
            }
            return doc.kids.items[n.a .. n.a + 2 * n.b];
        },
        else => return &.{},
    }
}

fn convert_one(
    doc: *const JsonDoc,
    j: u32,
    pool: *ValuePool,
    out: []const ValueId,
    scratch: *std.ArrayList(ValueId),
) value.Error!ValueId {
    const n = doc.node(j);
    assert(out.len == doc.nodes.items.len);
    assert(out[j] == value.none);
    scratch.clearRetainingCapacity();
    switch (n.kind) {
        .bool => return pool.mk_bool(n.int != 0),
        .int => return pool.mk_int(n.int),
        .str => return pool.mk_str_text(doc.str(j)),
        .null => return pool.fail("JSON null has no TLA+ value.", .{}),
        .num => return pool.fail("The JSON number {s} is not an integer.", .{doc.raw(j)}),
        .arr => {
            for (doc.items(j)) |kid| try scratch.append(pool.gpa, out[kid]);
            return pool.mk_tuple(scratch.items);
        },
        .obj => return convert_obj(doc, j, pool, out, scratch),
    }
}

fn convert_obj(
    doc: *const JsonDoc,
    j: u32,
    pool: *ValuePool,
    out: []const ValueId,
    scratch: *std.ArrayList(ValueId),
) value.Error!ValueId {
    const count = doc.entry_count(j);
    assert(scratch.items.len == 0);
    assert(out.len == doc.nodes.items.len);
    if (count == 0) return pool.mk_tuple(&.{});
    if (count == 1) {
        const key = doc.entry_key(j, 0);
        const val = doc.entry_val(j, 0);
        const vk = doc.node(val).kind;
        if (eql(key, "$set") and vk == .arr) {
            for (doc.items(val)) |kid| try scratch.append(pool.gpa, out[kid]);
            return pool.mk_set(scratch.items);
        }
        if (eql(key, "$model") and vk == .str) {
            return pool.mk_model(try intern_text(pool, doc.str(val)));
        }
        if (eql(key, "$fn") and vk == .arr) return convert_fn(doc, val, pool, out, scratch);
    }
    var names: std.ArrayList(intern.StrId) = .empty;
    defer names.deinit(pool.gpa);
    var k: u32 = 0;
    while (k < count) : (k += 1) {
        try names.append(pool.gpa, try intern_text(pool, doc.entry_key(j, k)));
        try scratch.append(pool.gpa, out[doc.entry_val(j, k)]);
    }
    return pool.mk_record(names.items, scratch.items);
}

fn convert_fn(
    doc: *const JsonDoc,
    arr: u32,
    pool: *ValuePool,
    out: []const ValueId,
    scratch: *std.ArrayList(ValueId),
) value.Error!ValueId {
    assert(doc.node(arr).kind == .arr);
    assert(scratch.items.len == 0);
    var keys: std.ArrayList(ValueId) = .empty;
    defer keys.deinit(pool.gpa);
    for (doc.items(arr)) |kid| {
        const t = out[kid];
        if (pool.tag(t) != .tuple or pool.fcn_len(t) != 2) {
            return pool.fail("A \"$fn\" entry must be a [key, value] pair: {s}", .{doc.raw(kid)});
        }
        try keys.append(pool.gpa, pool.fcn_val_at(t, 0));
        try scratch.append(pool.gpa, pool.fcn_val_at(t, 1));
    }
    if (keys.items.len == 0) return pool.mk_tuple(&.{});
    return pool.mk_fcn_pairs(keys.items, scratch.items);
}

fn intern_text(pool: *ValuePool, text: []const u8) value.Error!intern.StrId {
    assert(text.len < std.math.maxInt(u32));
    assert(pool.consistent());
    if (pool.strings.lookup(text)) |s| return s;
    if (pool.strings.read_only) return pool.fail("The string pool is frozen.", .{});
    return pool.strings.intern(pool.gpa, text) catch return error.OutOfMemory;
}

// ==================================================================== the check

pub const ConformKind = enum(u8) {
    ok,
    init_mismatch,
    step_mismatch,
    invariant_violation,
    /// a PROPERTY that is a predicate on the initial state
    property_violation,
    action_property_violation,
    parse_error,
    limit,
    assumption,
    runtime_error,

    pub fn exit_code(self: ConformKind) u8 {
        const code: u8 = switch (self) {
            .ok => 0,
            .init_mismatch, .step_mismatch => exit_mismatch,
            .parse_error => exit_trace_error,
            .limit => exit_limit,
            .invariant_violation => 12,
            .property_violation, .action_property_violation => 13,
            .assumption => 10,
            .runtime_error => 255,
        };
        assert(code == 0 or code >= 10);
        assert((code == 0) == (self == .ok));
        return code;
    }
};

pub const ConformOptions = struct {
    /// Every observation must give every variable.
    strict: bool = false,
    /// An observation without an action may also be matched by no step at all.
    stutter: bool = false,
    /// Maximum number of spec states tracked for one observation.
    limit: u32 = 100_000,
    /// Apply the CONSTRAINT / ACTION_CONSTRAINT bounds of the configuration.
    constraints: bool = true,
};

pub const ConformResult = struct {
    kind: ConformKind = .ok,
    /// 0-based index of the observation the verdict is about
    step_index: u32 = 0,
    /// 1-based line of the trace file of that observation (0: none)
    line: u32 = 0,
    violated_name: ?[]const u8 = null,
    message: ?[]const u8 = null,
    /// a behaviour of the spec that matches the trace up to the verdict, in TLC's layout
    trace_text: ?[]const u8 = null,
    /// remarks that do not change the verdict, one per line
    notes: ?[]const u8 = null,
    observations: u32 = 0,
    ignored: u32 = 0,
    /// observations matched before the check stopped
    matched: u32 = 0,
    /// spec states consistent with the matched observations
    candidates: u32 = 0,

    pub fn exit_code(self: *const ConformResult) u8 {
        assert(self.matched <= self.observations);
        assert(self.kind != .ok or self.message == null or self.matched == self.observations);
        return self.kind.exit_code();
    }

    pub fn deinit(self: *ConformResult, gpa: std.mem.Allocator) void {
        assert(self.matched <= self.observations);
        assert(self.step_index <= self.observations);
        inline for (.{ self.violated_name, self.message, self.trace_text, self.notes }) |s| {
            if (s) |t| gpa.free(t);
        }
        self.* = .{};
    }
};

/// Checks a trace (JSON Lines or a JSON array) against the model. Problems with the trace, the
/// spec or the run are reported in the result; only running out of memory is an error.
pub fn check_trace(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    trace: []const u8,
    opts: ConformOptions,
) Error!ConformResult {
    assert(env.frozen);
    assert(opts.limit >= 1);
    var doc: JsonDoc = .{};
    defer doc.deinit(gpa);
    var eng = Engine.init(gpa, env, &doc, opts);
    defer eng.deinit();
    var r = try eng.run(trace);
    errdefer r.deinit(gpa);
    if (env.drivers.items.len == 0) env.reset_scratch();
    r.observations = @intCast(eng.obs.items.len);
    r.ignored = eng.ignored;
    if (eng.notes.items.len > 0) r.notes = try gpa.dupe(u8, eng.notes.items);
    return r;
}

const Observation = struct {
    line: u32,
    entry: u32,
    /// the named action (index of its name text in `doc`), or none
    action: u32,
    /// `var_count` JSON node ids (none: unobserved) at `obs_vals[vals..]`
    vals: u32,
};

const act_init: i32 = -1;
const act_stutter: i32 = simulate.stutter_act;

const Node = struct {
    parent: u32,
    act: i32,
    /// index of the observation this state was matched to (none: not matched yet)
    obs: u32,
    /// index into `Engine.bad` of the first property violated on the way here (none: none is)
    bad: u32,
};

/// A PROPERTY of the configuration violated by a behaviour.
const Bad = struct {
    /// where the violation is complete: the initial state, or the state after the step
    node: u32,
    /// index into `implied_inits` (`init`) or `implied_actions`
    prop: u32,
    init: bool,
};

const Slot = struct { pos: u32, clean: bool };

const Engine = struct {
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    doc: *JsonDoc,
    opts: ConformOptions,
    n: u32,
    entries: std.ArrayList(u32) = .empty,
    obs: std.ArrayList(Observation) = .empty,
    obs_vals: std.ArrayList(u32) = .empty,
    ignored: u32 = 0,
    nodes: std.ArrayList(Node) = .empty,
    /// `n` promoted values per node
    rows: std.ArrayList(ValueId) = .empty,
    bad: std.ArrayList(Bad) = .empty,
    frontier: std.ArrayList(u32) = .empty,
    next: std.ArrayList(u32) = .empty,
    /// row fingerprint (probed on collisions) -> position in `next`
    matched: std.AutoHashMapUnmanaged(u64, Slot) = .empty,
    succ_rows: std.ArrayList(ValueId) = .empty,
    succ_acts: std.ArrayList(u32) = .empty,
    cur: std.ArrayList(ValueId) = .empty,
    counts: std.ArrayList(u32) = .empty,
    noted_inv: std.ArrayList(bool) = .empty,
    noted_prop: std.ArrayList(bool) = .empty,
    notes: std.ArrayList(u8) = .empty,
    matcher: Matcher,
    /// matching states excluded by a CONSTRAINT / ACTION_CONSTRAINT at the current observation
    cut: u32 = 0,
    created: u32 = 0,
    /// some entry is an everystate observation: every entry is read as one (the others are
    /// ignored); else every entry is a bare state
    wrapped_mode: bool = false,
    has_violation_note: bool = false,

    fn init(gpa: std.mem.Allocator, env: *ModelEnv, doc: *JsonDoc, opts: ConformOptions) Engine {
        assert(env.frozen);
        assert(env.var_count() <= std.math.maxInt(u16));
        return .{
            .gpa = gpa,
            .env = env,
            .doc = doc,
            .opts = opts,
            .n = env.var_count(),
            .matcher = Matcher.init(gpa, doc, &env.pool),
        };
    }

    fn deinit(e: *Engine) void {
        assert(e.rows.items.len == e.nodes.items.len * e.n);
        assert(e.obs_vals.items.len == e.obs.items.len * e.n);
        const gpa = e.gpa;
        inline for (.{
            &e.entries, &e.obs_vals, &e.frontier, &e.next, &e.succ_acts,
            &e.counts,
        }) |l| l.deinit(gpa);
        inline for (.{ &e.rows, &e.succ_rows, &e.cur }) |l| l.deinit(gpa);
        inline for (.{ &e.noted_inv, &e.noted_prop }) |l| l.deinit(gpa);
        e.obs.deinit(gpa);
        e.nodes.deinit(gpa);
        e.bad.deinit(gpa);
        e.notes.deinit(gpa);
        e.matched.deinit(gpa);
        e.matcher.deinit();
    }

    fn row(e: *const Engine, id: u32) []const ValueId {
        assert(id < e.nodes.items.len);
        assert(e.rows.items.len == e.nodes.items.len * e.n);
        return e.rows.items[@as(usize, id) * e.n ..][0..e.n];
    }

    fn obs_val(e: *const Engine, oi: usize, k: usize) u32 {
        assert(oi < e.obs.items.len);
        assert(k < e.n);
        return e.obs_vals.items[e.obs.items[oi].vals + k];
    }

    fn run(e: *Engine, trace: []const u8) Error!ConformResult {
        assert(e.obs.items.len == 0);
        assert(e.nodes.items.len == 0);
        var diag: JsonDiag = .{};
        parse_trace(e.gpa, trace, e.doc, &e.entries, &diag) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.InvalidJson => return e.parse_failure(diag.line, "not valid JSON: {s}", .{
                diag.message,
            }),
        };
        for (e.entries.items) |j| {
            if (e.doc.node(j).kind == .obj and e.is_wrapped(j)) e.wrapped_mode = true;
        }
        for (e.entries.items) |j| {
            if (try e.read_one(j)) |r| return r;
        }
        if (e.obs.items.len == 0) {
            return if (e.ignored > 0)
                e.failure(
                    .parse_error,
                    "Trace contains no observation entries ({d} non-observation entry(ies) " ++
                        "ignored).",
                    .{e.ignored},
                )
            else
                e.failure(.parse_error, "Trace contains no observation entries.", .{});
        }
        if (e.ignored > 0) {
            try e.note("Ignored {d} non-observation entry(ies) in the trace.", .{e.ignored});
        }
        if (try e.assumptions()) |r| return r;
        if (e.env.init_preds.items.len == 0) return e.failure(
            .runtime_error,
            "The specification has no initial predicate.",
            .{},
        );
        if (e.n == 0) return e.failure(
            .runtime_error,
            "Conformance checking needs a specification with at least one variable.",
            .{},
        );
        if (try e.initial()) |r| return r;
        var oi: u32 = 0;
        while (oi < e.obs.items.len) : (oi += 1) {
            if (try e.observe(oi)) |r| return r;
        }
        const count: u32 = @intCast(e.obs.items.len);
        const cands: u32 = @intCast(e.frontier.items.len);
        if (cands > 1 and !e.has_violation_note) {
            try e.note(
                "Trace is ambiguous: {d} spec states match the final observation.",
                .{cands},
            );
        }
        return .{ .matched = count, .candidates = cands };
    }

    // ---------------------------------------------------------------- results

    fn failure(
        e: *Engine,
        kind: ConformKind,
        comptime fmt: []const u8,
        args: anytype,
    ) Error!ConformResult {
        assert(kind != .ok);
        assert(fmt.len > 0);
        return .{ .kind = kind, .message = try std.fmt.allocPrint(e.gpa, fmt, args) };
    }

    fn parse_failure(
        e: *Engine,
        line: u32,
        comptime fmt: []const u8,
        args: anytype,
    ) Error!ConformResult {
        assert(fmt.len > 0);
        assert(line >= 1 or e.doc.src.len == 0);
        var r = try e.failure(.parse_error, "The trace at line {d}: " ++ fmt, .{line} ++ args);
        r.line = line;
        return r;
    }

    fn eval_failure(e: *Engine, err: value.Error, prefix: []const u8) Error!ConformResult {
        assert(prefix.len < std.math.maxInt(u32));
        if (err == error.OutOfMemory) return error.OutOfMemory;
        const env = e.env;
        var msg: std.ArrayList(u8) = .empty;
        defer msg.deinit(e.gpa);
        try msg.appendSlice(e.gpa, prefix);
        try msg.appendSlice(e.gpa, env.error_text());
        if (env.err_node != invalid) {
            try msg.appendSlice(e.gpa, "\n(evaluating the expression at ");
            env.loc_text(env.err_node, &msg) catch return error.OutOfMemory;
            try msg.append(e.gpa, ')');
        }
        assert(msg.items.len >= prefix.len);
        return .{ .kind = .runtime_error, .message = try msg.toOwnedSlice(e.gpa) };
    }

    fn note(e: *Engine, comptime fmt: []const u8, args: anytype) Error!void {
        assert(fmt.len > 0);
        const before = e.notes.items.len;
        try e.notes.print(e.gpa, fmt ++ "\n", args);
        assert(e.notes.items.len > before);
    }

    // ---------------------------------------------------------------- observations

    /// An everystate observation `{"action": .., "state": {..}}` (rather than a bare state).
    fn is_wrapped(e: *const Engine, j: u32) bool {
        assert(e.doc.node(j).kind == .obj);
        assert(e.n <= std.math.maxInt(u16));
        const has_action = e.doc.get(j, "action") != null and e.var_named("action") == null;
        const st = e.doc.get(j, "state");
        const has_state = st != null and e.var_named("state") == null;
        return has_action or has_state;
    }

    fn var_named(e: *const Engine, name: []const u8) ?u32 {
        assert(name.len > 0);
        assert(e.env.frozen);
        const sid = e.env.strings.lookup(name) orelse return null;
        return e.env.var_index.get(sid);
    }

    fn read_one(e: *Engine, j: u32) Error!?ConformResult {
        const line = e.doc.node(j).line;
        assert(line >= 1);
        assert(e.obs_vals.items.len == e.obs.items.len * e.n);
        if (e.doc.node(j).kind != .obj) return try e.parse_failure(
            line,
            "an observation must be a JSON object such as " ++
                "{{\"action\": \"Send\", \"state\": {{\"sent\": 1}}}}",
            .{},
        );
        var action: u32 = none_u32;
        var st: ?u32 = j;
        if (e.wrapped_mode) {
            if (try e.wrapped_parts(j, &action, &st)) |r| return r;
            if (action == none_u32 and st == null) {
                e.ignored += 1;
                return null;
            }
        } else if (e.doc.entry_count(j) == 0) {
            e.ignored += 1;
            return null;
        }
        try e.obs_vals.ensureUnusedCapacity(e.gpa, e.n);
        try e.obs.ensureUnusedCapacity(e.gpa, 1);
        const vals: u32 = @intCast(e.obs_vals.items.len);
        e.obs_vals.appendNTimesAssumeCapacity(none_u32, e.n);
        e.obs.appendAssumeCapacity(.{ .line = line, .entry = j, .action = action, .vals = vals });
        if (st) |s| if (try e.read_state(s, line)) |r| return r;
        if (e.opts.strict) if (try e.check_full(line)) |r| return r;
        if (action != none_u32) if (try e.check_action(action, line)) |r| return r;
        return null;
    }

    fn wrapped_parts(e: *Engine, j: u32, action: *u32, st: *?u32) Error!?ConformResult {
        const line = e.doc.node(j).line;
        assert(e.wrapped_mode);
        st.* = null;
        if (e.doc.get(j, "action")) |a| switch (e.doc.node(a).kind) {
            .null => {},
            .str => action.* = a,
            else => return try e.parse_failure(line, "\"action\" must be a string (the name " ++
                "of an action of the spec)", .{}),
        };
        if (e.doc.get(j, "state")) |s| switch (e.doc.node(s).kind) {
            .null => {},
            .obj => st.* = s,
            else => return try e.parse_failure(line, "\"state\" must be a JSON object " ++
                "mapping variable names to values", .{}),
        };
        if (e.doc.get(j, "params")) |p| if (e.doc.node(p).kind != .null) {
            return try e.parse_failure(line, "\"params\" is not supported; observe the " ++
                "variables the parameters affect instead", .{});
        };
        assert(action.* == none_u32 or e.doc.node(action.*).kind == .str);
        return null;
    }

    fn read_state(e: *Engine, s: u32, line: u32) Error!?ConformResult {
        assert(e.obs.items.len >= 1);
        const vals = e.obs_vals.items[e.obs.items[e.obs.items.len - 1].vals..][0..e.n];
        var k: u32 = 0;
        while (k < e.doc.entry_count(s)) : (k += 1) {
            const key = e.doc.entry_key(s, k);
            const idx = (if (key.len == 0) null else e.var_named(key)) orelse {
                const names = try e.name_list(.vars);
                defer e.gpa.free(names);
                return try e.parse_failure(line, "\"{s}\" is not a variable of the spec. " ++
                    "Its variables are: {s}.", .{ key, names });
            };
            if (vals[idx] != none_u32) return try e.parse_failure(
                line,
                "variable \"{s}\" is given twice in one observation",
                .{key},
            );
            vals[idx] = e.doc.entry_val(s, k);
        }
        assert(k == e.doc.entry_count(s));
        return null;
    }

    fn check_full(e: *Engine, line: u32) Error!?ConformResult {
        assert(e.opts.strict);
        assert(e.obs.items.len >= 1);
        const oi = e.obs.items.len - 1;
        var k: u32 = 0;
        while (k < e.n) : (k += 1) {
            if (e.obs_val(oi, k) != none_u32) continue;
            const name = e.env.name_text(e.env.vars.items[k]);
            return try e.parse_failure(line, "variable \"{s}\" is missing (every variable " ++
                "must be observed in strict mode)", .{name});
        }
        return null;
    }

    fn check_action(e: *Engine, a: u32, line: u32) Error!?ConformResult {
        const name = e.doc.str(a);
        assert(e.doc.node(a).kind == .str);
        assert(line >= 1);
        for (e.env.actions.items) |act| {
            if (eql(e.env.name_text(act.name), name)) return null;
        }
        const names = try e.name_list(.actions);
        defer e.gpa.free(names);
        return try e.parse_failure(line, "\"{s}\" is not an action of the spec. Its " ++
            "actions are: {s}.", .{ name, names });
    }

    /// The variable or action names, sorted and without duplicates, joined by ", ".
    fn name_list(e: *Engine, what: enum { vars, actions }) Error![]u8 {
        assert(e.env.frozen);
        var names: std.ArrayList([]const u8) = .empty;
        defer names.deinit(e.gpa);
        const count = if (what == .vars) e.n else e.env.actions.items.len;
        var k: usize = 0;
        while (k < count) : (k += 1) {
            const sid = if (what == .vars) e.env.vars.items[k] else e.env.actions.items[k].name;
            try names.append(e.gpa, e.env.name_text(sid));
        }
        std.mem.sort([]const u8, names.items, {}, less_text);
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(e.gpa);
        for (names.items, 0..) |text, i| {
            if (i > 0 and eql(names.items[i - 1], text)) continue;
            if (out.items.len > 0) try out.appendSlice(e.gpa, ", ");
            try out.appendSlice(e.gpa, text);
        }
        assert(out.items.len >= @min(count, 1));
        return out.toOwnedSlice(e.gpa);
    }

    fn action_is(e: *const Engine, ai: u32, name_node: u32) bool {
        assert(ai < e.env.actions.items.len);
        assert(name_node == none_u32 or e.doc.node(name_node).kind == .str);
        if (name_node == none_u32) return true;
        const want = e.doc.str(name_node);
        return eql(e.env.name_text(e.env.actions.items[ai].name), want);
    }

    // ---------------------------------------------------------------- the spec's states

    fn assumptions(e: *Engine) Error!?ConformResult {
        assert(e.env.frozen);
        assert(e.env.frames.items.len == 0);
        const got = e.env.check_assumptions() catch |err| {
            return try e.eval_failure(err, "Evaluating the assumptions failed.\n");
        };
        const fa = got orelse return null;
        var at: std.ArrayList(u8) = .empty;
        defer at.deinit(e.gpa);
        e.env.loc_text(fa.node, &at) catch return error.OutOfMemory;
        if (fa.errored) {
            const prefix = try std.fmt.allocPrint(
                e.gpa,
                "Evaluating assumption {s} failed.\n",
                .{at.items},
            );
            defer e.gpa.free(prefix);
            return try e.eval_failure(error.EvalFailed, prefix);
        }
        return try e.failure(.assumption, "Assumption {s} is false.", .{at.items});
    }

    /// The first PROPERTY violated by `s` as an initial state (`t` null) or by the step `s -> t`.
    fn violated(e: *Engine, s: []const ValueId, t: ?[]const ValueId) value.Error!u32 {
        assert(s.len == e.n);
        const props = if (t == null) e.env.implied_inits.items else e.env.implied_actions.items;
        assert(props.len < none_u32);
        for (props, 0..) |p, k| {
            if (!try e.env.eval_pred(p, s, t)) return @intCast(k);
        }
        return none_u32;
    }

    fn prop_failure(e: *Engine, err: value.Error, initial_state: bool) Error!ConformResult {
        assert(err == error.EvalFailed or err == error.OutOfMemory);
        assert(e.env.frozen);
        const what = if (initial_state) "a property" else "an action property";
        const prefix = try std.fmt.allocPrint(e.gpa, "Evaluating {s} failed.\n", .{what});
        defer e.gpa.free(prefix);
        return e.eval_failure(err, prefix);
    }

    fn in_model(e: *Engine, s: ?[]const ValueId, t: []const ValueId) value.Error!bool {
        assert(t.len == e.n);
        if (!e.opts.constraints) return true;
        for (e.env.constraints.items) |c| {
            if (!try e.env.eval_pred(c, t, null)) return false;
        }
        const from = s orelse return true;
        assert(from.len == e.n);
        for (e.env.action_constraints.items) |c| {
            if (!try e.env.eval_pred(c, from, t)) return false;
        }
        return true;
    }

    /// The fingerprint of a row (variables in order).
    fn row_fp(e: *Engine, r: []const ValueId) value.Error!u64 {
        assert(r.len == e.n);
        assert(e.env.frozen);
        var h: u64 = 0x5BD1_E995_0000_0001;
        for (r) |v| h = ValuePool.mix_add(h, (try e.env.pool.value_fp(v)).fold64());
        return ValuePool.mix_finish(h);
    }

    fn same_row(e: *Engine, a: []const ValueId, b: []const ValueId) value.Error!bool {
        assert(a.len == e.n);
        assert(b.len == e.n);
        for (a, b) |x, y| {
            if (!try e.env.pool.value_eq(x, y)) return false;
        }
        return true;
    }

    /// The key of `matched` for row `t`: the entry of an equal row, or a free key.
    fn find_key(e: *Engine, t: []const ValueId) value.Error!u64 {
        assert(t.len == e.n);
        assert(e.matched.count() <= e.next.items.len);
        var key = try e.row_fp(t);
        const probes_max: usize = e.matched.count() + 1;
        var probe: usize = 0;
        while (probe < probes_max) : (probe += 1) {
            const slot = e.matched.get(key) orelse return key;
            if (try e.same_row(e.row(e.next.items[slot.pos]), t)) return key;
            key = ValuePool.mix_finish(key +% 1);
        }
        unreachable;
    }

    /// Stores `r` (promoting it) as a new node.
    fn add_node(e: *Engine, r: []const ValueId, nd: Node) value.Error!u32 {
        assert(r.len == e.n);
        assert(nd.parent == none_u32 or nd.parent < e.nodes.items.len);
        const id: u32 = @intCast(e.nodes.items.len);
        const before = e.rows.items.len;
        errdefer e.rows.shrinkRetainingCapacity(before);
        for (r) |v| try e.rows.append(e.gpa, try e.env.pool.promote(v));
        try e.nodes.append(e.gpa, nd);
        return id;
    }

    fn initial(e: *Engine) Error!?ConformResult {
        assert(e.frontier.items.len == 0);
        assert(e.n > 0 or e.obs.items.len == 0);
        e.succ_rows.clearRetainingCapacity();
        e.env.eval_init(&e.succ_rows) catch |err| return try e.eval_failure(err, "");
        const total = if (e.n == 0) 0 else e.succ_rows.items.len / e.n;
        e.next.clearRetainingCapacity();
        e.matched.clearRetainingCapacity();
        var k: usize = 0;
        while (k < total) : (k += 1) {
            const r = e.succ_rows.items[k * e.n ..][0..e.n];
            if (try e.initial_one(r)) |res| return res;
            if (e.next.items.len > e.opts.limit) return try e.failure(
                .limit,
                "The spec has more than {d} initial states.",
                .{e.opts.limit},
            );
        }
        std.mem.swap(std.ArrayList(u32), &e.frontier, &e.next);
        e.env.reset_scratch();
        return null;
    }

    fn initial_one(e: *Engine, r: []const ValueId) Error!?ConformResult {
        assert(r.len == e.n);
        assert(e.next.items.len <= e.opts.limit);
        const key = e.find_key(r) catch |err| return try e.eval_failure(err, "");
        if (e.matched.contains(key)) return null;
        const ok = e.in_model(null, r) catch |err| return try e.eval_failure(err, "");
        if (!ok) return null;
        const prop = e.violated(r, null) catch |err| return try e.prop_failure(err, true);
        var nd: Node = .{ .parent = none_u32, .act = act_init, .obs = none_u32, .bad = none_u32 };
        if (prop != none_u32) {
            nd.bad = @intCast(e.bad.items.len);
            const at: u32 = @intCast(e.nodes.items.len);
            try e.bad.append(e.gpa, .{ .node = at, .prop = prop, .init = true });
        }
        const id = e.add_node(r, nd) catch |err| return try e.eval_failure(err, "");
        const slot: Slot = .{ .pos = @intCast(e.next.items.len), .clean = prop == none_u32 };
        try e.matched.put(e.gpa, key, slot);
        try e.next.append(e.gpa, id);
        return null;
    }

    fn obs_match(e: *Engine, oi: usize, r: []const ValueId) value.Error!bool {
        assert(r.len == e.n);
        assert(oi < e.obs.items.len);
        var k: usize = 0;
        while (k < e.n) : (k += 1) {
            const j = e.obs_val(oi, k);
            if (j == none_u32) continue;
            if (!try e.matcher.matches(j, r[k])) return false;
        }
        return true;
    }

    // ---------------------------------------------------------------- one observation

    fn observe(e: *Engine, oi: u32) Error!?ConformResult {
        assert(oi < e.obs.items.len);
        assert(e.frontier.items.len > 0 or oi == 0);
        e.cut = 0;
        e.created = 0;
        e.next.clearRetainingCapacity();
        e.matched.clearRetainingCapacity();
        if (try e.advance(oi)) |r| return r;
        e.env.reset_scratch();
        if (e.next.items.len == 0) return try e.mismatch(oi);
        if (try e.check_invariants(oi)) |r| return r;
        if (try e.check_props(oi)) |r| return r;
        std.mem.swap(std.ArrayList(u32), &e.frontier, &e.next);
        assert(e.frontier.items.len > 0);
        return null;
    }

    /// Fills `next` with the states matching observation `oi` reachable from `frontier`: the
    /// initial states themselves for a first observation without an action, else by one step
    /// (or by no step with `stutter`).
    fn advance(e: *Engine, oi: u32) Error!?ConformResult {
        const o = e.obs.items[oi];
        assert(e.next.items.len == 0);
        const plain = o.action == none_u32;
        if (oi == 0 and plain) {
            for (e.frontier.items) |f| {
                const ok = e.obs_match(oi, e.row(f)) catch |err| return try e.eval_failure(err, "");
                if (!ok) continue;
                e.nodes.items[f].obs = oi;
                try e.next.append(e.gpa, f);
            }
            return null;
        }
        if (e.opts.stutter and plain) {
            if (try e.stutter_matches(oi)) |r| return r;
        }
        var k: usize = 0;
        while (k < e.frontier.items.len) : (k += 1) {
            if (try e.expand(e.frontier.items[k], oi)) |r| return r;
            e.env.reset_scratch();
        }
        assert(k == e.frontier.items.len);
        return null;
    }

    /// The current states that match `oi` without a step (a stuttering step satisfies every
    /// `[A]_v`).
    fn stutter_matches(e: *Engine, oi: u32) Error!?ConformResult {
        assert(e.opts.stutter);
        assert(e.next.items.len == 0);
        for (e.frontier.items) |f| {
            const r = e.row(f);
            const ok = e.obs_match(oi, r) catch |err| return try e.eval_failure(err, "");
            if (!ok) continue;
            const key = e.find_key(r) catch |err| return try e.eval_failure(err, "");
            if (e.matched.contains(key)) continue;
            const bad = e.nodes.items[f].bad;
            const nd: Node = .{ .parent = f, .act = act_stutter, .obs = oi, .bad = bad };
            e.cur.clearRetainingCapacity();
            try e.cur.appendSlice(e.gpa, r);
            const id = e.add_node(e.cur.items, nd) catch |err| return try e.eval_failure(err, "");
            const slot: Slot = .{ .pos = @intCast(e.next.items.len), .clean = bad == none_u32 };
            try e.matched.put(e.gpa, key, slot);
            try e.next.append(e.gpa, id);
            e.created += 1;
            if (e.created > e.opts.limit) return try e.limit_failure(oi);
        }
        return null;
    }

    /// The successors of node `f` that match observation `oi`. A state is kept once, with a
    /// way to it that violates no property when there is one.
    fn expand(e: *Engine, f: u32, oi: u32) Error!?ConformResult {
        assert(f < e.nodes.items.len);
        const o = e.obs.items[oi];
        e.cur.clearRetainingCapacity();
        try e.cur.appendSlice(e.gpa, e.row(f));
        const s = e.cur.items;
        e.succ_rows.clearRetainingCapacity();
        e.succ_acts.clearRetainingCapacity();
        e.env.eval_next(s, &e.succ_rows, &e.succ_acts) catch |err| {
            return try e.eval_failure(err, "");
        };
        for (e.succ_acts.items, 0..) |ai, k| {
            if (!e.action_is(ai, o.action)) continue;
            const t = e.succ_rows.items[k * e.n ..][0..e.n];
            const r = e.successor(f, s, t, ai, oi) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return try e.eval_failure(err, ""),
            };
            if (r) |res| return res;
        }
        assert(e.succ_rows.items.len == e.succ_acts.items.len * e.n);
        return null;
    }

    fn successor(
        e: *Engine,
        f: u32,
        s: []const ValueId,
        t: []const ValueId,
        ai: u32,
        oi: u32,
    ) value.Error!?ConformResult {
        assert(s.len == e.n and t.len == e.n);
        assert(ai < e.env.actions.items.len);
        if (!try e.obs_match(oi, t)) return null;
        const key = try e.find_key(t);
        const was = e.matched.get(key);
        if (was != null and was.?.clean) return null;
        if (!try e.in_model(s, t)) {
            if (was == null) e.cut += 1;
            return null;
        }
        const from = e.nodes.items[f].bad;
        var prop: u32 = none_u32;
        if (from == none_u32) prop = e.violated(s, t) catch |err| {
            return try e.prop_failure(err, false);
        };
        const clean = from == none_u32 and prop == none_u32;
        if (was != null and !clean) return null;
        var nd: Node = .{ .parent = f, .act = @intCast(ai), .obs = oi, .bad = from };
        if (prop != none_u32) {
            nd.bad = @intCast(e.bad.items.len);
            const at: u32 = @intCast(e.nodes.items.len);
            try e.bad.append(e.gpa, .{ .node = at, .prop = prop, .init = false });
        }
        const id = try e.add_node(t, nd);
        if (was) |w| {
            e.next.items[w.pos] = id;
        } else try e.next.append(e.gpa, id);
        const pos: u32 = if (was) |w| w.pos else @intCast(e.next.items.len - 1);
        try e.matched.put(e.gpa, key, .{ .pos = pos, .clean = clean });
        e.created += 1;
        if (e.created <= e.opts.limit) return null;
        return try e.limit_failure(oi);
    }

    fn limit_failure(e: *Engine, oi: u32) Error!ConformResult {
        const line = e.obs.items[oi].line;
        assert(e.created > e.opts.limit);
        var r = try e.failure(.limit, "More than {d} spec states are consistent with the " ++
            "trace at line {d}; the check was stopped without a verdict.", .{ e.opts.limit, line });
        r.step_index = oi;
        r.line = line;
        r.matched = oi;
        assert(r.kind == .limit);
        return r;
    }

    // ---------------------------------------------------------------- verdicts

    /// The INVARIANTs on the matched states: a violation when every one of them violates one.
    fn check_invariants(e: *Engine, oi: u32) Error!?ConformResult {
        const invs = e.env.invariants.items;
        assert(e.next.items.len > 0);
        assert(oi < e.obs.items.len);
        if (invs.len == 0) return null;
        try e.counts.resize(e.gpa, invs.len);
        @memset(e.counts.items, 0);
        var bad_total: usize = 0;
        var first: u32 = none_u32;
        var first_inv: usize = 0;
        for (e.next.items) |id| {
            for (invs, 0..) |p, k| {
                const ok = e.env.eval_pred(p, e.row(id), null) catch |err| {
                    const prefix = try std.fmt.allocPrint(e.gpa, "Evaluating invariant {s} " ++
                        "failed.\n", .{e.env.name_text(p.name)});
                    defer e.gpa.free(prefix);
                    return try e.eval_failure(err, prefix);
                };
                if (ok) continue;
                e.counts.items[k] += 1;
                bad_total += 1;
                if (first == none_u32) {
                    first = id;
                    first_inv = k;
                }
                break;
            }
        }
        e.env.reset_scratch();
        const line = e.obs.items[oi].line;
        if (bad_total == e.next.items.len) {
            const name = e.env.name_text(invs[first_inv].name);
            var r = try e.verdict(.invariant_violation, oi, first, name);
            r.message = try std.fmt.allocPrint(e.gpa, "Invariant {s} is violated by the " ++
                "recorded behaviour at line {d}.", .{ name, line });
            return r;
        }
        try e.invariant_notes(line);
        return null;
    }

    fn invariant_notes(e: *Engine, line: u32) Error!void {
        const invs = e.env.invariants.items;
        assert(e.counts.items.len == invs.len);
        assert(e.obs.items.len > 0);
        if (e.noted_inv.items.len < invs.len) {
            try e.noted_inv.appendNTimes(e.gpa, false, invs.len - e.noted_inv.items.len);
        }
        for (invs, 0..) |p, k| {
            if (e.counts.items[k] == 0 or e.noted_inv.items[k]) continue;
            e.noted_inv.items[k] = true;
            e.has_violation_note = true;
            try e.note("Invariant {s} is violated in {d} of the {d} spec states consistent " ++
                "with the trace at line {d}. The trace does not say which state the system " ++
                "was in; model-check the spec.", .{
                e.env.name_text(p.name), e.counts.items[k], e.next.items.len, line,
            });
        }
        assert(e.noted_inv.items.len == invs.len);
    }

    /// The PROPERTY entries on the behaviours to the matched states: a violation when every one
    /// of them has one.
    fn check_props(e: *Engine, oi: u32) Error!?ConformResult {
        assert(e.next.items.len > 0);
        assert(oi < e.obs.items.len);
        var with: usize = 0;
        for (e.next.items) |id| with += @intFromBool(e.nodes.items[id].bad != none_u32);
        if (with < e.next.items.len) return try e.prop_notes(oi, with);
        const b = e.bad.items[e.nodes.items[e.next.items[0]].bad];
        const name = e.prop_name(b);
        const at = e.line_at(e.next.items[0], b.node);
        const kind: ConformKind = if (b.init) .property_violation else .action_property_violation;
        var r = try e.verdict(kind, oi, b.node, name);
        r.line = at;
        r.message = if (b.init)
            try std.fmt.allocPrint(e.gpa, "Property {s} is violated by the initial state of " ++
                "the recorded behaviour.", .{name})
        else
            try std.fmt.allocPrint(e.gpa, "Action property {s} is violated by the recorded " ++
                "behaviour at line {d}.", .{ name, at });
        return r;
    }

    fn prop_notes(e: *Engine, oi: u32, with: usize) Error!?ConformResult {
        assert(with < e.next.items.len);
        const total = e.env.implied_inits.items.len + e.env.implied_actions.items.len;
        if (with == 0) return null;
        if (e.noted_prop.items.len < total) {
            try e.noted_prop.appendNTimes(e.gpa, false, total - e.noted_prop.items.len);
        }
        assert(e.noted_prop.items.len == total);
        for (e.next.items) |id| {
            const bi = e.nodes.items[id].bad;
            if (bi == none_u32) continue;
            const b = e.bad.items[bi];
            const slot = if (b.init) b.prop else e.env.implied_inits.items.len + b.prop;
            if (e.noted_prop.items[slot]) continue;
            e.noted_prop.items[slot] = true;
            e.has_violation_note = true;
            const what = if (b.init) "Property" else "Action property";
            try e.note("{s} {s} is violated on the way to {d} of the {d} spec states consistent " ++
                "with the trace at line {d}. The trace does not say which state the system was " ++
                "in; model-check the spec.", .{
                what, e.prop_name(b), with, e.next.items.len, e.obs.items[oi].line,
            });
        }
        return null;
    }

    fn prop_name(e: *const Engine, b: Bad) []const u8 {
        const props = if (b.init) e.env.implied_inits.items else e.env.implied_actions.items;
        assert(b.prop < props.len);
        assert(b.node < e.nodes.items.len);
        return e.env.name_text(props[b.prop].name);
    }

    /// The trace line of the observation state `at` was matched to on the behaviour to `node`
    /// (the first observation's line for an unobserved initial state).
    fn line_at(e: *const Engine, node: u32, at: u32) u32 {
        assert(node < e.nodes.items.len);
        assert(at < e.nodes.items.len);
        var i = node;
        var line: u32 = e.obs.items[0].line;
        var guard: usize = 0;
        while (guard <= e.nodes.items.len) : (guard += 1) {
            const nd = e.nodes.items[i];
            if (nd.obs != none_u32) line = e.obs.items[nd.obs].line;
            if (i == at or nd.parent == none_u32) return line;
            i = nd.parent;
        }
        unreachable;
    }

    /// A verdict about observation `oi` with the behaviour to `node` as its trace.
    fn verdict(
        e: *Engine,
        kind: ConformKind,
        oi: u32,
        node: u32,
        name: []const u8,
    ) Error!ConformResult {
        assert(kind != .ok);
        assert(node < e.nodes.items.len);
        const owned = try e.gpa.dupe(u8, name);
        errdefer e.gpa.free(owned);
        return .{
            .kind = kind,
            .step_index = oi,
            .line = e.obs.items[oi].line,
            .violated_name = owned,
            .trace_text = try e.behaviour_text(node, null),
            .matched = oi + 1,
            .candidates = @intCast(e.next.items.len),
        };
    }

    /// The behaviour to `node` (and then `extra`, a scratch row, when given) in TLC's layout.
    fn behaviour_text(e: *Engine, node: u32, extra: ?[]const ValueId) Error![]const u8 {
        assert(node < e.nodes.items.len);
        var chain: std.ArrayList(u32) = .empty;
        defer chain.deinit(e.gpa);
        var i = node;
        while (i != none_u32) : (i = e.nodes.items[i].parent) try chain.append(e.gpa, i);
        assert(chain.items.len <= e.nodes.items.len);
        std.mem.reverse(u32, chain.items);
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(e.gpa);
        for (chain.items, 0..) |id, k| {
            const nxt: ?[]const ValueId = if (k + 1 < chain.items.len)
                e.row(chain.items[k + 1])
            else
                extra;
            const act = e.nodes.items[id].act;
            try simulate.write_state(e.gpa, e.env, &out, k + 1, act, e.row(id), nxt);
        }
        return out.toOwnedSlice(e.gpa);
    }

    // ---------------------------------------------------------------- mismatch diagnosis

    /// Observation `oi` matches nothing: what was observed and how the nearest spec states
    /// differ from it.
    fn mismatch(e: *Engine, oi: u32) Error!ConformResult {
        const o = e.obs.items[oi];
        assert(e.next.items.len == 0);
        assert(e.frontier.items.len > 0 or oi == 0);
        var msg: std.ArrayList(u8) = .empty;
        defer msg.deinit(e.gpa);
        const raw = e.doc.raw(o.entry);
        const initial_only = oi == 0 and o.action == none_u32;
        if (initial_only) {
            try msg.print(e.gpa, "No initial state of the spec matches the observation at " ++
                "line {d}: {s}\n", .{ o.line, raw });
        } else if (oi == 0) {
            try msg.print(e.gpa, "No step from an initial state of the spec matches the " ++
                "observation at line {d}: {s}\n", .{ o.line, raw });
        } else {
            try msg.print(e.gpa, "No step from the {d} spec state(s) consistent with the trace " ++
                "up to line {d} matches the observation at line {d}: {s}\n", .{
                e.frontier.items.len, e.obs.items[oi - 1].line, o.line, raw,
            });
        }
        if (e.cut > 0) try msg.print(e.gpa, "{d} matching state(s) were excluded by a " ++
            "CONSTRAINT or ACTION_CONSTRAINT of the configuration.\n", .{e.cut});
        var r: ConformResult = .{
            .kind = if (oi == 0) .init_mismatch else .step_mismatch,
            .step_index = oi,
            .line = o.line,
            .matched = oi,
            .candidates = @intCast(e.frontier.items.len),
        };
        errdefer r.deinit(e.gpa);
        if (e.frontier.items.len == 0) {
            try msg.appendSlice(
                e.gpa,
                "The spec has 0 initial states matching the configuration.\n",
            );
        } else {
            const w = e.witness();
            if (initial_only) try e.nearest_inits(oi, &msg) else try e.nearest_steps(oi, w, &msg);
            e.env.reset_scratch();
            if (!initial_only) r.trace_text = try e.behaviour_text(w, null);
        }
        while (msg.items.len > 0 and msg.items[msg.items.len - 1] == '\n') _ = msg.pop();
        r.message = try msg.toOwnedSlice(e.gpa);
        return r;
    }

    /// The candidate to explain a mismatch from: the first reached without a violation.
    fn witness(e: *const Engine) u32 {
        assert(e.frontier.items.len > 0);
        for (e.frontier.items) |f| {
            if (e.nodes.items[f].bad == none_u32) return f;
        }
        assert(e.frontier.items[0] < e.nodes.items.len);
        return e.frontier.items[0];
    }

    const nearest_max: usize = 3;

    fn nearest_inits(e: *Engine, oi: u32, msg: *std.ArrayList(u8)) Error!void {
        assert(oi == 0);
        assert(e.frontier.items.len > 0);
        const shown = @min(e.frontier.items.len, nearest_max);
        try msg.print(e.gpa, "The spec has {d} initial state(s); the first {d}:\n", .{
            e.frontier.items.len, shown,
        });
        for (e.frontier.items[0..shown]) |f| {
            try msg.appendSlice(e.gpa, "  - initial state:");
            try e.differences(oi, e.row(f), msg);
        }
    }

    fn nearest_steps(e: *Engine, oi: u32, w: u32, msg: *std.ArrayList(u8)) Error!void {
        const o = e.obs.items[oi];
        assert(w < e.nodes.items.len);
        assert(oi > 0 or o.action != none_u32);
        e.cur.clearRetainingCapacity();
        try e.cur.appendSlice(e.gpa, e.row(w));
        e.succ_rows.clearRetainingCapacity();
        e.succ_acts.clearRetainingCapacity();
        e.env.eval_next(e.cur.items, &e.succ_rows, &e.succ_acts) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            try msg.print(e.gpa, "Computing the steps from there failed: {s}\n", .{
                e.env.error_text(),
            });
            return;
        };
        var named: usize = 0;
        for (e.succ_acts.items) |ai| named += @intFromBool(e.action_is(ai, o.action));
        if (o.action != none_u32 and named == 0) try msg.print(e.gpa, "Action {s} has no " ++
            "step from there (it is not enabled).\n", .{e.doc.str(o.action)});
        try msg.print(e.gpa, "The spec allows {d} step(s) from there", .{e.succ_acts.items.len});
        const pick_named = named > 0;
        var shown: usize = 0;
        for (e.succ_acts.items, 0..) |ai, k| {
            if (shown == nearest_max) break;
            if (pick_named and !e.action_is(ai, o.action)) continue;
            if (shown == 0) try msg.appendSlice(e.gpa, "; the first ones:\n");
            shown += 1;
            const a = e.env.actions.items[ai];
            const label = e.env.name_text(a.name);
            try msg.print(e.gpa, "  - {s}{s}:", .{ label, e.env.action_params(a) });
            try e.differences(oi, e.succ_rows.items[k * e.n ..][0..e.n], msg);
        }
        if (shown == 0) try msg.appendSlice(e.gpa, ".\n");
    }

    /// ` x = 1 (observed 2), y = ..` for the observed variables whose value differs.
    fn differences(e: *Engine, oi: u32, r: []const ValueId, msg: *std.ArrayList(u8)) Error!void {
        assert(r.len == e.n);
        assert(oi < e.obs.items.len);
        var listed: usize = 0;
        var k: usize = 0;
        while (k < e.n) : (k += 1) {
            const j = e.obs_val(oi, k);
            if (j == none_u32) continue;
            const same = e.matcher.matches(j, r[k]) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => false,
            };
            if (same) continue;
            try msg.appendSlice(e.gpa, if (listed == 0) " " else ", ");
            try msg.print(e.gpa, "{s} = ", .{e.env.name_text(e.env.vars.items[k])});
            e.env.pool.format_value(r[k], msg) catch return error.OutOfMemory;
            try msg.print(e.gpa, " (observed {s})", .{e.doc.raw(j)});
            listed += 1;
        }
        if (listed == 0) try msg.appendSlice(e.gpa, " matches the observed variables");
        try msg.append(e.gpa, '\n');
    }
};

// ==================================================================== tests

const testing = std.testing;
const TestModel = simulate.TestModel;

fn conform_text(
    tla: []const u8,
    cfg: []const u8,
    trace: []const u8,
    opts: ConformOptions,
) !ConformResult {
    assert(tla.len > 0 and cfg.len > 0);
    assert(opts.limit >= 1);
    const m = try TestModel.create(testing.allocator, tla, cfg);
    defer m.destroy(testing.allocator);
    return check_trace(testing.allocator, &m.env, trace, opts);
}

const queue_tla =
    \\---- MODULE Queue ----
    \\EXTENDS Naturals, Sequences
    \\CONSTANT Procs
    \\VARIABLES pc, q, n
    \\Init == pc = [p \in Procs |-> "idle"] /\ q = <<>> /\ n = 0
    \\Send(p) == /\ pc[p] = "idle" /\ pc' = [pc EXCEPT ![p] = "sent"]
    \\           /\ q' = Append(q, p) /\ n' = n + 1
    \\Recv == /\ q /= <<>> /\ q' = Tail(q) /\ pc' = [pc EXCEPT ![Head(q)] = "idle"]
    \\        /\ n' = n - 1
    \\Next == (\E p \in Procs : Send(p)) \/ Recv
    \\Small == n < 2
    \\Grow == [][n' >= n]_n
    \\====
;
const queue_cfg = "INIT Init\nNEXT Next\nCONSTANT Procs = {p1, p2}\n";

test "conform: JSON parser builds nodes, decodes escapes and numbers" {
    var doc: JsonDoc = .{};
    defer doc.deinit(testing.allocator);
    var diag: JsonDiag = .{};
    const src =
        \\ {"a": [1, -2, 3.0, 1.5, 1e2, true, null],
        \\  "s": "x\"\\\n\u00e9\ud83d\ude00", "o": {}, "e": []}
    ;
    const root = try parse_json(testing.allocator, src, &doc, &diag);
    try testing.expectEqual(@as(u32, 4), doc.entry_count(root));
    const a = doc.items(doc.get(root, "a").?);
    try testing.expectEqual(@as(usize, 7), a.len);
    try testing.expectEqual(@as(i64, -2), doc.node(a[1]).int);
    try testing.expectEqual(JsonKind.int, doc.node(a[2]).kind);
    try testing.expectEqual(@as(i64, 3), doc.node(a[2]).int);
    try testing.expectEqual(JsonKind.num, doc.node(a[3]).kind);
    try testing.expectEqual(@as(i64, 100), doc.node(a[4]).int);
    try testing.expectEqual(JsonKind.bool, doc.node(a[5]).kind);
    try testing.expectEqual(JsonKind.null, doc.node(a[6]).kind);
    const s = doc.str(doc.get(root, "s").?);
    try testing.expectEqualStrings("x\"\\\n\xc3\xa9\xf0\x9f\x98\x80", s);
    try testing.expectEqual(@as(u32, 0), doc.entry_count(doc.get(root, "o").?));
    try testing.expectEqual(@as(usize, 0), doc.items(doc.get(root, "e").?).len);
    try testing.expectEqual(@as(u32, 2), doc.node(doc.get(root, "s").?).line);
    const raw_a = doc.raw(doc.get(root, "a").?);
    try testing.expectEqualStrings("[1, -2, 3.0, 1.5, 1e2, true, null]", raw_a);
}

test "conform: JSON errors carry their line; nesting is bounded without recursion" {
    const bad = [_]struct { src: []const u8, line: u32, msg: []const u8 }{
        .{ .src = "[1,\n2,]", .line = 2, .msg = "invalid JSON value" },
        .{ .src = "{\"a\" 1}", .line = 1, .msg = "expected ':' after a key in a JSON object" },
        .{ .src = "{\"a\": 1,}", .line = 1, .msg = "expected a string key in a JSON object" },
        .{ .src = "[1 2]", .line = 1, .msg = "expected ',' or ']' in a JSON array" },
        .{ .src = "\"\\ud800\"", .line = 1, .msg = "unpaired surrogate in a JSON string" },
        .{ .src = "\n\n-", .line = 3, .msg = "invalid JSON number" },
        .{ .src = "[] x", .line = 1, .msg = "unexpected text after the JSON value" },
    };
    for (bad) |b| {
        var doc: JsonDoc = .{};
        defer doc.deinit(testing.allocator);
        var diag: JsonDiag = .{};
        const got = parse_json(testing.allocator, b.src, &doc, &diag);
        try testing.expectError(error.InvalidJson, got);
        try testing.expectEqualStrings(b.msg, diag.message);
        try testing.expectEqual(b.line, diag.line);
    }
    const deep = "[" ** 300 ++ "]" ** 300;
    var doc: JsonDoc = .{};
    defer doc.deinit(testing.allocator);
    var diag: JsonDiag = .{};
    try testing.expectError(error.InvalidJson, parse_json(testing.allocator, deep, &doc, &diag));
    try testing.expectEqualStrings("JSON is nested too deeply", diag.message);
    var ok_doc: JsonDoc = .{};
    defer ok_doc.deinit(testing.allocator);
    const fine = "[" ** 256 ++ "]" ** 256;
    _ = try parse_json(testing.allocator, fine, &ok_doc, &diag);
}

test "conform: traces are JSON Lines (blank lines skipped) or one array" {
    var doc: JsonDoc = .{};
    defer doc.deinit(testing.allocator);
    var entries: std.ArrayList(u32) = .empty;
    defer entries.deinit(testing.allocator);
    var diag: JsonDiag = .{};
    try parse_trace(testing.allocator, "{\"x\":1}\n\n  \n{\"x\":2}\n", &doc, &entries, &diag);
    try testing.expectEqual(@as(usize, 2), entries.items.len);
    try testing.expectEqual(@as(u32, 4), doc.node(entries.items[1]).line);
    var doc2: JsonDoc = .{};
    defer doc2.deinit(testing.allocator);
    var e2: std.ArrayList(u32) = .empty;
    defer e2.deinit(testing.allocator);
    const arr = "\xEF\xBB\xBF[\n{\"x\":1},\n\n{\"x\":2}]";
    try parse_trace(testing.allocator, arr, &doc2, &e2, &diag);
    try testing.expectEqual(@as(usize, 2), e2.items.len);
    try testing.expectEqual(@as(u32, 4), doc2.node(e2.items[1]).line);
    var doc3: JsonDoc = .{};
    defer doc3.deinit(testing.allocator);
    var e3: std.ArrayList(u32) = .empty;
    defer e3.deinit(testing.allocator);
    const bad = parse_trace(testing.allocator, "{\"x\":1}\n{\"x\":2} {}\n", &doc3, &e3, &diag);
    try testing.expectError(error.InvalidJson, bad);
    try testing.expectEqual(@as(u32, 2), diag.line);
}

/// Parses `json` and converts it, then reports whether `matches(match_json, value)`.
fn match_case(m: *TestModel, json: []const u8, match_json: []const u8) !bool {
    assert(json.len > 0 and match_json.len > 0);
    assert(m.env.frozen);
    var doc: JsonDoc = .{};
    defer doc.deinit(testing.allocator);
    var diag: JsonDiag = .{};
    const src = try std.mem.concat(testing.allocator, u8, &.{ "[", json, ",", match_json, "]" });
    defer testing.allocator.free(src);
    const root = try parse_json(testing.allocator, src, &doc, &diag);
    const pair_ids = doc.items(root);
    const v = try json_to_value(testing.allocator, &doc, pair_ids[0], &m.env.pool);
    var mt = Matcher.init(testing.allocator, &doc, &m.env.pool);
    defer mt.deinit();
    return mt.matches(pair_ids[1], v);
}

test "conform: JSON matches TLA+ values by the value's own kind" {
    const m = try TestModel.create(testing.allocator, queue_tla, queue_cfg);
    defer m.destroy(testing.allocator);
    try testing.expect(try match_case(m, "{\"$set\": [1, 2, 3]}", "[3, 1, 2]"));
    try testing.expect(!try match_case(m, "{\"$set\": [1, 2, 3]}", "[3, 1, 1]"));
    try testing.expect(!try match_case(m, "{\"$set\": [1, 2, 3]}", "[1, 2]"));
    try testing.expect(try match_case(m, "[1, 2]", "[1, 2]"));
    try testing.expect(!try match_case(m, "[1, 2]", "[2, 1]"));
    try testing.expect(try match_case(m, "[1, 2]", "{\"2\": 2, \"1\": 1}"));
    try testing.expect(try match_case(m, "{\"a\": 1, \"b\": \"x\"}", "{\"b\": \"x\", \"a\": 1.0}"));
    try testing.expect(!try match_case(m, "{\"a\": 1, \"b\": \"x\"}", "{\"a\": 1}"));
    try testing.expect(try match_case(m, "{\"a\": 1, \"b\": \"x\"}", "{\"a\": 1, \"...\": 0}"));
    try testing.expect(!try match_case(m, "{\"a\": 1}", "{\"a\": 1, \"c\": 2, \"...\": 0}"));
    try testing.expect(try match_case(m, "{\"$model\": \"p1\"}", "\"p1\""));
    try testing.expect(!try match_case(m, "{\"$model\": \"p1\"}", "\"p2\""));
    try testing.expect(!try match_case(m, "1", "1.5"));
    try testing.expect(!try match_case(m, "1", "null"));
    const fn_mixed = "{\"$fn\": [[{\"$model\": \"p1\"}, 1], [\"k\", 2]]}";
    try testing.expect(try match_case(m, fn_mixed, "{\"p1\": 1, \"k\": 2}"));
    const fn_ints = "{\"$fn\": [[10, true], [20, false]]}";
    try testing.expect(try match_case(m, fn_ints, "{\"20\": false, \"10\": true}"));
    // nested: a set of records holding sequences and model values
    const nested = "{\"$set\": [{\"a\": [1, 2], \"b\": {\"$model\": \"p1\"}}, " ++
        "{\"a\": [], \"b\": \"p2\"}]}";
    const good = "[{\"a\": [], \"b\": \"p2\"}, {\"b\": \"p1\", \"a\": [1, 2]}]";
    const swapped = "[{\"a\": [], \"b\": \"p2\"}, {\"b\": \"p1\", \"a\": [2, 1]}]";
    try testing.expect(try match_case(m, nested, good));
    try testing.expect(!try match_case(m, nested, swapped));
    // the partial record matches both elements, the full one only the first: an augmenting
    // path moves the partial one
    const recs = "{\"$set\": [{\"a\": 1, \"b\": 2}, {\"a\": 1, \"b\": 3}]}";
    try testing.expect(try match_case(m, recs, "[{\"a\": 1, \"...\": 0}, {\"b\": 2, \"a\": 1}]"));
    try testing.expect(try match_case(m, recs, "[{\"b\": 3, \"a\": 1}, {\"a\": 1, \"...\": 0}]"));
    try testing.expect(!try match_case(m, recs, "[{\"a\": 1, \"...\": 0}, {\"b\": 4, \"a\": 1}]"));
}

test "conform: json_to_value builds sets, records, functions and model values" {
    const m = try TestModel.create(testing.allocator, queue_tla, queue_cfg);
    defer m.destroy(testing.allocator);
    const cases = [_][2][]const u8{
        .{ "{\"$set\": [3, 1, 2, 1]}", "{1, 2, 3}" },
        .{ "[\"a\", true, -4]", "<<\"a\", TRUE, -4>>" },
        .{ "{\"y\": [], \"x\": {\"$model\": \"p2\"}}", "[x |-> p2, y |-> <<>>]" },
        .{ "{\"$fn\": [[2, \"b\"], [1, \"a\"]]}", "<<\"a\", \"b\">>" },
        .{ "{}", "<<>>" },
    };
    for (cases) |c| {
        var doc: JsonDoc = .{};
        defer doc.deinit(testing.allocator);
        var diag: JsonDiag = .{};
        const root = try parse_json(testing.allocator, c[0], &doc, &diag);
        const v = try json_to_value(testing.allocator, &doc, root, &m.env.pool);
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(testing.allocator);
        try m.env.pool.format_value(v, &out);
        try testing.expectEqualStrings(c[1], out.items);
    }
    var doc: JsonDoc = .{};
    defer doc.deinit(testing.allocator);
    var diag: JsonDiag = .{};
    const root = try parse_json(testing.allocator, "[1, null]", &doc, &diag);
    const bad = json_to_value(testing.allocator, &doc, root, &m.env.pool);
    try testing.expectError(error.EvalFailed, bad);
    m.env.reset_scratch();
}

test "conform: a valid trace conforms (bare states, observations, array; partial states)" {
    const bare =
        \\{"pc": {"p1": "idle", "p2": "idle"}, "q": [], "n": 0}
        \\{"pc": {"p1": "sent", "p2": "idle"}, "q": ["p1"], "n": 1}
        \\
        \\{"pc": {"p1": "sent", "p2": "sent"}, "q": ["p1", "p2"], "n": 2}
        \\{"pc": {"p1": "idle", "...": 0}, "q": ["p2"]}
    ;
    var r = try conform_text(queue_tla, queue_cfg, bare, .{});
    defer r.deinit(testing.allocator);
    try testing.expectEqual(ConformKind.ok, r.kind);
    try testing.expectEqual(@as(u8, 0), r.exit_code());
    try testing.expectEqual(@as(u32, 4), r.observations);
    try testing.expectEqual(@as(u32, 4), r.matched);
    try testing.expectEqual(@as(u32, 1), r.candidates);
    const wrapped =
        \\[{"state": {"n": 0}, "ts": 1},
        \\ {"action": "Send", "state": {"q": ["p2"]}},
        \\ {"note": "ignored"},
        \\ {"action": "Recv"}]
    ;
    var w = try conform_text(queue_tla, queue_cfg, wrapped, .{});
    defer w.deinit(testing.allocator);
    try testing.expectEqual(ConformKind.ok, w.kind);
    try testing.expectEqual(@as(u32, 3), w.observations);
    try testing.expectEqual(@as(u32, 1), w.ignored);
}

test "conform: a wrong initial state is caught at step 0" {
    const trace = "{\"q\": [], \"n\": 1}\n{\"n\": 2}\n";
    var r = try conform_text(queue_tla, queue_cfg, trace, .{});
    defer r.deinit(testing.allocator);
    try testing.expectEqual(ConformKind.init_mismatch, r.kind);
    try testing.expectEqual(exit_mismatch, r.exit_code());
    try testing.expectEqual(@as(u32, 0), r.step_index);
    try testing.expectEqual(@as(u32, 1), r.line);
    try testing.expectEqualStrings(
        "No initial state of the spec matches the observation at line 1: " ++
            "{\"q\": [], \"n\": 1}\n" ++
            "The spec has 1 initial state(s); the first 1:\n" ++
            "  - initial state: n = 0 (observed 1)",
        r.message.?,
    );
}

test "conform: an impossible transition is caught at its exact step" {
    const trace =
        \\{"n": 0}
        \\{"q": ["p1"], "n": 1}
        \\{"q": ["p1", "p1"], "n": 2}
    ;
    var r = try conform_text(queue_tla, queue_cfg, trace, .{});
    defer r.deinit(testing.allocator);
    try testing.expectEqual(ConformKind.step_mismatch, r.kind);
    try testing.expectEqual(@as(u32, 2), r.step_index);
    try testing.expectEqual(@as(u32, 3), r.line);
    try testing.expectEqual(@as(u32, 2), r.matched);
    const msg = r.message.?;
    try testing.expect(std.mem.startsWith(u8, msg, "No step from the 1 spec state(s) " ++
        "consistent with the trace up to line 2 matches the observation at line 3"));
    try testing.expect(std.mem.indexOf(u8, msg, "The spec allows 2 step(s) from there") != null);
    try testing.expect(std.mem.indexOf(u8, msg, "q = <<p1, p2>> (observed [\"p1\", \"p1\"])") !=
        null);
    const tt = r.trace_text.?;
    try testing.expect(std.mem.startsWith(u8, tt, "State 1: <Initial predicate>\n"));
    try testing.expect(std.mem.indexOf(u8, tt, "State 2: <Send(p1) ") != null or
        std.mem.indexOf(u8, tt, "State 2: <Send ") != null);
    const named = "{\"state\": {\"n\": 0}}\n{\"action\": \"Recv\"}\n";
    var r2 = try conform_text(queue_tla, queue_cfg, named, .{});
    defer r2.deinit(testing.allocator);
    try testing.expectEqual(ConformKind.step_mismatch, r2.kind);
    try testing.expectEqual(@as(u32, 1), r2.step_index);
    try testing.expectEqual(@as(u32, 2), r2.line);
    try testing.expect(std.mem.indexOf(u8, r2.message.?, "Action Recv has no step") != null);
}

test "conform: invariant violations are verdicts only when every match violates" {
    const cfg = queue_cfg ++ "INVARIANT Small\n";
    const trace = "{\"n\": 0}\n{\"n\": 1}\n{\"n\": 2}\n";
    var r = try conform_text(queue_tla, cfg, trace, .{});
    defer r.deinit(testing.allocator);
    try testing.expectEqual(ConformKind.invariant_violation, r.kind);
    try testing.expectEqual(@as(u8, 12), r.exit_code());
    try testing.expectEqual(@as(u32, 2), r.step_index);
    try testing.expectEqual(@as(u32, 3), r.line);
    try testing.expectEqualStrings("Small", r.violated_name.?);
    try testing.expectEqualStrings(
        "Invariant Small is violated by the recorded behaviour at line 3.",
        r.message.?,
    );
    try testing.expect(std.mem.indexOf(u8, r.trace_text.?, "State 3: <Send") != null);
    const extra = "P1Idle == pc[CHOOSE p \\in Procs : TRUE] = \"idle\"\n====";
    const tla = queue_tla[0 .. queue_tla.len - "====".len] ++ extra;
    const two = "{\"n\": 0}\n{\"n\": 1}\n";
    var n = try conform_text(tla, queue_cfg ++ "INVARIANT P1Idle\n", two, .{});
    defer n.deinit(testing.allocator);
    try testing.expectEqual(ConformKind.ok, n.kind);
    try testing.expectEqual(@as(u32, 2), n.candidates);
    try testing.expectEqualStrings("Invariant P1Idle is violated in 1 of the 2 spec states " ++
        "consistent with the trace at line 2. The trace does not say which state the system " ++
        "was in; model-check the spec.\n", n.notes.?);
}

test "conform: action properties are checked on every step of the run" {
    const cfg = queue_cfg ++ "PROPERTY Grow\n";
    const trace = "{\"n\": 0}\n{\"n\": 1}\n{\"n\": 2}\n{\"n\": 1}\n";
    var r = try conform_text(queue_tla, cfg, trace, .{});
    defer r.deinit(testing.allocator);
    try testing.expectEqual(ConformKind.action_property_violation, r.kind);
    try testing.expectEqual(@as(u8, 13), r.exit_code());
    try testing.expectEqual(@as(u32, 3), r.step_index);
    try testing.expectEqual(@as(u32, 4), r.line);
    try testing.expectEqualStrings("Grow", r.violated_name.?);
    try testing.expectEqualStrings(
        "Action property Grow is violated by the recorded behaviour at line 4.",
        r.message.?,
    );
    try testing.expect(std.mem.indexOf(u8, r.trace_text.?, "State 4: <Recv") != null);
    var ok = try conform_text(queue_tla, cfg, "{\"n\": 0}\n{\"n\": 1}\n{\"n\": 2}\n", .{});
    defer ok.deinit(testing.allocator);
    try testing.expectEqual(ConformKind.ok, ok.kind);
    try testing.expect(ok.notes != null);
    try testing.expect(std.mem.indexOf(u8, ok.notes.?, "ambiguous") != null);
    try testing.expect(std.mem.indexOf(u8, ok.notes.?, "violated") == null);
}

test "conform: nested sets, sequences, records and model values in states" {
    const tla =
        \\---- MODULE Nest ----
        \\CONSTANTS A, B
        \\VARIABLE s
        \\Init == s = {[k |-> <<1, 2>>, m |-> A]}
        \\Next == s' = s \cup {[k |-> <<>>, m |-> B]}
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nCONSTANTS A = a B = b\n";
    const trace =
        \\{"s": [{"k": [1, 2], "m": "a"}]}
        \\{"s": [{"m": "b", "k": []}, {"k": {"1": 1, "2": 2}, "m": "a"}]}
        \\{"s": [{"k": [1, 2], "...": 0}, {"m": "b", "...": 0}]}
    ;
    var r = try conform_text(tla, cfg, trace, .{ .strict = true });
    defer r.deinit(testing.allocator);
    try testing.expectEqual(ConformKind.ok, r.kind);
    try testing.expectEqual(@as(u32, 3), r.matched);
    const wrong = "{\"s\": [{\"k\": [2, 1], \"m\": \"a\"}]}\n";
    var w = try conform_text(tla, cfg, wrong, .{});
    defer w.deinit(testing.allocator);
    try testing.expectEqual(ConformKind.init_mismatch, w.kind);
    try testing.expect(std.mem.endsWith(u8, w.message.?, "s = {[k |-> <<1, 2>>, m |-> a]} " ++
        "(observed [{\"k\": [2, 1], \"m\": \"a\"}])"));
}

test "conform: limit, stuttering and constraints" {
    const two = "{\"state\": {\"n\": 0}}\n{\"action\": \"Send\"}\n";
    var lim = try conform_text(queue_tla, queue_cfg, two, .{ .limit = 1 });
    defer lim.deinit(testing.allocator);
    try testing.expectEqual(ConformKind.limit, lim.kind);
    try testing.expectEqual(exit_limit, lim.exit_code());
    const same = "{\"n\": 0}\n{\"n\": 0}\n";
    var no = try conform_text(queue_tla, queue_cfg, same, .{});
    defer no.deinit(testing.allocator);
    try testing.expectEqual(ConformKind.step_mismatch, no.kind);
    var st = try conform_text(queue_tla, queue_cfg, same, .{ .stutter = true });
    defer st.deinit(testing.allocator);
    try testing.expectEqual(ConformKind.ok, st.kind);
    const cfg = queue_cfg ++ "CONSTRAINT Small\n";
    const up = "{\"n\": 0}\n{\"n\": 1}\n{\"n\": 2}\n";
    var cut = try conform_text(queue_tla, cfg, up, .{});
    defer cut.deinit(testing.allocator);
    try testing.expectEqual(ConformKind.step_mismatch, cut.kind);
    try testing.expect(std.mem.indexOf(u8, cut.message.?, "2 matching state(s) were " ++
        "excluded by a CONSTRAINT") != null);
    var free = try conform_text(queue_tla, cfg, up, .{ .constraints = false });
    defer free.deinit(testing.allocator);
    try testing.expectEqual(ConformKind.ok, free.kind);
}

test "conform: malformed traces are parse errors with their line" {
    const cases = [_]struct { trace: []const u8, line: u32, msg: []const u8 }{
        .{ .trace = "{\"n\": 0}\n{\"n\": }\n", .line = 2, .msg = "The trace at line 2: not " ++
            "valid JSON: invalid JSON value" },
        .{ .trace = "{\"n\": 0}\n{\"m\": 1}\n", .line = 2, .msg = "The trace at line 2: " ++
            "\"m\" is not a variable of the spec. Its variables are: n, pc, q." },
        .{ .trace = "[1]", .line = 1, .msg = "The trace at line 1: an observation must be " ++
            "a JSON object" },
        .{ .trace = "{\"n\": 0, \"n\": 1}", .line = 1, .msg = "The trace at line 1: " ++
            "variable \"n\" is given twice in one observation" },
        .{ .trace = "{\"action\": \"Fly\"}", .line = 1, .msg = "The trace at line 1: \"Fly\" " ++
            "is not an action of the spec. Its actions are: " },
        .{ .trace = "{\"action\": \"Send\", \"params\": [\"p1\"]}", .line = 1, .msg = "The " ++
            "trace at line 1: \"params\" is not supported" },
        .{ .trace = "{\"action\": 3}", .line = 1, .msg = "The trace at line 1: \"action\" must " ++
            "be a string" },
    };
    for (cases) |c| {
        var r = try conform_text(queue_tla, queue_cfg, c.trace, .{});
        defer r.deinit(testing.allocator);
        try testing.expectEqual(ConformKind.parse_error, r.kind);
        try testing.expectEqual(exit_trace_error, r.exit_code());
        try testing.expectEqual(c.line, r.line);
        try testing.expect(std.mem.startsWith(u8, r.message.?, c.msg));
    }
    const part = "{\"n\": 0, \"q\": []}";
    var strict = try conform_text(queue_tla, queue_cfg, part, .{ .strict = true });
    defer strict.deinit(testing.allocator);
    try testing.expectEqual(ConformKind.parse_error, strict.kind);
    try testing.expect(std.mem.indexOf(u8, strict.message.?, "\"pc\" is missing") != null);
}

test "conform: empty trace on multi-init spec is rejected and zero-init mismatch works" {
    const multi_tla =
        "---- MODULE Multi ----\nVARIABLE x\nInit == x \\in {1, 2}\nNext == x' = x\n====\n";
    const multi_cfg = "INIT Init\nNEXT Next\n";
    // Empty/whitespace/ignored-only traces must fail closed (never .ok), matching --trace.
    for ([_][]const u8{ "", "   \n\n", "[]", "{}" }) |blank| {
        var empty = try conform_text(multi_tla, multi_cfg, blank, .{});
        defer empty.deinit(testing.allocator);
        try testing.expectEqual(ConformKind.parse_error, empty.kind);
        try testing.expectEqual(exit_trace_error, empty.exit_code());
        try testing.expectEqual(@as(u32, 0), empty.observations);
        try testing.expectEqual(@as(u32, 0), empty.matched);
        try testing.expect(empty.message != null);
    }
    var only_ign = try conform_text(
        multi_tla,
        multi_cfg,
        "[{\"action\": null, \"state\": null}]\n",
        .{},
    );
    defer only_ign.deinit(testing.allocator);
    try testing.expectEqual(ConformKind.parse_error, only_ign.kind);
    try testing.expectEqual(@as(u32, 1), only_ign.ignored);

    const zero_tla = "---- MODULE Zero ----\nVARIABLE x\nInit == FALSE\nNext == x' = x\n====\n";
    var z = try conform_text(zero_tla, multi_cfg, "{\"x\": 1}\n", .{});
    defer z.deinit(testing.allocator);
    try testing.expectEqual(ConformKind.init_mismatch, z.kind);
    try testing.expect(std.mem.indexOf(u8, z.message.?, "0 initial states") != null);

    const step_tla =
        "---- MODULE StepLim ----\nEXTENDS Naturals\nVARIABLES x, y\n" ++
        "Init == x \\in {1, 2} /\\ y = 0\nNext == x' = x + 1 /\\ y' = 0\n====\n";
    var lim = try conform_text(step_tla, multi_cfg, "{\"y\": 0}\n{\"y\": 0}\n", .{
        .stutter = true,
        .limit = 2,
    });
    defer lim.deinit(testing.allocator);
    try testing.expectEqual(ConformKind.limit, lim.kind);
}

test "conform: ambiguous trace and ignored records reliably populate notes and ignored" {
    const trace =
        \\[{"state": {"n": 0}, "ts": 1},
        \\ {"note": "ignored-1"},
        \\ {"action": "Send", "state": {"n": 1}},
        \\ {"note": "ignored-2"}]
    ;
    var r = try conform_text(queue_tla, queue_cfg, trace, .{});
    defer r.deinit(testing.allocator);
    try testing.expectEqual(ConformKind.ok, r.kind);
    try testing.expectEqual(@as(u32, 2), r.observations);
    try testing.expectEqual(@as(u32, 2), r.matched);
    try testing.expectEqual(@as(u32, 2), r.ignored);
    try testing.expectEqual(@as(u32, 2), r.candidates);
    try testing.expect(r.notes != null);
    try testing.expect(std.mem.indexOf(u8, r.notes.?, "Ignored 2") != null);
    try testing.expect(std.mem.indexOf(u8, r.notes.?, "ambiguous: 2 spec states") != null);
}
