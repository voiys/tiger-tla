//! JSON parsing, value matching/conversion, result types, and mismatch formatting for `conform`.
const std = @import("std");
const assert = std.debug.assert;
const value = @import("value.zig");
const eval = @import("eval.zig");
const intern = @import("intern.zig");
const simulate = @import("simulate.zig");
const json_doc = @import("json_doc.zig");
const json_parse = @import("json_parse.zig");
const json_match = @import("json_match.zig");

const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const ModelEnv = eval.ModelEnv;
const none_u32: u32 = std.math.maxInt(u32);

pub const Error = error{OutOfMemory};

/// Exit status when the trace is not a behaviour of the spec.
pub const exit_mismatch: u8 = 20;
/// Exit status when the trace file cannot be read or is malformed.
pub const exit_trace_error: u8 = 21;
/// Exit status when too many spec states are consistent with the trace to continue.
pub const exit_limit: u8 = 22;

// ==================================================================== JSON

pub const JsonKind = json_doc.JsonKind;
pub const JsonNode = json_doc.JsonNode;
pub const JsonDoc = json_doc.JsonDoc;

pub const json_depth_max: u32 = 256;

/// Key of a JSON object meaning "the record or function may have further keys".
pub const rest_key = json_match.rest_key;

/// A JSON syntax error: message and 1-based line.
pub const JsonDiag = struct {
    message: []const u8 = "",
    line: u32 = 0,
};

pub const JsonError = error{ OutOfMemory, InvalidJson };

/// The parse policy of a trace: whole-number floats up to 9.2e18 become integers, integers beyond
/// i64 are inexact numbers, and `line` is the 1-based line of the span's first byte.
fn parse_opts(line: u32) json_parse.ParseOpts {
    assert(line >= 1);
    return .{
        .float_ints = .wide,
        .int_overflow = .num,
        .max_depth = json_depth_max,
        .max_nodes = std.math.maxInt(u32) - 1,
        .start_line = line,
    };
}

fn escape_message(err: json_doc.EscapeError) []const u8 {
    const msg_hex = "invalid \\u escape in a JSON string";
    const msg_surrogate = "unpaired surrogate in a JSON string";
    assert(err != error.OutOfMemory);
    return switch (err) {
        error.OutOfMemory => unreachable,
        error.Unterminated => "unterminated JSON string",
        error.BadEscape => "invalid escape in a JSON string",
        error.ShortHex, error.BadHex, error.SurrogateTruncated => msg_hex,
        error.SurrogateUnpaired, error.SurrogateLow, error.SurrogateLone => msg_surrogate,
        error.BadCodepoint => "invalid \\u escape",
    };
}

/// The diagnostic text of a parse failure (`in_obj` picks the closer a container wanted).
fn failure_message(f: json_parse.Failure) []const u8 {
    const sep_obj = "expected ',' or '}' in a JSON object";
    const sep_arr = "expected ',' or ']' in a JSON array";
    assert(f.kind != .none);
    return switch (f.kind) {
        .none => unreachable,
        .unexpected_end => "unexpected end of JSON",
        .bad_value, .bad_literal => "invalid JSON value",
        .unterminated_container, .bad_separator => if (f.in_obj) sep_obj else sep_arr,
        .expected_key => "expected a string key in a JSON object",
        .expected_colon => "expected ':' after a key in a JSON object",
        .unterminated_string => "unterminated JSON string",
        .control_char => "control character in a JSON string",
        .bad_escape => escape_message(f.escape.?),
        .bad_number, .bad_fraction, .bad_exponent, .int_overflow => "invalid JSON number",
        .trailing => "unexpected text after the JSON value",
        .depth => "JSON is nested too deeply",
        .node_limit, .too_large => "JSON is too large",
    };
}

/// Parses `doc.src[start..end]` as one JSON value (only whitespace may follow it) into `doc`;
/// a syntax error fills `diag`.
fn parse_span(
    p: *json_parse.Parser,
    doc: *JsonDoc,
    diag: *JsonDiag,
    start: usize,
    end: usize,
    line: u32,
) JsonError!u32 {
    assert(start <= end);
    assert(end <= doc.src.len);
    var f: json_parse.Failure = .{};
    return p.parse_span(doc, start, end, parse_opts(line), &f) catch |err| {
        if (err == error.InvalidJson) diag.* = .{ .message = failure_message(f), .line = f.line };
        return err;
    };
}

/// Parses one complete JSON document into `doc` (which keeps a reference to `src`).
pub fn parse_json(
    gpa: std.mem.Allocator,
    src: []const u8,
    doc: *JsonDoc,
    diag: *JsonDiag,
) JsonError!u32 {
    assert(doc.nodes.items.len == 0);
    doc.src = src;
    var p = json_parse.Parser.init(gpa);
    defer p.deinit();
    return parse_span(&p, doc, diag, 0, src.len, 1);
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
    assert(entries.items.len == 0);
    const bom = "\xEF\xBB\xBF";
    const src = if (std.mem.startsWith(u8, src0, bom)) src0[bom.len..] else src0;
    doc.src = src;
    var p = json_parse.Parser.init(gpa);
    defer p.deinit();
    const trimmed = std.mem.trimStart(u8, src, " \t\r\n");
    if (std.mem.startsWith(u8, trimmed, "[")) {
        const root = try parse_span(&p, doc, diag, 0, src.len, 1);
        try entries.appendSlice(gpa, doc.items(root));
        return;
    }
    var start: usize = 0;
    var line: u32 = 1;
    while (start < src.len) : (line += 1) {
        const end = std.mem.indexOfScalarPos(u8, src, start, '\n') orelse src.len;
        const blank = std.mem.trim(u8, src[start..end], " \t\r").len == 0;
        if (!blank) try entries.append(gpa, try parse_span(&p, doc, diag, start, end, line));
        start = end + 1;
    }
    assert(start >= src.len);
}

// ==================================================================== matching JSON to values

/// Decides whether JSON values denote TLA+ values. Pairs (JSON node, value) are decided bottom-up
/// on an explicit stack with a memo in `json_match.Core`; sets use iterative BFS matching.
pub const Matcher = struct {
    core: json_match.Core,
    used: std.ArrayList(bool) = .empty,

    pub fn init(gpa: std.mem.Allocator, doc: *const JsonDoc, pool: *ValuePool) Matcher {
        assert(pool.consistent());
        assert(doc.nodes.items.len < none_u32);
        return .{ .core = json_match.Core.init(gpa, doc, pool) };
    }

    pub fn deinit(m: *Matcher) void {
        assert(m.core.stack.items.len == 0);
        assert(m.core.pool.consistent());
        m.used.deinit(m.core.gpa);
        m.core.deinit();
    }

    /// Does JSON node `j` denote value `v`? (The memo is dropped: value ids may be scratch.)
    pub fn matches(m: *Matcher, j: u32, v: ValueId) value.Error!bool {
        assert(m.core.stack.items.len == 0);
        assert(j < m.core.doc.nodes.items.len);
        return m.core.matches(j, v, m);
    }

    pub fn step_obj(m: *Matcher, core: *json_match.Core, j: u32, v: ValueId) value.Error!?bool {
        assert(core.doc.node(j).kind == .obj);
        assert(v != value.none);
        if (!core.pool.is_fcn_like(v)) return false;
        return m.obj_step(core, j, v);
    }

    /// The object key that stands for point `k` of a tuple, record or function (null: none).
    fn key_at(
        core: *const json_match.Core,
        v: ValueId,
        k: u32,
        buf: *[24]u8,
    ) value.Error!?[]const u8 {
        const p = core.pool;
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

    fn obj_step(m: *Matcher, core: *json_match.Core, j: u32, v: ValueId) value.Error!?bool {
        assert(core.doc.node(j).kind == .obj);
        assert(core.pool.is_fcn_like(v));
        const n = core.pool.fcn_len(v);
        const count = core.doc.entry_count(j);
        var partial = false;
        var k: u32 = 0;
        while (k < count) : (k += 1) {
            partial = partial or eql(core.doc.entry_key(j, k), rest_key);
        }
        const entries = count - @as(u32, if (partial) rest_count(core, j) else 0);
        if (entries > n or (!partial and entries != n)) return false;
        var buf: [24]u8 = undefined;
        k = 0;
        while (k < count) : (k += 1) {
            const key = core.doc.entry_key(j, k);
            if (eql(key, rest_key)) continue;
            var found = false;
            var i: u32 = 0;
            while (i < n) : (i += 1) {
                const ki = try key_at(core, v, i, &buf) orelse continue;
                if (!eql(ki, key)) continue;
                found = true;
                _ = try core.child(core.doc.entry_val(j, k), core.pool.fcn_val_at(v, i));
            }
            if (!found) return false;
        }
        if (core.missing) return null;
        return try m.obj_greedy(core, j, v);
    }

    fn rest_count(core: *const json_match.Core, j: u32) u32 {
        var c: u32 = 0;
        var k: u32 = 0;
        while (k < core.doc.entry_count(j)) : (k += 1) {
            c += @intFromBool(eql(core.doc.entry_key(j, k), rest_key));
        }
        assert(c <= core.doc.entry_count(j));
        assert(c >= 1);
        return c;
    }

    /// Every entry takes the first unused point with its key and a matching value.
    fn obj_greedy(m: *Matcher, core: *json_match.Core, j: u32, v: ValueId) value.Error!bool {
        const n = core.pool.fcn_len(v);
        assert(!core.missing);
        try m.used.resize(core.gpa, n);
        @memset(m.used.items, false);
        var buf: [24]u8 = undefined;
        var k: u32 = 0;
        outer: while (k < core.doc.entry_count(j)) : (k += 1) {
            const key = core.doc.entry_key(j, k);
            if (eql(key, rest_key)) continue;
            var i: u32 = 0;
            while (i < n) : (i += 1) {
                if (m.used.items[i]) continue;
                const ki = try key_at(core, v, i, &buf) orelse continue;
                if (!eql(ki, key)) continue;
                const val = core.pool.fcn_val_at(v, i);
                if (core.memo.get(json_match.Core.pair(core.doc.entry_val(j, k), val)).?) {
                    m.used.items[i] = true;
                    continue :outer;
                }
            }
            return false;
        }
        assert(k == core.doc.entry_count(j));
        return true;
    }
};

pub fn eql(a: []const u8, b: []const u8) bool {
    assert(a.len < none_u32);
    assert(b.len < none_u32);
    return std.mem.eql(u8, a, b);
}

pub fn less_text(_: void, a: []const u8, b: []const u8) bool {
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

// ==================================================================== result types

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

// ==================================================================== formatting helpers

pub const MismatchHeader = struct {
    initial_only: bool,
    oi: u32,
    prev_line: u32,
    line: u32,
    raw: []const u8,
    frontier_len: usize,
    cut: u64,
};

/// Writes the headline and optional constraint note for an observation mismatch.
pub fn write_mismatch_header(
    gpa: std.mem.Allocator,
    msg: *std.ArrayList(u8),
    h: MismatchHeader,
) Error!void {
    assert(h.line >= 1 or h.raw.len == 0);
    assert(h.frontier_len > 0 or h.oi == 0);
    if (h.initial_only) {
        try msg.print(gpa, "No initial state of the spec matches the observation at " ++
            "line {d}: {s}\n", .{ h.line, h.raw });
    } else if (h.oi == 0) {
        try msg.print(gpa, "No step from an initial state of the spec matches the " ++
            "observation at line {d}: {s}\n", .{ h.line, h.raw });
    } else {
        try msg.print(gpa, "No step from the {d} spec state(s) consistent with the trace " ++
            "up to line {d} matches the observation at line {d}: {s}\n", .{
            h.frontier_len, h.prev_line, h.line, h.raw,
        });
    }
    if (h.cut > 0) try msg.print(gpa, "{d} matching state(s) were excluded by a " ++
        "CONSTRAINT or ACTION_CONSTRAINT of the configuration.\n", .{h.cut});
}

/// Formats ` x = 1 (observed 2), y = ..` for observed variables whose value differs from `r`.
pub fn write_differences(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    doc: *const JsonDoc,
    matcher: *Matcher,
    obs_vals: []const u32,
    r: []const ValueId,
    msg: *std.ArrayList(u8),
) Error!void {
    assert(obs_vals.len == r.len);
    assert(env.vars.items.len == r.len);
    var listed: usize = 0;
    for (obs_vals, r, 0..) |j, rv, k| {
        if (j == none_u32) continue;
        const same = matcher.matches(j, rv) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => false,
        };
        if (same) continue;
        try msg.appendSlice(gpa, if (listed == 0) " " else ", ");
        try msg.print(gpa, "{s} = ", .{env.name_text(env.vars.items[k])});
        env.pool.format_value(rv, msg) catch return error.OutOfMemory;
        try msg.print(gpa, " (observed {s})", .{doc.raw(j)});
        listed += 1;
    }
    if (listed == 0) try msg.appendSlice(gpa, " matches the observed variables");
    try msg.append(gpa, '\n');
}

/// Formats the behaviour ending at `node` (plus optional scratch row `extra`) in TLC's layout.
pub fn write_behaviour(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    nodes: anytype,
    rows: []const ValueId,
    n: usize,
    node: u32,
    extra: ?[]const ValueId,
) Error![]const u8 {
    assert(node < nodes.len);
    assert(rows.len == nodes.len * n);
    var chain: std.ArrayList(u32) = .empty;
    defer chain.deinit(gpa);
    var i = node;
    while (i != none_u32) : (i = nodes[i].parent) try chain.append(gpa, i);
    assert(chain.items.len <= nodes.len);
    std.mem.reverse(u32, chain.items);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    for (chain.items, 0..) |id, k| {
        const cur = rows[id * n ..][0..n];
        const nxt: ?[]const ValueId = if (k + 1 < chain.items.len)
            rows[chain.items[k + 1] * n ..][0..n]
        else
            extra;
        try simulate.write_state(gpa, env, &out, k + 1, nodes[id].act, cur, nxt);
    }
    return out.toOwnedSlice(gpa);
}

const nearest_max: usize = 3;

/// Writes up to `nearest_max` initial states and how each differs from the first observation.
pub fn write_nearest_inits(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    doc: *const JsonDoc,
    matcher: *Matcher,
    frontier: []const u32,
    rows: []const ValueId,
    obs_vals: []const u32,
    msg: *std.ArrayList(u8),
) Error!void {
    const n = obs_vals.len;
    assert(frontier.len > 0);
    assert(env.vars.items.len == n);
    const shown = @min(frontier.len, nearest_max);
    try msg.print(gpa, "The spec has {d} initial state(s); the first {d}:\n", .{
        frontier.len, shown,
    });
    for (frontier[0..shown]) |f| {
        try msg.appendSlice(gpa, "  - initial state:");
        try write_differences(gpa, env, doc, matcher, obs_vals, rows[f * n ..][0..n], msg);
    }
}

/// Writes up to `nearest_max` enabled steps from the witness state and their differences.
pub fn write_nearest_steps(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    doc: *const JsonDoc,
    matcher: *Matcher,
    obs_action: u32,
    obs_vals: []const u32,
    succ_acts: []const u32,
    succ_rows: []const ValueId,
    msg: *std.ArrayList(u8),
) Error!void {
    const n = obs_vals.len;
    assert(succ_rows.len == succ_acts.len * n);
    assert(env.vars.items.len == n);
    var named: usize = 0;
    const want = if (obs_action == none_u32) "" else doc.str(obs_action);
    for (succ_acts) |ai| {
        const hit = obs_action != none_u32 and eql(env.name_text(env.actions.items[ai].name), want);
        named += @intFromBool(hit);
    }
    if (obs_action != none_u32 and named == 0) try msg.print(gpa, "Action {s} has no " ++
        "step from there (it is not enabled).\n", .{want});
    try msg.print(gpa, "The spec allows {d} step(s) from there", .{succ_acts.len});
    const pick_named = named > 0;
    var shown: usize = 0;
    for (succ_acts, 0..) |ai, k| {
        if (shown == nearest_max) break;
        const a = env.actions.items[ai];
        const label = env.name_text(a.name);
        if (pick_named and !eql(label, want)) continue;
        if (shown == 0) try msg.appendSlice(gpa, "; the first ones:\n");
        shown += 1;
        try msg.print(gpa, "  - {s}{s}:", .{ label, env.action_params(a) });
        try write_differences(gpa, env, doc, matcher, obs_vals, succ_rows[k * n ..][0..n], msg);
    }
    if (shown == 0) try msg.appendSlice(gpa, ".\n");
}
