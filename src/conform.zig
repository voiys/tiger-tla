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
//! JSON is parsed by `json_parse.zig` into a flat node array, and matching runs on an explicit
//! stack with a memo; no function in this file recurses.
const std = @import("std");
const assert = std.debug.assert;
const value = @import("value.zig");
const eval = @import("eval.zig");
const intern = @import("intern.zig");
const simulate = @import("simulate.zig");
const json_doc = @import("json_doc.zig");
const json_parse = @import("json_parse.zig");
const json_match = @import("json_match.zig");
const mem_util = @import("mem_util.zig");

const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const ModelEnv = eval.ModelEnv;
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
        mem_util.deinit_fields(e, e.gpa);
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

    /// The key of `matched` for row `t`: the entry of an equal row, or a free key.
    fn find_key(e: *Engine, t: []const ValueId) value.Error!u64 {
        assert(t.len == e.n);
        assert(e.matched.count() <= e.next.items.len);
        return json_match.find_matched_key(
            &e.env.pool,
            0x5BD1_E995_0000_0001,
            &e.matched,
            e.rows.items,
            e.n,
            e.next.items,
            t,
        );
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
                    if (err == error.OutOfMemory) return error.OutOfMemory;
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

test {
    _ = @import("conform_tests.zig");
}
