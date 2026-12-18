//! Manifest types and JSON/TOML/CFG parser for `suite.zig`.
const std = @import("std");
const assert = std.debug.assert;
const conform = @import("conform.zig");
const trf = @import("tool_report_fmt.zig");
const vi = @import("vacuity_inv.zig");

const Allocator = std.mem.Allocator;

pub const manifest_size_max: u32 = 4 * 1024 * 1024;
pub const cases_max: u32 = 4096;
const workers_max: u32 = trf.workers_max;

// ==================================================================== manifest types

pub const ExpectVerdict = enum(u8) {
    ok,
    invariant,
    deadlock,
    property,
    action_property,
    assumption,
    assertion,
    parse_error,
    config_error,
    runtime_error,
    tautology,
    conform_ok,
    conform_divergence,

    pub fn label(self: ExpectVerdict) []const u8 {
        const s = @tagName(self);
        assert(s.len > 0);
        assert(@backingInt(self) <= @backingInt(ExpectVerdict.conform_divergence));
        return s;
    }

    pub fn is_conform(self: ExpectVerdict) bool {
        assert(@backingInt(self) <= @backingInt(ExpectVerdict.conform_divergence));
        assert(@sizeOf(ExpectVerdict) == 1);
        return self == .conform_ok or self == .conform_divergence;
    }

    pub fn parse(text: []const u8) ?ExpectVerdict {
        assert(text.len < std.math.maxInt(u32));
        assert(@typeInfo(ExpectVerdict).@"enum".field_names.len == 13);
        return verdict_map.get(text);
    }
};

const verdict_map = std.StaticStringMap(ExpectVerdict).initComptime(.{
    .{ "ok", .ok },
    .{ "invariant", .invariant },
    .{ "deadlock", .deadlock },
    .{ "property", .property },
    .{ "action_property", .action_property },
    .{ "assumption", .assumption },
    .{ "assertion", .assertion },
    .{ "parse_error", .parse_error },
    .{ "config_error", .config_error },
    .{ "runtime_error", .runtime_error },
    .{ "tautology", .tautology },
    .{ "conform_ok", .conform_ok },
    .{ "conform_divergence", .conform_divergence },
});

pub const SuiteCase = struct {
    name: []u8 = &.{},
    spec: []u8 = &.{},
    config: ?[]u8 = null,
    trace: ?[]u8 = null,
    expect: ExpectVerdict = .ok,
    expect_set: bool = false,
    expect_violated: ?[]u8 = null,
    check_deadlock: bool = true,
    strict: bool = false,
    stutter: bool = false,
    workers: u32 = 0,
    vacuity_gate: bool = false,
    observations: std.ArrayList([]u8) = .empty,
    min_mutation_score: ?f64 = null,
    oracle_only: bool = false,
    max_mutants: u32 = 64,
    timeout_ms: u64 = 0,
    min_distinct: ?u64 = null,
    max_distinct: ?u64 = null,

    pub fn deinit(self: *SuiteCase, gpa: Allocator) void {
        assert(self.observations.items.len <= vi.observations_cap);
        assert(@backingInt(self.expect) <= @backingInt(ExpectVerdict.conform_divergence));
        if (self.name.len > 0) gpa.free(self.name);
        if (self.spec.len > 0) gpa.free(self.spec);
        if (self.config) |c| gpa.free(c);
        if (self.trace) |t| gpa.free(t);
        if (self.expect_violated) |v| gpa.free(v);
        for (self.observations.items) |obs| gpa.free(obs);
        self.observations.deinit(gpa);
        self.* = .{};
    }
};

pub const SuiteManifest = struct {
    name: []u8 = &.{},
    base_dir: ?[]u8 = null,
    workers: u32 = 1,
    cases: std.ArrayList(SuiteCase) = .empty,

    pub fn deinit(self: *SuiteManifest, gpa: Allocator) void {
        assert(self.cases.items.len <= cases_max);
        assert(self.workers <= workers_max);
        if (self.name.len > 0) gpa.free(self.name);
        if (self.base_dir) |b| gpa.free(b);
        for (self.cases.items) |*c| c.deinit(gpa);
        self.cases.deinit(gpa);
        self.* = .{};
    }
};

// ==================================================================== parsing helpers

pub const ParseError = error{
    OutOfMemory,
    InvalidManifest,
    MissingSpec,
    UnknownVerdict,
    TooManyCases,
};

/// Parses a JSON, TOML, or CFG suite manifest (iterative, zero recursion).
pub fn parse_manifest(
    gpa: Allocator,
    src: []const u8,
    err_buf: *std.ArrayList(u8),
) ParseError!SuiteManifest {
    assert(src.len <= manifest_size_max);
    assert(err_buf.items.len == 0);
    const trimmed = std.mem.trimStart(u8, src, " \t\r\n");
    if (trimmed.len == 0) {
        try err_buf.appendSlice(gpa, "Empty suite manifest.");
        return error.InvalidManifest;
    }
    if (trimmed[0] == '{' or trimmed[0] == '[') {
        return parse_json_manifest(gpa, src, err_buf);
    }
    return parse_toml_manifest(gpa, src, err_buf);
}

fn append_err(
    gpa: Allocator,
    err_buf: *std.ArrayList(u8),
    comptime fmt: []const u8,
    args: anytype,
) error{OutOfMemory}!void {
    assert(fmt.len > 0);
    assert(err_buf.items.len <= manifest_size_max);
    const msg = try std.fmt.allocPrint(gpa, fmt, args);
    defer gpa.free(msg);
    try err_buf.appendSlice(gpa, msg);
}

fn push_observation(
    gpa: Allocator,
    item: []const u8,
    out: *std.ArrayList([]u8),
    err_buf: *std.ArrayList(u8),
) ParseError!void {
    assert(out.items.len <= vi.observations_cap);
    assert(item.len <= manifest_size_max);
    if (item.len == 0) {
        try err_buf.appendSlice(gpa, "'observations' entries must not be empty.");
        return error.InvalidManifest;
    }
    if (out.items.len >= vi.observations_cap) {
        try append_err(
            gpa,
            err_buf,
            "Too many 'observations' entries (max {d}).",
            .{vi.observations_cap},
        );
        return error.InvalidManifest;
    }
    try out.append(gpa, try gpa.dupe(u8, item));
}

fn parse_verdict(
    gpa: Allocator,
    s: []const u8,
    err_buf: *std.ArrayList(u8),
) ParseError!ExpectVerdict {
    assert(s.len <= manifest_size_max);
    assert(@typeInfo(ExpectVerdict).@"enum".field_names.len == 13);
    return ExpectVerdict.parse(s) orelse {
        try append_err(gpa, err_buf, "Unknown expect verdict '{s}'.", .{s});
        return error.UnknownVerdict;
    };
}

fn replace_slice(gpa: Allocator, slot: *[]u8, val: []const u8) error{OutOfMemory}!void {
    assert(val.len <= manifest_size_max);
    assert(slot.len <= manifest_size_max);
    if (slot.len > 0) gpa.free(slot.*);
    slot.* = try gpa.dupe(u8, val);
}

fn replace_opt_slice(gpa: Allocator, slot: *?[]u8, val: []const u8) error{OutOfMemory}!void {
    assert(val.len <= manifest_size_max);
    assert(slot.* == null or slot.*.?.len <= manifest_size_max);
    if (slot.*) |old| gpa.free(old);
    slot.* = try gpa.dupe(u8, val);
}

fn finalize_case(gpa: Allocator, c: *SuiteCase, err_buf: *std.ArrayList(u8)) ParseError!void {
    assert(c.observations.items.len <= vi.observations_cap);
    assert(c.max_mutants <= 4096);
    if (c.spec.len == 0) {
        try err_buf.appendSlice(gpa, "Suite case is missing required 'spec' field.");
        return error.MissingSpec;
    }
    if (c.name.len == 0) c.name = try gpa.dupe(u8, c.spec);
    if (!c.expect_set and c.trace != null) c.expect = .conform_ok;
}

// ==================================================================== JSON manifest parser

fn parse_json_manifest(
    gpa: Allocator,
    src: []const u8,
    err_buf: *std.ArrayList(u8),
) ParseError!SuiteManifest {
    assert(src.len <= manifest_size_max);
    assert(err_buf.items.len == 0);
    var doc: conform.JsonDoc = .{};
    defer doc.deinit(gpa);
    var diag: conform.JsonDiag = .{};
    const root = conform.parse_json(gpa, src, &doc, &diag) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.InvalidJson => {
            try append_err(gpa, err_buf, "JSON syntax error at line {d}: {s}", .{
                diag.line, diag.message,
            });
            return error.InvalidManifest;
        },
    };
    var m: SuiteManifest = .{};
    errdefer m.deinit(gpa);
    const root_node = doc.node(root);
    const arr_id: u32 = switch (root_node.kind) {
        .arr => root,
        .obj => blk: {
            try parse_json_header(gpa, &doc, root, &m);
            const list_id = doc.get(root, "cases") orelse
                doc.get(root, "tests") orelse
                doc.get(root, "specs") orelse {
                try err_buf.appendSlice(gpa, "Suite JSON object requires a 'cases' array.");
                return error.InvalidManifest;
            };
            if (doc.node(list_id).kind != .arr) {
                try err_buf.appendSlice(gpa, "'cases' must be a JSON array.");
                return error.InvalidManifest;
            }
            break :blk list_id;
        },
        else => {
            try err_buf.appendSlice(gpa, "Suite JSON root must be an object or array.");
            return error.InvalidManifest;
        },
    };
    const items = doc.items(arr_id);
    if (items.len > cases_max) return error.TooManyCases;
    for (items, 0..) |item_id, idx| {
        if (doc.node(item_id).kind != .obj) {
            try append_err(gpa, err_buf, "Suite case #{d} must be a JSON object.", .{idx + 1});
            return error.InvalidManifest;
        }
        var c = try parse_json_case(gpa, &doc, item_id, err_buf);
        errdefer c.deinit(gpa);
        try finalize_case(gpa, &c, err_buf);
        try m.cases.append(gpa, c);
    }
    return m;
}

fn parse_json_header(
    gpa: Allocator,
    doc: *const conform.JsonDoc,
    root: u32,
    m: *SuiteManifest,
) ParseError!void {
    assert(doc.node(root).kind == .obj);
    assert(m.cases.items.len == 0);
    if (doc.get(root, "name")) |id| {
        if (doc.node(id).kind == .str) m.name = try gpa.dupe(u8, doc.str(id));
    }
    if (doc.get(root, "base_dir")) |id| {
        if (doc.node(id).kind == .str) m.base_dir = try gpa.dupe(u8, doc.str(id));
    }
    if (doc.get(root, "workers")) |id| {
        const n = doc.node(id);
        if (n.kind == .int and n.int >= 1 and n.int <= workers_max) {
            m.workers = @intCast(n.int);
        }
    }
}

fn parse_json_case(
    gpa: Allocator,
    doc: *const conform.JsonDoc,
    obj_id: u32,
    err_buf: *std.ArrayList(u8),
) ParseError!SuiteCase {
    assert(doc.node(obj_id).kind == .obj);
    assert(doc.entry_count(obj_id) < std.math.maxInt(u32));
    var c: SuiteCase = .{};
    errdefer c.deinit(gpa);
    try parse_json_case_strings(gpa, doc, obj_id, &c, err_buf);
    try parse_json_case_gates(gpa, doc, obj_id, &c, err_buf);
    return c;
}

fn parse_json_opt_str(
    gpa: Allocator,
    doc: *const conform.JsonDoc,
    obj_id: u32,
    key: []const u8,
    err_buf: *std.ArrayList(u8),
) ParseError!?[]u8 {
    assert(doc.node(obj_id).kind == .obj);
    assert(key.len > 0);
    const id = doc.get(obj_id, key) orelse return null;
    if (doc.node(id).kind != .str) {
        try append_err(gpa, err_buf, "'{s}' must be a string.", .{key});
        return error.InvalidManifest;
    }
    return try gpa.dupe(u8, doc.str(id));
}

fn parse_json_case_strings(
    gpa: Allocator,
    doc: *const conform.JsonDoc,
    obj_id: u32,
    c: *SuiteCase,
    err_buf: *std.ArrayList(u8),
) ParseError!void {
    assert(doc.node(obj_id).kind == .obj);
    assert(c.spec.len == 0);
    if (try parse_json_opt_str(gpa, doc, obj_id, "name", err_buf)) |s| c.name = s;
    if (try parse_json_opt_str(gpa, doc, obj_id, "spec", err_buf)) |s| c.spec = s;
    if (try parse_json_opt_str(gpa, doc, obj_id, "config", err_buf)) |s| c.config = s;
    if (try parse_json_opt_str(gpa, doc, obj_id, "trace", err_buf)) |s| c.trace = s;
    if (try parse_json_opt_str(gpa, doc, obj_id, "expect", err_buf)) |s| {
        defer gpa.free(s);
        c.expect = try parse_verdict(gpa, s, err_buf);
        c.expect_set = true;
    }
    if (try parse_json_opt_str(gpa, doc, obj_id, "expect_violated", err_buf)) |s| {
        c.expect_violated = s;
    } else if (try parse_json_opt_str(gpa, doc, obj_id, "violated_name", err_buf)) |s| {
        c.expect_violated = s;
    }
}

fn parse_json_opt_bool(
    gpa: Allocator,
    doc: *const conform.JsonDoc,
    obj_id: u32,
    key: []const u8,
    err_buf: *std.ArrayList(u8),
) ParseError!?bool {
    assert(doc.node(obj_id).kind == .obj);
    assert(key.len > 0);
    const id = doc.get(obj_id, key) orelse return null;
    if (doc.node(id).kind != .bool) {
        try append_err(gpa, err_buf, "'{s}' must be a boolean.", .{key});
        return error.InvalidManifest;
    }
    return doc.node(id).int != 0;
}

fn parse_json_opt_uint(
    gpa: Allocator,
    doc: *const conform.JsonDoc,
    obj_id: u32,
    key: []const u8,
    min_val: i64,
    max_val: i64,
    err_buf: *std.ArrayList(u8),
) ParseError!?u64 {
    assert(doc.node(obj_id).kind == .obj);
    assert(min_val <= max_val);
    const id = doc.get(obj_id, key) orelse return null;
    const n = doc.node(id);
    if (n.kind != .int or n.int < min_val or n.int > max_val) {
        try append_err(gpa, err_buf, "'{s}' must be an integer in {d}..{d}.", .{
            key, min_val, max_val,
        });
        return error.InvalidManifest;
    }
    return @intCast(n.int);
}

fn parse_json_case_gates(
    gpa: Allocator,
    doc: *const conform.JsonDoc,
    obj_id: u32,
    c: *SuiteCase,
    err_buf: *std.ArrayList(u8),
) ParseError!void {
    assert(doc.node(obj_id).kind == .obj);
    assert(c.observations.items.len == 0);
    if (try parse_json_opt_bool(gpa, doc, obj_id, "deadlock", err_buf)) |b| c.check_deadlock = b;
    if (try parse_json_opt_bool(gpa, doc, obj_id, "strict", err_buf)) |b| c.strict = b;
    if (try parse_json_opt_bool(gpa, doc, obj_id, "stutter", err_buf)) |b| c.stutter = b;
    if (try parse_json_opt_bool(gpa, doc, obj_id, "vacuity", err_buf)) |b| c.vacuity_gate = b;
    if (try parse_json_opt_bool(gpa, doc, obj_id, "oracle_only", err_buf)) |b| {
        c.oracle_only = b;
    }
    if (try parse_json_opt_uint(gpa, doc, obj_id, "workers", 1, workers_max, err_buf)) |v| {
        c.workers = @intCast(v);
    }
    if (try parse_json_opt_uint(gpa, doc, obj_id, "max_mutants", 0, 4096, err_buf)) |v| {
        c.max_mutants = @intCast(v);
    }
    const max_i64 = std.math.maxInt(i64);
    if (try parse_json_opt_uint(gpa, doc, obj_id, "timeout_ms", 0, max_i64, err_buf)) |v| {
        c.timeout_ms = v;
    }
    if (try parse_json_opt_uint(gpa, doc, obj_id, "min_distinct", 0, max_i64, err_buf)) |v| {
        c.min_distinct = v;
    }
    if (try parse_json_opt_uint(gpa, doc, obj_id, "max_distinct", 0, max_i64, err_buf)) |v| {
        c.max_distinct = v;
    }
    try parse_json_case_score_and_obs(gpa, doc, obj_id, c, err_buf);
}

fn parse_json_case_score_and_obs(
    gpa: Allocator,
    doc: *const conform.JsonDoc,
    obj_id: u32,
    c: *SuiteCase,
    err_buf: *std.ArrayList(u8),
) ParseError!void {
    assert(doc.node(obj_id).kind == .obj);
    assert(c.observations.items.len == 0);
    if (doc.get(obj_id, "min_mutation_score")) |id| {
        const n = doc.node(id);
        if (n.kind != .int and n.kind != .num) {
            try err_buf.appendSlice(gpa, "'min_mutation_score' must be a number 0..100.");
            return error.InvalidManifest;
        }
        const f = std.fmt.parseFloat(f64, doc.raw(id)) catch {
            try err_buf.appendSlice(gpa, "'min_mutation_score' must be a number 0..100.");
            return error.InvalidManifest;
        };
        if (!std.math.isFinite(f) or f < 0.0 or f > 100.0) {
            try err_buf.appendSlice(gpa, "'min_mutation_score' must be between 0 and 100.");
            return error.InvalidManifest;
        }
        c.min_mutation_score = f;
    }
    if (doc.get(obj_id, "observations")) |id| {
        if (doc.node(id).kind != .arr) {
            try err_buf.appendSlice(gpa, "'observations' must be an array of strings.");
            return error.InvalidManifest;
        }
        for (doc.items(id)) |elem| {
            if (doc.node(elem).kind != .str) {
                try err_buf.appendSlice(gpa, "'observations' entries must be strings.");
                return error.InvalidManifest;
            }
            try push_observation(gpa, doc.str(elem), &c.observations, err_buf);
        }
    }
}

// ==================================================================== TOML / CFG manifest parser

fn flush_toml_case(
    gpa: Allocator,
    m: *SuiteManifest,
    current: *?SuiteCase,
    err_buf: *std.ArrayList(u8),
) ParseError!void {
    assert(m.cases.items.len <= cases_max);
    assert(err_buf.items.len <= manifest_size_max);
    if (current.*) |*c| {
        try finalize_case(gpa, c, err_buf);
        if (m.cases.items.len >= cases_max) return error.TooManyCases;
        try m.cases.append(gpa, c.*);
        current.* = null;
    }
}

fn parse_toml_manifest(
    gpa: Allocator,
    src: []const u8,
    err_buf: *std.ArrayList(u8),
) ParseError!SuiteManifest {
    assert(src.len <= manifest_size_max);
    assert(err_buf.items.len == 0);
    var m: SuiteManifest = .{};
    errdefer m.deinit(gpa);
    var current: ?SuiteCase = null;
    errdefer if (current) |*c| c.deinit(gpa);
    var lines = std.mem.splitScalar(u8, src, '\n');
    while (lines.next()) |raw_line| {
        const line = strip_toml_comment(raw_line);
        if (line.len == 0) continue;
        if (line[0] == '[') {
            try flush_toml_case(gpa, &m, &current, err_buf);
            current = .{};
            continue;
        }
        const eq = std.mem.indexOfScalar(u8, line, '=') orelse {
            try append_err(gpa, err_buf, "Expected key = value in manifest: {s}", .{line});
            return error.InvalidManifest;
        };
        const key = std.mem.trim(u8, line[0..eq], " \t");
        const val = std.mem.trim(u8, line[eq + 1 ..], " \t");
        if (current) |*c| {
            try apply_toml_case_kv(gpa, key, val, c, err_buf);
        } else {
            try apply_toml_header_kv(gpa, key, val, &m);
        }
    }
    try flush_toml_case(gpa, &m, &current, err_buf);
    return m;
}

fn strip_toml_comment(raw: []const u8) []const u8 {
    assert(raw.len <= manifest_size_max);
    var in_quotes = false;
    var i: usize = 0;
    while (i < raw.len) : (i += 1) {
        if (raw[i] == '"' and (i == 0 or raw[i - 1] != '\\')) {
            in_quotes = !in_quotes;
        } else if (!in_quotes and raw[i] == '#') {
            return std.mem.trim(u8, raw[0..i], " \t\r");
        }
    }
    const res = std.mem.trim(u8, raw, " \t\r");
    assert(res.len <= raw.len);
    return res;
}

fn unquote_toml(val: []const u8) []const u8 {
    assert(val.len <= manifest_size_max);
    if (val.len >= 2 and val[0] == '"' and val[val.len - 1] == '"') {
        const inner = val[1 .. val.len - 1];
        assert(inner.len + 2 == val.len);
        return inner;
    }
    return val;
}

fn apply_toml_header_kv(
    gpa: Allocator,
    key: []const u8,
    val: []const u8,
    m: *SuiteManifest,
) ParseError!void {
    assert(m.cases.items.len == 0);
    assert(val.len <= manifest_size_max);
    if (std.mem.eql(u8, key, "name")) {
        try replace_slice(gpa, &m.name, unquote_toml(val));
    } else if (std.mem.eql(u8, key, "base_dir")) {
        try replace_opt_slice(gpa, &m.base_dir, unquote_toml(val));
    } else if (std.mem.eql(u8, key, "workers")) {
        const n = std.fmt.parseUnsigned(u32, val, 10) catch 0;
        if (n >= 1 and n <= workers_max) m.workers = n;
    }
}

fn apply_toml_case_kv(
    gpa: Allocator,
    key: []const u8,
    val: []const u8,
    c: *SuiteCase,
    err_buf: *std.ArrayList(u8),
) ParseError!void {
    assert(key.len < std.math.maxInt(u32));
    assert(c.observations.items.len <= vi.observations_cap);
    const s = unquote_toml(val);
    if (std.mem.eql(u8, key, "name")) {
        try replace_slice(gpa, &c.name, s);
    } else if (std.mem.eql(u8, key, "spec")) {
        try replace_slice(gpa, &c.spec, s);
    } else if (std.mem.eql(u8, key, "config")) {
        try replace_opt_slice(gpa, &c.config, s);
    } else if (std.mem.eql(u8, key, "trace")) {
        try replace_opt_slice(gpa, &c.trace, s);
    } else if (std.mem.eql(u8, key, "expect")) {
        c.expect = try parse_verdict(gpa, s, err_buf);
        c.expect_set = true;
    } else if (std.mem.eql(u8, key, "expect_violated") or std.mem.eql(u8, key, "violated_name")) {
        try replace_opt_slice(gpa, &c.expect_violated, s);
    } else if (std.mem.eql(u8, key, "deadlock")) {
        c.check_deadlock = try parse_toml_bool(gpa, key, s, err_buf);
    } else if (std.mem.eql(u8, key, "strict")) {
        c.strict = try parse_toml_bool(gpa, key, s, err_buf);
    } else if (std.mem.eql(u8, key, "stutter")) {
        c.stutter = try parse_toml_bool(gpa, key, s, err_buf);
    } else if (std.mem.eql(u8, key, "vacuity")) {
        c.vacuity_gate = try parse_toml_bool(gpa, key, s, err_buf);
    } else if (std.mem.eql(u8, key, "oracle_only")) {
        c.oracle_only = try parse_toml_bool(gpa, key, s, err_buf);
    } else if (std.mem.eql(u8, key, "min_mutation_score")) {
        const f = std.fmt.parseFloat(f64, s) catch return error.InvalidManifest;
        if (!std.math.isFinite(f) or f < 0.0 or f > 100.0) return error.InvalidManifest;
        c.min_mutation_score = f;
    } else if (std.mem.eql(u8, key, "max_mutants")) {
        c.max_mutants = std.fmt.parseUnsigned(u32, s, 10) catch return error.InvalidManifest;
    } else if (std.mem.eql(u8, key, "observations")) {
        try parse_toml_string_list(gpa, val, &c.observations, err_buf);
    }
}

fn parse_toml_bool(
    gpa: Allocator,
    key: []const u8,
    s: []const u8,
    err_buf: *std.ArrayList(u8),
) ParseError!bool {
    assert(key.len > 0);
    assert(s.len <= manifest_size_max);
    if (std.ascii.eqlIgnoreCase(s, "true")) return true;
    if (std.ascii.eqlIgnoreCase(s, "false")) return false;
    try append_err(gpa, err_buf, "'{s}' must be true or false.", .{key});
    return error.InvalidManifest;
}

fn parse_toml_string_list(
    gpa: Allocator,
    val: []const u8,
    out: *std.ArrayList([]u8),
    err_buf: *std.ArrayList(u8),
) ParseError!void {
    assert(out.items.len <= vi.observations_cap);
    assert(val.len <= manifest_size_max);
    const trimmed = std.mem.trim(u8, val, " \t");
    if (trimmed.len < 2 or trimmed[0] != '[' or trimmed[trimmed.len - 1] != ']') {
        try err_buf.appendSlice(gpa, "'observations' must be an array of quoted strings.");
        return error.InvalidManifest;
    }
    const inner = std.mem.trim(u8, trimmed[1 .. trimmed.len - 1], " \t");
    if (inner.len == 0) return;
    var it = std.mem.splitScalar(u8, inner, ',');
    while (it.next()) |part| {
        const p = std.mem.trim(u8, part, " \t");
        if (p.len == 0 and it.rest().len == 0) continue;
        if (p.len < 2 or p[0] != '"' or p[p.len - 1] != '"') {
            try err_buf.appendSlice(gpa, "'observations' entries must be non-empty strings.");
            return error.InvalidManifest;
        }
        try push_observation(gpa, unquote_toml(p), out, err_buf);
    }
}
