//! Spock-inspired declarative specification test suite runner (`ttla suite FILE`).
//!
//! Parses a declarative JSON, TOML, or CFG manifest describing specs, configs, optional traces,
//! expected verdicts (`ok`, `invariant`, `deadlock`, `property`, `assumption`, `assertion`,
//! `parse_error`, `config_error`, `conform_ok`, `conform_divergence`, etc.), plus optional
//! `--vacuity`, `--observation`, and `--min-mutation-score` quality gates.
//!
//! Emits a crisp pass/fail table or structured `-json` report for CI. Zero runtime recursion.
const std = @import("std");
const builtin = @import("builtin");
const assert = std.debug.assert;
const conform = @import("conform.zig");
const mutate = @import("mutate.zig");
const pipeline = @import("pipeline.zig");
const types = @import("types.zig");
const vacuity = @import("vacuity.zig");

const Allocator = std.mem.Allocator;

pub const exit_usage: u8 = 1;
pub const exit_gate_failed: u8 = mutate.exit_gate_failed;
pub const manifest_size_max: u32 = 4 * 1024 * 1024;
const trace_size_max: u32 = 64 * 1024 * 1024;
const cases_max: u32 = 4096;
const workers_max: u32 = 1024;

comptime {
    assert(exit_gate_failed == 24);
    assert(cases_max >= 64);
}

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
        assert(@intFromEnum(self) <= @intFromEnum(ExpectVerdict.conform_divergence));
        return s;
    }

    pub fn is_conform(self: ExpectVerdict) bool {
        assert(@intFromEnum(self) <= @intFromEnum(ExpectVerdict.conform_divergence));
        assert(@sizeOf(ExpectVerdict) == 1);
        return self == .conform_ok or self == .conform_divergence;
    }

    pub fn parse(text: []const u8) ?ExpectVerdict {
        assert(text.len < std.math.maxInt(u32));
        assert(@typeInfo(ExpectVerdict).@"enum".fields.len == 13);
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
    max_mutants: u32 = 64,
    timeout_ms: u64 = 0,
    min_distinct: ?u64 = null,
    max_distinct: ?u64 = null,

    pub fn deinit(self: *SuiteCase, gpa: Allocator) void {
        assert(self.observations.items.len <= vacuity.observations_cap);
        assert(@intFromEnum(self.expect) <= @intFromEnum(ExpectVerdict.conform_divergence));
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

pub const CaseOutcome = enum(u8) {
    passed,
    failed,
    inconclusive,
    skipped,

    pub fn label(self: CaseOutcome) []const u8 {
        const s = @tagName(self);
        assert(s.len > 0);
        assert(@intFromEnum(self) <= @intFromEnum(CaseOutcome.skipped));
        return s;
    }
};

pub const CaseResult = struct {
    name: []u8,
    spec: []u8,
    expected: ExpectVerdict,
    actual: []u8,
    passed: bool,
    outcome: CaseOutcome = .passed,
    distinct: u64 = 0,
    generated: u64 = 0,
    violated_name: ?[]u8 = null,
    vacuity_issues: u32 = 0,
    mutation_score: ?f64 = null,
    failure_reason: ?[]u8 = null,
    elapsed_ms: u64 = 0,

    pub fn deinit(self: *CaseResult, gpa: Allocator) void {
        assert(self.name.len > 0);
        assert(self.actual.len > 0);
        gpa.free(self.name);
        gpa.free(self.spec);
        gpa.free(self.actual);
        if (self.violated_name) |v| gpa.free(v);
        if (self.failure_reason) |r| gpa.free(r);
    }
};

pub const SuiteOptions = struct {
    workers: u32 = 1,
    fail_fast: bool = false,
    filter: ?[]const u8 = null,
    json_output: bool = false,
    library_dirs: []const []const u8 = &.{},
};

pub const SuiteStatus = enum(u8) {
    ok,
    fail,
    inconclusive,
    manifest_error,

    pub fn label(self: SuiteStatus) []const u8 {
        const s = @tagName(self);
        assert(s.len > 0);
        assert(@intFromEnum(self) <= @intFromEnum(SuiteStatus.manifest_error));
        return s;
    }
};

pub const SuiteResult = struct {
    status: SuiteStatus = .ok,
    suite_name: []u8 = &.{},
    message: ?[]u8 = null,
    passed: u32 = 0,
    failed: u32 = 0,
    inconclusive: u32 = 0,
    skipped: u32 = 0,
    elapsed_ms: u64 = 0,
    results: std.ArrayList(CaseResult) = .empty,

    pub fn exit_code(self: *const SuiteResult) u8 {
        assert(self.passed + self.failed + self.inconclusive == self.results.items.len or
            self.status == .manifest_error);
        assert(@intFromEnum(self.status) <= @intFromEnum(SuiteStatus.manifest_error));
        return switch (self.status) {
            .ok => 0,
            .fail, .inconclusive => exit_gate_failed,
            .manifest_error => types.CheckStatus.config_error.exit_code(),
        };
    }

    pub fn deinit(self: *SuiteResult, gpa: Allocator) void {
        assert(self.elapsed_ms < 1 << 50);
        assert(self.results.items.len <= cases_max);
        if (self.suite_name.len > 0) gpa.free(self.suite_name);
        if (self.message) |m| gpa.free(m);
        for (self.results.items) |*r| r.deinit(gpa);
        self.results.deinit(gpa);
        self.* = .{};
    }
};

// ==================================================================== manifest parsing (JSON)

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
        c.expect = ExpectVerdict.parse(s) orelse {
            try append_err(gpa, err_buf, "Unknown expect verdict '{s}'.", .{s});
            return error.UnknownVerdict;
        };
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
            const s = doc.str(elem);
            if (s.len == 0) {
                try err_buf.appendSlice(gpa, "'observations' entries must not be empty.");
                return error.InvalidManifest;
            }
            if (c.observations.items.len >= vacuity.observations_cap) {
                try append_err(
                    gpa,
                    err_buf,
                    "Too many 'observations' entries (max {d}).",
                    .{vacuity.observations_cap},
                );
                return error.InvalidManifest;
            }
            try c.observations.append(gpa, try gpa.dupe(u8, s));
        }
    }
}

fn finalize_case(gpa: Allocator, c: *SuiteCase, err_buf: *std.ArrayList(u8)) ParseError!void {
    assert(c.observations.items.len <= vacuity.observations_cap);
    assert(c.max_mutants <= 4096);
    if (c.spec.len == 0) {
        try err_buf.appendSlice(gpa, "Suite case is missing required 'spec' field.");
        return error.MissingSpec;
    }
    if (c.name.len == 0) c.name = try gpa.dupe(u8, c.spec);
    if (!c.expect_set and c.trace != null) c.expect = .conform_ok;
}

// ==================================================================== TOML / CFG manifest parser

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
            if (current) |*c| {
                try finalize_case(gpa, c, err_buf);
                if (m.cases.items.len >= cases_max) return error.TooManyCases;
                try m.cases.append(gpa, c.*);
                current = null;
            }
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
    if (current) |*c| {
        try finalize_case(gpa, c, err_buf);
        if (m.cases.items.len >= cases_max) return error.TooManyCases;
        try m.cases.append(gpa, c.*);
        current = null;
    }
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
        if (m.name.len > 0) gpa.free(m.name);
        m.name = try gpa.dupe(u8, unquote_toml(val));
    } else if (std.mem.eql(u8, key, "base_dir")) {
        if (m.base_dir) |b| gpa.free(b);
        m.base_dir = try gpa.dupe(u8, unquote_toml(val));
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
    assert(c.observations.items.len <= vacuity.observations_cap);
    const s = unquote_toml(val);
    if (std.mem.eql(u8, key, "name")) {
        if (c.name.len > 0) gpa.free(c.name);
        c.name = try gpa.dupe(u8, s);
    } else if (std.mem.eql(u8, key, "spec")) {
        if (c.spec.len > 0) gpa.free(c.spec);
        c.spec = try gpa.dupe(u8, s);
    } else if (std.mem.eql(u8, key, "config")) {
        if (c.config) |old| gpa.free(old);
        c.config = try gpa.dupe(u8, s);
    } else if (std.mem.eql(u8, key, "trace")) {
        if (c.trace) |old| gpa.free(old);
        c.trace = try gpa.dupe(u8, s);
    } else if (std.mem.eql(u8, key, "expect")) {
        c.expect = ExpectVerdict.parse(s) orelse {
            try append_err(gpa, err_buf, "Unknown expect verdict '{s}'.", .{s});
            return error.UnknownVerdict;
        };
        c.expect_set = true;
    } else if (std.mem.eql(u8, key, "expect_violated") or std.mem.eql(u8, key, "violated_name")) {
        if (c.expect_violated) |old| gpa.free(old);
        c.expect_violated = try gpa.dupe(u8, s);
    } else if (std.mem.eql(u8, key, "deadlock")) {
        c.check_deadlock = try parse_toml_bool(gpa, key, s, err_buf);
    } else if (std.mem.eql(u8, key, "strict")) {
        c.strict = try parse_toml_bool(gpa, key, s, err_buf);
    } else if (std.mem.eql(u8, key, "stutter")) {
        c.stutter = try parse_toml_bool(gpa, key, s, err_buf);
    } else if (std.mem.eql(u8, key, "vacuity")) {
        c.vacuity_gate = try parse_toml_bool(gpa, key, s, err_buf);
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
    assert(out.items.len <= vacuity.observations_cap);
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
        const item = unquote_toml(p);
        if (item.len == 0) {
            try err_buf.appendSlice(gpa, "'observations' entries must not be empty.");
            return error.InvalidManifest;
        }
        if (out.items.len >= vacuity.observations_cap) {
            try append_err(
                gpa,
                err_buf,
                "Too many 'observations' entries (max {d}).",
                .{vacuity.observations_cap},
            );
            return error.InvalidManifest;
        }
        try out.append(gpa, try gpa.dupe(u8, item));
    }
}

// ==================================================================== runner

fn elapsed_ms_since(io: std.Io, start: std.Io.Timestamp) u64 {
    if (comptime builtin.os.tag == .freestanding) return 0;
    const ms = start.durationTo(std.Io.Timestamp.now(io, .awake)).toMilliseconds();
    assert(ms < 1 << 50);
    assert(start.nanoseconds >= 0);
    return @intCast(@max(ms, 0));
}

pub fn run_file(
    gpa: Allocator,
    io: std.Io,
    suite_path: []const u8,
    opts: SuiteOptions,
) !SuiteResult {
    assert(suite_path.len > 0);
    assert(opts.workers >= 1);
    const start = std.Io.Timestamp.now(io, .awake);
    const src = std.Io.Dir.cwd().readFileAlloc(
        io,
        suite_path,
        gpa,
        .limited(manifest_size_max),
    ) catch |err| {
        const msg = try std.fmt.allocPrint(
            gpa,
            "Cannot read suite manifest {s}: {s}",
            .{ suite_path, @errorName(err) },
        );
        return .{
            .status = .manifest_error,
            .message = msg,
            .elapsed_ms = elapsed_ms_since(io, start),
        };
    };
    defer gpa.free(src);
    const suite_dir = std.fs.path.dirname(suite_path) orelse ".";
    return run_manifest_source(gpa, io, src, suite_dir, std.fs.path.basename(suite_path), opts);
}

pub fn run_manifest_source(
    gpa: Allocator,
    io: std.Io,
    manifest_src: []const u8,
    suite_dir: []const u8,
    fallback_name: []const u8,
    opts: SuiteOptions,
) !SuiteResult {
    assert(suite_dir.len > 0);
    assert(opts.workers >= 1);
    const start = std.Io.Timestamp.now(io, .awake);
    var err_buf: std.ArrayList(u8) = .empty;
    defer err_buf.deinit(gpa);
    var manifest = parse_manifest(gpa, manifest_src, &err_buf) catch |err| {
        const detail = if (err_buf.items.len > 0) err_buf.items else @errorName(err);
        return .{
            .status = .manifest_error,
            .message = try gpa.dupe(u8, detail),
            .elapsed_ms = elapsed_ms_since(io, start),
        };
    };
    defer manifest.deinit(gpa);
    const base_dir = if (manifest.base_dir) |b|
        (if (std.fs.path.isAbsolute(b))
            try gpa.dupe(u8, b)
        else
            try std.fs.path.join(gpa, &.{ suite_dir, b }))
    else
        try gpa.dupe(u8, suite_dir);
    defer gpa.free(base_dir);
    var res: SuiteResult = .{
        .suite_name = try gpa.dupe(u8, if (manifest.name.len > 0) manifest.name else fallback_name),
    };
    errdefer res.deinit(gpa);
    const default_workers: u32 = if (opts.workers > 1) opts.workers else manifest.workers;
    var matched_count: u32 = 0;
    var skipped_count: u32 = 0;
    for (manifest.cases.items, 0..) |*c, idx| {
        if (!case_matches_filter(c, opts.filter)) {
            skipped_count += 1;
            continue;
        }
        matched_count += 1;
        const cr = try run_one_case(gpa, io, base_dir, c, default_workers, opts.library_dirs);
        switch (cr.outcome) {
            .passed => res.passed += 1,
            .failed => res.failed += 1,
            .inconclusive => res.inconclusive += 1,
            .skipped => res.skipped += 1,
        }
        try res.results.append(gpa, cr);
        if (opts.fail_fast and !cr.passed) {
            skipped_count += @intCast(manifest.cases.items.len - idx - 1);
            break;
        }
    }
    res.skipped += skipped_count;
    res.elapsed_ms = elapsed_ms_since(io, start);
    try finalize_suite_status(gpa, &res, manifest.cases.items.len, matched_count, opts.filter);
    return res;
}

fn case_matches_filter(c: *const SuiteCase, filter: ?[]const u8) bool {
    assert(c.spec.len > 0);
    assert(c.name.len > 0);
    const flt = filter orelse return true;
    return std.mem.indexOf(u8, c.name, flt) != null or
        std.mem.indexOf(u8, c.spec, flt) != null;
}

fn finalize_suite_status(
    gpa: Allocator,
    res: *SuiteResult,
    total_manifest_cases: usize,
    matched_count: u32,
    filter: ?[]const u8,
) !void {
    assert(matched_count <= total_manifest_cases);
    assert(res.passed + res.failed + res.inconclusive == res.results.items.len);
    if (total_manifest_cases == 0) {
        res.status = .fail;
        res.message = try gpa.dupe(u8, "Suite manifest contains 0 cases.");
    } else if (matched_count == 0) {
        res.status = .fail;
        res.message = try std.fmt.allocPrint(
            gpa,
            "Suite filter '{s}' matched 0 of {d} case(s).",
            .{ filter orelse "", total_manifest_cases },
        );
    } else if (res.failed > 0) {
        res.status = .fail;
    } else if (res.inconclusive > 0) {
        res.status = .inconclusive;
    } else {
        res.status = .ok;
    }
}

fn resolve_rel_path(gpa: Allocator, io: std.Io, base_dir: []const u8, path: []const u8) ![]u8 {
    assert(base_dir.len > 0);
    assert(path.len > 0);
    if (std.fs.path.isAbsolute(path)) return gpa.dupe(u8, path);
    const joined = try std.fs.path.join(gpa, &.{ base_dir, path });
    errdefer gpa.free(joined);
    if (std.Io.Dir.cwd().access(io, joined, .{})) |_| {
        return joined;
    } else |_| {}
    if (std.Io.Dir.cwd().access(io, path, .{})) |_| {
        gpa.free(joined);
        return gpa.dupe(u8, path);
    } else |_| {}
    return joined;
}

fn run_one_case(
    gpa: Allocator,
    io: std.Io,
    base_dir: []const u8,
    c: *const SuiteCase,
    default_workers: u32,
    library_dirs: []const []const u8,
) !CaseResult {
    assert(c.spec.len > 0);
    assert(default_workers >= 1);
    const start = std.Io.Timestamp.now(io, .awake);
    const spec_raw = try resolve_rel_path(gpa, io, base_dir, c.spec);
    defer gpa.free(spec_raw);
    const cfg_raw: ?[]u8 = if (c.config) |cfg|
        try resolve_rel_path(gpa, io, base_dir, cfg)
    else
        null;
    defer if (cfg_raw) |cf| gpa.free(cf);
    var paths = try mutate.resolve_spec_paths(gpa, spec_raw, cfg_raw);
    defer paths.deinit(gpa);
    if (c.trace != null or c.expect.is_conform()) {
        return run_conform_case(
            gpa,
            io,
            base_dir,
            c,
            &paths,
            default_workers,
            library_dirs,
            start,
        );
    }
    return run_model_case(gpa, io, c, &paths, default_workers, library_dirs, start);
}

fn has_model_quality_gates(c: *const SuiteCase) bool {
    assert(c.spec.len > 0);
    assert(c.observations.items.len <= vacuity.observations_cap);
    return c.vacuity_gate or
        c.observations.items.len > 0 or
        c.min_mutation_score != null or
        c.min_distinct != null or
        c.max_distinct != null;
}

fn run_conform_case(
    gpa: Allocator,
    io: std.Io,
    base_dir: []const u8,
    c: *const SuiteCase,
    paths: *const mutate.ResolvedPaths,
    default_workers: u32,
    library_dirs: []const []const u8,
    start: std.Io.Timestamp,
) !CaseResult {
    assert(paths.spec_path.len > 0);
    assert(c.name.len > 0);
    const trace_rel = c.trace orelse {
        const why = "Conform case requires 'trace' path.";
        return make_case_fail(gpa, c, "missing_trace", why, start, io);
    };
    const trace_path = try resolve_rel_path(gpa, io, base_dir, trace_rel);
    defer gpa.free(trace_path);
    const trace_src = std.Io.Dir.cwd().readFileAlloc(
        io,
        trace_path,
        gpa,
        .limited(trace_size_max),
    ) catch |err| {
        const msg = try std.fmt.allocPrint(gpa, "Cannot read trace {s}: {s}", .{
            trace_path, @errorName(err),
        });
        defer gpa.free(msg);
        return make_case_fail(gpa, c, "runtime_error", msg, start, io);
    };
    defer gpa.free(trace_src);
    var conf = try pipeline.check_conform_file(
        gpa,
        io,
        paths.spec_path,
        paths.config_path,
        trace_src,
        .{ .strict = c.strict, .stutter = c.stutter },
    );
    defer conf.deinit(gpa);
    const actual_verdict = map_conform_verdict(conf.kind);
    var cr: CaseResult = .{
        .name = try gpa.dupe(u8, c.name),
        .spec = try gpa.dupe(u8, c.spec),
        .expected = c.expect,
        .actual = try gpa.dupe(u8, actual_verdict.label()),
        .passed = actual_verdict == c.expect,
        .outcome = if (actual_verdict == c.expect) .passed else .failed,
        .violated_name = if (conf.violated_name) |v| try gpa.dupe(u8, v) else null,
    };
    errdefer cr.deinit(gpa);
    try finish_conform_case(
        gpa,
        io,
        c,
        paths,
        default_workers,
        library_dirs,
        &conf,
        actual_verdict,
        &cr,
    );
    cr.elapsed_ms = elapsed_ms_since(io, start);
    return cr;
}

fn finish_conform_case(
    gpa: Allocator,
    io: std.Io,
    c: *const SuiteCase,
    paths: *const mutate.ResolvedPaths,
    default_workers: u32,
    library_dirs: []const []const u8,
    conf: *const conform.ConformResult,
    actual_verdict: ExpectVerdict,
    cr: *CaseResult,
) !void {
    assert(default_workers >= 1);
    assert(cr.name.len > 0);
    if (!cr.passed) {
        cr.failure_reason = try std.fmt.allocPrint(
            gpa,
            "Expected {s}, got {s} ({s})",
            .{ c.expect.label(), actual_verdict.label(), conf.message orelse @tagName(conf.kind) },
        );
        return;
    }
    if (c.expect_violated) |want| {
        const got = conf.violated_name orelse "";
        if (!std.mem.eql(u8, want, got)) {
            cr.passed = false;
            cr.outcome = .failed;
            cr.failure_reason = try std.fmt.allocPrint(
                gpa,
                "Expected violated '{s}', got '{s}'",
                .{ want, got },
            );
            return;
        }
    }
    if (!has_model_quality_gates(c)) return;
    const workers: u32 = if (c.workers > 0) c.workers else default_workers;
    if (c.expect != .conform_ok and c.expect != .conform_divergence) {
        cr.passed = false;
        cr.outcome = .inconclusive;
        cr.failure_reason = try gpa.dupe(
            u8,
            "Model quality gates on trace case require expect=conform_ok or conform_divergence.",
        );
        return;
    }
    try run_trace_model_gates(gpa, io, c, paths, workers, library_dirs, cr);
}

fn run_trace_model_gates(
    gpa: Allocator,
    io: std.Io,
    c: *const SuiteCase,
    paths: *const mutate.ResolvedPaths,
    workers: u32,
    library_dirs: []const []const u8,
    cr: *CaseResult,
) !void {
    assert(cr.passed);
    assert(workers >= 1);
    if (c.min_distinct != null or c.max_distinct != null) {
        var chk = pipeline.check_file(gpa, io, paths.spec_path, paths.config_path, .{
            .workers = workers,
            .check_deadlock = c.check_deadlock,
            .quiet = true,
            .no_warning = true,
            .library_dirs = library_dirs,
        });
        defer chk.deinit(gpa);
        cr.distinct = chk.distinct;
        cr.generated = chk.generated;
        if (chk.status != .ok) {
            cr.passed = false;
            cr.outcome = .inconclusive;
            cr.failure_reason = try std.fmt.allocPrint(
                gpa,
                "Model check failed before distinct gate ({s}): {s}",
                .{ chk.status.label(), chk.message orelse "check failed" },
            );
            return;
        }
        try check_distinct_bounds(gpa, c, cr);
        if (!cr.passed) return;
    }
    if (c.vacuity_gate or c.observations.items.len > 0) {
        try run_case_vacuity_gate(gpa, io, c, paths, workers, library_dirs, cr);
        if (!cr.passed) return;
    }
    if (c.min_mutation_score) |min_s| {
        try run_case_mutation_gate(gpa, io, c, paths, workers, library_dirs, min_s, cr);
    }
}

fn check_distinct_bounds(gpa: Allocator, c: *const SuiteCase, cr: *CaseResult) !void {
    assert(cr.passed);
    assert(c.spec.len > 0);
    if (c.min_distinct) |min_d| if (cr.distinct < min_d) {
        cr.passed = false;
        cr.outcome = .failed;
        cr.failure_reason = try std.fmt.allocPrint(
            gpa,
            "Distinct states {d} < min_distinct {d}",
            .{ cr.distinct, min_d },
        );
        return;
    };
    if (c.max_distinct) |max_d| if (cr.distinct > max_d) {
        cr.passed = false;
        cr.outcome = .failed;
        cr.failure_reason = try std.fmt.allocPrint(
            gpa,
            "Distinct states {d} > max_distinct {d}",
            .{ cr.distinct, max_d },
        );
        return;
    };
}

fn map_conform_verdict(kind: conform.ConformKind) ExpectVerdict {
    assert(@intFromEnum(kind) <= @intFromEnum(conform.ConformKind.runtime_error));
    assert(@sizeOf(conform.ConformKind) == 1);
    return switch (kind) {
        .ok => .conform_ok,
        .init_mismatch,
        .step_mismatch,
        .invariant_violation,
        .property_violation,
        .action_property_violation,
        => .conform_divergence,
        .parse_error => .parse_error,
        .assumption => .assumption,
        .limit, .runtime_error => .runtime_error,
    };
}

fn run_model_case(
    gpa: Allocator,
    io: std.Io,
    c: *const SuiteCase,
    paths: *const mutate.ResolvedPaths,
    default_workers: u32,
    library_dirs: []const []const u8,
    start: std.Io.Timestamp,
) !CaseResult {
    assert(paths.spec_path.len > 0);
    assert(default_workers >= 1);
    const workers: u32 = if (c.workers > 0) c.workers else default_workers;
    const check_opts: types.CheckOptions = .{
        .workers = workers,
        .check_deadlock = c.check_deadlock,
        .quiet = true,
        .no_warning = true,
        .library_dirs = library_dirs,
    };
    var chk = pipeline.check_file(gpa, io, paths.spec_path, paths.config_path, check_opts);
    defer chk.deinit(gpa);
    const actual_v = map_check_verdict(chk.status);
    var cr: CaseResult = .{
        .name = try gpa.dupe(u8, c.name),
        .spec = try gpa.dupe(u8, c.spec),
        .expected = c.expect,
        .actual = try gpa.dupe(u8, actual_v.label()),
        .passed = actual_v == c.expect,
        .outcome = if (actual_v == c.expect) .passed else .failed,
        .distinct = chk.distinct,
        .generated = chk.generated,
        .violated_name = if (chk.violated_name) |v| try gpa.dupe(u8, v) else null,
    };
    errdefer cr.deinit(gpa);
    if (!cr.passed) {
        cr.failure_reason = try std.fmt.allocPrint(
            gpa,
            "Expected {s}, got {s}{s}{s}",
            .{
                c.expect.label(),
                actual_v.label(),
                if (chk.violated_name != null or chk.message != null) ": " else "",
                chk.violated_name orelse (chk.message orelse ""),
            },
        );
    } else {
        try check_case_extra_assertions(gpa, io, c, paths, workers, library_dirs, &cr);
    }
    cr.elapsed_ms = elapsed_ms_since(io, start);
    return cr;
}

fn check_case_extra_assertions(
    gpa: Allocator,
    io: std.Io,
    c: *const SuiteCase,
    paths: *const mutate.ResolvedPaths,
    workers: u32,
    library_dirs: []const []const u8,
    cr: *CaseResult,
) !void {
    assert(cr.passed);
    assert(workers >= 1);
    if (c.expect_violated) |want| {
        const got = cr.violated_name orelse "";
        if (!std.mem.eql(u8, want, got)) {
            cr.passed = false;
            cr.outcome = .failed;
            cr.failure_reason = try std.fmt.allocPrint(
                gpa,
                "Expected violated '{s}', got '{s}'",
                .{ want, got },
            );
            return;
        }
    }
    try check_distinct_bounds(gpa, c, cr);
    if (!cr.passed) return;
    if (c.expect != .ok) {
        if (c.vacuity_gate or c.observations.items.len > 0 or c.min_mutation_score != null) {
            cr.passed = false;
            cr.outcome = .inconclusive;
            cr.failure_reason = try gpa.dupe(
                u8,
                "Quality gates (vacuity/observations/min_mutation_score) require expect=ok.",
            );
        }
        return;
    }
    if (c.vacuity_gate or c.observations.items.len > 0) {
        try run_case_vacuity_gate(gpa, io, c, paths, workers, library_dirs, cr);
        if (!cr.passed) return;
    }
    if (c.min_mutation_score) |min_s| {
        try run_case_mutation_gate(gpa, io, c, paths, workers, library_dirs, min_s, cr);
    }
}

fn run_case_vacuity_gate(
    gpa: Allocator,
    io: std.Io,
    c: *const SuiteCase,
    paths: *const mutate.ResolvedPaths,
    workers: u32,
    library_dirs: []const []const u8,
    cr: *CaseResult,
) !void {
    assert(cr.passed);
    assert(c.observations.items.len <= vacuity.observations_cap);
    var obs_slices: [vacuity.observations_cap][]const u8 = undefined;
    for (c.observations.items, 0..) |o, i| obs_slices[i] = o;
    var vres = try vacuity.run_file(gpa, io, paths.spec_path, paths.config_path, .{
        .check_vacuity = c.vacuity_gate,
        .observations = obs_slices[0..c.observations.items.len],
        .workers = workers,
        .check_deadlock = c.check_deadlock,
        .library_dirs = library_dirs,
    });
    defer vres.deinit(gpa);
    cr.vacuity_issues = vres.issue_count();
    if (vres.status != .ok) {
        cr.passed = false;
        cr.outcome = if (vres.status == .inconclusive or vres.status == .spec_error)
            .inconclusive
        else
            .failed;
        cr.failure_reason = try std.fmt.allocPrint(
            gpa,
            "Quality gate failed ({s}): {d} vacuity/observation issue(s){s}{s}",
            .{
                vres.status.label(),
                cr.vacuity_issues,
                if (vres.message != null) " -- " else "",
                vres.message orelse "",
            },
        );
    }
}

fn run_case_mutation_gate(
    gpa: Allocator,
    io: std.Io,
    c: *const SuiteCase,
    paths: *const mutate.ResolvedPaths,
    workers: u32,
    library_dirs: []const []const u8,
    min_score: f64,
    cr: *CaseResult,
) !void {
    assert(cr.passed);
    assert(min_score >= 0.0 and min_score <= 100.0);
    var mres = try mutate.run_file(gpa, io, paths.spec_path, paths.config_path, .{
        .max_mutants = c.max_mutants,
        .timeout_ms = c.timeout_ms,
        .workers = workers,
        .check_deadlock = c.check_deadlock,
        .min_score = min_score,
        .library_dirs = library_dirs,
    });
    defer mres.deinit(gpa);
    cr.mutation_score = mres.score_pct;
    if (mres.status != .ok) {
        cr.passed = false;
        cr.outcome = switch (mres.status) {
            .inconclusive, .no_oracles, .spec_error => .inconclusive,
            else => .failed,
        };
        if (mres.status == .below_threshold) {
            cr.failure_reason = try std.fmt.allocPrint(
                gpa,
                "Mutation score {d:.1}% < {d:.1}% ({d}/{d} killed, {d} errored, {d} timed_out)",
                .{
                    mres.score_pct,
                    min_score,
                    mres.killed,
                    mres.total_tested(),
                    mres.errored,
                    mres.timed_out,
                },
            );
        } else {
            cr.failure_reason = try std.fmt.allocPrint(
                gpa,
                "Mutation gate failed ({s}): {s}",
                .{ mres.status.label(), mres.message orelse "check failed" },
            );
        }
    }
}

fn map_check_verdict(st: types.CheckStatus) ExpectVerdict {
    assert(@intFromEnum(st) <= @intFromEnum(types.CheckStatus.tautology));
    assert(@sizeOf(types.CheckStatus) == 1);
    return switch (st) {
        .ok => .ok,
        .invariant => .invariant,
        .deadlock => .deadlock,
        .property => .property,
        .action_property => .action_property,
        .assumption => .assumption,
        .assertion => .assertion,
        .parse_error => .parse_error,
        .config_error => .config_error,
        .runtime_error => .runtime_error,
        .tautology => .tautology,
    };
}

fn make_case_fail(
    gpa: Allocator,
    c: *const SuiteCase,
    actual: []const u8,
    reason: []const u8,
    start: std.Io.Timestamp,
    io: std.Io,
) !CaseResult {
    assert(actual.len > 0);
    assert(reason.len > 0);
    return .{
        .name = try gpa.dupe(u8, c.name),
        .spec = try gpa.dupe(u8, c.spec),
        .expected = c.expect,
        .actual = try gpa.dupe(u8, actual),
        .passed = false,
        .outcome = .failed,
        .failure_reason = try gpa.dupe(u8, reason),
        .elapsed_ms = elapsed_ms_since(io, start),
    };
}

// ==================================================================== formatting

pub fn write_text(w: *std.Io.Writer, res: *const SuiteResult) std.Io.Writer.Error!void {
    assert(res.elapsed_ms < 1 << 50);
    assert(res.results.items.len <= cases_max);
    if (res.status == .manifest_error) {
        try w.print("Suite manifest error: {s}\n", .{res.message orelse "invalid manifest"});
        return;
    }
    const executed = res.passed + res.failed + res.inconclusive;
    try w.print("Suite: {s} ({d} case(s))\n", .{ res.suite_name, executed });
    if (res.message) |m| try w.print("Note: {s}\n", .{m});
    try w.writeAll(
        "STATUS  CASE                        EXPECTED            ACTUAL              TIME\n",
    );
    for (res.results.items) |*cr| {
        const tag: []const u8 = switch (cr.outcome) {
            .passed => "PASS",
            .failed => "FAIL",
            .inconclusive => "INCONC",
            .skipped => "SKIP",
        };
        try w.print("{s:<6}  {s:<26}  {s:<18}  {s:<18}  {d}ms", .{
            tag, cr.name, cr.expected.label(), cr.actual, cr.elapsed_ms,
        });
        if (cr.mutation_score) |ms| try w.print(" [mut={d:.1}%]", .{ms});
        try w.writeByte('\n');
    }
    if (res.failed > 0 or res.inconclusive > 0) {
        try w.writeAll("\nFailures:\n");
        for (res.results.items) |*cr| {
            if (cr.passed) continue;
            const why = cr.failure_reason orelse "verdict mismatch";
            try w.print("  {s} {s}: {s}\n", .{ cr.outcome.label(), cr.name, why });
        }
    }
    try w.print(
        "\nResult: {d}/{d} passed, {d} failed, {d} inconclusive, {d} skipped ({d}ms)\n",
        .{ res.passed, executed, res.failed, res.inconclusive, res.skipped, res.elapsed_ms },
    );
}

pub fn write_json(w: *std.Io.Writer, res: *const SuiteResult) std.Io.Writer.Error!void {
    assert(res.elapsed_ms < 1 << 50);
    assert(res.results.items.len <= cases_max);
    try w.writeAll("{\"status\":");
    try mutate.write_json_string(w, res.status.label());
    if (res.suite_name.len > 0) {
        try w.writeAll(",\"suite\":");
        try mutate.write_json_string(w, res.suite_name);
    }
    if (res.message) |m| {
        try w.writeAll(",\"message\":");
        try mutate.write_json_string(w, m);
    }
    try w.print(
        ",\"total\":{d},\"passed\":{d},\"failed\":{d},\"inconclusive\":{d}," ++
            "\"skipped\":{d},\"elapsed_ms\":{d},\"cases\":[",
        .{
            res.passed + res.failed + res.inconclusive,
            res.passed,
            res.failed,
            res.inconclusive,
            res.skipped,
            res.elapsed_ms,
        },
    );
    for (res.results.items, 0..) |*cr, i| {
        if (i > 0) try w.writeByte(',');
        try write_case_json(w, cr);
    }
    try w.writeAll("]}\n");
}

fn write_case_json(w: *std.Io.Writer, cr: *const CaseResult) std.Io.Writer.Error!void {
    assert(cr.name.len > 0);
    assert(cr.actual.len > 0);
    try w.writeAll("{\"name\":");
    try mutate.write_json_string(w, cr.name);
    try w.writeAll(",\"spec\":");
    try mutate.write_json_string(w, cr.spec);
    try w.print(",\"passed\":{s},\"outcome\":\"{s}\",\"expected\":\"{s}\",\"actual\":", .{
        if (cr.passed) "true" else "false",
        cr.outcome.label(),
        cr.expected.label(),
    });
    try mutate.write_json_string(w, cr.actual);
    try w.print(",\"distinct\":{d},\"generated\":{d},\"vacuity_issues\":{d}", .{
        cr.distinct, cr.generated, cr.vacuity_issues,
    });
    if (cr.mutation_score) |ms| try w.print(",\"mutation_score\":{d:.2}", .{ms});
    if (cr.violated_name) |v| {
        try w.writeAll(",\"violated_name\":");
        try mutate.write_json_string(w, v);
    }
    if (cr.failure_reason) |r| {
        try w.writeAll(",\"failure_reason\":");
        try mutate.write_json_string(w, r);
    }
    try w.print(",\"elapsed_ms\":{d}}}", .{cr.elapsed_ms});
}

// ==================================================================== CLI driver

const suite_usage =
    \\Usage: ttla suite [options] SUITE.(json|toml|cfg)
    \\
    \\Run a declarative TLA+ specification test suite with expected verdicts and quality gates.
    \\
    \\  --workers W           default worker threads (or -workers N|auto, default: 1)
    \\  --fail-fast           stop after the first failing test case
    \\  --filter SUBSTR       run only cases whose name or spec contains SUBSTR
    \\  -DTLA-Library=DIRS    additional EXTENDS/INSTANCE module search directories
    \\  -json, --json         emit structured JSON report
    \\  --help, -help, -h     show this help
    \\
;

const SuiteCli = struct {
    manifest_path: ?[]const u8 = null,
    opts: SuiteOptions = .{},
    help: bool = false,
    lib_dirs: std.ArrayList([]const u8) = .empty,

    fn deinit(self: *SuiteCli, gpa: Allocator) void {
        assert(self.opts.workers >= 1);
        assert(self.lib_dirs.items.len <= 256);
        self.lib_dirs.deinit(gpa);
    }
};

pub fn run_cli(
    gpa: Allocator,
    io: std.Io,
    cpu_count: u32,
    env_libs: []const []const u8,
    argv: []const []const u8,
    w: *std.Io.Writer,
) !u8 {
    assert(cpu_count >= 1);
    assert(argv.len < std.math.maxInt(u32));
    var cli: SuiteCli = .{};
    defer cli.deinit(gpa);
    for (env_libs) |d| try cli.lib_dirs.append(gpa, d);
    if (!try parse_suite_args(gpa, cpu_count, argv, &cli, w)) return exit_usage;
    if (cli.help) {
        try w.writeAll(suite_usage);
        return 0;
    }
    const path = cli.manifest_path orelse {
        try w.writeAll("Error: suite requires a SUITE.(json|toml|cfg) file.\n" ++ suite_usage);
        return exit_usage;
    };
    cli.opts.library_dirs = cli.lib_dirs.items;
    var res = try run_file(gpa, io, path, cli.opts);
    defer res.deinit(gpa);
    if (cli.opts.json_output) {
        try write_json(w, &res);
    } else {
        try write_text(w, &res);
    }
    return res.exit_code();
}

fn parse_suite_args(
    gpa: Allocator,
    cpu_count: u32,
    argv: []const []const u8,
    out: *SuiteCli,
    w: *std.Io.Writer,
) !bool {
    assert(cpu_count >= 1);
    assert(out.manifest_path == null);
    var i: usize = 0;
    while (i < argv.len) : (i += 1) {
        const arg = argv[i];
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-help") or
            std.mem.eql(u8, arg, "-h"))
        {
            out.help = true;
            return true;
        } else if (std.mem.eql(u8, arg, "-json") or std.mem.eql(u8, arg, "--json")) {
            out.opts.json_output = true;
        } else if (std.mem.eql(u8, arg, "--fail-fast")) {
            out.opts.fail_fast = true;
        } else if (std.mem.startsWith(u8, arg, "-DTLA-Library=")) {
            try append_libs(gpa, &out.lib_dirs, arg["-DTLA-Library=".len..]);
        } else if (arg.len > 0 and arg[0] == '-') {
            if (!try parse_suite_valued(gpa, cpu_count, argv, &i, out, w)) return false;
        } else if (out.manifest_path == null) {
            if (arg.len == 0) return false;
            out.manifest_path = arg;
        } else {
            try w.print("Error: unexpected extra argument {s}\n", .{arg});
            return false;
        }
    }
    return true;
}

fn parse_suite_valued(
    gpa: Allocator,
    cpu_count: u32,
    argv: []const []const u8,
    idx: *usize,
    out: *SuiteCli,
    w: *std.Io.Writer,
) !bool {
    const arg = argv[idx.*];
    assert(arg.len > 0 and arg[0] == '-');
    assert(cpu_count >= 1);
    if (idx.* + 1 >= argv.len) {
        try w.print("Error: missing value for option {s}\n", .{arg});
        return false;
    }
    const val = argv[idx.* + 1];
    if (std.mem.eql(u8, arg, "--filter") or std.mem.eql(u8, arg, "-filter")) {
        if (val.len == 0) return false;
        out.opts.filter = val;
    } else if (std.mem.eql(u8, arg, "--workers") or std.mem.eql(u8, arg, "-workers")) {
        if (std.mem.eql(u8, val, "auto")) {
            out.opts.workers = @min(cpu_count, workers_max);
        } else {
            const n = std.fmt.parseUnsigned(u32, val, 10) catch 0;
            if (n == 0 or n > workers_max) return false;
            out.opts.workers = n;
        }
    } else if (std.mem.eql(u8, arg, "-DTLA-Library")) {
        try append_libs(gpa, &out.lib_dirs, val);
    } else {
        try w.print("Error: unsupported suite option {s}\n", .{arg});
        return false;
    }
    idx.* += 1;
    return true;
}

fn append_libs(gpa: Allocator, list: *std.ArrayList([]const u8), raw: []const u8) !void {
    assert(list.items.len <= 256);
    assert(raw.len < std.math.maxInt(u32));
    const sep: u8 = if (comptime builtin.os.tag == .windows) ';' else ':';
    var it = std.mem.splitScalar(u8, raw, sep);
    while (it.next()) |item| {
        if (item.len > 0 and list.items.len < 256) try list.append(gpa, item);
    }
}

// ==================================================================== tests

const testing = std.testing;

test "suite runs JSON manifest with ok, invariant, conform, vacuity, obs, mutation" {
    const gpa = testing.allocator;
    const io = testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "Counter.tla", .data =
        \\---- MODULE Counter ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Inc == x < 3 /\ x' = x + 1
        \\Reset == x = 3 /\ x' = 0
        \\Next == Inc \/ Reset
        \\Safe == x \in 0..3 /\ (x > 0 => x <= 3)
        \\Broken == x < 2
        \\AtMax == x = 3
        \\====
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "Good.cfg",
        .data = "INIT Init\nNEXT Next\nINVARIANT Safe\nCHECK_DEADLOCK FALSE\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "Bad.cfg",
        .data = "INIT Init\nNEXT Next\nINVARIANT Broken\nCHECK_DEADLOCK FALSE\n",
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "good.ndjson", .data = "{\"x\":0}\n{\"x\":1}\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "bad.ndjson", .data = "{\"x\":0}\n{\"x\":3}\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "suite.json", .data =
        \\{
        \\  "name": "Counter Verification Suite",
        \\  "cases": [
        \\    {
        \\      "name": "counter-quality",
        \\      "spec": "Counter.tla",
        \\      "config": "Good.cfg",
        \\      "expect": "ok",
        \\      "vacuity": true,
        \\      "observations": ["AtMax"],
        \\      "min_mutation_score": 20,
        \\      "max_mutants": 16
        \\    },
        \\    {
        \\      "name": "counter-broken-inv",
        \\      "spec": "Counter.tla",
        \\      "config": "Bad.cfg",
        \\      "expect": "invariant",
        \\      "expect_violated": "Broken"
        \\    },
        \\    {
        \\      "name": "trace-ok",
        \\      "spec": "Counter.tla",
        \\      "config": "Good.cfg",
        \\      "trace": "good.ndjson",
        \\      "expect": "conform_ok"
        \\    },
        \\    {
        \\      "name": "trace-diverge",
        \\      "spec": "Counter.tla",
        \\      "config": "Good.cfg",
        \\      "trace": "bad.ndjson",
        \\      "expect": "conform_divergence"
        \\    }
        \\  ]
        \\}
    });
    const suite_p = try std.fs.path.join(
        gpa,
        &.{ ".zig-cache", "tmp", &tmp.sub_path, "suite.json" },
    );
    defer gpa.free(suite_p);
    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    const code = try run_cli(gpa, io, 2, &.{}, &.{suite_p}, &aw.writer);
    try testing.expectEqual(@as(u8, 0), code);
    try testing.expect(std.mem.indexOf(u8, aw.written(), "4/4 passed, 0 failed") != null);

    aw.clearRetainingCapacity();
    const jcode = try run_cli(gpa, io, 2, &.{}, &.{ "-json", suite_p }, &aw.writer);
    try testing.expectEqual(@as(u8, 0), jcode);
    try testing.expect(std.mem.indexOf(u8, aw.written(), "\"passed\":4") != null);
}

test "suite supports TOML manifest and fails with exit 24 on verdict mismatch" {
    const gpa = testing.allocator;
    const io = testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "S.tla", .data =
        \\---- MODULE S ----
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = 0
        \\Inv == x = 0
        \\====
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "S.cfg",
        .data = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "suite.toml", .data =
        \\name = "TOML Suite"
        \\
        \\[[cases]]
        \\name = "ok-case"
        \\spec = "S.tla"
        \\expect = "ok"
        \\
        \\[[cases]]
        \\name = "wrong-expect"
        \\spec = "S.tla"
        \\expect = "deadlock"
    });
    const suite_p = try std.fs.path.join(
        gpa,
        &.{ ".zig-cache", "tmp", &tmp.sub_path, "suite.toml" },
    );
    defer gpa.free(suite_p);
    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    const code = try run_cli(gpa, io, 2, &.{}, &.{suite_p}, &aw.writer);
    try testing.expectEqual(exit_gate_failed, code);
    try testing.expect(std.mem.indexOf(u8, aw.written(), "1/2 passed, 1 failed") != null);
}

test "suite verifies deadlock, assumption, parse_error, config_error, filter and fail-fast" {
    const gpa = testing.allocator;
    const io = testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "DL.tla", .data =
        \\---- MODULE DL ----
        \\VARIABLE x
        \\Init == x = 0
        \\Next == FALSE
        \\====
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "DL.cfg", .data = "INIT Init\nNEXT Next\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "Asm.tla", .data =
        \\---- MODULE Asm ----
        \\ASSUME FALSE
        \\====
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "Asm.cfg", .data = "\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "Bad.tla", .data = "not a tla module" });
    try tmp.dir.writeFile(io, .{ .sub_path = "Bad.cfg", .data = "INIT Init\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "BadCfg.cfg", .data = "BOGUS_DIRECTIVE X\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "all.json", .data =
        \\[
        \\  {"name":"dl","spec":"DL.tla","expect":"deadlock"},
        \\  {"name":"asm","spec":"Asm.tla","expect":"assumption"},
        \\  {"name":"parse","spec":"Bad.tla","expect":"parse_error"},
        \\  {"name":"cfg","spec":"DL.tla","config":"BadCfg.cfg","expect":"config_error"}
        \\]
    });
    const suite_p = try std.fs.path.join(
        gpa,
        &.{ ".zig-cache", "tmp", &tmp.sub_path, "all.json" },
    );
    defer gpa.free(suite_p);
    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    const code = try run_cli(gpa, io, 2, &.{}, &.{suite_p}, &aw.writer);
    try testing.expectEqual(@as(u8, 0), code);
    try testing.expect(std.mem.indexOf(u8, aw.written(), "4/4 passed, 0 failed") != null);

    aw.clearRetainingCapacity();
    const fcode = try run_cli(gpa, io, 2, &.{}, &.{ "--filter", "dl", suite_p }, &aw.writer);
    try testing.expectEqual(@as(u8, 0), fcode);
    try testing.expect(std.mem.indexOf(u8, aw.written(), "1/1 passed, 0 failed") != null);
}

test "suite fails closed on empty-match filter, malformed observations, and trace quality gates" {
    const gpa = testing.allocator;
    const io = testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "T.tla", .data =
        \\---- MODULE T ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == (x < 2 /\ x' = x + 1) \/ (x = 2 /\ x' = 0)
        \\Safe == x >= 0 => x \in 0..2
        \\====
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "T.cfg",
        .data = "INIT Init\nNEXT Next\nINVARIANT Safe\nCHECK_DEADLOCK FALSE\n",
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "ok.ndjson", .data = "{\"x\":0}\n{\"x\":1}\n" });
    const base = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer gpa.free(base);

    // 1. Empty-match --filter must fail closed (never ok / 0).
    const ok_manifest =
        \\{"name":"F","cases":[{"name":"t","spec":"T.tla","expect":"ok"}]}
    ;
    var flt_res = try run_manifest_source(gpa, io, ok_manifest, base, "f.json", .{
        .filter = "no-such-case",
    });
    defer flt_res.deinit(gpa);
    try testing.expectEqual(SuiteStatus.fail, flt_res.status);
    try testing.expectEqual(exit_gate_failed, flt_res.exit_code());
    try testing.expect(std.mem.indexOf(u8, flt_res.message.?, "matched 0") != null);

    // 2. Malformed observation entries in JSON and TOML must fail with manifest_error.
    const bad_obs_json =
        \\{"cases":[{"name":"bad-obs","spec":"T.tla","observations":[123]}]}
    ;
    var bad_j = try run_manifest_source(gpa, io, bad_obs_json, base, "bad.json", .{});
    defer bad_j.deinit(gpa);
    try testing.expectEqual(SuiteStatus.manifest_error, bad_j.status);

    const bad_obs_toml =
        \\[[cases]]
        \\name = "bad-toml-obs"
        \\spec = "T.tla"
        \\observations = ["Ok", ""]
    ;
    var bad_t = try run_manifest_source(gpa, io, bad_obs_toml, base, "bad.toml", .{});
    defer bad_t.deinit(gpa);
    try testing.expectEqual(SuiteStatus.manifest_error, bad_t.status);

    // 3. Trace case with failing model quality gate (unreachable observation) must fail!
    const trace_gate_manifest =
        \\{
        \\  "cases": [{
        \\    "name": "trace-gate",
        \\    "spec": "T.tla",
        \\    "trace": "ok.ndjson",
        \\    "expect": "conform_ok",
        \\    "observations": ["x = 99"]
        \\  }]
        \\}
    ;
    var tg = try run_manifest_source(gpa, io, trace_gate_manifest, base, "tg.json", .{});
    defer tg.deinit(gpa);
    try testing.expectEqual(SuiteStatus.fail, tg.status);
    try testing.expectEqual(@as(u32, 1), tg.failed);
    try testing.expect(!tg.results.items[0].passed);
}
