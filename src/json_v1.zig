//! Canonical versioned JSON serializer (`schema_version = 1`) shared by Zig, C ABI v1, and WASM.
//!
//! Emits complete structured outcomes (full counterexample traces, loop targets, diagnostics,
//! trace diffs, matched prefixes, coverage, and lossless 64-bit decimal counter strings for JS).

const std = @import("std");
const assert = std.debug.assert;
const api = @import("api.zig");
const api_meta = @import("api_meta.zig");
const api_observe = @import("api_observe.zig");

const Allocator = std.mem.Allocator;

pub const schema_version: u32 = 1;

const RawJson = struct {
    bytes: []const u8,

    pub fn jsonStringify(self: RawJson, jw: anytype) !void {
        assert(self.bytes.len >= 2);
        try jw.beginWriteRaw();
        try jw.writer.writeAll(self.bytes);
        jw.endWriteRaw();
    }
};

const DiagJson = struct {
    code: []const u8,
    module: ?[]const u8,
    line: u32,
    column: u32,
    message: []const u8,
};

const ExactCountersJson = struct {
    generated: []const u8,
    distinct: []const u8,
    init_generated: []const u8,
    init_distinct: []const u8,
};

const CheckPayloadJson = struct {
    schema_version: u32,
    kind: []const u8,
    status: []const u8,
    exit_code: u8,
    used_bitpack: bool,
    generated: u64,
    distinct: u64,
    init_generated: u64,
    init_distinct: u64,
    counters_exact: ExactCountersJson,
    depth: u32,
    loop_to: ?i64,
    violated_name: ?[]const u8,
    message: ?[]const u8,
    trace_text: ?[]const u8,
    trace_itf: ?RawJson,
    diagnostic: ?DiagJson,
};

const MetadataPayloadJson = struct {
    schema_version: u32,
    kind: []const u8,
    status: []const u8,
    exit_code: u8,
    module: []const u8,
    variables: []const []u8,
    actions: []const []u8,
    constants: []const []u8,
    invariants: []const []u8,
    properties: []const []u8,
    has_next: bool,
    check_deadlock: bool,
};

const DiagPayloadJson = struct {
    schema_version: u32,
    kind: []const u8,
    status: []const u8,
    exit_code: u8,
    message: []const u8,
    diagnostic: DiagJson,
};

const ObservePayloadJson = struct {
    schema_version: u32,
    kind: []const u8,
    status: []const u8,
    exit_code: u8,
    ambiguous: bool,
    base_schema: []const []u8,
    loggable_fields: []const []u8,
    candidate_fields: []const []u8,
    masquerading_traces: []const api_observe.MasqueradeWitness,
    minimal_field_sets: []const []const []u8,
    recommended_schemas: []const []const []u8,
    message: ?[]const u8,
};

const StepPayloadJson = struct {
    schema_version: u32,
    kind: []const u8,
    status: []const u8,
    exit_code: u8,
    step: u32,
    candidates: u32,
    hidden_steps_used: u32,
    stutter_count: u32,
    diverged_line: u32,
    message: ?[]const u8,
    violated_invariant: ?[]const u8,
    matched_prefix: ?[]const u8,
    diffs: []const api.VarDiff,
    candidate_actions: []const []u8,
};

const TracePayloadJson = struct {
    schema_version: u32,
    kind: []const u8,
    status: []const u8,
    exit_code: u8,
    lines_processed: u32,
    states_matched: u32,
    hidden_steps_used: u32,
    stutter_count: u32,
    diverged_line: u32,
    message: ?[]const u8,
    violated_invariant: ?[]const u8,
    matched_prefix: ?[]const u8,
    diffs: []const api.VarDiff,
    candidate_actions: []const []u8,
    covered_actions: []const []u8,
    missing_actions: []const []u8,
    covered_fields: []const []u8,
    missing_fields: []const []u8,
    diagnostic: ?DiagJson,
};

fn fmt_u64(buf: *[24]u8, n: u64) []const u8 {
    assert(buf.len >= 20);
    const slice = std.fmt.bufPrint(buf, "{d}", .{n}) catch unreachable;
    assert(slice.len >= 1);
    assert(slice.len <= 20);
    return slice;
}

fn diag_view(d_opt: ?api.Diagnostic) ?DiagJson {
    assert(schema_version == 1);
    const d = d_opt orelse return null;
    assert(d.code.len > 0);
    return .{
        .code = d.code,
        .module = d.module,
        .line = d.line,
        .column = d.column,
        .message = d.message,
    };
}

/// Serializes an `api.CheckResult` into canonical v1 JSON owned by `gpa`.
pub fn format_check_json(gpa: Allocator, res: *const api.CheckResult) error{OutOfMemory}![]u8 {
    assert((res.exit_code == 0) == (res.status == .ok));
    assert(res.distinct <= res.generated or res.generated == 0);
    var b_gen: [24]u8 = undefined;
    var b_dis: [24]u8 = undefined;
    var b_igen: [24]u8 = undefined;
    var b_idis: [24]u8 = undefined;
    const itf_bytes = try api_meta.encode_check_itf(
        gpa,
        res.trace_text,
        res.status.label(),
        res.violated_name,
        res.loop_to,
    );
    defer if (itf_bytes) |b| gpa.free(b);
    const payload: CheckPayloadJson = .{
        .schema_version = schema_version,
        .kind = "check",
        .status = res.status.label(),
        .exit_code = res.exit_code,
        .used_bitpack = res.used_bitpack,
        .generated = res.generated,
        .distinct = res.distinct,
        .init_generated = res.init_generated,
        .init_distinct = res.init_distinct,
        .counters_exact = .{
            .generated = fmt_u64(&b_gen, res.generated),
            .distinct = fmt_u64(&b_dis, res.distinct),
            .init_generated = fmt_u64(&b_igen, res.init_generated),
            .init_distinct = fmt_u64(&b_idis, res.init_distinct),
        },
        .depth = res.depth,
        .loop_to = res.loop_to,
        .violated_name = res.violated_name,
        .message = res.message,
        .trace_text = res.trace_text,
        .trace_itf = if (itf_bytes) |b| .{ .bytes = b } else null,
        .diagnostic = diag_view(res.diagnostic),
    };
    return std.json.Stringify.valueAlloc(gpa, payload, .{});
}

/// Serializes an `api.ModelMetadata` into canonical v1 JSON owned by `gpa`.
pub fn format_metadata_json(
    gpa: Allocator,
    meta: *const api.ModelMetadata,
) error{OutOfMemory}![]u8 {
    assert(meta.module.len > 0);
    assert(meta.variables.len <= std.math.maxInt(u32));
    const payload: MetadataPayloadJson = .{
        .schema_version = schema_version,
        .kind = "metadata",
        .status = "ok",
        .exit_code = 0,
        .module = meta.module,
        .variables = meta.variables,
        .actions = meta.actions,
        .constants = meta.constants,
        .invariants = meta.invariants,
        .properties = meta.properties,
        .has_next = meta.has_next,
        .check_deadlock = meta.check_deadlock,
    };
    return std.json.Stringify.valueAlloc(gpa, payload, .{});
}

/// Serializes an `api.TraceResult` into canonical v1 JSON owned by `gpa`.
pub fn format_trace_json(gpa: Allocator, res: *const api.TraceResult) error{OutOfMemory}![]u8 {
    assert((res.exit_code == 0) == (res.status == .ok));
    assert(res.states_matched <= res.lines_processed or res.lines_processed == 0);
    const payload: TracePayloadJson = .{
        .schema_version = schema_version,
        .kind = "trace",
        .status = res.status.label(),
        .exit_code = res.exit_code,
        .lines_processed = res.lines_processed,
        .states_matched = res.states_matched,
        .hidden_steps_used = res.hidden_steps_used,
        .stutter_count = res.stutter_count,
        .diverged_line = res.diverged_line,
        .message = res.message,
        .violated_invariant = res.violated_invariant,
        .matched_prefix = res.matched_prefix,
        .diffs = res.diffs,
        .candidate_actions = res.candidate_actions,
        .covered_actions = res.covered_actions,
        .missing_actions = res.missing_actions,
        .covered_fields = res.covered_fields,
        .missing_fields = res.missing_fields,
        .diagnostic = diag_view(res.diagnostic),
    };
    return std.json.Stringify.valueAlloc(gpa, payload, .{});
}

/// Serializes an incremental `api.StepResult` into canonical v1 JSON owned by `gpa`.
pub fn format_step_json(gpa: Allocator, res: *const api.StepResult) error{OutOfMemory}![]u8 {
    assert((res.exit_code == 0) == (res.status == .ok));
    assert((res.failure == null) == (res.status == .ok));
    const fail = res.failure;
    const payload: StepPayloadJson = .{
        .schema_version = schema_version,
        .kind = "step",
        .status = res.status.label(),
        .exit_code = res.exit_code,
        .step = res.step,
        .candidates = res.candidates,
        .hidden_steps_used = res.hidden_steps_used,
        .stutter_count = res.stutter_count,
        .diverged_line = if (fail) |f| f.diverged_line else 0,
        .message = if (fail) |f| f.message else null,
        .violated_invariant = if (fail) |f| f.violated_invariant else null,
        .matched_prefix = if (fail) |f| f.matched_prefix else null,
        .diffs = if (fail) |f| f.diffs else &.{},
        .candidate_actions = if (fail) |f| f.candidate_actions else &.{},
    };
    return std.json.Stringify.valueAlloc(gpa, payload, .{});
}

/// Serializes an `api.ObserveResult` into canonical v1 JSON owned by `gpa`.
pub fn format_observe_json(
    gpa: Allocator,
    res: *const api_observe.ObserveResult,
) error{OutOfMemory}![]u8 {
    assert((res.exit_code == 0) == (res.status == .sufficient));
    assert(!res.ambiguous or res.masquerading.len > 0);
    const payload: ObservePayloadJson = .{
        .schema_version = schema_version,
        .kind = "observe",
        .status = res.status.label(),
        .exit_code = res.exit_code,
        .ambiguous = res.ambiguous,
        .base_schema = res.base_schema,
        .loggable_fields = res.loggable_fields,
        .candidate_fields = res.candidate_fields,
        .masquerading_traces = res.masquerading,
        .minimal_field_sets = res.minimal_field_sets,
        .recommended_schemas = res.recommended_schemas,
        .message = res.message,
    };
    return std.json.Stringify.valueAlloc(gpa, payload, .{});
}

/// Serializes a preparation `api.Diagnostic` into canonical v1 JSON owned by `gpa`.
pub fn format_diagnostic_json(
    gpa: Allocator,
    diag: *const api.Diagnostic,
) error{OutOfMemory}![]u8 {
    assert(diag.status != .ok);
    assert(diag.exit_code != 0);
    const payload: DiagPayloadJson = .{
        .schema_version = schema_version,
        .kind = "prepare",
        .status = diag.status.label(),
        .exit_code = diag.exit_code,
        .message = diag.message,
        .diagnostic = diag_view(diag.*).?,
    };
    return std.json.Stringify.valueAlloc(gpa, payload, .{});
}

const testing = std.testing;

test "json_v1: serializes check counterexample trace and trace diffs losslessly" {
    const gpa = testing.allocator;
    const tla =
        \\---- MODULE JSpec ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x < 3 /\ x' = x + 1
        \\Small == x < 2
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Small\n";
    const ws: api.Workspace = .{ .root = .{ .name = "JSpec", .bytes = tla }, .config = cfg };
    var chk = try api.check(gpa, ws, .{});
    defer chk.deinit();
    const chk_json = try format_check_json(gpa, &chk);
    defer gpa.free(chk_json);
    try testing.expect(std.mem.indexOf(u8, chk_json, "\"schema_version\":1") != null);
    try testing.expect(std.mem.indexOf(u8, chk_json, "\"status\":\"invariant\"") != null);
    try testing.expect(std.mem.indexOf(u8, chk_json, "\"violated_name\":\"Small\"") != null);
    try testing.expect(std.mem.indexOf(u8, chk_json, "\"trace_text\":\"State 1:") != null);
    try testing.expect(std.mem.indexOf(u8, chk_json, "\"trace_itf\":{\"#meta\":") != null);

    const meta_res = try api.metadata(gpa, ws);
    switch (meta_res) {
        .ready => |m_in| {
            var meta = m_in;
            defer meta.deinit();
            const meta_json = try format_metadata_json(gpa, &meta);
            defer gpa.free(meta_json);
            try testing.expect(std.mem.indexOf(u8, meta_json, "\"kind\":\"metadata\"") != null);
            try testing.expect(std.mem.indexOf(u8, meta_json, "\"module\":\"JSpec\"") != null);
            try testing.expect(std.mem.indexOf(u8, meta_json, "\"variables\":[\"x\"]") != null);
        },
        .rejected => |d_in| {
            var d = d_in;
            d.deinit();
            return error.TestUnexpectedResult;
        },
    }

    var tr = try api.validateTrace(gpa, ws, "{\"x\":0}\n{\"x\":9}\n", .{});
    defer tr.deinit();
    const tr_json = try format_trace_json(gpa, &tr);
    defer gpa.free(tr_json);
    try testing.expect(std.mem.indexOf(u8, tr_json, "\"schema_version\":1") != null);
    try testing.expect(std.mem.indexOf(u8, tr_json, "\"status\":\"diverged\"") != null);
    try testing.expect(std.mem.indexOf(u8, tr_json, "\"diverged_line\":2") != null);
    try testing.expect(std.mem.indexOf(u8, tr_json, "\"diffs\":[{") != null);
}
