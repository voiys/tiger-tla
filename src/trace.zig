//! First-class TLA+ trace validator (Issue #11).
//!
//! Validates NDJSON execution traces against a TLA+ specification and `.cfg`
//! configuration from in-memory buffers (suitable for CLI, C ABI, and WASM
//! `wasm32-freestanding` with zero host imports).
//!
//! Features:
//!   - Iterative zero-recursion NDJSON parser with 1-based line diagnostics.
//!   - Typed JSON <-> TLA+ value matching supporting primitives, sequences,
//!     records, functions, `"..."` partial objects, `{"$set": [...]}`,
//!     `{"$model": "..."}`, `{"$fcn": [[k,v], ...]}`, and `{"$type": ...}`.
//!   - Partial state observations (unobserved spec variables left unconstrained).
//!   - Optional `"action"` and `"args"` (array or object) hints per line.
//!   - Bounded `max_hidden_steps` BFS bridging between consecutive logged lines.
//!   - Spec `INVARIANT` checking along the matched trace (including hidden steps).
//!   - Coverage gates (`require_all_actions`, `require_all_fields`, `max_stutters`).
//!   - Human-readable diff report (`format_text`) and structured JSON (`format_json`).

const std = @import("std");
const assert = std.debug.assert;
const types = @import("types.zig");
const intern = @import("intern.zig");
const ast = @import("ast.zig");
const parser = @import("parser.zig");
const cfg_parser = @import("cfg_parser.zig");
const module_loader = @import("module_loader.zig");
const value = @import("value.zig");
const eval = @import("eval.zig");
const json_doc = @import("json_doc.zig");

const Allocator = std.mem.Allocator;
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const ModelEnv = eval.ModelEnv;
const JsonKind = json_doc.JsonKind;
const JsonNode = json_doc.JsonNode;
const JsonDoc = json_doc.JsonDoc;
const StrId = intern.StrId;
const invalid = intern.invalid_id;
const none_u32: u32 = std.math.maxInt(u32);

pub const Error = error{OutOfMemory};

pub const exit_ok: u8 = 0;
pub const exit_invariant: u8 = types.CheckStatus.invariant.exit_code();
pub const exit_diverged: u8 = 20;
pub const exit_parse_error: u8 = 21;
pub const exit_coverage_failed: u8 = 23;
pub const exit_spec_error: u8 = types.CheckStatus.parse_error.exit_code();
pub const exit_cfg_error: u8 = types.CheckStatus.config_error.exit_code();
pub const exit_runtime_error: u8 = types.CheckStatus.runtime_error.exit_code();

const act_init: i32 = -1;
const act_stutter: i32 = -2;
const json_depth_max: u32 = 128;
const json_nodes_max: u32 = 1 << 22;
const prefix_states_cap: usize = 512;

comptime {
    assert(exit_ok == 0);
    assert(exit_invariant == 12);
    assert(exit_diverged == 20);
    assert(exit_parse_error == 21);
    assert(exit_coverage_failed == 23);
    assert(exit_spec_error == 150);
    assert(exit_cfg_error == 151);
    assert(exit_runtime_error == 255);
}

// ==================================================================== Public API

pub const TraceOptions = struct {
    max_hidden_steps: u32 = 0,
    require_all_actions: bool = false,
    require_all_fields: bool = false,
    max_stutters: ?u32 = null,
    check_invariants: bool = true,
    json_output: bool = false,
    diff_trace: bool = true,
    state_limit: u32 = 100_000,
    hidden_state_limit: u32 = 100_000,
    check_constraints: bool = true,
    cancel_flag: ?*const std.atomic.Value(bool) = null,
};

pub const TraceStatus = enum(u8) {
    ok,
    diverged,
    coverage_failed,
    parse_error,
    spec_error,
    runtime_error,

    pub fn exit_code(self: TraceStatus) u8 {
        const code: u8 = switch (self) {
            .ok => exit_ok,
            .diverged => exit_diverged,
            .coverage_failed => exit_coverage_failed,
            .parse_error => exit_parse_error,
            .spec_error => exit_spec_error,
            .runtime_error => exit_runtime_error,
        };
        assert((code == 0) == (self == .ok));
        assert(code == 0 or code >= 12);
        return code;
    }

    pub fn label(self: TraceStatus) []const u8 {
        const name: []const u8 = switch (self) {
            .ok => "ok",
            .diverged => "diverged",
            .coverage_failed => "coverage_failed",
            .parse_error => "parse_error",
            .spec_error => "spec_error",
            .runtime_error => "runtime_error",
        };
        assert(name.len > 0);
        assert(name.len <= 20);
        return name;
    }
};

pub const VarDiff = struct {
    variable: []const u8,
    expected: []const u8,
    observed: []const u8,
};

pub const TraceResult = struct {
    status: TraceStatus = .ok,
    exit_code: u8 = 0,
    lines_processed: u32 = 0,
    states_matched: u32 = 0,
    hidden_steps_used: u32 = 0,
    stutter_count: u32 = 0,
    diverged_line: u32 = 0,
    message: ?[]const u8 = null,
    violated_invariant: ?[]const u8 = null,
    matched_prefix: ?[]const u8 = null,
    diffs: []VarDiff = &.{},
    candidate_actions: [][]const u8 = &.{},
    covered_actions: [][]const u8 = &.{},
    missing_actions: [][]const u8 = &.{},
    covered_fields: [][]const u8 = &.{},
    missing_fields: [][]const u8 = &.{},
    cancelled: bool = false,

    pub fn deinit(self: *TraceResult, gpa: Allocator) void {
        assert(self.states_matched <= self.lines_processed or self.lines_processed == 0);
        assert((self.exit_code == 0) == (self.status == .ok));
        if (self.message) |s| gpa.free(s);
        if (self.violated_invariant) |s| gpa.free(s);
        if (self.matched_prefix) |s| gpa.free(s);
        for (self.diffs) |d| {
            gpa.free(d.variable);
            gpa.free(d.expected);
            gpa.free(d.observed);
        }
        if (self.diffs.len > 0) gpa.free(self.diffs);
        free_str_slice(gpa, self.candidate_actions);
        free_str_slice(gpa, self.covered_actions);
        free_str_slice(gpa, self.missing_actions);
        free_str_slice(gpa, self.covered_fields);
        free_str_slice(gpa, self.missing_fields);
        self.* = .{};
    }
};

fn free_str_slice(gpa: Allocator, list: [][]const u8) void {
    assert(list.len <= std.math.maxInt(u32));
    for (list) |s| gpa.free(s);
    if (list.len > 0) gpa.free(list);
    assert(list.len <= std.math.maxInt(u32));
}

/// Validates an NDJSON trace buffer against an in-memory TLA+ spec and `.cfg`.
/// Never returns an error; setup, parse, divergence, coverage, and OOM failures
/// are returned in `TraceResult` with TLC/trace-compatible exit codes.
pub fn validate_ndjson(
    gpa: Allocator,
    io: std.Io,
    tla_buf: []const u8,
    cfg_buf: ?[]const u8,
    ndjson_buf: []const u8,
    opts: TraceOptions,
) TraceResult {
    assert(opts.state_limit >= 1);
    assert(opts.hidden_state_limit >= 1);
    return validate_ndjson_inner(gpa, io, tla_buf, cfg_buf, ndjson_buf, opts) catch
        oom_result(gpa);
}

/// Validates an NDJSON trace buffer against an already-initialized `ModelEnv`.
pub fn validate_model_ndjson(
    gpa: Allocator,
    env: *ModelEnv,
    ndjson_buf: []const u8,
    opts: TraceOptions,
) Error!TraceResult {
    assert(env.frozen);
    assert(opts.state_limit >= 1);
    var doc: JsonDoc = .{};
    defer doc.deinit(gpa);
    var eng = Engine.init(gpa, env, &doc, opts);
    defer eng.deinit();
    const res = try eng.run(ndjson_buf);
    if (env.drivers.items.len == 0) env.reset_scratch();
    return res;
}

pub const SessionState = enum(u8) {
    ready,
    active,
    failed,
    finished,
};

pub const StepInfo = struct {
    step: u32,
    candidates: u32,
    hidden_steps_used: u32,
    stutter_count: u32,
};

pub const StepOutcome = union(enum) {
    ok: StepInfo,
    failed: TraceResult,
};

/// Incremental online trace-validation session over an already-frozen `ModelEnv`.
/// Heap-allocated so internal `JsonDoc` pointers stay pinned across pushes and resets.
pub const Session = struct {
    gpa: Allocator,
    doc: JsonDoc = .{},
    eng: Engine,
    state: SessionState = .ready,

    pub fn create(gpa: Allocator, env: *ModelEnv, opts: TraceOptions) Error!*Session {
        assert(env.frozen);
        assert(opts.state_limit >= 1);
        const s = try gpa.create(Session);
        errdefer gpa.destroy(s);
        s.* = .{
            .gpa = gpa,
            .doc = .{},
            .eng = undefined,
            .state = .ready,
        };
        s.eng = Engine.init(gpa, env, &s.doc, opts);
        errdefer s.eng.deinit();
        try s.eng.field_seen.appendNTimes(gpa, false, s.eng.n);
        try s.eng.field_omitted.appendNTimes(gpa, false, s.eng.n);
        assert(s.eng.field_seen.items.len == s.eng.n);
        assert(s.eng.field_omitted.items.len == s.eng.n);
        return s;
    }

    pub fn destroy(self: *Session) void {
        assert(self.eng.field_seen.items.len == self.eng.n);
        assert(self.eng.rows.items.len == self.eng.nodes.items.len * self.eng.n);
        const gpa = self.gpa;
        self.eng.deinit();
        self.doc.deinit(gpa);
        gpa.destroy(self);
    }

    /// Infallibly clears all session state (retaining buffer capacities) for the next execution.
    pub fn reset(self: *Session) void {
        assert(self.eng.field_seen.items.len == self.eng.n);
        self.doc.clear_retaining_capacity();
        self.eng.reset_retaining_capacity();
        self.state = .ready;
        assert(self.eng.obs.items.len == 0 and self.eng.frontier.items.len == 0);
    }

    /// Pushes one JSON observation object and advances the consistent candidate frontier.
    /// Once a push fails (diverged, invariant, parse error, cancelled, or OOM), the session stays
    /// in `.failed` until `reset()`.
    pub fn push(self: *Session, obs_json: []const u8) Error!StepOutcome {
        assert(self.eng.field_seen.items.len == self.eng.n);
        if (try self.check_push_preconditions(obs_json)) |err_res| {
            return .{ .failed = err_res };
        }
        errdefer self.state = .failed;
        const step_no: u32 = @intCast(self.eng.obs.items.len + 1);
        if (try self.ingest_single_obs(obs_json, step_no)) |err_res| {
            self.state = .failed;
            return .{ .failed = err_res };
        }
        const oi: u32 = step_no - 1;
        assert(self.eng.obs.items.len == step_no);
        if (oi == 0) {
            if (try self.eng.check_assumes()) |err_res| {
                self.state = .failed;
                return .{ .failed = err_res };
            }
            if (try self.eng.load_initial()) |err_res| {
                self.state = .failed;
                return .{ .failed = err_res };
            }
        }
        if (try self.eng.step_obs(oi)) |err_res| {
            self.state = .failed;
            return .{ .failed = err_res };
        }
        self.state = .active;
        const best = self.eng.pick_best_node(self.eng.frontier.items);
        const nd = self.eng.nodes.items[best];
        assert(self.eng.frontier.items.len > 0);
        return .{ .ok = .{
            .step = step_no,
            .candidates = @intCast(self.eng.frontier.items.len),
            .hidden_steps_used = nd.hidden_total,
            .stutter_count = nd.stutter_total,
        } };
    }

    fn check_push_preconditions(self: *Session, obs_json: []const u8) Error!?TraceResult {
        assert(self.eng.field_seen.items.len == self.eng.n);
        if (self.state == .failed) {
            return try make_error(
                self.gpa,
                .runtime_error,
                exit_runtime_error,
                0,
                "Trace session is in a terminal failed state; call reset() first.",
                .{},
            );
        }
        if (self.state == .finished) {
            return try make_error(
                self.gpa,
                .runtime_error,
                exit_runtime_error,
                0,
                "Trace session has already finished; call reset() first.",
                .{},
            );
        }
        if (self.eng.is_cancelled()) {
            self.state = .failed;
            return try self.eng.make_cancelled(@intCast(self.eng.obs.items.len));
        }
        const trimmed = std.mem.trim(u8, obs_json, " \t\r\n");
        const step_no: u32 = @intCast(self.eng.obs.items.len + 1);
        assert(step_no >= 1);
        if (trimmed.len == 0) {
            self.state = .failed;
            var r = try make_error(
                self.gpa,
                .parse_error,
                exit_parse_error,
                step_no,
                "Empty observation passed to session push at step {d}.",
                .{step_no},
            );
            r.lines_processed = @intCast(self.eng.obs.items.len);
            return r;
        }
        return null;
    }

    fn ingest_single_obs(self: *Session, obs_json: []const u8, step_no: u32) Error!?TraceResult {
        assert(step_no == self.eng.obs.items.len + 1);
        assert(obs_json.len > 0);
        self.doc.clear_retaining_capacity();
        self.doc.src = obs_json;
        var jp: JsonParser = .{
            .gpa = self.gpa,
            .doc = &self.doc,
            .src = obs_json,
            .pos = 0,
            .end = obs_json.len,
            .line = step_no,
        };
        defer jp.deinit();
        const root = jp.parse_line_value(0, obs_json.len, step_no) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            var r = try make_error(
                self.gpa,
                .parse_error,
                exit_parse_error,
                step_no,
                "NDJSON parse error at step {d}: {s}",
                .{ step_no, jp.err_msg },
            );
            r.lines_processed = @intCast(self.eng.obs.items.len);
            return r;
        };
        return self.eng.ingest_obs(root, step_no);
    }

    /// Finalizes the session, evaluating coverage gates (`require_all_actions`,
    /// `require_all_fields`, `max_stutters`). Rejects empty, failed, or already-finished sessions.
    pub fn finish(self: *Session) Error!TraceResult {
        assert(self.eng.field_seen.items.len == self.eng.n);
        switch (self.state) {
            .ready => {
                self.state = .failed;
                return make_error(
                    self.gpa,
                    .parse_error,
                    exit_parse_error,
                    0,
                    "Trace session finished with zero observations.",
                    .{},
                );
            },
            .failed => return make_error(
                self.gpa,
                .runtime_error,
                exit_runtime_error,
                0,
                "Cannot finish a failed trace session; call reset() first.",
                .{},
            ),
            .finished => return make_error(
                self.gpa,
                .runtime_error,
                exit_runtime_error,
                0,
                "Trace session has already finished; call reset() first.",
                .{},
            ),
            .active => {},
        }
        errdefer self.state = .failed;
        assert(self.eng.frontier.items.len > 0);
        const res = try self.eng.finish_ok();
        self.state = .finished;
        return res;
    }
};

pub fn format_result(gpa: Allocator, res: *const TraceResult, opts: TraceOptions) Error![]u8 {
    assert((res.exit_code == 0) == (res.status == .ok));
    assert(res.states_matched <= res.lines_processed or res.lines_processed == 0);
    if (opts.json_output) return format_json(gpa, res);
    return format_text(gpa, res);
}

pub fn format_json(gpa: Allocator, res: *const TraceResult) Error![]u8 {
    assert((res.exit_code == 0) == (res.status == .ok));
    assert(res.states_matched <= res.lines_processed or res.lines_processed == 0);
    return std.json.Stringify.valueAlloc(gpa, .{
        .status = res.status.label(),
        .exit_code = res.exit_code,
        .lines_processed = res.lines_processed,
        .states_matched = res.states_matched,
        .hidden_steps_used = res.hidden_steps_used,
        .stutter_count = res.stutter_count,
        .diverged_line = res.diverged_line,
        .message = res.message,
        .violated_invariant = res.violated_invariant,
        .diffs = res.diffs,
        .candidate_actions = res.candidate_actions,
        .covered_actions = res.covered_actions,
        .missing_actions = res.missing_actions,
        .covered_fields = res.covered_fields,
        .missing_fields = res.missing_fields,
        .matched_prefix = res.matched_prefix,
    }, .{});
}

pub fn format_text(gpa: Allocator, res: *const TraceResult) Error![]u8 {
    assert((res.exit_code == 0) == (res.status == .ok));
    assert(res.states_matched <= res.lines_processed or res.lines_processed == 0);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.print(gpa, "Trace validation: {s} (exit {d})\n", .{
        res.status.label(),
        res.exit_code,
    });
    try out.print(
        gpa,
        "Lines: {d}, matched: {d}, hidden steps: {d}, stutters: {d}\n",
        .{
            res.lines_processed,
            res.states_matched,
            res.hidden_steps_used,
            res.stutter_count,
        },
    );
    if (res.diverged_line > 0) {
        try out.print(gpa, "Diverged at line: {d}\n", .{res.diverged_line});
    }
    if (res.violated_invariant) |inv| {
        try out.print(gpa, "Violated invariant: {s}\n", .{inv});
    }
    if (res.message) |m| try out.print(gpa, "Message: {s}\n", .{m});
    try format_text_details(gpa, res, &out);
    return out.toOwnedSlice(gpa);
}

fn format_text_details(
    gpa: Allocator,
    res: *const TraceResult,
    out: *std.ArrayList(u8),
) Error!void {
    assert(out.items.len > 0);
    assert(res.diffs.len <= std.math.maxInt(u32));
    if (res.diffs.len > 0) {
        try out.appendSlice(gpa, "Variable diffs:\n");
        for (res.diffs) |d| {
            try out.print(gpa, "  - {s}: expected {s}, observed {s}\n", .{
                d.variable,
                d.expected,
                d.observed,
            });
        }
    }
    try append_csv_line(gpa, out, "Candidate actions", res.candidate_actions);
    try append_csv_line(gpa, out, "Covered actions", res.covered_actions);
    try append_csv_line(gpa, out, "Missing actions", res.missing_actions);
    try append_csv_line(gpa, out, "Covered fields", res.covered_fields);
    try append_csv_line(gpa, out, "Missing fields", res.missing_fields);
    if (res.matched_prefix) |p| {
        if (p.len > 0) try out.print(gpa, "Matched prefix:\n{s}", .{p});
    }
}

fn append_csv_line(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    heading: []const u8,
    items: []const []const u8,
) Error!void {
    assert(heading.len > 0);
    assert(items.len <= std.math.maxInt(u32));
    if (items.len == 0) return;
    try out.print(gpa, "{s}: ", .{heading});
    for (items, 0..) |s, k| {
        if (k > 0) try out.appendSlice(gpa, ", ");
        try out.appendSlice(gpa, s);
    }
    try out.append(gpa, '\n');
}

// ==================================================================== Model Setup

const TraceModel = struct {
    strings: intern.StringPool,
    store: ast.AstStore,
    cfg: ast.CfgSpec,
    env: eval.ModelEnv,
    root: ast.ModuleId,
    env_ready: bool,

    fn create(gpa: Allocator) Error!*TraceModel {
        const m = try gpa.create(TraceModel);
        errdefer gpa.destroy(m);
        try m.strings.init_in_place(gpa);
        ast.AstStore.init_in_place(&m.store);
        ast.CfgSpec.init_in_place(&m.cfg);
        m.root = invalid;
        m.env_ready = false;
        assert(m.store.nodes.items.len == 0);
        assert(!m.env_ready);
        return m;
    }

    fn destroy(self: *TraceModel, gpa: Allocator) void {
        assert(self.store.nodes.items.len == self.store.locs.items.len);
        if (self.env_ready) assert(self.env.store == &self.store);
        if (self.env_ready) self.env.deinit();
        self.cfg.deinit(gpa);
        self.store.deinit(gpa);
        self.strings.deinit(gpa);
        gpa.destroy(self);
    }
};

fn oom_result(gpa: Allocator) TraceResult {
    comptime assert(exit_runtime_error == 255);
    const msg = gpa.dupe(u8, "Out of memory.") catch null;
    assert(msg == null or msg.?.len > 0);
    return .{
        .status = .runtime_error,
        .exit_code = exit_runtime_error,
        .message = msg,
    };
}

fn make_error(
    gpa: Allocator,
    status: TraceStatus,
    code: u8,
    line: u32,
    comptime fmt: []const u8,
    args: anytype,
) Error!TraceResult {
    assert(status != .ok);
    assert(code != 0);
    return .{
        .status = status,
        .exit_code = code,
        .diverged_line = line,
        .message = try std.fmt.allocPrint(gpa, fmt, args),
    };
}

fn validate_ndjson_inner(
    gpa: Allocator,
    io: std.Io,
    tla_buf: []const u8,
    cfg_buf: ?[]const u8,
    ndjson_buf: []const u8,
    opts: TraceOptions,
) Error!TraceResult {
    assert(opts.state_limit >= 1);
    assert(opts.hidden_state_limit >= 1);
    if (tla_buf.len == 0) {
        return make_error(gpa, .spec_error, exit_spec_error, 0, "Empty TLA+ specification.", .{});
    }
    const cfg_src = cfg_buf orelse {
        return make_error(
            gpa,
            .spec_error,
            exit_cfg_error,
            0,
            "Missing configuration (.cfg) for trace validation.",
            .{},
        );
    };
    const m = try TraceModel.create(gpa);
    defer m.destroy(gpa);
    if (try load_spec_buffers(gpa, io, m, tla_buf, cfg_src)) |err_res| return err_res;
    return validate_model_ndjson(gpa, &m.env, ndjson_buf, opts);
}

fn load_spec_buffers(
    gpa: Allocator,
    io: std.Io,
    m: *TraceModel,
    tla_buf: []const u8,
    cfg_src: []const u8,
) Error!?TraceResult {
    assert(tla_buf.len > 0);
    assert(!m.env_ready);
    var diag: parser.Diagnostic = .{};
    var loaded: module_loader.Loaded = undefined;
    module_loader.load_source(
        gpa,
        io,
        &m.strings,
        &m.store,
        tla_buf,
        &loaded,
        &diag,
    ) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        return try make_error(
            gpa,
            .spec_error,
            exit_spec_error,
            0,
            "Could not parse TLA+ module: {s} at line {d}, column {d}.",
            .{ @errorName(err), diag.line, diag.column },
        );
    };
    m.root = loaded.root;
    loaded.deinit(gpa);
    cfg_parser.parse(gpa, &m.strings, cfg_src, &m.cfg) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        return try make_error(
            gpa,
            .spec_error,
            exit_cfg_error,
            0,
            "Could not parse configuration: {s}.",
            .{@errorName(err)},
        );
    };
    return init_trace_env(gpa, io, m);
}

fn init_trace_env(gpa: Allocator, io: std.Io, m: *TraceModel) Error!?TraceResult {
    assert(m.root != invalid);
    assert(!m.env_ready);
    var err_buf: std.ArrayList(u8) = .empty;
    defer err_buf.deinit(gpa);
    eval.ModelEnv.init_in_place_seeded(
        &m.env,
        gpa,
        &m.strings,
        &m.store,
        m.root,
        &m.cfg,
        &err_buf,
        io,
        null,
    ) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        const code: u8 = switch (err) {
            error.ParseFailed => exit_spec_error,
            error.ConfigFailed => exit_cfg_error,
            error.EvalFailed => exit_runtime_error,
            error.OutOfMemory => unreachable,
        };
        const st: TraceStatus = if (err == error.EvalFailed) .runtime_error else .spec_error;
        const msg = if (err_buf.items.len > 0) err_buf.items else @errorName(err);
        return try make_error(gpa, st, code, 0, "{s}", .{msg});
    };
    m.env_ready = true;
    return null;
}

// ==================================================================== Iterative NDJSON Parser

const JsonParseError = error{ OutOfMemory, InvalidJson };

const JsonFrame = struct {
    node_id: u32,
    is_obj: bool,
    scratch_base: u32,
};

const JsonParser = struct {
    gpa: Allocator,
    doc: *JsonDoc,
    src: []const u8,
    pos: usize,
    end: usize,
    line: u32,
    frames: std.ArrayList(JsonFrame) = .empty,
    scratch: std.ArrayList(u32) = .empty,
    err_msg: []const u8 = "invalid JSON syntax",

    fn deinit(self: *JsonParser) void {
        assert(self.pos <= self.end);
        assert(self.end <= self.src.len);
        self.frames.deinit(self.gpa);
        self.scratch.deinit(self.gpa);
    }

    fn fail(self: *JsonParser, msg: []const u8) JsonParseError {
        assert(msg.len > 0);
        assert(self.line >= 1);
        self.err_msg = msg;
        return error.InvalidJson;
    }

    fn skip_ws(self: *JsonParser) void {
        assert(self.pos <= self.end);
        while (self.pos < self.end) : (self.pos += 1) {
            switch (self.src[self.pos]) {
                ' ', '\t', '\r', '\n' => {},
                else => break,
            }
        }
        assert(self.pos <= self.end);
    }

    fn add_node(self: *JsonParser, nd: JsonNode) JsonParseError!u32 {
        assert(nd.start <= self.src.len);
        if (self.doc.nodes.items.len >= json_nodes_max) {
            return self.fail("JSON input exceeds node limit");
        }
        const id: u32 = @intCast(self.doc.nodes.items.len);
        try self.doc.nodes.append(self.gpa, nd);
        assert(id < self.doc.nodes.items.len);
        return id;
    }

    fn parse_line_value(
        self: *JsonParser,
        start: usize,
        end: usize,
        line: u32,
    ) JsonParseError!u32 {
        assert(start <= end and end <= self.src.len);
        assert(line >= 1);
        self.pos = start;
        self.end = end;
        self.line = line;
        self.frames.clearRetainingCapacity();
        self.scratch.clearRetainingCapacity();
        self.skip_ws();
        const root = try self.parse_value();
        self.skip_ws();
        if (self.pos != self.end) {
            return self.fail("unexpected trailing characters on NDJSON line");
        }
        return root;
    }

    fn parse_value(self: *JsonParser) JsonParseError!u32 {
        assert(self.frames.items.len == 0);
        assert(self.pos <= self.end);
        var root: u32 = none_u32;
        var expect_val = true;
        var guard: u64 = 0;
        while (true) : (guard += 1) {
            assert(guard < 1 << 32);
            self.skip_ws();
            if (expect_val) {
                const v = try self.start_value(&expect_val);
                if (v != none_u32) {
                    try self.attach_value(v, &root);
                    expect_val = false;
                }
            } else {
                if (self.frames.items.len == 0) break;
                try self.step_container(&expect_val, &root);
            }
        }
        assert(root != none_u32);
        return root;
    }

    fn attach_value(self: *JsonParser, v: u32, root: *u32) JsonParseError!void {
        assert(v < self.doc.nodes.items.len);
        assert(self.frames.items.len <= json_depth_max);
        if (self.frames.items.len == 0) {
            root.* = v;
        } else {
            try self.scratch.append(self.gpa, v);
        }
    }

    fn start_value(self: *JsonParser, expect_val: *bool) JsonParseError!u32 {
        assert(self.pos <= self.end);
        assert(self.line >= 1);
        if (self.pos >= self.end) return self.fail("unexpected end of JSON value");
        const ch = self.src[self.pos];
        if (ch == '[' or ch == '{') {
            return try self.open_container(ch == '{', expect_val);
        }
        if (ch == '"') return try self.parse_string();
        if (ch == 't') return try self.parse_lit("true", .bool, 1);
        if (ch == 'f') return try self.parse_lit("false", .bool, 0);
        if (ch == 'n') return try self.parse_lit("null", .null, 0);
        if (ch == '-' or (ch >= '0' and ch <= '9')) return try self.parse_number();
        return self.fail("unexpected token in JSON value");
    }

    fn open_container(self: *JsonParser, is_obj: bool, expect_val: *bool) JsonParseError!u32 {
        assert(self.pos < self.end);
        assert(self.line >= 1);
        if (self.frames.items.len >= json_depth_max) {
            return self.fail("JSON nesting depth exceeds limit");
        }
        const start: u32 = @intCast(self.pos);
        self.pos += 1;
        const id = try self.add_node(.{
            .kind = if (is_obj) .obj else .arr,
            .line = self.line,
            .start = start,
        });
        const base: u32 = @intCast(self.scratch.items.len);
        self.skip_ws();
        const close_ch: u8 = if (is_obj) '}' else ']';
        if (self.pos < self.end and self.src[self.pos] == close_ch) {
            self.pos += 1;
            self.doc.nodes.items[id].end = @intCast(self.pos);
            return id;
        }
        try self.frames.append(self.gpa, .{
            .node_id = id,
            .is_obj = is_obj,
            .scratch_base = base,
        });
        if (is_obj) try self.parse_obj_key();
        expect_val.* = true;
        return none_u32;
    }

    fn step_container(self: *JsonParser, expect_val: *bool, root: *u32) JsonParseError!void {
        assert(self.frames.items.len > 0);
        if (self.pos >= self.end) return self.fail("unterminated JSON array or object");
        const top = self.frames.items[self.frames.items.len - 1];
        const ch = self.src[self.pos];
        const close_ch: u8 = if (top.is_obj) '}' else ']';
        if (ch == ',') {
            self.pos += 1;
            self.skip_ws();
            if (top.is_obj) try self.parse_obj_key();
            expect_val.* = true;
            return;
        }
        if (ch != close_ch) return self.fail("expected ',' or closing delimiter");
        self.pos += 1;
        const items_slice = self.scratch.items[top.scratch_base..];
        const kids_start: u32 = @intCast(self.doc.kids.items.len);
        try self.doc.kids.appendSlice(self.gpa, items_slice);
        self.scratch.shrinkRetainingCapacity(top.scratch_base);
        const nd = &self.doc.nodes.items[top.node_id];
        nd.a = kids_start;
        nd.b = @intCast(if (top.is_obj) items_slice.len / 2 else items_slice.len);
        nd.end = @intCast(self.pos);
        _ = self.frames.pop();
        try self.attach_value(top.node_id, root);
        expect_val.* = false;
        assert(nd.end <= self.src.len);
    }

    fn parse_obj_key(self: *JsonParser) JsonParseError!void {
        assert(self.frames.items.len > 0);
        self.skip_ws();
        if (self.pos >= self.end or self.src[self.pos] != '"') {
            return self.fail("expected string key in JSON object");
        }
        const key_id = try self.parse_string();
        self.skip_ws();
        if (self.pos >= self.end or self.src[self.pos] != ':') {
            return self.fail("expected ':' after JSON object key");
        }
        self.pos += 1;
        try self.scratch.append(self.gpa, key_id);
        assert(self.doc.node(key_id).kind == .str);
    }

    fn parse_lit(
        self: *JsonParser,
        lit: []const u8,
        kind: JsonKind,
        int_val: i64,
    ) JsonParseError!u32 {
        assert(lit.len >= 4);
        const start = self.pos;
        if (self.end - start < lit.len or
            !std.mem.eql(u8, self.src[start .. start + lit.len], lit))
        {
            return self.fail("invalid JSON literal");
        }
        self.pos += lit.len;
        const id = try self.add_node(.{
            .kind = kind,
            .line = self.line,
            .start = @intCast(start),
            .end = @intCast(self.pos),
            .int = int_val,
        });
        assert(self.pos == start + lit.len);
        return id;
    }

    fn parse_string(self: *JsonParser) JsonParseError!u32 {
        assert(self.pos < self.end and self.src[self.pos] == '"');
        const start = self.pos;
        self.pos += 1;
        const text_start: u32 = @intCast(self.doc.text.items.len);
        while (self.pos < self.end) {
            const ch = self.src[self.pos];
            if (ch == '"') {
                self.pos += 1;
                const text_len: u32 = @intCast(self.doc.text.items.len - text_start);
                assert(self.pos > start);
                return self.add_node(.{
                    .kind = .str,
                    .line = self.line,
                    .start = @intCast(start),
                    .end = @intCast(self.pos),
                    .a = text_start,
                    .b = text_len,
                });
            }
            if (ch < 0x20) return self.fail("unescaped control character in JSON string");
            if (ch == '\\') {
                try self.parse_escape();
            } else {
                try self.doc.text.append(self.gpa, ch);
                self.pos += 1;
            }
        }
        return self.fail("unterminated JSON string");
    }

    fn parse_escape(self: *JsonParser) JsonParseError!void {
        assert(self.pos < self.end and self.src[self.pos] == '\\');
        self.pos += 1;
        json_doc.decode_escape(
            self.gpa,
            &self.doc.text,
            self.src,
            &self.pos,
            self.end,
        ) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return self.fail(escape_message(err)),
        };
        assert(self.pos <= self.end);
    }

    fn parse_number(self: *JsonParser) JsonParseError!u32 {
        assert(self.pos < self.end);
        const start = self.pos;
        if (self.src[self.pos] == '-') self.pos += 1;
        if (self.pos >= self.end) return self.fail("invalid JSON number");
        if (self.src[self.pos] == '0') {
            self.pos += 1;
        } else if (self.src[self.pos] >= '1' and self.src[self.pos] <= '9') {
            while (self.pos < self.end and is_digit(self.src[self.pos])) : (self.pos += 1) {}
        } else {
            return self.fail("invalid JSON number");
        }
        var is_float = false;
        if (self.pos < self.end and self.src[self.pos] == '.') {
            is_float = true;
            self.pos += 1;
            const frac_start = self.pos;
            while (self.pos < self.end and is_digit(self.src[self.pos])) : (self.pos += 1) {}
            if (self.pos == frac_start) return self.fail("invalid fraction in JSON number");
        }
        if (self.pos < self.end and (self.src[self.pos] == 'e' or self.src[self.pos] == 'E')) {
            is_float = true;
            self.pos += 1;
            if (self.pos < self.end and
                (self.src[self.pos] == '+' or self.src[self.pos] == '-'))
            {
                self.pos += 1;
            }
            const exp_start = self.pos;
            while (self.pos < self.end and is_digit(self.src[self.pos])) : (self.pos += 1) {}
            if (self.pos == exp_start) return self.fail("invalid exponent in JSON number");
        }
        return self.finish_number(start, is_float);
    }

    fn finish_number(self: *JsonParser, start: usize, is_float: bool) JsonParseError!u32 {
        assert(start < self.pos);
        const tok = self.src[start..self.pos];
        assert(tok.len > 0);
        if (!is_float) {
            if (std.fmt.parseInt(i64, tok, 10)) |iv| {
                return self.add_node(.{
                    .kind = .int,
                    .line = self.line,
                    .start = @intCast(start),
                    .end = @intCast(self.pos),
                    .int = iv,
                });
            } else |_| {}
        } else if (parse_exact_float_int(tok)) |iv| {
            return self.add_node(.{
                .kind = .int,
                .line = self.line,
                .start = @intCast(start),
                .end = @intCast(self.pos),
                .int = iv,
            });
        }
        return self.add_node(.{
            .kind = .num,
            .line = self.line,
            .start = @intCast(start),
            .end = @intCast(self.pos),
        });
    }
};

fn escape_message(err: json_doc.EscapeError) []const u8 {
    const msg_pair = "invalid UTF-16 surrogate pair in JSON string";
    assert(err != error.OutOfMemory);
    return switch (err) {
        error.OutOfMemory => unreachable,
        error.Unterminated => "unterminated escape in JSON string",
        error.BadEscape => "invalid escape sequence in JSON string",
        error.ShortHex => "truncated \\uXXXX escape",
        error.BadHex => "invalid hex digit in \\uXXXX escape",
        error.SurrogateUnpaired, error.SurrogateTruncated => msg_pair,
        error.SurrogateLow => "invalid low surrogate in JSON string",
        error.SurrogateLone => "unexpected lone low surrogate in JSON string",
        error.BadCodepoint => "invalid Unicode codepoint in JSON string",
    };
}

fn is_digit(ch: u8) bool {
    const ok = ch >= '0' and ch <= '9';
    assert(ch <= 255);
    assert(!ok or (ch >= '0' and ch <= '9'));
    return ok;
}

fn parse_exact_float_int(tok: []const u8) ?i64 {
    assert(tok.len > 0);
    const f = std.fmt.parseFloat(f64, tok) catch return null;
    if (!std.math.isFinite(f)) return null;
    if (@trunc(f) != f) return null;
    const min_f: f64 = -9007199254740992.0;
    const max_f: f64 = 9007199254740992.0;
    if (f < min_f or f > max_f) return null;
    const iv: i64 = @intFromFloat(f);
    assert(@as(f64, @floatFromInt(iv)) == f);
    return iv;
}

// ==================================================================== Typed JSON Matcher

const Matcher = struct {
    gpa: Allocator,
    doc: *const JsonDoc,
    pool: *ValuePool,
    memo: std.AutoHashMapUnmanaged(u64, bool) = .empty,
    stack: std.ArrayList(u64) = .empty,
    adj: std.ArrayList(bool) = .empty,
    match_r: std.ArrayList(u32) = .empty,
    visited: std.ArrayList(bool) = .empty,
    bfs_q: std.ArrayList(u32) = .empty,
    parent_l: std.ArrayList(u32) = .empty,
    parent_r: std.ArrayList(u32) = .empty,
    missing: bool = false,

    fn init(gpa: Allocator, doc: *const JsonDoc, pool: *ValuePool) Matcher {
        assert(pool.consistent());
        assert(doc.nodes.items.len < none_u32);
        return .{ .gpa = gpa, .doc = doc, .pool = pool };
    }

    fn deinit(self: *Matcher) void {
        assert(self.stack.items.len == 0);
        assert(self.pool.consistent());
        self.memo.deinit(self.gpa);
        self.stack.deinit(self.gpa);
        self.adj.deinit(self.gpa);
        self.match_r.deinit(self.gpa);
        self.visited.deinit(self.gpa);
        self.bfs_q.deinit(self.gpa);
        self.parent_l.deinit(self.gpa);
        self.parent_r.deinit(self.gpa);
    }

    fn pair(j: u32, v: ValueId) u64 {
        assert(j != none_u32);
        assert(v != value.none);
        return (@as(u64, j) << 32) | v;
    }

    fn matches(self: *Matcher, j: u32, v: ValueId) value.Error!bool {
        assert(self.stack.items.len == 0);
        assert(j < self.doc.nodes.items.len);
        self.memo.clearRetainingCapacity();
        try self.stack.append(self.gpa, pair(j, v));
        var guard: u64 = 0;
        while (self.stack.items.len > 0) : (guard += 1) {
            assert(guard < 1 << 36);
            const len = self.stack.items.len;
            const top = self.stack.items[len - 1];
            if (self.memo.contains(top)) {
                _ = self.stack.pop();
                continue;
            }
            self.missing = false;
            const got = self.step(@intCast(top >> 32), @truncate(top)) catch |err| {
                self.stack.clearRetainingCapacity();
                return err;
            };
            if (got) |b| {
                try self.memo.put(self.gpa, top, b);
                self.stack.shrinkRetainingCapacity(len - 1);
            } else {
                assert(self.stack.items.len > len);
            }
        }
        return self.memo.get(pair(j, v)).?;
    }

    fn child(self: *Matcher, j: u32, v: ValueId) Error!?bool {
        assert(j < self.doc.nodes.items.len);
        assert(v != value.none);
        if (self.memo.get(pair(j, v))) |b| return b;
        try self.stack.append(self.gpa, pair(j, v));
        self.missing = true;
        return null;
    }

    fn step(self: *Matcher, j: u32, v: ValueId) value.Error!?bool {
        const jn = self.doc.node(j);
        const p = self.pool;
        const t = p.tag(v);
        assert(t != .undef);
        assert(jn.end >= jn.start);
        return switch (jn.kind) {
            .bool => t == .bool_v and p.bool_of(v) == (jn.int != 0),
            .int => t == .int_v and p.int_of(v) == jn.int,
            .str => (t == .str_v or t == .model_v) and
                std.mem.eql(u8, p.text_of(v), self.doc.str(j)),
            .null, .num => false,
            .arr => if (t == .tuple)
                self.tuple_step(j, v)
            else if (p.is_set(v))
                self.set_items_step(self.doc.items(j), v)
            else
                false,
            .obj => self.obj_dispatch_step(j, v),
        };
    }

    fn obj_dispatch_step(self: *Matcher, j: u32, v: ValueId) value.Error!?bool {
        assert(self.doc.node(j).kind == .obj);
        assert(v != value.none);
        const count = self.doc.entry_count(j);
        if (count == 1) {
            if (self.doc.get(j, "$set")) |arr_id| {
                if (self.doc.node(arr_id).kind != .arr or !self.pool.is_set(v)) return false;
                return self.set_items_step(self.doc.items(arr_id), v);
            }
            if (self.doc.get(j, "$model")) |m_id| {
                if (self.doc.node(m_id).kind != .str or self.pool.tag(v) != .model_v) return false;
                return std.mem.eql(u8, self.pool.text_of(v), self.doc.str(m_id));
            }
            if (self.doc.get(j, "$fcn")) |f_id| return self.fcn_pairs_step(f_id, v);
        }
        if (self.doc.get(j, "$type")) |t_id| {
            if (self.doc.node(t_id).kind == .str and (count == 2 or count == 1)) {
                return self.typed_obj_step(j, self.doc.str(t_id), v);
            }
        }
        const t = self.pool.tag(v);
        if (t == .record) return self.record_step(j, v);
        if (t == .fcn) return self.fcn_obj_step(j, v);
        if (t == .tuple) return self.tuple_obj_step(j, v);
        return false;
    }

    fn typed_obj_step(
        self: *Matcher,
        j: u32,
        ty: []const u8,
        v: ValueId,
    ) value.Error!?bool {
        assert(ty.len > 0);
        assert(self.doc.node(j).kind == .obj);
        const val_id = self.doc.get(j, "value") orelse
            self.doc.get(j, "values") orelse
            self.doc.get(j, "elements") orelse return false;
        const vn = self.doc.node(val_id);
        const p = self.pool;
        const t = p.tag(v);
        if (std.mem.eql(u8, ty, "set")) {
            if (vn.kind != .arr or !p.is_set(v)) return false;
            return self.set_items_step(self.doc.items(val_id), v);
        }
        if (std.mem.eql(u8, ty, "seq") or std.mem.eql(u8, ty, "tuple")) {
            if (vn.kind != .arr or t != .tuple) return false;
            return self.tuple_step(val_id, v);
        }
        if (std.mem.eql(u8, ty, "model")) {
            if (vn.kind != .str or t != .model_v) return false;
            return std.mem.eql(u8, p.text_of(v), self.doc.str(val_id));
        }
        if (std.mem.eql(u8, ty, "int")) {
            return vn.kind == .int and t == .int_v and p.int_of(v) == vn.int;
        }
        if (std.mem.eql(u8, ty, "bool")) {
            return vn.kind == .bool and t == .bool_v and p.bool_of(v) == (vn.int != 0);
        }
        if (std.mem.eql(u8, ty, "str") or std.mem.eql(u8, ty, "string")) {
            return vn.kind == .str and t == .str_v and
                std.mem.eql(u8, p.text_of(v), self.doc.str(val_id));
        }
        if (std.mem.eql(u8, ty, "record")) {
            if (vn.kind != .obj or t != .record) return false;
            return self.record_step(val_id, v);
        }
        if (std.mem.eql(u8, ty, "fcn") or std.mem.eql(u8, ty, "function")) {
            return self.fcn_pairs_step(val_id, v);
        }
        return false;
    }

    fn tuple_step(self: *Matcher, arr_id: u32, v: ValueId) value.Error!?bool {
        const xs = self.doc.items(arr_id);
        assert(self.pool.tag(v) == .tuple);
        if (xs.len != self.pool.fcn_len(v)) return false;
        for (xs, 0..) |x, k| {
            const got = try self.child(x, self.pool.fcn_val_at(v, @intCast(k)));
            if (got == false) return false;
        }
        assert(self.missing or xs.len == self.pool.fcn_len(v));
        return if (self.missing) null else true;
    }

    fn set_items_step(self: *Matcher, xs: []const u32, v: ValueId) value.Error!?bool {
        assert(self.pool.is_set(v));
        if (!self.pool.enumerable(v)) return false;
        const es = try self.pool.elems(v);
        const n = self.pool.elem_count(es);
        if (xs.len != n) return false;
        if (n == 0) return true;
        const area = std.math.mul(usize, n, n) catch return error.OutOfMemory;
        self.adj.clearRetainingCapacity();
        try self.adj.appendNTimes(self.gpa, false, area);
        var i: usize = 0;
        while (i < n) : (i += 1) {
            var row_possible = false;
            var col: usize = 0;
            while (col < n) : (col += 1) {
                const elem = self.pool.elem_at(es, @intCast(col));
                const got = try self.child(xs[i], elem);
                if (got == null or got == true) row_possible = true;
                if (got == true) self.adj.items[i * n + col] = true;
            }
            if (!row_possible) return false;
        }
        if (self.missing) return null;
        assert(self.adj.items.len == area);
        return try self.has_perfect_matching(n);
    }

    /// Iterative BFS augmenting-path bipartite matching (zero recursion).
    fn has_perfect_matching(self: *Matcher, n: usize) Error!bool {
        assert(n > 0);
        assert(self.adj.items.len == n * n);
        self.match_r.clearRetainingCapacity();
        try self.match_r.appendNTimes(self.gpa, none_u32, n);
        var u: usize = 0;
        while (u < n) : (u += 1) {
            if (!try self.augment_bfs(@intCast(u), n)) return false;
        }
        return true;
    }

    fn augment_bfs(self: *Matcher, start_u: u32, n: usize) Error!bool {
        assert(start_u < n);
        self.visited.clearRetainingCapacity();
        try self.visited.appendNTimes(self.gpa, false, n);
        self.parent_l.clearRetainingCapacity();
        try self.parent_l.appendNTimes(self.gpa, none_u32, n);
        self.parent_r.clearRetainingCapacity();
        try self.parent_r.appendNTimes(self.gpa, none_u32, n);
        self.bfs_q.clearRetainingCapacity();
        try self.bfs_q.append(self.gpa, start_u);
        var head: usize = 0;
        var found_r: u32 = none_u32;
        while (head < self.bfs_q.items.len and found_r == none_u32) : (head += 1) {
            const u = self.bfs_q.items[head];
            var v: usize = 0;
            while (v < n) : (v += 1) {
                if (self.visited.items[v] or !self.adj.items[@as(usize, u) * n + v]) continue;
                self.visited.items[v] = true;
                self.parent_l.items[v] = u;
                const owner = self.match_r.items[v];
                if (owner == none_u32) {
                    found_r = @intCast(v);
                    break;
                }
                self.parent_r.items[owner] = @intCast(v);
                try self.bfs_q.append(self.gpa, owner);
            }
        }
        if (found_r == none_u32) return false;
        var cur_r = found_r;
        var guard: usize = 0;
        while (cur_r != none_u32) : (guard += 1) {
            assert(guard <= n);
            const u = self.parent_l.items[cur_r];
            const prev_r = self.parent_r.items[u];
            self.match_r.items[cur_r] = u;
            cur_r = prev_r;
        }
        return true;
    }

    fn record_step(self: *Matcher, j: u32, v: ValueId) value.Error!?bool {
        const p = self.pool;
        assert(p.tag(v) == .record);
        const total = p.fcn_len(v);
        const open = self.doc.get(j, "...") != null;
        const count = self.doc.entry_count(j);
        const eff_count = if (open) count - 1 else count;
        if (!open and eff_count != total) return false;
        if (eff_count > total) return false;
        var k: u32 = 0;
        while (k < count) : (k += 1) {
            const key = self.doc.entry_key(j, k);
            if (std.mem.eql(u8, key, "...")) continue;
            const slot = self.find_record_field(v, key) orelse return false;
            const got = try self.child(self.doc.entry_val(j, k), p.fcn_val_at(v, slot));
            if (got == false) return false;
        }
        assert(eff_count <= total);
        return if (self.missing) null else true;
    }

    fn find_record_field(self: *const Matcher, v: ValueId, key: []const u8) ?u32 {
        const p = self.pool;
        assert(p.tag(v) == .record);
        assert(key.len <= std.math.maxInt(u32));
        const total = p.fcn_len(v);
        var i: u32 = 0;
        while (i < total) : (i += 1) {
            const name = p.strings.get(p.kid(v, i));
            if (std.mem.eql(u8, name, key)) return i;
        }
        return null;
    }

    fn fcn_obj_step(self: *Matcher, j: u32, v: ValueId) value.Error!?bool {
        const p = self.pool;
        assert(p.tag(v) == .fcn);
        const total = p.fcn_len(v);
        const open = self.doc.get(j, "...") != null;
        const count = self.doc.entry_count(j);
        const eff_count = if (open) count - 1 else count;
        if (!open and eff_count != total) return false;
        if (eff_count > total) return false;
        var k: u32 = 0;
        while (k < count) : (k += 1) {
            const key = self.doc.entry_key(j, k);
            if (std.mem.eql(u8, key, "...")) continue;
            const slot = (try self.find_fcn_key(v, key)) orelse return false;
            const got = try self.child(self.doc.entry_val(j, k), p.fcn_val_at(v, slot));
            if (got == false) return false;
        }
        assert(eff_count <= total);
        return if (self.missing) null else true;
    }

    fn find_fcn_key(self: *Matcher, v: ValueId, key: []const u8) value.Error!?u32 {
        const p = self.pool;
        assert(p.tag(v) == .fcn);
        assert(key.len <= std.math.maxInt(u32));
        const total = p.fcn_len(v);
        var i: u32 = 0;
        while (i < total) : (i += 1) {
            const dk = try p.fcn_dom_at(v, i);
            if (fcn_key_matches_str(p, dk, key)) return i;
        }
        return null;
    }

    fn tuple_obj_step(self: *Matcher, j: u32, v: ValueId) value.Error!?bool {
        const p = self.pool;
        assert(p.tag(v) == .tuple);
        const total = p.fcn_len(v);
        const open = self.doc.get(j, "...") != null;
        const count = self.doc.entry_count(j);
        const eff_count = if (open) count - 1 else count;
        if (!open and eff_count != total) return false;
        if (eff_count > total) return false;
        var k: u32 = 0;
        while (k < count) : (k += 1) {
            const key = self.doc.entry_key(j, k);
            if (std.mem.eql(u8, key, "...")) continue;
            const idx1 = std.fmt.parseInt(u32, key, 10) catch return false;
            if (idx1 == 0 or idx1 > total) return false;
            const got = try self.child(self.doc.entry_val(j, k), p.fcn_val_at(v, idx1 - 1));
            if (got == false) return false;
        }
        assert(eff_count <= total);
        return if (self.missing) null else true;
    }

    fn fcn_pairs_step(self: *Matcher, arr_id: u32, v: ValueId) value.Error!?bool {
        assert(arr_id < self.doc.nodes.items.len);
        if (self.doc.node(arr_id).kind != .arr) return false;
        const p = self.pool;
        const t = p.tag(v);
        if (t != .fcn and t != .record and t != .tuple) return false;
        const pairs = self.doc.items(arr_id);
        const total = p.fcn_len(v);
        if (pairs.len != total) return false;
        if (total == 0) return true;
        const area = std.math.mul(usize, pairs.len, total) catch return error.OutOfMemory;
        self.adj.clearRetainingCapacity();
        try self.adj.appendNTimes(self.gpa, false, area);
        var i: usize = 0;
        while (i < pairs.len) : (i += 1) {
            if (self.doc.node(pairs[i]).kind != .arr) return false;
            const kv = self.doc.items(pairs[i]);
            if (kv.len != 2) return false;
            var possible = false;
            var col: u32 = 0;
            while (col < total) : (col += 1) {
                const ok_k = try self.fcn_domain_matches(kv[0], v, col);
                if (ok_k == false) continue;
                const ok_v = try self.child(kv[1], p.fcn_val_at(v, col));
                if (ok_v == false) continue;
                possible = true;
                if (ok_k == true and ok_v == true) self.adj.items[i * total + col] = true;
            }
            if (!possible) return false;
        }
        if (self.missing) return null;
        assert(self.adj.items.len == area);
        return try self.has_perfect_matching(total);
    }

    fn fcn_domain_matches(self: *Matcher, kj: u32, v: ValueId, col: u32) value.Error!?bool {
        const p = self.pool;
        assert(col < p.fcn_len(v));
        const t = p.tag(v);
        assert(t == .fcn or t == .record or t == .tuple);
        if (t == .fcn) return self.child(kj, try p.fcn_dom_at(v, col));
        if (t == .record) {
            const kn = self.doc.node(kj);
            return kn.kind == .str and
                std.mem.eql(u8, self.doc.str(kj), p.strings.get(p.kid(v, col)));
        }
        const kn = self.doc.node(kj);
        return kn.kind == .int and kn.int == @as(i64, @intCast(col)) + 1;
    }
};

fn fcn_key_matches_str(p: *const ValuePool, dk: ValueId, key: []const u8) bool {
    assert(dk != value.none);
    assert(key.len <= std.math.maxInt(u32));
    return switch (p.tag(dk)) {
        .str_v, .model_v => std.mem.eql(u8, p.text_of(dk), key),
        .int_v => blk: {
            const iv = std.fmt.parseInt(i64, key, 10) catch break :blk false;
            break :blk iv == p.int_of(dk);
        },
        .bool_v => if (p.bool_of(dk))
            std.mem.eql(u8, key, "TRUE") or std.mem.eql(u8, key, "true")
        else
            std.mem.eql(u8, key, "FALSE") or std.mem.eql(u8, key, "false"),
        else => false,
    };
}

// ==================================================================== Stepping Engine

const Observation = struct {
    line: u32,
    root: u32,
    action: u32,
    args: u32,
    vals: u32,
};

const StepNode = struct {
    parent: u32,
    act: i32,
    obs_idx: u32,
    hidden_total: u32,
    stutter_total: u32,
    is_stutter: bool,
    violated_inv: u32,
    violated_line: u32,
};

const ParamBinding = struct {
    name: StrId,
    val: ValueId,
};

const Slot = struct {
    pos: u32,
    clean: bool,
    hidden: u32,
    stutters: u32,
};

const Engine = struct {
    gpa: Allocator,
    env: *ModelEnv,
    doc: *JsonDoc,
    opts: TraceOptions,
    n: u32,
    obs: std.ArrayList(Observation) = .empty,
    obs_vals: std.ArrayList(u32) = .empty,
    field_seen: std.ArrayList(bool) = .empty,
    field_omitted: std.ArrayList(bool) = .empty,
    rows: std.ArrayList(ValueId) = .empty,
    nodes: std.ArrayList(StepNode) = .empty,
    frontier: std.ArrayList(u32) = .empty,
    next: std.ArrayList(u32) = .empty,
    matched: std.AutoHashMapUnmanaged(u64, Slot) = .empty,
    layer_a: std.ArrayList(u32) = .empty,
    layer_b: std.ArrayList(u32) = .empty,
    visited: std.AutoHashMapUnmanaged(u64, u32) = .empty,
    cur: std.ArrayList(ValueId) = .empty,
    succ_rows: std.ArrayList(ValueId) = .empty,
    succ_acts: std.ArrayList(u32) = .empty,
    params_buf: std.ArrayList(ParamBinding) = .empty,
    matcher: Matcher,

    fn init(gpa: Allocator, env: *ModelEnv, doc: *JsonDoc, opts: TraceOptions) Engine {
        assert(env.frozen);
        assert(opts.state_limit >= 1);
        return .{
            .gpa = gpa,
            .env = env,
            .doc = doc,
            .opts = opts,
            .n = env.var_count(),
            .matcher = Matcher.init(gpa, doc, &env.pool),
        };
    }

    fn deinit(self: *Engine) void {
        assert(self.rows.items.len == self.nodes.items.len * self.n);
        assert(self.obs_vals.items.len == self.obs.items.len * self.n);
        self.obs.deinit(self.gpa);
        self.obs_vals.deinit(self.gpa);
        self.field_seen.deinit(self.gpa);
        self.field_omitted.deinit(self.gpa);
        self.rows.deinit(self.gpa);
        self.nodes.deinit(self.gpa);
        self.frontier.deinit(self.gpa);
        self.next.deinit(self.gpa);
        self.matched.deinit(self.gpa);
        self.layer_a.deinit(self.gpa);
        self.layer_b.deinit(self.gpa);
        self.visited.deinit(self.gpa);
        self.cur.deinit(self.gpa);
        self.succ_rows.deinit(self.gpa);
        self.succ_acts.deinit(self.gpa);
        self.params_buf.deinit(self.gpa);
        self.matcher.deinit();
    }

    fn reset_retaining_capacity(self: *Engine) void {
        assert(self.field_seen.items.len == self.n);
        assert(self.rows.items.len == self.nodes.items.len * self.n);
        self.obs.clearRetainingCapacity();
        self.obs_vals.clearRetainingCapacity();
        @memset(self.field_seen.items, false);
        @memset(self.field_omitted.items, false);
        self.rows.clearRetainingCapacity();
        self.nodes.clearRetainingCapacity();
        self.frontier.clearRetainingCapacity();
        self.next.clearRetainingCapacity();
        self.matched.clearRetainingCapacity();
        self.layer_a.clearRetainingCapacity();
        self.layer_b.clearRetainingCapacity();
        self.visited.clearRetainingCapacity();
        self.cur.clearRetainingCapacity();
        self.succ_rows.clearRetainingCapacity();
        self.succ_acts.clearRetainingCapacity();
        self.params_buf.clearRetainingCapacity();
    }

    fn row(self: *const Engine, id: u32) []const ValueId {
        assert(id < self.nodes.items.len);
        const start = @as(usize, id) * self.n;
        assert(start + self.n <= self.rows.items.len);
        return self.rows.items[start .. start + self.n];
    }

    fn obs_val(self: *const Engine, oi: usize, var_idx: usize) u32 {
        assert(oi < self.obs.items.len);
        assert(var_idx < self.n);
        return self.obs_vals.items[self.obs.items[oi].vals + var_idx];
    }

    fn run(self: *Engine, src: []const u8) Error!TraceResult {
        assert(self.obs.items.len == 0);
        assert(self.nodes.items.len == 0);
        try self.field_seen.appendNTimes(self.gpa, false, self.n);
        try self.field_omitted.appendNTimes(self.gpa, false, self.n);
        if (try self.parse_all_lines(src)) |err_res| return err_res;
        if (self.obs.items.len == 0) {
            return make_error(
                self.gpa,
                .parse_error,
                exit_parse_error,
                0,
                "Trace contains no NDJSON observation lines.",
                .{},
            );
        }
        if (try self.check_assumes()) |err_res| return err_res;
        if (self.is_cancelled()) return try self.make_cancelled(0);
        if (try self.load_initial()) |err_res| return err_res;
        var oi: u32 = 0;
        while (oi < self.obs.items.len) : (oi += 1) {
            if (self.is_cancelled()) return try self.make_cancelled(oi);
            if (try self.step_obs(oi)) |err_res| return err_res;
        }
        return try self.finish_ok();
    }

    inline fn is_cancelled(self: *const Engine) bool {
        assert(self.env.frozen);
        assert(self.opts.state_limit >= 1);
        const flag = self.opts.cancel_flag orelse return false;
        return flag.load(.acquire);
    }

    fn make_cancelled(self: *Engine, processed: u32) Error!TraceResult {
        assert(processed <= self.obs.items.len);
        assert(self.opts.cancel_flag != null);
        const msg = try self.gpa.dupe(u8, "Trace validation cancelled.");
        return .{
            .status = .runtime_error,
            .exit_code = exit_runtime_error,
            .lines_processed = processed,
            .states_matched = processed,
            .hidden_steps_used = 0,
            .stutter_count = 0,
            .message = msg,
            .cancelled = true,
        };
    }

    fn check_assumes(self: *Engine) Error!?TraceResult {
        assert(self.env.frozen);
        assert(self.nodes.items.len == 0);
        const fail_opt = self.env.check_assumptions() catch |err| {
            return try self.eval_error(err, 0, "Evaluating ASSUME failed: ");
        };
        if (fail_opt) |af| {
            return try make_error(
                self.gpa,
                .runtime_error,
                exit_runtime_error,
                0,
                "Assumption #{d} failed ({s}).",
                .{
                    af.index + 1,
                    if (af.errored) self.env.error_text() else "evaluated to FALSE",
                },
            );
        }
        return null;
    }

    // ---------------------------------------------------------------- NDJSON Parsing

    fn parse_all_lines(self: *Engine, src: []const u8) Error!?TraceResult {
        assert(self.doc.nodes.items.len == 0);
        self.doc.src = src;
        var jp: JsonParser = .{
            .gpa = self.gpa,
            .doc = self.doc,
            .src = src,
            .pos = 0,
            .end = src.len,
            .line = 1,
        };
        defer jp.deinit();
        var line_no: u32 = 1;
        var pos: usize = 0;
        while (pos < src.len) : (line_no += 1) {
            const line_start = pos;
            while (pos < src.len and src[pos] != '\n') : (pos += 1) {}
            const line_end = pos;
            if (pos < src.len and src[pos] == '\n') pos += 1;
            const trimmed = std.mem.trim(u8, src[line_start..line_end], " \t\r");
            if (trimmed.len == 0) continue;
            const root = jp.parse_line_value(line_start, line_end, line_no) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                var r = try make_error(
                    self.gpa,
                    .parse_error,
                    exit_parse_error,
                    line_no,
                    "NDJSON parse error on line {d}: {s}",
                    .{ line_no, jp.err_msg },
                );
                r.lines_processed = @intCast(self.obs.items.len);
                return r;
            };
            if (try self.ingest_obs(root, line_no)) |err_res| return err_res;
        }
        assert(pos == src.len);
        return null;
    }

    fn var_named(self: *const Engine, name: []const u8) ?u32 {
        assert(self.env.frozen);
        assert(name.len <= std.math.maxInt(u32));
        const sid = self.env.strings.lookup(name) orelse return null;
        return self.env.var_index.get(sid);
    }

    fn ingest_obs(self: *Engine, root: u32, line: u32) Error!?TraceResult {
        assert(line >= 1);
        assert(self.obs_vals.items.len == self.obs.items.len * self.n);
        if (self.doc.node(root).kind != .obj) {
            return try self.parse_err_at(line, "observation must be a JSON object.");
        }
        var action: u32 = none_u32;
        var args: u32 = none_u32;
        var state_obj: ?u32 = null;
        if (try self.extract_envelope(root, line, &action, &args, &state_obj)) |err_res| {
            return err_res;
        }
        try self.obs_vals.ensureUnusedCapacity(self.gpa, self.n);
        try self.obs.ensureUnusedCapacity(self.gpa, 1);
        const base: u32 = @intCast(self.obs_vals.items.len);
        self.obs_vals.appendNTimesAssumeCapacity(none_u32, self.n);
        self.obs.appendAssumeCapacity(.{
            .line = line,
            .root = root,
            .action = action,
            .args = args,
            .vals = base,
        });
        if (state_obj) |so| {
            return self.extract_state_fields(so, base, line, true);
        }
        return self.extract_state_fields(root, base, line, false);
    }

    fn extract_envelope(
        self: *Engine,
        root: u32,
        line: u32,
        action: *u32,
        args: *u32,
        state_obj: *?u32,
    ) Error!?TraceResult {
        assert(self.doc.node(root).kind == .obj);
        assert(line >= 1);
        if (self.var_named("action") == null) {
            if (self.doc.get(root, "action")) |a| {
                const k = self.doc.node(a).kind;
                if (k == .str) {
                    action.* = a;
                } else if (k != .null) {
                    return try self.parse_err_at(line, "\"action\" must be a JSON string.");
                }
            }
        }
        if (self.var_named("args") == null) {
            if (self.doc.get(root, "args")) |a| {
                const k = self.doc.node(a).kind;
                if (k == .arr or k == .obj) {
                    args.* = a;
                } else if (k != .null) {
                    return try self.parse_err_at(line, "\"args\" must be a JSON array or object.");
                }
            }
        }
        if (self.var_named("state") == null) {
            if (self.doc.get(root, "state")) |s| {
                const k = self.doc.node(s).kind;
                if (k == .obj) {
                    state_obj.* = s;
                } else if (k != .null) {
                    return try self.parse_err_at(line, "\"state\" must be a JSON object.");
                }
            }
        }
        return null;
    }

    fn extract_state_fields(
        self: *Engine,
        obj_id: u32,
        base: u32,
        line: u32,
        strict_keys: bool,
    ) Error!?TraceResult {
        assert(self.doc.node(obj_id).kind == .obj);
        assert(base + self.n == self.obs_vals.items.len);
        const count = self.doc.entry_count(obj_id);
        var k: u32 = 0;
        while (k < count) : (k += 1) {
            const key = self.doc.entry_key(obj_id, k);
            const val_id = self.doc.entry_val(obj_id, k);
            if (!strict_keys and is_envelope_key(key) and self.var_named(key) == null) continue;
            const vi = self.var_named(key) orelse {
                var r = try make_error(
                    self.gpa,
                    .parse_error,
                    exit_parse_error,
                    line,
                    "Line {d}: unknown state variable '{s}'.",
                    .{ line, key },
                );
                r.lines_processed = @intCast(self.obs.items.len);
                return r;
            };
            self.obs_vals.items[base + vi] = val_id;
            self.field_seen.items[vi] = true;
        }
        var vi: usize = 0;
        while (vi < self.n) : (vi += 1) {
            if (self.obs_vals.items[base + vi] == none_u32) {
                self.field_omitted.items[vi] = true;
            }
        }
        return null;
    }

    fn parse_err_at(self: *const Engine, line: u32, msg: []const u8) Error!TraceResult {
        assert(line >= 1);
        assert(msg.len > 0);
        var r = try make_error(
            self.gpa,
            .parse_error,
            exit_parse_error,
            line,
            "Line {d}: {s}",
            .{ line, msg },
        );
        r.lines_processed = @intCast(self.obs.items.len);
        return r;
    }

    // ---------------------------------------------------------------- Fingerprints & Storage

    fn row_fp(self: *Engine, r: []const ValueId) value.Error!u64 {
        assert(r.len == self.n);
        assert(self.env.pool.consistent());
        var h: u64 = 0x5452_4143_4530_3031;
        for (r) |v| {
            const fp = (try self.env.pool.value_fp(v)).fold64();
            h = ValuePool.mix_add(h, fp);
        }
        return ValuePool.mix_finish(h);
    }

    fn same_row(self: *Engine, a: []const ValueId, b: []const ValueId) value.Error!bool {
        assert(a.len == self.n);
        assert(b.len == self.n);
        for (a, b) |x, y| {
            if (!try self.env.pool.value_eq(x, y)) return false;
        }
        return true;
    }

    fn find_matched_key(self: *Engine, t: []const ValueId) value.Error!u64 {
        assert(t.len == self.n);
        assert(self.matched.count() <= self.next.items.len);
        var key = try self.row_fp(t);
        const cap = self.matched.count() + 1;
        var probe: usize = 0;
        while (probe < cap) : (probe += 1) {
            const slot = self.matched.get(key) orelse return key;
            if (try self.same_row(self.row(self.next.items[slot.pos]), t)) return key;
            key = ValuePool.mix_finish(key +% 1);
        }
        unreachable;
    }

    fn find_visited_key(self: *Engine, t: []const ValueId, clean: bool) value.Error!u64 {
        assert(t.len == self.n);
        assert(self.visited.count() <= self.nodes.items.len);
        var key = try self.row_fp(t);
        if (!clean) key = ValuePool.mix_finish(key ^ 0x9E37_79B9_7F4A_7C15);
        const cap = self.visited.count() + 1;
        var probe: usize = 0;
        while (probe < cap) : (probe += 1) {
            const nid = self.visited.get(key) orelse return key;
            const nid_clean = self.nodes.items[nid].violated_inv == none_u32;
            if (nid_clean == clean and try self.same_row(self.row(nid), t)) return key;
            key = ValuePool.mix_finish(key +% 1);
        }
        unreachable;
    }

    fn add_node(self: *Engine, r: []const ValueId, nd: StepNode) value.Error!u32 {
        assert(r.len == self.n);
        assert(nd.parent == none_u32 or nd.parent < self.nodes.items.len);
        const id: u32 = @intCast(self.nodes.items.len);
        const before = self.rows.items.len;
        errdefer self.rows.shrinkRetainingCapacity(before);
        for (r) |v| try self.rows.append(self.gpa, try self.env.pool.promote(v));
        try self.nodes.append(self.gpa, nd);
        return id;
    }

    fn in_model(self: *Engine, s: ?[]const ValueId, t: []const ValueId) value.Error!bool {
        assert(t.len == self.n);
        assert(self.env.frozen);
        if (!self.opts.check_constraints) return true;
        for (self.env.constraints.items) |p| {
            if (!try self.env.eval_pred(p, t, null)) return false;
        }
        if (s) |prev| {
            assert(prev.len == self.n);
            for (self.env.action_constraints.items) |p| {
                if (!try self.env.eval_pred(p, prev, t)) return false;
            }
        }
        return true;
    }

    fn first_violated_inv(self: *Engine, r: []const ValueId) value.Error!u32 {
        assert(r.len == self.n);
        assert(self.env.frozen);
        if (!self.opts.check_invariants) return none_u32;
        for (self.env.invariants.items, 0..) |p, idx| {
            if (!try self.env.eval_pred(p, r, null)) return @intCast(idx);
        }
        return none_u32;
    }

    fn obs_match(self: *Engine, oi: usize, r: []const ValueId) value.Error!bool {
        assert(oi < self.obs.items.len);
        assert(r.len == self.n);
        var k: usize = 0;
        while (k < self.n) : (k += 1) {
            const j = self.obs_val(oi, k);
            if (j == none_u32) continue;
            if (!try self.matcher.matches(j, r[k])) return false;
        }
        return true;
    }

    // ---------------------------------------------------------------- Action & Args Hints

    fn action_matches_hint(self: *Engine, ai: u32, o: Observation) value.Error!bool {
        assert(ai < self.env.actions.items.len);
        assert(o.line >= 1);
        const a = self.env.actions.items[ai];
        if (o.action != none_u32) {
            const want = self.doc.str(o.action);
            const got = self.env.name_text(a.name);
            if (!std.mem.eql(u8, want, got)) return false;
        }
        if (o.args != none_u32) {
            return self.action_args_match(a, o.args);
        }
        return true;
    }

    fn action_args_match(self: *Engine, a: eval.Action, args_id: u32) value.Error!bool {
        assert(a.node != invalid);
        assert(args_id < self.doc.nodes.items.len);
        try self.collect_action_params(a);
        const an = self.doc.node(args_id);
        if (an.kind == .arr) {
            const xs = self.doc.items(args_id);
            if (xs.len != self.params_buf.items.len) return false;
            for (xs, 0..) |xj, k| {
                if (!try self.matcher.matches(xj, self.params_buf.items[k].val)) return false;
            }
            return true;
        }
        assert(an.kind == .obj);
        const count = self.doc.entry_count(args_id);
        var k: u32 = 0;
        while (k < count) : (k += 1) {
            const key = self.doc.entry_key(args_id, k);
            const val_j = self.doc.entry_val(args_id, k);
            const bv = self.find_param(key) orelse return false;
            if (!try self.matcher.matches(val_j, bv)) return false;
        }
        return true;
    }

    fn collect_action_params(self: *Engine, a: eval.Action) value.Error!void {
        assert(a.env < self.env.cells.items.len);
        self.params_buf.clearRetainingCapacity();
        if (self.root_def_id(a.name)) |def_id| {
            const ps = self.env.def_params(def_id);
            if (ps.len > 0) {
                for (ps) |prm| {
                    if (try self.eval_cell_binding(a.env, prm.name)) |v| {
                        try self.params_buf.append(self.gpa, .{ .name = prm.name, .val = v });
                    }
                }
                return;
            }
        }
        var c = a.env;
        var guard: usize = 0;
        while (c < self.env.cells.items.len) : (guard += 1) {
            assert(guard <= self.env.cells.items.len);
            const cell = self.env.cells.items[c];
            if (cell.kind == .root) break;
            if ((cell.kind == .val or cell.kind == .thunk) and !self.has_param_id(cell.name)) {
                if (try self.eval_cell_val(cell)) |v| {
                    try self.params_buf.append(self.gpa, .{ .name = cell.name, .val = v });
                }
            }
            c = cell.next;
        }
        std.mem.reverse(ParamBinding, self.params_buf.items);
    }

    /// Looks up a root-module operator definition without calling `begin_persistent`
    /// (which would reset scratch and invalidate live `succ_rows` during expansion).
    fn root_def_id(self: *const Engine, name: StrId) ?ast.DefId {
        assert(self.env.frozen);
        if (name == invalid) return null;
        const sym = self.env.lookup_sym_with_parent(self.env.root_module, name) orelse return null;
        if (sym.kind != .def) return null;
        if (self.env.def_of(sym.id).inst_id != invalid) return null;
        return sym.id;
    }

    fn eval_cell_binding(self: *Engine, env_id: u32, name: StrId) value.Error!?ValueId {
        assert(env_id < self.env.cells.items.len);
        assert(name != invalid);
        var c = env_id;
        var guard: usize = 0;
        while (c < self.env.cells.items.len) : (guard += 1) {
            assert(guard <= self.env.cells.items.len);
            const cell = self.env.cells.items[c];
            if (cell.kind == .root) break;
            if (cell.name == name) return self.eval_cell_val(cell);
            c = cell.next;
        }
        return null;
    }

    fn eval_cell_val(self: *Engine, cell: anytype) value.Error!?ValueId {
        assert(cell.kind != .root);
        if (cell.kind == .val) {
            assert(cell.a != value.none);
            return cell.a;
        }
        if (cell.kind == .thunk) {
            assert(cell.a != invalid);
            return try self.env.eval(cell.a, cell.b);
        }
        return null;
    }

    fn has_param_id(self: *const Engine, sid: StrId) bool {
        assert(sid != invalid);
        for (self.params_buf.items) |p| {
            if (p.name == sid) return true;
        }
        assert(self.params_buf.items.len <= self.env.cells.items.len);
        return false;
    }

    fn find_param(self: *const Engine, name: []const u8) ?ValueId {
        assert(name.len > 0);
        assert(self.env.frozen);
        for (self.params_buf.items) |p| {
            if (std.mem.eql(u8, self.env.name_text(p.name), name)) return p.val;
        }
        return null;
    }

    // ---------------------------------------------------------------- Initial & Stepping

    fn load_initial(self: *Engine) Error!?TraceResult {
        assert(self.frontier.items.len == 0);
        assert(self.obs.items.len > 0);
        self.succ_rows.clearRetainingCapacity();
        self.env.eval_init(&self.succ_rows) catch |err| {
            return try self.eval_error(err, self.obs.items[0].line, "Evaluating Init failed: ");
        };
        const total = if (self.n == 0) 0 else self.succ_rows.items.len / self.n;
        self.next.clearRetainingCapacity();
        self.matched.clearRetainingCapacity();
        var k: usize = 0;
        while (k < total) : (k += 1) {
            const r = self.succ_rows.items[k * self.n ..][0..self.n];
            if (try self.ingest_initial(r)) |err_res| return err_res;
        }
        std.mem.swap(std.ArrayList(u32), &self.frontier, &self.next);
        self.env.reset_scratch();
        return null;
    }

    fn ingest_initial(self: *Engine, r: []const ValueId) Error!?TraceResult {
        assert(r.len == self.n);
        assert(self.obs.items.len > 0);
        const line0 = self.obs.items[0].line;
        const key = self.find_matched_key(r) catch |err| {
            return try self.eval_error(err, line0, "Init state error: ");
        };
        if (self.matched.contains(key)) return null;
        const ok = self.in_model(null, r) catch |err| {
            return try self.eval_error(err, line0, "Init constraint error: ");
        };
        if (!ok) return null;
        if (self.next.items.len >= self.opts.state_limit) {
            return try make_error(
                self.gpa,
                .runtime_error,
                exit_runtime_error,
                line0,
                "Initial state count exceeds state_limit ({d}).",
                .{self.opts.state_limit},
            );
        }
        const inv = self.first_violated_inv(r) catch |err| {
            return try self.eval_error(err, line0, "Invariant evaluation failed: ");
        };
        const nd: StepNode = .{
            .parent = none_u32,
            .act = act_init,
            .obs_idx = none_u32,
            .hidden_total = 0,
            .stutter_total = 0,
            .is_stutter = false,
            .violated_inv = inv,
            .violated_line = if (inv != none_u32) line0 else 0,
        };
        const id = self.add_node(r, nd) catch |err| {
            return try self.eval_error(err, line0, "Init promotion error: ");
        };
        try self.matched.put(self.gpa, key, .{
            .pos = @intCast(self.next.items.len),
            .clean = inv == none_u32,
            .hidden = 0,
            .stutters = 0,
        });
        try self.next.append(self.gpa, id);
        return null;
    }

    fn step_obs(self: *Engine, oi: u32) Error!?TraceResult {
        assert(oi < self.obs.items.len);
        assert(self.frontier.items.len > 0 or oi == 0);
        const o = self.obs.items[oi];
        self.next.clearRetainingCapacity();
        self.matched.clearRetainingCapacity();
        if (oi == 0 and o.action == none_u32 and o.args == none_u32) {
            if (try self.match_initial_obs(oi)) |err_res| return err_res;
        } else {
            if (try self.match_direct_step(oi)) |err_res| return err_res;
        }
        // Union of matching endpoints over hidden depths 0..max_hidden_steps (not just the
        // first depth that matches): a direct match must never hide a deeper endpoint that a
        // later observation needs, or deleting an observed field could reject a valid trace.
        // `record_matched_successor` keeps the fewest hidden steps per endpoint.
        if (self.opts.max_hidden_steps > 0) {
            if (try self.bridge_hidden_steps(oi)) |err_res| return err_res;
        }
        self.env.reset_scratch();
        if (self.next.items.len == 0) {
            return try self.build_divergence(oi);
        }
        if (try self.filter_invariants(oi)) |err_res| return err_res;
        std.mem.swap(std.ArrayList(u32), &self.frontier, &self.next);
        assert(self.frontier.items.len > 0);
        return null;
    }

    fn match_initial_obs(self: *Engine, oi: u32) Error!?TraceResult {
        assert(oi == 0);
        assert(self.next.items.len == 0);
        const line = self.obs.items[oi].line;
        for (self.frontier.items) |fid| {
            const ok = self.obs_match(oi, self.row(fid)) catch |err| {
                return try self.eval_error(err, line, "Value matching error: ");
            };
            if (!ok) continue;
            if (try self.record_direct_initial_match(fid, oi)) |err_res| return err_res;
        }
        return null;
    }

    fn record_direct_initial_match(self: *Engine, nid: u32, oi: u32) Error!?TraceResult {
        assert(oi == 0);
        assert(nid < self.nodes.items.len);
        const line = self.obs.items[oi].line;
        const key = self.find_matched_key(self.row(nid)) catch |err| {
            return try self.eval_error(err, line, "Fingerprint error: ");
        };
        const nd = &self.nodes.items[nid];
        const clean = nd.violated_inv == none_u32;
        const slot_opt = self.matched.get(key);
        if (slot_opt) |existing| {
            if (!is_better_slot(existing, clean, nd.hidden_total, nd.stutter_total)) return null;
        } else if (self.next.items.len >= self.opts.state_limit) {
            return try make_error(
                self.gpa,
                .runtime_error,
                exit_runtime_error,
                line,
                "Consistent frontier exceeds state_limit ({d}) at line {d}.",
                .{ self.opts.state_limit, line },
            );
        }
        nd.obs_idx = oi;
        const new_slot: Slot = .{
            .pos = if (slot_opt) |ex| ex.pos else @intCast(self.next.items.len),
            .clean = clean,
            .hidden = nd.hidden_total,
            .stutters = nd.stutter_total,
        };
        if (slot_opt) |ex| {
            self.next.items[ex.pos] = nid;
        } else {
            try self.next.append(self.gpa, nid);
        }
        try self.matched.put(self.gpa, key, new_slot);
        return null;
    }

    fn match_direct_step(self: *Engine, oi: u32) Error!?TraceResult {
        assert(oi < self.obs.items.len);
        assert(self.next.items.len == 0);
        const o = self.obs.items[oi];
        for (self.frontier.items) |fid| {
            if (try self.expand_match_from(fid, oi, 0)) |err_res| return err_res;
            self.env.reset_scratch();
        }
        if (oi > 0 and o.action == none_u32 and o.args == none_u32) {
            for (self.frontier.items) |fid| {
                if (try self.try_stutter_match(fid, oi)) |err_res| return err_res;
                self.env.reset_scratch();
            }
        }
        return null;
    }

    fn try_stutter_match(self: *Engine, fid: u32, oi: u32) Error!?TraceResult {
        assert(fid < self.nodes.items.len);
        assert(oi < self.obs.items.len);
        const line = self.obs.items[oi].line;
        self.cur.clearRetainingCapacity();
        try self.cur.appendSlice(self.gpa, self.row(fid));
        const ok = self.obs_match(oi, self.cur.items) catch |err| {
            return try self.eval_error(err, line, "Stutter matching error: ");
        };
        if (!ok) return null;
        return self.record_matched_successor(fid, self.cur.items, act_stutter, oi, 0, true);
    }

    fn expand_match_from(
        self: *Engine,
        fid: u32,
        oi: u32,
        hidden_added: u32,
    ) Error!?TraceResult {
        assert(fid < self.nodes.items.len);
        assert(oi < self.obs.items.len);
        const o = self.obs.items[oi];
        self.cur.clearRetainingCapacity();
        try self.cur.appendSlice(self.gpa, self.row(fid));
        const s = self.cur.items;
        self.succ_rows.clearRetainingCapacity();
        self.succ_acts.clearRetainingCapacity();
        self.env.eval_next(s, &self.succ_rows, &self.succ_acts) catch |err| {
            return try self.eval_error(err, o.line, "Evaluating Next failed: ");
        };
        for (self.succ_acts.items, 0..) |ai, k| {
            const act_ok = self.action_matches_hint(ai, o) catch |err| {
                return try self.eval_error(err, o.line, "Action hint evaluation failed: ");
            };
            if (!act_ok) continue;
            const t = self.succ_rows.items[k * self.n ..][0..self.n];
            const ok = self.obs_match(oi, t) catch |err| {
                return try self.eval_error(err, o.line, "Observation match failed: ");
            };
            if (!ok) continue;
            const allowed = self.in_model(s, t) catch |err| {
                return try self.eval_error(err, o.line, "Constraint check failed: ");
            };
            if (!allowed) continue;
            const is_stut = self.same_row(s, t) catch |err| {
                return try self.eval_error(err, o.line, "State comparison failed: ");
            };
            if (try self.record_matched_successor(
                fid,
                t,
                @intCast(ai),
                oi,
                hidden_added,
                is_stut,
            )) |err_res| return err_res;
        }
        return null;
    }

    fn record_matched_successor(
        self: *Engine,
        parent: u32,
        t: []const ValueId,
        act: i32,
        oi: u32,
        hidden_added: u32,
        is_stutter: bool,
    ) Error!?TraceResult {
        assert(parent < self.nodes.items.len);
        assert(t.len == self.n);
        const line = self.obs.items[oi].line;
        const pnode = self.nodes.items[parent];
        const key = self.find_matched_key(t) catch |err| {
            return try self.eval_error(err, line, "Fingerprint error: ");
        };
        var inv = pnode.violated_inv;
        var inv_line = pnode.violated_line;
        if (inv == none_u32) {
            inv = self.first_violated_inv(t) catch |err| {
                return try self.eval_error(err, line, "Invariant evaluation failed: ");
            };
            if (inv != none_u32) inv_line = line;
        }
        const clean = inv == none_u32;
        const new_hidden = pnode.hidden_total + hidden_added;
        const new_stut = pnode.stutter_total + @intFromBool(is_stutter);
        const slot_opt = self.matched.get(key);
        if (slot_opt) |existing| {
            if (!is_better_slot(existing, clean, new_hidden, new_stut)) return null;
        } else if (self.next.items.len >= self.opts.state_limit) {
            return try make_error(
                self.gpa,
                .runtime_error,
                exit_runtime_error,
                line,
                "Consistent frontier exceeds state_limit ({d}) at line {d}.",
                .{ self.opts.state_limit, line },
            );
        }
        const nd: StepNode = .{
            .parent = parent,
            .act = act,
            .obs_idx = oi,
            .hidden_total = new_hidden,
            .stutter_total = new_stut,
            .is_stutter = is_stutter,
            .violated_inv = inv,
            .violated_line = inv_line,
        };
        const id = self.add_node(t, nd) catch |err| {
            return try self.eval_error(err, line, "State promotion error: ");
        };
        const new_slot: Slot = .{
            .pos = if (slot_opt) |ex| ex.pos else @intCast(self.next.items.len),
            .clean = clean,
            .hidden = new_hidden,
            .stutters = new_stut,
        };
        if (slot_opt) |ex| {
            self.next.items[ex.pos] = id;
        } else {
            try self.next.append(self.gpa, id);
        }
        try self.matched.put(self.gpa, key, new_slot);
        return null;
    }

    /// Bounded BFS over hidden steps from the frontier. Every depth up to `max_hidden_steps`
    /// is matched against observation `oi`, adding endpoints to the direct matches already in
    /// `next`; the search stays bounded by `hidden_state_limit` and `state_limit`.
    fn bridge_hidden_steps(self: *Engine, oi: u32) Error!?TraceResult {
        assert(self.opts.max_hidden_steps > 0);
        assert(oi < self.obs.items.len);
        const o = self.obs.items[oi];
        self.layer_a.clearRetainingCapacity();
        self.layer_b.clearRetainingCapacity();
        self.visited.clearRetainingCapacity();
        for (self.frontier.items) |fid| {
            const clean = self.nodes.items[fid].violated_inv == none_u32;
            const k = self.find_visited_key(self.row(fid), clean) catch |err| {
                return try self.eval_error(err, o.line, "Hidden BFS fingerprint error: ");
            };
            if (!self.visited.contains(k)) {
                try self.visited.put(self.gpa, k, fid);
                try self.layer_a.append(self.gpa, fid);
            }
        }
        var hidden: u32 = 1;
        while (hidden <= self.opts.max_hidden_steps) : (hidden += 1) {
            self.layer_b.clearRetainingCapacity();
            for (self.layer_a.items) |uid| {
                if (try self.expand_hidden_layer(uid, o.line)) |err_res| return err_res;
                self.env.reset_scratch();
            }
            if (self.layer_b.items.len == 0) break;
            if (oi == 0 and o.action == none_u32 and o.args == none_u32) {
                if (try self.match_hidden_layer_direct(oi, hidden)) |err_res| return err_res;
            } else {
                for (self.layer_b.items) |hid| {
                    if (try self.expand_match_from(hid, oi, 0)) |err_res| return err_res;
                    self.env.reset_scratch();
                }
            }
            std.mem.swap(std.ArrayList(u32), &self.layer_a, &self.layer_b);
        }
        return null;
    }

    fn match_hidden_layer_direct(self: *Engine, oi: u32, hidden: u32) Error!?TraceResult {
        assert(oi == 0);
        assert(hidden >= 1);
        const line = self.obs.items[oi].line;
        for (self.layer_b.items) |hid| {
            const ok = self.obs_match(oi, self.row(hid)) catch |err| {
                return try self.eval_error(err, line, "Hidden initial match error: ");
            };
            if (!ok) continue;
            if (try self.record_direct_initial_match(hid, oi)) |err_res| return err_res;
        }
        return null;
    }

    fn expand_hidden_layer(self: *Engine, uid: u32, line: u32) Error!?TraceResult {
        assert(uid < self.nodes.items.len);
        assert(line >= 1);
        self.cur.clearRetainingCapacity();
        try self.cur.appendSlice(self.gpa, self.row(uid));
        const s = self.cur.items;
        self.succ_rows.clearRetainingCapacity();
        self.succ_acts.clearRetainingCapacity();
        self.env.eval_next(s, &self.succ_rows, &self.succ_acts) catch |err| {
            return try self.eval_error(err, line, "Hidden step Next failed: ");
        };
        for (self.succ_acts.items, 0..) |ai, k| {
            const t = self.succ_rows.items[k * self.n ..][0..self.n];
            if (try self.push_hidden_state(uid, s, t, ai, line)) |err_res| return err_res;
        }
        return null;
    }

    fn push_hidden_state(
        self: *Engine,
        uid: u32,
        s: []const ValueId,
        t: []const ValueId,
        ai: u32,
        line: u32,
    ) Error!?TraceResult {
        assert(uid < self.nodes.items.len);
        assert(s.len == self.n and t.len == self.n);
        const allowed = self.in_model(s, t) catch |err| {
            return try self.eval_error(err, line, "Hidden constraint check failed: ");
        };
        if (!allowed) return null;
        const pnode = self.nodes.items[uid];
        var inv = pnode.violated_inv;
        var inv_line = pnode.violated_line;
        if (inv == none_u32) {
            inv = self.first_violated_inv(t) catch |err| {
                return try self.eval_error(err, line, "Hidden invariant check failed: ");
            };
            if (inv != none_u32) inv_line = line;
        }
        const clean = inv == none_u32;
        if (!clean) {
            const ckey = self.find_visited_key(t, true) catch |err| {
                return try self.eval_error(err, line, "Hidden visited fingerprint failed: ");
            };
            if (self.visited.contains(ckey)) return null;
        }
        const vkey = self.find_visited_key(t, clean) catch |err| {
            return try self.eval_error(err, line, "Hidden visited fingerprint failed: ");
        };
        if (self.visited.contains(vkey)) return null;
        if (self.visited.count() >= self.opts.hidden_state_limit) {
            return try make_error(
                self.gpa,
                .runtime_error,
                exit_runtime_error,
                line,
                "Hidden-step BFS exceeded hidden_state_limit ({d}) at line {d}.",
                .{ self.opts.hidden_state_limit, line },
            );
        }
        const is_stut = self.same_row(s, t) catch |err| {
            return try self.eval_error(err, line, "Hidden stutter comparison failed: ");
        };
        const nd: StepNode = .{
            .parent = uid,
            .act = @intCast(ai),
            .obs_idx = none_u32,
            .hidden_total = pnode.hidden_total + 1,
            .stutter_total = pnode.stutter_total + @intFromBool(is_stut),
            .is_stutter = is_stut,
            .violated_inv = inv,
            .violated_line = inv_line,
        };
        const nid = self.add_node(t, nd) catch |err| {
            return try self.eval_error(err, line, "Hidden state promotion failed: ");
        };
        try self.visited.put(self.gpa, vkey, nid);
        try self.layer_b.append(self.gpa, nid);
        return null;
    }

    fn filter_invariants(self: *Engine, oi: u32) Error!?TraceResult {
        assert(self.next.items.len > 0);
        assert(oi < self.obs.items.len);
        if (!self.opts.check_invariants) return null;
        var write_idx: usize = 0;
        for (self.next.items) |nid| {
            if (self.nodes.items[nid].violated_inv == none_u32) {
                self.next.items[write_idx] = nid;
                write_idx += 1;
            }
        }
        if (write_idx > 0) {
            self.next.shrinkRetainingCapacity(write_idx);
            return null;
        }
        const best = self.pick_best_node(self.next.items);
        const nd = self.nodes.items[best];
        assert(nd.violated_inv < self.env.invariants.items.len);
        const inv_name = self.env.name_text(self.env.invariants.items[nd.violated_inv].name);
        var res: TraceResult = .{
            .status = .diverged,
            .exit_code = exit_invariant,
            .lines_processed = @intCast(self.obs.items.len),
            .states_matched = oi + 1,
            .hidden_steps_used = nd.hidden_total,
            .stutter_count = nd.stutter_total,
            .diverged_line = self.obs.items[oi].line,
            .violated_invariant = try self.gpa.dupe(u8, inv_name),
            .message = try std.fmt.allocPrint(
                self.gpa,
                "Invariant {s} violated at trace line {d}.",
                .{ inv_name, self.obs.items[oi].line },
            ),
            .matched_prefix = try self.format_witness_prefix(best),
        };
        errdefer res.deinit(self.gpa);
        try self.populate_coverage(best, &res);
        return res;
    }

    // ---------------------------------------------------------------- Divergence & Coverage

    fn build_divergence(self: *Engine, oi: u32) Error!TraceResult {
        assert(oi < self.obs.items.len);
        assert(self.next.items.len == 0);
        const o = self.obs.items[oi];
        var cand_acts: std.ArrayList([]const u8) = .empty;
        errdefer free_list(self.gpa, &cand_acts);
        var best_row: std.ArrayList(ValueId) = .empty;
        defer best_row.deinit(self.gpa);
        try self.collect_divergence_candidates(oi, &best_row, &cand_acts);
        sort_and_dedup_strings(self.gpa, &cand_acts);
        var diffs: std.ArrayList(VarDiff) = .empty;
        errdefer free_diffs(self.gpa, &diffs);
        if (best_row.items.len == self.n) {
            try self.build_var_diffs(oi, best_row.items, &diffs);
        }
        const prev_best: ?u32 = if (oi > 0 and self.frontier.items.len > 0)
            self.pick_best_node(self.frontier.items)
        else
            null;
        var res: TraceResult = .{
            .status = .diverged,
            .exit_code = exit_diverged,
            .lines_processed = @intCast(self.obs.items.len),
            .states_matched = oi,
            .hidden_steps_used = if (prev_best) |pb| self.nodes.items[pb].hidden_total else 0,
            .stutter_count = if (prev_best) |pb| self.nodes.items[pb].stutter_total else 0,
            .diverged_line = o.line,
            .message = try self.format_divergence_msg(oi, cand_acts.items),
            .matched_prefix = if (prev_best) |pb| try self.format_witness_prefix(pb) else null,
            .diffs = try diffs.toOwnedSlice(self.gpa),
            .candidate_actions = try cand_acts.toOwnedSlice(self.gpa),
        };
        errdefer res.deinit(self.gpa);
        if (prev_best) |pb| try self.populate_coverage(pb, &res);
        return res;
    }

    fn collect_divergence_candidates(
        self: *Engine,
        oi: u32,
        best_row: *std.ArrayList(ValueId),
        cand_acts: *std.ArrayList([]const u8),
    ) Error!void {
        assert(oi < self.obs.items.len);
        assert(best_row.items.len == 0);
        var best_mm: usize = std.math.maxInt(usize);
        if (oi == 0 and self.obs.items[0].action == none_u32 and
            self.obs.items[0].args == none_u32)
        {
            for (self.frontier.items) |fid| {
                const r = self.row(fid);
                const mm = self.count_mismatches(oi, r) catch continue;
                if (mm < best_mm) {
                    best_mm = mm;
                    best_row.clearRetainingCapacity();
                    try best_row.appendSlice(self.gpa, r);
                }
            }
            return;
        }
        const limit = @min(self.frontier.items.len, 64);
        var idx: usize = 0;
        while (idx < limit) : (idx += 1) {
            try self.scan_divergence_from(
                self.frontier.items[idx],
                oi,
                &best_mm,
                best_row,
                cand_acts,
            );
        }
    }

    fn scan_divergence_from(
        self: *Engine,
        fid: u32,
        oi: u32,
        best_mm: *usize,
        best_row: *std.ArrayList(ValueId),
        cand_acts: *std.ArrayList([]const u8),
    ) Error!void {
        assert(fid < self.nodes.items.len);
        assert(oi < self.obs.items.len);
        self.cur.clearRetainingCapacity();
        try self.cur.appendSlice(self.gpa, self.row(fid));
        self.succ_rows.clearRetainingCapacity();
        self.succ_acts.clearRetainingCapacity();
        self.env.eval_next(self.cur.items, &self.succ_rows, &self.succ_acts) catch {
            self.env.reset_scratch();
            return;
        };
        for (self.succ_acts.items, 0..) |ai, k| {
            const a = self.env.actions.items[ai];
            const label = try std.fmt.allocPrint(
                self.gpa,
                "{s}{s}",
                .{ self.env.name_text(a.name), self.env.action_params(a) },
            );
            try cand_acts.append(self.gpa, label);
            const t = self.succ_rows.items[k * self.n ..][0..self.n];
            const mm = self.count_mismatches(oi, t) catch continue;
            if (mm < best_mm.*) {
                best_mm.* = mm;
                best_row.clearRetainingCapacity();
                for (t) |v| {
                    const pv = self.env.pool.promote(v) catch break;
                    try best_row.append(self.gpa, pv);
                }
                if (best_row.items.len != self.n) best_row.clearRetainingCapacity();
            }
        }
        self.env.reset_scratch();
    }

    fn count_mismatches(self: *Engine, oi: u32, r: []const ValueId) value.Error!usize {
        assert(oi < self.obs.items.len);
        assert(r.len == self.n);
        var mm: usize = 0;
        var k: usize = 0;
        while (k < self.n) : (k += 1) {
            const j = self.obs_val(oi, k);
            if (j == none_u32) continue;
            if (!try self.matcher.matches(j, r[k])) mm += 1;
        }
        return mm;
    }

    fn build_var_diffs(
        self: *Engine,
        oi: u32,
        r: []const ValueId,
        out: *std.ArrayList(VarDiff),
    ) Error!void {
        assert(oi < self.obs.items.len);
        assert(r.len == self.n);
        var k: usize = 0;
        while (k < self.n) : (k += 1) {
            const j = self.obs_val(oi, k);
            if (j == none_u32) continue;
            const eq = self.matcher.matches(j, r[k]) catch false;
            if (eq) continue;
            var exp_buf: std.ArrayList(u8) = .empty;
            defer exp_buf.deinit(self.gpa);
            self.env.pool.format_value(r[k], &exp_buf) catch return error.OutOfMemory;
            const vname = try self.gpa.dupe(u8, self.env.name_text(self.env.vars.items[k]));
            errdefer self.gpa.free(vname);
            const expected = try exp_buf.toOwnedSlice(self.gpa);
            errdefer self.gpa.free(expected);
            const observed = try self.gpa.dupe(u8, self.doc.raw(j));
            errdefer self.gpa.free(observed);
            try out.append(self.gpa, .{
                .variable = vname,
                .expected = expected,
                .observed = observed,
            });
        }
    }

    fn format_divergence_msg(
        self: *const Engine,
        oi: u32,
        cands: []const []const u8,
    ) Error![]u8 {
        assert(oi < self.obs.items.len);
        const o = self.obs.items[oi];
        assert(o.line >= 1);
        if (oi == 0 and o.action == none_u32) {
            if (self.opts.max_hidden_steps > 0) {
                return std.fmt.allocPrint(
                    self.gpa,
                    "Trace diverged at line {d}: no initial state matched " ++
                        "(hidden step budget {d} exhausted).",
                    .{ o.line, self.opts.max_hidden_steps },
                );
            }
            return std.fmt.allocPrint(
                self.gpa,
                "Trace diverged at line {d}: observation does not match any Init state.",
                .{o.line},
            );
        }
        if (o.action != none_u32) {
            return std.fmt.allocPrint(
                self.gpa,
                "Trace diverged at line {d}: no transition via action '{s}' matched " ++
                    "({d} candidate actions enabled, max_hidden_steps={d}).",
                .{ o.line, self.doc.str(o.action), cands.len, self.opts.max_hidden_steps },
            );
        }
        if (self.opts.max_hidden_steps > 0) {
            return std.fmt.allocPrint(
                self.gpa,
                "Trace diverged at line {d}: no reachable successor matched within " ++
                    "max_hidden_steps={d} ({d} direct candidate actions enabled).",
                .{ o.line, self.opts.max_hidden_steps, cands.len },
            );
        }
        return std.fmt.allocPrint(
            self.gpa,
            "Trace diverged at line {d}: no Next transition matched ({d} candidate actions).",
            .{ o.line, cands.len },
        );
    }

    fn finish_ok(self: *Engine) Error!TraceResult {
        assert(self.frontier.items.len > 0);
        assert(self.obs.items.len > 0);
        const best = self.pick_best_node(self.frontier.items);
        const nd = self.nodes.items[best];
        var res: TraceResult = .{
            .status = .ok,
            .exit_code = exit_ok,
            .lines_processed = @intCast(self.obs.items.len),
            .states_matched = @intCast(self.obs.items.len),
            .hidden_steps_used = nd.hidden_total,
            .stutter_count = nd.stutter_total,
            .matched_prefix = try self.format_witness_prefix(best),
        };
        errdefer res.deinit(self.gpa);
        try self.populate_coverage(best, &res);
        try self.apply_coverage_gates(&res);
        return res;
    }

    fn apply_coverage_gates(self: *const Engine, res: *TraceResult) Error!void {
        assert(res.status == .ok);
        assert(res.exit_code == 0);
        if (self.opts.require_all_actions and res.missing_actions.len > 0) {
            res.status = .coverage_failed;
            res.exit_code = exit_coverage_failed;
            res.message = try std.fmt.allocPrint(
                self.gpa,
                "Action coverage gate failed: {d} spec action(s) not exercised (e.g. '{s}').",
                .{ res.missing_actions.len, res.missing_actions[0] },
            );
            return;
        }
        if (self.opts.require_all_fields and res.missing_fields.len > 0) {
            res.status = .coverage_failed;
            res.exit_code = exit_coverage_failed;
            res.message = try std.fmt.allocPrint(
                self.gpa,
                "Field coverage gate failed: {d} spec variable(s) omitted on at least one row " ++
                    "(e.g. '{s}').",
                .{ res.missing_fields.len, res.missing_fields[0] },
            );
            return;
        }
        if (self.opts.max_stutters) |max_s| {
            if (res.stutter_count > max_s) {
                res.status = .coverage_failed;
                res.exit_code = exit_coverage_failed;
                res.message = try std.fmt.allocPrint(
                    self.gpa,
                    "Stutter gate failed: trace had {d} stutter step(s), max_stutters={d}.",
                    .{ res.stutter_count, max_s },
                );
            }
        }
    }

    fn populate_coverage(self: *const Engine, leaf: u32, res: *TraceResult) Error!void {
        assert(leaf < self.nodes.items.len);
        assert(self.field_seen.items.len == self.n);
        var covered_a: std.ArrayList([]const u8) = .empty;
        errdefer free_list(self.gpa, &covered_a);
        var cur = leaf;
        var guard: usize = 0;
        while (cur != none_u32) : (guard += 1) {
            assert(guard <= self.nodes.items.len);
            const nd = self.nodes.items[cur];
            if (nd.act >= 0) {
                const a = self.env.actions.items[@intCast(nd.act)];
                try covered_a.append(
                    self.gpa,
                    try self.gpa.dupe(u8, self.env.name_text(a.name)),
                );
            }
            cur = nd.parent;
        }
        sort_and_dedup_strings(self.gpa, &covered_a);

        var all_a: std.ArrayList([]const u8) = .empty;
        defer free_list(self.gpa, &all_a);
        for (self.env.actions.items) |a| {
            try all_a.append(self.gpa, try self.gpa.dupe(u8, self.env.name_text(a.name)));
        }
        sort_and_dedup_strings(self.gpa, &all_a);

        var missing_a: std.ArrayList([]const u8) = .empty;
        errdefer free_list(self.gpa, &missing_a);
        for (all_a.items) |name| {
            if (!contains_sorted(covered_a.items, name)) {
                try missing_a.append(self.gpa, try self.gpa.dupe(u8, name));
            }
        }
        res.covered_actions = try covered_a.toOwnedSlice(self.gpa);
        res.missing_actions = try missing_a.toOwnedSlice(self.gpa);
        try self.populate_field_coverage(res);
    }

    fn populate_field_coverage(self: *const Engine, res: *TraceResult) Error!void {
        assert(self.field_seen.items.len == self.n);
        assert(self.field_omitted.items.len == self.n);
        assert(res.covered_fields.len == 0);
        var cov: std.ArrayList([]const u8) = .empty;
        errdefer free_list(self.gpa, &cov);
        var miss: std.ArrayList([]const u8) = .empty;
        errdefer free_list(self.gpa, &miss);
        for (self.env.vars.items, 0..) |v, k| {
            const dup = try self.gpa.dupe(u8, self.env.name_text(v));
            const is_cov = if (self.opts.require_all_fields)
                self.field_seen.items[k] and !self.field_omitted.items[k]
            else
                self.field_seen.items[k];
            if (is_cov) {
                try cov.append(self.gpa, dup);
            } else {
                try miss.append(self.gpa, dup);
            }
        }
        sort_and_dedup_strings(self.gpa, &cov);
        sort_and_dedup_strings(self.gpa, &miss);
        res.covered_fields = try cov.toOwnedSlice(self.gpa);
        res.missing_fields = try miss.toOwnedSlice(self.gpa);
    }

    fn pick_best_node(self: *const Engine, list: []const u32) u32 {
        assert(list.len > 0);
        var best = list[0];
        var best_nd = self.nodes.items[best];
        for (list[1..]) |nid| {
            const nd = self.nodes.items[nid];
            const better_clean = (nd.violated_inv == none_u32) and
                (best_nd.violated_inv != none_u32);
            const same_clean = (nd.violated_inv == none_u32) ==
                (best_nd.violated_inv == none_u32);
            const better_cost = same_clean and (nd.hidden_total < best_nd.hidden_total or
                (nd.hidden_total == best_nd.hidden_total and
                    nd.stutter_total < best_nd.stutter_total));
            if (better_clean or better_cost) {
                best = nid;
                best_nd = nd;
            }
        }
        assert(best < self.nodes.items.len);
        return best;
    }

    fn format_witness_prefix(self: *Engine, leaf: u32) Error![]u8 {
        assert(leaf < self.nodes.items.len);
        var chain: std.ArrayList(u32) = .empty;
        defer chain.deinit(self.gpa);
        var cur = leaf;
        var guard: usize = 0;
        while (cur != none_u32) : (guard += 1) {
            assert(guard <= self.nodes.items.len);
            try chain.append(self.gpa, cur);
            cur = self.nodes.items[cur].parent;
        }
        std.mem.reverse(u32, chain.items);
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(self.gpa);
        const cap = @min(chain.items.len, prefix_states_cap);
        var prev_row: ?[]const ValueId = null;
        var i: usize = 0;
        while (i < cap) : (i += 1) {
            const nid = chain.items[i];
            const nd = self.nodes.items[nid];
            const r = self.row(nid);
            try self.write_prefix_state(
                &out,
                i + 1,
                nd,
                r,
                if (self.opts.diff_trace) prev_row else null,
            );
            prev_row = r;
        }
        if (chain.items.len > cap) {
            try out.print(
                self.gpa,
                "... ({d} more states omitted)\n",
                .{chain.items.len - cap},
            );
        }
        return out.toOwnedSlice(self.gpa);
    }

    fn write_prefix_state(
        self: *Engine,
        out: *std.ArrayList(u8),
        step_num: usize,
        nd: StepNode,
        r: []const ValueId,
        prev: ?[]const ValueId,
    ) Error!void {
        assert(step_num >= 1);
        assert(r.len == self.n);
        if (nd.act == act_init) {
            try out.print(self.gpa, "State {d}: <Initial predicate>", .{step_num});
        } else if (nd.act == act_stutter) {
            try out.print(self.gpa, "State {d}: <Stuttering>", .{step_num});
        } else {
            const a = self.env.actions.items[@intCast(nd.act)];
            try out.print(self.gpa, "State {d}: <{s}{s}>", .{
                step_num,
                self.env.name_text(a.name),
                self.env.action_params(a),
            });
        }
        if (nd.obs_idx == none_u32) {
            try out.appendSlice(self.gpa, " [hidden]\n");
        } else {
            try out.print(self.gpa, " [line {d}]\n", .{self.obs.items[nd.obs_idx].line});
        }
        var changed: usize = 0;
        for (self.env.vars.items, 0..) |v, k| {
            if (prev) |pr| {
                const same = self.env.pool.value_eq(r[k], pr[k]) catch false;
                if (same) continue;
            }
            changed += 1;
            try out.print(self.gpa, "  /\\ {s} = ", .{self.env.name_text(v)});
            self.env.pool.format_value(r[k], out) catch return error.OutOfMemory;
            try out.append(self.gpa, '\n');
        }
        if (prev != null and changed == 0) {
            try out.appendSlice(self.gpa, "  (unchanged)\n");
        }
    }

    fn eval_error(
        self: *const Engine,
        err: value.Error,
        line: u32,
        prefix: []const u8,
    ) Error!TraceResult {
        assert(prefix.len > 0);
        if (err == error.OutOfMemory) return error.OutOfMemory;
        const txt = self.env.error_text();
        var r = try make_error(
            self.gpa,
            .runtime_error,
            exit_runtime_error,
            line,
            "{s}{s}",
            .{ prefix, if (txt.len > 0) txt else @errorName(err) },
        );
        r.lines_processed = @intCast(self.obs.items.len);
        assert(r.exit_code == exit_runtime_error);
        return r;
    }
};

fn is_envelope_key(key: []const u8) bool {
    assert(key.len <= std.math.maxInt(u32));
    const ok = std.mem.eql(u8, key, "action") or
        std.mem.eql(u8, key, "args") or
        std.mem.eql(u8, key, "state") or
        std.mem.eql(u8, key, "$type");
    assert(!ok or key.len >= 4);
    return ok;
}

fn is_better_slot(existing: Slot, clean: bool, hidden: u32, stutters: u32) bool {
    assert(existing.pos < none_u32);
    if (clean and !existing.clean) return true;
    if (!clean and existing.clean) return false;
    if (hidden < existing.hidden) return true;
    if (hidden > existing.hidden) return false;
    const better = stutters < existing.stutters;
    assert(hidden == existing.hidden);
    return better;
}

fn less_str(_: void, a: []const u8, b: []const u8) bool {
    assert(a.len <= std.math.maxInt(u32));
    assert(b.len <= std.math.maxInt(u32));
    return std.mem.order(u8, a, b) == .lt;
}

fn sort_and_dedup_strings(gpa: Allocator, list: *std.ArrayList([]const u8)) void {
    assert(list.items.len <= std.math.maxInt(u32));
    if (list.items.len <= 1) return;
    std.mem.sort([]const u8, list.items, {}, less_str);
    var write: usize = 1;
    var read: usize = 1;
    while (read < list.items.len) : (read += 1) {
        if (std.mem.eql(u8, list.items[read], list.items[write - 1])) {
            gpa.free(list.items[read]);
        } else {
            list.items[write] = list.items[read];
            write += 1;
        }
    }
    list.shrinkRetainingCapacity(write);
    assert(list.items.len >= 1);
}

fn contains_sorted(list: []const []const u8, needle: []const u8) bool {
    assert(list.len <= std.math.maxInt(u32));
    assert(needle.len <= std.math.maxInt(u32));
    for (list) |s| {
        if (std.mem.eql(u8, s, needle)) return true;
    }
    return false;
}

fn free_list(gpa: Allocator, list: *std.ArrayList([]const u8)) void {
    assert(list.items.len <= std.math.maxInt(u32));
    for (list.items) |s| gpa.free(s);
    list.deinit(gpa);
    list.* = .empty;
    assert(list.items.len == 0);
}

fn free_diffs(gpa: Allocator, list: *std.ArrayList(VarDiff)) void {
    assert(list.items.len <= std.math.maxInt(u32));
    for (list.items) |d| {
        gpa.free(d.variable);
        gpa.free(d.expected);
        gpa.free(d.observed);
    }
    list.deinit(gpa);
    list.* = .empty;
    assert(list.items.len == 0);
}

// ==================================================================== Unit Tests

const testing = std.testing;

const counter_tla =
    \\---- MODULE Counter ----
    \\EXTENDS Naturals
    \\VARIABLES x, y
    \\Init == x = 0 /\ y = 0
    \\IncX == x < 3 /\ x' = x + 1 /\ y' = y
    \\IncY == y < 2 /\ y' = y + 1 /\ x' = x
    \\Reset == x = 3 /\ x' = 0 /\ y' = 0
    \\Next == IncX \/ IncY \/ Reset
    \\Safe == x <= 3 /\ y <= 2
    \\Tight == x <= 1
    \\====
;

const counter_cfg =
    \\INIT Init
    \\NEXT Next
    \\INVARIANT Safe
;

const set_rec_tla =
    \\---- MODULE SetRec ----
    \\EXTENDS Naturals, Sequences
    \\CONSTANTS m1, m2
    \\VARIABLES s, r, q
    \\Init == s = {m1} /\ r = [a |-> 1, b |-> "hi"] /\ q = <<1, 2>>
    \\Add == s' = s \union {m2} /\ r' = [r EXCEPT !.a = 2] /\ q' = Append(q, 3)
    \\Next == Add
    \\====
;

const set_rec_cfg =
    \\CONSTANTS m1 = m1 m2 = m2
    \\INIT Init
    \\NEXT Next
;

const param_tla =
    \\---- MODULE ParamAct ----
    \\EXTENDS Naturals
    \\VARIABLES bag
    \\Init == bag = {}
    \\Put(p, v) == p \notin bag /\ bag' = bag \union {p} /\ v \in {10, 20}
    \\Next == \E p \in {1, 2}, v \in {10, 20} : Put(p, v)
    \\====
;

const param_cfg =
    \\INIT Init
    \\NEXT Next
;

test "trace: valid full trace with action hints and formatters" {
    const gpa = testing.allocator;
    const ndjson =
        \\{"x": 0, "y": 0}
        \\{"action": "IncX", "state": {"x": 1, "y": 0}}
        \\{"action": "IncY", "state": {"x": 1, "y": 1}}
        \\{"action": "IncX", "x": 2, "y": 1}
    ;
    var res = validate_ndjson(gpa, .failing, counter_tla, counter_cfg, ndjson, .{});
    defer res.deinit(gpa);
    try testing.expectEqual(TraceStatus.ok, res.status);
    try testing.expectEqual(@as(u8, 0), res.exit_code);
    try testing.expectEqual(@as(u32, 4), res.lines_processed);
    try testing.expectEqual(@as(u32, 4), res.states_matched);
    try testing.expectEqual(@as(u32, 0), res.hidden_steps_used);
    try testing.expectEqual(@as(u32, 0), res.stutter_count);
    try testing.expectEqual(@as(u32, 0), res.diverged_line);
    try testing.expectEqual(@as(usize, 2), res.covered_actions.len);
    try testing.expectEqual(@as(usize, 1), res.missing_actions.len);
    try testing.expectEqualStrings("Reset", res.missing_actions[0]);

    const txt = try format_text(gpa, &res);
    defer gpa.free(txt);
    try testing.expect(std.mem.indexOf(u8, txt, "Trace validation: ok") != null);

    const js = try format_json(gpa, &res);
    defer gpa.free(js);
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, js, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("ok", parsed.value.object.get("status").?.string);
    try testing.expectEqual(@as(i64, 4), parsed.value.object.get("states_matched").?.integer);
}

test "trace: partial state observations and typed JSON ($set, $model, $type, partial record)" {
    const gpa = testing.allocator;
    const ndjson =
        \\{"s": {"$set": [{"$model": "m1"}]}, "r": {"a": 1, "...": true}}
        \\{"s": {"$type": "set", "value": ["m1", "m2"]}, "q": [1, 2, 3]}
    ;
    var res = validate_ndjson(gpa, .failing, set_rec_tla, set_rec_cfg, ndjson, .{});
    defer res.deinit(gpa);
    try testing.expectEqual(TraceStatus.ok, res.status);
    try testing.expectEqual(@as(u32, 2), res.states_matched);
    try testing.expectEqual(@as(usize, 3), res.covered_fields.len);
    try testing.expectEqual(@as(usize, 0), res.missing_fields.len);
}

test "trace: parameterized action args array and object hints" {
    const gpa = testing.allocator;
    const ok_ndjson =
        \\{"bag": {"$set": []}}
        \\{"action": "Put", "args": [1, 10], "state": {"bag": {"$set": [1]}}}
        \\{"action": "Put", "args": {"p": 2, "v": 20}, "state": {"bag": {"$set": [1, 2]}}}
    ;
    var ok = validate_ndjson(gpa, .failing, param_tla, param_cfg, ok_ndjson, .{});
    defer ok.deinit(gpa);
    try testing.expectEqual(TraceStatus.ok, ok.status);
    try testing.expectEqual(@as(u32, 3), ok.states_matched);

    const bad_ndjson =
        \\{"bag": {"$set": []}}
        \\{"action": "Put", "args": [2, 10], "state": {"bag": {"$set": [1]}}}
    ;
    var bad = validate_ndjson(gpa, .failing, param_tla, param_cfg, bad_ndjson, .{});
    defer bad.deinit(gpa);
    try testing.expectEqual(TraceStatus.diverged, bad.status);
    try testing.expectEqual(@as(u32, 2), bad.diverged_line);
}

test "trace: diverged trace pinpoints 1-based line, variable diff, and candidate actions" {
    const gpa = testing.allocator;
    const ndjson =
        \\{"x": 0, "y": 0}
        \\
        \\{"x": 1, "y": 0}
        \\{"x": 99, "y": 0}
    ;
    var res = validate_ndjson(gpa, .failing, counter_tla, counter_cfg, ndjson, .{});
    defer res.deinit(gpa);
    try testing.expectEqual(TraceStatus.diverged, res.status);
    try testing.expectEqual(exit_diverged, res.exit_code);
    try testing.expectEqual(@as(u32, 4), res.diverged_line);
    try testing.expectEqual(@as(u32, 2), res.states_matched);
    try testing.expect(res.diffs.len >= 1);
    try testing.expectEqualStrings("x", res.diffs[0].variable);
    try testing.expectEqualStrings("99", res.diffs[0].observed);
    try testing.expect(res.candidate_actions.len >= 2);
    try testing.expect(res.matched_prefix != null);

    const txt = try format_text(gpa, &res);
    defer gpa.free(txt);
    try testing.expect(std.mem.indexOf(u8, txt, "Diverged at line: 4") != null);
    try testing.expect(std.mem.indexOf(u8, txt, "Variable diffs:") != null);
}

test "trace: hidden-step bridging succeeds within budget and fails when exhausted" {
    const gpa = testing.allocator;
    const ndjson =
        \\{"x": 0, "y": 0}
        \\{"x": 3, "y": 0}
    ;
    var fail_res = validate_ndjson(
        gpa,
        .failing,
        counter_tla,
        counter_cfg,
        ndjson,
        .{ .max_hidden_steps = 1 },
    );
    defer fail_res.deinit(gpa);
    try testing.expectEqual(TraceStatus.diverged, fail_res.status);
    try testing.expectEqual(@as(u32, 2), fail_res.diverged_line);

    var ok_res = validate_ndjson(
        gpa,
        .failing,
        counter_tla,
        counter_cfg,
        ndjson,
        .{ .max_hidden_steps = 2 },
    );
    defer ok_res.deinit(gpa);
    try testing.expectEqual(TraceStatus.ok, ok_res.status);
    try testing.expectEqual(@as(u32, 2), ok_res.states_matched);
    try testing.expectEqual(@as(u32, 2), ok_res.hidden_steps_used);
}

test "trace: invariant checking across matched trace" {
    const gpa = testing.allocator;
    const tight_cfg =
        \\INIT Init
        \\NEXT Next
        \\INVARIANT Tight
    ;
    const ndjson =
        \\{"x": 0, "y": 0}
        \\{"x": 1, "y": 0}
        \\{"x": 2, "y": 0}
    ;
    var viol = validate_ndjson(
        gpa,
        .failing,
        counter_tla,
        tight_cfg,
        ndjson,
        .{ .check_invariants = true },
    );
    defer viol.deinit(gpa);
    try testing.expectEqual(TraceStatus.diverged, viol.status);
    try testing.expectEqual(exit_invariant, viol.exit_code);
    try testing.expectEqual(@as(u32, 3), viol.diverged_line);
    try testing.expectEqualStrings("Tight", viol.violated_invariant.?);

    var skip = validate_ndjson(
        gpa,
        .failing,
        counter_tla,
        tight_cfg,
        ndjson,
        .{ .check_invariants = false },
    );
    defer skip.deinit(gpa);
    try testing.expectEqual(TraceStatus.ok, skip.status);
}

test "trace: coverage gates (require_all_actions, require_all_fields, max_stutters)" {
    const gpa = testing.allocator;
    const partial_trace =
        \\{"x": 0}
        \\{"x": 1}
    ;
    var act_fail = validate_ndjson(
        gpa,
        .failing,
        counter_tla,
        counter_cfg,
        partial_trace,
        .{ .require_all_actions = true },
    );
    defer act_fail.deinit(gpa);
    try testing.expectEqual(TraceStatus.coverage_failed, act_fail.status);
    try testing.expectEqual(exit_coverage_failed, act_fail.exit_code);
    try testing.expect(act_fail.missing_actions.len > 0);

    var fld_fail = validate_ndjson(
        gpa,
        .failing,
        counter_tla,
        counter_cfg,
        partial_trace,
        .{ .require_all_fields = true },
    );
    defer fld_fail.deinit(gpa);
    try testing.expectEqual(TraceStatus.coverage_failed, fld_fail.status);
    try testing.expectEqual(@as(usize, 1), fld_fail.missing_fields.len);
    try testing.expectEqualStrings("y", fld_fail.missing_fields[0]);

    // Alternating omissions across rows must still fail --require-all-fields.
    const alt_trace =
        \\{"x": 0}
        \\{"y": 0}
    ;
    var alt_fail = validate_ndjson(
        gpa,
        .failing,
        counter_tla,
        counter_cfg,
        alt_trace,
        .{ .require_all_fields = true },
    );
    defer alt_fail.deinit(gpa);
    try testing.expectEqual(TraceStatus.coverage_failed, alt_fail.status);
    try testing.expectEqual(@as(usize, 2), alt_fail.missing_fields.len);
    try testing.expectEqual(@as(usize, 0), alt_fail.covered_fields.len);

    const stutter_trace =
        \\{"x": 0, "y": 0}
        \\{"x": 0, "y": 0}
        \\{"x": 0, "y": 0}
        \\{"x": 1, "y": 0}
    ;
    var stut_fail = validate_ndjson(
        gpa,
        .failing,
        counter_tla,
        counter_cfg,
        stutter_trace,
        .{ .max_stutters = 1 },
    );
    defer stut_fail.deinit(gpa);
    try testing.expectEqual(TraceStatus.coverage_failed, stut_fail.status);
    try testing.expectEqual(@as(u32, 2), stut_fail.stutter_count);

    const full =
        \\{"x": 0, "y": 0}
        \\{"action": "IncX", "state": {"x": 1, "y": 0}}
        \\{"action": "IncY", "state": {"x": 1, "y": 1}}
        \\{"action": "IncX", "state": {"x": 2, "y": 1}}
        \\{"action": "IncX", "state": {"x": 3, "y": 1}}
        \\{"action": "Reset", "state": {"x": 0, "y": 0}}
    ;
    var full_ok = validate_ndjson(gpa, .failing, counter_tla, counter_cfg, full, .{
        .require_all_actions = true,
        .require_all_fields = true,
        .max_stutters = 0,
    });
    defer full_ok.deinit(gpa);
    try testing.expectEqual(TraceStatus.ok, full_ok.status);
    try testing.expectEqual(@as(usize, 3), full_ok.covered_actions.len);
    try testing.expectEqual(@as(usize, 0), full_ok.missing_actions.len);
    try testing.expectEqual(@as(usize, 2), full_ok.covered_fields.len);
    try testing.expectEqual(@as(usize, 0), full_ok.missing_fields.len);
}

test "trace: malformed JSON and spec errors return clean diagnostics" {
    const gpa = testing.allocator;
    const bad_json =
        \\{"x": 0, "y": 0}
        \\{"x": 1, BAD}
    ;
    var parse_res = validate_ndjson(gpa, .failing, counter_tla, counter_cfg, bad_json, .{});
    defer parse_res.deinit(gpa);
    try testing.expectEqual(TraceStatus.parse_error, parse_res.status);
    try testing.expectEqual(exit_parse_error, parse_res.exit_code);
    try testing.expectEqual(@as(u32, 2), parse_res.diverged_line);

    var spec_res = validate_ndjson(
        gpa,
        .failing,
        "not a tla module",
        counter_cfg,
        "{\"x\": 0}",
        .{},
    );
    defer spec_res.deinit(gpa);
    try testing.expectEqual(TraceStatus.spec_error, spec_res.status);
    try testing.expectEqual(exit_spec_error, spec_res.exit_code);
}

test "trace: hidden-step invariant violation is caught" {
    const gpa = testing.allocator;
    const tight_cfg =
        \\INIT Init
        \\NEXT Next
        \\INVARIANT Tight
    ;
    const ndjson =
        \\{"x": 0, "y": 0}
        \\{"x": 3, "y": 0}
    ;
    var res = validate_ndjson(
        gpa,
        .failing,
        counter_tla,
        tight_cfg,
        ndjson,
        .{ .max_hidden_steps = 2, .check_invariants = true },
    );
    defer res.deinit(gpa);
    try testing.expectEqual(TraceStatus.diverged, res.status);
    try testing.expectEqual(exit_invariant, res.exit_code);
    try testing.expectEqualStrings("Tight", res.violated_invariant.?);
}

test "trace: $fcn encoding, JSON escapes, unknown variable, and empty trace" {
    const gpa = testing.allocator;
    const fcn_tla =
        \\---- MODULE FcnMod ----
        \\EXTENDS Naturals
        \\VARIABLES f, msg
        \\Init == f = [i \in {1, 2} |-> i * 10] /\ msg = "A"
        \\Next == f' = [f EXCEPT ![1] = 99] /\ msg' = "B"
        \\====
    ;
    const fcn_cfg = "INIT Init\nNEXT Next\n";
    const ok_ndjson =
        \\{"f": {"$fcn": [[1, 10], [2, 20]]}, "msg": "\u0041"}
        \\{"f": {"1": 99, "2": 20}, "msg": "B"}
    ;
    var ok = validate_ndjson(gpa, .failing, fcn_tla, fcn_cfg, ok_ndjson, .{ .diff_trace = false });
    defer ok.deinit(gpa);
    try testing.expectEqual(TraceStatus.ok, ok.status);
    try testing.expectEqual(@as(u32, 2), ok.states_matched);

    var unk = validate_ndjson(gpa, .failing, counter_tla, counter_cfg, "{\"nope\": 1}", .{});
    defer unk.deinit(gpa);
    try testing.expectEqual(TraceStatus.parse_error, unk.status);
    try testing.expectEqual(@as(u32, 1), unk.diverged_line);

    var empty = validate_ndjson(gpa, .failing, counter_tla, counter_cfg, "   \n\n  ", .{});
    defer empty.deinit(gpa);
    try testing.expectEqual(TraceStatus.parse_error, empty.status);
    try testing.expectEqual(exit_parse_error, empty.exit_code);
}

/// `examples/competitors/tla-next/tests/fixtures/tlc-continue/Continue.tla` and `Continue.cfg`.
const continue_tla =
    \\---- MODULE Continue ----
    \\EXTENDS Naturals
    \\VARIABLES x,y
    \\Init == x = 1 /\ y = 1
    \\Next == /\ x' = x + 1
    \\        /\ \/ /\ x = 1
    \\              /\ y' \in {1,2}
    \\           \/ /\ UNCHANGED y
    \\Inv1 == y < 2
    \\Inv2 == x < 30
    \\Constraint == Inv1 /\ Inv2
    \\====
;

const continue_cfg =
    \\INIT Init
    \\NEXT Next
    \\CONSTRAINT Constraint
    \\INVARIANT Inv1
    \\INVARIANT Inv2
;

/// Renders three observations of `Continue` (`y = 1`, `x` = 1, 3, 5); bit `2*i` of `drop`
/// deletes `x` from observation `i` and bit `2*i + 1` deletes `y`.
fn continue_obs_trace(buf: []u8, drop: u32) []const u8 {
    assert(drop < 64);
    assert(buf.len >= 128);
    const xs = [3]u8{ '1', '3', '5' };
    var w: std.Io.Writer = .fixed(buf);
    for (xs, 0..) |xv, i| {
        const sh: u5 = @intCast(2 * i);
        const keep_x = (drop >> sh) & 1 == 0;
        const keep_y = (drop >> (sh + 1)) & 1 == 0;
        w.writeAll("{") catch unreachable;
        if (keep_x) w.print("\"x\": {c}", .{xv}) catch unreachable;
        if (keep_x and keep_y) w.writeAll(", ") catch unreachable;
        if (keep_y) w.writeAll("\"y\": 1") catch unreachable;
        w.writeAll("}\n") catch unreachable;
    }
    return w.buffered();
}

test "trace: hidden-step matching is monotone under observation field deletion (Continue)" {
    const gpa = testing.allocator;
    var buf: [256]u8 = undefined;
    // Accepted base trace: 1 -> 2 -> 3 -> 4 -> 5 with one hidden step between observations.
    var base = validate_ndjson(gpa, .failing, continue_tla, continue_cfg, continue_obs_trace(
        &buf,
        0,
    ), .{ .max_hidden_steps = 1 });
    defer base.deinit(gpa);
    try testing.expectEqual(TraceStatus.ok, base.status);
    try testing.expectEqual(@as(u32, 2), base.hidden_steps_used);
    // Astra's repro: deleting only `x` from observation 2 used to diverge at line 3, because
    // the direct match x = 2 hid the one-hidden-step endpoint x = 3.
    var no_x2 = validate_ndjson(gpa, .failing, continue_tla, continue_cfg, continue_obs_trace(
        &buf,
        1 << 2,
    ), .{ .max_hidden_steps = 1 });
    defer no_x2.deinit(gpa);
    try testing.expectEqual(TraceStatus.ok, no_x2.status);
    try testing.expectEqual(@as(u8, 0), no_x2.exit_code);
    try testing.expectEqual(@as(u32, 2), no_x2.hidden_steps_used);
    // Every field-deletion pattern (coverage gates off) must keep the trace accepted.
    var drop: u32 = 0;
    while (drop < 64) : (drop += 1) {
        var res = validate_ndjson(gpa, .failing, continue_tla, continue_cfg, continue_obs_trace(
            &buf,
            drop,
        ), .{ .max_hidden_steps = 1 });
        defer res.deinit(gpa);
        if (res.status != .ok) std.debug.print("field-deletion pattern {d} rejected\n", .{drop});
        try testing.expectEqual(TraceStatus.ok, res.status);
        try testing.expect(res.hidden_steps_used <= 2);
    }
    // The budget still binds: x = 1 -> 5 needs three hidden steps, not one.
    var gap = validate_ndjson(gpa, .failing, continue_tla, continue_cfg,
        \\{"x": 1, "y": 1}
        \\{"x": 5}
    , .{ .max_hidden_steps = 1 });
    defer gap.deinit(gpa);
    try testing.expectEqual(TraceStatus.diverged, gap.status);
}

test "trace: v0123 args hints (#38) and hidden-step clean-path dedup" {
    const gpa = testing.allocator;
    const arg_tla =
        \\---- MODULE ArgHint ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Bump(d) == x < 4 /\ x' = x + d
        \\Next == \E d \in {1, 2} : Bump(d)
        \\====
    ;
    const arg_cfg = "INIT Init\nNEXT Next\n";
    var r1 = validate_ndjson(gpa, .failing, arg_tla, arg_cfg,
        \\{"state":{"x":0}}
        \\{"action":"Bump","args":[2],"state":{"x":2}}
        \\{"action":"Bump","args":{"d":1},"state":{"x":3}}
    , .{});
    defer r1.deinit(gpa);
    try testing.expectEqual(TraceStatus.ok, r1.status);
    try testing.expectEqual(@as(u8, 0), r1.exit_code);

    const hid_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    const hid_trace =
        \\{"state":{"x":0}}
        \\{"state":{"x":4}}
    ;
    const hid_a =
        \\---- MODULE HidA ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == (x = 0 /\ x' = 1) \/ (x = 0 /\ x' = 2)
        \\  \/ ((x = 1 \/ x = 2) /\ x' = 3) \/ (x = 3 /\ x' = 4)
        \\Inv == x # 1
        \\====
    ;
    const hid_b =
        \\---- MODULE HidB ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == (x = 0 /\ x' = 2) \/ (x = 0 /\ x' = 1)
        \\  \/ ((x = 1 \/ x = 2) /\ x' = 3) \/ (x = 3 /\ x' = 4)
        \\Inv == x # 1
        \\====
    ;
    var ra = validate_ndjson(gpa, .failing, hid_a, hid_cfg, hid_trace, .{ .max_hidden_steps = 2 });
    defer ra.deinit(gpa);
    try testing.expectEqual(TraceStatus.ok, ra.status);
    var rb = validate_ndjson(gpa, .failing, hid_b, hid_cfg, hid_trace, .{ .max_hidden_steps = 2 });
    defer rb.deinit(gpa);
    try testing.expectEqual(TraceStatus.ok, rb.status);
}
