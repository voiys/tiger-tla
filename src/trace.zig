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
const eval = @import("eval.zig");
const json_doc = @import("json_doc.zig");
const json_parse = @import("json_parse.zig");
const trace_engine = @import("trace_engine.zig");
const trace_format = @import("trace_format.zig");
const trace_model = @import("trace_model.zig");
const trace_parse = @import("trace_parse.zig");
const trace_types = @import("trace_types.zig");

const Allocator = std.mem.Allocator;
const ModelEnv = eval.ModelEnv;
const JsonDoc = json_doc.JsonDoc;
const Engine = trace_engine.Engine;
const TraceModel = trace_model.TraceModel;
const load_spec_buffers = trace_model.load_spec_buffers;
const make_error = trace_types.make_error;
const oom_result = trace_types.oom_result;
const parse_opts = trace_parse.parse_opts;
const failure_message = trace_parse.failure_message;

pub const Error = trace_types.Error;
pub const exit_ok = trace_types.exit_ok;
pub const exit_invariant = trace_types.exit_invariant;
pub const exit_diverged = trace_types.exit_diverged;
pub const exit_parse_error = trace_types.exit_parse_error;
pub const exit_coverage_failed = trace_types.exit_coverage_failed;
pub const exit_spec_error = trace_types.exit_spec_error;
pub const exit_cfg_error = trace_types.exit_cfg_error;
pub const exit_runtime_error = trace_types.exit_runtime_error;
pub const TraceOptions = trace_types.TraceOptions;
pub const TraceStatus = trace_types.TraceStatus;
pub const VarDiff = trace_types.VarDiff;
pub const TraceResult = trace_types.TraceResult;
pub const format_result = trace_format.format_result;
pub const format_json = trace_format.format_json;
pub const format_text = trace_format.format_text;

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
        assert(self.eng.obs.items.len == 0);
        assert(self.eng.frontier.items.len == 0);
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
        var f: json_parse.Failure = .{};
        const opts = parse_opts(step_no);
        const root = json_parse.parse(self.gpa, &self.doc, obs_json, opts, &f) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            var r = try make_error(
                self.gpa,
                .parse_error,
                exit_parse_error,
                step_no,
                "NDJSON parse error at step {d}: {s}",
                .{ step_no, failure_message(f) },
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

test {
    _ = @import("trace_tests.zig");
}
