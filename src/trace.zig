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
const general_ir = @import("general_ir.zig");
const json_doc = @import("json_doc.zig");
const json_parse = @import("json_parse.zig");
const trace_engine = @import("trace_engine.zig");
const trace_eval = @import("trace_eval.zig");
const trace_format = @import("trace_format.zig");
const trace_model = @import("trace_model.zig");
const trace_parse = @import("trace_parse.zig");
const trace_session_compact = @import("trace_session_compact.zig");
const trace_step = @import("trace_step.zig");
const trace_types = @import("trace_types.zig");
const value = @import("value.zig");

const Allocator = std.mem.Allocator;
const ModelEnv = eval.ModelEnv;
const JsonDoc = json_doc.JsonDoc;
const Engine = trace_engine.Engine;
const StepNode = trace_types.StepNode;
const ValueId = value.ValueId;
const VmExec = general_ir.VmExec;
const TraceModel = trace_model.TraceModel;
const load_spec_buffers = trace_model.load_spec_buffers;
const make_error = trace_types.make_error;
const oom_result = trace_types.oom_result;
const parse_opts = trace_parse.parse_opts;
const failure_message = trace_parse.failure_message;
const none_u32 = trace_types.none_u32;

const session_init_cache_max: usize = 1024;
const session_compact_min_nodes: u32 = 1024;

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
    const vm = try gpa.create(VmExec);
    vm.* = .{};
    defer {
        vm.deinit(env.pool.gpa);
        gpa.destroy(vm);
    }
    var doc: JsonDoc = .{};
    defer doc.deinit(gpa);
    var eng = Engine.init(gpa, env, &doc, opts);
    defer eng.deinit();
    var scratch: trace_step.StepScratch = .{};
    defer scratch.deinit(gpa);
    const res = try run_engine_vm(&eng, vm, &scratch, ndjson_buf);
    if (env.drivers.items.len == 0) env.reset_scratch();
    return res;
}

fn run_engine_vm(
    eng: *Engine,
    vm: *VmExec,
    scratch: *trace_step.StepScratch,
    src: []const u8,
) Error!TraceResult {
    assert(eng.obs.items.len == 0);
    assert(eng.nodes.items.len == 0);
    try eng.field_seen.appendNTimes(eng.gpa, false, eng.n);
    try eng.field_omitted.appendNTimes(eng.gpa, false, eng.n);
    if (try eng.parse_all_lines(src)) |err_res| return err_res;
    if (eng.obs.items.len == 0) {
        return make_error(
            eng.gpa,
            .parse_error,
            exit_parse_error,
            0,
            "Trace contains no NDJSON observation lines.",
            .{},
        );
    }
    if (try eng.check_assumes()) |err_res| return err_res;
    if (eng.is_cancelled()) return try eng.make_cancelled(0);
    if (try trace_step.load_initial_vm(eng, vm, null)) |err_res| return err_res;
    var oi: u32 = 0;
    while (oi < eng.obs.items.len) : (oi += 1) {
        if (eng.is_cancelled()) return try eng.make_cancelled(oi);
        if (try trace_step.step_obs_vm(eng, vm, scratch, oi)) |err_res| return err_res;
    }
    return try eng.finish_ok();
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
    jp: json_parse.Parser,
    vm: *VmExec,
    eng: Engine,
    scratch: trace_step.StepScratch = .{},
    state: SessionState = .ready,
    assumptions_ok: bool = false,
    init_cached: bool = false,
    init_perm_len: u32 = 0,
    init_nodes: std.ArrayList(StepNode) = .empty,
    init_rows: std.ArrayList(ValueId) = .empty,
    init_frontier: std.ArrayList(u32) = .empty,
    init_has_pool: bool = false,
    init_pool: value.ValuePool = undefined,
    init_scratch_rows: std.ArrayList(ValueId) = .empty,
    remap_buf: std.ArrayList(u32) = .empty,
    next_compact_nodes: u32 = session_compact_min_nodes,
    win: trace_session_compact.WindowState = .{},

    pub fn create(gpa: Allocator, env: *ModelEnv, opts: TraceOptions) Error!*Session {
        assert(env.frozen);
        assert(opts.state_limit >= 1);
        const vm = try gpa.create(VmExec);
        errdefer gpa.destroy(vm);
        vm.* = .{};
        const s = try gpa.create(Session);
        errdefer gpa.destroy(s);
        var win = try trace_session_compact.WindowState.init(gpa, env);
        errdefer win.deinit(gpa);
        s.* = .{
            .gpa = gpa,
            .doc = .{},
            .jp = json_parse.Parser.init(gpa),
            .vm = vm,
            .eng = undefined,
            .state = .ready,
            .win = win,
        };
        errdefer s.jp.deinit();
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
        const pool_gpa = self.eng.env.pool.gpa;
        self.win.deinit(gpa);
        self.init_nodes.deinit(gpa);
        self.init_rows.deinit(gpa);
        self.init_frontier.deinit(gpa);
        self.init_scratch_rows.deinit(gpa);
        if (self.init_has_pool) self.init_pool.deinit_worker();
        self.remap_buf.deinit(gpa);
        self.scratch.deinit(gpa);
        self.vm.deinit(pool_gpa);
        gpa.destroy(self.vm);
        self.jp.deinit();
        self.eng.deinit();
        self.doc.deinit(gpa);
        gpa.destroy(self);
    }

    /// Infallibly clears all session state (retaining buffer capacities) for the next execution.
    pub fn reset(self: *Session) void {
        assert(self.eng.field_seen.items.len == self.eng.n);
        self.doc.clear_retaining_capacity();
        self.eng.reset_retaining_capacity();
        self.win.reset(self.eng.env);
        trace_eval.reset_vm_memos(self.vm);
        self.next_compact_nodes = session_compact_min_nodes;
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
        const step_no: u32 = self.win.pruned_steps + @as(u32, @intCast(self.eng.obs.items.len)) + 1;
        if (try self.ingest_single_obs(obs_json, step_no)) |err_res| {
            self.state = .failed;
            return .{ .failed = err_res };
        }
        const oi: u32 = @intCast(self.eng.obs.items.len - 1);
        assert(self.win.pruned_steps + self.eng.obs.items.len == step_no);
        if (self.win.pruned_steps == 0 and oi == 0) {
            if (try self.prepare_initial_step()) |err_res| {
                self.state = .failed;
                return .{ .failed = err_res };
            }
        }
        if (try trace_step.step_obs_vm(&self.eng, self.vm, &self.scratch, oi)) |err_in| {
            var err_res = err_in;
            errdefer err_res.deinit(self.gpa);
            self.win.apply_step_counts(&err_res);
            try self.win.merge_pruned_actions(self.gpa, &self.eng, &err_res);
            self.state = .failed;
            return .{ .failed = err_res };
        }
        try self.maybe_compact_dead_nodes();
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

    fn prepare_initial_step(self: *Session) Error!?TraceResult {
        assert(self.eng.obs.items.len == 1);
        assert(self.eng.frontier.items.len == 0);
        if (!self.assumptions_ok) {
            if (try self.eng.check_assumes()) |err_res| return err_res;
            if (self.eng.env.compiled.parallel_safe) self.assumptions_ok = true;
        }
        if (self.init_cached) {
            if (try self.try_restore_cached_init()) return null;
        }
        return self.load_and_cache_initial();
    }

    fn try_restore_cached_init(self: *Session) Error!bool {
        assert(self.init_cached);
        assert(self.eng.nodes.items.len == 0);
        const pool = &self.eng.env.pool;
        if (pool.perm_count() >= self.init_perm_len) {
            try self.eng.nodes.appendSlice(self.gpa, self.init_nodes.items);
            try self.eng.rows.appendSlice(self.gpa, self.init_rows.items);
            try self.eng.frontier.appendSlice(self.gpa, self.init_frontier.items);
            return true;
        }
        if (!self.init_has_pool or self.init_scratch_rows.items.len != self.init_rows.items.len) {
            return false;
        }
        const before_rows = self.eng.rows.items.len;
        errdefer self.eng.rows.shrinkRetainingCapacity(before_rows);
        try self.eng.rows.ensureUnusedCapacity(self.gpa, self.init_scratch_rows.items.len);
        defer pool.pro_map.clear();
        for (self.init_scratch_rows.items) |sv| {
            const pv = pool.promote_from(&self.init_pool, sv) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => {
                    self.eng.rows.shrinkRetainingCapacity(before_rows);
                    return false;
                },
            };
            self.eng.rows.appendAssumeCapacity(pv);
        }
        try self.eng.nodes.appendSlice(self.gpa, self.init_nodes.items);
        try self.eng.frontier.appendSlice(self.gpa, self.init_frontier.items);
        return true;
    }

    fn load_and_cache_initial(self: *Session) Error!?TraceResult {
        assert(self.eng.nodes.items.len == 0);
        assert(self.eng.frontier.items.len == 0);
        const can_cache = self.eng.env.compiled.parallel_safe;
        var cap_opt: ?trace_step.InitScratchCapture = null;
        if (can_cache and !self.init_has_pool) {
            if (self.init_pool.init_worker(self.gpa, &self.eng.env.pool)) {
                self.init_has_pool = true;
            } else |_| {}
        }
        if (can_cache and self.init_has_pool) {
            self.init_pool.reset_scratch();
            self.init_scratch_rows.clearRetainingCapacity();
            cap_opt = .{ .pool = &self.init_pool, .rows = &self.init_scratch_rows };
        }
        const cap_ptr: ?*trace_step.InitScratchCapture = if (cap_opt != null)
            &cap_opt.?
        else
            null;
        if (try trace_step.load_initial_vm(&self.eng, self.vm, cap_ptr)) |err_res| return err_res;
        if (!can_cache or self.eng.nodes.items.len > session_init_cache_max) {
            self.clear_init_cache();
            return null;
        }
        self.store_init_cache(cap_opt);
        return null;
    }

    fn store_init_cache(self: *Session, cap_opt: ?trace_step.InitScratchCapture) void {
        assert(self.eng.nodes.items.len <= session_init_cache_max);
        assert(self.eng.rows.items.len == self.eng.nodes.items.len * self.eng.n);
        self.init_nodes.clearRetainingCapacity();
        self.init_rows.clearRetainingCapacity();
        self.init_frontier.clearRetainingCapacity();
        self.init_nodes.appendSlice(self.gpa, self.eng.nodes.items) catch {
            self.clear_init_cache();
            return;
        };
        self.init_rows.appendSlice(self.gpa, self.eng.rows.items) catch {
            self.clear_init_cache();
            return;
        };
        self.init_frontier.appendSlice(self.gpa, self.eng.frontier.items) catch {
            self.clear_init_cache();
            return;
        };
        if (cap_opt) |cap| {
            if (!cap.ok or self.init_scratch_rows.items.len != self.init_rows.items.len) {
                self.init_scratch_rows.clearRetainingCapacity();
            }
        }
        self.init_perm_len = self.eng.env.pool.perm_count();
        self.init_cached = true;
    }

    fn clear_init_cache(self: *Session) void {
        assert(self.eng.field_seen.items.len == self.eng.n);
        self.init_cached = false;
        self.init_perm_len = 0;
        self.init_nodes.clearRetainingCapacity();
        self.init_rows.clearRetainingCapacity();
        self.init_frontier.clearRetainingCapacity();
        self.init_scratch_rows.clearRetainingCapacity();
        assert(!self.init_cached);
    }

    /// Reclaims unreachable dead branches, bounds unambiguous history to `history_window`,
    /// compacts leading observations, and rewinds `env.pool.perm` for O(1) long DST sessions.
    fn maybe_compact_dead_nodes(self: *Session) Error!void {
        assert(self.eng.rows.items.len == self.eng.nodes.items.len * self.eng.n);
        const total: u32 = @intCast(self.eng.nodes.items.len);
        const need_perm = self.win.reuse_snap != null and
            self.eng.env.pool.perm_count() >= self.win.next_perm_compact;
        const need_obs = self.eng.obs.items.len >= trace_session_compact.obs_compact_min;
        if (total < self.next_compact_nodes and !need_perm and !need_obs) return;
        assert(self.eng.frontier.items.len > 0);
        self.win.trim_history_window(self.gpa, &self.eng);
        self.remap_buf.resize(self.gpa, total) catch return;
        const remap = self.remap_buf.items;
        @memset(remap, none_u32);
        for (self.eng.frontier.items) |fid| {
            var cur = fid;
            var guard: usize = 0;
            while (cur != none_u32 and remap[cur] == none_u32) : (guard += 1) {
                assert(guard <= total);
                remap[cur] = 0;
                cur = self.eng.nodes.items[cur].parent;
            }
        }
        const n: usize = self.eng.n;
        var live: u32 = 0;
        var old_id: u32 = 0;
        while (old_id < total) : (old_id += 1) {
            if (remap[old_id] == none_u32) continue;
            remap[old_id] = live;
            var nd = self.eng.nodes.items[old_id];
            if (nd.parent != none_u32) nd.parent = remap[nd.parent];
            self.eng.nodes.items[live] = nd;
            if (live != old_id and n > 0) {
                const dst = self.eng.rows.items[@as(usize, live) * n ..][0..n];
                const src = self.eng.rows.items[@as(usize, old_id) * n ..][0..n];
                @memcpy(dst, src);
            }
            live += 1;
        }
        self.eng.nodes.shrinkRetainingCapacity(live);
        self.eng.rows.shrinkRetainingCapacity(@as(usize, live) * n);
        for (self.eng.frontier.items) |*fid| fid.* = remap[fid.*];
        self.next_compact_nodes = @max(live *| 2, session_compact_min_nodes);
        self.win.compact_obs(&self.eng);
        try self.win.compact_perm_pool(self.gpa, &self.eng, self.vm, &self.init_perm_len);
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
        const processed: u32 = self.win.pruned_steps + @as(u32, @intCast(self.eng.obs.items.len));
        if (self.eng.is_cancelled()) {
            self.state = .failed;
            return try self.eng.make_cancelled(processed);
        }
        const trimmed = std.mem.trim(u8, obs_json, " \t\r\n");
        const step_no: u32 = processed + 1;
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
            r.lines_processed = processed;
            return r;
        }
        return null;
    }

    fn ingest_single_obs(self: *Session, obs_json: []const u8, step_no: u32) Error!?TraceResult {
        const processed: u32 = self.win.pruned_steps + @as(u32, @intCast(self.eng.obs.items.len));
        assert(step_no == processed + 1);
        assert(obs_json.len > 0);
        var f: json_parse.Failure = .{};
        const opts = parse_opts(step_no);
        self.doc.clear_retaining_capacity();
        self.doc.src = obs_json;
        const root = self.jp.parse_span(&self.doc, 0, obs_json.len, opts, &f) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            var r = try make_error(
                self.gpa,
                .parse_error,
                exit_parse_error,
                step_no,
                "NDJSON parse error at step {d}: {s}",
                .{ step_no, failure_message(f) },
            );
            r.lines_processed = processed;
            return r;
        };
        if (try self.eng.ingest_obs(root, step_no)) |err_in| {
            var r = err_in;
            self.win.apply_step_counts(&r);
            return r;
        }
        return null;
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
        const has_pruned_acts = self.win.pruned_acts.items.len > 0;
        const saved_req_acts = self.eng.opts.require_all_actions;
        if (has_pruned_acts) self.eng.opts.require_all_actions = false;
        defer self.eng.opts.require_all_actions = saved_req_acts;
        var res = try self.eng.finish_ok();
        errdefer res.deinit(self.gpa);
        self.eng.opts.require_all_actions = saved_req_acts;
        self.win.apply_step_counts(&res);
        if (has_pruned_acts) {
            try self.win.merge_pruned_actions(self.gpa, &self.eng, &res);
            if (res.status == .ok) try self.eng.apply_coverage_gates(&res);
        }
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

test "trace: VM/AST parity, Session Init cache restore, and dead-node compaction" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const tla =
        \\---- MODULE SessCacheSpec ----
        \\EXTENDS Naturals
        \\VARIABLES step, m
        \\Init == step = 0 /\ m = [k \in {"a", "b"} |-> 0]
        \\BumpA == step < 60 /\ step' = step + 1 /\ m' = [m EXCEPT !.a = @ + 1]
        \\BumpB == step < 60 /\ step' = step + 1 /\ m' = [m EXCEPT !.b = @ + 1]
        \\Next == BumpA \/ BumpB
        \\Safe == step <= 60 /\ m.a + m.b = step
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Safe\n";
    const model = try TraceModel.create(gpa);
    defer model.destroy(gpa);
    const load_err = try load_spec_buffers(gpa, .failing, model, tla, cfg);
    try testing.expect(load_err == null);

    // 1. Differential parity: validate_model_ndjson (VM + fused BFS) vs pure AST Engine.run.
    const nd =
        \\{"step":0,"m":{"a":0,"b":0}}
        \\{"action":"BumpA","state":{"step":1,"m":{"a":1,"b":0}}}
        \\{"step":4,"m":{"a":2,"b":2}}
        \\
    ;
    const opts: TraceOptions = .{ .max_hidden_steps = 2 };
    var vm_res = try validate_model_ndjson(gpa, &model.env, nd, opts);
    defer vm_res.deinit(gpa);
    var ast_doc: JsonDoc = .{};
    defer ast_doc.deinit(gpa);
    var ast_eng = Engine.init(gpa, &model.env, &ast_doc, opts);
    defer ast_eng.deinit();
    var ast_res = try ast_eng.run(nd);
    defer ast_res.deinit(gpa);
    try testing.expectEqual(ast_res.status, vm_res.status);
    try testing.expectEqual(ast_res.hidden_steps_used, vm_res.hidden_steps_used);
    try testing.expectEqual(ast_res.stutter_count, vm_res.stutter_count);
    try testing.expectEqualStrings(ast_res.matched_prefix.?, vm_res.matched_prefix.?);

    // 2. Session with compound Init record cached across simulated perm-snapshot restore!
    var snap = try model.env.pool.capture_perm_snapshot(gpa);
    defer snap.deinit(gpa);
    const sess = try Session.create(gpa, &model.env, .{ .max_hidden_steps = 1 });
    defer sess.destroy();

    for (0..3) |_| {
        sess.reset();
        model.env.pool.restore_perm_snapshot(&snap);
        const r0 = try sess.push("{\"step\":0,\"m\":{\"a\":0,\"b\":0}}");
        try testing.expect(r0 == .ok);
        try testing.expect(sess.init_cached);
        const r1 = try sess.push("{\"step\":2,\"m\":{\"a\":1,\"b\":1}}");
        try testing.expect(r1 == .ok);
        try testing.expectEqual(@as(u32, 1), r1.ok.hidden_steps_used);
        var fin = try sess.finish();
        defer fin.deinit(gpa);
        try testing.expectEqual(TraceStatus.ok, fin.status);
        try testing.expectEqual(@as(u32, 2), fin.states_matched);
    }

    // 3. Exercise dead-node compaction explicitly with lowered threshold on a branching trace.
    sess.reset();
    model.env.pool.restore_perm_snapshot(&snap);
    sess.next_compact_nodes = 4;
    for (0..6) |s_i| {
        var line_buf: [64]u8 = undefined;
        const line = std.fmt.bufPrint(&line_buf, "{{\"step\":{d}}}", .{s_i}) catch unreachable;
        const out = try sess.push(line);
        try testing.expect(out == .ok);
    }
    var fin2 = try sess.finish();
    defer fin2.deinit(gpa);
    try testing.expectEqual(TraceStatus.ok, fin2.status);
    try testing.expectEqual(@as(u32, 6), fin2.states_matched);
}

test "trace: bounded window compaction bounds perm pool and preserves pruned action coverage" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const tla =
        \\---- MODULE LongWindowSpec ----
        \\EXTENDS Naturals
        \\VARIABLES step, rec
        \\Init == step = 0 /\ rec = [a |-> 0, b |-> 0]
        \\Start == step = 0 /\ step' = 1 /\ rec' = [a |-> 1, b |-> 1]
        \\Tick == step >= 1 /\ step' = step + 1 /\ rec' = [a |-> step + 1, b |-> (step + 1) % 7]
        \\Next == Start \/ Tick
        \\Safe == step >= 0 /\ rec.a = step
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Safe\n";
    const model = try TraceModel.create(gpa);
    defer model.destroy(gpa);
    try testing.expect((try load_spec_buffers(gpa, .failing, model, tla, cfg)) == null);

    const sess = try Session.create(gpa, &model.env, .{ .require_all_actions = true });
    defer sess.destroy();
    const base_perm = model.env.pool.perm_count();
    const n_steps: u32 = 2400;
    var peak_perm: u32 = base_perm;
    var buf: [96]u8 = undefined;
    for (0..n_steps) |i| {
        const line = if (i == 0)
            "{\"step\":0,\"rec\":{\"a\":0,\"b\":0}}"
        else if (i == 1)
            "{\"action\":\"Start\",\"state\":{\"step\":1,\"rec\":{\"a\":1,\"b\":1}}}"
        else blk: {
            const fmt =
                "{{\"action\":\"Tick\",\"state\":" ++
                "{{\"step\":{d},\"rec\":{{\"a\":{d},\"b\":{d}}}}}}}";
            break :blk std.fmt.bufPrint(&buf, fmt, .{ i, i, i % 7 }) catch unreachable;
        };
        const out = try sess.push(line);
        try testing.expect(out == .ok);
        try testing.expectEqual(@as(u32, @intCast(i + 1)), out.ok.step);
        const cur_perm = model.env.pool.perm_count();
        if (cur_perm > peak_perm) peak_perm = cur_perm;
    }
    try testing.expect(sess.win.pruned_steps >= 1024);
    try testing.expect(peak_perm < base_perm + 4096);
    var fin = try sess.finish();
    defer fin.deinit(gpa);
    try testing.expectEqual(TraceStatus.ok, fin.status);
    try testing.expectEqual(n_steps, fin.states_matched);
    try testing.expectEqual(n_steps, fin.lines_processed);
    try testing.expectEqual(@as(usize, 0), fin.missing_actions.len);

    // Reset after perm compaction must cleanly re-run from Init with exact counts.
    sess.reset();
    try testing.expect((try sess.push("{\"step\":0,\"rec\":{\"a\":0,\"b\":0}}")) == .ok);
    try testing.expect((try sess.push("{\"step\":1,\"rec\":{\"a\":1,\"b\":1}}")) == .ok);
    try testing.expect((try sess.push("{\"step\":2,\"rec\":{\"a\":2,\"b\":2}}")) == .ok);
    var fin2 = try sess.finish();
    defer fin2.deinit(gpa);
    try testing.expectEqual(TraceStatus.ok, fin2.status);
    try testing.expectEqual(@as(u32, 3), fin2.states_matched);
}
