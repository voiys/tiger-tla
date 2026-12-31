//! The end-to-end checking pipeline: load modules (from disk or one in-memory buffer), parse the
//! configuration, build the `eval.ModelEnv`, run the safety search on a state-storage tier and,
//! when the configuration has temporal properties, the CSR liveness check.
//!
//! Every entry point returns a `types.CheckResult` (never an error): setup problems map to TLC's
//! exit codes (150 parse error, 151 config error, 255 runtime error), violations to 11/12/13.
//!
//! Liveness evaluates its atoms on every reachable state. The general tier hands back its stored
//! (permanent) state rows (or its packed graph) with the CSR graph. The native JIT tier is the
//! `--tier bitpack` fast path for safety-only models; it declines temporal properties, graph
//! recording and the Stage 2 cache, and `--tier auto` then falls back to the general tier.
//!
//! No function here calls itself: temporal formulas are lowered with an explicit work stack.
//!
//! Layered siblings (a DAG; none imports this file): `pipeline_base` < `pipeline_load`,
//! `pipeline_lowered` (`Run`, `Lowered`) < `pipeline_live_ctx` < `pipeline_live_report` <
//! `pipeline_live_rows` < `pipeline_live_hooks`, `pipeline_finish` < `pipeline_init_prune` <
//! `pipeline_search` < `pipeline_exec` < this file (entry points and the result cache).
const build_options = @import("build_options");
const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const eval = @import("eval.zig");
const intern = @import("intern.zig");
const lexer = @import("lexer.zig");
const conform = @import("conform.zig");
const module_loader = @import("module_loader.zig");
const parser = @import("parser.zig");
const simulate = @import("simulate.zig");
const types = @import("types.zig");
const symbolic = @import("symbolic.zig");
const cache = @import("cache.zig");
const general_bfs = @import("general_bfs.zig");
const trace_mod = @import("trace.zig");
const trace_observe = @import("trace_observe.zig");
const live_lower = @import("pipeline_live_lower.zig");
const pipe_base = @import("pipeline_base.zig");
const pipe_lowered = @import("pipeline_lowered.zig");
const pipe_search = @import("pipeline_search.zig");
const pipe_exec = @import("pipeline_exec.zig");
const pipe_load = @import("pipeline_load.zig");

const Allocator = std.mem.Allocator;
const invalid = intern.invalid_id;
const allow_jit = pipe_base.allow_jit;
pub const Outcome = pipe_base.Outcome;
const OomError = pipe_base.OomError;
const elapsed_since = pipe_base.elapsed_since;
const out_of_memory = pipe_base.out_of_memory;
const failure = pipe_base.failure;
const Model = pipe_base.Model;
const apply_tlc_config_with_time = pipe_base.apply_tlc_config_with_time;
const set_tlc_config = pipe_base.set_tlc_config;
const constant_only = pipe_base.constant_only;

const cache_build_version = build_options.version;
pub const WasmJitCompiled = pipe_base.WasmJitCompiled;

/// Public capability flags for callers inspecting compile-time SDK/CLI profiles.
pub const supports_bitpack: bool = allow_jit;
pub const supports_threads: bool = builtin.target.cpu.arch != .wasm32 and
    builtin.target.os.tag != .freestanding and build_options.enable_threads;
pub const supports_jit: bool = allow_jit;

const Run = pipe_lowered.Run;
const run_uncached_model = pipe_exec.run_uncached_model;
const run_cached_miss = pipe_exec.run_cached_miss;
const cfg_size_max = pipe_load.cfg_size_max;
const prepare_file_env = pipe_load.prepare_file_env;
const prepare_model_from_file = pipe_load.prepare_model_from_file;
const parse_cfg = pipe_load.parse_cfg;
const synthesize_enabled = pipe_load.synthesize_enabled;
const init_env = pipe_load.init_env;

const lower_steps_max: u32 = live_lower.lower_steps_max;
const walk_steps_max: u32 = 1 << 24;
const quant_envs_max: u32 = live_lower.quant_envs_max;

comptime {
    assert(cfg_size_max <= lexer.source_size_max);
    assert(lower_steps_max < walk_steps_max);
    assert(quant_envs_max < lower_steps_max);
}

/// Checks `spec_path` (a `.tla` file) with `cfg_path_opt`, or `<Spec>.cfg` next to the spec.
pub fn check_file(
    gpa: Allocator,
    io: std.Io,
    spec_path: []const u8,
    cfg_path_opt: ?[]const u8,
    opts: types.CheckOptions,
) types.CheckResult {
    assert(spec_path.len > 0);
    assert(opts.workers >= 1);
    return check_file_outcome(gpa, io, spec_path, cfg_path_opt, opts).result;
}

/// Checks one in-memory module (it cannot EXTEND or INSTANCE user modules on disk).
pub fn check_buffers(
    gpa: Allocator,
    io: std.Io,
    tla_src: []const u8,
    cfg_src_opt: ?[]const u8,
    opts: types.CheckOptions,
) types.CheckResult {
    assert(tla_src.len > 0);
    assert(opts.workers >= 1);
    return check_buffers_outcome(gpa, io, tla_src, cfg_src_opt, opts).result;
}

pub fn check_file_outcome(
    gpa: Allocator,
    io: std.Io,
    spec_path: []const u8,
    cfg_path_opt: ?[]const u8,
    opts: types.CheckOptions,
) Outcome {
    assert(spec_path.len > 0);
    if (cfg_path_opt) |c| assert(c.len > 0);
    const start = std.Io.Timestamp.now(io, .awake);
    var out = file_outcome(gpa, io, spec_path, cfg_path_opt, opts) catch out_of_memory(gpa);
    out.result.elapsed_ms = elapsed_since(io, start);
    return out;
}

pub fn check_buffers_outcome(
    gpa: Allocator,
    io: std.Io,
    tla_src: []const u8,
    cfg_src_opt: ?[]const u8,
    opts: types.CheckOptions,
) Outcome {
    assert(tla_src.len > 0);
    assert(opts.workers >= 1);
    const start = std.Io.Timestamp.now(io, .awake);
    var out = buffers_outcome(gpa, io, tla_src, cfg_src_opt, opts) catch out_of_memory(gpa);
    out.result.elapsed_ms = elapsed_since(io, start);
    return out;
}

/// Checks whether `trace_src` (NDJSON or JSON array) conforms to `spec_path` + `cfg_path_opt`.
pub fn check_conform_file(
    gpa: Allocator,
    io: std.Io,
    spec_path: []const u8,
    cfg_path_opt: ?[]const u8,
    trace_src: []const u8,
    opts: conform.ConformOptions,
) OomError!conform.ConformResult {
    assert(spec_path.len > 0);
    assert(opts.limit > 0);
    const m = try Model.create(gpa);
    defer m.destroy(gpa);
    if (try prepare_file_env(gpa, io, m, spec_path, cfg_path_opt, .{}, false)) |r| {
        return conform_from_setup(gpa, r);
    }
    return conform.check_trace(gpa, &m.env, trace_src, opts);
}

/// Explicitly proves an inductive invariant (`--prove`) on `spec_path` + `cfg_path_opt`.
pub fn prove_file(
    gpa: Allocator,
    io: std.Io,
    spec_path: []const u8,
    cfg_path_opt: ?[]const u8,
    opts: types.CheckOptions,
) OomError!symbolic.ProveResult {
    assert(spec_path.len > 0);
    assert(opts.triage_depth <= 1024);
    const m = try Model.create(gpa);
    defer if (!opts.skip_teardown) m.destroy(gpa);
    if (try prepare_file_env(gpa, io, m, spec_path, cfg_path_opt, opts, true)) |r| {
        return try prove_from_setup(gpa, r);
    }
    apply_tlc_config_with_time(io, &m.env, opts);
    return symbolic.prove_model(gpa, &m.env, .{
        .triage_depth = opts.triage_depth,
        .diff_trace = opts.diff_trace,
    });
}

/// Validates an NDJSON trace buffer against `spec_path` + `cfg_path_opt` (`--trace`).
pub fn validate_trace_file(
    gpa: Allocator,
    io: std.Io,
    spec_path: []const u8,
    cfg_path_opt: ?[]const u8,
    library_dirs: []const []const u8,
    ndjson_buf: []const u8,
    opts: trace_mod.TraceOptions,
) OomError!trace_mod.TraceResult {
    assert(spec_path.len > 0);
    assert(opts.state_limit >= 1);
    const m = try Model.create(gpa);
    defer m.destroy(gpa);
    const load_opts: types.CheckOptions = .{ .library_dirs = library_dirs };
    if (try prepare_file_env(gpa, io, m, spec_path, cfg_path_opt, load_opts, false)) |r| {
        return trace_from_setup(gpa, r);
    }
    apply_tlc_config_with_time(io, &m.env, load_opts);
    return trace_mod.validate_model_ndjson(gpa, &m.env, ndjson_buf, opts);
}

/// Runs observability sufficiency analysis (`ttla observe`, Issue #28) on `spec_path`.
pub fn observe_file(
    gpa: Allocator,
    io: std.Io,
    spec_path: []const u8,
    cfg_path_opt: ?[]const u8,
    library_dirs: []const []const u8,
    bad_traces: []const []const u8,
    bad_labels: []const []const u8,
    legal_traces: []const []const u8,
    opts: trace_observe.ObserveOptions,
) OomError!trace_observe.ObserveResult {
    assert(spec_path.len > 0);
    assert(bad_traces.len == bad_labels.len);
    const m = try Model.create(gpa);
    defer m.destroy(gpa);
    const load_opts: types.CheckOptions = .{ .library_dirs = library_dirs };
    if (try prepare_file_env(gpa, io, m, spec_path, cfg_path_opt, load_opts, false)) |r| {
        return observe_from_setup(gpa, r);
    }
    apply_tlc_config_with_time(io, &m.env, load_opts);
    return trace_observe.analyze_model(
        gpa,
        &m.env,
        bad_traces,
        bad_labels,
        legal_traces,
        opts,
    );
}

pub const GenViolationRes = union(enum) {
    ok: []u8,
    err: struct { exit_code: u8, message: []const u8 },
};

/// Runs 1w general BFS on `spec_path` + `fault_cfg_path` with structured CE capture enabled and
/// returns the shortest violating trace as canonical NDJSON (for `ttla observe --fault-cfg`).
pub fn generate_violation_ndjson_file(
    gpa: Allocator,
    io: std.Io,
    spec_path: []const u8,
    fault_cfg_path: []const u8,
    library_dirs: []const []const u8,
) OomError!GenViolationRes {
    assert(spec_path.len > 0);
    assert(fault_cfg_path.len > 0);
    const m = try Model.create(gpa);
    defer m.destroy(gpa);
    const load_opts: types.CheckOptions = .{
        .library_dirs = library_dirs,
        .workers = 1,
        .tier_mode = .force_general,
    };
    if (try prepare_file_env(gpa, io, m, spec_path, fault_cfg_path, load_opts, false)) |r| {
        var res = r;
        const code = res.exit_code();
        const msg = res.message orelse try gpa.dupe(u8, "Failed loading fault config.");
        res.message = null;
        res.deinit(gpa);
        return .{ .err = .{ .exit_code = code, .message = msg } };
    }
    apply_tlc_config_with_time(io, &m.env, load_opts);
    m.env.ce_capture = true;
    defer {
        m.env.ce_capture = false;
        m.env.ce_clear();
    }
    var bfs_res = try general_bfs.run_general_bfs_packed(
        gpa,
        &m.env,
        load_opts,
        null,
        null,
        null,
        null,
    );
    defer bfs_res.deinit(gpa);
    if (m.env.ce_acts.items.len == 0) {
        const msg = try std.fmt.allocPrint(
            gpa,
            "Fault config produced no counterexample trace (status={s}).",
            .{@tagName(bfs_res.status)},
        );
        return .{ .err = .{ .exit_code = trace_observe.exit_cfg_error, .message = msg } };
    }
    const nd = trace_observe.ce_to_ndjson(gpa, &m.env) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return .{ .err = .{
            .exit_code = 255,
            .message = try gpa.dupe(u8, "Failed encoding counterexample states to NDJSON."),
        } },
    };
    return .{ .ok = nd };
}

fn observe_from_setup(gpa: Allocator, r: types.CheckResult) OomError!trace_observe.ObserveResult {
    assert(r.status != .ok);
    assert(r.exit_code() != 0);
    var res = r;
    const st: trace_observe.ObserveStatus = switch (res.status) {
        .parse_error => .spec_error,
        .config_error => .config_error,
        else => .runtime_error,
    };
    const msg = res.message orelse try gpa.dupe(u8, "Spec setup failed.");
    res.message = null;
    res.deinit(gpa);
    return .{ .status = st, .exit_code = st.exit_code(), .message = msg };
}

fn prove_from_setup(gpa: Allocator, r: types.CheckResult) OomError!symbolic.ProveResult {
    assert(r.status != .ok);
    assert(r.distinct <= r.generated or r.generated == 0);
    var res = r;
    defer res.deinit(gpa);
    const msg = if (res.message) |m| try gpa.dupe(u8, m) else null;
    return .{ .triage = .unknown, .message = msg };
}

fn trace_from_setup(gpa: Allocator, r: types.CheckResult) trace_mod.TraceResult {
    assert(r.status != .ok);
    assert(r.exit_code() != 0);
    var res = r;
    const code = res.exit_code();
    const st: trace_mod.TraceStatus = switch (res.status) {
        .parse_error, .config_error => .spec_error,
        else => .runtime_error,
    };
    const msg = res.message;
    res.message = null;
    res.deinit(gpa);
    return .{ .status = st, .exit_code = code, .message = msg };
}

fn conform_from_setup(gpa: Allocator, r: types.CheckResult) conform.ConformResult {
    assert(r.status != .ok);
    assert(r.distinct <= r.generated or r.generated == 0);
    var res = r;
    const msg = res.message;
    res.message = null;
    res.deinit(gpa);
    return .{ .kind = .runtime_error, .message = msg };
}

/// Structured preparation error produced by `PreparedModel.create_from_workspace`.
pub const PrepareDiag = struct {
    status: types.CheckStatus = .parse_error,
    exit_code: u8 = 150,
    line: u32 = 0,
    column: u32 = 0,
    module_name: ?[]u8 = null,
    message: []u8,

    pub fn deinit(self: *PrepareDiag, gpa: Allocator) void {
        assert(self.status != .ok);
        assert(self.exit_code != 0);
        if (self.module_name) |m| gpa.free(m);
        gpa.free(self.message);
        self.* = undefined;
    }
};

/// Reusable prepared model for portable, zero-filesystem checking and repeated trace validation.
pub const PreparedModel = struct {
    model: *Model,
    snapshot: eval.ModelEnv.ReuseSnapshot,
    wasm_jit: pipe_base.WasmJitCache = .{},

    pub fn create_from_workspace(
        gpa: Allocator,
        root_name: []const u8,
        root_src: []const u8,
        modules: []const module_loader.VirtualSource,
        cfg_opt: ?[]const u8,
        diag_out: *?PrepareDiag,
    ) OomError!?*PreparedModel {
        assert(diag_out.* == null);
        assert(modules.len <= 4096);
        const m = try Model.create(gpa);
        errdefer m.destroy(gpa);
        if (try prepare_workspace_model(
            gpa,
            m,
            root_name,
            root_src,
            modules,
            cfg_opt,
            diag_out,
        )) {
            m.destroy(gpa);
            return null;
        }
        var snap = try m.env.capture_reuse_snapshot(gpa);
        errdefer snap.deinit(gpa);
        const pm = try gpa.create(PreparedModel);
        pm.* = .{ .model = m, .snapshot = snap };
        assert(pm.model.env_ready);
        assert(pm.model.env.frozen);
        return pm;
    }

    pub fn destroy(self: *PreparedModel, gpa: Allocator) void {
        assert(self.model.env_ready);
        assert(self.model.env.frozen);
        assert(self.model.store.nodes.items.len == self.model.store.locs.items.len);
        self.wasm_jit.deinit(gpa);
        self.snapshot.deinit(gpa);
        self.model.destroy(gpa);
        gpa.destroy(self);
    }

    pub fn prepare_wasm_jit(
        self: *PreparedModel,
        gpa: Allocator,
        check_deadlock: bool,
    ) OomError!?WasmJitCompiled {
        assert(self.model.env_ready);
        assert(self.model.env.frozen);
        if (self.wasm_jit.tried and self.wasm_jit.compiled_for_deadlock == check_deadlock) {
            return self.wasm_jit.compiled_info();
        }
        self.model.env.restore_reuse_snapshot(&self.snapshot);
        set_tlc_config(&self.model.env, .{ .workers = 1, .check_deadlock = check_deadlock });
        var keep_pool = false;
        defer if (!keep_pool) self.model.env.restore_reuse_snapshot(&self.snapshot);
        const out = try self.wasm_jit.prepare(gpa, &self.model.env, check_deadlock);
        if (out != null and self.wasm_jit.prog != null and
            self.wasm_jit.prog.?.host_regions.len > 0)
        {
            errdefer self.wasm_jit.deinit(gpa);
            var new_snap = try self.model.env.capture_reuse_snapshot(gpa);
            new_snap.ctx_rng = self.snapshot.ctx_rng;
            new_snap.ctx_config = self.snapshot.ctx_config;
            self.snapshot.deinit(gpa);
            self.snapshot = new_snap;
            keep_pool = true;
        }
        return out;
    }

    pub fn attach_wasm_jit(self: *PreparedModel, gpa: Allocator, slots: []const u32) OomError!bool {
        assert(self.model.env_ready);
        assert(self.model.env.frozen);
        return self.wasm_jit.attach(gpa, slots);
    }

    pub fn check_prepared(
        self: *PreparedModel,
        gpa: Allocator,
        opts: types.CheckOptions,
    ) OomError!types.CheckResult {
        assert(self.model.env_ready);
        assert(self.model.env.frozen);
        assert(opts.workers >= 1);
        self.model.env.restore_reuse_snapshot(&self.snapshot);
        defer self.model.env.restore_reuse_snapshot(&self.snapshot);
        set_tlc_config(&self.model.env, opts);
        if (self.model.cfg.spec_name == invalid and self.model.cfg.init_name == invalid) {
            return constant_only(gpa, self.model);
        }
        var check = opts;
        check.skip_teardown = false;
        check.use_cache = false;
        check.record_graph = self.model.env.live_props.items.len > 0 or check.wants_exact_graph();
        if (check.cancel_flag != null) {
            check.tier_mode = .force_general;
        }
        const run: Run = .{
            .gpa = gpa,
            .io = .failing,
            .env = &self.model.env,
            .enabled = &self.model.enabled,
            .opts = check,
        };
        return (try pipe_search.search_with_wasm_jit(run, &self.wasm_jit)).result;
    }

    pub fn validate_trace_prepared(
        self: *PreparedModel,
        gpa: Allocator,
        ndjson: []const u8,
        opts: trace_mod.TraceOptions,
    ) OomError!trace_mod.TraceResult {
        assert(self.model.env_ready);
        assert(self.model.env.frozen);
        assert(opts.state_limit >= 1);
        self.model.env.restore_reuse_snapshot(&self.snapshot);
        defer self.model.env.restore_reuse_snapshot(&self.snapshot);
        return trace_mod.validate_model_ndjson(gpa, &self.model.env, ndjson, opts);
    }

    pub fn observe_prepared(
        self: *PreparedModel,
        gpa: Allocator,
        bad_traces: []const []const u8,
        bad_labels: []const []const u8,
        legal_traces: []const []const u8,
        opts: trace_observe.ObserveOptions,
    ) OomError!trace_observe.ObserveResult {
        assert(self.model.env_ready);
        assert(self.model.env.frozen);
        assert(bad_traces.len == bad_labels.len);
        self.model.env.restore_reuse_snapshot(&self.snapshot);
        defer self.model.env.restore_reuse_snapshot(&self.snapshot);
        return trace_observe.analyze_model(
            gpa,
            &self.model.env,
            bad_traces,
            bad_labels,
            legal_traces,
            opts,
        );
    }

    /// Resets the prepared evaluator to its clean frozen snapshot and exposes it to an exclusive
    /// incremental `trace.Session`. Caller must hold an exclusive lease on `PreparedModel`.
    pub fn begin_trace_session(self: *PreparedModel) *eval.ModelEnv {
        self.restore_trace_session();
        return &self.model.env;
    }

    /// Infallibly restores the prepared evaluator snapshot on session `reset()` or `deinit()`.
    pub fn restore_trace_session(self: *PreparedModel) void {
        assert(self.model.env_ready);
        assert(self.model.env.frozen);
        self.model.env.restore_reuse_snapshot(&self.snapshot);
        assert(self.model.env.frames.items.len == 0);
    }
};

fn prepare_workspace_model(
    gpa: Allocator,
    m: *Model,
    root_name: []const u8,
    root_src: []const u8,
    modules: []const module_loader.VirtualSource,
    cfg_opt: ?[]const u8,
    diag_out: *?PrepareDiag,
) OomError!bool {
    assert(!m.env_ready);
    assert(diag_out.* == null);
    var loaded: module_loader.Loaded = undefined;
    var ldiag: module_loader.LoadDiagnostic = .{};
    defer ldiag.deinit(gpa);
    module_loader.load_workspace(
        gpa,
        &m.strings,
        &m.store,
        root_name,
        root_src,
        modules,
        &loaded,
        &ldiag,
    ) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        diag_out.* = try build_load_diag(gpa, err, &ldiag, root_name);
        return true;
    };
    m.root = loaded.root;
    loaded.deinit(gpa);
    const cfg_src = cfg_opt orelse {
        diag_out.* = .{
            .status = .config_error,
            .exit_code = types.CheckStatus.config_error.exit_code(),
            .message = try gpa.dupe(
                u8,
                "No configuration was given: TLC needs a .cfg (INIT/NEXT or SPECIFICATION).",
            ),
        };
        return true;
    };
    if (try parse_cfg(gpa, m, cfg_src)) |r| {
        diag_out.* = try diag_from_result(gpa, r);
        return true;
    }
    try synthesize_enabled(gpa, m);
    if (try init_env(gpa, null, m, null, false)) |r| {
        diag_out.* = try diag_from_result(gpa, r);
        return true;
    }
    return false;
}

fn build_load_diag(
    gpa: Allocator,
    err: anyerror,
    ldiag: *module_loader.LoadDiagnostic,
    root_name: []const u8,
) OomError!PrepareDiag {
    assert(err != error.OutOfMemory);
    assert(ldiag.line <= lexer.source_size_max);
    const mod_copy: ?[]u8 = if (ldiag.module_name) |mn|
        try gpa.dupe(u8, mn)
    else if (root_name.len > 0)
        try gpa.dupe(u8, root_name)
    else
        null;
    errdefer if (mod_copy) |mc| gpa.free(mc);
    const mod_label = mod_copy orelse "<root>";
    const msg = switch (err) {
        error.FileNotFound => try std.fmt.allocPrint(
            gpa,
            "Cannot find source for module {s}.",
            .{mod_label},
        ),
        error.DuplicateModuleName => try std.fmt.allocPrint(
            gpa,
            "Duplicate module name {s} in workspace.",
            .{mod_label},
        ),
        error.ModuleNameMismatch => try std.fmt.allocPrint(
            gpa,
            "Module header does not match declared name {s}.",
            .{mod_label},
        ),
        else => try std.fmt.allocPrint(
            gpa,
            "Could not parse module {s}: {s} at line {d}, column {d}.",
            .{ mod_label, @errorName(err), ldiag.line, ldiag.column },
        ),
    };
    return .{
        .status = .parse_error,
        .exit_code = types.CheckStatus.parse_error.exit_code(),
        .line = ldiag.line,
        .column = ldiag.column,
        .module_name = mod_copy,
        .message = msg,
    };
}

fn diag_from_result(gpa: Allocator, r_in: types.CheckResult) OomError!PrepareDiag {
    assert(r_in.status != .ok);
    assert(r_in.exit_code() != 0);
    var r = r_in;
    const code = r.exit_code();
    const st = r.status;
    const msg = if (r.message) |m| blk: {
        const dup = try gpa.dupe(u8, m);
        break :blk dup;
    } else try gpa.dupe(u8, st.label());
    r.deinit(gpa);
    return .{ .status = st, .exit_code = code, .message = msg };
}

fn file_outcome(
    gpa: Allocator,
    io: std.Io,
    spec_path: []const u8,
    cfg_path_opt: ?[]const u8,
    opts: types.CheckOptions,
) OomError!Outcome {
    assert(spec_path.len > 0);
    assert(opts.workers >= 1);
    const m = try Model.create(gpa);
    defer if (!opts.skip_teardown) m.destroy(gpa);
    const want_cache = can_use_cache(opts);
    var sources: std.ArrayList(module_loader.SourceSlice) = .empty;
    defer if (!opts.skip_teardown) module_loader.free_sources(gpa, &sources);
    var cfg_owned: ?[]u8 = null;
    defer if (!opts.skip_teardown) if (cfg_owned) |c| gpa.free(c);
    const src_ptr: ?*std.ArrayList(module_loader.SourceSlice) = if (want_cache) &sources else null;
    const cfg_ptr: ?*?[]u8 = if (want_cache) &cfg_owned else null;
    if (try prepare_model_from_file(
        gpa,
        io,
        m,
        spec_path,
        cfg_path_opt,
        opts,
        src_ptr,
        cfg_ptr,
    )) |r| return .{ .result = r };
    const mod_slices: []cache.ModuleSlice = if (want_cache) blk: {
        const out = try gpa.alloc(cache.ModuleSlice, sources.items.len);
        for (sources.items, out) |s, *dst| dst.* = .{ .name = s.name, .bytes = s.bytes };
        break :blk out;
    } else &.{};
    defer if (want_cache and !opts.skip_teardown) gpa.free(mod_slices);
    return run_model_ext(gpa, io, m, opts, mod_slices, cfg_owned);
}

/// A spec given as text: modules it uses come from later modules of the same text and from the
/// bundled CommunityModules/TLAPS sources (nothing is read from disk).
fn buffers_outcome(
    gpa: Allocator,
    io: std.Io,
    tla_src: []const u8,
    cfg_src_opt: ?[]const u8,
    opts: types.CheckOptions,
) OomError!Outcome {
    assert(tla_src.len > 0);
    assert(opts.workers >= 1);
    const m = try Model.create(gpa);
    defer m.destroy(gpa);
    var diagnostic: parser.Diagnostic = .{};
    var loaded: module_loader.Loaded = undefined;
    const load = module_loader.load_source;
    load(gpa, io, &m.strings, &m.store, tla_src, &loaded, &diagnostic) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        if (err == error.FileNotFound) return .{ .result = try failure(
            gpa,
            .parse_error,
            "Cannot find source file for a module the TLA+ text uses.",
            .{},
        ) };
        return .{ .result = try failure(
            gpa,
            .parse_error,
            "Could not parse the TLA+ module: {s} at line {d}, column {d}.",
            .{ @errorName(err), diagnostic.line, diagnostic.column },
        ) };
    };
    m.root = loaded.root;
    const root_name = m.strings.get(m.store.modules.items[m.root].name);
    const hint_src = [_]module_loader.SourceSlice{.{
        .name = @constCast(root_name),
        .bytes = @constCast(tla_src),
    }};
    pipe_load.attach_var_type_hints(gpa, m, loaded.modules.items, &hint_src) catch |err| {
        loaded.deinit(gpa);
        return err;
    };
    loaded.deinit(gpa);
    const cfg_src = cfg_src_opt orelse return .{ .result = try failure(
        gpa,
        .config_error,
        "No configuration was given: TLC needs a .cfg (INIT/NEXT or SPECIFICATION).",
        .{},
    ) };
    if (try parse_cfg(gpa, m, cfg_src)) |r| return .{ .result = r };
    assert(m.root < m.store.modules.items.len);
    assert(root_name.len > 0);
    const mod_slices = [_]cache.ModuleSlice{.{ .name = root_name, .bytes = tla_src }};
    return run_model_ext(gpa, io, m, opts, &mod_slices, cfg_src);
}

fn can_use_cache(opts: types.CheckOptions) bool {
    assert(opts.workers >= 1);
    assert(opts.capture_graph_max < std.math.maxInt(u32));
    if (!opts.use_cache or opts.cache_dir.len == 0) return false;
    if (cache.is_wasm or opts.simulate) return false;
    if (opts.load_trace_path != null) return false;
    if (opts.recover_dir != null or opts.checkpoint_dir != null) return false;
    if (opts.checkpoint_mins > 0 or opts.checkpoint_levels > 0) return false;
    if (opts.dump_path != null or opts.dump_traces.len > 0) return false;
    if (opts.capture_graph_max > 0) return false;
    return true;
}

fn run_model_ext(
    gpa: Allocator,
    io: std.Io,
    m: *Model,
    opts: types.CheckOptions,
    sources: []const cache.ModuleSlice,
    cfg_bytes: ?[]const u8,
) OomError!Outcome {
    assert(m.root != invalid);
    assert(opts.workers >= 1);
    try synthesize_enabled(gpa, m);
    const rng_init: ?u64 = if (opts.sim_seed_set or opts.simulate) blk: {
        var rng = simulate.Rng.init(opts.sim_seed, opts.sim_aril);
        break :blk rng.next() | 1;
    } else null;
    if (try init_env(gpa, io, m, rng_init, opts.symbolic)) |r| return .{ .result = r };
    apply_tlc_config_with_time(io, &m.env, opts);
    if (m.cfg.spec_name == invalid and m.cfg.init_name == invalid) {
        return .{ .result = try constant_only(gpa, m) };
    }
    if (can_use_cache(opts)) {
        assert(sources.len > 0);
        assert(cfg_bytes != null);
        return run_cached_model(gpa, io, m, opts, sources, cfg_bytes);
    }
    return run_uncached_model(gpa, io, m, opts, null);
}

fn run_cached_model(
    gpa: Allocator,
    io: std.Io,
    m: *Model,
    opts: types.CheckOptions,
    sources: []const cache.ModuleSlice,
    cfg_bytes: ?[]const u8,
) OomError!Outcome {
    assert(m.env_ready);
    assert(m.env.frozen);
    assert(opts.cache_dir.len > 0);
    assert(sources.len > 0);
    assert(cfg_bytes != null);
    const has_live = m.env.live_props.items.len > 0;
    var sem = cache.SemanticsOptions.from_check_options(opts, m.env.symmetry != null, has_live);
    // Stage 2 is keyed by the effective deadlock flag (CLI `-deadlock` AND cfg `CHECK_DEADLOCK`):
    // a state set cached with deadlock checking off may hold deadlocked states.
    sem.check_deadlock = opts.check_deadlock and m.env.check_deadlock;
    const key_in: cache.KeyInput = .{
        .build_version = cache_build_version,
        .modules = sources,
        .cfg_bytes = cfg_bytes,
        .options = sem,
    };
    const stage1_key = try cache.compute_stage1_key(gpa, &key_in);
    switch (try cache.get_stage1(gpa, io, opts.cache_dir, stage1_key)) {
        .hit => |entry_in| {
            var entry = entry_in;
            defer if (!opts.skip_teardown) entry.deinit(gpa);
            return .{ .result = try entry.to_check_result(gpa) };
        },
        .miss => {},
    }
    return run_cached_miss(gpa, io, m, opts, &key_in, stage1_key);
}

test {
    _ = @import("pipeline_core_tests.zig");
    _ = @import("pipeline_liveness_tests.zig");
    _ = @import("pipeline_liveness_opt_tests.zig");
    _ = @import("pipeline_storage_tests.zig");
    _ = @import("pipeline_symbolic_tests.zig");
    _ = @import("pipeline_features_tests.zig");
    _ = @import("pipeline_waves_tests.zig");
    _ = @import("pipeline_tlc_compat_tests.zig");
    _ = @import("pipeline_wave30_tests.zig");
    _ = @import("pipeline_cache_tests.zig");
    _ = @import("pipeline_corpus_tests.zig");
    _ = @import("pipeline_tlc18_tests.zig");
    _ = @import("pipeline_conformance_tests.zig");
    _ = @import("pipeline_hardening_tests.zig");
    _ = @import("pipeline_hardening_tests_b.zig");
    _ = @import("pipeline_recovery_tests.zig");
    _ = @import("pipeline_hardening_tests_c.zig");
}
