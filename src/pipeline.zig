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
const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const assert = std.debug.assert;
const types = @import("types.zig");
const intern = @import("intern.zig");
const ast = @import("ast.zig");
const parser = @import("parser.zig");
const cfg_parser = @import("cfg_parser.zig");
const module_loader = @import("module_loader.zig");
const lexer = @import("lexer.zig");
const value = @import("value.zig");
const eval = @import("eval.zig");
const general_ir = @import("general_ir.zig");
const por = @import("por.zig");
const auto_symmetry = @import("auto_symmetry.zig");
const general_bfs = @import("general_bfs.zig");
const packed_row = @import("packed_row.zig");
const aot = @import("aot.zig");
const liveness = @import("liveness.zig");
const simulate = @import("simulate.zig");
const conform = @import("conform.zig");
const dump = @import("dump.zig");
const symbolic = @import("symbolic.zig");
const cache = @import("cache.zig");
const trace_mod = @import("trace.zig");
const live_lower = @import("pipeline_live_lower.zig");

const cache_build_version = build_options.version;
/// Stage 2 caches row-encoded reachable states for invariant re-checks (bounded by row cap
/// and the 256 MiB encoded payload ceiling in `store_cache_after_search`).
const cache_stage2_row_cap: u64 = 200_000;
const cache_max_entries: u32 = 4096;
const cache_max_bytes: u64 = 512 * 1024 * 1024;

const Allocator = std.mem.Allocator;
const ValueId = value.ValueId;
const NodeId = ast.NodeId;
const StrId = intern.StrId;
const TempId = liveness.TempId;
const invalid = intern.invalid_id;

/// Native JIT accelerators require executable memory and are gated off in portable/WASM builds.
const allow_jit = builtin.target.cpu.arch != .wasm32 and builtin.target.os.tag != .freestanding and
    build_options.enable_jit;

/// Public capability flags for callers inspecting compile-time SDK/CLI profiles.
pub const supports_bitpack: bool = allow_jit;
pub const supports_threads: bool = builtin.target.cpu.arch != .wasm32 and
    builtin.target.os.tag != .freestanding and build_options.enable_threads;
pub const supports_jit: bool = allow_jit;

const cfg_size_max: u32 = 1 << 20;
const lower_steps_max: u32 = live_lower.lower_steps_max;
const walk_steps_max: u32 = 1 << 24;
const quant_envs_max: u32 = live_lower.quant_envs_max;

comptime {
    assert(cfg_size_max <= lexer.source_size_max);
    assert(lower_steps_max < walk_steps_max);
    assert(quant_envs_max < lower_steps_max);
}

/// A check result plus what only the compare tier can report.
pub const Outcome = struct {
    result: types.CheckResult,
    tier_mismatch: bool = false,
};

const OomError = error{OutOfMemory};

const EnabledMap = live_lower.EnabledMap;
const Atom = live_lower.Atom;
const LowerError = live_lower.LowerError;
const Lowerer = live_lower.Lowerer;
const record_eval_error = live_lower.record_eval_error;

// ==================================================================== entry points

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

fn prepare_file_env(
    gpa: Allocator,
    io: std.Io,
    m: *Model,
    spec_path: []const u8,
    cfg_path_opt: ?[]const u8,
    opts: types.CheckOptions,
    symbolic_mode: bool,
) OomError!?types.CheckResult {
    assert(spec_path.len > 0);
    assert(!m.env_ready);
    if (try prepare_model_from_file(gpa, io, m, spec_path, cfg_path_opt, opts, null, null)) |r| {
        return r;
    }
    try synthesize_enabled(gpa, m);
    return init_env(gpa, io, m, null, symbolic_mode);
}

fn prepare_model_from_file(
    gpa: Allocator,
    io: std.Io,
    m: *Model,
    spec_path: []const u8,
    cfg_path_opt: ?[]const u8,
    opts: types.CheckOptions,
    sources_opt: ?*std.ArrayList(module_loader.SourceSlice),
    cfg_out: ?*?[]u8,
) OomError!?types.CheckResult {
    assert(spec_path.len > 0);
    assert(m.root == invalid);
    if (try load_file(gpa, io, m, spec_path, opts, sources_opt)) |r| return r;
    const derived = try default_cfg_path(gpa, spec_path);
    defer gpa.free(derived);
    const cfg_path = cfg_path_opt orelse derived;
    const limit: std.Io.Limit = .limited(cfg_size_max);
    const text = std.Io.Dir.cwd().readFileAlloc(io, cfg_path, gpa, limit) catch |err| {
        return try cfg_read_failure(gpa, cfg_path, err);
    };
    errdefer gpa.free(text);
    if (try parse_cfg(gpa, m, text)) |r| {
        gpa.free(text);
        return r;
    }
    if (cfg_out) |out| {
        out.* = text;
    } else {
        gpa.free(text);
    }
    return null;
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

fn elapsed_since(io: std.Io, start: std.Io.Timestamp) u64 {
    const ms = start.durationTo(std.Io.Timestamp.now(io, .awake)).toMilliseconds();
    assert(ms >= 0);
    assert(ms < 1 << 50);
    return @intCast(ms);
}

fn out_of_memory(gpa: Allocator) Outcome {
    comptime assert(types.CheckStatus.runtime_error.exit_code() == 255);
    const message = gpa.dupe(u8, "Out of memory.") catch null;
    if (message) |m| assert(m.len > 0);
    return .{ .result = .{ .status = .runtime_error, .message = message } };
}

/// A result with `status` and a formatted message (owned by `gpa`).
fn failure(
    gpa: Allocator,
    status: types.CheckStatus,
    comptime fmt: []const u8,
    args: anytype,
) OomError!types.CheckResult {
    assert(status != .ok);
    assert(fmt.len > 0);
    return .{ .status = status, .message = try std.fmt.allocPrint(gpa, fmt, args) };
}

/// Replaces the outcome in `r` (keeping its counts) with `status` and a message.
fn set_failure(
    gpa: Allocator,
    r: *types.CheckResult,
    status: types.CheckStatus,
    comptime fmt: []const u8,
    args: anytype,
) OomError!void {
    assert(status != .ok);
    assert(fmt.len > 0);
    const message = try std.fmt.allocPrint(gpa, fmt, args);
    if (r.message) |m| gpa.free(m);
    if (r.violated_name) |n| gpa.free(n);
    if (r.trace_text) |t| gpa.free(t);
    r.status = status;
    r.message = message;
    r.violated_name = null;
    r.trace_text = null;
}

// ==================================================================== model setup

/// Owns everything the evaluator points into; lives on the heap so the pointers stay valid.
const Model = struct {
    strings: intern.StringPool,
    store: ast.AstStore,
    cfg: ast.CfgSpec,
    env: eval.ModelEnv,
    root: ast.ModuleId,
    enabled: EnabledMap,
    env_ready: bool,

    fn create(gpa: Allocator) OomError!*Model {
        const m = try gpa.create(Model);
        errdefer gpa.destroy(m);
        try m.strings.init_in_place(gpa);
        ast.AstStore.init_in_place(&m.store);
        ast.CfgSpec.init_in_place(&m.cfg);
        m.root = invalid;
        m.enabled = .empty;
        m.env_ready = false;
        assert(m.store.nodes.items.len == 0);
        assert(m.cfg.invariants.items.len == 0);
        return m;
    }

    fn destroy(m: *Model, gpa: Allocator) void {
        assert(m.store.nodes.items.len == m.store.locs.items.len);
        if (m.env_ready) assert(m.env.store == &m.store);
        if (m.env_ready) m.env.deinit();
        m.enabled.deinit(gpa);
        m.cfg.deinit(gpa);
        m.store.deinit(gpa);
        m.strings.deinit(gpa);
        gpa.destroy(m);
    }
};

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
        self.snapshot.deinit(gpa);
        self.model.destroy(gpa);
        gpa.destroy(self);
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
        if (check.max_states > 0 or check.cancel_flag != null) {
            check.tier_mode = .force_general;
        }
        const run: Run = .{
            .gpa = gpa,
            .io = .failing,
            .env = &self.model.env,
            .enabled = &self.model.enabled,
            .opts = check,
        };
        return (try run.search()).result;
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
    loaded.deinit(gpa);
    const cfg_src = cfg_src_opt orelse return .{ .result = try failure(
        gpa,
        .config_error,
        "No configuration was given: TLC needs a .cfg (INIT/NEXT or SPECIFICATION).",
        .{},
    ) };
    if (try parse_cfg(gpa, m, cfg_src)) |r| return .{ .result = r };
    assert(m.root < m.store.modules.items.len);
    const root_name = m.strings.get(m.store.modules.items[m.root].name);
    assert(root_name.len > 0);
    const mod_slices = [_]cache.ModuleSlice{.{ .name = root_name, .bytes = tla_src }};
    return run_model_ext(gpa, io, m, opts, &mod_slices, cfg_src);
}

/// `dir/Spec.tla` -> `dir/Spec.cfg` (TLC's default configuration file).
fn default_cfg_path(gpa: Allocator, spec_path: []const u8) OomError![]u8 {
    assert(std.mem.endsWith(u8, spec_path, ".tla"));
    const stem = spec_path[0 .. spec_path.len - ".tla".len];
    const path = try std.mem.concat(gpa, u8, &.{ stem, ".cfg" });
    assert(path.len == spec_path.len);
    return path;
}

/// Loads the root module and its dependencies; a result means loading failed.
fn load_file(
    gpa: Allocator,
    io: std.Io,
    m: *Model,
    spec_path: []const u8,
    opts: types.CheckOptions,
    sources_opt: ?*std.ArrayList(module_loader.SourceSlice),
) OomError!?types.CheckResult {
    assert(spec_path.len > 0);
    assert(m.root == invalid);
    var loaded: module_loader.Loaded = undefined;
    var diag: module_loader.LoadDiagnostic = .{};
    defer diag.deinit(gpa);
    module_loader.load_diag_opts(gpa, io, &m.strings, &m.store, spec_path, &loaded, &diag, .{
        .library_dirs = opts.library_dirs,
        .record_sources = sources_opt,
    }) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        const mod_label = diag.module_name orelse spec_path;
        if (err == error.FileNotFound) return try failure(
            gpa,
            .parse_error,
            "Cannot find source file for module {s}.",
            .{mod_label},
        );
        if (diag.line > 0) return try failure(
            gpa,
            .parse_error,
            "Could not load module {s} at line {d}, column {d}: {s}.",
            .{ mod_label, diag.line, diag.column, @errorName(err) },
        );
        return try failure(
            gpa,
            .parse_error,
            "Could not load module {s}: {s}.",
            .{ mod_label, @errorName(err) },
        );
    };
    defer loaded.deinit(gpa);
    m.root = loaded.root;
    assert(m.root < m.store.modules.items.len);
    return null;
}

fn cfg_read_failure(gpa: Allocator, path: []const u8, err: anyerror) OomError!types.CheckResult {
    assert(path.len > 0);
    if (err == error.OutOfMemory) return error.OutOfMemory;
    const why: []const u8 = if (err == error.FileNotFound) "File not found." else @errorName(err);
    assert(why.len > 0);
    return failure(
        gpa,
        .config_error,
        "TLC encountered the following error reading the configuration file {s}:\n{s}",
        .{ path, why },
    );
}

/// Parses the configuration into `m.cfg`; a result means the configuration is unusable.
fn parse_cfg(gpa: Allocator, m: *Model, text: []const u8) OomError!?types.CheckResult {
    assert(m.root != invalid);
    assert(!m.strings.read_only);
    var diag: cfg_parser.Diagnostic = .{};
    cfg_parser.parse_diagnostic(gpa, &m.strings, text, &m.cfg, &diag) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        if (diag.line > 0) {
            return try failure(
                gpa,
                .config_error,
                "TLC found an error in the configuration file at line {d}, col {d}: {s}.",
                .{ diag.line, diag.column, @errorName(err) },
            );
        }
        return try failure(
            gpa,
            .config_error,
            "TLC found an error in the configuration file: {s}.",
            .{@errorName(err)},
        );
    };
    return null;
}

/// Adds `ENABLED <<A>>_v` for every `WF_v(A)` / `SF_v(A)` node (the parser stores fairness as
/// `[v, A]`; `angle_act` takes `[A, v]`). Runs before the evaluator exists, so the store is not
/// changed under it.
fn synthesize_enabled(gpa: Allocator, m: *Model) OomError!void {
    assert(!m.env_ready);
    assert(m.enabled.count() == 0);
    const store = &m.store;
    const count: u32 = @intCast(store.nodes.items.len);
    var id: u32 = 0;
    while (id < count) : (id += 1) {
        const e = store.nodes.items[id];
        if (e != .op or (e.op.kind != .wf and e.op.kind != .sf)) continue;
        const args = ast.AstStore.get_slice(NodeId, &store.node_ids, e.op.args);
        assert(args.len == 2);
        const loc = store.loc_of(id);
        const pair = [2]NodeId{ args[1], args[0] };
        const angle_args = try ast.AstStore.add_slice(NodeId, &store.node_ids, gpa, &pair);
        const angle = try store.add_node(gpa, .{ .op = .{
            .kind = .angle_act,
            .args = angle_args,
        } }, loc);
        const en_args = try ast.AstStore.add_slice(NodeId, &store.node_ids, gpa, &.{angle});
        const en = try store.add_node(gpa, .{ .op = .{ .kind = .enabled, .args = en_args } }, loc);
        try m.enabled.put(gpa, id, en);
    }
    assert(store.nodes.items.len == count + 2 * m.enabled.count());
}

/// Builds the evaluator; a result means the model could not be set up (with TLC's error text).
fn init_env(
    gpa: Allocator,
    io: ?std.Io,
    m: *Model,
    rng_init: ?u64,
    symbolic_mode: bool,
) OomError!?types.CheckResult {
    assert(!m.env_ready);
    assert(m.root < m.store.modules.items.len);
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(gpa);
    const res = if (symbolic_mode)
        eval.ModelEnv.init_in_place_symbolic(
            &m.env,
            gpa,
            &m.strings,
            &m.store,
            m.root,
            &m.cfg,
            &text,
            io,
            rng_init,
        )
    else
        eval.ModelEnv.init_in_place_seeded(
            &m.env,
            gpa,
            &m.strings,
            &m.store,
            m.root,
            &m.cfg,
            &text,
            io,
            rng_init,
        );
    // On failure the evaluator is already freed; `text` keeps its message.
    res catch |err| {
        return try setup_failure(gpa, err, text.items);
    };
    m.env_ready = true;
    assert(m.env.frozen);
    return null;
}

fn setup_failure(
    gpa: Allocator,
    err: eval.SetupError,
    text: []const u8,
) OomError!types.CheckResult {
    assert(text.len < std.math.maxInt(u32));
    assert(err != error.OutOfMemory or text.len == 0);
    if (err == error.ConfigFailed and
        std.mem.startsWith(u8, text, "Temporal formula is a tautology"))
    {
        return try failure(gpa, .tautology, "{s}", .{text});
    }
    if (err == error.ConfigFailed and
        std.mem.startsWith(u8, text, "The invariant ") and
        std.mem.indexOf(u8, text, " is not a state predicate ") != null)
    {
        var r = try failure(gpa, .runtime_error, "{s}", .{text});
        r.eval_code = types.eval_code_invariant;
        return r;
    }
    const status: types.CheckStatus, const fallback: []const u8 = switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.ParseFailed => .{ .parse_error, "Semantic analysis of the modules failed." },
        error.ConfigFailed => .{ .config_error, "The model could not be set up from the " ++
            "configuration (ModelEnv setup failed)." },
        error.EvalFailed => .{ .runtime_error, "Evaluating the constants or definitions " ++
            "of the model failed during setup." },
    };
    var r = try failure(gpa, status, "{s}", .{if (text.len > 0) text else fallback});
    if (err == error.EvalFailed and !keep_eval_255(text)) r.eval_code = types.eval_code_spec;
    return r;
}

fn keep_eval_255(text: []const u8) bool {
    assert(text.len < std.math.maxInt(u32));
    const overflow = std.mem.startsWith(u8, text, "Stack overflow");
    return overflow or
        std.mem.startsWith(u8, text, "current state is not a legal state") or
        std.mem.startsWith(u8, text, "TLC can't handle a number this big.");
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

fn run_uncached_model(
    gpa: Allocator,
    io: std.Io,
    m: *Model,
    opts: types.CheckOptions,
    stage2_out: ?*?cache.Stage2Entry,
) OomError!Outcome {
    assert(m.env_ready);
    assert(m.env.frozen);
    assert(opts.workers >= 1);
    if (opts.symbolic) {
        return .{ .result = try symbolic.run_symbolic(gpa, &m.env, opts) };
    }
    if (opts.load_trace_path != null and opts.simulate) {
        return .{ .result = try failure(
            gpa,
            .config_error,
            "-loadTrace is not supported in simulation mode.",
            .{},
        ) };
    }
    m.env.ce_capture = opts.dump_traces.len > 0;
    defer {
        m.env.ce_capture = false;
        m.env.ce_clear();
    }
    if (opts.load_trace_path) |lt_path| {
        dump.load_trace_file(gpa, io, &m.env, opts.load_trace_format.?, lt_path) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            return .{ .result = try failure(
                gpa,
                .config_error,
                "Failed to load trace from {s}: {s}.",
                .{ lt_path, @errorName(err) },
            ) };
        };
    }
    if (opts.simulate) {
        var sim_out = try run_simulate(gpa, io, m, opts);
        try flush_trace_dumps(gpa, io, &m.env, &sim_out.result, opts.dump_traces);
        return sim_out;
    }
    var check = opts;
    if (opts.load_trace_path != null and check.tier_mode == .auto) check.tier_mode = .force_general;
    const want_exact = opts.wants_exact_graph();
    check.record_graph = m.env.live_props.items.len > 0 or want_exact;
    if (want_exact and check.tier_mode == .auto) check.tier_mode = .force_general;
    if (opts.dump_path != null and check.tier_mode == .force_bitpack) {
        return .{ .result = try failure(
            gpa,
            .runtime_error,
            "State dump is only supported on the general tier (--tier auto or general).",
            .{},
        ) };
    }
    if (check.auto_symmetry) return run_with_auto_symmetry(gpa, io, m, check);
    const run: Run = .{
        .gpa = gpa,
        .io = io,
        .env = &m.env,
        .enabled = &m.enabled,
        .opts = check,
        .stage2_out = stage2_out,
    };
    var out = try run.search();
    try flush_trace_dumps(gpa, io, &m.env, &out.result, opts.dump_traces);
    return out;
}

fn flush_trace_dumps(
    gpa: Allocator,
    io: std.Io,
    env: *eval.ModelEnv,
    r: *types.CheckResult,
    specs: []const types.DumpTraceSpec,
) OomError!void {
    assert(env.frozen);
    assert(specs.len <= 16);
    if (specs.len == 0 or env.ce_acts.items.len == 0) return;
    for (specs) |spec| {
        dump.write_trace_dump(gpa, io, env, r.loop_to, spec) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            return set_failure(gpa, r, .runtime_error, "Failed to dump trace to {s}: {s}.", .{
                spec.path, @errorName(err),
            });
        };
    }
}

fn is_stage2_eligible(env: *const eval.ModelEnv, opts: types.CheckOptions) bool {
    assert(env.frozen);
    assert(opts.workers >= 1);
    // Stage 2 re-checks only state invariants: every other per-state, per-transition, or
    // end-of-run check (implied PROPERTY, POSTCONDITION, _POSSIBLE, -continue, recovery,
    // checkpointing, or dumps) forces a fresh search.
    return env.live_props.items.len == 0 and !opts.symbolic and !opts.simulate and
        !opts.continue_on_error and opts.dfid_depth == 0 and !opts.por and
        !opts.auto_symmetry and env.symmetry == null and env.view == null and
        env.implied_actions.items.len == 0 and env.implied_inits.items.len == 0 and
        env.postconditions.items.len == 0 and env.possible.items.len == 0 and
        opts.tier_mode == .auto and opts.dump_path == null and
        opts.dump_traces.len == 0 and opts.load_trace_path == null and
        opts.recover_dir == null and opts.checkpoint_dir == null and
        opts.checkpoint_mins == 0 and opts.checkpoint_levels == 0 and
        opts.capture_graph_max == 0 and
        env.action_constraints.items.len == 0 and env.constraints.items.len == 0;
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

fn run_cached_miss(
    gpa: Allocator,
    io: std.Io,
    m: *Model,
    opts: types.CheckOptions,
    key_in: *const cache.KeyInput,
    stage1_key: cache.Digest,
) OomError!Outcome {
    assert(m.env_ready);
    assert(m.env.frozen);
    assert(opts.cache_dir.len > 0);
    var capture = is_stage2_eligible(&m.env, opts);
    assert(!opts.continue_on_error or !capture);
    var miss = try cache.compute_miss_keys(gpa, key_in, capture);
    defer if (!opts.skip_teardown) miss.deinit(gpa);

    var run_opts = opts;
    var existing_s2_distinct: ?u64 = null;
    if (capture) switch (try try_stage2_cache(
        gpa,
        io,
        m,
        opts,
        stage1_key,
        &miss,
        &existing_s2_distinct,
    )) {
        .hit => |res| return .{ .result = res },
        .miss => {},
        .violated => {
            // The JIT tier never reports violations: go straight to the general tier for
            // the exact shortest counterexample (the cached state space stays valid).
            capture = false;
            run_opts.tier_mode = .force_general;
        },
    };
    var stage2_capture: ?cache.Stage2Entry = null;
    defer if (!opts.skip_teardown) if (stage2_capture) |*s2| s2.deinit(gpa);
    const s2_ptr: ?*?cache.Stage2Entry =
        if (capture and !opts.continue_on_error) &stage2_capture else null;
    var out = try run_uncached_model(gpa, io, m, run_opts, s2_ptr);
    errdefer out.result.deinit(gpa);
    if (out.result.status != .runtime_error and !out.tier_mismatch) {
        try store_cache_after_search(
            gpa,
            io,
            opts,
            stage1_key,
            &miss,
            capture,
            existing_s2_distinct,
            &stage2_capture,
            &out.result,
        );
    }
    return out;
}

fn store_cache_after_search(
    gpa: Allocator,
    io: std.Io,
    opts: types.CheckOptions,
    stage1_key: cache.Digest,
    miss: *const cache.MissKeys,
    capture: bool,
    existing_s2_distinct: ?u64,
    stage2_capture: *?cache.Stage2Entry,
    res: *const types.CheckResult,
) OomError!void {
    assert(opts.cache_dir.len > 0);
    assert(res.status != .runtime_error);
    assert(!opts.continue_on_error or !capture);
    var s1 = try cache.Stage1Entry.from_check_result(gpa, res, miss.invariants);
    defer if (!opts.skip_teardown) s1.deinit(gpa);
    _ = try cache.put_stage1(gpa, io, opts.cache_dir, stage1_key, &s1);

    var snapshot_ready = false;
    if (capture and !opts.continue_on_error and res.status == .ok) {
        if (stage2_capture.*) |*s2| {
            if (s2.state_count == res.distinct and s2.meta.distinct == res.distinct and
                s2.encoded_rows.len <= 256 * 1024 * 1024)
            {
                const ws = try cache.put_stage2(gpa, io, opts.cache_dir, miss.stage2, s2);
                snapshot_ready = (ws == .written);
            }
        } else if (existing_s2_distinct) |d| {
            snapshot_ready = (d == res.distinct);
        }
        if (snapshot_ready) {
            try put_verified_all(gpa, io, opts.cache_dir, miss.stage2, miss.inv_digests);
        }
    }
    _ = try cache.prune_cache(gpa, io, opts.cache_dir, cache_max_entries, cache_max_bytes);
}

const Stage2Probe = union(enum) {
    miss,
    /// A cached state violates an edited invariant (or fails to evaluate it).
    violated,
    hit: types.CheckResult,
};

fn put_verified_all(
    gpa: Allocator,
    io: std.Io,
    dir: []const u8,
    stage2_key: cache.Digest,
    digests: []const cache.InvariantDigest,
) OomError!void {
    assert(dir.len > 0);
    assert(digests.len <= std.math.maxInt(u32));
    for (digests) |d| _ = try cache.put_verified(gpa, io, dir, stage2_key, d.digest);
}

fn is_stage2_entry_complete(var_count: u32, entry: *const cache.Stage2Entry) bool {
    assert(entry.var_names.len == entry.var_count);
    assert(var_count <= std.math.maxInt(u16));
    if (entry.var_count != var_count) return false;
    if (entry.state_count != entry.meta.distinct) return false;
    if (entry.meta.distinct < entry.meta.init_distinct) return false;
    if (entry.meta.generated < entry.meta.distinct) return false;
    if (entry.meta.generated < entry.meta.init_generated) return false;
    return entry.packed_kind == 0;
}

fn try_stage2_cache(
    gpa: Allocator,
    io: std.Io,
    m: *Model,
    opts: types.CheckOptions,
    stage1_key: cache.Digest,
    miss: *const cache.MissKeys,
    existing_s2_distinct: *?u64,
) OomError!Stage2Probe {
    assert(m.env.frozen);
    assert(opts.cache_dir.len > 0);
    assert(!opts.continue_on_error);
    existing_s2_distinct.* = null;
    var entry = switch (try cache.get_stage2(gpa, io, opts.cache_dir, miss.stage2)) {
        .hit => |entry_in| entry_in,
        .miss => return .miss,
    };
    defer if (!opts.skip_teardown) entry.deinit(gpa);
    if (!is_stage2_entry_complete(m.env.var_count(), &entry)) return .miss;
    existing_s2_distinct.* = entry.meta.distinct;
    // ASSUME is outside the Stage 2 key: let the search report a failing one.
    if (try assumption_failure(gpa, &m.env)) |af_in| {
        var af = af_in;
        af.deinit(gpa);
        return .miss;
    }
    switch (try recheck_stage2_entry(gpa, m, &entry)) {
        .miss => return .miss,
        .violated => return .violated,
        .ok => {},
    }
    try put_verified_all(gpa, io, opts.cache_dir, miss.stage2, miss.inv_digests);
    var res = entry.meta.ok_result();
    errdefer res.deinit(gpa);
    var s1 = try cache.Stage1Entry.from_check_result(gpa, &res, miss.invariants);
    defer if (!opts.skip_teardown) s1.deinit(gpa);
    _ = try cache.put_stage1(gpa, io, opts.cache_dir, stage1_key, &s1);
    _ = try cache.prune_cache(gpa, io, opts.cache_dir, cache_max_entries, cache_max_bytes);
    return .{ .hit = res };
}

const Stage2Verdict = enum { miss, ok, violated };

/// Re-checks the invariants on a cached row-encoded Stage 2 state set; packed snapshots (no
/// current engine writes them) are a miss.
fn recheck_stage2_entry(
    gpa: Allocator,
    m: *Model,
    entry: *const cache.Stage2Entry,
) OomError!Stage2Verdict {
    assert(m.env.frozen);
    assert(entry.var_names.len == entry.var_count);
    defer m.env.reset_scratch();
    if (entry.packed_kind != 0) return .miss;
    var res = (try cache.recheck_invariants_from_stage2(gpa, &m.env, entry)) orelse
        return .miss;
    defer res.deinit(gpa);
    return if (res.status == .ok) .ok else .violated;
}

fn run_with_auto_symmetry(
    gpa: Allocator,
    io: std.Io,
    m: *Model,
    opts: types.CheckOptions,
) OomError!Outcome {
    assert(m.env_ready);
    assert(m.env.frozen);
    assert(opts.auto_symmetry);
    const setup = try auto_symmetry.analyze_and_install(
        gpa,
        &m.strings,
        &m.store,
        &m.env,
        opts,
    );
    var run_opts = opts;
    if (setup.active) run_opts.skip_teardown = false;
    const run: Run = .{
        .gpa = gpa,
        .io = io,
        .env = &m.env,
        .enabled = &m.enabled,
        .opts = run_opts,
    };
    var out = try run.search();
    errdefer out.result.deinit(gpa);
    if (!setup.active) {
        out.result.auto_sym_fallback_reason = setup.fallback_reason;
        return out;
    }
    if (out.result.status != .ok) {
        m.env.symmetry = null;
        const ok = try auto_symmetry.verify_counterexample_trace(gpa, &m.env, &out.result);
        if (!ok) {
            out.result.deinit(gpa);
            m.env.reset_scratch();
            m.env.ctx.assert_failed = false;
            const fb_run: Run = .{
                .gpa = gpa,
                .io = io,
                .env = &m.env,
                .enabled = &m.enabled,
                .opts = opts,
            };
            var fb = try fb_run.search();
            fb.result.auto_sym_active = false;
            fb.result.auto_sym_fallback_reason = "runtime asymmetry detected during replay";
            return fb;
        }
    }
    out.result.auto_sym_active = true;
    out.result.auto_sym_blocks = setup.block_count;
    out.result.auto_sym_elems = setup.total_elems;
    return out;
}

fn run_simulate(
    gpa: Allocator,
    io: std.Io,
    m: *Model,
    opts: types.CheckOptions,
) OomError!Outcome {
    assert(opts.simulate);
    assert(m.env.frozen);
    var sim_opts: simulate.SimOptions = .{
        .seed = opts.sim_seed,
        .aril = opts.sim_aril,
        .max_depth = opts.sim_depth,
        .num_traces = opts.sim_num,
        .check_deadlock = opts.check_deadlock,
        .stats = opts.sim_stats,
        .trace_file = opts.sim_file,
        .diff_trace = opts.diff_trace,
    };
    const run: Run = .{
        .gpa = gpa,
        .io = io,
        .env = &m.env,
        .enabled = &m.enabled,
        .opts = opts,
    };
    var low: Lowered = undefined;
    var has_low = false;
    defer if (has_low and !opts.skip_teardown) low.deinit(gpa);
    var sim_ctx: SimLiveCtx = undefined;
    if (m.env.live_props.items.len > 0) {
        var pre: types.CheckResult = .{ .status = .ok };
        if (!try low.init_in_place(run, &pre, false)) {
            pre.simulated = true;
            return .{ .result = pre };
        }
        has_low = true;
        if (low.is_tautology()) {
            try set_failure(gpa, &pre, .tautology, "The temporal property is a tautology.", .{});
            pre.simulated = true;
            return .{ .result = pre };
        }
        sim_ctx = .{ .run = run, .low = &low };
        sim_opts.live_hook = .{ .ctx = &sim_ctx, .check_trace_fn = SimLiveCtx.check_trace };
    }
    var out = try simulate.run_general(gpa, io, &m.env, sim_opts);
    out.result.simulated = true;
    out.result.sim_traces = out.stats.traces_completed;
    out.result.sim_avg_depth = out.stats.avg_depth;
    out.result.sim_seed = out.stats.seed_used;
    return .{ .result = out.result };
}

const SimLiveCtx = struct {
    run: Run,
    low: *Lowered,

    fn check_trace(
        raw: *anyopaque,
        graph: *const types.CsrGraph,
        rows: []const ValueId,
        result: *types.CheckResult,
    ) simulate.Error!bool {
        const self: *SimLiveCtx = @ptrCast(@alignCast(raw));
        assert(result.status == .ok);
        assert(rows.len == @as(usize, self.run.env.var_count()) * graph.state_count);
        try check_rows(self.run, self.low, graph, rows, result);
        return result.status != .ok;
    }
};

/// What `TLCGet("config")` reports: deadlock checking (off by `CHECK_DEADLOCK FALSE` or the
/// command line), the worker count, and an explicit `-seed`.
fn apply_tlc_config_with_time(io: std.Io, env: *eval.ModelEnv, opts: types.CheckOptions) void {
    assert(opts.workers >= 1);
    assert(env.frozen);
    set_tlc_config(env, opts);
    if (comptime builtin.target.os.tag != .freestanding) {
        const secs = std.Io.Timestamp.now(io, .real).toSeconds();
        if (secs > 0) env.ctx.java_time = secs;
    }
}

fn set_tlc_config(env: *eval.ModelEnv, opts: types.CheckOptions) void {
    assert(env.frozen);
    assert(opts.workers >= 1);
    env.ctx.config.deadlock = opts.check_deadlock and env.check_deadlock;
    env.ctx.config.workers = opts.workers;
    env.ctx.echo = opts.echo_prints;
    env.ctx.config.fingerprint = @intCast(opts.fp_index);
    if (opts.sim_seed_set) env.ctx.config.seed = @bitCast(opts.sim_seed);
}

/// A configuration with neither INIT nor SPECIFICATION. For a model without variables, NEXT,
/// invariants, action constraints, or properties TLC checks the assumptions and postconditions.
fn constant_only(gpa: Allocator, m: *Model) OomError!types.CheckResult {
    assert(m.env_ready);
    assert(m.cfg.spec_name == invalid);
    assert(m.cfg.init_name == invalid);
    const cfg = &m.cfg;
    const trivial = m.env.var_count() == 0 and cfg.next_name == invalid and
        cfg.invariants.items.len == 0 and cfg.properties.items.len == 0 and
        cfg.action_constraints.items.len == 0;
    if (!trivial) return failure(
        gpa,
        .config_error,
        "The configuration file did not specify the initial state predicate.",
        .{},
    );
    if (try assumption_failure(gpa, &m.env)) |r| return r;
    if (try simulate.check_postconditions(gpa, &m.env)) |r| return r;
    assert(m.env.init_preds.items.len == 0);
    return .{ .status = .ok, .generated = 0, .distinct = 0, .depth = 0 };
}

/// The result for the first false (exit 10) or failing ASSUME, or null when all of them hold.
fn assumption_failure(gpa: Allocator, env: *eval.ModelEnv) OomError!?types.CheckResult {
    assert(env.frozen);
    assert(env.frames.items.len == 0);
    if (env.assumptions_checked) return null;
    return simulate.check_assumptions_failure(gpa, env);
}

// ==================================================================== tiers

/// Initializes `low` in place when `run` has temporal properties and checks for tautologies.
/// Returns a terminal pre-search result on lowering error or tautology, or null on success.
fn prepare_lowered(
    run: Run,
    low: *Lowered,
    has_low: *bool,
) OomError!?types.CheckResult {
    assert(run.env.frozen);
    assert(!has_low.*);
    if (run.env.live_props.items.len == 0) return null;
    var pre: types.CheckResult = .{ .status = .ok };
    if (!try low.init_in_place(run, &pre, true)) return pre;
    has_low.* = true;
    if (low.is_tautology()) {
        try set_failure(run.gpa, &pre, .tautology, "The temporal property is a tautology.", .{});
        return pre;
    }
    return null;
}

/// What the native JIT tier did with a model: a final verdict, or why it declined.
const JitStep = union(enum) {
    done: types.CheckResult,
    declined: []const u8,
};

const Run = struct {
    gpa: Allocator,
    io: std.Io,
    env: *eval.ModelEnv,
    enabled: *const EnabledMap,
    opts: types.CheckOptions,
    stage2_out: ?*?cache.Stage2Entry = null,
    assumptions_verified: bool = false,
    pre_low: ?*Lowered = null,

    fn search(run: Run) OomError!Outcome {
        assert(run.env.frozen);
        assert(run.opts.record_graph ==
            (run.env.live_props.items.len > 0 or run.opts.wants_exact_graph()));
        switch (run.opts.tier_mode) {
            .force_general => return .{ .result = try run.general() },
            .auto => return .{ .result = try run.search_auto() },
            .force_bitpack => return .{ .result = try run.search_forced_jit() },
            .compare_tiers => return run.compare(),
        }
    }

    /// `--tier bitpack`: the native JIT tier alone; every decline is a loud runtime error.
    fn search_forced_jit(run: Run) OomError!types.CheckResult {
        assert(run.opts.tier_mode == .force_bitpack);
        assert(run.env.frozen);
        var cur = run;
        switch (try cur.jit_step()) {
            .done => |r| {
                var res = r;
                if (run.opts.por) res.por_fallback_reason = "bitpack tier forced";
                return res;
            },
            .declined => |why| return try failure(
                run.gpa,
                .runtime_error,
                "The bitpack tier declined this model ({s}) (--tier bitpack); " ++
                    "use --tier auto or general.",
                .{why},
            ),
        }
    }

    /// The native JIT on the safety-only `--tier auto` subset: a verdict, or the decline reason
    /// (the caller then falls back to the general tier). Verifies ASSUME once, first.
    fn jit_step(run: *Run) OomError!JitStep {
        assert(run.env.frozen);
        assert(run.opts.workers >= 1);
        if (comptime !allow_jit) return .{ .declined = "the native JIT is not in this build" };
        if (run.stage2_out != null) return .{ .declined = "stage2 cache needs the default engine" };
        if (run.env.live_props.items.len > 0) {
            return .{ .declined = "temporal properties need the default engine" };
        }
        if (run.opts.record_graph) {
            return .{ .declined = "state-graph recording needs the default engine" };
        }
        if (run.opts.max_states > 0 or run.opts.cancel_flag != null) {
            return .{ .declined = "-maxStates/cancellation need the default engine" };
        }
        if (!run.assumptions_verified) {
            if (try assumption_failure(run.gpa, run.env)) |af| return .{ .done = af };
            run.assumptions_verified = true;
        }
        var jit_opts = run.opts;
        jit_opts.tier_mode = .auto;
        jit_opts.por = false;
        switch (try aot.try_run_jit(run.gpa, run.env, jit_opts)) {
            .checked => |r| {
                var res = r;
                res.used_jit = true;
                return .{ .done = res };
            },
            .declined => |why| return .{ .declined = why },
        }
    }

    fn search_auto(run: Run) OomError!types.CheckResult {
        assert(run.opts.tier_mode == .auto);
        assert(run.env.frozen);
        if (run.opts.max_states > 0 or run.opts.cancel_flag != null) return run.general();
        if (run.opts.por) return run.search_auto_por();
        var cur = run;
        var jit_decline: ?[]const u8 = null;
        if (comptime allow_jit) {
            switch (try cur.jit_step()) {
                .done => |r| return r,
                .declined => |why| jit_decline = why,
            }
        }
        var res = try cur.general();
        res.jit_decline_reason = jit_decline;
        return res;
    }

    fn search_auto_por(run: Run) OomError!types.CheckResult {
        assert(run.opts.por);
        assert(run.opts.tier_mode == .auto);
        var plan = try por.PorPlan.build(run.gpa, run.env, run.opts);
        const eligible = plan.active();
        const reason = plan.fallback_reason;
        plan.deinit(run.gpa);
        if (eligible) return run.general();
        var fallback_run = run;
        fallback_run.opts.por = false;
        var jit_why: ?[]const u8 = null;
        if (comptime allow_jit) {
            switch (try fallback_run.jit_step()) {
                .done => |r| {
                    var res = r;
                    res.por_fallback_reason = reason;
                    return res;
                },
                .declined => |why| jit_why = why,
            }
        }
        var res = try fallback_run.general();
        res.por_fallback_reason = reason;
        res.jit_decline_reason = jit_why;
        return res;
    }

    /// The general tier: pre-BFS temporal lowering, safety search (+ on-the-fly monitors &
    /// periodic liveness), optional state-graph dump, final liveness, and postconditions.
    fn general(run: Run) OomError!types.CheckResult {
        assert(run.env.frozen);
        assert(run.opts.workers >= 1);
        var owned_low: Lowered = undefined;
        var has_owned_low = false;
        defer if (has_owned_low and !run.opts.skip_teardown) owned_low.deinit(run.gpa);
        const low_ptr: ?*Lowered = if (run.pre_low) |p| p else blk: {
            if (try prepare_lowered(run, &owned_low, &has_owned_low)) |pre| return pre;
            break :blk if (has_owned_low) &owned_low else null;
        };
        if (low_ptr) |lp| {
            if (try run.try_init_pruned_general(lp)) |pruned| return pruned;
        }
        var graph = types.CsrGraph.init_empty();
        defer if (!run.opts.skip_teardown) graph.deinit(run.gpa);
        var rows: std.ArrayList(ValueId) = .empty;
        defer if (!run.opts.skip_teardown) rows.deinit(run.gpa);
        var packed_graph: general_bfs.PackedGraph = .empty;
        defer if (!run.opts.skip_teardown) packed_graph.deinit(run.gpa);
        var hooks_ctx: LiveHooksCtx = .{ .run = run, .low = low_ptr orelse &owned_low };
        defer if (!run.opts.skip_teardown) hooks_ctx.deinit();
        const hooks: ?general_bfs.TemporalHooks = if (low_ptr != null) hooks_ctx.hooks() else null;
        const want_packed = run.opts.record_graph and !run.opts.wants_exact_graph();
        var r = try run.general_search_packed(
            &graph,
            &rows,
            if (want_packed) &packed_graph else null,
            hooks,
        );
        errdefer r.deinit(run.gpa);
        try auto_symmetry.refine_invariant_eval_nested(run.gpa, run.env, &r);
        const pg_opt: ?*const general_bfs.PackedGraph = if (packed_graph.active())
            &packed_graph
        else
            null;
        if (run.opts.dump_path) |path| try run.write_dump(path, &graph, rows.items, &r);
        if (r.hit_state_limit or r.cancelled) return r;
        const completed_states: u64 = r.completed_expands;
        const pending_ok = r.status == .ok or
            (r.status == .runtime_error and hooks_ctx.pending_state < completed_states);
        if (pending_ok and hooks_ctx.pending_hit != null) {
            const hit = hooks_ctx.pending_hit.?;
            hooks_ctx.pending_hit = null;
            if (r.status == .runtime_error) reset_err_for_safety_hit(run.gpa, &r);
            try report_safety_hit(run, rows.items, pg_opt, run.env.var_count(), hit, &r);
        }
        if (r.status == .runtime_error) {
            if (low_ptr) |lp| {
                if (lp.safety_mon != null and !use_online_safety_mon(run, lp)) {
                    try check_deferred_safety_on_err(run, lp, &graph, rows.items, pg_opt, &r);
                }
            }
        }
        if (r.status == .ok) {
            if (low_ptr) |lp| {
                if ((lp.safety_mon != null and !use_online_safety_mon(run, lp)) or
                    lp.norm.branch_count() > 0)
                {
                    try check_temporal_graph(run, lp, &graph, rows.items, pg_opt, &r);
                }
            }
        }
        return run.finish_general_post(&graph, rows.items, r);
    }

    fn check_deferred_safety_on_err(
        run: Run,
        low: *Lowered,
        graph: *const types.CsrGraph,
        rows: []const ValueId,
        pg_opt: ?*const general_bfs.PackedGraph,
        r: *types.CheckResult,
    ) OomError!void {
        assert(r.status == .runtime_error);
        assert(low.safety_mon != null);
        if (graph.state_count == 0) return;
        const completed_states: u64 = r.completed_expands;
        if (completed_states == 0) return;
        if (r.depth <= 1 and r.eval_code == types.eval_code_invariant) return;
        var probe: types.CheckResult = .{};
        try check_safety_graph_ext(run, low, graph, rows, pg_opt, &.{}, &probe);
        if (probe.status == .ok) {
            probe.deinit(run.gpa);
            return;
        }
        reset_err_for_safety_hit(run.gpa, r);
        r.status = probe.status;
        r.violated_name = probe.violated_name;
        r.message = probe.message;
        r.trace_text = probe.trace_text;
        r.loop_to = probe.loop_to;
        r.initial_violation = probe.initial_violation;
        r.safety_temporal = probe.safety_temporal;
        r.eval_code = probe.eval_code;
        r.eval_nested = probe.eval_nested;
    }

    fn reset_err_for_safety_hit(gpa: Allocator, r: *types.CheckResult) void {
        assert(r.status == .runtime_error);
        const saved = r.*;
        r.deinit(gpa);
        r.* = .{
            .status = .ok,
            .generated = saved.generated,
            .distinct = saved.distinct,
            .queue = saved.queue,
            .completed_expands = saved.completed_expands,
            .depth = saved.depth,
            .init_generated = saved.init_generated,
            .init_distinct = saved.init_distinct,
            .outdegree = saved.outdegree,
        };
        assert(r.status == .ok);
    }

    fn finish_general_post(
        run: Run,
        graph: *types.CsrGraph,
        rows: []const ValueId,
        r_in: types.CheckResult,
    ) OomError!types.CheckResult {
        var r = r_in;
        errdefer r.deinit(run.gpa);
        assert(run.env.frozen);
        assert(run.opts.workers >= 1);
        if (r.status == .ok and run.env.live_props.items.len > 0) {
            if (try simulate.check_postconditions(run.gpa, run.env)) |pf_in| {
                var pf = pf_in;
                pf.generated = r.generated;
                pf.distinct = r.distinct;
                pf.queue = r.queue;
                pf.depth = r.depth;
                pf.init_generated = r.init_generated;
                pf.init_distinct = r.init_distinct;
                r.deinit(run.gpa);
                r = pf;
            }
        }
        if (run.stage2_out != null and !run.opts.record_graph and r.status == .ok) {
            try capture_stage2_general(run, rows, &r);
        }
        if (run.opts.capture_graph_max > 0 and graph.state_count > 0) {
            r.graph_export = try capture_graph_export(
                run.gpa,
                run.env,
                graph,
                rows,
                run.opts.capture_graph_max,
            );
        }
        return r;
    }

    /// Captures a row-encoded Stage 2 cache snapshot from the general tier.
    fn capture_stage2_general(
        run: Run,
        rows: []const ValueId,
        r: *const types.CheckResult,
    ) OomError!void {
        const out_ptr = run.stage2_out.?;
        assert(out_ptr.* == null);
        assert(r.status == .ok);
        const n = run.env.var_count();
        if (n == 0 or r.distinct > cache_stage2_row_cap) return;
        const distinct_usize: usize = @intCast(r.distinct);
        const expect_len = std.math.mul(usize, distinct_usize, n) catch return;
        if (rows.len != expect_len) return;
        const meta: cache.Stage2Meta = .{
            .generated = r.generated,
            .distinct = r.distinct,
            .depth = r.depth,
            .init_generated = r.init_generated,
            .init_distinct = r.init_distinct,
            .outdegree = r.outdegree,
        };
        out_ptr.* = try cache.Stage2Entry.from_rows(run.gpa, run.env, meta, rows, &.{});
    }

    fn capture_graph_export(
        gpa: Allocator,
        env: *eval.ModelEnv,
        graph: *types.CsrGraph,
        rows: []const ValueId,
        cap: u32,
    ) OomError!*types.GraphExport {
        assert(cap > 0);
        assert(graph.state_count > 0);
        const ge = try gpa.create(types.GraphExport);
        ge.* = .{};
        errdefer {
            ge.deinit(gpa);
            gpa.destroy(ge);
        }
        ge.level_counts = try count_graph_levels(gpa, graph.level[0..graph.state_count]);
        ge.vars = try copy_var_names(gpa, env);
        if (graph.state_count <= cap) {
            const states_text = if (env.var_count() == 0)
                try dump.empty_states(gpa, graph.state_count)
            else
                try dump.format_general_states(gpa, env, rows);
            errdefer dump.free_texts(gpa, states_text);
            const actions = try dump.general_action_names(gpa, env);
            ge.states_text = states_text;
            ge.actions = actions;
            ge.graph = graph.*;
            graph.* = types.CsrGraph.init_empty();
        }
        return ge;
    }

    fn count_graph_levels(gpa: Allocator, levels: []const u32) OomError![]u32 {
        assert(levels.len > 0);
        var max_lvl: u32 = 0;
        for (levels) |lvl| {
            if (lvl > max_lvl) max_lvl = lvl;
        }
        assert(max_lvl > 0);
        const counts = try gpa.alloc(u32, max_lvl);
        @memset(counts, 0);
        for (levels) |lvl| {
            if (lvl > 0 and lvl <= max_lvl) counts[lvl - 1] += 1;
        }
        return counts;
    }

    fn copy_var_names(gpa: Allocator, env: *const eval.ModelEnv) OomError![][]u8 {
        const n = env.vars.items.len;
        assert(n < std.math.maxInt(u32));
        if (n == 0) return &.{};
        const out = try gpa.alloc([]u8, n);
        var done: usize = 0;
        errdefer {
            for (out[0..done]) |s| gpa.free(s);
            gpa.free(out);
        }
        while (done < n) : (done += 1) {
            out[done] = try gpa.dupe(u8, env.name_text(env.vars.items[done]));
        }
        assert(done == n);
        return out;
    }

    fn write_dump(
        run: Run,
        path: []const u8,
        graph: *const types.CsrGraph,
        rows: []const ValueId,
        r: *types.CheckResult,
    ) OomError!void {
        assert(path.len > 0);
        assert(run.opts.record_graph);
        const fail_on_err = r.status == .ok;
        if (comptime builtin.target.os.tag == .freestanding) {
            if (fail_on_err) return set_failure(
                run.gpa,
                r,
                .runtime_error,
                "State dump is unavailable here.",
                .{},
            );
            return;
        }
        const base = std.fs.path.basename(path);
        if (base.len == 0) {
            if (fail_on_err) return set_failure(
                run.gpa,
                r,
                .runtime_error,
                "Invalid dump path: {s}",
                .{path},
            );
            return;
        }
        const states = if (run.env.var_count() == 0 and graph.state_count > 0)
            try dump.empty_states(run.gpa, graph.state_count)
        else
            try dump.format_general_states(run.gpa, run.env, rows);
        defer dump.free_texts(run.gpa, states);
        const acts = try dump.general_action_names(run.gpa, run.env);
        defer dump.free_texts(run.gpa, acts);
        const fmt: dump.DumpFormat = if (run.opts.dump_dot) .dot else .tlc_text;
        const dir_path = std.fs.path.dirname(path) orelse ".";
        var dir = (if (std.fs.path.isAbsolute(dir_path))
            std.Io.Dir.openDirAbsolute(run.io, dir_path, .{})
        else
            std.Io.Dir.cwd().openDir(run.io, dir_path, .{})) catch |err| {
            if (!fail_on_err) return;
            return set_failure(run.gpa, r, .runtime_error, "Cannot open dump directory {s}: {s}", .{
                dir_path, @errorName(err),
            });
        };
        defer dir.close(run.io);
        dump.write_to_file(run.io, dir, base, fmt, graph, states, acts) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            if (!fail_on_err) return;
            return set_failure(run.gpa, r, .runtime_error, "Cannot write dump file {s}: {s}", .{
                path, @errorName(err),
            });
        };
    }

    /// The general safety search; with temporal properties it also fills `graph` and `rows`.
    fn general_search(
        run: Run,
        graph: *types.CsrGraph,
        rows: *std.ArrayList(ValueId),
    ) OomError!types.CheckResult {
        return run.general_search_ext(graph, rows, null);
    }

    fn general_search_packed(
        run: Run,
        graph: *types.CsrGraph,
        rows: *std.ArrayList(ValueId),
        packed_graph: ?*general_bfs.PackedGraph,
        hooks: ?general_bfs.TemporalHooks,
    ) OomError!types.CheckResult {
        assert(graph.state_count == 0);
        assert(rows.items.len == 0);
        const capture_s2 = run.stage2_out != null and !run.opts.record_graph;
        const want: ?*types.CsrGraph = if (run.opts.record_graph) graph else null;
        const want_rows: ?*std.ArrayList(ValueId) =
            if (run.opts.record_graph or capture_s2) rows else null;
        return general_bfs.run_general_bfs_packed(
            run.gpa,
            run.env,
            run.opts,
            want,
            want_rows,
            packed_graph,
            hooks,
        );
    }

    fn general_search_ext(
        run: Run,
        graph: *types.CsrGraph,
        rows: *std.ArrayList(ValueId),
        hooks: ?general_bfs.TemporalHooks,
    ) OomError!types.CheckResult {
        assert(graph.state_count == 0);
        assert(rows.items.len == 0);
        const want: ?*types.CsrGraph = if (run.opts.record_graph) graph else null;
        const want_rows: ?*std.ArrayList(ValueId) = if (run.opts.record_graph) rows else null;
        return general_bfs.run_general_bfs_ext(
            run.gpa,
            run.env,
            run.opts,
            want,
            want_rows,
            hooks,
        );
    }

    fn general_live(
        run: Run,
        graph: *const types.CsrGraph,
        rows: []const ValueId,
        r: *types.CheckResult,
    ) OomError!void {
        assert(r.status == .ok);
        assert(graph.state_count == r.distinct);
        try check_live(run, graph, rows, r);
    }

    const InitSafetyTask = struct {
        seed_start: u32,
        seed_len: u32,
        bad_state: TempId,
    };

    const init_prune_max_inits: usize = 4096;

    fn can_try_init_prune(run: Run, low: *const Lowered) bool {
        assert(run.env.frozen);
        assert(run.opts.workers >= 1);
        if (low.safety_mon != null or low.norm.groups.items.len == 0) return false;
        if (run.opts.wants_exact_graph()) return false;
        if (run.opts.recover_dir != null or run.opts.store_dir != null) return false;
        if (run.opts.checkpoint_mins > 0 or run.opts.checkpoint_levels > 0) return false;
        if (run.opts.dfid_depth > 0 or run.opts.continue_on_error) return false;
        if (run.env.view != null or run.env.symmetry != null) return false;
        if (run.env.drivers.items.len > 0 or run.env.possible.items.len > 0) return false;
        if (run.env.init_preds.items.len == 0 or run.env.actions.items.len == 0) return false;
        if (run.env.var_count() == 0 or run.env.ctx.reg_keys.items.len > 0) return false;
        return true;
    }

    fn eval_init_atoms_ok(
        run: Run,
        low: *const Lowered,
        vm: *general_ir.VmExec,
        row: []const ValueId,
        err_text: *std.ArrayList(u8),
    ) OomError!bool {
        assert(run.env.frozen);
        assert(row.len == run.env.var_count());
        const actx: SafetyAtomCtx = .{
            .env = run.env,
            .atoms = low.lw.atoms.items,
            .all_rows = &.{},
            .extra_row = row,
            .n = run.env.var_count(),
            .err_text = err_text,
            .gpa = run.gpa,
            .live_ir = &low.live_ir,
            .vm = vm,
        };
        for (low.lw.atoms.items, 0..) |a, ai| {
            if (a.kind == .action_pred) continue;
            _ = SafetyAtomCtx.eval_atom(&actx, liveness.invalid_id, @intCast(ai)) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                return false;
            };
        }
        return true;
    }

    fn collect_init_prune_rows(
        run: Run,
        low: *const Lowered,
        in_model_rows: *std.ArrayList(ValueId),
    ) OomError!bool {
        assert(run.env.frozen);
        assert(in_model_rows.items.len == 0);
        const n = run.env.var_count();
        assert(n > 0);
        const saved_echo = run.env.ctx.echo;
        const saved_print = run.env.ctx.print_log.items.len;
        const saved_regs = run.env.ctx.reg_keys.items.len;
        run.env.ctx.echo = false;
        defer {
            run.env.ctx.echo = saved_echo;
            run.env.ctx.print_log.shrinkRetainingCapacity(saved_print);
            run.env.reset_scratch();
        }
        if (try assumption_failure(run.gpa, run.env)) |af_in| {
            var af = af_in;
            af.deinit(run.gpa);
            return false;
        }
        var raw: std.ArrayList(ValueId) = .empty;
        defer raw.deinit(run.gpa);
        run.env.eval_init(&raw) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            run.env.pool.msg_reset();
            return false;
        };
        if (run.env.ctx.reg_keys.items.len != saved_regs or run.env.ctx.stop_requested) {
            return false;
        }
        const total = raw.items.len / n;
        if (total == 0 or total > init_prune_max_inits) return false;
        var vm: general_ir.VmExec = .{};
        defer vm.deinit(run.gpa);
        var err_text: std.ArrayList(u8) = .empty;
        defer err_text.deinit(run.gpa);
        var k: usize = 0;
        while (k < total) : (k += 1) {
            const row = raw.items[k * n ..][0..n];
            if (!try eval_init_atoms_ok(run, low, &vm, row, &err_text)) return false;
            var in_model = true;
            for (run.env.constraints.items) |c| {
                const ok = run.env.eval_pred(c, row, null) catch |err| {
                    if (err == error.OutOfMemory) return error.OutOfMemory;
                    run.env.pool.msg_reset();
                    return false;
                };
                if (!ok) {
                    in_model = false;
                    break;
                }
            }
            if (!in_model) continue;
            for (row) |v| {
                const p = run.env.pool.promote(v) catch |err| {
                    if (err == error.OutOfMemory) return error.OutOfMemory;
                    run.env.pool.msg_reset();
                    return false;
                };
                try in_model_rows.append(run.gpa, p);
            }
        }
        return in_model_rows.items.len > 0 and run.env.ctx.reg_keys.items.len == saved_regs;
    }

    fn plan_init_prune_tasks(
        run: Run,
        low: *const Lowered,
        in_model_rows: []const ValueId,
        tasks: *std.ArrayList(InitSafetyTask),
        task_seeds: *std.ArrayList(ValueId),
    ) OomError!bool {
        assert(run.env.frozen);
        assert(in_model_rows.len > 0);
        const n = run.env.var_count();
        const n_inits: u32 = @intCast(in_model_rows.len / n);
        assert(n_inits > 0);
        var vm: general_ir.VmExec = .{};
        defer vm.deinit(run.gpa);
        var err_text: std.ArrayList(u8) = .empty;
        defer err_text.deinit(run.gpa);
        const actx: SafetyAtomCtx = .{
            .env = run.env,
            .atoms = low.lw.atoms.items,
            .all_rows = in_model_rows,
            .n = n,
            .err_text = &err_text,
            .gpa = run.gpa,
            .live_ir = &low.live_ir,
            .vm = &vm,
        };
        const ev = actx.safety_eval();
        var matched: std.ArrayList(u32) = .empty;
        defer matched.deinit(run.gpa);
        for (low.norm.groups.items) |*g| {
            matched.clearRetainingCapacity();
            var si: u32 = 0;
            while (si < n_inits) : (si += 1) {
                const hit = liveness.tableau_matches_state(
                    &low.pool,
                    &g.tableau,
                    si,
                    ev,
                ) catch |e| {
                    if (e == error.OutOfMemory) return error.OutOfMemory;
                    return false;
                };
                if (hit) try matched.append(run.gpa, si);
            }
            if (matched.items.len == 0) continue;
            const bad = liveness.match_init_safety_tf(&low.pool, g.tf) orelse return false;
            if (matched.items.len * 2 > n_inits) return false;
            const start: u32 = @intCast(task_seeds.items.len);
            for (matched.items) |ms| {
                try task_seeds.appendSlice(run.gpa, in_model_rows[@as(usize, ms) * n ..][0..n]);
            }
            try tasks.append(run.gpa, .{
                .seed_start = start,
                .seed_len = @intCast(task_seeds.items.len - start),
                .bad_state = bad,
            });
        }
        return true;
    }

    fn verify_init_safety_task(
        run: Run,
        low: *Lowered,
        seeds: []const ValueId,
        bad_state: TempId,
        sub_cap: u32,
    ) OomError!bool {
        assert(run.env.frozen);
        assert(seeds.len > 0);
        assert(sub_cap >= 1);
        var sub_opts = run.opts;
        sub_opts.record_graph = true;
        sub_opts.check_deadlock = false;
        sub_opts.dump_path = null;
        sub_opts.capture_graph_max = 0;
        sub_opts.skip_teardown = false;
        var sub_graph = types.CsrGraph.init_empty();
        defer sub_graph.deinit(run.gpa);
        var sub_rows: std.ArrayList(ValueId) = .empty;
        defer sub_rows.deinit(run.gpa);
        var sub_pg: general_bfs.PackedGraph = .empty;
        defer sub_pg.deinit(run.gpa);
        var hit_cap = false;
        var sub_r = try general_bfs.run_general_bfs_seeds(
            run.gpa,
            run.env,
            sub_opts,
            &sub_graph,
            &sub_rows,
            &sub_pg,
            seeds,
            sub_cap,
            &hit_cap,
        );
        defer sub_r.deinit(run.gpa);
        if (hit_cap or sub_r.status != .ok) return false;
        const pg_opt: ?*const general_bfs.PackedGraph = if (sub_pg.active()) &sub_pg else null;
        return run.scan_sub_graph_bad_state(low, &sub_graph, sub_rows.items, pg_opt, bad_state);
    }

    fn scan_sub_graph_bad_state(
        run: Run,
        low: *Lowered,
        sub_graph: *const types.CsrGraph,
        sub_rows: []const ValueId,
        pg_opt: ?*const general_bfs.PackedGraph,
        bad_state: TempId,
    ) OomError!bool {
        assert(run.env.frozen);
        assert(bad_state < low.pool.nodes.items.len);
        if (sub_graph.state_count >= 512) {
            try low.live_ir.ensure_jit(
                run.gpa,
                &run.env.pool,
                if (pg_opt) |pg| &pg.schema else null,
            );
        }
        var vm: general_ir.VmExec = .{};
        defer vm.deinit(run.gpa);
        var err_text: std.ArrayList(u8) = .empty;
        defer err_text.deinit(run.gpa);
        const actx: SafetyAtomCtx = .{
            .env = run.env,
            .atoms = low.lw.atoms.items,
            .all_rows = sub_rows,
            .n = run.env.var_count(),
            .err_text = &err_text,
            .gpa = run.gpa,
            .live_ir = &low.live_ir,
            .vm = &vm,
            .packed_graph = pg_opt,
            .graph = sub_graph,
        };
        const ev = actx.safety_eval();
        var s: u32 = 0;
        while (s < sub_graph.state_count) : (s += 1) {
            const bad_hit = liveness.eval_state_temp(&low.pool, bad_state, s, ev) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                return false;
            };
            if (bad_hit) return false;
        }
        return true;
    }

    /// Initial-state tableau pruning + `P => []Q` initial-gated safety decomposition (W23-4B).
    /// When every liveness group is either dead at `Init` or `P /\ <>R` over a small subset of
    /// `Init`, runs the main BFS without recording the state graph (`record_graph = false`) and
    /// verifies each `P /\ <>R` by a tiny seeded sub-BFS. On any hit, cap, or error, returns null
    /// so the caller falls back to the full recorded liveness check with 100% exact parity.
    fn try_init_pruned_general(run: Run, low: *Lowered) OomError!?types.CheckResult {
        assert(run.env.frozen);
        assert(!low.is_tautology());
        if (!run.can_try_init_prune(low)) return null;
        var in_model_rows: std.ArrayList(ValueId) = .empty;
        defer in_model_rows.deinit(run.gpa);
        if (!try run.collect_init_prune_rows(low, &in_model_rows)) return null;
        var tasks: std.ArrayList(InitSafetyTask) = .empty;
        defer tasks.deinit(run.gpa);
        var task_seeds: std.ArrayList(ValueId) = .empty;
        defer task_seeds.deinit(run.gpa);
        if (!try run.plan_init_prune_tasks(low, in_model_rows.items, &tasks, &task_seeds)) {
            return null;
        }
        var main_opts = run.opts;
        main_opts.record_graph = false;
        var r = try general_bfs.run_general_bfs(run.gpa, run.env, main_opts, null);
        errdefer r.deinit(run.gpa);
        try auto_symmetry.refine_invariant_eval_nested(run.gpa, run.env, &r);
        var empty_graph = types.CsrGraph.init_empty();
        if (r.status != .ok) return try run.finish_general_post(&empty_graph, &.{}, r);
        const cap_u64 = @max(@as(u64, 4096), r.distinct / 2);
        const sub_cap: u32 = @intCast(@min(cap_u64, std.math.maxInt(u32) - 1));
        for (tasks.items) |t| {
            const seeds = task_seeds.items[t.seed_start..][0..t.seed_len];
            if (!try run.verify_init_safety_task(low, seeds, t.bad_state, sub_cap)) {
                r.deinit(run.gpa);
                return null;
            }
        }
        return try run.finish_general_post(&empty_graph, &.{}, r);
    }

    /// Runs both tiers and requires identical safety results before checking liveness.
    fn compare(run: Run) OomError!Outcome {
        assert(run.opts.tier_mode == .compare_tiers);
        assert(run.env.frozen);
        var graph = types.CsrGraph.init_empty();
        defer graph.deinit(run.gpa);
        var rows: std.ArrayList(ValueId) = .empty;
        defer rows.deinit(run.gpa);
        var gen_run = run;
        gen_run.opts.por = false;
        gen_run.opts.skip_teardown = false;
        var r = try gen_run.general_search(&graph, &rows);
        errdefer r.deinit(run.gpa);
        var packed_run = run;
        packed_run.opts.record_graph = false;
        packed_run.opts.skip_teardown = false;
        packed_run.assumptions_verified = run.env.assumptions_checked;
        switch (try packed_run.jit_step()) {
            .declined => {},
            .done => |p| {
                var packed_result = p;
                defer packed_result.deinit(run.gpa);
                r.used_bitpack = true;
                if (!tiers_agree(&r, &packed_result)) {
                    try report_tier_mismatch(run.gpa, &r, &packed_result);
                    return .{ .result = r, .tier_mismatch = true };
                }
            },
        }
        if (run.opts.dump_path) |path| try run.write_dump(path, &graph, rows.items, &r);
        if (r.status == .ok and run.env.live_props.items.len > 0) {
            try run.general_live(&graph, rows.items, &r);
        }
        if (run.opts.capture_graph_max > 0 and graph.state_count > 0) {
            r.graph_export = try capture_graph_export(
                run.gpa,
                run.env,
                &graph,
                rows.items,
                run.opts.capture_graph_max,
            );
        }
        return .{ .result = r };
    }
};

fn report_tier_mismatch(
    gpa: Allocator,
    general_res: *types.CheckResult,
    fast: *const types.CheckResult,
) OomError!void {
    assert(general_res != fast);
    assert(!tiers_agree(general_res, fast));
    try set_failure(gpa, general_res, .runtime_error, "Tier mismatch: general {s} " ++
        "{d}/{d}/depth {d}, bitpack {s} {d}/{d}/depth {d}.", .{
        general_res.status.label(), general_res.generated, general_res.distinct,
        general_res.depth,          fast.status.label(),   fast.generated,
        fast.distinct,              fast.depth,
    });
}

fn tiers_agree(a: *const types.CheckResult, b: *const types.CheckResult) bool {
    assert(a.distinct <= a.generated or a.status != .ok);
    assert(b.distinct <= b.generated or b.status != .ok);
    if (a.status != b.status) return false;
    if (a.generated != b.generated) return false;
    if (a.distinct != b.distinct) return false;
    return a.depth == b.depth;
}

// ==================================================================== atom evaluation

const UnchFpEntry = struct {
    /// 0 = empty, 1 = cached finite fingerprint, 2 = non-hashable (fallback to exact eval)
    tag: u8 = 0,
    fp: value.Fp128 = value.Fp128.zero,
};

/// Lazy per-state 128-bit fingerprint cache for non-variable `UNCHANGED` expressions.
const UnchFpCache = struct {
    slots: [][]UnchFpEntry = &.{},

    fn deinit(self: *UnchFpCache, gpa: Allocator) void {
        assert(self.slots.len < std.math.maxInt(u32));
        for (self.slots) |sl| if (sl.len > 0) gpa.free(sl);
        if (self.slots.len > 0) gpa.free(self.slots);
        self.* = .{};
    }

    fn ensure_atom(
        self: *UnchFpCache,
        gpa: Allocator,
        n_atoms: usize,
        atom_id: u32,
        n_states: u32,
    ) OomError![]UnchFpEntry {
        assert(atom_id < n_atoms);
        assert(n_states > 0);
        if (self.slots.len == 0) {
            self.slots = try gpa.alloc([]UnchFpEntry, n_atoms);
            @memset(self.slots, &.{});
        }
        if (self.slots[atom_id].len == 0) {
            const arr = try gpa.alloc(UnchFpEntry, n_states);
            @memset(arr, .{});
            self.slots[atom_id] = arr;
        }
        return self.slots[atom_id];
    }
};

/// `liveness.GraphEvaluator` over permanent state rows and the model's evaluator.
const LivePlan = struct {
    lc: *const general_ir.LiveCompiled,
    vm: *general_ir.VmExec,
    plan: general_ir.LiveAtomPlan,
};

fn live_atom_plan(
    live_ir: ?*const general_ir.LiveCompiled,
    vm_opt: ?*general_ir.VmExec,
    atom_id: u32,
) ?LivePlan {
    const lc = live_ir orelse return null;
    const vm = vm_opt orelse return null;
    if (atom_id >= lc.atoms.len) return null;
    const plan = lc.atoms[atom_id];
    if (plan.entry == general_ir.invalid_pc) return null;
    assert(plan.entry < lc.model.code.len);
    assert(plan.changed_len <= plan.changed_vars.len);
    return .{ .lc = lc, .vm = vm, .plan = plan };
}

fn eval_live_plan_bool_packed(
    env: *eval.ModelEnv,
    lc: *const general_ir.LiveCompiled,
    vm: *general_ir.VmExec,
    pg: *const general_bfs.PackedGraph,
    entry: u32,
    src: u32,
    dst: ?u32,
    reset_after: bool,
) OomError!?bool {
    assert(pg.active());
    assert(entry != general_ir.invalid_pc);
    var s_buf: [packed_row.max_flat_slots]packed_row.LeafId = undefined;
    var t_buf: [packed_row.max_flat_slots]packed_row.LeafId = undefined;
    var pctx: general_ir.PackedExecCtx = .{
        .schema = &pg.schema,
        .leaves = &pg.leaves,
        .cur_slots = pg.read_row(src, &s_buf),
        .nxt_slots = if (dst) |d| pg.read_row(d, &t_buf) else null,
        .live_jit = if (lc.packed_jit.buf.code_ptr != null) &lc.packed_jit else null,
    };
    const res = vm.eval_bool_packed(&lc.model, entry, env, &pctx) catch return error.OutOfMemory;
    if (res == .ok) {
        if (reset_after) env.pool.reset_scratch();
        return res.ok;
    }
    env.pool.err_msg.clearRetainingCapacity();
    if (reset_after) env.pool.reset_scratch();
    return null;
}

fn exec_live_plan_row(
    vm: *general_ir.VmExec,
    lc: *const general_ir.LiveCompiled,
    plan: general_ir.LiveAtomPlan,
    env: *eval.ModelEnv,
    row: []const ValueId,
    n_vars: u32,
    nxt: ?[]const ValueId,
) OomError!?bool {
    assert(plan.entry != general_ir.invalid_pc);
    assert(row.len == n_vars);
    const vr = if (plan.is_enabled)
        vm.exec_enabled(
            &lc.model,
            plan.entry,
            env,
            row,
            n_vars,
            plan.changed_vars[0..plan.changed_len],
            plan.enabled_plain,
        )
    else
        vm.eval_bool(&lc.model, plan.entry, env, row, nxt);
    const res = vr catch return error.OutOfMemory;
    if (res == .ok) return res.ok;
    env.pool.err_msg.clearRetainingCapacity();
    return null;
}

fn materialize_state_or_row(
    env: *eval.ModelEnv,
    rows: []const ValueId,
    packed_graph: ?*const general_bfs.PackedGraph,
    n: u32,
    state_id: u32,
    buf: *[packed_row.max_vars]ValueId,
) eval.Error![]const ValueId {
    assert(n == env.var_count());
    assert(packed_graph != null or (@as(usize, state_id) + 1) * n <= rows.len);
    if (packed_graph) |pg| return pg.materialize_state(&env.pool, state_id, buf);
    return rows[@as(usize, state_id) * n ..][0..n];
}

const LiveCtx = struct {
    gpa: Allocator,
    env: *eval.ModelEnv,
    rows: []const ValueId,
    n: u32,
    atoms: []const Atom,
    err_text: *std.ArrayList(u8),
    /// with VIEW: the actual successor states that the steps between classes stand for
    steps: ?*ViewSteps = null,
    /// graph levels for syncing `TLCGet("level")`/`"distinct"`/`"diameter"` during liveness (K4)
    graph: ?*const types.CsrGraph = null,
    diameter: i64 = 0,
    live_ir: ?*const general_ir.LiveCompiled = null,
    vm: ?*general_ir.VmExec = null,
    atom_bits: []const []const u64 = &.{},
    packed_graph: ?*const general_bfs.PackedGraph = null,
    unch_cache: ?*UnchFpCache = null,

    fn evaluator(self: *const LiveCtx) liveness.GraphEvaluator {
        assert(self.packed_graph != null or self.rows.len % @max(self.n, 1) == 0);
        assert(self.n == self.env.var_count());
        return .{
            .ctx = self,
            .state_atom_fn = state_atom,
            .action_atom_fn = action_atom,
            .enabled_angle_fn = state_atom,
            .state_bits = self.atom_bits,
            .enabled_bits = self.atom_bits,
        };
    }

    fn row(self: *const LiveCtx, s: u32) []const ValueId {
        const start = @as(usize, s) * self.n;
        assert(start + self.n <= self.rows.len);
        assert(self.rows.len % @max(self.n, 1) == 0);
        return self.rows[start..][0..self.n];
    }

    fn eval_compiled_packed(
        self: *const LiveCtx,
        pg: *const general_bfs.PackedGraph,
        atom_id: u32,
        src: u32,
        dst: ?u32,
    ) liveness.EvalError!?bool {
        assert(pg.active());
        assert(atom_id < self.atoms.len);
        const lp = live_atom_plan(self.live_ir, self.vm, atom_id) orelse return null;
        if (lp.plan.is_enabled or lp.plan.is_value) return null;
        return eval_live_plan_bool_packed(
            self.env,
            lp.lc,
            lp.vm,
            pg,
            lp.plan.entry,
            src,
            dst,
            true,
        );
    }

    fn packed_unchanged(pg: *const general_bfs.PackedGraph, a: Atom, src: u32, dst: u32) bool {
        assert(pg.active());
        assert(a.has_unchanged_vars);
        if (src == dst) return true;
        var s_buf: [packed_row.max_flat_slots]packed_row.LeafId = undefined;
        var t_buf: [packed_row.max_flat_slots]packed_row.LeafId = undefined;
        const ss = pg.read_row(src, &s_buf);
        const ts = pg.read_row(dst, &t_buf);
        for (a.unchanged_vars[0..a.unchanged_len]) |vi| {
            const st = pg.schema.var_slot_start[vi];
            const cnt = pg.schema.var_slot_count[vi];
            if (!std.mem.eql(packed_row.LeafId, ss[st..][0..cnt], ts[st..][0..cnt])) {
                return false;
            }
        }
        return true;
    }

    fn state_atom(ctx: *const anyopaque, s: u32, atom_id: u32) liveness.EvalError!bool {
        const self: *const LiveCtx = @ptrCast(@alignCast(ctx));
        assert(atom_id < self.atoms.len);
        assert(self.atoms[atom_id].what != .unchanged);
        if (atom_id < self.atom_bits.len and self.atom_bits[atom_id].len > 0) {
            const w = s >> 6;
            assert(w < self.atom_bits[atom_id].len);
            return (self.atom_bits[atom_id][w] & (@as(u64, 1) << @intCast(s & 63))) != 0;
        }
        if (self.graph) |g| {
            if (s < g.level.len) self.env.ctx.stats.level = g.level[s];
            self.env.ctx.stats.distinct = @as(i64, s) + 1;
            self.env.ctx.stats.diameter = self.diameter;
        }
        if (self.packed_graph) |pg| {
            if (try self.eval_compiled_packed(pg, atom_id, s, null)) |ok| return ok;
            var s_buf: [packed_row.max_vars]ValueId = undefined;
            const sr = pg.materialize_state(&self.env.pool, s, &s_buf) catch |err|
                return self.failed(err);
            return self.holds(atom_id, sr, null);
        }
        return self.holds(atom_id, self.row(s), null);
    }

    fn action_atom(
        ctx: *const anyopaque,
        src: u32,
        dst: u32,
        act_id: i32,
        edge_csr: u32,
        atom_id: u32,
    ) liveness.EvalError!bool {
        const self: *const LiveCtx = @ptrCast(@alignCast(ctx));
        assert(atom_id < self.atoms.len);
        if (act_id < 0) assert(src == dst);
        if (self.graph) |g| {
            if (src < g.level.len) self.env.ctx.stats.level = g.level[src];
            self.env.ctx.stats.distinct = @as(i64, src) + 1;
            self.env.ctx.stats.diameter = self.diameter;
        }
        const a = self.atoms[atom_id];
        if (a.what == .unchanged and !a.has_unchanged_vars) {
            if (try self.unchanged_cached_fp(atom_id, src, dst, act_id)) |same| return same;
        }
        if (self.packed_graph) |pg| {
            if (a.what == .unchanged and a.has_unchanged_vars) {
                return packed_unchanged(pg, a, src, dst);
            }
            if (a.what != .unchanged) {
                if (try self.eval_compiled_packed(pg, atom_id, src, dst)) |ok| return ok;
            }
            var s_buf: [packed_row.max_vars]ValueId = undefined;
            var t_buf: [packed_row.max_vars]ValueId = undefined;
            const sr = pg.materialize_state(&self.env.pool, src, &s_buf) catch |err|
                return self.failed(err);
            const tr = if (src == dst)
                sr
            else
                pg.materialize_state(&self.env.pool, dst, &t_buf) catch |err|
                    return self.failed(err);
            if (a.what == .unchanged) {
                const ok = try self.unchanged(a, sr, tr);
                self.env.reset_scratch();
                return ok;
            }
            return self.holds(atom_id, sr, tr);
        }
        const nxt = try self.next_row(src, dst, act_id, edge_csr);
        if (a.what == .unchanged) return self.unchanged(a, self.row(src), nxt);
        return self.holds(atom_id, self.row(src), nxt);
    }

    fn eval_unch_state_fp(
        self: *const LiveCtx,
        atom_id: u32,
        s: u32,
    ) liveness.EvalError!?value.Fp128 {
        assert(atom_id < self.atoms.len);
        assert(self.atoms[atom_id].what == .unchanged);
        assert(self.n == self.env.var_count());
        var v: ValueId = value.none;
        if (live_atom_plan(self.live_ir, self.vm, atom_id)) |lp| {
            if (lp.plan.is_value) {
                v = try self.eval_unch_compiled(lp.lc, lp.vm, lp.plan.entry, s);
            }
        }
        if (v == value.none) {
            const a = self.atoms[atom_id];
            const p: eval.Pred = .{ .name = a.name, .node = a.node, .env = a.env };
            if (self.packed_graph) |pg| {
                var s_buf: [packed_row.max_vars]ValueId = undefined;
                const sr = pg.materialize_state(&self.env.pool, s, &s_buf) catch |err|
                    return self.failed(err);
                v = self.env.eval_value(p, sr, null) catch |err| return self.failed(err);
            } else {
                v = self.env.eval_value(p, self.row(s), null) catch |err| return self.failed(err);
            }
        }
        if (!self.env.pool.get(v).fin or self.env.pool.has_lazy_above(v, 0)) {
            self.env.reset_scratch();
            return null;
        }
        const fp = self.env.pool.value_fp(v) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            self.env.pool.err_msg.clearRetainingCapacity();
            self.env.reset_scratch();
            return null;
        };
        self.env.reset_scratch();
        return fp;
    }

    fn eval_unch_compiled(
        self: *const LiveCtx,
        lc: *const general_ir.LiveCompiled,
        vm: *general_ir.VmExec,
        entry: u32,
        s: u32,
    ) liveness.EvalError!ValueId {
        assert(entry < lc.model.code.len);
        assert(self.n == self.env.var_count());
        const res = if (self.packed_graph) |pg| blk: {
            var s_slots_buf: [packed_row.max_flat_slots]packed_row.LeafId = undefined;
            var pctx: general_ir.PackedExecCtx = .{
                .schema = &pg.schema,
                .leaves = &pg.leaves,
                .cur_slots = pg.read_row(s, &s_slots_buf),
                .live_jit = if (lc.packed_jit.buf.code_ptr != null) &lc.packed_jit else null,
            };
            break :blk vm.eval_val_packed(&lc.model, entry, self.env, &pctx) catch
                return error.OutOfMemory;
        } else vm.eval_val(&lc.model, entry, self.env, self.row(s), null) catch
            return error.OutOfMemory;
        if (res == .ok) return res.ok;
        self.env.pool.err_msg.clearRetainingCapacity();
        self.env.reset_scratch();
        return value.none;
    }

    fn unchanged_cached_fp(
        self: *const LiveCtx,
        atom_id: u32,
        src: u32,
        dst: u32,
        act_id: i32,
    ) liveness.EvalError!?bool {
        assert(atom_id < self.atoms.len);
        assert(self.atoms[atom_id].what == .unchanged);
        if (self.steps != null) return null;
        const g = self.graph orelse return null;
        if (g.sym_succ_rows.len > 0 and act_id >= 0) return null;
        const uc = self.unch_cache orelse return null;
        const arr = try uc.ensure_atom(self.gpa, self.atoms.len, atom_id, g.state_count);
        const sfp = try self.fetch_unch_fp(arr, atom_id, src) orelse return null;
        const dfp = try self.fetch_unch_fp(arr, atom_id, dst) orelse return null;
        return sfp.eql(dfp);
    }

    fn fetch_unch_fp(
        self: *const LiveCtx,
        arr: []UnchFpEntry,
        atom_id: u32,
        s: u32,
    ) liveness.EvalError!?value.Fp128 {
        assert(atom_id < self.atoms.len);
        assert(s < arr.len);
        if (arr[s].tag == 0) {
            if (try self.eval_unch_state_fp(atom_id, s)) |fp| {
                arr[s] = .{ .tag = 1, .fp = fp };
            } else {
                arr[s].tag = 2;
            }
        }
        return if (arr[s].tag == 1) arr[s].fp else null;
    }

    /// The state a step from `src` to `dst` goes to: under SYMMETRY the pre-canonicalized raw
    /// successor of `edge_csr`; under VIEW the successor TLC kept for `dst`'s class; else `dst`.
    fn next_row(
        self: *const LiveCtx,
        src: u32,
        dst: u32,
        act_id: i32,
        edge_csr: u32,
    ) liveness.EvalError![]const ValueId {
        assert(src < self.rows.len / @max(self.n, 1));
        assert(dst < self.rows.len / @max(self.n, 1));
        if (act_id < 0) return self.row(dst);
        if (self.graph) |g| {
            if (g.sym_succ_rows.len > 0 and edge_csr != invalid) {
                const off = @as(usize, edge_csr) * self.n;
                assert(off + self.n <= g.sym_succ_rows.len);
                return g.sym_succ_rows[off..][0..self.n];
            }
        }
        const steps = self.steps orelse return self.row(dst);
        return steps.successor(src, dst) catch |err| self.failed(err);
    }

    fn eval_compiled_atom(
        self: *const LiveCtx,
        atom_id: u32,
        cur: []const ValueId,
        nxt: ?[]const ValueId,
    ) liveness.EvalError!?bool {
        assert(cur.len == self.n);
        assert(atom_id < self.atoms.len);
        const lp = live_atom_plan(self.live_ir, self.vm, atom_id) orelse return null;
        if (lp.plan.is_value) return null;
        if (try exec_live_plan_row(lp.vm, lp.lc, lp.plan, self.env, cur, self.n, nxt)) |ok| {
            self.env.pool.reset_scratch();
            return ok;
        }
        if (self.packed_graph == null) self.env.pool.reset_scratch();
        return null;
    }

    fn holds(
        self: *const LiveCtx,
        atom_id: u32,
        cur: []const ValueId,
        nxt: ?[]const ValueId,
    ) liveness.EvalError!bool {
        const a = self.atoms[atom_id];
        assert(a.what != .unchanged);
        assert(cur.len == self.n);
        if (try self.eval_compiled_atom(atom_id, cur, nxt)) |ok| return ok;
        const p: eval.Pred = .{ .name = a.name, .node = a.node, .env = a.env };
        const ok = self.env.eval_pred(p, cur, nxt) catch |err| return self.failed(err);
        self.env.reset_scratch();
        return ok;
    }

    /// `v' = v` on the step from `cur` to `nxt`.
    fn unchanged(
        self: *const LiveCtx,
        a: Atom,
        cur: []const ValueId,
        nxt: []const ValueId,
    ) liveness.EvalError!bool {
        assert(a.what == .unchanged);
        assert(a.node != invalid);
        if (cur.ptr == nxt.ptr) return true;
        if (a.has_unchanged_vars) {
            for (a.unchanged_vars[0..a.unchanged_len]) |vi| {
                const cv = cur[vi];
                const nv = nxt[vi];
                if (cv == nv) continue;
                const same = self.env.pool.value_eq(cv, nv) catch |e| return self.failed(e);
                if (!same) return false;
            }
            return true;
        }
        const p: eval.Pred = .{ .name = a.name, .node = a.node, .env = a.env };
        const before = self.env.eval_value(p, cur, null) catch |e| return self.failed(e);
        const after = self.env.eval_value(p, nxt, null) catch |e| return self.failed(e);
        const same = self.env.pool.value_eq(before, after) catch |e| return self.failed(e);
        self.env.reset_scratch();
        return same;
    }

    fn failed(self: *const LiveCtx, err: eval.Error) liveness.EvalError {
        assert(self.n == self.env.var_count());
        return record_eval_error(self.gpa, self.env, self.err_text, err);
    }
};

/// With VIEW, the state graph has one node per view class, stored as the state that first
/// reached it. TLC evaluates state atoms on that state and action atoms on the step from it to
/// the first successor it generates in the target class (`SetOfStates` keeps one state per
/// fingerprint), so the steps are recomputed here, once per source state.
const ViewSteps = struct {
    gpa: Allocator,
    env: *eval.ModelEnv,
    graph: *const types.CsrGraph,
    rows: []const ValueId,
    n: u32,
    /// the view value of each state (none until computed)
    views: []ValueId,
    /// per edge: where in `succ` its successor row starts (invalid until expanded)
    edge_row: []u32,
    expanded: []bool,
    succ: std.ArrayList(ValueId) = .empty,

    fn init(
        self: *ViewSteps,
        gpa: Allocator,
        env: *eval.ModelEnv,
        graph: *const types.CsrGraph,
        rows: []const ValueId,
    ) OomError!void {
        assert(env.view != null);
        assert(rows.len == @as(usize, env.var_count()) * graph.state_count);
        const views = try gpa.alloc(ValueId, graph.state_count);
        errdefer gpa.free(views);
        @memset(views, value.none);
        const edge_row = try gpa.alloc(u32, graph.edges.len);
        errdefer gpa.free(edge_row);
        @memset(edge_row, invalid);
        const expanded = try gpa.alloc(bool, graph.state_count);
        @memset(expanded, false);
        self.* = .{
            .gpa = gpa,
            .env = env,
            .graph = graph,
            .rows = rows,
            .n = env.var_count(),
            .views = views,
            .edge_row = edge_row,
            .expanded = expanded,
        };
    }

    fn deinit(self: *ViewSteps) void {
        assert(self.views.len == self.graph.state_count);
        assert(self.edge_row.len == self.graph.edges.len);
        self.gpa.free(self.views);
        self.gpa.free(self.edge_row);
        self.gpa.free(self.expanded);
        self.succ.deinit(self.gpa);
    }

    fn row(self: *const ViewSteps, s: u32) []const ValueId {
        assert(s < self.graph.state_count);
        const start = @as(usize, s) * self.n;
        assert(start + self.n <= self.rows.len);
        return self.rows[start..][0..self.n];
    }

    fn view_of(self: *ViewSteps, s: u32) eval.Error!ValueId {
        assert(s < self.graph.state_count);
        assert(self.env.view != null);
        if (self.views[s] == value.none) {
            const v = try self.env.eval_value(self.env.view.?, self.row(s), null);
            self.views[s] = try self.env.pool.promote(v);
        }
        return self.views[s];
    }

    /// The successor row the step `src -> dst` stands for.
    fn successor(self: *ViewSteps, src: u32, dst: u32) eval.Error![]const ValueId {
        assert(src < self.graph.state_count);
        assert(dst < self.graph.state_count);
        if (!self.expanded[src]) try self.expand(src);
        const lo = self.graph.offsets[src];
        const hi = self.graph.offsets[src + 1];
        for (self.graph.edges[lo..hi], lo..) |to, e| {
            if (to != dst or self.edge_row[e] == invalid) continue;
            return self.succ.items[self.edge_row[e]..][0..self.n];
        }
        return self.env.pool.fail("Internal error: no successor of state {d} lies in the " ++
            "VIEW class of state {d}.", .{ src, dst });
    }

    /// Generates the successors of `src` in TLC's order and gives each edge the first one whose
    /// view is that of the edge's target.
    fn expand(self: *ViewSteps, src: u32) eval.Error!void {
        assert(!self.expanded[src]);
        const lo = self.graph.offsets[src];
        const hi = self.graph.offsets[src + 1];
        for (self.graph.edges[lo..hi]) |to| _ = try self.view_of(to);
        var next: std.ArrayList(ValueId) = .empty;
        defer next.deinit(self.gpa);
        var acts: std.ArrayList(u32) = .empty;
        defer acts.deinit(self.gpa);
        try self.env.eval_next(self.row(src), &next, &acts);
        assert(next.items.len == acts.items.len * self.n);
        const pool = &self.env.pool;
        var k: usize = 0;
        while (k < acts.items.len) : (k += 1) {
            const t = next.items[k * self.n ..][0..self.n];
            const vv = try self.env.eval_value(self.env.view.?, t, null);
            var at: u32 = invalid;
            for (self.graph.edges[lo..hi], lo..) |to, e| {
                if (self.edge_row[e] != invalid) continue;
                if (!try pool.value_eq(vv, self.views[to])) continue;
                if (at == invalid) {
                    at = @intCast(self.succ.items.len);
                    for (t) |x| try self.succ.append(self.gpa, try pool.promote(x));
                }
                self.edge_row[e] = at;
            }
        }
        self.env.reset_scratch();
        self.expanded[src] = true;
    }
};

// ==================================================================== the liveness check

/// The fairness conditions and temporal properties lowered and normalized once, for whichever
/// atom evaluator checks them. `lw` points into `pool`, so a `Lowered` never moves.
const Lowered = struct {
    pool: liveness.TempExprPool,
    lw: Lowerer,
    norm: liveness.Normalized,
    live_ir: general_ir.LiveCompiled = .empty,
    safety_mon: ?liveness.SafetyMonitor = null,
    tautology_hit: bool = false,

    /// False (with `r` filled, nothing left to free) when the formulas cannot be lowered.
    fn init_in_place(
        self: *Lowered,
        run: Run,
        r: *types.CheckResult,
        split_safety: bool,
    ) OomError!bool {
        assert(r.status == .ok);
        assert(run.env.frozen);
        const gpa = run.gpa;
        self.pool = liveness.TempExprPool.init(gpa) catch return error.OutOfMemory;
        self.lw = .{ .gpa = gpa, .env = run.env, .pool = &self.pool, .enabled = run.enabled };
        self.norm = .{};
        self.live_ir = .empty;
        self.safety_mon = null;
        self.tautology_hit = false;
        var ready = false;
        defer if (!ready) self.deinit(gpa);
        var fair: std.ArrayList(TempId) = .empty;
        defer fair.deinit(gpa);
        var props: std.ArrayList(TempId) = .empty;
        defer props.deinit(gpa);
        lower_all(&self.lw, &fair, &props) catch |err| {
            try lower_failure(run, &self.lw, err, r);
            return false;
        };
        var live_props: std.ArrayList(TempId) = .empty;
        defer live_props.deinit(gpa);
        const can_split = split_safety and fair.items.len == 0;
        if (!try self.split_props(gpa, can_split, props.items, &live_props, r)) return false;
        if (live_props.items.len > 0) {
            self.norm = liveness.normalize_temporal(
                gpa,
                &self.pool,
                fair.items,
                live_props.items,
            ) catch |err| {
                try live_failure(gpa, err, "", r);
                return false;
            };
            self.tautology_hit = self.safety_mon == null and
                self.norm.is_tautology(&self.pool) and
                is_direct_prop_tautology(run.env);
        }
        try self.build_live_ir(gpa, run.env);
        ready = true;
        return true;
    }

    fn split_props(
        self: *Lowered,
        gpa: Allocator,
        can_split: bool,
        props: []const TempId,
        live_props: *std.ArrayList(TempId),
        r: *types.CheckResult,
    ) OomError!bool {
        assert(r.status == .ok);
        assert(live_props.items.len == 0);
        for (props, 0..) |pt, pi| {
            const is_live_form = prop_has_liveness(
                self.lw.env,
                self.lw.env.live_props.items[pi].node,
            );
            if (can_split and !is_live_form) {
                const tab = liveness.build_safety_tableau(gpa, &self.pool, pt) catch |err| {
                    try live_failure(gpa, err, "", r);
                    return false;
                };
                if (tab) |t| {
                    if (self.safety_mon == null) {
                        self.safety_mon = liveness.SafetyMonitor.init(gpa, &self.pool);
                    }
                    self.safety_mon.?.add_tracker(@intCast(pi), t) catch |err| {
                        var t_mut = t;
                        t_mut.deinit(gpa);
                        try live_failure(gpa, err, "", r);
                        return false;
                    };
                    continue;
                }
            }
            try live_props.append(gpa, pt);
        }
        return true;
    }

    const LiveScanItem = struct { n: NodeId, neg: bool };

    fn prop_has_liveness(env: *const eval.ModelEnv, root: NodeId) bool {
        assert(root != invalid);
        assert(env.frozen);
        var stack: [128]LiveScanItem = undefined;
        var sp: usize = 1;
        stack[0] = .{ .n = root, .neg = false };
        var steps: u32 = 0;
        while (sp > 0 and steps < 2048) : (steps += 1) {
            sp -= 1;
            const cur = stack[sp];
            if (cur.n == invalid or cur.n >= env.store.nodes.items.len) continue;
            switch (env.store.nodes.items[cur.n]) {
                .op => |o| {
                    if (op_is_live_pol(o.kind, cur.neg)) return true;
                    push_live_op_kids(env, o, cur.neg, &stack, &sp);
                },
                .ident => |i| push_live_ident(env, i, cur.neg, &stack, &sp),
                .quant => |q| push_live_item(&stack, &sp, q.body, cur.neg),
                .if_expr => |ie| {
                    push_live_item(&stack, &sp, ie.then_br, cur.neg);
                    push_live_item(&stack, &sp, ie.else_br, cur.neg);
                },
                .let_in => |l| push_live_item(&stack, &sp, l.body, cur.neg),
                .label => |lb| push_live_item(&stack, &sp, lb.body, cur.neg),
                else => {},
            }
        }
        return false;
    }

    fn op_is_live_pol(kind: ast.OpKind, neg: bool) bool {
        assert(@backingInt(kind) <= 255);
        assert(@sizeOf(ast.OpKind) == 1);
        return switch (kind) {
            .eventually => !neg,
            .always => neg,
            .leads_to, .wf, .sf => true,
            else => false,
        };
    }

    fn push_live_item(stk: *[128]LiveScanItem, sp: *usize, n: NodeId, neg: bool) void {
        assert(sp.* <= stk.len);
        if (sp.* < stk.len) {
            stk[sp.*] = .{ .n = n, .neg = neg };
            sp.* += 1;
        }
        assert(sp.* <= stk.len);
    }

    fn push_live_op_kids(
        env: *const eval.ModelEnv,
        o: @FieldType(ast.Expr, "op"),
        neg: bool,
        stk: *[128]LiveScanItem,
        sp: *usize,
    ) void {
        assert(sp.* <= stk.len);
        const args = ast.AstStore.get_slice(NodeId, &env.store.node_ids, o.args);
        assert(args.len <= std.math.maxInt(u32));
        if (o.kind == .not_op and args.len == 1) {
            push_live_item(stk, sp, args[0], !neg);
        } else if (o.kind == .imp and args.len == 2) {
            push_live_item(stk, sp, args[0], !neg);
            push_live_item(stk, sp, args[1], neg);
        } else if (o.kind == .eqv and args.len == 2) {
            push_live_item(stk, sp, args[0], false);
            push_live_item(stk, sp, args[0], true);
            push_live_item(stk, sp, args[1], false);
            push_live_item(stk, sp, args[1], true);
        } else {
            for (args) |a| push_live_item(stk, sp, a, neg);
        }
    }

    fn push_live_ident(
        env: *const eval.ModelEnv,
        i: @FieldType(ast.Expr, "ident"),
        neg: bool,
        stk: *[128]LiveScanItem,
        sp: *usize,
    ) void {
        assert(sp.* <= stk.len);
        assert(env.frozen);
        if (i.module_alias != invalid) return;
        const s = env.scope_sym(env.root_scope, i.name) orelse return;
        if (s.kind != .def) return;
        const d = if (env.def_over.get(s.id)) |ov| ov.def else s.id;
        const b = if (d == invalid) invalid else env.store.defs.items[d].body;
        if (b != invalid) push_live_item(stk, sp, b, neg);
    }

    fn build_live_ir(self: *Lowered, gpa: Allocator, env: *eval.ModelEnv) OomError!void {
        assert(env.frozen);
        assert(self.live_ir.atoms.len == 0);
        const atoms = self.lw.atoms.items;
        if (atoms.len == 0) return;
        const specs = try gpa.alloc(general_ir.LiveAtomSpec, atoms.len);
        defer gpa.free(specs);
        for (atoms, 0..) |a, k| {
            const kind: general_ir.LiveAtomKind = switch (a.what) {
                .unchanged => if (a.has_unchanged_vars) .skip else .value_expr,
                .enabled => .enabled,
                .pred => if (a.kind == .action_pred) .action_pred else .state_pred,
            };
            specs[k] = .{ .kind = kind, .node = a.node, .env = a.env };
        }
        self.live_ir = try general_ir.LiveCompiled.build(gpa, env, specs);
        env.reset_scratch();
    }

    fn is_direct_prop_tautology(env: *eval.ModelEnv) bool {
        assert(env.frozen);
        if (env.live_props.items.len == 0) return false;
        for (env.live_props.items) |p| {
            if (prop_bool_val(env, p.node, p.env) != .t) return false;
        }
        assert(env.live_props.items.len > 0);
        return true;
    }

    const Tri = enum { f, t, u };
    const PropFrame = struct { n: NodeId, e: u32, st: u8, acc: Tri };

    /// Purely propositional evaluation of a temporal formula without folding `[]`/`<>` over bools.
    /// Matches Java TLC's empty-`OrderOfSolution` tautology check (`EmptyOrderOfSolutions` = 77,
    /// while `<>TRUE => <>[]TRUE` in `Github790` keeps 1 branch and exits 0).
    fn prop_bool_val(env: *eval.ModelEnv, root: NodeId, env0: u32) Tri {
        assert(root != invalid);
        assert(env.frozen);
        var stk: [64]PropFrame = undefined;
        var sp: usize = 1;
        stk[0] = .{ .n = root, .e = env0, .st = 0, .acc = .u };
        var res: Tri = .u;
        var steps: u32 = 0;
        while (sp > 0 and steps < 512) : (steps += 1) {
            const top = &stk[sp - 1];
            if (top.st == 0) {
                prop_bool_enter(env, &stk, &sp, &res);
            } else {
                prop_bool_finish(env, &stk, &sp, &res);
            }
        }
        return if (sp == 0) res else .u;
    }

    fn prop_const_tri(env: *eval.ModelEnv, n: NodeId, e: u32) Tri {
        assert(n != invalid);
        assert(env.frozen);
        const lvl = env.node_level_in_env(n, e) catch return .u;
        if (lvl != liveness.level_constant) return .u;
        const saved = env.pool.err_msg.items.len;
        const v = env.eval(n, e) catch {
            env.abort();
            env.pool.restore_err_len(saved);
            env.reset_scratch();
            return .u;
        };
        const out: Tri = if (v == value.true_id) .t else if (v == value.false_id) .f else .u;
        env.reset_scratch();
        return out;
    }

    fn prop_quant_empty_tri(
        env: *eval.ModelEnv,
        q: @FieldType(ast.Expr, "quant"),
        e: u32,
    ) Tri {
        assert(q.body != invalid);
        assert(env.frozen);
        for (ast.AstStore.get_slice(ast.Bound, &env.store.bounds, q.bounds)) |b| {
            if (b.set_node == invalid) return .u;
            const lvl = env.node_level_in_env(b.set_node, e) catch return .u;
            if (lvl != liveness.level_constant) return .u;
            const saved = env.pool.err_msg.items.len;
            const sv = env.eval(b.set_node, e) catch {
                env.abort();
                env.pool.restore_err_len(saved);
                env.reset_scratch();
                return .u;
            };
            if (!env.pool.is_set(sv)) {
                env.reset_scratch();
                return .u;
            }
            const ks = env.pool.known_size(sv);
            const elem_empty = if (ks >= 0) ks == 0 else blk: {
                const es = env.pool.elems(sv) catch {
                    env.pool.restore_err_len(saved);
                    env.reset_scratch();
                    return .u;
                };
                break :blk env.pool.get(es).n == 0;
            };
            env.reset_scratch();
            if (elem_empty) return if (q.is_forall) .t else .f;
        }
        return .u;
    }

    fn prop_bool_enter(env: *eval.ModelEnv, stk: *[64]PropFrame, sp: *usize, res: *Tri) void {
        assert(sp.* > 0);
        const top = &stk[sp.* - 1];
        assert(top.st == 0);
        switch (env.store.nodes.items[top.n]) {
            .bool_lit => |b| {
                res.* = if (b) .t else .f;
                sp.* -= 1;
            },
            .label => |lb| {
                top.n = lb.body;
            },
            .ident => {
                if (env.expand_goal(top.n, top.e) catch null) |exp| {
                    top.n = exp.node;
                    top.e = exp.env;
                } else {
                    res.* = prop_const_tri(env, top.n, top.e);
                    sp.* -= 1;
                }
            },
            .quant => |q| {
                res.* = prop_quant_empty_tri(env, q, top.e);
                sp.* -= 1;
            },
            .op => |o| {
                const args = ast.AstStore.get_slice(NodeId, &env.store.node_ids, o.args);
                const is_prop = o.kind == .not_op or o.kind == .always or
                    o.kind == .eventually or o.kind == .imp or o.kind == .and_op or
                    o.kind == .or_op or o.kind == .conj_list or o.kind == .disj_list;
                if (is_prop and args.len > 0 and sp.* < stk.len) {
                    top.st = 1;
                    top.acc = if (o.kind == .and_op or o.kind == .conj_list) .t else .f;
                    stk[sp.*] = .{ .n = args[0], .e = top.e, .st = 0, .acc = .u };
                    sp.* += 1;
                } else {
                    res.* = prop_const_tri(env, top.n, top.e);
                    sp.* -= 1;
                }
            },
            else => {
                res.* = prop_const_tri(env, top.n, top.e);
                sp.* -= 1;
            },
        }
    }

    fn prop_bool_finish(env: *eval.ModelEnv, stk: *[64]PropFrame, sp: *usize, res: *Tri) void {
        assert(sp.* > 0);
        const top = &stk[sp.* - 1];
        assert(top.st > 0);
        const o = env.store.nodes.items[top.n].op;
        const args = ast.AstStore.get_slice(NodeId, &env.store.node_ids, o.args);
        if (o.kind == .not_op) {
            res.* = switch (res.*) {
                .t => .f,
                .f => .t,
                .u => .u,
            };
            sp.* -= 1;
        } else if (o.kind == .always or o.kind == .eventually) {
            sp.* -= 1;
        } else if (o.kind == .imp) {
            if (top.st == 1) {
                if (res.* == .f) {
                    res.* = .t;
                    sp.* -= 1;
                } else if (sp.* < stk.len) {
                    top.acc = res.*;
                    top.st = 2;
                    stk[sp.*] = .{ .n = args[1], .e = top.e, .st = 0, .acc = .u };
                    sp.* += 1;
                } else {
                    res.* = .u;
                    sp.* -= 1;
                }
            } else {
                res.* = if (res.* == .t) .t else if (top.acc == .t and res.* == .f) .f else .u;
                sp.* -= 1;
            }
        } else {
            const is_and = o.kind == .and_op or o.kind == .conj_list;
            if ((is_and and res.* == .f) or (!is_and and res.* == .t)) {
                sp.* -= 1;
            } else {
                if (res.* == .u) top.acc = .u;
                if (top.st < args.len and sp.* < stk.len) {
                    const nxt_arg = args[top.st];
                    top.st += 1;
                    stk[sp.*] = .{ .n = nxt_arg, .e = top.e, .st = 0, .acc = .u };
                    sp.* += 1;
                } else {
                    res.* = top.acc;
                    sp.* -= 1;
                }
            }
        }
    }

    fn is_tautology(self: *const Lowered) bool {
        assert(self.lw.pool == &self.pool);
        assert(self.lw.atoms.items.len < invalid);
        return self.tautology_hit;
    }

    fn deinit(self: *Lowered, gpa: Allocator) void {
        assert(self.lw.pool == &self.pool);
        assert(self.lw.atoms.items.len < invalid);
        self.live_ir.deinit(gpa);
        if (self.safety_mon) |*mon| mon.deinit();
        self.norm.deinit(gpa);
        self.lw.deinit();
        self.pool.deinit(gpa);
    }
};

const SafetyAtomCtx = struct {
    env: *eval.ModelEnv,
    atoms: []const Atom,
    all_rows: []const ValueId,
    extra_row: []const ValueId = &.{},
    n: u32,
    err_text: *std.ArrayList(u8),
    gpa: Allocator,
    live_ir: ?*const general_ir.LiveCompiled = null,
    vm: ?*general_ir.VmExec = null,
    packed_graph: ?*const general_bfs.PackedGraph = null,
    atom_bits: []const []const u64 = &.{},
    graph: ?*const types.CsrGraph = null,

    fn safety_eval(self: *const SafetyAtomCtx) liveness.SafetyEval {
        assert(self.env.frozen);
        assert(self.n == self.env.var_count());
        return .{ .ctx = self, .eval_atom_fn = eval_atom };
    }

    fn eval_atom(raw: *const anyopaque, state_id: u32, atom_id: u32) liveness.EvalError!bool {
        const self: *const SafetyAtomCtx = @ptrCast(@alignCast(raw));
        assert(atom_id < self.atoms.len);
        if (state_id != liveness.invalid_id and
            atom_id < self.atom_bits.len and self.atom_bits[atom_id].len > 0)
        {
            const w = state_id >> 6;
            assert(w < self.atom_bits[atom_id].len);
            return (self.atom_bits[atom_id][w] & (@as(u64, 1) << @intCast(state_id & 63))) != 0;
        }
        if (state_id != liveness.invalid_id) {
            if (self.graph) |g| {
                if (state_id < g.level.len) self.env.ctx.stats.level = g.level[state_id];
                self.env.ctx.stats.distinct = @as(i64, state_id) + 1;
            }
            if (self.packed_graph) |pg| {
                return self.eval_atom_packed(pg, state_id, atom_id);
            }
        }
        const r = if (state_id == liveness.invalid_id)
            self.extra_row
        else
            self.all_rows[@as(usize, state_id) * self.n ..][0..self.n];
        return self.eval_atom_row(r, atom_id, false);
    }

    fn eval_atom_packed(
        self: *const SafetyAtomCtx,
        pg: *const general_bfs.PackedGraph,
        state_id: u32,
        atom_id: u32,
    ) liveness.EvalError!bool {
        assert(pg.active());
        assert(atom_id < self.atoms.len);
        if (live_atom_plan(self.live_ir, self.vm, atom_id)) |lp| {
            if (!lp.plan.is_enabled) {
                if (try eval_live_plan_bool_packed(
                    self.env,
                    lp.lc,
                    lp.vm,
                    pg,
                    lp.plan.entry,
                    state_id,
                    null,
                    true,
                )) |ok| return ok;
            }
        }
        var buf: [packed_row.max_vars]ValueId = undefined;
        const r = pg.materialize_state(&self.env.pool, state_id, &buf) catch |err|
            return self.fail_eval(err);
        return self.eval_atom_row(r, atom_id, true);
    }

    fn eval_atom_row(
        self: *const SafetyAtomCtx,
        r: []const ValueId,
        atom_id: u32,
        reset_after: bool,
    ) liveness.EvalError!bool {
        assert(atom_id < self.atoms.len);
        assert(r.len == self.n);
        if (live_atom_plan(self.live_ir, self.vm, atom_id)) |lp| {
            if (try exec_live_plan_row(lp.vm, lp.lc, lp.plan, self.env, r, self.n, null)) |ok| {
                if (reset_after) self.env.reset_scratch();
                return ok;
            }
        }
        const a = self.atoms[atom_id];
        const p: eval.Pred = .{ .name = a.name, .node = a.node, .env = a.env };
        const ok = self.env.eval_pred(p, r, null) catch |err| return self.fail_eval(err);
        if (reset_after) self.env.reset_scratch();
        return ok;
    }

    fn fail_eval(self: *const SafetyAtomCtx, err: eval.Error) liveness.EvalError {
        assert(self.env.frozen);
        return record_eval_error(self.gpa, self.env, self.err_text, err);
    }
};

const LiveHooksCtx = struct {
    run: Run,
    low: *Lowered,
    vm: general_ir.VmExec = .{},
    pending_hit: ?liveness.SafetyHit = null,
    pending_state: u32 = invalid,

    fn deinit(self: *LiveHooksCtx) void {
        assert(self.run.env.frozen);
        if (self.pending_hit) |*h| h.deinit(self.run.gpa);
        self.pending_hit = null;
        self.vm.deinit(self.run.gpa);
        assert(self.pending_hit == null);
    }

    fn hooks(self: *LiveHooksCtx) general_bfs.TemporalHooks {
        assert(self.run.env.frozen);
        assert(self.low.lw.pool == &self.low.pool);
        const check_init = self.low.safety_mon != null or self.low.norm.branch_count() > 0;
        const use_on_step = use_online_safety_mon(self.run, self.low);
        const has_periodic = self.low.norm.branch_count() > 0 or
            (self.low.safety_mon != null and !use_on_step);
        return .{
            .ctx = self,
            .on_init_fn = if (check_init) on_init else null,
            .on_step_fn = if (use_on_step) on_step else null,
            .periodic_live_fn = if (has_periodic) periodic_live else null,
            .periodic_live_packed_fn = if (has_periodic) periodic_live_packed else null,
        };
    }

    fn convert_hit(
        self: *LiveHooksCtx,
        hit: liveness.SafetyHit,
    ) OomError!general_bfs.TemporalHit {
        assert(hit.prop_idx < self.run.env.live_props.items.len);
        const pname = try self.run.gpa.dupe(
            u8,
            self.run.env.name_text(self.run.env.live_props.items[hit.prop_idx].name),
        );
        return .{ .violated = .{
            .prop_name = pname,
            .states = hit.states,
            .actions = hit.actions,
        } };
    }

    fn defer_hit(self: *LiveHooksCtx, hit: liveness.SafetyHit, target_state: u32) void {
        assert(hit.states.len > 0);
        assert(self.pending_hit == null);
        self.pending_hit = hit;
        self.pending_state = target_state;
    }

    fn record_hit(self: *LiveHooksCtx, hit: liveness.SafetyHit, state_id: u32) void {
        assert(hit.states.len > 0);
        assert(self.run.env.frozen);
        if (self.pending_hit == null) {
            self.defer_hit(hit, state_id);
        } else {
            var hm = hit;
            hm.deinit(self.run.gpa);
        }
    }

    fn take_pending_hit(self: *LiveHooksCtx) OomError!?general_bfs.TemporalHit {
        assert(self.run.env.frozen);
        const hit = self.pending_hit orelse return null;
        self.pending_hit = null;
        self.pending_state = invalid;
        assert(self.pending_hit == null);
        return try self.convert_hit(hit);
    }

    fn on_init(
        raw: *anyopaque,
        state_id: u32,
        row: []const ValueId,
        all_rows: []const ValueId,
        n: u32,
    ) OomError!?general_bfs.TemporalHit {
        const self: *LiveHooksCtx = @ptrCast(@alignCast(raw));
        assert(self.run.env.frozen);
        assert(row.len == n);
        var err_text: std.ArrayList(u8) = .empty;
        defer err_text.deinit(self.run.gpa);
        const actx: SafetyAtomCtx = .{
            .env = self.run.env,
            .atoms = self.low.lw.atoms.items,
            .all_rows = all_rows,
            .extra_row = row,
            .n = n,
            .err_text = &err_text,
            .gpa = self.run.gpa,
            .live_ir = &self.low.live_ir,
            .vm = &self.vm,
        };
        const ev = actx.safety_eval();
        if (self.low.safety_mon) |*mon| {
            const hit = mon.on_init(state_id, ev) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                return .{ .eval_error = try format_live_init_err(self.run.gpa, err_text.items) };
            };
            if (hit) |h| self.record_hit(h, state_id);
        }
        if (try self.eval_init_tableau(&ev, state_id, &err_text)) |hit| return hit;
        return null;
    }

    fn eval_init_tableau(
        self: *LiveHooksCtx,
        ev: *const liveness.SafetyEval,
        state_id: u32,
        err_text: *const std.ArrayList(u8),
    ) OomError!?general_bfs.TemporalHit {
        assert(self.run.env.frozen);
        assert(self.low.lw.pool == &self.low.pool);
        for (self.low.norm.groups.items) |*grp| {
            for (grp.tableau.init.items) |pi| {
                for (grp.tableau.preds_of(pi)) |pred| {
                    const ok = liveness.eval_state_temp(
                        &self.low.pool,
                        pred,
                        state_id,
                        ev.*,
                    ) catch |e| {
                        if (e == error.OutOfMemory) return error.OutOfMemory;
                        return .{
                            .eval_error = try format_live_init_err(self.run.gpa, err_text.items),
                        };
                    };
                    if (!ok) break;
                }
            }
        }
        return null;
    }

    fn format_live_init_err(gpa: Allocator, text: []const u8) OomError![]u8 {
        assert(text.len < std.math.maxInt(u32));
        if (std.mem.indexOf(u8, text, "is either undefined or not an operator.") != null) {
            const dup = try gpa.dupe(u8, text);
            assert(dup.len == text.len);
            return dup;
        }
        const msg = try std.fmt.allocPrint(
            gpa,
            "Evaluating a temporal property failed:\n{s}",
            .{text},
        );
        assert(msg.len >= text.len);
        return msg;
    }

    fn on_step(
        raw: *anyopaque,
        src_id: u32,
        dst_id: u32,
        dst_row: []const ValueId,
        act: i32,
        all_rows: []const ValueId,
        n: u32,
    ) OomError!?general_bfs.TemporalHit {
        const self: *LiveHooksCtx = @ptrCast(@alignCast(raw));
        assert(self.run.env.frozen);
        assert(dst_row.len == n);
        if (self.pending_hit != null and src_id > self.pending_state) {
            return try self.take_pending_hit();
        }
        var err_text: std.ArrayList(u8) = .empty;
        defer err_text.deinit(self.run.gpa);
        const actx: SafetyAtomCtx = .{
            .env = self.run.env,
            .atoms = self.low.lw.atoms.items,
            .all_rows = all_rows,
            .extra_row = dst_row,
            .n = n,
            .err_text = &err_text,
            .gpa = self.run.gpa,
            .live_ir = &self.low.live_ir,
            .vm = &self.vm,
        };
        const ev = actx.safety_eval();
        const hit = self.low.safety_mon.?.on_step(src_id, dst_id, act, ev) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            const msg = try std.fmt.allocPrint(
                self.run.gpa,
                "Evaluating a temporal property failed:\n{s}",
                .{err_text.items},
            );
            return .{ .eval_error = msg };
        };
        if (hit) |h| self.record_hit(h, dst_id);
        return null;
    }

    fn periodic_live(
        raw: *anyopaque,
        graph: *const types.CsrGraph,
        all_rows: []const ValueId,
        result: *types.CheckResult,
    ) OomError!bool {
        const self: *LiveHooksCtx = @ptrCast(@alignCast(raw));
        assert(result.status == .ok);
        assert(self.run.env.frozen);
        if (self.pending_state < result.completed_expands) {
            if (self.pending_hit) |hit| {
                self.pending_hit = null;
                self.pending_state = invalid;
                try report_safety_hit(
                    self.run,
                    all_rows,
                    null,
                    self.run.env.var_count(),
                    hit,
                    result,
                );
                return result.status != .ok;
            }
        }
        try check_temporal_graph(self.run, self.low, graph, all_rows, null, result);
        return result.status != .ok;
    }

    fn periodic_live_packed(
        raw: *anyopaque,
        graph: *const types.CsrGraph,
        packed_graph: *const general_bfs.PackedGraph,
        result: *types.CheckResult,
    ) OomError!bool {
        const self: *LiveHooksCtx = @ptrCast(@alignCast(raw));
        assert(result.status == .ok);
        assert(packed_graph.active());
        if (self.pending_state < result.completed_expands) {
            if (self.pending_hit) |hit| {
                self.pending_hit = null;
                self.pending_state = invalid;
                try report_safety_hit(
                    self.run,
                    &.{},
                    packed_graph,
                    self.run.env.var_count(),
                    hit,
                    result,
                );
                return result.status != .ok;
            }
        }
        try check_temporal_graph(self.run, self.low, graph, &.{}, packed_graph, result);
        return result.status != .ok;
    }
};

fn use_online_safety_mon(run: Run, low: *const Lowered) bool {
    assert(run.env.frozen);
    assert(run.opts.workers >= 1);
    if (low.safety_mon == null) return false;
    return run.opts.workers == 1 or !run.opts.record_graph or !run.env.compiled.parallel_safe;
}

fn check_temporal_graph(
    run: Run,
    low: *Lowered,
    graph: *const types.CsrGraph,
    rows: []const ValueId,
    packed_graph: ?*const general_bfs.PackedGraph,
    r: *types.CheckResult,
) OomError!void {
    assert(r.status == .ok);
    assert(packed_graph != null or rows.len == @as(usize, run.env.var_count()) * graph.state_count);
    if (graph.state_count == 0) return;
    if (graph.state_count >= 512) {
        try low.live_ir.ensure_jit(
            run.gpa,
            &run.env.pool,
            if (packed_graph) |pg| &pg.schema else null,
        );
    }
    var atom_bits = try build_live_atom_bits(run, low, graph, rows, packed_graph);
    defer if (!run.opts.skip_teardown) atom_bits.deinit(run.gpa);
    if (low.safety_mon != null and !use_online_safety_mon(run, low)) {
        try check_safety_graph_ext(run, low, graph, rows, packed_graph, atom_bits.slices, r);
        if (r.status != .ok) return;
    }
    if (low.norm.branch_count() > 0) {
        try check_rows_with_bits(run, low, graph, rows, packed_graph, atom_bits.slices, r);
    }
}

fn check_safety_graph(
    run: Run,
    low: *Lowered,
    graph: *const types.CsrGraph,
    rows: []const ValueId,
    r: *types.CheckResult,
) OomError!void {
    try check_safety_graph_ext(run, low, graph, rows, null, &.{}, r);
}

fn check_safety_graph_ext(
    run: Run,
    low: *Lowered,
    graph: *const types.CsrGraph,
    rows: []const ValueId,
    packed_graph: ?*const general_bfs.PackedGraph,
    atom_bits: []const []const u64,
    r: *types.CheckResult,
) OomError!void {
    assert(r.status == .ok);
    const mon = &(low.safety_mon orelse return);
    const n = run.env.var_count();
    var err_text: std.ArrayList(u8) = .empty;
    defer if (!run.opts.skip_teardown) err_text.deinit(run.gpa);
    var vm: general_ir.VmExec = .{};
    defer if (!run.opts.skip_teardown) vm.deinit(run.gpa);
    const actx: SafetyAtomCtx = .{
        .env = run.env,
        .atoms = low.lw.atoms.items,
        .all_rows = rows,
        .n = n,
        .err_text = &err_text,
        .gpa = run.gpa,
        .live_ir = &low.live_ir,
        .vm = &vm,
        .packed_graph = packed_graph,
        .atom_bits = atom_bits,
        .graph = graph,
    };
    const ev = actx.safety_eval();
    var all_cached = atom_bits.len >= low.lw.atoms.items.len and atom_bits.len > 0;
    if (all_cached) {
        for (low.lw.atoms.items, 0..) |a, ai| {
            if (a.kind != .action_pred and atom_bits[ai].len == 0) {
                all_cached = false;
                break;
            }
        }
    }
    const hit = mon.check_graph(graph, ev, all_cached) catch |err| {
        return live_failure(run.gpa, err, err_text.items, r);
    };
    if (hit) |h| return report_safety_hit(run, rows, packed_graph, n, h, r);
}

fn hit_row(
    run: Run,
    rows: []const ValueId,
    packed_graph: ?*const general_bfs.PackedGraph,
    n: u32,
    state_id: u32,
    buf: *[packed_row.max_vars]ValueId,
    r: *types.CheckResult,
) (OomError || error{MaterializeFailed})![]const ValueId {
    assert(r.status == .ok);
    assert(n == run.env.var_count());
    return materialize_state_or_row(run.env, rows, packed_graph, n, state_id, buf) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        try set_failure(run.gpa, r, .runtime_error, "{s}", .{run.env.error_text()});
        return error.MaterializeFailed;
    };
}

fn report_safety_hit(
    run: Run,
    rows: []const ValueId,
    packed_graph: ?*const general_bfs.PackedGraph,
    n: u32,
    hit_in: liveness.SafetyHit,
    r: *types.CheckResult,
) OomError!void {
    var hit = hit_in;
    defer hit.deinit(run.gpa);
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(run.gpa);
    var cur_buf: [packed_row.max_vars]ValueId = undefined;
    var prev_buf: [packed_row.max_vars]ValueId = undefined;
    var nxt_buf: [packed_row.max_vars]ValueId = undefined;
    for (hit.states, hit.actions, 0..) |st, act, i| {
        const cur = hit_row(run, rows, packed_graph, n, st, &cur_buf, r) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            error.MaterializeFailed => return,
        };
        const prev = if (run.opts.diff_trace and i > 0)
            hit_row(run, rows, packed_graph, n, hit.states[i - 1], &prev_buf, r) catch |e|
                switch (e) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.MaterializeFailed => return,
                }
        else
            null;
        const nxt = if (i + 1 < hit.states.len)
            hit_row(run, rows, packed_graph, n, hit.states[i + 1], &nxt_buf, r) catch |e|
                switch (e) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.MaterializeFailed => return,
                }
        else
            null;
        write_state(run.gpa, run.env, &out, i + 1, act, cur, nxt, prev) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            return set_failure(run.gpa, r, .runtime_error, "{s}", .{run.env.error_text()});
        };
        if (packed_graph != null) run.env.reset_scratch();
    }
    const pname = run.env.name_text(run.env.live_props.items[hit.prop_idx].name);
    try set_failure(run.gpa, r, .invariant, "Temporal property {s} was violated.", .{pname});
    r.violated_name = try run.gpa.dupe(u8, pname);
    r.safety_temporal = true;
    r.initial_violation = hit.states.len == 1;
    r.trace_text = try out.toOwnedSlice(run.gpa);
}

/// Checks the temporal properties over `graph` (whose states have `rows`); fills `r` on failure.
fn check_live(
    run: Run,
    graph: *const types.CsrGraph,
    rows: []const ValueId,
    r: *types.CheckResult,
) OomError!void {
    assert(r.status == .ok);
    assert(rows.len == @as(usize, run.env.var_count()) * graph.state_count);
    var low: Lowered = undefined;
    if (!try low.init_in_place(run, r, true)) return;
    defer low.deinit(run.gpa);
    if (low.is_tautology()) {
        return set_failure(run.gpa, r, .tautology, "The temporal property is a tautology.", .{});
    }
    try check_safety_graph(run, &low, graph, rows, r);
    if (r.status != .ok or low.norm.branch_count() == 0) return;
    try check_rows(run, &low, graph, rows, r);
}

/// Precomputed per-atom bitsets over `0..graph.state_count` states for compiled pure atoms.
const LiveAtomBits = struct {
    slices: [][]u64 = &.{},

    fn deinit(self: *LiveAtomBits, gpa: Allocator) void {
        assert(self.slices.len <= std.math.maxInt(u32));
        for (self.slices) |sl| {
            if (sl.len > 0) gpa.free(sl);
        }
        if (self.slices.len > 0) gpa.free(self.slices);
        self.slices = &.{};
        assert(self.slices.len == 0);
    }
};

const LiveAtomJob = struct {
    gpa: Allocator,
    master_env: *const eval.ModelEnv,
    live_ir: *const general_ir.LiveCompiled,
    rows: []const ValueId,
    packed_graph: ?*const general_bfs.PackedGraph = null,
    n_vars: u32,
    state_count: u32,
    words: u32,
    n_threads: u32,
    eligible: []const u32,
    slices: [][]u64,
    atom_failed: []std.atomic.Value(bool),
    aborted: std.atomic.Value(bool) = .init(false),
};

const LiveInternCtx = struct {
    gpa: Allocator,
    leaves: *const packed_row.PackedLeafPool,
    wbuf: *packed_row.WorkerLeafBuf,
};

fn intern_leaf_live_cb(
    ctx_ptr: *anyopaque,
    pool: *value.ValuePool,
    vid: ValueId,
) packed_row.PackError!packed_row.LeafId {
    const ctx: *LiveInternCtx = @ptrCast(@alignCast(ctx_ptr));
    assert(vid != value.none);
    assert(ctx.leaves.val_ids.items.len == ctx.leaves.val_fps.items.len);
    if (try ctx.leaves.lookup_frozen(pool, vid)) |lid| return lid;
    const ev = pool.get(vid);
    if (!ev.fin or ev.tag == .lazy_fcn or ev.tag == .filter_set or ev.tag == .undef) {
        return error.ShapeMismatch;
    }
    const vfp = try pool.value_fp(vid);
    if (try ctx.wbuf.find_ephem(pool, vid, vfp)) |lid| return lid;
    if (ctx.wbuf.ephem_fps.items.len >= 256) return error.ShapeMismatch;
    return ctx.wbuf.append_ephem(ctx.gpa, vid, vfp);
}

fn eval_live_atom_packed(
    job: *const LiveAtomJob,
    pg: *const general_bfs.PackedGraph,
    w_env: *eval.ModelEnv,
    vm: *general_ir.VmExec,
    wbuf: *packed_row.WorkerLeafBuf,
    plan: general_ir.LiveAtomPlan,
    s: u32,
) ?bool {
    assert(s < job.state_count);
    assert(plan.entry != general_ir.invalid_pc);
    if (!plan.is_enabled) {
        return eval_live_plan_bool_packed(
            w_env,
            job.live_ir,
            vm,
            pg,
            plan.entry,
            s,
            null,
            false,
        ) catch null;
    }
    var s_buf: [packed_row.max_flat_slots]packed_row.LeafId = undefined;
    const ljit = if (job.live_ir.packed_jit.buf.code_ptr != null) &job.live_ir.packed_jit else null;
    defer wbuf.clear_ephem();
    var ictx: LiveInternCtx = .{ .gpa = job.gpa, .leaves = &pg.leaves, .wbuf = wbuf };
    const interner: packed_row.LeafInterner = .{
        .ctx = @ptrCast(&ictx),
        .leaves = &pg.leaves,
        .intern_fn = intern_leaf_live_cb,
    };
    var pctx: general_ir.PackedExecCtx = .{
        .schema = &pg.schema,
        .leaves = &pg.leaves,
        .wbuf = wbuf,
        .interner = interner,
        .cur_slots = pg.read_row(s, &s_buf),
        .live_jit = ljit,
    };
    const res = vm.exec_enabled_packed(
        &job.live_ir.model,
        plan.entry,
        w_env,
        &pctx,
        job.n_vars,
        plan.changed_vars[0..plan.changed_len],
        plan.enabled_plain,
    ) catch return null;
    if (res == .ok and !pctx.shape_mismatch) return res.ok;
    w_env.pool.err_msg.clearRetainingCapacity();
    return null;
}

fn eval_live_atom_one(
    job: *const LiveAtomJob,
    w_env: *eval.ModelEnv,
    vm: *general_ir.VmExec,
    wbuf: *packed_row.WorkerLeafBuf,
    plan: general_ir.LiveAtomPlan,
    s: u32,
) ?bool {
    assert(s < job.state_count);
    assert(plan.entry != general_ir.invalid_pc);
    var mat_buf: [packed_row.max_vars]ValueId = undefined;
    const row = if (job.packed_graph) |pg| blk: {
        if (eval_live_atom_packed(job, pg, w_env, vm, wbuf, plan, s)) |ok| return ok;
        break :blk pg.materialize_state(&w_env.pool, s, &mat_buf) catch return null;
    } else job.rows[@as(usize, s) * job.n_vars ..][0..job.n_vars];
    return exec_live_plan_row(vm, job.live_ir, plan, w_env, row, job.n_vars, null) catch null;
}

fn eval_live_atom_range(
    job: *LiveAtomJob,
    w_env: *eval.ModelEnv,
    vm: *general_ir.VmExec,
    wbuf: *packed_row.WorkerLeafBuf,
    w_start: u32,
    w_end: u32,
) void {
    assert(w_start <= w_end);
    assert(w_end <= job.words);
    assert(job.n_vars <= general_ir.max_mask_vars);
    var w: u32 = w_start;
    while (w < w_end) : (w += 1) {
        if (job.aborted.load(.acquire)) return;
        const s_base: u32 = w * 64;
        const rem: u32 = @min(64, job.state_count - s_base);
        for (job.eligible) |id| {
            if (job.atom_failed[id].load(.acquire)) continue;
            const plan = job.live_ir.atoms[id];
            var mask: u64 = 0;
            var bit: u32 = 0;
            var ok_all = true;
            while (bit < rem) : (bit += 1) {
                const ok = eval_live_atom_one(job, w_env, vm, wbuf, plan, s_base + bit) orelse {
                    job.atom_failed[id].store(true, .release);
                    ok_all = false;
                    break;
                };
                if (ok) mask |= (@as(u64, 1) << @intCast(bit));
            }
            if (ok_all) job.slices[id][w] = mask;
        }
        w_env.reset_scratch();
    }
}

fn live_atom_worker(job: *LiveAtomJob, tid: u32) void {
    assert(tid < job.n_threads);
    assert(job.n_threads >= 1);
    const total_w: u64 = job.words;
    const w_start: u32 = @intCast((total_w * tid) / job.n_threads);
    const w_end: u32 = @intCast((total_w * (tid + 1)) / job.n_threads);
    if (w_start >= w_end or job.aborted.load(.acquire)) return;
    var w_env: eval.ModelEnv = undefined;
    eval.ModelEnv.init_worker(&w_env, job.gpa, job.master_env) catch {
        job.aborted.store(true, .release);
        return;
    };
    defer w_env.deinit_worker();
    var vm: general_ir.VmExec = .{};
    defer vm.deinit(job.gpa);
    var wbuf: packed_row.WorkerLeafBuf = .{};
    defer wbuf.deinit(job.gpa);
    eval_live_atom_range(job, &w_env, &vm, &wbuf, w_start, w_end);
}

fn run_live_atom_job(job: *LiveAtomJob) bool {
    assert(job.n_threads >= 1);
    assert(job.n_threads <= 16);
    assert(job.words > 0);
    assert(job.eligible.len > 0);
    var threads: [15]std.Thread = undefined;
    var spawned: usize = 0;
    while (spawned + 1 < job.n_threads) : (spawned += 1) {
        threads[spawned] = std.Thread.spawn(
            .{},
            live_atom_worker,
            .{ job, @as(u32, @intCast(spawned + 1)) },
        ) catch {
            job.aborted.store(true, .release);
            for (threads[0..spawned]) |t| t.join();
            return false;
        };
    }
    live_atom_worker(job, 0);
    for (threads[0..spawned]) |t| t.join();
    return !job.aborted.load(.acquire);
}

fn build_live_atom_bits(
    run: Run,
    low: *const Lowered,
    graph: *const types.CsrGraph,
    rows: []const ValueId,
    packed_graph: ?*const general_bfs.PackedGraph,
) OomError!LiveAtomBits {
    assert(packed_graph != null or rows.len == @as(usize, run.env.var_count()) * graph.state_count);
    assert(run.env.frozen);
    const is_wasm_t = builtin.target.cpu.arch == .wasm32 or builtin.target.os.tag == .freestanding;
    if (comptime is_wasm_t) return .{};
    const n_vars = run.env.var_count();
    const min_states: u32 = if (run.opts.workers > 1) 512 else 4096;
    if (graph.state_count < min_states or run.env.is_worker or
        run.env.view != null or n_vars > general_ir.max_mask_vars or
        low.live_ir.atoms.len == 0)
    {
        return .{};
    }
    var eligible: std.ArrayList(u32) = .empty;
    defer eligible.deinit(run.gpa);
    for (low.lw.atoms.items, 0..) |a, idx| {
        if (idx >= low.live_ir.atoms.len or a.what == .unchanged) continue;
        if (a.kind != .state_pred and a.kind != .enabled_angle) continue;
        if (low.live_ir.atoms[idx].entry == general_ir.invalid_pc) continue;
        try eligible.append(run.gpa, @intCast(idx));
    }
    if (eligible.items.len == 0) return .{};
    const words: u32 = @intCast((graph.state_count + 63) / 64);
    var bits: LiveAtomBits = .{ .slices = try run.gpa.alloc([]u64, low.lw.atoms.items.len) };
    @memset(bits.slices, &.{});
    errdefer bits.deinit(run.gpa);
    for (eligible.items) |id| {
        bits.slices[id] = try run.gpa.alloc(u64, words);
        @memset(bits.slices[id], 0);
    }
    const atom_failed = try run.gpa.alloc(std.atomic.Value(bool), low.lw.atoms.items.len);
    defer run.gpa.free(atom_failed);
    for (atom_failed) |*f| f.* = .init(false);
    run.env.reset_scratch();
    const n_threads: u32 = @intCast(@min(@as(u32, run.opts.workers), @min(words, 16)));
    var job: LiveAtomJob = .{
        .gpa = run.gpa,
        .master_env = run.env,
        .live_ir = &low.live_ir,
        .rows = rows,
        .packed_graph = packed_graph,
        .n_vars = n_vars,
        .state_count = graph.state_count,
        .words = words,
        .n_threads = n_threads,
        .eligible = eligible.items,
        .slices = bits.slices,
        .atom_failed = atom_failed,
    };
    if (!run_live_atom_job(&job)) {
        bits.deinit(run.gpa);
        return .{};
    }
    return prune_failed_atom_bits(run.gpa, &bits, eligible.items, atom_failed);
}

fn prune_failed_atom_bits(
    gpa: Allocator,
    bits: *LiveAtomBits,
    eligible: []const u32,
    atom_failed: []const std.atomic.Value(bool),
) LiveAtomBits {
    assert(bits.slices.len == atom_failed.len);
    assert(eligible.len <= bits.slices.len);
    var kept: usize = 0;
    for (eligible) |id| {
        if (atom_failed[id].load(.acquire)) {
            gpa.free(bits.slices[id]);
            bits.slices[id] = &.{};
        } else {
            kept += 1;
        }
    }
    if (kept == 0) {
        bits.deinit(gpa);
        return .{};
    }
    return bits.*;
}

const LiveGroupJob = struct {
    gpa: Allocator,
    master_env: *const eval.ModelEnv,
    low: *const Lowered,
    graph: *const types.CsrGraph,
    live: *const liveness.LiveGraph,
    rows: []const ValueId,
    packed_graph: ?*const general_bfs.PackedGraph,
    atom_bits: []const []const u64,
    n_vars: u32,
    diameter: i64,
    next_group: std.atomic.Value(u32) = .init(0),
    best_group: std.atomic.Value(u32) = .init(invalid),
    lock: std.atomic.Mutex = .unlocked,
    win_group: u32 = invalid,
    win_cx: ?liveness.Counterexample = null,
    win_err: ?liveness.Error = null,
    win_err_text: []u8 = &.{},

    fn deinit(self: *LiveGroupJob) void {
        assert(self.win_group == invalid or self.win_cx != null or self.win_err != null);
        assert(self.n_vars == self.master_env.var_count());
        if (self.win_cx) |*cx| cx.deinit(self.gpa);
        if (self.win_err_text.len > 0) self.gpa.free(self.win_err_text);
        self.win_cx = null;
        self.win_err_text = &.{};
    }

    fn record_result(
        self: *LiveGroupJob,
        group: u32,
        cx_in: ?liveness.Counterexample,
        err_in: ?liveness.Error,
        err_msg: []const u8,
    ) void {
        assert((cx_in != null) != (err_in != null));
        assert(group < self.low.norm.groups.items.len);
        while (!self.lock.tryLock()) std.atomic.spinLoopHint();
        defer self.lock.unlock();
        if (group >= self.win_group) {
            if (cx_in) |c_in| {
                var c = c_in;
                c.deinit(self.gpa);
            }
            return;
        }
        if (self.win_cx) |*prev| prev.deinit(self.gpa);
        if (self.win_err_text.len > 0) self.gpa.free(self.win_err_text);
        self.win_group = group;
        self.win_cx = cx_in;
        self.win_err = err_in;
        self.win_err_text = if (err_in != null and err_msg.len > 0)
            self.gpa.dupe(u8, err_msg) catch &.{}
        else
            &.{};
        self.best_group.store(group, .release);
    }
};

fn live_group_worker(job: *LiveGroupJob) void {
    const total: u32 = @intCast(job.low.norm.groups.items.len);
    assert(total > 1);
    assert(job.live.state_count == job.graph.state_count);
    var w_env: eval.ModelEnv = undefined;
    eval.ModelEnv.init_worker(&w_env, job.gpa, job.master_env) catch {
        job.record_result(0, null, error.OutOfMemory, &.{});
        return;
    };
    defer w_env.deinit_worker();
    var vm: general_ir.VmExec = .{};
    defer vm.deinit(job.gpa);
    var err_text: std.ArrayList(u8) = .empty;
    defer err_text.deinit(job.gpa);
    var unch_cache: UnchFpCache = .{};
    defer unch_cache.deinit(job.gpa);
    const ctx: LiveCtx = .{
        .gpa = job.gpa,
        .env = &w_env,
        .rows = job.rows,
        .n = job.n_vars,
        .atoms = job.low.lw.atoms.items,
        .err_text = &err_text,
        .steps = null,
        .graph = job.graph,
        .diameter = job.diameter,
        .live_ir = &job.low.live_ir,
        .vm = &vm,
        .atom_bits = job.atom_bits,
        .packed_graph = job.packed_graph,
        .unch_cache = &unch_cache,
    };
    var runner = liveness.GroupRunner.init(
        job.gpa,
        &job.low.pool,
        job.graph,
        job.live,
        ctx.evaluator(),
    ) catch |err| {
        job.record_result(0, null, err, err_text.items);
        return;
    };
    defer runner.deinit();
    while (true) {
        const g = job.next_group.fetchAdd(1, .acq_rel);
        if (g >= total or g >= job.best_group.load(.acquire)) break;
        err_text.clearRetainingCapacity();
        const maybe_cx = runner.check_group(&job.low.norm, g) catch |err| {
            job.record_result(g, null, err, err_text.items);
            break;
        };
        if (maybe_cx) |cx| {
            job.record_result(g, cx, null, &.{});
            break;
        }
    }
}

fn check_rows_parallel(
    run: Run,
    low: *const Lowered,
    graph: *const types.CsrGraph,
    rows: []const ValueId,
    packed_graph: ?*const general_bfs.PackedGraph,
    atom_bits: []const []const u64,
    main_ctx: *const LiveCtx,
    err_text: *std.ArrayList(u8),
    r: *types.CheckResult,
) OomError!void {
    assert(r.status == .ok);
    assert(low.norm.groups.items.len > 1);
    assert(run.opts.workers > 1);
    assert(!run.env.is_worker);
    const gpa = run.gpa;
    var live = liveness.LiveGraph.build(gpa, graph) catch |err|
        return live_failure(gpa, err, err_text.items, r);
    defer if (!run.opts.skip_teardown) live.deinit(gpa);
    {
        var pre = liveness.GroupRunner.init(
            gpa,
            &low.pool,
            graph,
            &live,
            main_ctx.evaluator(),
        ) catch |err| return live_failure(gpa, err, err_text.items, r);
        defer pre.deinit();
        pre.precheck_enabled() catch |err| return live_failure(gpa, err, err_text.items, r);
    }
    run.env.reset_scratch();
    const n_threads: usize = @min(
        @as(usize, run.opts.workers),
        @min(low.norm.groups.items.len, 16),
    );
    var job: LiveGroupJob = .{
        .gpa = gpa,
        .master_env = run.env,
        .low = low,
        .graph = graph,
        .live = &live,
        .rows = rows,
        .packed_graph = packed_graph,
        .atom_bits = atom_bits,
        .n_vars = run.env.var_count(),
        .diameter = main_ctx.diameter,
    };
    defer job.deinit();
    var threads: [15]std.Thread = undefined;
    var spawned: usize = 0;
    while (spawned + 1 < n_threads) : (spawned += 1) {
        threads[spawned] = std.Thread.spawn(.{}, live_group_worker, .{&job}) catch break;
    }
    live_group_worker(&job);
    for (threads[0..spawned]) |t| t.join();
    if (job.win_err) |err| return live_failure(gpa, err, job.win_err_text, r);
    if (job.win_cx) |*cx| try report_violation(run, main_ctx, cx, r);
}

/// Checks the lowered formulas with the evaluator over the permanent state rows.
fn check_rows(
    run: Run,
    low: *Lowered,
    graph: *const types.CsrGraph,
    rows: []const ValueId,
    r: *types.CheckResult,
) OomError!void {
    if (graph.state_count >= 512) try low.live_ir.ensure_jit(run.gpa, &run.env.pool, null);
    var atom_bits = try build_live_atom_bits(run, low, graph, rows, null);
    defer if (!run.opts.skip_teardown) atom_bits.deinit(run.gpa);
    try check_rows_with_bits(run, low, graph, rows, null, atom_bits.slices, r);
}

fn check_rows_with_bits(
    run: Run,
    low: *const Lowered,
    graph: *const types.CsrGraph,
    rows: []const ValueId,
    packed_graph: ?*const general_bfs.PackedGraph,
    atom_bits: []const []const u64,
    r: *types.CheckResult,
) OomError!void {
    assert(r.status == .ok);
    assert(packed_graph != null or rows.len == @as(usize, run.env.var_count()) * graph.state_count);
    const gpa = run.gpa;
    var err_text: std.ArrayList(u8) = .empty;
    defer if (!run.opts.skip_teardown) err_text.deinit(gpa);
    var steps: ViewSteps = undefined;
    const has_view = run.env.view != null;
    if (has_view) try steps.init(gpa, run.env, graph, rows);
    defer if (has_view and !run.opts.skip_teardown) steps.deinit();
    var max_lvl: u32 = 0;
    for (graph.level) |lv| max_lvl = @max(max_lvl, lv);
    var vm: general_ir.VmExec = .{};
    defer if (!run.opts.skip_teardown) vm.deinit(gpa);
    var unch_cache: UnchFpCache = .{};
    defer if (!run.opts.skip_teardown) unch_cache.deinit(gpa);
    const ctx: LiveCtx = .{
        .gpa = gpa,
        .env = run.env,
        .rows = rows,
        .n = run.env.var_count(),
        .atoms = low.lw.atoms.items,
        .err_text = &err_text,
        .steps = if (has_view) &steps else null,
        .graph = graph,
        .diameter = @intCast(max_lvl),
        .live_ir = &low.live_ir,
        .vm = &vm,
        .atom_bits = atom_bits,
        .packed_graph = packed_graph,
        .unch_cache = &unch_cache,
    };
    if (comptime !(builtin.target.cpu.arch == .wasm32 or builtin.target.os.tag == .freestanding)) {
        if (run.opts.workers > 1 and low.norm.groups.items.len > 1 and !run.env.is_worker and
            run.env.compiled.parallel_safe and !has_view)
        {
            return check_rows_parallel(
                run,
                low,
                graph,
                rows,
                packed_graph,
                atom_bits,
                &ctx,
                &err_text,
                r,
            );
        }
    }
    const eval_fns = ctx.evaluator();
    const verdict = liveness.check_liveness(gpa, &low.pool, &low.norm, graph, eval_fns) catch |err|
        return live_failure(gpa, err, err_text.items, r);
    switch (verdict) {
        .satisfied => return,
        .violated => |cx_in| {
            var cx = cx_in;
            defer cx.deinit(gpa);
            try report_violation(run, &ctx, &cx, r);
        },
    }
}

fn lower_all(
    lw: *Lowerer,
    fair: *std.ArrayList(TempId),
    props: *std.ArrayList(TempId),
) LowerError!void {
    assert(fair.items.len == 0);
    assert(props.items.len == 0);
    for (lw.env.fairness.items) |p| try fair.append(lw.gpa, try lw.lower(p));
    for (lw.env.live_props.items) |p| try props.append(lw.gpa, try lw.lower(p));
    assert(props.items.len == lw.env.live_props.items.len);
}

fn lower_failure(
    run: Run,
    lw: *const Lowerer,
    err: LowerError,
    r: *types.CheckResult,
) OomError!void {
    assert(r.status == .ok);
    assert(run.env.frozen);
    const live_err: liveness.Error = switch (err) {
        error.Unsupported => return unsupported_failure(run, lw, r),
        else => |e| e,
    };
    return live_failure(run.gpa, live_err, lw.err_text.items, r);
}

fn unsupported_failure(run: Run, lw: *const Lowerer, r: *types.CheckResult) OomError!void {
    assert(lw.why.len > 0);
    assert(lw.why_node != invalid);
    var at: std.ArrayList(u8) = .empty;
    defer at.deinit(run.gpa);
    run.env.loc_text(lw.why_node, &at) catch return error.OutOfMemory;
    return set_failure(run.gpa, r, .runtime_error, "TLC cannot handle the temporal formula at " ++
        "{s}: {s} is not supported by tiger-tla yet.", .{ at.items, lw.why });
}

fn live_failure(
    gpa: Allocator,
    err: liveness.Error,
    eval_text: []const u8,
    r: *types.CheckResult,
) OomError!void {
    assert(r.status == .ok);
    assert(eval_text.len < std.math.maxInt(u32));
    return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.EvalFailed => {
            try set_failure(gpa, r, .runtime_error, "Evaluating a temporal property " ++
                "failed while checking liveness:\n{s}", .{eval_text});
            if (!keep_eval_255(eval_text)) r.eval_code = types.eval_code_spec;
        },
        error.ActionOutsideFairness => set_failure(
            gpa,
            r,
            .runtime_error,
            "Temporal formulas containing actions must be of forms <>[]A or []<>A.",
            .{},
        ),
        else => set_failure(gpa, r, .runtime_error, "Checking temporal properties failed: {s}.", .{
            @errorName(err),
        }),
    };
}

/// Fills `r` with the liveness violation: status, the lasso trace and `loop_to`.
fn report_violation(
    run: Run,
    ctx: *const LiveCtx,
    cx: *const liveness.Counterexample,
    r: *types.CheckResult,
) OomError!void {
    assert(cx.states.len > 0);
    assert(cx.states.len == cx.actions.len);
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(run.gpa);
    write_lasso(run, ctx, cx, &out) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        const why = "Printing the counterexample failed:\n{s}";
        return set_failure(run.gpa, r, .runtime_error, why, .{run.env.error_text()});
    };
    run.env.reset_scratch();
    const name = common_property_name(run.env);
    if (name != invalid) {
        const nm = run.env.name_text(name);
        try set_failure(run.gpa, r, .property, "Temporal property {s} was violated.", .{nm});
        r.violated_name = try run.gpa.dupe(u8, nm);
    } else {
        try set_failure(run.gpa, r, .property, "Temporal properties were violated.", .{});
    }
    r.trace_text = try out.toOwnedSlice(run.gpa);
    r.loop_to = cx.loop_to;
}

/// The property name when every temporal property comes from one PROPERTY entry, else invalid.
fn common_property_name(env: *const eval.ModelEnv) StrId {
    assert(env.live_props.items.len > 0);
    const first = env.live_props.items[0].name;
    for (env.live_props.items) |p| {
        if (p.name != first) return invalid;
    }
    assert(first == env.live_props.items[env.live_props.items.len - 1].name);
    return first;
}

/// TLC's counterexample: `State N:` blocks, then `Back to state K: <action>` or `Stuttering`.
fn write_lasso(
    run: Run,
    ctx: *const LiveCtx,
    cx: *const liveness.Counterexample,
    out: *std.ArrayList(u8),
) eval.Error!void {
    assert(cx.states.len > 0);
    assert(cx.loop_to < @as(i64, @intCast(cx.states.len)));
    const gpa = run.gpa;
    const len = cx.states.len;
    var cur_buf: [packed_row.max_vars]ValueId = undefined;
    var prev_buf: [packed_row.max_vars]ValueId = undefined;
    var nxt_buf: [packed_row.max_vars]ValueId = undefined;
    for (cx.states, cx.actions, 0..) |s, act, i| {
        const prev: ?[]const ValueId = if (run.opts.diff_trace and i > 0)
            try materialize_state_or_row(
                run.env,
                ctx.rows,
                ctx.packed_graph,
                ctx.n,
                cx.states[i - 1],
                &prev_buf,
            )
        else
            null;
        const next_state: ?u32 = if (i + 1 < len)
            cx.states[i + 1]
        else if (cx.loop_to >= 0) cx.states[@intCast(cx.loop_to)] else null;
        const nxt: ?[]const ValueId = if (next_state) |t|
            try materialize_state_or_row(run.env, ctx.rows, ctx.packed_graph, ctx.n, t, &nxt_buf)
        else
            null;
        const cur = try materialize_state_or_row(
            run.env,
            ctx.rows,
            ctx.packed_graph,
            ctx.n,
            s,
            &cur_buf,
        );
        try write_state(gpa, run.env, out, i + 1, act, cur, nxt, prev);
        if (ctx.packed_graph != null) run.env.reset_scratch();
    }
    if (cx.loop_to >= 0) {
        try out.print(gpa, "\nBack to state {d}: ", .{cx.loop_to + 1});
        try simulate.write_label(gpa, run.env, out, cx.loop_action);
        try out.appendSlice(gpa, "\n\n");
    } else {
        try out.print(gpa, "\nState {d}: Stuttering\n", .{len + 1});
    }
}

/// One trace state, formatted as `general_bfs` prints safety traces (ALIAS applied).
fn write_state(
    gpa: Allocator,
    env: *eval.ModelEnv,
    out: *std.ArrayList(u8),
    num: usize,
    act: i32,
    r: []const ValueId,
    nxt: ?[]const ValueId,
    prev: ?[]const ValueId,
) eval.Error!void {
    assert(num >= 1);
    assert(r.len == env.var_count());
    if (num == 1) env.ce_clear();
    try env.ce_push(act, r);
    try simulate.write_state_diff(gpa, env, out, num, act, r, nxt, prev);
}

// ==================================================================== tests

test {
    _ = @import("pipeline_core_tests.zig");
    _ = @import("pipeline_liveness_tests.zig");
    _ = @import("pipeline_storage_tests.zig");
    _ = @import("pipeline_symbolic_tests.zig");
    _ = @import("pipeline_features_tests.zig");
    _ = @import("pipeline_waves_tests.zig");
    _ = @import("pipeline_tlc_compat_tests.zig");
    _ = @import("pipeline_wave30_tests.zig");
    _ = @import("pipeline_cache_tests.zig");
    _ = @import("pipeline_corpus_tests.zig");
    _ = @import("pipeline_tlc18_tests.zig");
}
