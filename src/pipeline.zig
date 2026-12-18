//! The end-to-end checking pipeline: load modules (from disk or one in-memory buffer), parse the
//! configuration, build the `eval.ModelEnv`, run the safety search on a state-storage tier and,
//! when the configuration has temporal properties, the CSR liveness check.
//!
//! Every entry point returns a `types.CheckResult` (never an error): setup problems map to TLC's
//! exit codes (150 parse error, 151 config error, 255 runtime error), violations to 11/12/13.
//!
//! Liveness evaluates its atoms on every reachable state. The general tier hands back its stored
//! (permanent) state rows with the graph. The bitpack tier first compiles every atom against the
//! packed rows and checks liveness without decoding any state, decoding only the counterexample;
//! when an atom cannot be packed it decodes every state and uses the evaluator instead.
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
const bitpack_infer = @import("bitpack_infer.zig");
const aot = @import("aot.zig");
const liveness = @import("liveness.zig");
const simulate = @import("simulate.zig");
const conform = @import("conform.zig");
const dump = @import("dump.zig");
const symbolic = @import("symbolic.zig");
const cache = @import("cache.zig");
const trace_mod = @import("trace.zig");

const cache_build_version = build_options.version;
/// Stage 2 caches the full reachable state set; above this many states the encoded rows stop
/// paying for themselves (the 256 MiB row budget in `run_cached_model` still applies).
const cache_stage2_state_cap: u64 = 4_000_000;
const cache_max_entries: u32 = 4096;
const cache_max_bytes: u64 = 512 * 1024 * 1024;

const Allocator = std.mem.Allocator;
const ValueId = value.ValueId;
const NodeId = ast.NodeId;
const StrId = intern.StrId;
const TempId = liveness.TempId;
const invalid = intern.invalid_id;

/// The bitpack tier needs threads (`std.Thread.getCpuCount`) and 64-bit row indexing, so it is
/// compiled out of wasm32, freestanding, and portable single-threaded SDK builds.
const allow_bitpack = builtin.target.cpu.arch != .wasm32 and
    builtin.target.os.tag != .freestanding and build_options.enable_threads;

/// Native JIT accelerators require executable memory and are gated off in portable/WASM builds.
const allow_jit = builtin.target.cpu.arch != .wasm32 and builtin.target.os.tag != .freestanding and
    build_options.enable_jit;

/// Public capability flags for callers inspecting compile-time SDK/CLI profiles.
pub const supports_bitpack: bool = allow_bitpack;
pub const supports_threads: bool = builtin.target.cpu.arch != .wasm32 and
    builtin.target.os.tag != .freestanding and build_options.enable_threads;
pub const supports_jit: bool = allow_jit;

/// The bitpack tier is wired in once `bitpack_infer.zig` provides its entry point.
const has_bitpack = allow_bitpack and @hasDecl(bitpack_infer, "try_run_bitpack") and
    @hasDecl(bitpack_infer, "PackedGraphData");

const cfg_size_max: u32 = 1 << 20;
const lower_steps_max: u32 = 1 << 22;
const walk_steps_max: u32 = 1 << 24;
/// Bindings a quantifier around a temporal formula may expand to.
const quant_envs_max: u32 = 1 << 16;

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

/// `ENABLED <<A>>_v` nodes synthesized for every `WF_v(A)` / `SF_v(A)` node (keyed by it).
const EnabledMap = std.AutoHashMapUnmanaged(NodeId, NodeId);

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
    set_tlc_config(&m.env, opts);
    if (comptime builtin.target.os.tag != .freestanding) {
        const secs = std.Io.Timestamp.now(io, .real).toSeconds();
        if (secs > 0) m.env.ctx.java_time = secs;
    }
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
    set_tlc_config(&m.env, load_opts);
    if (comptime builtin.target.os.tag != .freestanding) {
        const secs = std.Io.Timestamp.now(io, .real).toSeconds();
        if (secs > 0) m.env.ctx.java_time = secs;
    }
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
        assert(pm.model.env_ready and pm.model.env.frozen);
        return pm;
    }

    pub fn destroy(self: *PreparedModel, gpa: Allocator) void {
        assert(self.model.env_ready and self.model.env.frozen);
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
        assert(self.model.env_ready and self.model.env.frozen);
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
        assert(self.model.env_ready and self.model.env.frozen);
        assert(opts.state_limit >= 1);
        self.model.env.restore_reuse_snapshot(&self.snapshot);
        defer self.model.env.restore_reuse_snapshot(&self.snapshot);
        return trace_mod.validate_model_ndjson(gpa, &self.model.env, ndjson, opts);
    }

    /// Resets the prepared evaluator to its clean frozen snapshot and exposes it to an exclusive
    /// incremental `trace.Session`. Caller must hold an exclusive lease on `PreparedModel`.
    pub fn begin_trace_session(self: *PreparedModel) *eval.ModelEnv {
        assert(self.model.env_ready and self.model.env.frozen);
        self.model.env.restore_reuse_snapshot(&self.snapshot);
        assert(self.model.env.frames.items.len == 0);
        return &self.model.env;
    }

    /// Infallibly restores the prepared evaluator snapshot on session `reset()` or `deinit()`.
    pub fn restore_trace_session(self: *PreparedModel) void {
        assert(self.model.env_ready and self.model.env.frozen);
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
    set_tlc_config(&m.env, opts);
    if (comptime builtin.target.os.tag != .freestanding) {
        const secs = std.Io.Timestamp.now(io, .real).toSeconds();
        if (secs > 0) m.env.ctx.java_time = secs;
    }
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
    assert(m.env_ready and m.env.frozen);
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
    assert(m.env_ready and m.env.frozen);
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
    assert(m.env_ready and m.env.frozen);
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
            // The bitpack tier never reports violations: go straight to the general tier for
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
    if (entry.packed_kind == 0) return true;
    if (comptime has_bitpack) {
        return bitpack_infer.packed_view(
            entry.packed_kind,
            entry.encoded_rows,
            entry.state_count,
            entry.layout_digest,
        ) != null;
    }
    return false;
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
    // Only invariants not yet verified on this state space (new or edited ones) are evaluated.
    var skip: std.ArrayList([]const u8) = .empty;
    defer skip.deinit(gpa);
    for (miss.inv_digests) |d| {
        if (try cache.has_verified(gpa, io, opts.cache_dir, miss.stage2, d.digest)) {
            try skip.append(gpa, d.name);
        }
    }
    switch (try recheck_stage2_entry(gpa, m, opts, &entry, skip.items)) {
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

fn recheck_stage2_entry(
    gpa: Allocator,
    m: *Model,
    opts: types.CheckOptions,
    entry: *const cache.Stage2Entry,
    skip: []const []const u8,
) OomError!Stage2Verdict {
    assert(m.env.frozen);
    assert(entry.var_names.len == entry.var_count);
    defer m.env.reset_scratch();
    if (entry.packed_kind == 0) {
        var res = (try cache.recheck_invariants_from_stage2(gpa, &m.env, entry)) orelse
            return .miss;
        defer res.deinit(gpa);
        return if (res.status == .ok) .ok else .violated;
    }
    if (comptime has_bitpack) {
        if (!cache.vars_match(&m.env, entry)) return .miss;
        const view = bitpack_infer.packed_view(
            entry.packed_kind,
            entry.encoded_rows,
            entry.state_count,
            entry.layout_digest,
        ) orelse return .miss;
        const verdict =
            try bitpack_infer.recheck_packed_invariants(gpa, &m.env, opts, &view, skip);
        return switch (verdict) {
            .miss => .miss,
            .ok => .ok,
            .violated => .violated,
        };
    } else return .miss;
}

fn run_with_auto_symmetry(
    gpa: Allocator,
    io: std.Io,
    m: *Model,
    opts: types.CheckOptions,
) OomError!Outcome {
    assert(m.env_ready and m.env.frozen);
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
    assert(m.cfg.spec_name == invalid and m.cfg.init_name == invalid);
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
    if (try postcondition_failure(gpa, &m.env)) |r| return r;
    assert(m.env.init_preds.items.len == 0);
    return .{ .status = .ok, .generated = 0, .distinct = 0, .depth = 0 };
}

fn postcondition_failure(gpa: Allocator, env: *eval.ModelEnv) OomError!?types.CheckResult {
    assert(env.frozen);
    assert(env.frames.items.len == 0);
    for (env.postconditions.items) |p| {
        const ok = env.eval_pred(p, null, null) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            const st: types.CheckStatus = if (env.ctx.assert_failed) .assertion else .assumption;
            return try failure(gpa, st, "Evaluating postcondition {s} failed.\n{s}", .{
                env.name_text(p.name),
                env.error_text(),
            });
        };
        if (!ok) return try failure(gpa, .assumption, "Postcondition {s} is false.", .{
            env.name_text(p.name),
        });
    }
    return null;
}

/// The result for the first false (exit 10) or failing ASSUME, or null when all of them hold.
fn assumption_failure(gpa: Allocator, env: *eval.ModelEnv) OomError!?types.CheckResult {
    assert(env.frozen);
    assert(env.frames.items.len == 0);
    if (env.assumptions_checked) return null;
    const got = env.check_assumptions() catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        return try failure(gpa, .assumption, "Evaluating the assumptions failed.\n{s}", .{
            env.error_text(),
        });
    };
    const fa = got orelse return null;
    var at: std.ArrayList(u8) = .empty;
    defer at.deinit(gpa);
    env.loc_text(fa.node, &at) catch return error.OutOfMemory;
    if (!fa.errored) return try failure(gpa, .assumption, "Assumption {s} is false.", .{at.items});
    const status: types.CheckStatus = if (env.ctx.assert_failed) .assertion else .assumption;
    return try failure(gpa, status, "Evaluating assumption {s} failed.\n{s}", .{
        at.items,
        env.error_text(),
    });
}

// ==================================================================== tiers

/// Returns true only when a JIT decline reason proves `bitpack_infer` already ran and declined
/// inside `gpu_ir.lower_env` (falling through to `gpu_lower`) or `env` is structurally ineligible
/// for `bitpack_infer`. Conservative: any unrecognized reason returns false so bitpack still runs.
fn jit_decline_proves_bitpack_ineligible(why: ?[]const u8) bool {
    const reason = why orelse return false;
    assert(reason.len > 0);
    assert(reason.len < 512);
    const known = [_][]const u8{
        "extended domain inference could not bound every variable",
        "could not infer finite GPU bit-packed domain for every state variable",
        "specification uses unbounded domains or non-GPU TLA+ constructs",
        "packed state bit width exceeds 511-bit GPU word limit",
        "initial states did not pack into inferred domain",
        "an action expression did not lower to GPU IR",
        "an invariant expression did not lower to GPU IR",
        "an implied init predicate did not lower to GPU IR",
        "an implied action did not lower to GPU IR",
        "a CONSTRAINT predicate did not lower to GPU IR",
        "more than 64 state variables exceeds GPU bit-packed limit",
        "action constraints or postconditions require CPU evaluator",
        "extended GPU lowerer does not yet lower composite symmetry/view",
        "bit-packed lowering has non-exact generated state count",
        "specification declares zero state variables",
        "shadowed standard-library operators need default engine",
        "constant-only models need the default engine",
        "a spec without variables needs the default engine",
        "ACTION_CONSTRAINT/POSTCONDITION need the default engine",
    };
    for (known) |tag| {
        if (std.mem.eql(u8, reason, tag)) return true;
    }
    return false;
}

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
            .force_bitpack => {
                if (try BitpackTier.run(run)) |r| {
                    var res = r;
                    if (run.opts.por) res.por_fallback_reason = "bitpack tier forced";
                    return .{ .result = res };
                }
                return .{ .result = try failure(
                    run.gpa,
                    .runtime_error,
                    "The bitpack tier {s} (--tier bitpack); use --tier auto or general.",
                    .{if (has_bitpack) "declined this model" else "is not in this build"},
                ) };
            },
            .compare_tiers => return run.compare(),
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
            if (cur.stage2_out != null) {
                jit_decline = "stage2 cache needs the default engine";
            } else if (cur.env.live_props.items.len > 0) {
                jit_decline = "temporal properties need the default engine";
            } else if (cur.opts.record_graph) {
                jit_decline = "state-graph recording needs the default engine";
            } else {
                if (!cur.assumptions_verified) {
                    if (try assumption_failure(cur.gpa, cur.env)) |af| return af;
                    cur.assumptions_verified = true;
                }
                switch (try aot.try_run_jit(cur.gpa, cur.env, cur.opts)) {
                    .checked => |r| {
                        var res = r;
                        res.used_jit = true;
                        return res;
                    },
                    .declined => |why| jit_decline = why,
                }
            }
        }
        var low: Lowered = undefined;
        var has_low = false;
        defer if (has_low and !cur.opts.skip_teardown) low.deinit(cur.gpa);
        if (cur.pre_low == null and cur.env.live_props.items.len > 0) {
            if (try prepare_lowered(cur, &low, &has_low)) |pre| return pre;
            cur.pre_low = &low;
        }
        if (!jit_decline_proves_bitpack_ineligible(jit_decline)) {
            if (try BitpackTier.run(cur)) |r| {
                var res = r;
                res.jit_decline_reason = jit_decline;
                return res;
            }
            if (cur.env.assumptions_checked) cur.assumptions_verified = true;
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
        var low: Lowered = undefined;
        var has_low = false;
        defer if (has_low and !fallback_run.opts.skip_teardown) low.deinit(fallback_run.gpa);
        if (fallback_run.pre_low == null and fallback_run.env.live_props.items.len > 0) {
            if (try prepare_lowered(fallback_run, &low, &has_low)) |pre| return pre;
            fallback_run.pre_low = &low;
        }
        var res = (try BitpackTier.run(fallback_run)) orelse try fallback_run.general();
        res.por_fallback_reason = reason;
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
            if (try postcondition_failure(run.gpa, run.env)) |pf_in| {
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
        const want: ?*types.CsrGraph = if (run.opts.record_graph) graph else null;
        const want_rows: ?*std.ArrayList(ValueId) = if (run.opts.record_graph) rows else null;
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
        assert(run.env.frozen and in_model_rows.items.len == 0);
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
        assert(run.env.frozen and in_model_rows.len > 0);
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
            .extra_row = &.{},
            .n = n,
            .err_text = &err_text,
            .gpa = run.gpa,
            .live_ir = &low.live_ir,
            .vm = &vm,
        };
        const ev: liveness.SafetyEval = .{
            .ctx = &actx,
            .eval_atom_fn = SafetyAtomCtx.eval_atom,
        };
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
        assert(run.env.frozen and seeds.len > 0);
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
            .extra_row = &.{},
            .n = run.env.var_count(),
            .err_text = &err_text,
            .gpa = run.gpa,
            .live_ir = &low.live_ir,
            .vm = &vm,
            .packed_graph = pg_opt,
            .graph = sub_graph,
        };
        const ev: liveness.SafetyEval = .{
            .ctx = &actx,
            .eval_atom_fn = SafetyAtomCtx.eval_atom,
        };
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
        if (try BitpackTier.run(packed_run)) |p| {
            var packed_result = p;
            defer packed_result.deinit(run.gpa);
            r.used_bitpack = true;
            if (!tiers_agree(&r, &packed_result)) {
                try set_failure(run.gpa, &r, .runtime_error, "Tier mismatch: general {s} " ++
                    "{d}/{d}/depth {d}, bitpack {s} {d}/{d}/depth {d}.", .{
                    r.status.label(),       r.generated,                  r.distinct,
                    r.depth,                packed_result.status.label(), packed_result.generated,
                    packed_result.distinct, packed_result.depth,
                });
                return .{ .result = r, .tier_mismatch = true };
            }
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

fn tiers_agree(a: *const types.CheckResult, b: *const types.CheckResult) bool {
    assert(a.distinct <= a.generated or a.status != .ok);
    assert(b.distinct <= b.generated or b.status != .ok);
    if (a.status != b.status) return false;
    if (a.generated != b.generated) return false;
    if (a.distinct != b.distinct) return false;
    return a.depth == b.depth;
}

const BitpackTier = if (has_bitpack) struct {
    const PackedGraphData = bitpack_infer.PackedGraphData;

    /// The bitpack result, or null when the tier declines the model (it only reports successes).
    fn run(r: Run) OomError!?types.CheckResult {
        assert(r.env.frozen);
        assert(r.opts.workers >= 1);
        if (r.opts.dfid_depth > 0 or r.opts.store_dir != null or r.opts.recover_dir != null or
            r.opts.checkpoint_mins > 0 or r.opts.checkpoint_levels > 0) return null;
        var owned_low: Lowered = undefined;
        var has_owned_low = false;
        var accepted_final = false;
        defer if (has_owned_low and (!r.opts.skip_teardown or !accepted_final)) {
            owned_low.deinit(r.gpa);
        };
        const need_low = r.env.live_props.items.len > 0 and
            (r.opts.record_graph or r.opts.tier_mode != .compare_tiers);
        const low_ptr: ?*Lowered = if (r.pre_low) |p| p else if (need_low) blk: {
            if (try prepare_lowered(r, &owned_low, &has_owned_low)) |pre| return pre;
            break :blk if (has_owned_low) &owned_low else null;
        } else null;
        if (!r.assumptions_verified) {
            if (try assumption_failure(r.gpa, r.env)) |af| return af;
        }
        if (r.stage2_out != null and !r.opts.record_graph) return try run_with_states(r);
        var result: types.CheckResult = undefined;
        var packed_graph: PackedGraphData = undefined;
        const want: ?*PackedGraphData = if (r.opts.record_graph) &packed_graph else null;
        const attempt = bitpack_infer.try_run_bitpack(r.gpa, r.env, r.opts, &result, want);
        const accepted = attempt catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            return try failure(r.gpa, .runtime_error, "The bitpack tier failed: {s}.", .{
                @errorName(err),
            });
        };
        if (!accepted) return null;
        accepted_final = true;
        assert(result.used_bitpack);
        if (want == null) return result;
        defer if (!r.opts.skip_teardown) packed_graph.deinit(r.gpa);
        errdefer result.deinit(r.gpa);
        if (result.status == .ok) {
            if (low_ptr) |lp| try packed_live(r, &packed_graph, lp, &result);
        }
        return result;
    }

    /// The plain bitpack run, also keeping every reachable packed state as the `--cache`
    /// Stage 2 snapshot (no graph, no row decoding).
    fn run_with_states(r: Run) OomError!?types.CheckResult {
        const out_ptr = r.stage2_out.?;
        assert(out_ptr.* == null);
        assert(!r.opts.record_graph);
        var result: types.CheckResult = undefined;
        var states: ?bitpack_infer.PackedStates = null;
        const attempt =
            bitpack_infer.try_run_bitpack_states(r.gpa, r.env, r.opts, &result, &states);
        const accepted = attempt catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            return try failure(r.gpa, .runtime_error, "The bitpack tier failed: {s}.", .{
                @errorName(err),
            });
        };
        if (!accepted) return null;
        var st = states orelse return result;
        if (result.status != .ok or result.distinct > cache_stage2_state_cap) {
            st.deinit(r.gpa);
            return result;
        }
        const meta: cache.Stage2Meta = .{
            .generated = result.generated,
            .distinct = result.distinct,
            .depth = result.depth,
            .init_generated = result.init_generated,
            .init_distinct = result.init_distinct,
            .outdegree = result.outdegree,
        };
        const tag = bitpack_infer.packed_tag(st.kind);
        out_ptr.* = cache.Stage2Entry.from_packed(
            r.gpa,
            r.env,
            meta,
            tag,
            st.digest,
            st.bytes,
            st.count,
        ) catch |err| {
            st.deinit(r.gpa);
            result.deinit(r.gpa);
            return err;
        };
        return result;
    }

    fn packed_live(
        r: Run,
        pg: *const PackedGraphData,
        low: *Lowered,
        result: *types.CheckResult,
    ) OomError!void {
        assert(result.status == .ok);
        assert(pg.graph.state_count == result.distinct);
        if (pg.graph.state_count == 0) return;
        if (low.safety_mon != null) {
            var rows: std.ArrayList(ValueId) = .empty;
            defer if (!r.opts.skip_teardown) rows.deinit(r.gpa);
            const all = try r.gpa.alloc(u32, pg.graph.state_count);
            defer if (!r.opts.skip_teardown) r.gpa.free(all);
            for (all, 0..) |*s, k| s.* = @intCast(k);
            if (!try decode_rows(r, pg, all, &rows, result)) return;
            try check_safety_graph(r, low, &pg.graph, rows.items, result);
            if (result.status != .ok or low.norm.branch_count() == 0) return;
            try check_rows(r, low, &pg.graph, rows.items, result);
            return;
        }
        if (PackedLive.available) {
            if (try PackedLive.check(r, pg, low, result)) return;
        }
        var rows: std.ArrayList(ValueId) = .empty;
        defer if (!r.opts.skip_teardown) rows.deinit(r.gpa);
        const all = try r.gpa.alloc(u32, pg.graph.state_count);
        defer if (!r.opts.skip_teardown) r.gpa.free(all);
        for (all, 0..) |*s, k| s.* = @intCast(k);
        if (!try decode_rows(r, pg, all, &rows, result)) return;
        try check_rows(r, low, &pg.graph, rows.items, result);
    }

    /// Decodes the packed `states` into permanent rows (`rows[k]` is `states[k]`); false (with
    /// `result` filled) when a state cannot be decoded.
    fn decode_rows(
        r: Run,
        pg: *const PackedGraphData,
        states: []const u32,
        rows: *std.ArrayList(ValueId),
        result: *types.CheckResult,
    ) OomError!bool {
        assert(rows.items.len == 0);
        assert(r.env.frozen);
        const n = r.env.var_count();
        try rows.resize(r.gpa, @as(usize, n) * states.len);
        for (states, 0..) |s, k| {
            assert(s < pg.graph.state_count);
            const slot = rows.items[k * n ..][0..n];
            pg.decode(r.env, s, slot) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                try set_failure(r.gpa, result, .runtime_error, "Decoding packed state " ++
                    "{d} for the temporal check failed: {s}.", .{ s, @errorName(err) });
                return false;
            };
            for (slot) |*v| v.* = r.env.pool.promote(v.*) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                try set_failure(r.gpa, result, .runtime_error, "{s}", .{r.env.error_text()});
                return false;
            };
            r.env.reset_scratch();
        }
        return true;
    }

    /// Liveness straight over the packed rows: every atom compiled against `PackedGraphData`.
    const PackedLive = struct {
        const available = @hasDecl(PackedGraphData, "try_compile_state_atom") and
            @hasDecl(PackedGraphData, "try_compile_action_atom") and
            @hasDecl(PackedGraphData, "unchanged_mask") and
            @hasDecl(PackedGraphData, "eval_state_atom") and
            @hasDecl(PackedGraphData, "eval_action_atom") and
            @hasDecl(PackedGraphData, "eval_enabled_atom") and
            @hasField(PackedGraphData, "words");

        const Compiled = if (available) union(enum) {
            state: bitpack_infer.PackedAtom,
            action: bitpack_infer.PackedActionAtom,
            enabled: bitpack_infer.PackedActionAtom,
            unchanged: [8]u64,
        } else void;

        pg: *const PackedGraphData,
        atoms: []const Compiled,
        /// set when a packed evaluation bails (the caller then decodes the states)
        bailed: *bool,

        /// True when the verdict is in `result`; false when some atom cannot be evaluated on
        /// the packed rows.
        fn check(
            r: Run,
            pg: *const PackedGraphData,
            low: *const Lowered,
            result: *types.CheckResult,
        ) OomError!bool {
            assert(result.status == .ok);
            assert(pg.graph.state_count == result.distinct);
            const gpa = r.gpa;
            var compiled: std.ArrayList(Compiled) = .empty;
            var handled = false;
            defer if (!handled or !r.opts.skip_teardown) {
                for (compiled.items) |*c| switch (c.*) {
                    .state => |*a| a.deinit(gpa),
                    .action, .enabled => |*a| a.deinit(gpa),
                    .unchanged => {},
                };
                compiled.deinit(gpa);
            };
            // Atoms bound by a quantifier, LET, operator arguments or an instance are evaluated
            // with the evaluator (`check_rows`): the packed compiler only knows the root module.
            const root = r.env.root_env();
            for (low.lw.atoms.items) |a| {
                if (a.env != root) return false;
            }
            for (low.lw.atoms.items) |a| {
                const c = (try compile(r, pg, a)) orelse return false;
                try compiled.append(gpa, c);
            }
            var bailed = false;
            const ctx: PackedLive = .{ .pg = pg, .atoms = compiled.items, .bailed = &bailed };
            const check_fn = liveness.check_liveness;
            const eval_fns = ctx.evaluator();
            const verdict = check_fn(gpa, &low.pool, &low.norm, &pg.graph, eval_fns) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                if (bailed) return false;
                try live_failure(gpa, err, "", result);
                handled = true;
                return true;
            };
            switch (verdict) {
                .satisfied => {
                    handled = true;
                    return true;
                },
                .violated => |cx_in| {
                    var cx = cx_in;
                    defer if (!r.opts.skip_teardown) cx.deinit(gpa);
                    try report_packed(r, pg, low, &cx, result);
                    handled = true;
                    return true;
                },
            }
        }

        /// The packed form of one lowered atom, or null when it has none.
        fn compile(r: Run, pg: *const PackedGraphData, a: Atom) OomError!?Compiled {
            assert(a.node != invalid);
            assert(a.env != invalid);
            const gpa = r.gpa;
            const env = r.env;
            defer env.reset_scratch();
            const got: ?Compiled = switch (a.what) {
                .unchanged => blk: {
                    const m = pg.unchanged_mask(env, a.node, a.env) catch |e| return no_packed(e);
                    break :blk if (m) |x| .{ .unchanged = x } else null;
                },
                .enabled => blk: {
                    // `ENABLED <<A>>_v`: its argument is the `angle_act` node `[A, v]`.
                    const en = env.store.node(a.node).op;
                    const angle = env.store.node(ast.AstStore.get_slice(
                        NodeId,
                        &env.store.node_ids,
                        en.args,
                    )[0]).op;
                    const av = ast.AstStore.get_slice(NodeId, &env.store.node_ids, angle.args);
                    const c = pg.try_compile_action_atom(gpa, env, av[0], av[1], a.env) catch |e|
                        return no_packed(e);
                    break :blk if (c) |x| .{ .enabled = x } else null;
                },
                .pred => if (a.kind == .state_pred) blk: {
                    const n_expr = env.store.node(a.node);
                    if (n_expr == .op and n_expr.op.kind == .enabled and n_expr.op.args.len == 1) {
                        const inner = ast.AstStore.get_slice(
                            NodeId,
                            &env.store.node_ids,
                            n_expr.op.args,
                        )[0];
                        const in_e = env.store.node(inner);
                        const act_n, const var_n = if (in_e == .op and
                            in_e.op.kind == .angle_act and in_e.op.args.len == 2)
                        av_blk: {
                            const av = ast.AstStore.get_slice(
                                NodeId,
                                &env.store.node_ids,
                                in_e.op.args,
                            );
                            break :av_blk .{ av[0], av[1] };
                        } else .{ inner, invalid };
                        const c = pg.try_compile_action_atom(
                            gpa,
                            env,
                            act_n,
                            var_n,
                            a.env,
                        ) catch |e| return no_packed(e);
                        break :blk if (c) |x| .{ .enabled = x } else null;
                    }
                    const c = pg.try_compile_state_atom(gpa, env, a.node, a.env) catch |e|
                        return no_packed(e);
                    break :blk if (c) |x| .{ .state = x } else null;
                } else blk: {
                    const c = pg.try_compile_action_atom(gpa, env, a.node, invalid, a.env) catch |e|
                        return no_packed(e);
                    break :blk if (c) |x| .{ .action = x } else null;
                },
            };
            return got;
        }

        /// Out of memory is passed on; any other compile failure means "no packed form".
        fn no_packed(err: anyerror) OomError!?Compiled {
            const why = @errorName(err);
            // Compile failures are declines (Bail), evaluation errors or running out of memory.
            assert(!std.mem.eql(u8, why, "Unsupported"));
            assert(!std.mem.eql(u8, why, "ActionInStatePosition"));
            if (err == error.OutOfMemory) return error.OutOfMemory;
            return null;
        }

        fn evaluator(self: *const PackedLive) liveness.GraphEvaluator {
            assert(self.atoms.len < invalid);
            assert(!self.bailed.*);
            return .{
                .ctx = self,
                .state_atom_fn = state_atom,
                .action_atom_fn = action_atom,
                .enabled_angle_fn = state_atom,
            };
        }

        fn bail(self: *const PackedLive, err: anyerror) liveness.EvalError {
            // The liveness check stops at the first evaluation error, so it bails at most once.
            assert(!self.bailed.*);
            assert(self.atoms.len > 0);
            if (err == error.OutOfMemory) return error.OutOfMemory;
            self.bailed.* = true;
            return error.EvalFailed;
        }

        fn state_atom(ctx: *const anyopaque, s: u32, atom_id: u32) liveness.EvalError!bool {
            const self: *const PackedLive = @ptrCast(@alignCast(ctx));
            assert(atom_id < self.atoms.len);
            assert(s < self.pg.graph.state_count);
            return switch (self.atoms[atom_id]) {
                .state => |*a| self.pg.eval_state_atom(s, a) catch |e| self.bail(e),
                .enabled => |*a| self.pg.eval_enabled_atom(s, a) catch |e| self.bail(e),
                else => self.bail(error.ActionInStatePosition),
            };
        }

        fn action_atom(
            ctx: *const anyopaque,
            src: u32,
            dst: u32,
            act_id: i32,
            _: u32,
            atom_id: u32,
        ) liveness.EvalError!bool {
            const self: *const PackedLive = @ptrCast(@alignCast(ctx));
            assert(atom_id < self.atoms.len);
            if (act_id < 0) assert(src == dst);
            return switch (self.atoms[atom_id]) {
                .action => |*a| self.pg.eval_action_atom(src, dst, act_id, a) catch |e|
                    self.bail(e),
                .unchanged => |*m| self.unchanged(src, dst, m),
                .state => |*a| self.pg.eval_state_atom(src, a) catch |e| self.bail(e),
                .enabled => |*a| self.pg.eval_enabled_atom(src, a) catch |e| self.bail(e),
            };
        }

        /// `v' = v` on `src -> dst`: no bit of the variables in `v` differs.
        fn unchanged(self: *const PackedLive, src: u32, dst: u32, mask: *const [8]u64) bool {
            assert(src < self.pg.graph.state_count);
            assert(dst < self.pg.graph.state_count);
            switch (self.pg.words) {
                inline else => |words| {
                    const a = limbs(words[src]);
                    const b = limbs(words[dst]);
                    for (a, b, mask) |x, y, m| {
                        if ((x ^ y) & m != 0) return false;
                    }
                    return true;
                },
            }
        }

        /// A packed word as eight little-endian 64-bit limbs (the layout of `unchanged_mask`).
        fn limbs(word: anytype) [8]u64 {
            const Word = @TypeOf(word);
            comptime assert(@bitSizeOf(Word) <= 512);
            comptime assert(@bitSizeOf(Word) % 32 == 0);
            var out: [8]u64 = @splat(0);
            switch (Word) {
                u32, u64 => out[0] = word,
                u128 => {
                    out[0] = @truncate(word);
                    out[1] = @truncate(word >> 64);
                },
                [4]u64 => @memcpy(out[0..4], &word),
                [8]u64 => out = word,
                else => @compileError("unexpected packed word type " ++ @typeName(Word)),
            }
            return out;
        }

        /// Decodes only the states on the counterexample and reports it.
        fn report_packed(
            r: Run,
            pg: *const PackedGraphData,
            low: *const Lowered,
            cx: *const liveness.Counterexample,
            result: *types.CheckResult,
        ) OomError!void {
            assert(cx.states.len > 0);
            assert(cx.states.len == cx.actions.len);
            var rows: std.ArrayList(ValueId) = .empty;
            defer rows.deinit(r.gpa);
            if (!try decode_rows(r, pg, cx.states, &rows, result)) return;
            // The trace rows are numbered by position: state `k` of the lasso is row `k`.
            const local = try r.gpa.alloc(u32, cx.states.len);
            defer r.gpa.free(local);
            for (local, 0..) |*s, k| s.* = @intCast(k);
            const mapped: liveness.Counterexample = .{
                .states = local,
                .actions = cx.actions,
                .loop_to = cx.loop_to,
                .loop_action = cx.loop_action,
            };
            var err_text: std.ArrayList(u8) = .empty;
            defer err_text.deinit(r.gpa);
            const ctx: LiveCtx = .{
                .gpa = r.gpa,
                .env = r.env,
                .rows = rows.items,
                .n = r.env.var_count(),
                .atoms = low.lw.atoms.items,
                .err_text = &err_text,
            };
            try report_violation(r, &ctx, &mapped, result);
        }
    };
} else struct {
    fn run(r: Run) OomError!?types.CheckResult {
        assert(r.env.frozen);
        assert(!has_bitpack);
        return null;
    }
};

// ==================================================================== lowering to TempExprPool

const AtomWhat = enum(u8) {
    /// the node itself, a state or action predicate
    pred,
    /// `v' = v` for the subscript node `v`
    unchanged,
    /// a synthesized `ENABLED <<A>>_v` node
    enabled,
};

const Atom = struct {
    what: AtomWhat,
    kind: liveness.AtomKind,
    node: NodeId,
    env: u32,
    name: StrId,
    unchanged_vars: [64]u8 = undefined,
    unchanged_len: u8 = 0,
    has_unchanged_vars: bool = false,
};

const LowerError = liveness.Error || error{Unsupported};

/// One step of the lowering: enter `node` in `env`, or (`exit`) combine the lowered arguments
/// of an operator, or the `count` lowered bodies of a quantifier.
const Item = struct {
    node: NodeId,
    env: u32,
    exit: bool,
    depth: u16 = 0,
    count: u32 = 0,
};

/// A node to visit, in the environment it is evaluated in, while computing a static level.
const Walk = struct {
    node: NodeId,
    env: u32,
};

/// The innermost local binding of a name in an environment.
const Local = union(enum) {
    none,
    /// a bound value (a quantifier variable, a literal argument)
    value,
    /// an argument evaluated lazily: its node in the caller's environment
    thunk: Walk,
    /// a LET definition, operator argument or instance
    other,
};

/// Lowers fairness conditions and properties (AST + evaluator environments) into a
/// `TempExprPool`, registering every state/action/ENABLED atom it meets. IF, LET, bounded
/// quantifiers and definitions around temporal formulas are expanded with persistent evaluator
/// environments (constant conditions and sets are evaluated once, here).
const Lowerer = struct {
    gpa: Allocator,
    env: *eval.ModelEnv,
    pool: *liveness.TempExprPool,
    enabled: *const EnabledMap,
    atoms: std.ArrayList(Atom) = .empty,
    stack: std.ArrayList(Item) = .empty,
    results: std.ArrayList(TempId) = .empty,
    walk: std.ArrayList(Walk) = .empty,
    /// quantifier bindings: the environments bound so far, and the next round
    envs: std.ArrayList(u32) = .empty,
    envs_next: std.ArrayList(u32) = .empty,
    /// the elements of the quantifier set being bound
    elems: std.ArrayList(ValueId) = .empty,
    /// the evaluator's error text when an evaluation during lowering failed
    err_text: std.ArrayList(u8) = .empty,
    name: StrId = invalid,
    why: []const u8 = "",
    why_node: NodeId = invalid,

    fn deinit(self: *Lowerer) void {
        assert(self.atoms.items.len < invalid);
        assert(self.env.frozen);
        self.atoms.deinit(self.gpa);
        self.stack.deinit(self.gpa);
        self.results.deinit(self.gpa);
        self.walk.deinit(self.gpa);
        self.envs.deinit(self.gpa);
        self.envs_next.deinit(self.gpa);
        self.elems.deinit(self.gpa);
        self.err_text.deinit(self.gpa);
    }

    fn node(self: *const Lowerer, n: NodeId) ast.Expr {
        assert(n != invalid);
        assert(n < self.env.store.nodes.items.len);
        return self.env.store.node(n);
    }

    fn args_of(self: *const Lowerer, r: ast.RangeSlice) []const NodeId {
        assert(r.start <= self.env.store.node_ids.items.len);
        assert(r.len < invalid);
        return ast.AstStore.get_slice(NodeId, &self.env.store.node_ids, r);
    }

    fn unsupported(self: *Lowerer, n: NodeId, why: []const u8) LowerError {
        assert(why.len > 0);
        assert(n != invalid);
        self.why = why;
        self.why_node = n;
        return error.Unsupported;
    }

    /// Keeps the evaluator's error text for the report and drops its scratch state.
    fn eval_failed(self: *Lowerer, err: eval.Error) LowerError {
        assert(self.env.frozen);
        if (err == error.OutOfMemory) return error.OutOfMemory;
        self.err_text.clearRetainingCapacity();
        self.err_text.appendSlice(self.gpa, self.env.error_text()) catch return error.OutOfMemory;
        self.env.reset_scratch();
        // Only the persistent bindings made before the failure are left.
        assert(self.env.cells.items.len == self.env.cells_frozen);
        return error.EvalFailed;
    }

    fn lower(self: *Lowerer, p: eval.Pred) LowerError!TempId {
        assert(p.node != invalid);
        assert(self.stack.items.len == 0);
        self.name = p.name;
        const base = self.results.items.len;
        try self.push_item(p.node, p.env, 0);
        var steps: u32 = 0;
        while (self.stack.pop()) |item| : (steps += 1) {
            if (item.depth >= 512 or self.stack.items.len >= 512 or steps >= lower_steps_max) {
                self.err_text.clearRetainingCapacity();
                try self.err_text.appendSlice(
                    self.gpa,
                    "Stack overflow while evaluating the specification (recursion too deep).",
                );
                return error.EvalFailed;
            }
            if (item.exit) try self.combine(item) else try self.enter(item);
        }
        assert(self.results.items.len == base + 1);
        return self.results.pop().?;
    }

    fn push(self: *Lowerer, t: TempId) LowerError!void {
        assert(t < self.pool.count());
        assert(self.results.items.len < invalid);
        try self.results.append(self.gpa, t);
    }

    fn push_item(self: *Lowerer, n: NodeId, env: u32, depth: u16) OomError!void {
        assert(n < self.env.store.nodes.items.len);
        assert(env < self.env.cells.items.len);
        try self.stack.append(self.gpa, .{
            .node = n,
            .env = env,
            .exit = false,
            .depth = depth,
        });
    }

    fn enter(self: *Lowerer, item: Item) LowerError!void {
        assert(item.node != invalid);
        assert(!item.exit);
        switch (self.node(item.node)) {
            .bool_lit => |b| return self.push(try self.pool.bool_const(self.gpa, b)),
            .op => |o| return self.enter_op(item, o.kind, self.args_of(o.args)),
            .ident, .apply => return self.enter_name(item),
            .if_expr, .case_expr, .let_in, .quant => return self.enter_compound(item),
            .label => |lb| return self.push_item(lb.body, item.env, item.depth),
            .temporal_quant => return self.unsupported(item.node, "temporal quantifier"),
            else => return self.enter_atom(item),
        }
    }

    fn enter_op(
        self: *Lowerer,
        item: Item,
        kind: ast.OpKind,
        args: []const NodeId,
    ) LowerError!void {
        assert(item.node != invalid);
        assert(args.len < invalid);
        switch (kind) {
            .wf, .sf => return self.push(try self.fairness(item, kind, args)),
            .box_act, .angle_act => return self.push(
                try self.subscripted(kind, item.node, args, item.env),
            ),
            .always, .eventually, .leads_to => return self.descend(item, args),
            .not_op, .and_op, .or_op, .conj_list, .disj_list, .imp, .eqv => {
                if (try self.level(item.node, item.env) < liveness.level_temporal) {
                    return self.enter_atom(item);
                }
                return self.descend(item, args);
            },
            else => return self.enter_atom(item),
        }
    }

    fn descend(self: *Lowerer, item: Item, args: []const NodeId) LowerError!void {
        assert(args.len > 0);
        assert(!item.exit);
        try self.stack.append(self.gpa, .{ .node = item.node, .env = item.env, .exit = true });
        var k = args.len;
        while (k > 0) {
            k -= 1;
            try self.push_item(args[k], item.env, item.depth);
        }
    }

    /// IF, CASE, LET or a bounded quantifier: an atom below temporal level; otherwise IF selects
    /// its constant branch, LET binds its scope, quantifiers expand over constant sets, and CASE
    /// around a temporal formula is rejected to match TLC v1.8.0 (`Liveness.astToLiveAppl`).
    fn enter_compound(self: *Lowerer, item: Item) LowerError!void {
        assert(item.node != invalid);
        assert(!item.exit);
        if (try self.level(item.node, item.env) < liveness.level_temporal) {
            return self.enter_atom(item);
        }
        const env = item.env;
        switch (self.node(item.node)) {
            .if_expr => |i| {
                const clvl = try self.level(i.cond, env);
                if (clvl == liveness.level_constant) {
                    const yes = self.const_bool(i.cond, env) catch |e| switch (e) {
                        error.EvalFailed => {
                            self.err_text.clearRetainingCapacity();
                            self.env.ctx.assert_failed = false;
                            self.env.pool.err_msg.clearRetainingCapacity();
                            return self.descend(item, &.{ i.cond, i.then_br, i.else_br });
                        },
                        else => return e,
                    };
                    return self.push_item(if (yes) i.then_br else i.else_br, env, item.depth);
                }
                if (clvl == liveness.level_state) {
                    return self.descend(item, &.{ i.cond, i.then_br, i.else_br });
                }
                const why = "an action/temporal IF condition around a temporal formula";
                return self.unsupported(i.cond, why);
            },
            .case_expr => return self.unsupported(item.node, "CASE around a temporal formula"),
            .let_in => |l| {
                const inner = self.env.bind_let_defs(env, l.defs, l.insts) catch |e|
                    return self.eval_failed(e);
                return self.push_item(l.body, inner, item.depth);
            },
            .quant => |q| return self.enter_quant(item, q.bounds, q.body),
            else => unreachable,
        }
    }

    /// The value of the constant-level condition `n` in `env`.
    fn const_bool(self: *Lowerer, n: NodeId, env: u32) LowerError!bool {
        assert(n < self.env.store.nodes.items.len);
        assert(env < self.env.cells.items.len);
        if (try self.level(n, env) > liveness.level_constant) {
            const why = "a non-constant IF condition around a temporal formula";
            return self.unsupported(n, why);
        }
        const p: eval.Pred = .{ .name = self.name, .node = n, .env = env };
        const yes = self.env.eval_pred(p, null, null) catch |e| return self.eval_failed(e);
        self.env.reset_scratch();
        return yes;
    }

    /// `\A` / `\E` over constant sets: the body once per binding, joined when they are lowered.
    fn enter_quant(
        self: *Lowerer,
        item: Item,
        bounds: ast.RangeSlice,
        body: NodeId,
    ) LowerError!void {
        assert(body != invalid);
        assert(!item.exit);
        try self.bind_bounds(item, bounds);
        const count: u32 = @intCast(self.envs.items.len);
        try self.stack.append(self.gpa, .{
            .node = item.node,
            .env = item.env,
            .exit = true,
            .count = count,
        });
        var k = count;
        while (k > 0) {
            k -= 1;
            try self.push_item(body, self.envs.items[k], item.depth);
        }
        assert(self.stack.items.len >= count + 1);
    }

    /// Fills `envs` with one environment per binding of `bounds` (every set evaluated in
    /// `item.env`; `x, y \in S` binds each name over `S`).
    fn bind_bounds(self: *Lowerer, item: Item, bounds: ast.RangeSlice) LowerError!void {
        assert(bounds.len > 0);
        assert(item.env != invalid);
        const store = self.env.store;
        self.envs.clearRetainingCapacity();
        try self.envs.append(self.gpa, item.env);
        for (ast.AstStore.get_slice(ast.Bound, &store.bounds, bounds)) |b| {
            if (b.set_node == invalid) {
                const why = "an unbounded quantifier around a temporal formula";
                return self.unsupported(item.node, why);
            }
            self.elems.clearRetainingCapacity();
            self.env.eval_set_elements(b.set_node, item.env, &self.elems) catch |e|
                return self.eval_failed(e);
            const names = ast.AstStore.get_slice(StrId, &store.str_ids, b.names);
            assert(names.len > 0);
            if (b.is_tuple) {
                try self.bind_round(item.node, names, true);
            } else for (names) |*name| try self.bind_round(item.node, name[0..1], false);
        }
    }

    /// Extends every environment in `envs` by each element of `elems` bound to `names` (one
    /// name, or the components of a tuple pattern).
    fn bind_round(self: *Lowerer, n: NodeId, names: []const StrId, tuple: bool) LowerError!void {
        assert(names.len > 0);
        assert(tuple or names.len == 1);
        const total = @as(u64, self.envs.items.len) * self.elems.items.len;
        if (total > quant_envs_max) {
            const why = "a quantifier with too many bindings around a temporal formula";
            return self.unsupported(n, why);
        }
        self.envs_next.clearRetainingCapacity();
        for (self.envs.items) |parent| {
            for (self.elems.items) |v| {
                const env = if (tuple)
                    try self.bind_tuple(parent, names, v)
                else
                    self.env.bind_const(parent, names[0], v) catch |e| return self.eval_failed(e);
                try self.envs_next.append(self.gpa, env);
            }
        }
        std.mem.swap(std.ArrayList(u32), &self.envs, &self.envs_next);
        assert(self.envs.items.len == total);
    }

    /// `parent` with the tuple pattern `names` bound to the components of `v`.
    fn bind_tuple(self: *Lowerer, parent: u32, names: []const StrId, v: ValueId) LowerError!u32 {
        assert(names.len > 0);
        assert(parent != invalid);
        const p = &self.env.pool;
        if (p.tag(v) != .tuple or p.fcn_len(v) != names.len) {
            const e = p.fail_value("A tuple pattern of a temporal quantifier cannot match ", v, "");
            return self.eval_failed(e);
        }
        var env = parent;
        for (names, 0..) |name, k| {
            const part = p.fcn_val_at(v, @intCast(k));
            env = self.env.bind_const(env, name, part) catch |e| return self.eval_failed(e);
        }
        return env;
    }

    /// A use of a name: a temporal definition is expanded in its own environment (arguments
    /// bound lazily in the caller's), a parameter is followed to its temporal argument, and
    /// anything below temporal level is an atom.
    fn enter_name(self: *Lowerer, item: Item) LowerError!void {
        assert(item.node != invalid);
        assert(!item.exit);
        const name, const alias, const args = switch (self.node(item.node)) {
            .ident => |i| .{ i.name, i.module_alias, @as([]const NodeId, &.{}) },
            .apply => |a| .{ a.op_name, a.module_alias, self.args_of(a.args) },
            else => unreachable,
        };
        const resolved = try self.resolve(item.env, alias, name);
        const def = resolved orelse {
            if (alias == invalid) switch (self.local_binding(item.env, name)) {
                .thunk => |t| if (try self.level(t.node, t.env) >= liveness.level_temporal) {
                    return self.push_item(t.node, t.env, item.depth + 1);
                },
                else => {},
            };
            return self.enter_atom(item);
        };
        if (try self.level(item.node, item.env) < liveness.level_temporal) {
            return self.enter_atom(item);
        }
        const dn = self.env.store.defs.items[def.def];
        if (dn.body == invalid or dn.params.len != args.len) {
            return self.unsupported(item.node, "a temporal operator used without its arguments");
        }
        var env = def.env;
        if (args.len > 0) {
            env = self.env.bind_call_args(def.env, def.def, item.env, args) catch |e|
                return self.eval_failed(e);
        }
        try self.push_item(dn.body, env, item.depth + 1);
    }

    /// The user definition `alias!name` denotes in `env`; null for a variable, constant,
    /// parameter or builtin, or a name that does not resolve there.
    fn resolve(
        self: *Lowerer,
        env: u32,
        alias: StrId,
        name: StrId,
    ) LowerError!?eval.ModelEnv.ResolvedDef {
        assert(name != invalid);
        assert(env != invalid);
        return self.env.resolve_def_in_env(env, alias, name) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            self.env.reset_scratch();
            return null;
        };
    }

    /// The innermost local binding of `name` in `env`, following the evaluator's cell chain to
    /// the scope's root (an unnamed LET instance binds definitions only, which `resolve` finds).
    fn local_binding(self: *const Lowerer, env: u32, name: StrId) Local {
        assert(name != invalid);
        const cells = self.env.cells.items;
        assert(env < cells.len);
        var c = env;
        var guard: usize = 0;
        while (c != invalid and guard <= cells.len) : (guard += 1) {
            const cell = cells[c];
            if (cell.kind == .root) return .none;
            if (cell.kind != .inst_open and cell.name == name) return switch (cell.kind) {
                .val => .value,
                .thunk => .{ .thunk = .{ .node = cell.a, .env = cell.b } },
                else => .other,
            };
            c = cell.next;
        }
        return .none;
    }

    fn enter_atom(self: *Lowerer, item: Item) LowerError!void {
        assert(item.node != invalid);
        assert(!item.exit);
        const lvl = try self.level(item.node, item.env);
        if (lvl >= liveness.level_temporal) {
            return self.unsupported(item.node, "a temporal formula in this position");
        }
        if (lvl == liveness.level_constant) {
            const p: eval.Pred = .{ .name = self.name, .node = item.node, .env = item.env };
            const maybe = self.env.eval_pred(p, null, null) catch |e| switch (e) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => blk: {
                    self.env.pool.msg_reset();
                    break :blk null;
                },
            };
            self.env.reset_scratch();
            if (maybe) |yes| {
                try self.push(try self.pool.bool_const(self.gpa, yes));
                return;
            }
        }
        const is_state = lvl <= liveness.level_state;
        const kind: liveness.AtomKind = if (is_state) .state_pred else .action_pred;
        try self.push(try self.atom(kind, .pred, item.node, item.env));
    }

    fn atom(
        self: *Lowerer,
        kind: liveness.AtomKind,
        what: AtomWhat,
        n: NodeId,
        env: u32,
    ) LowerError!TempId {
        assert(n != invalid);
        assert(env != invalid);
        var index: u32 = 0;
        while (index < self.atoms.items.len) : (index += 1) {
            const a = self.atoms.items[index];
            if (a.what == what and a.node == n and a.env == env) break;
        }
        if (index == self.atoms.items.len) {
            var a: Atom = .{
                .what = what,
                .kind = kind,
                .node = n,
                .env = env,
                .name = self.name,
            };
            if (what == .unchanged) {
                const resolved = self.env.resolve_unchanged_vars(
                    n,
                    env,
                    &a.unchanged_vars,
                ) catch |err| return self.eval_failed(err);
                if (resolved) |ulen| {
                    a.unchanged_len = ulen;
                    a.has_unchanged_vars = true;
                }
            }
            try self.atoms.append(self.gpa, a);
        }
        return self.pool.add_atom(self.gpa, kind, index);
    }

    /// `WF_v(A)` / `SF_v(A)` (args `[v, A]`).
    fn fairness(
        self: *Lowerer,
        item: Item,
        kind: ast.OpKind,
        args: []const NodeId,
    ) LowerError!TempId {
        assert(kind == .wf or kind == .sf);
        assert(args.len == 2);
        const en_node = self.enabled.get(item.node) orelse {
            return self.unsupported(item.node, "fairness condition without an ENABLED node");
        };
        const en = try self.atom(.enabled_angle, .enabled, en_node, item.env);
        const angle_node = ast.AstStore.get_slice(
            NodeId,
            &self.env.store.node_ids,
            self.node(en_node).op.args,
        )[0];
        const angle = try self.subscripted(
            .angle_act,
            angle_node,
            &.{ args[1], args[0] },
            item.env,
        );
        if (kind == .wf) return self.pool.weak_fair(self.gpa, en, angle);
        return self.pool.strong_fair(self.gpa, en, angle);
    }

    /// `[A]_v` / `<<A>>_v` (args `[A, v]`). Keeps a single short-circuiting atom when `v` is not
    /// a pure variable tuple so a false `A` (or true `A` for `[A]_v`) never evaluates `v`.
    fn subscripted(
        self: *Lowerer,
        kind: ast.OpKind,
        whole_node: NodeId,
        args: []const NodeId,
        env: u32,
    ) LowerError!TempId {
        assert(kind == .box_act or kind == .angle_act);
        assert(args.len == 2);
        var unch_vars: [64]u8 = undefined;
        const resolved = self.env.resolve_unchanged_vars(
            args[1],
            env,
            &unch_vars,
        ) catch |err| return self.eval_failed(err);
        if (resolved == null) return self.atom(.action_pred, .pred, whole_node, env);
        const act = try self.atom(.action_pred, .pred, args[0], env);
        const unchanged = try self.atom(.action_pred, .unchanged, args[1], env);
        if (kind == .box_act) return self.pool.box_action(self.gpa, act, unchanged);
        return self.pool.angle_action(self.gpa, act, unchanged);
    }

    /// Joins the lowered results on top of `results`: an operator's arguments, or the bodies of
    /// a quantifier (none: `\A` is TRUE and `\E` FALSE).
    fn combine(self: *Lowerer, item: Item) LowerError!void {
        assert(item.exit);
        const count: usize = switch (self.node(item.node)) {
            .op => |o| o.args.len,
            .quant => item.count,
            .if_expr => 3,
            else => unreachable,
        };
        assert(self.results.items.len >= count);
        const start = self.results.items.len - count;
        const kids = self.results.items[start..];
        const t: TempId = switch (self.node(item.node)) {
            .op => |o| try self.combine_op(o.kind, kids),
            .quant => |q| try self.pool.junction(self.gpa, q.is_forall, kids),
            .if_expr => blk: {
                const yes_br = try self.pool.conj2(self.gpa, kids[0], kids[1]);
                const neg_c = try self.pool.negate(self.gpa, kids[0]);
                const no_br = try self.pool.conj2(self.gpa, neg_c, kids[2]);
                break :blk try self.pool.disj2(self.gpa, yes_br, no_br);
            },
            else => unreachable,
        };
        self.results.shrinkRetainingCapacity(start);
        try self.push(t);
    }

    fn combine_op(self: *Lowerer, kind: ast.OpKind, kids: []const TempId) LowerError!TempId {
        assert(kids.len > 0);
        assert(kids.len >= 2 or kind == .not_op or kind == .always or kind == .eventually or
            kind == .conj_list or kind == .disj_list);
        const gpa = self.gpa;
        const p = self.pool;
        return switch (kind) {
            .not_op => try p.negate(gpa, kids[0]),
            .and_op, .conj_list => try p.junction(gpa, true, kids),
            .or_op, .disj_list => try p.junction(gpa, false, kids),
            .imp => try p.implies(gpa, kids[0], kids[1]),
            .eqv => try p.equiv(gpa, kids[0], kids[1]),
            .always => try p.always(gpa, kids[0]),
            .eventually => try p.eventually(gpa, kids[0]),
            .leads_to => try p.leads_to(gpa, kids[0], kids[1]),
            else => unreachable,
        };
    }

    // ---------------------------------------------------------------- static levels

    /// Unified scoped level analysis via `ModelEnv.node_level_in_env` (K11).
    fn level(self: *Lowerer, root: NodeId, env: u32) LowerError!u8 {
        assert(root != invalid);
        assert(env != invalid);
        const lvl = self.env.node_level_in_env(root, env) catch |e| return self.eval_failed(e);
        assert(lvl <= liveness.level_temporal);
        return lvl;
    }
};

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
        assert(atom_id < n_atoms and n_states > 0);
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
        assert(pg.active() and atom_id < self.atoms.len);
        const lc = self.live_ir orelse return null;
        const vm = self.vm orelse return null;
        if (atom_id >= lc.atoms.len) return null;
        const plan = lc.atoms[atom_id];
        if (plan.entry == general_ir.invalid_pc or plan.is_enabled or plan.is_value) return null;
        var s_slots_buf: [packed_row.max_flat_slots]packed_row.LeafId = undefined;
        var t_slots_buf: [packed_row.max_flat_slots]packed_row.LeafId = undefined;
        var pctx: general_ir.PackedExecCtx = .{
            .schema = &pg.schema,
            .leaves = &pg.leaves,
            .cur_slots = pg.read_row(src, &s_slots_buf),
            .nxt_slots = if (dst) |d| pg.read_row(d, &t_slots_buf) else null,
            .live_jit = if (lc.packed_jit.buf.code_ptr != null) &lc.packed_jit else null,
        };
        const res = vm.eval_bool_packed(&lc.model, plan.entry, self.env, &pctx) catch
            return error.OutOfMemory;
        if (res == .ok) {
            self.env.pool.reset_scratch();
            return res.ok;
        }
        self.env.pool.err_msg.clearRetainingCapacity();
        self.env.pool.reset_scratch();
        return null;
    }

    fn packed_unchanged(pg: *const general_bfs.PackedGraph, a: Atom, src: u32, dst: u32) bool {
        assert(pg.active() and a.has_unchanged_vars);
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
        assert(atom_id < self.atoms.len and self.atoms[atom_id].what == .unchanged);
        assert(self.n == self.env.var_count());
        var v: ValueId = value.none;
        if (self.live_ir) |lc| {
            if (self.vm) |vm| {
                if (atom_id < lc.atoms.len) {
                    const plan = lc.atoms[atom_id];
                    if (plan.entry != general_ir.invalid_pc and plan.is_value) {
                        v = try self.eval_unch_compiled(lc, vm, plan.entry, s);
                    }
                }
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
        if (self.packed_graph) |pg| {
            var s_slots_buf: [packed_row.max_flat_slots]packed_row.LeafId = undefined;
            var pctx: general_ir.PackedExecCtx = .{
                .schema = &pg.schema,
                .leaves = &pg.leaves,
                .cur_slots = pg.read_row(s, &s_slots_buf),
                .live_jit = if (lc.packed_jit.buf.code_ptr != null) &lc.packed_jit else null,
            };
            const res = vm.eval_val_packed(&lc.model, entry, self.env, &pctx) catch
                return error.OutOfMemory;
            if (res == .ok) return res.ok;
            self.env.pool.err_msg.clearRetainingCapacity();
            self.env.reset_scratch();
            return value.none;
        }
        const res = vm.eval_val(&lc.model, entry, self.env, self.row(s), null) catch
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
        assert(atom_id < self.atoms.len and self.atoms[atom_id].what == .unchanged);
        if (self.steps != null) return null;
        const g = self.graph orelse return null;
        if (g.sym_succ_rows.len > 0 and act_id >= 0) return null;
        const uc = self.unch_cache orelse return null;
        const arr = try uc.ensure_atom(self.gpa, self.atoms.len, atom_id, g.state_count);
        if (arr[src].tag == 0) {
            if (try self.eval_unch_state_fp(atom_id, src)) |fp| {
                arr[src] = .{ .tag = 1, .fp = fp };
            } else {
                arr[src].tag = 2;
            }
        }
        if (arr[src].tag != 1) return null;
        if (arr[dst].tag == 0) {
            if (try self.eval_unch_state_fp(atom_id, dst)) |fp| {
                arr[dst] = .{ .tag = 1, .fp = fp };
            } else {
                arr[dst].tag = 2;
            }
        }
        if (arr[dst].tag != 1) return null;
        return arr[src].fp.eql(arr[dst].fp);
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
        const lc = self.live_ir orelse return null;
        const vm = self.vm orelse return null;
        if (atom_id >= lc.atoms.len) return null;
        const plan = lc.atoms[atom_id];
        if (plan.entry == general_ir.invalid_pc or plan.is_value) return null;
        const vr = if (plan.is_enabled)
            vm.exec_enabled(
                &lc.model,
                plan.entry,
                self.env,
                cur,
                self.n,
                plan.changed_vars[0..plan.changed_len],
                plan.enabled_plain,
            )
        else
            vm.eval_bool(&lc.model, plan.entry, self.env, cur, nxt);
        const res = vr catch return error.OutOfMemory;
        if (res == .ok) {
            self.env.pool.reset_scratch();
            return res.ok;
        }
        self.env.pool.err_msg.clearRetainingCapacity();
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
        assert(self.env.frozen);
        if (err == error.OutOfMemory) return error.OutOfMemory;
        self.err_text.clearRetainingCapacity();
        self.err_text.appendSlice(self.gpa, self.env.error_text()) catch return error.OutOfMemory;
        self.env.reset_scratch();
        return error.EvalFailed;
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
        const s = env.mod_syms.items[env.root_module].get(i.name) orelse return;
        if (s.kind != .def) return;
        const b = env.store.defs.items[s.id].body;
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
        assert(n != invalid and env.frozen);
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
        assert(q.body != invalid and env.frozen);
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
    extra_row: []const ValueId,
    n: u32,
    err_text: *std.ArrayList(u8),
    gpa: Allocator,
    live_ir: ?*const general_ir.LiveCompiled = null,
    vm: ?*general_ir.VmExec = null,
    packed_graph: ?*const general_bfs.PackedGraph = null,
    atom_bits: []const []const u64 = &.{},
    graph: ?*const types.CsrGraph = null,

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
        assert(pg.active() and atom_id < self.atoms.len);
        if (self.live_ir) |lc| {
            if (self.vm) |vm| {
                if (atom_id < lc.atoms.len) {
                    const plan = lc.atoms[atom_id];
                    if (plan.entry != general_ir.invalid_pc and !plan.is_enabled) {
                        var s_buf: [packed_row.max_flat_slots]packed_row.LeafId = undefined;
                        var pctx: general_ir.PackedExecCtx = .{
                            .schema = &pg.schema,
                            .leaves = &pg.leaves,
                            .cur_slots = pg.read_row(state_id, &s_buf),
                            .live_jit = if (lc.packed_jit.buf.code_ptr != null)
                                &lc.packed_jit
                            else
                                null,
                        };
                        const res = vm.eval_bool_packed(
                            &lc.model,
                            plan.entry,
                            self.env,
                            &pctx,
                        ) catch return error.OutOfMemory;
                        if (res == .ok) {
                            self.env.pool.reset_scratch();
                            return res.ok;
                        }
                        self.env.pool.err_msg.clearRetainingCapacity();
                        self.env.pool.reset_scratch();
                    }
                }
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
        if (self.live_ir) |lc| {
            if (self.vm) |vm| {
                if (atom_id < lc.atoms.len) {
                    const plan = lc.atoms[atom_id];
                    if (plan.entry != general_ir.invalid_pc) {
                        const vr = if (plan.is_enabled)
                            vm.exec_enabled(
                                &lc.model,
                                plan.entry,
                                self.env,
                                r,
                                self.n,
                                plan.changed_vars[0..plan.changed_len],
                                plan.enabled_plain,
                            )
                        else
                            vm.eval_bool(&lc.model, plan.entry, self.env, r, null);
                        const res = vr catch return error.OutOfMemory;
                        if (res == .ok) {
                            if (reset_after) self.env.reset_scratch();
                            return res.ok;
                        }
                        self.env.pool.err_msg.clearRetainingCapacity();
                    }
                }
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
        if (err == error.OutOfMemory) return error.OutOfMemory;
        self.err_text.clearRetainingCapacity();
        self.err_text.appendSlice(self.gpa, self.env.error_text()) catch {
            return error.OutOfMemory;
        };
        self.env.reset_scratch();
        return error.EvalFailed;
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
        const ev: liveness.SafetyEval = .{
            .ctx = &actx,
            .eval_atom_fn = SafetyAtomCtx.eval_atom,
        };
        if (self.low.safety_mon) |*mon| {
            const hit = mon.on_init(state_id, ev) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                return .{ .eval_error = try format_live_init_err(self.run.gpa, err_text.items) };
            };
            if (hit) |h| {
                if (self.pending_hit == null) {
                    self.defer_hit(h, state_id);
                } else {
                    var hm = h;
                    hm.deinit(self.run.gpa);
                }
            }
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
        const ev: liveness.SafetyEval = .{
            .ctx = &actx,
            .eval_atom_fn = SafetyAtomCtx.eval_atom,
        };
        const hit = self.low.safety_mon.?.on_step(src_id, dst_id, act, ev) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            const msg = try std.fmt.allocPrint(
                self.run.gpa,
                "Evaluating a temporal property failed:\n{s}",
                .{err_text.items},
            );
            return .{ .eval_error = msg };
        };
        if (hit) |h| {
            if (self.pending_hit == null) {
                self.defer_hit(h, dst_id);
            } else {
                var hm = h;
                hm.deinit(self.run.gpa);
            }
        }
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
        .extra_row = &.{},
        .n = n,
        .err_text = &err_text,
        .gpa = run.gpa,
        .live_ir = &low.live_ir,
        .vm = &vm,
        .packed_graph = packed_graph,
        .atom_bits = atom_bits,
        .graph = graph,
    };
    const ev: liveness.SafetyEval = .{ .ctx = &actx, .eval_atom_fn = SafetyAtomCtx.eval_atom };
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
        const cur: []const ValueId = if (packed_graph) |pg|
            pg.materialize_state(&run.env.pool, st, &cur_buf) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                return set_failure(run.gpa, r, .runtime_error, "{s}", .{run.env.error_text()});
            }
        else
            rows[@as(usize, st) * n ..][0..n];
        const prev: ?[]const ValueId = if (run.opts.diff_trace and i > 0)
            (if (packed_graph) |pg|
                pg.materialize_state(&run.env.pool, hit.states[i - 1], &prev_buf) catch |err| {
                    if (err == error.OutOfMemory) return error.OutOfMemory;
                    return set_failure(run.gpa, r, .runtime_error, "{s}", .{run.env.error_text()});
                }
            else
                rows[@as(usize, hit.states[i - 1]) * n ..][0..n])
        else
            null;
        const nxt: ?[]const ValueId = if (i + 1 < hit.states.len)
            (if (packed_graph) |pg|
                pg.materialize_state(&run.env.pool, hit.states[i + 1], &nxt_buf) catch |err| {
                    if (err == error.OutOfMemory) return error.OutOfMemory;
                    return set_failure(run.gpa, r, .runtime_error, "{s}", .{run.env.error_text()});
                }
            else
                rows[@as(usize, hit.states[i + 1]) * n ..][0..n])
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
    var s_buf: [packed_row.max_flat_slots]packed_row.LeafId = undefined;
    const ljit = if (job.live_ir.packed_jit.buf.code_ptr != null) &job.live_ir.packed_jit else null;
    if (!plan.is_enabled) {
        var pctx: general_ir.PackedExecCtx = .{
            .schema = &pg.schema,
            .leaves = &pg.leaves,
            .cur_slots = pg.read_row(s, &s_buf),
            .live_jit = ljit,
        };
        const res = vm.eval_bool_packed(&job.live_ir.model, plan.entry, w_env, &pctx) catch
            return null;
        if (res == .ok) return res.ok;
        w_env.pool.err_msg.clearRetainingCapacity();
        return null;
    }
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
    if (job.packed_graph) |pg| {
        if (eval_live_atom_packed(job, pg, w_env, vm, wbuf, plan, s)) |ok| return ok;
        var mat_buf: [packed_row.max_vars]ValueId = undefined;
        const row = pg.materialize_state(&w_env.pool, s, &mat_buf) catch return null;
        const vr = if (plan.is_enabled)
            vm.exec_enabled(
                &job.live_ir.model,
                plan.entry,
                w_env,
                row,
                job.n_vars,
                plan.changed_vars[0..plan.changed_len],
                plan.enabled_plain,
            )
        else
            vm.eval_bool(&job.live_ir.model, plan.entry, w_env, row, null);
        const res = vr catch return null;
        return if (res == .ok) res.ok else null;
    }
    const row = job.rows[@as(usize, s) * job.n_vars ..][0..job.n_vars];
    const vr = if (plan.is_enabled)
        vm.exec_enabled(
            &job.live_ir.model,
            plan.entry,
            w_env,
            row,
            job.n_vars,
            plan.changed_vars[0..plan.changed_len],
            plan.enabled_plain,
        )
    else
        vm.eval_bool(&job.live_ir.model, plan.entry, w_env, row, null);
    const res = vr catch return null;
    return if (res == .ok) res.ok else null;
}

fn eval_live_atom_range(
    job: *LiveAtomJob,
    w_env: *eval.ModelEnv,
    vm: *general_ir.VmExec,
    wbuf: *packed_row.WorkerLeafBuf,
    w_start: u32,
    w_end: u32,
) void {
    assert(w_start <= w_end and w_end <= job.words);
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
    assert(job.n_threads >= 1 and job.n_threads <= 16);
    assert(job.words > 0 and job.eligible.len > 0);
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
    assert(total > 1 and job.live.state_count == job.graph.state_count);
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
    assert(r.status == .ok and low.norm.groups.items.len > 1);
    assert(run.opts.workers > 1 and !run.env.is_worker);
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
    if (graph.state_count >= 512) {
        try low.live_ir.ensure_jit(run.gpa, &run.env.pool, null);
    }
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
            (if (ctx.packed_graph) |pg|
                try pg.materialize_state(&run.env.pool, cx.states[i - 1], &prev_buf)
            else
                ctx.row(cx.states[i - 1]))
        else
            null;
        const next_state: ?u32 = if (i + 1 < len)
            cx.states[i + 1]
        else if (cx.loop_to >= 0) cx.states[@intCast(cx.loop_to)] else null;
        const nxt: ?[]const ValueId = if (next_state) |t|
            (if (ctx.packed_graph) |pg|
                try pg.materialize_state(&run.env.pool, t, &nxt_buf)
            else
                ctx.row(t))
        else
            null;
        const cur: []const ValueId = if (ctx.packed_graph) |pg|
            try pg.materialize_state(&run.env.pool, s, &cur_buf)
        else
            ctx.row(s);
        try write_state(gpa, run.env, out, i + 1, act, cur, nxt, prev);
        if (ctx.packed_graph != null) run.env.reset_scratch();
    }
    if (cx.loop_to >= 0) {
        try out.print(gpa, "\nBack to state {d}: ", .{cx.loop_to + 1});
        try write_label(gpa, run.env, out, cx.loop_action);
        try out.appendSlice(gpa, "\n\n");
    } else {
        try out.print(gpa, "\nState {d}: Stuttering\n", .{len + 1});
    }
}

fn write_label(
    gpa: Allocator,
    env: *eval.ModelEnv,
    out: *std.ArrayList(u8),
    act: i32,
) eval.Error!void {
    assert(act < 0 or @as(usize, @intCast(act)) < env.actions.items.len);
    assert(out.items.len < std.math.maxInt(u32));
    if (act < 0) return out.appendSlice(gpa, "<Initial predicate>");
    const a = env.actions.items[@intCast(act)];
    try out.print(gpa, "<{s}{s} ", .{ env.name_text(a.name), env.action_params(a) });
    try env.loc_text(a.node, out);
    try out.append(gpa, '>');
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
    if (num > 1) try out.append(gpa, '\n');
    try out.print(gpa, "State {d}: ", .{num});
    try write_label(gpa, env, out, act);
    try out.append(gpa, '\n');
    if (env.alias) |al| {
        const mark = out.items.len;
        if (write_alias(gpa, env, out, al, r, nxt)) {
            return;
        } else |err| if (err == error.OutOfMemory) return error.OutOfMemory;
        out.shrinkRetainingCapacity(mark);
    }
    if (prev) |pr| return write_diff_vars(gpa, env, out, r, pr);
    for (env.vars.items, 0..) |v, k| {
        if (r.len > 1) try out.appendSlice(gpa, "/\\ ");
        try out.print(gpa, "{s} = ", .{env.name_text(v)});
        try env.pool.format_value(r[k], out);
        try out.append(gpa, '\n');
    }
}

fn write_diff_vars(
    gpa: Allocator,
    env: *eval.ModelEnv,
    out: *std.ArrayList(u8),
    r: []const ValueId,
    pr: []const ValueId,
) eval.Error!void {
    assert(r.len == pr.len);
    assert(r.len == env.var_count());
    var changed: usize = 0;
    for (r, pr) |rv, pv| {
        const same = rv == pv or (env.pool.value_eq(rv, pv) catch false);
        if (!same) changed += 1;
    }
    if (changed == 0) return out.appendSlice(gpa, "(unchanged)\n");
    for (env.vars.items, 0..) |v, k| {
        const same = r[k] == pr[k] or (env.pool.value_eq(r[k], pr[k]) catch false);
        if (same) continue;
        if (changed > 1) try out.appendSlice(gpa, "/\\ ");
        try out.print(gpa, "{s} = ", .{env.name_text(v)});
        try env.pool.format_value(r[k], out);
        try out.append(gpa, '\n');
    }
}

fn write_alias(
    gpa: Allocator,
    env: *eval.ModelEnv,
    out: *std.ArrayList(u8),
    al: eval.Pred,
    r: []const ValueId,
    nxt: ?[]const ValueId,
) eval.Error!void {
    assert(al.node != invalid);
    assert(r.len == env.var_count());
    const rec = try env.eval_value(al, r, nxt orelse r);
    const p = &env.pool;
    if (p.tag(rec) != .record) return p.fail_value("The ALIAS is not a record: ", rec, "");
    var k: u32 = 0;
    while (k < p.fcn_len(rec)) : (k += 1) {
        if (p.fcn_len(rec) > 1) try out.appendSlice(gpa, "/\\ ");
        try out.print(gpa, "{s} = ", .{env.name_text(p.kid(rec, k))});
        try p.format_value(p.fcn_val_at(rec, k), out);
        try out.append(gpa, '\n');
    }
}

// ==================================================================== tests

const testing = std.testing;
const models = "../formal-verification/models/";
const adversarial = "../formal-verification/bench/adversarial/";

fn require_file(path: []const u8) !void {
    assert(path.len > 0);
    assert(std.mem.endsWith(u8, path, ".tla"));
    std.Io.Dir.cwd().access(testing.io, path, .{}) catch return error.SkipZigTest;
}

fn check_path(path: []const u8, opts: types.CheckOptions) types.CheckResult {
    assert(std.mem.endsWith(u8, path, ".tla"));
    assert(opts.workers >= 1);
    return check_file(testing.allocator, testing.io, path, null, opts);
}

fn expect_counts(r: *const types.CheckResult, generated: u64, distinct: u64, depth: u32) !void {
    assert(generated >= distinct);
    assert(r.distinct <= r.generated or r.status != .ok);
    if (r.message) |m| if (r.status == .runtime_error) std.debug.print("message: {s}\n", .{m});
    try testing.expectEqual(generated, r.generated);
    try testing.expectEqual(distinct, r.distinct);
    try testing.expectEqual(depth, r.depth);
}

test "pipeline: Store.tla violates NoLostUpdates (13 / 12 / depth 5, exit 12)" {
    try require_file(models ++ "Store/Store.tla");
    var r = check_path(models ++ "Store/Store.tla", .{});
    defer r.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, r.status);
    try testing.expectEqual(@as(u8, 12), r.status.exit_code());
    try testing.expectEqualStrings("NoLostUpdates", r.violated_name.?);
    try expect_counts(&r, 13, 12, 5);
    try testing.expect(std.mem.startsWith(u8, r.trace_text.?, "State 1: <Initial predicate>\n"));
}

test "pipeline: Queue.tla passes (87,361 / 44,044 / depth 15)" {
    try require_file(models ++ "Queue/Queue.tla");
    var r = check_path(models ++ "Queue/Queue.tla", .{});
    defer r.deinit(testing.allocator);
    try expect_counts(&r, 87_361, 44_044, 15);
    try testing.expectEqual(types.CheckStatus.ok, r.status);
}

test "pipeline: Pipeline36.tla passes safety and liveness (18,605 / 4,209 / depth 28)" {
    try require_file(models ++ "Pipeline36/Pipeline36.tla");
    var r = check_path(models ++ "Pipeline36/Pipeline36.tla", .{});
    defer r.deinit(testing.allocator);
    try expect_counts(&r, 18_605, 4_209, 28);
    try testing.expectEqual(types.CheckStatus.ok, r.status);
    try testing.expectEqual(@as(?i64, null), r.loop_to);
}

test "pipeline: AdvLivenessFairness stalls without WF(Retry) (exit 13, stuttering)" {
    try require_file(adversarial ++ "AdvLivenessFairness.tla");
    var r = check_path(adversarial ++ "AdvLivenessFairness.tla", .{});
    defer r.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.property, r.status);
    try testing.expectEqual(@as(u8, 13), r.status.exit_code());
    try expect_counts(&r, 7, 4, 4);
    try testing.expectEqualStrings("EventuallyDone", r.violated_name.?);
    try testing.expectEqual(@as(?i64, -1), r.loop_to);
    const trace = r.trace_text.?;
    try testing.expect(std.mem.startsWith(u8, trace, "State 1: <Initial predicate>\n"));
    try testing.expect(std.mem.endsWith(u8, trace, ": Stuttering\n"));
}

test "pipeline: AdvPackedLiveFairness holds under SF(To2) (8 / 5 / depth 4)" {
    try require_file(adversarial ++ "AdvPackedLiveFairness.tla");
    var r = check_path(adversarial ++ "AdvPackedLiveFairness.tla", .{});
    defer r.deinit(testing.allocator);
    try expect_counts(&r, 8, 5, 4);
    try testing.expectEqual(types.CheckStatus.ok, r.status);
}

const fairness_spec_head =
    \\---- MODULE M ----
    \\EXTENDS Naturals
    \\VARIABLES gate, done
    \\vars == <<gate, done>>
    \\Init == gate = 0 /\ done = FALSE
    \\Toggle == ~done /\ gate' = 1 - gate /\ UNCHANGED done
    \\Win    == ~done /\ gate = 1 /\ done' = TRUE /\ UNCHANGED gate
    \\Stutter == done /\ UNCHANGED vars
    \\Next == Toggle \/ Win \/ Stutter
    \\TypeOK == gate \in {0, 1} /\ done \in BOOLEAN
    \\EventuallyDone == <>done
    \\
;
const fairness_cfg = "SPECIFICATION Spec\nINVARIANT TypeOK\nPROPERTY EventuallyDone\n";

fn check_text(tla: []const u8, cfg: ?[]const u8, opts: types.CheckOptions) types.CheckResult {
    assert(tla.len > 0);
    assert(opts.workers >= 1);
    return check_buffers(testing.allocator, testing.io, tla, cfg, opts);
}

test "pipeline: SfIntermittentPass (diff-fuzz) passes under SF_vars(Win)" {
    const tla = fairness_spec_head ++
        "Spec == Init /\\ [][Next]_vars /\\ WF_vars(Toggle) /\\ SF_vars(Win)\n====\n";
    var r = check_text(tla, fairness_cfg, .{});
    defer r.deinit(testing.allocator);
    try expect_counts(&r, 5, 3, 3);
    try testing.expectEqual(types.CheckStatus.ok, r.status);
}

test "pipeline: WfIntermittentLasso (diff-fuzz) fails with a lasso back to state 1" {
    const tla = fairness_spec_head ++
        "Spec == Init /\\ [][Next]_vars /\\ WF_vars(Toggle) /\\ WF_vars(Win)\n====\n";
    var r = check_text(tla, fairness_cfg, .{});
    defer r.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.property, r.status);
    try testing.expectEqual(@as(u8, 13), r.status.exit_code());
    try expect_counts(&r, 5, 3, 3);
    try testing.expect(r.loop_to.? >= 0);
    const trace = r.trace_text.?;
    try testing.expect(std.mem.indexOf(u8, trace, "\nBack to state ") != null);
    try testing.expect(std.mem.indexOf(u8, trace, "done = TRUE") == null);
}

test "pipeline: setup failures map to TLC exit codes 150 and 151" {
    var missing = check_path("does/not/exist/Nope.tla", .{});
    defer missing.deinit(testing.allocator);
    try testing.expectEqual(@as(u8, 150), missing.status.exit_code());
    const tla = "---- MODULE M ----\nVARIABLE x\nInit == x = 0\nNext == x' = x\n====\n";
    var no_cfg = check_text(tla, null, .{});
    defer no_cfg.deinit(testing.allocator);
    try testing.expectEqual(@as(u8, 151), no_cfg.status.exit_code());
    var bad_cfg = check_text(tla, "INIT Init\nNEXT\n", .{});
    defer bad_cfg.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.config_error, bad_cfg.status);
    var no_init = check_text(tla, "INVARIANT Init\n", .{});
    defer no_init.deinit(testing.allocator);
    try testing.expectEqual(@as(u8, 151), no_init.status.exit_code());
    var bad_tla = check_text("---- MODULE M ----\nInit == (\n====\n", "INIT Init\n", .{});
    defer bad_tla.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.parse_error, bad_tla.status);
    var ok = check_text(tla, "INIT Init\nNEXT Next\n", .{ .tier_mode = .force_general });
    defer ok.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, ok.status);
    try expect_counts(&ok, 2, 1, 1);
}

test "pipeline: tier modes agree on Store (compare) and force_bitpack fails loudly or matches" {
    const path = models ++ "Store/Store.tla";
    try require_file(path);
    const gpa = testing.allocator;
    var cmp = check_file_outcome(gpa, testing.io, path, null, .{ .tier_mode = .compare_tiers });
    defer cmp.result.deinit(gpa);
    try testing.expect(!cmp.tier_mismatch);
    try testing.expectEqual(types.CheckStatus.invariant, cmp.result.status);
    try expect_counts(&cmp.result, 13, 12, 5);
    var forced = check_path(path, .{ .tier_mode = .force_bitpack });
    defer forced.deinit(gpa);
    // The bitpack tier reports successes only; a violating model is declined.
    try testing.expectEqual(types.CheckStatus.runtime_error, forced.status);
    try testing.expect(std.mem.indexOf(u8, forced.message.?, "bitpack") != null);
}

test "pipeline: invariant evaluation errors exit 76 (TLC EC 2111), 75 outside the model" {
    const tla =
        \\---- MODULE M ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = x + 1
        \\Inv == x < 1 \/ 1 \div 0 = 0
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCONSTRAINT Small\n";
    const with_constraint = tla[0 .. tla.len - "====".len] ++ "Small == x < 1\n====";
    var nested = check_text(with_constraint, cfg, .{});
    defer nested.deinit(testing.allocator);
    try testing.expectEqual(@as(u8, 75), nested.exit_code());
    try testing.expect(nested.eval_nested);
    try require_file(adversarial ++ "AdvExceptOutOfDomain.tla");
    var except = check_path(adversarial ++ "AdvExceptOutOfDomain.tla", .{});
    defer except.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.runtime_error, except.status);
    try testing.expectEqual(@as(u8, 76), except.exit_code());
    const head = "Evaluating invariant Inv failed.\n";
    try testing.expect(std.mem.startsWith(u8, except.message.?, head));
    try expect_counts(&except, 3, 3, 3);
    try testing.expectEqual(@as(u64, 0), except.queue);
    var subset = check_path(adversarial ++ "AdvSubsetIdentity.tla", .{});
    defer subset.deinit(testing.allocator);
    try testing.expectEqual(@as(u8, 76), subset.exit_code());
}

test "pipeline: membership in a filtered set checks the base set first (exit 76)" {
    try require_file(adversarial ++ "AdvFilterMembership.tla");
    var r = check_path(adversarial ++ "AdvFilterMembership.tla", .{});
    defer r.deinit(testing.allocator);
    try testing.expectEqual(@as(u8, 76), r.exit_code());
    try testing.expect(std.mem.indexOf(u8, r.message.?, "\"wrong\"") != null);
    try testing.expect(std.mem.indexOf(u8, r.message.?, "integer interval 1..1") != null);
    try expect_counts(&r, 2, 2, 2);
}

test "pipeline: ENABLED of an action is a state-level invariant (EnabledActionProp)" {
    const tla =
        \\---- MODULE EnabledActionProp ----
        \\EXTENDS Naturals
        \\VARIABLES x, locked, tick
        \\vars == <<x, locked, tick>>
        \\Init == x = 0 /\ locked = FALSE /\ tick = 0
        \\Inc == ~locked /\ x < 3 /\ x' = x + 1 /\ UNCHANGED <<locked, tick>>
        \\Lock == ~locked /\ x = 3 /\ locked' = TRUE /\ UNCHANGED <<x, tick>>
        \\IdleTick == locked /\ tick' = 1 - tick /\ UNCHANGED <<x, locked>>
        \\Next == Inc \/ Lock \/ IdleTick
        \\Spec == Init /\ [][Next]_vars /\ WF_vars(Inc) /\ WF_vars(Lock) /\ WF_vars(IdleTick)
        \\EnabledSound == (x < 3 /\ ~locked) <=> ENABLED Inc
        \\MonotonicX == [][x' >= x]_vars
        \\EventuallyStableLocked == <>[](locked /\ x = 3)
        \\AlwaysEventuallyTickOne == []<>(tick = 1)
        \\====
    ;
    const cfg = "SPECIFICATION Spec\nINVARIANT EnabledSound\nPROPERTY MonotonicX\n" ++
        "PROPERTY EventuallyStableLocked\nPROPERTY AlwaysEventuallyTickOne\n";
    inline for (.{ types.TierMode.auto, types.TierMode.force_general }) |mode| {
        var r = check_text(tla, cfg, .{ .tier_mode = mode });
        defer r.deinit(testing.allocator);
        try testing.expectEqual(types.CheckStatus.ok, r.status);
        try expect_counts(&r, 7, 6, 6);
    }
}

test "pipeline: redefining an operator imported by EXTENDS is a semantic error (exit 150)" {
    const head = "---- MODULE M ----\n";
    const body = "EmptyBag == SetToBag({})\nVARIABLE x\nInit == x = EmptyBag\n" ++
        "Next == UNCHANGED x\n====\n";
    const cfg = "INIT Init\nNEXT Next\n";
    var bad = check_text(head ++ "EXTENDS Naturals, Bags\n" ++ body, cfg, .{});
    defer bad.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.parse_error, bad.status);
    try testing.expectEqual(@as(u8, 150), bad.exit_code());
    try testing.expect(std.mem.indexOf(u8, bad.message.?, "symbol 'EmptyBag'") != null);
    // Without Bags the name is free (SetToBag is still a builtin here).
    const own = "EmptyBag == [e \\in {} |-> 1]\nVARIABLE x\nInit == x = EmptyBag\n" ++
        "Next == UNCHANGED x\n====\n";
    var ok = check_text(head ++ "EXTENDS Naturals\n" ++ own, cfg, .{});
    defer ok.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, ok.status);
}

test "pipeline: Json's ToJson, ToJsonArray and ToJsonObject match TLC's output" {
    const tla =
        \\---- MODULE M ----
        \\EXTENDS Naturals, Sequences, Json
        \\VARIABLE x
        \\Init == x = 0
        \\Next == UNCHANGED x
        \\Inv == /\ ToJson([a |-> 1, b |-> "x"]) = "{\"a\":1,\"b\":\"x\"}"
        \\       /\ ToJson(<<1, "q\"\\">>) = "[1,\"q\\\"\\\\\"]"
        \\       /\ ToJson({3, 1, 2}) = "[1,2,3]" /\ ToJson(<<>>) = "[]"
        \\       /\ ToJson([i \in {2, 3} |-> i = 2]) = "{\"2\":true,\"3\":false}"
        \\       /\ ToJsonArray(2..4) = "[2,3,4]" /\ ToJsonArray({}) = "[]"
        \\       /\ ToJsonObject(<<1, "x">>) = "{\"0\":1,\"1\":\"x\"}"
        \\       /\ ToJsonObject([a |-> <<{}>>]) = "{\"a\":[[]]}"
        \\Bad == ToJsonObject({1})
        \\====
    ;
    var ok = check_text(tla, "INIT Init\nNEXT Next\nINVARIANT Inv\n", .{});
    defer ok.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, ok.status);
    var bad = check_text(tla, "INIT Init\nNEXT Next\nINVARIANT Bad\n", .{});
    defer bad.deinit(testing.allocator);
    try testing.expectEqual(@as(u8, 76), bad.exit_code());
    const why = "unsupported value type tlc2.value.impl.SetEnumValue";
    try testing.expect(std.mem.indexOf(u8, bad.message.?, why) != null);
}

test "pipeline: setup failures keep the evaluator's error text" {
    const tla = "---- MODULE M ----\nCONSTANT N\nVARIABLE x\nInit == x = N\nNext == x' = x\n====\n";
    var r = check_text(tla, "INIT Init\nNEXT Next\n", .{});
    defer r.deinit(testing.allocator);
    try testing.expect(r.status == .config_error or r.status == .runtime_error);
    try testing.expect(std.mem.indexOf(u8, r.message.?, "ModelEnv setup failed") == null);
    try testing.expect(std.mem.indexOf(u8, r.message.?, "N") != null);
}

test "pipeline: auto runs Pipeline36 on the bitpack tier with packed liveness" {
    const spec = "Spec == Init /\\ [][Next]_vars /\\ WF_vars(Toggle) /\\ WF_vars(Win)\n====\n";
    var lasso = check_text(fairness_spec_head ++ spec, fairness_cfg, .{});
    defer lasso.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.property, lasso.status);
    try testing.expect(lasso.used_bitpack);
    try testing.expect(std.mem.indexOf(u8, lasso.trace_text.?, "\nBack to state ") != null);
    try require_file(models ++ "Pipeline36/Pipeline36.tla");
    var r = check_path(models ++ "Pipeline36/Pipeline36.tla", .{ .tier_mode = .auto });
    defer r.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r.status);
    try expect_counts(&r, 18_605, 4_209, 28);
    try testing.expect(r.used_bitpack);
}

test "pipeline: a function over lo..hi (lo /= 1) is in [lo..hi -> S] on the general tier" {
    const tla =
        \\---- MODULE M ----
        \\EXTENDS Naturals
        \\VARIABLE f
        \\Init == f = [i \in 0..4 |-> 5]
        \\Next == UNCHANGED f
        \\Inv == /\ f \in [0..4 -> 0..5] /\ f \notin [1..5 -> 0..5] /\ f \notin [0..4 -> 0..4]
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    var r = check_text(tla, cfg, .{ .tier_mode = .force_general });
    defer r.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r.status);
    try expect_counts(&r, 2, 1, 1);
}

test "pipeline: depth is 1 when CONSTRAINT drops all initial states and 0 when Init is empty" {
    const tla =
        \\---- MODULE M ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\EmptyInit == x \in {}
        \\Next == x' = x
        \\Cons == x > 0
        \\Inv == x > 0
        \\====
    ;
    var ok = check_text(tla, "INIT Init\nNEXT Next\nCONSTRAINT Cons\n", .{
        .check_deadlock = false,
        .tier_mode = .compare_tiers,
    });
    defer ok.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, ok.status);
    try expect_counts(&ok, 1, 0, 1);
    var bad = check_text(tla, "INIT Init\nNEXT Next\nCONSTRAINT Cons\nINVARIANT Inv\n", .{
        .check_deadlock = false,
        .tier_mode = .compare_tiers,
    });
    defer bad.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, bad.status);
    try expect_counts(&bad, 1, 0, 1);
    var empty = check_text(tla, "INIT EmptyInit\nNEXT Next\n", .{
        .check_deadlock = false,
        .tier_mode = .compare_tiers,
    });
    defer empty.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, empty.status);
    try expect_counts(&empty, 0, 0, 0);
}

test "pipeline: a model without variables only checks its assumptions (TLC: 0 states)" {
    const head = "---- MODULE M ----\nEXTENDS Naturals, TLC\n";
    var ok = check_text(head ++ "ASSUME 1 + 1 = 2\n====\n", "\n", .{});
    defer ok.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, ok.status);
    try testing.expectEqual(@as(u8, 0), ok.exit_code());
    try expect_counts(&ok, 0, 0, 0);
    var bad = check_text(head ++ "ASSUME 1 + 1 = 3\n====\n", "\n", .{});
    defer bad.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.assumption, bad.status);
    try testing.expectEqual(@as(u8, 10), bad.exit_code());
    try testing.expect(std.mem.startsWith(u8, bad.message.?, "Assumption line 3, col 8"));
    var errored = check_text(head ++ "ASSUME 1 \\div 0 = 1\n====\n", "\n", .{});
    defer errored.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.assumption, errored.status);
    try testing.expectEqual(@as(u8, 10), errored.exit_code());
    // With a variable (or NEXT, invariants, properties) INIT or SPECIFICATION is required.
    var vars = check_text(head ++ "VARIABLE x\nASSUME TRUE\n====\n", "\n", .{});
    defer vars.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.config_error, vars.status);
    try testing.expectEqual(@as(u8, 151), vars.exit_code());
    const want = "The configuration file did not specify the initial state predicate.";
    try testing.expectEqualStrings(want, vars.message.?);
    var inv = check_text(head ++ "Inv == TRUE\n====\n", "INVARIANT Inv\n", .{});
    defer inv.deinit(testing.allocator);
    try testing.expectEqual(@as(u8, 151), inv.exit_code());
}

test "pipeline: TLCGet(\"config\").deadlock follows CHECK_DEADLOCK (invariant and ASSUME)" {
    const tla =
        \\---- MODULE M ----
        \\EXTENDS TLC
        \\VARIABLE x
        \\Init == x = 0
        \\Next == UNCHANGED x
        \\NoDeadlockCheck == TLCGet("config").deadlock = FALSE
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT NoDeadlockCheck\n";
    inline for (.{ types.TierMode.auto, types.TierMode.force_general }) |mode| {
        var off = check_text(tla, cfg ++ "CHECK_DEADLOCK FALSE\n", .{ .tier_mode = mode });
        defer off.deinit(testing.allocator);
        try testing.expectEqual(types.CheckStatus.ok, off.status);
        try expect_counts(&off, 2, 1, 1);
        var on = check_text(tla, cfg, .{ .tier_mode = mode });
        defer on.deinit(testing.allocator);
        try testing.expectEqual(types.CheckStatus.invariant, on.status);
    }
    const assume = "---- MODULE M ----\nEXTENDS TLC\n" ++
        "ASSUME TLCGet(\"config\").deadlock = FALSE /\\ TLCGet(\"config\").worker = 1\n====\n";
    var a_off = check_text(assume, "CHECK_DEADLOCK FALSE\n", .{});
    defer a_off.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, a_off.status);
    var a_on = check_text(assume, "\n", .{});
    defer a_on.deinit(testing.allocator);
    try testing.expectEqual(@as(u8, 10), a_on.exit_code());
}

const quant_spec =
    \\---- MODULE Q ----
    \\EXTENDS Naturals
    \\VARIABLE pc
    \\vars == pc
    \\Procs == {1, 2}
    \\N == 2
    \\Init == pc = [p \in Procs |-> 0]
    \\Step(p) == pc[p] = 0 /\ pc' = [pc EXCEPT ![p] = 1]
    \\Fin == (\A p \in Procs : pc[p] = 1) /\ UNCHANGED vars
    \\Next == (\E p \in Procs : Step(p)) \/ Fin
    \\Done(p) == pc[p] = 1
    \\Spec == Init /\ [][Next]_vars /\ \A p \in Procs : WF_vars(Step(p))
    \\NoFair == Init /\ [][Next]_vars
    \\Live(p) == <>Done(p)
    \\Ev(F) == <>F
    \\AllDone == \A p \in Procs : <>Done(p)
    \\SomeDone == \E p \in Procs : <>Done(p)
    \\EmptyAll == (\A p \in {} : <>FALSE) => <>Done(1)
    \\EmptyEx == \E p \in {} : <>Done(p)
    \\Pairs == \A <<a, b>> \in {<<1, 2>>, <<2, 1>>} : <>(Done(a) /\ Done(b))
    \\Multi == \A a \in Procs, b \in Procs : <>(Done(a) /\ Done(b))
    \\BadTuple == \A <<a, b>> \in {<<1, 2, 3>>} : <>Done(a)
    \\IfProp == IF N = 2 THEN \A p \in Procs : Live(p) ELSE <>FALSE
    \\CaseProp == CASE N = 1 -> <>FALSE [] N = 2 -> Live(1) /\ Live(2)
    \\CaseOther == CASE N = 1 -> <>FALSE [] OTHER -> <>Done(1)
    \\LetProp == FALSE \/ (LET Q(p) == <>Done(p) IN \A p \in Procs : Q(p))
    \\LetBare == LET Q == <>Done(1) IN Q
    \\LetOr == LET Q == <>Done(1) IN FALSE \/ Q
    \\Wrap(F) == F
    \\WrapOr(F) == FALSE \/ F
    \\WrapProp == Wrap(<>Done(2))
    \\WrapOrProp == WrapOr(<>Done(2))
    \\ParamProp == Ev(Done(1)) /\ []Ev(Done(2))
    \\====
;

/// Checks `quant_spec` under `spec` with `props` on both tiers and expects `status`, with the
/// counts TLC v1.8.0 reports (6 / 4 / depth 3).
fn expect_quant(spec: []const u8, props: []const u8, status: types.CheckStatus) !void {
    assert(spec.len > 0);
    assert(props.len > 0);
    var buf: [256]u8 = undefined;
    const cfg = try std.fmt.bufPrint(&buf, "SPECIFICATION {s}\nPROPERTY {s}\n", .{ spec, props });
    for ([_]types.TierMode{ .auto, .force_general }) |mode| {
        var r = check_text(quant_spec, cfg, .{ .tier_mode = mode });
        defer r.deinit(testing.allocator);
        if (r.status != status) {
            std.debug.print("{s} ({t}): {?s}\n", .{ props, mode, r.message });
        }
        try testing.expectEqual(status, r.status);
        if (status != .runtime_error) try expect_counts(&r, 6, 4, 3);
    }
}

test "pipeline: bounded quantifiers around temporal formulas (\\A, \\E, empty, tuples)" {
    try expect_quant("Spec", "AllDone SomeDone Pairs Multi EmptyAll", .ok);
    try expect_quant("NoFair", "AllDone", .property);
    try expect_quant("NoFair", "SomeDone", .property);
    try expect_quant("NoFair", "EmptyAll", .property);
    try expect_quant("Spec", "EmptyEx", .property);
    try expect_quant("Spec", "BadTuple", .runtime_error);
    var r = check_text(quant_spec, "SPECIFICATION Spec\nPROPERTY BadTuple\n", .{});
    defer r.deinit(testing.allocator);
    try testing.expect(std.mem.indexOf(u8, r.message.?, "tuple pattern") != null);
    try testing.expect(std.mem.indexOf(u8, r.message.?, "<<1, 2, 3>>") != null);
}

test "pipeline: IF, bare LET, temporal-arg ops pass; CASE around temporal fails like TLC" {
    try expect_quant("Spec", "IfProp LetProp LetBare LetOr WrapProp WrapOrProp ParamProp", .ok);
    try expect_quant("NoFair", "IfProp", .property);
    try expect_quant("NoFair", "LetProp", .property);
    try expect_quant("NoFair", "LetBare", .property);
    try expect_quant("NoFair", "LetOr", .property);
    try expect_quant("NoFair", "WrapProp", .property);
    try expect_quant("NoFair", "WrapOrProp", .property);
    try expect_quant("NoFair", "ParamProp", .property);
    for ([_][]const u8{ "CaseProp", "CaseOther" }) |prop| {
        try expect_quant("Spec", prop, .runtime_error);
        var buf: [96]u8 = undefined;
        const cfg = try std.fmt.bufPrint(&buf, "SPECIFICATION Spec\nPROPERTY {s}\n", .{prop});
        var r = check_text(quant_spec, cfg, .{});
        defer r.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 255), r.exit_code());
        try testing.expect(
            std.mem.indexOf(u8, r.message.?, "TLC cannot handle the temporal formula") != null,
        );
    }
}

test "pipeline: action property violation exits 13 (matching Java TLC EC 2112)" {
    const tla =
        \\---- MODULE ActProp ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x < 2 /\ x' = x + 1
        \\Prop == [][x' = x]_x
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nPROPERTY Prop\nCHECK_DEADLOCK FALSE\n";
    for ([_]types.TierMode{ .auto, .force_general }) |mode| {
        var r = check_text(tla, cfg, .{ .tier_mode = mode });
        defer r.deinit(testing.allocator);
        try testing.expectEqual(types.CheckStatus.action_property, r.status);
        try testing.expectEqual(@as(u8, 13), r.exit_code());
        try expect_counts(&r, 2, 2, 2);
    }
}

test "pipeline: ENABLED and WF under INSTANCE expression substitutions (c \\div 2, vrootBar)" {
    const gpa = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "AbsExpr.tla", .data =
        \\---- MODULE AbsExpr ----
        \\EXTENDS Naturals
        \\VARIABLE n, vroot
        \\Init == n = 0 /\ vroot = 1
        \\Inc == n < 2 /\ n' = n + 1 /\ UNCHANGED vroot
        \\Swap == n' = vroot /\ vroot' = n
        \\SelfRead == n < 2 /\ n' = n + 1 /\ n' > 0 /\ UNCHANGED vroot
        \\Spec == Init /\ [][Inc]_<<n, vroot>> /\ WF_<<n, vroot>>(Inc)
        \\EnInc == ENABLED <<Inc>>_<<n, vroot>>
        \\EnSwap == ENABLED <<Swap>>_<<n, vroot>>
        \\EnSelf == ENABLED SelfRead
        \\====
    });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "ImplExpr.tla", .data =
        \\---- MODULE ImplExpr ----
        \\EXTENDS Naturals
        \\VARIABLE c, d
        \\vrootBar == d - 1
        \\Init == c = 0 /\ d = 2
        \\Up == c < 4 /\ c' = c + 1 /\ d' = d
        \\Next == Up \/ (c = 4 /\ UNCHANGED <<c, d>>)
        \\Spec == Init /\ [][Next]_<<c, d>> /\ WF_<<c, d>>(Up)
        \\Lazy == Init /\ [][Next]_<<c, d>>
        \\M == INSTANCE AbsExpr WITH n <- c \div 2, vroot <- vrootBar
        \\Refinement == M!Spec
        \\Inv == /\ M!EnInc <=> (c \div 2 < 2)
        \\       /\ M!EnSwap <=> (c \div 2 # d - 1)
        \\       /\ M!EnSelf <=> (c \div 2 < 2)
        \\BadOut == ENABLED M!Inc
        \\====
    });
    const path = try std.fs.path.join(
        gpa,
        &.{ ".zig-cache", "tmp", &tmp.sub_path, "ImplExpr.tla" },
    );
    defer gpa.free(path);
    const cases = [_]struct { cfg: []const u8, status: types.CheckStatus }{
        .{ .cfg = "SPECIFICATION Spec\nINVARIANT Inv\nPROPERTY Refinement\n", .status = .ok },
        .{ .cfg = "SPECIFICATION Lazy\nPROPERTY Refinement\n", .status = .property },
        .{ .cfg = "SPECIFICATION Spec\nINVARIANT BadOut\n", .status = .runtime_error },
    };
    for (cases) |tc| {
        try tmp.dir.writeFile(testing.io, .{ .sub_path = "ImplExpr.cfg", .data = tc.cfg });
        for ([_]types.TierMode{ .auto, .force_general }) |mode| {
            var r = check_path(path, .{ .tier_mode = mode });
            defer r.deinit(gpa);
            try testing.expectEqual(tc.status, r.status);
            if (tc.status != .runtime_error) try expect_counts(&r, 6, 5, 5);
        }
    }
}

test "pipeline: a named INSTANCE refinement property (Refinement == M!Spec)" {
    const gpa = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "Abs.tla", .data =
        \\---- MODULE Abs ----
        \\EXTENDS Naturals
        \\VARIABLE n
        \\Init == n = 0
        \\Next == n < 3 /\ n' = n + 1
        \\Spec == Init /\ [][Next]_n /\ WF_n(Next)
        \\====
    });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "Impl.tla", .data =
        \\---- MODULE Impl ----
        \\EXTENDS Naturals
        \\VARIABLE c
        \\Init == c = 0
        \\Up == c < 3 /\ c' = c + 1
        \\Next == Up \/ (c = 3 /\ UNCHANGED c)
        \\Spec == Init /\ [][Next]_c /\ WF_c(Up)
        \\Lazy == Init /\ [][Next]_c
        \\M == INSTANCE Abs WITH n <- c
        \\Refinement == M!Spec
        \\====
    });
    const path = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path, "Impl.tla" });
    defer gpa.free(path);
    const specs = [_][]const u8{ "Spec", "Lazy" };
    const want = [_]types.CheckStatus{ .ok, .property };
    for (specs, want) |spec, status| {
        var buf: [64]u8 = undefined;
        const cfg = try std.fmt.bufPrint(&buf, "SPECIFICATION {s}\nPROPERTY Refinement\n", .{spec});
        try tmp.dir.writeFile(testing.io, .{ .sub_path = "Impl.cfg", .data = cfg });
        for ([_]types.TierMode{ .auto, .force_general }) |mode| {
            var r = check_path(path, .{ .tier_mode = mode });
            defer r.deinit(gpa);
            try testing.expectEqual(status, r.status);
            try expect_counts(&r, 5, 4, 4);
        }
    }
}

test "pipeline: nested lazy set_filter membership and SequencesExt!BoundedSeq" {
    const tla =
        \\---- MODULE NestedFilter ----
        \\EXTENDS Naturals, Sequences, SequencesExt, FiniteSets
        \\Pos == {n \in Nat : n > 0}
        \\Small == {n \in Nat : n < 5}
        \\SmallPos == {n \in Pos : n < 5}
        \\BigOrSmall == {n \in Nat : n > 10} \cup {n \in Nat : n < 3}
        \\PosNoThree == Pos \ {n \in Nat : n = 3}
        \\NestPred == {f \in [{1} -> Nat] : f \in [{1} -> Pos]}
        \\FPos == [x \in Pos |-> x + 10]
        \\ASSUME [j \in {1, 2} |-> j] \in [{1, 2} -> Pos]
        \\ASSUME ~([j \in {1, 2} |-> j - 1] \in [{1, 2} -> Pos])
        \\ASSUME {1, 2, 3} \in SUBSET Pos
        \\ASSUME ~({0, 1} \in SUBSET Pos)
        \\ASSUME [a |-> 2] \in [a : Pos]
        \\ASSUME ~([a |-> 0] \in [a : Pos])
        \\ASSUME <<2, 3>> \in Pos \X Small
        \\ASSUME ~(<<0, 3>> \in Pos \X Small)
        \\ASSUME <<1, 2, 3>> \in Seq(Pos)
        \\ASSUME ~(<<1, 0>> \in Seq(Pos))
        \\ASSUME 3 \in SmallPos /\ ~(0 \in SmallPos) /\ ~(5 \in SmallPos)
        \\ASSUME 2 \in BigOrSmall /\ 12 \in BigOrSmall /\ ~(5 \in BigOrSmall)
        \\ASSUME 2 \in PosNoThree /\ ~(3 \in PosNoThree) /\ ~(0 \in PosNoThree)
        \\ASSUME [k \in {1} |-> 2] \in NestPred /\ ~([k \in {1} |-> 0] \in NestPred)
        \\ASSUME {1, 2} \subseteq Pos /\ ~({0, 1} \subseteq Pos)
        \\ASSUME {[k \in {1} |-> 2]} \subseteq [{1} -> Pos]
        \\ASSUME FPos[5] = 15
        \\ASSUME BoundedSeq({1, 2}, 2) =
        \\  {<<>>, <<1>>, <<2>>, <<1, 1>>, <<1, 2>>, <<2, 1>>, <<2, 2>>}
        \\====
    ;
    var ok = check_text(tla, "\n", .{});
    defer ok.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, ok.status);
    try expect_counts(&ok, 0, 0, 0);
    const bad = "---- MODULE BadDom ----\nEXTENDS Naturals\n" ++
        "F == [x \\in {n \\in Nat : n > 0} |-> x + 1]\nASSUME F[0] = 1\n====\n";
    var err = check_text(bad, "\n", .{});
    defer err.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.assumption, err.status);
    try testing.expectEqual(@as(u8, 10), err.exit_code());
}

test "pipeline: bundled CommunityModules and their native overrides agree with TLC" {
    // Every ASSUME below also holds in TLC 1.8.0 with CommunityModules-deps.jar.
    const graphs =
        \\---- MODULE W7 ----
        \\EXTENDS Naturals, Sequences, TLC, Bitwise, IOUtils, SVG, Graphs, DyadicRationals, Json
        \\G == [node |-> {1, 2, 3}, edge |-> {<<1, 2>>, <<2, 3>>, <<3, 1>>}]
        \\H == [node |-> {1, 2, 3}, edge |-> {<<1, 2>>, <<2, 2>>, <<4, 1>>}]
        \\ASSUME Not(5) = 2 /\ Not(0) = 0 /\ Not(8) = 7 /\ (6 & 3) = 2 /\ (6 | 3) = 7
        \\ASSUME (6 ^^ 3) = 5 /\ shiftR(8, 2) = 2 /\ shiftR(8, 32) = 8
        \\ASSUME atoi("42") = 42 /\ atoi("-7") = -7 /\ atoi("+3") = 3
        \\ASSUME IsStronglyConnected(G) /\ ~IsStronglyConnected(H)
        \\ASSUME ~AreConnectedIn(1, 3, H) /\ AreConnectedIn(1, 2, H) /\ AreConnectedIn(3, 2, G)
        \\ASSUME ~AreConnectedIn(4, 1, H) /\ AreConnectedIn(2, 2, H)
        \\ASSUME SimplePath(H) = {<<1>>, <<2>>, <<3>>, <<1, 2>>}
        \\ASSUME Half(One) = [num |-> 1, den |-> 2] /\ Add(Half(One), Half(One)) = One
        \\ASSUME SVGElemToString(Group(<<>>, ("stroke_width" :> "2"))) = "<g stroke-width='2'></g>"
        \\ASSUME SVGElemToString(Group(<<Text(0, 1, "<<a>>", <<>>)>>, <<>>))
        \\       = "<g><text x='0' y='1'>&lt;&lt;a&gt;&gt;</text></g>"
        \\ASSUME PointOnLine([x |-> 0, y |-> 0], [x |-> 10, y |-> 5], 2) = [x |-> 5, y |-> 2]
        \\ASSUME NodeOfRingNetwork(10, 10, 5, 0, 4) = [x |-> 15, y |-> 10]
        \\ASSUME NodeOfRingNetwork(10, 10, 5, 1, 4) = [x |-> 10, y |-> 15]
        \\ASSUME ToJson([a |-> <<1, "b">>, c |-> TRUE]) = "{\"a\":[1,\"b\"],\"c\":true}"
        \\ASSUME zeroPadN(7, 3) = "007"
        \\====
    ;
    var a = check_text(graphs, "CHECK_DEADLOCK FALSE\n", .{});
    defer a.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, a.status);
    const undirected =
        \\---- MODULE U7 ----
        \\EXTENDS UndirectedGraphs, TLCExt, Randomization, FiniteSets
        \\U == [node |-> {1, 2, 3, 4}, edge |-> {{1, 2}, {3}, {2, 5}}]
        \\ASSUME ConnectedComponents(U) = {{1, 2}, {3}, {4}}
        \\ASSUME AreConnectedIn(2, 1, U) /\ ~AreConnectedIn(1, 3, U)
        \\ASSUME SimplePath(U) = {<<1>>, <<2>>, <<3>>, <<4>>, <<1, 2>>, <<2, 1>>}
        \\ASSUME ~IsStronglyConnected(U)
        \\ASSUME TLCNoOp(3) = 3 /\ TLCDefer(TRUE)
        \\ASSUME TLCGetOrDefault(42, "d") = "d"
        \\ASSUME AssertEq(1, 1)
        \\ASSUME Cardinality(RandomSubset(2, {1, 2, 3})) = 2
        \\ASSUME RandomSubset(2, {1, 2, 3}) \subseteq {1, 2, 3}
        \\ASSUME ToTrace(CounterExample) = <<>>
        \\====
    ;
    var b = check_text(undirected, "CHECK_DEADLOCK FALSE\n", .{});
    defer b.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, b.status);
    var missing = check_text("---- MODULE M ----\nEXTENDS NoSuchModule\n====\n", "\n", .{});
    defer missing.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.parse_error, missing.status);
}

test "pipeline: IOUtils, CSV and Json read and write files as TLC does" {
    if (!@import("builtin").os.tag.isDarwin() and @import("builtin").os.tag != .linux) {
        return error.SkipZigTest;
    }
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fs.path.join(testing.allocator, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer testing.allocator.free(dir);
    const spec = try std.fmt.allocPrint(testing.allocator,
        \\---- MODULE IO7 ----
        \\EXTENDS TLC, IOUtils, CSV, Json, Sequences
        \\D == "{s}"
        \\F == D \o "/w7.txt"
        \\Txt == [format |-> "TXT", charset |-> "UTF-8"]
        \\ASSUME Serialize("hello", F, [format |-> "TXT", charset |-> "UTF-8",
        \\           openOptions |-> <<"WRITE", "CREATE", "TRUNCATE_EXISTING">>]).exitValue = 0
        \\ASSUME Deserialize(F, Txt) = [exitValue |-> 0, stdout |-> "hello", stderr |-> ""]
        \\ASSUME Serialize("!", F, [format |-> "TXT", charset |-> "UTF-8",
        \\           openOptions |-> <<"APPEND">>]).exitValue = 0
        \\ASSUME Deserialize(F, Txt).stdout = "hello!"
        \\ASSUME Deserialize(D \o "/missing.txt", Txt).exitValue = 1
        \\C == D \o "/w7.csv"
        \\ASSUME CSVRecords(C) = 0
        \\ASSUME CSVWrite("%1$s#%2$s", <<"a", 3>>, C) /\ CSVWrite("x%%", <<>>, C)
        \\ASSUME CSVRecords(C) = 2
        \\ASSUME CSVRead(<<"c">>, "#", D \o "/none.csv") = <<>>
        \\J == D \o "/w7.json"
        \\ASSUME JsonSerialize(J, [a |-> <<1, 2>>, b |-> "s\n"])
        \\ASSUME JsonDeserialize(J) = [a |-> <<1, 2>>, b |-> "s\n"]
        \\ASSUME ndJsonSerialize(J, <<1, [k |-> TRUE], <<>>>>)
        \\ASSUME ndJsonDeserialize(J) = <<1, [k |-> TRUE], <<>>>>
        \\ASSUME IOExec(<<"/bin/sh", "-c", "printf hi; exit 3">>) =
        \\       [exitValue |-> 3, stdout |-> "hi", stderr |-> ""]
        \\ASSUME IOExecTemplate(<<"/bin/sh", "-c", "printf %s-%1$s">>, <<"yo">>).stdout = "yo-yo"
        \\ASSUME IOEnvExec([W7VAR |-> "v"], <<"/bin/sh", "-c", "printf $W7VAR">>).stdout = "v"
        \\ASSUME "PATH" \in DOMAIN IOEnv
        \\====
    , .{dir});
    defer testing.allocator.free(spec);
    var r = check_text(spec, "CHECK_DEADLOCK FALSE\n", .{});
    defer r.deinit(testing.allocator);
    if (r.status != .ok) std.debug.print("{s}\n", .{r.message orelse ""});
    try testing.expectEqual(types.CheckStatus.ok, r.status);
}

test "pipeline: liveness under VIEW checks actions on the successor TLC keeps" {
    // TLC: no violation for either property (state predicates hold on the state that first
    // reached a VIEW class, actions are checked on the actual successor).
    const tla =
        \\---- MODULE VL ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\vars == <<x, y>>
        \\Init == x = 0 /\ y = 0
        \\Next == x' = (x + 1) % 3 /\ y' = y + 1
        \\Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
        \\View == x
        \\Grows == <>[][y' > y]_y
        \\Back == []<>(y = 0)
        \\Stuck == <>[](x = 0)
        \\====
    ;
    const cfgs = [_][]const u8{
        "SPECIFICATION Spec\nVIEW View\nPROPERTY Grows\n",
        "SPECIFICATION Spec\nVIEW View\nPROPERTY Back\n",
    };
    for (cfgs) |cfg| {
        var r = check_text(tla, cfg, .{});
        defer r.deinit(testing.allocator);
        try testing.expectEqual(types.CheckStatus.ok, r.status);
        try expect_counts(&r, 4, 3, 3);
    }
    // TLC: "Temporal property Stuck was violated." (exit 13).
    var bad = check_text(tla, "SPECIFICATION Spec\nVIEW View\nPROPERTY Stuck\n", .{});
    defer bad.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.property, bad.status);
    try testing.expectEqual(@as(u8, 13), bad.exit_code());
}

test "pipeline: Wave 11A K1/K2/K3/K4/K12 overrides, op tables, TLCCache and TLCGet" {
    const tla =
        \\---- MODULE K1234 ----
        \\EXTENDS Naturals, TLC, TLCExt
        \\CONSTANT F(_)
        \\VARIABLE x
        \\BaseInit == x = 0
        \\OverInit == x = F(1)
        \\Next == x < 3 /\ x' = x + 1
        \\C == TLCCache(x + 10, {})
        \\Inv == C = 11 /\ TLCGet("level") >= 1 /\ TLCGet("distinct") >= 1
        \\P1 == TLCGet("diameter") = 3
        \\P2 == TLCGet("stats").distinct = 3
        \\====
    ;
    const cfg =
        \\INIT BaseInit
        \\NEXT Next
        \\CONSTANT BaseInit <- OverInit
        \\CONSTANT F(0) = 0 F(1) = 1
        \\INVARIANT Inv
        \\POSTCONDITIONS P1 P2
        \\CHECK_DEADLOCK FALSE
    ;
    var r = check_text(tla, cfg, .{});
    defer r.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r.status);
    try expect_counts(&r, 3, 3, 3);
}

test "pipeline: Wave 11A K7/K8/K9 typed model values, JSON 1..n, tautology and exit codes" {
    const tla =
        \\---- MODULE K789 ----
        \\EXTENDS Naturals, Sequences, TLC, Json
        \\CONSTANTS A_1, B_1
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x < 1 /\ x' = x + 1
        \\Spec == Init /\ [][Next]_x
        \\InvJson == ToJsonObject([i \in 1..2 |-> i * 10]) = "[10,20]"
        \\InvAssert == Assert(x = 0, "boom")
        \\InvType == A_1 = B_1
        \\TautDirect == TRUE \/ [](x = 0)
        \\TautTemp == <>TRUE => <>[]TRUE
        \\====
    ;
    var ok = check_text(tla, "SPECIFICATION Spec\nCONSTANT A_1=A_1 B_1=B_1\nINVARIANT InvJson\n" ++
        "PROPERTY TautTemp\nCHECK_DEADLOCK FALSE\n", .{});
    defer ok.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, ok.status);
    var asrt = check_text(tla, "INIT Init\nNEXT Next\nCONSTANT A_1=A_1 B_1=B_1\n" ++
        "INVARIANT InvAssert\nCHECK_DEADLOCK FALSE\n", .{});
    defer asrt.deinit(testing.allocator);
    try testing.expectEqual(@as(u8, 14), asrt.exit_code());
    var taut = check_text(tla, "SPECIFICATION Spec\nCONSTANT A_1=A_1 B_1=B_1\n" ++
        "PROPERTY TautDirect\nCHECK_DEADLOCK FALSE\n", .{});
    defer taut.deinit(testing.allocator);
    try testing.expectEqual(@as(u8, 77), taut.exit_code());
    var tmv = check_text(tla, "INIT Init\nNEXT Next\nCONSTANT A_1=A_1 B_1=B_1\n" ++
        "INVARIANT InvType\nCHECK_DEADLOCK FALSE\n", .{});
    defer tmv.deinit(testing.allocator);
    try testing.expectEqual(@as(u8, 75), tmv.exit_code());
}

test "pipeline: Wave 11A K10/K13 lexer, subexpr selectors, safety temporal and symmetry liveness" {
    const tla =
        \\---- MODULE K1013 ----
        \\EXTENDS Naturals, TLC, FiniteSets
        \\CONSTANT S
        \\VARIABLE x
        \\a \odot b == a + b
        \\DefCase == CASE 1 -> 10 [] OTHER -> 20
        \\DefRec == [k |-> 5].k
        \\DefEE == \EE u, v : u = 1 /\ v = 2
        \\THEOREM Thm == \A y \in {1, 2} : y > 0
        \\ASSUME (2 \odot 3) = 5 /\ DefCase!1!<< = 1 /\ DefCase!2!>> = 20
        \\ASSUME DefRec!2 = "k" /\ DefEE!(7, 8)!1!1 = 7 /\ Thm!:
        \\Init == x \inS
        \\Next == x' \in S
        \\Spec == Init /\ [][Next]_x
        \\Sym == Permutations(S)
        \\Safe == [](x \in S)
        \\LeadFalse == <>(x = "c")
        \\====
    ;
    const cfg_ok = "SPECIFICATION Spec\nCONSTANT S = {a, b}\nSYMMETRY Sym\nPROPERTY Safe\n";
    var ok = check_text(tla, cfg_ok, .{});
    defer ok.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, ok.status);
    const cfg_bad = "SPECIFICATION Spec\nCONSTANT S = {a, b}\nPROPERTY LeadFalse\n";
    var bad = check_text(tla, cfg_bad, .{});
    defer bad.deinit(testing.allocator);
    try testing.expectEqual(@as(u8, 13), bad.exit_code());
    try expect_counts(&bad, 6, 2, 1);
}

test "pipeline: Wave 11A K14 raw sets, lazy kSubset, VIEW lazy values and IODeserialize VOS" {
    const tla =
        \\---- MODULE K14 ----
        \\EXTENDS Naturals, FiniteSets, FiniteSetsExt, TLC, IOUtils
        \\VARIABLES w, v, i
        \\ASSUME 1 \in {1, "a"} /\ IsFiniteSet({1, "a"}) /\ Cardinality([Nat -> {0}]) = 1
        \\ASSUME Cardinality(kSubset(999999, 1..1000000)) = 1000000
        \\ASSUME kSubset(31, 1..64) # SUBSET (1..64)
        \\Init == w = SUBSET {0, 1} /\ v = {x \in w : 0 \notin x} /\ i = 0
        \\        /\ TLCSet(1, [y \in {1} |-> {1, "a"}])
        \\Next == i < 2 /\ i' = i + 1 /\ UNCHANGED <<w, v>>
        \\View == <<w, i>>
        \\Inv == \A x \in v : 0 \notin x
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nVIEW View\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var r = check_text(tla, cfg, .{});
    defer r.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r.status);
    try expect_counts(&r, 3, 3, 3);
}

test "pipeline: Wave 12 compiled liveness atoms (WF/SF/ENABLED) and unsorted record sets" {
    const tla =
        \\---- MODULE LiveIR ----
        \\EXTENDS Naturals
        \\VARIABLES x, rec
        \\vars == <<x, rec>>
        \\Init == x = 0 /\ rec = [z |-> 1, a |-> 2]
        \\Step == \/ (x < 3 /\ x' = x + 1 /\ rec' = [rec EXCEPT !.z = @ + 1])
        \\        \/ (x = 3 /\ x' = 0 /\ rec' = [z |-> 1, a |-> 2])
        \\Skip == x = 1 /\ x' = 1 /\ UNCHANGED rec
        \\Next == Step \/ Skip
        \\SpecWF == Init /\ [][Next]_vars /\ WF_vars(Step)
        \\SpecNoFair == Init /\ [][Next]_vars
        \\TypeOK == rec \in [z: 1..4, a: {2}]
        \\ReachesThree == <>(x = 3)
        \\====
    ;
    const cfg_ok = "SPECIFICATION SpecWF\nINVARIANT TypeOK\nPROPERTY ReachesThree\n";
    var ok = check_text(tla, cfg_ok, .{ .tier_mode = .force_general });
    defer ok.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, ok.status);
    try expect_counts(&ok, 6, 4, 4);
    const cfg_bad = "SPECIFICATION SpecNoFair\nINVARIANT TypeOK\nPROPERTY ReachesThree\n";
    var bad = check_text(tla, cfg_bad, .{ .tier_mode = .force_general });
    defer bad.deinit(testing.allocator);
    try testing.expectEqual(@as(u8, 13), bad.exit_code());
}

test "pipeline: Wave 12 disk frontier (-store), checkpoint/recover, and corruption check" {
    if (comptime builtin.target.os.tag == .freestanding) return;
    const tla =
        \\---- MODULE DiskCheck ----
        \\EXTENDS Naturals
        \\VARIABLES x, y, bag
        \\Init == x = 0 /\ y = 0 /\ bag = [a |-> 0, b |-> {0}]
        \\StepX == x < 3 /\ x' = x + 1 /\ y' = y /\ bag' = [bag EXCEPT !.a = x + 1]
        \\StepY == y < 3 /\ y' = y + 1 /\ x' = x /\ bag' = [bag EXCEPT !.b = bag.b \cup {y + 1}]
        \\Next == StepX \/ StepY
        \\Inv == x + y < 5
        \\====
    ;
    const cfg_ok = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    var base = check_text(tla, cfg_ok, .{ .tier_mode = .force_general });
    defer base.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, base.status);

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_dir = try std.fs.path.join(
        testing.allocator,
        &.{ ".zig-cache", "tmp", &tmp.sub_path },
    );
    defer testing.allocator.free(root_dir);
    const store_dir = try std.fs.path.join(testing.allocator, &.{ root_dir, "store" });
    defer testing.allocator.free(store_dir);
    var disk = check_text(tla, cfg_ok, .{
        .tier_mode = .force_general,
        .store_dir = store_dir,
    });
    defer disk.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, disk.status);
    try testing.expectEqual(base.distinct, disk.distinct);
    try testing.expectEqual(base.generated, disk.generated);
    try testing.expectEqual(base.depth, disk.depth);

    // Checkpoint at depth 3 via -dfid 3 --checkpoint-levels 1, then recover to completion.
    const ckpt_dir = try std.fs.path.join(testing.allocator, &.{ root_dir, "ckpt" });
    defer testing.allocator.free(ckpt_dir);
    var part = check_text(tla, cfg_ok, .{
        .tier_mode = .force_general,
        .store_dir = ckpt_dir,
        .checkpoint_dir = ckpt_dir,
        .checkpoint_levels = 1,
        .dfid_depth = 3,
    });
    defer part.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, part.status);
    try testing.expect(part.distinct < base.distinct);

    var resumed = check_text(tla, cfg_ok, .{
        .tier_mode = .force_general,
        .recover_dir = ckpt_dir,
    });
    defer resumed.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, resumed.status);
    try testing.expectEqual(base.distinct, resumed.distinct);
    try testing.expectEqual(base.generated, resumed.generated);
    try testing.expectEqual(base.depth, resumed.depth);

    // Invariant violation caught after recovery reproduces full trace from State 1.
    const cfg_bad = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var bad_base = check_text(tla, cfg_bad, .{ .tier_mode = .force_general });
    defer bad_base.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, bad_base.status);

    const ckpt_bad = try std.fs.path.join(testing.allocator, &.{ root_dir, "ckpt_bad" });
    defer testing.allocator.free(ckpt_bad);
    var part_bad = check_text(tla, cfg_bad, .{
        .tier_mode = .force_general,
        .checkpoint_dir = ckpt_bad,
        .checkpoint_levels = 1,
        .dfid_depth = 3,
    });
    defer part_bad.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, part_bad.status);

    var res_bad = check_text(tla, cfg_bad, .{
        .tier_mode = .force_general,
        .recover_dir = ckpt_bad,
    });
    defer res_bad.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, res_bad.status);
    try testing.expectEqualStrings(bad_base.trace_text.?, res_bad.trace_text.?);

    // Flip 1 byte in checkpoint.tgrd and verify corruption is caught cleanly.
    var threaded = std.Io.Threaded.init(testing.allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();
    const ckpt_path = try std.fs.path.join(testing.allocator, &.{ ckpt_bad, "checkpoint.tgrd" });
    defer testing.allocator.free(ckpt_path);
    const raw = try std.Io.Dir.cwd().readFileAlloc(
        io,
        ckpt_path,
        testing.allocator,
        .limited(4 << 20),
    );
    defer testing.allocator.free(raw);
    raw[raw.len / 2] ^= 0x80;
    var f = try std.Io.Dir.cwd().createFile(io, ckpt_path, .{ .truncate = true });
    try f.writePositionalAll(io, raw, 0);
    f.close(io);

    var corrupt = check_text(tla, cfg_bad, .{
        .tier_mode = .force_general,
        .recover_dir = ckpt_bad,
    });
    defer corrupt.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.runtime_error, corrupt.status);
    try testing.expect(std.mem.indexOf(u8, corrupt.message.?, "CorruptChunk") != null);
}

test "pipeline: Wave 12 --diff-trace prints only changed variables after State 1" {
    const tla =
        \\---- MODULE DiffTrace ----
        \\EXTENDS Naturals
        \\VARIABLES x, y, z
        \\Init == x = 0 /\ y = 10 /\ z = "fixed"
        \\Next == x < 2 /\ x' = x + 1 /\ UNCHANGED <<y, z>>
        \\Inv == x < 2
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var full = check_text(tla, cfg, .{ .tier_mode = .force_general });
    defer full.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, full.status);
    try testing.expect(std.mem.count(u8, full.trace_text.?, "z = \"fixed\"") == 3);

    var diff = check_text(tla, cfg, .{ .tier_mode = .force_general, .diff_trace = true });
    defer diff.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, diff.status);
    const dt = diff.trace_text.?;
    try testing.expect(std.mem.count(u8, dt, "z = \"fixed\"") == 1);
    try testing.expect(std.mem.count(u8, dt, "y = 10") == 1);
    try testing.expect(std.mem.indexOf(u8, dt, "x = 1\n") != null);
    try testing.expect(std.mem.indexOf(u8, dt, "x = 2\n") != null);
}

test "pipeline: issue #1 CommunityModules DotDiGraph FP64, IsCausalOrder, SVG order, known_empty" {
    const gv_tla =
        \\---- MODULE GvTest ----
        \\EXTENDS GraphViz, Integers, Sequences, TLC
        \\G == [node |-> {1, 2}, edge |-> {<<1, 2>>}]
        \\VL(x) == ToString(x)
        \\EL(e) == "e"
        \\ASSUME DotDiGraph(G, VL, EL) =
        \\  "digraph MyGraph {-5002151522364771816[label=\"1\"];" \o
        \\  "-2714544764469681861[label=\"2\"];" \o
        \\  "-5002151522364771816->-2714544764469681861[label=\"e\"];}"
        \\====
    ;
    var r_gv = check_text(gv_tla, "", .{ .fp_index = 1 });
    defer r_gv.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r_gv.status);

    const vc_tla =
        \\---- MODULE VcTest ----
        \\EXTENDS VectorClocks, Sequences, FiniteSets
        \\Clk(r) == r.clock
        \\T1 == <<[clock |-> [a |-> 1, b |-> 0]],
        \\        [clock |-> [a |-> 1, b |-> 1]]>>
        \\T2 == <<[clock |-> [a |-> 1, b |-> 1]],
        \\        [clock |-> [a |-> 1, b |-> 0]]>>
        \\T3 == <<[clock |-> [a |-> 1, b |-> 0]],
        \\        [clock |-> [a |-> 0, b |-> 1]]>>
        \\ASSUME IsCausalOrder(T1, Clk)
        \\ASSUME ~IsCausalOrder(T2, Clk)
        \\ASSUME IsCausalOrder(T3, Clk)
        \\ASSUME ~IsFiniteSet([n1 : 1, n2 : {}]) \/ IsFiniteSet([n1 : 1, n2 : {}])
        \\====
    ;
    var r_vc = check_text(vc_tla, "", .{});
    defer r_vc.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r_vc.status);

    // Two-phase string interning: module identifier `id` precedes string literal "xmlns:xlink".
    const svg_tla =
        \\---- MODULE SvgOrder ----
        \\EXTENDS SequencesExt, TLC
        \\A == "xmlns:xlink" :> "http://x" @@ "id" :> "n1"
        \\id == 0
        \\ASSUME SetToSeq(DOMAIN A) = <<"id", "xmlns:xlink">>
        \\====
    ;
    var r_svg = check_text(svg_tla, "", .{});
    defer r_svg.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r_svg.status);
}

test "pipeline: issue #1 temporal recursion overflow, init stack overflow, liveness init error" {
    const loop_tla =
        \\---- MODULE LoopProp ----
        \\VARIABLE x
        \\RECURSIVE bad(_)
        \\bad(u) == IF u THEN [][TRUE]_x ELSE bad(u)
        \\Spec == x = TRUE /\ [][x' = ~x]_x
        \\Prop == bad(FALSE)
        \\====
    ;
    var r_loop = check_text(
        loop_tla,
        "SPECIFICATION Spec\nPROPERTY Prop\nCHECK_DEADLOCK FALSE\n",
        .{},
    );
    defer r_loop.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.runtime_error, r_loop.status);
    try testing.expectEqual(@as(u8, 255), r_loop.exit_code());

    const sg_tla =
        \\---- MODULE StateGuardProp ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\RECURSIVE R(_)
        \\R(n) == IF x = n THEN <>(x = 1) ELSE R(n + 1)
        \\Spec == x = 0 /\ [][x' = 1 - x]_x
        \\Prop == R(0)
        \\====
    ;
    var r_sg = check_text(sg_tla, "SPECIFICATION Spec\nPROPERTY Prop\nCHECK_DEADLOCK FALSE\n", .{});
    defer r_sg.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.runtime_error, r_sg.status);
    try testing.expectEqual(@as(u8, 255), r_sg.exit_code());

    const cyc_tla =
        \\---- MODULE CycInit ----
        \\VARIABLE x
        \\RECURSIVE Init
        \\Init == Init /\ x = 0
        \\Next == UNCHANGED x
        \\====
    ;
    var r_cyc = check_text(cyc_tla, "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n", .{});
    defer r_cyc.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.runtime_error, r_cyc.status);
    try testing.expectEqual(@as(u8, 75), r_cyc.exit_code());
    try testing.expectEqual(@as(u64, 0), r_cyc.generated);

    const cyc_vars_tla =
        \\---- MODULE CycVars ----
        \\VARIABLE x
        \\vars == <<x>>
        \\ReDefVars == <<vars, x>>
        \\Init == x = 0
        \\Next == UNCHANGED x
        \\Spec == Init /\ [][Next]_vars
        \\====
    ;
    var r_cv = check_text(
        cyc_vars_tla,
        "SPECIFICATION Spec\nCONSTANT vars <- ReDefVars\nCHECK_DEADLOCK FALSE\n",
        .{},
    );
    defer r_cv.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.runtime_error, r_cv.status);
    try testing.expectEqual(@as(u8, 255), r_cv.exit_code());

    const il_tla =
        \\---- MODULE InitLiveErr ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == (x = 0 /\ x' = 1) \/ UNCHANGED x
        \\Spec == Init /\ [][Next]_x
        \\Inv == x = 0
        \\Prop == <>~ENABLED (x' > x)
        \\====
    ;
    var r_il = check_text(
        il_tla,
        "SPECIFICATION Spec\nINVARIANT Inv\nPROPERTY Prop\nCHECK_DEADLOCK FALSE\n",
        .{},
    );
    defer r_il.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.config_error, r_il.status);
    try testing.expectEqual(@as(u8, 151), r_il.exit_code());
    try testing.expectEqual(@as(u64, 1), r_il.generated);
    try testing.expectEqual(@as(u64, 1), r_il.distinct);
}

test "pipeline: issue #1 lazy fcn OOB format, frozen LET cache, const interval fcn, sim Assert" {
    const oob_tla =
        \\---- MODULE LazyOob ----
        \\EXTENDS Integers, Sequences, TLCExt
        \\ASSUME LET f == [n \in (-10..0 \cup 0..10) |-> n]
        \\       IN AssertError("In applying the function\n" \o
        \\         "( -10 :> -10 @@\n  -9 :> -9 @@\n  -8 :> -8 @@\n  -7 :> -7 @@\n" \o
        \\         "  -6 :> -6 @@\n  -5 :> -5 @@\n  -4 :> -4 @@\n  -3 :> -3 @@\n" \o
        \\         "  -2 :> -2 @@\n  -1 :> -1 @@\n  0 :> 0 @@\n  1 :> 1 @@\n" \o
        \\         "  2 :> 2 @@\n  3 :> 3 @@\n  4 :> 4 @@\n  5 :> 5 @@\n" \o
        \\         "  6 :> 6 @@\n  7 :> 7 @@\n  8 :> 8 @@\n  9 :> 9 @@\n" \o
        \\         "  10 :> 10 ),\nthe first argument is:\n-11\nwhich is not in its domain.\n",
        \\         f[-11])
        \\====
    ;
    var r_oob = check_text(oob_tla, "", .{});
    defer r_oob.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r_oob.status);

    // Pure frozen LET caches across states; impure frozen LET (TLCGet) must NOT cache stale values.
    const cache_tla =
        \\---- MODULE FrozenLetCache ----
        \\EXTENDS Integers, TLC
        \\VARIABLES x, y
        \\LazyDefs == [i \in 1..8 |-> [t \in (1..2) \X {0} |-> 0]]
        \\Init == x = 1 /\ y = 1 /\ TLCSet(1, 11)
        \\Next == IF x < 8 THEN x' = x + 1 /\ y' = -1 /\ TLCSet(1, x' + 10)
        \\        ELSE UNCHANGED <<x, y>>
        \\Spec == Init /\ [][Next]_<<x, y>>
        \\PureProp == \A P \in {LET K == {9 - i : i \in 1..8} IN {n \in Nat : \E e \in K : e = n}} :
        \\              [](y < 0 => x \in P)
        \\ImpureProp == \A P \in {LET C == TLCGet(1) IN {n \in Nat : n = C}} :
        \\                [](y < 0 => (x + 10) \in P)
        \\ExceptProp == [](y < 0 => LET F == LazyDefs[x]
        \\                          IN [F EXCEPT ![<<1, 0>>] = 1][<<1, 0>>] = 1 /\ F = F)
        \\====
    ;
    var r_cache = check_text(
        cache_tla,
        "SPECIFICATION Spec\nPROPERTY PureProp\nPROPERTY ImpureProp\n" ++
            "PROPERTY ExceptProp\nCHECK_DEADLOCK FALSE\n",
        .{},
    );
    defer r_cache.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r_cache.status);
    try testing.expectEqual(@as(u64, 8), r_cache.distinct);

    // Simulate Assert(FALSE, ...) exits 255 (matching TLC SimulationWorker EC.GENERAL).
    const sim_tla =
        \\---- MODULE SimAssert ----
        \\EXTENDS TLC
        \\VARIABLE x
        \\Init == x = 0
        \\Next == Assert(FALSE, "boom") /\ x' = 1
        \\====
    ;
    var r_sim = check_text(sim_tla, "INIT Init\nNEXT Next\n", .{ .simulate = true, .sim_num = 2 });
    defer r_sim.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.runtime_error, r_sim.status);
    try testing.expectEqual(@as(u8, 255), r_sim.exit_code());

    // Postcondition failure with liveness preserves state counts.
    const post_tla =
        \\---- MODULE PostLiveCounts ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = 1 - x
        \\Spec == Init /\ [][Next]_x /\ WF_x(Next)
        \\Live == []<>(x = 1)
        \\Post == FALSE
        \\====
    ;
    var r_post = check_text(
        post_tla,
        "SPECIFICATION Spec\nPROPERTY Live\nPOSTCONDITION Post\nCHECK_DEADLOCK FALSE\n",
        .{},
    );
    defer r_post.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.assumption, r_post.status);
    try testing.expectEqual(@as(u64, 2), r_post.distinct);
    try testing.expectEqual(@as(u64, 3), r_post.generated);
}

test "pipeline issues #3/#4: parallel -store, forced fp spill traces, and checkpoint/recover" {
    if (comptime builtin.target.os.tag == .freestanding) return;
    // Wide state space (> 100 states per level so default parallel_min_frontier = 64 triggers).
    const tla =
        \\---- MODULE DiskParWide ----
        \\EXTENDS Naturals
        \\VARIABLES a, b, c, d
        \\Init == a \in 0..3 /\ b \in 0..3 /\ c \in 0..3 /\ d = 0
        \\Next ==
        \\  \/ (a < 4 /\ a' = a + 1 /\ UNCHANGED <<b, c, d>>)
        \\  \/ (b < 4 /\ b' = b + 1 /\ UNCHANGED <<a, c, d>>)
        \\  \/ (c < 4 /\ c' = c + 1 /\ UNCHANGED <<a, b, d>>)
        \\  \/ (d < 2 /\ d' = d + 1 /\ UNCHANGED <<a, b, c>>)
        \\InvOk == a + b + c + d < 20
        \\InvBad == a + b + c + d < 12
        \\====
    ;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_dir = try std.fs.path.join(
        testing.allocator,
        &.{ ".zig-cache", "tmp", &tmp.sub_path },
    );
    defer testing.allocator.free(root_dir);

    // 1. Parity across in-memory w=1, -store w=1, -store w=4, forced-spill -store w=4 (ok).
    const cfg_ok = "INIT Init\nNEXT Next\nINVARIANT InvOk\nCHECK_DEADLOCK FALSE\n";
    var base_ok = check_text(tla, cfg_ok, .{ .tier_mode = .force_general, .workers = 1 });
    defer base_ok.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, base_ok.status);
    try testing.expect(base_ok.distinct > 200);

    const store_runs = [_]struct { tag: []const u8, w: u32, spill: u32 }{
        .{ .tag = "s_w1", .w = 1, .spill = 0 },
        .{ .tag = "s_w4", .w = 4, .spill = 0 },
        .{ .tag = "sp_w1", .w = 1, .spill = 32 },
        .{ .tag = "sp_w4", .w = 4, .spill = 32 },
    };
    for (store_runs) |sr| {
        const sdir = try std.fs.path.join(testing.allocator, &.{ root_dir, sr.tag });
        defer testing.allocator.free(sdir);
        var r = check_text(tla, cfg_ok, .{
            .tier_mode = .force_general,
            .workers = sr.w,
            .store_dir = sdir,
            .fp_spill_threshold = sr.spill,
        });
        defer r.deinit(testing.allocator);
        try testing.expectEqual(base_ok.status, r.status);
        try testing.expectEqual(base_ok.generated, r.generated);
        try testing.expectEqual(base_ok.distinct, r.distinct);
        try testing.expectEqual(base_ok.depth, r.depth);
    }

    // 2. Exact counterexample traces (invariant AND deadlock) under forced fp spill (w=1 & w=4).
    const trace_cfgs = [_]struct { tag: []const u8, cfg: []const u8, want: types.CheckStatus }{
        .{
            .tag = "inv",
            .cfg = "INIT Init\nNEXT Next\nINVARIANT InvBad\nCHECK_DEADLOCK FALSE\n",
            .want = .invariant,
        },
        .{
            .tag = "dead",
            .cfg = "INIT Init\nNEXT Next\nINVARIANT InvOk\n",
            .want = .deadlock,
        },
    };
    for (trace_cfgs) |tc| {
        var ref = check_text(tla, tc.cfg, .{ .tier_mode = .force_general, .workers = 1 });
        defer ref.deinit(testing.allocator);
        try testing.expectEqual(tc.want, ref.status);
        for ([_]u32{ 1, 4 }) |w| {
            const sdir = try std.fmt.allocPrint(
                testing.allocator,
                "{s}/{s}_w{d}",
                .{ root_dir, tc.tag, w },
            );
            defer testing.allocator.free(sdir);
            var sp = check_text(tla, tc.cfg, .{
                .tier_mode = .force_general,
                .workers = w,
                .store_dir = sdir,
                .fp_spill_threshold = 24,
            });
            defer sp.deinit(testing.allocator);
            try testing.expectEqual(ref.status, sp.status);
            try testing.expectEqual(ref.generated, sp.generated);
            try testing.expectEqual(ref.distinct, sp.distinct);
            try testing.expectEqual(ref.depth, sp.depth);
            try testing.expectEqualStrings(ref.trace_text.?, sp.trace_text.?);
        }
    }

    // 3. Parallel checkpoint (--checkpoint-levels 1) + recover parity across w=1 and w=4,
    //    plus corruption detection on ckpt_fp_manifest.tgrd and ckpt_trace.tgrd.
    const ckpt_dir = try std.fs.path.join(testing.allocator, &.{ root_dir, "ckpt_par" });
    defer testing.allocator.free(ckpt_dir);
    var part = check_text(tla, cfg_ok, .{
        .tier_mode = .force_general,
        .workers = 4,
        .store_dir = ckpt_dir,
        .checkpoint_dir = ckpt_dir,
        .checkpoint_levels = 1,
        .dfid_depth = 3,
        .fp_spill_threshold = 32,
    });
    defer part.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, part.status);
    try testing.expect(part.distinct < base_ok.distinct);

    for ([_]u32{ 1, 4 }) |w| {
        const wdir = try std.fmt.allocPrint(
            testing.allocator,
            "{s}/rec_par_w{d}",
            .{ root_dir, w },
        );
        defer testing.allocator.free(wdir);
        var rec = check_text(tla, cfg_ok, .{
            .tier_mode = .force_general,
            .workers = w,
            .store_dir = wdir,
            .recover_dir = ckpt_dir,
            .fp_spill_threshold = 32,
        });
        defer rec.deinit(testing.allocator);
        try testing.expectEqual(base_ok.status, rec.status);
        try testing.expectEqual(base_ok.generated, rec.generated);
        try testing.expectEqual(base_ok.distinct, rec.distinct);
        try testing.expectEqual(base_ok.depth, rec.depth);
    }

    // Also recover with w=4 WITHOUT -store (loads disk_fp + trace into RAM cleanly).
    var rec_nostore = check_text(tla, cfg_ok, .{
        .tier_mode = .force_general,
        .workers = 4,
        .recover_dir = ckpt_dir,
    });
    defer rec_nostore.deinit(testing.allocator);
    try testing.expectEqual(base_ok.distinct, rec_nostore.distinct);
    try testing.expectEqual(base_ok.generated, rec_nostore.generated);

    // Flip 1 bit in ckpt_fp_manifest.tgrd and verify clean CorruptChunk error (0 leaks).
    var threaded = std.Io.Threaded.init(testing.allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();
    const mf_path = try std.fs.path.join(
        testing.allocator,
        &.{ ckpt_dir, "ckpt_fp_manifest.tgrd" },
    );
    defer testing.allocator.free(mf_path);
    const mf_orig = try std.Io.Dir.cwd().readFileAlloc(
        io,
        mf_path,
        testing.allocator,
        .limited(4 << 20),
    );
    defer testing.allocator.free(mf_orig);
    const mf_bad = try testing.allocator.dupe(u8, mf_orig);
    defer testing.allocator.free(mf_bad);
    mf_bad[mf_bad.len / 2] ^= 0x40;
    {
        var f = try std.Io.Dir.cwd().createFile(io, mf_path, .{ .truncate = true });
        try f.writePositionalAll(io, mf_bad, 0);
        f.close(io);
    }
    var bad_mf = check_text(tla, cfg_ok, .{
        .tier_mode = .force_general,
        .workers = 4,
        .recover_dir = ckpt_dir,
    });
    defer bad_mf.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.runtime_error, bad_mf.status);
    try testing.expect(std.mem.indexOf(u8, bad_mf.message.?, "CorruptChunk") != null);

    // Restore manifest and flip 1 bit in ckpt_trace.tgrd -> CorruptChunk detected cleanly.
    {
        var f = try std.Io.Dir.cwd().createFile(io, mf_path, .{ .truncate = true });
        try f.writePositionalAll(io, mf_orig, 0);
        f.close(io);
    }
    const tr_path = try std.fs.path.join(testing.allocator, &.{ ckpt_dir, "ckpt_trace.tgrd" });
    defer testing.allocator.free(tr_path);
    const tr_raw = try std.Io.Dir.cwd().readFileAlloc(
        io,
        tr_path,
        testing.allocator,
        .limited(4 << 20),
    );
    defer testing.allocator.free(tr_raw);
    tr_raw[tr_raw.len / 2] ^= 0x08;
    {
        var f = try std.Io.Dir.cwd().createFile(io, tr_path, .{ .truncate = true });
        try f.writePositionalAll(io, tr_raw, 0);
        f.close(io);
    }
    var bad_tr = check_text(tla, cfg_ok, .{
        .tier_mode = .force_general,
        .workers = 1,
        .recover_dir = ckpt_dir,
    });
    defer bad_tr.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.runtime_error, bad_tr.status);
    try testing.expect(std.mem.indexOf(u8, bad_tr.message.?, "CorruptChunk") != null);
}

test "symbolic: proves huge 1..10^9 bank conservation for all depths via k-induction" {
    const tla =
        \\---- MODULE BankSym ----
        \\EXTENDS Integers
        \\VARIABLES a, b
        \\Init == a \in 1..1000000000 /\ b = 1000000000 - a
        \\Transfer(amt) == amt <= a /\ a' = a - amt /\ b' = b + amt
        \\Next == (\E amt \in 1..1000000000 : Transfer(amt)) \/ UNCHANGED <<a, b>>
        \\Inv == a >= 0 /\ b >= 0 /\ a + b = 1000000000
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    var r = check_text(tla, cfg, .{ .symbolic = true, .symbolic_depth = 8 });
    defer r.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r.status);
    try testing.expect(r.symbolic_active);
    try testing.expect(r.symbolic_proved);
    try testing.expectEqual(@as(u32, 0), r.symbolic_k);
}

test "symbolic: unbounded Nat simple-path k-induction proves k >= 2" {
    const tla =
        \\---- MODULE UnboundedKInd ----
        \\EXTENDS Naturals
        \\VARIABLES mode, x
        \\Init == mode = 0 /\ x \in Nat
        \\Next ==
        \\    \/ (mode = 0 /\ mode' = 0 /\ x' = x + 1)
        \\    \/ (mode = 1 /\ mode' = 2 /\ x' = x)
        \\    \/ (mode = 2 /\ mode' = 1 /\ x' = x)
        \\    \/ (mode = 2 /\ mode' = 3 /\ x' = x)
        \\Inv == mode # 3 /\ x >= 0
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var r = check_text(tla, cfg, .{ .symbolic = true, .symbolic_depth = 10 });
    defer r.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r.status);
    try testing.expect(r.symbolic_active);
    try testing.expect(r.symbolic_proved);
    try testing.expect(r.symbolic_k >= 2);
}

test "symbolic: deep BMC counterexample in 1..10^9 with Skolem witness and diff-trace" {
    const tla =
        \\---- MODULE DeepBugBank ----
        \\EXTENDS Integers
        \\VARIABLES a, b
        \\Init == a = 1000000000 /\ b = 0
        \\Transfer(amt) == amt <= 300000000 /\ amt <= a /\ a' = a - amt /\ b' = b + amt
        \\DoTransfer == \E amt \in 1..1000000000 : Transfer(amt)
        \\Next == DoTransfer \/ UNCHANGED <<a, b>>
        \\Inv == b < 750000000
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    var r = check_text(tla, cfg, .{ .symbolic = true, .symbolic_depth = 8 });
    defer r.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, r.status);
    try testing.expect(r.symbolic_active);
    try testing.expect(!r.symbolic_proved);
    try testing.expectEqual(@as(u32, 3), r.symbolic_k);
    try testing.expectEqual(@as(u32, 4), r.depth);
    try testing.expectEqualStrings("Inv", r.violated_name.?);
    try testing.expect(std.mem.indexOf(u8, r.trace_text.?, "State 4:") != null);

    var rd = check_text(tla, cfg, .{ .symbolic = true, .symbolic_depth = 8, .diff_trace = true });
    defer rd.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, rd.status);
    try testing.expectEqual(@as(u32, 3), rd.symbolic_k);
    try testing.expect(rd.trace_text != null);
}

test "symbolic: bounded depth limit returns bounded-safe open proof" {
    const tla =
        \\---- MODULE OpenBound ----
        \\EXTENDS Naturals
        \\VARIABLES m, x
        \\Init == m = 0 /\ x \in Nat
        \\Next ==
        \\    \/ (m = 0 /\ m' = 0 /\ x' = x + 1)
        \\    \/ (m = 1 /\ m' = 2 /\ x' = x)
        \\    \/ (m = 2 /\ m' = 3 /\ x' = x)
        \\    \/ (m = 3 /\ m' = 4 /\ x' = x)
        \\    \/ (m = 4 /\ m' = 5 /\ x' = x)
        \\    \/ (m = 5 /\ m' = 1 /\ x' = x)
        \\    \/ (m = 5 /\ m' = 6 /\ x' = x)
        \\Inv == m # 6
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var r = check_text(tla, cfg, .{ .symbolic = true, .symbolic_depth = 2 });
    defer r.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r.status);
    try testing.expect(r.symbolic_active);
    try testing.expect(!r.symbolic_proved);
    try testing.expectEqual(@as(u32, 2), r.symbolic_k);
    try testing.expect(std.mem.indexOf(
        u8,
        r.message.?,
        "Proved bounded-safe up to k=2; unbounded proof open.",
    ) != null);
}

test "symbolic: records, tuples, functions, EXCEPT, div/mod, LET, CASE, enums match Mode A" {
    const tla =
        \\---- MODULE RichSym ----
        \\EXTENDS Integers, Sequences
        \\VARIABLES r, f, t, st
        \\Init ==
        \\    /\ r = [cnt |-> 0, ok |-> TRUE]
        \\    /\ f = [i \in 1..2 |-> 0]
        \\    /\ t = <<1, 2>>
        \\    /\ st = "idle"
        \\Step(i) ==
        \\    LET nxt == (r.cnt + 1) % 4
        \\        st2 == CASE st = "idle" -> "busy" [] OTHER -> "idle"
        \\    IN /\ r' = [r EXCEPT !.cnt = nxt, !.ok = (nxt \div 2) <= 1]
        \\       /\ f' = [f EXCEPT ![i] = IF @ < 2 THEN @ + 1 ELSE @]
        \\       /\ t' = <<Head(t), t[2]>>
        \\       /\ st' = st2
        \\Next == \E i \in 1..2 : Step(i)
        \\Inv ==
        \\    /\ r.ok /\ r.cnt \in 0..3 /\ f[1] <= 2
        \\    /\ f[2] <= 2 /\ Len(t) = 2 /\ st \in {"idle", "busy"}
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    var ma = check_text(tla, cfg, .{ .tier_mode = .force_general });
    defer ma.deinit(testing.allocator);
    var sy = check_text(tla, cfg, .{ .symbolic = true, .symbolic_depth = 12 });
    defer sy.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, ma.status);
    try testing.expectEqual(types.CheckStatus.ok, sy.status);
    try testing.expect(sy.symbolic_proved);
}

test "symbolic: exact deadlock, CONSTRAINT trap, and k=0 violation match Mode A" {
    const dl_tla =
        \\---- MODULE DeadlockSym ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x < 3 /\ x' = x + 1
        \\====
    ;
    var ma_dl = check_text(dl_tla, "INIT Init\nNEXT Next\n", .{ .tier_mode = .force_general });
    defer ma_dl.deinit(testing.allocator);
    var sy_dl = check_text(dl_tla, "INIT Init\nNEXT Next\n", .{ .symbolic = true });
    defer sy_dl.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.deadlock, ma_dl.status);
    try testing.expectEqual(types.CheckStatus.deadlock, sy_dl.status);
    try testing.expectEqual(@as(u32, 3), sy_dl.symbolic_k);
    try testing.expectEqual(@as(u32, 4), sy_dl.depth);

    const trap_tla =
        \\---- MODULE ConstraintTrap ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = x + 1
        \\C == x < 3
        \\Inv == x < 3
        \\====
    ;
    const trap_cfg = "INIT Init\nNEXT Next\nCONSTRAINT C\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var ma_tr = check_text(trap_tla, trap_cfg, .{ .tier_mode = .force_general });
    defer ma_tr.deinit(testing.allocator);
    var sy_tr = check_text(trap_tla, trap_cfg, .{ .symbolic = true });
    defer sy_tr.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, ma_tr.status);
    try testing.expectEqual(types.CheckStatus.invariant, sy_tr.status);
    try testing.expectEqual(@as(u32, 3), sy_tr.symbolic_k);

    const init_bad =
        \\---- MODULE InitBad ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 5
        \\Next == x' = x
        \\Inv == x < 5
        \\====
    ;
    var sy_k0 = check_text(
        init_bad,
        "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        .{ .symbolic = true },
    );
    defer sy_k0.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, sy_k0.status);
    try testing.expect(sy_k0.initial_violation);
    try testing.expectEqual(@as(u32, 0), sy_k0.symbolic_k);
    try testing.expectEqual(@as(u32, 1), sy_k0.depth);
}

test "symbolic: non-linear, temporal, recursive, and non-eliminable deadlock fail loudly" {
    const nl_tla =
        \\---- MODULE NonLin ----
        \\EXTENDS Integers
        \\VARIABLES x, y
        \\Init == x = 2 /\ y = 3
        \\Next == x' = x * y /\ y' = y
        \\Inv == x >= 0
        \\====
    ;
    var r1 = check_text(
        nl_tla,
        "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
        .{ .symbolic = true },
    );
    defer r1.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.runtime_error, r1.status);
    try testing.expect(r1.symbolic_active);

    const live_tla =
        \\---- MODULE LiveSym ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = 1
        \\Spec == Init /\ [][Next]_x
        \\Prop == <>(x = 1)
        \\====
    ;
    var r2 = check_text(
        live_tla,
        "SPECIFICATION Spec\nPROPERTY Prop\n",
        .{ .symbolic = true },
    );
    defer r2.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.runtime_error, r2.status);

    const rec_tla =
        \\---- MODULE RecSym ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\RECURSIVE F(_)
        \\F(n) == IF n = 0 THEN 0 ELSE 1 + F(n - 1)
        \\Init == x = 0
        \\Next == x' = F(x)
        \\Inv == x >= 0
        \\====
    ;
    var r3 = check_text(
        rec_tla,
        "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
        .{ .symbolic = true },
    );
    defer r3.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.runtime_error, r3.status);

    const dl_unsup =
        \\---- MODULE NonElimDeadlock ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' > x /\ x' < x + 5
        \\Inv == x >= 0
        \\====
    ;
    var r4 = check_text(dl_unsup, "INIT Init\nNEXT Next\nINVARIANT Inv\n", .{ .symbolic = true });
    defer r4.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.runtime_error, r4.status);

    var r5 = check_text(
        dl_unsup,
        "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
        .{ .symbolic = true },
    );
    defer r5.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r5.status);
    try testing.expect(r5.symbolic_proved);
}

test "pipeline: Wave F test-model parity (ASSUME, safety deadlock, alias, inv76)" {
    // 1. Bitpack-eligible spec with ASSUME FALSE must exit 10 (Test4.tla).
    const assume_tla =
        \\---- MODULE BitpackAssume ----
        \\VARIABLE x
        \\ASSUME TRUE = FALSE
        \\Spec == x = 0 /\ [][UNCHANGED x]_x
        \\====
    ;
    var r_ass = check_text(assume_tla, "SPECIFICATION Spec\n", .{});
    defer r_ass.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.assumption, r_ass.status);
    try testing.expectEqual(@as(u8, 10), r_ass.exit_code());

    // 2. Safety temporal property on deadlocking spec reports deadlock (11) first (Github710d).
    const dl_safe_tla =
        \\---- MODULE DlSafetyProp ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Step == x < 3 /\ x' = x + 1
        \\Spec == Init /\ [][Step]_x
        \\NeverThree == [](x = 1 => [](x # 3))
        \\====
    ;
    var r_dl = check_text(dl_safe_tla, "SPECIFICATION Spec\nPROPERTY NeverThree\n", .{});
    defer r_dl.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.deadlock, r_dl.status);
    try testing.expectEqual(@as(u8, 11), r_dl.exit_code());
    try expect_counts(&r_dl, 4, 4, 4);

    // 3. Non-deadlocking safety temporal property checks full graph then exits 12.
    const live_safe_tla =
        \\---- MODULE NonDlSafetyProp ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Step == (x < 2 /\ x' = x + 1) \/ (x = 2 /\ x' = 2)
        \\Spec == Init /\ [][Step]_x
        \\NeverTwo == [](x = 1 => [](x # 2))
        \\====
    ;
    var r_ls = check_text(live_safe_tla, "SPECIFICATION Spec\nPROPERTY NeverTwo\n", .{});
    defer r_ls.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, r_ls.status);
    try testing.expectEqual(@as(u8, 12), r_ls.exit_code());
    try testing.expect(r_ls.safety_temporal);

    // 4. Undefined ALIAS does not fail model setup with 151 (matches TLC lazy _ALIASEvalError).
    const alias_tla =
        \\---- MODULE LazyAlias ----
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x = 0 /\ x' = 1
        \\Inv == x = 0
        \\====
    ;
    const al_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nALIAS MissingAlias\n";
    var r_al = check_text(alias_tla, al_cfg, .{});
    defer r_al.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, r_al.status);
    try testing.expectEqual(@as(u8, 12), r_al.exit_code());

    // 5. In-model single-successor invariant eval error exits 76 (PrintTraceRace/MC),
    //    while multi-successor failing replay exits 75 (MCBadInvNonInitState).
    const single_inv_tla =
        \\---- MODULE SingleInvErr ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLE s
        \\Init == s = <<>>
        \\Next == (s = <<>> /\ s' = <<1>>) \/ (s # <<>> /\ UNCHANGED s)
        \\Inv == s \in Seq({1..2})
        \\====
    ;
    var r_76 = check_text(single_inv_tla, "INIT Init\nNEXT Next\nINVARIANT Inv\n", .{});
    defer r_76.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.runtime_error, r_76.status);
    try testing.expectEqual(@as(u8, 76), r_76.exit_code());

    const multi_inv_tla =
        \\---- MODULE MultiInvErr ----
        \\EXTENDS Naturals
        \\VARIABLE b
        \\Init == b = 0
        \\Next == (b = 0 /\ b' \in 1..3) \/ (b > 0 /\ UNCHANGED b)
        \\Inv == IF b = 0 THEN TRUE ELSE (0 = "a")
        \\====
    ;
    var r_75 = check_text(multi_inv_tla, "INIT Init\nNEXT Next\nINVARIANT Inv\n", .{});
    defer r_75.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.runtime_error, r_75.status);
    try testing.expectEqual(@as(u8, 75), r_75.exit_code());
}

test "pipeline: opt-in --auto-symmetry collapses symmetric states and replays counterexamples" {
    const sym_tla =
        \\---- MODULE AutoSymPipe ----
        \\EXTENDS Naturals, FiniteSets
        \\CONSTANT P
        \\VARIABLE st
        \\Init == st = [p \in P |-> "w"]
        \\Next == (\E p \in P : st[p] = "w" /\ st' = [st EXCEPT ![p] = "p"]) \/ UNCHANGED st
        \\InvOk == \A p \in P : st[p] \in {"w", "p"}
        \\InvBad == Cardinality({p \in P : st[p] = "p"}) < 2
        \\====
    ;
    const cfg_ok = "CONSTANT P = {p1, p2, p3, p4}\nINIT Init\nNEXT Next\nINVARIANT InvOk\n";
    var plain = check_text(sym_tla, cfg_ok, .{});
    defer plain.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, plain.status);
    try testing.expectEqual(@as(u64, 16), plain.distinct);
    try testing.expect(!plain.auto_sym_active);

    var sym = check_text(sym_tla, cfg_ok, .{ .auto_symmetry = true });
    defer sym.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, sym.status);
    try testing.expectEqual(@as(u64, 5), sym.distinct);
    try testing.expect(sym.auto_sym_active);
    try testing.expectEqual(@as(u16, 1), sym.auto_sym_blocks);
    try testing.expectEqual(@as(u16, 4), sym.auto_sym_elems);

    // Counterexample with --auto-symmetry + --diff-trace is independently verified unreduced.
    const cfg_bad = "CONSTANT P = {p1, p2, p3, p4}\nINIT Init\nNEXT Next\nINVARIANT InvBad\n";
    var cex = check_text(sym_tla, cfg_bad, .{ .auto_symmetry = true, .diff_trace = true });
    defer cex.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, cex.status);
    try testing.expect(cex.auto_sym_active);
    try testing.expect(cex.trace_text != null);
}

test "pipeline: prove_file, validate_trace_file, library_dirs, and two-stage cache" {
    const gpa = testing.allocator;
    const io = testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "libs");
    try tmp.dir.createDirPath(io, "cache_dir");
    try tmp.dir.writeFile(io, .{ .sub_path = "libs/Defs.tla", .data =
        \\---- MODULE Defs ----
        \\EXTENDS Naturals
        \\MaxN == 2
        \\====
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "Spec.tla", .data =
        \\---- MODULE Spec ----
        \\EXTENDS Naturals, Defs
        \\VARIABLE x
        \\Init == x = 0
        \\Inc == x < MaxN /\ x' = x + 1
        \\Next == Inc \/ UNCHANGED x
        \\InvOk == x \in 0..MaxN
        \\InvFail == x < 1
        \\====
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "Spec.cfg", .data =
        \\INIT Init
        \\NEXT Next
        \\INVARIANT InvOk
        \\
    });
    const base = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer gpa.free(base);
    const spec_path = try std.fs.path.join(gpa, &.{ base, "Spec.tla" });
    defer gpa.free(spec_path);
    const lib_path = try std.fs.path.join(gpa, &.{ base, "libs" });
    defer gpa.free(lib_path);
    const cache_path = try std.fs.path.join(gpa, &.{ base, "cache_dir" });
    defer gpa.free(cache_path);

    // 1. library_dirs + Stage 1/2 cache cold run -> Stage 1 hit -> edit INVARIANT -> Stage 2 hit.
    const opts1: types.CheckOptions = .{
        .library_dirs = &.{lib_path},
        .use_cache = true,
        .cache_dir = cache_path,
    };
    var r1 = check_file(gpa, io, spec_path, null, opts1);
    defer r1.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, r1.status);
    try testing.expectEqual(@as(u64, 3), r1.distinct);

    var r2 = check_file(gpa, io, spec_path, null, opts1);
    defer r2.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, r2.status);
    try testing.expectEqual(@as(u64, 3), r2.distinct);

    try tmp.dir.writeFile(io, .{ .sub_path = "Spec.cfg", .data =
        \\INIT Init
        \\NEXT Next
        \\INVARIANT InvFail
        \\
    });
    var r3 = check_file(gpa, io, spec_path, null, opts1);
    defer r3.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, r3.status);
    try testing.expectEqualStrings("InvFail", r3.violated_name.?);
    // A violated edit reruns the search: the full shortest trace, not a single cached state.
    try testing.expect(std.mem.indexOf(u8, r3.message.?, "Stage 2 state-space cache") == null);
    try testing.expect(std.mem.indexOf(u8, r3.trace_text.?, "State 2:") != null);

    try tmp.dir.writeFile(io, .{ .sub_path = "Spec.cfg", .data =
        \\INIT Init
        \\NEXT Next
        \\INVARIANT InvOk
        \\
    });

    // 2. prove_file verifies InvOk inductively.
    var pr = try prove_file(gpa, io, spec_path, null, .{
        .library_dirs = &.{lib_path},
        .triage_depth = 4,
    });
    defer pr.deinit(gpa);
    try testing.expectEqual(symbolic.CtiTriage.proved, pr.triage);

    // 3. validate_trace_file replays NDJSON with library_dirs.
    const ndjson = "{\"x\":0}\n{\"x\":1}\n{\"x\":2}\n";
    var tr = try validate_trace_file(gpa, io, spec_path, null, &.{lib_path}, ndjson, .{});
    defer tr.deinit(gpa);
    try testing.expectEqual(trace_mod.TraceStatus.ok, tr.status);
    try testing.expectEqual(@as(u32, 3), tr.states_matched);
}

fn cache_dir_has_stage2(io: std.Io, dir: std.Io.Dir) !bool {
    assert(@TypeOf(dir) == std.Io.Dir);
    var cdir = try dir.openDir(io, "cache_dir", .{ .iterate = true });
    defer cdir.close(io);
    var it = cdir.iterate();
    var found = false;
    while (try it.next(io)) |e| {
        if (std.mem.startsWith(u8, e.name, "s2_")) found = true;
    }
    assert(@TypeOf(found) == bool);
    return found;
}

test "pipeline: --cache invariant edits reuse Stage 2, violations and transition edits stay exact" {
    const gpa = testing.allocator;
    const io = testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "cache_dir");
    const spec =
        \\---- MODULE Two ----
        \\EXTENDS Naturals
        \\CONSTANT N
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 0
        \\Next == \/ x < N /\ x' = x + STEP /\ UNCHANGED y
        \\        \/ y < N /\ y' = y + 1 /\ UNCHANGED x
        \\InvA == x + y <= 2 * N
        \\InvB == x <= N /\ y <= N
        \\InvBad == x + y < 2 * N
        \\====
    ;
    const head = "CONSTANT N = 20\nINIT Init\nNEXT Next\n";
    const base = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer gpa.free(base);
    const spec_path = try std.fs.path.join(gpa, &.{ base, "Two.tla" });
    defer gpa.free(spec_path);
    const cache_path = try std.fs.path.join(gpa, &.{ base, "cache_dir" });
    defer gpa.free(cache_path);
    const cached: types.CheckOptions = .{ .use_cache = true, .cache_dir = cache_path };
    const Step = struct {
        step: []const u8,
        cfg: []const u8,
        status: types.CheckStatus,
        distinct: u64,
    };
    const no_dl = "CHECK_DEADLOCK FALSE\n";
    const steps = [_]Step{
        // Populate (deadlock checking off: Stage 2 used to require it on).
        .{ .step = "1", .cfg = "INVARIANT InvA\n" ++ no_dl, .status = .ok, .distinct = 441 },
        // Invariant-only edit: Stage 2 hit re-checks the cached states.
        .{ .step = "1", .cfg = "INVARIANT InvB\n" ++ no_dl, .status = .ok, .distinct = 441 },
        // Violating edit: exact verdict and full shortest trace.
        .{ .step = "1", .cfg = "INVARIANT InvBad\n" ++ no_dl, .status = .invariant, .distinct = 0 },
        // Transition edit (STEP) changes the state space: Stage 2 must miss.
        .{ .step = "2", .cfg = "INVARIANT InvA\n" ++ no_dl, .status = .ok, .distinct = 231 },
        // Deadlock checking back on: the (N, N) state deadlocks, Stage 2 must not hide it.
        .{ .step = "2", .cfg = "INVARIANT InvA\n", .status = .deadlock, .distinct = 0 },
    };
    for (steps, 0..) |st, i| {
        const tla = try std.mem.replaceOwned(u8, gpa, spec, "STEP", st.step);
        defer gpa.free(tla);
        try tmp.dir.writeFile(io, .{ .sub_path = "Two.tla", .data = tla });
        const cfg = try std.mem.concat(gpa, u8, &.{ head, st.cfg });
        defer gpa.free(cfg);
        try tmp.dir.writeFile(io, .{ .sub_path = "Two.cfg", .data = cfg });
        var plain = check_file(gpa, io, spec_path, null, .{});
        defer plain.deinit(gpa);
        var hit = check_file(gpa, io, spec_path, null, cached);
        defer hit.deinit(gpa);
        try testing.expectEqual(st.status, hit.status);
        try testing.expectEqual(plain.status, hit.status);
        try testing.expectEqual(plain.distinct, hit.distinct);
        try testing.expectEqual(plain.depth, hit.depth);
        if (st.distinct > 0) try testing.expectEqual(st.distinct, hit.distinct);
        if (i == 0) try testing.expect(try cache_dir_has_stage2(io, tmp.dir));
        if (st.status == .invariant) {
            try testing.expectEqualStrings("InvBad", hit.violated_name.?);
            try testing.expectEqualStrings(plain.trace_text.?, hit.trace_text.?);
            try testing.expectEqual(plain.generated, hit.generated);
            try testing.expect(std.mem.indexOf(u8, hit.trace_text.?, "State 41:") != null);
        }
    }
}

test "pipeline: --auto-symmetry on a 6-element group matches the general tier (safe and buggy)" {
    const tla =
        \\---- MODULE SymMutex ----
        \\CONSTANT Procs
        \\VARIABLE pc
        \\Init == pc = [p \in Procs |-> "idle"]
        \\Try(p) == pc[p] = "idle" /\ pc' = [pc EXCEPT ![p] = "wait"]
        \\EnterSafe(p) == /\ pc[p] = "wait"
        \\                /\ \A q \in Procs : pc[q] # "cs"
        \\                /\ pc' = [pc EXCEPT ![p] = "cs"]
        \\EnterBug(p) == pc[p] = "wait" /\ pc' = [pc EXCEPT ![p] = "cs"]
        \\Exit(p) == pc[p] = "cs" /\ pc' = [pc EXCEPT ![p] = "idle"]
        \\NextSafe == \E p \in Procs : Try(p) \/ EnterSafe(p) \/ Exit(p)
        \\NextBug == \E p \in Procs : Try(p) \/ EnterBug(p) \/ Exit(p)
        \\Mutex == \A p, q \in Procs : (pc[p] = "cs" /\ pc[q] = "cs") => p = q
        \\====
    ;
    const procs = "CONSTANT Procs = {p1, p2, p3, p4, p5, p6}\nINIT Init\nINVARIANT Mutex\n";
    const Case = struct { cfg: []const u8, status: types.CheckStatus };
    const cases = [_]Case{
        .{ .cfg = procs ++ "NEXT NextSafe\n", .status = .ok },
        .{ .cfg = procs ++ "NEXT NextBug\n", .status = .invariant },
    };
    for (cases) |c| {
        var plain = check_text(tla, c.cfg, .{});
        defer plain.deinit(testing.allocator);
        const gen_opts: types.CheckOptions = .{
            .auto_symmetry = true,
            .tier_mode = .force_general,
        };
        var gen = check_text(tla, c.cfg, gen_opts);
        defer gen.deinit(testing.allocator);
        var fast = check_text(tla, c.cfg, .{ .auto_symmetry = true });
        defer fast.deinit(testing.allocator);
        try testing.expectEqual(c.status, plain.status);
        try testing.expectEqual(c.status, gen.status);
        try testing.expectEqual(c.status, fast.status);
        try testing.expect(fast.auto_sym_active and gen.auto_sym_active);
        if (c.status == .ok) {
            // 6! = 720 permutations: the packed tier only accepts via column canonicalization.
            try testing.expect(fast.used_bitpack);
            try testing.expectEqual(gen.distinct, fast.distinct);
            try testing.expectEqual(gen.generated, fast.generated);
            try testing.expect(fast.distinct < plain.distinct);
        } else {
            try testing.expectEqualStrings("Mutex", fast.violated_name.?);
            try testing.expectEqual(gen.depth, fast.depth);
            try testing.expect(fast.trace_text != null);
        }
    }
}

test "pipeline: --por with deadlock checking on matches unreduced verdicts and stays reduced" {
    const tla =
        \\---- MODULE PorDl ----
        \\EXTENDS Naturals
        \\CONSTANT K
        \\VARIABLES a, b, c, d
        \\StepA == a < K /\ a' = a + 1 /\ UNCHANGED <<b, c, d>>
        \\StepB == b < K /\ b' = b + 1 /\ UNCHANGED <<a, c, d>>
        \\StepC == c < K /\ c' = c + 1 /\ UNCHANGED <<a, b, d>>
        \\StepD == d < K /\ d' = d + 1 /\ UNCHANGED <<a, b, c>>
        \\Init == a = 0 /\ b = 0 /\ c = 0 /\ d = 0
        \\Next == StepA \/ StepB \/ StepC \/ StepD
        \\AInRange == a \in 0..K
        \\ANeverDone == a # K
        \\====
    ;
    const Case = struct { cfg: []const u8, status: types.CheckStatus };
    const k6 = "CONSTANT K = 6\nINIT Init\nNEXT Next\n";
    const cases = [_]Case{
        .{ .cfg = k6 ++ "INVARIANT AInRange\n", .status = .deadlock },
        .{ .cfg = k6 ++ "INVARIANT AInRange\nCHECK_DEADLOCK FALSE\n", .status = .ok },
        .{ .cfg = k6 ++ "INVARIANT ANeverDone\nCHECK_DEADLOCK FALSE\n", .status = .invariant },
    };
    for (cases) |c| {
        var plain = check_text(tla, c.cfg, .{});
        defer plain.deinit(testing.allocator);
        var red = check_text(tla, c.cfg, .{ .por = true });
        defer red.deinit(testing.allocator);
        try testing.expectEqual(c.status, plain.status);
        try testing.expectEqual(c.status, red.status);
        try testing.expect(red.por_active);
        if (c.status == .invariant) {
            try testing.expectEqualStrings("ANeverDone", red.violated_name.?);
            continue;
        }
        // 4 * K + 1 states along the ample path instead of (K + 1)^4.
        try testing.expectEqual(@as(u64, 25), red.distinct);
        try testing.expectEqual(@as(u64, 2401), plain.distinct);
    }
}

test "pipeline: named INSTANCE stdlib lookup and lazy set BagIn lookup do not panic or fail" {
    const gpa = testing.allocator;
    const io = testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{
        .sub_path = "InstStd.tla",
        .data = "---- MODULE InstStd ----\nEXTENDS FiniteSets\n====\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "RootInst.tla",
        .data =
        \\---- MODULE RootInst ----
        \\VARIABLES x, y
        \\x1 == INSTANCE InstStd
        \\Init == x = TRUE /\ y = TRUE
        \\Next == x' = ~x /\ y' = x1!IsFiniteSet({"S"})
        \\Inv == x => y
        \\====
        ,
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "RootInst.cfg",
        .data = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
    });
    const base = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer gpa.free(base);
    const inst_path = try std.fs.path.join(gpa, &.{ base, "RootInst.tla" });
    defer gpa.free(inst_path);

    for ([_]types.TierMode{ .auto, .force_general }) |tm| {
        var ri = check_file(gpa, io, inst_path, null, .{ .tier_mode = tm });
        defer ri.deinit(gpa);
        try testing.expectEqual(types.CheckStatus.ok, ri.status);
        try testing.expectEqual(@as(u64, 2), ri.distinct);
    }

    const bag_tla =
        \\---- MODULE BagLazyKey ----
        \\EXTENDS Bags
        \\VARIABLES x, y
        \\Init == x = TRUE /\ y = TRUE
        \\Next == x' = ~x /\ y' = BagIn([{"S"} -> {"S"}], [k \in {{[z \in {"Z"} |-> "Z"]}} |-> 1])
        \\Inv == x => y
        \\====
    ;
    var rb = check_text(bag_tla, "INIT Init\nNEXT Next\nINVARIANT Inv\n", .{});
    defer rb.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, rb.status);
    try testing.expectEqualStrings("Inv", rb.violated_name.?);
}

test "parameterized INSTANCE guards/invariants and nested lazy fcn_set filter across states" {
    const gpa = testing.allocator;
    const param_src =
        \\---- MODULE ParamInstRegression ----
        \\EXTENDS Naturals
        \\VARIABLES a, b
        \\Values == 0..2
        \\---- MODULE InnerChan ----
        \\CONSTANT Data
        \\VARIABLE channel
        \\TypeOK == channel \in Data
        \\Send(v) == channel < 2 /\ channel' = v
        \\====
        \\Pair(target) == INSTANCE InnerChan WITH Data <- Values, channel <- target
        \\Init == a = 0 /\ b = 0
        \\Next == \/ Pair(a)!Send(a + 1) /\ UNCHANGED b
        \\        \/ Pair(b)!Send(b + 1) /\ UNCHANGED a
        \\Inv == Pair(a)!TypeOK /\ Pair(b)!TypeOK
        \\====
    ;
    const cfg_src = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var rp = check_text(param_src, cfg_src, .{});
    defer rp.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, rp.status);
    try testing.expectEqual(@as(u64, 9), rp.distinct);

    const filter_src =
        \\---- MODULE NestedLazyFilter ----
        \\EXTENDS Naturals
        \\VARIABLES x
        \\Caps == [{1, 2} -> {n \in Nat : n > 0}]
        \\Init == x = 0
        \\Next == x' = (x + 2) % 6
        \\Inv == [i \in {1, 2} |-> x + i] \in Caps
        \\====
    ;
    var rf = check_text(filter_src, cfg_src, .{});
    defer rf.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, rf.status);
    try testing.expectEqual(@as(u64, 3), rf.distinct);
}

test "wave15: packed-row record-mode liveness and CSR SafetyMonitor parity" {
    const gpa = testing.allocator;
    const spec =
        \\---- MODULE Wave15PackedLive ----
        \\EXTENDS Naturals
        \\VARIABLES st, cnt
        \\P == {1, 2}
        \\vars == <<st, cnt>>
        \\Init == st = [p \in P |-> "init"] /\ cnt = 0
        \\Adv(p) ==
        \\  /\ st[p] = "init"
        \\  /\ st' = [st EXCEPT ![p] = "mid"]
        \\  /\ cnt' = cnt + 1
        \\Fin(p) ==
        \\  /\ st[p] = "mid"
        \\  /\ st' = [st EXCEPT ![p] = "done"]
        \\  /\ cnt' = cnt + 1
        \\Next == (\E p \in P : Adv(p) \/ Fin(p)) \/ (cnt >= 4 /\ UNCHANGED vars)
        \\SpecSafe == Init /\ [][Next]_vars
        \\Spec == SpecSafe /\ WF_vars(Next)
        \\SafeOk == [](st[1] = "done" => [](st[1] # "init"))
        \\SafeBad == [](st[1] = "mid" => [](st[1] # "done"))
        \\LiveOk == <>(st[1] = "done" /\ st[2] = "done")
        \\LiveBad == <>(st[1] = "never")
        \\====
    ;
    const cfg_safe_ok = "SPECIFICATION SpecSafe\nPROPERTY SafeOk\nCHECK_DEADLOCK FALSE\n";
    var sok1 = check_text(spec, cfg_safe_ok, .{ .tier_mode = .force_general, .workers = 1 });
    defer sok1.deinit(gpa);
    var sok4 = check_text(spec, cfg_safe_ok, .{ .tier_mode = .force_general, .workers = 4 });
    defer sok4.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, sok1.status);
    try testing.expectEqual(sok1.distinct, sok4.distinct);
    try testing.expectEqual(sok1.generated, sok4.generated);

    const cfg_ok =
        "SPECIFICATION Spec\nPROPERTY SafeOk\nPROPERTY LiveOk\nCHECK_DEADLOCK FALSE\n";
    var ok1 = check_text(spec, cfg_ok, .{ .tier_mode = .force_general, .workers = 1 });
    defer ok1.deinit(gpa);
    var ok4 = check_text(spec, cfg_ok, .{ .tier_mode = .force_general, .workers = 4 });
    defer ok4.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, ok1.status);
    try testing.expectEqual(ok1.status, ok4.status);
    try testing.expectEqual(ok1.distinct, ok4.distinct);
    try testing.expectEqual(ok1.generated, ok4.generated);

    const cfg_sb = "SPECIFICATION SpecSafe\nPROPERTY SafeBad\nCHECK_DEADLOCK FALSE\n";
    for ([_]u32{ 1, 4 }) |w| {
        var r = check_text(spec, cfg_sb, .{ .tier_mode = .force_general, .workers = w });
        defer r.deinit(gpa);
        try testing.expectEqual(types.CheckStatus.invariant, r.status);
        try testing.expect(r.safety_temporal);
        try testing.expectEqualStrings("SafeBad", r.violated_name.?);
        try testing.expect(r.trace_text != null and r.trace_text.?.len > 0);
    }

    const cfg_lb = "SPECIFICATION Spec\nPROPERTY LiveBad\nCHECK_DEADLOCK FALSE\n";
    for ([_]u32{ 1, 4 }) |w| {
        var r = check_text(
            spec,
            cfg_lb,
            .{ .tier_mode = .force_general, .workers = w, .diff_trace = true },
        );
        defer r.deinit(gpa);
        try testing.expectEqual(types.CheckStatus.property, r.status);
        try testing.expect(r.loop_to != null);
        try testing.expect(r.trace_text != null and r.trace_text.?.len > 0);
    }

    // Mid-BFS shape_mismatch fallback in packed record mode preserves liveness verdicts.
    const fb_spec =
        \\---- MODULE Wave15PackedLiveFb ----
        \\EXTENDS Naturals
        \\VARIABLES box, step
        \\vars == <<box, step>>
        \\Init == box = <<0, 1>> /\ step = 0
        \\Next ==
        \\  \/ (step = 0 /\ step' = 1 /\ box' = <<1, 2>>)
        \\  \/ (step = 1 /\ step' = 2 /\ box' = [a |-> 2, b |-> 3])
        \\  \/ (step = 2 /\ UNCHANGED vars)
        \\Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
        \\LiveOk == <>(step = 2)
        \\LiveBad == <>(step = 9)
        \\====
    ;
    var fb_ok = check_text(
        fb_spec,
        "SPECIFICATION Spec\nPROPERTY LiveOk\nCHECK_DEADLOCK FALSE\n",
        .{ .tier_mode = .force_general, .workers = 4 },
    );
    defer fb_ok.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, fb_ok.status);
    try testing.expectEqual(@as(u64, 3), fb_ok.distinct);

    var fb_bad = check_text(
        fb_spec,
        "SPECIFICATION Spec\nPROPERTY LiveBad\nCHECK_DEADLOCK FALSE\n",
        .{ .tier_mode = .force_general, .workers = 4 },
    );
    defer fb_bad.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.property, fb_bad.status);
    try testing.expect(fb_bad.loop_to != null);
}

test "wave16: packed liveness ENABLED fallback safety and plain ENABLED A" {
    const gpa = testing.allocator;
    // Regression for ElevatorLiveMed ReleaseSafe panic (packed_graph != null + ENABLED fallback)
    // and plain `ENABLED A` without `<<A>>_vars` in temporal properties (Mongo_RaftMongo).
    const spec =
        \\---- MODULE Wave16PackedLiveEnabled ----
        \\EXTENDS Integers
        \\VARIABLES st, done
        \\vars == <<st, done>>
        \\Step ==
        \\  /\ ~done
        \\  /\ st' = [st EXCEPT !.v = IF st.v < 2 THEN st.v + 1 ELSE st.v]
        \\  /\ done' = (st.v = 2)
        \\Init == st = [v |-> 0] /\ done = FALSE
        \\Next == Step \/ (done /\ UNCHANGED vars)
        \\Spec == Init /\ [][Next]_vars /\ WF_vars(Step)
        \\LiveOk == <>(\neg ENABLED Step)
        \\LiveBad == <>(st.v = 9)
        \\====
    ;
    for ([_]u32{ 1, 4 }) |w| {
        var ok = check_text(
            spec,
            "SPECIFICATION Spec\nPROPERTY LiveOk\nCHECK_DEADLOCK FALSE\n",
            .{ .tier_mode = .force_general, .workers = w },
        );
        defer ok.deinit(gpa);
        try testing.expectEqual(types.CheckStatus.ok, ok.status);
        try testing.expectEqual(@as(u64, 4), ok.distinct);

        var bad = check_text(
            spec,
            "SPECIFICATION Spec\nPROPERTY LiveBad\nCHECK_DEADLOCK FALSE\n",
            .{ .tier_mode = .force_general, .workers = w },
        );
        defer bad.deinit(gpa);
        try testing.expectEqual(types.CheckStatus.property, bad.status);
        try testing.expect(bad.loop_to != null);
    }
}

test "wave17: parallel multi-group liveness deterministic parity and fault-tolerant atom bits" {
    const gpa = testing.allocator;
    const spec =
        \\---- MODULE Wave17ParallelLiveness ----
        \\EXTENDS Integers
        \\VARIABLES x, y
        \\vars == <<x, y>>
        \\N == 1..4
        \\Step(i) ==
        \\  /\ x = i
        \\  /\ y' = i
        \\  /\ x' = IF i < 4 THEN i + 1 ELSE 1
        \\Init == x = 1 /\ y = 0
        \\Next == \E i \in N : Step(i)
        \\Spec == Init /\ [][Next]_vars /\ \A i \in N : WF_vars(Step(i))
        \\LiveOk == \A i \in N : (x = i) ~> (y = i)
        \\LiveBad ==
        \\  /\ \A i \in 1..2 : (x = i) ~> (y = i)
        \\  /\ \A i \in 3..4 : (x = i) ~> (y = 9)
        \\====
    ;
    var ok1 = check_text(
        spec,
        "SPECIFICATION Spec\nPROPERTY LiveOk\nCHECK_DEADLOCK FALSE\n",
        .{ .tier_mode = .force_general, .workers = 1 },
    );
    defer ok1.deinit(gpa);
    var ok4 = check_text(
        spec,
        "SPECIFICATION Spec\nPROPERTY LiveOk\nCHECK_DEADLOCK FALSE\n",
        .{ .tier_mode = .force_general, .workers = 4 },
    );
    defer ok4.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, ok1.status);
    try testing.expectEqual(types.CheckStatus.ok, ok4.status);
    try testing.expectEqual(ok1.distinct, ok4.distinct);

    var bad1 = check_text(
        spec,
        "SPECIFICATION Spec\nPROPERTY LiveBad\nCHECK_DEADLOCK FALSE\n",
        .{ .tier_mode = .force_general, .workers = 1 },
    );
    defer bad1.deinit(gpa);
    var bad4 = check_text(
        spec,
        "SPECIFICATION Spec\nPROPERTY LiveBad\nCHECK_DEADLOCK FALSE\n",
        .{ .tier_mode = .force_general, .workers = 4 },
    );
    defer bad4.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.property, bad1.status);
    try testing.expectEqual(types.CheckStatus.property, bad4.status);
    try testing.expectEqual(bad1.loop_to, bad4.loop_to);
    try testing.expectEqualStrings(bad1.trace_text.?, bad4.trace_text.?);
}

test "wave18: packed symmetry FlatSlotSym, depth demotion, and 1-field record 2D TypeOK parity" {
    const gpa = testing.allocator;
    const spec =
        \\---- MODULE Wave18PackedSym ----
        \\EXTENDS Integers, TLC
        \\CONSTANTS N, V
        \\VARIABLES tbl, bag, shape
        \\Sym == Permutations(N) \cup Permutations(V)
        \\Init ==
        \\  /\ tbl = [n \in N |-> [v |-> CHOOSE x \in V : TRUE]]
        \\  /\ bag = {}
        \\  /\ shape = [n \in N |-> 0]
        \\Step(n, v) ==
        \\  /\ tbl' = [tbl EXCEPT ![n].v = v]
        \\  /\ bag' = IF n \in bag THEN bag \ {n} ELSE bag \cup {n}
        \\  /\ shape' = IF shape = [k \in N |-> 0] THEN [n |-> v] ELSE [k \in N |-> 1]
        \\Next == \E n \in N, v \in V : Step(n, v)
        \\TypeOK ==
        \\  /\ \A n \in N : tbl[n] \in [v : V]
        \\  /\ bag \subseteq N
        \\BadInv == \A n \in N : tbl[n].v # CHOOSE x \in V : TRUE
        \\====
    ;
    const cfg_ok = "CONSTANTS N = {n1, n2, n3}\n V = {v1, v2}\nSYMMETRY Sym\n" ++
        "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    var r1 = check_text(spec, cfg_ok, .{ .tier_mode = .force_general, .workers = 1 });
    defer r1.deinit(gpa);
    var r4 = check_text(spec, cfg_ok, .{ .tier_mode = .force_general, .workers = 4 });
    defer r4.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, r1.status);
    try testing.expectEqual(types.CheckStatus.ok, r4.status);
    try testing.expectEqual(r1.distinct, r4.distinct);
    try testing.expect(r1.distinct > 10);

    const cfg_bad = "CONSTANTS N = {n1, n2}\n V = {v1, v2}\nSYMMETRY Sym\n" ++
        "INIT Init\nNEXT Next\nINVARIANT BadInv\n";
    var rb = check_text(spec, cfg_bad, .{ .tier_mode = .force_general, .workers = 4 });
    defer rb.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, rb.status);
}

test "wave18: 18-variable WF liveness and multi-SF Streett pruning pass and fail parity" {
    const gpa = testing.allocator;
    const spec18 =
        \\---- MODULE Wave18Live18Vars ----
        \\EXTENDS Integers
        \\VARIABLES v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
        \\vars == <<v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17>>
        \\Init == v0=0 /\ v1=0 /\ v2=0 /\ v3=0 /\ v4=0 /\ v5=0 /\ v6=0 /\ v7=0 /\ v8=0
        \\     /\ v9=0 /\ v10=0 /\ v11=0 /\ v12=0 /\ v13=0 /\ v14=0 /\ v15=0 /\ v16=0 /\ v17=0
        \\Inc == v0 < 3 /\ v0' = v0 + 1
        \\    /\ UNCHANGED <<v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17>>
        \\Done == v0 = 3 /\ UNCHANGED vars
        \\Next == Inc \/ Done
        \\Spec == Init /\ [][Next]_vars /\ WF_vars(Inc)
        \\LiveOk == <>(v0 = 3)
        \\LiveBad == <>(v0 = 9)
        \\====
    ;
    for ([_]u32{ 1, 4 }) |w| {
        var ok = check_text(
            spec18,
            "SPECIFICATION Spec\nPROPERTY LiveOk\n",
            .{ .tier_mode = .force_general, .workers = w },
        );
        defer ok.deinit(gpa);
        try testing.expectEqual(types.CheckStatus.ok, ok.status);
        try testing.expectEqual(@as(u64, 4), ok.distinct);
        var bad = check_text(
            spec18,
            "SPECIFICATION Spec\nPROPERTY LiveBad\n",
            .{ .tier_mode = .force_general, .workers = w },
        );
        defer bad.deinit(gpa);
        try testing.expectEqual(types.CheckStatus.property, bad.status);
    }

    const spec_sf =
        \\---- MODULE Wave18MultiSF ----
        \\EXTENDS Integers
        \\VARIABLES g, d
        \\vars == <<g, d>>
        \\K == 1..10
        \\Init == g = 0 /\ d = FALSE
        \\Flip == ~d /\ g' = (g + 1) % 2 /\ UNCHANGED d
        \\Hit(k) == ~d /\ g = 1 /\ k = 1 /\ d' = TRUE /\ UNCHANGED g
        \\Idle == d /\ UNCHANGED vars
        \\Next == Flip \/ (\E k \in K : Hit(k)) \/ Idle
        \\SpecOk == Init /\ [][Next]_vars /\ WF_vars(Flip) /\ \A k \in K : SF_vars(Hit(k))
        \\SpecBad == Init /\ [][Next]_vars /\ WF_vars(Flip) /\ \A k \in 2..10 : SF_vars(Hit(k))
        \\Done == <>d
        \\====
    ;
    for ([_]u32{ 1, 4 }) |w| {
        var ok = check_text(
            spec_sf,
            "SPECIFICATION SpecOk\nPROPERTY Done\n",
            .{ .tier_mode = .force_general, .workers = w },
        );
        defer ok.deinit(gpa);
        try testing.expectEqual(types.CheckStatus.ok, ok.status);
        var bad = check_text(
            spec_sf,
            "SPECIFICATION SpecBad\nPROPERTY Done\n",
            .{ .tier_mode = .force_general, .workers = w },
        );
        defer bad.deinit(gpa);
        try testing.expectEqual(types.CheckStatus.property, bad.status);
        try testing.expect(bad.loop_to != null and bad.loop_to.? >= 0);
    }
}

test "wave23: initial-state tableau pruning and P => []Q decomposition parity" {
    const gpa = testing.allocator;
    const spec =
        \\---- MODULE Wave23InitPrune ----
        \\EXTENDS Integers
        \\VARIABLES x, mode
        \\vars == <<x, mode>>
        \\Init == mode \in {0, 1, 2, 3} /\ x = mode
        \\Step == /\ x < 6
        \\        /\ x' = IF mode = 0 THEN (IF x < 2 THEN x + 1 ELSE x) ELSE x + 1
        \\        /\ UNCHANGED mode
        \\Next == Step \/ UNCHANGED vars
        \\Spec == Init /\ [][Next]_vars /\ WF_vars(Step)
        \\SafeOk == (mode = 0) => [](x <= 2)
        \\DeadLive == (mode = 1) => <>(x >= 1)
        \\SafeBad == (mode = 2) => [](x <= 3)
        \\LiveBad == (mode = 0) => <>(x = 5)
        \\====
    ;
    for ([_]u32{ 1, 4 }) |w| {
        var ok = check_text(
            spec,
            "SPECIFICATION Spec\nPROPERTIES SafeOk DeadLive\n",
            .{ .tier_mode = .force_general, .workers = w },
        );
        defer ok.deinit(gpa);
        try testing.expectEqual(types.CheckStatus.ok, ok.status);
        try testing.expectEqual(@as(u64, 18), ok.distinct);

        var bad_safe = check_text(
            spec,
            "SPECIFICATION Spec\nPROPERTIES SafeBad DeadLive\n",
            .{ .tier_mode = .force_general, .workers = w },
        );
        defer bad_safe.deinit(gpa);
        try testing.expectEqual(types.CheckStatus.property, bad_safe.status);
        try testing.expectEqual(@as(u64, 18), bad_safe.distinct);

        var bad_live = check_text(
            spec,
            "SPECIFICATION Spec\nPROPERTIES SafeOk LiveBad\n",
            .{ .tier_mode = .force_general, .workers = w },
        );
        defer bad_live.deinit(gpa);
        try testing.expectEqual(types.CheckStatus.property, bad_live.status);
        try testing.expect(bad_live.loop_to != null);
    }
}

test "wave25: FuzzTLA action subscripts, ENABLED in Init/UNCHANGED, temporal" {
    const gpa = testing.allocator;
    const spec =
        \\---- MODULE Wave25FuzzTemporal ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0 /\ ENABLED (x' = 1) /\ ENABLED (UNCHANGED x)
        \\Step == x < 2 /\ x' = x + 1
        \\Next == Step \/ UNCHANGED x
        \\SpecConst == Init /\ [][Next]_TRUE /\ WF_FALSE(Step) /\ SF_TRUE(Step)
        \\SpecFair == Init /\ [][Next]_x /\ WF_x(Step)
        \\DoubleNeg == ~~<>(x = 2)
        \\AngleSC == [][~<<FALSE /\ (1 \div 0 = 0)>>_x]_x
        \\BoxConj == <>([] (x >= 0) /\ [] (x <= 2))
        \\====
    ;
    // Constant action subscripts TRUE/FALSE make WF/SF vacuous (tlx-001 parity).
    var bad = check_text(
        spec,
        "SPECIFICATION SpecConst\nPROPERTIES DoubleNeg AngleSC BoxConj\n",
        .{ .tier_mode = .force_general },
    );
    defer bad.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.property, bad.status);

    var ok = check_text(
        spec,
        "SPECIFICATION SpecFair\nPROPERTIES DoubleNeg AngleSC BoxConj\n",
        .{ .tier_mode = .force_general },
    );
    defer ok.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, ok.status);
    try testing.expectEqual(@as(u64, 3), ok.distinct);
}

test "wave25: FuzzTLA lazy EXCEPT, DOMAIN, empty fcn-set, CASE, AntiFunction" {
    const gpa = testing.allocator;
    const spec =
        \\---- MODULE Wave25FuzzValues ----
        \\EXTENDS Integers, Sequences, Functions
        \\VARIABLE x
        \\LazyDom == DOMAIN [[i \in Nat |-> i] EXCEPT ![0] = 1] = Nat
        \\TupleDom == DOMAIN (<<[i \in Nat |-> i]>>[1]) = Nat
        \\EmptyFcn == ([{} -> {}] = {[i \in {} |-> i]}) /\ ([{1} -> {}] = {})
        \\CaseMulti == (CASE TRUE -> 1 [] TRUE -> 2) \in {1, 2}
        \\RecInj == IsInjective([a |-> 1, b |-> 2]) /\ ~IsInjective([a |-> 1, b |-> 1])
        \\RecAnti == AntiFunction([a |-> 1, b |-> 2])[2] = "b"
        \\UserEq == ({} = Seq({}) \cap {1}) /\ (0 \in Nat) /\ (Nat = Nat)
        \\Init == x = 0 /\ LazyDom /\ TupleDom /\ EmptyFcn /\ CaseMulti /\
        \\        RecInj /\ RecAnti /\ UserEq
        \\Next == x' = x
        \\====
    ;
    var ok = check_text(spec, "INIT Init\nNEXT Next\n", .{ .tier_mode = .force_general });
    defer ok.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, ok.status);

    var zero_pow = check_text(
        "---- MODULE ZP ----\nEXTENDS Naturals\nVARIABLE x\n" ++
            "Init == x = 0 ^ 0\nNext == x' = x\n====\n",
        "INIT Init\nNEXT Next\n",
        .{ .tier_mode = .force_general },
    );
    defer zero_pow.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.runtime_error, zero_pow.status);

    var no_arm = check_text(
        "---- MODULE NoArm ----\nVARIABLE x\nInit == x = (CASE FALSE -> 1)\nNext == x' = x\n====\n",
        "INIT Init\nNEXT Next\n",
        .{ .tier_mode = .force_general },
    );
    defer no_arm.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.runtime_error, no_arm.status);

    var big_int = check_text(
        "---- MODULE BigInt ----\nVARIABLE x\nInit == x = 2147483648\nNext == x' = x\n====\n",
        "INIT Init\nNEXT Next\n",
        .{ .tier_mode = .force_general },
    );
    defer big_int.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.runtime_error, big_int.status);

    var lbl_exc = check_text(
        "---- MODULE LblExc ----\nVARIABLE x\n" ++
            "Init == x = [[i \\in {1} |-> 0] EXCEPT ![1] = L:: 1]\nNext == x' = x\n====\n",
        "INIT Init\nNEXT Next\n",
        .{ .tier_mode = .force_general },
    );
    defer lbl_exc.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.parse_error, lbl_exc.status);
}

test "wave25: E4200-E4203 duplicate, shadowing, and unknown operator errors" {
    const gpa = testing.allocator;
    const cases = [_][]const u8{
        "---- MODULE DupDef ----\nVARIABLE x\nA == 1\nA == 2\n" ++
            "Init == x = A\nNext == x' = x\n====\n",
        "---- MODULE ShadowP ----\nVARIABLE x\nA(x) == x = 1\n" ++
            "Init == x = 0\nNext == x' = x\n====\n",
        "---- MODULE ShadowQ ----\nVARIABLE y\nA(x) == \\E x \\in {1} : x = 1\n" ++
            "Init == y = 0 /\\ A(1)\nNext == y' = y\n====\n",
        "---- MODULE UnkId ----\nVARIABLE x\nInit == x = MissingOp\nNext == x' = x\n====\n",
        "---- MODULE UnkAlias ----\nVARIABLE x\n---- MODULE Sub ----\nOk == 1\n====\n" ++
            "S == INSTANCE Sub\nInit == x = S!NoSuchOp\nNext == x' = x\n====\n",
    };
    for (cases) |src| {
        var r = check_text(src, "INIT Init\nNEXT Next\n", .{ .tier_mode = .force_general });
        defer r.deinit(gpa);
        try testing.expectEqual(types.CheckStatus.parse_error, r.status);
    }
}

test "wave25: TLC 1.8 named THEOREM/LEMMA/PROPOSITION/COROLLARY in cfg" {
    const gpa = testing.allocator;
    const spec =
        \\---- MODULE Wave25Theorems ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = (x + 1) % 3
        \\Spec == Init /\ [][Next]_x /\ WF_x(Next)
        \\LEMMA SafeInv == x < 3
        \\PROPOSITION BadInv == x < 2
        \\THEOREM SafeProp == Spec => [](x < 3)
        \\COROLLARY LiveProp == Spec => <>(x = 2)
        \\THEOREM PlainProp == [](x >= 0)
        \\THEOREM SeqThm == ASSUME TRUE PROVE x >= 0
        \\====
    ;
    var ok = check_text(
        spec,
        "SPECIFICATION Spec\nINVARIANT SafeInv\nPROPERTIES SafeProp LiveProp PlainProp\n",
        .{ .tier_mode = .force_general },
    );
    defer ok.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, ok.status);

    var bad_inv = check_text(
        spec,
        "SPECIFICATION Spec\nINVARIANT BadInv\n",
        .{ .tier_mode = .force_general },
    );
    defer bad_inv.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, bad_inv.status);

    var bad_seq = check_text(
        spec,
        "SPECIFICATION Spec\nPROPERTY SeqThm\n",
        .{ .tier_mode = .force_general },
    );
    defer bad_seq.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.config_error, bad_seq.status);
}

test "wave25: TLC 1.8 primed subseteq in Init, Next, and ENABLED" {
    const gpa = testing.allocator;
    const spec =
        \\---- MODULE Wave25PrimedSub ----
        \\EXTENDS FiniteSets
        \\VARIABLES s, empty_ok
        \\Init == s \subseteq {1, 2} /\ empty_ok = ENABLED (s' \subseteq {})
        \\Next == /\ s' \subseteq {1, 2}
        \\        /\ empty_ok' = (s' \subseteq {1, 2} /\ ENABLED (s' \subseteq {1}))
        \\Inv == s \subseteq {1, 2} /\ empty_ok
        \\====
    ;
    var ok = check_text(spec, "INIT Init\nNEXT Next\nINVARIANT Inv\n", .{});
    defer ok.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, ok.status);
    try testing.expectEqual(@as(u64, 4), ok.distinct);
}

test "wave25: TLC 1.8 RECURSIVE operators in liveness properties" {
    const gpa = testing.allocator;
    const spec =
        \\---- MODULE Wave25RecLive ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = (x + 1) % 3
        \\Spec == Init /\ [][Next]_x /\ WF_x(Next)
        \\RECURSIVE Sum(_)
        \\Sum(n) == IF n = 0 THEN 0 ELSE n + Sum(n - 1)
        \\RECURSIVE AllHit(_)
        \\AllHit(n) == IF n = 0 THEN <>(x = 0) ELSE <>(x = n) /\ AllHit(n - 1)
        \\OkProp == AllHit(2) /\ [](Sum(x) <= 3)
        \\BadProp == AllHit(3)
        \\====
    ;
    var ok = check_text(
        spec,
        "SPECIFICATION Spec\nPROPERTY OkProp\n",
        .{ .tier_mode = .force_general },
    );
    defer ok.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, ok.status);

    var bad = check_text(
        spec,
        "SPECIFICATION Spec\nPROPERTY BadProp\n",
        .{ .tier_mode = .force_general },
    );
    defer bad.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.property, bad.status);
}

test "wave25: TLC 1.8 TLCSet exit, TLCGet generated, and BFS/simulate stats" {
    const gpa = testing.allocator;
    const bfs_spec =
        \\---- MODULE Wave25BfsStats ----
        \\EXTENDS Naturals, TLC
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = x + 1 /\ (x < 4 \/ TLCSet("exit", TRUE))
        \\Inv == LET st == TLCGet("stats") IN
        \\       /\ TLCGet("generated") = st.generated
        \\       /\ TLCGet("config").mode = "bfs"
        \\       /\ {"queue", "distinct", "initial", "generated", "diameter",
        \\           "duration", "worker", "traces"} \subseteq DOMAIN st
        \\====
    ;
    var bfs = check_text(bfs_spec, "INIT Init\nNEXT Next\nINVARIANT Inv\n", .{});
    defer bfs.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, bfs.status);
    try testing.expect(bfs.distinct <= 8);

    const sim_spec =
        \\---- MODULE Wave25SimStats ----
        \\EXTENDS Naturals, TLC
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = (x + 1) % 3
        \\Inv == LET st == TLCGet("stats") IN
        \\       /\ TLCGet("generated") = st.generated
        \\       /\ TLCGet("config").mode = "simulate"
        \\       /\ {"traces", "duration", "generated", "behavior", "worker",
        \\           "distinct", "distinctvalues", "retries", "actions",
        \\           "levelmean", "levelvariance"} \subseteq DOMAIN st
        \\       /\ {"id", "actions"} \subseteq DOMAIN st.behavior
        \\       /\ IF st.traces >= 2 THEN TLCSet("exit", TRUE) ELSE TRUE
        \\====
    ;
    var sim = check_text(
        sim_spec,
        "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        .{ .simulate = true, .sim_num = 50, .sim_depth = 5, .sim_seed = 7 },
    );
    defer sim.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, sim.status);
}

test "wave25: empty-graph temporal safety and nested raw singleton set membership" {
    const gpa = testing.allocator;
    const empty_spec =
        \\---- MODULE Wave25EmptyLive ----
        \\VARIABLE x
        \\Init == x \in {}
        \\Next == x' = x
        \\Spec == Init /\ [][Next]_x
        \\Prop == [](x = 0)
        \\====
    ;
    var ok1 = check_text(
        empty_spec,
        "SPECIFICATION Spec\nPROPERTY Prop\n",
        .{ .tier_mode = .force_general },
    );
    defer ok1.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, ok1.status);
    try testing.expectEqual(@as(u64, 0), ok1.distinct);

    const raw_spec =
        \\---- MODULE Wave25RawSingleton ----
        \\VARIABLE s
        \\Init == s \in {{<<TRUE>>, <<FALSE>>}}
        \\Next == s' = s
        \\Inv == s \in {{<<TRUE>>, <<FALSE>>}}
        \\====
    ;
    var ok2 = check_text(
        raw_spec,
        "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        .{ .tier_mode = .force_general },
    );
    defer ok2.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, ok2.status);
    try testing.expectEqual(@as(u64, 1), ok2.distinct);
}

/// The FuzzTLA probe module of the w29 findings, with `defs` before `Init`.
fn w29_check(defs: []const u8) types.CheckResult {
    assert(defs.len > 0);
    assert(defs.len < 4096);
    var buf: [4608]u8 = undefined;
    const tla = std.fmt.bufPrint(&buf,
        \\---- MODULE FuzzInput ----
        \\EXTENDS Integers, Apalache
        \\VARIABLE x
        \\{s}
        \\Init == x = 0
        \\Next == x' = x
        \\Spec == Init /\ [][Next]_x
        \\====
        \\
    , .{defs}) catch unreachable;
    return check_text(tla, "SPECIFICATION Spec\nINVARIANT Inv\n", .{ .workers = 1 });
}

test "w29 F1: an operator ignoring its state-level argument is checked per state" {
    const gpa = testing.allocator;
    var r = w29_check("Op(p) == FALSE\nInv == Op(x)");
    defer r.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, r.status);
    try testing.expectEqual(@as(u8, 12), r.exit_code());
    var nested = w29_check("Op(p) == FALSE\nWrap(q) == Op(q)\nInv == Wrap(x + 1)");
    defer nested.deinit(gpa);
    try testing.expectEqual(@as(u8, 12), nested.exit_code());
    // Constant arguments keep the invariant constant-level: TLC's "is equal to FALSE".
    var constant = w29_check("Op(p) == FALSE\nInv == Op(1)");
    defer constant.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.config_error, constant.status);
    try testing.expect(std.mem.indexOf(u8, constant.message.?, "equal to FALSE") != null);
}

test "w29 F2: CASE is a function-constructor domain without parentheses" {
    const gpa = testing.allocator;
    var r = w29_check("Inv == [a \\in CASE TRUE -> {1, 2} |-> a][1] = 1");
    defer r.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, r.status);
    var other = w29_check("Inv == [a \\in CASE FALSE -> {1} [] OTHER -> {1, 2} |-> a][2] = 2");
    defer other.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, other.status);
    var fail = w29_check("Inv == [a \\in CASE TRUE -> {1, 2} |-> a][1] = x + 2");
    defer fail.deinit(gpa);
    try testing.expectEqual(@as(u8, 12), fail.exit_code());
}

fn w29_expect_too_big(defs: []const u8) !void {
    assert(defs.len > 0);
    var r = w29_check(defs);
    defer r.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.runtime_error, r.status);
    try testing.expectEqual(@as(u8, 255), r.exit_code());
    const too_big = "TLC can't handle a number this big.";
    try testing.expect(std.mem.startsWith(u8, r.message.?, too_big));
}

test "w29 F4/F6: integer literals outside TLC's range fail at load time with exit 255" {
    try w29_expect_too_big("Inv == IF FALSE THEN 2147483648 > 0 ELSE TRUE");
    try w29_expect_too_big("Inv == IF FALSE THEN -2147483648 > 0 ELSE TRUE");
    try w29_expect_too_big("Inv == CASE FALSE -> 2147483648 > 0 [] OTHER -> TRUE");
    try w29_expect_too_big("Unused == 4294967296\nInv == TRUE");
    try w29_expect_too_big("Inv == x < 9223372036854775808");
    try w29_expect_too_big("Inv == x > -9223372036854775808");
    try w29_expect_too_big("Inv == x < 850884247036052841491");
    try w29_expect_too_big("Inv == x < \\hFFFFFFFFFFFFFFFFFFFF");
    var edge = w29_check("Inv == x > -2147483647 /\\ x < 2147483647");
    defer edge.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, edge.status);
}

test "w29 F5: ApaFoldSet and ApaFoldSeqLeft never force an ignored accumulator" {
    const gpa = testing.allocator;
    const cases = [_][]const u8{
        "L(a, b) == TRUE\nInv == ApaFoldSeqLeft(L, CHOOSE y \\in {1}: FALSE, <<1>>)",
        "L(a, b) == TRUE\nInv == ApaFoldSet(L, CHOOSE y \\in {1}: FALSE, {1})",
        "L(a, b) == TRUE\nInv == ApaFoldSeqLeft(L, 1 \\div 0, <<1>>)",
        "L(a, b) == IF b = 2 THEN TRUE ELSE 1 \\div 0\nInv == ApaFoldSeqLeft(L, 0, <<1, 2>>)",
        "Add(a, b) == a + b\nInv == /\\ ApaFoldSet(Add, x, 1..300) = 45150\n" ++
            "       /\\ ApaFoldSeqLeft(Add, 1, <<2, 3, 4>>) = 10",
        "C(a, b) == a * 10 + b\nInv == ApaFoldSeqLeft(C, 1, <<2, 3, 4>>) = 1234",
    };
    for (cases) |defs| {
        var r = w29_check(defs);
        defer r.deinit(gpa);
        try testing.expectEqual(types.CheckStatus.ok, r.status);
    }
    // With nothing to fold, the result is the initial value itself: TLC evaluates it (75).
    var empty = w29_check(
        "L(a, b) == TRUE\nInv == ApaFoldSeqLeft(L, CHOOSE y \\in {1}: FALSE, <<>>)",
    );
    defer empty.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.runtime_error, empty.status);
    try testing.expectEqual(@as(u8, 75), empty.exit_code());
}

test "w29 F3: the parse error of a module with 45+ definitions names the module" {
    const gpa = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(gpa);
    try text.appendSlice(gpa, "---- MODULE FuzzInput ----\nEXTENDS Integers\nVARIABLE x\n");
    var k: u32 = 1;
    while (k <= 45) : (k += 1) try text.print(gpa, "D{d} == {d}\n", .{ k, k });
    try text.appendSlice(gpa, "Init == x = 0\nNext == x' = x\nInv == [a \\in {1} |-> ]\n====\n");
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "FuzzInput.tla", .data = text.items });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "FuzzInput.cfg", .data = "INIT Init\n" });
    const parts = [_][]const u8{ ".zig-cache", "tmp", &tmp.sub_path, "FuzzInput.tla" };
    const path = try std.fs.path.join(gpa, &parts);
    defer gpa.free(path);
    var r = check_path(path, .{});
    defer r.deinit(gpa);
    try testing.expectEqual(@as(u8, 150), r.exit_code());
    const want = "Could not load module FuzzInput at line 52, column 1: ExpectedExpression.";
    try testing.expectEqualStrings(want, r.message.?);
}

test "w29 lazy Apalache/Variants/Option defs never force unused defaults" {
    const gpa = testing.allocator;
    const lazy_ok =
        \\---- MODULE LazyVar ----
        \\EXTENDS Integers, FiniteSets, Apalache, Variants, Option
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = x
        \\Spec == Init /\ [][Next]_x
        \\L(a, b) == TRUE
        \\Inv ==
        \\  /\ VariantGetOrElse("TagA", Variant("TagA", TRUE), 1 \div 0)
        \\  /\ VariantGetOrElse("TagB", Variant("TagB", 7),
        \\       VariantGetUnsafe("Nope", Variant("Other", 1))) = 7
        \\  /\ OptionGetOrElse(Some(5), 1 \div 0) = 5
        \\  /\ Gen(1 \div 0) = {}
        \\  /\ Repeat(L, 2, 1 \div 0)
        \\====
    ;
    var ok = check_text(lazy_ok, "SPECIFICATION Spec\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n", .{});
    defer ok.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, ok.status);

    // Regression for FuzzTLA 1f66f018: constant-FALSE PROPERTY under VariantGetOrElse must
    // reject at setup (151) instead of swallowing an eager default error and hitting Inv (12).
    const lazy_prop =
        \\---- MODULE LazyProp ----
        \\EXTENDS Integers, FiniteSets, Variants
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = x
        \\Spec == Init /\ [][Next]_x
        \\Inv == ENABLED FALSE
        \\Fairness == TRUE
        \\Prop == VariantGetOrElse("Tag7", Variant("Tag7", FALSE), ~IsFiniteSet(Int))
        \\Liveness == Fairness => Prop
        \\====
    ;
    var prop_fail = check_text(
        lazy_prop,
        "SPECIFICATION Spec\nINVARIANT Inv\nPROPERTY Liveness\nCHECK_DEADLOCK FALSE\n",
        .{},
    );
    defer prop_fail.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.config_error, prop_fail.status);
    try testing.expectEqual(@as(u8, 151), prop_fail.exit_code());
}

fn w30_check(defs: []const u8, cfg_extra: []const u8) types.CheckResult {
    assert(defs.len > 0);
    assert(defs.len < 4096);
    var buf: [4096]u8 = undefined;
    const spec = std.fmt.bufPrint(
        &buf,
        "---- MODULE W30 ----\nEXTENDS Integers, Sequences, FiniteSets\n" ++
            "VARIABLES x, step\n{s}\n====\n",
        .{defs},
    ) catch unreachable;
    var cbuf: [512]u8 = undefined;
    const cfg = std.fmt.bufPrint(
        &cbuf,
        "SPECIFICATION Spec\nCHECK_DEADLOCK FALSE\n{s}",
        .{cfg_extra},
    ) catch unreachable;
    return check_text(spec, cfg, .{ .workers = 1 });
}

test "wave30: miss_1..3/7 property constant check, tlc_bound level, and temporal IF fallback" {
    const gpa = testing.allocator;
    const base =
        "Init == x = FALSE /\\ step = 0\n" ++
        "Next == (step < 2 /\\ x' = FALSE /\\ step' = step + 1) \\/ UNCHANGED <<x, step>>\n" ++
        "Spec == Init /\\ [][Next]_<<x, step>>\nInv == x\n";
    const cfg = "INVARIANT Inv\nPROPERTY Prop\n";

    // miss_1/miss_2: IF with LET mentioning state var is state-level under tlc_bound.
    var m2 = w30_check(base ++ "Prop == IF LET L == step IN FALSE THEN x ELSE FALSE", cfg);
    defer m2.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, m2.status);
    try testing.expectEqual(@as(u8, 12), m2.exit_code());
    try testing.expectEqual(@as(u64, 1), m2.generated);

    // miss_3: temporal IF is not unwrapped in property_part; Inv runs first.
    var m3 = w30_check(base ++ "Op1 == FALSE\nProp == IF Op1 THEN <>x ELSE FALSE", cfg);
    defer m3.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, m3.status);
    try testing.expectEqual(@as(u8, 12), m3.exit_code());
    try testing.expectEqual(@as(u64, 1), m3.generated);

    // miss_7: failing constant PROPERTY falls through check_const_pred; Inv runs first.
    var m7 = w30_check(
        base ++ "Prop == IF (CHOOSE y \\in {1}: FALSE) = 0 THEN FALSE ELSE FALSE",
        cfg,
    );
    defer m7.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, m7.status);
    try testing.expectEqual(@as(u8, 12), m7.exit_code());

    // Sibling: temporal IF with failing constant guard falls back to disjunctive expansion
    // (does not fail with exit 151 at config time); per ttla-005, TLC evaluates tableau
    // initial-state predicates before invariants, so this stops with exit 75 on Init.
    var tif = w30_check(
        base ++ "Prop == IF (CHOOSE y \\in {1}: FALSE) = 0 THEN <>x ELSE FALSE",
        cfg,
    );
    defer tif.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.runtime_error, tif.status);
    try testing.expectEqual(@as(u8, 75), tif.exit_code());
}

test "wave30: property top-level constant FALSE, theorem, bool_lit, and 0-arity const ident" {
    const gpa = testing.allocator;
    const ok_base =
        "Init == x = 0 /\\ step = 0\n" ++
        "Next == (step < 2 /\\ x' = x /\\ step' = step + 1) \\/ UNCHANGED <<x, step>>\n" ++
        "Spec == Init /\\ [][Next]_<<x, step>>\n";
    const pcfg = "PROPERTY Prop\n";

    var pt = w30_check(ok_base ++ "Prop == TRUE", pcfg);
    defer pt.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, pt.status);

    var pf = w30_check(ok_base ++ "Prop == 1 = 2", pcfg);
    defer pf.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.config_error, pf.status);
    try testing.expectEqual(@as(u8, 151), pf.exit_code());

    var conj_f = w30_check(ok_base ++ "OpF == 1 = 2\nProp == [](x = 0) /\\ OpF", pcfg);
    defer conj_f.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.config_error, conj_f.status);
    try testing.expectEqual(@as(u8, 151), conj_f.exit_code());

    var conj_t = w30_check(ok_base ++ "OpT == 1 = 1\nProp == [](x = 0) /\\ OpT", pcfg);
    defer conj_t.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, conj_t.status);

    var thm_t = w30_check(ok_base ++ "THEOREM Prop == Spec => TRUE", pcfg);
    defer thm_t.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, thm_t.status);

    var thm_f = w30_check(ok_base ++ "THEOREM Prop == Spec => FALSE", pcfg);
    defer thm_f.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.config_error, thm_f.status);
    try testing.expectEqual(@as(u8, 151), thm_f.exit_code());

    // Label is not unwrapped in property_part, so lbl :: FALSE goes to implied_inits (not 151).
    var lbl = w30_check(
        ok_base ++ "Inv == x = 1\nProp == [](x = 0) /\\ (lbl :: FALSE)",
        "INVARIANT Inv\nPROPERTY Prop\n",
    );
    defer lbl.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, lbl.status);
    try testing.expectEqual(@as(u8, 12), lbl.exit_code());
}

test "wave30: miss_4 packed_inv_err does not panic when record=true (frontier == null)" {
    const gpa = testing.allocator;
    const tla =
        \\---- MODULE W30Miss4 ----
        \\EXTENDS Integers
        \\VARIABLES x, step
        \\Init == x = 0 /\ step = 0
        \\Next == (step < 3 /\ x' = x + 1 /\ step' = step + 1) \/ UNCHANGED <<x, step>>
        \\Spec == Init /\ [][Next]_<<x, step>>
        \\Inv == IF step = 0 THEN TRUE ELSE (CHOOSE y \in {1}: FALSE) = 1
        \\Prop == SF_FALSE(x = 0)
        \\====
    ;
    const cfg = "SPECIFICATION Spec\nINVARIANT Inv\nPROPERTY Prop\nCHECK_DEADLOCK FALSE\n";
    for ([_]types.TierMode{ .auto, .force_general }) |mode| {
        var r = check_text(tla, cfg, .{ .workers = 1, .tier_mode = mode });
        defer r.deinit(gpa);
        try testing.expectEqual(types.CheckStatus.runtime_error, r.status);
        try testing.expectEqual(@as(u8, 76), r.exit_code());
        try testing.expectEqual(@as(u64, 2), r.generated);
        try testing.expectEqual(@as(u64, 2), r.distinct);
    }
}

test "wave30: miss_5 quant hoisting and action hoisting reject failing/non-enum bound sets" {
    const gpa = testing.allocator;
    const base =
        "Init == x = FALSE /\\ step = 0\n" ++
        "Next == UNCHANGED <<x, step>>\n" ++
        "Spec == Init /\\ [][Next]_<<x, step>>\n";
    const icfg = "INVARIANT Inv\n";

    const bad_bounds = [_][]const u8{
        "Inv == \\E q \\in {[a \\in {1} |-> a][2]}: x",
        "Inv == \\E q \\in Nat: x",
        "Inv == \\E q \\in 1: x",
        "Inv == \\E q \\in {1 \\div 0}: x",
        "Inv == \\E q \\in {CHOOSE y \\in {1}: FALSE}: x",
    };
    inline for (bad_bounds) |inv| {
        var r = w30_check(base ++ inv, icfg);
        defer r.deinit(gpa);
        try testing.expectEqual(types.CheckStatus.runtime_error, r.status);
    }

    // Action quantifier hoisting must not skip a failing bound set.
    var act_err = w30_check(
        "Init == x = 0 /\\ step = 0\n" ++
            "Next == (\\E q \\in {[a \\in {1} |-> a][2]}: x = 1 /\\ x' = 1 /\\ step' = 1)\n" ++
            "Spec == Init /\\ [][Next]_<<x, step>>\nInv == TRUE",
        icfg,
    );
    defer act_err.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.runtime_error, act_err.status);

    // Valid constant bound set still passes cleanly.
    var good = w30_check(base ++ "Inv == \\E q \\in {1, 2}: ~x /\\ q = 2", icfg);
    defer good.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, good.status);
}

test "wave30: conj reordering has_partial and one-point quantifier soundness" {
    const gpa = testing.allocator;
    const base =
        "Init == x = 0 /\\ step = 0\n" ++
        "Next == UNCHANGED <<x, step>>\n" ++
        "Spec == Init /\\ [][Next]_<<x, step>>\n";
    const icfg = "INVARIANT Inv\n";

    // Expression & action conj reordering must not reorder FALSE before partial ops.
    const err_invs = [_][]const u8{
        "Inv == ([a \\in {1} |-> a][2] = 0) /\\ FALSE",
        "Inv == (Cardinality(Nat) = 0) /\\ FALSE",
        "Inv == (Len(1) = 0) /\\ FALSE",
        "Inv == \\E q \\in Nat: q = 1",
        "Inv == \\E q \\in Seq({1}): q = <<1>>",
        "Inv == \\E q \\in {1, 2}: ([a \\in {1} |-> a][2] = 0) /\\ q = 3",
    };
    inline for (err_invs) |inv| {
        var r = w30_check(base ++ inv, icfg);
        defer r.deinit(gpa);
        try testing.expectEqual(types.CheckStatus.runtime_error, r.status);
    }

    var act_ord = w30_check(
        "Init == x = 0 /\\ step = 0\n" ++
            "Next == ([a \\in {1} |-> a][2] = 0) /\\ x' = 1 /\\ step' = 1 /\\ FALSE\n" ++
            "Spec == Init /\\ [][Next]_<<x, step>>\nInv == TRUE",
        icfg,
    );
    defer act_ord.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.runtime_error, act_ord.status);

    // Sound one-point quantifier over finite enumerable set still succeeds.
    var ok_op = w30_check(
        base ++ "Inv == (\\E q \\in {1, 2}: q = 2) /\\ ~(\\E q \\in {1, 2}: q = 3)",
        icfg,
    );
    defer ok_op.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, ok_op.status);
}

test "wave30: miss_6 IsFiniteSet(Nat) returns FALSE and Cardinality(Nat) preserves error" {
    const gpa = testing.allocator;
    const base =
        "Init == x = 0 /\\ step = 0\n" ++
        "Next == UNCHANGED <<x, step>>\n" ++
        "Spec == Init /\\ [][Next]_<<x, step>>\n";
    const icfg = "INVARIANT Inv\n";

    var m6 = w30_check(
        base ++ "Inv == IF IsFiniteSet(Nat) THEN (step \\div 0 = 0) ELSE FALSE",
        icfg,
    );
    defer m6.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, m6.status);
    try testing.expectEqual(@as(u8, 12), m6.exit_code());
    try testing.expectEqual(@as(u64, 1), m6.generated);

    var m6_const = w30_check(
        base ++ "Inv == IF IsFiniteSet(Nat) THEN (1 \\div 0 = 0) ELSE FALSE",
        icfg,
    );
    defer m6_const.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.config_error, m6_const.status);
    try testing.expectEqual(@as(u8, 151), m6_const.exit_code());

    var ok = w30_check(
        base ++ "Inv == ~IsFiniteSet(Nat) /\\ ~IsFiniteSet(Nat \\ {1}) /\\ " ++
            "IsFiniteSet(Nat \\cap {1}) /\\ IsFiniteSet(Seq({})) /\\ ~IsFiniteSet(Seq({1}))",
        icfg,
    );
    defer ok.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, ok.status);

    var card_nat = w30_check(base ++ "Inv == Cardinality(Nat) = 0", icfg);
    defer card_nat.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.runtime_error, card_nat.status);
    try testing.expect(std.mem.indexOf(
        u8,
        card_nat.message.?,
        "Attempted to compute the number of elements in the overridden value Nat.",
    ) != null);
}

test "wave30: PackedLive ENABLED action, compound primed action prop, and 2-particle live_view" {
    const gpa = testing.allocator;
    const src =
        \\---- MODULE W30Live ----
        \\EXTENDS Naturals
        \\VARIABLE c
        \\Can == [a : 0..10, b : 0..10]
        \\Sum == c.a + c.b
        \\Init == c \in {x \in Can : x.a + x.b \in 1..10}
        \\DecA == Sum > 1 /\ c.a >= 1 /\ c' = [c EXCEPT !.a = @ - 1]
        \\DecB == Sum > 1 /\ c.b >= 1 /\ c' = [c EXCEPT !.b = @ - 1]
        \\Done == Sum = 1 /\ UNCHANGED c
        \\Next == DecA \/ DecB \/ Done
        \\Spec == Init /\ [][Next]_c /\ WF_c(Next)
        \\TypeOK == c \in Can
        \\Mono == [][Sum' < Sum]_c
        \\EvDone == <>(ENABLED Done)
        \\Hyp == IF c.a = 0 THEN <>(c.a = 0 /\ c.b = 1) ELSE <>(Sum = 1)
        \\====
    ;
    const cfg =
        "SPECIFICATION Spec\nINVARIANT TypeOK\nPROPERTY Mono\nPROPERTY EvDone\nPROPERTY Hyp\n";
    var ok = check_text(src, cfg, .{});
    defer ok.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, ok.status);
    try testing.expect(ok.used_bitpack);
    try testing.expectEqual(@as(u64, 65), ok.distinct);
}

fn count_cache_entries_with_prefix(
    io: std.Io,
    dir: std.Io.Dir,
    sub: []const u8,
    prefix: []const u8,
) !u32 {
    assert(sub.len > 0);
    assert(prefix.len > 0);
    var cdir = try dir.openDir(io, sub, .{ .iterate = true });
    defer cdir.close(io);
    var it = cdir.iterate();
    var count: u32 = 0;
    while (try it.next(io)) |e| {
        if (std.mem.startsWith(u8, e.name, prefix)) count += 1;
    }
    return count;
}

test "pipeline: -continue does not contaminate Stage 2 verified markers" {
    if (comptime cache.is_wasm) return;
    const gpa = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "cache_dir");
    const base = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer gpa.free(base);
    const cache_path = try std.fs.path.join(gpa, &.{ base, "cache_dir" });
    defer gpa.free(cache_path);

    const tla =
        \\---- MODULE ToggleContinue ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = 1 - x
        \\Wide == x \in 0..2
        \\Tight == x \in 0..0
        \\====
    ;
    const cfg_tight = "INIT Init\nNEXT Next\nINVARIANT Tight\n";
    const cfg_wide = "INIT Init\nNEXT Next\nINVARIANT Wide\n";
    const cfg_both = "INIT Init\nNEXT Next\nINVARIANT Wide\nINVARIANT Tight\n";

    // 1. Cold -continue run with violated Tight must NOT write Stage 2 or vf_ marker for Tight.
    var r1 = check_buffers(gpa, io, tla, cfg_tight, .{
        .use_cache = true,
        .cache_dir = cache_path,
        .continue_on_error = true,
    });
    defer r1.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, r1.status);
    try testing.expectEqual(
        @as(u32, 0),
        try count_cache_entries_with_prefix(io, tmp.dir, "cache_dir", "s2_"),
    );
    try testing.expectEqual(
        @as(u32, 0),
        try count_cache_entries_with_prefix(io, tmp.dir, "cache_dir", "vf_"),
    );
    const mods = [_]cache.ModuleSlice{.{ .name = "ToggleContinue", .bytes = tla }};
    const keys_tight = try cache.compute_keys(gpa, &.{
        .build_version = cache_build_version,
        .modules = &mods,
        .cfg_bytes = cfg_tight,
    });
    const digs_tight = try cache.compute_invariant_digests(gpa, &.{
        .build_version = cache_build_version,
        .modules = &mods,
        .cfg_bytes = cfg_tight,
    });
    defer cache.free_invariant_digests(gpa, digs_tight);
    try testing.expectEqual(@as(usize, 1), digs_tight.len);
    try testing.expect(
        !(try cache.has_verified(gpa, io, cache_path, keys_tight.stage2, digs_tight[0].digest)),
    );

    // 2. Normal run with Wide populates Stage 2.
    var r2 = check_buffers(gpa, io, tla, cfg_wide, .{
        .use_cache = true,
        .cache_dir = cache_path,
    });
    defer r2.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, r2.status);
    try testing.expectEqual(@as(u64, 2), r2.distinct);
    try testing.expect(try cache_dir_has_stage2(io, tmp.dir));

    // 3. Normal run with Wide + Tight must detect Tight violation (not skip via Run 1).
    var r3 = check_buffers(gpa, io, tla, cfg_both, .{
        .use_cache = true,
        .cache_dir = cache_path,
    });
    defer r3.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, r3.status);
    try testing.expectEqualStrings("Tight", r3.violated_name.?);
}

test "pipeline: --cache bypasses loadTrace, recover, checkpoint, and dumps" {
    if (comptime cache.is_wasm) return;
    const gpa = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "c_main");
    try tmp.dir.createDirPath(io, "c_tf");
    try tmp.dir.createDirPath(io, "c_ft");
    try tmp.dir.createDirPath(io, "c_inv");
    try tmp.dir.createDirPath(io, "ckpt");
    try tmp.dir.writeFile(io, .{ .sub_path = "trace.json", .data = "{\"state\":[{\"x\":0}]}" });

    const base = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer gpa.free(base);
    const c_main = try std.fs.path.join(gpa, &.{ base, "c_main" });
    defer gpa.free(c_main);
    const c_tf = try std.fs.path.join(gpa, &.{ base, "c_tf" });
    defer gpa.free(c_tf);
    const c_ft = try std.fs.path.join(gpa, &.{ base, "c_ft" });
    defer gpa.free(c_ft);
    const c_inv = try std.fs.path.join(gpa, &.{ base, "c_inv" });
    defer gpa.free(c_inv);
    const ckpt_dir = try std.fs.path.join(gpa, &.{ base, "ckpt" });
    defer gpa.free(ckpt_dir);
    const trace_path = try std.fs.path.join(gpa, &.{ base, "trace.json" });
    defer gpa.free(trace_path);
    const missing_trace = try std.fs.path.join(gpa, &.{ base, "nope.json" });
    defer gpa.free(missing_trace);
    const missing_rec = try std.fs.path.join(gpa, &.{ base, "nope_ckpt" });
    defer gpa.free(missing_rec);
    const dump_txt = try std.fs.path.join(gpa, &.{ base, "states.dump" });
    defer gpa.free(dump_txt);
    const dump_dot = try std.fs.path.join(gpa, &.{ base, "states.dot" });
    defer gpa.free(dump_dot);
    const trace_out = try std.fs.path.join(gpa, &.{ base, "ce.json" });
    defer gpa.free(trace_out);

    const tla =
        \\---- MODULE CacheBypass ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == (x < 2 /\ x' = x + 1) \/ (x = 2 /\ x' = 2)
        \\Wide == x \in 0..2
        \\SafeOnPrefix == x <= 1
        \\====
    ;
    const cfg_wide = "INIT Init\nNEXT Next\nINVARIANT Wide\nCHECK_DEADLOCK FALSE\n";
    const cfg_one = "INIT Init\nNEXT Next\nINVARIANT SafeOnPrefix\nCHECK_DEADLOCK FALSE\n";

    // Warm normal pass, then nonexistent -loadTrace must still return .config_error.
    var warm = check_buffers(gpa, io, tla, cfg_wide, .{ .use_cache = true, .cache_dir = c_main });
    defer warm.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, warm.status);
    try testing.expectEqual(@as(u64, 3), warm.distinct);

    var bad_lt = check_buffers(gpa, io, tla, cfg_wide, .{
        .use_cache = true,
        .cache_dir = c_main,
        .load_trace_format = .json,
        .load_trace_path = missing_trace,
    });
    defer bad_lt.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.config_error, bad_lt.status);

    // Trace-constrained vs full search in both orders (never collide via Stage 1 or Stage 2).
    var tf_trace = check_buffers(gpa, io, tla, cfg_one, .{
        .use_cache = true,
        .cache_dir = c_tf,
        .load_trace_format = .json,
        .load_trace_path = trace_path,
    });
    defer tf_trace.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, tf_trace.status);
    try testing.expectEqual(@as(u64, 1), tf_trace.distinct);

    var tf_full = check_buffers(gpa, io, tla, cfg_one, .{ .use_cache = true, .cache_dir = c_tf });
    defer tf_full.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, tf_full.status);

    var ft_full = check_buffers(gpa, io, tla, cfg_one, .{ .use_cache = true, .cache_dir = c_ft });
    defer ft_full.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, ft_full.status);

    var ft_trace = check_buffers(gpa, io, tla, cfg_one, .{
        .use_cache = true,
        .cache_dir = c_ft,
        .load_trace_format = .json,
        .load_trace_path = trace_path,
    });
    defer ft_trace.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, ft_trace.status);
    try testing.expectEqual(@as(u64, 1), ft_trace.distinct);

    // Warm cache must NOT bypass recovery, checkpointing, or state/dot/trace dumps.
    var rec_fail = check_buffers(gpa, io, tla, cfg_wide, .{
        .use_cache = true,
        .cache_dir = c_main,
        .recover_dir = missing_rec,
    });
    defer rec_fail.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.runtime_error, rec_fail.status);

    var ckpt_ok = check_buffers(gpa, io, tla, cfg_wide, .{
        .use_cache = true,
        .cache_dir = c_main,
        .checkpoint_dir = ckpt_dir,
        .checkpoint_levels = 1,
    });
    defer ckpt_ok.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, ckpt_ok.status);
    const ckpt_bytes = try tmp.dir.readFileAlloc(
        io,
        "ckpt/checkpoint.tgrd",
        gpa,
        .limited(1024 * 1024),
    );
    defer gpa.free(ckpt_bytes);
    try testing.expect(ckpt_bytes.len > 0);

    var dtxt_ok = check_buffers(gpa, io, tla, cfg_wide, .{
        .use_cache = true,
        .cache_dir = c_main,
        .dump_path = dump_txt,
    });
    defer dtxt_ok.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, dtxt_ok.status);
    const dtxt = try tmp.dir.readFileAlloc(io, "states.dump", gpa, .limited(65536));
    defer gpa.free(dtxt);
    try testing.expect(std.mem.indexOf(u8, dtxt, "State 1:") != null);

    var ddot_ok = check_buffers(gpa, io, tla, cfg_wide, .{
        .use_cache = true,
        .cache_dir = c_main,
        .dump_path = dump_dot,
        .dump_dot = true,
    });
    defer ddot_ok.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, ddot_ok.status);
    const ddot = try tmp.dir.readFileAlloc(io, "states.dot", gpa, .limited(65536));
    defer gpa.free(ddot);
    try testing.expect(std.mem.indexOf(u8, ddot, "digraph StateGraph") != null);

    var inv_warm = check_buffers(gpa, io, tla, cfg_one, .{
        .use_cache = true,
        .cache_dir = c_inv,
    });
    defer inv_warm.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, inv_warm.status);

    const dump_specs = [_]types.DumpTraceSpec{.{ .format = .json, .path = trace_out }};
    var inv_dump = check_buffers(gpa, io, tla, cfg_one, .{
        .use_cache = true,
        .cache_dir = c_inv,
        .dump_traces = &dump_specs,
    });
    defer inv_dump.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, inv_dump.status);
    const ce_bytes = try tmp.dir.readFileAlloc(io, "ce.json", gpa, .limited(65536));
    defer gpa.free(ce_bytes);
    try testing.expect(std.mem.indexOf(u8, ce_bytes, "counterexample") != null);
}

test "pipeline: check_buffers hashes actual source and cfg bytes across cache runs" {
    if (comptime cache.is_wasm) return;
    const gpa = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "cache_dir");
    const cache_path = try std.fs.path.join(
        gpa,
        &.{ ".zig-cache", "tmp", &tmp.sub_path, "cache_dir" },
    );
    defer gpa.free(cache_path);
    const opts: types.CheckOptions = .{ .use_cache = true, .cache_dir = cache_path };

    const tla_a =
        \\---- MODULE BufCache ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x < 1 /\ x' = x + 1
        \\Wide == x \in 0..1
        \\Tight == x = 0
        \\====
    ;
    const tla_b =
        \\---- MODULE BufCache ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x < 2 /\ x' = x + 1
        \\Wide == x \in 0..1
        \\Tight == x = 0
        \\====
    ;
    const cfg_wide = "INIT Init\nNEXT Next\nINVARIANT Wide\nCHECK_DEADLOCK FALSE\n";
    const cfg_tight = "INIT Init\nNEXT Next\nINVARIANT Tight\nCHECK_DEADLOCK FALSE\n";

    var r_wide = check_buffers(gpa, io, tla_a, cfg_wide, opts);
    defer r_wide.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, r_wide.status);

    var r_tight = check_buffers(gpa, io, tla_a, cfg_tight, opts);
    defer r_tight.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, r_tight.status);

    var r_next = check_buffers(gpa, io, tla_b, cfg_wide, opts);
    defer r_next.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, r_next.status);
}

test "pipeline: cache distinguishes workers, seed, fp_index, aril, and preserves liveness" {
    if (comptime cache.is_wasm) return;
    const gpa = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    for ([_][]const u8{ "cw", "cs", "ca", "cl" }) |sub| try tmp.dir.createDirPath(io, sub);
    const base = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer gpa.free(base);
    const cw = try std.fs.path.join(gpa, &.{ base, "cw" });
    defer gpa.free(cw);
    const cs = try std.fs.path.join(gpa, &.{ base, "cs" });
    defer gpa.free(cs);
    const ca = try std.fs.path.join(gpa, &.{ base, "ca" });
    defer gpa.free(ca);
    const cl = try std.fs.path.join(gpa, &.{ base, "cl" });
    defer gpa.free(cl);

    // 1. workers = 1 vs 2 observable via TLCGet("config").worker.
    const w_tla =
        \\---- MODULE CfgWorkers ----
        \\EXTENDS TLC
        \\VARIABLE x
        \\Init == x = TLCGet("config").worker
        \\Next == UNCHANGED x
        \\Inv == x = 1
        \\====
    ;
    const w_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var w1 = check_buffers(gpa, io, w_tla, w_cfg, .{
        .use_cache = true,
        .cache_dir = cw,
        .workers = 1,
    });
    defer w1.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, w1.status);
    var w2 = check_buffers(gpa, io, w_tla, w_cfg, .{
        .use_cache = true,
        .cache_dir = cw,
        .workers = 2,
    });
    defer w2.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, w2.status);

    // 2. seed and fp_index observable via TLCGet("config").seed / fingerprint.
    const sf_tla =
        \\---- MODULE CfgSeedFp ----
        \\EXTENDS TLC
        \\VARIABLES x, y
        \\Init == x = TLCGet("config").seed /\ y = TLCGet("config").fingerprint
        \\Next == UNCHANGED <<x, y>>
        \\Inv == x = "11" /\ y = "0"
        \\====
    ;
    const sf_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var sf1 = check_buffers(gpa, io, sf_tla, sf_cfg, .{
        .use_cache = true,
        .cache_dir = cs,
        .sim_seed_set = true,
        .sim_seed = 11,
        .fp_index = 0,
    });
    defer sf1.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, sf1.status);

    var sf_seed = check_buffers(gpa, io, sf_tla, sf_cfg, .{
        .use_cache = true,
        .cache_dir = cs,
        .sim_seed_set = true,
        .sim_seed = 22,
        .fp_index = 0,
    });
    defer sf_seed.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, sf_seed.status);

    var sf_fp = check_buffers(gpa, io, sf_tla, sf_cfg, .{
        .use_cache = true,
        .cache_dir = cs,
        .sim_seed_set = true,
        .sim_seed = 11,
        .fp_index = 1,
    });
    defer sf_fp.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, sf_fp.status);

    // 3. sim_aril produces distinct Stage 1 cache entries (no collision).
    const aril_tla =
        \\---- MODULE CfgAril ----
        \\EXTENDS Naturals, TLC
        \\VARIABLE x
        \\Init == x = RandomElement(1..1000)
        \\Next == UNCHANGED x
        \\Inv == x >= 1
        \\====
    ;
    const aril_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var ar1 = check_buffers(gpa, io, aril_tla, aril_cfg, .{
        .use_cache = true,
        .cache_dir = ca,
        .sim_seed_set = true,
        .sim_seed = 7,
        .sim_aril = 1,
    });
    defer ar1.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, ar1.status);
    try testing.expectEqual(
        @as(u32, 1),
        try count_cache_entries_with_prefix(io, tmp.dir, "ca", "s1_"),
    );
    var ar2 = check_buffers(gpa, io, aril_tla, aril_cfg, .{
        .use_cache = true,
        .cache_dir = ca,
        .sim_seed_set = true,
        .sim_seed = 7,
        .sim_aril = 2,
    });
    defer ar2.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, ar2.status);
    try testing.expectEqual(
        @as(u32, 2),
        try count_cache_entries_with_prefix(io, tmp.dir, "ca", "s1_"),
    );

    // 4. Cached liveness counterexample preserves loop_to and structured metadata.
    const live_tla = fairness_spec_head ++
        "Spec == Init /\\ [][Next]_vars /\\ WF_vars(Toggle) /\\ WF_vars(Win)\n====\n";
    const live_opts: types.CheckOptions = .{ .use_cache = true, .cache_dir = cl };
    var lc1 = check_buffers(gpa, io, live_tla, fairness_cfg, live_opts);
    defer lc1.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.property, lc1.status);
    try testing.expect(lc1.loop_to != null and lc1.loop_to.? >= 0);

    var lc2 = check_buffers(gpa, io, live_tla, fairness_cfg, live_opts);
    defer lc2.deinit(gpa);
    try testing.expectEqual(lc1.status, lc2.status);
    try testing.expectEqual(lc1.loop_to, lc2.loop_to);
    try testing.expectEqual(lc1.outdegree, lc2.outdegree);
    try testing.expectEqual(lc1.used_bitpack, lc2.used_bitpack);
    try testing.expectEqualStrings(lc1.violated_name.?, lc2.violated_name.?);
    try testing.expectEqualStrings(lc1.trace_text.?, lc2.trace_text.?);
}

fn expect_fuzztla_status(
    gpa: Allocator,
    io: std.Io,
    tla: []const u8,
    cfg: []const u8,
    want: types.CheckStatus,
) !void {
    assert(tla.len > 0 and cfg.len > 0);
    var r = check_buffers(gpa, io, tla, cfg, .{ .workers = 1, .check_deadlock = false });
    defer r.deinit(gpa);
    try testing.expectEqual(want, r.status);
}

test "corpus105: ttla-002, ttla-003, ttla-004, ttla-005 regressions" {
    const gpa = testing.allocator;
    const io = testing.io;
    // ttla-002: R == INSTANCE RecursionTLC with LET x shadowing VARIABLE x exits 12 / 13.
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "RecursionTLC.tla", .data =
        \\---- MODULE RecursionTLC ----
        \\EXTENDS Integers
        \\Any(S) == CHOOSE x \in S : TRUE
        \\RECURSIVE SetSum(_)
        \\SetSum(S) == IF S = {} THEN 0 ELSE LET x == Any(S) IN x + SetSum(S \ {x})
        \\====
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "FoldInst.tla", .data =
        \\---- MODULE FoldInst ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\R == INSTANCE RecursionTLC
        \\Init == x \in BOOLEAN
        \\Next == UNCHANGED x
        \\Inv == R!SetSum({1}) = 5
        \\====
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "FoldInst.cfg",
        .data = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
    });
    const base = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer gpa.free(base);
    const sp = try std.fs.path.join(gpa, &.{ base, "FoldInst.tla" });
    defer gpa.free(sp);
    const cp = try std.fs.path.join(gpa, &.{ base, "FoldInst.cfg" });
    defer gpa.free(cp);
    var r002 = check_file(gpa, io, sp, cp, .{ .workers = 1, .check_deadlock = false });
    defer r002.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, r002.status);

    // ttla-003: ApaFoldSeqLeft / ApaFoldSet returning filter over <<acc>>[1].
    const t003 =
        \\---- MODULE T003 ----
        \\EXTENDS Integers, Apalache
        \\VARIABLE x
        \\L(acc, e) == { f \in <<acc>>[1] : TRUE }
        \\Init == x = ApaFoldSeqLeft(L, {1}, <<1, 2>>)
        \\Next == UNCHANGED x
        \\Inv == ApaFoldSeqLeft(L, {1}, <<1, 2>>) = {1} /\ ApaFoldSet(L, {1}, {1, 2}) = {1}
        \\====
    ;
    try expect_fuzztla_status(gpa, io, t003, "INIT Init\nNEXT Next\nINVARIANT Inv\n", .ok);

    // ttla-004: RECURSIVE disjunction in action evaluates every disjunct while vars unassigned.
    const t004_a =
        \\---- MODULE T004A ----
        \\EXTENDS Integers, Sequences
        \\VARIABLES x, y
        \\RECURSIVE Sorted(_)
        \\Sorted(s) == Len(s) <= 1 \/ (s[1] <= s[2] /\ Sorted(Tail(s)))
        \\Init == x = 0 /\ y = 0
        \\Next == x < 2 /\ Sorted(<<1>>) /\ x' = x + 1 /\ y' = y
        \\====
    ;
    try expect_fuzztla_status(gpa, io, t004_a, "INIT Init\nNEXT Next\n", .runtime_error);
    const t004_b =
        \\---- MODULE T004B ----
        \\EXTENDS Integers, Sequences
        \\VARIABLES x, y
        \\RECURSIVE Sorted(_)
        \\Sorted(s) == Len(s) <= 1 \/ (s[1] <= s[2] /\ Sorted(Tail(s)))
        \\Init == x = 0 /\ y = 0
        \\Next == x < 2 /\ x' = x + 1 /\ y' = y /\ Sorted(<<1>>)
        \\====
    ;
    try expect_fuzztla_status(gpa, io, t004_b, "INIT Init\nNEXT Next\n", .ok);

    // ttla-005: property state predicates evaluated on initial state before invariants.
    const t005_head =
        \\---- MODULE T005 ----
        \\EXTENDS Integers, Sequences
        \\VARIABLE x
        \\Init == x \in {0, 10}
        \\Next == x < 3 /\ x' = x + 1
        \\Spec == Init /\ [][Next]_x
        \\P == <<1>>[x] = 1
        \\
    ;
    const t005_cfg = "SPECIFICATION Spec\nINVARIANT Inv\nPROPERTY Prop\n";
    try expect_fuzztla_status(
        gpa,
        io,
        t005_head ++ "Inv == x # 1\nProp == <>(P ~> FALSE)\n====\n",
        t005_cfg,
        .runtime_error,
    );
    try expect_fuzztla_status(
        gpa,
        io,
        t005_head ++ "Inv == TRUE\nProp == <>FALSE ~> []P\n====\n",
        t005_cfg,
        .runtime_error,
    );
    try expect_fuzztla_status(
        gpa,
        io,
        t005_head ++ "Inv == x > 5\nProp == <>P\n====\n",
        t005_cfg,
        .runtime_error,
    );
}

test "corpus105: ttla-006, ttla-008, ttla-010 and deep recursion overflow regressions" {
    const gpa = testing.allocator;
    const io = testing.io;
    // ttla-006: Variants defers payload inside tuple and VariantGetOrElse like TLC.
    const t006_head =
        \\---- MODULE T006 ----
        \\EXTENDS Integers, Sequences, Variants
        \\VARIABLE f
        \\Init == f = [i \in {"1"} |-> FALSE]
        \\Next == UNCHANGED f
        \\
    ;
    const t006_ok = t006_head ++
        "Inv == /\\ VariantTag(<<Variant(\"T\", f[\"ZH\"]), \"\">>[1]) = \"T\"\n" ++
        "       /\\ VariantGetOrElse(\"U\", <<Variant(\"T\", f[\"ZH\"])>>[1], 0) = 0\n" ++
        "       /\\ VariantGetOrElse(\"U\", Variant(\"T\", f[\"ZH\"]), [a |-> 0])[\"a\"] = 0\n" ++
        "====\n";
    try expect_fuzztla_status(gpa, io, t006_ok, "INIT Init\nNEXT Next\nINVARIANT Inv\n", .ok);
    const t006_err = t006_head ++ "Inv == VariantTag(Variant(\"T\", f[\"ZH\"])) = \"T\"\n====\n";
    try expect_fuzztla_status(
        gpa,
        io,
        t006_err,
        "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        .runtime_error,
    );
    const t006_err2 = t006_head ++
        "Inv == VariantGetOrElse(\"U\", Variant(\"T\", f[\"ZH\"]), 0) = 0\n====\n";
    try expect_fuzztla_status(
        gpa,
        io,
        t006_err2,
        "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        .runtime_error,
    );
    // FuzzTLA seed 20261217 (92287ce8, 6078d5a3): EvalControl.KeepLazy propagates through
    // quantifiers, CASE guards, set ops, and Head/set_enum like TLC Tool.evalAppl, while
    // eager contexts and multi-element/equality normalization still force lazy payloads.
    const kl_head =
        \\---- MODULE KeepLazyProp ----
        \\EXTENDS Integers, Sequences, FiniteSets, Variants
        \\VARIABLES var0, step
        \\Init == var0 = 1 /\ step = 0
        \\Next == UNCHANGED <<var0, step>>
        \\
    ;
    const kl_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    const kl_vgoe =
        "\\E q \\in (VariantGetOrElse(\"Tag7\", Head(<< Variant(\"Tag5\", 1 \\div step) >>)," ++
        " {1}) \\ {1}) : FALSE";
    const kl_ok = kl_head ++
        "Inv == /\\ (IF " ++ kl_vgoe ++ " THEN <<\"b\">> ELSE <<\"b\">>)[1] = \"b\"\n" ++
        "       /\\ (CASE (\\E q \\in { Variant(\"Tag5\", 1 \\div step) } : FALSE)" ++
        " -> <<\"a\">> [] OTHER -> <<\"b\">>)[1] = \"b\"\n====\n";
    try expect_fuzztla_status(gpa, io, kl_ok, kl_cfg, .ok);
    const kl_eager_err = kl_head ++
        "Inv == (IF " ++ kl_vgoe ++ " THEN \"b\" ELSE \"b\") = \"b\"\n====\n";
    try expect_fuzztla_status(gpa, io, kl_eager_err, kl_cfg, .runtime_error);
    const kl_eq_err = kl_head ++
        "Inv == (IF Variant(\"Tag5\", 1 \\div step) = Variant(\"Tag5\", 1)" ++
        " THEN <<\"a\">> ELSE <<\"b\">>)[1] = \"b\"\n====\n";
    try expect_fuzztla_status(gpa, io, kl_eq_err, kl_cfg, .runtime_error);
    const kl_set2_err = kl_head ++
        "Inv == (IF \\E q \\in { Variant(\"Tag5\", 1 \\div step), Variant(\"Tag6\", 2) } : FALSE" ++
        " THEN <<\"a\">> ELSE <<\"b\">>)[1] = \"b\"\n====\n";
    try expect_fuzztla_status(gpa, io, kl_set2_err, kl_cfg, .runtime_error);
    // Termination proof: unenumerable infinite-domain lazy functions inside a raw set under
    // KeepLazy must attempt force at most once and fail cleanly rather than looping.
    const kl_inf_err = kl_head ++
        "Inv == (IF \\E q \\in { [n \\in Nat |-> n], [n \\in Nat |-> n + 1] } : FALSE" ++
        " THEN <<\"a\">> ELSE <<\"b\">>)[1] = \"b\"\n====\n";
    try expect_fuzztla_status(gpa, io, kl_inf_err, kl_cfg, .runtime_error);
    // corpus109 (b004f887, da5494c2, 9daa5caf): lazy arg passed to lazy/recursive fcn must force
    // before domain lookup/comparison; constant FALSE invariant still reports config_error (151).
    const kl_const_false = kl_head ++
        "Inv == VariantGetUnsafe(\"Tag0\", [y \\in {Variant(\"Tag1\", TRUE)," ++
        " Variant(\"Tag1\", FALSE)} |-> Variant(\"Tag0\", FALSE)]" ++
        "[Variant(\"Tag1\", FALSE)])\n====\n";
    try expect_fuzztla_status(gpa, io, kl_const_false, kl_cfg, .config_error);
    // corpus109 (e9487c04): recursive fcn application evaluates domain/arg under KeepLazy (TLC
    // OPCODE_fa + OPCODE_rfs), whereas bare DOMAIN with !KeepLazy evaluates eagerly (ed8c8f1c).
    const kl_dom_eager = kl_head ++
        "Inv == DOMAIN (lbl :: [a \\in {1, 2} |-> CHOOSE z \\in {1} : FALSE]) = {1, 2}\n====\n";
    try expect_fuzztla_status(gpa, io, kl_dom_eager, kl_cfg, .runtime_error);
    const kl_dom_rec = kl_head ++
        "RecWrap(S) == LET p[T \\in SUBSET S] == IF T = {} THEN {{}} ELSE {{T}} IN p[S]\n" ++
        "Inv == RecWrap(DOMAIN (lbl :: [a \\in {1, 2} |-> CHOOSE z \\in {1} : FALSE]))" ++
        " # {}\n====\n";
    try expect_fuzztla_status(gpa, io, kl_dom_rec, kl_cfg, .ok);
    // corpus109 (5325e79c, f5ab623b): TLC OPCODE_fc/OPCODE_rfs still evaluate function domain
    // expressions under KeepLazy / recursive fcn defs even when the body stays lazy.
    const kl_lazy_dom_err = kl_head ++
        "RecWrap(S) == LET p[T \\in SUBSET S] == IF T = {} THEN {{}} ELSE {{T}} IN p[S]\n" ++
        "Inv == RecWrap({\"\" : m \\in {[y \\in {1 \\div step} |-> 1]}}) = {{}, {\"\"}}\n====\n";
    try expect_fuzztla_status(gpa, io, kl_lazy_dom_err, kl_cfg, .runtime_error);
    const kl_rec_dom_err = kl_head ++
        "Inv == Len(<<LET f[k \\in 0..(1 \\div step)] == IF k = 0 THEN 1 ELSE f[k - 1] IN f>>)" ++
        " = 1\n====\n";
    try expect_fuzztla_status(gpa, io, kl_rec_dom_err, kl_cfg, .runtime_error);
    const kl_lazy_body_ok = kl_head ++
        "RecWrap(S) == LET p[T \\in SUBSET S] == IF T = {} THEN {{}} ELSE {{T}} IN p[S]\n" ++
        "Inv == RecWrap({\"\" : m \\in {[y \\in {1} |-> 1 \\div step]}}) = {{{\"\"" ++
        "}}}\n====\n";
    try expect_fuzztla_status(gpa, io, kl_lazy_body_ok, kl_cfg, .ok);
    // M_mt_temporal (505954eb): tuple/record projection in JIT/bitpack must not drop runtime
    // errors in sibling elements/fields.
    const mt_pair_err =
        \\---- MODULE MtPairErr ----
        \\EXTENDS Integers
        \\VARIABLES var0, step
        \\Init == var0 = FALSE /\ step = 0
        \\Next == (step < 3 /\ var0' = FALSE /\ step' = step + 1) \/ UNCHANGED <<var0, step>>
        \\Pair(u, w) == <<u, w>>
        \\Inv == var0 = (Pair(FALSE, [t \in {"1", "2"} |-> 1][""]))[1]
        \\====
    ;
    try expect_fuzztla_status(gpa, io, mt_pair_err, kl_cfg, .runtime_error);
    // F_bags (5f4e6a25, 429b8e70): match TLC tlc2.module.Bags overrides for zero/non-int counts.
    const bags_zero_in =
        \\---- MODULE BagsZeroIn ----
        \\EXTENDS Integers, Bags
        \\VARIABLE step
        \\Init == step = 0
        \\Next == UNCHANGED step
        \\Inv == ~BagIn(TRUE, [t \in {TRUE, FALSE} |-> step])
        \\    /\ ([t \in {TRUE} |-> 0] \sqsubseteq EmptyBag)
        \\    /\ CopiesIn(TRUE, [t \in {TRUE} |-> 0]) = 0
        \\====
    ;
    try expect_fuzztla_status(gpa, io, bags_zero_in, kl_cfg, .ok);
    const bags_card_err =
        \\---- MODULE BagsCardErr ----
        \\EXTENDS Integers, Bags
        \\VARIABLE step
        \\Init == step = 0
        \\Next == UNCHANGED step
        \\Inv == BagCardinality([t \in {TRUE} |-> step]) = 0
        \\====
    ;
    try expect_fuzztla_status(gpa, io, bags_card_err, kl_cfg, .runtime_error);

    // ttla-008: bounded \A property over empty set -> tautology (77); over const FALSE -> 151.
    const t008_head =
        \\---- MODULE T008 ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x < 2 /\ x' = x + 1
        \\Spec == Init /\ [][Next]_x
        \\
    ;
    const t008_cfg = "SPECIFICATION Spec\nPROPERTY Prop\n";
    try expect_fuzztla_status(
        gpa,
        io,
        t008_head ++ "Prop == \\A q \\in {} : x > 5\n====\n",
        t008_cfg,
        .tautology,
    );
    try expect_fuzztla_status(
        gpa,
        io,
        t008_head ++ "Prop == \\A q \\in <<{1, 2}, [t \\in {1} |-> x]>>[1] : FALSE\n====\n",
        t008_cfg,
        .config_error,
    );
    try expect_fuzztla_status(
        gpa,
        io,
        t008_head ++ "Prop == \\A q \\in {x} : FALSE\n====\n",
        t008_cfg,
        .property,
    );

    // ttla-010: violating earlier successor beats later disjunct/quantifier eval error.
    const t010_a =
        \\---- MODULE T010A ----
        \\EXTENDS Integers, Sequences
        \\VARIABLE x
        \\Init == x = 0
        \\Next == (x' = x + 1) \/ (x' = <<>>[1])
        \\Inv == x < 1
        \\====
    ;
    try expect_fuzztla_status(gpa, io, t010_a, "INIT Init\nNEXT Next\nINVARIANT Inv\n", .invariant);
    const t010_b =
        \\---- MODULE T010B ----
        \\EXTENDS Integers, Sequences
        \\VARIABLE x
        \\Init == x = 0
        \\Next == \E i \in {1, 2} : x' = IF i = 1 THEN x + 1 ELSE <<>>[1]
        \\Inv == x < 1
        \\====
    ;
    try expect_fuzztla_status(gpa, io, t010_b, "INIT Init\nNEXT Next\nINVARIANT Inv\n", .invariant);
    const t010_c =
        \\---- MODULE T010C ----
        \\EXTENDS Integers, Sequences
        \\VARIABLE x
        \\Init == x = 0
        \\Next == (x' = <<>>[1]) \/ (x' = x + 1)
        \\Inv == x < 1
        \\====
    ;
    try expect_fuzztla_status(
        gpa,
        io,
        t010_c,
        "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        .runtime_error,
    );

    // Deep recursion (>= 260 frames) must not overflow u16 def_strict_mask streak.
    const t_rec =
        \\---- MODULE DeepRec ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\RECURSIVE Down(_)
        \\Down(n) == IF n <= 0 THEN 0 ELSE Down(n - 1)
        \\Init == x = 0
        \\Next == UNCHANGED x
        \\Inv == Down(300) = 0
        \\====
    ;
    try expect_fuzztla_status(gpa, io, t_rec, "INIT Init\nNEXT Next\nINVARIANT Inv\n", .ok);
}

// TLC 1.8.0 ("Clarke") value-semantics shifts, tlaplus/tlaplus ec64e692 + b6b70662 + ed8c8f1c
// (test-model/ValueSemanticsCases.tla) and Github issue #1532 (350f5ea6 + 691068b0).

fn expect_assume_status(tla: []const u8, want: types.CheckStatus) !void {
    assert(tla.len > 0);
    assert(want == .ok or want == .assumption);
    var r = check_text(tla, "\n", .{});
    defer r.deinit(testing.allocator);
    if (r.status != want) std.debug.print("unexpected: {?s}\n", .{r.message});
    try testing.expectEqual(want, r.status);
    try expect_counts(&r, 0, 0, 0);
}

test "pipeline: TLC 1.8.0 skips other-length tuples in an enumerated tuple filter" {
    const head = "---- MODULE M ----\nEXTENDS Integers, FiniteSets\n";
    const holds = [_][]const u8{
        "ASSUME {<<a, b>> \\in {<<1, 2, 3>>} : a + b = 3} = {}\n",
        "ASSUME {<<a, b>> \\in {<<1, 2>>, <<1, 2, 3>>} : a + b = 3} = {<<1, 2>>}\n",
        "ASSUME {<<a, b>> \\in {<<>>, <<1>>, <<1, 2>>, <<1, 2, 3>>} : TRUE} = {<<1, 2>>}\n",
        "ASSUME {<<a, b, c>> \\in {<<1, 2>>} : TRUE} = {}\n",
        "ASSUME Cardinality({<<a, b>> \\in {<<1>>, <<1, 2>>} : TRUE}) = 1\n",
        // The predicate never runs on a skipped tuple (no division by zero).
        "ASSUME {<<a, b>> \\in {<<2, 1>>, <<1, 1, 3>>} : 1 \\div (a - b) = 1} = {<<2, 1>>}\n",
        // A tuple represented by a function on 1..n is a tuple (b6b70662).
        "ASSUME {<<a, b>> \\in {[i \\in 1..2 |-> i]} : a + b = 3} = {<<1, 2>>}\n",
        // Lazy membership in a filter over an enumerated set agrees with the eager filter.
        "ASSUME <<1, 2, 3>> \\notin {<<a, b>> \\in {<<1, 2, 3>>} : a + b = 3}\n",
        "ASSUME <<1>> \\notin {<<a, b>> \\in {<<1>>, <<1, 2>>} : TRUE}\n",
    };
    inline for (holds) |a| try expect_assume_status(head ++ a ++ "====\n", .ok);
    // Still refused, as by TLC 1.8.0: a non-tuple element, and a lazily represented domain
    // (TLC keeps `\X` as a SetPredValue, whose enumeration refuses a triple).
    const refused = [_][]const u8{
        "ASSUME {<<a, b>> \\in {1} : TRUE} = {}\n",
        "ASSUME {<<a, b>> \\in ({1} \\X {2} \\X {3}) : TRUE} = {}\n",
        "ASSUME {<<a, b>> \\in {[x |-> 1, y |-> 2]} : TRUE} = {}\n",
    };
    inline for (refused) |a| try expect_assume_status(head ++ a ++ "====\n", .assumption);
}

test "pipeline: TLC 1.8.0 binds a tuple-bound function parameter to a function on 1..n" {
    const head = "---- MODULE M ----\nEXTENDS Integers\n";
    const holds = [_][]const u8{
        "ASSUME [<<a, b>> \\in {[i \\in 1..2 |-> i]} |-> a + b] = [t \\in {<<1, 2>>} |-> 3]\n",
        "ASSUME [<<a, b>> \\in {[i \\in 1..2 |-> 10 * i]} |-> a + b][<<10, 20>>] = 30\n",
        "ASSUME LET f == [<<a, b>> \\in {[i \\in {1, 2} |-> i], <<3, 4>>} |-> a * b]\n" ++
            "       IN f[<<3, 4>>] = 12 /\\ f[<<1, 2>>] = 2\n",
    };
    inline for (holds) |a| try expect_assume_status(head ++ a ++ "====\n", .ok);
    // ed8c8f1c: a domain tuple of another length (or a non-tuple) is refused.
    const refused = [_][]const u8{
        "ASSUME DOMAIN [<<a, b>> \\in {<<1, 2, 3>>} |-> 42] = {<<1, 2, 3>>}\n",
        "ASSUME [<<a, b>> \\in {[x |-> 1, y |-> 2]} |-> 42] = [t \\in {<<1, 2>>} |-> 42]\n",
    };
    inline for (refused) |a| try expect_assume_status(head ++ a ++ "====\n", .assumption);
}

fn expect_inv_trace(tla: []const u8, cfg: []const u8, counts: [3]u32, last: []const u8) !void {
    assert(tla.len > 0 and cfg.len > 0);
    assert(counts[0] >= counts[1]);
    var r = check_text(tla, cfg, .{});
    defer r.deinit(testing.allocator);
    if (r.status != .invariant) std.debug.print("unexpected: {?s}\n", .{r.message});
    try testing.expectEqual(types.CheckStatus.invariant, r.status);
    try expect_counts(&r, counts[0], counts[1], counts[2]);
    try testing.expect(std.mem.indexOf(u8, r.trace_text.?, last) != null);
}

test "pipeline: TLC 1.8.0 applies a state-level function body in its own state (#1532)" {
    // tlaplus test-model Github1532{,En}.tla: 4 generated / 3 distinct / depth 3 in TLC 1.8.0
    // (each successor counted once, though Next reaches it through two disjuncts).
    const head =
        \\---- MODULE G ----
        \\EXTENDS Naturals
        \\VARIABLES x, f, y
        \\Init == x = 0 /\ y = 0 /\ f = [i \in UNION {1..2} |-> x = 0]
        \\Inv == y = 0
        \\View == <<x, y>>
        \\
    ;
    const step2 = "\\/ x = 0 /\\ x' = 1 /\\ UNCHANGED <<f, y>>\n";
    const stutter = "\\/ UNCHANGED <<x, f, y>>\n====\n";
    const cfg = "INIT Init\nNEXT Next\nVIEW View\nINVARIANT Inv\n";
    const last = "/\\ f = <<TRUE, TRUE>>\n/\\ x = 1\n/\\ y = 1";
    const plain = "Next ==\n" ++ step2 ++ "\\/ x = 1 /\\ f[1] /\\ y' = 1 /\\ UNCHANGED <<x, f>>\n";
    try expect_inv_trace(head ++ plain ++ stutter, cfg, .{ 4, 3, 3 }, last);
    const en = "Next ==\n" ++ step2 ++
        "\\/ x = 1 /\\ ENABLED (f[1] /\\ y' = 1) /\\ y' = 1 /\\ UNCHANGED <<x, f>>\n";
    try expect_inv_trace(head ++ en ++ stutter, cfg, .{ 4, 3, 3 }, last);
    const init_only =
        \\---- MODULE GI ----
        \\EXTENDS Naturals
        \\VARIABLES x, f, y
        \\Init == x = 1 /\ f = [i \in UNION {1..2} |-> i = x] /\ f[1] /\ y = 1
        \\Next == UNCHANGED <<x, f, y>>
        \\Inv == y = 0
        \\====
    ;
    const icfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    const ilast = "/\\ f = <<TRUE, FALSE>>\n/\\ x = 1\n/\\ y = 1";
    try expect_inv_trace(init_only, icfg, .{ 1, 1, 1 }, ilast);
}

test "pipeline: TLC 1.8.0 evaluates F'[1] and an action-level argument in the successor" {
    // tlaplus test-model PrimedFcnApply{,En}.tla and Github1532ActionArg{,En}.cfg.
    const primed =
        \\---- MODULE P ----
        \\VARIABLE x, y
        \\Init == x = 0 /\ y = 0
        \\F == [i \in {1} |-> i = x]
        \\NextFN == (x' = 1 /\ F'[1] /\ y' = 1) \/ UNCHANGED <<x, y>>
        \\Inv == y = 0
        \\====
    ;
    const pcfg = "INIT Init\nNEXT NextFN\nINVARIANT Inv\n";
    try expect_inv_trace(primed, pcfg, .{ 2, 2, 2 }, "/\\ x = 1\n/\\ y = 1");
    const primed_en =
        \\---- MODULE PE ----
        \\VARIABLE x
        \\Init == x = 0
        \\F == [i \in {1} |-> i = x]
        \\Next == (ENABLED (x' = 1 /\ F'[1]) /\ x' = 1) \/ UNCHANGED x
        \\Inv == x = 0
        \\====
    ;
    const ecfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    try expect_inv_trace(primed_en, ecfg, .{ 2, 2, 2 }, "x = 1");
    const action_arg =
        \\---- MODULE A ----
        \\VARIABLE x
        \\Init == x = 0
        \\Fcn(P) == [i \in {1} |-> P]
        \\Next == Fcn(x' = 1)[1]
        \\CanApply(P) == ENABLED Fcn(P)[1]
        \\NextEnabled == CanApply(x' = 1) /\ x' = 1
        \\Inv == x = 0
        \\====
    ;
    try expect_inv_trace(action_arg, ecfg, .{ 2, 2, 2 }, "x = 1");
    const acfg = "INIT Init\nNEXT NextEnabled\nINVARIANT Inv\n";
    try expect_inv_trace(action_arg, acfg, .{ 2, 2, 2 }, "x = 1");
    // Infinite-domain (truly lazy) primed F'[1] in Next and inside ENABLED (350f5ea6 + 691068b0).
    const lazy_primed =
        \\---- MODULE LP ----
        \\EXTENDS Naturals
        \\VARIABLE x, y
        \\Init == x = 0 /\ y = 0
        \\F == [i \in Nat |-> i = x]
        \\NextFN == (x' = 1 /\ F'[1] /\ y' = 1) \/ UNCHANGED <<x, y>>
        \\NextEn == (ENABLED (x' = 1 /\ F'[1]) /\ x' = 1 /\ y' = 1) \/ UNCHANGED <<x, y>>
        \\Inv == y = 0
        \\====
    ;
    try expect_inv_trace(lazy_primed, pcfg, .{ 2, 2, 2 }, "/\\ x = 1\n/\\ y = 1");
    const lecfg = "INIT Init\nNEXT NextEn\nINVARIANT Inv\n";
    try expect_inv_trace(lazy_primed, lecfg, .{ 2, 2, 2 }, "/\\ x = 1\n/\\ y = 1");
    // State-level lazy function body with disjunction produces 1 successor, not 2 (350f5ea6).
    const lazy_disj =
        \\---- MODULE LD ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\F == [i \in Nat |-> x = 0 \/ x = 0]
        \\Next == (F[1] /\ x' = 1) \/ UNCHANGED x
        \\====
    ;
    var rd = check_text(lazy_disj, "INIT Init\nNEXT Next\n", .{});
    defer rd.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, rd.status);
    try expect_counts(&rd, 4, 2, 2);
}

test "tlc 1.8.0: infinite lazy function state variable closure" {
    const lazy_state_var =
        \\---- MODULE LSV ----
        \\EXTENDS Naturals
        \\VARIABLES x, f, y
        \\Init == x = 0 /\ y = 0 /\ f = [i \in Nat |-> x = 0]
        \\Next ==
        \\    \/ (x = 0 /\ x' = 1 /\ UNCHANGED <<f, y>>)
        \\    \/ (x = 1 /\ f[1] /\ y' = 1 /\ UNCHANGED <<x, f>>)
        \\    \/ UNCHANGED <<x, f, y>>
        \\NextEn ==
        \\    \/ (x = 0 /\ x' = 1 /\ UNCHANGED <<f, y>>)
        \\    \/ (x = 1 /\ ENABLED (f[1] /\ y' = 1) /\ y' = 1 /\ UNCHANGED <<x, f>>)
        \\    \/ UNCHANGED <<x, f, y>>
        \\Inv == y = 0
        \\View == <<x, y>>
        \\====
    ;
    const lsv_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nVIEW View\n";
    var r_lsv = check_text(lazy_state_var, lsv_cfg, .{});
    defer r_lsv.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, r_lsv.status);
    const lsv_en_cfg = "INIT Init\nNEXT NextEn\nINVARIANT Inv\nVIEW View\n";
    var r_lsve = check_text(lazy_state_var, lsv_en_cfg, .{});
    defer r_lsve.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, r_lsve.status);
}

fn expect_inv_tiers(
    tla: []const u8,
    cfg: []const u8,
    generated: u64,
    distinct: u64,
    depth: u32,
) !void {
    assert(tla.len > 0 and cfg.len > 0);
    assert(distinct > 0 and generated >= distinct);
    for ([_]types.TierMode{ .auto, .force_general }) |tier| {
        var r = check_text(tla, cfg, .{ .workers = 1, .tier_mode = tier });
        defer r.deinit(testing.allocator);
        try testing.expectEqual(types.CheckStatus.invariant, r.status);
        try expect_counts(&r, generated, distinct, depth);
    }
}

test "v0122: function domain change and packed bailout soundness" {
    const fcn_cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    // RedFableTypeGrow: growing domain 1..2 -> 1..3 must bail out of packed JIT.
    const fcn_grow =
        \\---- MODULE RedFableTypeGrow ----
        \\EXTENDS Integers
        \\VARIABLE f
        \\TypeOK == f \in [1..2 -> {"a", "b"}]
        \\Init == f \in [1..2 -> {"a", "b"}]
        \\Flip == \E i \in 1..2 : f' = [f EXCEPT ![i] = IF @ = "a" THEN "b" ELSE "a"]
        \\Grow == f[1] = "b" /\ f[2] = "b" /\ f' = [i \in 1..3 |-> "b"]
        \\Next == Flip \/ Grow
        \\====
    ;
    try expect_inv_tiers(fcn_grow, fcn_cfg, 13, 5, 2);

    // Sibling domain shrink (1..2 -> 1..1), shift (1..2 -> 2..3), and range escape.
    const fcn_shrink =
        \\---- MODULE FcnShrink ----
        \\EXTENDS Integers
        \\VARIABLE f
        \\TypeOK == f \in [1..2 -> {"a", "b"}]
        \\Init == f \in [1..2 -> {"a", "b"}]
        \\Next == (\E i \in 1..2 : f' = [f EXCEPT ![i] = "a"])
        \\     \/ (f[1] = "b" /\ f[2] = "b" /\ f' = [i \in 1..1 |-> "b"])
        \\====
    ;
    try expect_inv_tiers(fcn_shrink, fcn_cfg, 13, 5, 2);

    const fcn_shift =
        \\---- MODULE FcnShift ----
        \\EXTENDS Integers
        \\VARIABLE f
        \\TypeOK == f \in [1..2 -> {"a", "b"}]
        \\Init == f \in [1..2 -> {"a", "b"}]
        \\Next == (\E i \in 1..2 : f' = [f EXCEPT ![i] = "a"])
        \\     \/ (f[1] = "b" /\ f[2] = "b" /\ f' = [i \in 2..3 |-> "b"])
        \\====
    ;
    try expect_inv_tiers(fcn_shift, fcn_cfg, 13, 5, 2);

    const fcn_escape =
        \\---- MODULE FcnEscape ----
        \\EXTENDS Integers
        \\VARIABLE f
        \\TypeOK == f \in [1..2 -> {"a", "b"}]
        \\Init == f \in [1..2 -> {"a", "b"}]
        \\Next == (\E i \in 1..2 : f' = [f EXCEPT ![i] = "a"])
        \\     \/ (f[1] = "b" /\ f[2] = "b" /\ f' = [i \in 1..2 |-> "c"])
        \\====
    ;
    try expect_inv_tiers(fcn_escape, fcn_cfg, 13, 5, 2);
}

test "v0122: record extra field, sequence elem domain, tuple domain bailouts" {
    const cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    // Record literal adding an extra field beyond inferred record schema.
    const rec_grow =
        \\---- MODULE RecGrow ----
        \\VARIABLE r
        \\TypeOK == r \in [a : {0, 1}, b : {0, 1}]
        \\Init == r = [a |-> 0, b |-> 0]
        \\Next == r' = [a |-> 1, b |-> 0, c |-> 1]
        \\====
    ;
    try expect_inv_tiers(rec_grow, cfg, 2, 2, 2);

    // Sequence assignment across mismatched element domains (Seq({1,2}) <- Seq({1,2,3})).
    const seq_mismatch =
        \\---- MODULE SeqMismatch ----
        \\EXTENDS Integers, Sequences
        \\VARIABLES s, t
        \\TypeOK == s \in {<<>>, <<1>>, <<2>>} /\ t \in {<<1, 3>>, <<3>>}
        \\Init == s = <<1>> /\ t = <<1, 3>>
        \\Next == (s' = Tail(t) /\ UNCHANGED t) \/ UNCHANGED <<s, t>>
        \\====
    ;
    try expect_inv_tiers(seq_mismatch, cfg, 2, 2, 2);

    // Multi-name quantifier (\A p, q \in crit : p = q) must not alias p and q in GPU/JIT.
    const multi_quant =
        \\---- MODULE MultiQuant ----
        \\VARIABLE crit
        \\TypeOK == crit \subseteq {1, 2} /\ (\A p, q \in crit : p = q)
        \\Init == crit = {1}
        \\Next == crit' = crit \union {2}
        \\====
    ;
    try expect_inv_tiers(multi_quant, cfg, 2, 2, 2);

    // Tuple literal assigned onto non-1..n function domain {2, 3}.
    const tuple_dom =
        \\---- MODULE TupleDom ----
        \\EXTENDS Integers
        \\VARIABLE f
        \\TypeOK == f \in [{2, 3} -> {"a", "b"}]
        \\Init == f = [i \in {2, 3} |-> "a"]
        \\Next == f' = <<"a", "b">>
        \\====
    ;
    try expect_inv_tiers(tuple_dom, cfg, 2, 2, 2);

    // Multi-variable function domain [i, j \in 1..2 |-> "a"] vs 1..2 domain.
    const fcn_multi =
        \\---- MODULE FcnMulti ----
        \\EXTENDS Integers
        \\VARIABLE f
        \\TypeOK == f \in [1..2 -> {"a", "b"}]
        \\Init == f = [i \in 1..2 |-> "a"]
        \\Next == f' = [i, j \in 1..2 |-> "a"]
        \\====
    ;
    try expect_inv_tiers(fcn_multi, cfg, 2, 2, 2);
}

test "v0122: temporal init atom evaluation and tableau pruning parity" {
    const gpa = testing.allocator;
    const io = testing.io;
    const cfg = "SPECIFICATION Spec\nINVARIANT Inv\nPROPERTY Prop\n";
    // []ENABLED is an implied invariant (level < 2), checked after explicit Inv.
    const box_en =
        \\---- MODULE BoxEn ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = x
        \\Spec == Init /\ [][Next]_x
        \\Inv == x = 1
        \\Prop == [](ENABLED (x' = (CHOOSE y \in {1} : FALSE)))
        \\====
    ;
    try expect_fuzztla_status(gpa, io, box_en, cfg, .invariant);
    const box_en_alone =
        \\---- MODULE BoxEnAlone ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = x
        \\Spec == Init /\ [][Next]_x
        \\Prop == [](ENABLED (x = 1 /\ x' = 1))
        \\====
    ;
    const prop_cfg = "SPECIFICATION Spec\nPROPERTY Prop\n";
    try expect_fuzztla_status(gpa, io, box_en_alone, prop_cfg, .invariant);

    // Short-circuiting tableau init predicates (50721bd0713d) and pure PEM ([]<>/<>[]).
    const short_tab =
        \\---- MODULE ShortTab ----
        \\EXTENDS Integers
        \\VARIABLE v
        \\Init == v = FALSE
        \\Next == UNCHANGED v
        \\Spec == Init /\ [][Next]_v
        \\Inv == v
        \\Bad == (CHOOSE y \in {1} : FALSE) = 0
        \\Prop == <>([](((v ~> <>([]Bad ~> v)) ~> FALSE) ~> v) ~> FALSE) ~> v
        \\====
    ;
    try expect_fuzztla_status(gpa, io, short_tab, cfg, .invariant);
    const pem_head =
        \\---- MODULE PemHead ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Next == UNCHANGED x
        \\Spec == Init /\ [][Next]_x
        \\Inv == x = 1
        \\Bad == (CHOOSE y \in {1} : FALSE) = 0
        \\
    ;
    try expect_fuzztla_status(gpa, io, pem_head ++ "Prop == []<>Bad\n====\n", cfg, .invariant);
    try expect_fuzztla_status(gpa, io, pem_head ++ "Prop == <>[]Bad\n====\n", cfg, .invariant);
    try expect_fuzztla_status(gpa, io, pem_head ++ "Prop == [][]Bad\n====\n", cfg, .runtime_error);

    // Dead atom under <>FALSE ~> ... pruned by alpha-first tableau (08f77ca36c4a).
    const dead_atom =
        \\---- MODULE DeadAtom ----
        \\EXTENDS Integers
        \\VARIABLE step
        \\Init == step = 0
        \\Next == (step < 5 /\ step' = step + 1) \/ UNCHANGED step
        \\Inv == -step <= step
        \\Spec == Init /\ [][Next]_step
        \\Prop == <>((<>FALSE ~> (([](CASE step > 1 -> FALSE) => FALSE) => FALSE)) ~> FALSE)
        \\====
    ;
    var r = check_text(dead_atom, cfg, .{ .workers = 1, .check_deadlock = false });
    defer r.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.property, r.status);
    try expect_counts(&r, 12, 6, 6);
}

test "v0123: corpus109 ttla-013..016, QuantHoist, SymFault, grammar, and E0 telemetry" {
    const gpa = testing.allocator;
    const io = testing.io;
    // ttla-013: [][A]_FALSE must evaluate A even on constant/stuttering subscript.
    const t013_cfg = "SPECIFICATION Spec\nPROPERTY Prop\n";
    const t013_a =
        \\---- MODULE T013A ----
        \\EXTENDS Integers, Sequences
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = x
        \\Spec == Init /\ [][Next]_x
        \\Prop == [][<<>>[1] = 1]_FALSE
        \\====
    ;
    try expect_fuzztla_status(gpa, io, t013_a, t013_cfg, .runtime_error);
    const t013_b =
        \\---- MODULE T013B ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = x
        \\Spec == Init /\ [][Next]_x
        \\Prop == [][(1 + "a") = 0]_FALSE
        \\====
    ;
    try expect_fuzztla_status(gpa, io, t013_b, t013_cfg, .runtime_error);

    // ttla-014: [][]P and []~<>~P report violation before later Next runtime error (1w and 4w).
    const t014 =
        \\---- MODULE T014 ----
        \\EXTENDS Integers, Sequences
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = <<1, 2>>[x + 1]
        \\Spec == Init /\ [][Next]_x
        \\Prop == [][](x < 1)
        \\====
    ;
    for ([_]u32{ 1, 4 }) |w| {
        var r = check_text(t014, t013_cfg, .{ .workers = w, .check_deadlock = false });
        defer r.deinit(gpa);
        try testing.expectEqual(@as(u8, 12), r.exit_code());
    }
    // corpus109 (0dc0252e, ede71204): when Next(state 0) itself errors before completing, TLC
    // exits 75 in getNextStates before doNextCheckLiveness runs (do not override with [][]P).
    const t014_err0 =
        \\---- MODULE T014Err0 ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Next == (\E p \in {CHOOSE z \in {1} : FALSE} : x' = 1) \/ UNCHANGED x
        \\Spec == Init /\ [][Next]_x
        \\Prop == [][](x > 1)
        \\====
    ;
    for ([_]u32{ 1, 4 }) |w| {
        var r = check_text(t014_err0, t013_cfg, .{ .workers = w, .check_deadlock = false });
        defer r.deinit(gpa);
        try testing.expectEqual(@as(u8, 75), r.exit_code());
    }
    // corpus109 (127acb09, ecc117cb): when Inv fails on a successor of state 0, expand(0) has
    // not completed (`completed_expands == 0`), so error 76 must not be overridden by [][]P.
    const t014_succ_err =
        \\---- MODULE T014SuccErr ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x = 0 /\ x' \in {1, 2, 3}
        \\Spec == Init /\ [][Next]_x
        \\Inv == x < 3 \/ (1 \div (x - 3) = 0)
        \\Prop == [][](x > 0)
        \\====
    ;
    const t014_succ_cfg = "SPECIFICATION Spec\nINVARIANT Inv\nPROPERTY Prop\n";
    for ([_]u32{ 1, 4 }) |w| {
        var r = check_text(t014_succ_err, t014_succ_cfg, .{
            .workers = w,
            .check_deadlock = false,
        });
        defer r.deinit(gpa);
        try testing.expectEqual(@as(u8, 76), r.exit_code());
    }

    // ttla-015: lazy fcn_def inside primed record/tuple under ENABLED and Next.
    const t015_cfg = "SPECIFICATION Spec\nINVARIANT Inv\n";
    const t015_rec =
        \\---- MODULE T015Rec ----
        \\EXTENDS Integers
        \\VARIABLE x, y
        \\Init == x = 0 /\ y = 0
        \\Next == x < 2 /\ [a |-> [t \in {1} |-> x], b |-> 1]'["b"] = 1 /\ x' = x + 1 /\ y' = y
        \\Spec == Init /\ [][Next]_<<x, y>>
        \\Inv == ENABLED ([a |-> [t \in {1} |-> x], b |-> 1]'["b"] = 1)
        \\====
    ;
    try expect_fuzztla_status(gpa, io, t015_rec, t015_cfg, .ok);
    const t015_bad =
        \\---- MODULE T015Bad ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = x
        \\Spec == Init /\ [][Next]_x
        \\Inv == ENABLED ([a |-> x, b |-> 1]'["b"] = 1)
        \\====
    ;
    try expect_fuzztla_status(gpa, io, t015_bad, t015_cfg, .runtime_error);

    // ttla-016: labeled empty quant and constant TRUE disjunct exit 77 (tautology).
    const t016_a =
        \\---- MODULE T016A ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = x
        \\Spec == Init /\ [][Next]_x
        \\Prop == lbl :: (\A q \in {} : <>(x > 5))
        \\====
    ;
    var r16a = check_text(t016_a, t013_cfg, .{ .workers = 1, .check_deadlock = false });
    defer r16a.deinit(gpa);
    try testing.expectEqual(@as(u8, 77), r16a.exit_code());
    const t016_b =
        \\---- MODULE T016B ----
        \\EXTENDS Integers, Sequences
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = x
        \\Spec == Init /\ [][Next]_x
        \\Prop == <>[]FALSE \/ <<TRUE>>[1]
        \\====
    ;
    var r16b = check_text(t016_b, t013_cfg, .{ .workers = 1, .check_deadlock = false });
    defer r16b.deinit(gpa);
    try testing.expectEqual(@as(u8, 77), r16b.exit_code());

    // QuantHoist soundness: do not hoist x = 1 across partial i \div x = 1.
    const qh =
        \\---- MODULE QuantHoist ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == UNCHANGED x
        \\Inv == ~(\E i \in {1, 2} : (i \div x = 1) /\ x = 1)
        \\====
    ;
    var rqh = check_text(qh, "INIT Init\nNEXT Next\nINVARIANT Inv\n", .{
        .workers = 1,
        .check_deadlock = false,
    });
    defer rqh.deinit(gpa);
    try testing.expectEqual(@as(u8, 75), rqh.exit_code());

    // SymFault soundness: --symbolic must not falsely prove safety when Next faults at x = 1.
    const sf =
        \\---- MODULE SymFault ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLE x
        \\Init == x = 0
        \\Next == (x = 0 /\ x' = 1) \/ (x = 1 /\ <<1>>[x + 1] = 0 /\ FALSE /\ x' = x)
        \\Inv == x >= 0
        \\====
    ;
    var rsf = check_text(sf, "INIT Init\nNEXT Next\nINVARIANT Inv\n", .{
        .workers = 1,
        .check_deadlock = false,
        .symbolic = true,
    });
    defer rsf.deinit(gpa);
    try testing.expect(!rsf.symbolic_proved);
    try testing.expect(rsf.status != .ok);

    // stdlib grammar (#38): "an integer" (not "a integer") + E0 jit_decline_reason.
    const gr =
        \\---- MODULE Gram ----
        \\EXTENDS Sequences
        \\VARIABLE x
        \\Init == x = SubSeq(<<1, 2>>, "a", 2)
        \\Next == x' = x
        \\====
    ;
    var rgr = check_text(gr, "INIT Init\nNEXT Next\n", .{ .workers = 1 });
    defer rgr.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.runtime_error, rgr.status);
    try testing.expect(std.mem.indexOf(u8, rgr.message.?, "an integer") != null);

    // E0 telemetry: temporal spec records explicit jit_decline_reason.
    const e0_tla =
        \\---- MODULE E0Decline ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = 1 - x
        \\Spec == Init /\ [][Next]_x
        \\Prop == <>[](x \in {0, 1})
        \\====
    ;
    var re0 = check_text(e0_tla, t013_cfg, .{ .workers = 1, .check_deadlock = false });
    defer re0.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, re0.status);
    try testing.expect(!re0.used_jit);
    try testing.expect(re0.jit_decline_reason != null);
}

test "track2: jit decline bitpack skip guard and single ASSUME/Lowered pass" {
    const gpa = testing.allocator;
    try testing.expect(!jit_decline_proves_bitpack_ineligible(null));
    try testing.expect(!jit_decline_proves_bitpack_ineligible(
        "temporal properties need the default engine",
    ));
    try testing.expect(!jit_decline_proves_bitpack_ineligible(
        "x86_64 JIT is not supported on this target",
    ));
    try testing.expect(!jit_decline_proves_bitpack_ineligible(
        "SYMMETRY/VIEW need the default engine",
    ));
    try testing.expect(!jit_decline_proves_bitpack_ineligible(
        "state bit width exceeds GPU word capacity",
    ));
    try testing.expect(jit_decline_proves_bitpack_ineligible(
        "extended domain inference could not bound every variable",
    ));
    try testing.expect(jit_decline_proves_bitpack_ineligible(
        "bit-packed lowering has non-exact generated state count",
    ));

    // Verify ASSUME + Lowered reuse across tier fallthrough on a non-JIT temporal model.
    const tla =
        \\---- MODULE SingleAssume ----
        \\EXTENDS Integers, FiniteSets, TLC
        \\VARIABLE s
        \\ASSUME TLCSet(1, 7) /\ TLCGet(1) = 7
        \\Init == s = {} /\ TLCGet(1) = 7
        \\Next == s' = IF Cardinality(s) < 2 THEN s \cup {Cardinality(s)} ELSE s
        \\Spec == Init /\ [][Next]_s /\ WF_s(Next)
        \\Prop == <>(s = {0, 1})
        \\====
    ;
    const cfg = "SPECIFICATION Spec\nPROPERTY Prop\n";
    var r = check_text(tla, cfg, .{ .workers = 1, .check_deadlock = false });
    defer r.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, r.status);
    try testing.expectEqual(@as(u64, 3), r.distinct);
    try testing.expect(r.jit_decline_reason != null);
}

test "v014: WF non-var subscript short-circuits false action and bitpack empty init liveness ok" {
    const gpa = testing.allocator;

    // 10k FuzzTLA dispute (480062066a1f): WF_(CASE FALSE -> 0)(var0) with var0 = FALSE must
    // short-circuit <<var0>>_v without evaluating the failing CASE subscript (rc=13, not rc=75).
    const wf_tla =
        \\---- MODULE MiniWfShortCircuit ----
        \\EXTENDS Integers
        \\VARIABLES var0, step
        \\Init == var0 = FALSE /\ step = 0
        \\Next == (step < 2 /\ var0' = FALSE /\ step' = step + 1) \/ UNCHANGED <<var0, step>>
        \\Fairness == WF_(CASE FALSE -> 0)(var0)
        \\Spec == Init /\ [][Next]_<<var0, step>> /\ Fairness
        \\Prop == <>(FALSE)
        \\Liveness == Fairness => Prop
        \\====
    ;
    const wf_cfg = "SPECIFICATION Spec\nPROPERTY Liveness\n";
    var wf_res = check_text(wf_tla, wf_cfg, .{ .workers = 1, .check_deadlock = false });
    defer wf_res.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.property, wf_res.status);

    // 10k FuzzTLA crash (aec3d3dd0bf6): bitpack tier with 0 initial states + PROPERTY Liveness
    // must return ok (0 distinct states) rather than panicking in liveness.check_liveness.
    const empty_tla =
        \\---- MODULE EmptyInitBitpackLive ----
        \\EXTENDS Integers
        \\VARIABLES x, step
        \\Init == x \in { v \in BOOLEAN : FALSE } /\ step = 0
        \\Next == (step < 2 /\ x' = x /\ step' = step + 1) \/ UNCHANGED <<x, step>>
        \\Spec == Init /\ [][Next]_<<x, step>>
        \\Prop == <>(x)
        \\====
    ;
    const empty_cfg = "SPECIFICATION Spec\nPROPERTY Prop\n";
    var empty_res = check_text(empty_tla, empty_cfg, .{
        .workers = 1,
        .check_deadlock = false,
        .tier_mode = .force_bitpack,
    });
    defer empty_res.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, empty_res.status);
    try testing.expectEqual(@as(u64, 0), empty_res.distinct);
}
