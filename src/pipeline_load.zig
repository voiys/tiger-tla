//! Model loading from disk: module loading, configuration parsing, `ENABLED` synthesis for
//! fairness, and evaluator environment setup with TLC exit-code mapping.
//!
//! Extracted from `pipeline.zig` as a lower-level sibling module (never imports `pipeline.zig`).
//! No function here calls itself.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const cfg_parser = @import("cfg_parser.zig");
const eval = @import("eval.zig");
const intern = @import("intern.zig");
const module_loader = @import("module_loader.zig");
const pipe_base = @import("pipeline_base.zig");
const typecheck = @import("typecheck.zig");
const types = @import("types.zig");

const Allocator = std.mem.Allocator;
const NodeId = ast.NodeId;
const invalid = intern.invalid_id;
const OomError = pipe_base.OomError;
const failure = pipe_base.failure;
const Model = pipe_base.Model;
const keep_eval_255 = pipe_base.keep_eval_255;

pub const cfg_size_max: u32 = 1 << 20;

pub fn prepare_file_env(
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

pub fn prepare_model_from_file(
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
    var local_sources: std.ArrayList(module_loader.SourceSlice) = .empty;
    defer module_loader.free_sources(gpa, &local_sources);
    const active_sources = sources_opt orelse &local_sources;
    module_loader.load_diag_opts(gpa, io, &m.strings, &m.store, spec_path, &loaded, &diag, .{
        .library_dirs = opts.library_dirs,
        .record_sources = active_sources,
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
    try attach_var_type_hints(gpa, m, loaded.modules.items, active_sources.items);
    assert(m.root < m.store.modules.items.len);
    return null;
}

/// Computes optional Snowcat variable type hints from loaded module sources.
/// Leaves `m.var_type_hints` as `null` when untyped or typecheck reports errors.
pub fn attach_var_type_hints(
    gpa: Allocator,
    m: *Model,
    mod_ids: []const ast.ModuleId,
    sources: []const module_loader.SourceSlice,
) OomError!void {
    assert(m.root < m.store.modules.items.len);
    assert(m.var_type_hints == null);
    if (mod_ids.len == 0 or sources.len == 0) return;
    const mod_srcs = try gpa.alloc([]const u8, mod_ids.len);
    defer gpa.free(mod_srcs);
    for (mod_ids, 0..) |mid, i| {
        const mname = m.strings.get(m.store.modules.items[mid].name);
        var found: []const u8 = "";
        for (sources) |s| {
            if (std.mem.eql(u8, s.name, mname)) {
                found = s.bytes;
                break;
            }
        }
        mod_srcs[i] = found;
    }
    m.var_type_hints = try typecheck.infer_var_types(
        gpa,
        &m.strings,
        &m.store,
        mod_ids,
        mod_srcs,
        m.root,
    );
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
pub fn parse_cfg(gpa: Allocator, m: *Model, text: []const u8) OomError!?types.CheckResult {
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
pub fn synthesize_enabled(gpa: Allocator, m: *Model) OomError!void {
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
pub fn init_env(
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
    m.env.var_type_hints = m.var_type_hints;
    m.var_type_hints = null;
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
