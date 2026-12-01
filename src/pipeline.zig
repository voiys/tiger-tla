//! The end-to-end checking pipeline: load modules (from disk or one in-memory buffer), parse the
//! configuration, build the `eval.ModelEnv`, run the safety search on a state-storage tier and,
//! when the configuration has temporal properties, the CSR liveness check.
//!
//! Every entry point returns a `types.CheckResult` (never an error): setup problems map to TLC's
//! exit codes (150 parse error, 151 config error, 255 runtime error), violations to 11/12/13.
//!
//! Liveness needs the values of every reachable state, and `general_bfs.run_general_bfs` drops its
//! stored rows when it returns. The rows are therefore rebuilt by replaying the search along the
//! returned graph: initial states in enumeration order, and every state expanded once with its
//! successors matched to the graph's edges (which are recorded in generation order). Assertions
//! pin the replay to the graph, so a divergence crashes instead of checking the wrong states.
//!
//! No function here calls itself: temporal formulas are lowered with an explicit work stack.
const std = @import("std");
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
const general_bfs = @import("general_bfs.zig");
const bitpack_infer = @import("bitpack_infer.zig");
const liveness = @import("liveness.zig");

const Allocator = std.mem.Allocator;
const ValueId = value.ValueId;
const NodeId = ast.NodeId;
const StrId = intern.StrId;
const TempId = liveness.TempId;
const invalid = intern.invalid_id;

/// The bitpack tier is wired in once `bitpack_infer.zig` provides its entry point.
const has_bitpack = @hasDecl(bitpack_infer, "try_run_bitpack") and
    @hasDecl(bitpack_infer, "PackedGraphData");

const cfg_size_max: u32 = 1 << 20;
const lower_steps_max: u32 = 1 << 22;
const walk_steps_max: u32 = 1 << 24;

comptime {
    assert(cfg_size_max <= lexer.source_size_max);
    assert(lower_steps_max < walk_steps_max);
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
    var out = buffers_outcome(gpa, tla_src, cfg_src_opt, opts) catch out_of_memory(gpa);
    out.result.elapsed_ms = elapsed_since(io, start);
    return out;
}

fn elapsed_since(io: std.Io, start: std.Io.Timestamp) u64 {
    const ms = start.durationTo(std.Io.Timestamp.now(io, .awake)).toMilliseconds();
    assert(ms >= 0);
    assert(ms < 1 << 50);
    return @intCast(ms);
}

fn out_of_memory(gpa: Allocator) Outcome {
    const message = gpa.dupe(u8, "Out of memory.") catch null;
    assert(types.CheckStatus.runtime_error.exit_code() == 255);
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
    defer m.destroy(gpa);
    if (try load_file(gpa, io, m, spec_path)) |r| return .{ .result = r };
    const derived = try default_cfg_path(gpa, spec_path);
    defer gpa.free(derived);
    const cfg_path = cfg_path_opt orelse derived;
    const limit: std.Io.Limit = .limited(cfg_size_max);
    const text = std.Io.Dir.cwd().readFileAlloc(io, cfg_path, gpa, limit) catch |err| {
        return .{ .result = try cfg_read_failure(gpa, cfg_path, err) };
    };
    defer gpa.free(text);
    if (try parse_cfg(gpa, m, text)) |r| return .{ .result = r };
    return run_model(gpa, m, opts);
}

fn buffers_outcome(
    gpa: Allocator,
    tla_src: []const u8,
    cfg_src_opt: ?[]const u8,
    opts: types.CheckOptions,
) OomError!Outcome {
    assert(tla_src.len > 0);
    assert(opts.workers >= 1);
    const m = try Model.create(gpa);
    defer m.destroy(gpa);
    var diagnostic: parser.Diagnostic = .{};
    const parsed = parser.parse_module_diagnostic(gpa, &m.strings, &m.store, tla_src, &diagnostic);
    m.root = parsed catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        return .{ .result = try failure(
            gpa,
            .parse_error,
            "Could not parse the TLA+ module: {s} at line {d}, column {d}.",
            .{ @errorName(err), diagnostic.line, diagnostic.column },
        ) };
    };
    const cfg_src = cfg_src_opt orelse return .{ .result = try failure(
        gpa,
        .config_error,
        "No configuration was given: TLC needs a .cfg (INIT/NEXT or SPECIFICATION).",
        .{},
    ) };
    if (try parse_cfg(gpa, m, cfg_src)) |r| return .{ .result = r };
    return run_model(gpa, m, opts);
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
) OomError!?types.CheckResult {
    assert(spec_path.len > 0);
    assert(m.root == invalid);
    var loaded: module_loader.Loaded = undefined;
    module_loader.load(gpa, io, &m.strings, &m.store, spec_path, &loaded) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        if (err == error.FileNotFound) return try failure(
            gpa,
            .parse_error,
            "Cannot find source file for module {s} (or a module it uses).",
            .{spec_path},
        );
        return try failure(
            gpa,
            .parse_error,
            "Could not load module {s}: {s}.",
            .{ spec_path, @errorName(err) },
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
    cfg_parser.parse(gpa, &m.strings, text, &m.cfg) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        return try failure(
            gpa,
            .config_error,
            "TLC found an error in the configuration file: {s}.",
            .{@errorName(err)},
        );
    };
    if (m.cfg.spec_name == invalid and m.cfg.init_name == invalid) return try failure(
        gpa,
        .config_error,
        "The configuration file did not specify the initial state predicate.",
        .{},
    );
    assert(m.cfg.spec_name != invalid or m.cfg.init_name != invalid);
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

/// Builds the evaluator; a result means the model could not be set up.
fn init_env(gpa: Allocator, m: *Model) OomError!?types.CheckResult {
    assert(!m.env_ready);
    assert(m.root < m.store.modules.items.len);
    eval.ModelEnv.init_in_place(&m.env, gpa, &m.strings, &m.store, m.root, &m.cfg) catch |err|
        switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            // `init_in_place` frees the evaluator (and its error text) when setup fails.
            error.ConfigFailed => return try failure(
                gpa,
                .config_error,
                "The model could not be set up from the configuration (ModelEnv setup failed).",
                .{},
            ),
            error.EvalFailed => return try failure(
                gpa,
                .runtime_error,
                "Evaluating the constants or definitions of the model failed during setup.",
                .{},
            ),
        };
    m.env_ready = true;
    assert(m.env.frozen);
    return null;
}

fn run_model(gpa: Allocator, m: *Model, opts: types.CheckOptions) OomError!Outcome {
    assert(m.root != invalid);
    assert(opts.workers >= 1);
    try synthesize_enabled(gpa, m);
    if (try init_env(gpa, m)) |r| return .{ .result = r };
    var check = opts;
    check.record_graph = m.env.live_props.items.len > 0;
    const run: Run = .{ .gpa = gpa, .env = &m.env, .enabled = &m.enabled, .opts = check };
    return run.search();
}

// ==================================================================== tiers

const Run = struct {
    gpa: Allocator,
    env: *eval.ModelEnv,
    enabled: *const EnabledMap,
    opts: types.CheckOptions,

    fn search(run: Run) OomError!Outcome {
        assert(run.env.frozen);
        assert(run.opts.record_graph == (run.env.live_props.items.len > 0));
        switch (run.opts.tier_mode) {
            .force_general => return .{ .result = try run.general() },
            .auto => {
                if (!run.opts.record_graph) {
                    if (try BitpackTier.run(run)) |r| return .{ .result = r };
                }
                return .{ .result = try run.general() };
            },
            .force_bitpack => {
                if (try BitpackTier.run(run)) |r| return .{ .result = r };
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

    /// The general tier: safety search, then liveness when there are temporal properties.
    fn general(run: Run) OomError!types.CheckResult {
        assert(run.env.frozen);
        assert(run.opts.workers >= 1);
        var graph = types.CsrGraph.init_empty();
        defer graph.deinit(run.gpa);
        const want: ?*types.CsrGraph = if (run.opts.record_graph) &graph else null;
        var r = try general_bfs.run_general_bfs(run.gpa, run.env, run.opts, want);
        errdefer r.deinit(run.gpa);
        if (r.status == .ok and run.opts.record_graph) try run.general_live(&graph, &r);
        return r;
    }

    fn general_live(run: Run, graph: *const types.CsrGraph, r: *types.CheckResult) OomError!void {
        assert(r.status == .ok);
        assert(graph.state_count == r.distinct);
        if (run.env.view != null or run.env.symmetry != null) return set_failure(
            run.gpa,
            r,
            .runtime_error,
            "Checking temporal properties together with VIEW or SYMMETRY is not supported.",
            .{},
        );
        var rows: std.ArrayList(ValueId) = .empty;
        defer rows.deinit(run.gpa);
        rebuild_rows(run.gpa, run.env, graph, &rows) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            return set_failure(run.gpa, r, .runtime_error, "Rebuilding the states for the " ++
                "temporal check failed:\n{s}", .{run.env.error_text()});
        };
        try check_live(run, graph, rows.items, r);
    }

    /// Runs both tiers and requires identical safety results before checking liveness.
    fn compare(run: Run) OomError!Outcome {
        assert(run.opts.tier_mode == .compare_tiers);
        assert(run.env.frozen);
        var graph = types.CsrGraph.init_empty();
        defer graph.deinit(run.gpa);
        const want: ?*types.CsrGraph = if (run.opts.record_graph) &graph else null;
        var r = try general_bfs.run_general_bfs(run.gpa, run.env, run.opts, want);
        errdefer r.deinit(run.gpa);
        var packed_run = run;
        packed_run.opts.record_graph = false;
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
        if (r.status == .ok and run.opts.record_graph) try run.general_live(&graph, &r);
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
    /// The bitpack result, or null when the tier declines the model (it only reports successes).
    fn run(r: Run) OomError!?types.CheckResult {
        assert(r.env.frozen);
        assert(r.opts.workers >= 1);
        var result: types.CheckResult = undefined;
        var packed_graph: bitpack_infer.PackedGraphData = undefined;
        const want: ?*bitpack_infer.PackedGraphData = if (r.opts.record_graph)
            &packed_graph
        else
            null;
        const attempt = bitpack_infer.try_run_bitpack(r.gpa, r.env, r.opts, &result, want);
        const accepted = attempt catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            return try failure(r.gpa, .runtime_error, "The bitpack tier failed: {s}.", .{
                @errorName(err),
            });
        };
        if (!accepted) return null;
        assert(result.used_bitpack);
        if (want == null) return result;
        defer packed_graph.deinit(r.gpa);
        errdefer result.deinit(r.gpa);
        try packed_live(r, &packed_graph, &result);
        return result;
    }

    fn packed_live(
        r: Run,
        pg: *const bitpack_infer.PackedGraphData,
        result: *types.CheckResult,
    ) OomError!void {
        assert(result.status == .ok);
        assert(pg.graph.state_count == result.distinct);
        const n = r.env.var_count();
        var rows: std.ArrayList(ValueId) = .empty;
        defer rows.deinit(r.gpa);
        try rows.resize(r.gpa, @as(usize, n) * pg.graph.state_count);
        var s: u32 = 0;
        while (s < pg.graph.state_count) : (s += 1) {
            const slot = rows.items[@as(usize, s) * n ..][0..n];
            pg.decode(r.env, s, slot) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                return set_failure(r.gpa, result, .runtime_error, "Decoding packed state " ++
                    "{d} for the temporal check failed: {s}.", .{ s, @errorName(err) });
            };
            for (slot) |*v| v.* = r.env.pool.promote(v.*) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                return set_failure(r.gpa, result, .runtime_error, "{s}", .{r.env.error_text()});
            };
            r.env.reset_scratch();
        }
        try check_live(r, &pg.graph, rows.items, result);
    }
} else struct {
    fn run(r: Run) OomError!?types.CheckResult {
        assert(r.env.frozen);
        assert(!has_bitpack);
        return null;
    }
};

// ==================================================================== state rows for liveness

fn all_hold(
    env: *eval.ModelEnv,
    preds: []const eval.Pred,
    cur: []const ValueId,
    nxt: ?[]const ValueId,
) eval.Error!bool {
    assert(cur.len == env.var_count());
    assert(preds.len <= std.math.maxInt(u32));
    for (preds) |p| {
        if (!try env.eval_pred(p, cur, nxt)) return false;
    }
    return true;
}

/// Rebuilds the permanent value rows of every state of `graph` (see the file comment).
fn rebuild_rows(
    gpa: Allocator,
    env: *eval.ModelEnv,
    graph: *const types.CsrGraph,
    rows: *std.ArrayList(ValueId),
) eval.Error!void {
    graph.validate();
    assert(rows.items.len == 0);
    const n = env.var_count();
    try rows.resize(gpa, @as(usize, n) * graph.state_count);
    if (graph.state_count == 0 or n == 0) return;
    const filled = try gpa.alloc(bool, graph.state_count);
    defer gpa.free(filled);
    @memset(filled, false);
    try replay_inits(gpa, env, graph, rows.items, filled);
    var succ: std.ArrayList(ValueId) = .empty;
    defer succ.deinit(gpa);
    var acts: std.ArrayList(u32) = .empty;
    defer acts.deinit(gpa);
    var s: u32 = 0;
    while (s < graph.state_count) : (s += 1) {
        assert(filled[s]);
        succ.clearRetainingCapacity();
        acts.clearRetainingCapacity();
        const cur = rows.items[@as(usize, s) * n ..][0..n];
        try env.eval_next(cur, &succ, &acts);
        try replay_successors(env, graph, rows.items, filled, s, succ.items, acts.items);
        env.reset_scratch();
    }
}

/// Initial states get ids 0, 1, ... in enumeration order, skipping duplicates and states
/// outside the CONSTRAINT (as the search stores them).
fn replay_inits(
    gpa: Allocator,
    env: *eval.ModelEnv,
    graph: *const types.CsrGraph,
    rows: []ValueId,
    filled: []bool,
) eval.Error!void {
    assert(filled.len == graph.state_count);
    assert(env.view == null and env.symmetry == null);
    const n = env.var_count();
    var tmp: std.ArrayList(ValueId) = .empty;
    defer tmp.deinit(gpa);
    try env.eval_init(&tmp);
    var seen: std.StringHashMapUnmanaged(u32) = .empty;
    defer seen.deinit(gpa);
    var next: u32 = 0;
    var k: usize = 0;
    while ((k + 1) * n <= tmp.items.len and next < graph.init_indices.len) : (k += 1) {
        const r = tmp.items[k * n ..][0..n];
        if (!try all_hold(env, env.constraints.items, r, null)) continue;
        const slot = rows[@as(usize, next) * n ..][0..n];
        for (r, slot) |v, *d| d.* = try env.pool.promote(v);
        // Promoted values are shared, so equal states have equal rows of ids.
        const gop = try seen.getOrPut(gpa, std.mem.sliceAsBytes(slot));
        if (gop.found_existing) continue;
        gop.value_ptr.* = next;
        assert(graph.init_indices[next] == next);
        filled[next] = true;
        next += 1;
    }
    assert(next == graph.init_indices.len);
    env.reset_scratch();
}

/// Matches the in-model successors of state `s` (in generation order) to its graph edges.
fn replay_successors(
    env: *eval.ModelEnv,
    graph: *const types.CsrGraph,
    rows: []ValueId,
    filled: []bool,
    s: u32,
    succ: []const ValueId,
    acts: []const u32,
) eval.Error!void {
    const n = env.var_count();
    assert(succ.len == acts.len * n);
    assert(filled[s]);
    const cur = rows[@as(usize, s) * n ..][0..n];
    var edge = graph.offsets[s];
    for (acts, 0..) |act, k| {
        const t = succ[k * n ..][0..n];
        if (!try all_hold(env, env.constraints.items, t, null)) continue;
        if (!try all_hold(env, env.action_constraints.items, cur, t)) continue;
        assert(edge < graph.offsets[s + 1]);
        assert(graph.edge_acts[edge] == @as(i32, @intCast(act)));
        const to = graph.edges[edge];
        edge += 1;
        if (filled[to]) continue;
        assert(graph.parent[to] == s);
        assert(graph.in_act[to] == @as(i32, @intCast(act)));
        const slot = rows[@as(usize, to) * n ..][0..n];
        for (t, slot) |v, *d| d.* = try env.pool.promote(v);
        filled[to] = true;
    }
    assert(edge == graph.offsets[s + 1]);
}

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
    node: NodeId,
    env: u32,
    name: StrId,
};

const LowerError = liveness.Error || error{Unsupported};

const Item = struct {
    node: NodeId,
    env: u32,
    exit: bool,
};

/// Lowers fairness conditions and properties (AST + evaluator environments) into a
/// `TempExprPool`, registering every state/action/ENABLED atom it meets.
const Lowerer = struct {
    gpa: Allocator,
    env: *eval.ModelEnv,
    pool: *liveness.TempExprPool,
    enabled: *const EnabledMap,
    atoms: std.ArrayList(Atom) = .empty,
    stack: std.ArrayList(Item) = .empty,
    results: std.ArrayList(TempId) = .empty,
    walk: std.ArrayList(NodeId) = .empty,
    name: StrId = invalid,
    why: []const u8 = "",
    why_node: NodeId = invalid,

    fn deinit(self: *Lowerer) void {
        assert(self.atoms.items.len < invalid);
        assert(self.results.items.len <= self.results.capacity);
        self.atoms.deinit(self.gpa);
        self.stack.deinit(self.gpa);
        self.results.deinit(self.gpa);
        self.walk.deinit(self.gpa);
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

    fn lower(self: *Lowerer, p: eval.Pred) LowerError!TempId {
        assert(p.node != invalid);
        assert(self.stack.items.len == 0);
        self.name = p.name;
        const base = self.results.items.len;
        try self.stack.append(self.gpa, .{ .node = p.node, .env = p.env, .exit = false });
        var steps: u32 = 0;
        while (self.stack.pop()) |item| : (steps += 1) {
            if (steps >= lower_steps_max) return self.unsupported(p.node, "formula too large");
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

    fn enter(self: *Lowerer, item: Item) LowerError!void {
        assert(item.node != invalid);
        assert(!item.exit);
        switch (self.node(item.node)) {
            .bool_lit => |b| return self.push(try self.pool.bool_const(self.gpa, b)),
            .op => |o| return self.enter_op(item, o.kind, self.args_of(o.args)),
            .ident, .apply => return self.enter_name(item),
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
            .box_act, .angle_act => return self.push(try self.subscripted(kind, args, item.env)),
            .always, .eventually, .leads_to => return self.descend(item, args),
            .not_op, .and_op, .or_op, .conj_list, .disj_list, .imp, .eqv => {
                if (try self.level(item.node) < liveness.level_temporal) {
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
            try self.stack.append(self.gpa, .{ .node = args[k], .env = item.env, .exit = false });
        }
    }

    /// A use of a definition: a temporal root-module definition without parameters is expanded,
    /// anything below temporal level is an atom.
    fn enter_name(self: *Lowerer, item: Item) LowerError!void {
        assert(item.node != invalid);
        assert(!item.exit);
        const name, const alias, const arg_count = switch (self.node(item.node)) {
            .ident => |i| .{ i.name, i.module_alias, @as(u32, 0) },
            .apply => |a| .{ a.op_name, a.module_alias, a.args.len },
            else => unreachable,
        };
        const def = if (alias == invalid) self.root_def(name) else null;
        const d = def orelse return self.enter_atom(item);
        if (self.env.def_level.items[d] < liveness.level_temporal) return self.enter_atom(item);
        const dn = self.env.store.defs.items[d];
        if (arg_count != 0 or dn.params.len != 0 or item.env != self.env.root_env()) {
            return self.unsupported(item.node, "temporal operator with arguments or in a LET");
        }
        try self.stack.append(self.gpa, .{ .node = dn.body, .env = item.env, .exit = false });
    }

    /// The root-module definition `name` refers to (not one brought in by INSTANCE), or null.
    fn root_def(self: *const Lowerer, name: StrId) ?ast.DefId {
        assert(name != invalid);
        assert(self.env.root_module < self.env.mod_syms.items.len);
        const sym = self.env.mod_syms.items[self.env.root_module].get(name) orelse return null;
        if (sym.kind != .def or sym.scope != invalid) return null;
        assert(sym.id < self.env.store.defs.items.len);
        return sym.id;
    }

    fn enter_atom(self: *Lowerer, item: Item) LowerError!void {
        assert(item.node != invalid);
        assert(!item.exit);
        const lvl = try self.level(item.node);
        if (lvl >= liveness.level_temporal) {
            const why = "temporal formula inside IF, CASE, LET or a quantifier";
            return self.unsupported(item.node, why);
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
            const a: Atom = .{ .what = what, .node = n, .env = env, .name = self.name };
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
        const angle = try self.subscripted(.angle_act, &.{ args[1], args[0] }, item.env);
        if (kind == .wf) return self.pool.weak_fair(self.gpa, en, angle);
        return self.pool.strong_fair(self.gpa, en, angle);
    }

    /// `[A]_v` / `<<A>>_v` (args `[A, v]`).
    fn subscripted(
        self: *Lowerer,
        kind: ast.OpKind,
        args: []const NodeId,
        env: u32,
    ) LowerError!TempId {
        assert(kind == .box_act or kind == .angle_act);
        assert(args.len == 2);
        const act = try self.atom(.action_pred, .pred, args[0], env);
        const unchanged = try self.atom(.action_pred, .unchanged, args[1], env);
        if (kind == .box_act) return self.pool.box_action(self.gpa, act, unchanged);
        return self.pool.angle_action(self.gpa, act, unchanged);
    }

    fn combine(self: *Lowerer, item: Item) LowerError!void {
        assert(item.exit);
        const o = self.node(item.node).op;
        const count = o.args.len;
        assert(self.results.items.len >= count);
        const start = self.results.items.len - count;
        const kids = self.results.items[start..];
        const gpa = self.gpa;
        const p = self.pool;
        const t: TempId = switch (o.kind) {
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
        self.results.shrinkRetainingCapacity(start);
        try self.push(t);
    }

    // ---------------------------------------------------------------- static levels

    /// TLA+ level of the expression at `root` (0 constant .. 3 temporal); `ENABLED e` is a state
    /// formula whatever `e` is.
    fn level(self: *Lowerer, root: NodeId) LowerError!u8 {
        assert(root != invalid);
        self.walk.clearRetainingCapacity();
        try self.walk.append(self.gpa, root);
        var lvl: u8 = 0;
        var steps: u32 = 0;
        while (self.walk.pop()) |n| : (steps += 1) {
            if (steps >= walk_steps_max) return self.unsupported(root, "formula too large");
            lvl = @max(lvl, try self.level_here(n));
        }
        assert(lvl <= liveness.level_temporal);
        return lvl;
    }

    fn level_here(self: *Lowerer, n: NodeId) LowerError!u8 {
        assert(n != invalid);
        assert(self.walk.items.len < invalid);
        switch (self.node(n)) {
            .op => |o| {
                if (o.kind == .enabled) return liveness.level_state;
                try self.walk.appendSlice(self.gpa, self.args_of(o.args));
                return switch (o.kind) {
                    .prime, .unchanged, .box_act, .angle_act, .cdot => liveness.level_action,
                    .always, .eventually, .leads_to, .wf, .sf, .guarantee => 3,
                    else => liveness.level_constant,
                };
            },
            .ident => |i| return self.name_level(i.name, i.module_alias),
            .apply => |a| {
                try self.walk.appendSlice(self.gpa, self.args_of(a.args));
                return self.name_level(a.op_name, a.module_alias);
            },
            .temporal_quant => |t| {
                try self.walk.append(self.gpa, t.body);
                return liveness.level_temporal;
            },
            else => {
                try self.push_children(n);
                return liveness.level_constant;
            },
        }
    }

    /// Variables are state level and definitions have the level the evaluator computed. A name
    /// used through an INSTANCE alias counts as state level.
    fn name_level(self: *const Lowerer, name: StrId, alias: StrId) u8 {
        assert(name != invalid);
        assert(self.env.def_level.items.len == self.env.store.defs.items.len);
        if (alias != invalid) return liveness.level_state;
        if (self.env.var_index.contains(name)) return liveness.level_state;
        const sym = self.env.mod_syms.items[self.env.root_module].get(name) orelse return 0;
        return switch (sym.kind) {
            .def => self.env.def_level.items[sym.id],
            .variable => liveness.level_state,
            else => liveness.level_constant,
        };
    }

    fn push_children(self: *Lowerer, n: NodeId) OomError!void {
        assert(n != invalid);
        const s = self.env.store;
        const w = &self.walk;
        const gpa = self.gpa;
        switch (self.node(n)) {
            .apply_expr => |a| {
                try w.append(gpa, a.callee);
                try w.appendSlice(gpa, self.args_of(a.args));
            },
            .fcn_apply => |a| {
                try w.append(gpa, a.fcn);
                try w.appendSlice(gpa, self.args_of(a.args));
            },
            .field_access => |f| try w.append(gpa, f.rec),
            .if_expr => |i| try w.appendSlice(gpa, &.{ i.cond, i.then_br, i.else_br }),
            .case_expr => |c| {
                for (ast.AstStore.get_slice(ast.CaseArm, &s.case_arms, c.arms)) |arm| {
                    try w.appendSlice(gpa, &.{ arm.guard, arm.body });
                }
                if (c.other != invalid) try w.append(gpa, c.other);
            },
            .let_in => |l| {
                for (ast.AstStore.get_slice(ast.DefId, &s.def_ids, l.defs)) |d| {
                    if (s.defs.items[d].body != invalid) try w.append(gpa, s.defs.items[d].body);
                }
                try w.append(gpa, l.body);
            },
            .quant => |q| try self.push_bounds(q.bounds, q.body),
            .set_map => |q| try self.push_bounds(q.bounds, q.elem),
            .fcn_def => |q| try self.push_bounds(q.bounds, q.body),
            .choose => |c| try self.push_bound(c.bound, c.body),
            .set_filter => |c| try self.push_bound(c.bound, c.pred),
            else => try self.push_children_rest(n),
        }
        assert(w.items.len < invalid);
    }

    fn push_children_rest(self: *Lowerer, n: NodeId) OomError!void {
        assert(n != invalid);
        const s = self.env.store;
        const w = &self.walk;
        switch (self.node(n)) {
            .record, .record_set => |r| {
                for (ast.AstStore.get_slice(ast.FieldNode, &s.field_nodes, r)) |f| {
                    try w.append(self.gpa, f.node);
                }
            },
            .except => |x| {
                try w.append(self.gpa, x.base);
                for (ast.AstStore.get_slice(ast.ExceptUpdate, &s.except_updates, x.updates)) |u| {
                    for (ast.AstStore.get_slice(ast.ExceptPathElem, &s.except_paths, u.path)) |p| {
                        if (!p.is_field) try w.append(self.gpa, p.key_node);
                    }
                    try w.append(self.gpa, u.value);
                }
            },
            .lambda => |l| try w.append(self.gpa, l.body),
            else => {},
        }
        assert(w.items.len < invalid);
    }

    fn push_bounds(self: *Lowerer, r: ast.RangeSlice, body: NodeId) OomError!void {
        assert(body != invalid);
        assert(r.len < invalid);
        for (ast.AstStore.get_slice(ast.Bound, &self.env.store.bounds, r)) |b| {
            try self.push_bound_set(b);
        }
        try self.walk.append(self.gpa, body);
    }

    fn push_bound(self: *Lowerer, b: ast.Bound, body: NodeId) OomError!void {
        assert(body != invalid);
        assert(b.names.len > 0);
        try self.push_bound_set(b);
        try self.walk.append(self.gpa, body);
    }

    fn push_bound_set(self: *Lowerer, b: ast.Bound) OomError!void {
        assert(b.names.len > 0);
        assert(self.walk.items.len < invalid);
        if (b.set_node != invalid) try self.walk.append(self.gpa, b.set_node);
    }
};

// ==================================================================== atom evaluation

/// `liveness.GraphEvaluator` over permanent state rows and the model's evaluator.
const LiveCtx = struct {
    gpa: Allocator,
    env: *eval.ModelEnv,
    rows: []const ValueId,
    n: u32,
    atoms: []const Atom,
    err_text: *std.ArrayList(u8),

    fn evaluator(self: *const LiveCtx) liveness.GraphEvaluator {
        assert(self.rows.len % @max(self.n, 1) == 0);
        assert(self.n == self.env.var_count());
        return .{
            .ctx = self,
            .state_atom_fn = state_atom,
            .action_atom_fn = action_atom,
            .enabled_angle_fn = state_atom,
        };
    }

    fn row(self: *const LiveCtx, s: u32) []const ValueId {
        const start = @as(usize, s) * self.n;
        assert(start + self.n <= self.rows.len);
        assert(self.rows.len % @max(self.n, 1) == 0);
        return self.rows[start..][0..self.n];
    }

    fn state_atom(ctx: *const anyopaque, s: u32, atom_id: u32) liveness.EvalError!bool {
        const self: *const LiveCtx = @ptrCast(@alignCast(ctx));
        assert(atom_id < self.atoms.len);
        assert(self.atoms[atom_id].what != .unchanged);
        return self.holds(self.atoms[atom_id], self.row(s), null);
    }

    fn action_atom(
        ctx: *const anyopaque,
        src: u32,
        dst: u32,
        act_id: i32,
        atom_id: u32,
    ) liveness.EvalError!bool {
        const self: *const LiveCtx = @ptrCast(@alignCast(ctx));
        assert(atom_id < self.atoms.len);
        if (act_id < 0) assert(src == dst);
        const a = self.atoms[atom_id];
        if (a.what == .unchanged) return self.unchanged(a, src, dst);
        return self.holds(a, self.row(src), self.row(dst));
    }

    fn holds(
        self: *const LiveCtx,
        a: Atom,
        cur: []const ValueId,
        nxt: ?[]const ValueId,
    ) liveness.EvalError!bool {
        assert(a.what != .unchanged);
        assert(cur.len == self.n);
        const p: eval.Pred = .{ .name = a.name, .node = a.node, .env = a.env };
        const ok = self.env.eval_pred(p, cur, nxt) catch |err| return self.failed(err);
        self.env.reset_scratch();
        return ok;
    }

    /// `v' = v` on the step `src -> dst`.
    fn unchanged(self: *const LiveCtx, a: Atom, src: u32, dst: u32) liveness.EvalError!bool {
        assert(a.what == .unchanged);
        assert(a.node != invalid);
        if (src == dst) return true;
        const p: eval.Pred = .{ .name = a.name, .node = a.node, .env = a.env };
        const before = self.env.eval_value(p, self.row(src), null) catch |e| return self.failed(e);
        const after = self.env.eval_value(p, self.row(dst), null) catch |e| return self.failed(e);
        const same = self.env.pool.value_eq(before, after) catch |e| return self.failed(e);
        self.env.reset_scratch();
        return same;
    }

    fn failed(self: *const LiveCtx, err: eval.Error) liveness.EvalError {
        assert(@intFromPtr(self.err_text) != 0);
        assert(err == error.EvalFailed or err == error.OutOfMemory);
        if (err == error.OutOfMemory) return error.OutOfMemory;
        self.err_text.clearRetainingCapacity();
        self.err_text.appendSlice(self.gpa, self.env.error_text()) catch return error.OutOfMemory;
        self.env.reset_scratch();
        return error.EvalFailed;
    }
};

// ==================================================================== the liveness check

/// Checks the temporal properties over `graph` (whose states have `rows`); fills `r` on failure.
fn check_live(
    run: Run,
    graph: *const types.CsrGraph,
    rows: []const ValueId,
    r: *types.CheckResult,
) OomError!void {
    assert(r.status == .ok);
    assert(rows.len == @as(usize, run.env.var_count()) * graph.state_count);
    const gpa = run.gpa;
    var pool = liveness.TempExprPool.init(gpa) catch return error.OutOfMemory;
    defer pool.deinit(gpa);
    var lw: Lowerer = .{ .gpa = gpa, .env = run.env, .pool = &pool, .enabled = run.enabled };
    defer lw.deinit();
    var fair: std.ArrayList(TempId) = .empty;
    defer fair.deinit(gpa);
    var props: std.ArrayList(TempId) = .empty;
    defer props.deinit(gpa);
    lower_all(&lw, &fair, &props) catch |err| return lower_failure(run, &lw, err, r);
    var norm = liveness.normalize_temporal(gpa, &pool, fair.items, props.items) catch |err|
        return live_failure(gpa, err, "", r);
    defer norm.deinit(gpa);
    var err_text: std.ArrayList(u8) = .empty;
    defer err_text.deinit(gpa);
    const ctx: LiveCtx = .{
        .gpa = gpa,
        .env = run.env,
        .rows = rows,
        .n = run.env.var_count(),
        .atoms = lw.atoms.items,
        .err_text = &err_text,
    };
    const verdict = liveness.check_liveness(gpa, &pool, &norm, graph, ctx.evaluator()) catch |err|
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
    return live_failure(run.gpa, live_err, "", r);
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
        error.EvalFailed => set_failure(gpa, r, .runtime_error, "Evaluating a temporal property " ++
            "failed while checking liveness:\n{s}", .{eval_text}),
        error.ActionOutsideFairness => set_failure(gpa, r, .runtime_error, "TLC cannot handle " ++
            "the temporal formula: an action appears outside []<> or <>[].", .{}),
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
    try set_failure(run.gpa, r, .property, "Temporal properties were violated.", .{});
    if (name != invalid) r.violated_name = try run.gpa.dupe(u8, run.env.name_text(name));
    r.trace_text = try out.toOwnedSlice(run.gpa);
    r.loop_to = cx.loop_to;
    r.queue = 0;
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
    for (cx.states, cx.actions, 0..) |s, act, i| {
        const next_state: ?u32 = if (i + 1 < len)
            cx.states[i + 1]
        else if (cx.loop_to >= 0) cx.states[@intCast(cx.loop_to)] else null;
        const nxt = if (next_state) |t| ctx.row(t) else null;
        try write_state(gpa, run.env, out, i + 1, act, ctx.row(s), nxt);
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
) eval.Error!void {
    assert(num >= 1);
    assert(r.len == env.var_count());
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
    for (env.vars.items, 0..) |v, k| {
        if (r.len > 1) try out.appendSlice(gpa, "/\\ ");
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
    var r = check_path(models ++ "Store/Store.tla", .{});
    defer r.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, r.status);
    try testing.expectEqual(@as(u8, 12), r.status.exit_code());
    try testing.expectEqualStrings("NoLostUpdates", r.violated_name.?);
    try expect_counts(&r, 13, 12, 5);
    try testing.expect(std.mem.startsWith(u8, r.trace_text.?, "State 1: <Initial predicate>\n"));
}

test "pipeline: Queue.tla passes (87,361 / 44,044 / depth 15)" {
    var r = check_path(models ++ "Queue/Queue.tla", .{});
    defer r.deinit(testing.allocator);
    try expect_counts(&r, 87_361, 44_044, 15);
    try testing.expectEqual(types.CheckStatus.ok, r.status);
}

test "pipeline: Pipeline36.tla passes safety and liveness (18,605 / 4,209 / depth 28)" {
    var r = check_path(models ++ "Pipeline36/Pipeline36.tla", .{});
    defer r.deinit(testing.allocator);
    try expect_counts(&r, 18_605, 4_209, 28);
    try testing.expectEqual(types.CheckStatus.ok, r.status);
    try testing.expectEqual(@as(?i64, null), r.loop_to);
}

test "pipeline: AdvLivenessFairness stalls without WF(Retry) (exit 13, stuttering)" {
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
