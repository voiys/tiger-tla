const std = @import("std");
const assert = std.debug.assert;
const intern = @import("intern.zig");

pub const invalid_id: u32 = intern.invalid_id;

pub const CheckStatus = enum(u8) {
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

    pub fn exit_code(self: CheckStatus) u8 {
        const code: u8 = switch (self) {
            .ok => 0,
            .assumption => 10,
            .deadlock => 11,
            .invariant => 12,
            .property, .action_property => 13,
            .assertion => 14,
            .tautology => 77,
            .parse_error => 150,
            .config_error => 151,
            .runtime_error => 255,
        };
        assert(code == 0 or code >= 10);
        return code;
    }

    pub fn label(self: CheckStatus) []const u8 {
        const name: []const u8 = switch (self) {
            .ok => "ok",
            .invariant => "invariant",
            .deadlock => "deadlock",
            .property => "property",
            .action_property => "action_property",
            .assumption => "assumption",
            .assertion => "assertion",
            .tautology => "tautology",
            .parse_error => "parse_error",
            .config_error => "config_error",
            .runtime_error => "runtime_error",
        };
        assert(name.len > 0);
        return name;
    }
};

/// Internal diagnostic tag for a specification failure. Java's nested-expression EC is 2103.
pub const eval_code_spec: u16 = 2100;
/// TLC's EC 2111: "Evaluating invariant <name> failed."
pub const eval_code_invariant: u16 = 2111;
/// TLC's exit code for an evaluation error reported with its nested-expression call stack.
pub const exit_eval_nested: u8 = 75;
/// TLC's exit code for an evaluation error while checking an invariant.
pub const exit_eval_invariant: u8 = 76;

pub const ModuleOp = @import("stdlib_table.zig").Fn;
pub const FaultWrapper = enum { direct, fingerprint, format };

pub const FaultOrigin = enum(u8) {
    ordinary,
    module,
    runtime,
    fingerprint,
    format,
    unsupported,
    overflow,
    undefined_ident,
};

pub const EvalPhase = enum(u8) {
    none,
    prop_setup,
    temporal_lower,
    init_enum,
    init_tableau,
    init_inv,
    next_eval,
    succ_inv,
    succ_action_prop,
    succ_monitor,
    final_liveness,
};

/// Outcome of the diagnostic handler. The caller retains the original message and trace.
pub const Recovery = enum(u8) {
    none,
    returned,
    nested,
    fingerprint,
    module,
    graph,
    format,
    unavailable,
};

pub const EvalFault = struct {
    phase: EvalPhase = .none,
    origin: FaultOrigin = .ordinary,
    operator: ?ModuleOp = null,
    recovery: Recovery = .none,

    pub fn exit_code(self: EvalFault, primary: u16, nested: bool) u8 {
        assert(!nested or primary != 0);
        assert(self.phase != .none or self.recovery == .none);
        switch (self.recovery) {
            .nested, .fingerprint => return exit_eval_nested,
            .module, .graph, .format => return 255,
            .none, .returned, .unavailable => {},
        }
        switch (self.phase) {
            .temporal_lower, .succ_monitor, .final_liveness => return 255,
            .init_tableau => if (self.recovery == .returned) return 255,
            .next_eval => if (self.origin == .module) return 255,
            else => {},
        }
        if (nested or primary == eval_code_spec) return exit_eval_nested;
        if (primary == eval_code_invariant) return exit_eval_invariant;
        return 255;
    }
};

pub fn keep_eval_255(text: []const u8) bool {
    assert(text.len < std.math.maxInt(u32));
    const overflow = std.mem.startsWith(u8, text, "Stack overflow");
    return overflow or
        std.mem.startsWith(u8, text, "current state is not a legal state") or
        std.mem.startsWith(u8, text, "TLC can't handle a number this big.");
}

pub const TierMode = enum(u8) {
    auto,
    force_general,
    force_bitpack,
    compare_tiers,
};

pub const DumpTraceFormat = enum(u8) {
    json,
    tla,
    cbor,
    dot,
    tlcaction,
    tlc,
};

pub const DumpTraceSpec = struct {
    format: DumpTraceFormat,
    path: []const u8,
};

pub const LoadTraceFormat = enum(u8) {
    json,
    tlc,
};

pub const CheckOptions = struct {
    workers: u32 = 1,
    auto_workers: bool = false,
    check_deadlock: bool = true,
    record_graph: bool = false,
    json_output: bool = false,
    quiet: bool = false,
    tier_mode: TierMode = .auto,
    simulate: bool = false,
    sim_seed: u64 = 0,
    sim_seed_set: bool = false,
    sim_aril: u64 = 0,
    sim_depth: u32 = 100,
    sim_num: u64 = 0,
    sim_stats: bool = false,
    sim_file: ?[]const u8 = null,
    dump_path: ?[]const u8 = null,
    dump_dot: bool = false,
    dump_traces: []const DumpTraceSpec = &.{},
    load_trace_format: ?LoadTraceFormat = null,
    load_trace_path: ?[]const u8 = null,
    continue_on_error: bool = false,
    max_set_size: u64 = 0,
    apply_view: bool = false,
    no_warning: bool = false,
    echo_prints: bool = false,
    exact_keys: bool = false,
    force_zero_fp: bool = false,
    por: bool = false,
    dfid_depth: u32 = 0,
    diff_trace: bool = false,
    store_dir: ?[]const u8 = null,
    checkpoint_dir: ?[]const u8 = null,
    recover_dir: ?[]const u8 = null,
    checkpoint_mins: u32 = 0,
    checkpoint_levels: u32 = 0,
    fp_index: u8 = 0,
    /// Visited fingerprint RAM budget in MiB when `-store` is active (0 = default/unbounded).
    fp_mem_mib: u32 = 0,
    /// Testing/VOPR override: spill hot `FpSet128` once entry count reaches this limit.
    fp_spill_threshold: u32 = 0,
    /// Opt-in symbolic BMC + k-induction backend (`--symbolic`).
    symbolic: bool = false,
    /// Maximum BMC / k-induction unrolling depth (`--symbolic-depth N`, default 32).
    symbolic_depth: u32 = 32,
    /// Opt-in automatic symmetry detection and reduction (`--auto-symmetry`).
    auto_symmetry: bool = false,
    /// Additional EXTENDS/INSTANCE search directories (`-DTLA-Library`, `TLA_LIBRARY`).
    library_dirs: []const []const u8 = &.{},
    /// Opt-in explicit inductive invariant prover (`--prove`).
    prove: bool = false,
    /// Bounded reachability depth for CTI triage under `--prove` (`--triage-depth N`).
    triage_depth: u32 = 8,
    /// Opt-in BLAKE3 verification cache (`--cache`).
    use_cache: bool = false,
    /// Cache directory path (`--cache-dir DIR`, default ".tgr_cache").
    cache_dir: []const u8 = ".tgr_cache",
    /// Skip heap deinitialization on exit for one-shot CLI runs (default false for leak checks).
    skip_teardown: bool = false,
    /// Optional bounded state-graph capture limit for in-memory JSON export (0 disables capture).
    capture_graph_max: u32 = 0,
    /// Optional cooperative state limit for embedded callers (0 = unlimited).
    max_states: u64 = 0,
    /// Optional atomic cancellation flag polled cooperatively during search.
    cancel_flag: ?*const std.atomic.Value(bool) = null,

    /// Revisit earlier levels for standalone iterative deepening. Disk and checkpoint
    /// runs use the depth as a pause boundary for the resumable FIFO frontier.
    pub fn iterate_depths(self: CheckOptions) bool {
        assert(self.workers > 0);
        assert(self.dump_traces.len <= 64);
        return self.dfid_depth > 2 and self.recover_dir == null and self.store_dir == null and
            self.checkpoint_dir == null and !self.record_graph;
    }

    pub fn wants_exact_graph(self: CheckOptions) bool {
        assert(self.workers >= 1);
        assert(self.capture_graph_max < std.math.maxInt(u32));
        return self.dump_path != null or self.capture_graph_max > 0;
    }
};

pub const OutdegreeStats = struct {
    min: u32 = 0,
    avg: u32 = 0,
    p95: u32 = 0,
    max: u32 = 0,
};

pub const SubTier = enum(u8) {
    unknown,
    jit_pure,
    jit_host_rt,
    general_packed_jit,
    general_packed_vm,
    general_unpacked_vm,
    general_ast,
    gpu_metal_dense,
    gpu_metal_hash,
    gpu_hip_dense,
    gpu_hip_hash,
    gpu_sim,
    symbolic,
    simulate,

    pub fn label(self: SubTier) []const u8 {
        assert(@backingInt(self) <= @backingInt(SubTier.simulate));
        const name = @tagName(self);
        assert(name.len > 0);
        return name;
    }
};

pub const DirectSymMode = enum(u8) {
    none,
    perm_list,
    direct_small,
    direct_general,
    bsgs,

    pub fn label(self: DirectSymMode) []const u8 {
        assert(@backingInt(self) <= @backingInt(DirectSymMode.bsgs));
        const name = @tagName(self);
        assert(name.len > 0);
        return name;
    }
};

/// Zero-overhead deterministic structural & memory counters emitted by `-json --perf-report`.
pub const PerfStats = struct {
    subtier: SubTier = .unknown,
    ir_actions_compiled: u32 = 0,
    ir_actions_total: u32 = 0,
    ir_guards_compiled: u32 = 0,
    ir_preds_compiled: u32 = 0,
    ir_preds_total: u32 = 0,
    ir_view_compiled: bool = false,
    packed_jit_active: bool = false,
    parallel_safe: bool = false,
    direct_sym_mode: DirectSymMode = .none,
    eval_fallbacks: u64 = 0,
    vm_interp_steps: u64 = 0,
    table_grows: u32 = 0,
    peak_table_bytes: u64 = 0,
    metal_compile_ms: u32 = 0,
    metal_exec_ms: u32 = 0,
    metal_cache_status: u8 = 0,
};

pub const CheckResult = struct {
    status: CheckStatus = .ok,
    violated_name: ?[]const u8 = null,
    message: ?[]const u8 = null,
    trace_text: ?[]const u8 = null,
    generated: u64 = 0,
    distinct: u64 = 0,
    queue: u64 = 0,
    /// Number of distinct states whose `Next` expansion and successor checks completed cleanly.
    completed_expands: u64 = 0,
    /// True when the mid-BFS failing state passed at least one successor's checks cleanly.
    fail_sid_passed_step: bool = false,
    /// Number of committed outgoing edges on the mid-BFS failing state before failure.
    fail_sid_passed_edges: u32 = 0,
    depth: u32 = 0,
    init_generated: u64 = 0,
    init_distinct: u64 = 0,
    loop_to: ?i64 = null,
    outdegree: OutdegreeStats = .{},
    used_jit: bool = false,
    used_bitpack: bool = false,
    /// Static reason the native x86_64 JIT auto-tier declined, or null if used / not attempted.
    jit_decline_reason: ?[]const u8 = null,
    /// Deterministic structural and memory telemetry for `-json --perf-report` / `--perf-json`.
    perf: PerfStats = .{},
    simulated: bool = false,
    sim_traces: u64 = 0,
    sim_avg_depth: u32 = 0,
    sim_seed: u64 = 0,
    elapsed_ms: u64 = 0,
    /// TLC's error code for a runtime error, or 0: `eval_code_invariant` (EC 2111) when
    /// evaluating an invariant failed.
    eval_code: u16 = 0,
    fault: EvalFault = .{},
    /// The evaluation error happened on a state outside the model (TLC prints the nested
    /// expressions it was evaluating and exits 75).
    eval_nested: bool = false,
    /// Violation occurred on an initial state (depth 1).
    initial_violation: bool = false,
    /// Violation was a safety-type temporal property (exits 12 with finite trace).
    safety_temporal: bool = false,
    /// True when opt-in Mode B (`--por`) partial-order reduction was active during search.
    por_active: bool = false,
    /// Static reason Mode B (`--por`) fell back to Mode A, or null when not declined.
    por_fallback_reason: ?[]const u8 = null,
    /// Number of connected components and invisible ample components in Mode B.
    por_components: u16 = 0,
    por_invisible: u16 = 0,
    /// Count of states where Mode B committed a proper ample subset instead of full Next.
    por_ample_commits: u64 = 0,
    /// True when opt-in `--symbolic` BMC + k-induction backend was active.
    symbolic_active: bool = false,
    /// True when `--symbolic` proved safety for all depths via k-induction.
    symbolic_proved: bool = false,
    /// Depth `k` at which `--symbolic` proved safety, found a counterexample, or bounded BMC.
    symbolic_k: u32 = 0,
    /// True when opt-in `--auto-symmetry` reduction was active during search.
    auto_sym_active: bool = false,
    /// Static or runtime reason `--auto-symmetry` fell back to unreduced checking, or null.
    auto_sym_fallback_reason: ?[]const u8 = null,
    /// Number of auto-detected symmetric model-value blocks active during search.
    auto_sym_blocks: u16 = 0,
    /// Total count of permuted model values across all active auto-symmetry blocks.
    auto_sym_elems: u16 = 0,
    /// Optional bounded state graph + BFS depth histogram captured when `capture_graph_max > 0`.
    graph_export: ?*GraphExport = null,
    /// True when search stopped early because `CheckOptions.max_states` was exceeded.
    hit_state_limit: bool = false,
    /// True when search stopped early because `CheckOptions.cancel_flag` was raised.
    cancelled: bool = false,

    /// The process exit code: TLC exits 75 for an evaluation error with a call stack or during
    /// spec/init/next/property eval and 76 for a direct invariant eval error.
    pub fn exit_code(self: *const CheckResult) u8 {
        assert(!self.eval_nested or self.eval_code != 0);
        assert(self.eval_code == 0 or self.status == .runtime_error);
        if (self.status != .runtime_error) return self.status.exit_code();
        return self.fault.exit_code(self.eval_code, self.eval_nested);
    }

    pub fn deinit(self: *CheckResult, gpa: std.mem.Allocator) void {
        assert(self.distinct <= self.generated or self.generated == 0);
        if (self.violated_name) |s| gpa.free(s);
        if (self.message) |s| gpa.free(s);
        if (self.trace_text) |s| gpa.free(s);
        if (self.graph_export) |ge| {
            ge.deinit(gpa);
            gpa.destroy(ge);
        }
        self.* = .{};
    }
};

/// Flat Compressed Sparse Row state graph shared by BFS backends and CSR liveness.
/// Eliminates N separate per-state edge allocations.
pub const CsrGraph = struct {
    state_count: u32,
    init_indices: []u32,
    offsets: []u32,
    edges: []u32,
    edge_acts: []i32,
    parent: []u32,
    level: []u32,
    in_act: []i32,
    /// Under SYMMETRY, pre-canonicalized raw successor rows (length `edges.len * var_count`).
    sym_succ_rows: []u32 = &.{},

    pub fn init_empty() CsrGraph {
        const empty_u32: []u32 = &.{};
        const empty_i32: []i32 = &.{};
        const graph: CsrGraph = .{
            .state_count = 0,
            .init_indices = empty_u32,
            .offsets = empty_u32,
            .edges = empty_u32,
            .edge_acts = empty_i32,
            .parent = empty_u32,
            .level = empty_u32,
            .in_act = empty_i32,
        };
        graph.validate();
        assert(graph.state_count == 0);
        return graph;
    }

    pub fn deinit(self: *CsrGraph, gpa: std.mem.Allocator) void {
        self.validate();
        if (self.state_count == 0) {
            self.* = init_empty();
            return;
        }
        gpa.free(self.init_indices);
        gpa.free(self.offsets);
        gpa.free(self.edges);
        gpa.free(self.edge_acts);
        gpa.free(self.parent);
        gpa.free(self.level);
        gpa.free(self.in_act);
        if (self.sym_succ_rows.len > 0) gpa.free(self.sym_succ_rows);
        self.* = init_empty();
    }

    pub fn validate(self: *const CsrGraph) void {
        if (self.state_count == 0) {
            assert(self.offsets.len == 0);
            return;
        }
        assert(self.offsets.len == @as(usize, self.state_count) + 1);
        assert(self.parent.len == self.state_count);
        assert(self.level.len == self.state_count);
        assert(self.in_act.len == self.state_count);
        const edge_count = self.offsets[self.state_count];
        assert(self.edges.len == edge_count);
        assert(self.edge_acts.len == edge_count);
    }
};

/// Bounded in-memory state graph + level histogram exported to callers (e.g. WASM visualizer).
pub const GraphExport = struct {
    vars: [][]u8 = &.{},
    actions: [][]u8 = &.{},
    states_text: [][]u8 = &.{},
    graph: CsrGraph = CsrGraph.init_empty(),
    level_counts: []u32 = &.{},

    pub fn deinit(self: *GraphExport, gpa: std.mem.Allocator) void {
        self.graph.validate();
        assert(self.states_text.len == 0 or self.states_text.len == self.graph.state_count);
        free_owned_strings(gpa, self.vars);
        free_owned_strings(gpa, self.actions);
        free_owned_strings(gpa, self.states_text);
        self.graph.deinit(gpa);
        if (self.level_counts.len > 0) gpa.free(self.level_counts);
        self.* = .{};
    }
};

fn free_owned_strings(gpa: std.mem.Allocator, list: [][]u8) void {
    assert(list.len < std.math.maxInt(u32));
    var freed: usize = 0;
    for (list) |item| {
        gpa.free(item);
        freed += 1;
    }
    assert(freed == list.len);
    if (list.len > 0) gpa.free(list);
}

test "CheckStatus exit codes match TLC specification" {
    try std.testing.expectEqual(@as(u8, 0), CheckStatus.ok.exit_code());
    try std.testing.expectEqual(@as(u8, 10), CheckStatus.assumption.exit_code());
    try std.testing.expectEqual(@as(u8, 11), CheckStatus.deadlock.exit_code());
    try std.testing.expectEqual(@as(u8, 12), CheckStatus.invariant.exit_code());
    try std.testing.expectEqual(@as(u8, 13), CheckStatus.property.exit_code());
    try std.testing.expectEqual(@as(u8, 13), CheckStatus.action_property.exit_code());
    try std.testing.expectEqual(@as(u8, 150), CheckStatus.parse_error.exit_code());
    try std.testing.expectEqual(@as(u8, 151), CheckStatus.config_error.exit_code());
}

test "CheckResult exit codes: invariant evaluation errors exit 76, nested ones 75" {
    var r: CheckResult = .{ .status = .runtime_error };
    try std.testing.expectEqual(@as(u8, 255), r.exit_code());
    r.eval_code = eval_code_invariant;
    try std.testing.expectEqual(@as(u8, 76), r.exit_code());
    r.eval_nested = true;
    try std.testing.expectEqual(@as(u8, 75), r.exit_code());
    const ok: CheckResult = .{ .status = .invariant };
    try std.testing.expectEqual(@as(u8, 12), ok.exit_code());
}
