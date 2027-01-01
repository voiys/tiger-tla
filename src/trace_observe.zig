//! Observability sufficiency analysis (Issue #28, proven in `proofs/tla/TraceObservability.tla`).
//!
//! Given a TLA+ specification, a candidate production log schema `L`, an allowlist of capturable
//! `--loggable-fields` `Allow`, one or more bad execution histories `B`, and optional held-out
//! legal histories `G`:
//!   1. Projects each bad history to `L` and replays it with `trace.validate_model_ndjson`.
//!      If any bad history is accepted as legal, flags observational ambiguity and captures the
//!      masquerading witness (`matched_prefix`).
//!   2. Searches subsets `S \subseteq (Allow \ L)` in strictly increasing cardinality `k = 1..`
//!      (stopping at the first cardinality with at least one valid solution) to synthesize all
//!      minimum-cardinality loggable field additions whose inclusion causes `--trace` to reject
//!      every bad history while still accepting every held-out legal history.

const std = @import("std");
const assert = std.debug.assert;
const eval = @import("eval.zig");
const general_ir = @import("general_ir.zig");
const trace = @import("trace.zig");
const trace_eval = @import("trace_eval.zig");
const trace_model = @import("trace_model.zig");
const trace_observe_build = @import("trace_observe_build.zig");
const trace_observe_dag = @import("trace_observe_dag.zig");
const trace_observe_fmt = @import("trace_observe_fmt.zig");
const trace_observe_proj = @import("trace_observe_proj.zig");
const trace_types = @import("trace_types.zig");

const Allocator = std.mem.Allocator;
const ModelEnv = eval.ModelEnv;
const TraceModel = trace_model.TraceModel;
const TraceOptions = trace_types.TraceOptions;
const VmExec = general_ir.VmExec;

pub const exit_sufficient: u8 = 0;
pub const exit_ambiguous: u8 = 22;
pub const exit_legal_rejected: u8 = trace_types.exit_diverged;
pub const exit_parse_error: u8 = trace_types.exit_parse_error;
pub const exit_spec_error: u8 = trace_types.exit_spec_error;
pub const exit_cfg_error: u8 = trace_types.exit_cfg_error;
pub const exit_runtime_error: u8 = trace_types.exit_runtime_error;

pub const max_add_cap: u32 = 6;
pub const max_subset_evals: u32 = 4096;

pub const project_ndjson = trace_observe_proj.project_ndjson;
pub const filter_ndjson_on_change = trace_observe_proj.filter_ndjson_on_change;
pub const ce_to_ndjson = trace_observe_proj.ce_to_ndjson;
pub const format_result = trace_observe_fmt.format_result;
pub const format_text = trace_observe_fmt.format_text;
pub const format_json = trace_observe_fmt.format_json;

pub const ObserveStatus = enum(u8) {
    sufficient,
    ambiguous_fixable,
    ambiguous_unfixable,
    legal_trace_rejected,
    parse_error,
    spec_error,
    config_error,
    runtime_error,

    pub fn exit_code(self: ObserveStatus) u8 {
        assert(@backingInt(self) <= @backingInt(ObserveStatus.runtime_error));
        const table = [_]u8{
            exit_sufficient,
            exit_ambiguous,
            exit_ambiguous,
            exit_legal_rejected,
            exit_parse_error,
            exit_spec_error,
            exit_cfg_error,
            exit_runtime_error,
        };
        const code = table[@backingInt(self)];
        assert((code == 0) == (self == .sufficient));
        return code;
    }

    pub fn label(self: ObserveStatus) []const u8 {
        const s = @tagName(self);
        assert(s.len > 0);
        assert(s.len <= 24);
        return s;
    }
};

pub const ObserveOptions = struct {
    base_schema: []const []const u8 = &.{},
    loggable_fields: ?[]const []const u8 = null,
    max_add: u32 = 3,
    keep_actions: bool = false,
    json_output: bool = false,
    trace_opts: TraceOptions = .{},
};

pub const MasqueradeWitness = struct {
    bad_index: u32,
    label: []const u8,
    lines_processed: u32,
    states_matched: u32,
    hidden_steps_used: u32,
    matched_prefix: ?[]const u8 = null,

    pub fn deinit(self: *MasqueradeWitness, gpa: Allocator) void {
        assert(self.label.len > 0);
        assert(self.states_matched <= self.lines_processed or self.lines_processed == 0);
        gpa.free(self.label);
        if (self.matched_prefix) |mp| gpa.free(mp);
        self.* = undefined;
    }
};

pub const ObserveResult = struct {
    status: ObserveStatus = .sufficient,
    exit_code: u8 = 0,
    ambiguous: bool = false,
    base_schema: [][]const u8 = &.{},
    loggable_fields: [][]const u8 = &.{},
    candidate_fields: [][]const u8 = &.{},
    masquerading: []MasqueradeWitness = &.{},
    minimal_field_sets: [][][]const u8 = &.{},
    recommended_schemas: [][][]const u8 = &.{},
    message: ?[]const u8 = null,

    pub fn deinit(self: *ObserveResult, gpa: Allocator) void {
        assert((self.exit_code == 0) == (self.status == .sufficient));
        assert(self.minimal_field_sets.len == self.recommended_schemas.len);
        free_str_list(gpa, self.base_schema);
        free_str_list(gpa, self.loggable_fields);
        free_str_list(gpa, self.candidate_fields);
        for (self.masquerading) |*w| w.deinit(gpa);
        if (self.masquerading.len > 0) gpa.free(self.masquerading);
        free_str_matrix(gpa, self.minimal_field_sets);
        free_str_matrix(gpa, self.recommended_schemas);
        if (self.message) |m| gpa.free(m);
        self.* = .{};
    }
};

fn free_str_list(gpa: Allocator, list: [][]const u8) void {
    assert(list.len <= 4096);
    assert(list.len == 0 or list[0].len > 0);
    for (list) |s| gpa.free(s);
    if (list.len > 0) gpa.free(list);
}

fn free_str_matrix(gpa: Allocator, mat: [][][]const u8) void {
    assert(mat.len <= 4096);
    assert(mat.len == 0 or mat[0].len <= 1024);
    for (mat) |row| free_str_list(gpa, row);
    if (mat.len > 0) gpa.free(mat);
}

fn make_err(
    gpa: Allocator,
    st: ObserveStatus,
    comptime fmt: []const u8,
    args: anytype,
) Allocator.Error!ObserveResult {
    assert(st != .sufficient);
    assert(st.exit_code() != 0);
    const msg = try std.fmt.allocPrint(gpa, fmt, args);
    return .{ .status = st, .exit_code = st.exit_code(), .message = msg };
}

fn dupe_str_list(gpa: Allocator, src: []const []const u8) Allocator.Error![][]const u8 {
    assert(src.len <= 1024);
    if (src.len == 0) return &.{};
    const out = try gpa.alloc([]const u8, src.len);
    var built: usize = 0;
    errdefer {
        for (out[0..built]) |s| gpa.free(s);
        gpa.free(out);
    }
    for (src, 0..) |s, i| {
        assert(s.len > 0);
        out[i] = try gpa.dupe(u8, s);
        built = i + 1;
    }
    return out;
}

const ResolvedFields = struct {
    base: std.ArrayList([]const u8) = .empty,
    allow: std.ArrayList([]const u8) = .empty,
    cand: std.ArrayList([]const u8) = .empty,

    fn deinit(self: *ResolvedFields, gpa: Allocator) void {
        assert(self.cand.items.len <= self.allow.items.len);
        assert(self.base.items.len <= 1024);
        self.base.deinit(gpa);
        self.allow.deinit(gpa);
        self.cand.deinit(gpa);
    }
};

fn str_less(_: void, a: []const u8, b: []const u8) bool {
    assert(a.len > 0);
    assert(b.len > 0);
    return std.mem.order(u8, a, b) == .lt;
}

fn contains_str(list: []const []const u8, target: []const u8) bool {
    assert(target.len > 0);
    assert(list.len <= 1024);
    for (list) |s| {
        if (std.mem.eql(u8, s, target)) return true;
    }
    return false;
}

fn has_spec_var(env: *const ModelEnv, name: []const u8) bool {
    assert(env.frozen);
    assert(name.len > 0);
    const sid = env.strings.lookup(name) orelse return false;
    return env.var_index.get(sid) != null;
}

fn resolve_field_sets(
    gpa: Allocator,
    env: *const ModelEnv,
    opts: ObserveOptions,
    out: *ResolvedFields,
) Allocator.Error!?ObserveResult {
    assert(env.frozen);
    assert(out.base.items.len == 0);
    for (opts.base_schema) |raw| {
        const f = std.mem.trim(u8, raw, " \t\r\n");
        if (f.len == 0) continue;
        if (!has_spec_var(env, f)) {
            return try make_err(gpa, .config_error, "Unknown field in --schema: '{s}'.", .{f});
        }
        if (!contains_str(out.base.items, f)) try out.base.append(gpa, f);
    }
    if (opts.loggable_fields) |allow_in| {
        for (allow_in) |raw| {
            const f = std.mem.trim(u8, raw, " \t\r\n");
            if (f.len == 0) continue;
            if (!has_spec_var(env, f)) {
                return try make_err(
                    gpa,
                    .config_error,
                    "Unknown field in --loggable-fields: '{s}'.",
                    .{f},
                );
            }
            if (!contains_str(out.allow.items, f)) try out.allow.append(gpa, f);
        }
    } else {
        for (env.vars.items) |vid| {
            const nm = env.name_text(vid);
            if (!contains_str(out.allow.items, nm)) try out.allow.append(gpa, nm);
        }
    }
    for (out.allow.items) |f| {
        if (!contains_str(out.base.items, f)) try out.cand.append(gpa, f);
    }
    std.mem.sort([]const u8, out.base.items, {}, str_less);
    std.mem.sort([]const u8, out.allow.items, {}, str_less);
    std.mem.sort([]const u8, out.cand.items, {}, str_less);
    return null;
}

const ReplayVerdict = trace_observe_dag.ReplayVerdict;

fn replay_projected(
    gpa: Allocator,
    env: *ModelEnv,
    trace_src: []const u8,
    schema: []const []const u8,
    opts: ObserveOptions,
    witness_out: ?*trace_types.TraceResult,
) Allocator.Error!ReplayVerdict {
    assert(env.frozen);
    assert(schema.len <= 1024);
    const proj = project_ndjson(gpa, trace_src, schema, opts.keep_actions) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        return .parse_error;
    };
    defer gpa.free(proj);
    var res = try trace.validate_model_ndjson(gpa, env, proj, opts.trace_opts);
    const verdict: ReplayVerdict = switch (res.status) {
        .ok => .accepted,
        .diverged => .rejected,
        .parse_error => .parse_error,
        else => .runtime_error,
    };
    if (witness_out) |wo| {
        wo.* = res;
    } else {
        res.deinit(gpa);
    }
    return verdict;
}

/// Analyzes observability sufficiency against an already-initialized, frozen `ModelEnv`.
/// Strictly enforces `TraceObservability.tla` invariants (`AmbiguityDetected`,
/// `OnlyLoggableFields`, `SoundRejection`, `PreservesAllLegal`, `ExactMinimality`).
pub fn analyze_model(
    gpa: Allocator,
    env: *ModelEnv,
    bad_traces: []const []const u8,
    bad_labels: []const []const u8,
    legal_traces: []const []const u8,
    opts: ObserveOptions,
) Allocator.Error!ObserveResult {
    assert(env.frozen);
    assert(bad_traces.len == bad_labels.len);
    if (bad_traces.len == 0) {
        return make_err(
            gpa,
            .config_error,
            "At least one --bad-trace or --fault-cfg is required.",
            .{},
        );
    }
    var rf: ResolvedFields = .{};
    defer rf.deinit(gpa);
    if (try resolve_field_sets(gpa, env, opts, &rf)) |err_res| return err_res;

    if (trace_observe_dag.is_dag_eligible(env, opts)) {
        return analyze_model_fast(gpa, env, bad_traces, bad_labels, legal_traces, &rf, opts);
    }
    return analyze_model_naive(gpa, env, bad_traces, bad_labels, legal_traces, &rf, opts);
}

/// Reference full-replay implementation kept for coverage-gate/envelope-var fallbacks and
/// differential parity unit tests against the DAG+bitmask fast path.
pub fn analyze_model_naive(
    gpa: Allocator,
    env: *ModelEnv,
    bad_traces: []const []const u8,
    bad_labels: []const []const u8,
    legal_traces: []const []const u8,
    rf: *const ResolvedFields,
    opts: ObserveOptions,
) Allocator.Error!ObserveResult {
    assert(env.frozen);
    assert(bad_traces.len == bad_labels.len);
    if (try check_base_legal(gpa, env, legal_traces, rf.base.items, opts)) |err_res| {
        return err_res;
    }
    var witnesses: std.ArrayList(MasqueradeWitness) = .empty;
    errdefer {
        for (witnesses.items) |*w| w.deinit(gpa);
        witnesses.deinit(gpa);
    }
    if (try collect_base_masquerades(
        gpa,
        env,
        bad_traces,
        bad_labels,
        rf.base.items,
        opts,
        &witnesses,
    )) |err_res| {
        for (witnesses.items) |*w| w.deinit(gpa);
        witnesses.deinit(gpa);
        return err_res;
    }
    if (witnesses.items.len == 0) {
        witnesses.deinit(gpa);
        return build_result(gpa, .sufficient, false, rf, &.{}, &.{}, null);
    }
    return search_minimal_additions(gpa, env, bad_traces, legal_traces, rf, &witnesses, opts);
}

fn free_dags(gpa: Allocator, list: *std.ArrayList(trace_observe_dag.CompactDag)) void {
    assert(list.items.len <= 4096);
    assert(list.items.len <= list.capacity);
    for (list.items) |*d| d.deinit(gpa);
    list.deinit(gpa);
}

fn analyze_model_fast(
    gpa: Allocator,
    env: *ModelEnv,
    bad_traces: []const []const u8,
    bad_labels: []const []const u8,
    legal_traces: []const []const u8,
    rf: *const ResolvedFields,
    opts: ObserveOptions,
) Allocator.Error!ObserveResult {
    assert(env.frozen);
    assert(bad_traces.len == bad_labels.len);
    var maps = try trace_observe_build.FieldMaps.init(gpa, env, rf.base.items, rf.cand.items);
    defer maps.deinit(gpa);
    const vm = try trace_eval.create_vm(gpa);
    defer trace_eval.destroy_vm(gpa, env.pool.gpa, vm);

    var legal_dags: std.ArrayList(trace_observe_dag.CompactDag) = .empty;
    defer free_dags(gpa, &legal_dags);
    var bad_dags: std.ArrayList(trace_observe_dag.CompactDag) = .empty;
    defer free_dags(gpa, &bad_dags);
    var witnesses: std.ArrayList(MasqueradeWitness) = .empty;
    errdefer {
        for (witnesses.items) |*w| w.deinit(gpa);
        witnesses.deinit(gpa);
    }
    var dag_ok = true;
    if (try check_base_legal_fast(
        gpa,
        env,
        vm,
        legal_traces,
        &maps,
        opts,
        &dag_ok,
        &legal_dags,
    )) |err_res| {
        witnesses.deinit(gpa);
        return err_res;
    }
    if (try collect_base_masquerades_fast(
        gpa,
        env,
        vm,
        bad_traces,
        bad_labels,
        &maps,
        opts,
        &dag_ok,
        &bad_dags,
        &witnesses,
    )) |err_res| {
        for (witnesses.items) |*w| w.deinit(gpa);
        witnesses.deinit(gpa);
        return err_res;
    }
    if (witnesses.items.len == 0) {
        witnesses.deinit(gpa);
        return build_result(gpa, .sufficient, false, rf, &.{}, &.{}, null);
    }
    if (!dag_ok or rf.cand.items.len == 0) {
        return search_minimal_additions(gpa, env, bad_traces, legal_traces, rf, &witnesses, opts);
    }
    return finish_dag_search(gpa, bad_dags.items, legal_dags.items, rf, &witnesses, opts);
}

fn legal_verdict_err(
    gpa: Allocator,
    v: ReplayVerdict,
    idx: usize,
    tr: *const trace_types.TraceResult,
) Allocator.Error!?ObserveResult {
    assert(idx <= 4096);
    assert(tr.lines_processed <= std.math.maxInt(u32));
    return switch (v) {
        .accepted => null,
        .parse_error => try make_err(
            gpa,
            .parse_error,
            "Held-out legal trace #{d} is not valid NDJSON.",
            .{idx},
        ),
        .runtime_error => try make_err(
            gpa,
            .runtime_error,
            "Runtime error validating held-out legal trace #{d}: {s}",
            .{ idx, tr.message orelse "unknown" },
        ),
        .rejected => try make_err(
            gpa,
            .legal_trace_rejected,
            "Held-out legal trace #{d} is already rejected under base schema (line {d}).",
            .{ idx, tr.diverged_line },
        ),
    };
}

fn record_bad_verdict(
    gpa: Allocator,
    v: ReplayVerdict,
    idx: usize,
    lbl: []const u8,
    tr: *trace_types.TraceResult,
    witnesses: *std.ArrayList(MasqueradeWitness),
) Allocator.Error!?ObserveResult {
    assert(lbl.len > 0);
    assert(idx <= 4096);
    switch (v) {
        .accepted => {
            const lbl_copy = try gpa.dupe(u8, lbl);
            errdefer gpa.free(lbl_copy);
            const mp = tr.matched_prefix;
            tr.matched_prefix = null;
            errdefer if (mp) |m| gpa.free(m);
            try witnesses.append(gpa, .{
                .bad_index = @intCast(idx),
                .label = lbl_copy,
                .lines_processed = tr.lines_processed,
                .states_matched = tr.states_matched,
                .hidden_steps_used = tr.hidden_steps_used,
                .matched_prefix = mp,
            });
            return null;
        },
        .rejected => return null,
        .parse_error => return try make_err(
            gpa,
            .parse_error,
            "Bad trace '{s}' is not valid NDJSON.",
            .{lbl},
        ),
        .runtime_error => return try make_err(
            gpa,
            .runtime_error,
            "Runtime error validating bad trace '{s}': {s}",
            .{ lbl, tr.message orelse "unknown" },
        ),
    }
}

fn check_base_legal_fast(
    gpa: Allocator,
    env: *ModelEnv,
    vm: *VmExec,
    legal_traces: []const []const u8,
    maps: *const trace_observe_build.FieldMaps,
    opts: ObserveOptions,
    dag_ok: *bool,
    legal_dags: *std.ArrayList(trace_observe_dag.CompactDag),
) Allocator.Error!?ObserveResult {
    assert(env.frozen);
    assert(legal_dags.items.len == 0);
    for (legal_traces, 0..) |lt, idx| {
        var tr: trace_types.TraceResult = .{};
        defer tr.deinit(gpa);
        const out = try trace_observe_build.replay_and_build_dag(
            gpa,
            env,
            vm,
            lt,
            maps,
            opts,
            dag_ok.*,
            false,
            &tr,
        );
        var dag_opt = out.dag;
        errdefer if (dag_opt) |*d| d.deinit(gpa);
        if (out.dag_overflowed) dag_ok.* = false;
        if (try legal_verdict_err(gpa, out.verdict, idx, &tr)) |err_res| {
            if (dag_opt) |*d| d.deinit(gpa);
            return err_res;
        }
        if (dag_opt) |d| {
            try legal_dags.append(gpa, d);
            dag_opt = null;
        }
    }
    return null;
}

fn collect_base_masquerades_fast(
    gpa: Allocator,
    env: *ModelEnv,
    vm: *VmExec,
    bad_traces: []const []const u8,
    bad_labels: []const []const u8,
    maps: *const trace_observe_build.FieldMaps,
    opts: ObserveOptions,
    dag_ok: *bool,
    bad_dags: *std.ArrayList(trace_observe_dag.CompactDag),
    witnesses: *std.ArrayList(MasqueradeWitness),
) Allocator.Error!?ObserveResult {
    assert(env.frozen);
    assert(bad_traces.len == bad_labels.len);
    for (bad_traces, bad_labels, 0..) |bt, lbl, idx| {
        var tr: trace_types.TraceResult = .{};
        defer tr.deinit(gpa);
        const out = try trace_observe_build.replay_and_build_dag(
            gpa,
            env,
            vm,
            bt,
            maps,
            opts,
            dag_ok.*,
            true,
            &tr,
        );
        var dag_opt = out.dag;
        errdefer if (dag_opt) |*d| d.deinit(gpa);
        if (out.dag_overflowed) dag_ok.* = false;
        if (try record_bad_verdict(gpa, out.verdict, idx, lbl, &tr, witnesses)) |err_res| {
            if (dag_opt) |*d| d.deinit(gpa);
            return err_res;
        }
        if (out.verdict == .accepted) {
            if (dag_opt) |d| {
                try bad_dags.append(gpa, d);
                dag_opt = null;
            }
        } else if (dag_opt) |*d| {
            d.deinit(gpa);
            dag_opt = null;
        }
    }
    return null;
}

fn finish_dag_search(
    gpa: Allocator,
    bad_dags: []const trace_observe_dag.CompactDag,
    legal_dags: []const trace_observe_dag.CompactDag,
    rf: *const ResolvedFields,
    witnesses: *std.ArrayList(MasqueradeWitness),
    opts: ObserveOptions,
) Allocator.Error!ObserveResult {
    assert(witnesses.items.len > 0);
    assert(bad_dags.len == witnesses.items.len);
    const max_k: usize = @min(@min(opts.max_add, max_add_cap), rf.cand.items.len);
    var idx_sets: std.ArrayList(trace_observe_dag.IndexSet) = .empty;
    defer idx_sets.deinit(gpa);
    try trace_observe_dag.search_minimal_dags(
        gpa,
        bad_dags,
        legal_dags,
        rf.cand.items.len,
        max_k,
        &idx_sets,
    );
    const wits = try witnesses.toOwnedSlice(gpa);
    errdefer {
        for (wits) |*w| w.deinit(gpa);
        gpa.free(wits);
    }
    if (idx_sets.items.len > 0) {
        const sets = try materialize_index_sets(gpa, rf.cand.items, idx_sets.items);
        errdefer free_str_matrix(gpa, sets);
        return build_result(gpa, .ambiguous_fixable, true, rf, wits, sets, null);
    }
    const why = try std.fmt.allocPrint(
        gpa,
        "No subset of --loggable-fields (up to size {d}) rejects all bad traces " ++
            "while accepting all held-out legal traces.",
        .{max_k},
    );
    return build_result(gpa, .ambiguous_unfixable, true, rf, wits, &.{}, why);
}

fn materialize_index_sets(
    gpa: Allocator,
    cand: []const []const u8,
    idx_sets: []const trace_observe_dag.IndexSet,
) Allocator.Error![][][]const u8 {
    assert(idx_sets.len > 0);
    assert(idx_sets.len <= max_subset_evals);
    const out = try gpa.alloc([][]const u8, idx_sets.len);
    var built: usize = 0;
    errdefer {
        for (out[0..built]) |row| free_str_list(gpa, row);
        gpa.free(out);
    }
    var tmp: [max_add_cap][]const u8 = undefined;
    for (idx_sets, 0..) |set, i| {
        for (0..set.len) |j| tmp[j] = cand[set.items[j]];
        out[i] = try dupe_str_list(gpa, tmp[0..set.len]);
        built = i + 1;
    }
    return out;
}

fn check_base_legal(
    gpa: Allocator,
    env: *ModelEnv,
    legal_traces: []const []const u8,
    base: []const []const u8,
    opts: ObserveOptions,
) Allocator.Error!?ObserveResult {
    assert(env.frozen);
    assert(base.len <= 1024);
    for (legal_traces, 0..) |lt, idx| {
        var tr: trace_types.TraceResult = .{};
        defer tr.deinit(gpa);
        const v = try replay_projected(gpa, env, lt, base, opts, &tr);
        if (try legal_verdict_err(gpa, v, idx, &tr)) |err_res| return err_res;
    }
    return null;
}

fn collect_base_masquerades(
    gpa: Allocator,
    env: *ModelEnv,
    bad_traces: []const []const u8,
    bad_labels: []const []const u8,
    base: []const []const u8,
    opts: ObserveOptions,
    witnesses: *std.ArrayList(MasqueradeWitness),
) Allocator.Error!?ObserveResult {
    assert(env.frozen);
    assert(bad_traces.len == bad_labels.len);
    for (bad_traces, bad_labels, 0..) |bt, lbl, idx| {
        var tr: trace_types.TraceResult = .{};
        defer tr.deinit(gpa);
        const v = try replay_projected(gpa, env, bt, base, opts, &tr);
        if (try record_bad_verdict(gpa, v, idx, lbl, &tr, witnesses)) |err_res| return err_res;
    }
    return null;
}

fn search_minimal_additions(
    gpa: Allocator,
    env: *ModelEnv,
    bad_traces: []const []const u8,
    legal_traces: []const []const u8,
    rf: *const ResolvedFields,
    witnesses: *std.ArrayList(MasqueradeWitness),
    opts: ObserveOptions,
) Allocator.Error!ObserveResult {
    assert(env.frozen);
    assert(witnesses.items.len > 0);
    const max_k: usize = @min(@min(opts.max_add, max_add_cap), rf.cand.items.len);
    var found: std.ArrayList([][]const u8) = .empty;
    errdefer {
        for (found.items) |row| free_str_list(gpa, row);
        found.deinit(gpa);
    }
    var schema_buf: std.ArrayList([]const u8) = .empty;
    defer schema_buf.deinit(gpa);
    var evals: u32 = 0;
    var k: usize = 1;
    while (k <= max_k and found.items.len == 0 and evals < max_subset_evals) : (k += 1) {
        try search_cardinality_k(
            gpa,
            env,
            bad_traces,
            witnesses.items,
            legal_traces,
            rf,
            k,
            opts,
            &schema_buf,
            &evals,
            &found,
        );
    }
    const wits = try witnesses.toOwnedSlice(gpa);
    errdefer {
        for (wits) |*w| w.deinit(gpa);
        gpa.free(wits);
    }
    if (found.items.len > 0) {
        const sets = try found.toOwnedSlice(gpa);
        errdefer free_str_matrix(gpa, sets);
        return build_result(gpa, .ambiguous_fixable, true, rf, wits, sets, null);
    }
    found.deinit(gpa);
    const why = try std.fmt.allocPrint(
        gpa,
        "No subset of --loggable-fields (up to size {d}) rejects all bad traces " ++
            "while accepting all held-out legal traces.",
        .{max_k},
    );
    return build_result(gpa, .ambiguous_unfixable, true, rf, wits, &.{}, why);
}

fn search_cardinality_k(
    gpa: Allocator,
    env: *ModelEnv,
    bad_traces: []const []const u8,
    witnesses: []const MasqueradeWitness,
    legal_traces: []const []const u8,
    rf: *const ResolvedFields,
    k: usize,
    opts: ObserveOptions,
    schema_buf: *std.ArrayList([]const u8),
    evals: *u32,
    found: *std.ArrayList([][]const u8),
) Allocator.Error!void {
    const m = rf.cand.items.len;
    assert(k >= 1);
    assert(k <= max_add_cap);
    assert(k <= m);
    var idx: [max_add_cap]usize = undefined;
    for (0..k) |j| idx[j] = j;
    while (evals.* < max_subset_evals) {
        evals.* += 1;
        schema_buf.clearRetainingCapacity();
        try schema_buf.appendSlice(gpa, rf.base.items);
        var add_slice: [max_add_cap][]const u8 = undefined;
        for (0..k) |j| {
            add_slice[j] = rf.cand.items[idx[j]];
            try schema_buf.append(gpa, add_slice[j]);
        }
        if (try schema_distinguishes(
            gpa,
            env,
            bad_traces,
            witnesses,
            legal_traces,
            schema_buf.items,
            opts,
        )) {
            const copy = try dupe_str_list(gpa, add_slice[0..k]);
            errdefer free_str_list(gpa, copy);
            try found.append(gpa, copy);
        }
        if (!next_combination(idx[0..k], m)) break;
    }
}

pub fn next_combination(idx: []usize, m: usize) bool {
    const k = idx.len;
    assert(k >= 1);
    assert(k <= m);
    var pos: usize = k;
    while (pos > 0) {
        pos -= 1;
        if (idx[pos] < m - k + pos) {
            idx[pos] += 1;
            var j = pos + 1;
            while (j < k) : (j += 1) idx[j] = idx[j - 1] + 1;
            return true;
        }
    }
    return false;
}

fn schema_distinguishes(
    gpa: Allocator,
    env: *ModelEnv,
    bad_traces: []const []const u8,
    witnesses: []const MasqueradeWitness,
    legal_traces: []const []const u8,
    schema: []const []const u8,
    opts: ObserveOptions,
) Allocator.Error!bool {
    assert(env.frozen);
    assert(witnesses.len > 0);
    for (witnesses) |w| {
        const v = try replay_projected(gpa, env, bad_traces[w.bad_index], schema, opts, null);
        if (v != .rejected) return false;
    }
    for (legal_traces) |lt| {
        const v = try replay_projected(gpa, env, lt, schema, opts, null);
        if (v != .accepted) return false;
    }
    return true;
}

fn build_result(
    gpa: Allocator,
    status: ObserveStatus,
    ambiguous: bool,
    rf: *const ResolvedFields,
    witnesses: []MasqueradeWitness,
    min_sets: [][][]const u8,
    message: ?[]const u8,
) Allocator.Error!ObserveResult {
    assert(ambiguous == (witnesses.len > 0));
    assert(min_sets.len == 0 or status == .ambiguous_fixable);
    const base = try dupe_str_list(gpa, rf.base.items);
    errdefer free_str_list(gpa, base);
    const allow = try dupe_str_list(gpa, rf.allow.items);
    errdefer free_str_list(gpa, allow);
    const cand = try dupe_str_list(gpa, rf.cand.items);
    errdefer free_str_list(gpa, cand);
    const recs = try build_recommended_schemas(gpa, rf.base.items, min_sets);
    errdefer free_str_matrix(gpa, recs);
    return .{
        .status = status,
        .exit_code = status.exit_code(),
        .ambiguous = ambiguous,
        .base_schema = base,
        .loggable_fields = allow,
        .candidate_fields = cand,
        .masquerading = witnesses,
        .minimal_field_sets = min_sets,
        .recommended_schemas = recs,
        .message = message,
    };
}

fn build_recommended_schemas(
    gpa: Allocator,
    base: []const []const u8,
    min_sets: []const [][]const u8,
) Allocator.Error![][][]const u8 {
    assert(base.len <= 1024);
    assert(min_sets.len <= 4096);
    if (min_sets.len == 0) return &.{};
    const out = try gpa.alloc([][]const u8, min_sets.len);
    var built: usize = 0;
    errdefer {
        for (out[0..built]) |row| free_str_list(gpa, row);
        gpa.free(out);
    }
    var tmp: std.ArrayList([]const u8) = .empty;
    defer tmp.deinit(gpa);
    for (min_sets, 0..) |add, i| {
        tmp.clearRetainingCapacity();
        try tmp.appendSlice(gpa, base);
        try tmp.appendSlice(gpa, add);
        std.mem.sort([]const u8, tmp.items, {}, str_less);
        out[i] = try dupe_str_list(gpa, tmp.items);
        built = i + 1;
    }
    return out;
}

fn analyze_buffers_impl(
    gpa: Allocator,
    io: std.Io,
    tla_buf: []const u8,
    cfg_buf: []const u8,
    bad_traces: []const []const u8,
    legal_traces: []const []const u8,
    opts: ObserveOptions,
    comptime use_naive: bool,
) Allocator.Error!ObserveResult {
    assert(tla_buf.len > 0);
    assert(bad_traces.len <= 64);
    const m = try TraceModel.create(gpa);
    defer m.destroy(gpa);
    if (try trace_model.load_spec_buffers(gpa, io, m, tla_buf, cfg_buf)) |err_tr_in| {
        var err_tr = err_tr_in;
        defer err_tr.deinit(gpa);
        const st: ObserveStatus = if (err_tr.exit_code == exit_cfg_error)
            .config_error
        else if (err_tr.exit_code == exit_runtime_error)
            .runtime_error
        else
            .spec_error;
        return make_err(gpa, st, "{s}", .{err_tr.message orelse "Spec load failed."});
    }
    var labels: [64][]const u8 = undefined;
    for (0..bad_traces.len) |i| labels[i] = "bad_trace";
    if (!use_naive) {
        return analyze_model(
            gpa,
            &m.env,
            bad_traces,
            labels[0..bad_traces.len],
            legal_traces,
            opts,
        );
    }
    var rf: ResolvedFields = .{};
    defer rf.deinit(gpa);
    if (try resolve_field_sets(gpa, &m.env, opts, &rf)) |err_res| return err_res;
    return analyze_model_naive(
        gpa,
        &m.env,
        bad_traces,
        labels[0..bad_traces.len],
        legal_traces,
        &rf,
        opts,
    );
}

/// Convenience entry point for in-memory spec/config buffers (unit tests, SDK/WASM).
pub fn analyze_buffers(
    gpa: Allocator,
    io: std.Io,
    tla_buf: []const u8,
    cfg_buf: []const u8,
    bad_traces: []const []const u8,
    legal_traces: []const []const u8,
    opts: ObserveOptions,
) Allocator.Error!ObserveResult {
    assert(tla_buf.len > 0);
    assert(bad_traces.len <= 64);
    return analyze_buffers_impl(gpa, io, tla_buf, cfg_buf, bad_traces, legal_traces, opts, false);
}

/// Naive full-replay entry point for differential parity unit tests against the DAG fast path.
pub fn analyze_buffers_naive(
    gpa: Allocator,
    io: std.Io,
    tla_buf: []const u8,
    cfg_buf: []const u8,
    bad_traces: []const []const u8,
    legal_traces: []const []const u8,
    opts: ObserveOptions,
) Allocator.Error!ObserveResult {
    assert(tla_buf.len > 0);
    assert(bad_traces.len <= 64);
    return analyze_buffers_impl(gpa, io, tla_buf, cfg_buf, bad_traces, legal_traces, opts, true);
}

test {
    _ = @import("trace_observe_tests.zig");
}
