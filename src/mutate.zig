//! Specification mutation testing engine (`ttla mutate`) and shared AST/source-span utilities.
//!
//! Mutates model actions, guards, arithmetic, Next disjuncts, primed updates, and fairness
//! clauses (never invariants/properties themselves) using exact token/byte source spans, then
//! checks every mutant through `pipeline.check_buffers` to measure invariant/property strength.
//!
//! All AST traversals and definition reachability walks use explicit bounded worklists (zero
//! runtime recursion).
const std = @import("std");
const assert = std.debug.assert;
const gen = @import("mutate_gen.zig");
const json_doc = @import("json_doc.zig");
const msrc = @import("mutate_source.zig");
const mt = @import("mutate_types.zig");
const pipeline = @import("pipeline.zig");
const spec_mod = @import("mutate_spec.zig");
const trf = @import("tool_report_fmt.zig");
const types = @import("types.zig");

const Allocator = std.mem.Allocator;

pub const exit_usage = trf.exit_usage;
pub const exit_gate_failed = trf.exit_gate_failed;
pub const workers_max = trf.workers_max;

pub const walk_steps_max = mt.walk_steps_max;
pub const mutants_hard_cap = mt.mutants_hard_cap;
pub const default_max_mutants = mt.default_max_mutants;
pub const cfg_size_max = mt.cfg_size_max;
pub const MutationKind = mt.MutationKind;
pub const KillKind = mt.KillKind;
pub const MutantOutcome = mt.MutantOutcome;
pub const MutateStatus = mt.MutateStatus;
pub const MutantSite = mt.MutantSite;
pub const MutantReport = mt.MutantReport;
pub const MutateOptions = mt.MutateOptions;
pub const MutateResult = mt.MutateResult;
pub const ByteSpan = msrc.ByteSpan;
pub const ResolvedPaths = msrc.ResolvedPaths;
pub const resolve_spec_paths = msrc.resolve_spec_paths;
pub const LineIndex = msrc.LineIndex;
pub const find_op_token_between = msrc.find_op_token_between;
pub const splice_source = msrc.splice_source;
pub const wrap_expr_preserving_cols = msrc.wrap_expr_preserving_cols;
pub const inject_def_before_end = msrc.inject_def_before_end;
pub const rewrite_cfg_for_probe = msrc.rewrite_cfg_for_probe;
pub const compact_snippet = msrc.compact_snippet;
pub const LoadedSpec = spec_mod.LoadedSpec;
pub const SpecRoles = spec_mod.SpecRoles;
pub const expr_is_action = spec_mod.expr_is_action;
pub const collect_next_disjuncts = spec_mod.collect_next_disjuncts;
pub const generate_mutants = gen.generate_mutants;

comptime {
    assert(exit_gate_failed >= 10);
    assert(default_max_mutants <= mutants_hard_cap);
}

// ==================================================================== runner

pub const elapsed_ms_since = trf.elapsed_ms_since;

/// Where a specification is loaded from.
pub const SpecSource = union(enum) {
    buffers: struct { tla_src: []const u8, cfg_src: []const u8 },
    file: struct {
        spec_path: []const u8,
        cfg_path: ?[]const u8,
        library_dirs: []const []const u8,
    },
};

/// Loads `source` and runs `run_loaded_fn(gpa, io, spec, opts, start)` on it. A specification that
/// cannot be loaded becomes a `.spec_error` `Result` (every quality engine's result has one).
pub fn run_source(
    Result: type,
    comptime run_loaded_fn: anytype,
    gpa: Allocator,
    io: std.Io,
    source: SpecSource,
    opts: anytype,
) !Result {
    assert(opts.workers >= 1);
    const start = std.Io.Timestamp.now(io, .awake);
    const loaded = switch (source) {
        .buffers => |b| LoadedSpec.load_buffers(gpa, io, b.tla_src, b.cfg_src),
        .file => |f| LoadedSpec.load_file(gpa, io, f.spec_path, f.cfg_path, f.library_dirs),
    };
    const spec = loaded catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        const elapsed = elapsed_ms_since(io, start);
        assert(elapsed < 1 << 50);
        const msg = try std.fmt.allocPrint(
            gpa,
            "Failed to load specification: {s}",
            .{@errorName(err)},
        );
        assert(msg.len > 0);
        return .{ .status = .spec_error, .message = msg, .elapsed_ms = elapsed };
    };
    defer spec.destroy(gpa);
    return run_loaded_fn(gpa, io, spec, opts, start);
}

/// Options for the unmodified-spec baseline run every quality engine starts with.
pub fn baseline_check_options(workers: u32, check_deadlock: bool) types.CheckOptions {
    assert(workers >= 1);
    assert(workers <= workers_max);
    return .{
        .workers = workers,
        .check_deadlock = check_deadlock,
        .quiet = true,
        .no_warning = true,
    };
}

/// The report message for a baseline run that did not pass.
pub fn baseline_failure_message(gpa: Allocator, base: *const types.CheckResult) ![]u8 {
    assert(base.status != .ok);
    return std.fmt.allocPrint(
        gpa,
        "Baseline specification failed ({s}): {s}",
        .{
            base.status.label(),
            base.violated_name orelse (base.message orelse "check failed"),
        },
    );
}

pub fn run_buffers(
    gpa: Allocator,
    io: std.Io,
    tla_src: []const u8,
    cfg_src: []const u8,
    opts: MutateOptions,
) !MutateResult {
    assert(tla_src.len > 0);
    assert(opts.workers >= 1);
    const source: SpecSource = .{ .buffers = .{ .tla_src = tla_src, .cfg_src = cfg_src } };
    return run_source(MutateResult, run_loaded, gpa, io, source, opts);
}

pub fn run_file(
    gpa: Allocator,
    io: std.Io,
    spec_path: []const u8,
    cfg_path_opt: ?[]const u8,
    opts: MutateOptions,
) !MutateResult {
    assert(spec_path.len > 0);
    assert(opts.workers >= 1);
    const source: SpecSource = .{ .file = .{
        .spec_path = spec_path,
        .cfg_path = cfg_path_opt,
        .library_dirs = opts.library_dirs,
    } };
    return run_source(MutateResult, run_loaded, gpa, io, source, opts);
}

fn run_loaded(
    gpa: Allocator,
    io: std.Io,
    spec: *const LoadedSpec,
    opts: MutateOptions,
    start: std.Io.Timestamp,
) !MutateResult {
    assert(spec.sources.items.len >= 1);
    assert(opts.workers >= 1);
    var res: MutateResult = .{
        .invariants_count = @intCast(spec.cfg.invariants.items.len),
        .properties_count = @intCast(spec.cfg.properties.items.len),
        .min_score = opts.min_score,
        .oracle_only = opts.oracle_only,
    };
    errdefer res.deinit(gpa);
    if (res.invariants_count == 0 and res.properties_count == 0) {
        res.status = .no_oracles;
        res.message = try gpa.dupe(
            u8,
            "Mutation testing requires at least one INVARIANT or PROPERTY in the configuration.",
        );
        res.elapsed_ms = elapsed_ms_since(io, start);
        return res;
    }
    const base_buf = try spec.build_combined(gpa, 0, spec.sources.items[0].bytes);
    defer gpa.free(base_buf);
    const check_opts = baseline_check_options(opts.workers, opts.check_deadlock);
    var base = pipeline.check_buffers(gpa, io, base_buf, spec.cfg_text, check_opts);
    defer base.deinit(gpa);
    res.baseline_status = base.status;
    res.baseline_exit_code = base.exit_code();
    res.baseline_distinct = base.distinct;
    res.baseline_generated = base.generated;
    res.baseline_elapsed_ms = base.elapsed_ms;
    if (base.status != .ok) {
        res.status = .baseline_failed;
        res.message = try baseline_failure_message(gpa, &base);
        res.elapsed_ms = elapsed_ms_since(io, start);
        return res;
    }
    const mutant_depth: u32 = if (opts.depth_limit > 0)
        opts.depth_limit
    else
        @max(base.depth +| 4, 6);
    var mut_opts = check_opts;
    mut_opts.dfid_depth = mutant_depth;
    try execute_mutants(gpa, io, spec, mut_opts, opts, start, &res);
    try finalize_score(gpa, &res, elapsed_ms_since(io, start));
    return res;
}

fn execute_mutants(
    gpa: Allocator,
    io: std.Io,
    spec: *const LoadedSpec,
    check_opts: types.CheckOptions,
    opts: MutateOptions,
    start: std.Io.Timestamp,
    res: *MutateResult,
) !void {
    assert(res.baseline_status == .ok);
    assert(check_opts.workers >= 1);
    var roles = try SpecRoles.analyze(gpa, spec);
    defer roles.deinit(gpa);
    var all_sites = try generate_mutants(gpa, spec, &roles);
    defer {
        for (all_sites.items) |*s| s.deinit(gpa);
        all_sites.deinit(gpa);
    }
    res.total_generated = @intCast(all_sites.items.len);
    const limit: usize = if (opts.max_mutants == 0)
        all_sites.items.len
    else
        @min(@as(usize, opts.max_mutants), all_sites.items.len);
    var k: usize = 0;
    while (k < limit) : (k += 1) {
        const pick = if (limit == all_sites.items.len) k else (k * all_sites.items.len) / limit;
        const site = take_site(&all_sites.items[pick], @intCast(k));
        var report: MutantReport = .{ .site = site };
        errdefer report.deinit(gpa);
        if (opts.timeout_ms > 0 and elapsed_ms_since(io, start) >= opts.timeout_ms) {
            report.outcome = .skipped_timeout;
            res.skipped_timeout += 1;
            res.timed_out += 1;
        } else {
            try evaluate_one_mutant(gpa, io, spec, check_opts, &report, res);
        }
        try res.reports.append(gpa, report);
    }
}

fn take_site(slot: *MutantSite, new_id: u32) MutantSite {
    assert(slot.replacement.len > 0);
    assert(slot.byte_start <= slot.byte_end);
    var moved = slot.*;
    moved.id = new_id;
    slot.* = .{
        .id = 0,
        .kind = .relational_flip,
        .module_index = 0,
        .file_name = &.{},
        .def_name = &.{},
        .line = 0,
        .col = 0,
        .byte_start = 0,
        .byte_end = 0,
        .replacement = &.{},
        .before_snippet = &.{},
        .after_snippet = &.{},
    };
    return moved;
}

fn evaluate_one_mutant(
    gpa: Allocator,
    io: std.Io,
    spec: *const LoadedSpec,
    check_opts: types.CheckOptions,
    report: *MutantReport,
    res: *MutateResult,
) !void {
    assert(report.site.module_index < spec.sources.items.len);
    assert(report.site.replacement.len > 0);
    const m_start = std.Io.Timestamp.now(io, .awake);
    const orig = spec.sources.items[report.site.module_index].bytes;
    const spliced = try splice_source(
        gpa,
        orig,
        report.site.byte_start,
        report.site.byte_end,
        report.site.replacement,
    );
    defer gpa.free(spliced);
    const combined = try spec.build_combined(gpa, report.site.module_index, spliced);
    defer gpa.free(combined);
    var check = pipeline.check_buffers(gpa, io, combined, spec.cfg_text, check_opts);
    defer check.deinit(gpa);
    report.elapsed_ms = elapsed_ms_since(io, m_start);
    switch (check.status) {
        .invariant, .property, .action_property, .assertion => |st| {
            report.outcome = .killed;
            report.kill_kind = switch (st) {
                .invariant => .invariant,
                .property => .property,
                .action_property => .action_property,
                .assertion => .assertion,
                else => unreachable,
            };
            res.killed += 1;
            res.killed_oracle += 1;
            const by = check.violated_name orelse st.label();
            report.killed_by = try gpa.dupe(u8, by);
        },
        .deadlock => {
            report.outcome = .killed_deadlock;
            report.kill_kind = .deadlock;
            res.killed += 1;
            res.killed_deadlock += 1;
            report.killed_by = try gpa.dupe(u8, "deadlock");
        },
        .assumption => {
            report.outcome = .killed_assumption;
            report.kill_kind = .assumption;
            res.killed += 1;
            res.killed_assumption += 1;
            const by = check.violated_name orelse "assumption";
            report.killed_by = try gpa.dupe(u8, by);
        },
        .ok => {
            report.outcome = .survived;
            res.survived += 1;
        },
        .parse_error, .config_error, .runtime_error, .tautology => {
            report.outcome = .errored;
            res.errored += 1;
            res.equivalent_or_error += 1;
            const why = check.message orelse check.status.label();
            report.detail = try compact_snippet(gpa, why);
        },
    }
    assert(res.killed == res.killed_oracle + res.killed_deadlock + res.killed_assumption);
}

pub fn finalize_score(gpa: Allocator, res: *MutateResult, elapsed_ms: u64) !void {
    assert(elapsed_ms < 1 << 50);
    assert(res.status == .ok);
    res.elapsed_ms = elapsed_ms;
    const total = res.total_tested();
    res.score_pct = if (total > 0)
        (@as(f64, @floatFromInt(res.killed)) * 100.0) / @as(f64, @floatFromInt(total))
    else
        0.0;
    res.oracle_score_pct = if (total > 0)
        (@as(f64, @floatFromInt(res.killed_oracle)) * 100.0) / @as(f64, @floatFromInt(total))
    else
        0.0;
    const gate_score = if (res.oracle_only) res.oracle_score_pct else res.score_pct;
    if (res.min_score) |min_s| {
        if (total == 0 or res.valid_mutants() == 0 or gate_score + 1e-9 < min_s) {
            res.status = .below_threshold;
            if (res.valid_mutants() == 0 and res.message == null) {
                res.message = try std.fmt.allocPrint(
                    gpa,
                    "No valid mutants evaluated ({d} errored, {d} timed out).",
                    .{ res.errored, res.timed_out },
                );
            }
        }
    } else if (res.valid_mutants() == 0) {
        res.status = .inconclusive;
        if (res.message == null) {
            res.message = try std.fmt.allocPrint(
                gpa,
                "Mutation testing inconclusive: 0 valid mutants ({d} errored, {d} timed out).",
                .{ res.errored, res.timed_out },
            );
        }
    }
}

// ==================================================================== formatting

pub fn write_text(w: *std.Io.Writer, res: *const MutateResult) std.Io.Writer.Error!void {
    assert(res.killed + res.survived <= res.reports.items.len);
    assert(res.elapsed_ms < 1 << 50);
    if (res.status == .no_oracles or res.status == .baseline_failed or res.status == .spec_error) {
        try w.print("Mutation testing aborted ({s}): {s}\n", .{
            res.status.label(),
            res.message orelse "unknown error",
        });
        return;
    }
    try w.print(
        "Baseline OK: {d} distinct states ({d} generated), {d} invariant(s), {d} property(ies) " ++
            "in {d}ms.\n",
        .{
            res.baseline_distinct,
            res.baseline_generated,
            res.invariants_count,
            res.properties_count,
            res.baseline_elapsed_ms,
        },
    );
    try w.print(
        "Mutation score: {d:.1}% ({d}/{d} killed [oracle={d}, deadlock={d}, assumption={d}], " ++
            "{d} survived, {d} errored, {d} timed_out) [{d} generated, {d}ms]\n",
        .{
            res.score_pct,
            res.killed,
            res.total_tested(),
            res.killed_oracle,
            res.killed_deadlock,
            res.killed_assumption,
            res.survived,
            res.errored,
            res.timed_out,
            res.total_generated,
            res.elapsed_ms,
        },
    );
    if (res.oracle_only or res.killed_deadlock > 0 or res.killed_assumption > 0) {
        try w.print(
            "Oracle-only score: {d:.1}% ({d}/{d} killed by invariant/property/assert)\n",
            .{ res.oracle_score_pct, res.killed_oracle, res.total_tested() },
        );
    }
    if (res.status == .inconclusive) {
        try w.print("\nInconclusive: {s}\n", .{res.message orelse "0 valid mutants evaluated"});
    }
    if (res.survived > 0) try write_surviving_mutants(w, res.reports.items);
    if (res.min_score) |min_s| {
        const tag = if (res.status == .ok) "PASS" else "FAIL";
        const shown = if (res.oracle_only) res.oracle_score_pct else res.score_pct;
        const mode = if (res.oracle_only) ", oracle-only" else "";
        try w.print("\nThreshold gate ({s}{s}): {d:.1}% vs --min-score {d:.1}%\n", .{
            tag, mode, shown, min_s,
        });
    }
}

fn write_surviving_mutants(
    w: *std.Io.Writer,
    reports: []const MutantReport,
) std.Io.Writer.Error!void {
    assert(reports.len > 0);
    assert(reports.len <= mutants_hard_cap);
    try w.writeAll("\nSurviving mutants (weak invariants or dead actions):\n");
    for (reports) |*r| {
        if (r.outcome != .survived) continue;
        try w.print("  {s}:{d}:{d} [{s}] in {s}: {s} -> {s}\n", .{
            r.site.file_name,
            r.site.line,
            r.site.col,
            r.site.kind.label(),
            r.site.def_name,
            r.site.before_snippet,
            r.site.after_snippet,
        });
    }
}

pub fn write_json(w: *std.Io.Writer, res: *const MutateResult) std.Io.Writer.Error!void {
    assert(res.killed + res.survived <= res.reports.items.len);
    assert(res.elapsed_ms < 1 << 50);
    try trf.write_status_header_json(w, res.status.label(), res.message);
    try w.print(
        ",\"baseline\":{{\"status\":\"{s}\",\"distinct\":{d}," ++
            "\"generated\":{d},\"elapsed_ms\":{d}}}",
        .{
            res.baseline_status.label(),
            res.baseline_distinct,
            res.baseline_generated,
            res.baseline_elapsed_ms,
        },
    );
    try w.print(
        ",\"killed\":{d},\"killed_oracle\":{d},\"killed_deadlock\":{d}," ++
            "\"killed_assumption\":{d},\"survived\":{d},\"errored\":{d},\"timed_out\":{d}," ++
            "\"equivalent_or_error\":{d},\"skipped_timeout\":{d},\"valid_mutants\":{d}," ++
            "\"total_tested\":{d},\"total_generated\":{d},\"score_pct\":{d:.2}," ++
            "\"oracle_score_pct\":{d:.2}",
        .{
            res.killed,
            res.killed_oracle,
            res.killed_deadlock,
            res.killed_assumption,
            res.survived,
            res.errored,
            res.timed_out,
            res.equivalent_or_error,
            res.skipped_timeout,
            res.valid_mutants(),
            res.total_tested(),
            res.total_generated,
            res.score_pct,
            res.oracle_score_pct,
        },
    );
    if (res.min_score) |ms| try w.print(",\"min_score\":{d:.2}", .{ms});
    if (res.oracle_only) try w.writeAll(",\"oracle_only\":true");
    try w.print(",\"elapsed_ms\":{d},\"mutants\":[", .{res.elapsed_ms});
    for (res.reports.items, 0..) |*r, i| {
        if (i > 0) try w.writeByte(',');
        try write_mutant_json(w, r);
    }
    try w.writeAll("]}\n");
}

fn write_mutant_json(w: *std.Io.Writer, r: *const MutantReport) std.Io.Writer.Error!void {
    assert(r.site.line >= 1);
    assert(r.site.col >= 1);
    try w.print(
        "{{\"id\":{d},\"kind\":\"{s}\",\"outcome\":\"{s}\",\"kill_kind\":\"{s}\",\"file\":",
        .{ r.site.id, r.site.kind.label(), r.outcome.label(), r.kill_kind.label() },
    );
    try json_doc.write_json_string(w, r.site.file_name);
    try w.writeAll(",\"def\":");
    try json_doc.write_json_string(w, r.site.def_name);
    try w.print(",\"line\":{d},\"col\":{d},\"before\":", .{ r.site.line, r.site.col });
    try json_doc.write_json_string(w, r.site.before_snippet);
    try w.writeAll(",\"after\":");
    try json_doc.write_json_string(w, r.site.after_snippet);
    if (r.killed_by) |kb| {
        try w.writeAll(",\"killed_by\":");
        try json_doc.write_json_string(w, kb);
    }
    if (r.detail) |d| {
        try w.writeAll(",\"detail\":");
        try json_doc.write_json_string(w, d);
    }
    try w.print(",\"elapsed_ms\":{d}}}", .{r.elapsed_ms});
}

// ==================================================================== CLI driver

const mutate_usage =
    \\Usage: ttla mutate [options] SPEC[.tla]
    \\
    \\Mutation testing for TLA+ specifications (verifies invariant & property strength).
    \\
    \\  -config FILE          configuration file (default: SPEC.cfg)
    \\  --max-mutants N       max mutants to test (default: 128, 0 = all)
    \\  --timeout-ms M        time budget in milliseconds (default: 0 = unlimited)
    \\  --depth-limit D       BFS depth cap per mutant (default: auto = baseline + 4)
    \\  --workers W           worker threads (or -workers N|auto, default: 1)
    \\  --min-score P         fail with exit 24 if mutation score < P (0..100)
    \\  --oracle-only         gate --min-score on invariant/property/assert kills only
    \\  -deadlock             disable deadlock checking
    \\  -DTLA-Library=DIRS    additional EXTENDS/INSTANCE module search directories
    \\  -json, --json         emit structured JSON report
    \\  --help, -help, -h     show this help
    \\
;

pub const CliBase = trf.CliBase;
pub const CliText = trf.CliText;
pub const start_cli = trf.start_cli;
pub const parse_workers = trf.parse_workers;
pub const append_lib_list = trf.append_lib_list;
pub const write_report = trf.write_report;

const ParsedCli = struct {
    base: CliBase = .{},
    config: ?[]const u8 = null,
    opts: MutateOptions = .{},

    pub fn deinit(self: *ParsedCli, gpa: Allocator) void {
        assert(self.opts.workers >= 1);
        self.base.deinit(gpa);
    }

    pub fn parse_flag(self: *ParsedCli, arg: []const u8) bool {
        assert(self.opts.workers >= 1);
        assert(self.opts.workers <= workers_max);
        if (std.mem.eql(u8, arg, "--oracle-only") or std.mem.eql(u8, arg, "-oracle-only")) {
            self.opts.oracle_only = true;
        } else if (std.mem.eql(u8, arg, "-deadlock")) {
            self.opts.check_deadlock = false;
        } else {
            return false;
        }
        return true;
    }

    pub fn parse_valued(
        self: *ParsedCli,
        gpa: Allocator,
        cpu_count: u32,
        arg: []const u8,
        val: []const u8,
        w: *std.Io.Writer,
    ) !bool {
        _ = gpa;
        assert(arg.len > 0);
        assert(arg[0] == '-');
        assert(cpu_count >= 1);
        if (trf.parse_config_flag(arg, val, &self.config)) |ok| return ok;
        if (std.mem.eql(u8, arg, "--min-score") or std.mem.eql(u8, arg, "-min-score")) {
            const f = std.fmt.parseFloat(f64, val) catch -1.0;
            if (!std.math.isFinite(f) or f < 0.0 or f > 100.0) {
                try w.print("Error: --min-score expects 0..100, got {s}\n", .{val});
                return false;
            }
            self.opts.min_score = f;
        } else if (!try self.parse_numeric(arg, val, w)) {
            return false;
        }
        return true;
    }

    /// `--max-mutants`, `--timeout-ms` and `--depth-limit`.
    fn parse_numeric(self: *ParsedCli, arg: []const u8, val: []const u8, w: *std.Io.Writer) !bool {
        assert(arg.len > 0);
        assert(arg[0] == '-');
        assert(self.opts.workers >= 1);
        const name = if (std.mem.startsWith(u8, arg, "--")) arg[2..] else arg[1..];
        if (std.mem.eql(u8, name, "max-mutants")) {
            const n = try trf.parse_uint_option(u32, name, val, w);
            self.opts.max_mutants = n orelse return false;
        } else if (std.mem.eql(u8, name, "timeout-ms")) {
            const n = try trf.parse_uint_option(u64, name, val, w);
            self.opts.timeout_ms = n orelse return false;
        } else if (std.mem.eql(u8, name, "depth-limit")) {
            const n = try trf.parse_uint_option(u32, name, val, w);
            self.opts.depth_limit = n orelse return false;
        } else {
            try w.print("Error: unsupported mutate option {s}\n", .{arg});
            return false;
        }
        return true;
    }
};

fn exec_parsed_cli(parsed: *ParsedCli, gpa: Allocator, io: std.Io, w: *std.Io.Writer) !u8 {
    assert(parsed.base.positional != null);
    assert(parsed.opts.workers >= 1);
    parsed.opts.library_dirs = parsed.base.lib_dirs.items;
    var paths = try resolve_spec_paths(gpa, parsed.base.positional.?, parsed.config);
    defer paths.deinit(gpa);
    var res = try run_file(gpa, io, paths.spec_path, paths.config_path, parsed.opts);
    defer res.deinit(gpa);
    return write_report(w, parsed.opts.json_output, &res, @This());
}

pub fn run_cli(
    gpa: Allocator,
    io: std.Io,
    cpu_count: u32,
    env_libs: []const []const u8,
    argv: []const []const u8,
    w: *std.Io.Writer,
) !u8 {
    const text: CliText = .{
        .usage = mutate_usage,
        .missing = "Error: mutate requires a SPEC[.tla] argument.\n",
        .empty_positional = "Error: empty spec path.\n",
    };
    return trf.run_tool_cli(
        ParsedCli,
        gpa,
        io,
        cpu_count,
        env_libs,
        argv,
        w,
        text,
        exec_parsed_cli,
    );
}

// ==================================================================== tests

test {
    _ = @import("mutate_tests.zig");
}
