//! Spock-inspired declarative specification test suite runner (`ttla suite FILE`).
//!
//! Parses a declarative JSON, TOML, or CFG manifest describing specs, configs, optional traces,
//! expected verdicts (`ok`, `invariant`, `deadlock`, `property`, `assumption`, `assertion`,
//! `parse_error`, `config_error`, `conform_ok`, `conform_divergence`, etc.), plus optional
//! `--vacuity`, `--observation`, and `--min-mutation-score` quality gates.
//!
//! Emits a crisp pass/fail table or structured `-json` report for CI. Zero runtime recursion.
const std = @import("std");
const assert = std.debug.assert;
const conform = @import("conform.zig");
const json_doc = @import("json_doc.zig");
const mutate = @import("mutate.zig");
const pipeline = @import("pipeline.zig");
const sm = @import("suite_manifest.zig");
const trf = @import("tool_report_fmt.zig");
const types = @import("types.zig");
const vacuity = @import("vacuity.zig");

const Allocator = std.mem.Allocator;

pub const exit_usage = trf.exit_usage;
pub const exit_gate_failed = trf.exit_gate_failed;
pub const manifest_size_max = sm.manifest_size_max;
const trace_size_max: u32 = 64 * 1024 * 1024;
const cases_max = sm.cases_max;
const workers_max = trf.workers_max;

comptime {
    assert(exit_gate_failed == 24);
    assert(cases_max >= 64);
}

// ==================================================================== manifest types

pub const ExpectVerdict = sm.ExpectVerdict;
pub const SuiteCase = sm.SuiteCase;
pub const SuiteManifest = sm.SuiteManifest;
pub const ParseError = sm.ParseError;
pub const parse_manifest = sm.parse_manifest;

pub const CaseOutcome = enum(u8) {
    passed,
    failed,
    inconclusive,
    skipped,

    pub fn label(self: CaseOutcome) []const u8 {
        const s = @tagName(self);
        assert(s.len > 0);
        assert(@backingInt(self) <= @backingInt(CaseOutcome.skipped));
        return s;
    }
};

pub const CaseResult = struct {
    name: []u8,
    spec: []u8,
    expected: ExpectVerdict,
    actual: []u8,
    passed: bool,
    outcome: CaseOutcome = .passed,
    distinct: u64 = 0,
    generated: u64 = 0,
    violated_name: ?[]u8 = null,
    vacuity_issues: u32 = 0,
    mutation_score: ?f64 = null,
    oracle_mutation_score: ?f64 = null,
    failure_reason: ?[]u8 = null,
    elapsed_ms: u64 = 0,

    /// Marks the case not passed with `outcome` and a formatted reason (set once per case).
    pub fn fail(
        self: *CaseResult,
        gpa: Allocator,
        outcome: CaseOutcome,
        comptime fmt: []const u8,
        args: anytype,
    ) !void {
        assert(outcome == .failed or outcome == .inconclusive);
        assert(self.failure_reason == null);
        self.failure_reason = try std.fmt.allocPrint(gpa, fmt, args);
        self.passed = false;
        self.outcome = outcome;
    }

    pub fn deinit(self: *CaseResult, gpa: Allocator) void {
        assert(self.name.len > 0);
        assert(self.actual.len > 0);
        gpa.free(self.name);
        gpa.free(self.spec);
        gpa.free(self.actual);
        if (self.violated_name) |v| gpa.free(v);
        if (self.failure_reason) |r| gpa.free(r);
    }
};

pub const SuiteOptions = struct {
    workers: u32 = 1,
    fail_fast: bool = false,
    filter: ?[]const u8 = null,
    json_output: bool = false,
    library_dirs: []const []const u8 = &.{},
};

pub const SuiteStatus = enum(u8) {
    ok,
    fail,
    inconclusive,
    manifest_error,

    pub fn label(self: SuiteStatus) []const u8 {
        const s = @tagName(self);
        assert(s.len > 0);
        assert(@backingInt(self) <= @backingInt(SuiteStatus.manifest_error));
        return s;
    }
};

pub const SuiteResult = struct {
    status: SuiteStatus = .ok,
    suite_name: []u8 = &.{},
    message: ?[]u8 = null,
    passed: u32 = 0,
    failed: u32 = 0,
    inconclusive: u32 = 0,
    skipped: u32 = 0,
    elapsed_ms: u64 = 0,
    results: std.ArrayList(CaseResult) = .empty,

    pub fn exit_code(self: *const SuiteResult) u8 {
        assert(self.passed + self.failed + self.inconclusive == self.results.items.len or
            self.status == .manifest_error);
        assert(@backingInt(self.status) <= @backingInt(SuiteStatus.manifest_error));
        return switch (self.status) {
            .ok => 0,
            .fail, .inconclusive => exit_gate_failed,
            .manifest_error => types.CheckStatus.config_error.exit_code(),
        };
    }

    pub fn deinit(self: *SuiteResult, gpa: Allocator) void {
        assert(self.elapsed_ms < 1 << 50);
        assert(self.results.items.len <= cases_max);
        if (self.suite_name.len > 0) gpa.free(self.suite_name);
        if (self.message) |m| gpa.free(m);
        for (self.results.items) |*r| r.deinit(gpa);
        self.results.deinit(gpa);
        self.* = .{};
    }
};

// ==================================================================== runner

const elapsed_ms_since = mutate.elapsed_ms_since;

pub fn run_file(
    gpa: Allocator,
    io: std.Io,
    suite_path: []const u8,
    opts: SuiteOptions,
) !SuiteResult {
    assert(suite_path.len > 0);
    assert(opts.workers >= 1);
    const start = std.Io.Timestamp.now(io, .awake);
    const src = std.Io.Dir.cwd().readFileAlloc(
        io,
        suite_path,
        gpa,
        .limited(manifest_size_max),
    ) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        const msg = try std.fmt.allocPrint(
            gpa,
            "Cannot read suite manifest {s}: {s}",
            .{ suite_path, @errorName(err) },
        );
        return .{
            .status = .manifest_error,
            .message = msg,
            .elapsed_ms = elapsed_ms_since(io, start),
        };
    };
    defer gpa.free(src);
    const suite_dir = std.fs.path.dirname(suite_path) orelse ".";
    return run_manifest_source(gpa, io, src, suite_dir, std.fs.path.basename(suite_path), opts);
}

pub fn run_manifest_source(
    gpa: Allocator,
    io: std.Io,
    manifest_src: []const u8,
    suite_dir: []const u8,
    fallback_name: []const u8,
    opts: SuiteOptions,
) !SuiteResult {
    assert(suite_dir.len > 0);
    assert(opts.workers >= 1);
    const start = std.Io.Timestamp.now(io, .awake);
    var err_buf: std.ArrayList(u8) = .empty;
    defer err_buf.deinit(gpa);
    var manifest = parse_manifest(gpa, manifest_src, &err_buf) catch |err| {
        const detail = if (err_buf.items.len > 0) err_buf.items else @errorName(err);
        return .{
            .status = .manifest_error,
            .message = try gpa.dupe(u8, detail),
            .elapsed_ms = elapsed_ms_since(io, start),
        };
    };
    defer manifest.deinit(gpa);
    const base_dir = if (manifest.base_dir) |b|
        (if (std.fs.path.isAbsolute(b))
            try gpa.dupe(u8, b)
        else
            try std.fs.path.join(gpa, &.{ suite_dir, b }))
    else
        try gpa.dupe(u8, suite_dir);
    defer gpa.free(base_dir);
    var res: SuiteResult = .{
        .suite_name = try gpa.dupe(u8, if (manifest.name.len > 0) manifest.name else fallback_name),
    };
    errdefer res.deinit(gpa);
    const default_workers: u32 = if (opts.workers > 1) opts.workers else manifest.workers;
    var matched_count: u32 = 0;
    var skipped_count: u32 = 0;
    for (manifest.cases.items, 0..) |*c, idx| {
        if (!case_matches_filter(c, opts.filter)) {
            skipped_count += 1;
            continue;
        }
        matched_count += 1;
        const cr = try run_one_case(gpa, io, base_dir, c, default_workers, opts.library_dirs);
        switch (cr.outcome) {
            .passed => res.passed += 1,
            .failed => res.failed += 1,
            .inconclusive => res.inconclusive += 1,
            .skipped => res.skipped += 1,
        }
        try res.results.append(gpa, cr);
        if (opts.fail_fast and !cr.passed) {
            skipped_count += @intCast(manifest.cases.items.len - idx - 1);
            break;
        }
    }
    res.skipped += skipped_count;
    res.elapsed_ms = elapsed_ms_since(io, start);
    try finalize_suite_status(gpa, &res, manifest.cases.items.len, matched_count, opts.filter);
    return res;
}

fn case_matches_filter(c: *const SuiteCase, filter: ?[]const u8) bool {
    assert(c.spec.len > 0);
    assert(c.name.len > 0);
    const flt = filter orelse return true;
    return std.mem.indexOf(u8, c.name, flt) != null or
        std.mem.indexOf(u8, c.spec, flt) != null;
}

fn finalize_suite_status(
    gpa: Allocator,
    res: *SuiteResult,
    total_manifest_cases: usize,
    matched_count: u32,
    filter: ?[]const u8,
) !void {
    assert(matched_count <= total_manifest_cases);
    assert(res.passed + res.failed + res.inconclusive == res.results.items.len);
    if (total_manifest_cases == 0) {
        res.status = .fail;
        res.message = try gpa.dupe(u8, "Suite manifest contains 0 cases.");
    } else if (matched_count == 0) {
        res.status = .fail;
        res.message = try std.fmt.allocPrint(
            gpa,
            "Suite filter '{s}' matched 0 of {d} case(s).",
            .{ filter orelse "", total_manifest_cases },
        );
    } else if (res.failed > 0) {
        res.status = .fail;
    } else if (res.inconclusive > 0) {
        res.status = .inconclusive;
    } else {
        res.status = .ok;
    }
}

fn resolve_rel_path(gpa: Allocator, io: std.Io, base_dir: []const u8, path: []const u8) ![]u8 {
    assert(base_dir.len > 0);
    assert(path.len > 0);
    if (std.fs.path.isAbsolute(path)) return gpa.dupe(u8, path);
    const joined = try std.fs.path.join(gpa, &.{ base_dir, path });
    errdefer gpa.free(joined);
    if (std.Io.Dir.cwd().access(io, joined, .{})) |_| {
        return joined;
    } else |_| {}
    if (std.Io.Dir.cwd().access(io, path, .{})) |_| {
        gpa.free(joined);
        return gpa.dupe(u8, path);
    } else |_| {}
    return joined;
}

fn run_one_case(
    gpa: Allocator,
    io: std.Io,
    base_dir: []const u8,
    c: *const SuiteCase,
    default_workers: u32,
    library_dirs: []const []const u8,
) !CaseResult {
    assert(c.spec.len > 0);
    assert(default_workers >= 1);
    const start = std.Io.Timestamp.now(io, .awake);
    const spec_raw = try resolve_rel_path(gpa, io, base_dir, c.spec);
    defer gpa.free(spec_raw);
    const cfg_raw: ?[]u8 = if (c.config) |cfg|
        try resolve_rel_path(gpa, io, base_dir, cfg)
    else
        null;
    defer if (cfg_raw) |cf| gpa.free(cf);
    var paths = try mutate.resolve_spec_paths(gpa, spec_raw, cfg_raw);
    defer paths.deinit(gpa);
    if (c.trace != null or c.expect.is_conform()) {
        return run_conform_case(
            gpa,
            io,
            base_dir,
            c,
            &paths,
            default_workers,
            library_dirs,
            start,
        );
    }
    return run_model_case(gpa, io, c, &paths, default_workers, library_dirs, start);
}

fn has_model_quality_gates(c: *const SuiteCase) bool {
    assert(c.spec.len > 0);
    assert(c.observations.items.len <= vacuity.observations_cap);
    return c.vacuity_gate or
        c.observations.items.len > 0 or
        c.min_mutation_score != null or
        c.min_distinct != null or
        c.max_distinct != null;
}

fn run_conform_case(
    gpa: Allocator,
    io: std.Io,
    base_dir: []const u8,
    c: *const SuiteCase,
    paths: *const mutate.ResolvedPaths,
    default_workers: u32,
    library_dirs: []const []const u8,
    start: std.Io.Timestamp,
) !CaseResult {
    assert(paths.spec_path.len > 0);
    assert(c.name.len > 0);
    const trace_rel = c.trace orelse {
        const why = "Conform case requires 'trace' path.";
        return make_case_fail(gpa, c, "missing_trace", why, start, io);
    };
    const trace_path = try resolve_rel_path(gpa, io, base_dir, trace_rel);
    defer gpa.free(trace_path);
    const trace_src = std.Io.Dir.cwd().readFileAlloc(
        io,
        trace_path,
        gpa,
        .limited(trace_size_max),
    ) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        const msg = try std.fmt.allocPrint(gpa, "Cannot read trace {s}: {s}", .{
            trace_path, @errorName(err),
        });
        defer gpa.free(msg);
        return make_case_fail(gpa, c, "runtime_error", msg, start, io);
    };
    defer gpa.free(trace_src);
    var conf = try pipeline.check_conform_file(
        gpa,
        io,
        paths.spec_path,
        paths.config_path,
        trace_src,
        .{ .strict = c.strict, .stutter = c.stutter },
    );
    defer conf.deinit(gpa);
    const actual_verdict = map_conform_verdict(conf.kind);
    var cr: CaseResult = .{
        .name = try gpa.dupe(u8, c.name),
        .spec = try gpa.dupe(u8, c.spec),
        .expected = c.expect,
        .actual = try gpa.dupe(u8, actual_verdict.label()),
        .passed = actual_verdict == c.expect,
        .outcome = if (actual_verdict == c.expect) .passed else .failed,
        .violated_name = if (conf.violated_name) |v| try gpa.dupe(u8, v) else null,
    };
    errdefer cr.deinit(gpa);
    try finish_conform_case(
        gpa,
        io,
        c,
        paths,
        default_workers,
        library_dirs,
        &conf,
        actual_verdict,
        &cr,
    );
    cr.elapsed_ms = elapsed_ms_since(io, start);
    return cr;
}

fn finish_conform_case(
    gpa: Allocator,
    io: std.Io,
    c: *const SuiteCase,
    paths: *const mutate.ResolvedPaths,
    default_workers: u32,
    library_dirs: []const []const u8,
    conf: *const conform.ConformResult,
    actual_verdict: ExpectVerdict,
    cr: *CaseResult,
) !void {
    assert(default_workers >= 1);
    assert(cr.name.len > 0);
    if (!cr.passed) {
        cr.failure_reason = try std.fmt.allocPrint(
            gpa,
            "Expected {s}, got {s} ({s})",
            .{ c.expect.label(), actual_verdict.label(), conf.message orelse @tagName(conf.kind) },
        );
        return;
    }
    if (c.expect_violated) |want| {
        const got = conf.violated_name orelse "";
        if (!std.mem.eql(u8, want, got)) {
            try cr.fail(gpa, .failed, "Expected violated '{s}', got '{s}'", .{ want, got });
            return;
        }
    }
    if (!has_model_quality_gates(c)) return;
    const workers: u32 = if (c.workers > 0) c.workers else default_workers;
    if (c.expect != .conform_ok and c.expect != .conform_divergence) {
        try cr.fail(
            gpa,
            .inconclusive,
            "Model quality gates on trace case require expect=conform_ok or conform_divergence.",
            .{},
        );
        return;
    }
    try run_trace_model_gates(gpa, io, c, paths, workers, library_dirs, cr);
}

fn run_trace_model_gates(
    gpa: Allocator,
    io: std.Io,
    c: *const SuiteCase,
    paths: *const mutate.ResolvedPaths,
    workers: u32,
    library_dirs: []const []const u8,
    cr: *CaseResult,
) !void {
    assert(cr.passed);
    assert(workers >= 1);
    if (c.min_distinct != null or c.max_distinct != null) {
        var chk = pipeline.check_file(gpa, io, paths.spec_path, paths.config_path, .{
            .workers = workers,
            .check_deadlock = c.check_deadlock,
            .quiet = true,
            .no_warning = true,
            .library_dirs = library_dirs,
        });
        defer chk.deinit(gpa);
        cr.distinct = chk.distinct;
        cr.generated = chk.generated;
        if (chk.status != .ok) {
            try cr.fail(
                gpa,
                .inconclusive,
                "Model check failed before distinct gate ({s}): {s}",
                .{ chk.status.label(), chk.message orelse "check failed" },
            );
            return;
        }
        try check_distinct_bounds(gpa, c, cr);
        if (!cr.passed) return;
    }
    if (c.vacuity_gate or c.observations.items.len > 0) {
        try run_case_vacuity_gate(gpa, io, c, paths, workers, library_dirs, cr);
        if (!cr.passed) return;
    }
    if (c.min_mutation_score) |min_s| {
        try run_case_mutation_gate(gpa, io, c, paths, workers, library_dirs, min_s, cr);
    }
}

fn check_distinct_bounds(gpa: Allocator, c: *const SuiteCase, cr: *CaseResult) !void {
    assert(cr.passed);
    assert(c.spec.len > 0);
    if (c.min_distinct) |min_d| if (cr.distinct < min_d) {
        try cr.fail(
            gpa,
            .failed,
            "Distinct states {d} < min_distinct {d}",
            .{ cr.distinct, min_d },
        );
        return;
    };
    if (c.max_distinct) |max_d| if (cr.distinct > max_d) {
        try cr.fail(
            gpa,
            .failed,
            "Distinct states {d} > max_distinct {d}",
            .{ cr.distinct, max_d },
        );
        return;
    };
}

fn map_conform_verdict(kind: conform.ConformKind) ExpectVerdict {
    assert(@backingInt(kind) <= @backingInt(conform.ConformKind.runtime_error));
    assert(@sizeOf(conform.ConformKind) == 1);
    return switch (kind) {
        .ok => .conform_ok,
        .init_mismatch,
        .step_mismatch,
        .invariant_violation,
        .property_violation,
        .action_property_violation,
        => .conform_divergence,
        .parse_error => .parse_error,
        .assumption => .assumption,
        .limit, .runtime_error => .runtime_error,
    };
}

fn run_model_case(
    gpa: Allocator,
    io: std.Io,
    c: *const SuiteCase,
    paths: *const mutate.ResolvedPaths,
    default_workers: u32,
    library_dirs: []const []const u8,
    start: std.Io.Timestamp,
) !CaseResult {
    assert(paths.spec_path.len > 0);
    assert(default_workers >= 1);
    const workers: u32 = if (c.workers > 0) c.workers else default_workers;
    const check_opts: types.CheckOptions = .{
        .workers = workers,
        .check_deadlock = c.check_deadlock,
        .quiet = true,
        .no_warning = true,
        .library_dirs = library_dirs,
    };
    var chk = pipeline.check_file(gpa, io, paths.spec_path, paths.config_path, check_opts);
    defer chk.deinit(gpa);
    const actual_v = map_check_verdict(chk.status);
    var cr: CaseResult = .{
        .name = try gpa.dupe(u8, c.name),
        .spec = try gpa.dupe(u8, c.spec),
        .expected = c.expect,
        .actual = try gpa.dupe(u8, actual_v.label()),
        .passed = actual_v == c.expect,
        .outcome = if (actual_v == c.expect) .passed else .failed,
        .distinct = chk.distinct,
        .generated = chk.generated,
        .violated_name = if (chk.violated_name) |v| try gpa.dupe(u8, v) else null,
    };
    errdefer cr.deinit(gpa);
    if (!cr.passed) {
        cr.failure_reason = try std.fmt.allocPrint(
            gpa,
            "Expected {s}, got {s}{s}{s}",
            .{
                c.expect.label(),
                actual_v.label(),
                if (chk.violated_name != null or chk.message != null) ": " else "",
                chk.violated_name orelse (chk.message orelse ""),
            },
        );
    } else {
        try check_case_extra_assertions(gpa, io, c, paths, workers, library_dirs, &cr);
    }
    cr.elapsed_ms = elapsed_ms_since(io, start);
    return cr;
}

fn check_case_extra_assertions(
    gpa: Allocator,
    io: std.Io,
    c: *const SuiteCase,
    paths: *const mutate.ResolvedPaths,
    workers: u32,
    library_dirs: []const []const u8,
    cr: *CaseResult,
) !void {
    assert(cr.passed);
    assert(workers >= 1);
    if (c.expect_violated) |want| {
        const got = cr.violated_name orelse "";
        if (!std.mem.eql(u8, want, got)) {
            try cr.fail(gpa, .failed, "Expected violated '{s}', got '{s}'", .{ want, got });
            return;
        }
    }
    try check_distinct_bounds(gpa, c, cr);
    if (!cr.passed) return;
    if (c.expect != .ok) {
        if (c.vacuity_gate or c.observations.items.len > 0 or c.min_mutation_score != null) {
            try cr.fail(
                gpa,
                .inconclusive,
                "Quality gates (vacuity/observations/min_mutation_score) require expect=ok.",
                .{},
            );
        }
        return;
    }
    if (c.vacuity_gate or c.observations.items.len > 0) {
        try run_case_vacuity_gate(gpa, io, c, paths, workers, library_dirs, cr);
        if (!cr.passed) return;
    }
    if (c.min_mutation_score) |min_s| {
        try run_case_mutation_gate(gpa, io, c, paths, workers, library_dirs, min_s, cr);
    }
}

fn run_case_vacuity_gate(
    gpa: Allocator,
    io: std.Io,
    c: *const SuiteCase,
    paths: *const mutate.ResolvedPaths,
    workers: u32,
    library_dirs: []const []const u8,
    cr: *CaseResult,
) !void {
    assert(cr.passed);
    assert(c.observations.items.len <= vacuity.observations_cap);
    var obs_slices: [vacuity.observations_cap][]const u8 = undefined;
    for (c.observations.items, 0..) |o, i| obs_slices[i] = o;
    var vres = try vacuity.run_file(gpa, io, paths.spec_path, paths.config_path, .{
        .check_vacuity = c.vacuity_gate,
        .observations = obs_slices[0..c.observations.items.len],
        .workers = workers,
        .check_deadlock = c.check_deadlock,
        .library_dirs = library_dirs,
    });
    defer vres.deinit(gpa);
    cr.vacuity_issues = vres.issue_count();
    if (vres.status != .ok) {
        cr.passed = false;
        cr.outcome = if (vres.status == .inconclusive or vres.status == .spec_error)
            .inconclusive
        else
            .failed;
        cr.failure_reason = try std.fmt.allocPrint(
            gpa,
            "Quality gate failed ({s}): {d} vacuity/observation issue(s){s}{s}",
            .{
                vres.status.label(),
                cr.vacuity_issues,
                if (vres.message != null) " -- " else "",
                vres.message orelse "",
            },
        );
    }
}

fn run_case_mutation_gate(
    gpa: Allocator,
    io: std.Io,
    c: *const SuiteCase,
    paths: *const mutate.ResolvedPaths,
    workers: u32,
    library_dirs: []const []const u8,
    min_score: f64,
    cr: *CaseResult,
) !void {
    assert(cr.passed);
    assert(min_score >= 0.0);
    assert(min_score <= 100.0);
    var mres = try mutate.run_file(gpa, io, paths.spec_path, paths.config_path, .{
        .max_mutants = c.max_mutants,
        .timeout_ms = c.timeout_ms,
        .workers = workers,
        .check_deadlock = c.check_deadlock,
        .min_score = min_score,
        .oracle_only = c.oracle_only,
        .library_dirs = library_dirs,
    });
    defer mres.deinit(gpa);
    cr.mutation_score = mres.score_pct;
    cr.oracle_mutation_score = mres.oracle_score_pct;
    if (mres.status != .ok) {
        cr.passed = false;
        cr.outcome = switch (mres.status) {
            .inconclusive, .no_oracles, .spec_error => .inconclusive,
            else => .failed,
        };
        if (mres.status == .below_threshold) {
            const score = if (c.oracle_only) mres.oracle_score_pct else mres.score_pct;
            const killed = if (c.oracle_only) mres.killed_oracle else mres.killed;
            const label = if (c.oracle_only) "Oracle mutation score" else "Mutation score";
            cr.failure_reason = try std.fmt.allocPrint(
                gpa,
                "{s} {d:.1}% < {d:.1}% ({d}/{d} killed, {d} errored, {d} timed_out)",
                .{
                    label,
                    score,
                    min_score,
                    killed,
                    mres.total_tested(),
                    mres.errored,
                    mres.timed_out,
                },
            );
        } else {
            cr.failure_reason = try std.fmt.allocPrint(
                gpa,
                "Mutation gate failed ({s}): {s}",
                .{ mres.status.label(), mres.message orelse "check failed" },
            );
        }
    }
}

fn map_check_verdict(st: types.CheckStatus) ExpectVerdict {
    assert(@backingInt(st) <= @backingInt(types.CheckStatus.tautology));
    assert(@sizeOf(types.CheckStatus) == 1);
    return switch (st) {
        .ok => .ok,
        .invariant => .invariant,
        .deadlock => .deadlock,
        .property => .property,
        .action_property => .action_property,
        .assumption => .assumption,
        .assertion => .assertion,
        .parse_error => .parse_error,
        .config_error => .config_error,
        .runtime_error => .runtime_error,
        .tautology => .tautology,
    };
}

fn make_case_fail(
    gpa: Allocator,
    c: *const SuiteCase,
    actual: []const u8,
    reason: []const u8,
    start: std.Io.Timestamp,
    io: std.Io,
) !CaseResult {
    assert(actual.len > 0);
    assert(reason.len > 0);
    return .{
        .name = try gpa.dupe(u8, c.name),
        .spec = try gpa.dupe(u8, c.spec),
        .expected = c.expect,
        .actual = try gpa.dupe(u8, actual),
        .passed = false,
        .outcome = .failed,
        .failure_reason = try gpa.dupe(u8, reason),
        .elapsed_ms = elapsed_ms_since(io, start),
    };
}

// ==================================================================== formatting

pub fn write_text(w: *std.Io.Writer, res: *const SuiteResult) std.Io.Writer.Error!void {
    assert(res.elapsed_ms < 1 << 50);
    assert(res.results.items.len <= cases_max);
    if (res.status == .manifest_error) {
        try w.print("Suite manifest error: {s}\n", .{res.message orelse "invalid manifest"});
        return;
    }
    const executed = res.passed + res.failed + res.inconclusive;
    try w.print("Suite: {s} ({d} case(s))\n", .{ res.suite_name, executed });
    if (res.message) |m| try w.print("Note: {s}\n", .{m});
    try w.writeAll(
        "STATUS  CASE                        EXPECTED            ACTUAL              TIME\n",
    );
    for (res.results.items) |*cr| {
        const tag: []const u8 = switch (cr.outcome) {
            .passed => "PASS",
            .failed => "FAIL",
            .inconclusive => "INCONC",
            .skipped => "SKIP",
        };
        try w.print("{s:<6}  {s:<26}  {s:<18}  {s:<18}  {d}ms", .{
            tag, cr.name, cr.expected.label(), cr.actual, cr.elapsed_ms,
        });
        if (cr.mutation_score) |ms| try w.print(" [mut={d:.1}%]", .{ms});
        try w.writeByte('\n');
    }
    if (res.failed > 0 or res.inconclusive > 0) {
        try w.writeAll("\nFailures:\n");
        for (res.results.items) |*cr| {
            if (cr.passed) continue;
            const why = cr.failure_reason orelse "verdict mismatch";
            try w.print("  {s} {s}: {s}\n", .{ cr.outcome.label(), cr.name, why });
        }
    }
    try w.print(
        "\nResult: {d}/{d} passed, {d} failed, {d} inconclusive, {d} skipped ({d}ms)\n",
        .{ res.passed, executed, res.failed, res.inconclusive, res.skipped, res.elapsed_ms },
    );
}

pub fn write_json(w: *std.Io.Writer, res: *const SuiteResult) std.Io.Writer.Error!void {
    assert(res.elapsed_ms < 1 << 50);
    assert(res.results.items.len <= cases_max);
    try w.writeAll("{\"status\":");
    try json_doc.write_json_string(w, res.status.label());
    if (res.suite_name.len > 0) {
        try w.writeAll(",\"suite\":");
        try json_doc.write_json_string(w, res.suite_name);
    }
    if (res.message) |m| {
        try w.writeAll(",\"message\":");
        try json_doc.write_json_string(w, m);
    }
    try w.print(
        ",\"total\":{d},\"passed\":{d},\"failed\":{d},\"inconclusive\":{d}," ++
            "\"skipped\":{d},\"elapsed_ms\":{d},\"cases\":[",
        .{
            res.passed + res.failed + res.inconclusive,
            res.passed,
            res.failed,
            res.inconclusive,
            res.skipped,
            res.elapsed_ms,
        },
    );
    for (res.results.items, 0..) |*cr, i| {
        if (i > 0) try w.writeByte(',');
        try write_case_json(w, cr);
    }
    try w.writeAll("]}\n");
}

fn write_case_json(w: *std.Io.Writer, cr: *const CaseResult) std.Io.Writer.Error!void {
    assert(cr.name.len > 0);
    assert(cr.actual.len > 0);
    try w.writeAll("{\"name\":");
    try json_doc.write_json_string(w, cr.name);
    try w.writeAll(",\"spec\":");
    try json_doc.write_json_string(w, cr.spec);
    try w.print(",\"passed\":{s},\"outcome\":\"{s}\",\"expected\":\"{s}\",\"actual\":", .{
        if (cr.passed) "true" else "false",
        cr.outcome.label(),
        cr.expected.label(),
    });
    try json_doc.write_json_string(w, cr.actual);
    try w.print(",\"distinct\":{d},\"generated\":{d},\"vacuity_issues\":{d}", .{
        cr.distinct, cr.generated, cr.vacuity_issues,
    });
    if (cr.mutation_score) |ms| try w.print(",\"mutation_score\":{d:.2}", .{ms});
    if (cr.oracle_mutation_score) |oms| {
        try w.print(",\"oracle_mutation_score\":{d:.2}", .{oms});
    }
    if (cr.violated_name) |v| {
        try w.writeAll(",\"violated_name\":");
        try json_doc.write_json_string(w, v);
    }
    if (cr.failure_reason) |r| {
        try w.writeAll(",\"failure_reason\":");
        try json_doc.write_json_string(w, r);
    }
    try w.print(",\"elapsed_ms\":{d}}}", .{cr.elapsed_ms});
}

// ==================================================================== CLI driver

const suite_usage =
    \\Usage: ttla suite [options] SUITE.(json|toml|cfg)
    \\
    \\Run a declarative TLA+ specification test suite with expected verdicts and quality gates.
    \\
    \\  --workers W           default worker threads (or -workers N|auto, default: 1)
    \\  --fail-fast           stop after the first failing test case
    \\  --filter SUBSTR       run only cases whose name or spec contains SUBSTR
    \\  -DTLA-Library=DIRS    additional EXTENDS/INSTANCE module search directories
    \\  -json, --json         emit structured JSON report
    \\  --help, -help, -h     show this help
    \\
;

const SuiteCli = struct {
    base: trf.CliBase = .{},
    opts: SuiteOptions = .{},

    pub fn deinit(self: *SuiteCli, gpa: Allocator) void {
        assert(self.opts.workers >= 1);
        self.base.deinit(gpa);
    }

    pub fn parse_flag(self: *SuiteCli, arg: []const u8) bool {
        assert(self.opts.workers >= 1);
        assert(self.opts.workers <= workers_max);
        if (!std.mem.eql(u8, arg, "--fail-fast")) return false;
        self.opts.fail_fast = true;
        return true;
    }

    pub fn parse_valued(
        self: *SuiteCli,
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
        if (std.mem.eql(u8, arg, "--filter") or std.mem.eql(u8, arg, "-filter")) {
            if (val.len == 0) return false;
            self.opts.filter = val;
        } else {
            try w.print("Error: unsupported suite option {s}\n", .{arg});
            return false;
        }
        return true;
    }
};

fn exec_suite_cli(cli: *SuiteCli, gpa: Allocator, io: std.Io, w: *std.Io.Writer) !u8 {
    assert(cli.base.positional != null);
    assert(cli.opts.workers >= 1);
    cli.opts.library_dirs = cli.base.lib_dirs.items;
    var res = try run_file(gpa, io, cli.base.positional.?, cli.opts);
    defer res.deinit(gpa);
    return trf.write_report(w, cli.opts.json_output, &res, @This());
}

pub fn run_cli(
    gpa: Allocator,
    io: std.Io,
    cpu_count: u32,
    env_libs: []const []const u8,
    argv: []const []const u8,
    w: *std.Io.Writer,
) !u8 {
    const text: trf.CliText = .{
        .usage = suite_usage,
        .missing = "Error: suite requires a SUITE.(json|toml|cfg) file.\n",
    };
    return trf.run_tool_cli(
        SuiteCli,
        gpa,
        io,
        cpu_count,
        env_libs,
        argv,
        w,
        text,
        exec_suite_cli,
    );
}

// ==================================================================== tests

test {
    _ = @import("suite_tests.zig");
}
