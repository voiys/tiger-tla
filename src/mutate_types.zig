//! Mutation-testing vocabulary: kinds, sites, reports, options, and results (`ttla mutate`).
const std = @import("std");
const assert = std.debug.assert;
const ast_kids = @import("ast_kids.zig");
const trf = @import("tool_report_fmt.zig");
const types = @import("types.zig");

const Allocator = std.mem.Allocator;
const exit_gate_failed = trf.exit_gate_failed;

pub const walk_steps_max: u32 = 1 << 20;
pub const mutants_hard_cap: u32 = 4096;
pub const default_max_mutants: u32 = 128;
pub const cfg_size_max: u32 = 1 << 20;
/// Expression walks pop a LIFO stack in source order; `Subst` expressions are never
/// mutated.
pub const walk_opts: ast_kids.VisitOpts = .{ .include_let_insts = false, .reverse = true };

pub const MutationKind = enum(u8) {
    relational_flip,
    boolean_flip,
    guard_drop,
    guard_negate,
    arith_flip,
    arith_zero,
    action_drop,
    update_omit,
    fairness_weaken,

    pub fn label(self: MutationKind) []const u8 {
        const s = @tagName(self);
        assert(s.len > 0);
        assert(@backingInt(self) <= @backingInt(MutationKind.fairness_weaken));
        return s;
    }
};

pub const KillKind = enum(u8) {
    none,
    invariant,
    property,
    action_property,
    assertion,
    deadlock,
    assumption,

    pub fn label(self: KillKind) []const u8 {
        const s = @tagName(self);
        assert(s.len > 0);
        assert(@backingInt(self) <= @backingInt(KillKind.assumption));
        return s;
    }
};

pub const MutantOutcome = enum(u8) {
    killed,
    killed_deadlock,
    killed_assumption,
    survived,
    errored,
    equivalent_or_error,
    skipped_timeout,

    pub fn label(self: MutantOutcome) []const u8 {
        const s = @tagName(self);
        assert(s.len > 0);
        assert(@backingInt(self) <= @backingInt(MutantOutcome.skipped_timeout));
        return s;
    }
};

pub const MutateStatus = enum(u8) {
    ok,
    below_threshold,
    inconclusive,
    baseline_failed,
    no_oracles,
    spec_error,

    pub fn label(self: MutateStatus) []const u8 {
        const s = @tagName(self);
        assert(s.len > 0);
        assert(@backingInt(self) <= @backingInt(MutateStatus.spec_error));
        return s;
    }
};

pub const MutantSite = struct {
    id: u32,
    kind: MutationKind,
    module_index: u32,
    file_name: []u8,
    def_name: []u8,
    line: u32,
    col: u32,
    byte_start: u32,
    byte_end: u32,
    replacement: []u8,
    before_snippet: []u8,
    after_snippet: []u8,

    pub fn deinit(self: *MutantSite, gpa: Allocator) void {
        assert(self.byte_start <= self.byte_end);
        assert((self.replacement.len == 0) == (self.file_name.len == 0));
        if (self.replacement.len == 0) return;
        gpa.free(self.file_name);
        gpa.free(self.def_name);
        gpa.free(self.replacement);
        gpa.free(self.before_snippet);
        gpa.free(self.after_snippet);
        self.* = undefined;
    }
};

pub const MutantReport = struct {
    site: MutantSite,
    outcome: MutantOutcome = .skipped_timeout,
    kill_kind: KillKind = .none,
    killed_by: ?[]u8 = null,
    detail: ?[]u8 = null,
    elapsed_ms: u64 = 0,

    pub fn deinit(self: *MutantReport, gpa: Allocator) void {
        assert(self.elapsed_ms < 1 << 50);
        assert(@backingInt(self.outcome) <= @backingInt(MutantOutcome.skipped_timeout));
        self.site.deinit(gpa);
        if (self.killed_by) |s| gpa.free(s);
        if (self.detail) |s| gpa.free(s);
    }
};

pub const MutateOptions = struct {
    max_mutants: u32 = default_max_mutants,
    timeout_ms: u64 = 0,
    depth_limit: u32 = 0,
    workers: u32 = 1,
    check_deadlock: bool = true,
    min_score: ?f64 = null,
    oracle_only: bool = false,
    json_output: bool = false,
    library_dirs: []const []const u8 = &.{},
};

pub const MutateResult = struct {
    status: MutateStatus = .ok,
    message: ?[]u8 = null,
    baseline_status: types.CheckStatus = .ok,
    baseline_exit_code: u8 = 0,
    baseline_distinct: u64 = 0,
    baseline_generated: u64 = 0,
    baseline_elapsed_ms: u64 = 0,
    invariants_count: u32 = 0,
    properties_count: u32 = 0,
    total_generated: u32 = 0,
    killed: u32 = 0,
    killed_oracle: u32 = 0,
    killed_deadlock: u32 = 0,
    killed_assumption: u32 = 0,
    survived: u32 = 0,
    errored: u32 = 0,
    timed_out: u32 = 0,
    equivalent_or_error: u32 = 0,
    skipped_timeout: u32 = 0,
    score_pct: f64 = 0.0,
    oracle_score_pct: f64 = 0.0,
    min_score: ?f64 = null,
    oracle_only: bool = false,
    elapsed_ms: u64 = 0,
    reports: std.ArrayList(MutantReport) = .empty,

    pub fn valid_mutants(self: *const MutateResult) u32 {
        assert(self.killed <= mutants_hard_cap);
        assert(self.survived <= mutants_hard_cap);
        return self.killed + self.survived;
    }

    pub fn total_tested(self: *const MutateResult) u32 {
        assert(self.killed <= mutants_hard_cap);
        assert(self.survived + self.errored + self.timed_out <= mutants_hard_cap);
        return self.killed + self.survived + self.errored + self.timed_out;
    }

    pub fn exit_code(self: *const MutateResult) u8 {
        assert(self.killed + self.survived <= self.reports.items.len);
        assert(self.score_pct >= 0.0);
        assert(self.score_pct <= 100.0001);
        return switch (self.status) {
            .ok => 0,
            .below_threshold, .inconclusive => exit_gate_failed,
            .no_oracles => types.CheckStatus.config_error.exit_code(),
            .baseline_failed => if (self.baseline_exit_code != 0) self.baseline_exit_code else 12,
            .spec_error => types.CheckStatus.parse_error.exit_code(),
        };
    }

    pub fn deinit(self: *MutateResult, gpa: Allocator) void {
        assert(self.killed + self.survived <= self.reports.items.len);
        assert(self.elapsed_ms < 1 << 50);
        if (self.message) |m| gpa.free(m);
        for (self.reports.items) |*r| r.deinit(gpa);
        self.reports.deinit(gpa);
        self.* = .{};
    }
};
