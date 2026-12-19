//! Specification vacuity detector, dead-action coverage analyzer, and Quint-style reachability
//! observation checker (`--vacuity`, `ttla quality`, `--observation <Op>`).
//!
//! Anti-"verification theater" checks:
//!   1. Dead Init: detects when Init (+ CONSTRAINT) yields 0 reachable states.
//!   2. Tautological & vacuous invariants: detects literal/syntactic tautologies, `P => Q`
//!      invariants whose antecedent `P` is never satisfied in any reachable state (including
//!      inside `\A x \in S : P => Q`), and universal invariants over always-empty domains.
//!   3. Unexercised Next actions/disjuncts: disables each Next disjunct and tests non-stuttering
//!      reachability to flag dead or stutter-only actions.
//!   4. Reachability observations (`--observation Op`): checks `~Op` as an invariant so a
//!      counterexample witness trace proves `Op` is reachable.
//!
//! Zero runtime recursion: all AST walks use explicit bounded stacks.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const mutate = @import("mutate.zig");
const pipeline = @import("pipeline.zig");
const trf = @import("tool_report_fmt.zig");
const types = @import("types.zig");
const vi = @import("vacuity_inv.zig");

const Allocator = std.mem.Allocator;
const NodeId = ast.NodeId;

pub const exit_usage = trf.exit_usage;
pub const exit_gate_failed = trf.exit_gate_failed;
pub const observations_cap = vi.observations_cap;
pub const InvObligation = vi.InvObligation;

comptime {
    assert(exit_gate_failed == 24);
    assert(observations_cap >= 16);
}

// ==================================================================== result types

pub const VacuityStatus = enum(u8) {
    ok,
    issues_found,
    inconclusive,
    baseline_failed,
    spec_error,

    pub fn label(self: VacuityStatus) []const u8 {
        const s = @tagName(self);
        assert(s.len > 0);
        assert(@backingInt(self) <= @backingInt(VacuityStatus.spec_error));
        return s;
    }
};

pub const InvCheckStatus = enum(u8) {
    non_vacuous,
    tautological,
    vacuous_antecedent,
    vacuous_quantifier,
    inconclusive,
    check_error,

    pub fn is_issue(self: InvCheckStatus) bool {
        assert(@backingInt(self) <= @backingInt(InvCheckStatus.check_error));
        assert(@sizeOf(InvCheckStatus) == 1);
        return self != .non_vacuous;
    }

    pub fn label(self: InvCheckStatus) []const u8 {
        const s = @tagName(self);
        assert(s.len > 0);
        assert(@backingInt(self) <= @backingInt(InvCheckStatus.check_error));
        return s;
    }
};

pub const InvariantReport = struct {
    name: []u8,
    status: InvCheckStatus,
    file: []u8,
    line: u32 = 0,
    col: u32 = 0,
    clause: []u8,
    detail: ?[]u8 = null,
    witness_depth: u32 = 0,

    pub fn deinit(self: *InvariantReport, gpa: Allocator) void {
        assert(self.name.len > 0);
        assert(@backingInt(self.status) <= @backingInt(InvCheckStatus.check_error));
        gpa.free(self.name);
        gpa.free(self.file);
        gpa.free(self.clause);
        if (self.detail) |d| gpa.free(d);
    }
};

pub const ActionCheckStatus = enum(u8) {
    exercised,
    dead_never_enabled,
    dead_stutter_only,
    check_error,

    pub fn is_issue(self: ActionCheckStatus) bool {
        assert(@backingInt(self) <= @backingInt(ActionCheckStatus.check_error));
        assert(@sizeOf(ActionCheckStatus) == 1);
        return self != .exercised;
    }

    pub fn label(self: ActionCheckStatus) []const u8 {
        const s = @tagName(self);
        assert(s.len > 0);
        assert(@backingInt(self) <= @backingInt(ActionCheckStatus.check_error));
        return s;
    }
};

pub const ActionReport = struct {
    snippet: []u8,
    status: ActionCheckStatus,
    file: []u8,
    line: u32 = 0,
    col: u32 = 0,
    disabled_distinct: u64 = 0,
    disabled_generated: u64 = 0,
    detail: ?[]u8 = null,

    pub fn deinit(self: *ActionReport, gpa: Allocator) void {
        assert(self.snippet.len > 0);
        assert(@backingInt(self.status) <= @backingInt(ActionCheckStatus.check_error));
        gpa.free(self.snippet);
        gpa.free(self.file);
        if (self.detail) |d| gpa.free(d);
    }
};

pub const ObsCheckStatus = enum(u8) {
    reached,
    unreachable_pred,
    check_error,

    pub fn is_issue(self: ObsCheckStatus) bool {
        assert(@backingInt(self) <= @backingInt(ObsCheckStatus.check_error));
        assert(@sizeOf(ObsCheckStatus) == 1);
        return self != .reached;
    }

    pub fn label(self: ObsCheckStatus) []const u8 {
        assert(@backingInt(self) <= @backingInt(ObsCheckStatus.check_error));
        const s: []const u8 = switch (self) {
            .reached => "reached",
            .unreachable_pred => "unreachable",
            .check_error => "error",
        };
        assert(s.len > 0);
        return s;
    }
};

pub const ObservationReport = struct {
    predicate: []u8,
    status: ObsCheckStatus,
    witness_depth: u32 = 0,
    states_explored: u64 = 0,
    witness_trace: ?[]u8 = null,
    detail: ?[]u8 = null,

    pub fn deinit(self: *ObservationReport, gpa: Allocator) void {
        assert(self.predicate.len > 0);
        assert(@backingInt(self.status) <= @backingInt(ObsCheckStatus.check_error));
        gpa.free(self.predicate);
        if (self.witness_trace) |t| gpa.free(t);
        if (self.detail) |d| gpa.free(d);
    }
};

pub const VacuityOptions = struct {
    check_vacuity: bool = true,
    observations: []const []const u8 = &.{},
    workers: u32 = 1,
    check_deadlock: bool = true,
    json_output: bool = false,
    library_dirs: []const []const u8 = &.{},
};

pub const VacuityResult = struct {
    status: VacuityStatus = .ok,
    message: ?[]u8 = null,
    baseline_status: types.CheckStatus = .ok,
    baseline_exit_code: u8 = 0,
    baseline_distinct: u64 = 0,
    baseline_generated: u64 = 0,
    baseline_init_distinct: u64 = 0,
    dead_init: bool = false,
    checked_vacuity: bool = false,
    invariants: std.ArrayList(InvariantReport) = .empty,
    actions: std.ArrayList(ActionReport) = .empty,
    observations: std.ArrayList(ObservationReport) = .empty,
    elapsed_ms: u64 = 0,

    pub fn issue_count(self: *const VacuityResult) u32 {
        assert(self.elapsed_ms < 1 << 50);
        assert(self.observations.items.len <= observations_cap);
        var n: u32 = if (self.dead_init) 1 else 0;
        for (self.invariants.items) |*inv| {
            if (inv.status.is_issue()) n += 1;
        }
        for (self.actions.items) |*act| {
            if (act.status.is_issue()) n += 1;
        }
        for (self.observations.items) |*obs| {
            if (obs.status.is_issue()) n += 1;
        }
        return n;
    }

    pub fn exit_code(self: *const VacuityResult) u8 {
        assert(self.elapsed_ms < 1 << 50);
        assert(@backingInt(self.status) <= @backingInt(VacuityStatus.spec_error));
        return switch (self.status) {
            .ok => 0,
            .issues_found, .inconclusive => exit_gate_failed,
            .baseline_failed => if (self.baseline_exit_code != 0) self.baseline_exit_code else 12,
            .spec_error => types.CheckStatus.parse_error.exit_code(),
        };
    }

    pub fn deinit(self: *VacuityResult, gpa: Allocator) void {
        assert(self.elapsed_ms < 1 << 50);
        assert(self.observations.items.len <= observations_cap);
        if (self.message) |m| gpa.free(m);
        for (self.invariants.items) |*inv| inv.deinit(gpa);
        self.invariants.deinit(gpa);
        for (self.actions.items) |*act| act.deinit(gpa);
        self.actions.deinit(gpa);
        for (self.observations.items) |*obs| obs.deinit(gpa);
        self.observations.deinit(gpa);
        self.* = .{};
    }
};

// ==================================================================== runner

const elapsed_ms_since = mutate.elapsed_ms_since;

pub fn run_buffers(
    gpa: Allocator,
    io: std.Io,
    tla_src: []const u8,
    cfg_src: []const u8,
    opts: VacuityOptions,
) !VacuityResult {
    assert(tla_src.len > 0);
    assert(opts.workers >= 1);
    const source: mutate.SpecSource = .{
        .buffers = .{ .tla_src = tla_src, .cfg_src = cfg_src },
    };
    return mutate.run_source(VacuityResult, run_loaded, gpa, io, source, opts);
}

pub fn run_file(
    gpa: Allocator,
    io: std.Io,
    spec_path: []const u8,
    cfg_path_opt: ?[]const u8,
    opts: VacuityOptions,
) !VacuityResult {
    assert(spec_path.len > 0);
    assert(opts.workers >= 1);
    const source: mutate.SpecSource = .{ .file = .{
        .spec_path = spec_path,
        .cfg_path = cfg_path_opt,
        .library_dirs = opts.library_dirs,
    } };
    return mutate.run_source(VacuityResult, run_loaded, gpa, io, source, opts);
}

fn run_loaded(
    gpa: Allocator,
    io: std.Io,
    spec: *const mutate.LoadedSpec,
    opts: VacuityOptions,
    start: std.Io.Timestamp,
) !VacuityResult {
    assert(spec.sources.items.len >= 1);
    assert(opts.observations.len <= observations_cap);
    var res: VacuityResult = .{ .checked_vacuity = opts.check_vacuity };
    errdefer res.deinit(gpa);
    const base_buf = try spec.build_combined(gpa, 0, spec.sources.items[0].bytes);
    defer gpa.free(base_buf);
    const check_opts = mutate.baseline_check_options(opts.workers, opts.check_deadlock);
    var base = pipeline.check_buffers(gpa, io, base_buf, spec.cfg_text, check_opts);
    defer base.deinit(gpa);
    res.baseline_status = base.status;
    res.baseline_exit_code = base.exit_code();
    res.baseline_distinct = base.distinct;
    res.baseline_generated = base.generated;
    res.baseline_init_distinct = base.init_distinct;
    if (base.status != .ok) {
        res.status = .baseline_failed;
        res.message = try mutate.baseline_failure_message(gpa, &base);
        res.elapsed_ms = elapsed_ms_since(io, start);
        return res;
    }
    var roles = try mutate.SpecRoles.analyze(gpa, spec);
    defer roles.deinit(gpa);
    const has_model = roles.mod_vars.count() > 0 or
        spec.cfg.init_name != ast.invalid_id or spec.cfg.spec_name != ast.invalid_id;
    res.dead_init = has_model and (base.distinct == 0 or base.init_distinct == 0);
    if (opts.check_vacuity and !res.dead_init) {
        try check_invariants_vacuity(gpa, io, spec, check_opts, &res);
        try check_actions_coverage(gpa, io, spec, &roles, check_opts, &res);
    }
    try check_observations(gpa, io, spec, opts.observations, check_opts, &res);
    res.elapsed_ms = elapsed_ms_since(io, start);
    res.status = classify_vacuity_status(&res);
    return res;
}

pub fn classify_vacuity_status(res: *const VacuityResult) VacuityStatus {
    assert(res.observations.items.len <= observations_cap);
    assert(res.elapsed_ms < 1 << 50);
    if (res.dead_init) return .issues_found;
    var has_inconclusive = false;
    for (res.invariants.items) |*inv| {
        if (inv.status == .inconclusive) {
            has_inconclusive = true;
        } else if (inv.status.is_issue()) {
            return .issues_found;
        }
    }
    for (res.actions.items) |*act| {
        if (act.status.is_issue()) return .issues_found;
    }
    for (res.observations.items) |*obs| {
        if (obs.status.is_issue()) return .issues_found;
    }
    return if (has_inconclusive) .inconclusive else .ok;
}

// ==================================================================== invariant vacuity checks

const loc_file_name = vi.loc_file_name;

fn check_invariants_vacuity(
    gpa: Allocator,
    io: std.Io,
    spec: *const mutate.LoadedSpec,
    check_opts: types.CheckOptions,
    res: *VacuityResult,
) !void {
    assert(!res.dead_init);
    assert(spec.sources.items.len >= 1);
    const probe_cfg = try mutate.rewrite_cfg_for_probe(gpa, spec.cfg_text, "__ttla_vac__", false);
    defer gpa.free(probe_cfg);
    for (spec.cfg.invariants.items) |inv_sid| {
        const inv_name = spec.strings.get(inv_sid);
        const did = spec.find_def_by_name(inv_sid) orelse {
            try append_inv_error(
                gpa,
                spec,
                res,
                inv_name,
                "Invariant definition could not be resolved in loaded AST.",
            );
            continue;
        };
        const def = spec.store.defs.items[did];
        if (def.body == ast.invalid_id) {
            try append_inv_error(gpa, spec, res, inv_name, "Invariant definition has no body.");
            continue;
        }
        var obls: std.ArrayList(InvObligation) = .empty;
        defer {
            for (obls.items) |*o| o.deinit(gpa);
            obls.deinit(gpa);
        }
        try vi.collect_inv_obligations(gpa, spec, def.body, &obls);
        if (obls.items.len == 0) {
            const loc = spec.store.loc_of(def.body);
            const fname = loc_file_name(spec, loc);
            const detail = try gpa.dupe(
                u8,
                "No implication or quantifier obligations found; non-vacuity is unverified.",
            );
            errdefer gpa.free(detail);
            try res.invariants.append(gpa, .{
                .name = try gpa.dupe(u8, inv_name),
                .status = .inconclusive,
                .file = try gpa.dupe(u8, fname),
                .line = loc.line_start,
                .col = loc.col_start,
                .clause = try gpa.dupe(u8, inv_name),
                .detail = detail,
            });
            continue;
        }
        for (obls.items) |*obl| {
            try run_inv_obligation(gpa, io, spec, inv_name, obl, probe_cfg, check_opts, res);
        }
    }
}

fn append_inv_error(
    gpa: Allocator,
    spec: *const mutate.LoadedSpec,
    res: *VacuityResult,
    inv_name: []const u8,
    msg: []const u8,
) !void {
    assert(inv_name.len > 0);
    assert(msg.len > 0);
    const fname = try gpa.dupe(u8, spec.sources.items[0].name);
    errdefer gpa.free(fname);
    const name_copy = try gpa.dupe(u8, inv_name);
    errdefer gpa.free(name_copy);
    const clause_copy = try gpa.dupe(u8, inv_name);
    errdefer gpa.free(clause_copy);
    const detail = try gpa.dupe(u8, msg);
    errdefer gpa.free(detail);
    try res.invariants.append(gpa, .{
        .name = name_copy,
        .status = .check_error,
        .file = fname,
        .clause = clause_copy,
        .detail = detail,
    });
}

pub fn run_inv_obligation(
    gpa: Allocator,
    io: std.Io,
    spec: *const mutate.LoadedSpec,
    inv_name: []const u8,
    obl: *const InvObligation,
    probe_cfg: []const u8,
    check_opts: types.CheckOptions,
    res: *VacuityResult,
) !void {
    assert(inv_name.len > 0);
    assert(probe_cfg.len > 0);
    if (obl.kind == .tautology) {
        try res.invariants.append(gpa, .{
            .name = try gpa.dupe(u8, inv_name),
            .status = .tautological,
            .file = try gpa.dupe(u8, obl.file),
            .line = obl.line,
            .col = obl.col,
            .clause = try gpa.dupe(u8, obl.clause),
            .detail = try gpa.dupe(u8, "Invariant clause is syntactically tautological."),
        });
        return;
    }
    const pred = obl.probe_pred orelse return;
    const def_line = try std.mem.concat(gpa, u8, &.{ "__ttla_vac__ == ~(", pred, ")" });
    defer gpa.free(def_line);
    const mod_root = try mutate.inject_def_before_end(gpa, spec.sources.items[0].bytes, def_line);
    defer gpa.free(mod_root);
    const combined = try spec.build_combined(gpa, 0, mod_root);
    defer gpa.free(combined);
    var probe = pipeline.check_buffers(gpa, io, combined, probe_cfg, check_opts);
    defer probe.deinit(gpa);
    const st: InvCheckStatus = switch (probe.status) {
        .invariant => .non_vacuous,
        .ok => if (obl.kind == .quant_domain) .vacuous_quantifier else .vacuous_antecedent,
        else => .check_error,
    };
    const detail: ?[]u8 = switch (st) {
        .non_vacuous => null,
        .vacuous_antecedent => try std.fmt.allocPrint(
            gpa,
            "Antecedent is never true across all {d} distinct reachable states.",
            .{probe.distinct},
        ),
        .vacuous_quantifier => try std.fmt.allocPrint(
            gpa,
            "Universal quantifier domain is always empty across all {d} distinct reachable states.",
            .{probe.distinct},
        ),
        .check_error => try mutate.compact_snippet(gpa, probe.message orelse probe.status.label()),
        .tautological, .inconclusive => unreachable,
    };
    errdefer if (detail) |d| gpa.free(d);
    try res.invariants.append(gpa, .{
        .name = try gpa.dupe(u8, inv_name),
        .status = st,
        .file = try gpa.dupe(u8, obl.file),
        .line = obl.line,
        .col = obl.col,
        .clause = try gpa.dupe(u8, obl.clause),
        .detail = detail,
        .witness_depth = if (st == .non_vacuous) probe.depth else 0,
    });
}

// ==================================================================== Next action coverage checks

const build_non_stutter_expr = vi.build_non_stutter_expr;

fn check_actions_coverage(
    gpa: Allocator,
    io: std.Io,
    spec: *const mutate.LoadedSpec,
    roles: *const mutate.SpecRoles,
    check_opts: types.CheckOptions,
    res: *VacuityResult,
) !void {
    assert(!res.dead_init);
    assert(spec.sources.items.len >= 1);
    if (roles.next_disjuncts.items.len == 0) return;
    const non_stutter = (try build_non_stutter_expr(gpa, spec)) orelse return;
    defer gpa.free(non_stutter);
    const state_cfg = try mutate.rewrite_cfg_for_probe(gpa, spec.cfg_text, null, false);
    defer gpa.free(state_cfg);
    const base_buf = try spec.build_combined(gpa, 0, spec.sources.items[0].bytes);
    defer gpa.free(base_buf);
    var full = pipeline.check_buffers(gpa, io, base_buf, state_cfg, check_opts);
    defer full.deinit(gpa);
    if (full.status != .ok) {
        try append_action_error(
            gpa,
            spec,
            res,
            "Next",
            0,
            0,
            full.message orelse full.status.label(),
        );
        return;
    }
    for (roles.next_disjuncts.items) |nid| {
        try check_one_action(
            gpa,
            io,
            spec,
            nid,
            non_stutter,
            state_cfg,
            full.distinct,
            full.generated,
            check_opts,
            res,
        );
    }
}

const ActionSpan = struct { mod_idx: u32, span: mutate.ByteSpan };

fn resolve_action_span(
    gpa: Allocator,
    spec: *const mutate.LoadedSpec,
    res: *VacuityResult,
    loc: ast.SrcLoc,
) !?ActionSpan {
    assert(spec.sources.items.len >= 1);
    assert(spec.sources.items.len == spec.indices.items.len);
    const mod_idx = spec.module_index_for_loc(loc) orelse {
        try append_action_error(
            gpa,
            spec,
            res,
            "Next",
            loc.line_start,
            loc.col_start,
            "Action source module could not be resolved.",
        );
        return null;
    };
    const span = spec.indices.items[mod_idx].span_of(loc) orelse {
        try append_action_error(
            gpa,
            spec,
            res,
            "Next",
            loc.line_start,
            loc.col_start,
            "Action source span could not be resolved.",
        );
        return null;
    };
    return .{ .mod_idx = mod_idx, .span = span };
}

fn check_one_action(
    gpa: Allocator,
    io: std.Io,
    spec: *const mutate.LoadedSpec,
    nid: NodeId,
    non_stutter: []const u8,
    state_cfg: []const u8,
    base_distinct: u64,
    base_generated: u64,
    check_opts: types.CheckOptions,
    res: *VacuityResult,
) !void {
    assert(nid < spec.store.nodes.items.len);
    assert(non_stutter.len > 0);
    const loc = spec.store.loc_of(nid);
    const loc_span = (try resolve_action_span(gpa, spec, res, loc)) orelse return;
    const mod_idx = loc_span.mod_idx;
    const span = loc_span.span;
    const orig = spec.sources.items[mod_idx].bytes;
    const raw = orig[span.start..span.end];
    const dis_mod = try mutate.splice_source(gpa, orig, span.start, span.end, "FALSE");
    defer gpa.free(dis_mod);
    const dis_buf = try spec.build_combined(gpa, mod_idx, dis_mod);
    defer gpa.free(dis_buf);
    var dis = pipeline.check_buffers(gpa, io, dis_buf, state_cfg, check_opts);
    defer dis.deinit(gpa);
    var status: ActionCheckStatus = .exercised;
    var detail: ?[]u8 = null;
    errdefer if (detail) |d| gpa.free(d);
    if (dis.status != .ok) {
        status = .check_error;
        detail = try mutate.compact_snippet(gpa, dis.message orelse dis.status.label());
    } else if (dis.distinct < base_distinct) {
        status = .exercised;
    } else if (dis.generated == base_generated) {
        status = .dead_never_enabled;
        detail = try gpa.dupe(u8, "Disabling this disjunct leaves reachable states unchanged.");
    } else {
        const probe = try check_action_non_stutter(
            gpa,
            io,
            spec,
            mod_idx,
            span,
            loc,
            raw,
            non_stutter,
            state_cfg,
            dis.generated,
            check_opts,
        );
        status = probe.status;
        detail = probe.detail;
    }
    const snip = try mutate.compact_snippet(gpa, raw);
    errdefer gpa.free(snip);
    const fname = try gpa.dupe(u8, spec.sources.items[mod_idx].name);
    errdefer gpa.free(fname);
    try res.actions.append(gpa, .{
        .snippet = snip,
        .status = status,
        .file = fname,
        .line = loc.line_start,
        .col = loc.col_start,
        .disabled_distinct = dis.distinct,
        .disabled_generated = dis.generated,
        .detail = detail,
    });
}

fn append_action_error(
    gpa: Allocator,
    spec: *const mutate.LoadedSpec,
    res: *VacuityResult,
    snippet: []const u8,
    line: u32,
    col: u32,
    msg: []const u8,
) !void {
    assert(snippet.len > 0);
    assert(msg.len > 0);
    const snip = try mutate.compact_snippet(gpa, snippet);
    errdefer gpa.free(snip);
    const fname = try gpa.dupe(u8, spec.sources.items[0].name);
    errdefer gpa.free(fname);
    const detail = try mutate.compact_snippet(gpa, msg);
    errdefer gpa.free(detail);
    try res.actions.append(gpa, .{
        .snippet = snip,
        .status = .check_error,
        .file = fname,
        .line = line,
        .col = col,
        .detail = detail,
    });
}

const NonStutterProbe = struct {
    status: ActionCheckStatus,
    detail: ?[]u8 = null,
};

pub fn check_action_non_stutter(
    gpa: Allocator,
    io: std.Io,
    spec: *const mutate.LoadedSpec,
    mod_idx: u32,
    span: mutate.ByteSpan,
    loc: ast.SrcLoc,
    raw: []const u8,
    non_stutter: []const u8,
    state_cfg: []const u8,
    dis_generated: u64,
    check_opts: types.CheckOptions,
) !NonStutterProbe {
    assert(mod_idx < spec.sources.items.len);
    assert(non_stutter.len > 0);
    const suffix = try std.mem.concat(gpa, u8, &.{ ") /\\ ", non_stutter });
    defer gpa.free(suffix);
    const wrapped = try mutate.wrap_expr_preserving_cols(gpa, "(", raw, suffix, loc);
    defer gpa.free(wrapped);
    const orig = spec.sources.items[mod_idx].bytes;
    const ns_mod = try mutate.splice_source(gpa, orig, span.start, span.end, wrapped);
    defer gpa.free(ns_mod);
    const ns_buf = try spec.build_combined(gpa, mod_idx, ns_mod);
    defer gpa.free(ns_buf);
    var ns = pipeline.check_buffers(gpa, io, ns_buf, state_cfg, check_opts);
    defer ns.deinit(gpa);
    if (ns.status != .ok) {
        return .{
            .status = .check_error,
            .detail = try mutate.compact_snippet(gpa, ns.message orelse ns.status.label()),
        };
    }
    if (ns.generated > dis_generated) return .{ .status = .exercised };
    return .{
        .status = .dead_stutter_only,
        .detail = try gpa.dupe(u8, "Action never produces a non-stuttering successor state."),
    };
}

// ==================================================================== observation witness checks

fn check_observations(
    gpa: Allocator,
    io: std.Io,
    spec: *const mutate.LoadedSpec,
    observations: []const []const u8,
    check_opts: types.CheckOptions,
    res: *VacuityResult,
) !void {
    assert(observations.len <= observations_cap);
    assert(spec.sources.items.len >= 1);
    if (observations.len == 0) return;
    const obs_cfg = try mutate.rewrite_cfg_for_probe(gpa, spec.cfg_text, "__ttla_obs__", false);
    defer gpa.free(obs_cfg);
    for (observations) |pred| {
        if (res.dead_init) {
            try res.observations.append(gpa, .{
                .predicate = try gpa.dupe(u8, pred),
                .status = .unreachable_pred,
                .detail = try gpa.dupe(u8, "Unreachable: Init produces 0 initial states."),
            });
            continue;
        }
        try check_one_observation(gpa, io, spec, pred, obs_cfg, check_opts, res);
    }
}

fn check_one_observation(
    gpa: Allocator,
    io: std.Io,
    spec: *const mutate.LoadedSpec,
    pred: []const u8,
    obs_cfg: []const u8,
    check_opts: types.CheckOptions,
    res: *VacuityResult,
) !void {
    assert(pred.len > 0);
    assert(obs_cfg.len > 0);
    const def_line = try std.mem.concat(gpa, u8, &.{ "__ttla_obs__ == ~(", pred, ")" });
    defer gpa.free(def_line);
    const mod_root = try mutate.inject_def_before_end(gpa, spec.sources.items[0].bytes, def_line);
    defer gpa.free(mod_root);
    const combined = try spec.build_combined(gpa, 0, mod_root);
    defer gpa.free(combined);
    var probe = pipeline.check_buffers(gpa, io, combined, obs_cfg, check_opts);
    defer probe.deinit(gpa);
    const pred_copy = try gpa.dupe(u8, pred);
    errdefer gpa.free(pred_copy);
    if (probe.status == .invariant) {
        const trace = if (probe.trace_text) |t| try gpa.dupe(u8, t) else null;
        errdefer if (trace) |t| gpa.free(t);
        try res.observations.append(gpa, .{
            .predicate = pred_copy,
            .status = .reached,
            .witness_depth = probe.depth,
            .states_explored = probe.distinct,
            .witness_trace = trace,
        });
    } else if (probe.status == .ok) {
        const msg = try std.fmt.allocPrint(
            gpa,
            "Observation predicate '{s}' is unreachable across all {d} distinct reachable states.",
            .{ pred, probe.distinct },
        );
        errdefer gpa.free(msg);
        try res.observations.append(gpa, .{
            .predicate = pred_copy,
            .status = .unreachable_pred,
            .states_explored = probe.distinct,
            .detail = msg,
        });
    } else {
        const msg = try std.fmt.allocPrint(
            gpa,
            "Observation predicate '{s}' failed ({s}): {s}",
            .{ pred, probe.status.label(), probe.message orelse "evaluation error" },
        );
        errdefer gpa.free(msg);
        try res.observations.append(gpa, .{
            .predicate = pred_copy,
            .status = .check_error,
            .detail = msg,
        });
    }
}

// ==================================================================== formatting

pub fn write_text(w: *std.Io.Writer, res: *const VacuityResult) std.Io.Writer.Error!void {
    return vi.write_text(w, res);
}

pub fn write_json(w: *std.Io.Writer, res: *const VacuityResult) std.Io.Writer.Error!void {
    return vi.write_json(w, res);
}

// ==================================================================== CLI drivers

const quality_usage =
    \\Usage: ttla quality [options] SPEC[.tla]
    \\
    \\Check specification vacuity, dead Next actions, and reachability observations.
    \\
    \\  -config FILE          configuration file (default: SPEC.cfg)
    \\  --observation OP      verify state predicate OP is reachable (repeatable)
    \\  --no-vacuity          skip vacuity/dead-action checks (run observations only)
    \\  --workers W           worker threads (or -workers N|auto, default: 1)
    \\  -deadlock             disable deadlock checking
    \\  -DTLA-Library=DIRS    additional EXTENDS/INSTANCE module search directories
    \\  -json, --json         emit structured JSON report
    \\  --help, -help, -h     show this help
    \\
;

/// Entry point invoked from `main.zig` when `--vacuity` or `--observation` flags are passed.
pub fn run_flag_cli(
    gpa: Allocator,
    io: std.Io,
    spec_path: []const u8,
    config_path: []const u8,
    opts: VacuityOptions,
    w: *std.Io.Writer,
) !u8 {
    assert(spec_path.len > 0);
    assert(config_path.len > 0);
    var res = try run_file(gpa, io, spec_path, config_path, opts);
    defer res.deinit(gpa);
    return trf.write_report(w, opts.json_output, &res, @This());
}

const QualityCli = struct {
    base: trf.CliBase = .{},
    config: ?[]const u8 = null,
    opts: VacuityOptions = .{},
    obs_list: std.ArrayList([]const u8) = .empty,

    pub fn deinit(self: *QualityCli, gpa: Allocator) void {
        assert(self.obs_list.items.len <= observations_cap);
        self.obs_list.deinit(gpa);
        self.base.deinit(gpa);
    }

    pub fn parse_flag(self: *QualityCli, arg: []const u8) bool {
        assert(self.opts.workers >= 1);
        assert(self.obs_list.items.len <= observations_cap);
        if (std.mem.eql(u8, arg, "-deadlock")) {
            self.opts.check_deadlock = false;
        } else if (std.mem.eql(u8, arg, "--no-vacuity")) {
            self.opts.check_vacuity = false;
        } else if (std.mem.eql(u8, arg, "--vacuity") or std.mem.eql(u8, arg, "-vacuity")) {
            self.opts.check_vacuity = true;
        } else {
            return false;
        }
        return true;
    }

    pub fn parse_valued(
        self: *QualityCli,
        gpa: Allocator,
        cpu_count: u32,
        arg: []const u8,
        val: []const u8,
        w: *std.Io.Writer,
    ) !bool {
        assert(arg.len > 0);
        assert(arg[0] == '-');
        assert(cpu_count >= 1);
        if (trf.parse_config_flag(arg, val, &self.config)) |ok| return ok;
        if (std.mem.eql(u8, arg, "--observation") or std.mem.eql(u8, arg, "-observation")) {
            if (val.len == 0 or self.obs_list.items.len >= observations_cap) {
                try w.writeAll("Error: invalid or too many --observation predicates.\n");
                return false;
            }
            try self.obs_list.append(gpa, val);
        } else {
            try w.print("Error: unsupported quality option {s}\n", .{arg});
            return false;
        }
        return true;
    }
};

fn exec_quality_cli(cli: *QualityCli, gpa: Allocator, io: std.Io, w: *std.Io.Writer) !u8 {
    assert(cli.base.positional != null);
    assert(cli.opts.workers >= 1);
    cli.opts.observations = cli.obs_list.items;
    cli.opts.library_dirs = cli.base.lib_dirs.items;
    var paths = try mutate.resolve_spec_paths(gpa, cli.base.positional.?, cli.config);
    defer paths.deinit(gpa);
    return run_flag_cli(gpa, io, paths.spec_path, paths.config_path, cli.opts, w);
}

pub fn run_quality_cli(
    gpa: Allocator,
    io: std.Io,
    cpu_count: u32,
    env_libs: []const []const u8,
    argv: []const []const u8,
    w: *std.Io.Writer,
) !u8 {
    const text: trf.CliText = .{
        .usage = quality_usage,
        .missing = "Error: quality requires a SPEC[.tla] argument.\n",
    };
    return trf.run_tool_cli(
        QualityCli,
        gpa,
        io,
        cpu_count,
        env_libs,
        argv,
        w,
        text,
        exec_quality_cli,
    );
}

// ==================================================================== tests

test {
    _ = @import("vacuity_tests.zig");
}
