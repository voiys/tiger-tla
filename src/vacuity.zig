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
const builtin = @import("builtin");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const lexer = @import("lexer.zig");
const mutate = @import("mutate.zig");
const pipeline = @import("pipeline.zig");
const types = @import("types.zig");

const Allocator = std.mem.Allocator;
const NodeId = ast.NodeId;
const StrId = ast.StrId;
const invalid_id = ast.invalid_id;

pub const exit_usage: u8 = 1;
pub const exit_gate_failed: u8 = mutate.exit_gate_failed;
pub const observations_cap: usize = 64;
const obligations_per_inv_max: usize = 32;
const inv_walk_steps_max: u32 = 8192;
const workers_max: u32 = 1024;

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
        assert(@intFromEnum(self) <= @intFromEnum(VacuityStatus.spec_error));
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
        assert(@intFromEnum(self) <= @intFromEnum(InvCheckStatus.check_error));
        assert(@sizeOf(InvCheckStatus) == 1);
        return self != .non_vacuous;
    }

    pub fn label(self: InvCheckStatus) []const u8 {
        const s = @tagName(self);
        assert(s.len > 0);
        assert(@intFromEnum(self) <= @intFromEnum(InvCheckStatus.check_error));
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
        assert(@intFromEnum(self.status) <= @intFromEnum(InvCheckStatus.check_error));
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
        assert(@intFromEnum(self) <= @intFromEnum(ActionCheckStatus.check_error));
        assert(@sizeOf(ActionCheckStatus) == 1);
        return self != .exercised;
    }

    pub fn label(self: ActionCheckStatus) []const u8 {
        const s = @tagName(self);
        assert(s.len > 0);
        assert(@intFromEnum(self) <= @intFromEnum(ActionCheckStatus.check_error));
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
        assert(@intFromEnum(self.status) <= @intFromEnum(ActionCheckStatus.check_error));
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
        assert(@intFromEnum(self) <= @intFromEnum(ObsCheckStatus.check_error));
        assert(@sizeOf(ObsCheckStatus) == 1);
        return self != .reached;
    }

    pub fn label(self: ObsCheckStatus) []const u8 {
        assert(@intFromEnum(self) <= @intFromEnum(ObsCheckStatus.check_error));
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
        assert(@intFromEnum(self.status) <= @intFromEnum(ObsCheckStatus.check_error));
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
        assert(@intFromEnum(self.status) <= @intFromEnum(VacuityStatus.spec_error));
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

fn elapsed_ms_since(io: std.Io, start: std.Io.Timestamp) u64 {
    if (comptime builtin.os.tag == .freestanding) return 0;
    const ms = start.durationTo(std.Io.Timestamp.now(io, .awake)).toMilliseconds();
    assert(ms < 1 << 50);
    assert(start.nanoseconds >= 0);
    return @intCast(@max(ms, 0));
}

pub fn run_buffers(
    gpa: Allocator,
    io: std.Io,
    tla_src: []const u8,
    cfg_src: []const u8,
    opts: VacuityOptions,
) !VacuityResult {
    assert(tla_src.len > 0);
    assert(opts.workers >= 1);
    const start = std.Io.Timestamp.now(io, .awake);
    const spec = mutate.LoadedSpec.load_buffers(gpa, io, tla_src, cfg_src) catch |err| {
        return make_spec_error(gpa, err, elapsed_ms_since(io, start));
    };
    defer spec.destroy(gpa);
    return run_loaded(gpa, io, spec, opts, start);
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
    const start = std.Io.Timestamp.now(io, .awake);
    const spec = mutate.LoadedSpec.load_file(
        gpa,
        io,
        spec_path,
        cfg_path_opt,
        opts.library_dirs,
    ) catch |err| {
        return make_spec_error(gpa, err, elapsed_ms_since(io, start));
    };
    defer spec.destroy(gpa);
    return run_loaded(gpa, io, spec, opts, start);
}

fn make_spec_error(gpa: Allocator, err: anyerror, elapsed: u64) !VacuityResult {
    assert(elapsed < 1 << 50);
    const msg = try std.fmt.allocPrint(
        gpa,
        "Failed to load specification: {s}",
        .{@errorName(err)},
    );
    assert(msg.len > 0);
    return .{ .status = .spec_error, .message = msg, .elapsed_ms = elapsed };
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
    const check_opts: types.CheckOptions = .{
        .workers = opts.workers,
        .check_deadlock = opts.check_deadlock,
        .quiet = true,
        .no_warning = true,
    };
    var base = pipeline.check_buffers(gpa, io, base_buf, spec.cfg_text, check_opts);
    defer base.deinit(gpa);
    res.baseline_status = base.status;
    res.baseline_exit_code = base.exit_code();
    res.baseline_distinct = base.distinct;
    res.baseline_generated = base.generated;
    res.baseline_init_distinct = base.init_distinct;
    if (base.status != .ok) {
        res.status = .baseline_failed;
        res.message = try std.fmt.allocPrint(
            gpa,
            "Baseline specification failed ({s}): {s}",
            .{
                base.status.label(),
                base.violated_name orelse (base.message orelse "check failed"),
            },
        );
        res.elapsed_ms = elapsed_ms_since(io, start);
        return res;
    }
    var roles = try mutate.SpecRoles.analyze(gpa, spec);
    defer roles.deinit(gpa);
    const has_model = roles.mod_vars.count() > 0 or
        spec.cfg.init_name != invalid_id or spec.cfg.spec_name != invalid_id;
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

fn classify_vacuity_status(res: *const VacuityResult) VacuityStatus {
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

const ObligationKind = enum(u8) {
    tautology,
    antecedent,
    quant_domain,
};

const InvObligation = struct {
    kind: ObligationKind,
    file: []u8,
    line: u32,
    col: u32,
    clause: []u8,
    probe_pred: ?[]u8,

    fn deinit(self: *InvObligation, gpa: Allocator) void {
        assert(self.clause.len > 0);
        assert(@intFromEnum(self.kind) <= @intFromEnum(ObligationKind.quant_domain));
        gpa.free(self.file);
        gpa.free(self.clause);
        if (self.probe_pred) |p| gpa.free(p);
    }
};

const InvFrame = union(enum) {
    visit: struct { node: NodeId, depth: u8 },
    pop_quant: void,
};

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
        if (def.body == invalid_id) {
            try append_inv_error(gpa, spec, res, inv_name, "Invariant definition has no body.");
            continue;
        }
        var obls: std.ArrayList(InvObligation) = .empty;
        defer {
            for (obls.items) |*o| o.deinit(gpa);
            obls.deinit(gpa);
        }
        try collect_inv_obligations(gpa, spec, def.body, &obls);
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

fn loc_file_name(spec: *const mutate.LoadedSpec, loc: ast.SrcLoc) []const u8 {
    assert(spec.sources.items.len >= 1);
    assert(spec.root < spec.store.modules.items.len);
    if (loc.module_name != invalid_id) return spec.strings.get(loc.module_name);
    return spec.sources.items[0].name;
}

fn collect_inv_obligations(
    gpa: Allocator,
    spec: *const mutate.LoadedSpec,
    root: NodeId,
    out: *std.ArrayList(InvObligation),
) !void {
    assert(root < spec.store.nodes.items.len);
    assert(out.items.len == 0);
    var stack: std.ArrayList(InvFrame) = .empty;
    defer stack.deinit(gpa);
    var quants: std.ArrayList([]const u8) = .empty;
    defer quants.deinit(gpa);
    var seen_defs: std.AutoHashMapUnmanaged(ast.DefId, void) = .empty;
    defer seen_defs.deinit(gpa);
    try stack.append(gpa, .{ .visit = .{ .node = root, .depth = 0 } });
    var steps: u32 = 0;
    while (stack.pop()) |frame| {
        if (steps >= inv_walk_steps_max or out.items.len >= obligations_per_inv_max) break;
        steps += 1;
        switch (frame) {
            .pop_quant => {
                assert(quants.items.len > 0);
                _ = quants.pop();
            },
            .visit => |v| try visit_inv_node(
                gpa,
                spec,
                v.node,
                v.depth,
                &stack,
                &quants,
                &seen_defs,
                out,
            ),
        }
    }
}

fn visit_inv_node(
    gpa: Allocator,
    spec: *const mutate.LoadedSpec,
    nid: NodeId,
    depth: u8,
    stack: *std.ArrayList(InvFrame),
    quants: *std.ArrayList([]const u8),
    seen_defs: *std.AutoHashMapUnmanaged(ast.DefId, void),
    out: *std.ArrayList(InvObligation),
) !void {
    assert(nid < spec.store.nodes.items.len);
    assert(depth <= 8);
    if (is_syntactic_tautology(spec, nid)) {
        try push_tautology_obl(gpa, spec, nid, out);
        return;
    }
    switch (spec.store.node(nid)) {
        .op => |op| switch (op.kind) {
            .and_op, .conj_list => {
                const args = ast.AstStore.get_slice(NodeId, &spec.store.node_ids, op.args);
                var i: usize = args.len;
                while (i > 0) {
                    i -= 1;
                    try stack.append(gpa, .{ .visit = .{ .node = args[i], .depth = depth } });
                }
            },
            .imp => try push_imp_obligation(gpa, spec, nid, op.args, quants.items, out),
            else => {},
        },
        .quant => |q| if (q.is_forall) {
            try visit_forall_inv(gpa, spec, nid, q.body, depth, stack, quants, out);
        },
        .ident => |id| {
            if (depth >= 4 or id.module_alias != invalid_id) return;
            const did = spec.find_def_by_name(id.name) orelse return;
            const d = spec.store.defs.items[did];
            if (d.params.len != 0 or d.body == invalid_id or seen_defs.contains(did)) return;
            try seen_defs.put(gpa, did, {});
            try stack.append(gpa, .{ .visit = .{ .node = d.body, .depth = depth + 1 } });
        },
        else => {},
    }
}

fn visit_forall_inv(
    gpa: Allocator,
    spec: *const mutate.LoadedSpec,
    quant_nid: NodeId,
    body_nid: NodeId,
    depth: u8,
    stack: *std.ArrayList(InvFrame),
    quants: *std.ArrayList([]const u8),
    out: *std.ArrayList(InvObligation),
) !void {
    assert(quant_nid < spec.store.nodes.items.len);
    assert(body_nid < spec.store.nodes.items.len);
    const header = extract_quant_header(spec, quant_nid, body_nid) orelse return;
    try quants.append(gpa, header);
    const body = spec.store.node(body_nid);
    const has_deeper = body == .quant or (body == .op and
        (body.op.kind == .imp or body.op.kind == .and_op or body.op.kind == .conj_list));
    if (!has_deeper) {
        const probe = try build_existential_probe(gpa, quants.items, "TRUE");
        errdefer gpa.free(probe);
        const loc = spec.store.loc_of(quant_nid);
        try out.append(gpa, .{
            .kind = .quant_domain,
            .file = try gpa.dupe(u8, loc_file_name(spec, loc)),
            .line = loc.line_start,
            .col = loc.col_start,
            .clause = try mutate.compact_snippet(gpa, header),
            .probe_pred = probe,
        });
        _ = quants.pop();
        return;
    }
    try stack.append(gpa, .pop_quant);
    try stack.append(gpa, .{ .visit = .{ .node = body_nid, .depth = depth } });
}

fn push_tautology_obl(
    gpa: Allocator,
    spec: *const mutate.LoadedSpec,
    nid: NodeId,
    out: *std.ArrayList(InvObligation),
) !void {
    assert(nid < spec.store.nodes.items.len);
    assert(spec.sources.items.len >= 1);
    const loc = spec.store.loc_of(nid);
    const raw = slice_node_text(spec, nid) orelse "TRUE";
    const fname = try gpa.dupe(u8, loc_file_name(spec, loc));
    errdefer gpa.free(fname);
    const clause = try mutate.compact_snippet(gpa, raw);
    errdefer gpa.free(clause);
    try out.append(gpa, .{
        .kind = .tautology,
        .file = fname,
        .line = loc.line_start,
        .col = loc.col_start,
        .clause = clause,
        .probe_pred = null,
    });
}

fn push_imp_obligation(
    gpa: Allocator,
    spec: *const mutate.LoadedSpec,
    imp_nid: NodeId,
    args_range: ast.RangeSlice,
    quants: []const []const u8,
    out: *std.ArrayList(InvObligation),
) !void {
    assert(imp_nid < spec.store.nodes.items.len);
    assert(spec.sources.items.len >= 1);
    const args = ast.AstStore.get_slice(NodeId, &spec.store.node_ids, args_range);
    if (args.len != 2) return;
    const ant = args[0];
    const con = args[1];
    if (is_bool_lit(spec, ant, false) or is_bool_lit(spec, con, true)) {
        try push_tautology_obl(gpa, spec, imp_nid, out);
        return;
    }
    const raw_ant = slice_node_text(spec, ant) orelse return;
    const ant_loc = spec.store.loc_of(ant);
    const wrapped = try mutate.wrap_expr_preserving_cols(gpa, "(", raw_ant, ")", ant_loc);
    defer gpa.free(wrapped);
    const probe = try build_existential_probe(gpa, quants, wrapped);
    errdefer gpa.free(probe);
    const fname = try gpa.dupe(u8, loc_file_name(spec, ant_loc));
    errdefer gpa.free(fname);
    const clause = try mutate.compact_snippet(gpa, raw_ant);
    errdefer gpa.free(clause);
    try out.append(gpa, .{
        .kind = .antecedent,
        .file = fname,
        .line = ant_loc.line_start,
        .col = ant_loc.col_start,
        .clause = clause,
        .probe_pred = probe,
    });
}

fn build_existential_probe(
    gpa: Allocator,
    quants: []const []const u8,
    body_expr: []const u8,
) ![]u8 {
    assert(body_expr.len > 0);
    assert(quants.len <= 64);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    for (quants) |hdr| {
        try out.appendSlice(gpa, "\\E ");
        try out.appendSlice(gpa, hdr);
        try out.appendSlice(gpa, " : (");
    }
    try out.appendSlice(gpa, body_expr);
    try out.appendNTimes(gpa, ')', quants.len);
    return out.toOwnedSlice(gpa);
}

fn extract_quant_header(
    spec: *const mutate.LoadedSpec,
    quant_nid: NodeId,
    body_nid: NodeId,
) ?[]const u8 {
    assert(quant_nid < spec.store.nodes.items.len);
    assert(body_nid < spec.store.nodes.items.len);
    const q_loc = spec.store.loc_of(quant_nid);
    const b_loc = spec.store.loc_of(body_nid);
    const mod_idx = spec.module_index_for_loc(q_loc) orelse return null;
    const idx = &spec.indices.items[mod_idx];
    const q_start = idx.byte_start(q_loc.line_start, q_loc.col_start) orelse return null;
    const b_start = idx.byte_start(b_loc.line_start, b_loc.col_start) orelse return null;
    if (q_start >= b_start) return null;
    var hdr_start: ?u32 = null;
    var colon_pos: ?u32 = null;
    var depth: u32 = 0;
    for (spec.token_lists.items[mod_idx]) |tok| {
        if (tok.kind == .eof) break;
        const ts = idx.byte_start(tok.line, tok.col) orelse continue;
        if (ts < q_start) continue;
        if (ts >= b_start) break;
        if (hdr_start == null) {
            if (tok.is("\\A")) hdr_start = idx.byte_end(tok.line, tok.col_end);
            continue;
        }
        if (tok.is("(") or tok.is("[") or tok.is("{") or tok.is("<<")) {
            depth += 1;
        } else if (depth > 0 and (tok.is(")") or tok.is("]") or tok.is("}") or tok.is(">>"))) {
            depth -= 1;
        } else if (depth == 0 and tok.is(":")) {
            colon_pos = ts;
            break;
        }
    }
    const s = hdr_start orelse return null;
    const e = colon_pos orelse return null;
    if (s >= e) return null;
    return std.mem.trim(u8, spec.sources.items[mod_idx].bytes[s..e], " \t\r\n");
}

fn slice_node_text(spec: *const mutate.LoadedSpec, nid: NodeId) ?[]const u8 {
    assert(nid < spec.store.nodes.items.len);
    assert(spec.sources.items.len >= 1);
    const loc = spec.store.loc_of(nid);
    const mod_idx = spec.module_index_for_loc(loc) orelse return null;
    const span = spec.indices.items[mod_idx].span_of(loc) orelse return null;
    return spec.sources.items[mod_idx].bytes[span.start..span.end];
}

fn is_bool_lit(spec: *const mutate.LoadedSpec, nid: NodeId, val: bool) bool {
    assert(nid < spec.store.nodes.items.len);
    assert(spec.store.nodes.items.len == spec.store.locs.items.len);
    return switch (spec.store.node(nid)) {
        .bool_lit => |b| b == val,
        else => false,
    };
}

fn is_syntactic_tautology(spec: *const mutate.LoadedSpec, nid: NodeId) bool {
    assert(nid < spec.store.nodes.items.len);
    assert(spec.sources.items.len >= 1);
    switch (spec.store.node(nid)) {
        .bool_lit => |b| return b,
        .op => |op| {
            const args = ast.AstStore.get_slice(NodeId, &spec.store.node_ids, op.args);
            if (op.kind == .not_op and args.len == 1) return is_bool_lit(spec, args[0], false);
            if (op.kind == .or_op or op.kind == .disj_list) {
                for (args) |a| if (is_bool_lit(spec, a, true)) return true;
                if (args.len == 2 and is_complementary_pair(spec, args[0], args[1])) return true;
            }
            if ((op.kind == .eq or op.kind == .le or op.kind == .ge or op.kind == .imp or
                op.kind == .eqv) and args.len == 2)
            {
                if (op.kind == .imp and
                    (is_bool_lit(spec, args[0], false) or is_bool_lit(spec, args[1], true)))
                {
                    return true;
                }
                const l = slice_node_text(spec, args[0]) orelse return false;
                const r = slice_node_text(spec, args[1]) orelse return false;
                return std.mem.eql(u8, std.mem.trim(u8, l, " \t"), std.mem.trim(u8, r, " \t"));
            }
            return false;
        },
        else => return false,
    }
}

fn is_complementary_pair(spec: *const mutate.LoadedSpec, a: NodeId, b: NodeId) bool {
    assert(a < spec.store.nodes.items.len);
    assert(b < spec.store.nodes.items.len);
    const ea = spec.store.node(a);
    const eb = spec.store.node(b);
    if (ea == .op and ea.op.kind == .not_op) {
        const inner = ast.AstStore.get_slice(NodeId, &spec.store.node_ids, ea.op.args);
        if (inner.len == 1) {
            const t1 = slice_node_text(spec, inner[0]) orelse return false;
            const t2 = slice_node_text(spec, b) orelse return false;
            return std.mem.eql(u8, std.mem.trim(u8, t1, " \t"), std.mem.trim(u8, t2, " \t"));
        }
    }
    if (eb == .op and eb.op.kind == .not_op) {
        const inner = ast.AstStore.get_slice(NodeId, &spec.store.node_ids, eb.op.args);
        if (inner.len == 1) {
            const t1 = slice_node_text(spec, inner[0]) orelse return false;
            const t2 = slice_node_text(spec, a) orelse return false;
            return std.mem.eql(u8, std.mem.trim(u8, t1, " \t"), std.mem.trim(u8, t2, " \t"));
        }
    }
    return false;
}

fn run_inv_obligation(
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

fn build_non_stutter_expr(gpa: Allocator, spec: *const mutate.LoadedSpec) !?[]u8 {
    assert(spec.root < spec.store.modules.items.len);
    assert(spec.sources.items.len >= 1);
    const root_mod = spec.store.modules.items[spec.root];
    const vars = ast.AstStore.get_slice(StrId, &spec.store.str_ids, root_mod.variables);
    if (vars.len == 0) return null;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.append(gpa, '(');
    for (vars, 0..) |vid, i| {
        if (i > 0) try out.appendSlice(gpa, " \\/ ");
        const vname = spec.strings.get(vid);
        try out.appendSlice(gpa, vname);
        try out.appendSlice(gpa, "' /= ");
        try out.appendSlice(gpa, vname);
    }
    try out.append(gpa, ')');
    return try out.toOwnedSlice(gpa);
}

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

fn check_action_non_stutter(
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
    assert(res.elapsed_ms < 1 << 50);
    assert(res.observations.items.len <= observations_cap);
    if (res.status == .baseline_failed or res.status == .spec_error) {
        try w.print("Quality check aborted ({s}): {s}\n", .{
            res.status.label(),
            res.message orelse "unknown error",
        });
        return;
    }
    try w.print(
        "Baseline OK: {d} distinct states ({d} generated, {d} initial) in {d}ms.\n",
        .{
            res.baseline_distinct,
            res.baseline_generated,
            res.baseline_init_distinct,
            res.elapsed_ms,
        },
    );
    if (res.dead_init) {
        try w.writeAll("FAIL [dead_init]: Init produces 0 reachable initial states.\n");
    }
    try write_text_invariants(w, res.invariants.items);
    try write_text_actions(w, res.actions.items);
    try write_text_observations(w, res.observations.items);
    const issues = res.issue_count();
    if (res.status == .ok and issues == 0) {
        try w.writeAll("Quality summary: PASS (0 vacuity/observation issues).\n");
    } else if (res.status == .inconclusive) {
        try w.print(
            "Quality summary: INCONCLUSIVE ({d} unverified/issue item(s)).\n",
            .{issues},
        );
    } else {
        try w.print("Quality summary: FAIL ({d} issue(s) found).\n", .{issues});
    }
}

fn write_text_invariants(
    w: *std.Io.Writer,
    invs: []const InvariantReport,
) std.Io.Writer.Error!void {
    assert(invs.len < std.math.maxInt(u32));
    assert(@sizeOf(InvariantReport) > 0);
    if (invs.len == 0) return;
    try w.writeAll("Invariants:\n");
    for (invs) |*inv| {
        const tag = if (inv.status.is_issue()) "WARN" else "OK  ";
        try w.print("  {s} {s} ({s}:{d}:{d}) [{s}]: {s}", .{
            tag, inv.name, inv.file, inv.line, inv.col, inv.status.label(), inv.clause,
        });
        if (inv.detail) |d| try w.print(" -- {s}", .{d});
        try w.writeByte('\n');
    }
}

fn write_text_actions(w: *std.Io.Writer, acts: []const ActionReport) std.Io.Writer.Error!void {
    assert(acts.len < std.math.maxInt(u32));
    assert(@sizeOf(ActionReport) > 0);
    if (acts.len == 0) return;
    try w.writeAll("Next actions:\n");
    for (acts) |*act| {
        const tag = if (act.status.is_issue()) "WARN" else "OK  ";
        try w.print("  {s} {s}:{d}:{d} [{s}]: {s}", .{
            tag, act.file, act.line, act.col, act.status.label(), act.snippet,
        });
        if (act.detail) |d| try w.print(" -- {s}", .{d});
        try w.writeByte('\n');
    }
}

fn write_text_observations(
    w: *std.Io.Writer,
    obs_list: []const ObservationReport,
) std.Io.Writer.Error!void {
    assert(obs_list.len <= observations_cap);
    assert(@sizeOf(ObservationReport) > 0);
    if (obs_list.len == 0) return;
    try w.writeAll("Observations:\n");
    for (obs_list) |*obs| {
        if (obs.status == .reached) {
            try w.print(
                "  PASS {s}: reachable witness found at depth {d} ({d} states explored)\n",
                .{ obs.predicate, obs.witness_depth, obs.states_explored },
            );
        } else {
            try w.print("  FAIL {s} [{s}]: {s}\n", .{
                obs.predicate, obs.status.label(), obs.detail orelse "unreachable",
            });
        }
    }
}

pub fn write_json(w: *std.Io.Writer, res: *const VacuityResult) std.Io.Writer.Error!void {
    assert(res.elapsed_ms < 1 << 50);
    assert(res.observations.items.len <= observations_cap);
    try w.writeAll("{\"status\":");
    try mutate.write_json_string(w, res.status.label());
    if (res.message) |m| {
        try w.writeAll(",\"message\":");
        try mutate.write_json_string(w, m);
    }
    try w.print(
        ",\"baseline\":{{\"status\":\"{s}\",\"distinct\":{d},\"generated\":{d}," ++
            "\"init_distinct\":{d}}},\"dead_init\":{s},\"issue_count\":{d},\"elapsed_ms\":{d}",
        .{
            res.baseline_status.label(),
            res.baseline_distinct,
            res.baseline_generated,
            res.baseline_init_distinct,
            if (res.dead_init) "true" else "false",
            res.issue_count(),
            res.elapsed_ms,
        },
    );
    try write_json_invariants(w, res.invariants.items);
    try write_json_actions(w, res.actions.items);
    try write_json_observations(w, res.observations.items);
    try w.writeAll("}\n");
}

fn write_json_invariants(
    w: *std.Io.Writer,
    invs: []const InvariantReport,
) std.Io.Writer.Error!void {
    assert(invs.len < std.math.maxInt(u32));
    assert(@sizeOf(InvariantReport) > 0);
    try w.writeAll(",\"invariants\":[");
    for (invs, 0..) |*inv, i| {
        if (i > 0) try w.writeByte(',');
        try w.writeAll("{\"name\":");
        try mutate.write_json_string(w, inv.name);
        try w.print(",\"status\":\"{s}\",\"file\":", .{inv.status.label()});
        try mutate.write_json_string(w, inv.file);
        try w.print(",\"line\":{d},\"col\":{d},\"clause\":", .{ inv.line, inv.col });
        try mutate.write_json_string(w, inv.clause);
        if (inv.detail) |d| {
            try w.writeAll(",\"detail\":");
            try mutate.write_json_string(w, d);
        }
        try w.print(",\"witness_depth\":{d}}}", .{inv.witness_depth});
    }
    try w.writeByte(']');
}

fn write_json_actions(w: *std.Io.Writer, acts: []const ActionReport) std.Io.Writer.Error!void {
    assert(acts.len < std.math.maxInt(u32));
    assert(@sizeOf(ActionReport) > 0);
    try w.writeAll(",\"actions\":[");
    for (acts, 0..) |*act, i| {
        if (i > 0) try w.writeByte(',');
        try w.writeAll("{\"snippet\":");
        try mutate.write_json_string(w, act.snippet);
        try w.print(",\"status\":\"{s}\",\"file\":", .{act.status.label()});
        try mutate.write_json_string(w, act.file);
        try w.print(
            ",\"line\":{d},\"col\":{d},\"disabled_distinct\":{d},\"disabled_generated\":{d}",
            .{ act.line, act.col, act.disabled_distinct, act.disabled_generated },
        );
        if (act.detail) |d| {
            try w.writeAll(",\"detail\":");
            try mutate.write_json_string(w, d);
        }
        try w.writeByte('}');
    }
    try w.writeByte(']');
}

fn write_json_observations(
    w: *std.Io.Writer,
    obs_list: []const ObservationReport,
) std.Io.Writer.Error!void {
    assert(obs_list.len <= observations_cap);
    assert(@sizeOf(ObservationReport) > 0);
    try w.writeAll(",\"observations\":[");
    for (obs_list, 0..) |*obs, i| {
        if (i > 0) try w.writeByte(',');
        try w.writeAll("{\"predicate\":");
        try mutate.write_json_string(w, obs.predicate);
        try w.print(",\"status\":\"{s}\",\"witness_depth\":{d},\"states_explored\":{d}", .{
            obs.status.label(), obs.witness_depth, obs.states_explored,
        });
        if (obs.detail) |d| {
            try w.writeAll(",\"detail\":");
            try mutate.write_json_string(w, d);
        }
        if (obs.witness_trace) |t| {
            try w.writeAll(",\"witness_trace\":");
            try mutate.write_json_string(w, t);
        }
        try w.writeByte('}');
    }
    try w.writeByte(']');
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
    if (opts.json_output) {
        try write_json(w, &res);
    } else {
        try write_text(w, &res);
    }
    return res.exit_code();
}

const QualityCli = struct {
    spec: ?[]const u8 = null,
    config: ?[]const u8 = null,
    opts: VacuityOptions = .{},
    help: bool = false,
    obs_list: std.ArrayList([]const u8) = .empty,
    lib_dirs: std.ArrayList([]const u8) = .empty,

    fn deinit(self: *QualityCli, gpa: Allocator) void {
        assert(self.obs_list.items.len <= observations_cap);
        assert(self.lib_dirs.items.len <= 256);
        self.obs_list.deinit(gpa);
        self.lib_dirs.deinit(gpa);
    }
};

pub fn run_quality_cli(
    gpa: Allocator,
    io: std.Io,
    cpu_count: u32,
    env_libs: []const []const u8,
    argv: []const []const u8,
    w: *std.Io.Writer,
) !u8 {
    assert(cpu_count >= 1);
    assert(argv.len < std.math.maxInt(u32));
    var cli: QualityCli = .{};
    defer cli.deinit(gpa);
    for (env_libs) |d| try cli.lib_dirs.append(gpa, d);
    if (!try parse_quality_args(gpa, cpu_count, argv, &cli, w)) return exit_usage;
    if (cli.help) {
        try w.writeAll(quality_usage);
        return 0;
    }
    const spec_arg = cli.spec orelse {
        try w.writeAll("Error: quality requires a SPEC[.tla] argument.\n" ++ quality_usage);
        return exit_usage;
    };
    cli.opts.observations = cli.obs_list.items;
    cli.opts.library_dirs = cli.lib_dirs.items;
    var paths = try mutate.resolve_spec_paths(gpa, spec_arg, cli.config);
    defer paths.deinit(gpa);
    return run_flag_cli(gpa, io, paths.spec_path, paths.config_path, cli.opts, w);
}

fn parse_quality_args(
    gpa: Allocator,
    cpu_count: u32,
    argv: []const []const u8,
    out: *QualityCli,
    w: *std.Io.Writer,
) !bool {
    assert(cpu_count >= 1);
    assert(out.spec == null);
    var i: usize = 0;
    while (i < argv.len) : (i += 1) {
        const arg = argv[i];
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-help") or
            std.mem.eql(u8, arg, "-h"))
        {
            out.help = true;
            return true;
        } else if (std.mem.eql(u8, arg, "-json") or std.mem.eql(u8, arg, "--json")) {
            out.opts.json_output = true;
        } else if (std.mem.eql(u8, arg, "-deadlock")) {
            out.opts.check_deadlock = false;
        } else if (std.mem.eql(u8, arg, "--no-vacuity")) {
            out.opts.check_vacuity = false;
        } else if (std.mem.eql(u8, arg, "--vacuity") or std.mem.eql(u8, arg, "-vacuity")) {
            out.opts.check_vacuity = true;
        } else if (std.mem.startsWith(u8, arg, "-DTLA-Library=")) {
            try append_libs(gpa, &out.lib_dirs, arg["-DTLA-Library=".len..]);
        } else if (arg.len > 0 and arg[0] == '-') {
            if (!try parse_quality_valued(gpa, cpu_count, argv, &i, out, w)) return false;
        } else if (out.spec == null) {
            if (arg.len == 0) return false;
            out.spec = arg;
        } else {
            try w.print("Error: unexpected extra argument {s}\n", .{arg});
            return false;
        }
    }
    return true;
}

fn parse_quality_valued(
    gpa: Allocator,
    cpu_count: u32,
    argv: []const []const u8,
    idx: *usize,
    out: *QualityCli,
    w: *std.Io.Writer,
) !bool {
    const arg = argv[idx.*];
    assert(arg.len > 0 and arg[0] == '-');
    assert(cpu_count >= 1);
    if (idx.* + 1 >= argv.len) {
        try w.print("Error: missing value for option {s}\n", .{arg});
        return false;
    }
    const val = argv[idx.* + 1];
    if (std.mem.eql(u8, arg, "-config") or std.mem.eql(u8, arg, "--config")) {
        if (val.len == 0) return false;
        out.config = val;
    } else if (std.mem.eql(u8, arg, "--observation") or std.mem.eql(u8, arg, "-observation")) {
        if (val.len == 0 or out.obs_list.items.len >= observations_cap) {
            try w.writeAll("Error: invalid or too many --observation predicates.\n");
            return false;
        }
        try out.obs_list.append(gpa, val);
    } else if (std.mem.eql(u8, arg, "--workers") or std.mem.eql(u8, arg, "-workers")) {
        if (std.mem.eql(u8, val, "auto")) {
            out.opts.workers = @min(cpu_count, workers_max);
        } else {
            const n = std.fmt.parseUnsigned(u32, val, 10) catch 0;
            if (n == 0 or n > workers_max) return false;
            out.opts.workers = n;
        }
    } else if (std.mem.eql(u8, arg, "-DTLA-Library")) {
        try append_libs(gpa, &out.lib_dirs, val);
    } else {
        try w.print("Error: unsupported quality option {s}\n", .{arg});
        return false;
    }
    idx.* += 1;
    return true;
}

fn append_libs(gpa: Allocator, list: *std.ArrayList([]const u8), raw: []const u8) !void {
    assert(list.items.len <= 256);
    assert(raw.len < std.math.maxInt(u32));
    const sep: u8 = if (comptime builtin.os.tag == .windows) ';' else ':';
    var it = std.mem.splitScalar(u8, raw, sep);
    while (it.next()) |item| {
        if (item.len > 0 and list.items.len < 256) try list.append(gpa, item);
    }
}

// ==================================================================== tests

const testing = std.testing;

test "vacuity detects dead Init (0 initial states)" {
    const gpa = testing.allocator;
    const io = testing.io;
    const tla =
        \\---- MODULE DeadInitSpec ----
        \\VARIABLE x
        \\Init == x \in {}
        \\Next == x' = x
        \\Inv == x = 0
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var res = try run_buffers(gpa, io, tla, cfg, .{ .observations = &.{"x = 0"} });
    defer res.deinit(gpa);
    try testing.expectEqual(VacuityStatus.issues_found, res.status);
    try testing.expect(res.dead_init);
    try testing.expectEqual(exit_gate_failed, res.exit_code());
    try testing.expectEqual(ObsCheckStatus.unreachable_pred, res.observations.items[0].status);
}

test "vacuity detects tautological invariant and unreachable implication antecedent" {
    const gpa = testing.allocator;
    const io = testing.io;
    const tla =
        \\---- MODULE VacInvSpec ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == (x < 2 /\ x' = x + 1) \/ (x = 2 /\ x' = 0)
        \\TautInv == TRUE
        \\VacImp == x = 99 => x = 100
        \\RealImp == x = 2 => x >= 0
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANTS TautInv VacImp RealImp\nCHECK_DEADLOCK FALSE\n";
    var res = try run_buffers(gpa, io, tla, cfg, .{});
    defer res.deinit(gpa);
    try testing.expectEqual(VacuityStatus.issues_found, res.status);
    try testing.expect(!res.dead_init);
    try testing.expectEqual(@as(usize, 3), res.invariants.items.len);
    try testing.expectEqual(InvCheckStatus.tautological, res.invariants.items[0].status);
    try testing.expectEqual(InvCheckStatus.vacuous_antecedent, res.invariants.items[1].status);
    try testing.expectEqual(InvCheckStatus.non_vacuous, res.invariants.items[2].status);
    try testing.expect(res.invariants.items[2].witness_depth >= 1);
}

test "vacuity detects universal quantifier antecedent vacuity and dead/stutter Next actions" {
    const gpa = testing.allocator;
    const io = testing.io;
    const tla =
        \\---- MODULE DeadActSpec ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Inc == x < 2 /\ x' = x + 1
        \\Reset == x = 2 /\ x' = 0
        \\NeverRuns == x = 99 /\ x' = 0
        \\StutterOnly == x = 0 /\ x' = 0
        \\Next == Inc \/ Reset \/ NeverRuns \/ StutterOnly
        \\QuantVac == \A k \in {1, 2} : x = 50 => k > 0
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT QuantVac\nCHECK_DEADLOCK FALSE\n";
    var res = try run_buffers(gpa, io, tla, cfg, .{});
    defer res.deinit(gpa);
    try testing.expectEqual(VacuityStatus.issues_found, res.status);
    try testing.expectEqual(InvCheckStatus.vacuous_antecedent, res.invariants.items[0].status);
    try testing.expectEqual(@as(usize, 4), res.actions.items.len);
    try testing.expectEqual(ActionCheckStatus.exercised, res.actions.items[0].status);
    try testing.expectEqual(ActionCheckStatus.exercised, res.actions.items[1].status);
    try testing.expectEqual(ActionCheckStatus.dead_never_enabled, res.actions.items[2].status);
    try testing.expectEqual(ActionCheckStatus.dead_stutter_only, res.actions.items[3].status);
}

test "observations pass on reachable predicates and fail on unreachable ones" {
    const gpa = testing.allocator;
    const io = testing.io;
    const tla =
        \\---- MODULE ObsSpec ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == (x < 3 /\ x' = x + 1) \/ (x = 3 /\ x' = 0)
        \\Inv == x >= 0 => x \in 0..3
        \\ReachedMax == x = 3
        \\Impossible == x = 5
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var ok_res = try run_buffers(gpa, io, tla, cfg, .{
        .check_vacuity = true,
        .observations = &.{"ReachedMax"},
    });
    defer ok_res.deinit(gpa);
    try testing.expectEqual(VacuityStatus.ok, ok_res.status);
    try testing.expectEqual(@as(u8, 0), ok_res.exit_code());
    try testing.expectEqual(ObsCheckStatus.reached, ok_res.observations.items[0].status);
    try testing.expect(ok_res.observations.items[0].witness_trace != null);

    var fail_res = try run_buffers(gpa, io, tla, cfg, .{
        .check_vacuity = false,
        .observations = &.{ "ReachedMax", "Impossible" },
    });
    defer fail_res.deinit(gpa);
    try testing.expectEqual(VacuityStatus.issues_found, fail_res.status);
    try testing.expectEqual(exit_gate_failed, fail_res.exit_code());
    try testing.expectEqual(ObsCheckStatus.reached, fail_res.observations.items[0].status);
    try testing.expectEqual(ObsCheckStatus.unreachable_pred, fail_res.observations.items[1].status);

    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    try write_json(&aw.writer, &fail_res);
    try testing.expect(std.mem.indexOf(u8, aw.written(), "\"unreachable\"") != null);
    aw.clearRetainingCapacity();
    try write_text(&aw.writer, &fail_res);
    try testing.expect(std.mem.indexOf(u8, aw.written(), "FAIL Impossible") != null);
}

test "vacuity flags empty universal quantifier domain and quality CLI works on files" {
    const gpa = testing.allocator;
    const io = testing.io;
    const tla =
        \\---- MODULE EmptyDomSpec ----
        \\EXTENDS Naturals
        \\VARIABLE msgs
        \\Init == msgs = {}
        \\Next == UNCHANGED msgs
        \\EmptyForall == \A m \in msgs : m > 0
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT EmptyForall\nCHECK_DEADLOCK FALSE\n";
    var res = try run_buffers(gpa, io, tla, cfg, .{});
    defer res.deinit(gpa);
    try testing.expectEqual(VacuityStatus.issues_found, res.status);
    try testing.expectEqual(InvCheckStatus.vacuous_quantifier, res.invariants.items[0].status);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "E.tla", .data =
        \\---- MODULE E ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == (x < 1 /\ x' = x + 1) \/ (x = 1 /\ x' = 0)
        \\Inv == x >= 0 => x \in 0..1
        \\HitOne == x = 1
        \\====
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "E.cfg",
        .data = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
    });
    const path = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path, "E.tla" });
    defer gpa.free(path);
    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    const args = &.{ "--observation", "HitOne", "-json", path };
    const code = try run_quality_cli(gpa, io, 2, &.{}, args, &aw.writer);
    try testing.expectEqual(@as(u8, 0), code);
    try testing.expect(std.mem.indexOf(u8, aw.written(), "\"reached\"") != null);
}

test "vacuity fails closed on 0-obligation invariants, check_error outcomes, and failed probe" {
    const gpa = testing.allocator;
    const io = testing.io;

    // 1. Invariant with 0 obligations must NEVER return ok or non_vacuous.
    const zero_obl_tla =
        \\---- MODULE ZeroOblSpec ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == (x < 1 /\ x' = x + 1) \/ (x = 1 /\ x' = 0)
        \\PlainInv == x \in 0..1
        \\====
    ;
    const zero_obl_cfg = "INIT Init\nNEXT Next\nINVARIANT PlainInv\nCHECK_DEADLOCK FALSE\n";
    var inc_res = try run_buffers(gpa, io, zero_obl_tla, zero_obl_cfg, .{});
    defer inc_res.deinit(gpa);
    try testing.expectEqual(VacuityStatus.inconclusive, inc_res.status);
    try testing.expect(inc_res.status != .ok);
    try testing.expectEqual(exit_gate_failed, inc_res.exit_code());
    try testing.expectEqual(@as(usize, 1), inc_res.invariants.items.len);
    try testing.expectEqual(InvCheckStatus.inconclusive, inc_res.invariants.items[0].status);
    try testing.expect(inc_res.invariants.items[0].status != .non_vacuous);
    try testing.expect(inc_res.issue_count() >= 1);

    // 2. check_error on invariant and action must count as issues and fail closed.
    try testing.expect(InvCheckStatus.check_error.is_issue());
    try testing.expect(InvCheckStatus.inconclusive.is_issue());
    try testing.expect(ActionCheckStatus.check_error.is_issue());

    const spec = try mutate.LoadedSpec.load_buffers(gpa, io, zero_obl_tla, zero_obl_cfg);
    defer spec.destroy(gpa);
    var err_res: VacuityResult = .{ .checked_vacuity = true };
    defer err_res.deinit(gpa);
    const probe_cfg = try mutate.rewrite_cfg_for_probe(gpa, spec.cfg_text, "__ttla_vac__", false);
    defer gpa.free(probe_cfg);
    const bad_obl: InvObligation = .{
        .kind = .antecedent,
        .file = try gpa.dupe(u8, "ZeroOblSpec"),
        .line = 1,
        .col = 1,
        .clause = try gpa.dupe(u8, "UndefinedSym"),
        .probe_pred = try gpa.dupe(u8, "UndefinedSym"),
    };
    defer @constCast(&bad_obl).deinit(gpa);
    try run_inv_obligation(
        gpa,
        io,
        spec,
        "PlainInv",
        &bad_obl,
        probe_cfg,
        .{ .quiet = true, .no_warning = true },
        &err_res,
    );
    try testing.expectEqual(@as(usize, 1), err_res.invariants.items.len);
    try testing.expectEqual(InvCheckStatus.check_error, err_res.invariants.items[0].status);
    try testing.expectEqual(@as(u32, 1), err_res.issue_count());
    try testing.expectEqual(VacuityStatus.issues_found, classify_vacuity_status(&err_res));

    // 3. Failed non-stuttering probe must return check_error (never exercised / true).
    const state_cfg = try mutate.rewrite_cfg_for_probe(gpa, spec.cfg_text, null, false);
    defer gpa.free(state_cfg);
    var roles = try mutate.SpecRoles.analyze(gpa, spec);
    defer roles.deinit(gpa);
    const act_nid = roles.next_disjuncts.items[0];
    const act_loc = spec.store.loc_of(act_nid);
    const act_span = spec.indices.items[0].span_of(act_loc).?;
    const act_raw = spec.sources.items[0].bytes[act_span.start..act_span.end];
    const probe = try check_action_non_stutter(
        gpa,
        io,
        spec,
        0,
        act_span,
        act_loc,
        act_raw,
        "(UndefinedVar' /= UndefinedVar)",
        state_cfg,
        0,
        .{ .quiet = true, .no_warning = true },
    );
    defer if (probe.detail) |d| gpa.free(d);
    try testing.expectEqual(ActionCheckStatus.check_error, probe.status);
    try testing.expect(probe.status.is_issue());
}
