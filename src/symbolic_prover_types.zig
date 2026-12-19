//! Result/CTI types, formatting helpers, and precondition/error helpers shared by
//! `run_symbolic` and `prove_model`.

const std = @import("std");
const assert = std.debug.assert;
const eval = @import("eval.zig");
const json_doc = @import("json_doc.zig");
const schema_mod = @import("symbolic_schema.zig");
const simulate = @import("simulate.zig");
const smt = @import("smt.zig");
const types = @import("types.zig");

const Allocator = std.mem.Allocator;
const ModelEnv = eval.ModelEnv;
const invalid = schema_mod.invalid;
const SymError = schema_mod.SymError;

pub const RunPhase = enum { setup, run };

/// Classification of an explicit inductive invariant proof attempt (`--prove`).
pub const CtiTriage = enum(u8) {
    /// Both Initiation (`Init => Inv`) and Consecution (`Inv /\ Next => Inv'`) hold.
    proved,
    /// Initiation fails: a concrete initial state `s0` already violates an invariant.
    init_violated,
    /// Consecution fails with CTI `s0 -> s1` and `s0` is reachable from `Init` (real bug).
    reachable_bug,
    /// Consecution fails with CTI `s0 -> s1`, and `s0` is unreachable within explored radius
    /// (inductive invariant needs strengthening to exclude `s0`).
    unreachable_strengthen_inv,
    /// Solver budget, overflow, unsupported construct, or replay mismatch; never claims proof.
    unknown,

    pub fn label(self: CtiTriage) []const u8 {
        comptime assert(@typeInfo(CtiTriage).@"enum".field_names.len == 5);
        assert(@backingInt(self) < 5);
        return switch (self) {
            .proved => "proved",
            .init_violated => "init_violated",
            .reachable_bug => "reachable_bug",
            .unreachable_strengthen_inv => "unreachable_strengthen_inv",
            .unknown => "unknown",
        };
    }
};

/// Options controlling explicit inductive invariant proving (`prove_model`).
pub const ProveOptions = struct {
    /// Bounded reachability depth for automatic CTI triage (`Init ->* s0` up to `triage_depth`).
    triage_depth: u32 = 8,
    /// Format CTI post-state as diff against pre-state (`--diff-trace` compatible).
    diff_trace: bool = false,
    /// Optional SMT solver budget override (null uses default `smt.Budget{}`).
    smt_budget: ?smt.Budget = null,
    /// Optional list of root-module CONSTANT names treated as unbounded symbolic integer
    /// parameters constrained by root-module ASSUMEs instead of their concrete `.cfg` value.
    symbolic_int_consts: []const []const u8 = &.{},
    /// When true and triage classifies `.reachable_bug`, format the full trace `Init ->* s0 -> s1`.
    include_reach_trace: bool = true,
};

/// Concrete variable or symbolic parameter assignment (owned strings).
pub const VarBinding = struct {
    name: []u8,
    value: []u8,

    pub fn deinit(self: *VarBinding, gpa: Allocator) void {
        assert(self.name.len > 0);
        assert(self.value.len > 0);
        gpa.free(self.name);
        gpa.free(self.value);
        self.* = .{ .name = &.{}, .value = &.{} };
    }
};

/// Variable whose value changed between CTI pre-state `s0` and post-state `s1`.
pub const VarDiff = struct {
    name: []u8,
    before: []u8,
    after: []u8,

    pub fn deinit(self: *VarDiff, gpa: Allocator) void {
        assert(self.name.len > 0);
        assert(self.before.len > 0);
        assert(self.after.len > 0);
        gpa.free(self.name);
        gpa.free(self.before);
        gpa.free(self.after);
        self.* = .{ .name = &.{}, .before = &.{}, .after = &.{} };
    }
};

/// Concrete Counterexample-to-Induction (1-state for `.init_violated`, 2-state `s0 -> s1` for
/// Consecution failure), with structured state bindings, diff variables, and triage details.
pub const CtiResult = struct {
    violated_invariant: []u8,
    action_name: ?[]u8 = null,
    pre_state: []VarBinding = &.{},
    post_state: []VarBinding = &.{},
    diff_vars: []VarDiff = &.{},
    param_bindings: []VarBinding = &.{},
    reach_depth: ?u32 = null,
    triage_depth_explored: u32 = 0,
    unreachable_exact: bool = false,
    reach_trace_text: ?[]u8 = null,

    pub fn deinit(self: *CtiResult, gpa: Allocator) void {
        assert(self.violated_invariant.len > 0);
        assert(self.post_state.len == 0 or self.post_state.len == self.pre_state.len);
        gpa.free(self.violated_invariant);
        if (self.action_name) |a| gpa.free(a);
        free_owned_slice(VarBinding, gpa, self.pre_state);
        free_owned_slice(VarBinding, gpa, self.post_state);
        free_owned_slice(VarDiff, gpa, self.diff_vars);
        free_owned_slice(VarBinding, gpa, self.param_bindings);
        if (self.reach_trace_text) |t| gpa.free(t);
        self.* = .{ .violated_invariant = &.{} };
    }
};

pub fn free_owned_slice(T: type, gpa: Allocator, list: []T) void {
    assert(list.len < invalid);
    for (list) |*item| item.deinit(gpa);
    if (list.len > 0) gpa.free(list);
}

/// Full structured outcome of `prove_model`.
pub const ProveResult = struct {
    triage: CtiTriage = .unknown,
    initiation_proved: bool = false,
    consecution_proved: bool = false,
    invariants_checked: u32 = 0,
    message: ?[]u8 = null,
    cti: ?CtiResult = null,
    trace_text: ?[]u8 = null,

    pub fn deinit(self: *ProveResult, gpa: Allocator) void {
        assert(!self.consecution_proved or self.initiation_proved);
        assert(self.triage != .proved or (self.initiation_proved and self.consecution_proved));
        if (self.message) |m| gpa.free(m);
        if (self.cti) |*c| c.deinit(gpa);
        if (self.trace_text) |t| gpa.free(t);
        self.* = .{};
    }

    /// Formats the inductive proof outcome and concrete CTI as human-readable text.
    pub fn format_text(
        self: *const ProveResult,
        gpa: Allocator,
        diff_trace: bool,
    ) error{OutOfMemory}![]u8 {
        assert(self.triage != .proved or (self.initiation_proved and self.consecution_proved));
        assert(!self.consecution_proved or self.initiation_proved);
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(gpa);
        try append_prove_text(gpa, &out, self, diff_trace);
        return out.toOwnedSlice(gpa);
    }

    /// Formats the inductive proof outcome as a single JSON object ready for `-json` output.
    pub fn format_json(self: *const ProveResult, gpa: Allocator) error{OutOfMemory}![]u8 {
        assert(self.triage != .proved or (self.initiation_proved and self.consecution_proved));
        assert(!self.consecution_proved or self.initiation_proved);
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(gpa);
        try append_prove_json(gpa, &out, self);
        return out.toOwnedSlice(gpa);
    }
};

fn append_prove_text(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    res: *const ProveResult,
    diff_trace: bool,
) error{OutOfMemory}!void {
    assert(out.items.len < invalid);
    assert(@backingInt(res.triage) < 5);
    const header = switch (res.triage) {
        .proved => "Inductive Proof (--prove): PROVED",
        .init_violated => "Inductive Proof (--prove): INITIATION VIOLATED",
        .reachable_bug => "Inductive Proof (--prove): REACHABLE BUG (CTI confirmed reachable)",
        .unreachable_strengthen_inv => "Inductive Proof (--prove): UNREACHABLE CTI",
        .unknown => "Inductive Proof (--prove): UNKNOWN",
    };
    try out.print(gpa, "{s}\n", .{header});
    if (res.message) |m| try out.print(gpa, "{s}\n", .{m});
    const cti = res.cti orelse return;
    try append_cti_text(gpa, out, &cti, res.triage, diff_trace);
}

fn append_cti_text(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    cti: *const CtiResult,
    triage: CtiTriage,
    diff_trace: bool,
) error{OutOfMemory}!void {
    assert(cti.violated_invariant.len > 0);
    assert(cti.post_state.len == 0 or cti.post_state.len == cti.pre_state.len);
    try out.print(gpa, "Violated invariant: {s}\n", .{cti.violated_invariant});
    if (cti.param_bindings.len > 0) {
        try out.appendSlice(gpa, "Parameters:\n");
        try append_bindings_text(gpa, out, cti.param_bindings);
    }
    if (triage == .init_violated) {
        try out.appendSlice(gpa, "State 1: <Initial predicate>\n");
        try append_bindings_text(gpa, out, cti.pre_state);
        return;
    }
    try out.appendSlice(gpa, "CTI Pre-State (s0):\n");
    try append_bindings_text(gpa, out, cti.pre_state);
    if (cti.action_name) |an| {
        try out.print(gpa, "CTI Post-State (s1) via <{s}>:\n", .{an});
    } else {
        try out.appendSlice(gpa, "CTI Post-State (s1):\n");
    }
    if (diff_trace) {
        try append_diffs_text(gpa, out, cti.diff_vars);
    } else {
        try append_bindings_text(gpa, out, cti.post_state);
    }
    try append_triage_footer(gpa, out, cti, triage);
}

fn append_triage_footer(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    cti: *const CtiResult,
    triage: CtiTriage,
) error{OutOfMemory}!void {
    assert(cti.violated_invariant.len > 0);
    assert(@backingInt(triage) < 5);
    if (triage == .reachable_bug) {
        if (cti.reach_depth) |rd| {
            try out.print(gpa, "Triage: REACHABLE from Init in {d} step(s).\n", .{rd});
        }
        if (cti.reach_trace_text) |rt| {
            try out.print(gpa, "Reachability Trace:\n{s}", .{rt});
        }
    } else if (triage == .unreachable_strengthen_inv) {
        if (cti.unreachable_exact) {
            try out.appendSlice(
                gpa,
                "Triage: PROVEN UNREACHABLE (exact); strengthen invariant to exclude s0.\n",
            );
        } else {
            try out.print(
                gpa,
                "Triage: UNREACHABLE within depth {d}; strengthen invariant to exclude s0.\n",
                .{cti.triage_depth_explored},
            );
        }
    }
}

fn append_bindings_text(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    list: []const VarBinding,
) error{OutOfMemory}!void {
    assert(list.len < invalid);
    assert(out.items.len < invalid);
    for (list) |b| {
        if (list.len > 1) try out.appendSlice(gpa, "/\\ ");
        try out.print(gpa, "{s} = {s}\n", .{ b.name, b.value });
    }
}

fn append_diffs_text(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    diffs: []const VarDiff,
) error{OutOfMemory}!void {
    assert(diffs.len < invalid);
    assert(out.items.len < invalid);
    if (diffs.len == 0) {
        try out.appendSlice(gpa, "(unchanged)\n");
        return;
    }
    for (diffs) |d| {
        if (diffs.len > 1) try out.appendSlice(gpa, "/\\ ");
        try out.print(gpa, "{s} = {s}  (was: {s})\n", .{ d.name, d.after, d.before });
    }
}

fn append_json_field(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    prefix: []const u8,
    val: []const u8,
) error{OutOfMemory}!void {
    try out.appendSlice(gpa, prefix);
    try json_doc.append_json_string(gpa, out, val);
}

fn append_bindings_json(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    list: []const VarBinding,
) error{OutOfMemory}!void {
    assert(list.len < invalid);
    assert(out.items.len < invalid);
    try out.append(gpa, '{');
    for (list, 0..) |b, i| {
        if (i > 0) try out.append(gpa, ',');
        try json_doc.append_json_string(gpa, out, b.name);
        try append_json_field(gpa, out, ":", b.value);
    }
    try out.append(gpa, '}');
}

fn append_prove_json(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    res: *const ProveResult,
) error{OutOfMemory}!void {
    assert(out.items.len < invalid);
    assert(@backingInt(res.triage) < 5);
    try append_json_field(gpa, out, "{\"triage\":", res.triage.label());
    try out.print(
        gpa,
        ",\"proved\":{s},\"initiation_proved\":{s},\"consecution_proved\":{s}",
        .{
            if (res.triage == .proved) "true" else "false",
            if (res.initiation_proved) "true" else "false",
            if (res.consecution_proved) "true" else "false",
        },
    );
    try out.print(gpa, ",\"invariants_checked\":{d}", .{res.invariants_checked});
    if (res.message) |m| try append_json_field(gpa, out, ",\"message\":", m);
    if (res.cti) |*cti| {
        try out.appendSlice(gpa, ",\"cti\":");
        try append_cti_json(gpa, out, cti);
    }
    try out.append(gpa, '}');
}

fn append_cti_json(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    cti: *const CtiResult,
) error{OutOfMemory}!void {
    assert(cti.violated_invariant.len > 0);
    assert(out.items.len < invalid);
    try append_json_field(gpa, out, "{\"violated_invariant\":", cti.violated_invariant);
    if (cti.action_name) |an| try append_json_field(gpa, out, ",\"action\":", an);
    try out.appendSlice(gpa, ",\"pre_state\":");
    try append_bindings_json(gpa, out, cti.pre_state);
    try out.appendSlice(gpa, ",\"post_state\":");
    try append_bindings_json(gpa, out, cti.post_state);
    try out.appendSlice(gpa, ",\"diff_vars\":[");
    for (cti.diff_vars, 0..) |d, i| {
        if (i > 0) try out.append(gpa, ',');
        try append_json_field(gpa, out, "{\"name\":", d.name);
        try append_json_field(gpa, out, ",\"before\":", d.before);
        try append_json_field(gpa, out, ",\"after\":", d.after);
        try out.append(gpa, '}');
    }
    try out.appendSlice(gpa, "],\"params\":");
    try append_bindings_json(gpa, out, cti.param_bindings);
    if (cti.reach_depth) |rd| {
        try out.print(gpa, ",\"reach_depth\":{d}", .{rd});
    } else {
        try out.appendSlice(gpa, ",\"reach_depth\":null");
    }
    try out.print(
        gpa,
        ",\"triage_depth_explored\":{d},\"unreachable_exact\":{s}",
        .{ cti.triage_depth_explored, if (cti.unreachable_exact) "true" else "false" },
    );
    if (cti.reach_trace_text) |rt| try append_json_field(gpa, out, ",\"reach_trace\":", rt);
    try out.append(gpa, '}');
}

pub fn sym_fail(gpa: Allocator, msg: []const u8) error{OutOfMemory}!types.CheckResult {
    assert(msg.len > 0);
    return .{
        .status = .runtime_error,
        .message = try gpa.dupe(u8, msg),
        .symbolic_active = true,
    };
}

pub fn prove_unknown_msg(gpa: Allocator, msg: []const u8) error{OutOfMemory}!ProveResult {
    assert(msg.len > 0);
    assert(msg.len < invalid);
    return .{
        .triage = .unknown,
        .message = try gpa.dupe(u8, msg),
    };
}

pub fn check_assumptions_sym(
    gpa: Allocator,
    env: *ModelEnv,
) error{OutOfMemory}!?types.CheckResult {
    assert(env.frozen);
    assert(env.frames.items.len == 0);
    var res = (try simulate.check_assumptions_failure(gpa, env)) orelse return null;
    res.symbolic_active = true;
    return res;
}

/// Shared unsupported-feature checks for both `--symbolic` and `--prove`.
pub fn check_common_preconditions(
    env: *const ModelEnv,
    comptime prefix: []const u8,
) ?[]const u8 {
    if (env.live_props.items.len > 0 or env.fairness.items.len > 0 or
        env.implied_inits.items.len > 0 or env.implied_actions.items.len > 0)
    {
        return prefix ++ " does not support temporal/liveness PROPERTIES or fairness.";
    }
    if (env.postconditions.items.len > 0 or env.possible.items.len > 0 or
        env.symmetry != null or env.view != null)
    {
        return prefix ++ " does not support POSTCONDITION, POSSIBLE, SYMMETRY, or VIEW.";
    }
    if (env.var_count() == 0) {
        return prefix ++ " requires at least one state VARIABLE.";
    }
    return null;
}

pub fn check_prove_preconditions(
    gpa: Allocator,
    env: *ModelEnv,
    opts: ProveOptions,
) error{OutOfMemory}!?ProveResult {
    assert(env.frozen);
    assert(opts.triage_depth <= 1024);
    if (opts.symbolic_int_consts.len == 0) {
        if (try check_assumptions_sym(gpa, env)) |r| {
            var tmp = r;
            defer tmp.deinit(gpa);
            return try prove_unknown_msg(
                gpa,
                tmp.message orelse "Inductive prover (--prove): assumption failed.",
            );
        }
    }
    if (check_common_preconditions(env, "Inductive prover (--prove)")) |msg| {
        return try prove_unknown_msg(gpa, msg);
    }
    if (env.invariants.items.len == 0) {
        return try prove_unknown_msg(
            gpa,
            "Inductive prover (--prove) requires at least one INVARIANT.",
        );
    }
    return null;
}

/// Maps non-OOM `SymError`s to clear user-facing diagnostics for both backends.
pub fn sym_error_message(err: SymError, phase: RunPhase, is_prove: bool) []const u8 {
    assert(err != error.OutOfMemory);
    return switch (phase) {
        .setup => switch (err) {
            error.OutOfMemory => unreachable,
            error.Unsupported => if (is_prove)
                "Inductive prover (--prove): unsupported variable type or symbolic constant setup."
            else
                "Symbolic mode (--symbolic): unsupported variable type or shape during setup.",
            error.ArithmeticOverflow => if (is_prove)
                "Inductive prover (--prove): arithmetic overflow during setup."
            else
                "Symbolic mode (--symbolic): arithmetic overflow during symbolic setup.",
            error.EvalFailed => if (is_prove)
                "Inductive prover (--prove): constant evaluation failed during setup."
            else
                "Symbolic mode (--symbolic): constant evaluation failed during symbolic setup.",
        },
        .run => switch (err) {
            error.OutOfMemory => unreachable,
            error.Unsupported => if (is_prove)
                "Inductive prover (--prove): unsupported expression or quantifier; refusing proof."
            else
                "Symbolic mode (--symbolic): unsupported expr, recursion, or deadlock action.",
            error.ArithmeticOverflow => if (is_prove)
                "Inductive prover (--prove): integer arithmetic overflow; refusing proof."
            else
                "Symbolic mode (--symbolic): integer overflow; refusing unsound verdict.",
            error.EvalFailed => if (is_prove)
                "Inductive prover (--prove): concrete replay/evaluation error."
            else
                "Symbolic mode (--symbolic): concrete replay/evaluation error.",
        },
    };
}
