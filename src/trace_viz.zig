//! Pure-Zig counterexample / trace visualizer: Mermaid (`stateDiagram-v2` & `sequenceDiagram`),
//! self-contained vector SVG state-timeline diagrams, and direct `SVG.tla` / `AnimView` rendering.
//!
//! Core parsing and formatting routines have zero OS/file dependencies so `wasm32-freestanding`
//! builds can render counterexamples directly in the browser. All tree walks use explicit bounded
//! stacks (zero runtime recursion).
const std = @import("std");
const builtin = @import("builtin");
const assert = std.debug.assert;
const types = @import("types.zig");
const intern = @import("intern.zig");
const ast = @import("ast.zig");
const parser = @import("parser.zig");
const cfg_parser = @import("cfg_parser.zig");
const module_loader = @import("module_loader.zig");
const value = @import("value.zig");
const eval = @import("eval.zig");

const Allocator = std.mem.Allocator;
const ValueId = value.ValueId;
const StrId = intern.StrId;
const invalid = intern.invalid_id;

const max_trace_steps: u32 = 16_384;
const max_vars_per_step: u32 = 4096;
const max_svg_nodes: usize = 65_536;
const max_participants: usize = 64;
const max_messages_per_step: usize = 32;
const max_line_scan: usize = 1 << 20;

pub const MermaidStyle = enum(u8) {
    state,
    sequence,
};

pub const SvgTheme = enum(u8) {
    dark,
    light,
};

pub const TraceMeta = struct {
    status: types.CheckStatus = .ok,
    violated_name: ?[]const u8 = null,
    loop_to: ?i64 = null,
    title: ?[]const u8 = null,
};

pub const MermaidOptions = struct {
    style: MermaidStyle = .state,
    show_unchanged: bool = false,
    max_value_len: u32 = 96,
};

pub const SvgOptions = struct {
    theme: SvgTheme = .dark,
    max_value_len: u32 = 84,
};

pub const VarEntry = struct {
    name: []u8,
    value: []u8,
    prev_value: ?[]u8 = null,
    changed: bool = false,

    pub fn deinit(self: *VarEntry, gpa: Allocator) void {
        assert(self.name.len > 0);
        assert(self.value.len <= max_line_scan);
        gpa.free(self.name);
        gpa.free(self.value);
        if (self.prev_value) |pv| gpa.free(pv);
    }
};

pub const TraceStep = struct {
    state_num: u32,
    action_raw: []u8,
    action_short: []u8,
    location: ?[]u8 = null,
    vars: std.ArrayList(VarEntry) = .empty,

    pub fn deinit(self: *TraceStep, gpa: Allocator) void {
        assert(self.state_num >= 1);
        assert(self.vars.items.len <= max_vars_per_step);
        gpa.free(self.action_raw);
        gpa.free(self.action_short);
        if (self.location) |loc| gpa.free(loc);
        for (self.vars.items) |*v| v.deinit(gpa);
        self.vars.deinit(gpa);
    }

    pub fn find_var(self: *const TraceStep, name: []const u8) ?*const VarEntry {
        assert(name.len > 0);
        assert(self.vars.items.len <= max_vars_per_step);
        for (self.vars.items) |*v| {
            if (std.mem.eql(u8, v.name, name)) return v;
        }
        return null;
    }

    pub fn changed_count(self: *const TraceStep) u32 {
        assert(self.state_num >= 1);
        assert(self.vars.items.len <= max_vars_per_step);
        var n: u32 = 0;
        for (self.vars.items) |v| {
            if (v.changed) n += 1;
        }
        return n;
    }
};

pub const ParsedTrace = struct {
    steps: std.ArrayList(TraceStep) = .empty,
    /// 1-based state number of the liveness lasso cycle target (`Back to state K`), if any.
    loop_to: ?u32 = null,
    loop_action: ?[]u8 = null,
    stuttering: bool = false,
    status: types.CheckStatus = .ok,
    violated_name: ?[]u8 = null,
    title: ?[]u8 = null,

    pub fn deinit(self: *ParsedTrace, gpa: Allocator) void {
        assert(self.steps.items.len <= max_trace_steps);
        for (self.steps.items) |*st| st.deinit(gpa);
        self.steps.deinit(gpa);
        if (self.loop_action) |a| gpa.free(a);
        if (self.violated_name) |n| gpa.free(n);
        if (self.title) |t| gpa.free(t);
        self.* = .{};
        assert(self.steps.items.len == 0);
    }
};

// ==================================================================== Trace Parser

/// Parses TLC / `ttla` formatted `trace_text` into structured steps with diff annotations and
/// liveness lasso metadata. Pure in-memory operation (WASM-safe).
pub fn parse_trace(gpa: Allocator, trace_text: []const u8, meta: TraceMeta) !ParsedTrace {
    assert(trace_text.len <= 64 * 1024 * 1024);
    var parsed: ParsedTrace = .{ .status = meta.status };
    errdefer parsed.deinit(gpa);
    if (meta.violated_name) |vn| parsed.violated_name = try gpa.dupe(u8, vn);
    if (meta.title) |tt| parsed.title = try gpa.dupe(u8, tt);

    var it = std.mem.splitScalar(u8, trace_text, '\n');
    var line_count: usize = 0;
    while (it.next()) |raw_line| : (line_count += 1) {
        assert(line_count <= max_line_scan);
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        try parse_trace_line(gpa, line, &parsed);
    }
    if (parsed.loop_to == null) {
        if (meta.loop_to) |lt| {
            if (lt >= 0) parsed.loop_to = @intCast(lt + 1);
        }
    }
    try finalize_trace_diffs(gpa, &parsed);
    assert(parsed.steps.items.len <= max_trace_steps);
    return parsed;
}

fn parse_trace_line(gpa: Allocator, line: []const u8, parsed: *ParsedTrace) !void {
    assert(parsed.steps.items.len <= max_trace_steps);
    const trimmed = std.mem.trim(u8, line, " \t");
    if (trimmed.len == 0) return;

    if (std.mem.startsWith(u8, trimmed, "State ")) {
        try parse_state_header(gpa, trimmed, parsed);
        return;
    }
    if (std.mem.startsWith(u8, trimmed, "Back to state ")) {
        try parse_back_to_state(gpa, trimmed, parsed);
        return;
    }
    if (parsed.steps.items.len == 0) return;
    if (std.mem.eql(u8, trimmed, "(unchanged)")) return;

    const cur = &parsed.steps.items[parsed.steps.items.len - 1];
    assert(cur.state_num >= 1);
    if (std.mem.startsWith(u8, trimmed, "/\\ ")) {
        try parse_var_assignment(gpa, std.mem.trimStart(u8, trimmed[3..], " \t"), cur);
        return;
    }
    if (line[0] != ' ' and line[0] != '\t') {
        if (find_top_level_eq(trimmed) != null) {
            try parse_var_assignment(gpa, trimmed, cur);
            return;
        }
    }
    if (cur.vars.items.len > 0) {
        try append_var_continuation(gpa, &cur.vars.items[cur.vars.items.len - 1], trimmed);
    }
}

fn parse_state_header(gpa: Allocator, trimmed: []const u8, parsed: *ParsedTrace) !void {
    assert(std.mem.startsWith(u8, trimmed, "State "));
    assert(parsed.steps.items.len <= max_trace_steps);
    const colon = std.mem.indexOfScalar(u8, trimmed, ':') orelse return;
    const num_str = std.mem.trim(u8, trimmed["State ".len..colon], " \t");
    const num = std.fmt.parseUnsigned(u32, num_str, 10) catch return;
    if (num == 0) return;
    const rest = std.mem.trim(u8, trimmed[colon + 1 ..], " \t");
    if (std.mem.eql(u8, rest, "Stuttering") or std.mem.eql(u8, rest, "<Stuttering>")) {
        parsed.stuttering = true;
        return;
    }
    if (parsed.steps.items.len >= max_trace_steps) return;
    const parts = split_action_label(rest);
    const raw = try gpa.dupe(u8, rest);
    errdefer gpa.free(raw);
    const short = try gpa.dupe(u8, parts.short);
    errdefer gpa.free(short);
    const loc = if (parts.location) |l| try gpa.dupe(u8, l) else null;
    errdefer if (loc) |l| gpa.free(l);
    try parsed.steps.append(gpa, .{
        .state_num = num,
        .action_raw = raw,
        .action_short = short,
        .location = loc,
    });
}

fn parse_back_to_state(gpa: Allocator, trimmed: []const u8, parsed: *ParsedTrace) !void {
    assert(std.mem.startsWith(u8, trimmed, "Back to state "));
    assert(trimmed.len >= "Back to state ".len);
    const rest_after = trimmed["Back to state ".len..];
    const colon = std.mem.indexOfScalar(u8, rest_after, ':') orelse rest_after.len;
    const num_str = std.mem.trim(u8, rest_after[0..colon], " \t");
    const target = std.fmt.parseUnsigned(u32, num_str, 10) catch return;
    if (target == 0) return;
    parsed.loop_to = target;
    if (colon < rest_after.len) {
        const label = std.mem.trim(u8, rest_after[colon + 1 ..], " \t");
        const parts = split_action_label(label);
        if (parsed.loop_action) |old| gpa.free(old);
        parsed.loop_action = try gpa.dupe(u8, parts.short);
    }
}

const ActionParts = struct {
    short: []const u8,
    location: ?[]const u8,
};

fn split_action_label(raw: []const u8) ActionParts {
    assert(raw.len <= max_line_scan);
    var inner = std.mem.trim(u8, raw, " \t");
    if (inner.len >= 2 and inner[0] == '<' and inner[inner.len - 1] == '>') {
        inner = std.mem.trim(u8, inner[1 .. inner.len - 1], " \t");
    }
    if (inner.len == 0) return .{ .short = "Step", .location = null };
    if (std.mem.indexOf(u8, inner, " line ")) |idx| {
        const name = std.mem.trim(u8, inner[0..idx], " \t");
        const loc = std.mem.trim(u8, inner[idx + 1 ..], " \t");
        assert(loc.len > 0);
        return .{ .short = if (name.len > 0) name else inner, .location = loc };
    }
    assert(inner.len > 0);
    return .{ .short = inner, .location = null };
}

fn find_top_level_eq(s: []const u8) ?usize {
    assert(s.len <= max_line_scan);
    var depth: i32 = 0;
    var in_str = false;
    var i: usize = 0;
    while (i < s.len) : (i += 1) {
        const c = s[i];
        if (in_str) {
            if (c == '\\' and i + 1 < s.len) {
                i += 1;
            } else if (c == '"') {
                in_str = false;
            }
            continue;
        }
        if (c == '"') {
            in_str = true;
        } else if (c == '(' or c == '[' or c == '{') {
            depth += 1;
        } else if (c == ')' or c == ']' or c == '}') {
            if (depth > 0) depth -= 1;
        } else if (c == '=' and depth == 0) {
            assert(i < s.len);
            return i;
        }
    }
    return null;
}

fn parse_var_assignment(gpa: Allocator, text: []const u8, step: *TraceStep) !void {
    assert(step.state_num >= 1);
    assert(step.vars.items.len <= max_vars_per_step);
    if (step.vars.items.len >= max_vars_per_step) return;
    const eq = find_top_level_eq(text) orelse return;
    const name = std.mem.trim(u8, text[0..eq], " \t");
    if (name.len == 0) return;
    const val = std.mem.trim(u8, text[eq + 1 ..], " \t");
    const owned_name = try gpa.dupe(u8, name);
    errdefer gpa.free(owned_name);
    const owned_val = try gpa.dupe(u8, val);
    errdefer gpa.free(owned_val);
    try step.vars.append(gpa, .{
        .name = owned_name,
        .value = owned_val,
    });
}

fn append_var_continuation(gpa: Allocator, entry: *VarEntry, line: []const u8) !void {
    assert(entry.name.len > 0);
    assert(line.len > 0);
    const joined = try std.mem.concat(gpa, u8, &.{ entry.value, " ", line });
    gpa.free(entry.value);
    entry.value = joined;
}

fn finalize_trace_diffs(gpa: Allocator, parsed: *ParsedTrace) !void {
    assert(parsed.steps.items.len <= max_trace_steps);
    if (parsed.steps.items.len == 0) return;
    var i: usize = 1;
    while (i < parsed.steps.items.len) : (i += 1) {
        const prev = &parsed.steps.items[i - 1];
        const cur = &parsed.steps.items[i];
        try carry_forward_missing_vars(gpa, prev, cur);
        for (cur.vars.items) |*v| {
            if (prev.find_var(v.name)) |pv| {
                if (!std.mem.eql(u8, pv.value, v.value)) {
                    v.changed = true;
                    v.prev_value = try gpa.dupe(u8, pv.value);
                }
            } else {
                v.changed = true;
            }
        }
    }
    assert(i == parsed.steps.items.len);
}

fn carry_forward_missing_vars(gpa: Allocator, prev: *const TraceStep, cur: *TraceStep) !void {
    assert(prev.state_num >= 1);
    assert(cur.state_num >= 1);
    for (prev.vars.items) |pv| {
        if (cur.find_var(pv.name) != null) continue;
        if (cur.vars.items.len >= max_vars_per_step) break;
        const name = try gpa.dupe(u8, pv.name);
        errdefer gpa.free(name);
        const val = try gpa.dupe(u8, pv.value);
        errdefer gpa.free(val);
        try cur.vars.append(gpa, .{
            .name = name,
            .value = val,
            .changed = false,
        });
    }
}

// ==================================================================== Mermaid Exporters

/// Pure WASM-safe helper: parses `trace_text` and formats Mermaid (`stateDiagram-v2` or
/// `sequenceDiagram`). Caller owns the returned slice.
pub fn format_mermaid_from_text(
    gpa: Allocator,
    trace_text: []const u8,
    meta: TraceMeta,
    opts: MermaidOptions,
) ![]u8 {
    assert(opts.max_value_len >= 8);
    assert(trace_text.len <= 64 * 1024 * 1024);
    var parsed = try parse_trace(gpa, trace_text, meta);
    defer parsed.deinit(gpa);
    return format_mermaid(gpa, &parsed, opts);
}

/// Formats a parsed trace into Mermaid (`stateDiagram-v2` or `sequenceDiagram`).
pub fn format_mermaid(gpa: Allocator, trace: *const ParsedTrace, opts: MermaidOptions) ![]u8 {
    assert(opts.max_value_len >= 8);
    assert(trace.steps.items.len <= max_trace_steps);
    return switch (opts.style) {
        .state => format_mermaid_state(gpa, trace, opts),
        .sequence => format_mermaid_sequence(gpa, trace, opts),
    };
}

fn format_mermaid_state(gpa: Allocator, trace: *const ParsedTrace, opts: MermaidOptions) ![]u8 {
    assert(opts.max_value_len >= 8);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);

    try append_mermaid_header(gpa, &out, trace);
    try out.appendSlice(gpa, "stateDiagram-v2\n");
    if (trace.steps.items.len == 0) {
        try out.appendSlice(gpa, "    [*] --> S0\n");
        try out.appendSlice(gpa, "    S0 : No counterexample (Model checking OK)\n");
        assert(out.items.len > 0);
        return out.toOwnedSlice(gpa);
    }

    try out.appendSlice(gpa, "    classDef init fill:#1e3a5f,stroke:#60a5fa,color:#f8fafc\n");
    try out.appendSlice(gpa, "    classDef violation fill:#5c1d24,stroke:#f87171,color:#fef2f2\n");
    try out.appendSlice(gpa, "    classDef lasso fill:#3b2667,stroke:#c084fc,color:#faf5ff\n");

    const steps = trace.steps.items;
    try out.print(gpa, "    [*] --> S{d}: ", .{steps[0].state_num});
    try append_mermaid_text(gpa, &out, steps[0].action_short, 64);
    try out.append(gpa, '\n');

    for (steps, 0..) |*st, idx| {
        const is_last = idx + 1 == steps.len;
        const is_viol = is_last and is_violation_status(trace.status);
        const is_lasso_target = if (trace.loop_to) |lt| lt == st.state_num else false;
        try append_mermaid_state_card(gpa, &out, st, idx, is_viol, is_lasso_target, opts);
        if (idx + 1 < steps.len) {
            const nxt = &steps[idx + 1];
            try out.print(gpa, "    S{d} --> S{d}: ", .{ st.state_num, nxt.state_num });
            try append_mermaid_text(gpa, &out, nxt.action_short, 64);
            try out.append(gpa, '\n');
        }
    }
    try append_mermaid_state_tail(gpa, &out, trace);
    assert(out.items.len > 0);
    return out.toOwnedSlice(gpa);
}

fn append_mermaid_header(gpa: Allocator, out: *std.ArrayList(u8), trace: *const ParsedTrace) !void {
    assert(trace.steps.items.len <= max_trace_steps);
    const start = out.items.len;
    try out.appendSlice(gpa, "%% Generated by ttla (tiger-tla) trace visualizer\n");
    if (trace.title) |t| {
        try out.appendSlice(gpa, "%% Title: ");
        try append_mermaid_text(gpa, out, t, 80);
        try out.append(gpa, '\n');
    }
    if (trace.violated_name) |vn| {
        try out.print(gpa, "%% Status: {s} ({s})\n", .{ trace.status.label(), vn });
    } else if (trace.status != .ok) {
        try out.print(gpa, "%% Status: {s}\n", .{trace.status.label()});
    }
    assert(out.items.len > start);
}

fn append_mermaid_state_card(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    st: *const TraceStep,
    idx: usize,
    is_viol: bool,
    is_lasso_target: bool,
    opts: MermaidOptions,
) !void {
    assert(st.state_num >= 1);
    assert(opts.max_value_len >= 8);
    try out.print(gpa, "    S{d} : State {d}", .{ st.state_num, st.state_num });
    if (idx == 0) try out.appendSlice(gpa, " [Init]");
    if (is_lasso_target) try out.appendSlice(gpa, " [Lasso Target]");
    if (is_viol) try out.appendSlice(gpa, " [Violation]");
    try out.append(gpa, '\n');

    var shown: u32 = 0;
    for (st.vars.items) |v| {
        if (idx > 0 and !v.changed and !opts.show_unchanged) continue;
        try out.print(gpa, "    S{d} : ", .{st.state_num});
        if (idx > 0 and v.changed) {
            try out.appendSlice(gpa, "* ");
            try append_mermaid_text(gpa, out, v.name, 40);
            if (v.prev_value) |pv| {
                if (pv.len + v.value.len <= opts.max_value_len) {
                    try out.appendSlice(gpa, " = ");
                    try append_mermaid_text(gpa, out, pv, opts.max_value_len / 2);
                    try out.appendSlice(gpa, " -> ");
                    try append_mermaid_text(gpa, out, v.value, opts.max_value_len / 2);
                    try out.append(gpa, '\n');
                    shown += 1;
                    continue;
                }
            }
            try out.appendSlice(gpa, " = ");
            try append_mermaid_text(gpa, out, v.value, opts.max_value_len);
            try out.append(gpa, '\n');
        } else {
            try append_mermaid_text(gpa, out, v.name, 40);
            try out.appendSlice(gpa, " = ");
            try append_mermaid_text(gpa, out, v.value, opts.max_value_len);
            try out.append(gpa, '\n');
        }
        shown += 1;
    }
    if (idx > 0 and shown == 0) {
        try out.print(gpa, "    S{d} : (unchanged)\n", .{st.state_num});
    }
}

fn append_mermaid_state_tail(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    trace: *const ParsedTrace,
) !void {
    assert(trace.steps.items.len > 0);
    const start = out.items.len;
    const steps = trace.steps.items;
    const last_num = steps[steps.len - 1].state_num;
    if (trace.loop_to) |lt| {
        const act = trace.loop_action orelse "Cycle";
        try out.print(gpa, "    S{d} --> S{d}: Back to State {d} (", .{ last_num, lt, lt });
        try append_mermaid_text(gpa, out, act, 48);
        try out.appendSlice(gpa, ")\n");
    } else if (trace.stuttering) {
        try out.print(gpa, "    S{d} --> S{d}: Stuttering\n", .{ last_num, last_num });
    }
    try out.print(gpa, "    class S{d} init\n", .{steps[0].state_num});
    if (trace.loop_to) |lt| {
        try out.print(gpa, "    class S{d} lasso\n", .{lt});
    }
    if (is_violation_status(trace.status)) {
        try out.print(gpa, "    class S{d} violation\n", .{last_num});
    }
    assert(out.items.len > start);
}

// ---- Mermaid sequenceDiagram with auto-detected messages / process interactions ----

const SeqMessage = struct {
    from: []u8,
    to: []u8,
    label: []u8,

    fn deinit(self: *SeqMessage, gpa: Allocator) void {
        assert(self.from.len > 0);
        assert(self.to.len > 0);
        gpa.free(self.from);
        gpa.free(self.to);
        gpa.free(self.label);
    }
};

const StepInteraction = struct {
    messages: std.ArrayList(SeqMessage) = .empty,
    actor: ?[]u8 = null,

    fn deinit(self: *StepInteraction, gpa: Allocator) void {
        assert(self.messages.items.len <= max_messages_per_step);
        for (self.messages.items) |*m| m.deinit(gpa);
        self.messages.deinit(gpa);
        if (self.actor) |a| gpa.free(a);
    }
};

fn format_mermaid_sequence(gpa: Allocator, trace: *const ParsedTrace, opts: MermaidOptions) ![]u8 {
    assert(opts.max_value_len >= 8);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);

    try append_mermaid_header(gpa, &out, trace);
    try out.appendSlice(gpa, "sequenceDiagram\n    autonumber\n");
    if (trace.steps.items.len == 0) {
        try out.appendSlice(gpa, "    participant System\n");
        try out.appendSlice(gpa, "    Note over System: No counterexample (Model checking OK)\n");
        return out.toOwnedSlice(gpa);
    }

    var participants: std.ArrayList([]u8) = .empty;
    defer {
        for (participants.items) |p| gpa.free(p);
        participants.deinit(gpa);
    }
    var actions: std.ArrayList(StepInteraction) = .empty;
    defer {
        for (actions.items) |*a| a.deinit(gpa);
        actions.deinit(gpa);
    }
    try collect_sequence_interactions(gpa, trace, &participants, &actions);
    if (participants.items.len == 0) {
        try add_participant(gpa, &participants, "System");
    }
    for (participants.items) |p| {
        try out.appendSlice(gpa, "    participant ");
        try append_mermaid_id(gpa, &out, p);
        try out.appendSlice(gpa, " as ");
        try append_mermaid_text(gpa, &out, p, 32);
        try out.append(gpa, '\n');
    }
    try emit_sequence_body(gpa, &out, trace, participants.items, actions.items, opts);
    assert(out.items.len > 0);
    return out.toOwnedSlice(gpa);
}

fn collect_sequence_interactions(
    gpa: Allocator,
    trace: *const ParsedTrace,
    participants: *std.ArrayList([]u8),
    actions: *std.ArrayList(StepInteraction),
) !void {
    assert(trace.steps.items.len <= max_trace_steps);
    assert(actions.items.len == 0);
    for (trace.steps.items, 0..) |*st, idx| {
        var inter: StepInteraction = .{};
        errdefer inter.deinit(gpa);
        if (idx > 0) {
            try detect_step_messages(gpa, st, &inter, participants);
            if (inter.messages.items.len == 0) {
                if (try detect_step_actor(gpa, st, participants)) |actor| {
                    inter.actor = actor;
                }
            }
        }
        try actions.append(gpa, inter);
    }
    assert(actions.items.len == trace.steps.items.len);
}

fn emit_sequence_body(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    trace: *const ParsedTrace,
    participants: []const []u8,
    actions: []const StepInteraction,
    opts: MermaidOptions,
) !void {
    assert(participants.len > 0);
    assert(actions.len == trace.steps.items.len);
    const first_p = participants[0];
    const last_p = participants[participants.len - 1];
    var loop_opened = false;

    for (trace.steps.items, 0..) |*st, idx| {
        if (trace.loop_to) |lt| {
            if (lt == st.state_num and !loop_opened) {
                try out.print(gpa, "    loop Lasso Cycle (from State {d})\n", .{lt});
                loop_opened = true;
            }
        }
        if (idx == 0) {
            try emit_seq_init_note(gpa, out, first_p, last_p, st, opts);
            continue;
        }
        const inter = &actions[idx];
        if (inter.messages.items.len > 0) {
            for (inter.messages.items) |m| {
                try out.appendSlice(gpa, "    ");
                try append_mermaid_id(gpa, out, m.from);
                try out.appendSlice(gpa, "->>");
                try append_mermaid_id(gpa, out, m.to);
                try out.appendSlice(gpa, ": ");
                try append_mermaid_text(gpa, out, st.action_short, 36);
                if (m.label.len > 0) {
                    try out.appendSlice(gpa, " [");
                    try append_mermaid_text(gpa, out, m.label, 48);
                    try out.append(gpa, ']');
                }
                try out.append(gpa, '\n');
            }
        } else {
            const actor = inter.actor orelse first_p;
            try out.appendSlice(gpa, "    ");
            try append_mermaid_id(gpa, out, actor);
            try out.appendSlice(gpa, "->>");
            try append_mermaid_id(gpa, out, actor);
            try out.appendSlice(gpa, ": State ");
            try out.print(gpa, "{d} - ", .{st.state_num});
            try append_mermaid_text(gpa, out, st.action_short, 48);
            try out.append(gpa, '\n');
        }
        try emit_seq_diff_note(gpa, out, inter.actor orelse first_p, st, opts);
    }
    try emit_seq_closing(gpa, out, trace, first_p, last_p, loop_opened);
}

fn emit_seq_init_note(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    first_p: []const u8,
    last_p: []const u8,
    st: *const TraceStep,
    opts: MermaidOptions,
) !void {
    assert(st.state_num >= 1);
    assert(first_p.len > 0);
    try out.appendSlice(gpa, "    Note over ");
    try append_mermaid_id(gpa, out, first_p);
    if (!std.mem.eql(u8, first_p, last_p)) {
        try out.append(gpa, ',');
        try append_mermaid_id(gpa, out, last_p);
    }
    try out.appendSlice(gpa, ": State 1 (Init)");
    const lim = @min(st.vars.items.len, 4);
    for (st.vars.items[0..lim]) |v| {
        try out.appendSlice(gpa, "<br/>");
        try append_mermaid_text(gpa, out, v.name, 24);
        try out.appendSlice(gpa, " = ");
        try append_mermaid_text(gpa, out, v.value, opts.max_value_len);
    }
    try out.append(gpa, '\n');
}

fn emit_seq_diff_note(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    actor: []const u8,
    st: *const TraceStep,
    opts: MermaidOptions,
) !void {
    assert(actor.len > 0);
    assert(opts.max_value_len >= 8);
    if (st.changed_count() == 0) return;
    try out.appendSlice(gpa, "    Note right of ");
    try append_mermaid_id(gpa, out, actor);
    try out.appendSlice(gpa, ": ");
    var emitted: u32 = 0;
    for (st.vars.items) |v| {
        if (!v.changed) continue;
        if (emitted > 0) try out.appendSlice(gpa, "<br/>");
        try append_mermaid_text(gpa, out, v.name, 24);
        try out.appendSlice(gpa, " = ");
        try append_mermaid_text(gpa, out, v.value, opts.max_value_len);
        emitted += 1;
        if (emitted >= 4) break;
    }
    try out.append(gpa, '\n');
}

fn emit_seq_closing(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    trace: *const ParsedTrace,
    first_p: []const u8,
    last_p: []const u8,
    loop_opened: bool,
) !void {
    assert(first_p.len > 0);
    assert(last_p.len > 0);
    if (trace.loop_to) |lt| {
        const act = trace.loop_action orelse "Cycle";
        try out.appendSlice(gpa, "    Note over ");
        try append_mermaid_id(gpa, out, first_p);
        if (!std.mem.eql(u8, first_p, last_p)) {
            try out.append(gpa, ',');
            try append_mermaid_id(gpa, out, last_p);
        }
        try out.print(gpa, ": Back to State {d} (", .{lt});
        try append_mermaid_text(gpa, out, act, 40);
        try out.appendSlice(gpa, ")\n");
    }
    if (loop_opened) try out.appendSlice(gpa, "    end\n");
    if (trace.stuttering) {
        try out.appendSlice(gpa, "    Note over ");
        try append_mermaid_id(gpa, out, first_p);
        try out.appendSlice(gpa, ": Stuttering (infinite self-loop)\n");
    }
    if (is_violation_status(trace.status)) {
        try out.appendSlice(gpa, "    Note over ");
        try append_mermaid_id(gpa, out, first_p);
        try out.print(gpa, ": VIOLATION - {s}", .{trace.status.label()});
        if (trace.violated_name) |vn| {
            try out.appendSlice(gpa, " (");
            try append_mermaid_text(gpa, out, vn, 48);
            try out.append(gpa, ')');
        }
        try out.append(gpa, '\n');
    }
}

fn detect_step_messages(
    gpa: Allocator,
    st: *const TraceStep,
    inter: *StepInteraction,
    participants: *std.ArrayList([]u8),
) !void {
    assert(st.state_num >= 1);
    assert(inter.messages.items.len <= max_messages_per_step);
    for (st.vars.items) |v| {
        if (!v.changed) continue;
        if (!looks_like_message_var(v.name, v.value)) continue;
        const prev = v.prev_value orelse "";
        try extract_added_records(gpa, prev, v.value, inter, participants);
    }
}

fn looks_like_message_var(name: []const u8, val: []const u8) bool {
    assert(name.len > 0);
    assert(val.len <= max_line_scan);
    if (std.mem.indexOf(u8, val, "|->") == null) return false;
    const hints = [_][]const u8{
        "msg",  "net",   "chan",  "inbox", "outbox", "sent",
        "recv", "queue", "pipe",  "pkt",   "packet", "mail",
        "bus",  "wire",  "event", "rpc",   "req",    "resp",
    };
    for (hints) |h| {
        if (contains_ascii_ci(name, h)) return true;
    }
    return std.mem.indexOf(u8, val, "src |->") != null or
        std.mem.indexOf(u8, val, "from |->") != null or
        std.mem.indexOf(u8, val, "sender |->") != null;
}

fn extract_added_records(
    gpa: Allocator,
    prev: []const u8,
    cur: []const u8,
    inter: *StepInteraction,
    participants: *std.ArrayList([]u8),
) !void {
    assert(cur.len <= max_line_scan);
    assert(inter.messages.items.len <= max_messages_per_step);
    var i: usize = 0;
    while (i < cur.len and inter.messages.items.len < max_messages_per_step) : (i += 1) {
        if (cur[i] != '[') continue;
        const end = find_matching_bracket(cur, i) orelse continue;
        const rec = cur[i .. end + 1];
        i = end;
        if (std.mem.indexOf(u8, prev, rec) != null) continue;
        try try_push_record_message(gpa, rec, inter, participants);
    }
}

fn try_push_record_message(
    gpa: Allocator,
    rec: []const u8,
    inter: *StepInteraction,
    participants: *std.ArrayList([]u8),
) !void {
    assert(rec.len >= 2);
    assert(rec[0] == '[' and rec[rec.len - 1] == ']');
    const src_keys = [_][]const u8{ "src", "from", "sender", "source", "node", "pid", "client" };
    const dst_keys = [_][]const u8{ "dst", "to", "dest", "receiver", "target", "server" };
    const lbl_keys = [_][]const u8{ "type", "mtype", "kind", "tag", "msg", "op", "val", "bal" };

    const from_raw = find_record_field_any(rec, &src_keys);
    const to_raw = find_record_field_any(rec, &dst_keys);
    if (from_raw == null and to_raw == null) return;
    const from = trim_quotes(from_raw orelse to_raw.?);
    const to = trim_quotes(to_raw orelse from_raw.?);
    if (from.len == 0 or to.len == 0) return;

    const lbl_raw = find_record_field_any(rec, &lbl_keys) orelse "";
    const lbl = trim_quotes(lbl_raw);
    try add_participant(gpa, participants, from);
    try add_participant(gpa, participants, to);

    const owned_from = try gpa.dupe(u8, from);
    errdefer gpa.free(owned_from);
    const owned_to = try gpa.dupe(u8, to);
    errdefer gpa.free(owned_to);
    const owned_lbl = try gpa.dupe(u8, lbl);
    errdefer gpa.free(owned_lbl);
    try inter.messages.append(gpa, .{ .from = owned_from, .to = owned_to, .label = owned_lbl });
}

fn detect_step_actor(
    gpa: Allocator,
    st: *const TraceStep,
    participants: *std.ArrayList([]u8),
) !?[]u8 {
    assert(st.state_num >= 1);
    assert(participants.items.len <= max_participants);
    if (extract_first_action_param(st.action_short)) |p| {
        try add_participant(gpa, participants, p);
        return try gpa.dupe(u8, p);
    }
    for (st.vars.items) |v| {
        if (!v.changed) continue;
        if (find_changed_fcn_key(v.prev_value orelse "", v.value)) |key| {
            try add_participant(gpa, participants, key);
            return try gpa.dupe(u8, key);
        }
    }
    return null;
}

fn extract_first_action_param(short: []const u8) ?[]const u8 {
    assert(short.len <= max_line_scan);
    const lp = std.mem.indexOfScalar(u8, short, '(') orelse return null;
    const rp = std.mem.indexOfScalarPos(u8, short, lp + 1, ')') orelse return null;
    if (rp <= lp + 1) return null;
    const inside = short[lp + 1 .. rp];
    const comma = std.mem.indexOfScalar(u8, inside, ',') orelse inside.len;
    const tok = trim_quotes(std.mem.trim(u8, inside[0..comma], " \t"));
    if (tok.len == 0 or tok.len > 32) return null;
    assert(tok.len <= 32);
    return tok;
}

fn find_changed_fcn_key(prev: []const u8, cur: []const u8) ?[]const u8 {
    assert(prev.len <= max_line_scan);
    assert(cur.len <= max_line_scan);
    if (std.mem.indexOf(u8, cur, ":>") == null) return null;
    var it = std.mem.splitSequence(u8, cur, "@@");
    var count: usize = 0;
    while (it.next()) |raw_part| : (count += 1) {
        if (count >= 64) break;
        const part = std.mem.trim(u8, raw_part, " ()\t");
        const arrow = std.mem.indexOf(u8, part, ":>") orelse continue;
        if (std.mem.indexOf(u8, prev, part) != null) continue;
        const key = trim_quotes(std.mem.trim(u8, part[0..arrow], " ()\t"));
        if (key.len > 0 and key.len <= 32) return key;
    }
    return null;
}

fn add_participant(gpa: Allocator, list: *std.ArrayList([]u8), name: []const u8) !void {
    assert(name.len > 0);
    assert(list.items.len <= max_participants);
    for (list.items) |existing| {
        if (std.mem.eql(u8, existing, name)) return;
    }
    if (list.items.len >= max_participants) return;
    try list.append(gpa, try gpa.dupe(u8, name));
}

fn find_matching_bracket(s: []const u8, open_idx: usize) ?usize {
    assert(open_idx < s.len);
    assert(s[open_idx] == '[');
    var depth: u32 = 0;
    var in_str = false;
    var i = open_idx;
    while (i < s.len) : (i += 1) {
        const c = s[i];
        if (in_str) {
            if (c == '\\' and i + 1 < s.len) {
                i += 1;
            } else if (c == '"') {
                in_str = false;
            }
            continue;
        }
        if (c == '"') {
            in_str = true;
        } else if (c == '[') {
            depth += 1;
        } else if (c == ']') {
            depth -= 1;
            if (depth == 0) return i;
        }
    }
    return null;
}

fn find_record_field_any(rec: []const u8, keys: []const []const u8) ?[]const u8 {
    assert(rec.len >= 2);
    assert(keys.len > 0);
    for (keys) |k| {
        if (find_record_field(rec, k)) |v| return v;
    }
    return null;
}

fn find_record_field(rec: []const u8, key: []const u8) ?[]const u8 {
    assert(rec.len >= 2);
    assert(key.len > 0);
    const inner = rec[1 .. rec.len - 1];
    var i: usize = 0;
    while (i < inner.len) {
        while (i < inner.len and
            (inner[i] == ' ' or inner[i] == ',' or inner[i] == '\t')) : (i += 1)
        {}
        const start = i;
        while (i < inner.len and is_ident_char(inner[i])) : (i += 1) {}
        const fname = inner[start..i];
        while (i < inner.len and inner[i] == ' ') : (i += 1) {}
        if (!std.mem.startsWith(u8, inner[i..], "|->")) {
            i = skip_to_next_comma(inner, i);
            continue;
        }
        i += 3;
        while (i < inner.len and inner[i] == ' ') : (i += 1) {}
        const vstart = i;
        const vend = skip_to_next_comma(inner, i);
        const val = std.mem.trim(u8, inner[vstart..vend], " \t");
        if (std.mem.eql(u8, fname, key)) return val;
        i = vend;
    }
    return null;
}

fn skip_to_next_comma(s: []const u8, start: usize) usize {
    assert(start <= s.len);
    assert(s.len <= max_line_scan);
    var depth: i32 = 0;
    var in_str = false;
    var i = start;
    while (i < s.len) : (i += 1) {
        const c = s[i];
        if (in_str) {
            if (c == '\\' and i + 1 < s.len) {
                i += 1;
            } else if (c == '"') {
                in_str = false;
            }
            continue;
        }
        if (c == '"') {
            in_str = true;
        } else if (c == '[' or c == '(' or c == '{') {
            depth += 1;
        } else if (c == ']' or c == ')' or c == '}') {
            if (depth > 0) depth -= 1;
        } else if (c == ',' and depth == 0) {
            return i;
        }
    }
    return s.len;
}

// ==================================================================== SVG Timeline Exporter

const Palette = struct {
    bg: []const u8,
    card_bg: []const u8,
    card_header: []const u8,
    border: []const u8,
    text: []const u8,
    muted: []const u8,
    init_accent: []const u8,
    diff_bg: []const u8,
    diff_accent: []const u8,
    viol_accent: []const u8,
    viol_bg: []const u8,
    lasso_accent: []const u8,
    pill_bg: []const u8,
    arrow: []const u8,
};

fn theme_palette(theme: SvgTheme) Palette {
    const dark_pal: Palette = .{
        .bg = "#0d1117",
        .card_bg = "#161b22",
        .card_header = "#1f2630",
        .border = "#30363d",
        .text = "#e6edf3",
        .muted = "#8b949e",
        .init_accent = "#58a6ff",
        .diff_bg = "#2b2111",
        .diff_accent = "#f0b429",
        .viol_accent = "#f85149",
        .viol_bg = "#2d1619",
        .lasso_accent = "#bc8cff",
        .pill_bg = "#21262d",
        .arrow = "#6e7681",
    };
    const light_pal: Palette = .{
        .bg = "#f8fafc",
        .card_bg = "#ffffff",
        .card_header = "#f1f5f9",
        .border = "#cbd5e1",
        .text = "#0f172a",
        .muted = "#64748b",
        .init_accent = "#2563eb",
        .diff_bg = "#fef9c3",
        .diff_accent = "#b45309",
        .viol_accent = "#dc2626",
        .viol_bg = "#fee2e2",
        .lasso_accent = "#7c3aed",
        .pill_bg = "#e2e8f0",
        .arrow = "#94a3b8",
    };
    const pal = if (theme == .dark) dark_pal else light_pal;
    assert(pal.bg[0] == '#');
    assert(pal.text[0] == '#');
    return pal;
}

const CardLayout = struct {
    y: u32,
    height: u32,
};

/// Pure WASM-safe helper: parses `trace_text` and renders a self-contained dark/light vector SVG
/// timeline diagram of the counterexample trace. Caller owns the returned slice.
pub fn format_svg_from_text(
    gpa: Allocator,
    trace_text: []const u8,
    meta: TraceMeta,
    opts: SvgOptions,
) ![]u8 {
    assert(opts.max_value_len >= 8);
    assert(trace_text.len <= 64 * 1024 * 1024);
    var parsed = try parse_trace(gpa, trace_text, meta);
    defer parsed.deinit(gpa);
    return format_svg(gpa, &parsed, opts);
}

/// Renders a self-contained vector SVG timeline diagram with highlighted variable diffs and lasso
/// cycle arcs. Zero external fonts or scripts.
pub fn format_svg(gpa: Allocator, trace: *const ParsedTrace, opts: SvgOptions) ![]u8 {
    assert(opts.max_value_len >= 8);
    assert(trace.steps.items.len <= max_trace_steps);
    const pal = theme_palette(opts.theme);
    const has_rail = trace.loop_to != null or trace.stuttering;
    const card_x: u32 = 28;
    const card_w: u32 = 704;
    const total_w: u32 = if (has_rail) card_x + card_w + 176 else card_x + card_w + 28;

    var cards: std.ArrayList(CardLayout) = .empty;
    defer cards.deinit(gpa);
    const total_h = try compute_svg_layout(gpa, trace, &cards);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try write_svg_preamble(gpa, &out, total_w, total_h, pal, trace);
    try write_svg_banner(gpa, &out, total_w, pal, trace);

    if (trace.steps.items.len == 0) {
        try write_svg_ok_card(gpa, &out, card_x, 96, card_w, pal);
    } else {
        for (trace.steps.items, 0..) |*st, idx| {
            const c = cards.items[idx];
            const is_last = idx + 1 == trace.steps.items.len;
            const is_viol = is_last and is_violation_status(trace.status);
            const is_lasso = if (trace.loop_to) |lt| lt == st.state_num else false;
            try write_svg_step_card(
                gpa,
                &out,
                st,
                idx,
                card_x,
                c.y,
                card_w,
                c.height,
                is_viol,
                is_lasso,
                pal,
                opts,
            );
            if (idx + 1 < trace.steps.items.len) {
                const nxt = &trace.steps.items[idx + 1];
                try write_svg_connector(
                    gpa,
                    &out,
                    card_x + card_w / 2,
                    c.y + c.height,
                    cards.items[idx + 1].y,
                    nxt.action_short,
                    pal,
                );
            }
        }
        try write_svg_lasso_or_stutter(gpa, &out, trace, cards.items, card_x + card_w, pal);
    }
    try out.appendSlice(gpa, "</svg>\n");
    assert(std.mem.startsWith(u8, out.items, "<svg "));
    return out.toOwnedSlice(gpa);
}

fn compute_svg_layout(
    gpa: Allocator,
    trace: *const ParsedTrace,
    cards: *std.ArrayList(CardLayout),
) !u32 {
    assert(cards.items.len == 0);
    assert(trace.steps.items.len <= max_trace_steps);
    if (trace.steps.items.len == 0) return 210;
    var y: u32 = 96;
    const gap: u32 = 44;
    for (trace.steps.items) |*st| {
        const rows: u32 = @max(@as(u32, 1), @as(u32, @intCast(st.vars.items.len)));
        const h: u32 = 42 + rows * 24 + 14;
        try cards.append(gpa, .{ .y = y, .height = h });
        y += h + gap;
    }
    return y + 16;
}

fn write_svg_preamble(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    w: u32,
    h: u32,
    pal: Palette,
    trace: *const ParsedTrace,
) !void {
    assert(w >= 200);
    assert(h >= 120);
    try out.print(
        gpa,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {d} {d}\" " ++
            "width=\"{d}\" height=\"{d}\" role=\"img\" aria-label=\"TLA+ Trace Diagram\">\n",
        .{ w, h, w, h },
    );
    try out.appendSlice(gpa, "<defs>\n");
    try out.print(
        gpa,
        "  <marker id=\"arrow\" viewBox=\"0 0 10 10\" refX=\"9\" refY=\"5\" " ++
            "markerWidth=\"7\" markerHeight=\"7\" orient=\"auto-start-reverse\">\n" ++
            "    <path d=\"M 0 1 L 10 5 L 0 9 z\" fill=\"{s}\"/>\n  </marker>\n",
        .{pal.arrow},
    );
    try out.print(
        gpa,
        "  <marker id=\"lasso-arrow\" viewBox=\"0 0 10 10\" refX=\"9\" refY=\"5\" " ++
            "markerWidth=\"8\" markerHeight=\"8\" orient=\"auto-start-reverse\">\n" ++
            "    <path d=\"M 0 1 L 10 5 L 0 9 z\" fill=\"{s}\"/>\n  </marker>\n",
        .{pal.lasso_accent},
    );
    try out.appendSlice(gpa, "</defs>\n<style>\n");
    try out.appendSlice(
        gpa,
        "  .title { font: 700 16px ui-sans-serif, system-ui, -apple-system, sans-serif; }\n" ++
            "  .label { font: 600 12px ui-sans-serif, system-ui, -apple-system, sans-serif; }\n" ++
            "  .meta  { font: 500 11px ui-sans-serif, system-ui, -apple-system, sans-serif; }\n" ++
            "  .mono  { font: 500 12px ui-monospace, SFMono-Regular, Menlo, monospace; }\n" ++
            "</style>\n",
    );
    try out.print(
        gpa,
        "<rect width=\"{d}\" height=\"{d}\" fill=\"{s}\" rx=\"12\"/>\n",
        .{ w, h, pal.bg },
    );
    _ = trace;
}

fn write_svg_banner(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    total_w: u32,
    pal: Palette,
    trace: *const ParsedTrace,
) !void {
    assert(total_w >= 200);
    assert(trace.steps.items.len <= max_trace_steps);
    const title = trace.title orelse "TLA+ Counterexample Trace";
    try out.print(
        gpa,
        "<rect x=\"28\" y=\"18\" width=\"{d}\" height=\"60\" rx=\"10\" " ++
            "fill=\"{s}\" stroke=\"{s}\" stroke-width=\"1\"/>\n",
        .{ total_w - 56, pal.card_bg, pal.border },
    );
    try out.print(gpa, "<text x=\"46\" y=\"44\" class=\"title\" fill=\"{s}\">", .{pal.text});
    try append_xml_escaped(gpa, out, title, 56);
    try out.appendSlice(gpa, "</text>\n");

    const badge = status_badge_text(trace);
    const badge_color = status_badge_color(trace, pal);
    try out.print(
        gpa,
        "<rect x=\"{d}\" y=\"28\" width=\"176\" height=\"24\" rx=\"12\" " ++
            "fill=\"{s}\" fill-opacity=\"0.18\" stroke=\"{s}\" stroke-width=\"1\"/>\n",
        .{ total_w - 220, badge_color, badge_color },
    );
    try out.print(
        gpa,
        "<text x=\"{d}\" y=\"44\" text-anchor=\"middle\" class=\"label\" fill=\"{s}\">",
        .{ total_w - 132, badge_color },
    );
    try append_xml_escaped(gpa, out, badge, 28);
    try out.appendSlice(gpa, "</text>\n");

    try out.print(
        gpa,
        "<text x=\"46\" y=\"64\" class=\"meta\" fill=\"{s}\">{d} state(s)",
        .{ pal.muted, trace.steps.items.len },
    );
    if (trace.violated_name) |vn| {
        try out.appendSlice(gpa, "  |  Violated: ");
        try append_xml_escaped(gpa, out, vn, 44);
    }
    if (trace.loop_to) |lt| {
        try out.print(gpa, "  |  Lasso -&gt; State {d}", .{lt});
    } else if (trace.stuttering) {
        try out.appendSlice(gpa, "  |  Stuttering loop");
    }
    try out.appendSlice(gpa, "</text>\n");
}

fn write_svg_ok_card(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    x: u32,
    y: u32,
    w: u32,
    pal: Palette,
) !void {
    assert(w >= 200);
    assert(y >= 60);
    try out.print(
        gpa,
        "<rect x=\"{d}\" y=\"{d}\" width=\"{d}\" height=\"84\" rx=\"10\" " ++
            "fill=\"{s}\" stroke=\"{s}\" stroke-width=\"1.5\"/>\n",
        .{ x, y, w, pal.card_bg, pal.init_accent },
    );
    try out.print(
        gpa,
        "<text x=\"{d}\" y=\"{d}\" class=\"title\" fill=\"{s}\">" ++
            "Model checking succeeded - no counterexample trace.</text>\n",
        .{ x + 22, y + 48, pal.text },
    );
}

fn write_svg_step_card(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    st: *const TraceStep,
    idx: usize,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    is_viol: bool,
    is_lasso: bool,
    pal: Palette,
    opts: SvgOptions,
) !void {
    assert(st.state_num >= 1);
    assert(h >= 56);
    const accent = if (is_viol)
        pal.viol_accent
    else if (is_lasso)
        pal.lasso_accent
    else if (idx == 0)
        pal.init_accent
    else
        pal.border;

    try out.print(
        gpa,
        "<rect x=\"{d}\" y=\"{d}\" width=\"{d}\" height=\"{d}\" rx=\"10\" " ++
            "fill=\"{s}\" stroke=\"{s}\" stroke-width=\"{s}\"/>\n",
        .{ x, y, w, h, pal.card_bg, accent, if (is_viol or is_lasso) "1.8" else "1" },
    );
    try out.print(
        gpa,
        "<rect x=\"{d}\" y=\"{d}\" width=\"6\" height=\"{d}\" rx=\"3\" fill=\"{s}\"/>\n",
        .{ x, y, h, accent },
    );
    try out.print(
        gpa,
        "<rect x=\"{d}\" y=\"{d}\" width=\"{d}\" height=\"34\" rx=\"8\" fill=\"{s}\"/>\n",
        .{ x + 6, y + 1, w - 7, pal.card_header },
    );
    try out.print(
        gpa,
        "<text x=\"{d}\" y=\"{d}\" class=\"label\" fill=\"{s}\">State {d}: ",
        .{ x + 18, y + 22, pal.text, st.state_num },
    );
    try append_xml_escaped(gpa, out, st.action_short, 48);
    try out.appendSlice(gpa, "</text>\n");

    if (st.location) |loc| {
        try out.print(
            gpa,
            "<text x=\"{d}\" y=\"{d}\" text-anchor=\"end\" class=\"meta\" fill=\"{s}\">",
            .{ x + w - 14, y + 22, pal.muted },
        );
        try append_xml_escaped(gpa, out, loc, 42);
        try out.appendSlice(gpa, "</text>\n");
    }

    try write_svg_step_vars(gpa, out, st, idx, x, y + 42, w, pal, opts);
}

fn write_svg_step_vars(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    st: *const TraceStep,
    idx: usize,
    x: u32,
    start_y: u32,
    w: u32,
    pal: Palette,
    opts: SvgOptions,
) !void {
    assert(st.state_num >= 1);
    assert(opts.max_value_len >= 8);
    if (st.vars.items.len == 0) {
        try out.print(
            gpa,
            "<text x=\"{d}\" y=\"{d}\" class=\"mono\" fill=\"{s}\">(no variables)</text>\n",
            .{ x + 20, start_y + 16, pal.muted },
        );
        return;
    }
    for (st.vars.items, 0..) |v, k| {
        const ry = start_y + @as(u32, @intCast(k)) * 24;
        const highlight = idx > 0 and v.changed;
        if (highlight) {
            try out.print(
                gpa,
                "<rect x=\"{d}\" y=\"{d}\" width=\"{d}\" height=\"21\" rx=\"4\" fill=\"{s}\"/>\n",
                .{ x + 14, ry + 1, w - 28, pal.diff_bg },
            );
        }
        const fg = if (highlight) pal.diff_accent else if (idx == 0) pal.text else pal.muted;
        try out.print(gpa, "<text x=\"{d}\" y=\"{d}\" class=\"mono\" fill=\"{s}\">", .{
            x + 22, ry + 16, fg,
        });
        if (highlight) try out.appendSlice(gpa, "* ");
        try append_xml_escaped(gpa, out, v.name, 26);
        try out.appendSlice(gpa, " = ");
        try append_xml_escaped(gpa, out, v.value, opts.max_value_len);
        if (highlight) {
            if (v.prev_value) |pv| {
                if (pv.len + v.value.len <= opts.max_value_len) {
                    try out.appendSlice(gpa, "  (was ");
                    try append_xml_escaped(gpa, out, pv, 32);
                    try out.append(gpa, ')');
                }
            }
        }
        try out.appendSlice(gpa, "</text>\n");
    }
}

fn write_svg_connector(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    cx: u32,
    y1: u32,
    y2: u32,
    action: []const u8,
    pal: Palette,
) !void {
    assert(y2 > y1);
    assert(cx > 20);
    const mid = (y1 + y2) / 2;
    try out.print(
        gpa,
        "<line x1=\"{d}\" y1=\"{d}\" x2=\"{d}\" y2=\"{d}\" stroke=\"{s}\" " ++
            "stroke-width=\"1.8\" marker-end=\"url(#arrow)\"/>\n",
        .{ cx, y1 + 2, cx, y2 - 3, pal.arrow },
    );
    const raw_w: u32 = @as(u32, @intCast(action.len)) * 8 + 24;
    const pill_w: u32 = @min(@as(u32, 260), @max(@as(u32, 92), raw_w));
    try out.print(
        gpa,
        "<rect x=\"{d}\" y=\"{d}\" width=\"{d}\" height=\"20\" rx=\"10\" " ++
            "fill=\"{s}\" stroke=\"{s}\" stroke-width=\"1\"/>\n",
        .{ cx - pill_w / 2, mid - 10, pill_w, pal.pill_bg, pal.border },
    );
    try out.print(
        gpa,
        "<text x=\"{d}\" y=\"{d}\" text-anchor=\"middle\" class=\"meta\" fill=\"{s}\">",
        .{ cx, mid + 4, pal.text },
    );
    try append_xml_escaped(gpa, out, action, 30);
    try out.appendSlice(gpa, "</text>\n");
}

fn write_svg_lasso_or_stutter(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    trace: *const ParsedTrace,
    cards: []const CardLayout,
    right_edge: u32,
    pal: Palette,
) !void {
    assert(cards.len == trace.steps.items.len);
    assert(cards.len > 0);
    const last_card = cards[cards.len - 1];
    const y_from = last_card.y + last_card.height / 2;
    const rail_x = right_edge + 54;

    if (trace.loop_to) |lt| {
        const target_idx = find_state_index(trace, lt) orelse 0;
        const target_card = cards[target_idx];
        const y_to = target_card.y + target_card.height / 2;
        try out.print(
            gpa,
            "<path d=\"M {d} {d} L {d} {d} L {d} {d} L {d} {d}\" fill=\"none\" " ++
                "stroke=\"{s}\" stroke-width=\"2.2\" stroke-dasharray=\"6 4\" " ++
                "marker-end=\"url(#lasso-arrow)\"/>\n",
            .{
                right_edge + 2,   y_from, rail_x,         y_from,
                rail_x,           y_to,   right_edge + 5, y_to,
                pal.lasso_accent,
            },
        );
        const mid_y = (y_from + y_to) / 2;
        try out.print(
            gpa,
            "<rect x=\"{d}\" y=\"{d}\" width=\"112\" height=\"26\" rx=\"6\" " ++
                "fill=\"{s}\" stroke=\"{s}\" stroke-width=\"1.2\"/>\n",
            .{ rail_x - 10, mid_y - 13, pal.card_bg, pal.lasso_accent },
        );
        try out.print(
            gpa,
            "<text x=\"{d}\" y=\"{d}\" text-anchor=\"middle\" class=\"meta\" fill=\"{s}\">" ++
                "Back to S{d}</text>\n",
            .{ rail_x + 46, mid_y + 4, pal.lasso_accent, lt },
        );
    } else if (trace.stuttering) {
        try out.print(
            gpa,
            "<path d=\"M {d} {d} C {d} {d}, {d} {d}, {d} {d}\" fill=\"none\" " ++
                "stroke=\"{s}\" stroke-width=\"2.2\" stroke-dasharray=\"5 4\" " ++
                "marker-end=\"url(#lasso-arrow)\"/>\n",
            .{
                right_edge + 2,   y_from + 12, rail_x + 20,    y_from + 26,
                rail_x + 20,      y_from - 26, right_edge + 5, y_from - 12,
                pal.lasso_accent,
            },
        );
        try out.print(
            gpa,
            "<text x=\"{d}\" y=\"{d}\" class=\"meta\" fill=\"{s}\">Stuttering</text>\n",
            .{ rail_x + 12, y_from + 4, pal.lasso_accent },
        );
    }
}

fn find_state_index(trace: *const ParsedTrace, state_num: u32) ?usize {
    assert(state_num >= 1);
    assert(trace.steps.items.len <= max_trace_steps);
    for (trace.steps.items, 0..) |st, i| {
        if (st.state_num == state_num) return i;
    }
    return null;
}

fn status_badge_text(trace: *const ParsedTrace) []const u8 {
    assert(trace.steps.items.len <= max_trace_steps);
    const label: []const u8 = switch (trace.status) {
        .ok => "MODEL CHECKING OK",
        .invariant => "INVARIANT VIOLATED",
        .deadlock => "DEADLOCK REACHED",
        .property => if (trace.loop_to != null or trace.stuttering)
            "LIVENESS LASSO"
        else
            "PROPERTY VIOLATED",
        .action_property => "ACTION VIOLATED",
        .assertion => "ASSERTION FAILED",
        else => "COUNTEREXAMPLE",
    };
    assert(label.len > 0);
    return label;
}

fn status_badge_color(trace: *const ParsedTrace, pal: Palette) []const u8 {
    assert(pal.init_accent[0] == '#');
    assert(pal.viol_accent[0] == '#');
    return switch (trace.status) {
        .ok => pal.init_accent,
        .property => if (trace.loop_to != null or trace.stuttering)
            pal.lasso_accent
        else
            pal.viol_accent,
        else => pal.viol_accent,
    };
}

// ==================================================================== SVG.tla / AnimView Renderer

/// Returns true when `id` is a TLA+ `SVG.tla` `SVGElem` record (`name`, `attrs`, `children`,
/// `innerText`).
pub fn is_svg_elem_value(pool: *const value.ValuePool, id: ValueId) bool {
    assert(id != value.none);
    assert(pool.empty_tuple != value.none);
    if (pool.tag(id) != .record) return false;
    const name = record_field_val(pool, id, "name") orelse return false;
    if (pool.tag(name) != .str_v) return false;
    if (record_field_val(pool, id, "attrs") == null) return false;
    if (record_field_val(pool, id, "children") == null) return false;
    if (record_field_val(pool, id, "innerText") == null) return false;
    return true;
}

/// Renders a TLA+ `SVG.tla` element tree (`SVGElem` / `SVGDoc`) directly to standalone SVG XML
/// using an explicit bounded stack (zero recursion).
pub fn render_svg_value(
    gpa: Allocator,
    pool: *const value.ValuePool,
    root: ValueId,
    ensure_svg_wrapper: bool,
    out: *std.ArrayList(u8),
) !void {
    assert(root != value.none);
    if (!is_svg_elem_value(pool, root)) return error.InvalidSvgElement;
    const root_name = pool.text_of(record_field_val(pool, root, "name").?);
    const wrap = ensure_svg_wrapper and !std.mem.eql(u8, root_name, "svg");
    if (wrap) {
        try out.appendSlice(
            gpa,
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 800 600\">\n",
        );
    }

    const Frame = struct { elem: ValueId, close: bool, is_root: bool };
    var stack: std.ArrayList(Frame) = .empty;
    defer stack.deinit(gpa);
    try stack.append(gpa, .{ .elem = root, .close = false, .is_root = true });

    var visited: usize = 0;
    while (stack.pop()) |job| {
        if (visited >= max_svg_nodes) return error.SvgTreeTooLarge;
        visited += 1;
        if (!is_svg_elem_value(pool, job.elem)) return error.InvalidSvgElement;
        const name = pool.text_of(record_field_val(pool, job.elem, "name").?);
        if (job.close) {
            try out.print(gpa, "</{s}>", .{name});
            continue;
        }
        try out.print(gpa, "<{s}", .{name});
        const attrs = record_field_val(pool, job.elem, "attrs").?;
        const has_xmlns = try write_svg_elem_attrs(gpa, pool, attrs, out);
        if (job.is_root and std.mem.eql(u8, name, "svg") and !has_xmlns) {
            try out.appendSlice(gpa, " xmlns=\"http://www.w3.org/2000/svg\"");
        }
        try out.append(gpa, '>');
        const inner = record_field_val(pool, job.elem, "innerText").?;
        if (pool.tag(inner) == .str_v) {
            try append_xml_escaped(gpa, out, pool.text_of(inner), max_line_scan);
        }
        try stack.append(gpa, .{ .elem = job.elem, .close = true, .is_root = job.is_root });
        try push_svg_children(gpa, pool, record_field_val(pool, job.elem, "children").?, &stack);
    }
    if (wrap) try out.appendSlice(gpa, "\n</svg>\n");
    assert(out.items.len > 0);
}

fn push_svg_children(
    gpa: Allocator,
    pool: *const value.ValuePool,
    children: ValueId,
    stack: anytype,
) !void {
    assert(children != value.none);
    assert(pool.empty_tuple != value.none);
    if (children == pool.empty_tuple) return;
    if (!pool.is_fcn_like(children)) return error.InvalidSvgElement;
    const len = pool.fcn_len(children);
    var k: u32 = len;
    while (k > 0) {
        k -= 1;
        try stack.append(gpa, .{
            .elem = pool.fcn_val_at(children, k),
            .close = false,
            .is_root = false,
        });
    }
}

fn write_svg_elem_attrs(
    gpa: Allocator,
    pool: *const value.ValuePool,
    attrs: ValueId,
    out: *std.ArrayList(u8),
) !bool {
    assert(attrs != value.none);
    assert(pool.empty_tuple != value.none);
    var saw_xmlns = false;
    if (attrs == pool.empty_tuple) return false;
    const t = pool.tag(attrs);
    if (t == .record) {
        const n = pool.fcn_len(attrs);
        var k: u32 = 0;
        while (k < n) : (k += 1) {
            const key = pool.strings.get(pool.kid(attrs, k));
            if (std.mem.eql(u8, key, "xmlns")) saw_xmlns = true;
            try write_svg_attr_kv(gpa, pool, key, pool.fcn_val_at(attrs, k), out);
        }
        return saw_xmlns;
    }
    if (t == .fcn) {
        const n = pool.fcn_len(attrs);
        var k: u32 = 0;
        while (k < n) : (k += 1) {
            const dom = pool.kid(attrs, k);
            if (pool.tag(dom) != .str_v) continue;
            const key = pool.text_of(dom);
            if (std.mem.eql(u8, key, "xmlns")) saw_xmlns = true;
            try write_svg_attr_kv(gpa, pool, key, pool.fcn_val_at(attrs, k), out);
        }
        return saw_xmlns;
    }
    return false;
}

fn write_svg_attr_kv(
    gpa: Allocator,
    pool: *const value.ValuePool,
    key: []const u8,
    val: ValueId,
    out: *std.ArrayList(u8),
) !void {
    assert(key.len > 0);
    assert(val != value.none);
    try out.append(gpa, ' ');
    for (key) |ch| {
        try out.append(gpa, if (ch == '_') '-' else ch);
    }
    try out.appendSlice(gpa, "=\"");
    if (pool.tag(val) == .str_v) {
        try append_xml_escaped(gpa, out, pool.text_of(val), max_line_scan);
    } else if (pool.tag(val) == .int_v) {
        try out.print(gpa, "{d}", .{pool.int_of(val)});
    } else if (pool.tag(val) == .bool_v) {
        try out.appendSlice(gpa, if (pool.bool_of(val)) "true" else "false");
    }
    try out.append(gpa, '"');
}

fn record_field_val(pool: *const value.ValuePool, rec: ValueId, key: []const u8) ?ValueId {
    assert(rec != value.none);
    assert(key.len > 0);
    if (pool.tag(rec) != .record) return null;
    const n = pool.fcn_len(rec);
    var k: u32 = 0;
    while (k < n) : (k += 1) {
        const name = pool.strings.get(pool.kid(rec, k));
        if (std.mem.eql(u8, name, key)) return pool.fcn_val_at(rec, k);
    }
    return null;
}

/// Checks if `env`'s root module defines a 0-arity `AnimView`, `SVGView`, or `SVG` operator that
/// evaluates to an `SVG.tla` element record. When present, renders all `states` to standalone SVG
/// (or a labeled multi-frame storyboard strip) into `out_svg` and returns `true`.
pub fn try_render_anim_view(
    gpa: Allocator,
    env: *eval.ModelEnv,
    states: []const []const ValueId,
    labels: []const []const u8,
    loop_to: ?u32,
    out_svg: *std.ArrayList(u8),
) !bool {
    assert(env.frozen);
    assert(states.len == labels.len);
    const anim_def = find_anim_view_def(env) orelse return false;
    if (states.len == 0) return false;

    var frames: std.ArrayList([]u8) = .empty;
    defer {
        for (frames.items) |f| gpa.free(f);
        frames.deinit(gpa);
    }
    for (states, 0..) |cur, i| {
        const nxt: ?[]const ValueId = if (i + 1 < states.len)
            states[i + 1]
        else if (loop_to) |lt|
            (if (lt >= 1 and lt <= states.len) states[lt - 1] else null)
        else
            null;
        const pred: eval.Pred = .{
            .name = anim_def.name,
            .node = anim_def.body,
            .env = env.root_env(),
        };
        const v = env.eval_value(pred, cur, nxt) catch {
            env.reset_scratch();
            return false;
        };
        defer env.reset_scratch();
        if (!is_svg_elem_value(&env.pool, v)) return false;
        var frame_buf: std.ArrayList(u8) = .empty;
        errdefer frame_buf.deinit(gpa);
        try render_svg_value(gpa, &env.pool, v, true, &frame_buf);
        try frames.append(gpa, try frame_buf.toOwnedSlice(gpa));
    }
    if (frames.items.len == 1) {
        try out_svg.appendSlice(gpa, frames.items[0]);
        return true;
    }
    try compose_anim_storyboard(gpa, frames.items, labels, loop_to, out_svg);
    return true;
}

fn find_anim_view_def(env: *const eval.ModelEnv) ?ast.DefNode {
    assert(env.frozen);
    assert(env.root_module < env.store.modules.items.len);
    const candidates = [_][]const u8{ "AnimView", "SVGView", "SVGDocView" };
    const mod = env.store.modules.items[env.root_module];
    const defs = ast.AstStore.get_slice(ast.DefId, &env.store.def_ids, mod.defs);
    for (candidates) |cand| {
        for (defs) |did| {
            const d = env.def_of(did);
            if (env.def_params(did).len != 0 or d.body == invalid) continue;
            if (std.mem.eql(u8, env.name_text(d.name), cand)) return d;
        }
    }
    return null;
}

fn compose_anim_storyboard(
    gpa: Allocator,
    frames: []const []u8,
    labels: []const []const u8,
    loop_to: ?u32,
    out: *std.ArrayList(u8),
) !void {
    assert(frames.len >= 2);
    assert(frames.len == labels.len);
    const frame_w: u32 = 360;
    const frame_h: u32 = 270;
    const cols: u32 = @min(@as(u32, 3), @as(u32, @intCast(frames.len)));
    const rows: u32 = @intCast((frames.len + cols - 1) / cols);
    const total_w: u32 = 24 + cols * (frame_w + 20);
    const total_h: u32 = 64 + rows * (frame_h + 44) + 16;

    try out.print(
        gpa,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {d} {d}\" " ++
            "width=\"{d}\" height=\"{d}\">\n" ++
            "<rect width=\"{d}\" height=\"{d}\" fill=\"#0d1117\" rx=\"12\"/>\n" ++
            "<text x=\"24\" y=\"38\" fill=\"#e6edf3\" " ++
            "font-family=\"ui-sans-serif, system-ui, sans-serif\" font-size=\"16\" " ++
            "font-weight=\"700\">TLA+ AnimView Storyboard ({d} frames)",
        .{ total_w, total_h, total_w, total_h, total_w, total_h, frames.len },
    );
    if (loop_to) |lt| try out.print(gpa, "  |  Lasso -&gt; State {d}", .{lt});
    try out.appendSlice(gpa, "</text>\n");

    for (frames, 0..) |svg_str, i| {
        const col: u32 = @intCast(i % cols);
        const row: u32 = @intCast(i / cols);
        const x: u32 = 24 + col * (frame_w + 20);
        const y: u32 = 64 + row * (frame_h + 44);
        try out.print(
            gpa,
            "<rect x=\"{d}\" y=\"{d}\" width=\"{d}\" height=\"{d}\" rx=\"8\" " ++
                "fill=\"#161b22\" stroke=\"#30363d\"/>\n" ++
                "<text x=\"{d}\" y=\"{d}\" fill=\"#e6edf3\" " ++
                "font-family=\"ui-sans-serif, system-ui, sans-serif\" font-size=\"12\" " ++
                "font-weight=\"600\">State {d}: ",
            .{ x, y, frame_w, frame_h + 28, x + 10, y + 18, i + 1 },
        );
        try append_xml_escaped(gpa, out, labels[i], 36);
        try out.appendSlice(gpa, "</text>\n");
        try embed_nested_svg(gpa, svg_str, x + 4, y + 24, frame_w - 8, frame_h, out);
    }
    try out.appendSlice(gpa, "</svg>\n");
}

fn embed_nested_svg(
    gpa: Allocator,
    raw_svg: []const u8,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    out: *std.ArrayList(u8),
) !void {
    assert(w > 0 and h > 0);
    assert(raw_svg.len > 0);
    if (std.mem.startsWith(u8, raw_svg, "<svg")) {
        try out.print(gpa, "<svg x=\"{d}\" y=\"{d}\" width=\"{d}\" height=\"{d}\"", .{
            x, y, w, h,
        });
        try out.appendSlice(gpa, raw_svg[4..]);
        try out.append(gpa, '\n');
    } else {
        try out.print(gpa, "<svg x=\"{d}\" y=\"{d}\" width=\"{d}\" height=\"{d}\">{s}</svg>\n", .{
            x, y, w, h, raw_svg,
        });
    }
}

// ---- Optional native spec AnimView + file export helpers (disabled on wasm32/freestanding) ----

const has_native_io = builtin.cpu.arch != .wasm32 and builtin.os.tag != .freestanding;

/// Attempts to load `spec_path` + `cfg_path` and render its `AnimView` operator across the
/// counterexample states (or the first initial state when `trace_text == null`). Returns `null`
/// when the spec has no `AnimView` operator or cannot be hydrated cleanly.
pub fn try_render_spec_anim_svg(
    gpa: Allocator,
    io: std.Io,
    spec_path: []const u8,
    cfg_path: ?[]const u8,
    library_dirs: []const []const u8,
    trace_text: ?[]const u8,
    meta: TraceMeta,
) !?[]u8 {
    assert(spec_path.len > 0);
    assert(library_dirs.len <= 64);
    if (comptime !has_native_io) return null;

    var strings: intern.StringPool = undefined;
    try strings.init_in_place(gpa);
    defer strings.deinit(gpa);
    var store: ast.AstStore = undefined;
    store.init_in_place();
    defer store.deinit(gpa);
    var cfg: ast.CfgSpec = undefined;
    cfg.init_in_place();
    defer cfg.deinit(gpa);

    var loaded: module_loader.Loaded = undefined;
    var load_diag: module_loader.LoadDiagnostic = .{};
    defer load_diag.deinit(gpa);
    module_loader.load_diag_opts(gpa, io, &strings, &store, spec_path, &loaded, &load_diag, .{
        .library_dirs = library_dirs,
    }) catch return null;
    defer loaded.deinit(gpa);

    if (cfg_path) |cp| {
        const cfg_src = read_file_native(gpa, io, cp) catch null;
        if (cfg_src) |cs| {
            defer gpa.free(cs);
            var cfg_diag: cfg_parser.Diagnostic = .{};
            cfg_parser.parse_diagnostic(gpa, &strings, cs, &cfg, &cfg_diag) catch return null;
        }
    }
    var env: eval.ModelEnv = undefined;
    eval.ModelEnv.init_in_place_io(&env, gpa, &strings, &store, loaded.root, &cfg, null, io) catch
        return null;
    defer env.deinit();
    if (find_anim_view_def(&env) == null) return null;

    return try render_hydrated_anim_svg(gpa, &env, trace_text, meta);
}

fn render_hydrated_anim_svg(
    gpa: Allocator,
    env: *eval.ModelEnv,
    trace_text: ?[]const u8,
    meta: TraceMeta,
) !?[]u8 {
    assert(env.frozen);
    assert(env.var_count() <= 4096);
    var states: std.ArrayList([]ValueId) = .empty;
    defer {
        for (states.items) |row| gpa.free(row);
        states.deinit(gpa);
    }
    var labels: std.ArrayList([]const u8) = .empty;
    defer labels.deinit(gpa);

    var parsed: ParsedTrace = .{};
    defer parsed.deinit(gpa);
    if (trace_text) |txt| {
        parsed = try parse_trace(gpa, txt, meta);
        try hydrate_trace_states(gpa, env, &parsed, &states, &labels);
    }
    if (states.items.len == 0) {
        var init_rows: std.ArrayList(ValueId) = .empty;
        defer init_rows.deinit(gpa);
        env.eval_init(&init_rows) catch return null;
        const n = env.var_count();
        if (n == 0 or init_rows.items.len < n) return null;
        const row = try promote_row(gpa, env, init_rows.items[0..n]);
        try states.append(gpa, row);
        try labels.append(gpa, "Initial predicate");
        env.reset_scratch();
    }
    var out_svg: std.ArrayList(u8) = .empty;
    errdefer out_svg.deinit(gpa);
    const rendered = try try_render_anim_view(
        gpa,
        env,
        states.items,
        labels.items,
        parsed.loop_to,
        &out_svg,
    );
    if (!rendered) {
        out_svg.deinit(gpa);
        return null;
    }
    return try out_svg.toOwnedSlice(gpa);
}

fn hydrate_trace_states(
    gpa: Allocator,
    env: *eval.ModelEnv,
    parsed: *const ParsedTrace,
    states: *std.ArrayList([]ValueId),
    labels: *std.ArrayList([]const u8),
) !void {
    assert(env.frozen);
    assert(states.items.len == 0);
    const n = env.var_count();
    if (n == 0 or parsed.steps.items.len == 0) return;

    var init_rows: std.ArrayList(ValueId) = .empty;
    defer init_rows.deinit(gpa);
    env.eval_init(&init_rows) catch return;
    const first_idx = find_matching_row(gpa, env, init_rows.items, &parsed.steps.items[0]) orelse {
        env.reset_scratch();
        return;
    };
    const row0 = try promote_row(gpa, env, init_rows.items[first_idx * n .. (first_idx + 1) * n]);
    try states.append(gpa, row0);
    try labels.append(gpa, parsed.steps.items[0].action_short);
    env.reset_scratch();

    var succ_rows: std.ArrayList(ValueId) = .empty;
    defer succ_rows.deinit(gpa);
    var succ_acts: std.ArrayList(u32) = .empty;
    defer succ_acts.deinit(gpa);

    var i: usize = 1;
    while (i < parsed.steps.items.len) : (i += 1) {
        succ_rows.clearRetainingCapacity();
        succ_acts.clearRetainingCapacity();
        env.eval_next(states.items[i - 1], &succ_rows, &succ_acts) catch break;
        const m = find_matching_row(gpa, env, succ_rows.items, &parsed.steps.items[i]) orelse {
            env.reset_scratch();
            break;
        };
        const r = try promote_row(gpa, env, succ_rows.items[m * n .. (m + 1) * n]);
        try states.append(gpa, r);
        try labels.append(gpa, parsed.steps.items[i].action_short);
        env.reset_scratch();
    }
}

fn promote_row(gpa: Allocator, env: *eval.ModelEnv, raw: []const ValueId) ![]ValueId {
    assert(raw.len == env.var_count());
    assert(raw.len > 0);
    const out = try gpa.alloc(ValueId, raw.len);
    errdefer gpa.free(out);
    for (raw, 0..) |v, k| out[k] = try env.pool.promote(v);
    return out;
}

fn find_matching_row(
    gpa: Allocator,
    env: *eval.ModelEnv,
    rows: []const ValueId,
    step: *const TraceStep,
) ?usize {
    const n = env.var_count();
    assert(n > 0);
    assert(rows.len % n == 0);
    const count = rows.len / n;
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(gpa);
    var r: usize = 0;
    while (r < count) : (r += 1) {
        var all_ok = true;
        for (env.vars.items, 0..) |vname, k| {
            const want = step.find_var(env.name_text(vname)) orelse continue;
            buf.clearRetainingCapacity();
            env.pool.format_value(rows[r * n + k], &buf) catch {
                all_ok = false;
                break;
            };
            if (!std.mem.eql(u8, buf.items, want.value)) {
                all_ok = false;
                break;
            }
        }
        if (all_ok) return r;
    }
    return null;
}

fn read_file_native(gpa: Allocator, io: std.Io, path: []const u8) ![]u8 {
    assert(path.len > 0);
    assert(has_native_io);
    const dir_path = std.fs.path.dirname(path) orelse ".";
    const base = std.fs.path.basename(path);
    var dir = if (std.fs.path.isAbsolute(dir_path))
        try std.Io.Dir.openDirAbsolute(io, dir_path, .{})
    else
        try std.Io.Dir.cwd().openDir(io, dir_path, .{});
    defer dir.close(io);
    return dir.readFileAlloc(io, base, gpa, .limited(4 * 1024 * 1024));
}

// ==================================================================== Text & Escaping Utilities

fn is_violation_status(st: types.CheckStatus) bool {
    const viol = switch (st) {
        .invariant, .deadlock, .property, .action_property, .assertion => true,
        else => false,
    };
    assert(st != .ok or !viol);
    return viol;
}

fn is_ident_char(c: u8) bool {
    const ok = std.ascii.isAlphanumeric(c) or c == '_';
    assert(!ok or c >= '0');
    return ok;
}

fn trim_quotes(s: []const u8) []const u8 {
    assert(s.len <= max_line_scan);
    const t = std.mem.trim(u8, s, " \t");
    if (t.len >= 2 and t[0] == '"' and t[t.len - 1] == '"') {
        assert(t.len - 2 <= t.len);
        return t[1 .. t.len - 1];
    }
    return t;
}

fn contains_ascii_ci(haystack: []const u8, needle: []const u8) bool {
    assert(needle.len > 0);
    assert(haystack.len <= max_line_scan);
    if (needle.len > haystack.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

fn append_mermaid_id(gpa: Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    assert(s.len > 0);
    const start = out.items.len;
    if (!std.ascii.isAlphabetic(s[0])) try out.append(gpa, 'P');
    for (s) |c| {
        if (std.ascii.isAlphanumeric(c) or c == '_') {
            try out.append(gpa, c);
        } else {
            try out.append(gpa, '_');
        }
    }
    assert(out.items.len > start);
}

fn append_mermaid_text(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    s: []const u8,
    max_len: usize,
) !void {
    assert(max_len >= 4);
    const start = out.items.len;
    const lim = @min(s.len, max_len);
    for (s[0..lim]) |c| {
        switch (c) {
            '\n', '\r', '\t' => try out.append(gpa, ' '),
            '"' => try out.append(gpa, '\''),
            ';' => try out.append(gpa, ','),
            else => try out.append(gpa, c),
        }
    }
    if (s.len > max_len) try out.appendSlice(gpa, "...");
    assert(out.items.len >= start);
}

fn append_xml_escaped(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    s: []const u8,
    max_len: usize,
) !void {
    assert(max_len >= 4);
    const start = out.items.len;
    const lim = @min(s.len, max_len);
    for (s[0..lim]) |c| {
        switch (c) {
            '&' => try out.appendSlice(gpa, "&amp;"),
            '<' => try out.appendSlice(gpa, "&lt;"),
            '>' => try out.appendSlice(gpa, "&gt;"),
            '"' => try out.appendSlice(gpa, "&quot;"),
            '\'' => try out.appendSlice(gpa, "&#39;"),
            '\n', '\r', '\t' => try out.append(gpa, ' '),
            else => try out.append(gpa, c),
        }
    }
    if (s.len > max_len) try out.appendSlice(gpa, "...");
    assert(out.items.len >= start);
}

// ==================================================================== Unit Tests

const testing = std.testing;

test "trace_viz: parses safety trace, computes diffs, and emits Mermaid stateDiagram-v2" {
    const gpa = testing.allocator;
    const raw =
        \\State 1: <Initial predicate>
        \\/\ x = 0
        \\/\ y = "idle"
        \\
        \\State 2: <Inc line 8, col 1 to line 9, col 15 of module Counter>
        \\/\ x = 1
        \\/\ y = "idle"
        \\
        \\State 3: <Crash line 11, col 1 to line 12, col 18 of module Counter>
        \\/\ x = 2
        \\/\ y = "boom"
    ;
    var parsed = try parse_trace(gpa, raw, .{
        .status = .invariant,
        .violated_name = "Inv",
        .title = "Counter",
    });
    defer parsed.deinit(gpa);
    try testing.expectEqual(@as(usize, 3), parsed.steps.items.len);
    try testing.expectEqualStrings("Inc", parsed.steps.items[1].action_short);
    try testing.expect(parsed.steps.items[1].find_var("x").?.changed);
    try testing.expect(!parsed.steps.items[1].find_var("y").?.changed);
    try testing.expectEqualStrings("0", parsed.steps.items[1].find_var("x").?.prev_value.?);

    const mmd = try format_mermaid(gpa, &parsed, .{ .style = .state });
    defer gpa.free(mmd);
    try testing.expect(std.mem.indexOf(u8, mmd, "stateDiagram-v2") != null);
    try testing.expect(std.mem.indexOf(u8, mmd, "S1 --> S2: Inc") != null);
    try testing.expect(std.mem.indexOf(u8, mmd, "S2 : * x = 0 -> 1") != null);
    try testing.expect(std.mem.indexOf(u8, mmd, "class S3 violation") != null);
}

test "trace_viz: liveness lasso counterexample emits Mermaid back-edge and SVG lasso rail" {
    const gpa = testing.allocator;
    const raw =
        \\State 1: <Initial predicate>
        \\x = 0
        \\
        \\State 2: <Step line 5, col 1 to line 5, col 10 of module Live>
        \\x = 1
        \\
        \\State 3: <Flip line 6, col 1 to line 6, col 10 of module Live>
        \\x = 2
        \\
        \\Back to state 2: <Loop line 7, col 1 to line 7, col 10 of module Live>
    ;
    const meta: TraceMeta = .{
        .status = .property,
        .violated_name = "EventuallyDone",
        .loop_to = 1,
    };
    const mmd = try format_mermaid_from_text(gpa, raw, meta, .{ .style = .state });
    defer gpa.free(mmd);
    try testing.expect(std.mem.indexOf(u8, mmd, "S3 --> S2: Back to State 2 (Loop)") != null);
    try testing.expect(std.mem.indexOf(u8, mmd, "class S2 lasso") != null);

    const svg_dark = try format_svg_from_text(gpa, raw, meta, .{ .theme = .dark });
    defer gpa.free(svg_dark);
    try testing.expect(std.mem.startsWith(u8, svg_dark, "<svg "));
    try testing.expect(std.mem.endsWith(u8, svg_dark, "</svg>\n"));
    try testing.expect(std.mem.indexOf(u8, svg_dark, "LIVENESS LASSO") != null);
    try testing.expect(std.mem.indexOf(u8, svg_dark, "Back to S2") != null);

    const svg_light = try format_svg_from_text(gpa, raw, meta, .{ .theme = .light });
    defer gpa.free(svg_light);
    try testing.expect(std.mem.indexOf(u8, svg_light, "#f8fafc") != null);
}

test "trace_viz: sequenceDiagram detects message records and process interactions" {
    const gpa = testing.allocator;
    const raw =
        \\State 1: <Initial predicate>
        \\/\ msgs = {}
        \\/\ state = (n1 :> "init" @@ n2 :> "init")
        \\
        \\State 2: <Send(n1, n2) line 10, col 1 to line 12, col 10 of module Proto>
        \\/\ msgs = {[type |-> "Prepare", src |-> "n1", dst |-> "n2"]}
        \\/\ state = (n1 :> "sent" @@ n2 :> "init")
        \\
        \\State 3: <Recv(n2) line 14, col 1 to line 16, col 10 of module Proto>
        \\/\ msgs = {[type |-> "Prepare", src |-> "n1", dst |-> "n2"],
        \\           [type |-> "Ack", src |-> "n2", dst |-> "n1"]}
        \\/\ state = (n1 :> "sent" @@ n2 :> "acked")
    ;
    const seq = try format_mermaid_from_text(
        gpa,
        raw,
        .{ .status = .invariant, .violated_name = "Safety" },
        .{ .style = .sequence },
    );
    defer gpa.free(seq);
    try testing.expect(std.mem.indexOf(u8, seq, "sequenceDiagram") != null);
    try testing.expect(std.mem.indexOf(u8, seq, "participant n1 as n1") != null);
    try testing.expect(std.mem.indexOf(u8, seq, "participant n2 as n2") != null);
    try testing.expect(std.mem.indexOf(u8, seq, "n1->>n2: Send(n1, n2) [Prepare]") != null);
    try testing.expect(std.mem.indexOf(u8, seq, "n2->>n1: Recv(n2) [Ack]") != null);
}

test "trace_viz: diff-trace partial states carry forward unchanged vars and XML escapes safely" {
    const gpa = testing.allocator;
    const raw =
        \\State 1: <Initial predicate>
        \\/\ a = <<1, 2>>
        \\/\ b = "a & b < c"
        \\
        \\State 2: <Step>
        \\a = <<1, 2, 3>>
        \\
        \\State 3: <Idle>
        \\(unchanged)
    ;
    var parsed = try parse_trace(gpa, raw, .{ .status = .deadlock });
    defer parsed.deinit(gpa);
    try testing.expectEqual(@as(usize, 3), parsed.steps.items.len);
    try testing.expectEqualStrings("\"a & b < c\"", parsed.steps.items[1].find_var("b").?.value);
    try testing.expect(!parsed.steps.items[1].find_var("b").?.changed);
    try testing.expectEqual(@as(u32, 0), parsed.steps.items[2].changed_count());

    const svg = try format_svg(gpa, &parsed, .{ .theme = .dark });
    defer gpa.free(svg);
    try testing.expect(std.mem.indexOf(u8, svg, "&lt;&lt;1, 2, 3&gt;&gt;") != null);
    try testing.expect(std.mem.indexOf(u8, svg, "&amp;") != null);
    try testing.expect(std.mem.indexOf(u8, svg, "DEADLOCK REACHED") != null);
}

test "trace_viz: renders SVG.tla element trees and AnimView frames directly to SVG" {
    const gpa = testing.allocator;
    const tla =
        \\---- MODULE AnimDemo ----
        \\EXTENDS Naturals, SVG
        \\VARIABLES x
        \\Init == x = 0
        \\Next == x < 2 /\ x' = x + 1
        \\AnimView == SVGDoc(
        \\  Group(<<Circle(20 + x * 30, 40, 12, [fill |-> "steelblue", stroke_width |-> "2"]),
        \\          Text(10, 80, "step", <<>>)>>, <<>>),
        \\  0, 0, 200, 100, <<>>)
        \\====
    ;
    var strings: intern.StringPool = undefined;
    try strings.init_in_place(gpa);
    defer strings.deinit(gpa);
    var store: ast.AstStore = undefined;
    store.init_in_place();
    defer store.deinit(gpa);
    var cfg: ast.CfgSpec = undefined;
    cfg.init_in_place();
    defer cfg.deinit(gpa);
    var loaded: module_loader.Loaded = undefined;
    var pdiag: parser.Diagnostic = .{};
    try module_loader.load_source(gpa, testing.io, &strings, &store, tla, &loaded, &pdiag);
    defer loaded.deinit(gpa);
    var cdiag: cfg_parser.Diagnostic = .{};
    try cfg_parser.parse_diagnostic(gpa, &strings, "INIT Init\nNEXT Next\n", &cfg, &cdiag);
    var env: eval.ModelEnv = undefined;
    try eval.ModelEnv.init_in_place_io(
        &env,
        gpa,
        &strings,
        &store,
        loaded.root,
        &cfg,
        null,
        testing.io,
    );
    defer env.deinit();

    var s0 = [_]ValueId{try env.pool.promote(try env.pool.mk_int(0))};
    var s1 = [_]ValueId{try env.pool.promote(try env.pool.mk_int(1))};
    const states = [_][]const ValueId{ &s0, &s1 };
    const labels = [_][]const u8{ "Initial predicate", "Next" };

    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);
    const ok = try try_render_anim_view(gpa, &env, &states, &labels, null, &out);
    try testing.expect(ok);
    try testing.expect(std.mem.indexOf(u8, out.items, "AnimView Storyboard (2 frames)") != null);
    try testing.expect(std.mem.indexOf(u8, out.items, "stroke-width=\"2\"") != null);
    try testing.expect(std.mem.indexOf(u8, out.items, "<circle ") != null);
    try testing.expect(std.mem.indexOf(u8, out.items, "<text ") != null);

    var single: std.ArrayList(u8) = .empty;
    defer single.deinit(gpa);
    const ok1 = try try_render_anim_view(gpa, &env, states[0..1], labels[0..1], null, &single);
    try testing.expect(ok1);
    try testing.expect(std.mem.startsWith(u8, single.items, "<svg "));
    try testing.expect(std.mem.indexOf(u8, single.items, "cx=\"20\"") != null);
}
