//! Counterexample trace-text parser for the trace visualizer (`trace_viz.zig`).
const std = @import("std");
const assert = std.debug.assert;
const trace_viz_types = @import("trace_viz_types.zig");

const Allocator = std.mem.Allocator;
const max_trace_steps = trace_viz_types.max_trace_steps;
const max_vars_per_step = trace_viz_types.max_vars_per_step;
const max_line_scan = trace_viz_types.max_line_scan;
const TraceMeta = trace_viz_types.TraceMeta;
const VarEntry = trace_viz_types.VarEntry;
const TraceStep = trace_viz_types.TraceStep;
const ParsedTrace = trace_viz_types.ParsedTrace;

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
        if (find_top_level(trimmed, 0, '=') != null) {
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

/// Index of the first `needle` at or after `start` that is outside brackets and string literals.
pub fn find_top_level(s: []const u8, start: usize, needle: u8) ?usize {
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
        } else if (c == '(' or c == '[' or c == '{') {
            depth += 1;
        } else if (c == ')' or c == ']' or c == '}') {
            if (depth > 0) depth -= 1;
        } else if (c == needle and depth == 0) {
            return i;
        }
    }
    return null;
}

fn parse_var_assignment(gpa: Allocator, text: []const u8, step: *TraceStep) !void {
    assert(step.state_num >= 1);
    assert(step.vars.items.len <= max_vars_per_step);
    if (step.vars.items.len >= max_vars_per_step) return;
    const eq = find_top_level(text, 0, '=') orelse return;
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
