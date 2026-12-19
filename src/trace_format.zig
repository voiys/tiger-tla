//! Human-readable and JSON renderers for `TraceResult`.

const std = @import("std");
const assert = std.debug.assert;
const trace_types = @import("trace_types.zig");

const Allocator = std.mem.Allocator;
const Error = trace_types.Error;
const TraceOptions = trace_types.TraceOptions;
const TraceResult = trace_types.TraceResult;

pub fn format_result(gpa: Allocator, res: *const TraceResult, opts: TraceOptions) Error![]u8 {
    assert((res.exit_code == 0) == (res.status == .ok));
    assert(res.states_matched <= res.lines_processed or res.lines_processed == 0);
    if (opts.json_output) return format_json(gpa, res);
    return format_text(gpa, res);
}

pub fn format_json(gpa: Allocator, res: *const TraceResult) Error![]u8 {
    assert((res.exit_code == 0) == (res.status == .ok));
    assert(res.states_matched <= res.lines_processed or res.lines_processed == 0);
    return std.json.Stringify.valueAlloc(gpa, .{
        .status = res.status.label(),
        .exit_code = res.exit_code,
        .lines_processed = res.lines_processed,
        .states_matched = res.states_matched,
        .hidden_steps_used = res.hidden_steps_used,
        .stutter_count = res.stutter_count,
        .diverged_line = res.diverged_line,
        .message = res.message,
        .violated_invariant = res.violated_invariant,
        .diffs = res.diffs,
        .candidate_actions = res.candidate_actions,
        .covered_actions = res.covered_actions,
        .missing_actions = res.missing_actions,
        .covered_fields = res.covered_fields,
        .missing_fields = res.missing_fields,
        .matched_prefix = res.matched_prefix,
    }, .{});
}

pub fn format_text(gpa: Allocator, res: *const TraceResult) Error![]u8 {
    assert((res.exit_code == 0) == (res.status == .ok));
    assert(res.states_matched <= res.lines_processed or res.lines_processed == 0);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.print(gpa, "Trace validation: {s} (exit {d})\n", .{
        res.status.label(),
        res.exit_code,
    });
    try out.print(
        gpa,
        "Lines: {d}, matched: {d}, hidden steps: {d}, stutters: {d}\n",
        .{
            res.lines_processed,
            res.states_matched,
            res.hidden_steps_used,
            res.stutter_count,
        },
    );
    if (res.diverged_line > 0) {
        try out.print(gpa, "Diverged at line: {d}\n", .{res.diverged_line});
    }
    if (res.violated_invariant) |inv| {
        try out.print(gpa, "Violated invariant: {s}\n", .{inv});
    }
    if (res.message) |m| try out.print(gpa, "Message: {s}\n", .{m});
    try format_text_details(gpa, res, &out);
    return out.toOwnedSlice(gpa);
}

fn format_text_details(
    gpa: Allocator,
    res: *const TraceResult,
    out: *std.ArrayList(u8),
) Error!void {
    assert(out.items.len > 0);
    assert(res.diffs.len <= std.math.maxInt(u32));
    if (res.diffs.len > 0) {
        try out.appendSlice(gpa, "Variable diffs:\n");
        for (res.diffs) |d| {
            try out.print(gpa, "  - {s}: expected {s}, observed {s}\n", .{
                d.variable,
                d.expected,
                d.observed,
            });
        }
    }
    try append_csv_line(gpa, out, "Candidate actions", res.candidate_actions);
    try append_csv_line(gpa, out, "Covered actions", res.covered_actions);
    try append_csv_line(gpa, out, "Missing actions", res.missing_actions);
    try append_csv_line(gpa, out, "Covered fields", res.covered_fields);
    try append_csv_line(gpa, out, "Missing fields", res.missing_fields);
    if (res.matched_prefix) |p| {
        if (p.len > 0) try out.print(gpa, "Matched prefix:\n{s}", .{p});
    }
}

fn append_csv_line(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    heading: []const u8,
    items: []const []const u8,
) Error!void {
    assert(heading.len > 0);
    assert(items.len <= std.math.maxInt(u32));
    if (items.len == 0) return;
    try out.print(gpa, "{s}: ", .{heading});
    for (items, 0..) |s, k| {
        if (k > 0) try out.appendSlice(gpa, ", ");
        try out.appendSlice(gpa, s);
    }
    try out.append(gpa, '\n');
}
