//! Human-readable and JSON renderers for `ObserveResult` (`src/trace_observe.zig`).

const std = @import("std");
const assert = std.debug.assert;
const trace_observe = @import("trace_observe.zig");

const Allocator = std.mem.Allocator;
const ObserveOptions = trace_observe.ObserveOptions;
const ObserveResult = trace_observe.ObserveResult;

pub fn format_result(
    gpa: Allocator,
    res: *const ObserveResult,
    opts: ObserveOptions,
) Allocator.Error![]u8 {
    assert((res.exit_code == 0) == (res.status == .sufficient));
    assert(!res.ambiguous or res.masquerading.len > 0);
    if (opts.json_output) return format_json(gpa, res);
    return format_text(gpa, res);
}

pub fn format_json(gpa: Allocator, res: *const ObserveResult) Allocator.Error![]u8 {
    assert((res.exit_code == 0) == (res.status == .sufficient));
    assert(!res.ambiguous or res.masquerading.len > 0);
    return std.json.Stringify.valueAlloc(gpa, .{
        .status = res.status.label(),
        .exit_code = res.exit_code,
        .ambiguous = res.ambiguous,
        .base_schema = res.base_schema,
        .loggable_fields = res.loggable_fields,
        .candidate_fields = res.candidate_fields,
        .masquerading_traces = res.masquerading,
        .minimal_field_sets = res.minimal_field_sets,
        .recommended_schemas = res.recommended_schemas,
        .message = res.message,
    }, .{});
}

pub fn format_text(gpa: Allocator, res: *const ObserveResult) Allocator.Error![]u8 {
    assert((res.exit_code == 0) == (res.status == .sufficient));
    assert(!res.ambiguous or res.masquerading.len > 0);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.print(gpa, "Observability sufficiency: {s} (exit {d})\n", .{
        res.status.label(),
        res.exit_code,
    });
    try append_field_line(gpa, &out, "Base schema", res.base_schema);
    try append_field_line(gpa, &out, "Loggable fields", res.loggable_fields);
    if (res.message) |m| try out.print(gpa, "Message: {s}\n", .{m});
    try append_witnesses(gpa, &out, res);
    try append_recommendations(gpa, &out, res);
    return out.toOwnedSlice(gpa);
}

fn append_witnesses(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    res: *const ObserveResult,
) Allocator.Error!void {
    assert(out.items.len > 0);
    assert(res.masquerading.len <= 1024);
    if (res.masquerading.len == 0) return;
    try out.print(
        gpa,
        "Masquerading bad histories ({d}):\n",
        .{res.masquerading.len},
    );
    for (res.masquerading) |w| {
        try out.print(
            gpa,
            "  - [{d}] {s}: accepted as legal ({d}/{d} lines, {d} hidden steps)\n",
            .{ w.bad_index, w.label, w.states_matched, w.lines_processed, w.hidden_steps_used },
        );
        if (w.matched_prefix) |mp| {
            if (mp.len > 0) try out.print(gpa, "    Matched legal explanation:\n{s}", .{mp});
        }
    }
}

fn append_recommendations(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    res: *const ObserveResult,
) Allocator.Error!void {
    assert(out.items.len > 0);
    assert(res.minimal_field_sets.len == res.recommended_schemas.len);
    if (res.minimal_field_sets.len == 0) return;
    const min_k = res.minimal_field_sets[0].len;
    try out.print(
        gpa,
        "Minimal distinguishing field additions (size {d}):\n",
        .{min_k},
    );
    for (res.minimal_field_sets, res.recommended_schemas) |add, full| {
        try out.appendSlice(gpa, "  + [");
        try append_csv(gpa, out, add);
        try out.appendSlice(gpa, "]  => schema [");
        try append_csv(gpa, out, full);
        try out.appendSlice(gpa, "]\n");
    }
}

fn append_field_line(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    label: []const u8,
    fields: []const []const u8,
) Allocator.Error!void {
    assert(label.len > 0);
    assert(fields.len <= 1024);
    try out.print(gpa, "{s}: [", .{label});
    try append_csv(gpa, out, fields);
    try out.appendSlice(gpa, "]\n");
}

fn append_csv(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    items: []const []const u8,
) Allocator.Error!void {
    assert(items.len <= 1024);
    assert(out.items.len <= std.math.maxInt(u32));
    for (items, 0..) |s, idx| {
        if (idx > 0) try out.appendSlice(gpa, ", ");
        try out.appendSlice(gpa, s);
    }
}
