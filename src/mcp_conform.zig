//! MCP `ttla_conform` and `ttla_explain` tool runners.
const std = @import("std");
const assert = std.debug.assert;
const eng = @import("tiger_tla_internal");
const conform = eng.conform;
const error_codes = eng.error_codes;
const jsonrpc = eng.lsp.jsonrpc;
const pipeline = eng.pipeline;
const trace_mod = eng.trace;
const tools = @import("mcp_tools.zig");

const max_file_bytes = tools.max_file_bytes;
const ToolOutcome = tools.ToolOutcome;
const LoadedSpec = tools.LoadedSpec;
const InlineEnv = tools.InlineEnv;
const InlineEnvErr = tools.InlineEnvErr;
const load_spec_inputs = tools.load_spec_inputs;
const make_tool_error = tools.make_tool_error;
const read_disk_file = tools.read_disk_file;
const clamp_u32 = tools.clamp_u32;
const get_str = jsonrpc.get_str;
const get_int = jsonrpc.get_int;
const get_bool = jsonrpc.get_bool;

pub fn run_ttla_conform(gpa: std.mem.Allocator, io: std.Io, args: ?std.json.Value) !ToolOutcome {
    assert(max_file_bytes == 16 * 1024 * 1024);
    var spec = switch (try load_spec_inputs(gpa, io, args, true)) {
        .ok => |s| s,
        .err => |e| return e,
    };
    defer spec.deinit(gpa);

    const trace_inline = get_str(args, "trace");
    const trace_file = get_str(args, "trace_file") orelse get_str(args, "trace_path");
    if (trace_inline == null and trace_file == null) {
        return try make_tool_error(
            gpa,
            "E5011",
            "Provide either `trace` (inline NDJSON/JSON) or `trace_file`.",
            .{},
        );
    }
    const trace_bytes: []u8 = if (trace_inline) |s|
        try gpa.dupe(u8, s)
    else
        read_disk_file(gpa, io, trace_file.?) catch |e| {
            return try make_tool_error(
                gpa,
                "E5011",
                "Cannot read trace `{s}`: {s}",
                .{ trace_file.?, @errorName(e) },
            );
        };
    defer gpa.free(trace_bytes);
    assert(trace_bytes.len <= max_file_bytes);

    const mode = get_str(args, "mode") orelse "trace";
    if (std.mem.eql(u8, mode, "conform")) {
        return try run_state_conform(gpa, io, &spec, trace_bytes, args);
    }
    return try run_ndjson_trace(gpa, io, &spec, trace_bytes, args);
}

fn run_ndjson_trace(
    gpa: std.mem.Allocator,
    io: std.Io,
    spec: *const LoadedSpec,
    trace_bytes: []const u8,
    args: ?std.json.Value,
) !ToolOutcome {
    assert(spec.tla_src.len > 0);
    assert(trace_bytes.len <= max_file_bytes);
    const max_stutters_opt: ?u32 = if (get_int(args, "max_stutters")) |ms|
        (if (ms >= 0) @intCast(@min(ms, std.math.maxInt(u32))) else null)
    else
        null;
    const opts: trace_mod.TraceOptions = .{
        .max_hidden_steps = clamp_u32(get_int(args, "max_hidden_steps"), 0, 0, 1024),
        .require_all_actions = get_bool(args, "require_all_actions") orelse false,
        .require_all_fields = get_bool(args, "require_all_fields") orelse false,
        .max_stutters = max_stutters_opt,
        .json_output = true,
        .diff_trace = true,
    };
    var res = if (spec.use_file_pipeline and spec.spec_path != null)
        try pipeline.validate_trace_file(
            gpa,
            io,
            spec.spec_path.?,
            spec.cfg_path,
            &.{},
            trace_bytes,
            opts,
        )
    else
        trace_mod.validate_ndjson(gpa, io, spec.tla_src, spec.cfg_src, trace_bytes, opts);
    defer res.deinit(gpa);
    const base_json = try trace_mod.format_json(gpa, &res);
    defer gpa.free(base_json);
    const info = error_codes.classify_trace_status(res.status, res.exit_code);
    return try enrich_json_object(gpa, base_json, info);
}

fn run_state_conform(
    gpa: std.mem.Allocator,
    io: std.Io,
    spec: *const LoadedSpec,
    trace_bytes: []const u8,
    args: ?std.json.Value,
) !ToolOutcome {
    assert(spec.tla_src.len > 0);
    assert(trace_bytes.len <= max_file_bytes);
    const opts: conform.ConformOptions = .{
        .strict = get_bool(args, "strict") orelse false,
        .stutter = get_bool(args, "stutter") orelse false,
        .limit = clamp_u32(get_int(args, "limit"), 100_000, 1, 10_000_000),
    };
    var res: conform.ConformResult = if (spec.use_file_pipeline and spec.spec_path != null)
        try pipeline.check_conform_file(gpa, io, spec.spec_path.?, spec.cfg_path, trace_bytes, opts)
    else
        try conform_inline_buffers(gpa, io, spec, trace_bytes, opts);
    defer res.deinit(gpa);
    return try format_conform_json(gpa, &res);
}

fn conform_inline_buffers(
    gpa: std.mem.Allocator,
    io: std.Io,
    spec: *const LoadedSpec,
    trace_bytes: []const u8,
    opts: conform.ConformOptions,
) !conform.ConformResult {
    assert(spec.tla_src.len > 0);
    assert(opts.limit >= 1);
    const cfg_src = spec.cfg_src orelse return .{
        .kind = .runtime_error,
        .message = try gpa.dupe(u8, "Missing configuration (.cfg) for conform."),
    };
    var ie: InlineEnv = undefined;
    var err_buf: std.ArrayList(u8) = .empty;
    defer err_buf.deinit(gpa);
    var ie_err: InlineEnvErr = undefined;
    ie.init(gpa, io, spec, cfg_src, &err_buf, &ie_err) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        error.InitFailed => return .{
            .kind = .runtime_error,
            .message = switch (ie_err) {
                .parse => |p| try std.fmt.allocPrint(gpa, "Parse failed: {s}", .{p.name}),
                .cfg => |name| try std.fmt.allocPrint(gpa, "Config error: {s}", .{name}),
                .setup => |msg| try gpa.dupe(u8, msg),
            },
        },
    };
    defer ie.deinit(gpa);
    return conform.check_trace(gpa, &ie.env, trace_bytes, opts);
}

pub fn format_conform_json(gpa: std.mem.Allocator, res: *const conform.ConformResult) !ToolOutcome {
    assert(res.matched <= res.observations);
    assert(res.step_index <= res.observations);
    var aw: std.Io.Writer.Allocating = .init(gpa);
    errdefer aw.deinit();
    const w = &aw.writer;
    const ambiguous = res.notes != null or res.candidates > 1;
    try w.print(
        "{{\"kind\":\"{s}\",\"exit_code\":{d},\"matched\":{d},\"observations\":{d}," ++
            "\"ignored\":{d},\"candidates\":{d},\"ambiguous\":{s},\"line\":{d}",
        .{
            @tagName(res.kind),
            res.exit_code(),
            res.matched,
            res.observations,
            res.ignored,
            res.candidates,
            if (ambiguous) "true" else "false",
            res.line,
        },
    );
    if (res.notes) |n| {
        try w.writeAll(",\"notes\":");
        try error_codes.write_json_string(w, n);
    }
    if (res.message) |m| {
        try w.writeAll(",\"message\":");
        try error_codes.write_json_string(w, m);
    }
    if (res.trace_text) |tr| {
        try w.writeAll(",\"trace_text\":");
        try error_codes.write_json_string(w, tr);
    }
    if (error_codes.classify_conform_kind(res.kind)) |info| {
        try w.writeAll(",\"error_code\":");
        try error_codes.write_json_string(w, info.code);
        try w.writeAll(",\"hints\":[");
        for (info.hints, 0..) |h, i| {
            if (i > 0) try w.writeByte(',');
            try error_codes.write_json_string(w, h);
        }
        try w.writeByte(']');
    }
    try w.writeByte('}');
    return .{ .payload = try aw.toOwnedSlice(), .is_error = false };
}

fn enrich_json_object(
    gpa: std.mem.Allocator,
    base_json: []const u8,
    info_opt: ?*const error_codes.ErrorInfo,
) !ToolOutcome {
    assert(base_json.len >= 2);
    const trimmed = std.mem.trimEnd(u8, base_json, " \t\r\n");
    const info = info_opt orelse {
        return .{ .payload = try gpa.dupe(u8, trimmed), .is_error = false };
    };
    assert(trimmed[trimmed.len - 1] == '}');
    var aw: std.Io.Writer.Allocating = .init(gpa);
    errdefer aw.deinit();
    const w = &aw.writer;
    try w.writeAll(trimmed[0 .. trimmed.len - 1]);
    try w.writeAll(",\"error_code\":");
    try error_codes.write_json_string(w, info.code);
    try w.writeAll(",\"hints\":[");
    for (info.hints, 0..) |h, i| {
        if (i > 0) try w.writeByte(',');
        try error_codes.write_json_string(w, h);
    }
    try w.writeAll("]}");
    return .{ .payload = try aw.toOwnedSlice(), .is_error = false };
}

// ---- Tool 7: ttla_explain ----

pub fn run_ttla_explain(gpa: std.mem.Allocator, args: ?std.json.Value) !ToolOutcome {
    assert(error_codes.catalog.len >= 30);
    var aw: std.Io.Writer.Allocating = .init(gpa);
    errdefer aw.deinit();
    const w = &aw.writer;
    const want_list = get_bool(args, "list") orelse false;
    var num_buf: [32]u8 = undefined;
    const code_query: ?[]const u8 = if (get_str(args, "code")) |s|
        s
    else if (get_int(args, "code")) |n|
        (std.fmt.bufPrint(&num_buf, "{d}", .{n}) catch null)
    else
        null;

    if (want_list or code_query == null) {
        try error_codes.write_list_json(w);
        const s = std.mem.trimEnd(u8, aw.written(), "\r\n");
        const dup = try gpa.dupe(u8, s);
        aw.deinit();
        assert(dup.len > 2);
        return .{ .payload = dup, .is_error = false };
    }
    const q = code_query.?;
    if (error_codes.is_exit_ok_query(q)) {
        try error_codes.write_exit_ok_json(w);
    } else if (error_codes.lookup(q)) |info| {
        try error_codes.write_explain_json(w, info);
    } else {
        aw.deinit();
        return try make_tool_error(gpa, "E5020", "Unknown error or exit code `{s}`.", .{q});
    }
    const s = std.mem.trimEnd(u8, aw.written(), "\r\n");
    const dup = try gpa.dupe(u8, s);
    aw.deinit();
    assert(dup.len > 2);
    return .{ .payload = dup, .is_error = false };
}
