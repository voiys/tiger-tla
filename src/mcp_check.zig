//! MCP `tlc_smoke`, `tlc_explore`, and `tlc_check` (incl. prove) tool runners.
const std = @import("std");
const assert = std.debug.assert;
const eng = @import("tiger_tla_internal");
const error_codes = eng.error_codes;
const jsonrpc = eng.lsp.jsonrpc;
const pipeline = eng.pipeline;
const symbolic = eng.symbolic;
const types = eng.types;
const tools = @import("mcp_tools.zig");

const max_explore_states: u32 = 2000;
const max_explore_depth: u32 = 64;
const max_smoke_depth: u32 = 1000;
const max_workers: u32 = 64;
const ToolOutcome = tools.ToolOutcome;
const LoadedSpec = tools.LoadedSpec;
const InlineEnv = tools.InlineEnv;
const InlineEnvErr = tools.InlineEnvErr;
const load_spec_inputs = tools.load_spec_inputs;
const make_tool_error = tools.make_tool_error;
const clamp_u32 = tools.clamp_u32;
const clamp_u64 = tools.clamp_u64;
const get_str = jsonrpc.get_str;
const get_int = jsonrpc.get_int;
const get_bool = jsonrpc.get_bool;
const get_arr_field = jsonrpc.get_arr;

pub fn run_tlc_smoke(gpa: std.mem.Allocator, io: std.Io, args: ?std.json.Value) !ToolOutcome {
    assert(max_smoke_depth >= 100);
    var spec = switch (try load_spec_inputs(gpa, io, args, true)) {
        .ok => |s| s,
        .err => |e| return e,
    };
    defer spec.deinit(gpa);

    const mode = get_str(args, "mode") orelse "simulate";
    const is_dfid = std.mem.eql(u8, mode, "dfid");
    const default_depth: u32 = if (is_dfid) 6 else 20;
    const raw_depth = clamp_u32(get_int(args, "depth"), default_depth, 1, max_smoke_depth);
    const traces = clamp_u64(get_int(args, "traces") orelse get_int(args, "num"), 50, 1, 100_000);
    const seed_opt = get_int(args, "seed");
    const check_deadlock = get_bool(args, "deadlock") orelse true;

    var opts: types.CheckOptions = .{
        .workers = 1,
        .check_deadlock = check_deadlock,
        .diff_trace = true,
        .quiet = true,
        .simulate = !is_dfid,
        .sim_depth = raw_depth,
        .sim_num = traces,
        .sim_seed = if (seed_opt) |s| @bitCast(s) else 0,
        .sim_seed_set = seed_opt != null,
        .dfid_depth = if (is_dfid) raw_depth else 0,
    };
    var res = run_pipeline_for_spec(gpa, io, &spec, &opts);
    defer res.deinit(gpa);
    assert(res.distinct <= res.generated or res.generated == 0);
    return try format_check_result_json(gpa, &res, &spec);
}

// ---- Tool 4: tlc_explore ----

pub fn run_tlc_explore(gpa: std.mem.Allocator, io: std.Io, args: ?std.json.Value) !ToolOutcome {
    assert(max_explore_states >= 64);
    var spec = switch (try load_spec_inputs(gpa, io, args, true)) {
        .ok => |s| s,
        .err => |e| return e,
    };
    defer spec.deinit(gpa);

    const depth = clamp_u32(get_int(args, "depth"), 3, 1, max_explore_depth);
    const max_states = clamp_u32(get_int(args, "max_states"), 64, 1, max_explore_states);
    const filter_state: ?u32 = if (get_int(args, "state_index")) |idx|
        (if (idx >= 0 and idx <= max_explore_states) @intCast(idx) else null)
    else
        null;

    var opts: types.CheckOptions = .{
        .workers = 1,
        .check_deadlock = false,
        .tier_mode = .force_general,
        .dfid_depth = depth,
        .capture_graph_max = max_states,
        .quiet = true,
    };
    var res = run_pipeline_for_spec(gpa, io, &spec, &opts);
    defer res.deinit(gpa);
    assert(res.distinct <= res.generated or res.generated == 0);
    return try format_explore_json(gpa, &res, &spec, filter_state);
}

fn format_explore_json(
    gpa: std.mem.Allocator,
    res: *const types.CheckResult,
    spec: *const LoadedSpec,
    filter_state: ?u32,
) !ToolOutcome {
    assert(res.distinct <= res.generated or res.generated == 0);
    var aw: std.Io.Writer.Allocating = .init(gpa);
    errdefer aw.deinit();
    const w = &aw.writer;
    try w.writeAll("{\"status\":");
    try error_codes.write_json_string(w, res.status.label());
    try w.print(",\"exit_code\":{d},\"generated\":{d},\"distinct\":{d},\"depth\":{d}", .{
        res.exit_code(), res.generated, res.distinct, res.depth,
    });
    if (res.message) |m| {
        try w.writeAll(",\"message\":");
        try error_codes.write_json_string(w, m);
    }
    try error_codes.write_check_json_fields(w, res);
    try w.print(",\"inferred_cfg\":{s}", .{if (spec.inferred_cfg) "true" else "false"});
    if (res.graph_export) |ge| {
        try write_graph_export_fields(w, ge, res.distinct, filter_state);
    }
    try w.writeByte('}');
    const out = try aw.toOwnedSlice();
    assert(out.len > 2);
    return .{ .payload = out, .is_error = false };
}

fn write_graph_export_fields(
    w: *std.Io.Writer,
    ge: *const types.GraphExport,
    total_distinct: u64,
    filter_state: ?u32,
) !void {
    assert(ge.states_text.len == 0 or ge.states_text.len == ge.graph.state_count);
    const truncated = ge.graph.state_count == 0 and total_distinct > 0;
    try w.print(",\"truncated\":{s},\"vars\":[", .{if (truncated) "true" else "false"});
    for (ge.vars, 0..) |v, i| {
        if (i > 0) try w.writeByte(',');
        try error_codes.write_json_string(w, v);
    }
    try w.writeAll("],\"actions\":[");
    for (ge.actions, 0..) |a, i| {
        if (i > 0) try w.writeByte(',');
        try error_codes.write_json_string(w, a);
    }
    try w.writeAll("],\"init_indices\":[");
    for (ge.graph.init_indices, 0..) |idx, i| {
        if (i > 0) try w.writeByte(',');
        try w.print("{d}", .{idx});
    }
    try w.writeAll("],\"level_counts\":[");
    for (ge.level_counts, 0..) |lc, i| {
        if (i > 0) try w.writeByte(',');
        try w.print("{d}", .{lc});
    }
    try w.writeAll("],\"states\":[");
    try write_explore_states(w, ge);
    try w.writeAll("],\"transitions\":[");
    try write_explore_transitions(w, ge, filter_state);
    try w.writeByte(']');
}

fn write_explore_states(w: *std.Io.Writer, ge: *const types.GraphExport) !void {
    assert(ge.states_text.len == 0 or ge.states_text.len == ge.graph.state_count);
    var i: u32 = 0;
    while (i < ge.graph.state_count) : (i += 1) {
        if (i > 0) try w.writeByte(',');
        const parent = ge.graph.parent[i];
        const act_id = ge.graph.in_act[i];
        const act_name = action_name_for(ge.actions, act_id);
        try w.print("{{\"index\":{d},\"level\":{d},\"parent\":{d},\"in_action\":", .{
            i,
            ge.graph.level[i],
            if (parent == std.math.maxInt(u32)) @as(i64, -1) else @as(i64, parent),
        });
        try error_codes.write_json_string(w, act_name);
        try w.writeAll(",\"text\":");
        try error_codes.write_json_string(w, ge.states_text[i]);
        try w.writeByte('}');
    }
    assert(i == ge.graph.state_count);
}

fn write_explore_transitions(
    w: *std.Io.Writer,
    ge: *const types.GraphExport,
    filter_state: ?u32,
) !void {
    assert(ge.graph.state_count == 0 or ge.graph.offsets.len == ge.graph.state_count + 1);
    var first = true;
    var emitted: u32 = 0;
    var u: u32 = 0;
    while (u < ge.graph.state_count) : (u += 1) {
        if (filter_state) |fs| if (u != fs) continue;
        const start = ge.graph.offsets[u];
        const end = ge.graph.offsets[u + 1];
        var e = start;
        while (e < end and emitted < 4096) : (e += 1) {
            if (!first) try w.writeByte(',');
            first = false;
            const act = action_name_for(ge.actions, ge.graph.edge_acts[e]);
            try w.print("{{\"from\":{d},\"to\":{d},\"action\":", .{ u, ge.graph.edges[e] });
            try error_codes.write_json_string(w, act);
            try w.writeByte('}');
            emitted += 1;
        }
    }
    assert(emitted <= 4096);
}

fn action_name_for(actions: []const []u8, act_id: i32) []const u8 {
    assert(actions.len <= 100_000);
    if (act_id >= 0 and @as(usize, @intCast(act_id)) < actions.len) {
        const name = actions[@intCast(act_id)];
        assert(name.len > 0);
        return name;
    }
    return if (act_id == -1) "Init" else "Next";
}

// ---- Tool 5: tlc_check ----

pub fn run_tlc_check(gpa: std.mem.Allocator, io: std.Io, args: ?std.json.Value) !ToolOutcome {
    assert(max_workers >= 1);
    var spec = switch (try load_spec_inputs(gpa, io, args, true)) {
        .ok => |s| s,
        .err => |e| return e,
    };
    defer spec.deinit(gpa);

    var lib_dirs: std.ArrayList([]const u8) = .empty;
    defer lib_dirs.deinit(gpa);
    if (get_arr_field(args, "library_dirs")) |items| {
        for (items) |it| {
            if (it == .string and it.string.len > 0 and lib_dirs.items.len < 16) {
                try lib_dirs.append(gpa, it.string);
            }
        }
    }

    const do_prove = get_bool(args, "prove") orelse false;
    const triage_depth = clamp_u32(get_int(args, "triage_depth"), 8, 1, 1024);
    const diff_trace = get_bool(args, "diff_trace") orelse true;
    if (do_prove) {
        return try run_tlc_prove(gpa, io, &spec, triage_depth, diff_trace, lib_dirs.items);
    }
    var opts: types.CheckOptions = .{
        .workers = clamp_u32(get_int(args, "workers"), 1, 1, max_workers),
        .check_deadlock = get_bool(args, "deadlock") orelse true,
        .por = get_bool(args, "por") orelse false,
        .auto_symmetry = get_bool(args, "auto_symmetry") orelse false,
        .symbolic = get_bool(args, "symbolic") orelse false,
        .symbolic_depth = clamp_u32(get_int(args, "symbolic_depth"), 32, 1, 1024),
        .dfid_depth = clamp_u32(get_int(args, "dfid_depth"), 0, 0, 100_000),
        .diff_trace = diff_trace,
        .library_dirs = lib_dirs.items,
        .quiet = true,
    };
    var res = run_pipeline_for_spec(gpa, io, &spec, &opts);
    defer res.deinit(gpa);
    assert(res.distinct <= res.generated or res.generated == 0);
    return try format_check_result_json(gpa, &res, &spec);
}

fn run_pipeline_for_spec(
    gpa: std.mem.Allocator,
    io: std.Io,
    spec: *const LoadedSpec,
    opts: *const types.CheckOptions,
) types.CheckResult {
    assert(spec.tla_src.len > 0);
    assert(opts.workers >= 1);
    if (spec.use_file_pipeline) {
        if (spec.spec_path) |sp| {
            return pipeline.check_file(gpa, io, sp, spec.cfg_path, opts.*);
        }
    }
    return pipeline.check_buffers(gpa, io, spec.tla_src, spec.cfg_src, opts.*);
}

fn format_prove_outcome(
    gpa: std.mem.Allocator,
    pr: *const symbolic.ProveResult,
    spec: *const LoadedSpec,
) !ToolOutcome {
    assert(spec.tla_src.len > 0);
    assert(pr.triage != .proved or (pr.initiation_proved and pr.consecution_proved));
    const base = try pr.format_json(gpa);
    if (!spec.inferred_cfg) return .{ .payload = base, .is_error = false };
    defer gpa.free(base);
    assert(base.len >= 2);
    assert(base[base.len - 1] == '}');
    var aw: std.Io.Writer.Allocating = .init(gpa);
    errdefer aw.deinit();
    const w = &aw.writer;
    try w.writeAll(base[0 .. base.len - 1]);
    try w.writeAll(",\"inferred_cfg\":true,\"inferred_cfg_text\":");
    try error_codes.write_json_string(w, spec.cfg_src orelse "");
    try w.writeByte('}');
    return .{ .payload = try aw.toOwnedSlice(), .is_error = false };
}

fn run_tlc_prove(
    gpa: std.mem.Allocator,
    io: std.Io,
    spec: *const LoadedSpec,
    triage_depth: u32,
    diff_trace: bool,
    library_dirs: []const []const u8,
) !ToolOutcome {
    assert(spec.tla_src.len > 0);
    assert(triage_depth <= 1024);
    if (spec.use_file_pipeline) {
        if (spec.spec_path) |sp| {
            var pr = try pipeline.prove_file(gpa, io, sp, spec.cfg_path, .{
                .triage_depth = triage_depth,
                .diff_trace = diff_trace,
                .library_dirs = library_dirs,
            });
            defer pr.deinit(gpa);
            return try format_prove_outcome(gpa, &pr, spec);
        }
    }
    return try prove_inline_buffers(gpa, io, spec, triage_depth, diff_trace);
}

fn prove_inline_buffers(
    gpa: std.mem.Allocator,
    io: std.Io,
    spec: *const LoadedSpec,
    triage_depth: u32,
    diff_trace: bool,
) !ToolOutcome {
    assert(spec.tla_src.len > 0);
    assert(triage_depth <= 1024);
    const cfg_src = spec.cfg_src orelse return try make_tool_error(
        gpa,
        "E2001",
        "Missing `.cfg` configuration for `--prove`.",
        .{},
    );
    var ie: InlineEnv = undefined;
    var err_buf: std.ArrayList(u8) = .empty;
    defer err_buf.deinit(gpa);
    var ie_err: InlineEnvErr = undefined;
    ie.init(gpa, io, spec, cfg_src, &err_buf, &ie_err) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        error.InitFailed => return switch (ie_err) {
            .parse => |p| try make_tool_error(
                gpa,
                "E1001",
                "Parse failed for prove: {s} at line {d}, col {d}",
                .{ p.name, p.line, p.col },
            ),
            .cfg => |name| try make_tool_error(gpa, "E2002", "Config parse failed: {s}", .{name}),
            .setup => |msg| try make_tool_error(gpa, "E3001", "Model setup failed: {s}", .{msg}),
        },
    };
    defer ie.deinit(gpa);
    const opts: symbolic.ProveOptions = .{ .triage_depth = triage_depth, .diff_trace = diff_trace };
    var pr = try symbolic.prove_model(gpa, &ie.env, opts);
    defer pr.deinit(gpa);
    return try format_prove_outcome(gpa, &pr, spec);
}

fn format_check_result_json(
    gpa: std.mem.Allocator,
    res: *const types.CheckResult,
    spec: *const LoadedSpec,
) !ToolOutcome {
    assert(res.distinct <= res.generated or res.generated == 0);
    assert(res.outdegree.min <= res.outdegree.max);
    var aw: std.Io.Writer.Allocating = .init(gpa);
    errdefer aw.deinit();
    const w = &aw.writer;
    try w.writeAll("{\"status\":");
    try error_codes.write_json_string(w, res.status.label());
    try w.print(",\"exit_code\":{d}", .{res.exit_code()});
    if (res.violated_name) |n| {
        try w.writeAll(",\"violated_name\":");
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
    try error_codes.write_check_json_fields(w, res);
    try write_check_stats_json(w, res, spec);
    try w.writeByte('}');
    return .{ .payload = try aw.toOwnedSlice(), .is_error = false };
}

fn write_check_stats_json(
    w: *std.Io.Writer,
    res: *const types.CheckResult,
    spec: *const LoadedSpec,
) !void {
    assert(res.outdegree.min <= res.outdegree.max);
    assert(res.distinct <= res.generated or res.generated == 0);
    const o = res.outdegree;
    try w.print(
        ",\"generated\":{d},\"distinct\":{d},\"queue\":{d},\"depth\":{d}," ++
            "\"init_generated\":{d},\"init_distinct\":{d},\"elapsed_ms\":{d}," ++
            "\"outdegree\":{{\"min\":{d},\"avg\":{d},\"p95\":{d},\"max\":{d}}}",
        .{
            res.generated,      res.distinct,      res.queue,      res.depth,
            res.init_generated, res.init_distinct, res.elapsed_ms, o.min,
            o.avg,              o.p95,             o.max,
        },
    );
    if (res.simulated) {
        try w.print(",\"traces\":{d},\"avg_depth\":{d},\"seed\":{d}", .{
            res.sim_traces, res.sim_avg_depth, @as(i64, @bitCast(res.sim_seed)),
        });
    }
    if (res.loop_to) |l| try w.print(",\"loop_to\":{d}", .{l});
    if (res.por_active) {
        try w.print(",\"por_active\":true,\"por_ample_commits\":{d}", .{res.por_ample_commits});
    }
    if (res.symbolic_active) {
        try w.print(",\"symbolic_active\":true,\"symbolic_proved\":{s},\"symbolic_k\":{d}", .{
            if (res.symbolic_proved) "true" else "false", res.symbolic_k,
        });
    }
    if (res.auto_sym_active) {
        try w.print(",\"auto_sym_active\":true,\"auto_sym_blocks\":{d},\"auto_sym_elems\":{d}", .{
            res.auto_sym_blocks, res.auto_sym_elems,
        });
    }
    if (spec.inferred_cfg) {
        try w.writeAll(",\"inferred_cfg\":true,\"inferred_cfg_text\":");
        try error_codes.write_json_string(w, spec.cfg_src orelse "");
    }
}
