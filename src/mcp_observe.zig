//! MCP `ttla_observe` tool runner (Issue #28: observability sufficiency & field synthesis).
const std = @import("std");
const assert = std.debug.assert;
const eng = @import("tiger_tla_internal");
const error_codes = eng.error_codes;
const jsonrpc = eng.lsp.jsonrpc;
const pipeline = eng.pipeline;
const trace_observe = eng.trace_observe;
const tools = @import("mcp_tools.zig");

const Allocator = std.mem.Allocator;
const ToolOutcome = tools.ToolOutcome;
const LoadedSpec = tools.LoadedSpec;
const InlineEnv = tools.InlineEnv;
const max_file_bytes = tools.max_file_bytes;
const load_spec_inputs = tools.load_spec_inputs;
const make_tool_error = tools.make_tool_error;
const read_disk_file = tools.read_disk_file;
const clamp_u32 = tools.clamp_u32;
const get_field = jsonrpc.get_field;
const get_str = jsonrpc.get_str;
const get_int = jsonrpc.get_int;
const get_bool = jsonrpc.get_bool;

const ObserveArgs = struct {
    schema: std.ArrayList([]const u8) = .empty,
    loggable: std.ArrayList([]const u8) = .empty,
    has_loggable: bool = false,
    owned_bufs: std.ArrayList([]u8) = .empty,
    bad_views: std.ArrayList([]const u8) = .empty,
    bad_labels: std.ArrayList([]const u8) = .empty,
    legal_views: std.ArrayList([]const u8) = .empty,
    on_change: ?[]const u8 = null,
    opts: trace_observe.ObserveOptions = .{},

    fn deinit(self: *ObserveArgs, gpa: Allocator) void {
        assert(self.bad_views.items.len == self.bad_labels.items.len);
        assert(self.schema.items.len <= 1024);
        for (self.owned_bufs.items) |b| gpa.free(b);
        self.owned_bufs.deinit(gpa);
        self.schema.deinit(gpa);
        self.loggable.deinit(gpa);
        self.bad_views.deinit(gpa);
        self.bad_labels.deinit(gpa);
        self.legal_views.deinit(gpa);
    }
};

fn parse_str_or_csv(
    gpa: Allocator,
    val_opt: ?std.json.Value,
    out: *std.ArrayList([]const u8),
) Allocator.Error!bool {
    assert(out.items.len <= 1024);
    const val = val_opt orelse return false;
    switch (val) {
        .string => |s| {
            var it = std.mem.splitScalar(u8, s, ',');
            while (it.next()) |part| {
                const t = std.mem.trim(u8, part, " \t\r\n");
                if (t.len > 0) try out.append(gpa, t);
            }
            return true;
        },
        .array => |arr| {
            for (arr.items) |item| {
                if (item != .string) continue;
                const t = std.mem.trim(u8, item.string, " \t\r\n");
                if (t.len > 0) try out.append(gpa, t);
            }
            return true;
        },
        else => return false,
    }
}

fn push_sampled(
    gpa: Allocator,
    oa: *ObserveArgs,
    raw: []const u8,
    on_change: ?[]const u8,
    label_opt: ?[]const u8,
    is_bad: bool,
) !?ToolOutcome {
    assert(raw.len <= max_file_bytes);
    assert(oa.bad_views.items.len == oa.bad_labels.items.len);
    const view: []const u8 = if (on_change) |fld| blk: {
        const filt = trace_observe.filter_ndjson_on_change(gpa, raw, fld) catch |e| {
            if (e == error.OutOfMemory) return error.OutOfMemory;
            return try make_tool_error(
                gpa,
                "E5011",
                "Invalid NDJSON during on_change filter.",
                .{},
            );
        };
        try oa.owned_bufs.append(gpa, filt);
        break :blk filt;
    } else raw;
    if (is_bad) {
        try oa.bad_views.append(gpa, view);
        if (label_opt) |lbl| {
            try oa.bad_labels.append(gpa, lbl);
        } else {
            const lbl = try std.fmt.allocPrint(gpa, "bad#{d}", .{oa.bad_labels.items.len});
            try oa.owned_bufs.append(gpa, lbl);
            try oa.bad_labels.append(gpa, lbl);
        }
    } else {
        try oa.legal_views.append(gpa, view);
    }
    return null;
}

fn load_inline_traces(
    gpa: Allocator,
    args: ?std.json.Value,
    oa: *ObserveArgs,
) !?ToolOutcome {
    assert(oa.bad_views.items.len == oa.bad_labels.items.len);
    assert(oa.legal_views.items.len <= 256);
    if (get_field(args, "bad_traces")) |v| {
        if (v == .array) {
            for (v.array.items) |item| {
                if (item != .string) continue;
                if (try push_sampled(gpa, oa, item.string, oa.on_change, null, true)) |e| return e;
            }
        }
    }
    if (get_field(args, "legal_traces")) |v| {
        if (v == .array) {
            for (v.array.items) |item| {
                if (item != .string) continue;
                if (try push_sampled(gpa, oa, item.string, oa.on_change, null, false)) |e| return e;
            }
        }
    }
    return null;
}

fn load_trace_file_array(
    gpa: Allocator,
    io: std.Io,
    args: ?std.json.Value,
    field: []const u8,
    kind: []const u8,
    is_bad: bool,
    oa: *ObserveArgs,
) !?ToolOutcome {
    assert(field.len > 0);
    assert(kind.len > 0);
    const v = get_field(args, field) orelse return null;
    if (v != .array) return null;
    for (v.array.items) |item| {
        if (item != .string) continue;
        const raw = read_disk_file(gpa, io, item.string) catch |e| {
            return try make_tool_error(
                gpa,
                "E5011",
                "Cannot read {s} trace `{s}`: {s}",
                .{ kind, item.string, @errorName(e) },
            );
        };
        try oa.owned_bufs.append(gpa, raw);
        const lbl: ?[]const u8 = if (is_bad) item.string else null;
        if (try push_sampled(gpa, oa, raw, oa.on_change, lbl, is_bad)) |e| return e;
    }
    return null;
}

fn load_file_traces(
    gpa: Allocator,
    io: std.Io,
    spec: *const LoadedSpec,
    args: ?std.json.Value,
    oa: *ObserveArgs,
) !?ToolOutcome {
    assert(spec.tla_src.len > 0);
    assert(oa.bad_views.items.len == oa.bad_labels.items.len);
    if (try load_trace_file_array(gpa, io, args, "bad_trace_files", "bad", true, oa)) |e| return e;
    if (get_field(args, "fault_cfgs")) |v| {
        if (v == .array) {
            const sp = spec.spec_path orelse return try make_tool_error(
                gpa,
                "E5020",
                "`fault_cfgs` requires `file` (path to .tla module on disk).",
                .{},
            );
            for (v.array.items) |item| {
                if (item != .string) continue;
                const gen = try pipeline.generate_violation_ndjson_file(
                    gpa,
                    io,
                    sp,
                    item.string,
                    &.{},
                );
                switch (gen) {
                    .ok => |nd| {
                        try oa.owned_bufs.append(gpa, nd);
                        if (try push_sampled(gpa, oa, nd, oa.on_change, item.string, true)) |e| {
                            return e;
                        }
                    },
                    .err => |e| {
                        defer gpa.free(e.message);
                        return try make_tool_error(gpa, "E2002", "Fault cfg `{s}`: {s}", .{
                            item.string,
                            e.message,
                        });
                    },
                }
            }
        }
    }
    return load_trace_file_array(gpa, io, args, "legal_trace_files", "legal", false, oa);
}

fn observe_inline_buffers(
    gpa: Allocator,
    io: std.Io,
    spec: *const LoadedSpec,
    oa: *const ObserveArgs,
) !trace_observe.ObserveResult {
    assert(spec.tla_src.len > 0);
    assert(oa.bad_views.items.len == oa.bad_labels.items.len);
    var ie: InlineEnv = undefined;
    var fail: tools.InlineEnvFail = undefined;
    tools.init_inline_spec(&ie, gpa, io, spec, "observe", &fail) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        error.InitFailed => return .{
            .status = switch (fail.kind) {
                .parse => .spec_error,
                .missing_cfg, .cfg => .config_error,
                .setup => .runtime_error,
            },
            .exit_code = switch (fail.kind) {
                .parse => trace_observe.exit_spec_error,
                .missing_cfg, .cfg => trace_observe.exit_cfg_error,
                .setup => trace_observe.exit_runtime_error,
            },
            .message = fail.msg,
        },
    };
    defer ie.deinit(gpa);
    return trace_observe.analyze_model(
        gpa,
        &ie.env,
        oa.bad_views.items,
        oa.bad_labels.items,
        oa.legal_views.items,
        oa.opts,
    );
}

fn observe_error_code(st: trace_observe.ObserveStatus) ?[]const u8 {
    assert(@backingInt(st) <= @backingInt(trace_observe.ObserveStatus.runtime_error));
    const code: ?[]const u8 = switch (st) {
        .sufficient => null,
        .ambiguous_fixable, .ambiguous_unfixable => "E5015",
        .legal_trace_rejected => "E5010",
        .parse_error => "E5011",
        .spec_error => "E1001",
        .config_error => "E2002",
        .runtime_error => "E3099",
    };
    assert((code == null) == (st == .sufficient));
    return code;
}

fn enrich_observe_json(
    gpa: Allocator,
    base_json: []const u8,
    st: trace_observe.ObserveStatus,
) !ToolOutcome {
    assert(base_json.len >= 2);
    const info = if (observe_error_code(st)) |code| error_codes.lookup_code(code) else null;
    assert((info == null) == (st == .sufficient));
    return tools.enrich_json_object(gpa, base_json, info);
}

pub fn run_ttla_observe(gpa: Allocator, io: std.Io, args: ?std.json.Value) !ToolOutcome {
    assert(max_file_bytes == 16 * 1024 * 1024);
    var spec = switch (try load_spec_inputs(gpa, io, args, true)) {
        .ok => |s| s,
        .err => |e| return e,
    };
    defer spec.deinit(gpa);

    var oa: ObserveArgs = .{};
    defer oa.deinit(gpa);
    _ = try parse_str_or_csv(gpa, get_field(args, "schema"), &oa.schema);
    oa.has_loggable = try parse_str_or_csv(gpa, get_field(args, "loggable_fields"), &oa.loggable);
    oa.on_change = get_str(args, "on_change");
    if (oa.on_change) |oc| {
        if (oc.len == 0) oa.on_change = null;
    }
    oa.opts = .{
        .base_schema = oa.schema.items,
        .loggable_fields = if (oa.has_loggable) oa.loggable.items else null,
        .max_add = clamp_u32(get_int(args, "max_add"), 3, 1, trace_observe.max_add_cap),
        .keep_actions = get_bool(args, "keep_actions") orelse false,
        .json_output = true,
        .trace_opts = .{
            .max_hidden_steps = clamp_u32(get_int(args, "max_hidden_steps"), 0, 0, 1024),
            .state_limit = clamp_u32(get_int(args, "state_limit"), 100_000, 1, 10_000_000),
            .hidden_state_limit = clamp_u32(get_int(args, "state_limit"), 100_000, 1, 10_000_000),
        },
    };
    if (try load_inline_traces(gpa, args, &oa)) |err| return err;
    if (try load_file_traces(gpa, io, &spec, args, &oa)) |err| return err;
    if (oa.bad_views.items.len == 0) {
        return try make_tool_error(
            gpa,
            "E5020",
            "Provide at least one trace in `bad_traces`, `bad_trace_files`, or `fault_cfgs`.",
            .{},
        );
    }
    var res = if (spec.use_file_pipeline and spec.spec_path != null)
        try pipeline.observe_file(
            gpa,
            io,
            spec.spec_path.?,
            spec.cfg_path,
            &.{},
            oa.bad_views.items,
            oa.bad_labels.items,
            oa.legal_views.items,
            oa.opts,
        )
    else
        try observe_inline_buffers(gpa, io, &spec, &oa);
    defer res.deinit(gpa);
    const base_json = try trace_observe.format_json(gpa, &res);
    defer gpa.free(base_json);
    return try enrich_observe_json(gpa, base_json, res.status);
}
