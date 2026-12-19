//! DAP request handlers for initialize, launch, breakpoints, threads, stack, scopes, variables.
const std = @import("std");
const assert = std.debug.assert;
const jsonrpc = @import("jsonrpc.zig");
const lsp_text = @import("lsp_text.zig");

const get_field = jsonrpc.get_field;
const get_str = jsonrpc.get_str;
const get_int = jsonrpc.get_int;
const get_bool = jsonrpc.get_bool;
const dap_types = @import("dap_types.zig");
const dap_util = @import("dap_util.zig");
const DapSession = @import("dap.zig").DapSession;
const Breakpoint = dap_types.Breakpoint;
const max_breakpoints = dap_types.max_breakpoints;
const parse_hit_condition = dap_util.parse_hit_condition;
const paths_match = dap_util.paths_match;

pub fn on_initialize(self: *DapSession, req_seq: i64, out_msgs: *std.ArrayList([]u8)) !void {
    assert(out_msgs.items.len <= 1024);
    self.initialized = true;
    const caps =
        "{" ++
        "\"supportsConfigurationDoneRequest\":true," ++
        "\"supportsStepBack\":true," ++
        "\"supportsConditionalBreakpoints\":true," ++
        "\"supportsHitConditionalBreakpoints\":true," ++
        "\"supportsEvaluateForHovers\":true," ++
        "\"supportsTerminateRequest\":true," ++
        "\"supportsDelayedStackTraceLoading\":false" ++
        "}";
    try self.push_ok(req_seq, "initialize", caps, out_msgs);
    try self.push_event("initialized", null, out_msgs);
    assert(self.initialized);
}

pub fn on_launch(
    self: *DapSession,
    req_seq: i64,
    cmd: []const u8,
    args: ?std.json.Value,
    out_msgs: *std.ArrayList([]u8),
) !void {
    assert(cmd.len > 0);
    assert(out_msgs.items.len <= 1024);
    const explore = get_bool(args, "explore") orelse self.defaults.explore;
    const spec_arg = get_str(args, "spec") orelse
        get_str(args, "program") orelse
        get_str(args, "file") orelse
        get_str(args, "specFile") orelse
        self.defaults.spec_path;
    const cfg_arg = get_str(args, "config") orelse
        get_str(args, "cfg") orelse
        get_str(args, "configFile") orelse
        self.defaults.cfg_path;

    if (!self.launched or spec_arg != null) {
        if (get_str(args, "sourceText")) |src_txt| {
            const name = spec_arg orelse "Spec.tla";
            const cfg_txt = get_str(args, "configText");
            self.load_buffers(src_txt, cfg_txt, name, explore) catch |err| {
                return try self.push_error(req_seq, cmd, @errorName(err), out_msgs);
            };
        } else if (spec_arg) |sp| {
            self.load_file(sp, cfg_arg, explore) catch |err| {
                return try self.push_error(req_seq, cmd, @errorName(err), out_msgs);
            };
        } else if (!self.launched) {
            return try self.push_error(
                req_seq,
                cmd,
                "No TLA+ specification provided in launch arguments or CLI",
                out_msgs,
            );
        }
    }
    self.reset_var_handles();
    try self.push_ok(req_seq, cmd, null, out_msgs);
    try push_launch_banner(self, out_msgs);
    try self.push_stopped(.entry, "Stopped at State 1 (Init)", out_msgs);
}

pub fn push_launch_banner(self: *DapSession, out_msgs: *std.ArrayList([]u8)) !void {
    assert(self.launched);
    var txt: std.ArrayList(u8) = .empty;
    defer txt.deinit(self.gpa);
    try txt.print(
        self.gpa,
        "ttla debug [{s} mode]: {d} state(s) loaded",
        .{ self.mode.label(), self.history.items.len },
    );
    if (self.violated_name) |vn| {
        try txt.print(self.gpa, " | violated: {s} ({s})", .{ vn, self.check_status.label() });
    }
    if (self.loop_to) |lt| {
        try txt.print(self.gpa, " | lasso -> State {d}", .{lt + 1});
    }
    try txt.append(self.gpa, '\n');

    var body: std.ArrayList(u8) = .empty;
    defer body.deinit(self.gpa);
    try body.appendSlice(self.gpa, "{\"category\":\"console\",\"output\":");
    try lsp_text.append_json_string(self.gpa, &body, txt.items);
    try body.append(self.gpa, '}');
    try self.push_event("output", body.items, out_msgs);
    assert(out_msgs.items.len > 0);
}

pub fn on_set_breakpoints(
    self: *DapSession,
    req_seq: i64,
    args: ?std.json.Value,
    out_msgs: *std.ArrayList([]u8),
) !void {
    assert(out_msgs.items.len <= 1024);
    const src_obj = get_field(args, "source");
    const path = get_str(src_obj, "path") orelse
        get_str(src_obj, "name") orelse
        (self.source_path orelse "Spec.tla");

    remove_breakpoints_for_source(self, path);

    var body: std.ArrayList(u8) = .empty;
    defer body.deinit(self.gpa);
    try body.appendSlice(self.gpa, "{\"breakpoints\":[");

    const bps_val = get_field(args, "breakpoints");
    var emitted: usize = 0;
    if (bps_val) |bv| {
        if (bv == .array) {
            for (bv.array.items) |item| {
                if (self.breakpoints.items.len >= max_breakpoints) break;
                const line_i = get_int(item, "line") orelse continue;
                if (line_i < 1) continue;
                const line: u32 = @intCast(line_i);
                const cond = get_str(item, "condition");
                const hit_str = get_str(item, "hitCondition");
                const bp = try add_breakpoint(self, path, line, cond, hit_str);
                if (emitted > 0) try body.append(self.gpa, ',');
                try body.print(
                    self.gpa,
                    "{{\"id\":{d},\"verified\":true,\"line\":{d}}}",
                    .{ bp.id, bp.line },
                );
                emitted += 1;
            }
        }
    }
    try body.appendSlice(self.gpa, "]}");
    try self.push_ok(req_seq, "setBreakpoints", body.items, out_msgs);
    assert(self.breakpoints.items.len <= max_breakpoints);
}

pub fn remove_breakpoints_for_source(self: *DapSession, path: []const u8) void {
    assert(path.len > 0);
    assert(self.breakpoints.items.len <= max_breakpoints);
    var i: usize = 0;
    while (i < self.breakpoints.items.len) {
        if (paths_match(self.breakpoints.items[i].source_path, path)) {
            var removed = self.breakpoints.orderedRemove(i);
            removed.deinit(self.gpa);
        } else {
            i += 1;
        }
    }
}

pub fn add_breakpoint(
    self: *DapSession,
    path: []const u8,
    line: u32,
    cond_opt: ?[]const u8,
    hit_opt: ?[]const u8,
) !*const Breakpoint {
    assert(path.len > 0);
    assert(line >= 1);
    const owned_path = try self.gpa.dupe(u8, path);
    errdefer self.gpa.free(owned_path);
    const trimmed_cond = if (cond_opt) |c| std.mem.trim(u8, c, " \t\r\n") else "";
    const owned_cond = if (trimmed_cond.len > 0) try self.gpa.dupe(u8, trimmed_cond) else null;
    errdefer if (owned_cond) |c| self.gpa.free(c);

    const parsed_hit = parse_hit_condition(hit_opt);
    const id = self.next_bp_id;
    self.next_bp_id += 1;
    try self.breakpoints.append(self.gpa, .{
        .id = id,
        .source_path = owned_path,
        .line = line,
        .condition = owned_cond,
        .hit_op = parsed_hit.op,
        .hit_target = parsed_hit.target,
    });
    return &self.breakpoints.items[self.breakpoints.items.len - 1];
}

pub fn on_threads(self: *DapSession, req_seq: i64, out_msgs: *std.ArrayList([]u8)) !void {
    assert(out_msgs.items.len <= 1024);
    const label = if (self.mode == .counterexample)
        "TLA+ Trace Replay"
    else
        "TLA+ State Explorer";
    var body: std.ArrayList(u8) = .empty;
    defer body.deinit(self.gpa);
    try body.print(self.gpa, "{{\"threads\":[{{\"id\":1,\"name\":\"{s}\"}}]}}", .{label});
    try self.push_ok(req_seq, "threads", body.items, out_msgs);
    assert(body.items.len > 0);
}

pub fn on_stack_trace(
    self: *DapSession,
    req_seq: i64,
    args: ?std.json.Value,
    out_msgs: *std.ArrayList([]u8),
) !void {
    assert(out_msgs.items.len <= 1024);
    var body: std.ArrayList(u8) = .empty;
    defer body.deinit(self.gpa);
    try body.appendSlice(self.gpa, "{\"stackFrames\":[");

    if (self.history.items.len == 0) {
        try body.appendSlice(self.gpa, "],\"totalFrames\":0}");
        return try self.push_ok(req_seq, "stackTrace", body.items, out_msgs);
    }
    const total = self.cursor + 1;
    const start_f: usize = @intCast(@max(@as(i64, 0), get_int(args, "startFrame") orelse 0));
    const max_levels: usize = @intCast(@max(@as(i64, 1), get_int(args, "levels") orelse 64));
    const lim = @min(total, start_f + @min(max_levels, 64));

    var emitted: usize = 0;
    var f = start_f;
    while (f < lim) : (f += 1) {
        const step_idx = self.cursor - f;
        if (emitted > 0) try body.append(self.gpa, ',');
        try append_stack_frame_json(self, &body, step_idx);
        emitted += 1;
    }
    try body.print(self.gpa, "],\"totalFrames\":{d}}}", .{total});
    try self.push_ok(req_seq, "stackTrace", body.items, out_msgs);
    assert(self.cursor < self.history.items.len);
}

pub fn append_stack_frame_json(
    self: *const DapSession,
    out: *std.ArrayList(u8),
    step_idx: usize,
) !void {
    assert(step_idx < self.history.items.len);
    const st = &self.history.items[step_idx];
    var name_buf: std.ArrayList(u8) = .empty;
    defer name_buf.deinit(self.gpa);
    try name_buf.print(self.gpa, "State {d}: {s}", .{ step_idx + 1, st.action_label });
    if (self.mode == .counterexample and step_idx + 1 == self.history.items.len and
        self.check_status != .ok)
    {
        try name_buf.print(self.gpa, " [{s}]", .{self.check_status.label()});
    }
    if (self.loop_to) |lt| {
        if (lt == step_idx) try name_buf.appendSlice(self.gpa, " [lasso]");
    }

    const src_name = self.source_name orelse "Spec.tla";
    const src_path = self.source_path orelse src_name;
    try out.print(self.gpa, "{{\"id\":{d},\"name\":", .{step_idx + 1});
    try lsp_text.append_json_string(self.gpa, out, name_buf.items);
    try out.appendSlice(self.gpa, ",\"source\":{\"name\":");
    try lsp_text.append_json_string(self.gpa, out, src_name);
    try out.appendSlice(self.gpa, ",\"path\":");
    try lsp_text.append_json_string(self.gpa, out, src_path);
    try out.print(
        self.gpa,
        "}},\"line\":{d},\"column\":{d},\"endLine\":{d}}}",
        .{ st.line_start, st.col_start, st.line_end },
    );
    assert(st.line_end >= st.line_start);
}

pub fn on_scopes(
    self: *DapSession,
    req_seq: i64,
    args: ?std.json.Value,
    out_msgs: *std.ArrayList([]u8),
) !void {
    assert(out_msgs.items.len <= 1024);
    const step_idx = self.step_idx_from_frame(get_int(args, "frameId"));
    const ref_state = try self.alloc_var_handle(.{ .scope_state = step_idx });
    const ref_changed = try self.alloc_var_handle(.{ .scope_changed = step_idx });
    const ref_consts = try self.alloc_var_handle(.{ .scope_constants = {} });
    const ref_meta = try self.alloc_var_handle(.{ .scope_meta = step_idx });

    var body: std.ArrayList(u8) = .empty;
    defer body.deinit(self.gpa);
    try body.print(
        self.gpa,
        "{{\"scopes\":[" ++
            "{{\"name\":\"State Variables\",\"variablesReference\":{d}," ++
            "\"expensive\":false}}," ++
            "{{\"name\":\"Changed Variables\",\"variablesReference\":{d}," ++
            "\"expensive\":false}}," ++
            "{{\"name\":\"Constants\",\"variablesReference\":{d},\"expensive\":false}}," ++
            "{{\"name\":\"Trace Metadata\",\"variablesReference\":{d},\"expensive\":false}}" ++
            "]}}",
        .{ ref_state, ref_changed, ref_consts, ref_meta },
    );
    try self.push_ok(req_seq, "scopes", body.items, out_msgs);
    assert(ref_meta > 0);
}

pub fn on_variables(
    self: *DapSession,
    req_seq: i64,
    args: ?std.json.Value,
    out_msgs: *std.ArrayList([]u8),
) !void {
    assert(out_msgs.items.len <= 1024);
    const ref_i = get_int(args, "variablesReference") orelse 0;
    const start_i: usize = @intCast(@max(@as(i64, 0), get_int(args, "start") orelse 0));
    const count_i: usize = @intCast(@max(@as(i64, 0), get_int(args, "count") orelse 0));

    var body: std.ArrayList(u8) = .empty;
    defer body.deinit(self.gpa);
    try body.appendSlice(self.gpa, "{\"variables\":[");

    if (ref_i >= 1 and @as(usize, @intCast(ref_i)) <= self.var_handles.items.len) {
        const handle = self.var_handles.items[@as(usize, @intCast(ref_i)) - 1];
        try self.emit_handle_variables(&body, handle, start_i, count_i);
    }
    try body.appendSlice(self.gpa, "]}");
    try self.push_ok(req_seq, "variables", body.items, out_msgs);
    assert(body.items.len >= 15);
}
