//! DAP live TLA+ `evaluate` (REPL meta commands, expressions) and successor summaries.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const jsonrpc = @import("jsonrpc.zig");
const lsp_text = @import("lsp_text.zig");
const parser = @import("parser.zig");
const value = @import("value.zig");

const ValueId = value.ValueId;
const get_str = jsonrpc.get_str;
const get_int = jsonrpc.get_int;
const dap_types = @import("dap_types.zig");
const dap_util = @import("dap_util.zig");
const DapSession = @import("dap.zig").DapSession;
const ModelBundle = dap_types.ModelBundle;
const EvalOutcome = dap_types.EvalOutcome;
const max_eval_promoted = dap_types.max_eval_promoted;
const format_or_q = dap_util.format_or_q;
const value_type_name = dap_util.value_type_name;
const is_expandable_value = dap_util.is_expandable_value;

pub fn on_evaluate(
    self: *DapSession,
    req_seq: i64,
    args: ?std.json.Value,
    out_msgs: *std.ArrayList([]u8),
) !void {
    assert(out_msgs.items.len <= 1024);
    const raw_expr = get_str(args, "expression") orelse {
        return try self.push_error(req_seq, "evaluate", "Missing expression", out_msgs);
    };
    const expr = std.mem.trim(u8, raw_expr, " \t\r\n");
    if (expr.len == 0) {
        return try self.push_error(req_seq, "evaluate", "Empty expression", out_msgs);
    }
    if (expr[0] == ':') return try handle_meta_repl_command(self, req_seq, expr, out_msgs);
    const step_idx = self.step_idx_from_frame(get_int(args, "frameId"));
    var outcome = try evaluate_tla_expression(self, expr, step_idx);
    defer outcome.deinit(self.gpa);
    if (!outcome.ok) return try self.push_error(req_seq, "evaluate", outcome.text, out_msgs);
    var body: std.ArrayList(u8) = .empty;
    defer body.deinit(self.gpa);
    try body.appendSlice(self.gpa, "{\"result\":");
    try lsp_text.append_json_string(self.gpa, &body, outcome.text);
    try body.appendSlice(self.gpa, ",\"type\":");
    try lsp_text.append_json_string(self.gpa, &body, outcome.type_name);
    try body.print(self.gpa, ",\"variablesReference\":{d}}}", .{outcome.var_ref});
    try self.push_ok(req_seq, "evaluate", body.items, out_msgs);
    assert(body.items.len > 0);
}

pub fn handle_meta_repl_command(
    self: *DapSession,
    req_seq: i64,
    cmd: []const u8,
    out_msgs: *std.ArrayList([]u8),
) !void {
    assert(cmd.len > 0);
    assert(cmd[0] == ':');
    assert(out_msgs.items.len <= 1024);
    var reply: std.ArrayList(u8) = .empty;
    defer reply.deinit(self.gpa);
    var moved = false;

    if (std.mem.eql(u8, cmd, ":help")) {
        try reply.appendSlice(
            self.gpa,
            "Commands: :goto N, :successors, :pick K (0-based), or any TLA+ expression",
        );
    } else if (std.mem.startsWith(u8, cmd, ":goto ")) {
        const num = std.fmt.parseUnsigned(usize, std.mem.trim(u8, cmd[6..], " "), 10) catch 0;
        if (num == 0 or num > self.history.items.len) {
            return self.push_error(req_seq, "evaluate", "State index out of range", out_msgs);
        }
        self.cursor = num - 1;
        self.reset_var_handles();
        moved = true;
        try reply.print(self.gpa, "Jumped to State {d}", .{num});
    } else if (std.mem.eql(u8, cmd, ":successors")) {
        try format_successors_summary(self, &reply, self.cursor);
    } else if (std.mem.startsWith(u8, cmd, ":pick ")) {
        const k = std.fmt.parseUnsigned(usize, std.mem.trim(u8, cmd[6..], " "), 10) catch
            return self.push_error(req_seq, "evaluate", "Invalid successor index", out_msgs);
        if (!(try self.explore_one_step(k))) {
            return self.push_error(
                req_seq,
                "evaluate",
                "Successor index out of range",
                out_msgs,
            );
        }
        self.reset_var_handles();
        moved = true;
        try reply.print(self.gpa, "Stepped to successor {d} (State {d})", .{
            k, self.cursor + 1,
        });
    } else {
        return self.push_error(req_seq, "evaluate", "Unknown :command (try :help)", out_msgs);
    }
    var body: std.ArrayList(u8) = .empty;
    defer body.deinit(self.gpa);
    try body.appendSlice(self.gpa, "{\"result\":");
    try lsp_text.append_json_string(self.gpa, &body, reply.items);
    try body.appendSlice(self.gpa, ",\"variablesReference\":0}");
    try self.push_ok(req_seq, "evaluate", body.items, out_msgs);
    if (moved) try self.push_stopped(.step, reply.items, out_msgs);
}

pub fn evaluate_tla_expression(
    self: *DapSession,
    expr_text: []const u8,
    step_idx: usize,
) !EvalOutcome {
    const b = self.bundle orelse return .{
        .ok = false,
        .text = try self.gpa.dupe(u8, "No model loaded"),
    };
    assert(b.env_ready);
    assert(expr_text.len > 0);
    if (step_idx >= self.history.items.len) {
        return .{ .ok = false, .text = try self.gpa.dupe(u8, "No active state") };
    }
    self.eval_seq += 1;
    const cp = parser.StoreCheckpoint.init(&b.store);
    const old_cache = b.env.node_cache.items.len;
    const wrapped = try std.fmt.allocPrint(
        self.gpa,
        "---- MODULE __DapEval_{d} ----\n__dap_e == {s}\n====\n",
        .{ self.eval_seq, expr_text },
    );
    defer self.gpa.free(wrapped);
    var pdiag: parser.Diagnostic = .{};
    const mod_id = parser.parse_module_diagnostic(
        self.gpa,
        &b.strings,
        &b.store,
        wrapped,
        &pdiag,
    ) catch |err| {
        cp.restore(&b.store);
        if (err == error.OutOfMemory) return error.OutOfMemory;
        const msg = try std.fmt.allocPrint(
            self.gpa,
            "Parse error: {s} (col {d})",
            .{ @errorName(err), pdiag.column },
        );
        return .{ .ok = false, .text = msg };
    };
    defer {
        b.env.reset_scratch();
        b.env.node_cache.shrinkRetainingCapacity(old_cache);
        cp.restore(&b.store);
    }
    try b.env.sync_node_cache();
    return try eval_parsed_module_def(self, b, mod_id, step_idx);
}

pub fn eval_parsed_module_def(
    self: *DapSession,
    b: *ModelBundle,
    mod_id: ast.ModuleId,
    step_idx: usize,
) !EvalOutcome {
    assert(b.env_ready);
    assert(step_idx < self.history.items.len);
    const mod = b.store.modules.items[mod_id];
    const defs = ast.AstStore.get_slice(ast.DefId, &b.store.def_ids, mod.defs);
    if (defs.len == 0) {
        return .{ .ok = false, .text = try self.gpa.dupe(u8, "Could not parse expression") };
    }
    const def = b.env.def_of(defs[0]);
    const cur_vals = self.history.items[step_idx].vals;
    const nxt_vals: ?[]const ValueId = if (step_idx + 1 < self.history.items.len)
        self.history.items[step_idx + 1].vals
    else if (self.loop_to) |lt|
        self.history.items[lt].vals
    else
        null;
    const val = b.env.eval_value(.{
        .name = def.name,
        .node = def.body,
        .env = b.env.root_env(),
    }, cur_vals, nxt_vals) catch {
        const err_txt = b.env.error_text();
        const msg = if (err_txt.len > 0)
            try self.gpa.dupe(u8, err_txt)
        else
            try self.gpa.dupe(u8, "Evaluation failed");
        return .{ .ok = false, .text = msg };
    };
    return try format_eval_outcome(self, b, val);
}

pub fn format_eval_outcome(self: *DapSession, b: *ModelBundle, val: ValueId) !EvalOutcome {
    assert(b.env_ready);
    assert(val != value.none);
    var fmt_buf: std.ArrayList(u8) = .empty;
    errdefer fmt_buf.deinit(self.gpa);
    try format_or_q(self.gpa, &b.env.pool, val, &fmt_buf);
    const tname = value_type_name(&b.env.pool, val);
    var vref: u32 = 0;
    const can_promote = self.eval_promoted_count < max_eval_promoted;
    if (can_promote and is_expandable_value(&b.env.pool, val)) {
        if (b.env.pool.promote(val)) |pv| {
            self.eval_promoted_count += 1;
            vref = try self.alloc_var_handle(.{ .value_ref = pv });
        } else |_| {}
    }
    return .{
        .ok = true,
        .text = try fmt_buf.toOwnedSlice(self.gpa),
        .type_name = tname,
        .var_ref = vref,
    };
}

pub fn count_successors_at(self: *DapSession, step_idx: usize) usize {
    const b = self.bundle orelse return 0;
    assert(b.env_ready);
    if (step_idx >= self.history.items.len or b.env.var_count() == 0) return 0;
    var rows: std.ArrayList(ValueId) = .empty;
    defer rows.deinit(self.gpa);
    var acts: std.ArrayList(u32) = .empty;
    defer acts.deinit(self.gpa);
    b.env.eval_next(self.history.items[step_idx].vals, &rows, &acts) catch {
        b.env.reset_scratch();
        return 0;
    };
    defer b.env.reset_scratch();
    return acts.items.len;
}

pub fn format_successors_summary(
    self: *DapSession,
    out: *std.ArrayList(u8),
    step_idx: usize,
) !void {
    const b = self.bundle orelse return;
    assert(b.env_ready);
    if (step_idx >= self.history.items.len or b.env.var_count() == 0) {
        try out.appendSlice(self.gpa, "0 successors");
        return;
    }
    const n = b.env.var_count();
    var rows: std.ArrayList(ValueId) = .empty;
    defer rows.deinit(self.gpa);
    var acts: std.ArrayList(u32) = .empty;
    defer acts.deinit(self.gpa);
    b.env.eval_next(self.history.items[step_idx].vals, &rows, &acts) catch {
        b.env.reset_scratch();
        try out.appendSlice(self.gpa, "Error evaluating Next");
        return;
    };
    defer b.env.reset_scratch();
    if (acts.items.len == 0) {
        try out.appendSlice(self.gpa, "0 successors (deadlock)");
        return;
    }
    const lim = @min(acts.items.len, 16);
    for (acts.items[0..lim], 0..) |ai, idx| {
        if (idx > 0) try out.appendSlice(self.gpa, "; ");
        const a = b.env.actions.items[ai];
        try out.print(self.gpa, "[{d}] {s}{s}(", .{
            idx, b.env.name_text(a.name), b.env.action_params(a),
        });
        for (b.env.vars.items, 0..) |vn, k| {
            if (k > 0) try out.appendSlice(self.gpa, ", ");
            try out.print(self.gpa, "{s}=", .{b.env.name_text(vn)});
            try format_or_q(self.gpa, &b.env.pool, rows.items[idx * n + k], out);
        }
        try out.append(self.gpa, ')');
    }
    if (acts.items.len > lim) try out.print(self.gpa, " (+{d} more)", .{acts.items.len - lim});
}

pub fn format_action_label(self: *const DapSession, act_idx: i32) ![]u8 {
    const b = self.bundle.?;
    assert(b.env_ready);
    if (act_idx < 0 or @as(usize, @intCast(act_idx)) >= b.env.actions.items.len) {
        return try self.gpa.dupe(u8, "Next");
    }
    const a = b.env.actions.items[@intCast(act_idx)];
    const out = try std.fmt.allocPrint(
        self.gpa,
        "{s}{s}",
        .{ b.env.name_text(a.name), b.env.action_params(a) },
    );
    assert(out.len > 0);
    return out;
}
