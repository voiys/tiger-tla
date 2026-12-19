//! DAP stepping, time travel, explorer BFS and breakpoint matching.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const parser = @import("parser.zig");
const trace_viz = @import("trace_viz.zig");
const value = @import("value.zig");
const promote_row = trace_viz.promote_row;

const ValueId = value.ValueId;
const dap_types = @import("dap_types.zig");
const dap_util = @import("dap_util.zig");
const DapSession = @import("dap.zig").DapSession;
const Breakpoint = dap_types.Breakpoint;
const StepStopReason = dap_types.StepStopReason;
const max_history_steps = dap_types.max_history_steps;
const max_breakpoints = dap_types.max_breakpoints;
const max_explorer_bfs_states = dap_types.max_explorer_bfs_states;
const rows_equal = dap_util.rows_equal;
const hash_row = dap_util.hash_row;
const paths_match = dap_util.paths_match;

pub fn on_step_forward(
    self: *DapSession,
    req_seq: i64,
    cmd: []const u8,
    out_msgs: *std.ArrayList([]u8),
) !void {
    assert(cmd.len > 0);
    assert(out_msgs.items.len <= 1024);
    try self.push_ok(req_seq, cmd, null, out_msgs);
    if (self.history.items.len == 0) {
        return try self.push_stopped(.step, "No trace loaded", out_msgs);
    }
    if (self.cursor + 1 < self.history.items.len) {
        self.cursor += 1;
        self.reset_var_handles();
        return try self.push_stopped(.step, "Stepped forward", out_msgs);
    }
    if (self.mode == .explorer) {
        const advanced = try explore_one_step(self, null);
        self.reset_var_handles();
        if (advanced) {
            return try self.push_stopped(.step, "Explored next state", out_msgs);
        }
        return try self.push_stopped(.exception, "Deadlock: no enabled successors", out_msgs);
    }
    if (self.loop_to) |lt| {
        self.cursor = lt;
        self.reset_var_handles();
        return try self.push_stopped(.step, "Followed liveness lasso back-edge", out_msgs);
    }
    try self.push_stopped(.step, "At end of counterexample trace", out_msgs);
}

pub fn on_step_back(
    self: *DapSession,
    req_seq: i64,
    out_msgs: *std.ArrayList([]u8),
) !void {
    assert(out_msgs.items.len <= 1024);
    try self.push_ok(req_seq, "stepBack", null, out_msgs);
    if (self.cursor > 0) {
        self.cursor -= 1;
        self.reset_var_handles();
        return try self.push_stopped(.step, "Time-traveled backward 1 step", out_msgs);
    }
    assert(self.cursor == 0);
    try self.push_stopped(.entry, "At initial state (State 1)", out_msgs);
}

pub fn on_continue(
    self: *DapSession,
    req_seq: i64,
    out_msgs: *std.ArrayList([]u8),
) !void {
    assert(out_msgs.items.len <= 1024);
    try self.push_ok(req_seq, "continue", "{\"allThreadsContinued\":true}", out_msgs);
    if (self.history.items.len == 0) {
        return try self.push_stopped(.step, "No trace loaded", out_msgs);
    }

    // First scan any existing future history steps for breakpoints.
    var idx = self.cursor + 1;
    while (idx < self.history.items.len) : (idx += 1) {
        if (try check_breakpoints_at_history(self, idx, true)) {
            self.cursor = idx;
            self.reset_var_handles();
            return try self.push_stopped(.breakpoint, "Hit breakpoint", out_msgs);
        }
    }
    if (self.mode == .counterexample) {
        self.cursor = self.history.items.len - 1;
        self.reset_var_handles();
        const reason: StepStopReason = if (self.check_status != .ok) .exception else .step;
        return try self.push_stopped(reason, "Reached end of counterexample", out_msgs);
    }

    // Explorer mode: if breakpoints exist, BFS to first matching state; else advance 1 step.
    if (self.breakpoints.items.len > 0) {
        if (try explore_until_breakpoint(self)) {
            self.reset_var_handles();
            return try self.push_stopped(
                .breakpoint,
                "Hit breakpoint in state space",
                out_msgs,
            );
        }
        self.reset_var_handles();
        return try self.push_stopped(
            .step,
            "No breakpoint hit within bounded state exploration",
            out_msgs,
        );
    }
    const ok = try explore_one_step(self, null);
    self.reset_var_handles();
    try self.push_stopped(
        if (ok) .step else .exception,
        if (ok) "Advanced explorer state" else "Deadlock: no enabled successors",
        out_msgs,
    );
}

pub fn on_reverse_continue(
    self: *DapSession,
    req_seq: i64,
    out_msgs: *std.ArrayList([]u8),
) !void {
    assert(out_msgs.items.len <= 1024);
    try self.push_ok(req_seq, "reverseContinue", null, out_msgs);
    if (self.cursor == 0) {
        return try self.push_stopped(.entry, "At initial state (State 1)", out_msgs);
    }
    var idx = self.cursor;
    while (idx > 0) {
        idx -= 1;
        if (try check_breakpoints_at_history(self, idx, false)) {
            self.cursor = idx;
            self.reset_var_handles();
            return try self.push_stopped(.breakpoint, "Hit breakpoint (reverse)", out_msgs);
        }
    }
    self.cursor = 0;
    self.reset_var_handles();
    try self.push_stopped(.entry, "Reverse-continued to State 1 (Init)", out_msgs);
}

pub fn explore_one_step(self: *DapSession, pick_index: ?usize) !bool {
    const b = self.bundle orelse return false;
    assert(b.env_ready);
    assert(self.history.items.len <= max_history_steps);
    if (self.history.items.len == 0 or self.history.items.len >= max_history_steps) {
        return false;
    }
    const n = b.env.var_count();
    if (n == 0) return false;

    var succ_rows: std.ArrayList(ValueId) = .empty;
    defer succ_rows.deinit(self.gpa);
    var succ_acts: std.ArrayList(u32) = .empty;
    defer succ_acts.deinit(self.gpa);

    b.env.eval_next(self.history.items[self.cursor].vals, &succ_rows, &succ_acts) catch {
        b.env.reset_scratch();
        return false;
    };
    defer b.env.reset_scratch();

    const count = succ_acts.items.len;
    if (count == 0) return false;
    const chosen = if (pick_index) |pi|
        (if (pi < count) pi else return false)
    else
        try choose_explorer_successor(self, succ_rows.items, count, n);

    // If branching from an earlier cursor position, drop the undone future branch.
    if (self.cursor + 1 < self.history.items.len) {
        while (self.history.items.len > self.cursor + 1) {
            var dropped = self.history.pop().?;
            dropped.deinit(self.gpa);
        }
    }
    const raw_slice = succ_rows.items[chosen * n .. (chosen + 1) * n];
    const vals = try promote_row(self.gpa, &b.env, raw_slice);
    errdefer self.gpa.free(vals);
    const ai: i32 = @intCast(succ_acts.items[chosen]);
    const lbl = try self.format_action_label(ai);
    errdefer self.gpa.free(lbl);
    const loc = self.step_loc_from_action(ai, null);
    try self.history.append(self.gpa, .{
        .vals = vals,
        .action_idx = ai,
        .action_label = lbl,
        .line_start = loc.line_start,
        .line_end = @max(loc.line_start, loc.line_end),
        .col_start = @max(@as(u32, 1), loc.col_start),
    });
    self.cursor = self.history.items.len - 1;
    return true;
}

pub fn choose_explorer_successor(
    self: *DapSession,
    rows: []const ValueId,
    count: usize,
    n: u32,
) error{OutOfMemory}!usize {
    assert(count > 0);
    assert(rows.len == count * n);
    const b = self.bundle.?;
    var first_non_self: ?usize = null;
    var r: usize = 0;
    while (r < count) : (r += 1) {
        const cand = rows[r * n .. (r + 1) * n];
        if (!try row_in_history(self, cand)) return r;
        if (first_non_self == null) {
            if (!try rows_equal(&b.env.pool, cand, self.history.items[self.cursor].vals))
                first_non_self = r;
        }
    }
    return first_non_self orelse 0;
}

pub fn row_in_history(self: *DapSession, cand: []const ValueId) error{OutOfMemory}!bool {
    const b = self.bundle.?;
    assert(b.env_ready);
    assert(cand.len == b.env.var_count());
    for (self.history.items) |st| {
        if (try rows_equal(&b.env.pool, cand, st.vals)) return true;
    }
    return false;
}

const BfsNode = struct {
    vals: []ValueId,
    parent: ?usize,
    action_idx: i32,
};

pub fn explore_until_breakpoint(self: *DapSession) !bool {
    const b = self.bundle orelse return false;
    assert(b.env_ready);
    const n = b.env.var_count();
    if (n == 0 or self.history.items.len == 0) return false;

    var queue: std.ArrayList(BfsNode) = .empty;
    defer {
        for (queue.items) |node| self.gpa.free(node.vals);
        queue.deinit(self.gpa);
    }
    var seen: std.AutoHashMapUnmanaged(u64, void) = .empty;
    defer seen.deinit(self.gpa);

    const seed = try self.gpa.dupe(ValueId, self.history.items[self.cursor].vals);
    try queue.append(self.gpa, .{ .vals = seed, .parent = null, .action_idx = -1 });
    try seen.put(self.gpa, hash_row(&b.env.pool, seed), {});

    var head: usize = 0;
    var found: ?usize = null;
    while (head < queue.items.len and queue.items.len < max_explorer_bfs_states) : (head += 1) {
        var succ_rows: std.ArrayList(ValueId) = .empty;
        defer succ_rows.deinit(self.gpa);
        var succ_acts: std.ArrayList(u32) = .empty;
        defer succ_acts.deinit(self.gpa);
        b.env.eval_next(queue.items[head].vals, &succ_rows, &succ_acts) catch {
            b.env.reset_scratch();
            continue;
        };
        const cnt = succ_acts.items.len;
        var r: usize = 0;
        while (r < cnt and queue.items.len < max_explorer_bfs_states) : (r += 1) {
            const raw = succ_rows.items[r * n .. (r + 1) * n];
            const h = hash_row(&b.env.pool, raw);
            if (seen.contains(h)) continue;
            const prom = try promote_row(self.gpa, &b.env, raw);
            errdefer self.gpa.free(prom);
            const ai: i32 = @intCast(succ_acts.items[r]);
            try seen.put(self.gpa, h, {});
            try queue.append(self.gpa, .{ .vals = prom, .parent = head, .action_idx = ai });
            if (try check_breakpoints_for_state(self, ai, prom, null, true)) {
                found = queue.items.len - 1;
                break;
            }
        }
        b.env.reset_scratch();
        if (found != null) break;
    }
    const hit_idx = found orelse return false;
    try append_bfs_path(self, queue.items, hit_idx);
    return true;
}

pub fn append_bfs_path(self: *DapSession, nodes: []const BfsNode, target: usize) !void {
    assert(target > 0);
    assert(target < nodes.len);
    var rev_path: std.ArrayList(usize) = .empty;
    defer rev_path.deinit(self.gpa);
    var cur: ?usize = target;
    var guard: usize = 0;
    while (cur) |idx| : (guard += 1) {
        assert(guard <= nodes.len);
        if (idx == 0) break;
        try rev_path.append(self.gpa, idx);
        cur = nodes[idx].parent;
    }
    while (self.history.items.len > self.cursor + 1) {
        var dropped = self.history.pop().?;
        dropped.deinit(self.gpa);
    }
    var k = rev_path.items.len;
    while (k > 0 and self.history.items.len < max_history_steps) {
        k -= 1;
        const node = nodes[rev_path.items[k]];
        const vals = try self.gpa.dupe(ValueId, node.vals);
        errdefer self.gpa.free(vals);
        const lbl = try self.format_action_label(node.action_idx);
        errdefer self.gpa.free(lbl);
        const loc = self.step_loc_from_action(node.action_idx, null);
        try self.history.append(self.gpa, .{
            .vals = vals,
            .action_idx = node.action_idx,
            .action_label = lbl,
            .line_start = loc.line_start,
            .line_end = @max(loc.line_start, loc.line_end),
            .col_start = @max(@as(u32, 1), loc.col_start),
        });
    }
    self.cursor = self.history.items.len - 1;
}

pub fn check_breakpoints_at_history(
    self: *DapSession,
    step_idx: usize,
    count_hits: bool,
) !bool {
    assert(step_idx < self.history.items.len);
    assert(self.breakpoints.items.len <= max_breakpoints);
    const st = &self.history.items[step_idx];
    const nxt: ?[]const ValueId = if (step_idx + 1 < self.history.items.len)
        self.history.items[step_idx + 1].vals
    else if (self.loop_to) |lt|
        self.history.items[lt].vals
    else
        null;
    return try check_breakpoints_for_state(self, st.action_idx, st.vals, nxt, count_hits);
}

pub fn check_breakpoints_for_state(
    self: *DapSession,
    act_idx: i32,
    cur_vals: []const ValueId,
    nxt_vals: ?[]const ValueId,
    count_hits: bool,
) !bool {
    assert(self.breakpoints.items.len <= max_breakpoints);
    const loc = self.step_loc_from_action(act_idx, null);
    const src = self.source_path orelse "Spec.tla";
    for (self.breakpoints.items) |*bp| {
        if (!paths_match(bp.source_path, src)) continue;
        if (!bp_line_matches(self, bp, act_idx, loc)) continue;
        if (bp.condition) |cond| {
            if (!try eval_bool_condition(self, cond, cur_vals, nxt_vals)) continue;
        }
        if (count_hits) {
            bp.hit_count += 1;
            if (!bp.hit_satisfied()) continue;
        }
        return true;
    }
    assert(loc.line_start >= 1);
    return false;
}

pub fn bp_line_matches(
    self: *const DapSession,
    bp: *const Breakpoint,
    act_idx: i32,
    step_loc: ast.SrcLoc,
) bool {
    assert(bp.line >= 1);
    assert(step_loc.line_start >= 1);
    const ls = step_loc.line_start;
    const le = @max(step_loc.line_start, step_loc.line_end);
    if (bp.line >= ls and bp.line <= le) return true;
    if (act_idx >= 0 and bp.line >= self.next_line_start and bp.line <= self.next_line_end) {
        return true;
    }
    // Conditional breakpoints attached to non-action lines (e.g. Inv/VARIABLES) apply broadly.
    if (bp.condition != null and !line_inside_other_action(self, bp.line, act_idx)) {
        return true;
    }
    return false;
}

pub fn line_inside_other_action(self: *const DapSession, line: u32, cur_act: i32) bool {
    const b = self.bundle orelse return false;
    assert(b.env_ready);
    assert(line >= 1);
    for (b.env.actions.items, 0..) |a, ai| {
        if (@as(i32, @intCast(ai)) == cur_act) continue;
        const loc = self.resolve_pred_loc(a.name, a.node);
        if (loc.line_start > 0 and line >= loc.line_start and
            line <= @max(loc.line_start, loc.line_end))
        {
            return true;
        }
    }
    return false;
}

pub fn eval_bool_condition(
    self: *DapSession,
    cond_text: []const u8,
    cur_vals: []const ValueId,
    nxt_vals: ?[]const ValueId,
) !bool {
    const b = self.bundle orelse return false;
    assert(b.env_ready);
    assert(cond_text.len > 0);
    const cp = parser.StoreCheckpoint.init(&b.store);
    const old_cache = b.env.node_cache.items.len;
    const wrapped = try std.fmt.allocPrint(
        self.gpa,
        "---- MODULE __DapCond ----\n__dap_c == {s}\n====\n",
        .{cond_text},
    );
    defer self.gpa.free(wrapped);
    var pdiag: parser.Diagnostic = .{};
    const mod_id = parser.parse_module_diagnostic(
        self.gpa,
        &b.strings,
        &b.store,
        wrapped,
        &pdiag,
    ) catch |e| {
        cp.restore(&b.store);
        if (e == error.OutOfMemory) return error.OutOfMemory;
        return false;
    };
    defer {
        b.env.reset_scratch();
        b.env.node_cache.shrinkRetainingCapacity(old_cache);
        cp.restore(&b.store);
    }
    try b.env.sync_node_cache();
    const mod = b.store.modules.items[mod_id];
    const defs = ast.AstStore.get_slice(ast.DefId, &b.store.def_ids, mod.defs);
    if (defs.len == 0) return false;
    const def = b.env.def_of(defs[0]);
    const v = b.env.eval_value(.{
        .name = def.name,
        .node = def.body,
        .env = b.env.root_env(),
    }, cur_vals, nxt_vals) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return false,
    };
    return b.env.pool.tag(v) == .bool_v and b.env.pool.bool_of(v);
}
