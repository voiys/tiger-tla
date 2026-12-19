//! Successful-run finalization: coverage gates, witness prefix, and eval errors.

const std = @import("std");
const assert = std.debug.assert;
const trace_engine = @import("trace_engine.zig");
const trace_types = @import("trace_types.zig");
const value = @import("value.zig");

const ValueId = value.ValueId;
const Error = trace_types.Error;
const exit_ok = trace_types.exit_ok;
const exit_coverage_failed = trace_types.exit_coverage_failed;
const exit_runtime_error = trace_types.exit_runtime_error;
const TraceResult = trace_types.TraceResult;
const StepNode = trace_types.StepNode;
const make_error = trace_types.make_error;
const none_u32 = trace_types.none_u32;
const act_init = trace_types.act_init;
const act_stutter = trace_types.act_stutter;
const sort_and_dedup_strings = trace_types.sort_and_dedup_strings;
const contains_sorted = trace_types.contains_sorted;
const free_list = trace_types.free_list;
const Engine = trace_engine.Engine;

const prefix_states_cap: usize = 512;

pub fn finish_ok(self: *Engine) Error!TraceResult {
    assert(self.frontier.items.len > 0);
    assert(self.obs.items.len > 0);
    const best = self.pick_best_node(self.frontier.items);
    const nd = self.nodes.items[best];
    var res: TraceResult = .{
        .status = .ok,
        .exit_code = exit_ok,
        .lines_processed = @intCast(self.obs.items.len),
        .states_matched = @intCast(self.obs.items.len),
        .hidden_steps_used = nd.hidden_total,
        .stutter_count = nd.stutter_total,
        .matched_prefix = try self.format_witness_prefix(best),
    };
    errdefer res.deinit(self.gpa);
    try self.populate_coverage(best, &res);
    try self.apply_coverage_gates(&res);
    return res;
}

pub fn apply_coverage_gates(self: *const Engine, res: *TraceResult) Error!void {
    assert(res.status == .ok);
    assert(res.exit_code == 0);
    if (self.opts.require_all_actions and res.missing_actions.len > 0) {
        res.status = .coverage_failed;
        res.exit_code = exit_coverage_failed;
        res.message = try std.fmt.allocPrint(
            self.gpa,
            "Action coverage gate failed: {d} spec action(s) not exercised (e.g. '{s}').",
            .{ res.missing_actions.len, res.missing_actions[0] },
        );
        return;
    }
    if (self.opts.require_all_fields and res.missing_fields.len > 0) {
        res.status = .coverage_failed;
        res.exit_code = exit_coverage_failed;
        res.message = try std.fmt.allocPrint(
            self.gpa,
            "Field coverage gate failed: {d} spec variable(s) omitted on at least one row " ++
                "(e.g. '{s}').",
            .{ res.missing_fields.len, res.missing_fields[0] },
        );
        return;
    }
    if (self.opts.max_stutters) |max_s| {
        if (res.stutter_count > max_s) {
            res.status = .coverage_failed;
            res.exit_code = exit_coverage_failed;
            res.message = try std.fmt.allocPrint(
                self.gpa,
                "Stutter gate failed: trace had {d} stutter step(s), max_stutters={d}.",
                .{ res.stutter_count, max_s },
            );
        }
    }
}

pub fn populate_coverage(self: *const Engine, leaf: u32, res: *TraceResult) Error!void {
    assert(leaf < self.nodes.items.len);
    assert(self.field_seen.items.len == self.n);
    var covered_a: std.ArrayList([]const u8) = .empty;
    errdefer free_list(self.gpa, &covered_a);
    var cur = leaf;
    var guard: usize = 0;
    while (cur != none_u32) : (guard += 1) {
        assert(guard <= self.nodes.items.len);
        const nd = self.nodes.items[cur];
        if (nd.act >= 0) {
            const a = self.env.actions.items[@intCast(nd.act)];
            try covered_a.append(
                self.gpa,
                try self.gpa.dupe(u8, self.env.name_text(a.name)),
            );
        }
        cur = nd.parent;
    }
    sort_and_dedup_strings(self.gpa, &covered_a);

    var all_a: std.ArrayList([]const u8) = .empty;
    defer free_list(self.gpa, &all_a);
    for (self.env.actions.items) |a| {
        try all_a.append(self.gpa, try self.gpa.dupe(u8, self.env.name_text(a.name)));
    }
    sort_and_dedup_strings(self.gpa, &all_a);

    var missing_a: std.ArrayList([]const u8) = .empty;
    errdefer free_list(self.gpa, &missing_a);
    for (all_a.items) |name| {
        if (!contains_sorted(covered_a.items, name)) {
            try missing_a.append(self.gpa, try self.gpa.dupe(u8, name));
        }
    }
    res.covered_actions = try covered_a.toOwnedSlice(self.gpa);
    res.missing_actions = try missing_a.toOwnedSlice(self.gpa);
    try self.populate_field_coverage(res);
}

pub fn populate_field_coverage(self: *const Engine, res: *TraceResult) Error!void {
    assert(self.field_seen.items.len == self.n);
    assert(self.field_omitted.items.len == self.n);
    assert(res.covered_fields.len == 0);
    var cov: std.ArrayList([]const u8) = .empty;
    errdefer free_list(self.gpa, &cov);
    var miss: std.ArrayList([]const u8) = .empty;
    errdefer free_list(self.gpa, &miss);
    for (self.env.vars.items, 0..) |v, k| {
        const dup = try self.gpa.dupe(u8, self.env.name_text(v));
        const is_cov = if (self.opts.require_all_fields)
            self.field_seen.items[k] and !self.field_omitted.items[k]
        else
            self.field_seen.items[k];
        if (is_cov) {
            try cov.append(self.gpa, dup);
        } else {
            try miss.append(self.gpa, dup);
        }
    }
    sort_and_dedup_strings(self.gpa, &cov);
    sort_and_dedup_strings(self.gpa, &miss);
    res.covered_fields = try cov.toOwnedSlice(self.gpa);
    res.missing_fields = try miss.toOwnedSlice(self.gpa);
}

pub fn pick_best_node(self: *const Engine, list: []const u32) u32 {
    assert(list.len > 0);
    var best = list[0];
    var best_nd = self.nodes.items[best];
    for (list[1..]) |nid| {
        const nd = self.nodes.items[nid];
        const better_clean = (nd.violated_inv == none_u32) and
            (best_nd.violated_inv != none_u32);
        const same_clean = (nd.violated_inv == none_u32) ==
            (best_nd.violated_inv == none_u32);
        const better_cost = same_clean and (nd.hidden_total < best_nd.hidden_total or
            (nd.hidden_total == best_nd.hidden_total and
                nd.stutter_total < best_nd.stutter_total));
        if (better_clean or better_cost) {
            best = nid;
            best_nd = nd;
        }
    }
    assert(best < self.nodes.items.len);
    return best;
}

pub fn format_witness_prefix(self: *Engine, leaf: u32) Error![]u8 {
    assert(leaf < self.nodes.items.len);
    var chain: std.ArrayList(u32) = .empty;
    defer chain.deinit(self.gpa);
    var cur = leaf;
    var guard: usize = 0;
    while (cur != none_u32) : (guard += 1) {
        assert(guard <= self.nodes.items.len);
        try chain.append(self.gpa, cur);
        cur = self.nodes.items[cur].parent;
    }
    std.mem.reverse(u32, chain.items);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(self.gpa);
    const cap = @min(chain.items.len, prefix_states_cap);
    var prev_row: ?[]const ValueId = null;
    var i: usize = 0;
    while (i < cap) : (i += 1) {
        const nid = chain.items[i];
        const nd = self.nodes.items[nid];
        const r = self.row(nid);
        try self.write_prefix_state(
            &out,
            i + 1,
            nd,
            r,
            if (self.opts.diff_trace) prev_row else null,
        );
        prev_row = r;
    }
    if (chain.items.len > cap) {
        try out.print(
            self.gpa,
            "... ({d} more states omitted)\n",
            .{chain.items.len - cap},
        );
    }
    return out.toOwnedSlice(self.gpa);
}

pub fn write_prefix_state(
    self: *Engine,
    out: *std.ArrayList(u8),
    step_num: usize,
    nd: StepNode,
    r: []const ValueId,
    prev: ?[]const ValueId,
) Error!void {
    assert(step_num >= 1);
    assert(r.len == self.n);
    if (nd.act == act_init) {
        try out.print(self.gpa, "State {d}: <Initial predicate>", .{step_num});
    } else if (nd.act == act_stutter) {
        try out.print(self.gpa, "State {d}: <Stuttering>", .{step_num});
    } else {
        const a = self.env.actions.items[@intCast(nd.act)];
        try out.print(self.gpa, "State {d}: <{s}{s}>", .{
            step_num,
            self.env.name_text(a.name),
            self.env.action_params(a),
        });
    }
    if (nd.obs_idx == none_u32) {
        try out.appendSlice(self.gpa, " [hidden]\n");
    } else {
        try out.print(self.gpa, " [line {d}]\n", .{self.obs.items[nd.obs_idx].line});
    }
    var changed: usize = 0;
    for (self.env.vars.items, 0..) |v, k| {
        if (prev) |pr| {
            const same = self.env.pool.value_eq(r[k], pr[k]) catch |e| switch (e) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => false,
            };
            if (same) continue;
        }
        changed += 1;
        try out.print(self.gpa, "  /\\ {s} = ", .{self.env.name_text(v)});
        self.env.pool.format_value(r[k], out) catch return error.OutOfMemory;
        try out.append(self.gpa, '\n');
    }
    if (prev != null and changed == 0) {
        try out.appendSlice(self.gpa, "  (unchanged)\n");
    }
}

pub fn eval_error(
    self: *const Engine,
    err: value.Error,
    line: u32,
    prefix: []const u8,
) Error!TraceResult {
    assert(prefix.len > 0);
    if (err == error.OutOfMemory) return error.OutOfMemory;
    const txt = self.env.error_text();
    var r = try make_error(
        self.gpa,
        .runtime_error,
        exit_runtime_error,
        line,
        "{s}{s}",
        .{ prefix, if (txt.len > 0) txt else @errorName(err) },
    );
    r.lines_processed = @intCast(self.obs.items.len);
    assert(r.exit_code == exit_runtime_error);
    return r;
}
