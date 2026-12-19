//! Divergence diagnostics: candidate actions, variable diffs, and messages.

const std = @import("std");
const assert = std.debug.assert;
const trace_engine = @import("trace_engine.zig");
const trace_types = @import("trace_types.zig");
const value = @import("value.zig");

const ValueId = value.ValueId;
const Error = trace_types.Error;
const exit_diverged = trace_types.exit_diverged;
const VarDiff = trace_types.VarDiff;
const TraceResult = trace_types.TraceResult;
const none_u32 = trace_types.none_u32;
const sort_and_dedup_strings = trace_types.sort_and_dedup_strings;
const free_list = trace_types.free_list;
const free_diffs = trace_types.free_diffs;
const Engine = trace_engine.Engine;

pub fn build_divergence(self: *Engine, oi: u32) Error!TraceResult {
    assert(oi < self.obs.items.len);
    assert(self.next.items.len == 0);
    const o = self.obs.items[oi];
    var cand_acts: std.ArrayList([]const u8) = .empty;
    errdefer free_list(self.gpa, &cand_acts);
    var best_row: std.ArrayList(ValueId) = .empty;
    defer best_row.deinit(self.gpa);
    try self.collect_divergence_candidates(oi, &best_row, &cand_acts);
    sort_and_dedup_strings(self.gpa, &cand_acts);
    var diffs: std.ArrayList(VarDiff) = .empty;
    errdefer free_diffs(self.gpa, &diffs);
    if (best_row.items.len == self.n) {
        try self.build_var_diffs(oi, best_row.items, &diffs);
    }
    const prev_best: ?u32 = if (oi > 0 and self.frontier.items.len > 0)
        self.pick_best_node(self.frontier.items)
    else
        null;
    var res: TraceResult = .{
        .status = .diverged,
        .exit_code = exit_diverged,
        .lines_processed = @intCast(self.obs.items.len),
        .states_matched = oi,
        .hidden_steps_used = if (prev_best) |pb| self.nodes.items[pb].hidden_total else 0,
        .stutter_count = if (prev_best) |pb| self.nodes.items[pb].stutter_total else 0,
        .diverged_line = o.line,
        .message = try self.format_divergence_msg(oi, cand_acts.items),
        .matched_prefix = if (prev_best) |pb| try self.format_witness_prefix(pb) else null,
        .diffs = try diffs.toOwnedSlice(self.gpa),
        .candidate_actions = try cand_acts.toOwnedSlice(self.gpa),
    };
    errdefer res.deinit(self.gpa);
    if (prev_best) |pb| try self.populate_coverage(pb, &res);
    return res;
}

pub fn collect_divergence_candidates(
    self: *Engine,
    oi: u32,
    best_row: *std.ArrayList(ValueId),
    cand_acts: *std.ArrayList([]const u8),
) Error!void {
    assert(oi < self.obs.items.len);
    assert(best_row.items.len == 0);
    var best_mm: usize = std.math.maxInt(usize);
    if (oi == 0 and self.obs.items[0].action == none_u32 and
        self.obs.items[0].args == none_u32)
    {
        for (self.frontier.items) |fid| {
            const r = self.row(fid);
            const mm = self.count_mismatches(oi, r) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => continue,
            };
            if (mm < best_mm) {
                best_mm = mm;
                best_row.clearRetainingCapacity();
                try best_row.appendSlice(self.gpa, r);
            }
        }
        return;
    }
    const limit = @min(self.frontier.items.len, 64);
    var idx: usize = 0;
    while (idx < limit) : (idx += 1) {
        try self.scan_divergence_from(
            self.frontier.items[idx],
            oi,
            &best_mm,
            best_row,
            cand_acts,
        );
    }
}

pub fn scan_divergence_from(
    self: *Engine,
    fid: u32,
    oi: u32,
    best_mm: *usize,
    best_row: *std.ArrayList(ValueId),
    cand_acts: *std.ArrayList([]const u8),
) Error!void {
    assert(fid < self.nodes.items.len);
    assert(oi < self.obs.items.len);
    self.cur.clearRetainingCapacity();
    try self.cur.appendSlice(self.gpa, self.row(fid));
    self.succ_rows.clearRetainingCapacity();
    self.succ_acts.clearRetainingCapacity();
    self.env.eval_next(self.cur.items, &self.succ_rows, &self.succ_acts) catch |err| {
        self.env.reset_scratch();
        switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return,
        }
    };
    for (self.succ_acts.items, 0..) |ai, k| {
        const a = self.env.actions.items[ai];
        const label = try std.fmt.allocPrint(
            self.gpa,
            "{s}{s}",
            .{ self.env.name_text(a.name), self.env.action_params(a) },
        );
        try cand_acts.append(self.gpa, label);
        const t = self.succ_rows.items[k * self.n ..][0..self.n];
        const mm = self.count_mismatches(oi, t) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => continue,
        };
        if (mm < best_mm.*) {
            best_mm.* = mm;
            best_row.clearRetainingCapacity();
            for (t) |v| {
                const pv = self.env.pool.promote(v) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => break,
                };
                try best_row.append(self.gpa, pv);
            }
            if (best_row.items.len != self.n) best_row.clearRetainingCapacity();
        }
    }
    self.env.reset_scratch();
}

pub fn count_mismatches(self: *Engine, oi: u32, r: []const ValueId) value.Error!usize {
    assert(oi < self.obs.items.len);
    assert(r.len == self.n);
    var mm: usize = 0;
    var k: usize = 0;
    while (k < self.n) : (k += 1) {
        const j = self.obs_val(oi, k);
        if (j == none_u32) continue;
        if (!try self.matcher.matches(j, r[k])) mm += 1;
    }
    return mm;
}

pub fn build_var_diffs(
    self: *Engine,
    oi: u32,
    r: []const ValueId,
    out: *std.ArrayList(VarDiff),
) Error!void {
    assert(oi < self.obs.items.len);
    assert(r.len == self.n);
    var k: usize = 0;
    while (k < self.n) : (k += 1) {
        const j = self.obs_val(oi, k);
        if (j == none_u32) continue;
        const eq = self.matcher.matches(j, r[k]) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => false,
        };
        if (eq) continue;
        var exp_buf: std.ArrayList(u8) = .empty;
        defer exp_buf.deinit(self.gpa);
        self.env.pool.format_value(r[k], &exp_buf) catch return error.OutOfMemory;
        const vname = try self.gpa.dupe(u8, self.env.name_text(self.env.vars.items[k]));
        errdefer self.gpa.free(vname);
        const expected = try exp_buf.toOwnedSlice(self.gpa);
        errdefer self.gpa.free(expected);
        const observed = try self.gpa.dupe(u8, self.doc.raw(j));
        errdefer self.gpa.free(observed);
        try out.append(self.gpa, .{
            .variable = vname,
            .expected = expected,
            .observed = observed,
        });
    }
}

pub fn format_divergence_msg(
    self: *const Engine,
    oi: u32,
    cands: []const []const u8,
) Error![]u8 {
    assert(oi < self.obs.items.len);
    const o = self.obs.items[oi];
    assert(o.line >= 1);
    if (oi == 0 and o.action == none_u32) {
        if (self.opts.max_hidden_steps > 0) {
            return std.fmt.allocPrint(
                self.gpa,
                "Trace diverged at line {d}: no initial state matched " ++
                    "(hidden step budget {d} exhausted).",
                .{ o.line, self.opts.max_hidden_steps },
            );
        }
        return std.fmt.allocPrint(
            self.gpa,
            "Trace diverged at line {d}: observation does not match any Init state.",
            .{o.line},
        );
    }
    if (o.action != none_u32) {
        return std.fmt.allocPrint(
            self.gpa,
            "Trace diverged at line {d}: no transition via action '{s}' matched " ++
                "({d} candidate actions enabled, max_hidden_steps={d}).",
            .{ o.line, self.doc.str(o.action), cands.len, self.opts.max_hidden_steps },
        );
    }
    if (self.opts.max_hidden_steps > 0) {
        return std.fmt.allocPrint(
            self.gpa,
            "Trace diverged at line {d}: no reachable successor matched within " ++
                "max_hidden_steps={d} ({d} direct candidate actions enabled).",
            .{ o.line, self.opts.max_hidden_steps, cands.len },
        );
    }
    return std.fmt.allocPrint(
        self.gpa,
        "Trace diverged at line {d}: no Next transition matched ({d} candidate actions).",
        .{ o.line, cands.len },
    );
}
