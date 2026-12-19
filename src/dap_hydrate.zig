//! DAP session model hydration: trace replay rows, explorer init, and predicate locations.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const intern = @import("intern.zig");
const parser = @import("parser.zig");
const trace_viz = @import("trace_viz.zig");
const types = @import("types.zig");
const value = @import("value.zig");
const promote_row = trace_viz.promote_row;
const find_matching_row = trace_viz.find_matching_row;

const ValueId = value.ValueId;
const StrId = intern.StrId;
const invalid = intern.invalid_id;
const dap_types = @import("dap_types.zig");
const dap_util = @import("dap_util.zig");
const DapSession = @import("dap.zig").DapSession;
const DebugStep = dap_types.DebugStep;
const max_history_steps = dap_types.max_history_steps;
const parse_line_number_from_loc = dap_util.parse_line_number_from_loc;

pub fn cache_spec_lines(self: *DapSession) void {
    const b = self.bundle orelse return;
    assert(b.env_ready);
    self.init_line_start = 1;
    self.init_line_end = 1;
    self.next_line_start = 1;
    self.next_line_end = 1;
    if (b.env.init_preds.items.len > 0) {
        const p = b.env.init_preds.items[0];
        const loc = resolve_pred_loc(self, p.name, p.node);
        if (loc.line_start > 0) {
            self.init_line_start = loc.line_start;
            self.init_line_end = @max(loc.line_start, loc.line_end);
        }
    }
    if (b.env.next_root) |nr| {
        const loc = resolve_pred_loc(self, nr.name, nr.node);
        if (loc.line_start > 0) {
            self.next_line_start = loc.line_start;
            self.next_line_end = @max(loc.line_start, loc.line_end);
        }
    }
    assert(self.init_line_end >= self.init_line_start);
}

pub fn resolve_pred_loc(self: *const DapSession, name: StrId, node: ast.NodeId) ast.SrcLoc {
    const b = self.bundle.?;
    assert(b.env_ready);
    if (name != invalid) {
        if (b.env.lookup_sym_with_parent(b.root, name)) |sym| {
            if (sym.kind == .def) {
                const def = b.env.def_of(sym.id);
                if (def.loc.line_start > 0) return def.loc;
            }
        }
    }
    if (node != invalid and node < b.store.locs.items.len) {
        const l = b.store.loc_of(node);
        if (l.line_start > 0) return l;
    }
    assert(b.root < b.store.modules.items.len);
    return .{ .line_start = 1, .col_start = 1, .line_end = 1, .col_end = 1 };
}

pub fn populate_from_check_result(self: *DapSession, res: *const types.CheckResult) !void {
    const b = self.bundle orelse return;
    assert(b.env_ready);
    self.check_status = res.status;
    if (res.violated_name) |vn| {
        self.violated_name = try self.gpa.dupe(u8, vn);
    }
    const trace_txt = res.trace_text orelse return;
    if (res.status == .ok or trace_txt.len == 0) return;

    var parsed = try trace_viz.parse_trace(self.gpa, trace_txt, .{
        .status = res.status,
        .violated_name = res.violated_name,
        .loop_to = res.loop_to,
    });
    defer parsed.deinit(self.gpa);
    if (parsed.steps.items.len == 0) return;

    self.mode = .counterexample;
    try hydrate_parsed_trace(self, &parsed);
    if (parsed.loop_to) |lt| {
        if (lt >= 1 and lt <= self.history.items.len) self.loop_to = lt - 1;
    }
    if (parsed.loop_action) |la| {
        self.loop_action = try self.gpa.dupe(u8, la);
    }
    self.stuttering = parsed.stuttering;
    assert(self.cursor == 0);
}

pub fn hydrate_parsed_trace(self: *DapSession, parsed: *const trace_viz.ParsedTrace) !void {
    const b = self.bundle.?;
    assert(b.env_ready);
    assert(parsed.steps.items.len > 0);
    const n = b.env.var_count();

    const step0 = &parsed.steps.items[0];
    const row0 = try hydrate_init_step(self, step0, n);
    errdefer self.gpa.free(row0);
    const lbl0 = try self.gpa.dupe(u8, step0.action_short);
    errdefer self.gpa.free(lbl0);
    try self.history.append(self.gpa, .{
        .vals = row0,
        .action_idx = -1,
        .action_label = lbl0,
        .line_start = self.init_line_start,
        .line_end = self.init_line_end,
        .col_start = 1,
    });

    var i: usize = 1;
    while (i < parsed.steps.items.len and
        self.history.items.len < max_history_steps) : (i += 1)
    {
        const st = &parsed.steps.items[i];
        const prev = &self.history.items[i - 1];
        const hydrated = try hydrate_next_step(self, prev.vals, st, n);
        try self.history.append(self.gpa, hydrated);
    }
}

pub fn hydrate_init_step(
    self: *DapSession,
    step0: *const trace_viz.TraceStep,
    n: u32,
) ![]ValueId {
    const b = self.bundle.?;
    assert(b.env_ready);
    assert(step0.state_num >= 1);
    if (n == 0) return try self.gpa.alloc(ValueId, 0);

    var init_rows: std.ArrayList(ValueId) = .empty;
    defer init_rows.deinit(self.gpa);
    defer b.env.reset_scratch();
    b.env.eval_init(&init_rows) catch |err| if (err == error.OutOfMemory) return err;

    if (try find_matching_row(self.gpa, &b.env, init_rows.items, step0, null, null)) |idx| {
        return try promote_row(self.gpa, &b.env, init_rows.items[idx * n .. (idx + 1) * n]);
    }
    return try hydrate_step_by_eval(self, step0, n);
}

pub fn hydrate_next_step(
    self: *DapSession,
    prev_vals: []const ValueId,
    st: *const trace_viz.TraceStep,
    n: u32,
) !DebugStep {
    const b = self.bundle.?;
    assert(b.env_ready);
    assert(prev_vals.len == n);

    var succ_rows: std.ArrayList(ValueId) = .empty;
    defer succ_rows.deinit(self.gpa);
    var succ_acts: std.ArrayList(u32) = .empty;
    defer succ_acts.deinit(self.gpa);

    var matched_row: ?[]ValueId = null;
    var matched_act: i32 = -1;
    if (n > 0) {
        defer b.env.reset_scratch();
        b.env.eval_next(prev_vals, &succ_rows, &succ_acts) catch |err| {
            if (err == error.OutOfMemory) return err;
        };
        if (try find_matching_row(
            self.gpa,
            &b.env,
            succ_rows.items,
            st,
            succ_acts.items,
            st.action_short,
        )) |idx| {
            matched_row = try promote_row(
                self.gpa,
                &b.env,
                succ_rows.items[idx * n .. (idx + 1) * n],
            );
            matched_act = @intCast(succ_acts.items[idx]);
        }
    }
    const vals = matched_row orelse try hydrate_step_by_eval(self, st, n);
    errdefer self.gpa.free(vals);
    const loc = step_loc_from_action(self, matched_act, st.location);
    const lbl = try self.gpa.dupe(u8, st.action_short);
    errdefer self.gpa.free(lbl);
    return .{
        .vals = vals,
        .action_idx = matched_act,
        .action_label = lbl,
        .line_start = loc.line_start,
        .line_end = @max(loc.line_start, loc.line_end),
        .col_start = @max(@as(u32, 1), loc.col_start),
    };
}

pub fn hydrate_step_by_eval(
    self: *DapSession,
    st: *const trace_viz.TraceStep,
    n: u32,
) ![]ValueId {
    const b = self.bundle.?;
    assert(b.env_ready);
    assert(n == b.env.var_count());
    const out = try self.gpa.alloc(ValueId, n);
    errdefer self.gpa.free(out);
    for (b.env.vars.items, 0..) |vname, k| {
        const entry = st.find_var(b.env.name_text(vname));
        if (entry) |e| {
            out[k] = eval_promoted_const(self, e.value) catch value.false_id;
        } else {
            out[k] = value.false_id;
        }
    }
    return out;
}

pub fn eval_promoted_const(self: *DapSession, expr_text: []const u8) !ValueId {
    const b = self.bundle.?;
    assert(b.env_ready);
    assert(expr_text.len > 0);
    const cp = parser.StoreCheckpoint.init(&b.store);
    const old_cache = b.env.node_cache.items.len;
    const wrapped = try std.fmt.allocPrint(
        self.gpa,
        "---- MODULE __DapHydrate ----\n__dap_h == {s}\n====\n",
        .{expr_text},
    );
    defer self.gpa.free(wrapped);
    var pdiag: parser.Diagnostic = .{};
    const mod_id = try parser.parse_module_diagnostic(
        self.gpa,
        &b.strings,
        &b.store,
        wrapped,
        &pdiag,
    );
    defer {
        b.env.reset_scratch();
        b.env.node_cache.shrinkRetainingCapacity(old_cache);
        cp.restore(&b.store);
    }
    try b.env.sync_node_cache();
    const mod = b.store.modules.items[mod_id];
    const defs = ast.AstStore.get_slice(ast.DefId, &b.store.def_ids, mod.defs);
    if (defs.len == 0) return error.EmptyExpr;
    const def = b.env.def_of(defs[0]);
    const v = try b.env.eval_value(.{
        .name = def.name,
        .node = def.body,
        .env = b.env.root_env(),
    }, null, null);
    return try b.env.pool.promote(v);
}

pub fn populate_explorer_init(self: *DapSession) !void {
    const b = self.bundle orelse return;
    assert(b.env_ready);
    self.mode = .explorer;
    const n = b.env.var_count();
    var init_rows: std.ArrayList(ValueId) = .empty;
    defer init_rows.deinit(self.gpa);
    defer b.env.reset_scratch();
    if (n > 0) b.env.eval_init(&init_rows) catch |err| if (err == error.OutOfMemory) return err;

    const row = if (n > 0 and init_rows.items.len >= n)
        try promote_row(self.gpa, &b.env, init_rows.items[0..n])
    else
        try self.gpa.alloc(ValueId, 0);
    errdefer self.gpa.free(row);
    const lbl = try self.gpa.dupe(u8, "Initial predicate");
    errdefer self.gpa.free(lbl);
    try self.history.append(self.gpa, .{
        .vals = row,
        .action_idx = -1,
        .action_label = lbl,
        .line_start = self.init_line_start,
        .line_end = self.init_line_end,
        .col_start = 1,
    });
    assert(self.history.items.len == 1);
}

pub fn step_loc_from_action(
    self: *const DapSession,
    act_idx: i32,
    loc_text: ?[]const u8,
) ast.SrcLoc {
    const b = self.bundle.?;
    assert(b.env_ready);
    if (act_idx >= 0 and @as(usize, @intCast(act_idx)) < b.env.actions.items.len) {
        const a = b.env.actions.items[@intCast(act_idx)];
        const loc = resolve_pred_loc(self, a.name, a.node);
        if (loc.line_start > 0) return loc;
    }
    if (loc_text) |lt| {
        if (parse_line_number_from_loc(lt)) |ln| {
            return .{ .line_start = ln, .col_start = 1, .line_end = ln, .col_end = 1 };
        }
    }
    assert(self.next_line_start >= 1);
    return .{
        .line_start = self.next_line_start,
        .col_start = 1,
        .line_end = self.next_line_end,
        .col_end = 1,
    };
}
