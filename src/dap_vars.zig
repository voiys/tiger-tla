//! DAP variables-tree emitters and variable-handle bookkeeping.
const std = @import("std");
const assert = std.debug.assert;
const value = @import("value.zig");

const ValueId = value.ValueId;
const DapSession = @import("dap.zig").DapSession;
const dap_types = @import("dap_types.zig");
const dap_util = @import("dap_util.zig");
const DebugStep = dap_types.DebugStep;
const VarHandle = dap_types.VarHandle;
const max_history_steps = dap_types.max_history_steps;
const max_var_handles = dap_types.max_var_handles;
const max_expand_elems = dap_types.max_expand_elems;
const format_or_q = dap_util.format_or_q;
const append_dap_variable_json = dap_util.append_dap_variable_json;
const value_type_name = dap_util.value_type_name;
const is_expandable_value = dap_util.is_expandable_value;
const page_limit = dap_util.page_limit;

pub fn emit_handle_variables(
    self: *DapSession,
    out: *std.ArrayList(u8),
    handle: VarHandle,
    start: usize,
    count: usize,
) !void {
    assert(out.items.len > 0);
    assert(self.var_handles.items.len <= max_var_handles);
    switch (handle) {
        .scope_state => |idx| try emit_state_vars(self, out, idx, false),
        .scope_changed => |idx| try emit_state_vars(self, out, idx, true),
        .scope_constants => try emit_constant_vars(self, out),
        .scope_meta => |idx| try emit_meta_vars(self, out, idx),
        .value_ref => |vid| try emit_compound_value(self, out, vid, start, count),
    }
}

pub fn emit_state_vars(
    self: *DapSession,
    out: *std.ArrayList(u8),
    step_idx: usize,
    only_changed: bool,
) !void {
    const b = self.bundle orelse return;
    if (step_idx >= self.history.items.len) return;
    assert(b.env_ready);
    const st = &self.history.items[step_idx];
    const prev: ?*const DebugStep = if (step_idx > 0)
        &self.history.items[step_idx - 1]
    else
        null;

    var emitted: usize = 0;
    var fmt_buf: std.ArrayList(u8) = .empty;
    defer fmt_buf.deinit(self.gpa);

    for (b.env.vars.items, 0..) |vname, k| {
        if (k >= st.vals.len) break;
        const cur_v = st.vals[k];
        if (only_changed and prev != null and k < prev.?.vals.len) {
            const pv = prev.?.vals[k];
            if (cur_v == pv or (b.env.pool.value_eq(cur_v, pv) catch |e|
                if (e == error.OutOfMemory) return error.OutOfMemory else false)) continue;
        }
        fmt_buf.clearRetainingCapacity();
        try format_or_q(self.gpa, &b.env.pool, cur_v, &fmt_buf);
        if (only_changed and prev != null and k < prev.?.vals.len) {
            try fmt_buf.appendSlice(self.gpa, "  (was: ");
            try format_or_q(self.gpa, &b.env.pool, prev.?.vals[k], &fmt_buf);
            try fmt_buf.append(self.gpa, ')');
        }
        const child_ref = try maybe_value_handle(self, cur_v);
        if (emitted > 0) try out.append(self.gpa, ',');
        try append_dap_variable_json(
            self.gpa,
            out,
            b.env.name_text(vname),
            fmt_buf.items,
            value_type_name(&b.env.pool, cur_v),
            child_ref,
        );
        emitted += 1;
    }
    assert(emitted <= b.env.vars.items.len);
}

pub fn emit_constant_vars(self: *DapSession, out: *std.ArrayList(u8)) !void {
    const b = self.bundle orelse return;
    assert(b.env_ready);
    var fmt_buf: std.ArrayList(u8) = .empty;
    defer fmt_buf.deinit(self.gpa);
    var emitted: usize = 0;
    var it = b.env.const_vals.iterator();
    while (it.next()) |entry| {
        const ov = entry.value_ptr.*;
        if (ov.val == value.none) continue;
        fmt_buf.clearRetainingCapacity();
        try format_or_q(self.gpa, &b.env.pool, ov.val, &fmt_buf);
        const child_ref = try maybe_value_handle(self, ov.val);
        if (emitted > 0) try out.append(self.gpa, ',');
        try append_dap_variable_json(
            self.gpa,
            out,
            b.env.name_text(entry.key_ptr.*),
            fmt_buf.items,
            value_type_name(&b.env.pool, ov.val),
            child_ref,
        );
        emitted += 1;
    }
    assert(emitted <= b.env.const_vals.count());
}

pub fn emit_meta_vars(self: *DapSession, out: *std.ArrayList(u8), step_idx: usize) !void {
    assert(out.items.len > 0);
    if (step_idx >= self.history.items.len) return;
    const st = &self.history.items[step_idx];
    var num_buf: [64]u8 = undefined;

    try append_dap_variable_json(self.gpa, out, "mode", self.mode.label(), "String", 0);
    const step_str = std.fmt.bufPrint(&num_buf, "{d}", .{step_idx + 1}) catch "1";
    try out.append(self.gpa, ',');
    try append_dap_variable_json(self.gpa, out, "step", step_str, "Int", 0);

    const len_str = std.fmt.bufPrint(&num_buf, "{d}", .{self.history.items.len}) catch "1";
    try out.append(self.gpa, ',');
    try append_dap_variable_json(self.gpa, out, "traceLength", len_str, "Int", 0);

    try out.append(self.gpa, ',');
    try append_dap_variable_json(self.gpa, out, "action", st.action_label, "String", 0);

    try out.append(self.gpa, ',');
    try append_dap_variable_json(
        self.gpa,
        out,
        "status",
        self.check_status.label(),
        "String",
        0,
    );
    if (self.violated_name) |vn| {
        try out.append(self.gpa, ',');
        try append_dap_variable_json(self.gpa, out, "violated", vn, "String", 0);
    }
    if (self.loop_to) |lt| {
        const lstr = std.fmt.bufPrint(&num_buf, "State {d}", .{lt + 1}) catch "State 1";
        try out.append(self.gpa, ',');
        try append_dap_variable_json(self.gpa, out, "lassoTarget", lstr, "String", 0);
    }
    const succ_n = self.count_successors_at(step_idx);
    const sstr = std.fmt.bufPrint(&num_buf, "{d}", .{succ_n}) catch "0";
    try out.append(self.gpa, ',');
    try append_dap_variable_json(self.gpa, out, "enabledSuccessors", sstr, "Int", 0);
    assert(step_idx < self.history.items.len);
}

pub fn emit_compound_value(
    self: *DapSession,
    out: *std.ArrayList(u8),
    vid: ValueId,
    start: usize,
    count: usize,
) !void {
    const b = self.bundle orelse return;
    assert(b.env_ready);
    assert(vid != value.none);
    const p = &b.env.pool;
    const t = p.tag(vid);
    switch (t) {
        .record => try emit_record_children(self, out, vid, start, count),
        .fcn => try emit_fcn_children(self, out, vid, start, count),
        .tuple => try emit_tuple_children(self, out, vid, start, count),
        .set_enum => try emit_set_children(self, out, vid, start, count),
        .interval => try emit_interval_children(self, out, vid, start, count),
        else => try emit_enumerable_set_children(self, out, vid, start, count),
    }
}

/// Appends the DAP variable `key = cv` to `out` (comma separated after the first one) and
/// bumps `emitted`; `expandable` children get a handle so the client can drill into them.
pub fn emit_child(
    self: *DapSession,
    out: *std.ArrayList(u8),
    emitted: *usize,
    key: []const u8,
    cv: ValueId,
    expandable: bool,
) !void {
    assert(emitted.* < max_expand_elems);
    assert(key.len > 0);
    const p = &self.bundle.?.env.pool;
    var vbuf: std.ArrayList(u8) = .empty;
    defer vbuf.deinit(self.gpa);
    try format_or_q(self.gpa, p, cv, &vbuf);
    const cref = if (expandable) try maybe_value_handle(self, cv) else 0;
    if (emitted.* > 0) try out.append(self.gpa, ',');
    try append_dap_variable_json(self.gpa, out, key, vbuf.items, value_type_name(p, cv), cref);
    emitted.* += 1;
}

pub fn emit_record_children(
    self: *DapSession,
    out: *std.ArrayList(u8),
    vid: ValueId,
    start: usize,
    count: usize,
) !void {
    const p = &self.bundle.?.env.pool;
    assert(p.tag(vid) == .record);
    const lim = page_limit(p.fcn_len(vid), start, count);
    var emitted: usize = 0;
    for (start..lim) |k| {
        const key = p.strings.get(p.kid(vid, @intCast(k)));
        try emit_child(self, out, &emitted, key, p.fcn_val_at(vid, @intCast(k)), true);
    }
    assert(emitted <= max_expand_elems);
}

pub fn emit_fcn_children(
    self: *DapSession,
    out: *std.ArrayList(u8),
    vid: ValueId,
    start: usize,
    count: usize,
) !void {
    const p = &self.bundle.?.env.pool;
    assert(p.tag(vid) == .fcn);
    const lim = page_limit(p.fcn_len(vid), start, count);
    var kbuf: std.ArrayList(u8) = .empty;
    defer kbuf.deinit(self.gpa);
    var emitted: usize = 0;
    for (start..lim) |k| {
        kbuf.clearRetainingCapacity();
        try kbuf.append(self.gpa, '[');
        const dom = p.kid(vid, @intCast(k));
        try format_or_q(self.gpa, p, dom, &kbuf);
        try kbuf.append(self.gpa, ']');
        try emit_child(self, out, &emitted, kbuf.items, p.fcn_val_at(vid, @intCast(k)), true);
    }
    assert(emitted <= max_expand_elems);
}

pub fn emit_tuple_children(
    self: *DapSession,
    out: *std.ArrayList(u8),
    vid: ValueId,
    start: usize,
    count: usize,
) !void {
    const p = &self.bundle.?.env.pool;
    assert(p.tag(vid) == .tuple);
    const lim = page_limit(p.fcn_len(vid), start, count);
    var kbuf: [24]u8 = undefined;
    var emitted: usize = 0;
    for (start..lim) |k| {
        const key = std.fmt.bufPrint(&kbuf, "[{d}]", .{k + 1}) catch "[?]";
        try emit_child(self, out, &emitted, key, p.fcn_val_at(vid, @intCast(k)), true);
    }
    assert(emitted <= max_expand_elems);
}

pub fn emit_set_children(
    self: *DapSession,
    out: *std.ArrayList(u8),
    vid: ValueId,
    start: usize,
    count: usize,
) !void {
    const p = &self.bundle.?.env.pool;
    assert(p.tag(vid) == .set_enum);
    const kids = p.kids_slice(vid);
    const lim = page_limit(@intCast(kids.len), start, count);
    var kbuf: [24]u8 = undefined;
    var emitted: usize = 0;
    for (start..lim) |k| {
        const key = std.fmt.bufPrint(&kbuf, "{{{d}}}", .{k}) catch "{?}";
        try emit_child(self, out, &emitted, key, kids[k], true);
    }
    assert(emitted <= max_expand_elems);
}

pub fn emit_interval_children(
    self: *DapSession,
    out: *std.ArrayList(u8),
    vid: ValueId,
    start: usize,
    count: usize,
) !void {
    const p = &self.bundle.?.env.pool;
    assert(p.tag(vid) == .interval);
    const e = p.get(vid);
    const lo = e.i;
    const hi = p.interval_hi(vid);
    const span: i64 = if (hi < lo) 0 else @min(@as(i64, max_expand_elems), hi - lo + 1);
    const total: u32 = @intCast(span);
    const lim = page_limit(total, start, count);
    var kbuf: [24]u8 = undefined;
    var vbuf: [32]u8 = undefined;
    var k: usize = start;
    var emitted: usize = 0;
    while (k < lim) : (k += 1) {
        const key = std.fmt.bufPrint(&kbuf, "{{{d}}}", .{k}) catch "{?}";
        const val = std.fmt.bufPrint(&vbuf, "{d}", .{lo + @as(i64, @intCast(k))}) catch "?";
        if (emitted > 0) try out.append(self.gpa, ',');
        try append_dap_variable_json(self.gpa, out, key, val, "Int", 0);
        emitted += 1;
    }
    assert(emitted <= max_expand_elems);
}

pub fn emit_enumerable_set_children(
    self: *DapSession,
    out: *std.ArrayList(u8),
    vid: ValueId,
    start: usize,
    count: usize,
) !void {
    const b = self.bundle.?;
    const p = &b.env.pool;
    assert(vid != value.none);
    if (!p.is_set(vid) or !p.enumerable(vid)) return;
    const sz = p.finite_size(vid) catch return;
    if (sz == null or sz.? <= 0 or sz.? > max_expand_elems) return;
    const enum_id = p.elems(vid) catch return;
    defer b.env.reset_scratch();
    if (p.tag(enum_id) != .set_enum) return;
    const kids = p.kids_slice(enum_id);
    const lim = page_limit(@intCast(kids.len), start, count);
    var kbuf: [24]u8 = undefined;
    var emitted: usize = 0;
    for (start..lim) |k| {
        const key = std.fmt.bufPrint(&kbuf, "{{{d}}}", .{k}) catch "{?}";
        try emit_child(self, out, &emitted, key, kids[k], false);
    }
    assert(emitted <= max_expand_elems);
}

pub fn step_idx_from_frame(self: *const DapSession, frame_id: ?i64) usize {
    assert(self.history.items.len <= max_history_steps);
    if (self.history.items.len == 0) return 0;
    if (frame_id) |fid| {
        if (fid >= 1 and @as(usize, @intCast(fid)) <= self.history.items.len) {
            return @intCast(fid - 1);
        }
    }
    assert(self.cursor < self.history.items.len);
    return self.cursor;
}

pub fn reset_var_handles(self: *DapSession) void {
    assert(self.var_handles.items.len <= max_var_handles);
    self.var_handles.clearRetainingCapacity();
    assert(self.var_handles.items.len == 0);
}

pub fn alloc_var_handle(self: *DapSession, h: VarHandle) !u32 {
    assert(self.var_handles.items.len <= max_var_handles);
    if (self.var_handles.items.len >= max_var_handles) return 0;
    try self.var_handles.append(self.gpa, h);
    const ref: u32 = @intCast(self.var_handles.items.len);
    assert(ref >= 1);
    return ref;
}

pub fn maybe_value_handle(self: *DapSession, vid: ValueId) !u32 {
    const b = self.bundle orelse return 0;
    assert(b.env_ready);
    assert(vid != value.none);
    if (!is_expandable_value(&b.env.pool, vid)) return 0;
    return try alloc_var_handle(self, .{ .value_ref = vid });
}
