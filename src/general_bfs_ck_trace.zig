//! Checker perf stats, trace replay and graph extraction.
const ast = @import("ast.zig");
const std = @import("std");
const assert = std.debug.assert;
const disk_store = @import("disk_store.zig");
const eval = @import("eval.zig");
const fpset_mod = @import("general_bfs_fpset.zig");
const intern = @import("intern.zig");
const packed_row = @import("packed_row.zig");
const por = @import("por.zig");
const types = @import("types.zig");
const value = @import("value.zig");
const frontier_mod = @import("general_bfs_frontier.zig");
const dispatch_mod = @import("general_bfs_dispatch.zig");
const ValueId = value.ValueId;
const Pred = eval.Pred;
const none = value.none;
const invalid = intern.invalid_id;
const no_parent = fpset_mod.no_parent;
const ValueArena = frontier_mod.ValueArena;
const Frontier = frontier_mod.Frontier;
const materialize_row_buf = dispatch_mod.materialize_row_buf;

const gb_checker = @import("general_bfs_checker.zig");
const gb_common = @import("general_bfs_common.zig");
const general_bfs = @import("general_bfs.zig");
const gb_shared_eval = @import("general_bfs_shared_eval.zig");
const gb_sym_util = @import("general_bfs_sym_util.zig");
const Checker = gb_checker.Checker;
const ReplayBindings = gb_common.ReplayBindings;
const BfsError = general_bfs.BfsError;
const PackedGraph = general_bfs.PackedGraph;
const SharedEval = gb_shared_eval.SharedEval;
const Failure = gb_sym_util.Failure;

const TraceStep = Checker.TraceStep;

pub fn collect_perf_stats(self: *const Checker) types.PerfStats {
    assert(self.metadata_valid());
    const sum = self.env.compiled.perf_summary();
    const packed_jit = self.packed_code.jit.buf.code_ptr != null or sum.packed_jit_active;
    var fallbacks = self.eval_fallbacks;
    var steps = self.vm.interp_steps;
    if (self.worker_pool) |pool| {
        for (pool.workers) |*w| {
            fallbacks += w.eval_fallbacks;
            steps += w.vm.interp_steps;
        }
    }
    const sym_mode: types.DirectSymMode = if (self.direct_sym.active())
        (if (self.direct_sym.small_m > 0) .direct_small else .direct_general)
    else if (self.perms.items.len > 0)
        .perm_list
    else if (self.bsgs != null)
        .bsgs
    else
        .none;
    const has_vm = sum.ir_actions_compiled > 0 or sum.ir_preds_compiled > 0 or
        sum.ir_guards_compiled > 0 or sum.ir_view_compiled;
    const subtier: types.SubTier = if (self.packed_active and packed_jit)
        .general_packed_jit
    else if (self.packed_active)
        .general_packed_vm
    else if (has_vm)
        .general_unpacked_vm
    else
        .general_ast;
    const dense_bytes = @as(u64, self.dense_bits.len) * @sizeOf(u64) +
        @as(u64, self.dense_flat_table.len) * @sizeOf(u32);
    const table_bytes = self.fps.allocated_bytes() + self.fast_fps.allocated_bytes() +
        dense_bytes;
    assert(sum.ir_actions_compiled <= sum.ir_actions_total);
    return .{
        .subtier = subtier,
        .ir_actions_compiled = sum.ir_actions_compiled,
        .ir_actions_total = sum.ir_actions_total,
        .ir_guards_compiled = sum.ir_guards_compiled,
        .ir_preds_compiled = sum.ir_preds_compiled,
        .ir_preds_total = sum.ir_preds_total,
        .ir_view_compiled = sum.ir_view_compiled,
        .packed_jit_active = packed_jit,
        .parallel_safe = sum.parallel_safe,
        .direct_sym_mode = sym_mode,
        .eval_fallbacks = fallbacks,
        .vm_interp_steps = steps,
        .table_grows = self.fps.table_grows + self.fast_fps.table_grows,
        .peak_table_bytes = table_bytes,
    };
}

pub fn collect_prefix(self: *Checker, sid: u32) disk_store.StoreError!std.ArrayList(TraceStep) {
    assert(self.metadata_valid());
    assert(sid == no_parent or sid < self.count());
    var steps: std.ArrayList(TraceStep) = .empty;
    errdefer steps.deinit(self.gpa);
    var i = sid;
    while (i != no_parent) {
        const rec = try self.get_trace_rec(i);
        try steps.append(self.gpa, .{
            .sid = i,
            .target_or_ordinal = rec.ordinal,
            .step_act = rec.step_act,
        });
        i = rec.parent;
    }
    std.mem.reverse(TraceStep, steps.items);
    return steps;
}

pub fn trace_text(self: *Checker, f: Failure) disk_store.StoreError![]const u8 {
    assert(self.metadata_valid());
    var steps = try collect_prefix(self, f.trace_to);
    defer steps.deinit(self.gpa);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(self.gpa);
    const total = steps.items.len + @intFromBool(f.extra_row != null);
    assert(steps.items.len <= self.depth);
    if (self.frontier != null and steps.items.len > 0) {
        try self.trace_replay(&out, steps.items, f);
    } else if ((self.packed_active or self.disk_rows != null) and steps.items.len > 0) {
        try self.trace_packed_recorded(&out, steps.items, f);
    } else {
        var ids: std.ArrayList(u32) = .empty;
        defer ids.deinit(self.gpa);
        try ids.ensureTotalCapacity(self.gpa, steps.items.len);
        for (steps.items) |st| ids.appendAssumeCapacity(st.sid);
        if (self.por_plan.active() and (f.status == .invariant or f.status == .deadlock)) {
            try self.verify_retained_por_trace(ids.items, f);
        }
        for (ids.items, 0..) |sid, k| {
            const prev_row: ?[]const ValueId = if (self.opts.diff_trace and k > 0)
                self.row(ids.items[k - 1])
            else
                null;
            const next_row: ?[]const ValueId = if (k + 1 < ids.items.len)
                self.row(ids.items[k + 1])
            else
                f.extra_row;
            try self.trace_state(
                &out,
                k + 1,
                self.act.items[sid],
                self.row(sid),
                next_row,
                prev_row,
            );
        }
        if (f.extra_row) |t| {
            const prev_extra: ?[]const ValueId = if (self.opts.diff_trace and ids.items.len > 0)
                self.row(ids.items[ids.items.len - 1])
            else
                null;
            try self.trace_state(&out, total, f.extra_act, t, null, prev_extra);
        }
    }
    assert(total >= 1);
    return out.toOwnedSlice(self.gpa);
}

pub fn trace_packed_recorded(
    self: *Checker,
    out: *std.ArrayList(u8),
    steps: []const TraceStep,
    f: Failure,
) disk_store.StoreError!void {
    assert(self.packed_active or self.disk_rows != null);
    assert(self.frontier == null);
    assert(steps.len > 0);
    const total_vals = std.math.mul(usize, steps.len, self.n) catch
        return error.OutOfMemory;
    var path: std.ArrayList(ValueId) = .empty;
    defer path.deinit(self.gpa);
    try path.ensureTotalCapacity(self.gpa, total_vals);
    var actions: std.ArrayList(i32) = .empty;
    defer actions.deinit(self.gpa);
    try actions.ensureTotalCapacity(self.gpa, steps.len);
    var mat_buf: [packed_row.max_vars]ValueId = undefined;
    var slot_buf: [packed_row.max_flat_slots]packed_row.LeafId = undefined;
    for (steps) |st| {
        const row_vals = if (self.disk_rows) |dr| blk: {
            try dr.read_row(self.gpa, &self.env.pool, st.sid, mat_buf[0..self.n]);
            break :blk mat_buf[0..self.n];
        } else materialize_row_buf(
            &self.packed_schema,
            &self.packed_leaves,
            null,
            &self.env.pool,
            self.read_packed_row(st.sid, &slot_buf),
            &mat_buf,
        ) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => unreachable,
        };
        path.appendSliceAssumeCapacity(row_vals);
        actions.appendAssumeCapacity(self.act.items[st.sid]);
    }
    try self.emit_replayed_trace(out, steps.len, path.items, actions.items, f);
}

pub fn verify_retained_por_trace(self: *Checker, ids: []const u32, f: Failure) BfsError!void {
    assert(self.por_plan.active());
    assert(f.status == .invariant or f.status == .deadlock);
    var path: std.ArrayList(ValueId) = .empty;
    defer path.deinit(self.gpa);
    const total = ids.len + @intFromBool(f.extra_row != null);
    try path.ensureTotalCapacity(self.gpa, total * self.n);
    for (ids) |sid| path.appendSliceAssumeCapacity(self.row(sid));
    if (f.extra_row) |extra| {
        for (extra) |v| {
            const pv = self.env.pool.promote(v) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => unreachable,
            };
            path.appendAssumeCapacity(pv);
        }
    }
    try por.verify_counterexample_trace(self.env, path.items, f.status, f.violated_inv_idx);
}

pub fn trace_replay(
    self: *Checker,
    out: *std.ArrayList(u8),
    steps: []const TraceStep,
    f: Failure,
) BfsError!void {
    assert(steps[0].sid < self.init_distinct);
    assert(self.frontier != null);
    const env = self.env;
    const extra = f.extra_row;
    const start = @as(usize, steps[0].sid) * self.n;
    var path: std.ArrayList(ValueId) = .empty;
    defer path.deinit(self.gpa);
    const extra_cnt: usize = @intFromBool(extra != null);
    const total_vals = std.math.mul(usize, steps.len + extra_cnt, self.n) catch
        return error.OutOfMemory;
    try path.ensureTotalCapacity(self.gpa, total_vals);
    path.appendSliceAssumeCapacity(self.states.items[start..][0..self.n]);
    var extra_perm: std.ArrayList(ValueId) = .empty;
    defer extra_perm.deinit(self.gpa);
    const want_verify = self.por_plan.active() and
        (f.status == .invariant or f.status == .deadlock);
    if (want_verify and extra != null) {
        try extra_perm.ensureTotalCapacity(self.gpa, self.n);
        for (extra.?) |v| {
            const pv = env.pool.promote(v) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => unreachable,
            };
            extra_perm.appendAssumeCapacity(pv);
        }
    }
    var actions: std.ArrayList(i32) = .empty;
    defer actions.deinit(self.gpa);
    try actions.ensureTotalCapacity(self.gpa, steps.len);
    actions.appendAssumeCapacity(-1);
    // Keep the original expansion alive for a failing successor outside the stored path.
    var bindings: ReplayBindings = .{};
    defer bindings.deinit(self.gpa);
    if (env.alias != null and extra != null) try bindings.save(self.gpa, env);
    var replay_arena: ValueArena = .{};
    std.mem.swap(ValueArena, &replay_arena, &env.pool.arenas[1]);
    {
        defer {
            env.reset_scratch();
            std.mem.swap(ValueArena, &replay_arena, &env.pool.arenas[1]);
            bindings.restore(env);
            Frontier.release_arena(&replay_arena, env.gpa);
        }
        env.reset_scratch();
        if (!try self.trace_replay_steps(steps, &path, &actions)) {
            self.need_restart_unpacked = true;
            return;
        }
    }
    try self.emit_replayed_trace(out, steps.len, path.items, actions.items, f);
    if (want_verify) {
        path.appendSliceAssumeCapacity(extra_perm.items);
        try por.verify_counterexample_trace(env, path.items, f.status, f.violated_inv_idx);
    }
}

pub fn emit_replayed_trace(
    self: *Checker,
    out: *std.ArrayList(u8),
    step_len: usize,
    path_items: []const ValueId,
    action_items: []const i32,
    f: Failure,
) BfsError!void {
    assert(step_len == action_items.len);
    assert(step_len > 0);
    assert(path_items.len >= step_len * self.n);
    for (action_items, 0..) |action, k| {
        const cur = path_items[k * self.n ..][0..self.n];
        const prev: ?[]const ValueId = if (self.opts.diff_trace and k > 0)
            path_items[(k - 1) * self.n ..][0..self.n]
        else
            null;
        const next = if (k + 1 < step_len)
            path_items[(k + 1) * self.n ..][0..self.n]
        else
            f.extra_row;
        try self.trace_state(out, k + 1, action, cur, next, prev);
    }
    if (f.extra_row) |t| {
        const prev_extra: ?[]const ValueId = if (self.opts.diff_trace)
            path_items[(step_len - 1) * self.n ..][0..self.n]
        else
            null;
        try self.trace_state(out, step_len + 1, f.extra_act, t, null, prev_extra);
    }
}

pub inline fn expand_replay_action(
    self: *Checker,
    ai: u32,
    cur: []const ValueId,
    rows: *std.ArrayList(ValueId),
    acts: *std.ArrayList(u32),
) value.Error!void {
    return SharedEval.expand_action_into(self, ai, cur, rows, acts, false);
}

/// The packed JIT can omit self-loops and dense hits anywhere in a batch. Keep the
/// existing four-byte trace budget and hash the committed row after worker remapping.
/// This includes variables hidden by VIEW and the actual representative under symmetry.
pub inline fn packed_trace_tag(slots: []const packed_row.LeafId) u32 {
    assert(slots.len > 0);
    assert(slots.len <= packed_row.max_flat_slots);
    return @truncate(std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(slots)));
}

pub fn pack_replay_row(
    self: *Checker,
    row: []const ValueId,
    slots: []packed_row.LeafId,
) BfsError!bool {
    const schema = &self.packed_schema;
    assert(row.len == self.n);
    assert(slots.len == schema.total_slots);
    for (row, 0..) |v, vi| {
        const start = schema.var_slot_start[vi];
        packed_row.pack_node_master(
            schema,
            &self.packed_leaves,
            self.gpa,
            &self.env.pool,
            schema.var_roots[vi],
            v,
            slots[start..][0..schema.var_slot_count[vi]],
        ) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return false,
        };
    }
    return true;
}

/// A tag identifies a successor only within this parent's complete expansion. Check all
/// matches for exact equality. Equal rows keep the first action in source order. A collision
/// between different rows or a missing target requires a fresh, unpacked search.
fn packed_replay_index(self: *Checker, rows: []const ValueId, tag: u32) BfsError!?usize {
    assert(self.packed_active);
    assert(self.n > 0);
    const stride = self.packed_schema.total_slots;
    var candidate: [packed_row.max_flat_slots]packed_row.LeafId = undefined;
    var matched: [packed_row.max_flat_slots]packed_row.LeafId = undefined;
    const slots = candidate[0..stride];
    var index: ?usize = null;
    for (0..@divExact(rows.len, self.n)) |i| {
        const row = rows[i * self.n ..][0..self.n];
        if (!try pack_replay_row(self, row, slots)) return null;
        if (packed_trace_tag(slots) != tag) continue;
        if (index == null) {
            @memcpy(matched[0..stride], slots);
            index = i;
        } else if (!std.mem.eql(packed_row.LeafId, matched[0..stride], slots)) {
            return null;
        }
    }
    return index;
}

pub fn trace_replay_steps(
    self: *Checker,
    steps: []const TraceStep,
    path: *std.ArrayList(ValueId),
    actions: *std.ArrayList(i32),
) BfsError!bool {
    assert(steps.len > 0);
    assert(path.items.len == self.n);
    const env = self.env;
    var rows: std.ArrayList(ValueId) = .empty;
    var acts: std.ArrayList(u32) = .empty;
    defer rows.deinit(env.gpa);
    defer acts.deinit(env.gpa);
    for (steps[1..], 0..) |st, k| {
        const cur = path.items[k * self.n ..][0..self.n];
        rows.clearRetainingCapacity();
        acts.clearRetainingCapacity();
        const reduced = self.por_plan.active();
        const first: usize = if (reduced) st.step_act else 0;
        const end = if (reduced) first + 1 else env.actions.items.len;
        assert(end <= env.actions.items.len);
        for (first..end) |ai| {
            const idx: u32 = @intCast(ai);
            self.expand_replay_action(idx, cur, &rows, &acts) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => if (self.packed_active)
                    return false
                else
                    @panic("Next failed while replaying a counterexample"),
            };
        }
        assert(rows.items.len == acts.items.len * self.n);
        const index = if (self.packed_active)
            try packed_replay_index(self, rows.items, st.target_or_ordinal) orelse return false
        else if (st.target_or_ordinal < acts.items.len)
            st.target_or_ordinal
        else
            @panic("Invalid unpacked trace ordinal");
        assert(index < acts.items.len);
        const next = rows.items[index * self.n ..][0..self.n];
        for (next) |v| path.appendAssumeCapacity(env.pool.promote(v) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => @panic("Could not store a replayed counterexample state"),
        });
        actions.appendAssumeCapacity(@intCast(acts.items[index]));
        env.reset_scratch();
    }
    return true;
}

pub fn trace_state(
    self: *Checker,
    out: *std.ArrayList(u8),
    num: usize,
    act: i32,
    r: []const ValueId,
    nxt: ?[]const ValueId,
    prev: ?[]const ValueId,
) BfsError!void {
    assert(num >= 1);
    assert(r.len == self.n);
    const env = self.env;
    if (num == 1) env.ce_clear();
    try env.ce_push(act, r);
    if (num > 1) try out.append(self.gpa, '\n');
    try out.print(self.gpa, "State {d}: ", .{num});
    if (act < 0) {
        try out.appendSlice(self.gpa, "<Initial predicate>\n");
    } else {
        const a = env.actions.items[@intCast(act)];
        try out.print(self.gpa, "<{s}{s} ", .{ env.name_text(a.name), env.action_params(a) });
        try self.location_text(a.node, out);
        try out.appendSlice(self.gpa, ">\n");
    }
    if (env.alias) |al| {
        self.sync_stats(@intCast(num));
        if (self.alias_text(out, al, r, nxt)) {
            return;
        } else |err| if (err == error.OutOfMemory) return error.OutOfMemory;
    }
    if (prev) |pr| return self.trace_diff_vars(out, r, pr);
    for (env.vars.items, 0..) |v, k| {
        try self.emit_trace_var_line(out, v, r[k], self.n > 1);
    }
    assert(out.items.len > 0);
}

pub inline fn emit_trace_var_line(
    self: *Checker,
    out: *std.ArrayList(u8),
    v: intern.StrId,
    val: ValueId,
    conj: bool,
) BfsError!void {
    if (conj) try out.appendSlice(self.gpa, "/\\ ");
    try out.print(self.gpa, "{s} = ", .{self.env.name_text(v)});
    try self.format_trace_value(val, out);
    try out.append(self.gpa, '\n');
}

pub fn trace_diff_vars(
    self: *Checker,
    out: *std.ArrayList(u8),
    r: []const ValueId,
    pr: []const ValueId,
) BfsError!void {
    assert(r.len == self.n);
    assert(pr.len == self.n);
    var changed: usize = 0;
    for (r, pr) |rv, pv| {
        if (rv != pv and !(self.env.pool.value_eq(rv, pv) catch |e|
            if (e == error.OutOfMemory) return error.OutOfMemory else false)) changed += 1;
    }
    if (changed == 0) {
        try out.appendSlice(self.gpa, "(unchanged)\n");
        return;
    }
    for (self.env.vars.items, 0..) |v, k| {
        if (r[k] == pr[k] or (self.env.pool.value_eq(r[k], pr[k]) catch |e|
            if (e == error.OutOfMemory) return error.OutOfMemory else false)) continue;
        try self.emit_trace_var_line(out, v, r[k], changed > 1);
    }
    assert(out.items.len > 0);
}

pub fn location_text(self: *Checker, node: ast.NodeId, out: *std.ArrayList(u8)) BfsError!void {
    const env = self.env;
    assert(env.frozen);
    assert(env.store.locs.items.len == env.store.nodes.items.len);
    if (node == invalid or node >= env.store.locs.items.len) return;
    const start = out.items.len;
    if (std.meta.eql(self.gpa, env.gpa)) {
        env.loc_text(node, out) catch return error.OutOfMemory;
    } else {
        var text: std.ArrayList(u8) = .empty;
        defer text.deinit(env.gpa);
        env.loc_text(node, &text) catch return error.OutOfMemory;
        try out.appendSlice(self.gpa, text.items);
    }
    assert(out.items.len > start);
}

pub fn format_trace_value(self: *Checker, id: ValueId, out: *std.ArrayList(u8)) BfsError!void {
    const env = self.env;
    assert(id != none);
    const start = out.items.len;
    if (std.meta.eql(self.gpa, env.gpa)) {
        env.pool.format_value(id, out) catch return error.OutOfMemory;
    } else {
        var text: std.ArrayList(u8) = .empty;
        defer text.deinit(env.gpa);
        env.pool.format_value(id, &text) catch return error.OutOfMemory;
        try out.appendSlice(self.gpa, text.items);
    }
    assert(out.items.len > start);
}

/// With an ALIAS, a trace state prints the fields of the alias record instead.
pub fn alias_text(
    self: *Checker,
    out: *std.ArrayList(u8),
    al: Pred,
    r: []const ValueId,
    nxt: ?[]const ValueId,
) value.Error!void {
    assert(r.len == self.n);
    const env = self.env;
    const rec = try env.eval_value(al, r, nxt orelse r);
    const p = &env.pool;
    if (p.tag(rec) != .record) return p.fail_value("The ALIAS is not a record: ", rec, "");
    var k: u32 = 0;
    while (k < p.fcn_len(rec)) : (k += 1) {
        if (p.fcn_len(rec) > 1) try out.appendSlice(self.gpa, "/\\ ");
        try out.print(self.gpa, "{s} = ", .{env.name_text(p.kid(rec, k))});
        try self.format_trace_value(p.fcn_val_at(rec, k), out);
        try out.append(self.gpa, '\n');
    }
    assert(k == p.fcn_len(rec));
}

pub fn fill_offsets(self: *const Checker, n: u32, e: u32, offsets: []u32) void {
    assert(offsets.len == @as(usize, n) + 1);
    assert(self.edge_deg.items.len <= n);
    offsets[0] = 0;
    var k: u32 = 0;
    while (k < n) : (k += 1) {
        const deg = if (k < self.edge_deg.items.len) self.edge_deg.items[k] else 0;
        offsets[k + 1] = offsets[k] + deg;
    }
    assert(offsets[n] == e);
}

pub fn build_graph(self: *Checker, g: *types.CsrGraph) BfsError!void {
    assert(self.record);
    assert(self.frontier == null);
    try self.emit_graph(self.count(), g, false);
}

/// Fills `g` from the recorded lists: copies them, or moves them out when `take`.
pub fn emit_graph(self: *Checker, n: u32, g: *types.CsrGraph, comptime take: bool) BfsError!void {
    assert(n == self.total_distinct);
    if (n == 0) {
        g.* = types.CsrGraph.init_empty();
        return;
    }
    assert(self.parent.items.len == n);
    assert(self.level.items.len == n);
    assert(self.act.items.len == n);
    const e: u32 = @intCast(self.edge_to.items.len);
    const offsets = try self.gpa.alloc(u32, n + 1);
    errdefer self.gpa.free(offsets);
    self.fill_offsets(n, e, offsets);
    if (take) self.edge_deg.clearAndFree(self.gpa);
    const init_indices = try self.graph_slice(u32, &self.inits, take);
    errdefer self.gpa.free(init_indices);
    const edges = try self.graph_slice(u32, &self.edge_to, take);
    errdefer self.gpa.free(edges);
    const edge_acts = try self.graph_slice(i32, &self.edge_act, take);
    errdefer self.gpa.free(edge_acts);
    const parent = try self.graph_slice(u32, &self.parent, take);
    errdefer self.gpa.free(parent);
    const level = try self.graph_slice(u32, &self.level, take);
    errdefer self.gpa.free(level);
    const in_act = try self.graph_slice(i32, &self.act, take);
    errdefer self.gpa.free(in_act);
    const empty_u32: []u32 = &.{};
    const sym_rows = if (self.edge_raw_rows.items.len > 0)
        try self.graph_slice(u32, &self.edge_raw_rows, take)
    else
        empty_u32;
    const graph: types.CsrGraph = .{
        .state_count = n,
        .init_indices = init_indices,
        .offsets = offsets,
        .edges = edges,
        .edge_acts = edge_acts,
        .parent = parent,
        .level = level,
        .in_act = in_act,
        .sym_succ_rows = sym_rows,
    };
    graph.validate();
    g.* = graph;
}

pub inline fn graph_slice(
    self: *Checker,
    T: type,
    list: *std.ArrayList(T),
    comptime take: bool,
) std.mem.Allocator.Error![]T {
    assert(list.items.len <= list.capacity);
    assert(list.items.len < no_parent);
    return if (take) list.toOwnedSlice(self.gpa) else self.gpa.dupe(T, list.items);
}

pub fn release_search_scratch(self: *Checker) void {
    assert(self.metadata_valid());
    assert(self.head <= self.count());
    if (self.worker_pool) |pool| {
        pool.deinit();
        self.worker_pool = null;
    }
    self.fps.deinit(self.gpa);
    if (self.disk_fp_id) |*dfpid| {
        dfpid.deinit(self.gpa);
        self.disk_fp_id = null;
    }
    self.spill_id_buf.clearAndFree(self.gpa);
    self.exact_id_buf.clearAndFree(self.gpa);
    self.outdeg.clearAndFree(self.gpa);
    self.state_accs.clearAndFree(self.gpa);
    self.record_curr_accs.clearAndFree(self.gpa);
    self.record_next_accs.clearAndFree(self.gpa);
    self.expand_row.clearAndFree(self.gpa);
    self.leaf_pred_cache.deinit(self.gpa);
    if (self.fast_con_slots.len > 0) {
        self.gpa.free(self.fast_con_slots);
        self.fast_con_slots = &.{};
    }
    self.fast_con_mask = packed_row.slot_mask_empty;
    self.fast_constraints_only = false;
    self.shared_imp_memo.deinit(self.gpa);
    self.packed_code.deinit(self.gpa);
    self.packed_dispatch.deinit(self.gpa);
    self.packed_type_cache.deinit(self.gpa);
    self.leaf_range_cache.deinit(self.gpa);
    self.vm.inv_memo_model = null;
    self.packed_rows.clearAndFree(self.gpa);
}

pub fn take_packed_graph(self: *Checker, n: u32, out: *PackedGraph) BfsError!void {
    assert(self.packed_active);
    assert(self.record);
    assert(self.packed_all.count == n);
    out.* = .{
        .schema = self.packed_schema,
        .leaves = self.packed_leaves,
        .store = self.packed_all,
    };
    self.packed_schema = .empty;
    self.packed_leaves = .empty;
    self.packed_all = .empty;
    self.packed_active = false;
}

pub fn take_disk_row_graph(self: *Checker, n: u32, out: *PackedGraph) void {
    const dr = self.disk_rows.?;
    assert(!self.packed_active);
    assert(dr.total_count == n);
    out.* = .{ .disk_rows = dr, .disk_gpa = self.gpa };
    self.disk_rows = null;
}

pub fn materialize_disk_rows_into(
    self: *Checker,
    n: u32,
    out_rows: *std.ArrayList(ValueId),
) BfsError!void {
    const dr = self.disk_rows.?;
    assert(dr.total_count == n);
    assert(self.n <= packed_row.max_vars);
    const total = std.math.mul(usize, n, self.n) catch return error.OutOfMemory;
    try out_rows.ensureTotalCapacity(self.gpa, total);
    var rbuf: [packed_row.max_vars]ValueId = undefined;
    var s: u32 = 0;
    while (s < n) : (s += 1) {
        dr.read_row(self.gpa, &self.env.pool, s, rbuf[0..self.n]) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return,
        };
        for (rbuf[0..self.n]) |v| {
            const pv = self.env.pool.promote(v) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return,
            };
            out_rows.appendAssumeCapacity(pv);
        }
        self.env.reset_scratch();
    }
}

pub fn take_graph(self: *Checker, n: u32, g: *types.CsrGraph) BfsError!void {
    assert(self.record);
    assert(self.frontier == null);
    try self.emit_graph(n, g, true);
}
