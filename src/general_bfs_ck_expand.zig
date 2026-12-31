//! Checker serial expansion, POR ample sets, successors and results.
const std = @import("std");
const assert = std.debug.assert;
const disk_store = @import("disk_store.zig");
const dispatch_mod = @import("general_bfs_dispatch.zig");
const eval = @import("eval.zig");
const eval_types = @import("eval_types.zig");
const fpset_mod = @import("general_bfs_fpset.zig");
const general_ir = @import("general_ir.zig");
const intern = @import("intern.zig");
const packed_row = @import("packed_row.zig");
const types = @import("types.zig");
const value = @import("value.zig");
const ValueId = value.ValueId;
const Pred = eval.Pred;
const invalid = intern.invalid_id;
const no_parent = fpset_mod.no_parent;
const tally_outdegree = dispatch_mod.tally_outdegree;

const gb_checker = @import("general_bfs_checker.zig");
const gb_seval_unpacked = @import("general_bfs_seval_unpacked.zig");
const gb_sym_util = @import("general_bfs_sym_util.zig");
const general_bfs = @import("general_bfs.zig");
const Checker = gb_checker.Checker;
const BfsError = general_bfs.BfsError;
const TemporalHit = general_bfs.TemporalHit;
const Failure = gb_sym_util.Failure;

const PorC3Result = Checker.PorC3Result;
const Succ = Checker.Succ;

fn temporal_eval_failure(fault: types.EvalFault, message: []const u8, is_init: bool) Failure {
    assert(message.len > 0);
    assert(fault.phase == .succ_monitor);
    var f: Failure = .{
        .status = if (fault.origin == .undefined_ident) .config_error else .runtime_error,
        .message = message,
        .eval_code = switch (fault.origin) {
            .undefined_ident, .overflow => 0,
            else => types.eval_code_spec,
        },
        .fault = fault,
    };
    if (is_init) f.fault.phase = .init_tableau;
    return f;
}

pub fn temporal_hit_failure(
    self: *Checker,
    hit: TemporalHit,
    extra_row: []const ValueId,
    extra_act: i32,
    is_init: bool,
) BfsError!Failure {
    assert(extra_row.len == 0 or extra_row.len == self.n);
    assert(self.env.frozen);
    switch (hit) {
        .eval_error => |e| return temporal_eval_failure(e.fault, e.message, is_init),
        .violated => |v| {
            var name_transferred = false;
            defer if (!name_transferred) self.gpa.free(v.prop_name);
            defer self.gpa.free(v.states);
            defer self.gpa.free(v.actions);
            defer if (self.packed_active or self.disk_rows != null) self.env.reset_scratch();
            var out: std.ArrayList(u8) = .empty;
            defer out.deinit(self.gpa);
            var cur_buf: [packed_row.max_vars]ValueId = undefined;
            var nxt_buf: [packed_row.max_vars]ValueId = undefined;
            var prev_buf: [packed_row.max_vars]ValueId = undefined;
            for (v.states, v.actions, 0..) |st, act, i| {
                const cur = temporal_hit_row(self, st, extra_row, &cur_buf) catch |err| {
                    return try self.spec_eval_failure(err, "", no_parent, null, -1);
                };
                const nxt: ?[]const ValueId = if (i + 1 < v.states.len)
                    temporal_hit_row(self, v.states[i + 1], extra_row, &nxt_buf) catch |err| {
                        return try self.spec_eval_failure(err, "", no_parent, null, -1);
                    }
                else
                    null;
                const step_act = if (st == no_parent) extra_act else act;
                const prev: ?[]const ValueId = if (self.opts.diff_trace and i > 0)
                    temporal_hit_row(self, v.states[i - 1], extra_row, &prev_buf) catch |err| {
                        return try self.spec_eval_failure(err, "", no_parent, null, -1);
                    }
                else
                    null;
                try self.trace_state(&out, i + 1, step_act, cur, nxt, prev);
                if (self.packed_active or self.disk_rows != null) self.env.reset_scratch();
            }
            const msg = try std.fmt.allocPrint(
                self.gpa,
                "Temporal property {s} was violated.",
                .{v.prop_name},
            );
            errdefer self.gpa.free(msg);
            const trace = try out.toOwnedSlice(self.gpa);
            name_transferred = true;
            return .{
                .status = .invariant,
                .name = v.prop_name,
                .message = msg,
                .initial_violation = is_init and v.states.len == 1,
                .safety_temporal = true,
                .custom_trace = trace,
            };
        },
    }
}

pub fn temporal_hit_row(
    self: *Checker,
    st: u32,
    extra_row: []const ValueId,
    buf: *[packed_row.max_vars]ValueId,
) value.Error![]const ValueId {
    if (st == no_parent) return extra_row;
    if (self.disk_rows) |dr| {
        assert(self.n <= packed_row.max_vars);
        dr.read_row(self.gpa, &self.env.pool, st, buf[0..self.n]) catch |err| {
            return switch (err) {
                error.OutOfMemory => error.OutOfMemory,
                else => self.env.pool.fail(
                    "External state store read failed ({s}).",
                    .{@errorName(err)},
                ),
            };
        };
        return buf[0..self.n];
    }
    if (!self.packed_active) return self.row(st);
    var slots_buf: [packed_row.max_flat_slots]packed_row.LeafId = undefined;
    const slots = self.packed_all.read_row(st, &slots_buf);
    return dispatch_mod.materialize_row_buf(
        &self.packed_schema,
        &self.packed_leaves,
        null,
        &self.env.pool,
        slots,
        buf,
    );
}

pub fn violation(
    self: *Checker,
    status: types.CheckStatus,
    p: Pred,
    id: u32,
    r: []const ValueId,
    act: i32,
    adjust: u64,
) BfsError!Failure {
    assert(p.node != invalid);
    const name = try self.gpa.dupe(u8, self.env.name_text(p.name));
    errdefer self.gpa.free(name);
    const what: []const u8 = switch (status) {
        .invariant => "Invariant",
        .action_property => "Action property",
        else => "Property",
    };
    const msg = try std.fmt.allocPrint(self.gpa, "{s} {s} is violated.", .{ what, name });
    assert(msg.len > 0);
    if (id != no_parent) return .{
        .status = status,
        .name = name,
        .message = msg,
        .trace_to = id,
        .queue_adjust = adjust,
    };
    return .{
        .status = status,
        .name = name,
        .message = msg,
        .extra_row = r,
        .extra_act = act,
        .queue_adjust = adjust,
    };
}

/// Generates and checks the successors of state `sid` (at level `lvl`).
pub inline fn prepare_expand_cur(
    self: *Checker,
    sid: u32,
) disk_store.StoreError![]const ValueId {
    if (self.disk_rows) |dr| {
        try self.expand_row.resize(self.gpa, self.n);
        try dr.read_row(self.gpa, &self.env.pool, sid, self.expand_row.items);
        return self.expand_row.items;
    }
    const cur = self.row(sid);
    if (self.frontier != null) return cur;
    try self.expand_row.resize(self.gpa, self.n);
    @memcpy(self.expand_row.items, cur);
    return self.expand_row.items;
}

pub inline fn commit_unpacked_succs(
    self: *Checker,
    sid: u32,
    lvl: u32,
    cur: []const ValueId,
    comptime use_por_ords: bool,
) BfsError!?Failure {
    const n = self.n;
    var fresh: u32 = 0;
    var k: usize = 0;
    while (k < self.acts.items.len) : (k += 1) {
        const t = self.rows.items[k * n .. (k + 1) * n];
        const ai: i32 = @intCast(self.acts.items[k]);
        self.generated += 1;
        const x: Succ = .{ .sid = sid, .lvl = lvl, .s = cur, .t = t, .ai = ai };
        const ord: u32 = if (use_por_ords) self.por_ords.items[k] else @intCast(k);
        if (try self.successor(x, ord, &fresh)) |f| return f;
    }
    try self.record_outdegree(fresh);
    assert(self.outdeg_count == self.head);
    return null;
}

pub fn expand(self: *Checker, sid: u32, lvl: u32, level_end: u32) BfsError!?Failure {
    assert(sid < self.count());
    assert(sid < level_end);
    assert(level_end <= self.count());
    self.stream_emitted = 0;
    self.fail_sid_passed_step = false;
    self.fail_sid_passed_edges = 0;
    if (self.por_plan.active()) {
        if (try self.expand_por(sid, lvl, level_end)) |f| return f;
        return complete_source(self, sid, level_end);
    }
    value.truncate_list(&self.rows, 0);
    value.truncate_list(&self.acts, 0);
    const cur = self.prepare_expand_cur(sid) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return try self.store_failure("Disk row store read failed", err),
    };
    var fresh: u32 = 0;
    var sctx: UnpackedStreamCtx = .{
        .ck = self,
        .sid = sid,
        .lvl = lvl,
        .cur = cur,
        .fresh = &fresh,
    };
    const streaming = !self.opts.continue_on_error;
    var deferred_err: ?Failure = null;
    errdefer if (deferred_err) |df| if (df.message) |m| self.gpa.free(m);
    gb_seval_unpacked.expand_actions_stream(
        self,
        cur,
        if (streaming) @ptrCast(&sctx) else null,
        if (streaming) on_unpacked_succ else null,
    ) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        deferred_err = try self.spec_eval_failure(err, "", sid, null, -1);
    };
    if (sctx.fail) |f| {
        if (deferred_err) |df| if (df.message) |m| self.gpa.free(m);
        deferred_err = null;
        return f;
    }
    if (deferred_err != null and self.opts.continue_on_error) return deferred_err.?;
    self.generated += self.env.cdot_extra_generated;
    self.skip_step_hooks = deferred_err != null;
    defer self.skip_step_hooks = false;
    if (try commit_batched_unpacked(&sctx, self.acts.items.len)) |f| {
        if (deferred_err) |df| if (df.message) |m| self.gpa.free(m);
        return f;
    }
    if (deferred_err) |df| return df;
    if (self.acts.items.len == 0 and self.stream_emitted == 0 and
        self.effective_deadlock_check())
    {
        return null;
    }
    try self.record_outdegree(fresh);
    assert(self.outdeg_count == self.head);
    return complete_source(self, sid, level_end);
}

fn complete_source(self: *Checker, sid: u32, level_end: u32) BfsError!?Failure {
    assert(sid < level_end);
    assert(level_end <= self.count());
    const hooks = self.hooks orelse return null;
    const step = hooks.on_step_fn orelse return null;
    const done = hooks.on_source_done_fn orelse return null;
    // The temporal graph includes the implicit stutter even if Next has no successors.
    // It does not contribute to generated or distinct state counts.
    var rbuf: [packed_row.max_vars]ValueId = undefined;
    const cur_row = self.load_row(sid, &rbuf) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return try self.store_failure("Disk row store read failed", err),
    };
    if (try step(hooks.ctx, sid, sid, cur_row, -1, self.states.items, self.n)) |hit| {
        if (!self.opts.continue_on_error) {
            return try self.temporal_hit_failure(hit, &.{}, -1, false);
        }
        hit.deinit(self.gpa);
    }
    if (try done(hooks.ctx, sid, level_end, self.count())) |hit| {
        if (!self.opts.continue_on_error) {
            return try self.temporal_hit_failure(hit, &.{}, -1, false);
        }
        hit.deinit(self.gpa);
    }
    return null;
}

/// `Checker.expand`'s state while an action streams successors through `on_unpacked_succ`.
/// Successors keep TLC's order: batched rows (`acts[committed..]`) found before a streamed
/// one are checked first, so ordinals match a non-streaming replay of the state.
pub const UnpackedStreamCtx = struct {
    ck: *Checker,
    sid: u32,
    lvl: u32,
    cur: []const ValueId,
    fresh: *u32,
    committed: usize = 0,
    fail: ?Failure = null,
};

/// Checks the batched successors `acts[sctx.committed..end]`, in order.
fn commit_batched_unpacked(sctx: *UnpackedStreamCtx, end: usize) BfsError!?Failure {
    const ck = sctx.ck;
    const n = ck.n;
    assert(end <= ck.acts.items.len);
    assert(sctx.committed <= end);
    while (sctx.committed < end) {
        const k = sctx.committed;
        sctx.committed += 1;
        const t = ck.rows.items[k * n .. (k + 1) * n];
        const ai: i32 = @intCast(ck.acts.items[k]);
        ck.generated += 1;
        const step: Succ = .{ .sid = sctx.sid, .lvl = sctx.lvl, .s = sctx.cur, .t = t, .ai = ai };
        const ord: u32 = @intCast(k + ck.stream_emitted);
        if (try ck.successor(step, ord, sctx.fresh)) |f| return f;
    }
    return null;
}

/// `EmitFn` of `Checker.expand`: checks the pending batched successors, then `row`.
pub fn on_unpacked_succ(
    ctx_ptr: *anyopaque,
    row: []const ValueId,
    ai: u32,
) value.Error!eval_types.EmitAction {
    const sctx: *UnpackedStreamCtx = @ptrCast(@alignCast(ctx_ptr));
    const ck = sctx.ck;
    assert(row.len == ck.n);
    assert(ai < ck.env.actions.items.len);
    // the driver may have rewound scratch since the last row: drop ids memoized on it
    ck.perm_memo.clear();
    const res = try stream_one_unpacked(sctx, row, ai);
    var f = res orelse return .keep_going;
    if (f.extra_row) |x| if (x.ptr == row.ptr) {
        // `row` lives only for this call: keep the failing successor for the report
        try ck.rows.appendSlice(ck.gpa, row);
        f.extra_row = ck.rows.items[ck.rows.items.len - ck.n ..];
    };
    sctx.fail = f;
    return .stop;
}

fn stream_one_unpacked(sctx: *UnpackedStreamCtx, row: []const ValueId, ai: u32) BfsError!?Failure {
    const ck = sctx.ck;
    assert(row.len == ck.n);
    if (try commit_batched_unpacked(sctx, ck.acts.items.len)) |f| return f;
    assert(sctx.committed == ck.acts.items.len);
    const ord: u32 = @intCast(sctx.committed + ck.stream_emitted);
    ck.generated += 1;
    ck.stream_emitted += 1;
    const step: Succ = .{
        .sid = sctx.sid,
        .lvl = sctx.lvl,
        .s = sctx.cur,
        .t = row,
        .ai = @intCast(ai),
    };
    return ck.successor(step, ord, sctx.fresh);
}

pub fn check_por_c3(
    self: *Checker,
    sid: u32,
    lvl: u32,
    level_end: u32,
    cur: []const ValueId,
) BfsError!PorC3Result {
    assert(self.por_plan.active());
    assert(self.acts.items.len > 0);
    const n = self.n;
    self.por_keys.clearRetainingCapacity();
    var k: usize = 0;
    while (k < self.acts.items.len) : (k += 1) {
        const t = self.rows.items[k * n .. (k + 1) * n];
        const ai: i32 = @intCast(self.acts.items[k]);
        const x: Succ = .{ .sid = sid, .lvl = lvl, .s = cur, .t = t, .ai = ai };
        const key = self.fingerprint_succ(x) catch |err| {
            return .{ .failure = try self.spec_eval_failure(err, "", sid, t, ai) };
        };
        const existing = if (self.exact_keys_active())
            self.find_existing_exact(t, key) catch |err| {
                return .{ .failure = try self.spec_eval_failure(err, "", sid, t, ai) };
            }
        else
            self.fps.get(key.fp);
        if (existing != null and existing.? < level_end) return .fail_c3;
        try self.por_keys.append(self.gpa, key);
    }
    return .pass;
}

pub fn commit_por_ample(
    self: *Checker,
    sid: u32,
    lvl: u32,
    level_end: u32,
    cur: []const ValueId,
) BfsError!?Failure {
    assert(self.por_plan.active());
    assert(self.por_keys.items.len == self.acts.items.len);
    const n = self.n;
    var fresh: u32 = 0;
    var k: usize = 0;
    while (k < self.acts.items.len) : (k += 1) {
        const t = self.rows.items[k * n .. (k + 1) * n];
        const ai: i32 = @intCast(self.acts.items[k]);
        const key = self.por_keys.items[k];
        self.generated += 1;
        const existing = if (self.exact_keys_active())
            self.find_existing_exact(t, key) catch |err| {
                return try self.spec_eval_failure(err, "", sid, t, ai);
            }
        else
            try self.fps.put(self.gpa, key.fp, self.count());
        var unseen = true;
        var id: u32 = no_parent;
        if (existing) |eid| {
            assert(eid >= level_end);
            unseen = false;
            id = eid;
        } else {
            const ord = self.por_ords.items[k];
            id = self.store_state(t, sid, lvl + 1, ai, ord, key) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return try self.spec_eval_failure(
                    error.EvalFailed,
                    "",
                    sid,
                    t,
                    ai,
                ),
                else => |se| return try self.store_failure("Disk store write failed", se),
            };
            if (self.exact_keys_active()) {
                try self.fps.insert_new(self.gpa, key.fp, id);
                if (self.fp_spill_limit > 0 and self.fps.size >= self.fp_spill_limit) {
                    self.spill_hot_fps() catch |err| {
                        return try self.store_failure("Disk fingerprint store failed", err);
                    };
                }
            }
            fresh += 1;
        }
        const x: Succ = .{ .sid = sid, .lvl = lvl, .s = cur, .t = t, .ai = ai };
        if (try self.successor_checks(x, id, true, unseen)) |f| return f;
    }
    try self.record_outdegree(fresh);
    assert(self.outdeg_count == self.head);
    return null;
}

pub fn expand_por(self: *Checker, sid: u32, lvl: u32, level_end: u32) BfsError!?Failure {
    assert(self.por_plan.active());
    assert(sid < level_end);
    assert(level_end <= self.count());
    const n = self.n;
    const cur = self.prepare_expand_cur(sid) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return try self.store_failure("Disk row store read failed", err),
    };
    for (self.por_plan.ample_order) |comp_idx| {
        self.rows.clearRetainingCapacity();
        self.acts.clearRetainingCapacity();
        self.por_ords.clearRetainingCapacity();
        for (self.por_plan.component_actions(comp_idx)) |ai| {
            self.expand_one_action(ai, cur, true) catch |err| {
                return try self.spec_eval_failure(err, "", sid, null, -1);
            };
        }
        if (self.acts.items.len == 0) continue;
        switch (try self.check_por_c3(sid, lvl, level_end, cur)) {
            .pass => {
                self.por_ample_commits += 1;
                return self.commit_por_ample(sid, lvl, level_end, cur);
            },
            .fail_c3 => {},
            .failure => |f| return f,
        }
    }
    value.truncate_list(&self.rows, 0);
    value.truncate_list(&self.acts, 0);
    value.truncate_list(&self.por_ords, 0);
    for (self.env.actions.items, 0..) |_, ai| {
        self.expand_one_action(@intCast(ai), cur, true) catch |err| {
            return try self.spec_eval_failure(err, "", sid, null, -1);
        };
    }
    _ = n;
    return self.commit_unpacked_succs(sid, lvl, cur, true);
}

pub fn successor_constraints(self: *Checker, x: Succ) value.Error!bool {
    assert(x.sid < self.count());
    assert(x.lvl >= 1);
    const env = self.env;
    self.sync_stats(x.lvl + 1);
    var ok = try self.all_hold_compiled(
        env.constraints.items,
        env.compiled.constraints,
        x.t,
        null,
        x.s,
    );
    if (ok and env.loaded_trace_len > 0) {
        ok = try env.loaded_trace_matches(x.lvl + 1, x.t);
    }
    self.sync_stats(x.lvl);
    if (ok) ok = try self.all_hold_compiled(
        env.action_constraints.items,
        env.compiled.action_constraints,
        x.s,
        x.t,
        null,
    );
    self.sync_stats(x.lvl + 1);
    return ok;
}

pub fn successor(
    self: *Checker,
    x: Succ,
    ordinal: u32,
    fresh: *u32,
) BfsError!?Failure {
    assert(x.sid < self.count());
    assert(x.lvl >= 1);
    if (self.evidence) |e| e.observe(&self.env.pool, x.sid, x.s, x.t);
    const in_model = self.successor_constraints(x) catch |err| {
        return try self.spec_eval_failure(err, "", x.sid, x.t, x.ai);
    };
    var unseen = true;
    var id: u32 = no_parent;
    if (in_model) {
        const key = self.fingerprint_succ(x) catch |err| {
            return try self.spec_eval_failure(err, "", x.sid, x.t, x.ai);
        };
        const existing = if (self.exact_keys_active())
            self.find_existing_exact(x.t, key) catch |err| {
                return try self.spec_eval_failure(err, "", x.sid, x.t, x.ai);
            }
        else
            self.put_fp(key.fp, self.count(), true) catch |err| {
                return try self.store_failure("Disk fingerprint store failed", err);
            };
        if (existing) |eid| {
            unseen = false;
            id = eid;
        } else {
            const stored = self.store_state(x.t, x.sid, x.lvl + 1, x.ai, ordinal, key);
            id = stored catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return try self.spec_eval_failure(
                    error.EvalFailed,
                    "",
                    x.sid,
                    x.t,
                    x.ai,
                ),
                else => |se| return try self.store_failure("Disk store write failed", se),
            };
            if (self.exact_keys_active()) {
                try self.fps.insert_new(self.gpa, key.fp, id);
                if (self.fp_spill_limit > 0 and self.fps.size >= self.fp_spill_limit) {
                    self.spill_hot_fps() catch |err| {
                        return try self.store_failure("Disk fingerprint store failed", err);
                    };
                }
            }
            fresh.* += 1;
        }
        if (self.record) try self.add_edge(x.sid, id, x.ai, x.t);
        self.sync_stats(x.lvl + 1);
        if (try self.check_possible(x.s, x.t, x.sid, x.ai)) |f| return f;
    }
    return self.successor_checks(x, id, in_model, unseen);
}

/// Invariants on a successor not seen before (also outside the constraint), then the
/// action properties on the step, then on-the-fly safety temporal monitors.
pub fn successor_checks(
    self: *Checker,
    x: Succ,
    id: u32,
    in_model: bool,
    unseen: bool,
) BfsError!?Failure {
    assert(x.sid < self.count());
    assert(id == no_parent or id < self.count());
    const env = self.env;
    var which: usize = 0;
    if (unseen) {
        self.sync_stats(x.lvl + 1);
        const pins_act: ?general_ir.CompiledAction = if (!self.opts.continue_on_error and
            x.ai >= 0 and @as(usize, @intCast(x.ai)) < env.compiled.actions.len)
            env.compiled.actions[@intCast(x.ai)]
        else
            null;
        const bad = self.first_false_compiled(
            env.invariants.items,
            env.compiled.invariants,
            x.t,
            null,
            &which,
            x.s,
            pins_act,
        ) catch |err| {
            const p = env.invariants.items[which];
            return try self.invariant_failure(err, p, x, in_model);
        };
        if (bad and !self.opts.continue_on_error) {
            const p = env.invariants.items[which];
            var f = try self.violation_at(.invariant, p, x.sid, id, x.t, x.ai, in_model);
            f.violated_inv_idx = @intCast(which);
            return f;
        }
    }
    self.sync_stats(x.lvl);
    const bad = self.first_false_compiled(
        env.implied_actions.items,
        env.compiled.implied_actions,
        x.s,
        x.t,
        &which,
        null,
        null,
    ) catch |err| {
        const what = "Evaluating an action property failed.\n";
        var f = try self.spec_eval_failure(err, what, x.sid, x.t, x.ai);
        f.fault.phase = .succ_action_prop;
        return f;
    };
    if (bad and !self.opts.continue_on_error) {
        const p = env.implied_actions.items[which];
        return try self.violation_at(
            .action_property,
            p,
            x.sid,
            id,
            x.t,
            x.ai,
            in_model and unseen,
        );
    }
    return self.check_step_hooks(x, id);
}

pub fn check_step_hooks(self: *Checker, x: Succ, id: u32) BfsError!?Failure {
    assert(x.sid < self.count());
    assert(id == no_parent or id < self.count());
    if (self.skip_step_hooks or id == no_parent) return null;
    self.fail_sid_passed_step = true;
    if (self.record and x.sid < self.edge_deg.items.len) {
        self.fail_sid_passed_edges = self.edge_deg.items[x.sid];
    }
    const h = self.hooks orelse return null;
    const cb = h.on_step_fn orelse return null;
    if (try cb(h.ctx, x.sid, id, x.t, x.ai, self.states.items, self.n)) |hit| {
        if (!self.opts.continue_on_error) {
            return try self.temporal_hit_failure(hit, x.t, x.ai, false);
        }
        hit.deinit(self.gpa);
    }
    return null;
}

/// A violation found on successor `t` of `sid`: the trace ends with `t`.
pub fn violation_at(
    self: *Checker,
    status: types.CheckStatus,
    p: Pred,
    sid: u32,
    id: u32,
    t: []const ValueId,
    ai: i32,
    adjust: bool,
) BfsError!Failure {
    var f = try self.violation(status, p, no_parent, t, ai, @intFromBool(adjust));
    f.trace_to = sid;
    f.extra_row = t;
    f.extra_act = ai;
    assert(f.extra_row != null);
    assert(id == no_parent or id < self.count());
    return f;
}

pub fn add_edge(self: *Checker, from: u32, to: u32, ai: i32, raw_t: []const ValueId) BfsError!void {
    assert(from < self.count());
    assert(to < self.count());
    if (!try self.append_edge_meta(from, to, ai)) return;
    if (self.has_symmetry()) {
        assert(raw_t.len == self.n);
        const allow_lazy = self.env.view != null;
        for (raw_t) |v| {
            const kept = (if (allow_lazy)
                self.env.pool.promote_keep_lazy(v)
            else
                self.env.pool.promote(v)) catch return error.OutOfMemory;
            try self.edge_raw_rows.append(self.gpa, kept);
        }
    }
}

// ---------------------------------------------------------------- results

pub fn record_outdegree(self: *Checker, fresh: u32) BfsError!void {
    assert(self.outdeg_count < self.head);
    assert(fresh <= self.count());
    const out = &self.outdeg;
    try tally_outdegree(self.gpa, out, &self.outdeg_count, &self.outdeg_sum, fresh);
}

pub fn outdegree(self: *const Checker) types.OutdegreeStats {
    assert(self.outdeg_count <= self.head);
    if (self.outdeg_count == 0) return .{};
    const counts = self.outdeg.items;
    assert(counts[counts.len - 1] > 0);
    const expanded: u64 = self.outdeg_count;
    const rank = (expanded * 95 + 99) / 100;
    var min: ?u32 = null;
    var scanned: u64 = 0;
    for (counts, 0..) |frequency, degree| {
        if (frequency == 0) continue;
        if (min == null) min = @intCast(degree);
        scanned += frequency;
        if (scanned >= rank) return .{
            .min = min.?,
            .avg = @intCast((self.outdeg_sum * 2 + expanded) / (2 * expanded)),
            .p95 = @intCast(degree),
            .max = @intCast(counts.len - 1),
        };
    }
    unreachable;
}

fn apply_replay_counts(self: *Checker, f: Failure, r: *types.CheckResult) void {
    assert(self.head == 0);
    assert(f.fault.phase == .init_tableau);
    r.generated = f.replay_generated;
    r.init_generated = r.generated;
    r.distinct += f.replay_distinct;
    r.init_distinct = r.distinct;
    r.queue += f.replay_distinct;
}

pub fn result(self: *Checker, f: Failure) BfsError!types.CheckResult {
    assert(self.metadata_valid());
    if (f.periodic_result) |pr| return pr;
    const queue: u64 = self.count() - @min(self.head, self.count());
    var r: types.CheckResult = .{
        .status = f.status,
        .violated_name = f.name,
        .message = f.message,
        .generated = self.generated,
        .distinct = self.count(),
        .queue = queue -| f.queue_adjust,
        .completed_expands = self.outdeg_count,
        .fail_sid_passed_step = self.fail_sid_passed_step and self.outdeg_count < self.head,
        .fail_sid_passed_edges = if (self.outdeg_count < self.head)
            self.fail_sid_passed_edges
        else
            0,
        .depth = self.depth,
        .init_generated = self.init_generated,
        .init_distinct = self.init_distinct,
        .outdegree = self.outdegree(),
        .eval_code = f.eval_code,
        .fault = f.fault,
        .eval_nested = f.eval_nested,
        .initial_violation = f.initial_violation,
        .safety_temporal = f.safety_temporal,
        .trace_text = f.custom_trace,
        .por_active = self.por_plan.active(),
        .por_fallback_reason = if (!self.por_plan.active() and self.opts.por)
            self.por_plan.fallback_reason
        else
            null,
        .por_components = if (self.por_plan.active())
            @intCast(self.por_plan.components.len)
        else
            0,
        .por_invisible = if (self.por_plan.active())
            @intCast(self.por_plan.ample_order.len)
        else
            0,
        .por_ample_commits = self.por_ample_commits,
        .perf = self.collect_perf_stats(),
    };
    errdefer r.deinit(self.gpa);
    if (f.replay_generated != 0) apply_replay_counts(self, f, &r);
    if (r.trace_text == null and (f.trace_to != no_parent or f.extra_row != null)) {
        r.trace_text = self.trace_text(f) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            if (r.violated_name) |s| self.gpa.free(s);
            if (r.message) |s| self.gpa.free(s);
            r.violated_name = null;
            r.status = .runtime_error;
            r.message = try std.fmt.allocPrint(
                self.gpa,
                "Disk trace read failed: {s}.",
                .{@errorName(err)},
            );
            return r;
        };
    }
    assert(r.distinct == self.count() + f.replay_distinct);
    return r;
}
