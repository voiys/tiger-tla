//! Packed-row behaviour stepping and hash-indexed trace-liveness CSR construction for `Sim`.
//!
//! Zero imports of `ast.zig`; zero recursion. Keeps `simulate.zig` concise while sharing the
//! exact `Sim` state between serial master runs and parallel worker threads.
const std = @import("std");
const assert = std.debug.assert;
const gb_common = @import("general_bfs_common.zig");
const general_ir = @import("general_ir.zig");
const intern = @import("intern.zig");
const packed_row = @import("packed_row.zig");
const sim_comp = @import("simulate_compiled.zig");
const simulate = @import("simulate.zig");
const types = @import("types.zig");
const value = @import("value.zig");

const Sim = simulate.Sim;
const Step = simulate.Step;
const Error = simulate.Error;
const Rng = simulate.Rng;
const TraceLiveHook = simulate.TraceLiveHook;
const ValueId = value.ValueId;
const LeafId = packed_row.LeafId;
const Pred = @import("eval.zig").Pred;
const invalid = intern.invalid_id;

pub fn record_distinct_packed(
    self: *Sim,
    ps: *const sim_comp.PackedSim,
    slots: []const LeafId,
) Error!void {
    assert(self.track_stats);
    assert(ps.active);
    var mat: [packed_row.max_vars]ValueId = undefined;
    const wbuf: ?*const packed_row.WorkerLeafBuf = if (self.is_worker) &self.wbuf else null;
    const row = ps.materialize_row(wbuf, &self.env.pool, slots, &mat) catch return;
    try self.record_distinct_state(row);
}

pub fn behaviour_packed(self: *Sim, number: u64) Error!?types.CheckResult {
    const ps = self.packed_sim.?;
    assert(ps.active);
    const stride: usize = ps.schema.total_slots;
    const count = ps.starts.items.len / stride;
    assert(count >= 1);
    reset_worker_between_behaviours(self);
    self.packed_trace.clearRetainingCapacity();
    self.trace.clearRetainingCapacity();
    self.trace_act.clearRetainingCapacity();
    const pick = self.rng.below(count);
    const start = ps.starts.items[pick * stride ..][0..stride];
    try self.packed_trace.ensureUnusedCapacity(self.gpa, stride);
    try self.trace_act.ensureUnusedCapacity(self.gpa, 1);
    self.packed_trace.appendSliceAssumeCapacity(start);
    self.trace_act.appendAssumeCapacity(-1);
    if (self.track_stats) {
        @memset(self.tracker.behavior_actions.items, 0);
        self.env.ctx.stats.behavior_id = @intCast(@min(number + 1, std.math.maxInt(i64)));
        try record_distinct_packed(self, ps, start);
        self.sync_sim_stats();
    }
    self.longest = @max(self.longest, 1);
    var steps: u32 = 0;
    while (steps < self.opts.max_depth and self.budget_left()) : (steps += 1) {
        if (self.track_stats) self.env.ctx.stats.level = self.trace_len();
        const st = try run_one_packed_or_degraded_step(self);
        switch (st) {
            .moved => self.longest = @max(self.longest, self.trace_len()),
            .ended => break,
            .failed => |r| return r,
        }
    }
    try self.maybe_tier_up_jit();
    if (self.opts.live_hook != null or self.opts.trace_file != null) {
        if (self.packed_sim) |cur_ps| try materialize_packed_trace(self, cur_ps, false);
    }
    const done_res = try self.finish_behaviour(number);
    if (self.packed_sim == null) self.env.reset_scratch();
    return done_res;
}

fn reset_worker_between_behaviours(self: *Sim) void {
    assert(self.env.frozen);
    assert(self.n > 0);
    if (!self.is_worker) return;
    const env = self.env;
    if (self.wbuf.vals.items.len >= 4096 or
        env.pool.scratch_count() >= 65_536 or
        env.cells.items.len > env.cells_frozen or
        env.scopes.items.len > env.scopes_frozen or
        env.lazy_fns.items.len > env.lazy_frozen or
        env.pool.err_msg.items.len > 0)
    {
        self.wbuf.reset();
        env.reset_scratch();
    }
}

fn run_one_packed_or_degraded_step(self: *Sim) Error!Step {
    assert(self.trace_len() >= 1);
    assert(self.env.frozen);
    if (self.packed_sim == null) {
        const st = try self.step_unpacked();
        if (!self.is_worker) try self.maybe_compact_unpacked_scratch();
        return st;
    }
    if (!self.is_worker) {
        while (true) {
            switch (try step_packed(self)) {
                .retry_repacked => continue,
                .step => |st| {
                    if (self.packed_sim != null) {
                        gb_common.maybe_reset_packed_scratch_env(self.env);
                    } else {
                        try self.maybe_compact_unpacked_scratch();
                    }
                    return st;
                },
            }
        }
    }
    const n_loc = self.wbuf.vals.items.len;
    const mark = self.env.pool.push_scratch_mark();
    const st = switch (try step_packed(self)) {
        .step => |s| s,
        .retry_repacked => unreachable,
    };
    if (self.packed_sim != null and st != .failed and self.wbuf.vals.items.len == n_loc and
        self.env.cells.items.len == self.env.cells_frozen and
        self.env.scopes.items.len == self.env.scopes_frozen and
        self.env.lazy_fns.items.len == self.env.lazy_frozen and
        self.env.pool.err_msg.items.len == 0)
    {
        if (self.env.pool.arenas[1].entries.items.len > mark.entries) {
            self.env.pool.rewind_scratch(mark);
        }
    }
    self.env.pool.pop_scratch_mark(mark);
    return st;
}

/// Materializes `packed_trace` into `self.trace` (promoting values if `promote_vals`).
pub fn materialize_packed_trace(
    self: *Sim,
    ps: *const sim_comp.PackedSim,
    promote_vals: bool,
) Error!void {
    const len = self.trace_len();
    assert(ps.active);
    assert(len >= 1);
    self.trace.clearRetainingCapacity();
    try self.trace.ensureTotalCapacity(self.gpa, @as(usize, len) * self.n);
    var buf: [packed_row.max_vars]ValueId = undefined;
    const wbuf: ?*const packed_row.WorkerLeafBuf = if (self.is_worker) &self.wbuf else null;
    var k: usize = 0;
    while (k < len) : (k += 1) {
        const slots = self.packed_trace_row(ps, k);
        const row = ps.materialize_row(wbuf, &self.env.pool, slots, &buf) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            unreachable;
        };
        for (row) |v| {
            const stored = if (promote_vals)
                self.env.pool.promote(v) catch |err| {
                    if (err == error.OutOfMemory) return error.OutOfMemory;
                    unreachable;
                }
            else
                v;
            self.trace.appendAssumeCapacity(stored);
        }
    }
    assert(self.trace.items.len == @as(usize, len) * self.n);
}

const PackedRange = union(enum) {
    empty,
    shape_mismatch: u64,
    eval_failed,
    span: struct { start: usize, end: usize },
};

const PackedStepRes = union(enum) {
    step: Step,
    retry_repacked,
};

fn step_packed(self: *Sim) Error!PackedStepRes {
    const ps = self.packed_sim.?;
    assert(ps.active);
    const nact = self.env.actions.items.len;
    assert(nact >= 1);
    const saved_rng = self.rng;
    const saved_gen = self.generated;
    const saved_retries = self.retries;
    const cur_slots = self.packed_trace_row(ps, self.trace_len() - 1);
    var mctx: sim_comp.MasterInternCtx = .{ .gpa = self.gpa, .leaves = &self.packed_own.leaves };
    var wctx: sim_comp.WorkerInternCtx = .{
        .gpa = self.gpa,
        .leaves = &ps.leaves,
        .wbuf = &self.wbuf,
    };
    const interner = if (self.is_worker) wctx.interner() else mctx.interner();
    const wbuf: ?*const packed_row.WorkerLeafBuf = if (self.is_worker) &self.wbuf else null;
    var batch_pctx = ps.make_pctx(
        cur_slots,
        null,
        wbuf,
        &self.op_cache,
        interner,
        &self.packed_rows,
        self.gpa,
    );
    var batch_opt = self.vm.prepare_action_batch(
        &self.env.compiled,
        self.env,
        &batch_pctx,
        self.n,
        &self.acts,
        false,
    );
    var bp: ?*general_ir.VmExec.PackedActionBatch = if (batch_opt != null) &batch_opt.? else null;
    if (!self.lazy_actions) {
        const er = try expand_all_packed(self, ps, cur_slots, interner, bp);
        switch (er) {
            .ok => {},
            .shape_mismatch => |mm| return degrade_to_unpacked(
                self,
                mm,
                saved_rng,
                saved_gen,
                saved_retries,
            ),
            .eval_failed => return .{
                .step = .{ .failed = try self.eval_failure(error.EvalFailed, "", null) },
            },
        }
    }
    return step_packed_loop(
        self,
        ps,
        cur_slots,
        interner,
        &bp,
        saved_rng,
        saved_gen,
        saved_retries,
    );
}

fn step_packed_loop(
    self: *Sim,
    ps: *const sim_comp.PackedSim,
    cur_slots: []const LeafId,
    interner: packed_row.LeafInterner,
    bp: *?*general_ir.VmExec.PackedActionBatch,
    saved_rng: Rng,
    saved_gen: u64,
    saved_retries: u64,
) Error!PackedStepRes {
    assert(ps.active);
    const nact = self.env.actions.items.len;
    assert(nact >= 1);
    var index = self.rng.below(nact);
    const stride = self.pick_stride(nact);
    const active_mask: u64 = if (self.lazy_actions and nact <= 64 and ps.dispatch.use_masks)
        ps.dispatch.active_mask(cur_slots, nact)
    else
        std.math.maxInt(u64);
    var has_successor = false;
    var tried: usize = 0;
    while (tried < nact) : (tried += 1) {
        const range = try packed_action_range(
            self,
            ps,
            cur_slots,
            index,
            active_mask,
            interner,
            bp,
        );
        switch (range) {
            .empty => {
                self.retries += 1;
                index = (index + stride) % nact;
            },
            .shape_mismatch => |mm| return degrade_to_unpacked(
                self,
                mm,
                saved_rng,
                saved_gen,
                saved_retries,
            ),
            .eval_failed => return .{
                .step = .{ .failed = try self.eval_failure(error.EvalFailed, "", null) },
            },
            .span => |sp| {
                const moved_or_fail = try step_packed_span(
                    self,
                    ps,
                    cur_slots,
                    @intCast(index),
                    sp.start,
                    sp.end,
                    &has_successor,
                );
                if (moved_or_fail) |st| return .{ .step = st };
                self.retries += 1;
                index = (index + stride) % nact;
            },
        }
    }
    const deadlock = self.opts.check_deadlock and self.env.check_deadlock;
    if (deadlock and !has_successor) {
        return .{ .step = .{
            .failed = try self.trace_failure(.deadlock, null, "Deadlock reached.", null),
        } };
    }
    return .{ .step = .ended };
}

fn step_packed_span(
    self: *Sim,
    ps: *const sim_comp.PackedSim,
    cur_slots: []const LeafId,
    ai: u32,
    start: usize,
    end: usize,
    has_successor: *bool,
) Error!?Step {
    assert(ps.active);
    assert(start < end);
    self.keep.clearRetainingCapacity();
    if (try try_action_packed(self, ps, cur_slots, ai, start, end, has_successor)) |r| {
        return .{ .failed = r };
    }
    if (self.keep.items.len == 0) return null;
    const k = self.keep.items[self.rng.below(self.keep.items.len)];
    return try advance_packed(self, ps, k, ai);
}

fn packed_action_range(
    self: *Sim,
    ps: *const sim_comp.PackedSim,
    cur_slots: []const LeafId,
    index: usize,
    active_mask: u64,
    interner: packed_row.LeafInterner,
    bp: *?*general_ir.VmExec.PackedActionBatch,
) Error!PackedRange {
    assert(ps.active);
    assert(index < self.env.actions.items.len);
    if (!self.lazy_actions) {
        const s = self.act_starts.items[index];
        const e = self.act_starts.items[index + 1];
        return if (s == e) .empty else .{ .span = .{ .start = s, .end = e } };
    }
    if (self.env.actions.items.len <= 64 and ps.dispatch.use_masks) {
        if ((active_mask & (@as(u64, 1) << @intCast(index))) == 0) return .empty;
    } else if (ps.dispatch.should_skip(index, cur_slots)) {
        return .empty;
    }
    if (self.acts.items.len > 0) {
        self.packed_rows.clearRetainingCapacity();
        self.acts.clearRetainingCapacity();
    }
    const wbuf: ?*const packed_row.WorkerLeafBuf = if (self.is_worker) &self.wbuf else null;
    const leaves_before = if (!self.is_worker) self.packed_own.leaves.count() else 0;
    const er = try sim_comp.expand_action_packed(
        self.gpa,
        ps,
        &self.vm,
        self.env,
        @intCast(index),
        cur_slots,
        wbuf,
        &self.op_cache,
        interner,
        bp.*,
        &self.packed_rows,
        &self.acts,
        &self.rows,
    );
    switch (er) {
        .shape_mismatch => |mm| return .{ .shape_mismatch = mm },
        .eval_failed => return .eval_failed,
        .ok => {},
    }
    if (!self.is_worker and self.packed_own.leaves.count() > leaves_before) {
        // Master leaf pool grew; drop cached batch pointer so global_leaf_vals stays fresh.
        bp.* = null;
        if (self.acts.items.len > 0) {
            try self.packed_own.sync_new_rows(self.gpa, self.env, &self.vm, self.packed_rows.items);
        }
    }
    if (self.acts.items.len == 0) return .empty;
    return .{ .span = .{ .start = 0, .end = self.acts.items.len } };
}

fn expand_all_packed(
    self: *Sim,
    ps: *const sim_comp.PackedSim,
    cur_slots: []const LeafId,
    interner: packed_row.LeafInterner,
    bp: ?*general_ir.VmExec.PackedActionBatch,
) Error!sim_comp.PackedExpResult {
    assert(ps.active);
    const nact = self.env.actions.items.len;
    assert(nact >= 1);
    self.packed_rows.clearRetainingCapacity();
    self.acts.clearRetainingCapacity();
    self.act_starts.clearRetainingCapacity();
    try self.act_starts.ensureTotalCapacity(self.gpa, nact + 1);
    const wbuf: ?*const packed_row.WorkerLeafBuf = if (self.is_worker) &self.wbuf else null;
    var active_bp = bp;
    for (0..nact) |ai| {
        self.act_starts.appendAssumeCapacity(@intCast(self.acts.items.len));
        if (ps.dispatch.should_skip(ai, cur_slots)) continue;
        const leaves_before = if (!self.is_worker) self.packed_own.leaves.count() else 0;
        const er = try sim_comp.expand_action_packed(
            self.gpa,
            ps,
            &self.vm,
            self.env,
            @intCast(ai),
            cur_slots,
            wbuf,
            &self.op_cache,
            interner,
            active_bp,
            &self.packed_rows,
            &self.acts,
            &self.rows,
        );
        if (er != .ok) return er;
        if (!self.is_worker and self.packed_own.leaves.count() > leaves_before) {
            active_bp = null;
        }
    }
    self.act_starts.appendAssumeCapacity(@intCast(self.acts.items.len));
    if (!self.is_worker) {
        try self.packed_own.sync_new_rows(self.gpa, self.env, &self.vm, self.packed_rows.items);
    }
    return .ok;
}

fn degrade_to_unpacked(
    self: *Sim,
    mismatch_mask: u64,
    saved_rng: Rng,
    saved_gen: u64,
    saved_retries: u64,
) Error!PackedStepRes {
    const ps = self.packed_sim.?;
    assert(ps.active);
    assert(self.trace_len() >= 1);
    self.rng = saved_rng;
    self.generated = saved_gen;
    self.retries = saved_retries;
    try materialize_packed_trace(self, ps, !self.is_worker);
    self.packed_sim = null;
    if (!self.is_worker) {
        self.env.reset_scratch();
        if (mismatch_mask != 0 and self.repack_count < 2) {
            self.repack_count += 1;
            var changed = false;
            var m = mismatch_mask;
            while (m != 0) : (m &= m - 1) {
                const vi: usize = @ctz(m);
                if (vi < self.var_max_depth.len and self.var_max_depth[vi] > 0) {
                    self.var_max_depth[vi] -= 1;
                    changed = true;
                }
            }
            if (changed and try repack_master_sim(self)) return .retry_repacked;
        }
    }
    return .{ .step = try self.step_unpacked() };
}

fn repack_master_sim(self: *Sim) Error!bool {
    assert(!self.is_worker);
    assert(self.packed_sim == null);
    const had_jit = self.packed_own.pcode.jit_tried;
    self.packed_own.deinit(self.gpa);
    self.packed_own = try sim_comp.PackedSim.init_from_starts(
        self.gpa,
        self.env,
        self.starts.items,
        &self.vm,
        &self.var_max_depth,
    );
    if (!self.packed_own.active) return false;
    const len = self.trace_len();
    const stride: usize = self.packed_own.schema.total_slots;
    self.packed_trace.clearRetainingCapacity();
    try self.packed_trace.resize(self.gpa, @as(usize, len) * stride);
    var mctx: sim_comp.MasterInternCtx = .{ .gpa = self.gpa, .leaves = &self.packed_own.leaves };
    const interner = mctx.interner();
    var k: usize = 0;
    while (k < len) : (k += 1) {
        const dst = self.packed_trace.items[k * stride ..][0..stride];
        if (!try sim_comp.pack_one_row(
            &self.packed_own.schema,
            interner,
            &self.env.pool,
            self.trace_row(k),
            dst,
            null,
        )) {
            self.packed_own.deinit(self.gpa);
            return false;
        }
        self.packed_own.mark_row_leaves(dst);
    }
    try self.packed_own.sync_leaves(self.gpa, self.env, &self.vm);
    if (had_jit) try self.packed_own.ensure_jit(self.gpa, self.env);
    self.packed_sim = &self.packed_own;
    return true;
}

fn try_action_packed(
    self: *Sim,
    ps: *const sim_comp.PackedSim,
    cur_slots: []const LeafId,
    ai: u32,
    start: usize,
    end: usize,
    has_successor: *bool,
) Error!?types.CheckResult {
    assert(ps.active);
    assert(start <= end);
    const stride: usize = ps.schema.total_slots;
    try self.keep.ensureUnusedCapacity(self.gpa, end - start);
    var k: usize = start;
    while (k < end) : (k += 1) {
        has_successor.* = true;
        const t_slots = self.packed_rows.items[k * stride ..][0..stride];
        self.generated += 1;
        if (self.track_stats) {
            self.env.ctx.stats.generated = @intCast(@min(self.generated, std.math.maxInt(i64)));
        }
        var changed: u64 = 0;
        var dirty = packed_row.slot_mask_empty;
        sim_comp.compute_slot_diff(&ps.schema, cur_slots, t_slots, &changed, &dirty);
        if (try check_succ_packed(self, ps, cur_slots, t_slots, @intCast(ai), changed, dirty)) |r| {
            return r;
        }
        var ok = true;
        if (try admissible_packed(
            self,
            ps,
            cur_slots,
            t_slots,
            @intCast(ai),
            changed,
            dirty,
            &ok,
        )) |r| {
            return r;
        }
        if (ok) self.keep.appendAssumeCapacity(@intCast(k));
    }
    return null;
}

fn check_succ_packed(
    self: *Sim,
    ps: *const sim_comp.PackedSim,
    cur_slots: []const LeafId,
    t_slots: []const LeafId,
    ai: i32,
    changed: u64,
    dirty: packed_row.SlotMask,
) Error!?types.CheckResult {
    assert(ps.active);
    assert(ai >= 0);
    const env = self.env;
    const wbuf: ?*const packed_row.WorkerLeafBuf = if (self.is_worker) &self.wbuf else null;
    if (env.invariants.items.len > 0 and (changed & ps.inv_read_mask) != 0) {
        if (self.track_stats) env.ctx.stats.level = self.trace_len() + 1;
        var pctx = ps.make_pctx(t_slots, null, wbuf, &self.op_cache, null, null, null);
        pctx.parent_invariant_verified = true;
        switch (try sim_comp.check_packed_preds(
            ps,
            &self.vm,
            env,
            env.invariants.items,
            env.compiled.invariants,
            ps.pcode.inv_entries,
            ps.pcode.inv_slot_masks,
            &pctx,
            cur_slots,
            changed,
            dirty,
        )) {
            .all_hold => {},
            .violated => |w| return try packed_violation(
                self,
                ps,
                .invariant,
                env.invariants.items[w],
                t_slots,
                ai,
            ),
            .eval_failed => |w| return try packed_inv_err(
                self,
                ps,
                env.invariants.items[w],
                t_slots,
                ai,
            ),
        }
    }
    if (env.implied_actions.items.len == 0) return null;
    return check_succ_packed_imp(self, ps, cur_slots, t_slots, ai, wbuf);
}

fn check_succ_packed_imp(
    self: *Sim,
    ps: *const sim_comp.PackedSim,
    cur_slots: []const LeafId,
    t_slots: []const LeafId,
    ai: i32,
    wbuf: ?*const packed_row.WorkerLeafBuf,
) Error!?types.CheckResult {
    assert(ps.active);
    assert(self.env.implied_actions.items.len > 0);
    const env = self.env;
    if (self.track_stats) env.ctx.stats.level = self.trace_len();
    var actx = ps.make_pctx(cur_slots, t_slots, wbuf, &self.op_cache, null, null, null);
    switch (try sim_comp.check_packed_preds(
        ps,
        &self.vm,
        env,
        env.implied_actions.items,
        env.compiled.implied_actions,
        ps.pcode.imp_entries,
        &.{},
        &actx,
        null,
        std.math.maxInt(u64),
        packed_row.slot_mask_all,
    )) {
        .all_hold => return null,
        .violated => |w| return try packed_violation(
            self,
            ps,
            .action_property,
            env.implied_actions.items[w],
            t_slots,
            ai,
        ),
        .eval_failed => return try packed_eval_err(
            self,
            ps,
            "Evaluating an action property failed.\n",
            t_slots,
            ai,
        ),
    }
}

fn admissible_packed(
    self: *Sim,
    ps: *const sim_comp.PackedSim,
    cur_slots: []const LeafId,
    t_slots: []const LeafId,
    ai: i32,
    changed: u64,
    dirty: packed_row.SlotMask,
    ok_out: *bool,
) Error!?types.CheckResult {
    assert(ps.active);
    assert(ai >= 0);
    ok_out.* = true;
    const env = self.env;
    if (env.constraints.items.len == 0 and env.action_constraints.items.len == 0) return null;
    const wbuf: ?*const packed_row.WorkerLeafBuf = if (self.is_worker) &self.wbuf else null;
    if (env.constraints.items.len > 0) {
        var pctx = ps.make_pctx(t_slots, null, wbuf, &self.op_cache, null, null, null);
        switch (try sim_comp.check_packed_preds(
            ps,
            &self.vm,
            env,
            env.constraints.items,
            env.compiled.constraints,
            ps.pcode.con_entries,
            ps.pcode.con_slot_masks,
            &pctx,
            cur_slots,
            changed,
            dirty,
        )) {
            .all_hold => {},
            .violated => {
                ok_out.* = false;
                return null;
            },
            .eval_failed => return try packed_eval_err(self, ps, "", t_slots, ai),
        }
    }
    if (env.action_constraints.items.len > 0) {
        var actx = ps.make_pctx(cur_slots, t_slots, wbuf, &self.op_cache, null, null, null);
        switch (try sim_comp.check_packed_preds(
            ps,
            &self.vm,
            env,
            env.action_constraints.items,
            env.compiled.action_constraints,
            ps.pcode.acon_entries,
            &.{},
            &actx,
            null,
            std.math.maxInt(u64),
            packed_row.slot_mask_all,
        )) {
            .all_hold => {},
            .violated => {
                ok_out.* = false;
                return null;
            },
            .eval_failed => return try packed_eval_err(self, ps, "", t_slots, ai),
        }
    }
    return null;
}

fn advance_packed(
    self: *Sim,
    ps: *const sim_comp.PackedSim,
    k: u32,
    ai: u32,
) Error!Step {
    assert(ps.active);
    assert(ai < self.env.actions.items.len);
    const stride: usize = ps.schema.total_slots;
    const t_slots = self.packed_rows.items[@as(usize, k) * stride ..][0..stride];
    try self.packed_trace.ensureUnusedCapacity(self.gpa, stride);
    try self.trace_act.ensureUnusedCapacity(self.gpa, 1);
    self.packed_trace.appendSliceAssumeCapacity(t_slots);
    self.trace_act.appendAssumeCapacity(@intCast(ai));
    if (self.track_stats) {
        self.tracker.note_action(ai);
        try record_distinct_packed(self, ps, t_slots);
        self.sync_sim_stats();
    }
    return .moved;
}

fn materialize_packed_extra(
    self: *Sim,
    ps: *const sim_comp.PackedSim,
    t_slots: []const LeafId,
    buf: *[packed_row.max_vars]ValueId,
) Error![]const ValueId {
    assert(ps.active);
    assert(t_slots.len == ps.schema.total_slots);
    const wbuf: ?*const packed_row.WorkerLeafBuf = if (self.is_worker) &self.wbuf else null;
    return ps.materialize_row(wbuf, &self.env.pool, t_slots, buf) catch |err| {
        return if (err == error.OutOfMemory) error.OutOfMemory else unreachable;
    };
}

fn packed_violation(
    self: *Sim,
    ps: *const sim_comp.PackedSim,
    status: types.CheckStatus,
    p: Pred,
    t_slots: []const LeafId,
    ai: i32,
) Error!types.CheckResult {
    assert(ps.active);
    assert(p.node != invalid);
    var buf: [packed_row.max_vars]ValueId = undefined;
    const row = try materialize_packed_extra(self, ps, t_slots, &buf);
    return self.violation(status, p, row, ai);
}

fn packed_inv_err(
    self: *Sim,
    ps: *const sim_comp.PackedSim,
    p: Pred,
    t_slots: []const LeafId,
    ai: i32,
) Error!types.CheckResult {
    assert(ps.active);
    assert(p.node != invalid);
    var buf: [packed_row.max_vars]ValueId = undefined;
    const row = try materialize_packed_extra(self, ps, t_slots, &buf);
    return self.invariant_error(error.EvalFailed, p, row, ai);
}

fn packed_eval_err(
    self: *Sim,
    ps: *const sim_comp.PackedSim,
    pfx: []const u8,
    t_slots: []const LeafId,
    ai: i32,
) Error!types.CheckResult {
    assert(ps.active);
    assert(ai >= 0);
    var buf: [packed_row.max_vars]ValueId = undefined;
    const row = try materialize_packed_extra(self, ps, t_slots, &buf);
    return self.eval_failure(error.EvalFailed, pfx, .{ .row = row, .act = ai });
}

/// Builds a CSR graph of the current simulated trace (collapsing revisited states into a
/// back-edge cycle) using O(depth) hash indexing and checks temporal properties via `hook`.
pub fn check_trace_liveness(self: *Sim, hook: TraceLiveHook) Error!?types.CheckResult {
    const len = self.trace_len();
    assert(len >= 1);
    assert(self.trace.items.len == @as(usize, len) * self.n);
    var uniq_rows: std.ArrayList(ValueId) = .empty;
    defer uniq_rows.deinit(self.gpa);
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(self.gpa);
    var parent: std.ArrayList(u32) = .empty;
    defer parent.deinit(self.gpa);
    var level: std.ArrayList(u32) = .empty;
    defer level.deinit(self.gpa);
    var in_act: std.ArrayList(i32) = .empty;
    defer in_act.deinit(self.gpa);
    var buckets: std.AutoHashMapUnmanaged(u64, u32) = .empty;
    defer buckets.deinit(self.gpa);
    var next_same: std.ArrayList(u32) = .empty;
    defer next_same.deinit(self.gpa);
    var ucount: u32 = 0;
    var k: u32 = 0;
    while (k < len) : (k += 1) {
        const r = self.trace_row(k);
        const h = try sim_comp.row_hash(self.env, r);
        const found = try find_unique_row(self, &uniq_rows, &buckets, &next_same, h, r);
        if (found) |id| {
            try ids.append(self.gpa, id);
        } else {
            try uniq_rows.ensureUnusedCapacity(self.gpa, self.n);
            for (r) |v| {
                const pv = self.env.pool.promote(v) catch |err| {
                    return try self.eval_failure(err, "", null);
                };
                uniq_rows.appendAssumeCapacity(pv);
            }
            try parent.append(self.gpa, if (k == 0) invalid else ids.items[k - 1]);
            try level.append(self.gpa, k + 1);
            try in_act.append(self.gpa, self.trace_act.items[k]);
            try ids.append(self.gpa, ucount);
            const prev_head = buckets.get(h) orelse invalid;
            try next_same.append(self.gpa, prev_head);
            try buckets.put(self.gpa, h, ucount);
            ucount += 1;
        }
    }
    var graph = try build_trace_csr(
        self,
        ucount,
        ids.items,
        parent.items,
        level.items,
        in_act.items,
    );
    defer graph.deinit(self.gpa);
    var res: types.CheckResult = .{ .status = .ok };
    errdefer res.deinit(self.gpa);
    if (try hook.check_trace_fn(hook.ctx, &graph, uniq_rows.items, &res)) return res;
    res.deinit(self.gpa);
    return null;
}

fn find_unique_row(
    self: *Sim,
    uniq_rows: *const std.ArrayList(ValueId),
    buckets: *const std.AutoHashMapUnmanaged(u64, u32),
    next_same: *const std.ArrayList(u32),
    h: u64,
    r: []const ValueId,
) Error!?u32 {
    assert(r.len == self.n);
    assert(uniq_rows.items.len == next_same.items.len * self.n);
    var j = buckets.get(h) orelse invalid;
    while (j != invalid) : (j = next_same.items[j]) {
        const ur = uniq_rows.items[@as(usize, j) * self.n ..][0..self.n];
        if (try self.same_row(ur, r)) return j;
    }
    return null;
}

fn build_trace_csr(
    self: *Sim,
    ucount: u32,
    ids: []const u32,
    parent: []const u32,
    level: []const u32,
    in_act: []const i32,
) Error!types.CsrGraph {
    assert(ucount >= 1);
    assert(ids.len >= 1);
    const offsets = try self.gpa.alloc(u32, @as(usize, ucount) + 1);
    errdefer self.gpa.free(offsets);
    @memset(offsets, 0);
    for (0..ids.len - 1) |i| offsets[ids[i] + 1] += 1;
    var s: u32 = 0;
    while (s < ucount) : (s += 1) offsets[s + 1] += offsets[s];
    const ecount = offsets[ucount];
    const edges = try self.gpa.alloc(u32, ecount);
    errdefer self.gpa.free(edges);
    const edge_acts = try self.gpa.alloc(i32, ecount);
    errdefer self.gpa.free(edge_acts);
    const cursor = try self.gpa.dupe(u32, offsets[0..ucount]);
    defer self.gpa.free(cursor);
    for (0..ids.len - 1) |i| {
        const from = ids[i];
        const pos = cursor[from];
        cursor[from] += 1;
        edges[pos] = ids[i + 1];
        edge_acts[pos] = self.trace_act.items[i + 1];
    }
    const inits = try self.gpa.alloc(u32, 1);
    errdefer self.gpa.free(inits);
    inits[0] = ids[0];
    const p_out = try self.gpa.dupe(u32, parent);
    errdefer self.gpa.free(p_out);
    const l_out = try self.gpa.dupe(u32, level);
    errdefer self.gpa.free(l_out);
    const a_out = try self.gpa.dupe(i32, in_act);
    return .{
        .state_count = ucount,
        .init_indices = inits,
        .offsets = offsets,
        .edges = edges,
        .edge_acts = edge_acts,
        .parent = p_out,
        .level = l_out,
        .in_act = a_out,
    };
}
