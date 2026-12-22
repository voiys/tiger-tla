//! Checker serial packed successor commit, predicates and violations.
const std = @import("std");
const assert = std.debug.assert;
const dispatch_mod = @import("general_bfs_dispatch.zig");
const eval = @import("eval.zig");
const eval_types = @import("eval_types.zig");
const fpset_mod = @import("general_bfs_fpset.zig");
const general_ir = @import("general_ir.zig");
const packed_row = @import("packed_row.zig");
const types = @import("types.zig");
const value = @import("value.zig");
const ValueId = value.ValueId;
const Pred = eval.Pred;
const no_parent = fpset_mod.no_parent;
const materialize_row_buf = dispatch_mod.materialize_row_buf;
const PackedFpKey = dispatch_mod.PackedFpKey;

const gb_checker = @import("general_bfs_checker.zig");
const gb_ck_packed_batch = @import("general_bfs_ck_packed_batch.zig");
const gb_pool = @import("general_bfs_pool.zig");
const gb_shared_eval = @import("general_bfs_shared_eval.zig");
const gb_sym_util = @import("general_bfs_sym_util.zig");
const general_bfs = @import("general_bfs.zig");
const Checker = gb_checker.Checker;
const BfsError = general_bfs.BfsError;
const GeneralWorkerPool = gb_pool.GeneralWorkerPool;
const SharedEval = gb_shared_eval.SharedEval;
const PackedStreamCtx = SharedEval.PackedStreamCtx;
const Failure = gb_sym_util.Failure;

const PackedExpandResult = Checker.PackedExpandResult;
const MasterExpRes = Checker.MasterExpRes;

/// Checks the batched successors `acts[range.first..]` (`range`: see `Checker.SuccRange`).
pub fn commit_serial_packed_succs(
    self: *Checker,
    sid: u32,
    lvl: u32,
    cur_slots: []const packed_row.LeafId,
    range: Checker.SuccRange,
) BfsError!PackedExpandResult {
    assert(self.packed_active);
    assert(sid < self.total_distinct);
    assert(range.first <= self.acts.items.len);
    const stride: usize = self.packed_schema.total_slots;
    const cur_acc: value.Fp128 = if (self.packed_sym.active or self.dense_active)
        .zero
    else
        self.state_acc(sid);
    self.generated += self.env.cdot_extra_generated;
    var fresh: u32 = range.fresh;
    const env = self.env;
    if (self.dense_active) {
        if (try self.commit_serial_packed_dense(sid, lvl, cur_slots, range, &fresh)) |f| {
            return .{ .failure = f };
        }
        if (self.need_restart_unpacked) return .fallback_unpacked;
        if (!self.skip_step_hooks) try self.record_outdegree(fresh);
        return .ok;
    }
    if (!self.record and self.replay_uncommitted_fps == null and
        env.constraints.items.len == 0 and env.action_constraints.items.len == 0 and
        env.implied_actions.items.len == 0)
    {
        if (try self.commit_serial_packed_fast(sid, lvl, cur_slots, cur_acc, range, &fresh)) |f| {
            return .{ .failure = f };
        }
        if (self.need_restart_unpacked) return .fallback_unpacked;
        if (!self.skip_step_hooks) try self.record_outdegree(fresh);
        return .ok;
    }
    var k: usize = range.first;
    while (k < self.acts.items.len) : (k += 1) {
        self.generated += 1;
        const t_slots = self.packed_rows.items[k * stride ..][0..stride];
        const ai: i32 = @intCast(self.acts.items[k]);
        if (try self.process_serial_packed_one(
            sid,
            lvl,
            cur_slots,
            t_slots,
            cur_acc,
            ai,
            @intCast(k + range.ord_off),
            &fresh,
        )) |f| return .{ .failure = f };
        if (self.need_restart_unpacked) return .fallback_unpacked;
    }
    if (!self.skip_step_hooks) try self.record_outdegree(fresh);
    return .ok;
}

pub fn check_serial_packed_constraints(
    self: *Checker,
    sid: u32,
    s_slots: []const packed_row.LeafId,
    t_slots: []const packed_row.LeafId,
    changed_mask: u64,
    ai: i32,
    in_model: *bool,
) BfsError!?Failure {
    assert(self.packed_active);
    assert(s_slots.len == t_slots.len);
    const env = self.env;
    if (env.constraints.items.len > 0) {
        var cctx = self.make_pred_pctx(t_slots, null, null, &self.packed_op_cache);
        in_model.* = self.all_hold_packed_master(
            env.constraints.items,
            env.compiled.constraints,
            self.packed_code.con_entries,
            &cctx,
            s_slots,
            changed_mask,
        ) catch |err| return try self.packed_eval_err(
            err,
            "Evaluating state constraint failed.\n",
            sid,
            t_slots,
            ai,
        );
    }
    if (in_model.* and env.action_constraints.items.len > 0) {
        var actx = self.make_pred_pctx(s_slots, t_slots, null, &self.packed_op_cache);
        in_model.* = self.all_hold_packed_master(
            env.action_constraints.items,
            env.compiled.action_constraints,
            self.packed_code.acon_entries,
            &actx,
            null,
            std.math.maxInt(u64),
        ) catch |err| return try self.packed_eval_err(
            err,
            "Evaluating action constraint failed.\n",
            sid,
            t_slots,
            ai,
        );
    }
    return null;
}

pub fn store_serial_packed_state(
    self: *Checker,
    sid: u32,
    lvl: u32,
    t_slots: []const packed_row.LeafId,
    acc: value.Fp128,
    ai: i32,
    ordinal: u32,
) BfsError!u32 {
    assert(self.packed_active);
    assert(t_slots.len == self.packed_schema.total_slots);
    const id = self.total_distinct;
    if (self.frontier) |*front| {
        const need_acc = !self.packed_sym.active and !self.dense_active;
        try front.next_packed.ensureUnusedCapacity(self.gpa, t_slots.len);
        if (need_acc) try front.next_accs.ensureUnusedCapacity(self.gpa, 1);
        try self.parent.ensureUnusedCapacity(self.gpa, 1);
        try self.step.ensureUnusedCapacity(self.gpa, 1);
        front.next_packed.appendSliceAssumeCapacity(t_slots);
        if (need_acc) front.next_accs.appendAssumeCapacity(acc);
        self.parent.appendAssumeCapacity(sid);
        self.step.appendAssumeCapacity(ordinal);
    } else {
        try self.record_next_accs.ensureUnusedCapacity(self.gpa, 1);
        try self.parent.ensureUnusedCapacity(self.gpa, 1);
        try self.level.ensureUnusedCapacity(self.gpa, 1);
        try self.act.ensureUnusedCapacity(self.gpa, 1);
        try self.packed_all.append_row(self.gpa, t_slots);
        self.record_next_accs.appendAssumeCapacity(acc);
        self.parent.appendAssumeCapacity(sid);
        self.level.appendAssumeCapacity(lvl + 1);
        self.act.appendAssumeCapacity(ai);
    }
    self.total_distinct += 1;
    if (self.live_obs) |obs| {
        var mat_buf: [packed_row.max_vars]ValueId = undefined;
        const row_vals = materialize_row_buf(
            &self.packed_schema,
            &self.packed_leaves,
            null,
            &self.env.pool,
            t_slots,
            &mat_buf,
        ) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => {
                obs.disable();
                self.live_obs = null;
                self.depth = @max(self.depth, lvl + 1);
                return id;
            },
        };
        if (!try obs.observe_and_store(self.env, row_vals, id)) self.live_obs = null;
    }
    self.depth = @max(self.depth, lvl + 1);
    return id;
}

pub fn serial_packed_fp(
    self: *Checker,
    sid: u32,
    s_slots: []const packed_row.LeafId,
    t_slots: []const packed_row.LeafId,
    cur_acc: value.Fp128,
    changed_mask: *u64,
) BfsError!PackedFpKey {
    assert(self.packed_active);
    const r = try SharedEval.compute_packed_delta_key(
        self,
        &self.packed_schema,
        &self.packed_leaves,
        &self.packed_sym,
        null,
        null,
        sid,
        s_slots,
        t_slots,
        cur_acc,
    );
    changed_mask.* = r.cm;
    return r.key;
}

pub fn sync_packed_one_leaves(self: *Checker, t_slots: []const packed_row.LeafId) BfsError!bool {
    assert(self.packed_active);
    assert(t_slots.len == self.packed_schema.total_slots);
    if (self.leaf_range_synced >= self.packed_leaves.val_ids.items.len) return true;
    for (t_slots, 0..) |lid, si| {
        if (!self.packed_schema.slot_is_raw[si] and lid >= self.leaf_range_synced) {
            self.packed_leaves.mark_var(lid, self.packed_schema.slot_var_idx[si]);
        }
    }
    return self.sync_leaf_range_cache();
}

fn put_serial_packed_fp(self: *Checker, fp: value.Fp128) BfsError!?u32 {
    if (self.replay_uncommitted_fps) |u| {
        if (u.fetchRemove(fp) != null) return null;
    }
    if (self.fast_fps_active) {
        return if (try self.fast_fps.put(self.gpa, fp)) 0 else null;
    }
    return try self.fps.put(self.gpa, fp, self.total_distinct);
}

pub fn process_serial_packed_one(
    self: *Checker,
    sid: u32,
    lvl: u32,
    s_slots: []const packed_row.LeafId,
    t_slots: []const packed_row.LeafId,
    cur_acc: value.Fp128,
    ai: i32,
    ordinal: u32,
    fresh: *u32,
) BfsError!?Failure {
    assert(self.packed_active);
    assert(s_slots.len == t_slots.len);
    if (!try self.sync_packed_one_leaves(t_slots)) {
        self.need_restart_unpacked = true;
        return null;
    }
    var changed_mask: u64 = 0;
    const key = try self.serial_packed_fp(sid, s_slots, t_slots, cur_acc, &changed_mask);
    var in_model = true;
    if (try self.check_serial_packed_constraints(
        sid,
        s_slots,
        t_slots,
        changed_mask,
        ai,
        &in_model,
    )) |f| {
        return f;
    }
    var unseen = true;
    if (in_model) {
        if (!self.record) try self.ensure_recent_fps();
        if (!self.record and self.replay_uncommitted_fps == null and self.recent_fp_hit(key.fp)) {
            unseen = false;
        } else {
            const hit_id = try put_serial_packed_fp(self, key.fp);
            if (!self.record and self.replay_uncommitted_fps == null) self.recent_fp_insert(key.fp);
            unseen = hit_id == null;
            const dst_id = if (unseen) blk: {
                fresh.* += 1;
                break :blk try self.store_serial_packed_state(
                    sid,
                    lvl,
                    t_slots,
                    key.acc,
                    ai,
                    ordinal,
                );
            } else hit_id.?;
            if (self.record) _ = try self.append_edge_meta(sid, dst_id, ai);
        }
    }
    return self.check_serial_packed_preds(
        sid,
        lvl,
        s_slots,
        t_slots,
        changed_mask,
        ai,
        unseen,
        in_model,
    );
}

pub fn check_serial_packed_implied(
    self: *Checker,
    sid: u32,
    s_slots: []const packed_row.LeafId,
    t_slots: []const packed_row.LeafId,
    ai: i32,
    unseen: bool,
    in_model: bool,
) BfsError!?Failure {
    assert(self.packed_active);
    assert(self.env.implied_actions.items.len > 0);
    var actx = self.make_pred_pctx(s_slots, t_slots, null, &self.packed_op_cache);
    var which: usize = 0;
    const bad = self.first_false_packed_master(
        self.env.implied_actions.items,
        self.env.compiled.implied_actions,
        self.packed_code.imp_entries,
        &actx,
        null,
        std.math.maxInt(u64),
        &which,
    ) catch |err| {
        var f = try self.packed_eval_err(
            err,
            "Evaluating action property failed.\n",
            sid,
            t_slots,
            ai,
        );
        f.stored_extra = in_model and unseen;
        return f;
    };
    if (bad) |p| {
        return try self.packed_violation(
            .action_property,
            p,
            sid,
            t_slots,
            ai,
            unseen,
            in_model,
        );
    }
    return null;
}

fn mark_fail_sid_passed(self: *Checker, sid: u32) void {
    if (self.skip_step_hooks) return;
    self.fail_sid_passed_step = true;
    if (self.record and sid < self.edge_deg.items.len) {
        self.fail_sid_passed_edges = self.edge_deg.items[sid];
    }
}

pub fn check_serial_packed_preds(
    self: *Checker,
    sid: u32,
    lvl: u32,
    s_slots: []const packed_row.LeafId,
    t_slots: []const packed_row.LeafId,
    changed_mask: u64,
    ai: i32,
    unseen: bool,
    in_model: bool,
) BfsError!?Failure {
    assert(self.packed_active);
    assert(s_slots.len == t_slots.len);
    const env = self.env;
    if (unseen and env.invariants.items.len > 0) {
        self.sync_stats(lvl + 1);
        var ictx = self.make_pred_pctx(t_slots, null, null, &self.packed_op_cache);
        var which: usize = 0;
        const bad = self.first_false_packed_master(
            env.invariants.items,
            env.compiled.invariants,
            self.packed_code.inv_entries,
            &ictx,
            s_slots,
            changed_mask,
            &which,
        ) catch |err| {
            return try self.packed_inv_err(err, sid, lvl, s_slots, t_slots, ai, unseen, in_model);
        };
        if (bad) |p| {
            if (in_model) self.depth = @max(self.depth, lvl + 1);
            var f = try self.packed_violation(.invariant, p, sid, t_slots, ai, unseen, in_model);
            f.violated_inv_idx = @intCast(which);
            return f;
        }
    }
    if (env.implied_actions.items.len > 0) {
        self.sync_stats(lvl);
        if (try self.check_serial_packed_implied(sid, s_slots, t_slots, ai, unseen, in_model)) |f| {
            return f;
        }
    }
    mark_fail_sid_passed(self, sid);
    return null;
}

pub fn eval_pred_packed_master(
    self: *Checker,
    p: Pred,
    cp: ?general_ir.CompiledPred,
    packed_entry: u32,
    pctx: *general_ir.PackedExecCtx,
) value.Error!bool {
    var cur_buf: [packed_row.max_vars]ValueId = undefined;
    var nxt_buf: [packed_row.max_vars]ValueId = undefined;
    return SharedEval.eval_pred_packed_with(
        self,
        p,
        cp,
        packed_entry,
        pctx,
        &cur_buf,
        &nxt_buf,
    );
}

pub fn all_hold_packed_master(
    self: *Checker,
    preds: []const Pred,
    compiled: []const general_ir.CompiledPred,
    packed_entries: []const u32,
    pctx: *general_ir.PackedExecCtx,
    s_slots: ?[]const packed_row.LeafId,
    changed_mask: u64,
) value.Error!bool {
    return (try SharedEval.first_false_packed_idx(
        self,
        preds,
        compiled,
        packed_entries,
        &.{},
        pctx,
        s_slots,
        &self.leaf_range_cache,
        &self.leaf_pred_cache,
        changed_mask,
        packed_row.slot_mask_all,
    )) == null;
}

pub fn first_false_packed_master(
    self: *Checker,
    preds: []const Pred,
    compiled: []const general_ir.CompiledPred,
    packed_entries: []const u32,
    pctx: *general_ir.PackedExecCtx,
    s_slots: ?[]const packed_row.LeafId,
    changed_mask: u64,
    which: *usize,
) value.Error!?Pred {
    const k = (try SharedEval.first_false_packed_idx(
        self,
        preds,
        compiled,
        packed_entries,
        &.{},
        pctx,
        s_slots,
        &self.leaf_range_cache,
        &self.leaf_pred_cache,
        changed_mask,
        packed_row.slot_mask_all,
    )) orelse return null;
    which.* = k;
    return preds[k];
}

pub noinline fn materialize_extra_row(
    self: *Checker,
    t_slots: []const packed_row.LeafId,
) BfsError![]const ValueId {
    assert(self.packed_active);
    assert(t_slots.len == self.packed_schema.total_slots);
    try self.expand_row.resize(self.gpa, self.n);
    var tmp: [packed_row.max_vars]ValueId = undefined;
    const raw = materialize_row_buf(
        &self.packed_schema,
        &self.packed_leaves,
        null,
        &self.env.pool,
        t_slots,
        &tmp,
    ) catch return error.OutOfMemory;
    for (raw, 0..) |v, i| {
        self.expand_row.items[i] = self.env.pool.promote(v) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => unreachable,
        };
    }
    return self.expand_row.items;
}

pub noinline fn packed_eval_err(
    self: *Checker,
    err: value.Error,
    prefix: []const u8,
    sid: u32,
    t_slots: []const packed_row.LeafId,
    ai: i32,
) BfsError!Failure {
    assert(self.packed_active);
    assert(t_slots.len == self.packed_schema.total_slots);
    const t_row = try self.materialize_extra_row(t_slots);
    return self.spec_eval_failure(err, prefix, sid, t_row, ai);
}

pub noinline fn packed_inv_err(
    self: *Checker,
    err: value.Error,
    sid: u32,
    lvl: u32,
    s_slots: []const packed_row.LeafId,
    t_slots: []const packed_row.LeafId,
    ai: i32,
    was_stored: bool,
    in_model: bool,
) BfsError!Failure {
    assert(self.packed_active);
    assert(s_slots.len == t_slots.len);
    var s_buf: [packed_row.max_vars]ValueId = undefined;
    const s_row = materialize_row_buf(
        &self.packed_schema,
        &self.packed_leaves,
        null,
        &self.env.pool,
        s_slots,
        &s_buf,
    ) catch return error.OutOfMemory;
    const t_row = try self.materialize_extra_row(t_slots);
    var failing = self.env.invariants.items[0];
    for (self.env.invariants.items) |p| {
        _ = self.env.eval_pred(p, t_row, null) catch {
            failing = p;
            break;
        };
    }
    var f = try self.invariant_failure(
        err,
        failing,
        .{ .sid = sid, .lvl = lvl, .s = s_row, .t = t_row, .ai = ai },
        in_model,
    );
    if (!was_stored) f.queue_adjust = 0;
    f.stored_extra = in_model and was_stored;
    return f;
}

pub noinline fn packed_violation(
    self: *Checker,
    status: types.CheckStatus,
    p: Pred,
    sid: u32,
    t_slots: []const packed_row.LeafId,
    ai: i32,
    was_stored: bool,
    in_model: bool,
) BfsError!Failure {
    assert(self.packed_active);
    assert(t_slots.len == self.packed_schema.total_slots);
    const t_row = try self.materialize_extra_row(t_slots);
    const new_id: u32 = if (in_model and was_stored) self.count() - 1 else no_parent;
    var f = try self.violation_at(status, p, sid, new_id, t_row, ai, in_model and was_stored);
    f.stored_extra = in_model and was_stored;
    return f;
}

pub inline fn can_use_atomic_record(self: *const Checker) bool {
    assert(self.packed_active);
    assert(self.metadata_valid());
    return self.record and !self.packed_sym.active and
        !self.has_symmetry() and !self.opts.wants_exact_graph() and
        self.opts.capture_graph_max == 0 and self.trace_log == null and
        (self.hooks == null or self.hooks.?.on_step_fn == null);
}

pub fn setup_pool_batch(
    self: *Checker,
    pool: *GeneralWorkerPool,
    wcount: u32,
    batch_len: u32,
    batch_end: u32,
    level_end: u32,
    deadlock: bool,
    min_chunk: u32,
    max_chunk: u32,
    packed_mode: bool,
) BfsError!void {
    const target_chunks = wcount * 8;
    const per_chunk = (batch_len + target_chunks - 1) / target_chunks;
    const chunk_size: u32 = @intCast(@max(min_chunk, @min(max_chunk, per_chunk)));
    const num_chunks: u32 = (batch_len + chunk_size - 1) / chunk_size;
    try pool.chunks.resize(self.gpa, num_chunks);
    @memset(pool.chunks.items, .{});
    pool.checker = self;
    if (packed_mode) pool.packed_mode = true;
    pool.level_start = self.head;
    pool.level_end = batch_end;
    pool.full_level_end = level_end;
    pool.chunk_size = chunk_size;
    pool.num_chunks = num_chunks;
    pool.deadlock = deadlock;
    pool.next_chunk.store(0, .monotonic);
    pool.min_fail_parent.store(no_parent, .monotonic);
    pool.min_level_fail_parent.store(no_parent, .monotonic);
    pool.need_serial_flag.store(false, .monotonic);
    if (packed_mode) {
        pool.shape_mismatch_flag.store(false, .monotonic);
        pool.mismatch_var_lo.store(0, .monotonic);
        pool.mismatch_var_hi.store(0, .monotonic);
    }
    pool.oom_flag.store(false, .monotonic);
}

/// `EmitFn` of `Checker.expand_packed`: checks the pending batched successors, then `row`.
pub fn on_packed_succ(
    ctx_ptr: *anyopaque,
    row: []const ValueId,
    ai: u32,
) value.Error!eval_types.EmitAction {
    const sctx: *PackedStreamCtx = @ptrCast(@alignCast(ctx_ptr));
    assert(row.len == sctx.ck.n);
    assert(ai < sctx.ck.env.actions.items.len);
    const go_on = try stream_one_packed(sctx, row, ai);
    return if (go_on) .keep_going else .stop;
}

fn stream_one_packed(sctx: *PackedStreamCtx, row: []const ValueId, ai: u32) BfsError!bool {
    const ck = sctx.ck;
    assert(row.len == ck.n);
    assert(ck.packed_schema.total_slots <= packed_row.max_flat_slots);
    if (!try flush_packed_pending(sctx)) return false;
    var t_buf: [packed_row.max_flat_slots]packed_row.LeafId = undefined;
    const t_slots = t_buf[0..ck.packed_schema.total_slots];
    const pr = try SharedEval.pack_row_core(ck, ck, sctx.sid, row, t_slots, sctx.interner);
    if (!stream_pack_ok(sctx, pr)) return false;
    const ord = sctx.committed + sctx.emitted;
    ck.generated += 1;
    sctx.emitted += 1;
    return process_packed_succ(sctx, t_slots, @intCast(ai), ord);
}

/// Packs the interpreted action's batched rows so far, then checks `acts[committed..]`.
fn flush_packed_pending(sctx: *PackedStreamCtx) BfsError!bool {
    const ck = sctx.ck;
    const stride: usize = ck.packed_schema.total_slots;
    assert(ck.acts.items.len >= sctx.fb_acts_before);
    const pending = ck.acts.items.len - sctx.fb_acts_before;
    if (sctx.fb_packed < pending) {
        const pr = try SharedEval.pack_fb_rows_from_core(
            ck,
            ck,
            sctx.sid,
            sctx.fb_acts_before,
            sctx.fb_packed,
            sctx.interner,
        );
        if (!stream_pack_ok(sctx, pr)) return false;
        sctx.fb_packed = pending;
    }
    assert(ck.packed_rows.items.len == ck.acts.items.len * stride);
    while (sctx.committed < ck.acts.items.len) {
        const k = sctx.committed;
        sctx.committed += 1;
        const t_slots = ck.packed_rows.items[k * stride ..][0..stride];
        ck.generated += 1;
        const ai: i32 = @intCast(ck.acts.items[k]);
        if (!try process_packed_succ(sctx, t_slots, ai, k + sctx.emitted)) return false;
    }
    return true;
}

fn stream_pack_ok(sctx: *PackedStreamCtx, pr: MasterExpRes) bool {
    assert(sctx.fail == null);
    assert(!sctx.shape_mismatch);
    switch (pr) {
        .ok => return true,
        .shape_mismatch => sctx.shape_mismatch = true,
        .eval_err => |f| sctx.fail = f,
        .stream_fail, .defer_single => unreachable,
    }
    return false;
}

/// Checks one packed successor; false when the stream has to stop.
fn process_packed_succ(
    sctx: *PackedStreamCtx,
    t_slots: []const packed_row.LeafId,
    ai: i32,
    ord: u64,
) BfsError!bool {
    const ck = sctx.ck;
    assert(t_slots.len == ck.packed_schema.total_slots);
    assert(sctx.fail == null);
    const ordinal: u32 = @intCast(ord);
    const res = if (ck.dense_active)
        try gb_ck_packed_batch.process_serial_packed_dense_one(
            ck,
            sctx.sid,
            sctx.lvl,
            sctx.cur_slots,
            t_slots,
            ai,
            ordinal,
            &sctx.fresh,
        )
    else
        try ck.process_serial_packed_one(
            sctx.sid,
            sctx.lvl,
            sctx.cur_slots,
            t_slots,
            sctx.cur_acc,
            ai,
            ordinal,
            &sctx.fresh,
        );
    if (res) |f| {
        sctx.fail = f;
        return false;
    }
    if (ck.need_restart_unpacked) {
        sctx.shape_mismatch = true;
        return false;
    }
    return true;
}
