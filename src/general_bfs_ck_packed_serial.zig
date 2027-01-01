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
const gb_imp_eval = @import("general_bfs_imp_eval.zig");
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
    if (!self.record and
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
    return gb_imp_eval.run_serial_packed_loop(
        self,
        sid,
        lvl,
        cur_slots,
        cur_acc,
        range,
        pending_buffer(self),
        &fresh,
        process_serial_packed_one_with,
    );
}

pub fn check_serial_packed_constraints(
    self: *Checker,
    sid: u32,
    s_slots: []const packed_row.LeafId,
    t_slots: []const packed_row.LeafId,
    changes: *const Checker.PackedChanges,
    ai: i32,
    in_model: *bool,
) BfsError!?Failure {
    var ran_vm = false;
    return gb_imp_eval.check_serial_packed_constraints_with(
        self,
        sid,
        s_slots,
        t_slots,
        changes,
        ai,
        pending_buffer(self),
        in_model,
        null,
        &ran_vm,
    );
}

pub fn store_serial_packed_state(
    self: *Checker,
    sid: u32,
    lvl: u32,
    t_slots: []const packed_row.LeafId,
    acc: value.Fp128,
    ai: i32,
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
        self.step.appendAssumeCapacity(Checker.packed_trace_tag(t_slots));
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
) value.Error!PackedFpKey {
    assert(self.packed_active);
    assert(s_slots.len == t_slots.len);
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
    if (self.fast_fps_active) {
        return if (try self.fast_fps.put(self.gpa, fp)) 0 else null;
    }
    return try self.fps.put(self.gpa, fp, self.total_distinct);
}

fn pending_buffer(self: *const Checker) ?*const packed_row.WorkerLeafBuf {
    if (self.pending_leaves.ephem_fps.items.len == 0) return null;
    assert(self.packed_sym.active);
    assert(!self.dense_active);
    return &self.pending_leaves;
}

fn promote_pending(self: *Checker, slots: []packed_row.LeafId) BfsError!bool {
    assert(self.packed_sym.active);
    assert(slots.len == self.packed_schema.total_slots);
    const buf = &self.pending_leaves;
    for (slots, 0..) |*lid, si| {
        if (self.packed_schema.slot_is_raw[si] or !packed_row.is_ephem_leaf(lid.*)) continue;
        const i = lid.* & packed_row.leaf_idx_mask;
        const mapped = &buf.ephem_promoted.items[i];
        if (mapped.* == packed_row.leaf_none) {
            mapped.* = self.packed_leaves.intern_master(
                self.gpa,
                &self.env.pool,
                buf.ephem_live_vals.items[i],
            ) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return false,
            };
        }
        lid.* = mapped.*;
    }
    return true;
}

pub fn process_serial_packed_one(
    self: *Checker,
    sid: u32,
    lvl: u32,
    s_slots: []const packed_row.LeafId,
    candidate: []const packed_row.LeafId,
    cur_acc: value.Fp128,
    ai: i32,
    fresh: *u32,
) BfsError!?Failure {
    return process_serial_packed_one_with(
        self,
        sid,
        lvl,
        s_slots,
        candidate,
        cur_acc,
        ai,
        fresh,
        null,
    );
}

const SerialConOutcome = union(enum) {
    admitted: []const packed_row.LeafId,
    done: ?Failure,
};

fn check_serial_constraints_and_promote(
    self: *Checker,
    sid: u32,
    lvl: u32,
    s_slots: []const packed_row.LeafId,
    candidate: []const packed_row.LeafId,
    promoted: *[packed_row.max_flat_slots]packed_row.LeafId,
    ai: i32,
    changed_mask: *u64,
    imp_batch: ?*gb_imp_eval.PreparedImpBatch,
) BfsError!SerialConOutcome {
    assert(self.packed_active);
    assert(s_slots.len == candidate.len);
    const changes = self.changed_masks_fast(s_slots, candidate);
    changed_mask.* = changes.cm;
    var in_model = true;
    var ran_vm = false;
    if (try gb_imp_eval.check_serial_packed_constraints_with(
        self,
        sid,
        s_slots,
        candidate,
        &changes,
        ai,
        pending_buffer(self),
        &in_model,
        imp_batch,
        &ran_vm,
    )) |f| return .{ .done = f };
    if (imp_batch) |b| if (ran_vm) b.note_other_vm_call();
    if (!in_model) {
        return .{ .done = try check_serial_packed_preds_with(
            self,
            sid,
            lvl,
            s_slots,
            candidate,
            &changes,
            ai,
            true,
            false,
            imp_batch,
        ) };
    }
    if (pending_buffer(self) != null) {
        const slots = promoted[0..candidate.len];
        @memcpy(slots, candidate);
        if (!try promote_pending(self, slots)) {
            self.need_restart_unpacked = true;
            return .{ .done = null };
        }
        return .{ .admitted = slots };
    }
    return .{ .admitted = candidate };
}

fn process_serial_packed_one_with(
    self: *Checker,
    sid: u32,
    lvl: u32,
    s_slots: []const packed_row.LeafId,
    candidate: []const packed_row.LeafId,
    cur_acc: value.Fp128,
    ai: i32,
    fresh: *u32,
    imp_batch: ?*gb_imp_eval.PreparedImpBatch,
) BfsError!?Failure {
    assert(self.packed_active);
    assert(s_slots.len == candidate.len);
    if (self.evidence) |e| {
        e.observe_packed(self, &self.env.pool, pending_buffer(self), sid, s_slots, candidate);
    }
    var promoted: [packed_row.max_flat_slots]packed_row.LeafId = undefined;
    var t_slots = candidate;
    var changed_mask: u64 = 0;
    if (self.env.constraints.items.len != 0 or self.env.action_constraints.items.len != 0) {
        switch (try check_serial_constraints_and_promote(
            self,
            sid,
            lvl,
            s_slots,
            candidate,
            &promoted,
            ai,
            &changed_mask,
            imp_batch,
        )) {
            .admitted => |slots| t_slots = slots,
            .done => |opt_f| return opt_f,
        }
    }
    if (!try self.sync_packed_one_leaves(t_slots)) {
        self.need_restart_unpacked = true;
        return null;
    }
    const key = self.serial_packed_fp(sid, s_slots, t_slots, cur_acc, &changed_mask) catch |err|
        return @import("general_bfs_ck_packed_batch.zig").restart(self, err);
    const unseen = try admit_successor(self, key, sid, lvl, t_slots, ai, fresh);
    const changes = if (unseen)
        self.changes_for_pred(s_slots, t_slots, changed_mask)
    else
        Checker.PackedChanges{ .cm = changed_mask, .dmask = packed_row.slot_mask_all };
    return check_serial_packed_preds_with(
        self,
        sid,
        lvl,
        s_slots,
        t_slots,
        &changes,
        ai,
        unseen,
        true,
        imp_batch,
    );
}

fn admit_successor(
    self: *Checker,
    key: PackedFpKey,
    sid: u32,
    lvl: u32,
    t_slots: []const packed_row.LeafId,
    ai: i32,
    fresh: *u32,
) BfsError!bool {
    assert(self.packed_active);
    assert(t_slots.len == self.packed_schema.total_slots);
    const recent = !self.record;
    if (!self.record) try self.ensure_recent_fps();
    if (recent and self.recent_fp_hit(key.fp)) return false;
    const hit_id = try put_serial_packed_fp(self, key.fp);
    if (recent) self.recent_fp_insert(key.fp);
    const dst_id = hit_id orelse blk: {
        fresh.* += 1;
        break :blk try self.store_serial_packed_state(sid, lvl, t_slots, key.acc, ai);
    };
    if (self.record) _ = try self.append_edge_meta(sid, dst_id, ai);
    return hit_id == null;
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
    const all_cm = std.math.maxInt(u64);
    return gb_imp_eval.check_serial_packed_implied_with(
        self,
        sid,
        s_slots,
        t_slots,
        all_cm,
        ai,
        unseen,
        in_model,
        pending_buffer(self),
        null,
    );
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
    changes: *const Checker.PackedChanges,
    ai: i32,
    unseen: bool,
    in_model: bool,
) BfsError!?Failure {
    return check_serial_packed_preds_with(
        self,
        sid,
        lvl,
        s_slots,
        t_slots,
        changes,
        ai,
        unseen,
        in_model,
        null,
    );
}

fn check_serial_invariants_with(
    self: *Checker,
    sid: u32,
    lvl: u32,
    s_slots: []const packed_row.LeafId,
    t_slots: []const packed_row.LeafId,
    changes: *const Checker.PackedChanges,
    ai: i32,
    unseen: bool,
    in_model: bool,
    imp_batch: ?*gb_imp_eval.PreparedImpBatch,
) BfsError!?Failure {
    assert(self.packed_active);
    assert(self.env.invariants.items.len > 0);
    const env = self.env;
    self.sync_stats(lvl + 1);
    var ictx = self.make_pred_pctx(t_slots, null, pending_buffer(self), &self.packed_op_cache);
    ictx.parent_invariant_verified = !self.opts.continue_on_error;
    if (env.compiled.histories.len != 0) self.history.begin(sid);
    var which: usize = 0;
    const s_opt = if (ictx.parent_invariant_verified) s_slots else null;
    const ch = if (ictx.parent_invariant_verified) changes else &Checker.PackedChanges.all;
    const bad = (if (self.has_action_preserves) blk: {
        @branchHint(.unlikely);
        break :blk first_false_packed_master_preserve(
            self,
            env.invariants.items,
            env.compiled.invariants,
            self.packed_code.inv_entries,
            &ictx,
            s_opt,
            ch,
            @import("general_bfs_smt_preserve.zig").mask(
                self,
                ai,
                ictx.parent_invariant_verified,
            ),
            &which,
        );
    } else self.first_false_packed_master(
        env.invariants.items,
        env.compiled.invariants,
        self.packed_code.inv_entries,
        &ictx,
        s_opt,
        ch,
        &which,
    )) catch |err| {
        return try self.packed_inv_err(err, sid, lvl, s_slots, t_slots, ai, unseen, in_model);
    };
    if (imp_batch) |b| b.note_other_vm_call();
    if (bad) |p| {
        if (in_model) self.depth = @max(self.depth, lvl + 1);
        var f = try self.packed_violation(.invariant, p, sid, t_slots, ai, unseen, in_model);
        f.violated_inv_idx = @intCast(which);
        return f;
    }
    return null;
}

pub fn check_serial_packed_preds_with(
    self: *Checker,
    sid: u32,
    lvl: u32,
    s_slots: []const packed_row.LeafId,
    t_slots: []const packed_row.LeafId,
    changes: *const Checker.PackedChanges,
    ai: i32,
    unseen: bool,
    in_model: bool,
    imp_batch: ?*gb_imp_eval.PreparedImpBatch,
) BfsError!?Failure {
    assert(self.packed_active);
    assert(s_slots.len == t_slots.len);
    const env = self.env;
    if (unseen and env.invariants.items.len > 0) {
        if (try check_serial_invariants_with(
            self,
            sid,
            lvl,
            s_slots,
            t_slots,
            changes,
            ai,
            unseen,
            in_model,
            imp_batch,
        )) |f| return f;
    }
    if (env.implied_actions.items.len > 0) {
        if (imp_batch == null) self.sync_stats(lvl);
        if (try gb_imp_eval.check_serial_packed_implied_with(
            self,
            sid,
            s_slots,
            t_slots,
            changes.cm,
            ai,
            unseen,
            in_model,
            pending_buffer(self),
            imp_batch,
        )) |f| return f;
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
    changes: *const Checker.PackedChanges,
) value.Error!bool {
    assert(self.packed_active);
    assert(pctx.schema.active);
    if (s_slots != null and self.packed_code.has_narrow_clause_slots) {
        return (try SharedEval.first_false_packed_idx(
            self,
            preds,
            compiled,
            packed_entries,
            self.packed_code.con_slot_masks,
            pctx,
            s_slots,
            &self.leaf_range_cache,
            &self.leaf_pred_cache,
            changes.cm,
            changes.dmask,
            false,
            0,
        )) == null;
    }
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
        changes.cm,
        packed_row.slot_mask_all,
        false,
        0,
    )) == null;
}

pub fn first_false_packed_master(
    self: *Checker,
    preds: []const Pred,
    compiled: []const general_ir.CompiledPred,
    packed_entries: []const u32,
    pctx: *general_ir.PackedExecCtx,
    s_slots: ?[]const packed_row.LeafId,
    changes: *const Checker.PackedChanges,
    which: *usize,
) value.Error!?Pred {
    assert(self.packed_active);
    assert(pctx.schema.active);
    const k = (if (s_slots != null and self.packed_code.has_narrow_clause_slots)
        try SharedEval.first_false_packed_idx(
            self,
            preds,
            compiled,
            packed_entries,
            self.packed_code.inv_slot_masks,
            pctx,
            s_slots,
            &self.leaf_range_cache,
            &self.leaf_pred_cache,
            changes.cm,
            changes.dmask,
            false,
            0,
        )
    else
        try SharedEval.first_false_packed_idx(
            self,
            preds,
            compiled,
            packed_entries,
            &.{},
            pctx,
            s_slots,
            &self.leaf_range_cache,
            &self.leaf_pred_cache,
            changes.cm,
            packed_row.slot_mask_all,
            false,
            0,
        )) orelse return null;
    which.* = k;
    return preds[k];
}

noinline fn first_false_packed_master_preserve(
    self: *Checker,
    preds: []const Pred,
    compiled: []const general_ir.CompiledPred,
    packed_entries: []const u32,
    pctx: *general_ir.PackedExecCtx,
    s_slots: ?[]const packed_row.LeafId,
    changes: *const Checker.PackedChanges,
    preserve_mask: u64,
    which: *usize,
) value.Error!?Pred {
    assert(self.packed_active);
    assert(pctx.schema.active);
    const k = (if (s_slots != null and self.packed_code.has_narrow_clause_slots)
        try SharedEval.first_false_packed_idx(
            self,
            preds,
            compiled,
            packed_entries,
            self.packed_code.inv_slot_masks,
            pctx,
            s_slots,
            &self.leaf_range_cache,
            &self.leaf_pred_cache,
            changes.cm,
            changes.dmask,
            true,
            preserve_mask,
        )
    else
        try SharedEval.first_false_packed_idx(
            self,
            preds,
            compiled,
            packed_entries,
            &.{},
            pctx,
            s_slots,
            &self.leaf_range_cache,
            &self.leaf_pred_cache,
            changes.cm,
            packed_row.slot_mask_all,
            true,
            preserve_mask,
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
        pending_buffer(self),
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
    // The evaluator may rewind the streamed row as soon as the callback returns.
    defer ck.pending_leaves.clear_ephem();
    var t_buf: [packed_row.max_flat_slots]packed_row.LeafId = undefined;
    const t_slots = t_buf[0..ck.packed_schema.total_slots];
    const pr = try SharedEval.pack_row_core(ck, ck, sctx.sid, row, t_slots, sctx.interner);
    if (!stream_pack_ok(sctx, pr)) return false;
    ck.generated += 1;
    sctx.emitted += 1;
    return process_packed_succ(sctx, t_slots, @intCast(ai));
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
        if (!try process_packed_succ(sctx, t_slots, ai)) return false;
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
) BfsError!bool {
    const ck = sctx.ck;
    assert(t_slots.len == ck.packed_schema.total_slots);
    assert(sctx.fail == null);
    const res = if (ck.dense_active)
        try gb_ck_packed_batch.process_serial_packed_dense_one(
            ck,
            sctx.sid,
            sctx.lvl,
            sctx.cur_slots,
            t_slots,
            ai,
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
