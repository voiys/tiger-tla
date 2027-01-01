//! Checker serial packed batch and dense-bitmap commits.
const std = @import("std");
const assert = std.debug.assert;
const eval_types = @import("eval_types.zig");
const general_ir = @import("general_ir.zig");
const packed_row = @import("packed_row.zig");
const value = @import("value.zig");
const ValueId = value.ValueId;

const gb_checker = @import("general_bfs_checker.zig");
const gb_shared_eval = @import("general_bfs_shared_eval.zig");
const gb_sym_util = @import("general_bfs_sym_util.zig");
const general_bfs = @import("general_bfs.zig");
const Checker = gb_checker.Checker;
const BfsError = general_bfs.BfsError;
const SharedEval = gb_shared_eval.SharedEval;
const PackedStreamCtx = SharedEval.PackedStreamCtx;
const Failure = gb_sym_util.Failure;

const FastPackedCand = Checker.FastPackedCand;
const MasterInternCtx = Checker.MasterInternCtx;
const intern_leaf_master_cb = Checker.intern_leaf_master_cb;
const MasterExpRes = Checker.MasterExpRes;
const BatchStepOut = Checker.BatchStepOut;

pub fn restart(self: *Checker, err: value.Error) BfsError!?Failure {
    assert(self.packed_active);
    if (err == error.OutOfMemory) return error.OutOfMemory;
    assert(self.packed_sym.active);
    self.need_restart_unpacked = true;
    return null;
}

pub fn commit_serial_packed_fast(
    self: *Checker,
    sid: u32,
    lvl: u32,
    cur_slots: []const packed_row.LeafId,
    cur_acc: value.Fp128,
    range: Checker.SuccRange,
    fresh: *u32,
) BfsError!?Failure {
    assert(self.packed_active);
    assert(!self.record);
    assert(!self.dense_active);
    assert(self.env.implied_actions.items.len == 0);
    const n_succ = self.acts.items.len;
    assert(range.first <= n_succ);
    if (!try self.sync_packed_batch_leaves(n_succ)) {
        self.need_restart_unpacked = true;
        return null;
    }
    try self.ensure_recent_fps();
    try self.ensure_fast_fps();
    const stride: usize = self.packed_schema.total_slots;
    const inv_mask = self.packed_inv_read_mask;
    var base: usize = range.first;
    while (base < n_succ) {
        const end = @min(n_succ, base + self.fast_cands.len);
        const n_cands = self.collect_fast_packed_cands(
            sid,
            cur_slots,
            cur_acc,
            base,
            end,
        ) catch |err|
            return restart(self, err);
        if (!self.fast_fps_active and n_cands >= 2) self.prefetch_fp_lanes(n_cands);
        for (self.fast_cands[0..n_cands]) |c| {
            if (try self.put_fast_or_fps(c.fp)) continue;
            fresh.* += 1;
            const t_slots = self.packed_rows.items[c.k * stride ..][0..stride];
            const ai: i32 = @intCast(self.acts.items[c.k]);
            _ = try self.store_serial_packed_state(
                sid,
                lvl,
                t_slots,
                c.acc,
                ai,
            );
            if ((c.changed_mask & inv_mask) != 0) {
                const ch = self.changes_for_pred(cur_slots, t_slots, c.changed_mask);
                if (try self.check_serial_packed_preds(
                    sid,
                    lvl,
                    cur_slots,
                    t_slots,
                    &ch,
                    ai,
                    true,
                    true,
                )) |f| {
                    self.generated += c.k - range.first + 1;
                    return f;
                }
            }
        }
        base = end;
    }
    self.generated += n_succ - range.first;
    return null;
}

pub inline fn can_fast_serial_batch(self: *const Checker, level_end: u32) bool {
    assert(self.head <= level_end);
    assert(self.metadata_valid());
    return self.packed_active and !self.dense_active and !self.record and
        self.live_obs == null and
        self.frontier != null and self.trace_log == null and
        self.opts.capture_graph_max == 0 and self.hooks == null and
        self.max_distinct_cap == 0 and self.opts.cancel_flag == null and
        self.env.constraints.items.len == 0 and self.env.action_constraints.items.len == 0 and
        self.env.implied_actions.items.len == 0 and level_end - self.head >= 2 and
        !self.has_streaming_subset;
}

pub fn collect_batch_packed_cands(
    self: *Checker,
    front_first: u32,
    n_states: usize,
    p_cur: *usize,
    base: usize,
    end: usize,
) value.Error!usize {
    assert(self.packed_active);
    assert(self.frontier != null);
    assert(base <= end);
    assert(end - base <= self.fast_cands.len);
    const stride: usize = self.packed_schema.total_slots;
    const curr_packed = self.frontier.?.curr_packed.items;
    const check_self = self.packed_sym.active and !self.packed_sym.flat_active;
    var n_cands: usize = 0;
    var p = p_cur.*;
    for (base..end) |k| {
        while (p + 1 < n_states and k >= self.batch_succ_end[p]) : (p += 1) {}
        const psid = self.batch_sids[p];
        const cur_slots = curr_packed[(psid - front_first) * stride ..][0..stride];
        const t_slots = self.packed_rows.items[k * stride ..][0..stride];
        if (check_self and std.mem.eql(packed_row.LeafId, cur_slots, t_slots)) continue;
        var changed_mask: u64 = 0;
        const key = try self.serial_packed_fp(
            psid,
            cur_slots,
            t_slots,
            self.batch_accs[p],
            &changed_mask,
        );
        if (self.recent_fp_hit(key.fp)) continue;
        self.prefetch_fp_table(key.fp);
        self.fast_cands[n_cands] = .{
            .k = k,
            .fp = key.fp,
            .acc = key.acc,
            .changed_mask = changed_mask,
            .parent_idx = @intCast(p),
        };
        n_cands += 1;
    }
    p_cur.* = p;
    return n_cands;
}

pub fn check_batch_cand_preds(
    self: *Checker,
    front_first: u32,
    lvl: u32,
    stride: usize,
    psid: u32,
    t_slots: []const packed_row.LeafId,
    c: FastPackedCand,
    ai: i32,
) BfsError!?Failure {
    assert(self.packed_active);
    assert(self.frontier != null);
    assert(t_slots.len == stride);
    const c_off = (psid - front_first) * stride;
    const cur_slots = self.frontier.?.curr_packed.items[c_off..][0..stride];
    const ch = self.changes_for_pred(cur_slots, t_slots, c.changed_mask);
    const f = (try self.check_serial_packed_preds(
        psid,
        lvl,
        cur_slots,
        t_slots,
        &ch,
        ai,
        true,
        true,
    )) orelse return null;
    const pi: usize = c.parent_idx;
    self.head += @intCast(pi + 1);
    for (0..pi + 1) |j| self.generated += self.batch_stutters[j];
    self.generated += c.k + 1;
    return f;
}

pub fn commit_batch_packed(
    self: *Checker,
    lvl: u32,
    front_first: u32,
    n_states: usize,
) BfsError!?Failure {
    assert(self.packed_active);
    assert(self.frontier != null);
    assert(n_states > 0);
    assert(n_states <= 16);
    const n_succ = self.acts.items.len;
    if (!try self.sync_packed_batch_leaves(n_succ)) {
        self.need_restart_unpacked = true;
        return null;
    }
    try self.ensure_recent_fps();
    try self.ensure_fast_fps();
    const stride: usize = self.packed_schema.total_slots;
    const inv_mask = self.packed_inv_read_mask;
    var p_cur: usize = 0;
    var base: usize = 0;
    while (base < n_succ) {
        const end = @min(n_succ, base + self.fast_cands.len);
        const n_cands = self.collect_batch_packed_cands(
            front_first,
            n_states,
            &p_cur,
            base,
            end,
        ) catch |err|
            return restart(self, err);
        if (!self.fast_fps_active and n_cands >= 2) self.prefetch_fp_lanes(n_cands);
        for (self.fast_cands[0..n_cands]) |c| {
            if (try self.put_fast_or_fps(c.fp)) continue;
            self.batch_fresh[c.parent_idx] += 1;
            const psid = self.batch_sids[c.parent_idx];
            const t_slots = self.packed_rows.items[c.k * stride ..][0..stride];
            const ai: i32 = @intCast(self.acts.items[c.k]);
            _ = try self.store_serial_packed_state(psid, lvl, t_slots, c.acc, ai);
            if ((c.changed_mask & inv_mask) != 0) {
                const f_opt = try self.check_batch_cand_preds(
                    front_first,
                    lvl,
                    stride,
                    psid,
                    t_slots,
                    c,
                    ai,
                );
                if (f_opt) |f| return f;
            }
        }
        base = end;
    }
    self.head += @intCast(n_states);
    for (0..n_states) |p| self.generated += self.batch_stutters[p];
    self.generated += n_succ;
    for (0..n_states) |p| try self.record_outdegree(self.batch_fresh[p]);
    return null;
}

pub fn init_batch_pctx(
    self: *Checker,
    cur_slots: []const packed_row.LeafId,
    interner: packed_row.LeafInterner,
) general_ir.PackedExecCtx {
    assert(self.packed_active);
    assert(cur_slots.len == self.packed_schema.total_slots);
    var pctx = self.make_pred_pctx(cur_slots, null, null, &self.packed_op_cache);
    pctx.interner = interner;
    pctx.out_packed_rows = &self.packed_rows;
    pctx.out_packed_gpa = self.gpa;
    return pctx;
}

pub inline fn expand_one_in_batch(
    self: *Checker,
    cm: *const general_ir.CompiledModel,
    n_acts: usize,
    p_entries: []const u32,
    sid: u32,
    cur_slots: []const packed_row.LeafId,
    interner: packed_row.LeafInterner,
    pctx: *general_ir.PackedExecCtx,
    bp_opt: ?*general_ir.VmExec.PackedActionBatch,
    stutters: *u32,
) BfsError!MasterExpRes {
    assert(self.packed_active);
    assert(cur_slots.len == self.packed_schema.total_slots);
    const bp = bp_opt orelse {
        return self.expand_actions_packed_master(sid, cur_slots, interner, stutters, null, true);
    };
    pctx.cur_slots = cur_slots;
    pctx.state_fp_len = 0;
    bp.orig_cur_slots = cur_slots;
    bp.vm.jit_ctx.cur_ptr = @intFromPtr(cur_slots.ptr);
    var active = self.packed_dispatch.compute_active_mask(cur_slots, n_acts);
    const ex: SharedEval.PackedExpCtx = .{
        .ck = self,
        .cm = cm,
        .sid = sid,
        .cur_slots = cur_slots,
        .interner = interner,
        .pctx = pctx,
        .stutter_out = stutters,
        .defer_stream = true,
    };
    return SharedEval.run_native_action_batch_core(self, ex, p_entries, bp, &active);
}

pub inline fn record_batch_slot(
    self: *Checker,
    idx: usize,
    sid: u32,
    s_start: u32,
    s_end: u32,
    stutters: u32,
) void {
    assert(idx < 16);
    assert(s_start <= s_end);
    assert(sid < self.total_distinct);
    self.batch_sids[idx] = sid;
    self.batch_accs[idx] = if (self.packed_sym.active) .zero else self.state_acc(sid);
    self.batch_succ_end[idx] = s_end;
    self.batch_fresh[idx] = 0;
    self.batch_stutters[idx] = stutters;
}

pub fn expand_batch_packed_loop(
    self: *Checker,
    front_first: u32,
    level_end: u32,
    deadlock: bool,
    interner: packed_row.LeafInterner,
    deferred_fail: *?Failure,
) BfsError!usize {
    assert(self.packed_active);
    assert(self.frontier != null);
    assert(self.head < level_end);
    const stride: usize = self.packed_schema.total_slots;
    const cm = &self.env.compiled;
    const n_acts = self.env.actions.items.len;
    const p_entries = self.packed_code.action_entries;
    const first_off = (self.head - front_first) * stride;
    var pctx = self.init_batch_pctx(
        self.frontier.?.curr_packed.items[first_off..][0..stride],
        interner,
    );
    const ok = self.can_fast_stutter();
    var batch_opt = self.vm.prepare_action_batch(cm, self.env, &pctx, self.n, &self.acts, ok);
    const fast_native = n_acts <= 64 and p_entries.len > 0 and batch_opt != null and
        general_ir.VmExec.batch_has_native_loop(&batch_opt.?);
    var n_states: usize = 0;
    var cur_sid = self.head;
    while (n_states < 16 and cur_sid < level_end and self.acts.items.len < 64) {
        const sid = cur_sid;
        const c_off = (sid - front_first) * stride;
        const cur_slots = self.frontier.?.curr_packed.items[c_off..][0..stride];
        const s_start: u32 = @intCast(self.acts.items.len);
        var stutters: u32 = 0;
        self.env.cdot_extra_generated = 0;
        const bp_opt = if (fast_native) &batch_opt.? else null;
        const exp_res = try self.expand_one_in_batch(
            cm,
            n_acts,
            p_entries,
            sid,
            cur_slots,
            interner,
            &pctx,
            bp_opt,
            &stutters,
        );
        const extra_gen: u32 = @intCast(self.env.cdot_extra_generated);
        self.env.cdot_extra_generated = 0;
        self.env.reset_scratch();
        const step = try self.handle_batch_step_res(
            exp_res,
            n_states,
            sid,
            s_start,
            stride,
            stutters,
            extra_gen,
            deadlock,
            deferred_fail,
        );
        if (!step.keep_going) return step.n_states;
        cur_sid += 1;
        n_states = step.n_states;
    }
    return n_states;
}

pub fn handle_batch_step_res(
    self: *Checker,
    exp_res: MasterExpRes,
    n_states: usize,
    sid: u32,
    s_start: u32,
    stride: usize,
    stutters: u32,
    extra_gen: u32,
    deadlock: bool,
    deferred_fail: *?Failure,
) BfsError!BatchStepOut {
    assert(self.packed_active);
    assert(stride > 0);
    switch (exp_res) {
        .ok, .eval_err => {},
        .stream_fail => unreachable,
        .shape_mismatch, .defer_single => {
            value.truncate_list(&self.acts, s_start);
            value.truncate_list(&self.packed_rows, @as(usize, s_start) * stride);
            // `defer_single`: the state is expanded again on the single-state path
            if (exp_res == .shape_mismatch) self.need_restart_unpacked = true;
            return .{ .n_states = n_states, .keep_going = false };
        },
    }
    const s_end: u32 = @intCast(self.acts.items.len);
    if (exp_res == .eval_err) {
        deferred_fail.* = exp_res.eval_err;
        if (s_end > s_start and !self.opts.continue_on_error) {
            self.record_batch_slot(n_states, sid, s_start, s_end, stutters + extra_gen);
            return .{ .n_states = n_states + 1, .keep_going = false };
        }
        value.truncate_list(&self.acts, s_start);
        value.truncate_list(&self.packed_rows, @as(usize, s_start) * stride);
        return .{ .n_states = n_states, .keep_going = false };
    }
    if ((s_end - s_start) + stutters == 0 and deadlock) {
        deferred_fail.* = .{
            .status = .deadlock,
            .message = try self.gpa.dupe(u8, "Deadlock reached."),
            .trace_to = sid,
        };
        return .{ .n_states = n_states, .keep_going = false };
    }
    self.record_batch_slot(n_states, sid, s_start, s_end, stutters + extra_gen);
    return .{ .n_states = n_states + 1, .keep_going = true };
}

pub fn step_serial_packed_batch(
    self: *Checker,
    lvl: u32,
    level_end: u32,
    deadlock: bool,
) BfsError!?Failure {
    assert(self.packed_active);
    assert(self.frontier != null);
    assert(self.head < level_end);
    const front_first = self.frontier.?.first;
    value.truncate_list(&self.packed_rows, 0);
    value.truncate_list(&self.acts, 0);
    if (!try self.sync_leaf_range_cache()) {
        self.need_restart_unpacked = true;
        return null;
    }
    var mctx: MasterInternCtx = .{ .ck = self };
    const interner: packed_row.LeafInterner = .{
        .ctx = @ptrCast(&mctx),
        .leaves = &self.packed_leaves,
        .intern_fn = intern_leaf_master_cb,
    };
    var deferred_fail: ?Failure = null;
    const n_states = try self.expand_batch_packed_loop(
        front_first,
        level_end,
        deadlock,
        interner,
        &deferred_fail,
    );
    errdefer if (deferred_fail) |df| if (df.message) |m| self.gpa.free(m);
    if (self.need_restart_unpacked) {
        if (deferred_fail) |df| if (df.message) |m| self.gpa.free(m);
        return null;
    }
    if (n_states > 0) {
        if (try self.commit_batch_packed(lvl, front_first, n_states)) |f| {
            if (deferred_fail) |df| if (df.message) |m| self.gpa.free(m);
            return f;
        }
        if (self.need_restart_unpacked) {
            if (deferred_fail) |df| if (df.message) |m| self.gpa.free(m);
            return null;
        }
    }
    if (deferred_fail) |df| {
        assert(df.trace_to < level_end);
        if (df.trace_to >= self.head) self.head = df.trace_to + 1;
        self.sync_stats(lvl);
        return df;
    }
    if (self.head == level_end) {
        self.env.reset_scratch();
        self.frontier.?.advance_packed(self.gpa, self.count());
        self.direct_sym.begin_level();
    }
    self.sync_stats(lvl);
    return self.maybe_periodic_live();
}

pub inline fn changes_for_pred(
    self: *const Checker,
    s_slots: []const packed_row.LeafId,
    t_slots: []const packed_row.LeafId,
    cm: u64,
) Checker.PackedChanges {
    assert(s_slots.len == t_slots.len);
    assert(self.packed_active);
    if (!self.packed_code.has_narrow_clause_slots) {
        return .{ .cm = cm, .dmask = packed_row.slot_mask_all };
    }
    return self.changed_masks_fast(s_slots, t_slots);
}

pub inline fn changed_masks_fast(
    self: *const Checker,
    s_slots: []const packed_row.LeafId,
    t_slots: []const packed_row.LeafId,
) Checker.PackedChanges {
    assert(s_slots.len == t_slots.len);
    assert(s_slots.len == self.packed_schema.total_slots);
    assert(self.packed_active);
    const sv = &self.packed_schema.slot_var_idx;
    if (!self.packed_code.has_narrow_clause_slots) {
        var cm: u64 = 0;
        for (s_slots, t_slots, 0..) |a, b, si| {
            if (a != b) cm |= @as(u64, 1) << @intCast(sv[si]);
        }
        return .{ .cm = cm, .dmask = packed_row.slot_mask_all };
    }
    var changes: Checker.PackedChanges = .{ .cm = 0, .dmask = packed_row.slot_mask_empty };
    for (s_slots, t_slots, 0..) |a, b, si| {
        if (a == b) continue;
        changes.cm |= @as(u64, 1) << @intCast(sv[si]);
        packed_row.slot_mask_set(&changes.dmask, si);
    }
    return changes;
}

pub fn collect_dense_cands(self: *Checker, base: usize, end: usize) usize {
    assert(self.packed_active);
    assert(self.dense_active);
    assert(base <= end);
    assert(end - base <= self.dense_cands.len);
    const stride: usize = self.packed_schema.total_slots;
    var n_cands: usize = 0;
    for (base..end) |k| {
        const t_slots = self.packed_rows.items[k * stride ..][0..stride];
        const idx = self.encode_dense_state(t_slots) orelse std.math.maxInt(u32);
        if (idx != std.math.maxInt(u32)) {
            @prefetch(&self.dense_bits[idx >> 6], .{ .rw = .write, .locality = 1 });
        }
        self.dense_cands[n_cands] = .{ .k = k, .idx = idx };
        n_cands += 1;
    }
    return n_cands;
}

pub fn check_dense_cand_preds(
    self: *Checker,
    sid: u32,
    lvl: u32,
    cur_slots: []const packed_row.LeafId,
    t_slots: []const packed_row.LeafId,
    ai: i32,
    k: usize,
    force: bool,
) BfsError!?Failure {
    assert(self.packed_active);
    assert(self.dense_active);
    assert(cur_slots.len == t_slots.len);
    const changes = self.changed_masks_fast(cur_slots, t_slots);
    if (!force and (changes.cm & self.packed_inv_read_mask) == 0) return null;
    const res = try self.check_serial_packed_preds(
        sid,
        lvl,
        cur_slots,
        t_slots,
        &changes,
        ai,
        !force,
        true,
    );
    if (res) |f| {
        self.generated += k + 1;
        return f;
    }
    return null;
}

pub fn commit_serial_packed_dense(
    self: *Checker,
    sid: u32,
    lvl: u32,
    cur_slots: []const packed_row.LeafId,
    range: Checker.SuccRange,
    fresh: *u32,
) BfsError!?Failure {
    assert(self.packed_active);
    assert(self.dense_active);
    assert(self.env.implied_actions.items.len == 0);
    const n_succ = self.acts.items.len;
    assert(range.first <= n_succ);
    if (!try self.sync_packed_batch_leaves(n_succ)) {
        self.need_restart_unpacked = true;
        return null;
    }
    const stride: usize = self.packed_schema.total_slots;
    var base: usize = range.first;
    while (base < n_succ) {
        const end = @min(n_succ, base + self.dense_cands.len);
        const n_cands = self.collect_dense_cands(base, end);
        for (self.dense_cands[0..n_cands]) |c| {
            const t_slots = self.packed_rows.items[c.k * stride ..][0..stride];
            const ai: i32 = @intCast(self.acts.items[c.k]);
            if (c.idx == std.math.maxInt(u32)) {
                if (try self.check_dense_cand_preds(
                    sid,
                    lvl,
                    cur_slots,
                    t_slots,
                    ai,
                    c.k - range.first,
                    true,
                )) |f| return f;
                self.need_restart_unpacked = true;
                return null;
            }
            const w = &self.dense_bits[c.idx >> 6];
            const bit = @as(u64, 1) << @intCast(c.idx & 63);
            if ((w.* & bit) != 0) continue;
            w.* |= bit;
            fresh.* += 1;
            _ = try self.store_serial_packed_state(sid, lvl, t_slots, .zero, ai);
            if (try self.check_dense_cand_preds(
                sid,
                lvl,
                cur_slots,
                t_slots,
                ai,
                c.k - range.first,
                false,
            )) |f| return f;
        }
        base = end;
    }
    self.generated += n_succ - range.first;
    return null;
}

/// One streamed successor on the dense-bitmap path (`commit_serial_packed_dense` for a
/// single row whose `generated` the caller already counted).
pub fn process_serial_packed_dense_one(
    self: *Checker,
    sid: u32,
    lvl: u32,
    cur_slots: []const packed_row.LeafId,
    t_slots: []const packed_row.LeafId,
    ai: i32,
    fresh: *u32,
) BfsError!?Failure {
    assert(self.dense_active);
    assert(cur_slots.len == t_slots.len);
    if (!try self.sync_packed_one_leaves(t_slots)) {
        self.need_restart_unpacked = true;
        return null;
    }
    const changes = self.changed_masks_fast(cur_slots, t_slots);
    const idx = self.encode_dense_state(t_slots) orelse {
        const bad = try self.check_serial_packed_preds(
            sid,
            lvl,
            cur_slots,
            t_slots,
            &changes,
            ai,
            false,
            true,
        );
        if (bad) |f| return f;
        self.need_restart_unpacked = true;
        return null;
    };
    const w = &self.dense_bits[idx >> 6];
    const bit = @as(u64, 1) << @intCast(idx & 63);
    if ((w.* & bit) != 0) return null;
    w.* |= bit;
    fresh.* += 1;
    _ = try self.store_serial_packed_state(sid, lvl, t_slots, .zero, ai);
    if ((changes.cm & self.packed_inv_read_mask) == 0) return null;
    return self.check_serial_packed_preds(sid, lvl, cur_slots, t_slots, &changes, ai, true, true);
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
        try process_serial_packed_dense_one(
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
