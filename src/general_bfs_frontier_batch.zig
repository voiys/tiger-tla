//! Serial narrow-frontier packed batch expansion and commit.
//!
//! Decodes each batch parent (up to 16) once into reusable heap-backed scratch shared across
//! expansion, candidate FP (`slot_fp_delta` with `dirty_mask` propagation), sliding-window FP
//! prefetch, and guarded invariant checks, while storing next-level rows in `NarrowPackedLevel`.
const build_options = @import("build_options");
const std = @import("std");
const assert = std.debug.assert;
const fast_fpset_mod = @import("general_bfs_fast_fpset.zig");
const frontier_packed = @import("general_bfs_frontier_packed.zig");
const gb_checker = @import("general_bfs_checker.zig");
const gb_sym_util = @import("general_bfs_sym_util.zig");
const general_bfs = @import("general_bfs.zig");
const general_ir = @import("general_ir.zig");
const packed_row = @import("packed_row.zig");
const plan = @import("plan.zig");
const value = @import("value.zig");

const Checker = gb_checker.Checker;
const BfsError = general_bfs.BfsError;
const Failure = gb_sym_util.Failure;
const LeafId = packed_row.LeafId;

const max_parents: usize = frontier_packed.max_batch_parents;
const cand_cap: usize = frontier_packed.narrow_cand_cap;
const NarrowCand = frontier_packed.NarrowCand;
const prefetch_dist: usize = 16;
const narrow_min_level_slots: u64 = 131_072;

pub inline fn can_narrow_serial_batch(self: *const Checker, level_end: u32) bool {
    assert(self.head <= level_end);
    assert(self.metadata_valid());
    if (!self.packed_active or self.dense_active or self.record) return false;
    if (self.packed_schema.has_raw_slots or self.packed_sym.active) return false;
    if (self.packed_leaves.sharded_active()) return false;
    if (self.live_obs != null or self.trace_log != null) return false;
    if (self.opts.capture_graph_max != 0 or self.hooks != null) return false;
    if (self.opts.checkpoint_mins != 0 or self.opts.checkpoint_levels != 0) return false;
    if (self.max_distinct_cap != 0 or self.opts.cancel_flag != null) return false;
    if (self.env.constraints.items.len != 0 or self.env.action_constraints.items.len != 0) {
        return false;
    }
    if (self.env.implied_actions.items.len != 0 or self.has_streaming_subset) return false;
    if (self.frontier == null) return false;
    return level_end > self.head;
}

inline fn use_narrow_next(self: *const Checker, level_end: u32) bool {
    assert(self.frontier != null);
    assert(self.head <= level_end);
    const front = &self.frontier.?;
    if (front.next_narrow.is_active()) return true;
    if (front.next_packed.items.len != 0) return false;
    if (self.packed_leaves.val_ids.items.len > 65_536) return false;
    if (front.curr_narrow.is_active()) return true;
    const lvl_slots = @as(u64, level_end - front.first) * self.packed_schema.total_slots;
    return lvl_slots >= narrow_min_level_slots;
}

inline fn parent_slots_for(
    self: *const Checker,
    front_first: u32,
    curr_narrow: bool,
    batch_parents: []const LeafId,
    stride: usize,
    idx: usize,
) []const LeafId {
    assert(idx < max_parents);
    assert(self.frontier != null);
    if (curr_narrow) {
        assert((idx + 1) * stride <= batch_parents.len);
        return batch_parents[idx * stride ..][0..stride];
    }
    const psid = self.batch_sids[idx];
    assert(psid >= front_first);
    return self.frontier.?.curr_packed.items[(psid - front_first) * stride ..][0..stride];
}

inline fn decode_one_parent(
    self: *Checker,
    front_first: u32,
    sid: u32,
    slot_idx: usize,
    stride: usize,
) []const LeafId {
    assert(self.frontier != null);
    assert(sid >= front_first);
    const front = &self.frontier.?;
    if (front.curr_narrow.is_active()) {
        const dst = front.batch_parents[slot_idx * stride ..][0..stride];
        front.curr_narrow.decode_row_into(sid - front_first, dst);
        return dst;
    }
    return front.curr_packed.items[(sid - front_first) * stride ..][0..stride];
}

inline fn should_break_for_jit(self: *const Checker) bool {
    assert(self.packed_active);
    assert(self.metadata_valid());
    if (comptime !build_options.enable_jit) return false;
    return !self.active_jit_tried() and
        self.vm.interp_steps >= plan.GeneralThresholds.jit_step_thresh;
}

fn expand_narrow_batch(
    self: *Checker,
    front_first: u32,
    level_end: u32,
    deadlock: bool,
    interner: packed_row.LeafInterner,
    deferred_fail: *?Failure,
) BfsError!usize {
    assert(self.packed_active);
    assert(self.head < level_end);
    const stride: usize = self.packed_schema.total_slots;
    const cm = &self.env.compiled;
    const n_acts = self.env.actions.items.len;
    const p_entries = self.packed_code.action_entries;
    const first_cur = decode_one_parent(self, front_first, self.head, 0, stride);
    var pctx = self.init_batch_pctx(first_cur, interner);
    var batch_opt = self.vm.prepare_action_batch(
        cm,
        self.env,
        &pctx,
        self.n,
        &self.acts,
        self.can_fast_stutter(),
    );
    const fast_native = n_acts <= 64 and p_entries.len > 0 and batch_opt != null and
        general_ir.VmExec.batch_has_native_loop(&batch_opt.?);
    const bp_opt = if (fast_native) &batch_opt.? else null;
    var n_states: usize = 0;
    var cur_sid = self.head;
    while (n_states < max_parents and cur_sid < level_end and self.acts.items.len < cand_cap) {
        const cur_slots = if (n_states == 0)
            first_cur
        else
            decode_one_parent(self, front_first, cur_sid, n_states, stride);
        const s_start: u32 = @intCast(self.acts.items.len);
        var stutters: u32 = 0;
        self.env.cdot_extra_generated = 0;
        const exp_res = try self.expand_one_in_batch(
            cm,
            n_acts,
            p_entries,
            cur_sid,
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
            cur_sid,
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
        if (should_break_for_jit(self)) break;
    }
    return n_states;
}

fn collect_narrow_cands(
    self: *const Checker,
    front_first: u32,
    curr_narrow: bool,
    batch_parents: []const LeafId,
    n_states: usize,
    p_cur: *usize,
    base: usize,
    end: usize,
    out: []NarrowCand,
) usize {
    assert(self.packed_active);
    assert(end >= base);
    assert(end - base <= out.len);
    const stride: usize = self.packed_schema.total_slots;
    var n_cands: usize = 0;
    var p = p_cur.*;
    for (base..end) |k| {
        while (p + 1 < n_states and k >= self.batch_succ_end[p]) : (p += 1) {}
        const cur_slots = parent_slots_for(
            self,
            front_first,
            curr_narrow,
            batch_parents,
            stride,
            p,
        );
        const t_slots = self.packed_rows.items[k * stride ..][0..stride];
        const sf = packed_row.slot_fp_delta_plain(
            &self.packed_schema,
            &self.packed_leaves,
            cur_slots,
            t_slots,
            self.batch_accs[p],
        );
        const fp = fast_fpset_mod.mix128(sf.acc);
        if (self.recent_fp_hit(fp)) continue;
        if (n_cands < prefetch_dist) self.prefetch_fp_table(fp);
        out[n_cands] = .{
            .fp = fp,
            .acc = sf.acc,
            .changed_mask = sf.changed_mask,
            .dirty_lo = sf.dirty_mask[0],
            .k = @intCast(k),
            .parent_idx = @intCast(p),
        };
        n_cands += 1;
    }
    p_cur.* = p;
    return n_cands;
}

inline fn store_batch_state(
    self: *Checker,
    sid: u32,
    lvl: u32,
    t_slots: []const LeafId,
    acc: value.Fp128,
    narrow_next: bool,
) BfsError!void {
    assert(self.packed_active);
    assert(self.frontier != null);
    const front = &self.frontier.?;
    try front.next_accs.ensureUnusedCapacity(self.gpa, 1);
    try self.parent.ensureUnusedCapacity(self.gpa, 1);
    try self.step.ensureUnusedCapacity(self.gpa, 1);
    if (narrow_next) {
        try front.next_narrow.append_row_bounded(
            self.gpa,
            t_slots,
            self.packed_leaves.val_ids.items.len,
        );
    } else {
        try front.next_packed.appendSlice(self.gpa, t_slots);
    }
    front.next_accs.appendAssumeCapacity(acc);
    self.parent.appendAssumeCapacity(sid);
    self.step.appendAssumeCapacity(Checker.packed_trace_tag(t_slots));
    self.total_distinct += 1;
    self.depth = @max(self.depth, lvl + 1);
}

fn drain_narrow_cands(
    self: *Checker,
    lvl: u32,
    front_first: u32,
    curr_narrow: bool,
    narrow_next: bool,
    batch_parents: []const LeafId,
    cands: []const NarrowCand,
) BfsError!?Failure {
    assert(self.packed_active);
    assert(cands.len <= cand_cap);
    const stride: usize = self.packed_schema.total_slots;
    const inv_mask = self.packed_inv_read_mask;
    const n_invs = self.env.invariants.items.len;
    const guard_ok = !self.opts.continue_on_error;
    for (cands, 0..) |c, ci| {
        if (ci + prefetch_dist < cands.len) {
            self.prefetch_fp_table(cands[ci + prefetch_dist].fp);
        }
        if (try self.put_fast_or_fps(c.fp)) continue;
        self.batch_fresh[c.parent_idx] += 1;
        const psid = self.batch_sids[c.parent_idx];
        const t_slots = self.packed_rows.items[@as(usize, c.k) * stride ..][0..stride];
        const ai: i32 = @intCast(self.acts.items[c.k]);
        try store_batch_state(self, psid, lvl, t_slots, c.acc, narrow_next);
        const need_inv = if (guard_ok)
            self.leaf_pred_cache.any_inv_may_fail(c.changed_mask, inv_mask, t_slots, n_invs)
        else
            (c.changed_mask & inv_mask) != 0;
        if (need_inv) {
            const cur_slots = parent_slots_for(
                self,
                front_first,
                curr_narrow,
                batch_parents,
                stride,
                c.parent_idx,
            );
            const ch: Checker.PackedChanges = if (stride <= 64)
                .{ .cm = c.changed_mask, .dmask = .{ c.dirty_lo, 0, 0, 0 } }
            else
                self.changes_for_pred(cur_slots, t_slots, c.changed_mask);
            if (try self.check_serial_packed_preds(
                psid,
                lvl,
                cur_slots,
                t_slots,
                &ch,
                ai,
                true,
                true,
            )) |f| {
                const pi: usize = c.parent_idx;
                self.head += @intCast(pi + 1);
                for (0..pi + 1) |j| self.generated += self.batch_stutters[j];
                self.generated += @as(usize, c.k) + 1;
                return f;
            }
        }
    }
    return null;
}

fn commit_narrow_batch(
    self: *Checker,
    lvl: u32,
    front_first: u32,
    level_end: u32,
    n_states: usize,
) BfsError!?Failure {
    assert(self.packed_active);
    assert(n_states > 0);
    assert(n_states <= max_parents);
    const n_succ = self.acts.items.len;
    if (!try self.sync_packed_batch_leaves(n_succ)) {
        self.need_restart_unpacked = true;
        return null;
    }
    try self.ensure_recent_fps();
    try self.ensure_fast_fps();
    const front = &self.frontier.?;
    const curr_narrow = front.curr_narrow.is_active();
    const narrow_next = use_narrow_next(self, level_end);
    const batch_parents = front.batch_parents;
    const cands = front.batch_cands;
    var p_cur: usize = 0;
    var base: usize = 0;
    while (base < n_succ) {
        const end = @min(n_succ, base + cand_cap);
        const n_cands = collect_narrow_cands(
            self,
            front_first,
            curr_narrow,
            batch_parents,
            n_states,
            &p_cur,
            base,
            end,
            cands,
        );
        if (try drain_narrow_cands(
            self,
            lvl,
            front_first,
            curr_narrow,
            narrow_next,
            batch_parents,
            cands[0..n_cands],
        )) |f| return f;
        base = end;
    }
    self.head += @intCast(n_states);
    for (0..n_states) |p| self.generated += self.batch_stutters[p];
    self.generated += n_succ;
    for (0..n_states) |p| try self.record_outdegree(self.batch_fresh[p]);
    return null;
}

pub fn step_serial_packed_narrow(
    self: *Checker,
    lvl: u32,
    level_end: u32,
    deadlock: bool,
) BfsError!?Failure {
    assert(self.packed_active);
    assert(self.frontier != null);
    assert(self.head < level_end);
    const front = &self.frontier.?;
    const stride: usize = self.packed_schema.total_slots;
    try front.ensure_batch_parents(self.gpa, stride);
    const front_first = front.first;
    value.truncate_list(&self.packed_rows, 0);
    value.truncate_list(&self.acts, 0);
    if (!try self.sync_leaf_range_cache()) {
        self.need_restart_unpacked = true;
        return null;
    }
    var mctx: Checker.MasterInternCtx = .{ .ck = self };
    const interner: packed_row.LeafInterner = .{
        .ctx = @ptrCast(&mctx),
        .leaves = &self.packed_leaves,
        .intern_fn = Checker.intern_leaf_master_cb,
    };
    var deferred_fail: ?Failure = null;
    const n_states = try expand_narrow_batch(
        self,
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
        if (try commit_narrow_batch(self, lvl, front_first, level_end, n_states)) |f| {
            if (deferred_fail) |df| if (df.message) |m| self.gpa.free(m);
            return f;
        }
        if (self.need_restart_unpacked) {
            if (deferred_fail) |df| if (df.message) |m| self.gpa.free(m);
            return null;
        }
    }
    if (self.has_streaming_subset and front.next_narrow.is_active()) {
        try front.materialize_next_to_wide(self.gpa);
    }
    if (deferred_fail) |df| {
        assert(df.trace_to < level_end);
        if (df.trace_to >= self.head) self.head = df.trace_to + 1;
        self.sync_stats(lvl);
        return df;
    }
    if (self.head == level_end) {
        self.env.reset_scratch();
        front.advance_packed(self.gpa, self.count());
        self.direct_sym.begin_level();
    }
    self.sync_stats(lvl);
    return self.maybe_periodic_live();
}
