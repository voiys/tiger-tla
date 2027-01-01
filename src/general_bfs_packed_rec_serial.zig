//! Fast serial record-mode packed BFS step without stack-allocated promotion poison.
//!
//! Avoids the 1 KiB `0xaa` ReleaseSafe stack poison (`promoted` buffer), computes delta
//! fingerprints directly with `slot_fp_delta_plain` (reusing `dirty_mask` with zero rescan),
//! prefetches `FpSet128` groups in a sliding window, and applies `InvSlotGuard` fast checks.
const std = @import("std");
const assert = std.debug.assert;
const fast_fpset_mod = @import("general_bfs_fast_fpset.zig");
const gb_checker = @import("general_bfs_checker.zig");
const gb_ck_packed_serial = @import("general_bfs_ck_packed_serial.zig");
const gb_imp_eval = @import("general_bfs_imp_eval.zig");
const gb_sym_util = @import("general_bfs_sym_util.zig");
const general_bfs = @import("general_bfs.zig");
const packed_row = @import("packed_row.zig");
const value = @import("value.zig");

const Checker = gb_checker.Checker;
const BfsError = general_bfs.BfsError;
const Failure = gb_sym_util.Failure;
const LeafId = packed_row.LeafId;

const chunk_cap: usize = 16;
const prefetch_dist: usize = 8;

pub inline fn can_fast_record_serial(self: *const Checker, level_end: u32) bool {
    assert(self.head <= level_end);
    assert(self.metadata_valid());
    if (!self.packed_active or !self.record or self.frontier != null) return false;
    if (self.dense_active or self.packed_sym.active) return false;
    if (self.packed_schema.has_raw_slots or self.packed_leaves.sharded_active()) return false;
    if (self.live_obs != null or self.trace_log != null) return false;
    if (self.opts.capture_graph_max != 0 or self.opts.wants_exact_graph()) return false;
    if (self.opts.continue_on_error or self.max_distinct_cap != 0) return false;
    if (self.opts.cancel_flag != null) return false;
    if (self.env.constraints.items.len != 0 or self.env.action_constraints.items.len != 0) {
        return false;
    }
    if (self.hooks) |h| if (h.on_step_fn != null) return false;
    return level_end > self.head;
}

inline fn mark_passed(self: *Checker, sid: u32) void {
    assert(self.packed_active);
    assert(self.record);
    if (self.skip_step_hooks) return;
    self.fail_sid_passed_step = true;
    if (sid < self.edge_deg.items.len) {
        self.fail_sid_passed_edges = self.edge_deg.items[sid];
    }
}

fn collect_rec_chunk(
    self: *Checker,
    cur_slots: []const LeafId,
    cur_acc: value.Fp128,
    base: usize,
    end: usize,
    dirty_lo: *[chunk_cap]u64,
) usize {
    assert(self.packed_active);
    assert(end >= base);
    assert(end - base <= chunk_cap);
    const stride: usize = self.packed_schema.total_slots;
    var n: usize = 0;
    for (base..end) |k| {
        const t_slots = self.packed_rows.items[k * stride ..][0..stride];
        const sf = packed_row.slot_fp_delta_plain(
            &self.packed_schema,
            &self.packed_leaves,
            cur_slots,
            t_slots,
            cur_acc,
        );
        const fp = fast_fpset_mod.mix128(sf.acc);
        if (n < prefetch_dist) self.fps.prefetch_fp(fp);
        self.fast_cands[n] = .{
            .k = k,
            .fp = fp,
            .acc = sf.acc,
            .changed_mask = sf.changed_mask,
            .parent_idx = 0,
        };
        dirty_lo[n] = sf.dirty_mask[0];
        n += 1;
    }
    return n;
}

fn drain_rec_chunk(
    self: *Checker,
    sid: u32,
    lvl: u32,
    cur_slots: []const LeafId,
    n: usize,
    dirty_lo: *const [chunk_cap]u64,
    fresh: *u32,
    imp_batch: ?*gb_imp_eval.PreparedImpBatch,
) BfsError!?Failure {
    assert(self.packed_active);
    assert(n <= chunk_cap);
    const stride: usize = self.packed_schema.total_slots;
    const inv_mask = self.packed_inv_read_mask;
    const n_invs = self.env.invariants.items.len;
    const has_imp = self.env.implied_actions.items.len != 0;
    for (0..n) |ci| {
        if (ci + prefetch_dist < n) self.fps.prefetch_fp(self.fast_cands[ci + prefetch_dist].fp);
        const c = self.fast_cands[ci];
        const t_slots = self.packed_rows.items[c.k * stride ..][0..stride];
        const ai: i32 = @intCast(self.acts.items[c.k]);
        if (self.evidence) |e| {
            e.observe_packed(self, &self.env.pool, null, sid, cur_slots, t_slots);
        }
        const hit_id = try self.fps.put(self.gpa, c.fp, self.count());
        const unseen = hit_id == null;
        const dst_id = hit_id orelse blk: {
            fresh.* += 1;
            break :blk try self.store_serial_packed_state(sid, lvl, t_slots, c.acc, ai);
        };
        _ = try self.append_edge_meta(sid, dst_id, ai);
        const need_inv = unseen and n_invs != 0 and
            self.leaf_pred_cache.any_inv_may_fail(c.changed_mask, inv_mask, t_slots, n_invs);
        if (!need_inv and !has_imp) {
            mark_passed(self, sid);
            continue;
        }
        const ch: Checker.PackedChanges = if (!unseen)
            .{ .cm = c.changed_mask, .dmask = packed_row.slot_mask_all }
        else if (stride <= 64)
            .{ .cm = c.changed_mask, .dmask = .{ dirty_lo[ci], 0, 0, 0 } }
        else
            self.changes_for_pred(cur_slots, t_slots, c.changed_mask);
        if (try gb_ck_packed_serial.check_serial_packed_preds_with(
            self,
            sid,
            lvl,
            cur_slots,
            t_slots,
            &ch,
            ai,
            unseen,
            true,
            imp_batch,
        )) |f| {
            self.generated += c.k + 1;
            return f;
        }
    }
    return null;
}

fn commit_record_succs(
    self: *Checker,
    sid: u32,
    lvl: u32,
    cur_slots: []const LeafId,
    cur_acc: value.Fp128,
    fresh: *u32,
) BfsError!?Failure {
    assert(self.packed_active);
    assert(self.record);
    const n_succ = self.acts.items.len;
    if (n_succ == 0) return null;
    if (!try self.sync_packed_batch_leaves(n_succ)) {
        self.need_restart_unpacked = true;
        return null;
    }
    var imp_buf: gb_imp_eval.PreparedImpBatch = undefined;
    const has_imp = self.env.implied_actions.items.len != 0;
    const imp_opt: ?*gb_imp_eval.PreparedImpBatch = if (has_imp) blk: {
        imp_buf = gb_imp_eval.PreparedImpBatch.init(
            &self.vm,
            self.env,
            self,
            cur_slots,
            null,
            &self.packed_op_cache,
        );
        break :blk &imp_buf;
    } else null;
    defer if (imp_opt) |b| b.detach_jit();
    var dirty_lo: [chunk_cap]u64 = @splat(0);
    var base: usize = 0;
    while (base < n_succ) {
        const end = @min(n_succ, base + chunk_cap);
        const n = collect_rec_chunk(self, cur_slots, cur_acc, base, end, &dirty_lo);
        if (try drain_rec_chunk(self, sid, lvl, cur_slots, n, &dirty_lo, fresh, imp_opt)) |f| {
            return f;
        }
        base = end;
    }
    self.generated += n_succ;
    return null;
}

fn handle_rec_eval_err(
    self: *Checker,
    sid: u32,
    lvl: u32,
    cur_slots: []const LeafId,
    cur_acc: value.Fp128,
    f: Failure,
) BfsError!Failure {
    assert(self.packed_active);
    assert(self.record);
    if (self.acts.items.len > 0) {
        self.skip_step_hooks = true;
        defer self.skip_step_hooks = false;
        var fresh: u32 = 0;
        const early = commit_record_succs(self, sid, lvl, cur_slots, cur_acc, &fresh) catch |e| {
            if (f.message) |m| self.gpa.free(m);
            return e;
        };
        if (early) |vf| {
            if (f.message) |m| self.gpa.free(m);
            self.env.reset_scratch();
            return vf;
        }
    }
    self.env.reset_scratch();
    return f;
}

inline fn load_record_parent(self: *Checker, sid: u32) []const LeafId {
    assert(self.packed_active);
    assert(self.record);
    self.fail_sid_passed_step = false;
    self.fail_sid_passed_edges = 0;
    self.maybe_reset_packed_scratch();
    const raw_cur = self.read_packed_row(sid, &self.packed_cur_buf);
    if (raw_cur.ptr != &self.packed_cur_buf) {
        @memcpy(self.packed_cur_buf[0..raw_cur.len], raw_cur);
    }
    value.truncate_list(&self.packed_rows, 0);
    value.truncate_list(&self.acts, 0);
    self.env.cdot_extra_generated = 0;
    return self.packed_cur_buf[0..raw_cur.len];
}

pub fn step_serial_packed_record(
    self: *Checker,
    lvl: u32,
    level_end: u32,
    deadlock: bool,
) BfsError!?Failure {
    assert(self.packed_active);
    assert(self.record);
    assert(self.head < level_end);
    const sid = self.head;
    self.head += 1;
    self.sync_stats(lvl);
    const cur_slots = load_record_parent(self, sid);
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
    const cur_acc = self.state_acc(sid);
    var stutter_count: u32 = 0;
    const exp_res = try self.expand_actions_packed_master(
        sid,
        cur_slots,
        interner,
        &stutter_count,
        null,
        false,
    );
    switch (exp_res) {
        .ok => {},
        .shape_mismatch => {
            self.env.reset_scratch();
            self.need_restart_unpacked = true;
            return null;
        },
        .eval_err => |f| return try handle_rec_eval_err(self, sid, lvl, cur_slots, cur_acc, f),
        .stream_fail, .defer_single => unreachable,
    }
    if (self.acts.items.len + stutter_count == 0 and deadlock) {
        self.env.reset_scratch();
        return .{
            .status = .deadlock,
            .message = try self.gpa.dupe(u8, "Deadlock reached."),
            .trace_to = sid,
        };
    }
    self.generated += stutter_count + self.env.cdot_extra_generated;
    self.env.cdot_extra_generated = 0;
    var fresh: u32 = 0;
    if (try commit_record_succs(self, sid, lvl, cur_slots, cur_acc, &fresh)) |f| {
        self.env.reset_scratch();
        return f;
    }
    if (self.need_restart_unpacked) {
        self.env.reset_scratch();
        return null;
    }
    if (!self.skip_step_hooks) try self.record_outdegree(fresh);
    self.advance_packed_level_if_done(level_end);
    return self.maybe_periodic_live();
}
