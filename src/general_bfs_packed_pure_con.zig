//! Serial pure-state-constraint packed commit fast path and rejected-invariant eligibility.
const std = @import("std");
const assert = std.debug.assert;
const fast_fpset_mod = @import("general_bfs_fast_fpset.zig");
const gb_checker = @import("general_bfs_checker.zig");
const gb_ck_packed_serial = @import("general_bfs_ck_packed_serial.zig");
const gb_imp_eval = @import("general_bfs_imp_eval.zig");
const gb_sym_util = @import("general_bfs_sym_util.zig");
const general_bfs = @import("general_bfs.zig");
const general_ir = @import("general_ir.zig");
const intern = @import("intern.zig");
const packed_row = @import("packed_row.zig");
const value = @import("value.zig");

const BfsError = general_bfs.BfsError;
const Checker = gb_checker.Checker;
const Failure = gb_sym_util.Failure;
const LeafId = packed_row.LeafId;
const invalid = intern.invalid_id;
const mix128 = fast_fpset_mod.mix128;

/// True iff caching invariant-passing raw `Fp128` states on `!in_model` transitions is sound.
/// Safe under `SYMMETRY` because cache keys are exact raw unpermuted state fingerprints, never
/// canonical orbit fingerprints; requires `VIEW == null` so all variables enter the raw fp.
pub fn can_cache_rejected_invs(ck: *const Checker) bool {
    assert(ck.packed_active);
    assert(ck.env.frozen);
    if (ck.opts.continue_on_error or ck.exact_keys_active() or ck.opts.force_zero_fp) return false;
    if (ck.env.view != null or ck.hooks != null) return false;
    if (ck.env.invariants.items.len == 0 or ck.env.compiled.histories.len != 0) return false;
    if (!ck.env.compiled.parallel_safe) return false;
    const compiled = ck.env.compiled.invariants;
    if (compiled.len < ck.env.invariants.items.len) return false;
    for (ck.env.invariants.items, 0..) |inv, k| {
        const ci = compiled[k];
        if (ci.source_node != inv.node or !ci.masks_closed or !ci.is_pure_total or
            ci.history_idx != general_ir.invalid_u16) return false;
    }
    return true;
}

pub fn union_con_slot_masks(ck: *const Checker) packed_row.SlotMask {
    assert(ck.packed_active);
    assert(ck.env.frozen);
    if (!ck.packed_code.has_narrow_clause_slots) return packed_row.slot_mask_all;
    const masks = ck.packed_code.con_slot_masks;
    if (masks.len < ck.env.constraints.items.len) return packed_row.slot_mask_all;
    var combined = packed_row.slot_mask_empty;
    for (ck.env.constraints.items, 0..) |c, i| {
        if (i >= ck.env.compiled.constraints.len) return packed_row.slot_mask_all;
        const ci = ck.env.compiled.constraints[i];
        if (ci.source_node != c.node or !ci.masks_closed or !ci.is_pure_total) {
            return packed_row.slot_mask_all;
        }
        if (ci.all_covered) continue;
        for (0..4) |wi| combined[wi] |= masks[i][wi];
    }
    return combined;
}

inline fn contains_fast_or_fps(self: *const Checker, fp: value.Fp128) bool {
    assert(self.packed_active);
    assert(!self.record);
    return if (self.fast_fps_active) self.fast_fps.contains(fp) else self.fps.get(fp) != null;
}

const PureConEvalRes = union(enum) {
    admitted,
    already_seen,
    rejected,
    fail: Failure,
};

fn eval_serial_pure_con(
    self: *Checker,
    sid: u32,
    cur_slots: []const LeafId,
    t_slots: []const LeafId,
    raw_fp: value.Fp128,
    wbuf: ?*const packed_row.WorkerLeafBuf,
    changes: *const Checker.PackedChanges,
    ai: i32,
    pure_con_mask: u64,
    con_slots: packed_row.SlotMask,
) BfsError!PureConEvalRes {
    assert(self.packed_active);
    assert(self.pure_state_constraints_only);
    if (self.fast_constraints_only) {
        if (gb_imp_eval.check_fast_constraints_delta(
            self,
            cur_slots,
            t_slots,
            changes.cm,
            changes.dmask,
        )) |ok| {
            return if (ok) .admitted else .rejected;
        }
    } else if ((changes.cm & pure_con_mask) == 0 or
        (self.packed_code.has_narrow_clause_slots and
            packed_row.slot_mask_disjoint(changes.dmask, con_slots)))
    {
        return .admitted;
    } else if (!self.packed_sym.active and contains_fast_or_fps(self, raw_fp)) {
        self.recent_fp_insert(raw_fp);
        return .already_seen;
    }
    var cctx = self.make_pred_pctx(t_slots, null, wbuf, &self.packed_op_cache);
    const in_model = self.all_hold_packed_master(
        self.env.constraints.items,
        self.env.compiled.constraints,
        self.packed_code.con_entries,
        &cctx,
        cur_slots,
        changes,
    ) catch |err| return .{ .fail = try self.packed_eval_err(
        err,
        "Evaluating state constraint failed.\n",
        sid,
        t_slots,
        ai,
    ) };
    return if (in_model) .admitted else .rejected;
}

fn check_pure_con_invs(
    self: *Checker,
    sid: u32,
    lvl: u32,
    cur_slots: []const LeafId,
    t_slots: []const LeafId,
    changes: *const Checker.PackedChanges,
    ai: i32,
    in_model: bool,
    inv_mask: u64,
) BfsError!?Failure {
    assert(self.packed_active);
    assert(cur_slots.len == t_slots.len);
    const n_invs = self.env.invariants.items.len;
    if (n_invs > 0 and self.leaf_pred_cache.any_inv_may_fail(
        changes.cm,
        inv_mask,
        t_slots,
        n_invs,
    )) {
        if (try self.check_serial_packed_preds(
            sid,
            lvl,
            cur_slots,
            t_slots,
            changes,
            ai,
            true,
            in_model,
        )) |f| return f;
    } else if (!self.skip_step_hooks) {
        self.fail_sid_passed_step = true;
    }
    return null;
}

const PureConLoopCtx = struct {
    sid: u32,
    lvl: u32,
    cur_slots: []const LeafId,
    cur_raw_acc: value.Fp128,
    stride: usize,
    inv_mask: u64,
    pure_con_mask: u64,
    con_slots: packed_row.SlotMask,
    can_rej: bool,
    is_sym: bool,
};

fn promote_sym_row(
    self: *Checker,
    src: []const LeafId,
    dst: []LeafId,
    do_sync: bool,
) BfsError!bool {
    assert(self.packed_active);
    assert(src.len == dst.len);
    @memcpy(dst, src);
    if (!try gb_ck_packed_serial.promote_pending(self, dst)) {
        self.need_restart_unpacked = true;
        return false;
    }
    if (do_sync and !try self.sync_packed_one_leaves(dst)) {
        self.need_restart_unpacked = true;
        return false;
    }
    return true;
}

fn admit_pure_con_sym(
    self: *Checker,
    ctx: *const PureConLoopCtx,
    candidate: []const LeafId,
    wbuf: ?*const packed_row.WorkerLeafBuf,
    raw_fp: value.Fp128,
    changes: *const Checker.PackedChanges,
    ai: i32,
    off: usize,
    fresh: *u32,
    last_rej_off: *usize,
) BfsError!?Failure {
    assert(self.packed_active);
    assert(ctx.is_sym);
    var promoted: [packed_row.max_flat_slots]LeafId = undefined;
    var t_slots = candidate;
    if (wbuf != null and self.packed_sym.general == null) {
        if (!try promote_sym_row(self, candidate, promoted[0..ctx.stride], true)) return null;
        t_slots = promoted[0..ctx.stride];
    } else if (wbuf == null) {
        if (!try self.sync_packed_one_leaves(t_slots)) {
            self.need_restart_unpacked = true;
            return null;
        }
    }
    var cm: u64 = changes.cm;
    const key = self.serial_packed_fp(
        ctx.sid,
        ctx.cur_slots,
        t_slots,
        .zero,
        &cm,
    ) catch |err| return @import("general_bfs_ck_packed_batch.zig").restart(self, err);
    const cache_raw = ctx.can_rej and self.env.implied_actions.items.len == 0;
    if (self.recent_fp_hit(key.fp) or try self.put_fast_or_fps(key.fp)) {
        if (cache_raw) {
            try self.leaf_pred_cache.rej_inv_cache.put(self.gpa, raw_fp);
            last_rej_off.* = off;
        }
        return null;
    }
    if (wbuf != null and t_slots.ptr != &promoted) {
        if (!try promote_sym_row(self, t_slots, promoted[0..ctx.stride], true)) return null;
        t_slots = promoted[0..ctx.stride];
    }
    fresh.* += 1;
    _ = try self.store_serial_packed_state(ctx.sid, ctx.lvl, t_slots, key.acc, ai);
    if (try check_pure_con_invs(
        self,
        ctx.sid,
        ctx.lvl,
        ctx.cur_slots,
        t_slots,
        changes,
        ai,
        true,
        ctx.inv_mask,
    )) |f| return f;
    if (cache_raw) {
        try self.leaf_pred_cache.rej_inv_cache.put(self.gpa, raw_fp);
        last_rej_off.* = off;
    }
    return null;
}

fn admit_pure_con_plain(
    self: *Checker,
    ctx: *const PureConLoopCtx,
    t_slots: []const LeafId,
    acc: value.Fp128,
    raw_fp: value.Fp128,
    ch: *const Checker.PackedChanges,
    ai: i32,
    fresh: *u32,
) BfsError!?Failure {
    assert(self.packed_active);
    assert(!ctx.is_sym);
    if (try self.put_fast_or_fps(raw_fp)) return null;
    fresh.* += 1;
    _ = try self.store_serial_packed_state(ctx.sid, ctx.lvl, t_slots, acc, ai);
    return check_pure_con_invs(
        self,
        ctx.sid,
        ctx.lvl,
        ctx.cur_slots,
        t_slots,
        ch,
        ai,
        true,
        ctx.inv_mask,
    );
}

fn reject_pure_con_one(
    self: *Checker,
    ctx: *const PureConLoopCtx,
    t_slots: []const LeafId,
    raw_fp: value.Fp128,
    ch: *const Checker.PackedChanges,
    ai: i32,
    off: usize,
    last_rej_off: *usize,
) BfsError!?Failure {
    assert(self.packed_active);
    assert(t_slots.len == ctx.stride);
    if (try check_pure_con_invs(
        self,
        ctx.sid,
        ctx.lvl,
        ctx.cur_slots,
        t_slots,
        ch,
        ai,
        false,
        ctx.inv_mask,
    )) |f| return f;
    if (ctx.can_rej) {
        try self.leaf_pred_cache.rej_inv_cache.put(self.gpa, raw_fp);
        last_rej_off.* = off;
    }
    return null;
}

fn step_serial_pure_con_one(
    self: *Checker,
    ctx: *const PureConLoopCtx,
    k: usize,
    fresh: *u32,
    last_rej_off: *usize,
) BfsError!?Failure {
    assert(self.packed_active);
    assert(k < self.acts.items.len);
    self.generated += 1;
    const off = k * ctx.stride;
    const t_slots = self.packed_rows.items[off..][0..ctx.stride];
    if (ctx.can_rej and last_rej_off.* != invalid and
        std.mem.eql(LeafId, self.packed_rows.items[last_rej_off.*..][0..ctx.stride], t_slots))
    {
        return null;
    }
    const wbuf = gb_ck_packed_serial.pending_buffer(self);
    const sf = packed_row.slot_fp_delta(
        &self.packed_schema,
        &self.packed_leaves,
        wbuf,
        ctx.cur_slots,
        t_slots,
        ctx.cur_raw_acc,
    );
    if (sf.changed_mask == 0) return null;
    const raw_fp = mix128(sf.acc);
    if (!ctx.is_sym and self.recent_fp_hit(raw_fp)) return null;
    if (ctx.can_rej and self.leaf_pred_cache.rej_inv_cache.contains(raw_fp)) {
        last_rej_off.* = off;
        return null;
    }
    const ch: Checker.PackedChanges = .{ .cm = sf.changed_mask, .dmask = sf.dirty_mask };
    const ai: i32 = @intCast(self.acts.items[k]);
    return switch (try eval_serial_pure_con(
        self,
        ctx.sid,
        ctx.cur_slots,
        t_slots,
        raw_fp,
        wbuf,
        &ch,
        ai,
        ctx.pure_con_mask,
        ctx.con_slots,
    )) {
        .already_seen => null,
        .fail => |f| f,
        .rejected => reject_pure_con_one(self, ctx, t_slots, raw_fp, &ch, ai, off, last_rej_off),
        .admitted => if (ctx.is_sym)
            admit_pure_con_sym(
                self,
                ctx,
                t_slots,
                wbuf,
                raw_fp,
                &ch,
                ai,
                off,
                fresh,
                last_rej_off,
            )
        else
            admit_pure_con_plain(self, ctx, t_slots, sf.acc, raw_fp, &ch, ai, fresh),
    };
}

/// Fast serial commit loop for non-record, pure-state-constraint packed specs (including SYMMETRY).
/// Uses `FastFpSet128`, `recent_fps`, consecutive-duplicate rejected slot check, narrow
/// `con_slot_masks`/`inv_slot_masks`, and `RejectedInvCache` keyed by exact raw state `Fp128`.
pub fn commit_serial_packed_pure_con(
    self: *Checker,
    sid: u32,
    lvl: u32,
    cur_slots: []const LeafId,
    cur_acc: value.Fp128,
    range: Checker.SuccRange,
    fresh: *u32,
) BfsError!?Failure {
    assert(self.packed_active);
    assert(!self.record);
    assert(self.pure_state_constraints_only);
    const n_succ = self.acts.items.len;
    assert(range.first <= n_succ);
    const is_sym = self.packed_sym.active;
    if (!is_sym) {
        if (!try self.sync_packed_batch_leaves(n_succ)) {
            self.need_restart_unpacked = true;
            return null;
        }
    }
    try self.ensure_recent_fps();
    try self.ensure_fast_fps();
    const cur_raw_acc: value.Fp128 = if (is_sym)
        packed_row.slot_fp_full(&self.packed_schema, &self.packed_leaves, cur_slots)
    else
        cur_acc;
    const ctx: PureConLoopCtx = .{
        .sid = sid,
        .lvl = lvl,
        .cur_slots = cur_slots,
        .cur_raw_acc = cur_raw_acc,
        .stride = self.packed_schema.total_slots,
        .inv_mask = self.packed_inv_read_mask,
        .pure_con_mask = gb_imp_eval.pure_con_read_mask(self) orelse std.math.maxInt(u64),
        .con_slots = union_con_slot_masks(self),
        .can_rej = can_cache_rejected_invs(self),
        .is_sym = is_sym,
    };
    var last_rej_off: usize = invalid;
    for (range.first..n_succ) |k| {
        if (try step_serial_pure_con_one(self, &ctx, k, fresh, &last_rej_off)) |f| return f;
        if (self.need_restart_unpacked) return null;
    }
    return null;
}
