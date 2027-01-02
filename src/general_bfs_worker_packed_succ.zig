//! Worker packed successor constraints, predicates and staging.
const std = @import("std");
const assert = std.debug.assert;
const dispatch_mod = @import("general_bfs_dispatch.zig");
const eval = @import("eval.zig");
const general_ir = @import("general_ir.zig");
const packed_row = @import("packed_row.zig");
const value = @import("value.zig");
const PackedFpKey = dispatch_mod.PackedFpKey;
const LeafPredCache = dispatch_mod.LeafPredCache;

const gb_checker = @import("general_bfs_checker.zig");
const gb_imp_eval = @import("general_bfs_imp_eval.zig");
const gb_worker = @import("general_bfs_worker.zig");
const gb_worker_succ = @import("general_bfs_worker_succ.zig");
const general_bfs = @import("general_bfs.zig");
const Checker = gb_checker.Checker;
const BfsError = general_bfs.BfsError;
const FastFpSet128 = @import("general_bfs_fast_fpset.zig").FastFpSet128;
const no_parent = @import("general_bfs_fpset.zig").no_parent;
const FpSet128 = general_bfs.FpSet128;
const GeneralWorker = gb_worker.GeneralWorker;

const PackedPredGroup = GeneralWorker.PackedPredGroup;

inline fn any_false_group(
    self: *GeneralWorker,
    ck: *const Checker,
    state: PackedPredGroup,
    sctx: *general_ir.PackedExecCtx,
    s_opt: ?[]const packed_row.LeafId,
    cm: u64,
    dm: packed_row.SlotMask,
) value.Error!bool {
    assert(sctx.schema.active);
    if (state.preserve_mask != 0) {
        @branchHint(.unlikely);
        return @import("general_bfs_worker_packed.zig").any_false_packed_preserve(
            self,
            state.preds,
            state.compiled,
            state.entries,
            state.masks,
            sctx,
            s_opt,
            ck,
            cm,
            dm,
            state.preserve_mask,
        );
    }
    return self.any_false_packed(
        state.preds,
        state.compiled,
        state.entries,
        state.masks,
        sctx,
        s_opt,
        ck,
        cm,
        dm,
    );
}

pub inline fn eval_packed_pred_pair_ok(
    self: *GeneralWorker,
    ck: *const Checker,
    s_slots: []const packed_row.LeafId,
    t_slots: []const packed_row.LeafId,
    changed_mask: u64,
    dirty_mask: packed_row.SlotMask,
    state: PackedPredGroup,
    act: PackedPredGroup,
    comptime err_as_null: bool,
) if (err_as_null) BfsError!?bool else value.Error!bool {
    assert(s_slots.len == t_slots.len);
    assert(ck.packed_active);
    if (state.preds.len > 0) {
        // Admitted parents satisfy state constraints even in continue-on-error mode.
        const verified = err_as_null or state.parent_invariant_verified;
        var sctx = ck.make_pred_pctx(t_slots, null, &self.leaf_buf, &self.op_cache);
        sctx.parent_invariant_verified = state.parent_invariant_verified;
        const bad = any_false_group(
            self,
            ck,
            state,
            &sctx,
            if (verified) s_slots else null,
            if (verified) changed_mask else std.math.maxInt(u64),
            if (verified) dirty_mask else packed_row.slot_mask_all,
        ) catch |err| return if (err == error.OutOfMemory)
            error.OutOfMemory
        else if (err_as_null)
            null
        else
            false;
        if (bad) return false;
    }
    if (act.preds.len == 0) return true;
    var actx = ck.make_pred_pctx(s_slots, t_slots, &self.leaf_buf, &self.op_cache);
    if (comptime !err_as_null) {
        return gb_imp_eval.eval_worker_implied_opt(
            self,
            ck,
            s_slots,
            t_slots,
            changed_mask,
            &actx,
        ) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else false;
    }
    const bad_act = (gb_imp_eval.first_false_two_row(
        self,
        act.preds,
        act.compiled,
        act.entries,
        &actx,
        false,
    ) catch |err| return if (err == error.OutOfMemory)
        error.OutOfMemory
    else
        null) != null;
    return !bad_act;
}

pub fn check_constraints_packed(
    self: *GeneralWorker,
    ck: *const Checker,
    s_slots: []const packed_row.LeafId,
    t_slots: []const packed_row.LeafId,
    changed_mask: u64,
    dirty_mask: packed_row.SlotMask,
) BfsError!?bool {
    assert(s_slots.len == ck.packed_schema.total_slots);
    assert(t_slots.len == ck.packed_schema.total_slots);
    const env = self.env;
    return self.eval_packed_pred_pair_ok(
        ck,
        s_slots,
        t_slots,
        changed_mask,
        dirty_mask,
        .{
            .preds = env.constraints.items,
            .compiled = env.compiled.constraints,
            .entries = ck.packed_code.con_entries,
            .masks = ck.packed_code.con_slot_masks,
        },
        .{
            .preds = env.action_constraints.items,
            .compiled = env.compiled.action_constraints,
            .entries = ck.packed_code.acon_entries,
        },
        true,
    );
}

pub inline fn check_fast_constraints(
    ck: *const Checker,
    t_slots: []const packed_row.LeafId,
    dmask: packed_row.SlotMask,
) ?bool {
    assert(ck.fast_constraints_only);
    assert(t_slots.len == ck.packed_schema.total_slots);
    if (packed_row.slot_mask_disjoint(dmask, ck.fast_con_mask)) return true;
    for (ck.fast_con_slots) |fc| {
        if (!packed_row.slot_mask_has(dmask, fc.slot)) continue;
        const st = LeafPredCache.query(
            &ck.leaf_pred_cache.entries[fc.pred_row],
            t_slots[fc.slot],
        );
        if (st == LeafPredCache.violated) return false;
        if (st != LeafPredCache.hold) return null;
    }
    return true;
}

fn finish_fast_succ_packed(
    self: *GeneralWorker,
    ck: *const Checker,
    ffps: *const FastFpSet128,
    sid: u32,
    s_slots: []const packed_row.LeafId,
    t_slots: []const packed_row.LeafId,
    key: PackedFpKey,
    cm: u64,
    dmask: packed_row.SlotMask,
    ai: i32,
    ordinal: u32,
) value.Error!bool {
    assert(!ck.record);
    assert(ck.fast_fps_active);
    if (ffps.contains(key.fp)) {
        if (ck.pure_state_constraints_only) self.seen_cache_put(key.fp);
        if (self.env.implied_actions.items.len == 0) return true;
        return self.check_succ_preds_packed(ck, s_slots, t_slots, cm, dmask, false, ai);
    }
    // Each worker fetches increasing chunks, so its cache can only suppress
    // occurrences later than one it already processed in this batch.
    const claim = ck.worker_pool.?.level_set.reserve(key.fp, sid);
    if (claim.need_stage or self.env.implied_actions.items.len != 0) {
        if (!try self.check_succ_preds_packed(
            ck,
            s_slots,
            t_slots,
            cm,
            dmask,
            claim.need_stage,
            ai,
        )) {
            return false;
        }
    }
    if (ck.pure_state_constraints_only) self.seen_cache_put(key.fp);
    if (!claim.need_stage) return true;
    const slot = if (key.fp.lo <= 1) no_parent else claim.slot;
    if (slot == no_parent) self.had_table_full = true;
    return self.stage_packed_succ(ck, t_slots, dmask, ai, ordinal, slot, key);
}

pub inline fn eval_worker_in_model(
    self: *GeneralWorker,
    ck: *const Checker,
    s_slots: []const packed_row.LeafId,
    t_slots: []const packed_row.LeafId,
    cm: u64,
    dmask: packed_row.SlotMask,
) BfsError!?bool {
    assert(s_slots.len == ck.packed_schema.total_slots);
    assert(t_slots.len == ck.packed_schema.total_slots);
    if (ck.fast_constraints_only) {
        if (gb_imp_eval.check_fast_constraints_delta(ck, s_slots, t_slots, cm, dmask)) |ok| {
            return ok;
        }
        return self.check_constraints_packed(ck, s_slots, t_slots, cm, dmask);
    }
    if (gb_imp_eval.pure_con_read_mask(ck)) |cmask| {
        if ((cm & cmask) == 0) return true;
    }
    return self.check_constraints_packed(ck, s_slots, t_slots, cm, dmask);
}

pub fn handle_worker_rejected_packed(
    self: *GeneralWorker,
    ck: *const Checker,
    sid: u32,
    s_slots: []const packed_row.LeafId,
    t_slots: []const packed_row.LeafId,
    key: PackedFpKey,
    cm: u64,
    dmask: packed_row.SlotMask,
    ai: i32,
    ordinal: u32,
) value.Error!bool {
    assert(s_slots.len == t_slots.len);
    assert(ck.packed_active);
    const pool = ck.worker_pool orelse
        return self.check_succ_preds_packed(ck, s_slots, t_slots, cm, dmask, true, ai);
    if (!pool.can_cache_rej_invs) {
        return self.check_succ_preds_packed(ck, s_slots, t_slots, cm, dmask, true, ai);
    }
    const rcache = pool.worker_rej_cache(self);
    const stride = s_slots.len;
    const off = @as(usize, ordinal) * stride;
    if (rcache.matches_last_rej(sid, ordinal, self.packed_rows.items, stride, t_slots) or
        rcache.contains(key.fp))
    {
        rcache.note_last_rej(sid, ordinal, off);
        if (self.env.implied_actions.items.len == 0) return true;
        return self.check_succ_preds_packed(ck, s_slots, t_slots, cm, dmask, false, ai);
    }
    const ok = try self.check_succ_preds_packed(ck, s_slots, t_slots, cm, dmask, true, ai);
    if (ok) {
        try rcache.put(self.gpa, key.fp);
        rcache.note_last_rej(sid, ordinal, off);
    }
    return ok;
}

pub fn worker_rej_pre_hit(
    self: *GeneralWorker,
    ck: *const Checker,
    sid: u32,
    t_slots: []const packed_row.LeafId,
    fp: value.Fp128,
    ordinal: u32,
) bool {
    assert(ck.packed_active);
    assert(t_slots.len == ck.packed_schema.total_slots);
    if (!ck.pure_state_constraints_only or ck.evidence != null) return false;
    const pool = ck.worker_pool orelse return false;
    if (!pool.can_cache_rej_invs) return false;
    const rcache = pool.worker_rej_cache(self);
    const stride = t_slots.len;
    if (rcache.matches_last_rej(sid, ordinal, self.packed_rows.items, stride, t_slots)) {
        return true;
    }
    if (rcache.contains(fp)) {
        rcache.note_last_rej(sid, ordinal, @as(usize, ordinal) * stride);
        return true;
    }
    return false;
}

inline fn skip_constrained_packed_fast(
    self: *GeneralWorker,
    ck: *const Checker,
    afps_fast: ?*const FastFpSet128,
    sid: u32,
    t_slots: []const packed_row.LeafId,
    fp: value.Fp128,
    ordinal: u32,
) bool {
    assert(ck.packed_active);
    assert(t_slots.len == ck.packed_schema.total_slots);
    if (!ck.pure_state_constraints_only or ck.env.constraints.items.len == 0) return false;
    if (ck.evidence == null) {
        if (ck.worker_pool) |p| {
            if (p.can_cache_rej_invs and
                worker_rej_pre_hit(self, ck, sid, t_slots, fp, ordinal)) return true;
        }
    }
    if (!ck.fast_constraints_only) {
        if (afps_fast) |ff| {
            if (ff.contains(fp)) {
                self.seen_cache_put(fp);
                return true;
            }
        }
    }
    return false;
}

inline fn finish_rejected_packed(
    self: *GeneralWorker,
    ck: *const Checker,
    sid: u32,
    s_slots: []const packed_row.LeafId,
    t_slots: []const packed_row.LeafId,
    key: PackedFpKey,
    cm: u64,
    dmask: packed_row.SlotMask,
    ai: i32,
    ordinal: u32,
) value.Error!bool {
    assert(ck.packed_active);
    assert(s_slots.len == t_slots.len);
    if (ck.worker_pool) |p| {
        if (p.can_cache_rej_invs) {
            return handle_worker_rejected_packed(
                self,
                ck,
                sid,
                s_slots,
                t_slots,
                key,
                cm,
                dmask,
                ai,
                ordinal,
            );
        }
    }
    return self.check_succ_preds_packed(ck, s_slots, t_slots, cm, dmask, true, ai);
}

pub fn process_succ_packed(
    self: *GeneralWorker,
    ck: *const Checker,
    afps: ?*FpSet128,
    afps_fast: ?*const FastFpSet128,
    sid: u32,
    s_slots: []const packed_row.LeafId,
    t_slots: []const packed_row.LeafId,
    key: PackedFpKey,
    cm: u64,
    dmask: packed_row.SlotMask,
    ai: i32,
    ordinal: u32,
    seen_cached: bool,
) value.Error!bool {
    assert(s_slots.len == ck.packed_schema.total_slots);
    assert(t_slots.len == ck.packed_schema.total_slots);
    assert((afps != null) != (afps_fast != null));
    if (seen_cached) return true;
    var raw_hash: u32 = 0;
    const use_dedup = !ck.record and gb_imp_eval.can_dedup_raw_parent(ck);
    if (use_dedup and gb_imp_eval.worker_dedup_probe(
        @intFromPtr(self),
        @intFromPtr(ck),
        sid,
        ordinal,
        self.packed_rows.items,
        s_slots.len,
        t_slots,
        &raw_hash,
    )) return true;
    if (skip_constrained_packed_fast(self, ck, afps_fast, sid, t_slots, key.fp, ordinal)) {
        return true;
    }
    const in_model = (try eval_worker_in_model(self, ck, s_slots, t_slots, cm, dmask)) orelse
        return false;
    const ok = if (!in_model)
        try finish_rejected_packed(self, ck, sid, s_slots, t_slots, key, cm, dmask, ai, ordinal)
    else
        try finish_admitted(
            self,
            ck,
            afps,
            afps_fast,
            sid,
            s_slots,
            t_slots,
            key,
            cm,
            dmask,
            ai,
            ordinal,
        );
    if (ok and use_dedup) {
        gb_imp_eval.worker_dedup_commit(@intFromPtr(self), @intFromPtr(ck), sid, ordinal, raw_hash);
    }
    return ok;
}

pub inline fn finish_admitted(
    self: *GeneralWorker,
    ck: *const Checker,
    afps: ?*FpSet128,
    afps_fast: ?*const FastFpSet128,
    sid: u32,
    s_slots: []const packed_row.LeafId,
    t_slots: []const packed_row.LeafId,
    key: PackedFpKey,
    cm: u64,
    dmask: packed_row.SlotMask,
    ai: i32,
    ordinal: u32,
) value.Error!bool {
    assert(!ck.record);
    assert((afps != null) != (afps_fast != null));
    if (afps_fast) |ff| {
        return finish_fast_succ_packed(
            self,
            ck,
            ff,
            sid,
            s_slots,
            t_slots,
            key,
            cm,
            dmask,
            ai,
            ordinal,
        );
    }
    return self.finish_atomic_succ_packed(
        ck,
        false,
        afps.?,
        sid,
        s_slots,
        t_slots,
        key,
        cm,
        dmask,
        ai,
        ordinal,
        0,
        0,
    );
}

pub fn check_succ_preds_packed(
    self: *GeneralWorker,
    ck: *const Checker,
    s_slots: []const packed_row.LeafId,
    t_slots: []const packed_row.LeafId,
    changed_mask: u64,
    dirty_mask: packed_row.SlotMask,
    unseen: bool,
    ai: i32,
) value.Error!bool {
    assert(s_slots.len == ck.packed_schema.total_slots);
    assert(t_slots.len == ck.packed_schema.total_slots);
    const env = self.env;
    const invs: []const eval.Pred = if (unseen) env.invariants.items else &.{};
    return self.eval_packed_pred_pair_ok(
        ck,
        s_slots,
        t_slots,
        changed_mask,
        dirty_mask,
        .{
            .parent_invariant_verified = !ck.opts.continue_on_error,
            .preserve_mask = if (ck.has_action_preserves)
                @import("general_bfs_smt_preserve.zig").mask(
                    ck,
                    ai,
                    unseen and !ck.opts.continue_on_error,
                )
            else
                0,
            .preds = invs,
            .compiled = env.compiled.invariants,
            .entries = ck.packed_code.inv_entries,
            .masks = ck.packed_code.inv_slot_masks,
        },
        .{
            .preds = env.implied_actions.items,
            .compiled = env.compiled.implied_actions,
            .entries = ck.packed_code.imp_entries,
        },
        false,
    );
}

pub fn promote_ephem_leaf(
    self: *GeneralWorker,
    ck: *const Checker,
    lid: packed_row.LeafId,
) BfsError!?packed_row.LeafId {
    assert(packed_row.is_ephem_leaf(lid));
    const ei: usize = lid & packed_row.leaf_idx_mask;
    assert(ei < self.leaf_buf.ephem_live_vals.items.len);
    const prev = self.leaf_buf.ephem_promoted.items[ei];
    if (prev != packed_row.leaf_none) return prev;
    const live = self.leaf_buf.ephem_live_vals.items[ei];
    const vfp = self.leaf_buf.ephem_fps.items[ei];
    if (ck.packed_leaves.sharded_active()) {
        const committed = gb_worker_succ.intern_sharded_for_worker(
            self,
            &ck.packed_leaves,
            &self.env.pool,
            live,
            vfp,
        ) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            if (!self.had_leaf_index_full) self.env.pool.need_serial = true;
            return null;
        };
        self.leaf_buf.ephem_promoted.items[ei] = committed;
        return committed;
    }
    const staged = self.stage_value(live) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        self.env.pool.need_serial = true;
        return null;
    };
    const committed = self.leaf_buf.append_local(self.gpa, staged, live, vfp) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        self.env.pool.need_serial = true;
        return null;
    };
    if (self.direct_sym.small_m >= 2) {
        try self.local_sym.promote_ephem(self.gpa, ei, self.direct_sym.small_m);
        assert(self.local_sym.orbs.items.len == self.leaf_buf.vals.items.len);
    }
    self.leaf_buf.ephem_promoted.items[ei] = committed;
    return committed;
}

pub fn stage_packed_succ(
    self: *GeneralWorker,
    ck: *const Checker,
    t_slots: []const packed_row.LeafId,
    dmask: packed_row.SlotMask,
    ai: i32,
    ordinal: u32,
    fp_slot: u32,
    key: PackedFpKey,
) BfsError!bool {
    return stage_packed_succ_with_old(
        self,
        ck,
        t_slots,
        dmask,
        ai,
        ordinal,
        no_parent,
        fp_slot,
        key,
    );
}

pub fn stage_packed_succ_with_old(
    self: *GeneralWorker,
    ck: *const Checker,
    t_slots: []const packed_row.LeafId,
    dmask: packed_row.SlotMask,
    ai: i32,
    ordinal: u32,
    old_id: u32,
    fp_slot: u32,
    key: PackedFpKey,
) BfsError!bool {
    assert(t_slots.len <= packed_row.max_flat_slots);
    assert(self.initialized);
    const row_start: u32 = @intCast(self.staged_packed.items.len);
    try self.staged_packed.appendSlice(self.gpa, t_slots);
    const dst = self.staged_packed.items[row_start..][0..t_slots.len];
    const raw = &ck.packed_schema.slot_is_raw;
    const sharded = ck.packed_leaves.sharded_active();
    var has_local = false;
    if (sharded or self.leaf_buf.vals.items.len > 0 or self.leaf_buf.ephem_fps.items.len > 0) {
        for (0..4) |wi| {
            var w = dmask[wi];
            while (w != 0) {
                const si = wi * 64 + @as(usize, @ctz(w));
                w &= w - 1;
                const lid = dst[si];
                if (raw[si] or packed_row.is_base_leaf(lid)) continue;
                if (sharded) {
                    const glid = if (packed_row.is_ephem_leaf(lid))
                        (try self.promote_ephem_leaf(ck, lid)) orelse {
                            assert(self.had_leaf_index_full or self.env.pool.need_serial);
                            self.staged_packed.shrinkRetainingCapacity(row_start);
                            return false;
                        }
                    else
                        lid;
                    dst[si] = glid;
                    if (packed_row.is_shard_leaf(glid)) {
                        ck.packed_leaves.mark_var_atomic(glid, ck.packed_schema.slot_var_idx[si]);
                    }
                    continue;
                }
                has_local = true;
                if (packed_row.is_ephem_leaf(lid)) {
                    dst[si] = (try self.promote_ephem_leaf(ck, lid)) orelse {
                        assert(self.env.pool.need_serial);
                        self.staged_packed.shrinkRetainingCapacity(row_start);
                        return false;
                    };
                }
            }
        }
    }
    try self.packed_succs.append(self.gpa, .{
        .ordinal = ordinal,
        .ai = ai,
        .old_id = old_id,
        .fp_slot = fp_slot,
        .row_start = row_start,
        .has_local_leaf = has_local,
        .fp = key.fp,
        .acc = key.acc,
    });
    return true;
}

pub fn record_outdeg_local(self: *GeneralWorker, fresh: u32) BfsError!void {
    assert(self.initialized);
    assert(fresh <= std.math.maxInt(u32));
    const out = &self.outdeg;
    try dispatch_mod.tally_outdegree(self.gpa, out, &self.outdeg_count, &self.outdeg_sum, fresh);
}
