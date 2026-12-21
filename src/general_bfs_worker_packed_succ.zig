//! Worker packed successor constraints, predicates and staging.
const std = @import("std");
const assert = std.debug.assert;
const dispatch_mod = @import("general_bfs_dispatch.zig");
const eval = @import("eval.zig");
const packed_row = @import("packed_row.zig");
const value = @import("value.zig");
const PackedFpKey = dispatch_mod.PackedFpKey;
const LeafPredCache = dispatch_mod.LeafPredCache;

const gb_checker = @import("general_bfs_checker.zig");
const gb_common = @import("general_bfs_common.zig");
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
    if (state.preds.len > 0) {
        var sctx = ck.make_pred_pctx(t_slots, null, &self.leaf_buf, &self.op_cache);
        const bad = self.any_false_packed(
            state.preds,
            state.compiled,
            state.entries,
            state.masks,
            &sctx,
            s_slots,
            ck,
            changed_mask,
            dirty_mask,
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
    const bad_act = self.any_false_packed(
        act.preds,
        act.compiled,
        act.entries,
        &.{},
        &actx,
        null,
        null,
        std.math.maxInt(u64),
        packed_row.slot_mask_all,
    ) catch |err| return if (err == error.OutOfMemory)
        error.OutOfMemory
    else if (err_as_null)
        null
    else
        false;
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

pub fn try_lookup_seen_before_constraints(
    self: *GeneralWorker,
    ck: *const Checker,
    afps: *FpSet128,
    sid: u32,
    t_slots: []const packed_row.LeafId,
    key: PackedFpKey,
    dmask: packed_row.SlotMask,
    ai: i32,
    ordinal: u32,
) value.Error!?bool {
    assert(ck.pure_state_constraints_only);
    assert(t_slots.len == ck.packed_schema.total_slots);
    return switch (afps.atomic_lookup(key.fp, sid)) {
        .old_level => blk: {
            self.seen_cache_put(key.fp);
            break :blk true;
        },
        .cur_level => |cl| blk: {
            if (!cl.need_stage) {
                self.seen_cache_put(key.fp);
                break :blk true;
            }
            const ok = try self.stage_packed_succ(
                ck,
                t_slots,
                dmask,
                ai,
                ordinal,
                cl.slot,
                key,
            );
            if (ok) self.seen_cache_put(key.fp);
            break :blk ok;
        },
        .miss => null,
    };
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
    ffps: *FastFpSet128,
    s_slots: []const packed_row.LeafId,
    t_slots: []const packed_row.LeafId,
    key: PackedFpKey,
    cm: u64,
    dmask: packed_row.SlotMask,
    ai: i32,
    ordinal: u32,
) value.Error!bool {
    const res = ffps.atomic_insert(key.fp, self.worker_count, &self.local_atomic_ins);
    const unseen = res == .inserted or res == .table_full;
    if (res == .table_full) self.had_table_full = true;
    if (!try self.check_succ_preds_packed(ck, s_slots, t_slots, cm, dmask, unseen)) {
        if (res == .inserted) try self.failed_inserted_fps.append(self.gpa, key.fp);
        return false;
    }
    if (res != .table_full and ck.pure_state_constraints_only) self.seen_cache_put(key.fp);
    return switch (res) {
        .hit => true,
        .inserted => blk: {
            const ok = try self.stage_packed_succ(
                ck,
                t_slots,
                dmask,
                ai,
                ordinal,
                gb_common.fast_fp_won,
                key,
            );
            if (!ok) try self.failed_inserted_fps.append(self.gpa, key.fp);
            break :blk ok;
        },
        .table_full => self.stage_packed_succ(
            ck,
            t_slots,
            dmask,
            ai,
            ordinal,
            no_parent,
            key,
        ),
    };
}

pub fn process_succ_packed(
    self: *GeneralWorker,
    ck: *const Checker,
    afps: ?*FpSet128,
    afps_fast: ?*FastFpSet128,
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
    if (ck.env.constraints.items.len > 0 and ck.pure_state_constraints_only and
        !ck.fast_constraints_only)
    {
        if (afps_fast) |ff| {
            if (ff.atomic_lookup(key.fp) == .hit) {
                self.seen_cache_put(key.fp);
                return true;
            }
        } else if (try self.try_lookup_seen_before_constraints(
            ck,
            afps.?,
            sid,
            t_slots,
            key,
            dmask,
            ai,
            ordinal,
        )) |done| return done;
    }
    const in_model: bool = if (ck.fast_constraints_only)
        check_fast_constraints(ck, t_slots, dmask) orelse
            ((try self.check_constraints_packed(ck, s_slots, t_slots, cm, dmask)) orelse
                return false)
    else
        (try self.check_constraints_packed(ck, s_slots, t_slots, cm, dmask)) orelse
            return false;
    if (!in_model) return self.check_succ_preds_packed(ck, s_slots, t_slots, cm, dmask, true);
    if (afps_fast) |ff| {
        return finish_fast_succ_packed(self, ck, ff, s_slots, t_slots, key, cm, dmask, ai, ordinal);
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
