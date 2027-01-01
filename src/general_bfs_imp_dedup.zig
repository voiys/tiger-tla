//! Per-parent raw `(s_slots, t_slots)` dedup, delta fast constraints, and serial packed loops.
const std = @import("std");
const assert = std.debug.assert;
const dispatch_mod = @import("general_bfs_dispatch.zig");
const gb_checker = @import("general_bfs_checker.zig");
const gb_imp_eval = @import("general_bfs_imp_eval.zig");
const gb_sym_util = @import("general_bfs_sym_util.zig");
const general_bfs = @import("general_bfs.zig");
const packed_row = @import("packed_row.zig");
const value = @import("value.zig");

const BfsError = general_bfs.BfsError;
const Checker = gb_checker.Checker;
const Failure = gb_sym_util.Failure;
const LeafId = packed_row.LeafId;
const LeafPredCache = dispatch_mod.LeafPredCache;
const Pred = @import("eval.zig").Pred;
const PreparedImpBatch = gb_imp_eval.PreparedImpBatch;

const small_cap: usize = 12;
const table_cap: usize = 256;
const table_mask: usize = table_cap - 1;
const table_limit: usize = (table_cap * 3) / 4;
const empty_idx: u32 = std.math.maxInt(u32);

comptime {
    assert(std.math.isPowerOfTwo(table_cap));
    assert(small_cap < table_limit);
}

pub inline fn hash_raw_row(row: []const LeafId) u32 {
    assert(row.len > 0);
    assert(row.len <= packed_row.max_flat_slots);
    var h: u64 = 0x9E37_79B9_7F4A_7C15 ^ @as(u64, row.len);
    for (row) |w| {
        h = (h ^ @as(u64, w)) *% 0xBF58_476D_1CE4_E5B9;
    }
    h ^= h >> 32;
    return @truncate(h);
}

pub inline fn can_dedup_raw_parent(ck: *const Checker) bool {
    assert(ck.packed_active);
    assert(ck.env.frozen);
    return ck.env.implied_actions.items.len > 0 and
        ck.env.compiled.parallel_safe and
        ck.env.any_shadowed_ops == 0 and
        ck.env.def_over.count() == 0 and
        ck.env.builtin_over.count() == 0 and
        !ck.opts.continue_on_error;
}

/// Union of `read_cur_mask` across all state constraints when they are pure, closed, and total
/// (and no `ACTION_CONSTRAINT` or `VIEW` is active). Enables O(1) unchanged-constraint skips.
pub inline fn pure_con_read_mask(ck: *const Checker) ?u64 {
    assert(ck.packed_active);
    assert(ck.env.frozen);
    const env = ck.env;
    if (env.constraints.items.len == 0 or env.action_constraints.items.len > 0 or
        env.view != null or env.compiled.constraints.len < env.constraints.items.len)
    {
        return null;
    }
    var mask: u64 = 0;
    for (env.constraints.items, 0..) |c, i| {
        const ci = env.compiled.constraints[i];
        if (ci.source_node != c.node or !ci.masks_closed or !ci.is_pure_total) return null;
        if (!ci.all_covered) mask |= ci.read_cur_mask;
    }
    return mask;
}

/// Per-parent open-addressed dedup table over exact raw `t_slots` rows emitted by one parent.
pub const ParentRawDedup = struct {
    count: u16 = 0,
    use_table: bool = false,
    small_hash: [small_cap]u32 = undefined,
    small_idx: [small_cap]u32 = undefined,
    tab_hash: [table_cap]u32 = undefined,
    tab_idx: [table_cap]u32 = undefined,

    pub fn contains(
        self: *const ParentRawDedup,
        rows: []const LeafId,
        stride: usize,
        cand: []const LeafId,
        h: u32,
    ) bool {
        assert(stride > 0);
        assert(cand.len == stride);
        if (!self.use_table) {
            var i: usize = 0;
            while (i < self.count) : (i += 1) {
                if (self.small_hash[i] != h) continue;
                const off = @as(usize, self.small_idx[i]) * stride;
                if (std.mem.eql(LeafId, rows[off..][0..stride], cand)) return true;
            }
            return false;
        }
        var pos: usize = h & table_mask;
        var probes: usize = 0;
        while (probes < table_cap) : (probes += 1) {
            const idx = self.tab_idx[pos];
            if (idx == empty_idx) return false;
            if (self.tab_hash[pos] == h) {
                const off = @as(usize, idx) * stride;
                if (std.mem.eql(LeafId, rows[off..][0..stride], cand)) return true;
            }
            pos = (pos + 1) & table_mask;
        }
        return false;
    }

    fn place_table(self: *ParentRawDedup, idx: u32, h: u32) void {
        assert(self.use_table);
        assert(idx != empty_idx);
        var pos: usize = h & table_mask;
        var probes: usize = 0;
        while (probes < table_cap) : (probes += 1) {
            if (self.tab_idx[pos] == empty_idx) {
                self.tab_idx[pos] = idx;
                self.tab_hash[pos] = h;
                return;
            }
            pos = (pos + 1) & table_mask;
        }
        unreachable;
    }

    pub fn insert(self: *ParentRawDedup, idx: u32, h: u32) void {
        assert(idx != empty_idx);
        assert(self.count <= table_limit);
        if (!self.use_table) {
            if (self.count < small_cap) {
                self.small_hash[self.count] = h;
                self.small_idx[self.count] = idx;
                self.count += 1;
                return;
            }
            @memset(&self.tab_idx, empty_idx);
            self.use_table = true;
            for (0..small_cap) |i| self.place_table(self.small_idx[i], self.small_hash[i]);
        }
        if (self.count >= table_limit) return;
        self.place_table(idx, h);
        self.count += 1;
    }
};

const WorkerDedupState = struct {
    worker_ptr: usize = 0,
    ck_ptr: usize = 0,
    sid: u32 = 0,
    last_ord: u32 = 0,
    active: bool = false,
    inner: ParentRawDedup = .{},
};

threadlocal var tl_worker_dedup: WorkerDedupState = .{};

pub fn worker_dedup_probe(
    worker_ptr: usize,
    ck_ptr: usize,
    sid: u32,
    ordinal: u32,
    rows: []const LeafId,
    stride: usize,
    cand: []const LeafId,
    out_hash: *u32,
) bool {
    assert(worker_ptr != 0);
    assert(stride > 0);
    assert(cand.len == stride);
    const h = hash_raw_row(cand);
    out_hash.* = h;
    const d = &tl_worker_dedup;
    const same_parent = d.active and d.worker_ptr == worker_ptr and d.ck_ptr == ck_ptr and
        d.sid == sid and ordinal > 0 and ordinal > d.last_ord;
    if (!same_parent) {
        d.worker_ptr = worker_ptr;
        d.ck_ptr = ck_ptr;
        d.sid = sid;
        d.last_ord = ordinal;
        d.active = true;
        d.inner = .{};
        return false;
    }
    d.last_ord = ordinal;
    return d.inner.contains(rows, stride, cand, h);
}

pub fn worker_dedup_commit(
    worker_ptr: usize,
    ck_ptr: usize,
    sid: u32,
    ordinal: u32,
    h: u32,
) void {
    assert(worker_ptr != 0);
    assert(ck_ptr != 0);
    const d = &tl_worker_dedup;
    if (!d.active or d.worker_ptr != worker_ptr or d.ck_ptr != ck_ptr or
        d.sid != sid or d.last_ord != ordinal) return;
    d.inner.insert(ordinal, h);
}

/// Delta-aware `fast_con_slots` check: skips unchanged slots from the admitted parent.
pub inline fn check_fast_constraints_delta(
    ck: *const Checker,
    s_slots: []const LeafId,
    t_slots: []const LeafId,
    cm: u64,
    dmask: packed_row.SlotMask,
) ?bool {
    assert(ck.fast_constraints_only);
    assert(s_slots.len == t_slots.len);
    assert(t_slots.len == ck.packed_schema.total_slots);
    if (cm == 0) return true;
    if (packed_row.slot_mask_disjoint(dmask, ck.fast_con_mask)) return true;
    for (ck.fast_con_slots) |fc| {
        if (!packed_row.slot_mask_has(dmask, fc.slot)) continue;
        if (s_slots[fc.slot] == t_slots[fc.slot]) continue;
        const st = LeafPredCache.query(
            &ck.leaf_pred_cache.entries[fc.pred_row],
            t_slots[fc.slot],
        );
        if (st == LeafPredCache.violated) return false;
        if (st != LeafPredCache.hold) return null;
    }
    return true;
}

fn eval_serial_action_constraints(
    ck: *Checker,
    sid: u32,
    s_slots: []const LeafId,
    t_slots: []const LeafId,
    ai: i32,
    wbuf: ?*const packed_row.WorkerLeafBuf,
    in_model: *bool,
) BfsError!?Failure {
    assert(ck.packed_active);
    assert(ck.env.action_constraints.items.len > 0);
    const env = ck.env;
    var actx = ck.make_pred_pctx(s_slots, t_slots, wbuf, &ck.packed_op_cache);
    const bad_ac = gb_imp_eval.first_false_two_row(
        ck,
        env.action_constraints.items,
        env.compiled.action_constraints,
        ck.packed_code.acon_entries,
        &actx,
        false,
    ) catch |err| return try ck.packed_eval_err(
        err,
        "Evaluating action constraint failed.\n",
        sid,
        t_slots,
        ai,
    );
    in_model.* = bad_ac == null;
    return null;
}

pub fn check_serial_packed_constraints_with(
    ck: *Checker,
    sid: u32,
    s_slots: []const LeafId,
    t_slots: []const LeafId,
    changes: *const Checker.PackedChanges,
    ai: i32,
    wbuf: ?*const packed_row.WorkerLeafBuf,
    in_model: *bool,
    imp_batch: ?*PreparedImpBatch,
    ran_vm: *bool,
) BfsError!?Failure {
    assert(ck.packed_active);
    assert(s_slots.len == t_slots.len);
    if (ck.fast_constraints_only) {
        if (check_fast_constraints_delta(ck, s_slots, t_slots, changes.cm, changes.dmask)) |ok| {
            in_model.* = ok;
            return null;
        }
    } else if (pure_con_read_mask(ck)) |cmask| {
        if ((changes.cm & cmask) == 0) {
            in_model.* = true;
            return null;
        }
        if (imp_batch) |b| {
            if (try b.eval_state_constraints_jit(ck, t_slots, changes.cm)) |ok| {
                in_model.* = ok;
                return null;
            }
        }
    }
    const env = ck.env;
    if (env.constraints.items.len > 0) {
        ran_vm.* = true;
        var cctx = ck.make_pred_pctx(t_slots, null, wbuf, &ck.packed_op_cache);
        in_model.* = ck.all_hold_packed_master(
            env.constraints.items,
            env.compiled.constraints,
            ck.packed_code.con_entries,
            &cctx,
            s_slots,
            changes,
        ) catch |err| return try ck.packed_eval_err(
            err,
            "Evaluating state constraint failed.\n",
            sid,
            t_slots,
            ai,
        );
    }
    if (in_model.* and env.action_constraints.items.len > 0) {
        ran_vm.* = true;
        return eval_serial_action_constraints(ck, sid, s_slots, t_slots, ai, wbuf, in_model);
    }
    return null;
}

pub fn check_serial_packed_implied_with(
    ck: *Checker,
    sid: u32,
    s_slots: []const LeafId,
    t_slots: []const LeafId,
    cm: u64,
    ai: i32,
    unseen: bool,
    in_model: bool,
    wbuf: ?*const packed_row.WorkerLeafBuf,
    imp_batch: ?*PreparedImpBatch,
) BfsError!?Failure {
    assert(ck.packed_active);
    assert(ck.env.implied_actions.items.len > 0);
    const bad_res: value.Error!?Pred = if (imp_batch) |b|
        b.first_false_implied(ck, t_slots, cm)
    else blk: {
        var actx = ck.make_pred_pctx(s_slots, t_slots, wbuf, &ck.packed_op_cache);
        const idx_res = gb_imp_eval.first_false_two_row(
            ck,
            ck.env.implied_actions.items,
            ck.env.compiled.implied_actions,
            ck.packed_code.imp_entries,
            &actx,
            true,
        );
        break :blk if (idx_res) |opt|
            if (opt) |k| ck.env.implied_actions.items[k] else null
        else |err|
            err;
    };
    const bad = bad_res catch |err| {
        var f = try ck.packed_eval_err(
            err,
            "Evaluating action property failed.\n",
            sid,
            t_slots,
            ai,
        );
        f.fault.phase = .succ_action_prop;
        f.stored_extra = in_model and unseen;
        return f;
    };
    if (bad) |p| {
        return try ck.packed_violation(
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

/// Zero-overhead serial loop when `implied_actions.len == 0` (no dedup/batch stack frame).
pub fn run_serial_plain_loop(
    ck: *Checker,
    sid: u32,
    lvl: u32,
    cur_slots: []const LeafId,
    cur_acc: value.Fp128,
    range: Checker.SuccRange,
    fresh: *u32,
    one_fn: anytype,
) BfsError!Checker.PackedExpandResult {
    assert(ck.packed_active);
    assert(range.first <= ck.acts.items.len);
    const stride: usize = ck.packed_schema.total_slots;
    var k: usize = range.first;
    while (k < ck.acts.items.len) : (k += 1) {
        ck.generated += 1;
        const t_slots = ck.packed_rows.items[k * stride ..][0..stride];
        const ai: i32 = @intCast(ck.acts.items[k]);
        if (try one_fn(ck, sid, lvl, cur_slots, t_slots, cur_acc, ai, fresh, null)) |f| {
            return .{ .failure = f };
        }
        if (ck.need_restart_unpacked) return .fallback_unpacked;
    }
    if (!ck.skip_step_hooks) try ck.record_outdegree(fresh.*);
    return .ok;
}

pub fn run_serial_packed_loop(
    ck: *Checker,
    sid: u32,
    lvl: u32,
    cur_slots: []const LeafId,
    cur_acc: value.Fp128,
    range: Checker.SuccRange,
    wbuf: ?*const packed_row.WorkerLeafBuf,
    fresh: *u32,
    one_fn: anytype,
) BfsError!Checker.PackedExpandResult {
    assert(ck.packed_active);
    assert(range.first <= ck.acts.items.len);
    if (ck.env.implied_actions.items.len == 0) {
        return run_serial_plain_loop(ck, sid, lvl, cur_slots, cur_acc, range, fresh, one_fn);
    }
    const stride: usize = ck.packed_schema.total_slots;
    const n_rem = ck.acts.items.len - range.first;
    const use_dedup = !ck.record and can_dedup_raw_parent(ck) and n_rem >= 2;
    var dedup: ParentRawDedup = .{};
    const use_batch = n_rem > 0;
    var imp_batch: PreparedImpBatch = undefined;
    if (use_batch) {
        ck.sync_stats(lvl);
        imp_batch = PreparedImpBatch.init(&ck.vm, ck.env, ck, cur_slots, wbuf, &ck.packed_op_cache);
    }
    defer if (use_batch) imp_batch.deinit();
    const batch_ptr: ?*PreparedImpBatch = if (use_batch) &imp_batch else null;
    var k: usize = range.first;
    while (k < ck.acts.items.len) : (k += 1) {
        ck.generated += 1;
        const t_slots = ck.packed_rows.items[k * stride ..][0..stride];
        var raw_hash: u32 = 0;
        if (use_dedup) {
            raw_hash = hash_raw_row(t_slots);
            if (dedup.contains(ck.packed_rows.items, stride, t_slots, raw_hash)) continue;
        }
        const ai: i32 = @intCast(ck.acts.items[k]);
        if (try one_fn(ck, sid, lvl, cur_slots, t_slots, cur_acc, ai, fresh, batch_ptr)) |f| {
            return .{ .failure = f };
        }
        if (ck.need_restart_unpacked) return .fallback_unpacked;
        if (use_dedup) dedup.insert(@intCast(k), raw_hash);
    }
    if (!ck.skip_step_hooks) try ck.record_outdegree(fresh.*);
    return .ok;
}
