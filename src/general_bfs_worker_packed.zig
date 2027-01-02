//! Worker packed expansion, seen caches and packed batch processing.
const std = @import("std");
const assert = std.debug.assert;
const dispatch_mod = @import("general_bfs_dispatch.zig");
const eval = @import("eval.zig");
const fast_fpset_mod = @import("general_bfs_fast_fpset.zig");
const fpset_mod = @import("general_bfs_fpset.zig");
const frontier_mod = @import("general_bfs_frontier.zig");
const general_ir = @import("general_ir.zig");
const intern = @import("intern.zig");
const packed_row = @import("packed_row.zig");
const value = @import("value.zig");
const Pred = eval.Pred;
const invalid = intern.invalid_id;
const no_parent = fpset_mod.no_parent;
const tag_byte = fpset_mod.tag_byte;
const match_tag_any_level = fpset_mod.match_tag_any_level;
const load_ctrl = fpset_mod.load_ctrl;
const AtomicLevelSet = frontier_mod.AtomicLevelSet;
const materialize_row_buf = dispatch_mod.materialize_row_buf;
const PackedFpKey = dispatch_mod.PackedFpKey;

const gb_checker = @import("general_bfs_checker.zig");
const gb_common = @import("general_bfs_common.zig");
const gb_imp_eval = @import("general_bfs_imp_eval.zig");
const general_bfs = @import("general_bfs.zig");
const gb_shared_eval = @import("general_bfs_shared_eval.zig");
const gb_worker = @import("general_bfs_worker.zig");
const Checker = gb_checker.Checker;
const maybe_reset_packed_scratch_env = gb_common.maybe_reset_packed_scratch_env;
const BfsError = general_bfs.BfsError;
const FastFpSet128 = fast_fpset_mod.FastFpSet128;
const FpSet128 = general_bfs.FpSet128;
const SharedEval = gb_shared_eval.SharedEval;
const GeneralWorker = gb_worker.GeneralWorker;

const WorkerInternCtx = GeneralWorker.WorkerInternCtx;
const OrbitMask = std.StaticBitSet(packed_row.WorkerLeafBuf.ephem_limit);
const intern_leaf_worker_cb = GeneralWorker.intern_leaf_worker_cb;
const seen_cache_len = GeneralWorker.seen_cache_len;
const PackedBatchItem = GeneralWorker.PackedBatchItem;

pub fn eval_compiled_pred_packed(
    self: *GeneralWorker,
    p: Pred,
    cp: ?general_ir.CompiledPred,
    packed_entry: u32,
    pctx: *general_ir.PackedExecCtx,
) value.Error!bool {
    return SharedEval.eval_pred_packed_with(
        self,
        p,
        cp,
        packed_entry,
        pctx,
        &self.mat_cur_buf,
        &self.mat_nxt_buf,
    );
}

pub fn any_false_packed(
    self: *GeneralWorker,
    preds: []const Pred,
    compiled: []const general_ir.CompiledPred,
    packed_entries: []const u32,
    pred_slot_masks: []const packed_row.SlotMask,
    pctx: *general_ir.PackedExecCtx,
    s_slots: ?[]const packed_row.LeafId,
    ck: ?*const Checker,
    changed_mask: u64,
    dirty_mask: packed_row.SlotMask,
) value.Error!bool {
    const rc = if (ck) |c| &c.leaf_range_cache else null;
    const pc = if (ck) |c| &c.leaf_pred_cache else null;
    return (try SharedEval.first_false_packed_idx(
        self,
        preds,
        compiled,
        packed_entries,
        pred_slot_masks,
        pctx,
        s_slots,
        rc,
        pc,
        changed_mask,
        dirty_mask,
        false,
        0,
    )) != null;
}

pub noinline fn any_false_packed_preserve(
    self: *GeneralWorker,
    preds: []const Pred,
    compiled: []const general_ir.CompiledPred,
    packed_entries: []const u32,
    pred_slot_masks: []const packed_row.SlotMask,
    pctx: *general_ir.PackedExecCtx,
    s_slots: ?[]const packed_row.LeafId,
    ck: ?*const Checker,
    changed_mask: u64,
    dirty_mask: packed_row.SlotMask,
    preserve_mask: u64,
) value.Error!bool {
    assert(preserve_mask != 0);
    assert(pctx.schema.active);
    const rc = if (ck) |c| &c.leaf_range_cache else null;
    const pc = if (ck) |c| &c.leaf_pred_cache else null;
    return (try SharedEval.first_false_packed_idx(
        self,
        preds,
        compiled,
        packed_entries,
        pred_slot_masks,
        pctx,
        s_slots,
        rc,
        pc,
        changed_mask,
        dirty_mask,
        true,
        preserve_mask,
    )) != null;
}

pub fn expand_actions_packed(
    self: *GeneralWorker,
    ck: *const Checker,
    cur_slots: []const packed_row.LeafId,
) value.Error!bool {
    assert(ck.packed_active);
    assert(cur_slots.len == ck.packed_schema.total_slots);
    const env = self.env;
    const cm = &env.compiled;
    if (cm.histories.len != 0) self.history.parent = value.none;
    var ictx: WorkerInternCtx = .{
        .w = self,
        .leaves = &ck.packed_leaves,
        .defer_orbits = defer_orbits(ck),
    };
    const interner: packed_row.LeafInterner = .{
        .ctx = @ptrCast(&ictx),
        .leaves = &ck.packed_leaves,
        .intern_fn = intern_leaf_worker_cb,
    };
    var pctx = ck.make_pred_pctx(cur_slots, null, &self.leaf_buf, &self.op_cache);
    pctx.interner = interner;
    pctx.out_packed_rows = &self.packed_rows;
    pctx.out_packed_gpa = self.gpa;
    return SharedEval.expand_actions_packed_core(self, .{
        .ck = ck,
        .cm = cm,
        .sid = 0,
        .cur_slots = cur_slots,
        .interner = interner,
        .pctx = &pctx,
        .stutter_out = &self.stutter_count,
    });
}

pub noinline fn expand_action_packed_fallback(
    self: *GeneralWorker,
    ck: *const Checker,
    ai: u32,
    cur_slots: []const packed_row.LeafId,
    interner: packed_row.LeafInterner,
) value.Error!bool {
    assert(ck.packed_active);
    assert(ai < self.env.actions.items.len);
    const cur_row = try materialize_row_buf(
        &ck.packed_schema,
        &ck.packed_leaves,
        &self.leaf_buf,
        &self.env.pool,
        cur_slots,
        &self.mat_cur_buf,
    );
    value.truncate_list(&self.rows, 0);
    const acts_before = self.acts.items.len;
    self.eval_fallbacks += 1;
    try self.env.eval_next_one(ai, cur_row, &self.rows, &self.acts);
    return SharedEval.pack_fb_rows_core(self, ck, 0, acts_before, interner);
}

pub fn ensure_seen_fp_cache(self: *GeneralWorker) BfsError!void {
    assert(self.initialized);
    assert(seen_cache_len & (seen_cache_len - 1) == 0);
    if (self.seen_fp_cache.len != 0) return;
    const buf = try self.gpa.alloc(value.Fp128, seen_cache_len);
    @memset(buf, .zero);
    self.seen_fp_cache = buf;
}

pub inline fn seen_cache_hit(self: *GeneralWorker, fp: value.Fp128) bool {
    assert(self.initialized);
    if (self.seen_disabled or self.seen_fp_cache.len == 0 or fp.is_zero()) return false;
    self.seen_probes += 1;
    const idx = @as(usize, @truncate(fp.lo)) & (seen_cache_len - 1);
    const hit = self.seen_fp_cache[idx].eql(fp);
    if (hit) self.seen_hits += 1;
    if (self.seen_probes >= 2048) {
        if (self.seen_hits * 7 < self.seen_probes) self.seen_disabled = true;
        self.seen_probes = 0;
        self.seen_hits = 0;
    }
    return hit;
}

pub inline fn seen_cache_put(self: *GeneralWorker, fp: value.Fp128) void {
    assert(self.initialized);
    if (self.seen_disabled or self.seen_fp_cache.len == 0 or fp.is_zero()) return;
    const idx = @as(usize, @truncate(fp.lo)) & (seen_cache_len - 1);
    self.seen_fp_cache[idx] = fp;
}

pub fn invalidate_seen_cache(self: *GeneralWorker) void {
    assert(self.initialized);
    assert(self.seen_fp_cache.len == 0 or self.seen_fp_cache.len == seen_cache_len);
    if (self.seen_fp_cache.len > 0) @memset(self.seen_fp_cache, .zero);
    self.seen_probes = 0;
    self.seen_hits = 0;
    self.seen_disabled = false;
}

pub inline fn compute_packed_succ_key(
    self: *GeneralWorker,
    ck: *const Checker,
    sid: u32,
    s_slots: []const packed_row.LeafId,
    t_slots: []const packed_row.LeafId,
    cur_acc: value.Fp128,
) value.Error!PackedBatchItem {
    const r = SharedEval.compute_packed_delta_key(
        self,
        &ck.packed_schema,
        &ck.packed_leaves,
        &ck.packed_sym,
        &self.leaf_buf,
        &self.local_sym,
        sid,
        s_slots,
        t_slots,
        cur_acc,
    ) catch |err| {
        if (err == error.EvalFailed) self.packed_shape_mismatch = true;
        return err;
    };
    return .{ .key = r.key, .cm = r.cm, .dmask = r.dmask };
}

fn finish_self_loop_succ(
    self: *GeneralWorker,
    ck: *const Checker,
    cur_slots: []const packed_row.LeafId,
    t_slots: []const packed_row.LeafId,
    ai: i32,
) value.Error!bool {
    assert(!ck.record);
    assert(cur_slots.len == t_slots.len);
    if (self.env.implied_actions.items.len == 0) return true;
    return self.check_succ_preds_packed(
        ck,
        cur_slots,
        t_slots,
        0,
        packed_row.slot_mask_empty,
        false,
        ai,
    );
}

fn dispatch_packed_record_succ(
    self: *GeneralWorker,
    ck: *const Checker,
    afps: ?*FpSet128,
    ls: *AtomicLevelSet,
    sid: u32,
    cur_slots: []const packed_row.LeafId,
    t_slots: []const packed_row.LeafId,
    item: PackedBatchItem,
    ai: i32,
    ord: u32,
    succ_start: u32,
    old_start: u32,
) value.Error!bool {
    assert(ck.record);
    assert(cur_slots.len == t_slots.len);
    if (afps) |a| {
        return self.process_succ_packed_record_atomic(
            ck,
            a,
            sid,
            cur_slots,
            t_slots,
            item.key,
            item.cm,
            item.dmask,
            ai,
            ord,
            succ_start,
            old_start,
        );
    }
    return self.process_succ_packed_record(
        ck,
        ls,
        sid,
        cur_slots,
        t_slots,
        item.key,
        item.cm,
        item.dmask,
        ai,
        ord,
        succ_start,
        old_start,
    );
}

pub fn process_one_batch_succ(
    self: *GeneralWorker,
    ck: *const Checker,
    afps: ?*FpSet128,
    afps_fast: ?*const FastFpSet128,
    ls: *AtomicLevelSet,
    sid: u32,
    cur_slots: []const packed_row.LeafId,
    item: PackedBatchItem,
    k: usize,
    succ_start: u32,
    old_start: u32,
) value.Error!bool {
    const stride: usize = ck.packed_schema.total_slots;
    assert(cur_slots.len == stride);
    assert(k < self.acts.items.len);
    const t_slots = self.packed_rows.items[k * stride ..][0..stride];
    const ai: i32 = @intCast(self.acts.items[k]);
    if (ck.evidence) |e|
        e.observe_packed(ck, &self.env.pool, &self.leaf_buf, sid, cur_slots, t_slots);
    if (item.cm == 0 and item.seen_cached and !ck.record and
        ck.env.constraints.items.len == 0 and ck.env.action_constraints.items.len == 0)
    {
        return finish_self_loop_succ(self, ck, cur_slots, t_slots, ai);
    }
    const ord: u32 = @intCast(k);
    if (afps_fast != null or (afps != null and !ck.record)) {
        assert(!ck.record);
        return self.process_succ_packed(
            ck,
            afps,
            afps_fast,
            sid,
            cur_slots,
            t_slots,
            item.key,
            item.cm,
            item.dmask,
            ai,
            ord,
            item.seen_cached,
        );
    }
    return dispatch_packed_record_succ(
        self,
        ck,
        afps,
        ls,
        sid,
        cur_slots,
        t_slots,
        item,
        ai,
        ord,
        succ_start,
        old_start,
    );
}

pub fn prefetch_fp_lanes(
    self: *const GeneralWorker,
    pf_set: *const FpSet128,
    count: usize,
) void {
    assert(count <= self.packed_batch.len);
    assert(pf_set.groups.len == pf_set.group_mask + 1);
    for (self.packed_batch[0..count]) |item| {
        if (item.seen_cached) continue;
        const g: usize = @intCast(item.key.fp.lo & pf_set.group_mask);
        const grp = &pf_set.groups[g];
        const ctrl = load_ctrl(grp, .monotonic);
        const hits = match_tag_any_level(ctrl, tag_byte(item.key.fp));
        if (hits != 0) {
            const lane: usize = @intCast(@ctz(hits));
            @prefetch(&grp.fps[lane], .{ .rw = .read, .locality = 1, .cache = .data });
        }
    }
}

fn defer_orbits(ck: *const Checker) bool {
    return ck.packed_sym.active and ck.packed_sym.m >= 2 and !ck.record and
        (ck.env.constraints.items.len != 0 or ck.env.action_constraints.items.len != 0);
}

// A parent may mix accepted and rejected rows. Only fill the orbit entries referenced
// by accepted rows. Promotion and delta fingerprinting both index this lane by leaf ID.
fn ensure_candidate_orbits(
    self: *GeneralWorker,
    ck: *const Checker,
    slots: []const packed_row.LeafId,
    ready: *OrbitMask,
) value.Error!bool {
    assert(ck.packed_sym.active);
    const vals = self.leaf_buf.ephem_live_vals.items;
    assert(vals.len <= packed_row.WorkerLeafBuf.ephem_limit);
    const orbs = &self.local_sym.ephem_orbs;
    for (slots, 0..) |lid, si| {
        if (ck.packed_schema.slot_is_raw[si] or !packed_row.is_ephem_leaf(lid)) continue;
        const i = lid & packed_row.leaf_idx_mask;
        if (ready.isSet(i)) continue;
        if (orbs.items.len == 0) try orbs.resize(self.gpa, vals.len);
        if (!try self.local_sym.append_orbit(
            true,
            self.gpa,
            &self.direct_sym,
            &self.env.pool,
            vals[i],
        )) {
            self.packed_shape_mismatch = true;
            return false;
        }
        const orb = orbs.pop().?;
        orbs.items[i] = orb;
        ready.set(i);
    }
    return true;
}

const ConstrainedSymCtx = struct {
    afps: ?*FpSet128,
    afps_fast: ?*const FastFpSet128,
    sid: u32,
    cur: []const packed_row.LeafId,
    cur_raw_acc: value.Fp128,
    rcache: ?*@import("general_bfs_rej_cache.zig").RejectedInvCache,
};

fn admit_constrained_sym_one(
    self: *GeneralWorker,
    ck: *const Checker,
    ctx: *const ConstrainedSymCtx,
    slots: []const packed_row.LeafId,
    raw_fp: value.Fp128,
    ready: *OrbitMask,
    ai: i32,
    k: usize,
) value.Error!bool {
    assert(defer_orbits(ck));
    assert(slots.len == ctx.cur.len);
    const ord: u32 = @intCast(k);
    if (!try ensure_candidate_orbits(self, ck, slots, ready)) return false;
    const item = try self.compute_packed_succ_key(ck, ctx.sid, ctx.cur, slots, .zero);
    if (ctx.rcache) |rc| {
        if (ctx.afps_fast) |ff| {
            if (self.env.implied_actions.items.len == 0 and ff.contains(item.key.fp)) {
                try rc.put(self.gpa, raw_fp);
                rc.note_last_rej(ctx.sid, ord, k * ctx.cur.len);
                return true;
            }
        }
    }
    return @import("general_bfs_worker_packed_succ.zig").finish_admitted(
        self,
        ck,
        ctx.afps,
        ctx.afps_fast,
        ctx.sid,
        ctx.cur,
        slots,
        item.key,
        item.cm,
        item.dmask,
        ai,
        ord,
    );
}

fn step_constrained_sym_one(
    self: *GeneralWorker,
    ck: *const Checker,
    ctx: *const ConstrainedSymCtx,
    ready: *OrbitMask,
    ai: i32,
    k: usize,
) value.Error!bool {
    assert(defer_orbits(ck));
    assert(ctx.cur.len == ck.packed_schema.total_slots);
    const succ_mod = @import("general_bfs_worker_packed_succ.zig");
    const ord: u32 = @intCast(k);
    const off = k * ctx.cur.len;
    const slots = self.packed_rows.items[off..][0..ctx.cur.len];
    if (ctx.rcache) |rc| {
        if (rc.matches_last_rej(ctx.sid, ord, self.packed_rows.items, ctx.cur.len, slots)) {
            return true;
        }
    }
    const sf = packed_row.slot_fp_delta(
        &ck.packed_schema,
        &ck.packed_leaves,
        &self.leaf_buf,
        ctx.cur,
        slots,
        ctx.cur_raw_acc,
    );
    if (sf.changed_mask == 0 and ck.pure_state_constraints_only and ck.evidence == null) {
        return true;
    }
    const raw_fp = fast_fpset_mod.mix128(sf.acc);
    if (ctx.rcache) |rc| {
        if (rc.contains(raw_fp)) {
            rc.note_last_rej(ctx.sid, ord, off);
            return true;
        }
    }
    const ok_con = (try succ_mod.eval_worker_in_model(
        self,
        ck,
        ctx.cur,
        slots,
        sf.changed_mask,
        sf.dirty_mask,
    )) orelse return false;
    if (!ok_con) {
        return succ_mod.handle_worker_rejected_packed(
            self,
            ck,
            ctx.sid,
            ctx.cur,
            slots,
            .{ .fp = raw_fp, .acc = sf.acc },
            sf.changed_mask,
            sf.dirty_mask,
            ai,
            ord,
        );
    }
    return admit_constrained_sym_one(self, ck, ctx, slots, raw_fp, ready, ai, k);
}

fn process_constrained_sym(
    self: *GeneralWorker,
    ck: *const Checker,
    afps: ?*FpSet128,
    afps_fast: ?*const FastFpSet128,
    sid: u32,
    cur: []const packed_row.LeafId,
) value.Error!bool {
    assert(defer_orbits(ck));
    assert(cur.len == ck.packed_schema.total_slots);
    const rej_pool = if (ck.pure_state_constraints_only and ck.evidence == null)
        ck.worker_pool
    else
        null;
    const ctx: ConstrainedSymCtx = .{
        .afps = afps,
        .afps_fast = afps_fast,
        .sid = sid,
        .cur = cur,
        .cur_raw_acc = packed_row.slot_fp_full(&ck.packed_schema, &ck.packed_leaves, cur),
        .rcache = if (rej_pool) |p|
            (if (p.can_cache_rej_invs) p.worker_rej_cache(self) else null)
        else
            null,
    };
    var ready: OrbitMask = .empty;
    for (self.acts.items, 0..) |ai, k| {
        if (!try step_constrained_sym_one(self, ck, &ctx, &ready, @intCast(ai), k)) return false;
    }
    return true;
}

fn fill_packed_batch_keys(
    self: *GeneralWorker,
    ck: *const Checker,
    afps: ?*FpSet128,
    afps_fast: ?*const FastFpSet128,
    sid: u32,
    cur_slots: []const packed_row.LeafId,
    cur_acc: value.Fp128,
    base: usize,
    count: usize,
    fast_safety: bool,
    skip_self: bool,
    use_seen: bool,
    raw_dedup: ?*gb_imp_eval.ParentRawDedup,
) value.Error!usize {
    const stride: usize = ck.packed_schema.total_slots;
    assert(cur_slots.len == stride);
    assert(count <= self.packed_batch.len);
    var n_pf: usize = 0;
    for (0..count) |j| {
        const k = base + j;
        const t_slots = self.packed_rows.items[k * stride ..][0..stride];
        if (skip_self and std.mem.eql(packed_row.LeafId, cur_slots, t_slots)) {
            self.packed_batch[j] = .{
                .key = .{ .fp = .zero, .acc = .zero },
                .cm = 0,
                .dmask = packed_row.slot_mask_empty,
                .seen_cached = true,
            };
            continue;
        }
        if (raw_dedup) |rd| {
            const h = gb_imp_eval.hash_raw_row(t_slots);
            if (rd.contains(self.packed_rows.items, stride, t_slots, h)) {
                self.packed_batch[j] = .{
                    .key = .{ .fp = .zero, .acc = .zero },
                    .cm = 1,
                    .dmask = packed_row.slot_mask_empty,
                    .seen_cached = true,
                };
                continue;
            }
            rd.insert(@intCast(k), h);
        }
        var item = try self.compute_packed_succ_key(ck, sid, cur_slots, t_slots, cur_acc);
        const is_dup = fast_safety and
            (item.cm == 0 or (use_seen and self.seen_cache_hit(item.key.fp)));
        if (is_dup) {
            item.seen_cached = true;
        } else if (count > 1) {
            if (afps_fast) |ff| {
                ff.prefetch(item.key.fp);
            } else {
                const pf_set: *const FpSet128 = afps orelse &ck.fps;
                const g: usize = @intCast(item.key.fp.lo & pf_set.group_mask);
                @prefetch(&pf_set.groups[g], .{ .rw = .read, .locality = 0, .cache = .data });
            }
            n_pf += 1;
        }
        self.packed_batch[j] = item;
    }
    return n_pf;
}

pub fn process_parent_packed_batch(
    self: *GeneralWorker,
    ck: *const Checker,
    afps: ?*FpSet128,
    afps_fast: ?*const FastFpSet128,
    ls: *AtomicLevelSet,
    sid: u32,
    cur_slots: []const packed_row.LeafId,
    cur_acc: value.Fp128,
    succ_start: u32,
    old_start: u32,
) value.Error!bool {
    assert(ck.packed_active);
    assert(cur_slots.len == ck.packed_schema.total_slots);
    if (defer_orbits(ck)) {
        return process_constrained_sym(self, ck, afps, afps_fast, sid, cur_slots);
    }
    const total = self.acts.items.len;
    const batch_cap: usize = self.packed_batch.len;
    const fast_safety = !ck.record and (afps != null or afps_fast != null) and
        ck.pure_state_constraints_only and !self.had_table_full;
    const skip_self = ck.packed_sym.active and !ck.packed_sym.flat_active and !ck.record and
        ck.env.constraints.items.len == 0 and ck.env.action_constraints.items.len == 0;
    const use_seen = fast_safety and !self.seen_disabled;
    if (use_seen and self.seen_fp_cache.len == 0) try self.ensure_seen_fp_cache();
    const use_raw_dedup = ck.packed_sym.general != null and !ck.record and
        ck.evidence == null and total >= 2 and gb_imp_eval.can_dedup_raw_parent(ck);
    var dedup: gb_imp_eval.ParentRawDedup = .{};
    const dedup_ptr: ?*gb_imp_eval.ParentRawDedup = if (use_raw_dedup) &dedup else null;
    var base: usize = 0;
    while (base < total) : (base += batch_cap) {
        const count = @min(batch_cap, total - base);
        const n_pf = try fill_packed_batch_keys(
            self,
            ck,
            afps,
            afps_fast,
            sid,
            cur_slots,
            cur_acc,
            base,
            count,
            fast_safety,
            skip_self,
            use_seen,
            dedup_ptr,
        );
        if (afps_fast == null and n_pf >= 2) self.prefetch_fp_lanes(afps orelse &ck.fps, count);
        for (0..count) |j| {
            const ok = try self.process_one_batch_succ(
                ck,
                afps,
                afps_fast,
                ls,
                sid,
                cur_slots,
                self.packed_batch[j],
                base + j,
                succ_start,
                old_start,
            );
            if (!ok) return false;
        }
    }
    return true;
}

pub fn process_parent_packed(
    self: *GeneralWorker,
    ck: *const Checker,
    afps: ?*FpSet128,
    afps_fast: ?*const FastFpSet128,
    ls: *AtomicLevelSet,
    sid: u32,
    deadlock: bool,
) value.Error!bool {
    assert(ck.packed_active);
    assert(sid < ck.count());
    self.leaf_buf.next_parent();
    var clean_ok = false;
    defer {
        self.leaf_buf.clear_ephem();
        self.local_sym.clear_ephem();
        self.reset_temp_stage();
        if (clean_ok) maybe_reset_packed_scratch_env(self.env) else self.env.reset_scratch();
    }
    const cur_slots = ck.read_packed_row(sid, &self.cur_slots_buf);
    value.truncate_list(&self.packed_rows, 0);
    value.truncate_list(&self.acts, 0);
    self.stutter_count = 0;
    const exp_ok = self.expand_actions_packed(ck, cur_slots) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return false,
    };
    if (!exp_ok or (self.acts.items.len + self.stutter_count == 0 and deadlock)) {
        return false;
    }
    const succ_start: u32 = @intCast(self.packed_succs.items.len);
    const old_start: u32 = @intCast(self.packed_old_edges.items.len);
    const cur_acc: value.Fp128 = if (ck.packed_sym.active) .zero else ck.state_acc(sid);
    const batch_ok = try self.process_parent_packed_batch(
        ck,
        afps,
        afps_fast,
        ls,
        sid,
        cur_slots,
        cur_acc,
        succ_start,
        old_start,
    );
    if (!batch_ok) return false;
    const slen: u32 = @as(u32, @intCast(self.packed_succs.items.len)) - succ_start;
    const olen: u32 = @as(u32, @intCast(self.packed_old_edges.items.len)) - old_start;
    if (olen > 64 or slen > 64) self.had_high_deg = true;
    const gen_count = @as(u32, @intCast(self.acts.items.len)) + self.stutter_count +
        self.env.cdot_extra_generated;
    try self.parents.append(self.gpa, .{
        .sid = sid,
        .gen_count = gen_count,
        .succ_start = succ_start,
        .succ_len = slen,
        .old_start = old_start,
        .old_len = olen,
    });
    clean_ok = true;
    return true;
}

pub fn parent_has_old_edge(self: *const GeneralWorker, old_start: u32, old_id: u32) bool {
    assert(old_start <= self.packed_old_edges.items.len);
    const existing = self.packed_old_edges.items[old_start..];
    if (existing.len > 64) return false;
    for (existing) |oe| {
        if (oe.to == old_id) return true;
    }
    return false;
}

pub fn parent_has_staged_fp(self: *const GeneralWorker, succ_start: u32, fp: value.Fp128) bool {
    assert(succ_start <= self.packed_succs.items.len);
    const existing = self.packed_succs.items[succ_start..];
    if (existing.len > 64) return false;
    for (existing) |ps| {
        if (ps.fp.eql(fp)) return true;
    }
    return false;
}

pub fn stage_packed_edge_only(
    self: *GeneralWorker,
    ordinal: u32,
    ai: i32,
    succ_start: u32,
    fp_slot: u32,
    key: PackedFpKey,
) BfsError!bool {
    assert(self.initialized);
    assert(succ_start <= self.packed_succs.items.len);
    if (self.parent_has_staged_fp(succ_start, key.fp)) return true;
    try self.packed_succs.append(self.gpa, .{
        .ordinal = ordinal,
        .ai = ai,
        .old_id = no_parent,
        .fp_slot = fp_slot,
        .row_start = invalid,
        .has_local_leaf = false,
        .fp = key.fp,
        .acc = key.acc,
    });
    return true;
}

pub inline fn finish_atomic_succ_packed(
    self: *GeneralWorker,
    ck: *const Checker,
    comptime record: bool,
    afps: *FpSet128,
    sid: u32,
    s_slots: []const packed_row.LeafId,
    t_slots: []const packed_row.LeafId,
    key: PackedFpKey,
    cm: u64,
    dmask: packed_row.SlotMask,
    ai: i32,
    ordinal: u32,
    succ_start: u32,
    old_start: u32,
) value.Error!bool {
    const res = afps.atomic_insert_level(
        key.fp,
        sid,
        self.worker_count,
        &self.local_atomic_ins,
    );
    if (res == .inserted) {
        if (ck.worker_pool) |pool| pool.log_claimed_slot(self, res.inserted);
    }
    const unseen = res == .inserted or res == .table_full or
        (res == .cur_level and res.cur_level.need_stage);
    if (res == .table_full) self.had_table_full = true;
    if (!try self.check_succ_preds_packed(ck, s_slots, t_slots, cm, dmask, unseen, ai)) {
        return false;
    }
    if (!record and res != .table_full and ck.pure_state_constraints_only) {
        self.seen_cache_put(key.fp);
    }
    return switch (res) {
        .old_level => |old_id| blk: {
            if (record and !self.parent_has_old_edge(old_start, old_id)) {
                try self.packed_old_edges.append(self.gpa, .{ .to = old_id, .ai = ai });
            }
            break :blk true;
        },
        .cur_level => |cl| if (!cl.need_stage)
            (if (record)
                self.stage_packed_edge_only(ordinal, ai, succ_start, cl.slot, key)
            else
                true)
        else
            self.stage_packed_succ(ck, t_slots, dmask, ai, ordinal, cl.slot, key),
        .inserted => |slot| self.stage_packed_succ(ck, t_slots, dmask, ai, ordinal, slot, key),
        .table_full => if (record and self.parent_has_staged_fp(succ_start, key.fp))
            true
        else
            self.stage_packed_succ(ck, t_slots, dmask, ai, ordinal, no_parent, key),
    };
}

pub fn process_succ_packed_record_atomic(
    self: *GeneralWorker,
    ck: *const Checker,
    afps: *FpSet128,
    sid: u32,
    s_slots: []const packed_row.LeafId,
    t_slots: []const packed_row.LeafId,
    key: PackedFpKey,
    cm: u64,
    dmask: packed_row.SlotMask,
    ai: i32,
    ordinal: u32,
    succ_start: u32,
    old_start: u32,
) value.Error!bool {
    assert(ck.record);
    assert(!ck.packed_sym.active);
    assert(afps.ids.len == afps.capacity());
    assert(s_slots.len == ck.packed_schema.total_slots);
    assert(t_slots.len == s_slots.len);
    const in_model = (try self.check_constraints_packed(ck, s_slots, t_slots, cm, dmask)) orelse
        return false;
    if (!in_model) return self.check_succ_preds_packed(ck, s_slots, t_slots, cm, dmask, true, ai);
    return self.finish_atomic_succ_packed(
        ck,
        true,
        afps,
        sid,
        s_slots,
        t_slots,
        key,
        cm,
        dmask,
        ai,
        ordinal,
        succ_start,
        old_start,
    );
}

pub fn process_succ_packed_record(
    self: *GeneralWorker,
    ck: *const Checker,
    ls: *AtomicLevelSet,
    sid: u32,
    s_slots: []const packed_row.LeafId,
    t_slots: []const packed_row.LeafId,
    key: PackedFpKey,
    cm: u64,
    dmask: packed_row.SlotMask,
    ai: i32,
    ordinal: u32,
    succ_start: u32,
    old_start: u32,
) value.Error!bool {
    assert(ck.record);
    assert(ls.active);
    assert(s_slots.len == ck.packed_schema.total_slots);
    assert(t_slots.len == s_slots.len);
    const in_model = (try self.check_constraints_packed(ck, s_slots, t_slots, cm, dmask)) orelse
        return false;
    if (!in_model) return self.check_succ_preds_packed(ck, s_slots, t_slots, cm, dmask, true, ai);
    const keep_raw = ck.packed_sym.active;
    if (ck.fps.get(key.fp)) |old_id| {
        if (!try self.check_succ_preds_packed(ck, s_slots, t_slots, cm, dmask, false, ai)) {
            return false;
        }
        if (keep_raw) {
            return @import("general_bfs_worker_packed_succ.zig").stage_packed_succ_with_old(
                self,
                ck,
                t_slots,
                dmask,
                ai,
                ordinal,
                old_id,
                no_parent,
                key,
            );
        }
        if (!self.parent_has_old_edge(old_start, old_id)) {
            try self.packed_old_edges.append(self.gpa, .{ .to = old_id, .ai = ai });
        }
        return true;
    }
    const lh = ls.lookup(key.fp, sid);
    if (lh.hit) {
        if (!try self.check_succ_preds_packed(ck, s_slots, t_slots, cm, dmask, lh.need_stage, ai)) {
            return false;
        }
        if (!keep_raw and !lh.need_stage) {
            return self.stage_packed_edge_only(ordinal, ai, succ_start, no_parent, key);
        }
        return self.stage_packed_succ(ck, t_slots, dmask, ai, ordinal, no_parent, key);
    }
    if (!try self.check_succ_preds_packed(ck, s_slots, t_slots, cm, dmask, true, ai)) return false;
    if (!ls.insert_ok(key.fp, sid) and !keep_raw) {
        return self.stage_packed_edge_only(ordinal, ai, succ_start, no_parent, key);
    }
    return self.stage_packed_succ(ck, t_slots, dmask, ai, ordinal, no_parent, key);
}
