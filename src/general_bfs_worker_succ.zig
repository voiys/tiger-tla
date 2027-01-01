//! Worker unpacked successor processing, POR and seen-set probes.
const std = @import("std");
const assert = std.debug.assert;
const fpset_mod = @import("general_bfs_fpset.zig");
const frontier_mod = @import("general_bfs_frontier.zig");
const general_ir = @import("general_ir.zig");
const intern = @import("intern.zig");
const packed_row = @import("packed_row.zig");
const por = @import("por.zig");
const value = @import("value.zig");
const ValueId = value.ValueId;
const none = value.none;
const invalid = intern.invalid_id;
const no_parent = fpset_mod.no_parent;
const AtomicLevelSet = frontier_mod.AtomicLevelSet;

const gb_checker = @import("general_bfs_checker.zig");
const gb_worker = @import("general_bfs_worker.zig");
const general_bfs = @import("general_bfs.zig");
const Checker = gb_checker.Checker;
const FpSet128 = general_bfs.FpSet128;
const GeneralWorker = gb_worker.GeneralWorker;

const WorkerPorAttempt = GeneralWorker.WorkerPorAttempt;
const WorkerInternCtx = GeneralWorker.WorkerInternCtx;

fn finish_worker_por_candidate(
    self: *GeneralWorker,
    ck: *const Checker,
    sid: u32,
    full_level_end: u32,
    cur: []const ValueId,
) value.Error!WorkerPorAttempt {
    assert(cur.len == self.n);
    assert(self.acts.items.len > 0);
    const n = self.n;
    var k: usize = 0;
    while (k < self.acts.items.len) : (k += 1) {
        const t = self.rows.items[k * n .. (k + 1) * n];
        const ai: i32 = @intCast(self.acts.items[k]);
        const key = self.fingerprint_succ(ck, sid, cur, t, ai) catch |err| {
            return if (err == error.OutOfMemory) error.OutOfMemory else .failed_parent;
        };
        const hit = self.probe_frozen(ck, t, key) catch |err| {
            return if (err == error.OutOfMemory) error.OutOfMemory else .failed_parent;
        };
        if (hit != null and hit.? < full_level_end) return .empty_or_c3_fail;
        try self.por_keys.append(self.gpa, key);
    }
    const succ_start: u32 = @intCast(self.succs.items.len);
    k = 0;
    while (k < self.acts.items.len) : (k += 1) {
        const t = self.rows.items[k * n .. (k + 1) * n];
        const ai: i32 = @intCast(self.acts.items[k]);
        if (!try self.check_succ_preds(ck, cur, t, ai, true)) return .failed_parent;
        const ok = try self.stage_pending_succ(
            ck,
            t,
            ai,
            self.por_ords.items[k],
            no_parent,
            no_parent,
            self.por_keys.items[k],
        );
        if (!ok) return .failed_parent;
    }
    try self.parents.append(self.gpa, .{
        .sid = sid,
        .gen_count = @intCast(self.acts.items.len),
        .succ_start = succ_start,
        .succ_len = @as(u32, @intCast(self.succs.items.len)) - succ_start,
        .por_ample = true,
    });
    return .committed;
}

pub fn try_worker_por_component(
    self: *GeneralWorker,
    ck: *const Checker,
    sid: u32,
    full_level_end: u32,
    cur: []const ValueId,
    comp_idx: u16,
) value.Error!WorkerPorAttempt {
    assert(cur.len == self.n);
    assert(ck.por_plan.active());
    value.truncate_list(&self.rows, 0);
    value.truncate_list(&self.acts, 0);
    value.truncate_list(&self.por_ords, 0);
    value.truncate_list(&self.por_keys, 0);
    for (ck.por_plan.component_actions(comp_idx)) |ai| {
        self.expand_one_action(ai, cur, true) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return .failed_parent,
        };
    }
    if (self.acts.items.len == 0) return .empty_or_c3_fail;
    return finish_worker_por_candidate(self, ck, sid, full_level_end, cur);
}

fn try_worker_por_stubborn(
    self: *GeneralWorker,
    ck: *const Checker,
    sid: u32,
    full_level_end: u32,
    cur: []const ValueId,
) value.Error!WorkerPorAttempt {
    assert(cur.len == self.n);
    assert(ck.por_plan.mode == .stubborn);
    const sctx = ck.por_plan.stubborn_ctx();
    var tried: por.ActSet = .empty;
    var c3_tries: u8 = 0;
    for (ck.por_plan.stubborn_seeds) |seed| {
        if (tried.has(seed)) continue;
        const sres = por.compute_stubborn_set(sctx, &self.env.pool, cur, seed) orelse continue;
        value.truncate_list(&self.rows, 0);
        value.truncate_list(&self.acts, 0);
        value.truncate_list(&self.por_ords, 0);
        value.truncate_list(&self.por_keys, 0);
        var rem = sres.maybe_en;
        var mono_violated = false;
        while (rem.pop_first()) |ai| {
            const before = self.acts.items.len;
            self.expand_one_action(ai, cur, true) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return .failed_parent,
            };
            if (self.acts.items.len == before and ck.por_plan.action_has_mono_read[ai]) {
                if (!ck.por_plan.read_writers[ai].is_subset_of(sres.t_set)) {
                    mono_violated = true;
                    break;
                }
            }
        }
        tried.union_with(sres.maybe_en);
        if (mono_violated or self.acts.items.len == 0) continue;
        switch (try finish_worker_por_candidate(self, ck, sid, full_level_end, cur)) {
            .empty_or_c3_fail => {
                c3_tries += 1;
                if (c3_tries >= 2) break;
            },
            .committed => return .committed,
            .failed_parent => return .failed_parent,
        }
    }
    return .empty_or_c3_fail;
}

pub inline fn process_staged_succs(
    self: *GeneralWorker,
    ck: *const Checker,
    afps: ?*FpSet128,
    lset: ?*AtomicLevelSet,
    sid: u32,
    cur: []const ValueId,
    comptime use_por_ords: bool,
    extra_gen: u32,
) value.Error!bool {
    const succ_start: u32 = @intCast(self.succs.items.len);
    const n = self.n;
    var self_staged = false;
    var k: usize = 0;
    while (k < self.acts.items.len) : (k += 1) {
        const t = self.rows.items[k * n .. (k + 1) * n];
        const ai: i32 = @intCast(self.acts.items[k]);
        const ord: u32 = if (use_por_ords) self.por_ords.items[k] else @intCast(k);
        if (!try self.process_succ(
            ck,
            afps,
            lset,
            sid,
            cur,
            t,
            ai,
            ord,
            succ_start,
            &self_staged,
        )) {
            return false;
        }
    }
    try self.parents.append(self.gpa, .{
        .sid = sid,
        .gen_count = @as(u32, @intCast(self.acts.items.len)) + extra_gen,
        .succ_start = succ_start,
        .succ_len = @as(u32, @intCast(self.succs.items.len)) - succ_start,
        .por_ample = false,
    });
    return true;
}

pub fn process_parent_por(
    self: *GeneralWorker,
    ck: *const Checker,
    sid: u32,
    full_level_end: u32,
    cur: []const ValueId,
    deadlock: bool,
) value.Error!bool {
    assert(cur.len == self.n);
    assert(ck.por_plan.active());
    if (ck.por_plan.mode == .stubborn) {
        switch (try try_worker_por_stubborn(self, ck, sid, full_level_end, cur)) {
            .empty_or_c3_fail => {},
            .committed => return true,
            .failed_parent => return false,
        }
    } else {
        for (ck.por_plan.ample_order) |comp_idx| {
            switch (try self.try_worker_por_component(ck, sid, full_level_end, cur, comp_idx)) {
                .empty_or_c3_fail => {},
                .committed => return true,
                .failed_parent => return false,
            }
        }
    }
    value.truncate_list(&self.rows, 0);
    value.truncate_list(&self.acts, 0);
    value.truncate_list(&self.por_ords, 0);
    for (self.env.actions.items, 0..) |_, ai| {
        self.expand_one_action(@intCast(ai), cur, true) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return false,
        };
    }
    if (self.acts.items.len == 0 and deadlock) return false;
    return self.process_staged_succs(ck, null, null, sid, cur, true, 0);
}

pub fn process_parent(
    self: *GeneralWorker,
    ck: *const Checker,
    afps: ?*FpSet128,
    lset: ?*AtomicLevelSet,
    sid: u32,
    full_level_end: u32,
    deadlock: bool,
) value.Error!bool {
    assert(sid < ck.count());
    assert(self.initialized);
    defer {
        self.perm_memo.clear();
        self.reset_temp_stage();
        self.env.reset_scratch();
    }
    const cur = ck.row(sid);
    if (ck.por_plan.active()) {
        return self.process_parent_por(ck, sid, full_level_end, cur, deadlock);
    }
    value.truncate_list(&self.rows, 0);
    value.truncate_list(&self.acts, 0);
    self.expand_actions(cur) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return false,
    };
    if (self.acts.items.len == 0 and deadlock) return false;
    return self.process_staged_succs(
        ck,
        afps,
        lset,
        sid,
        cur,
        false,
        self.env.cdot_extra_generated,
    );
}

pub fn parent_has_staged(
    self: *const GeneralWorker,
    succ_start: u32,
    old_id: u32,
    fp: value.Fp128,
) bool {
    assert(succ_start <= self.succs.items.len);
    const slice = self.succs.items[succ_start..];
    if (slice.len > 32) return false;
    if (old_id != no_parent) {
        for (slice) |ps| if (ps.old_id == old_id) return true;
    } else {
        for (slice) |ps| if (ps.old_id == no_parent and ps.fp.eql(fp)) return true;
    }
    return false;
}

pub fn process_self_succ(
    self: *GeneralWorker,
    ck: *const Checker,
    sid: u32,
    s: []const ValueId,
    t: []const ValueId,
    ai: i32,
    ordinal: u32,
    self_staged: *bool,
) value.Error!bool {
    assert(s.len == self.n);
    assert(t.len == self.n);
    assert(sid < ck.count());
    const env = self.env;
    if (env.action_constraints.items.len > 0) {
        const in_model = self.all_hold_compiled(
            env.action_constraints.items,
            env.compiled.action_constraints,
            s,
            t,
            null,
        ) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else false;
        if (!in_model) return true;
    }
    if (env.implied_actions.items.len > 0) {
        if (!try self.check_succ_preds(ck, s, t, ai, false)) return false;
    }
    if (!ck.record) return true;
    if (!ck.opts.wants_exact_graph()) {
        if (self_staged.*) return true;
        self_staged.* = true;
    }
    try self.succs.append(self.gpa, .{
        .ordinal = ordinal,
        .ai = ai,
        .old_id = sid,
        .fp = .zero,
        .acc = .zero,
        .best_perm = 0,
        .row_start = 0,
        .view_val = none,
        .canon_start = 0,
    });
    return true;
}

pub fn check_succ_constraints(
    self: *GeneralWorker,
    s: []const ValueId,
    t: []const ValueId,
    in_model: *bool,
) value.Error!bool {
    assert(s.len == self.n);
    assert(t.len == self.n);
    assert(in_model.*);
    const env = self.env;
    if (env.constraints.items.len > 0) {
        in_model.* = self.all_hold_compiled(
            env.constraints.items,
            env.compiled.constraints,
            t,
            null,
            s,
        ) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else false;
    }
    if (in_model.* and env.action_constraints.items.len > 0) {
        in_model.* = self.all_hold_compiled(
            env.action_constraints.items,
            env.compiled.action_constraints,
            s,
            t,
            null,
        ) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else false;
    }
    return true;
}

pub fn process_succ(
    self: *GeneralWorker,
    ck: *const Checker,
    afps: ?*FpSet128,
    lset: ?*AtomicLevelSet,
    sid: u32,
    s: []const ValueId,
    t: []const ValueId,
    ai: i32,
    ordinal: u32,
    succ_start: u32,
    self_staged: *bool,
) value.Error!bool {
    assert(s.len == self.n);
    assert(t.len == self.n);
    assert(sid < ck.count());
    if (ck.evidence) |e| e.observe(&self.env.pool, sid, s, t);
    if ((!ck.has_symmetry() or (ck.direct_sym.active() and !ck.record)) and
        ck.env.view == null and !ck.exact_keys_active() and ck.hooks == null and
        std.mem.eql(ValueId, s, t))
    {
        return self.process_self_succ(ck, sid, s, t, ai, ordinal, self_staged);
    }
    var in_model = true;
    if (!try self.check_succ_constraints(s, t, &in_model)) return false;
    var old_id: u32 = no_parent;
    var key: Checker.StateKey = .{ .fp = .zero };
    if (in_model) {
        key = self.fingerprint_succ(ck, sid, s, t, ai) catch |err| {
            return if (err == error.OutOfMemory) error.OutOfMemory else false;
        };
        if (afps) |af| {
            return self.process_succ_atomic_fp(ck, af, sid, s, t, ai, ordinal, key);
        }
        const hit = self.probe_frozen(ck, t, key) catch |err| {
            return if (err == error.OutOfMemory) error.OutOfMemory else false;
        };
        old_id = hit orelse no_parent;
    }
    if (in_model and old_id == no_parent) {
        if (lset) |ls| {
            if (ls.active) {
                return self.process_succ_level_set(
                    ck,
                    ls,
                    sid,
                    s,
                    t,
                    ai,
                    ordinal,
                    succ_start,
                    key,
                );
            }
        }
    }
    const unseen = !in_model or old_id == no_parent;
    if (!try self.check_succ_preds(ck, s, t, ai, unseen)) return false;
    if (!in_model) return true;
    if (!ck.record and old_id != no_parent) return true;
    if (ck.record and !ck.has_symmetry() and !ck.opts.wants_exact_graph() and
        ck.env.view == null and !ck.exact_keys_active() and old_id != no_parent and
        self.parent_has_staged(succ_start, old_id, key.fp))
    {
        return true;
    }
    return self.stage_pending_succ(ck, t, ai, ordinal, old_id, no_parent, key);
}

pub fn process_succ_atomic_fp(
    self: *GeneralWorker,
    ck: *const Checker,
    afps: *FpSet128,
    sid: u32,
    s: []const ValueId,
    t: []const ValueId,
    ai: i32,
    ordinal: u32,
    key: Checker.StateKey,
) value.Error!bool {
    assert(!ck.record);
    assert(!ck.exact_keys_active());
    assert(s.len == self.n);
    assert(t.len == self.n);
    switch (afps.atomic_lookup(key.fp, sid)) {
        .old_level => return self.check_succ_preds(ck, s, t, ai, false),
        .cur_level => |cl| {
            if (!try self.check_succ_preds(ck, s, t, ai, cl.need_stage)) return false;
            if (!cl.need_stage) return true;
            return self.stage_pending_succ(ck, t, ai, ordinal, no_parent, cl.slot, key);
        },
        .miss => {},
    }
    if (!try self.check_succ_preds(ck, s, t, ai, true)) return false;
    return switch (afps.atomic_insert_level(
        key.fp,
        sid,
        self.worker_count,
        &self.local_atomic_ins,
    )) {
        .old_level => true,
        .cur_level => |cl| if (!cl.need_stage)
            true
        else
            self.stage_pending_succ(ck, t, ai, ordinal, no_parent, cl.slot, key),
        .inserted => |slot| self.stage_pending_succ(ck, t, ai, ordinal, no_parent, slot, key),
        .table_full => self.stage_pending_succ(ck, t, ai, ordinal, no_parent, no_parent, key),
    };
}

pub fn process_succ_level_set(
    self: *GeneralWorker,
    ck: *const Checker,
    ls: *AtomicLevelSet,
    sid: u32,
    s: []const ValueId,
    t: []const ValueId,
    ai: i32,
    ordinal: u32,
    succ_start: u32,
    key: Checker.StateKey,
) value.Error!bool {
    assert(ls.active);
    assert(s.len == self.n);
    assert(t.len == self.n);
    assert((!ck.has_symmetry() or ck.direct_sym.active()));
    assert(self.env.view == null);
    const lh = ls.lookup(key.fp, sid);
    if (lh.hit) {
        if (!try self.check_succ_preds(ck, s, t, ai, lh.need_stage)) return false;
        if (!lh.need_stage) {
            try self.note_seen_succ(ck, key, ai, ordinal, succ_start);
            return true;
        }
        return self.stage_pending_succ(ck, t, ai, ordinal, no_parent, no_parent, key);
    }
    if (!try self.check_succ_preds(ck, s, t, ai, true)) return false;
    if (!ls.insert_ok(key.fp, sid)) {
        try self.note_seen_succ(ck, key, ai, ordinal, succ_start);
        return true;
    }
    return self.stage_pending_succ(ck, t, ai, ordinal, no_parent, no_parent, key);
}

/// A successor already in the level set: record its graph edge once per parent, if kept.
pub inline fn note_seen_succ(
    self: *GeneralWorker,
    ck: *const Checker,
    key: Checker.StateKey,
    ai: i32,
    ordinal: u32,
    succ_start: u32,
) value.Error!void {
    assert(succ_start <= self.succs.items.len);
    assert(self.succs.items.len < no_parent);
    if (!ck.record) return;
    if (!ck.opts.wants_exact_graph() and
        self.parent_has_staged(succ_start, no_parent, key.fp)) return;
    try self.succs.append(self.gpa, .{
        .ordinal = ordinal,
        .ai = ai,
        .old_id = no_parent,
        .fp = key.fp,
        .acc = key.acc,
        .best_perm = key.best_perm,
        .row_start = invalid,
        .view_val = none,
        .canon_start = 0,
    });
}

pub fn check_succ_preds(
    self: *GeneralWorker,
    ck: *const Checker,
    s: []const ValueId,
    t: []const ValueId,
    ai: i32,
    unseen: bool,
) value.Error!bool {
    assert(s.len == self.n);
    assert(t.len == self.n);
    const env = self.env;
    if (unseen) {
        const pins_act: ?general_ir.CompiledAction = if (ai >= 0 and
            @as(usize, @intCast(ai)) < env.compiled.actions.len)
            env.compiled.actions[@intCast(ai)]
        else
            null;
        const bad = self.any_false_compiled(
            env.invariants.items,
            env.compiled.invariants,
            t,
            null,
            s,
            pins_act,
            @import("general_bfs_smt_preserve.zig").mask(ck, ai, !ck.opts.continue_on_error),
        ) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else false;
        if (bad) return false;
    }
    if (env.implied_actions.items.len == 0) return true;
    const bad_act = self.any_false_compiled(
        env.implied_actions.items,
        env.compiled.implied_actions,
        s,
        t,
        null,
        null,
        0,
    ) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else false;
    return !bad_act;
}

pub fn stage_pending_succ(
    self: *GeneralWorker,
    ck: *const Checker,
    t: []const ValueId,
    ai: i32,
    ordinal: u32,
    old_id: u32,
    fp_slot: u32,
    key: Checker.StateKey,
) value.Error!bool {
    assert(t.len == self.n);
    assert(old_id == no_parent or ck.record);
    const need_row = old_id == no_parent or (ck.record and ck.has_symmetry());
    const row_start: u32 = if (need_row)
        self.stage_row(t) catch |err| {
            return if (err == error.OutOfMemory) error.OutOfMemory else false;
        }
    else
        0;
    var view_val: ValueId = none;
    var canon_start: u32 = 0;
    if (old_id == no_parent and ck.exact_keys_active()) {
        if (self.env.view != null) {
            view_val = self.stage_value(key.view_val) catch |err| {
                return if (err == error.OutOfMemory) error.OutOfMemory else false;
            };
        } else if (ck.has_symmetry()) {
            canon_start = self.stage_row(key.canon_row) catch |err| {
                return if (err == error.OutOfMemory) error.OutOfMemory else false;
            };
        }
    }
    try self.succs.append(self.gpa, .{
        .ordinal = ordinal,
        .ai = ai,
        .old_id = old_id,
        .fp_slot = fp_slot,
        .fp = key.fp,
        .acc = key.acc,
        .best_perm = key.best_perm,
        .row_start = row_start,
        .view_val = view_val,
        .canon_start = canon_start,
    });
    return true;
}

pub inline fn append_worker_sym_orbit(
    ctx: *WorkerInternCtx,
    comptime ephem: bool,
    pool: *value.ValuePool,
    vid: ValueId,
) packed_row.PackError!void {
    if (ctx.w.direct_sym.small_m < 2) return;
    const ok = ctx.w.local_sym.append_orbit(
        ephem,
        ctx.w.gpa,
        &ctx.w.direct_sym,
        pool,
        vid,
    ) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return error.ShapeMismatch,
    };
    if (!ok) return error.ShapeMismatch;
    if (ephem) {
        assert(ctx.w.local_sym.ephem_orbs.items.len == ctx.w.leaf_buf.ephem_fps.items.len);
    } else {
        assert(ctx.w.local_sym.orbs.items.len == ctx.w.leaf_buf.vals.items.len);
    }
}

pub fn intern_sharded_for_worker(
    w: *GeneralWorker,
    leaves: *const packed_row.PackedLeafPool,
    pool: *value.ValuePool,
    vid: ValueId,
    vfp: value.Fp128,
) packed_row.PackError!packed_row.LeafId {
    const lid = leaves.intern_sharded_worker(
        w.gpa,
        pool,
        w.shard_id,
        vid,
        vfp,
        w.worker_count,
        &w.local_leaf_ins,
    ) catch |err| switch (err) {
        error.IndexFull => {
            w.had_leaf_index_full = true;
            return error.LeafTableFull;
        },
        else => |e| return e,
    };
    if (packed_row.is_shard_leaf(lid) and leaves.shard_val_or_none(lid) == none) {
        try w.leaf_buf.record_live_shard(w.gpa, lid, vid);
    }
    return lid;
}

pub fn intern_leaf_worker_cb(
    ctx_ptr: *anyopaque,
    pool: *value.ValuePool,
    vid: ValueId,
) packed_row.PackError!packed_row.LeafId {
    const ctx: *WorkerInternCtx = @ptrCast(@alignCast(ctx_ptr));
    assert(vid != none);
    assert(ctx.w.initialized);
    if (!value.ValuePool.is_scratch(vid) and vid < ctx.leaves.perm_to_leaf.items.len) {
        const lid = ctx.leaves.perm_to_leaf.items[vid];
        if (lid != packed_row.leaf_none) return lid;
    }
    const ev = pool.get(vid);
    if (!ev.fin or ev.tag == .lazy_fcn or ev.tag == .filter_set or ev.tag == .undef) {
        return error.ShapeMismatch;
    }
    const vfp = try pool.value_fp(vid);
    const can_stage = value.ValuePool.is_scratch(vid) and
        ctx.w.leaf_buf.ephem_fps.items.len < packed_row.WorkerLeafBuf.ephem_limit;
    if (ctx.leaves.sharded_active()) {
        if (try ctx.w.leaf_buf.find_ephem(pool, vid, vfp)) |lid| return lid;
        if (can_stage) {
            return ctx.w.leaf_buf.append_ephem(ctx.w.gpa, vid, vfp);
        }
        return intern_sharded_for_worker(ctx.w, ctx.leaves, pool, vid, vfp);
    }
    if (try ctx.leaves.lookup_frozen_fp(pool, vid, vfp)) |lid| return lid;
    if (try ctx.w.leaf_buf.find_local(pool, &ctx.w.kept_arena, vid, vfp)) |lid| return lid;
    if (try ctx.w.leaf_buf.find_ephem(pool, vid, vfp)) |lid| return lid;
    if (can_stage) {
        const lid = try ctx.w.leaf_buf.append_ephem(ctx.w.gpa, vid, vfp);
        if (!ctx.defer_orbits) try append_worker_sym_orbit(ctx, true, pool, vid);
        return lid;
    }
    const staged = if (value.ValuePool.is_scratch(vid))
        try ctx.w.stage_value(vid)
    else
        vid;
    const lid = try ctx.w.leaf_buf.append_local(ctx.w.gpa, staged, vid, vfp);
    try append_worker_sym_orbit(ctx, false, pool, vid);
    return lid;
}
