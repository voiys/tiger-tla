//! Shared packed evaluation: packed predicates and packed action expansion.
const ast = @import("ast.zig");
const std = @import("std");
const assert = std.debug.assert;
const dispatch_mod = @import("general_bfs_dispatch.zig");
const eval = @import("eval.zig");
const fast_fpset_mod = @import("general_bfs_fast_fpset.zig");
const general_ir = @import("general_ir.zig");
const inc_packed_mod = @import("general_bfs_inc_packed.zig");
const intern = @import("intern.zig");
const packed_row = @import("packed_row.zig");
const value = @import("value.zig");
const ValueId = value.ValueId;
const Pred = eval.Pred;
const invalid = intern.invalid_id;
const mix128 = fast_fpset_mod.mix128;
const materialize_row_buf = dispatch_mod.materialize_row_buf;
const PackedFpKey = dispatch_mod.PackedFpKey;
const LeafPredCache = dispatch_mod.LeafPredCache;
const eval_clauses_packed = inc_packed_mod.eval_clauses_packed;

const gb_checker = @import("general_bfs_checker.zig");
const gb_psym = @import("general_bfs_psym.zig");
const general_bfs = @import("general_bfs.zig");
const gb_shared_eval = @import("general_bfs_shared_eval.zig");
const gb_sym_util = @import("general_bfs_sym_util.zig");
const gb_worker = @import("general_bfs_worker.zig");
const Checker = gb_checker.Checker;
const BfsError = general_bfs.BfsError;
const PackedSymPlan = gb_psym.PackedSymPlan;
const SharedEval = gb_shared_eval.SharedEval;
const WorkerLocalSym = gb_sym_util.WorkerLocalSym;
const GeneralWorker = gb_worker.GeneralWorker;

const PackedExpCtx = SharedEval.PackedExpCtx;

pub inline fn eval_pred_packed_with(
    self: anytype,
    p: Pred,
    cp: ?general_ir.CompiledPred,
    packed_entry: u32,
    pctx: *general_ir.PackedExecCtx,
    cur_buf: *[packed_row.max_vars]ValueId,
    nxt_buf: *[packed_row.max_vars]ValueId,
) value.Error!bool {
    assert(p.node != invalid);
    assert(pctx.schema.active);
    if (try self.eval_packed_compiled(p, cp, packed_entry, pctx)) |b| return b;
    const cur_row = try materialize_row_buf(
        pctx.schema,
        pctx.leaves,
        pctx.wbuf,
        &self.env.pool,
        pctx.cur_slots,
        cur_buf,
    );
    const nxt_row: ?[]const ValueId = if (pctx.nxt_slots) |ns|
        try materialize_row_buf(
            pctx.schema,
            pctx.leaves,
            pctx.wbuf,
            &self.env.pool,
            ns,
            nxt_buf,
        )
    else
        null;
    self.eval_fallbacks += 1;
    if (nxt_row) |t| return self.vm.ast_endpoints.eval_pair(self.env, p, cur_row, t);
    return self.env.eval_pred(p, cur_row, nxt_row);
}

pub inline fn first_false_packed_idx(
    self: anytype,
    preds: []const Pred,
    compiled: []const general_ir.CompiledPred,
    packed_entries: []const u32,
    pred_slot_masks: []const packed_row.SlotMask,
    pctx: *general_ir.PackedExecCtx,
    s_slots: ?[]const packed_row.LeafId,
    range_cache: ?*const packed_row.LeafRangeCache,
    pred_cache: ?*const LeafPredCache,
    changed_mask: u64,
    dirty_mask: packed_row.SlotMask,
    comptime has_preserve: bool,
    preserve_mask: u64,
) value.Error!?usize {
    assert(preds.len <= std.math.maxInt(u32));
    assert(pctx.schema.active);
    for (preds, 0..) |p, k| {
        if (comptime has_preserve) {
            if (preserve_mask != 0 and k < 64 and
                preserve_mask & (@as(u64, 1) << @intCast(k)) != 0) continue;
        }
        if (pred_cache) |pc| {
            if (pc.can_skip_guarded_inv(k, p.node, pctx.cur_slots)) continue;
        }
        const cp: ?general_ir.CompiledPred = if (k < compiled.len) compiled[k] else null;
        const pe = if (k < packed_entries.len) packed_entries[k] else general_ir.invalid_pc;
        const pm: ?packed_row.SlotMask = if (k < pred_slot_masks.len)
            pred_slot_masks[k]
        else
            null;
        if (try eval_pred_packed_inc_fast(
            self,
            p,
            cp,
            pctx,
            s_slots,
            pm,
            range_cache,
            pred_cache,
            changed_mask,
            dirty_mask,
        )) |ok| {
            if (!ok) return k;
            continue;
        }
        if (@TypeOf(self) == *GeneralWorker) {
            if (!try self.eval_compiled_pred_packed(p, cp, pe, pctx)) return k;
        } else {
            if (!try self.eval_pred_packed_master(p, cp, pe, pctx)) return k;
        }
    }
    return null;
}

inline fn compute_packed_sym_delta(
    self: anytype,
    schema: *const packed_row.PackedSchema,
    leaves: *const packed_row.PackedLeafPool,
    sym_plan: *const PackedSymPlan,
    wbuf: ?*const packed_row.WorkerLeafBuf,
    lsym: ?*const WorkerLocalSym,
    sid: u32,
    s_slots: []const packed_row.LeafId,
    t_slots: []const packed_row.LeafId,
) value.Error!gb_sym_util.PackedOrbitDelta {
    assert(sym_plan.active);
    assert(s_slots.len == schema.total_slots);
    if (sym_plan.view != null) {
        return @import("general_bfs_psym_view.zig").fingerprint_delta(
            self,
            schema,
            leaves,
            sym_plan,
            wbuf,
            lsym,
            sid,
            s_slots,
            t_slots,
        );
    }
    if (sym_plan.general != null) {
        return @import("general_bfs_psym_general.zig").fingerprint_delta(
            self,
            schema,
            leaves,
            sym_plan,
            wbuf,
            sid,
            s_slots,
            t_slots,
        );
    }
    return self.direct_sym.packed_orbit_delta_fp(
        &.{ .gpa = self.gpa, .pool = &self.env.pool, .leaves = leaves, .worker = wbuf },
        schema,
        sym_plan,
        lsym,
        sid,
        s_slots,
        t_slots,
    );
}

pub inline fn compute_packed_delta_key(
    self: anytype,
    schema: *const packed_row.PackedSchema,
    leaves: *const packed_row.PackedLeafPool,
    sym_plan: *const PackedSymPlan,
    wbuf: ?*const packed_row.WorkerLeafBuf,
    lsym: ?*const WorkerLocalSym,
    sid: u32,
    s_slots: []const packed_row.LeafId,
    t_slots: []const packed_row.LeafId,
    cur_acc: value.Fp128,
) value.Error!struct { key: PackedFpKey, cm: u64, dmask: packed_row.SlotMask } {
    assert(s_slots.len == schema.total_slots);
    assert(t_slots.len == s_slots.len);
    if (sym_plan.active) {
        const od = try compute_packed_sym_delta(
            self,
            schema,
            leaves,
            sym_plan,
            wbuf,
            lsym,
            sid,
            s_slots,
            t_slots,
        );
        return .{
            .key = .{ .fp = od.fp, .acc = .zero },
            .cm = od.changed_mask,
            .dmask = od.dirty_mask,
        };
    }
    const sf = packed_row.slot_fp_delta(schema, leaves, wbuf, s_slots, t_slots, cur_acc);
    return .{
        .key = .{ .fp = mix128(sf.acc), .acc = sf.acc },
        .cm = sf.changed_mask,
        .dmask = sf.dirty_mask,
    };
}

pub inline fn packed_exp_res(comptime is_master: bool) type {
    return if (is_master) Checker.MasterExpRes else bool;
}

pub inline fn packed_exp_err(comptime is_master: bool) type {
    return if (is_master) BfsError else value.Error;
}

pub inline fn packed_exp_ok(comptime is_master: bool) packed_exp_res(is_master) {
    return if (is_master) .ok else true;
}

pub inline fn packed_exp_mismatch(comptime is_master: bool) packed_exp_res(is_master) {
    return if (is_master) .shape_mismatch else false;
}

pub inline fn record_packed_mismatch(self: anytype, mask: u64) void {
    if (@TypeOf(self) != *Checker) self.packed_shape_mismatch = true;
    self.packed_mismatch_mask |= mask;
}

pub inline fn run_actions_packed_loop(
    self: anytype,
    ex: PackedExpCtx,
    p_entries: []const u32,
    n_acts: usize,
    bp: ?*general_ir.VmExec.PackedActionBatch,
) packed_exp_err(@TypeOf(self) == *Checker)!packed_exp_res(@TypeOf(self) == *Checker) {
    const is_master = @TypeOf(self) == *Checker;
    if (n_acts <= 64) {
        var active = ex.ck.packed_dispatch.compute_active_mask(ex.cur_slots, n_acts);
        if (bp) |b| if (general_ir.VmExec.batch_has_native_loop(b) and p_entries.len > 0) {
            return run_native_action_batch_core(self, ex, p_entries, b, &active);
        };
        while (active != 0) {
            const ai: usize = @intCast(@ctz(active));
            active &= active - 1;
            const r = try run_one_action_packed_core(self, ex, p_entries, ai, bp);
            if (if (is_master) r != .ok else !r) return r;
        }
        return packed_exp_ok(is_master);
    }
    for (0..n_acts) |ai| {
        if (ex.ck.packed_dispatch.should_skip(ai, ex.cur_slots)) continue;
        const r = try run_one_action_packed_core(self, ex, p_entries, ai, bp);
        if (if (is_master) r != .ok else !r) return r;
    }
    return packed_exp_ok(is_master);
}

pub fn expand_actions_packed_core(
    self: anytype,
    ex: PackedExpCtx,
) packed_exp_err(@TypeOf(self) == *Checker)!packed_exp_res(@TypeOf(self) == *Checker) {
    assert(ex.ck.packed_active);
    assert(ex.cur_slots.len == ex.ck.packed_schema.total_slots);
    var batch_opt = self.vm.prepare_action_batch(
        ex.cm,
        self.env,
        ex.pctx,
        self.n,
        &self.acts,
        ex.ck.can_fast_stutter(),
    );
    const bp: ?*general_ir.VmExec.PackedActionBatch = if (batch_opt != null)
        &batch_opt.?
    else
        null;
    return run_actions_packed_loop(
        self,
        ex,
        ex.ck.packed_code.action_entries,
        self.env.actions.items.len,
        bp,
    );
}

pub fn run_native_action_batch_core(
    self: anytype,
    ex: PackedExpCtx,
    p_entries: []const u32,
    bp: *general_ir.VmExec.PackedActionBatch,
    active: *u64,
) packed_exp_err(@TypeOf(self) == *Checker)!packed_exp_res(@TypeOf(self) == *Checker) {
    const is_master = @TypeOf(self) == *Checker;
    assert(ex.ck.packed_active);
    assert(p_entries.len > 0);
    while (active.* != 0) {
        const res = try general_ir.VmExec.exec_action_batch_mask(
            bp,
            p_entries,
            active,
            ex.stutter_out,
        );
        const r = switch (res) {
            .done => return packed_exp_ok(is_master),
            .uncompiled_ai => |ai| try run_one_action_packed_core(self, ex, p_entries, ai, bp),
            .fallback_ai => |ai| blk: {
                if (ex.pctx.shape_mismatch) {
                    record_packed_mismatch(self, ex.pctx.mismatch_var_mask);
                    return packed_exp_mismatch(is_master);
                }
                break :blk try expand_action_packed_fb_core(self, ex, ai);
            },
            .eval_failed => try expand_action_packed_fb_core(self, ex, bp.vm.jit_ctx.action_id),
        };
        if (if (is_master) r != .ok else !r) return r;
    }
    return packed_exp_ok(is_master);
}

pub inline fn run_one_action_packed_core(
    self: anytype,
    ex: PackedExpCtx,
    p_entries: []const u32,
    ai: usize,
    bp_opt: ?*general_ir.VmExec.PackedActionBatch,
) packed_exp_err(@TypeOf(self) == *Checker)!packed_exp_res(@TypeOf(self) == *Checker) {
    const is_master = @TypeOf(self) == *Checker;
    assert(ai < ex.cm.actions.len);
    assert(ex.ck.packed_active);
    const entry = if (ai < p_entries.len) p_entries[ai] else ex.cm.actions[ai].fast_body_entry;
    if (entry != general_ir.invalid_pc) {
        const ar = if (bp_opt) |bp|
            try general_ir.VmExec.exec_action_batch_one(bp, entry, @intCast(ai), ex.stutter_out)
        else
            try self.vm.exec_action_packed(
                ex.cm,
                entry,
                self.env,
                ex.pctx,
                self.n,
                &self.acts,
                @intCast(ai),
            );
        if (ex.pctx.shape_mismatch) {
            record_packed_mismatch(self, ex.pctx.mismatch_var_mask);
            return packed_exp_mismatch(is_master);
        }
        if (ar == .done) return packed_exp_ok(is_master);
    }
    return expand_action_packed_fb_core(self, ex, @intCast(ai));
}

pub noinline fn expand_action_packed_fb_core(
    self: anytype,
    ex: PackedExpCtx,
    ai: u32,
) packed_exp_err(@TypeOf(self) == *Checker)!packed_exp_res(@TypeOf(self) == *Checker) {
    if (@TypeOf(self) == *Checker) {
        return self.expand_action_packed_master_fb(ex, ai);
    }
    assert(ex.stream == null);
    assert(!ex.defer_stream);
    return self.expand_action_packed_fallback(ex.ck, ai, ex.cur_slots, ex.interner);
}

pub fn pack_fb_rows_core(
    self: anytype,
    ck: *const Checker,
    sid: u32,
    acts_before: usize,
    interner: packed_row.LeafInterner,
) packed_exp_err(@TypeOf(self) == *Checker)!packed_exp_res(@TypeOf(self) == *Checker) {
    assert(ck.packed_active);
    assert(self.acts.items.len >= acts_before);
    return pack_fb_rows_from_core(self, ck, sid, acts_before, 0, interner);
}

/// Packs the interpreted successors `rows[first..]` (those of `acts[acts_before + first..]`)
/// onto `packed_rows`.
pub fn pack_fb_rows_from_core(
    self: anytype,
    ck: *const Checker,
    sid: u32,
    acts_before: usize,
    first: usize,
    interner: packed_row.LeafInterner,
) packed_exp_err(@TypeOf(self) == *Checker)!packed_exp_res(@TypeOf(self) == *Checker) {
    const is_master = @TypeOf(self) == *Checker;
    assert(ck.packed_active);
    assert(self.acts.items.len >= acts_before + first);
    const added = self.acts.items.len - acts_before;
    const stride: usize = ck.packed_schema.total_slots;
    const n = self.n;
    var k: usize = first;
    while (k < added) : (k += 1) {
        const dst_start = self.packed_rows.items.len;
        try self.packed_rows.resize(self.gpa, dst_start + stride);
        const dst = self.packed_rows.items[dst_start..][0..stride];
        const r = self.rows.items[k * n .. (k + 1) * n];
        const res = try pack_row_core(self, ck, sid, r, dst, interner);
        if (if (is_master) res != .ok else !res) return res;
    }
    return packed_exp_ok(is_master);
}

/// Packs one successor row `r` into `dst`.
pub fn pack_row_core(
    self: anytype,
    ck: *const Checker,
    sid: u32,
    r: []const ValueId,
    dst: []packed_row.LeafId,
    interner: packed_row.LeafInterner,
) packed_exp_err(@TypeOf(self) == *Checker)!packed_exp_res(@TypeOf(self) == *Checker) {
    const is_master = @TypeOf(self) == *Checker;
    assert(r.len == self.n);
    assert(dst.len == ck.packed_schema.total_slots);
    var vi: u16 = 0;
    while (vi < self.n) : (vi += 1) {
        const st = ck.packed_schema.var_slot_start[vi];
        const cnt = ck.packed_schema.var_slot_count[vi];
        packed_row.pack_node(
            &ck.packed_schema,
            interner,
            &self.env.pool,
            ck.packed_schema.var_roots[vi],
            r[vi],
            dst[st..][0..cnt],
        ) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.ShapeMismatch => {
                record_packed_mismatch(self, @as(u64, 1) << @intCast(vi));
                return packed_exp_mismatch(is_master);
            },
            error.LeafTableFull => {
                if (!is_master) self.packed_shape_mismatch = true;
                return packed_exp_mismatch(is_master);
            },
            error.EvalFailed => {
                if (is_master) {
                    return .{
                        .eval_err = try self.spec_eval_failure(error.EvalFailed, "", sid, null, -1),
                    };
                }
                return error.EvalFailed;
            },
        };
    }
    return packed_exp_ok(is_master);
}

pub inline fn eval_pred_packed_inc_fast(
    self: anytype,
    p: Pred,
    cp: ?general_ir.CompiledPred,
    pctx: *general_ir.PackedExecCtx,
    s_slots: ?[]const packed_row.LeafId,
    pred_slot_mask: ?packed_row.SlotMask,
    range_cache: ?*const packed_row.LeafRangeCache,
    pred_cache: ?*const LeafPredCache,
    changed_mask: u64,
    dirty_mask: packed_row.SlotMask,
) value.Error!?bool {
    const ss = s_slots orelse return null;
    const ci = cp orelse return null;
    if (ci.source_node != p.node) return null;
    if (ci.history_idx != general_ir.invalid_u16 and pctx.parent_invariant_verified) {
        const plan = &self.env.compiled.histories[ci.history_idx];
        if (try self.history.holds_packed(&self.env.pool, plan, pctx, ss)) return true;
        return null;
    }
    if (!ci.masks_closed or !ci.is_pure_total) return null;
    if (ci.all_covered or (changed_mask & ci.read_cur_mask) == 0) return true;
    if (pred_slot_mask) |psm| {
        if (packed_row.slot_mask_disjoint(dirty_mask, psm)) return true;
    }
    if (ci.clause_len == 0) return null;
    const r = try eval_clauses_packed(
        &self.vm,
        self.env,
        ci,
        pctx,
        ss,
        range_cache,
        pred_cache,
        changed_mask,
        dirty_mask,
    );
    return switch (r) {
        .hold => true,
        .violated => false,
        .fallback => null,
    };
}

pub inline fn eval_packed_compiled(
    self: anytype,
    p: Pred,
    cp: ?general_ir.CompiledPred,
    packed_entry: u32,
    pctx: *general_ir.PackedExecCtx,
) value.Error!?bool {
    assert(p.node != invalid);
    assert(pctx.schema.active);
    if (cp) |ci| {
        const entry = if (pctx.code != null and packed_entry != general_ir.invalid_pc)
            packed_entry
        else
            ci.entry;
        if (ci.source_node == p.node and entry != general_ir.invalid_pc) {
            var saved_code: ?[]const general_ir.Inst = null;
            var saved_spans: ?[]const ast.NodeId = null;
            if (pctx.code != null and packed_entry == general_ir.invalid_pc) {
                saved_code = pctx.code;
                saved_spans = pctx.spans;
                pctx.code = null;
                pctx.spans = null;
            }
            defer if (saved_code != null) {
                pctx.code = saved_code;
                pctx.spans = saved_spans;
            };
            const res = try self.vm.eval_pred_packed_auto(
                &self.env.compiled,
                ci,
                entry,
                self.env,
                pctx,
            );
            switch (res) {
                .ok => |b| return b,
                .fallback, .eval_failed => {},
            }
        }
    }
    return null;
}
