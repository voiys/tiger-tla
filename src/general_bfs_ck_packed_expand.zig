//! Checker packed tables, master expansion and fast fingerprint sets.
const build_options = @import("build_options");
const std = @import("std");
const assert = std.debug.assert;
const dispatch_mod = @import("general_bfs_dispatch.zig");
const eval_entry = @import("eval_entry.zig");
const eval_types = @import("eval_types.zig");
const fast_fpset_mod = @import("general_bfs_fast_fpset.zig");
const fpset_mod = @import("general_bfs_fpset.zig");
const general_ir = @import("general_ir.zig");
const packed_row = @import("packed_row.zig");
const value = @import("value.zig");
const ValueId = value.ValueId;
const none = value.none;
const tag_byte = fpset_mod.tag_byte;
const match_byte = fpset_mod.match_byte;
const FastFpSet128 = fast_fpset_mod.FastFpSet128;
const mix128 = fast_fpset_mod.mix128;
const materialize_row_buf = dispatch_mod.materialize_row_buf;

const gb_checker = @import("general_bfs_checker.zig");
const gb_ck_packed_batch = @import("general_bfs_ck_packed_batch.zig");
const gb_common = @import("general_bfs_common.zig");
const gb_psym = @import("general_bfs_psym.zig");
const gb_shared_eval = @import("general_bfs_shared_eval.zig");
const gb_sym_util = @import("general_bfs_sym_util.zig");
const general_bfs = @import("general_bfs.zig");
const Checker = gb_checker.Checker;
const FastConSlot = gb_common.FastConSlot;
const maybe_reset_packed_scratch_env = gb_common.maybe_reset_packed_scratch_env;
const BfsError = general_bfs.BfsError;
const FpSet128 = general_bfs.FpSet128;
const PackedSymPlan = gb_psym.PackedSymPlan;
const SharedEval = gb_shared_eval.SharedEval;
const PackedStreamCtx = SharedEval.PackedStreamCtx;
const Failure = gb_sym_util.Failure;

const recent_fp_len = Checker.recent_fp_len;
const recent_fp_mask = Checker.recent_fp_mask;
const recent_fp_min_states = Checker.recent_fp_min_states;
const fast_fp_min_states = Checker.fast_fp_min_states;
const PackedExpandResult = Checker.PackedExpandResult;
const MasterInternCtx = Checker.MasterInternCtx;
const MasterExpRes = Checker.MasterExpRes;
const SuccRange = Checker.SuccRange;

pub fn init_packed_tables(self: *Checker) BfsError!void {
    assert(self.packed_active);
    assert(self.packed_schema.active);
    try self.packed_dispatch.init_slots(
        self.gpa,
        &self.packed_schema,
        &self.env.pool,
        self.env.compiled.actions,
    );
    self.packed_code = try general_ir.PackedCode.build(
        self.gpa,
        &self.env.compiled,
        &self.packed_schema,
        &self.env.pool,
        &self.env.def_cache,
    );
    self.shared_imp_memo.deinit(self.gpa);
    if (comptime general_ir.SharedImpMemo.supported) {
        if (self.opts.workers > 1 and self.packed_code.imp_proj_masks.len > 0) {
            var any_proj = false;
            for (self.packed_code.imp_proj_masks) |pm| {
                if (pm.active) {
                    any_proj = true;
                    break;
                }
            }
            if (any_proj) try self.shared_imp_memo.init(self.gpa);
        }
    }
    try self.leaf_pred_cache.init_clauses(
        self.gpa,
        &self.packed_schema,
        &self.env.pool,
        self.env.compiled.inv_clauses,
        &self.packed_code,
    );
    try self.leaf_pred_cache.init_inv_guards(
        self.gpa,
        &self.packed_schema,
        self.env,
        &self.packed_code,
    );
    try self.build_fast_con_slots();
    if (comptime build_options.enable_jit) {
        if (self.live_obs == null and !self.packed_code.jit_tried and
            self.leaf_pred_cache.entries.len > 0 and
            self.packed_leaves.val_ids.items.len >= 256)
        {
            try self.packed_code.ensure_jit(
                self.gpa,
                &self.env.compiled,
                &self.env.pool,
                &self.packed_schema,
            );
        }
    }
    const synced = try self.sync_leaf_range_cache();
    assert(synced);
}

pub fn build_fast_con_slots(self: *Checker) error{OutOfMemory}!void {
    assert(self.packed_active);
    assert(self.env.frozen);
    self.fast_constraints_only = false;
    self.fast_con_mask = packed_row.slot_mask_empty;
    if (self.fast_con_slots.len > 0) {
        self.gpa.free(self.fast_con_slots);
        self.fast_con_slots = &.{};
    }
    if (!self.pure_state_constraints_only or self.env.constraints.items.len == 0 or
        self.env.action_constraints.items.len > 0) return;
    var list: std.ArrayList(FastConSlot) = .empty;
    defer list.deinit(self.gpa);
    var mask = packed_row.slot_mask_empty;
    for (self.env.constraints.items, 0..) |c, i| {
        const ci = self.env.compiled.constraints[i];
        if (ci.source_node != c.node or !ci.masks_closed or !ci.is_pure_total) return;
        if (ci.all_covered) continue;
        if (ci.clause_len == 0) return;
        const clauses = self.env.compiled.inv_clauses[ci.clause_start..][0..ci.clause_len];
        for (clauses, 0..) |_, off| {
            const cid = ci.clause_start + @as(u32, @intCast(off));
            if (cid >= self.leaf_pred_cache.clause_to_row.len) return;
            const row_idx = self.leaf_pred_cache.clause_to_row[cid];
            if (row_idx == general_ir.invalid_u16) return;
            const ent = self.leaf_pred_cache.entries[row_idx];
            if (ent.single_slot != general_ir.invalid_u16) {
                try list.append(self.gpa, .{ .slot = ent.single_slot, .pred_row = row_idx });
                packed_row.slot_mask_set(&mask, ent.single_slot);
            } else {
                const st = self.packed_schema.var_slot_start[ent.var_idx];
                const cnt = self.packed_schema.var_slot_count[ent.var_idx];
                var k: u16 = 0;
                while (k < cnt) : (k += 1) {
                    const s = st + k;
                    try list.append(self.gpa, .{ .slot = s, .pred_row = row_idx });
                    packed_row.slot_mask_set(&mask, s);
                }
            }
        }
    }
    if (list.items.len == 0) return;
    self.fast_con_slots = try list.toOwnedSlice(self.gpa);
    self.fast_con_mask = mask;
    self.fast_constraints_only = true;
}

fn rehash_sym_init_fp(
    self: *Checker,
    schema: *const packed_row.PackedSchema,
    leaves: *const packed_row.PackedLeafPool,
    sym_plan: *const PackedSymPlan,
    prow: []const packed_row.LeafId,
) value.Error!value.Fp128 {
    assert(sym_plan.active);
    assert(prow.len == schema.total_slots);
    if (sym_plan.view != null) {
        return @import("general_bfs_psym_view.zig").fingerprint(
            self,
            schema,
            leaves,
            sym_plan,
            null,
            null,
            prow,
        );
    }
    if (sym_plan.general != null) {
        return @import("general_bfs_psym_general.zig").fingerprint_full(
            self,
            schema,
            leaves,
            sym_plan,
            null,
            prow,
        );
    }
    return self.direct_sym.packed_orbit_full_fp(
        &.{ .gpa = self.gpa, .pool = &self.env.pool, .leaves = leaves },
        schema,
        sym_plan,
        prow,
    );
}

pub fn rehash_inits_packed(
    self: *Checker,
    schema: *const packed_row.PackedSchema,
    leaves: *const packed_row.PackedLeafPool,
    sym_plan: *const PackedSymPlan,
    init_packed: []const packed_row.LeafId,
    n_inits: u32,
) BfsError!bool {
    assert(schema.active);
    assert(n_inits > 0);
    const stride: usize = schema.total_slots;
    assert(init_packed.len == @as(usize, n_inits) * stride);
    const min_cap: u64 = @max(@as(u64, n_inits) * 2, 1024);
    const cap: u64 = std.math.ceilPowerOfTwo(u64, min_cap) catch return error.OutOfMemory;
    assert(std.math.isPowerOfTwo(cap));
    assert(cap >= min_cap);
    var fresh = try FpSet128.init_mode(self.gpa, cap, self.record);
    errdefer fresh.deinit(self.gpa);
    if (self.frontier == null) {
        if (!sym_plan.active) {
            try self.record_curr_accs.resize(self.gpa, n_inits);
            self.record_accs_first = 0;
        }
    } else if (!sym_plan.active) {
        try self.state_accs.resize(self.gpa, n_inits);
    }
    var i: u32 = 0;
    while (i < n_inits) : (i += 1) {
        const prow = init_packed[i * stride ..][0..stride];
        if (sym_plan.active) {
            const fp = rehash_sym_init_fp(self, schema, leaves, sym_plan, prow) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                fresh.deinit(self.gpa);
                return false;
            };
            _ = try fresh.put(self.gpa, fp, i);
        } else {
            const acc = packed_row.slot_fp_full(schema, leaves, prow);
            const fp = mix128(acc);
            _ = try fresh.put(self.gpa, fp, i);
            if (self.frontier == null) {
                self.record_curr_accs.items[i] = acc;
            } else {
                self.state_accs.items[i] = acc;
            }
        }
    }
    if (self.frontier == null) self.state_accs.clearAndFree(self.gpa);
    self.fps.deinit(self.gpa);
    self.fps = fresh;
    return true;
}

pub fn make_pred_pctx(
    self: *const Checker,
    cur_slots: []const packed_row.LeafId,
    nxt_slots: ?[]const packed_row.LeafId,
    wbuf: ?*const packed_row.WorkerLeafBuf,
    op_cache: ?*packed_row.WorkerOpCache,
) general_ir.PackedExecCtx {
    assert(self.packed_active);
    assert(cur_slots.len == self.packed_schema.total_slots);
    const has_pc = self.packed_code.code.len > 0;
    return .{
        .schema = &self.packed_schema,
        .leaves = &self.packed_leaves,
        .wbuf = wbuf,
        .op_cache = op_cache,
        .cur_slots = cur_slots,
        .nxt_slots = nxt_slots,
        .code = if (has_pc) self.packed_code.code else null,
        .spans = if (has_pc) self.packed_code.spans else null,
        .rec_entries = self.packed_code.rec_entries,
        .bitset_descs = self.packed_code.bitset_descs,
        .bitset_masks = self.packed_code.bitset_masks,
        .pcode = if (has_pc) &self.packed_code else null,
        .shared_imp_memo = if (self.shared_imp_memo.active()) &self.shared_imp_memo else null,
        .type_cache = if (self.packed_code.type_sets.len > 0) &self.packed_type_cache else null,
    };
}

pub fn sync_leaf_range_cache(self: *Checker) BfsError!bool {
    assert(self.packed_active);
    const cur = self.packed_leaves.count();
    assert(self.leaf_range_synced <= cur);
    if (cur == self.leaf_range_synced) return true;
    if (self.packed_sym.active) {
        const ok = self.packed_sym.sync_global_leaves(
            self.gpa,
            &self.packed_leaves,
            &self.direct_sym,
            &self.env.pool,
        ) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return false,
        };
        if (!ok) return false;
    }
    if (self.env.compiled.range_sets.len > 0) {
        try self.leaf_range_cache.sync(
            self.gpa,
            &self.env.pool,
            &self.packed_leaves,
            self.env.compiled.range_sets,
            &self.env.compiled.range_var_masks,
        );
    }
    if (self.packed_code.type_sets.len > 0) {
        try self.packed_type_cache.sync(
            self.gpa,
            &self.env.pool,
            &self.packed_leaves,
            self.packed_code.type_sets,
            &self.packed_code.type_var_masks,
        );
    }
    try self.packed_dispatch.sync(
        self.gpa,
        &self.env.pool,
        &self.packed_schema,
        &self.packed_leaves,
        self.env.compiled.actions,
    );
    try self.leaf_pred_cache.sync(
        self.gpa,
        &self.vm,
        self.env,
        &self.packed_schema,
        &self.packed_leaves,
        &self.packed_code,
        &self.packed_type_cache,
    );
    if (self.dense_active) try self.sync_dense_ords();
    self.leaf_range_synced = cur;
    return true;
}

pub fn intern_leaf_master_cb(
    ctx_ptr: *anyopaque,
    pool: *value.ValuePool,
    vid: ValueId,
) packed_row.PackError!packed_row.LeafId {
    const ctx: *MasterInternCtx = @ptrCast(@alignCast(ctx_ptr));
    assert(vid != none);
    assert(ctx.ck.packed_active);
    return ctx.ck.packed_leaves.intern_master(ctx.ck.gpa, pool, vid);
}

// Keep new scratch values alive for one parent, as in the worker path.
// Streaming callbacks clear the buffer before their scratch values can be rewound.
fn intern_pending_leaf(
    ctx_ptr: *anyopaque,
    pool: *value.ValuePool,
    vid: ValueId,
) packed_row.PackError!packed_row.LeafId {
    const ctx: *MasterInternCtx = @ptrCast(@alignCast(ctx_ptr));
    const ck = ctx.ck;
    assert(ck.packed_sym.active);
    assert(pool == &ck.env.pool);
    const buf = &ck.pending_leaves;
    // A speculative assignment inside a rewindable loop can disappear before emission.
    if (!value.ValuePool.is_scratch(vid) or pool.scratch_rewind_depth != 0) {
        return ck.packed_leaves.intern_master(ck.gpa, pool, vid);
    }
    const ev = pool.get(vid);
    if (!ev.fin or ev.tag == .lazy_fcn or ev.tag == .filter_set or ev.tag == .undef) {
        return error.ShapeMismatch;
    }
    const fp = try pool.value_fp(vid);
    if (try ck.packed_leaves.lookup_frozen_fp(pool, vid, fp)) |lid| return lid;
    if (try buf.find_ephem(pool, vid, fp)) |lid| return lid;
    if (buf.ephem_fps.items.len == packed_row.WorkerLeafBuf.ephem_limit) {
        return ck.packed_leaves.intern_master(ck.gpa, pool, vid);
    }
    return buf.append_ephem(ck.gpa, vid, fp);
}

pub inline fn maybe_reset_packed_scratch(self: *Checker) void {
    assert(self.packed_active);
    assert(self.env.frozen);
    maybe_reset_packed_scratch_env(self.env);
}

pub fn expand_packed(
    self: *Checker,
    sid: u32,
    lvl: u32,
    deadlock: bool,
) BfsError!PackedExpandResult {
    assert(self.packed_active);
    assert(sid < self.total_distinct);
    self.fail_sid_passed_step = false;
    self.fail_sid_passed_edges = 0;
    self.maybe_reset_packed_scratch();
    const raw_cur = self.read_packed_row(sid, &self.packed_cur_buf);
    if (raw_cur.ptr != &self.packed_cur_buf) {
        @memcpy(self.packed_cur_buf[0..raw_cur.len], raw_cur);
    }
    const cur_slots = self.packed_cur_buf[0..raw_cur.len];
    value.truncate_list(&self.packed_rows, 0);
    value.truncate_list(&self.acts, 0);
    if (!try self.sync_leaf_range_cache()) {
        self.need_restart_unpacked = true;
        return .fallback_unpacked;
    }
    const stage = self.packed_sym.active and
        (self.env.constraints.items.len != 0 or self.env.action_constraints.items.len != 0 or
            (!self.record and !self.dense_active and self.packed_sym.general != null and
                self.env.implied_actions.items.len != 0));
    defer self.pending_leaves.clear_ephem();
    var mctx: MasterInternCtx = .{ .ck = self };
    const interner: packed_row.LeafInterner = .{
        .ctx = @ptrCast(&mctx),
        .leaves = &self.packed_leaves,
        .intern_fn = if (stage) intern_pending_leaf else intern_leaf_master_cb,
    };
    var stutter_count: u32 = 0;
    var sctx: PackedStreamCtx = .{
        .ck = self,
        .sid = sid,
        .lvl = lvl,
        .cur_slots = cur_slots,
        .cur_acc = if (self.packed_sym.active or self.dense_active) .zero else self.state_acc(sid),
        .interner = interner,
    };
    const streaming = !self.opts.continue_on_error;
    const exp_res = try self.expand_actions_packed_master(
        sid,
        cur_slots,
        interner,
        &stutter_count,
        if (streaming) &sctx else null,
        false,
    );
    const range: SuccRange = .{
        .first = sctx.committed,
        .fresh = sctx.fresh,
    };
    if (try packed_exp_early_out(self, sid, lvl, cur_slots, exp_res, range)) |res| return res;
    if (self.acts.items.len + stutter_count == 0 and sctx.emitted == 0 and deadlock) {
        self.env.reset_scratch();
        return .{ .failure = .{
            .status = .deadlock,
            .message = try self.gpa.dupe(u8, "Deadlock reached."),
            .trace_to = sid,
        } };
    }
    self.generated += stutter_count;
    const cres = try self.commit_serial_packed_succs(sid, lvl, cur_slots, range);
    if (cres != .ok) self.env.reset_scratch();
    return cres;
}

/// What `expand_packed` returns when its expansion did not end `.ok`, else null.
fn packed_exp_early_out(
    self: *Checker,
    sid: u32,
    lvl: u32,
    cur_slots: []const packed_row.LeafId,
    exp_res: MasterExpRes,
    range: SuccRange,
) BfsError!?PackedExpandResult {
    assert(self.packed_active);
    assert(range.first <= self.acts.items.len);
    switch (exp_res) {
        .ok => return null,
        .shape_mismatch => {
            self.env.reset_scratch();
            self.need_restart_unpacked = true;
            return .fallback_unpacked;
        },
        .eval_err => |f| {
            const res = self.finish_packed_eval_err(sid, lvl, cur_slots, f, range);
            self.env.reset_scratch();
            return try res;
        },
        .stream_fail => |f| {
            self.env.reset_scratch();
            return .{ .failure = f };
        },
        .defer_single => unreachable,
    }
}

pub inline fn can_fast_stutter(self: *const Checker) bool {
    assert(self.packed_active);
    assert(self.n <= general_ir.max_mask_vars);
    return !self.record and self.trace_log == null and self.opts.capture_graph_max == 0 and
        (self.hooks == null or self.hooks.?.on_step_fn == null) and
        self.evidence == null and
        ((self.env.constraints.items.len == 0 and
            self.env.action_constraints.items.len == 0 and
            self.env.implied_actions.items.len == 0) or
            self.pure_state_constraints_only);
}

pub fn finish_packed_eval_err(
    self: *Checker,
    sid: u32,
    lvl: u32,
    cur_slots: []const packed_row.LeafId,
    f: Failure,
    range: SuccRange,
) BfsError!PackedExpandResult {
    assert(self.packed_active);
    assert(sid < self.total_distinct);
    if (self.acts.items.len > range.first and !self.opts.continue_on_error) {
        self.skip_step_hooks = true;
        defer self.skip_step_hooks = false;
        const partial = try self.commit_serial_packed_succs(sid, lvl, cur_slots, range);
        switch (partial) {
            .ok => {},
            .failure => |vf| {
                if (f.message) |m| self.gpa.free(m);
                return .{ .failure = vf };
            },
            .fallback_unpacked => {
                if (f.message) |m| self.gpa.free(m);
                return .fallback_unpacked;
            },
        }
    }
    return .{ .failure = f };
}

pub fn expand_actions_packed_master(
    self: *Checker,
    sid: u32,
    cur_slots: []const packed_row.LeafId,
    interner: packed_row.LeafInterner,
    stutter_out: *u32,
    stream: ?*PackedStreamCtx,
    defer_stream: bool,
) BfsError!MasterExpRes {
    assert(self.packed_active);
    assert(cur_slots.len == self.packed_schema.total_slots);
    assert(stream == null or !defer_stream);
    const env = self.env;
    const cm = &env.compiled;
    var pctx = self.init_batch_pctx(cur_slots, interner);
    // Later assignments can read a primed value before the row is complete.
    if (interner.intern_fn == intern_pending_leaf) pctx.wbuf = &self.pending_leaves;
    const dense_ok = self.dense_active and self.dense_flat_table.len > 0 and
        self.can_fast_stutter();
    pctx.dense_bits_ptr = if (dense_ok) @intFromPtr(self.dense_bits.ptr) else 0;
    pctx.dense_table_ptr = if (dense_ok) @intFromPtr(self.dense_flat_table.ptr) else 0;
    return self.expand_actions_packed_master_dispatch(
        cm,
        sid,
        cur_slots,
        interner,
        &pctx,
        stutter_out,
        stream,
        defer_stream,
    );
}

pub inline fn expand_actions_packed_master_dispatch(
    self: *Checker,
    cm: *const general_ir.CompiledModel,
    sid: u32,
    cur_slots: []const packed_row.LeafId,
    interner: packed_row.LeafInterner,
    pctx: *general_ir.PackedExecCtx,
    stutter_out: *u32,
    stream: ?*PackedStreamCtx,
    defer_stream: bool,
) BfsError!MasterExpRes {
    assert(stream == null or !defer_stream);
    assert(cur_slots.len == self.packed_schema.total_slots);
    return SharedEval.expand_actions_packed_core(self, .{
        .ck = self,
        .cm = cm,
        .sid = sid,
        .cur_slots = cur_slots,
        .interner = interner,
        .pctx = pctx,
        .stutter_out = stutter_out,
        .stream = stream,
        .defer_stream = defer_stream,
    });
}

pub noinline fn expand_action_packed_master_fb(
    self: *Checker,
    ex: SharedEval.PackedExpCtx,
    ai: u32,
) BfsError!MasterExpRes {
    assert(self.packed_active);
    assert(ai < self.env.actions.items.len);
    var cur_buf: [packed_row.max_vars]ValueId = undefined;
    const cur_row = materialize_row_buf(
        &self.packed_schema,
        &self.packed_leaves,
        null,
        &self.env.pool,
        ex.cur_slots,
        &cur_buf,
    ) catch return error.OutOfMemory;
    value.truncate_list(&self.rows, 0);
    const acts_before = self.acts.items.len;
    if (ex.stream) |sctx| {
        sctx.fb_acts_before = acts_before;
        sctx.fb_packed = 0;
    }
    var deferred_err: ?Failure = null;
    errdefer if (deferred_err) |df| if (df.message) |m| self.gpa.free(m);
    self.eval_fallbacks += 1;
    const stopped = eval_entry.eval_next_one_stream(
        self.env,
        ai,
        cur_row,
        &self.rows,
        &self.acts,
        fb_emit_ctx(self, ex),
        fb_emit_fn(ex),
    ) catch |err| blk: {
        deferred_err = try self.spec_eval_failure(err, "", ex.sid, null, -1);
        break :blk false;
    };
    if (stopped) return fb_stream_stopped(self, ex, acts_before);
    const first = if (ex.stream) |sctx| sctx.fb_packed else 0;
    const pack_res = try SharedEval.pack_fb_rows_from_core(
        self,
        self,
        ex.sid,
        acts_before,
        first,
        ex.interner,
    );
    if (pack_res != .ok) {
        if (deferred_err) |df| if (df.message) |m| self.gpa.free(m);
        deferred_err = null;
        const keep = if (ex.stream) |sctx| @max(acts_before, sctx.committed) else acts_before;
        value.truncate_list(&self.acts, keep);
        value.truncate_list(&self.packed_rows, keep * @as(usize, self.packed_schema.total_slots));
        return pack_res;
    }
    if (deferred_err) |df| return .{ .eval_err = df };
    return .ok;
}

fn fb_emit_ctx(self: *Checker, ex: SharedEval.PackedExpCtx) ?*anyopaque {
    assert(ex.stream == null or !ex.defer_stream);
    assert(self.packed_active);
    if (ex.stream) |sctx| return @ptrCast(sctx);
    if (ex.defer_stream) return @ptrCast(self);
    return null;
}

fn fb_emit_fn(ex: SharedEval.PackedExpCtx) ?eval_types.EmitFn {
    assert(ex.stream == null or !ex.defer_stream);
    assert(ex.ck.packed_active);
    if (ex.stream != null) return gb_ck_packed_batch.on_packed_succ;
    if (ex.defer_stream) return on_batch_need_stream;
    return null;
}

/// The interpreted action stopped streaming: a batch defers the state, a single-state
/// expansion reports why its stream stopped.
fn fb_stream_stopped(
    self: *Checker,
    ex: SharedEval.PackedExpCtx,
    acts_before: usize,
) BfsError!MasterExpRes {
    assert(self.env.frames.items.len == 0);
    assert(self.acts.items.len >= acts_before);
    const sctx = ex.stream orelse {
        assert(ex.defer_stream);
        assert(self.has_streaming_subset);
        value.truncate_list(&self.acts, acts_before);
        value.truncate_list(
            &self.packed_rows,
            acts_before * @as(usize, self.packed_schema.total_slots),
        );
        return .defer_single;
    };
    if (sctx.shape_mismatch) return .shape_mismatch;
    return .{ .stream_fail = sctx.fail.? };
}

/// `EmitFn` of the packed batch path: an action streams, so the state goes to single-state
/// expansion (and later states skip the batch path).
pub fn on_batch_need_stream(
    ctx_ptr: *anyopaque,
    row: []const ValueId,
    ai: u32,
) value.Error!eval_types.EmitAction {
    const ck: *Checker = @ptrCast(@alignCast(ctx_ptr));
    assert(row.len == ck.n);
    assert(ai < ck.env.actions.items.len);
    ck.has_streaming_subset = true;
    return .stop;
}

pub inline fn pack_fb_rows(
    self: *Checker,
    sid: u32,
    acts_before: usize,
    interner: packed_row.LeafInterner,
) BfsError!MasterExpRes {
    return SharedEval.pack_fb_rows_core(self, self, sid, acts_before, interner);
}

pub fn ensure_recent_fps(self: *Checker) BfsError!void {
    assert(!self.record);
    assert(self.packed_active);
    if (self.recent_fps.len > 0 or self.total_distinct < recent_fp_min_states) return;
    const buf = try self.gpa.alloc(value.Fp128, recent_fp_len);
    @memset(buf, value.Fp128.zero);
    self.recent_fps = buf;
}

pub inline fn recent_fp_hit(self: *const Checker, fp: value.Fp128) bool {
    assert(self.recent_fps.len == 0 or self.recent_fps.len == recent_fp_len);
    assert(!self.record);
    if (self.recent_fps.len == 0 or fp.eql(.zero)) return false;
    const idx: usize = @intCast((fp.hi ^ (fp.lo >> 17)) & recent_fp_mask);
    return self.recent_fps[idx].eql(fp);
}

pub inline fn recent_fp_insert(self: *Checker, fp: value.Fp128) void {
    assert(self.recent_fps.len == 0 or self.recent_fps.len == recent_fp_len);
    assert(!self.record);
    if (self.recent_fps.len == 0 or fp.eql(.zero)) return;
    const idx: usize = @intCast((fp.hi ^ (fp.lo >> 17)) & recent_fp_mask);
    self.recent_fps[idx] = fp;
}

pub fn can_use_fast_fps(self: *const Checker) bool {
    assert(self.packed_active);
    return !self.record and !self.dense_active and !self.fast_fps_blocked and
        self.fp_spill_limit == 0 and !self.opts.force_zero_fp and !self.exact_keys_active() and
        self.opts.checkpoint_mins == 0 and self.opts.checkpoint_levels == 0 and
        self.opts.store_dir == null;
}
pub fn ensure_fast_fps(self: *Checker) BfsError!void {
    return self.ensure_fast_fps_mode(false);
}
pub fn ensure_fast_fps_mode(self: *Checker, force: bool) BfsError!void {
    assert(self.packed_active);
    assert(!self.record);
    assert(!self.dense_active);
    assert(self.n == self.env.var_count());
    if (self.fast_fps_active or (!force and self.total_distinct < fast_fp_min_states)) return;
    if (!self.can_use_fast_fps()) return;
    const cap: u64 = @max(@as(u64, self.fps.capacity()), 8192);
    var fset = try FastFpSet128.init(self.gpa, cap);
    errdefer fset.deinit(self.gpa);
    for (self.fps.groups) |*grp| {
        for (0..fpset_mod.group_width) |lane| {
            if (grp.ctrl[lane] >= 0x80) {
                const fp = grp.fps[lane];
                if (fp.lo <= 1) {
                    const dup = try fset.put(self.gpa, fp);
                    assert(!dup);
                } else {
                    fset.place_empty(fp);
                }
            }
        }
    }
    assert(fset.count() == self.fps.size);
    self.fps.deinit(self.gpa);
    self.fast_fps = fset;
    self.fast_fps_active = true;
    self.mem.set_usage(.seen, self.fast_fps.byte_len());
}

pub fn migrate_fast_fps_to_fps(self: *Checker) BfsError!void {
    assert(self.fast_fps_active);
    assert(!self.record);
    assert(self.fps.groups.len == 0);
    const total: u64 = self.fast_fps.count();
    var cap: u64 = @max(@as(u64, self.fast_fps.buckets.len) * 4, 8192);
    while ((cap / 4) * 3 <= total) {
        if (cap > std.math.maxInt(u64) / 2) return error.OutOfMemory;
        cap *= 2;
    }
    var next = try FpSet128.init_mode(self.gpa, cap, false);
    errdefer next.deinit(self.gpa);
    for (self.fast_fps.special) |*sl| {
        const t = sl.tag.raw;
        assert(t != fast_fpset_mod.slot_claiming);
        if (t >= 2) next.place_empty(.{ .lo = t - 2, .hi = sl.hi }, 0);
    }
    for (self.fast_fps.buckets) |*bkt| {
        for (bkt.fps) |fp| {
            assert(fp.lo != fast_fpset_mod.slot_claiming);
            if (fp.lo >= 2) next.place_empty(fp, 0);
        }
    }
    assert(next.size == total);
    next.table_grows = self.fps.table_grows + self.fast_fps.table_grows;
    self.fast_fps.deinit(self.gpa);
    self.fps = next;
    self.fast_fps_active = false;
    self.fast_fps_blocked = true;
}

pub fn sync_packed_batch_leaves(self: *Checker, n_succ: usize) BfsError!bool {
    assert(self.packed_active);
    assert(self.packed_rows.items.len >= n_succ * self.packed_schema.total_slots);
    if (self.leaf_range_synced >= self.packed_leaves.val_ids.items.len) return true;
    const stride: usize = self.packed_schema.total_slots;
    const raw = &self.packed_schema.slot_is_raw;
    const vidx = &self.packed_schema.slot_var_idx;
    for (0..n_succ) |k| {
        const t_slots = self.packed_rows.items[k * stride ..][0..stride];
        for (t_slots, 0..) |lid, si| {
            if (!raw[si] and lid >= self.leaf_range_synced) {
                self.packed_leaves.mark_var(lid, vidx[si]);
            }
        }
    }
    return self.sync_leaf_range_cache();
}

pub fn collect_fast_packed_cands(
    self: *Checker,
    sid: u32,
    cur_slots: []const packed_row.LeafId,
    cur_acc: value.Fp128,
    base: usize,
    end: usize,
) value.Error!usize {
    assert(self.packed_active);
    assert(!self.record);
    assert(base <= end);
    assert(end - base <= self.fast_cands.len);
    const stride: usize = self.packed_schema.total_slots;
    const check_self = self.packed_sym.active and !self.packed_sym.flat_active;
    var n_cands: usize = 0;
    for (base..end) |k| {
        const t_slots = self.packed_rows.items[k * stride ..][0..stride];
        if (check_self and std.mem.eql(packed_row.LeafId, cur_slots, t_slots)) continue;
        var changed_mask: u64 = 0;
        const key = try self.serial_packed_fp(sid, cur_slots, t_slots, cur_acc, &changed_mask);
        if (self.recent_fp_hit(key.fp)) continue;
        self.prefetch_fp_table(key.fp);
        self.fast_cands[n_cands] = .{
            .k = k,
            .fp = key.fp,
            .acc = key.acc,
            .changed_mask = changed_mask,
        };
        n_cands += 1;
    }
    return n_cands;
}

pub inline fn prefetch_fp_table(self: *const Checker, fp: value.Fp128) void {
    if (self.fast_fps_active) {
        self.fast_fps.prefetch(fp);
    } else {
        const g: usize = @intCast(fp.lo & self.fps.group_mask);
        @prefetch(&self.fps.groups[g], .{ .rw = .read, .locality = 3 });
    }
}

pub inline fn put_fast_or_fps(self: *Checker, fp: value.Fp128) BfsError!bool {
    const hit = if (self.fast_fps_active)
        try self.fast_fps.put(self.gpa, fp)
    else
        (try self.fps.put(self.gpa, fp, self.total_distinct)) != null;
    self.recent_fp_insert(fp);
    return hit;
}

pub fn prefetch_fp_lanes(self: *const Checker, n_cands: usize) void {
    assert(n_cands <= self.fast_cands.len);
    assert(!self.fast_fps_active);
    assert(self.fps.groups.len == self.fps.group_mask + 1);
    for (self.fast_cands[0..n_cands]) |c| {
        const g: usize = @intCast(c.fp.lo & self.fps.group_mask);
        const grp = &self.fps.groups[g];
        const hits = match_byte(&grp.ctrl, tag_byte(c.fp));
        if (hits != 0) {
            const lane: usize = @intCast(@ctz(hits));
            @prefetch(&grp.fps[lane], .{ .rw = .read, .locality = 1 });
        }
    }
}
