//! Parent-scoped packed implied-action evaluator (`PreparedImpBatch`), O(1) ordinal
//! dispatch (`first_false_two_row`), and certified stutter-skip / hoisted JIT execution.
const std = @import("std");
const assert = std.debug.assert;
const dispatch_mod = @import("general_bfs_dispatch.zig");
const eval = @import("eval.zig");
const gb_checker = @import("general_bfs_checker.zig");
const gb_imp_dedup = @import("general_bfs_imp_dedup.zig");
const general_ir = @import("general_ir.zig");
const ir_common = @import("general_ir_common.zig");
const ir_imp_cert = @import("general_ir_imp_cert.zig");
const ir_imp_opt = @import("general_ir_imp_opt.zig");
const ir_vm_call = @import("general_ir_vm_call.zig");
const intern = @import("intern.zig");
const jit_rt = @import("jit_rt.zig");
const packed_row = @import("packed_row.zig");
const value = @import("value.zig");

const Checker = gb_checker.Checker;
const ImpOptPlan = ir_imp_opt.ImpOptPlan;
const ImpOptTable = ir_imp_cert.ImpOptTable;
const LeafId = packed_row.LeafId;
const ModelEnv = eval.ModelEnv;
const Pred = eval.Pred;
const PackedExecCtx = general_ir.PackedExecCtx;
const ValueId = value.ValueId;
const VmExec = general_ir.VmExec;

pub const ParentRawDedup = gb_imp_dedup.ParentRawDedup;
pub const hash_raw_row = gb_imp_dedup.hash_raw_row;
pub const can_dedup_raw_parent = gb_imp_dedup.can_dedup_raw_parent;
pub const pure_con_read_mask = gb_imp_dedup.pure_con_read_mask;
pub const worker_dedup_probe = gb_imp_dedup.worker_dedup_probe;
pub const worker_dedup_commit = gb_imp_dedup.worker_dedup_commit;
pub const check_fast_constraints_delta = gb_imp_dedup.check_fast_constraints_delta;
pub const check_serial_packed_constraints_with = gb_imp_dedup.check_serial_packed_constraints_with;
pub const check_serial_packed_implied_with = gb_imp_dedup.check_serial_packed_implied_with;
pub const run_serial_packed_loop = gb_imp_dedup.run_serial_packed_loop;

const max_cached_taddrs: usize = 16;
const TrampolineFn = *const fn (ctx: *jit_rt.JitCtx, target_addr: usize) callconv(.c) void;

const saved_ctx_fields = .{
    "cur_ptr",        "op_cache_ptr", "nxt_slots_ptr", "global_leaf_vals",
    "type_cache_ptr", "nxt_copied",   "stride",        "p2l_len",
    "enabled_mode",   "out_rows_ptr", "acts_ptr",      "batch_active",
    "jit_ptr",        "code_base",    "pc_to_off_ptr", "bs_descs_ptr",
};

const SavedJitCtx = [saved_ctx_fields.len]u64;

inline fn save_jit_ctx(ctx: *const jit_rt.JitCtx) SavedJitCtx {
    assert(ctx.vm_ptr != 0);
    assert(ctx.stack_base != 0);
    var saved: SavedJitCtx = undefined;
    inline for (saved_ctx_fields, 0..) |name, i| saved[i] = @as(u64, @field(ctx, name));
    return saved;
}

inline fn restore_jit_ctx(ctx: *jit_rt.JitCtx, saved: SavedJitCtx) void {
    assert(ctx.vm_ptr != 0);
    assert(ctx.stack_base != 0);
    inline for (saved_ctx_fields, 0..) |name, i| @field(ctx, name) = @intCast(saved[i]);
}

inline fn zero_run_block(ctx: *jit_rt.JitCtx) void {
    assert(ctx.vm_ptr != 0);
    assert(ctx.stack_base != 0);
    comptime assert(
        @offsetOf(jit_rt.JitCtx, "steps_rem") - @offsetOf(jit_rt.JitCtx, "nxt_packed_mask") == 72,
    );
    const words: *[9]u64 = @ptrCast(&ctx.nxt_packed_mask);
    inline for (0..9) |i| words[i] = 0;
}

fn probe_call0_packed_memo(
    vm: *VmExec,
    rc: *const VmExec.RunCtx,
    pctx: *const PackedExecCtx,
    slots: []const LeafId,
    def_id: u16,
    mru_way: u1,
) error{OutOfMemory}!?ValueId {
    assert(def_id < rc.model.rec_defs.len);
    assert(pctx.schema.active);
    const def = rc.model.rec_defs[def_id];
    if (!def.is_pure or def.arity != 0 or def_id >= 64) return null;
    if (def.read_cur_mask == 0 or @popCount(def.read_cur_mask) != 1) return null;
    const perm = rc.pool.shared_perm orelse &rc.pool.arenas[0];
    if (vm.rec_memo.len == 0 or vm.rec_memo_model != rc.model or vm.rec_memo_perm != perm) {
        return null;
    }
    var sp: usize = 0;
    const pr = try vm.try_rec_memo_packed0(
        rc,
        pctx,
        slots,
        def_id,
        def.read_cur_mask,
        mru_way,
        &sp,
    );
    return if (pr == .hit) pr.hit else null;
}

/// Parent-scoped implied-action evaluator: reuses `PackedExecCtx`, `JitCtx`, pure arity-0
/// `call0_vals`, and certified stutter-skip / hoisted `opt` JIT entries across successors of `s`.
pub const PreparedImpBatch = struct {
    vm: *VmExec,
    env: *ModelEnv,
    pctx: PackedExecCtx,
    rc: VmExec.RunCtx,
    jit_ready: bool = false,
    ctx_attached: bool = false,
    has_any_imp_proj: bool = false,
    opt_tbl: ?*ImpOptTable = null,
    tramp: TrampolineFn = undefined,
    saved_ctx: SavedJitCtx = undefined,
    scratch_epoch: u64 = 0,
    parent_call0_mask: u64 = 0,
    parent_call0_vals: [64]ValueId = undefined,
    s_cert_ok_mask: u64 = 0,
    s_cert_fail_mask: u64 = 0,
    vm_call0_dirty: bool = false,
    orig_taddrs: [max_cached_taddrs]usize = @splat(0),
    opt_taddrs: [max_cached_taddrs]usize = @splat(0),

    pub fn init(
        vm: *VmExec,
        env: *ModelEnv,
        ck: *const Checker,
        s_slots: []const LeafId,
        wbuf: ?*const packed_row.WorkerLeafBuf,
        op_cache: ?*packed_row.WorkerOpCache,
    ) PreparedImpBatch {
        assert(ck.packed_active);
        assert(s_slots.len == ck.packed_schema.total_slots);
        const pctx = ck.make_pred_pctx(s_slots, null, wbuf, op_cache);
        const code = pctx.code orelse env.compiled.code;
        const spans = pctx.spans orelse env.compiled.spans;
        var out: PreparedImpBatch = .{
            .vm = vm,
            .env = env,
            .pctx = pctx,
            .rc = VmExec.RunCtx.for_model(&env.compiled, code, spans, env, &.{}),
            .scratch_epoch = env.pool.scratch_epoch,
        };
        out.init_tables_and_jit();
        return out;
    }

    fn init_tables_and_jit(self: *PreparedImpBatch) void {
        assert(self.pctx.schema.active);
        assert(self.env.frozen);
        const pc = self.pctx.pcode orelse return;
        for (pc.imp_proj_masks) |pm| {
            if (pm.active) {
                self.has_any_imp_proj = true;
                break;
            }
        }
        const opt = ir_imp_cert.get_imp_opt_table(
            &self.env.compiled,
            self.pctx.schema,
            &self.env.pool,
            &self.env.def_cache,
            pc,
        );
        if (opt.any_certified) self.opt_tbl = opt;
        if (comptime jit_rt.supported) {
            if (!self.vm.disable_jit and self.vm.jit_ctx.vm_ptr != 0 and
                pc.jit.buf.code_ptr != null and
                @intFromPtr(self.rc.code.ptr) == pc.jit.buf.code_src_ptr)
            {
                self.tramp = @ptrCast(pc.jit.buf.code_ptr.?);
                self.jit_ready = true;
                const lim = @min(pc.imp_entries.len, max_cached_taddrs);
                for (0..lim) |k| {
                    const pe = pc.imp_entries[k];
                    if (pe == general_ir.invalid_pc) continue;
                    self.orig_taddrs[k] = pc.jit.buf.entry_addr(pe) orelse 0;
                    if (self.opt_tbl) |ot| {
                        const rel = ot.plans[k].opt_rel;
                        if (rel > 0) self.opt_taddrs[k] = pc.jit.buf.entry_addr(pe + rel) orelse 0;
                    }
                }
                self.attach_jit(&pc.jit.buf);
            }
        }
    }

    pub fn attach_jit(self: *PreparedImpBatch, jit: *const jit_rt.CodeBuf) void {
        assert(self.jit_ready);
        assert(jit.code_ptr != null);
        if (self.ctx_attached) return;
        const ctx = &self.vm.jit_ctx;
        assert(ctx.vm_ptr != 0);
        self.saved_ctx = save_jit_ctx(ctx);
        self.ctx_attached = true;
        ctx.cur_ptr = @intFromPtr(self.pctx.cur_slots.ptr);
        ctx.op_cache_ptr = if (self.pctx.op_cache) |oc| @intFromPtr(&oc.entries[0]) else 0;
        ctx.global_leaf_vals = @intFromPtr(self.pctx.leaves.val_ids.items.ptr);
        ctx.type_cache_ptr = if (self.pctx.type_cache) |tc| @intFromPtr(tc) else 0;
        ctx.nxt_copied = 1;
        ctx.stride = 0;
        ctx.out_rows_ptr = 0;
        ctx.acts_ptr = 0;
        ctx.p2l_len = 0;
        ctx.enabled_mode = 0;
        ctx.batch_active = 0;
        const jit_addr = @intFromPtr(jit);
        if (ctx.jit_ptr != jit_addr) {
            ctx.jit_ptr = jit_addr;
            ctx.code_base = @intFromPtr(jit.code_ptr.?);
            ctx.pc_to_off_ptr = @intFromPtr(jit.pc_to_off.ptr);
            ctx.bs_descs_ptr = if (jit.bs_descs.len > 0) @intFromPtr(jit.bs_descs.ptr) else 0;
        }
    }

    pub inline fn detach_jit(self: *PreparedImpBatch) void {
        assert(self.pctx.schema.active);
        assert(self.env.frozen);
        if (self.ctx_attached) {
            restore_jit_ctx(&self.vm.jit_ctx, self.saved_ctx);
            self.ctx_attached = false;
        }
    }

    pub inline fn deinit(self: *PreparedImpBatch) void {
        self.detach_jit();
    }

    /// Rebinds a level-scoped `PreparedImpBatch` to a new parent row `s_slots`.
    pub inline fn rebind_parent(self: *PreparedImpBatch, s_slots: []const LeafId) void {
        assert(self.pctx.schema.active);
        assert(s_slots.len == self.pctx.schema.total_slots);
        self.pctx.cur_slots = s_slots;
        self.pctx.nxt_slots = null;
        self.pctx.state_fp_len = 0;
        self.parent_call0_mask = 0;
        self.s_cert_ok_mask = 0;
        self.s_cert_fail_mask = 0;
        self.vm_call0_dirty = false;
        self.scratch_epoch = self.env.pool.scratch_epoch;
        if (self.jit_ready) {
            self.attach_jit(&self.pctx.pcode.?.jit.buf);
            self.vm.jit_ctx.cur_ptr = @intFromPtr(s_slots.ptr);
        }
    }

    pub inline fn note_other_vm_call(self: *PreparedImpBatch) void {
        assert(self.pctx.schema.active);
        assert(self.env.frozen);
        self.vm_call0_dirty = true;
    }

    fn sync_call0(self: *PreparedImpBatch, cm: u64, extra_primed: u64) u64 {
        assert(self.pctx.schema.active);
        assert(self.env.frozen);
        if (self.env.pool.scratch_epoch != self.scratch_epoch) {
            self.parent_call0_mask = 0;
            self.s_cert_ok_mask = 0;
            self.s_cert_fail_mask = 0;
            self.scratch_epoch = self.env.pool.scratch_epoch;
            self.vm_call0_dirty = false;
            return extra_primed;
        }
        var m = self.parent_call0_mask;
        if (m == 0) return extra_primed;
        const defs = self.env.compiled.rec_defs;
        var primed_mask: u64 = extra_primed;
        while (m != 0) : (m &= m - 1) {
            const d: usize = @intCast(@ctz(m));
            const val = self.parent_call0_vals[d];
            if (self.vm_call0_dirty) self.vm.call0_vals[d] = val;
            if (d < defs.len and (cm & defs[d].read_cur_mask) == 0) {
                self.vm.call0_primed_vals[d] = val;
                primed_mask |= @as(u64, 1) << @intCast(d);
            }
        }
        self.vm_call0_dirty = false;
        return primed_mask;
    }

    fn capture_call0(self: *PreparedImpBatch, mask: u64) void {
        assert(self.pctx.schema.active);
        assert(self.env.frozen);
        if (self.env.pool.scratch_epoch != self.scratch_epoch) {
            self.parent_call0_mask = 0;
            self.s_cert_ok_mask = 0;
            self.s_cert_fail_mask = 0;
            self.scratch_epoch = self.env.pool.scratch_epoch;
            return;
        }
        var added = mask & ~self.parent_call0_mask;
        if (added == 0) return;
        const defs = self.env.compiled.rec_defs;
        while (added != 0) : (added &= added - 1) {
            const d: usize = @intCast(@ctz(added));
            if (d >= defs.len) continue;
            const def = defs[d];
            if (!def.is_pure or def.arity != 0) continue;
            self.parent_call0_vals[d] = self.vm.call0_vals[d];
            self.parent_call0_mask |= @as(u64, 1) << @intCast(d);
        }
    }

    fn certify_call0_on_s(
        self: *PreparedImpBatch,
        plan: *const ImpOptPlan,
    ) error{OutOfMemory}!bool {
        assert(plan.certified);
        assert(self.pctx.schema.active);
        if (plan.need_call0_mask == 0) return true;
        if ((self.s_cert_fail_mask & plan.need_call0_mask) != 0) return false;
        if ((self.s_cert_ok_mask & plan.need_call0_mask) == plan.need_call0_mask) return true;
        if (self.env.pool.scratch_epoch != self.scratch_epoch) {
            self.parent_call0_mask = 0;
            self.s_cert_ok_mask = 0;
            self.s_cert_fail_mask = 0;
            self.scratch_epoch = self.env.pool.scratch_epoch;
        }
        for (plan.call0[0..plan.n_call0]) |ob| {
            const bit = @as(u64, 1) << @intCast(ob.def_id);
            if ((self.s_cert_ok_mask & bit) != 0) continue;
            const val = if ((self.parent_call0_mask & bit) != 0)
                self.parent_call0_vals[ob.def_id]
            else
                (try probe_call0_packed_memo(
                    self.vm,
                    &self.rc,
                    &self.pctx,
                    self.pctx.cur_slots,
                    ob.def_id,
                    0,
                )) orelse return false;
            if (!self.opt_tbl.?.check_call0_cached(&self.env.pool, val, ob)) {
                self.s_cert_fail_mask |= bit;
                return false;
            }
            self.parent_call0_vals[ob.def_id] = val;
            self.parent_call0_mask |= bit;
            self.vm.call0_vals[ob.def_id] = val;
            self.s_cert_ok_mask |= bit;
        }
        return true;
    }

    fn certify_call0_pair(
        self: *PreparedImpBatch,
        plan: *const ImpOptPlan,
        t_slots: []const LeafId,
        cm: u64,
        out_primed: *u64,
    ) error{OutOfMemory}!bool {
        assert(plan.certified);
        assert(t_slots.len == self.pctx.cur_slots.len);
        out_primed.* = 0;
        if (!try self.certify_call0_on_s(plan)) return false;
        if (plan.need_call0_mask == 0) return true;
        const defs = self.env.compiled.rec_defs;
        var primed: u64 = 0;
        for (plan.call0[0..plan.n_call0]) |ob| {
            const d = ob.def_id;
            const bit = @as(u64, 1) << @intCast(d);
            if ((cm & defs[d].read_cur_mask) == 0) {
                self.vm.call0_primed_vals[d] = self.parent_call0_vals[d];
                primed |= bit;
                continue;
            }
            const tval = (try probe_call0_packed_memo(
                self.vm,
                &self.rc,
                &self.pctx,
                t_slots,
                d,
                1,
            )) orelse return false;
            if (!self.opt_tbl.?.check_call0_cached(&self.env.pool, tval, ob)) return false;
            self.vm.call0_primed_vals[d] = tval;
            primed |= bit;
        }
        out_primed.* = primed;
        return true;
    }

    fn certify_all_box_stutter_on_s(
        self: *PreparedImpBatch,
        ot: *ImpOptTable,
        t_slots: []const LeafId,
    ) error{OutOfMemory}!bool {
        assert(ot.all_box_stutter);
        assert(t_slots.len == self.pctx.cur_slots.len);
        self.pctx.nxt_slots = t_slots;
        if (!ot.verify_leaves(&self.env.pool, &self.pctx)) return false;
        for (0..ot.n_imps) |k| {
            if (!try self.certify_call0_on_s(&ot.plans[k])) return false;
        }
        return true;
    }

    fn exec_bool_jit_fast(
        self: *PreparedImpBatch,
        entry: u32,
        taddr: usize,
        t_slots: []const LeafId,
        cm: u64,
        extra_primed: u64,
    ) error{OutOfMemory}!general_ir.EvalBoolResult {
        assert(self.jit_ready);
        assert(taddr != 0);
        const vm = self.vm;
        const ctx = &vm.jit_ctx;
        vm.err_node = intern.invalid_id;
        jit_rt.refresh_perm(ctx, &self.env.pool);
        ctx.global_leaf_vals = @intFromPtr(self.pctx.leaves.val_ids.items.ptr);
        ctx.nxt_slots_ptr = @intFromPtr(t_slots.ptr);
        ctx.sp_ptr = ctx.stack_base;
        ctx.locals_ptr = ctx.all_locals_ptr;
        zero_run_block(ctx);
        const primed_mask = self.sync_call0(cm, extra_primed);
        ctx.call0_mask = self.parent_call0_mask;
        vm.jit_call0_primed_mask = primed_mask;
        ctx.entry_pc = entry;
        ctx.steps_rem = @intCast(general_ir.max_vm_steps);
        self.rc.packed_ctx = &self.pctx;
        const rc_addr = @intFromPtr(&self.rc);
        ctx.rc_orig_ptr = rc_addr;
        ctx.rc_ptr = rc_addr;
        self.tramp(ctx, taddr);
        if (ctx.tier_b_used != 0) {
            vm.cleanup_run(&self.rc, self.pctx.cur_slots, ctx.n_assigned);
        }
        return switch (ctx.outcome_tag) {
            jit_rt.out_bool => blk: {
                self.capture_call0(ctx.call0_mask);
                break :blk .{ .ok = ctx.outcome_val != 0 };
            },
            jit_rt.out_oom => error.OutOfMemory,
            jit_rt.out_eval_failed => blk: {
                const rc_final: *const VmExec.RunCtx = @ptrFromInt(ctx.rc_ptr);
                if (vm.err_node == intern.invalid_id and ctx.outcome_val < rc_final.spans.len) {
                    vm.err_node = rc_final.spans[ctx.outcome_val];
                }
                self.parent_call0_mask = 0;
                break :blk .eval_failed;
            },
            jit_rt.out_fallback => blk: {
                self.parent_call0_mask = 0;
                break :blk .fallback;
            },
            else => unreachable,
        };
    }

    /// Evaluates pure closed state constraints on `t_slots` reusing this batch's `JitCtx`
    /// without `save_batch_ctx`/`restore_batch_ctx`. Returns `null` on fallback/error.
    pub fn eval_state_constraints_jit(
        self: *PreparedImpBatch,
        ck: *const Checker,
        t_slots: []const LeafId,
        cm: u64,
    ) error{OutOfMemory}!?bool {
        assert(ck.packed_active);
        assert(t_slots.len == ck.packed_schema.total_slots);
        if (!self.jit_ready or !self.ctx_attached) return null;
        const pc = self.pctx.pcode orelse return null;
        const env = self.env;
        if (env.action_constraints.items.len > 0 or
            pc.con_entries.len < env.constraints.items.len)
        {
            return null;
        }
        const ctx = &self.vm.jit_ctx;
        const saved_cur_slots = self.pctx.cur_slots;
        const saved_nxt_slots = self.pctx.nxt_slots;
        const saved_cur_ptr = ctx.cur_ptr;
        defer {
            self.pctx.cur_slots = saved_cur_slots;
            self.pctx.nxt_slots = saved_nxt_slots;
            self.pctx.state_fp_len = 0;
            ctx.cur_ptr = saved_cur_ptr;
        }
        self.pctx.cur_slots = t_slots;
        self.pctx.nxt_slots = null;
        self.pctx.state_fp_len = 0;
        ctx.cur_ptr = @intFromPtr(t_slots.ptr);
        for (env.constraints.items, 0..) |c, i| {
            const ci = env.compiled.constraints[i];
            if (ci.source_node != c.node or !ci.masks_closed or !ci.is_pure_total) return null;
            if (ci.all_covered or (cm & ci.read_cur_mask) == 0) continue;
            const pe = pc.con_entries[i];
            if (pe == general_ir.invalid_pc) return null;
            const taddr = pc.jit.buf.entry_addr(pe) orelse return null;
            self.vm.err_node = intern.invalid_id;
            jit_rt.refresh_perm(ctx, &env.pool);
            ctx.global_leaf_vals = @intFromPtr(self.pctx.leaves.val_ids.items.ptr);
            ctx.nxt_slots_ptr = 0;
            ctx.sp_ptr = ctx.stack_base;
            ctx.locals_ptr = ctx.all_locals_ptr;
            zero_run_block(ctx);
            self.vm.jit_call0_primed_mask = 0;
            ctx.entry_pc = pe;
            ctx.steps_rem = @intCast(general_ir.max_vm_steps);
            self.rc.packed_ctx = &self.pctx;
            const rc_addr = @intFromPtr(&self.rc);
            ctx.rc_orig_ptr = rc_addr;
            ctx.rc_ptr = rc_addr;
            self.tramp(ctx, taddr);
            if (ctx.call0_mask != 0) self.vm_call0_dirty = true;
            if (ctx.tier_b_used != 0) self.vm.cleanup_run(&self.rc, t_slots, ctx.n_assigned);
            if (ctx.outcome_tag == jit_rt.out_oom) return error.OutOfMemory;
            if (ctx.outcome_tag != jit_rt.out_bool) return null;
            if (ctx.outcome_val == 0) return false;
        }
        return true;
    }

    fn eval_imp_memo_fast(
        self: *PreparedImpBatch,
        entry: u32,
        imp_idx: u16,
        proj: general_ir.ImpProjMask,
        orig_taddr: usize,
        t_slots: []const LeafId,
        cm: u64,
    ) error{OutOfMemory}!general_ir.EvalBoolResult {
        const vm = self.vm;
        const model = &self.env.compiled;
        const pcode = self.pctx.pcode.?;
        assert(proj.active);
        assert(entry < pcode.code.len);
        const site: usize = @as(usize, imp_idx) & (ir_common.imp_memo_sites - 1);
        const perm_ptr: *const value.Arena =
            self.env.pool.shared_perm orelse &self.env.pool.arenas[0];
        if (vm.inv_memo_model == model and vm.inv_memo_pcode == pcode and
            vm.inv_memo_perm == perm_ptr)
        {
            const fp = vm.imp_memo_probes[site];
            if (fp >= 256 and @as(u32, vm.imp_memo_hits[site]) * 8 < fp) {
                return self.exec_bool_jit_fast(entry, orig_taddr, t_slots, cm, 0);
            }
        }
        try vm.ensure_imp_memo(model, pcode, &self.env.pool);
        VmExec.decay_memo_site(&vm.imp_memo_probes[site], &vm.imp_memo_hits[site], 1024);
        const probes = vm.imp_memo_probes[site];
        if (probes >= 256 and @as(u32, vm.imp_memo_hits[site]) * 8 < probes) {
            return self.exec_bool_jit_fast(entry, orig_taddr, t_slots, cm, 0);
        }
        var key: value.Fp128 = .{
            .lo = (@as(u64, imp_idx) +% 0x9E37_79B9_7F4A_7C15) *% 0xBF58_476D_1CE4_E5B9,
            .hi = (@as(u64, entry) +% 0x517C_C1B7_2722_0A95) *% 0x94D0_49BB_1331_11EB,
        };
        const items = pcode.imp_proj_items[proj.item_start..][0..proj.item_len];
        if (!ir_vm_call.mix_imp_proj_fp(items, &self.pctx, self.pctx.cur_slots, t_slots, &key)) {
            return self.exec_bool_jit_fast(entry, orig_taddr, t_slots, cm, 0);
        }
        if (ir_vm_call.probe_imp_memo(vm, self.pctx.shared_imp_memo, site, imp_idx, key)) |ok| {
            return .{ .ok = ok };
        }
        const res = try self.exec_bool_jit_fast(entry, orig_taddr, t_slots, cm, 0);
        if (res == .ok and vm.inv_memo_model == model and vm.inv_memo_pcode == pcode) {
            ir_vm_call.store_imp_memo(vm, self.pctx.shared_imp_memo, site, imp_idx, key, res.ok);
        }
        return res;
    }

    fn try_eval_certified(
        self: *PreparedImpBatch,
        entry: u32,
        ord: u16,
        t_slots: []const LeafId,
        cm: u64,
    ) error{OutOfMemory}!?bool {
        assert(self.pctx.schema.active);
        assert(self.opt_tbl != null);
        const ot = self.opt_tbl.?;
        if (ord >= ir_imp_cert.max_cached_imps or !ot.plans[ord].certified) return null;
        const plan = &ot.plans[ord];
        if (plan.is_box_stutter and cm == 0 and try self.certify_call0_on_s(plan)) {
            return true;
        }
        const pc = self.pctx.pcode.?;
        const opt_addr: usize = if (ord < max_cached_taddrs)
            self.opt_taddrs[ord]
        else if (plan.opt_rel > 0 and self.jit_ready)
            pc.jit.buf.entry_addr(entry + plan.opt_rel) orelse 0
        else
            0;
        if (opt_addr == 0) return null;
        var primed: u64 = 0;
        if (!try self.certify_call0_pair(plan, t_slots, cm, &primed)) return null;
        const res = try self.exec_bool_jit_fast(entry, opt_addr, t_slots, cm, primed);
        return if (res == .ok) res.ok else null;
    }

    fn eval_one_compiled(
        self: *PreparedImpBatch,
        p: Pred,
        cp: ?general_ir.CompiledPred,
        pe: u32,
        ord: u16,
        t_slots: []const LeafId,
        cm: u64,
        leaves_ok: bool,
    ) error{OutOfMemory}!?bool {
        assert(p.node != intern.invalid_id);
        assert(self.pctx.schema.active);
        const ci = cp orelse return null;
        const use_packed = self.pctx.code != null and pe != general_ir.invalid_pc;
        const entry = if (use_packed) pe else ci.entry;
        if (ci.source_node != p.node or entry == general_ir.invalid_pc) return null;
        const model = &self.env.compiled;
        if (!use_packed) {
            const saved_code = self.pctx.code;
            const saved_spans = self.pctx.spans;
            self.pctx.code = null;
            self.pctx.spans = null;
            defer {
                self.pctx.code = saved_code;
                self.pctx.spans = saved_spans;
            }
            const res = try self.vm.eval_bool_packed(model, entry, self.env, &self.pctx);
            self.vm_call0_dirty = true;
            return if (res == .ok) res.ok else null;
        }
        if (leaves_ok and self.opt_tbl != null) {
            if (try self.try_eval_certified(entry, ord, t_slots, cm)) |ok| return ok;
        }
        const pc = self.pctx.pcode.?;
        const orig_addr: usize = if (ord < max_cached_taddrs)
            self.orig_taddrs[ord]
        else if (self.jit_ready)
            pc.jit.buf.entry_addr(entry) orelse 0
        else
            0;
        if (self.has_any_imp_proj) {
            if (ir_vm_call.resolve_imp_proj_by_ord(model, pc, entry, ord)) |ih| {
                const res = if (orig_addr != 0)
                    try self.eval_imp_memo_fast(entry, ih.idx, ih.proj, orig_addr, t_slots, cm)
                else blk: {
                    self.vm_call0_dirty = true;
                    break :blk try self.vm.eval_imp_packed_memo(
                        model,
                        entry,
                        ih.idx,
                        ih.proj,
                        self.env,
                        &self.pctx,
                    );
                };
                return if (res == .ok) res.ok else null;
            }
        }
        if (orig_addr != 0) {
            const res = try self.exec_bool_jit_fast(entry, orig_addr, t_slots, cm, 0);
            return if (res == .ok) res.ok else null;
        }
        const res = try self.vm.eval_bool_packed(model, entry, self.env, &self.pctx);
        self.vm_call0_dirty = true;
        return if (res == .ok) res.ok else null;
    }

    /// Evaluates all implied actions for `(cur_slots, t_slots)` in exact predicate order.
    /// Returns the first failing `Pred`, or `null` if all hold.
    pub fn first_false_implied(
        self: *PreparedImpBatch,
        owner: anytype,
        t_slots: []const LeafId,
        cm: u64,
    ) value.Error!?Pred {
        assert(self.pctx.schema.active);
        assert(t_slots.len == self.pctx.cur_slots.len);
        self.pctx.nxt_slots = t_slots;
        const leaves_ok = if (self.opt_tbl) |ot|
            ot.verify_leaves(&self.env.pool, &self.pctx)
        else
            false;
        const preds = self.env.implied_actions.items;
        const compiled = self.env.compiled.implied_actions;
        const entries = if (self.pctx.pcode) |pc| pc.imp_entries else &[_]u32{};
        for (preds, 0..) |p, k| {
            const cp: ?general_ir.CompiledPred = if (k < compiled.len) compiled[k] else null;
            const pe = if (k < entries.len) entries[k] else general_ir.invalid_pc;
            if (try self.eval_one_compiled(p, cp, pe, @intCast(k), t_slots, cm, leaves_ok)) |ok| {
                if (!ok) return p;
                continue;
            }
            self.parent_call0_mask = 0;
            self.vm_call0_dirty = true;
            if (!try eval_ast_fallback(owner, p, &self.pctx)) return p;
        }
        return null;
    }
};

noinline fn eval_ast_fallback(
    owner: anytype,
    p: Pred,
    pctx: *PackedExecCtx,
) value.Error!bool {
    assert(p.node != intern.invalid_id);
    assert(pctx.nxt_slots != null);
    var cur_buf: [packed_row.max_vars]ValueId = undefined;
    var nxt_buf: [packed_row.max_vars]ValueId = undefined;
    const cur_row = try dispatch_mod.materialize_row_buf(
        pctx.schema,
        pctx.leaves,
        pctx.wbuf,
        &owner.env.pool,
        pctx.cur_slots,
        &cur_buf,
    );
    const nxt_row = try dispatch_mod.materialize_row_buf(
        pctx.schema,
        pctx.leaves,
        pctx.wbuf,
        &owner.env.pool,
        pctx.nxt_slots.?,
        &nxt_buf,
    );
    owner.eval_fallbacks += 1;
    return owner.vm.ast_endpoints.eval_pair(owner.env, p, cur_row, nxt_row);
}

/// Evaluates two-row packed predicates (`implied_actions` with O(1) ordinal lookup,
/// or `action_constraints` skipping `find_imp_proj` completely).
pub fn first_false_two_row(
    owner: anytype,
    preds: []const Pred,
    compiled: []const general_ir.CompiledPred,
    entries: []const u32,
    pctx: *PackedExecCtx,
    comptime is_implied: bool,
) value.Error!?usize {
    assert(pctx.schema.active);
    assert(pctx.nxt_slots != null);
    const model = &owner.env.compiled;
    for (preds, 0..) |p, k| {
        const cp: ?general_ir.CompiledPred = if (k < compiled.len) compiled[k] else null;
        const pe = if (k < entries.len) entries[k] else general_ir.invalid_pc;
        if (try eval_two_row_compiled(
            owner,
            model,
            p,
            cp,
            pe,
            @intCast(k),
            pctx,
            is_implied,
        )) |ok| {
            if (!ok) return k;
            continue;
        }
        if (!try eval_ast_fallback(owner, p, pctx)) return k;
    }
    return null;
}

const WorkerImpCache = struct {
    worker_ptr: usize = 0,
    ck_ptr: usize = 0,
    key_hash: u64 = 0,
    leaves_ptr: usize = 0,
    jit_code_ptr: usize = 0,
    last_s_hash: u32 = 0,
    last_s_len: u16 = 0,
    last_s_slots: [packed_row.max_flat_slots]LeafId = undefined,
    batch: PreparedImpBatch = undefined,
    ready: bool = false,
};

threadlocal var tl_worker_imp: WorkerImpCache = .{};

fn prepare_worker_imp_cache(
    d: *WorkerImpCache,
    owner: anytype,
    ck: *const Checker,
    ot: *const ImpOptTable,
    s_slots: []const LeafId,
    pctx: *const PackedExecCtx,
) void {
    assert(pctx.schema.active);
    assert(s_slots.len <= packed_row.max_flat_slots);
    const wptr = @intFromPtr(owner);
    const cptr = @intFromPtr(ck);
    const lptr = @intFromPtr(pctx.leaves);
    const jptr: usize = if (comptime jit_rt.supported)
        (if (pctx.pcode) |pc| (if (pc.jit.buf.code_ptr) |cp| @intFromPtr(cp) else 0) else 0)
    else
        0;
    const sh = hash_raw_row(s_slots);
    const same_run = d.ready and d.worker_ptr == wptr and d.ck_ptr == cptr and
        d.key_hash == ot.key_hash and d.leaves_ptr == lptr and d.jit_code_ptr == jptr;
    if (!same_run) {
        d.batch = PreparedImpBatch.init(
            &owner.vm,
            owner.env,
            ck,
            s_slots,
            pctx.wbuf,
            pctx.op_cache,
        );
        d.batch.detach_jit();
        d.worker_ptr = wptr;
        d.ck_ptr = cptr;
        d.key_hash = ot.key_hash;
        d.leaves_ptr = lptr;
        d.jit_code_ptr = jptr;
        d.last_s_hash = sh;
        d.last_s_len = @intCast(s_slots.len);
        @memcpy(d.last_s_slots[0..s_slots.len], s_slots);
        d.ready = true;
        return;
    }
    const same_parent = d.last_s_hash == sh and d.last_s_len == s_slots.len and
        std.mem.eql(LeafId, d.last_s_slots[0..s_slots.len], s_slots);
    if (!same_parent) {
        d.batch.rebind_parent(s_slots);
        d.batch.detach_jit();
        d.last_s_hash = sh;
        d.last_s_len = @intCast(s_slots.len);
        @memcpy(d.last_s_slots[0..s_slots.len], s_slots);
    }
    d.batch.pctx.cur_slots = s_slots;
    d.batch.pctx.wbuf = pctx.wbuf;
    d.batch.pctx.op_cache = pctx.op_cache;
    d.batch.pctx.shared_imp_memo = pctx.shared_imp_memo;
    d.batch.vm_call0_dirty = true;
    if (!d.batch.jit_ready and (comptime jit_rt.supported) and
        d.batch.pctx.pcode != null and d.batch.pctx.pcode.?.jit.buf.code_ptr != null and
        owner.vm.jit_ctx.vm_ptr != 0)
    {
        d.batch.init_tables_and_jit();
        d.batch.detach_jit();
    }
}

/// Worker-side certified implied-action evaluator:
/// - Zero-overhead stutter-skip when `cm == 0` and all implied actions are certified `[A]_v`.
/// - Zero-overhead pass-through to `first_false_two_row` when no hoisted `opt_rel` exists.
/// - Reuses parent-scoped `WorkerImpCache` (`taddrs` + `call0_vals`) when hoisting is active.
pub fn eval_worker_implied_opt(
    owner: anytype,
    ck: *const Checker,
    s_slots: []const LeafId,
    t_slots: []const LeafId,
    cm: u64,
    pctx: *PackedExecCtx,
) value.Error!bool {
    assert(pctx.schema.active);
    assert(t_slots.len == s_slots.len);
    const pc = pctx.pcode orelse {
        return (try first_false_two_row(
            owner,
            owner.env.implied_actions.items,
            owner.env.compiled.implied_actions,
            ck.packed_code.imp_entries,
            pctx,
            true,
        )) == null;
    };
    const ot = ir_imp_cert.get_imp_opt_table(
        &owner.env.compiled,
        pctx.schema,
        &owner.env.pool,
        &owner.env.def_cache,
        pc,
    );
    if (cm == 0 and ot.all_box_stutter_no_call0 and ot.verify_leaves(&owner.env.pool, pctx)) {
        return true;
    }
    const has_jit_code = (comptime jit_rt.supported) and !owner.vm.disable_jit and
        pc.jit.buf.code_ptr != null and owner.vm.jit_ctx.vm_ptr != 0;
    if (!ot.any_has_opt_rel and (cm != 0 or !ot.all_box_stutter) and !has_jit_code) {
        return (try first_false_two_row(
            owner,
            owner.env.implied_actions.items,
            owner.env.compiled.implied_actions,
            pc.imp_entries,
            pctx,
            true,
        )) == null;
    }
    const d = &tl_worker_imp;
    prepare_worker_imp_cache(d, owner, ck, ot, s_slots, pctx);
    if (cm == 0 and ot.all_box_stutter and
        try d.batch.certify_all_box_stutter_on_s(ot, t_slots))
    {
        return true;
    }
    if (d.batch.jit_ready) {
        d.batch.attach_jit(&pc.jit.buf);
        d.batch.vm.jit_ctx.cur_ptr = @intFromPtr(s_slots.ptr);
    }
    defer d.batch.detach_jit();
    return (try d.batch.first_false_implied(owner, t_slots, cm)) == null;
}

inline fn eval_two_row_compiled(
    owner: anytype,
    model: *const general_ir.CompiledModel,
    p: Pred,
    cp: ?general_ir.CompiledPred,
    pe: u32,
    ord: u16,
    pctx: *PackedExecCtx,
    comptime is_implied: bool,
) error{OutOfMemory}!?bool {
    assert(p.node != intern.invalid_id);
    assert(pctx.schema.active);
    const ci = cp orelse return null;
    const use_packed = pctx.code != null and pe != general_ir.invalid_pc;
    const entry = if (use_packed) pe else ci.entry;
    if (ci.source_node != p.node or entry == general_ir.invalid_pc) return null;
    const saved_code = pctx.code;
    const saved_spans = pctx.spans;
    if (pctx.code != null and pe == general_ir.invalid_pc) {
        pctx.code = null;
        pctx.spans = null;
    }
    defer if (saved_code != null and pctx.code == null) {
        pctx.code = saved_code;
        pctx.spans = saved_spans;
    };
    const lookup: ir_vm_call.ImpLookup = if (is_implied) .{ .ordinal = ord } else .non_implied;
    const res = try ir_vm_call.eval_pred_packed_indexed(
        &owner.vm,
        model,
        ci,
        entry,
        lookup,
        owner.env,
        pctx,
    );
    return if (res == .ok) res.ok else null;
}
