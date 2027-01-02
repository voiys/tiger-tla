//! VmExec entry points, action batches and JIT op dispatch.
const std = @import("std");
const assert = std.debug.assert;
const builtin = @import("builtin");
const intern = @import("intern.zig");
const invalid = intern.invalid_id;
const value = @import("value.zig");
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const none = value.none;
const eval = @import("eval.zig");
const ModelEnv = eval.ModelEnv;
const jit_rt = @import("jit_rt.zig");
const packed_row = @import("packed_row.zig");
const jit_backend = if (builtin.target.cpu.arch == .aarch64)
    @import("jit_a64.zig")
else
    @import("jit_x64.zig");
const ir_types = @import("general_ir_types.zig");
const invalid_pc = ir_types.invalid_pc;
const invalid_u16 = ir_types.invalid_u16;
const Op = ir_types.Op;
const Inst = ir_types.Inst;
const CompiledAction = ir_types.CompiledAction;
const general_ir = @import("general_ir.zig");
const ActionResult = general_ir.ActionResult;
const CompiledModel = general_ir.CompiledModel;
const EvalBoolResult = general_ir.EvalBoolResult;
const EvalValResult = general_ir.EvalValResult;
const PackedExecCtx = general_ir.PackedExecCtx;
const RunOutcome = general_ir.RunOutcome;
const max_mask_vars = general_ir.max_mask_vars;
const max_vm_stack = general_ir.max_vm_stack;
const max_vm_steps = general_ir.max_vm_steps;
const ir_vm = @import("general_ir_vm.zig");
const VmExec = ir_vm.VmExec;
const BatchStepResult = VmExec.BatchStepResult;
const JitStatus = VmExec.JitStatus;
const PackedActionBatch = VmExec.PackedActionBatch;
const RunCtx = VmExec.RunCtx;
const StepStatus = VmExec.StepStatus;
const VmState = VmExec.VmState;
const to_jit_status = VmExec.to_jit_status;
const try_inline_contains = VmExec.try_inline_contains;

/// Initializes `self` in place without emitting a full-struct `.rodata` default template.
/// Leaves scratch arrays (`stack`, `locals`, `calls`, `loops`, `cps`, etc.) uninitialized.
pub fn init_in_place(self: *VmExec, memo_scale_shift: u3) void {
    assert(memo_scale_shift <= 7);
    @memset(&self.nxt_buf, none);
    self.except_var = invalid_u16;
    self.except_packed = false;
    self.except_direct = false;
    self.except_leaf_depth = 0;
    self.except_leaf_slot = 0;
    self.build_buf = .empty;
    self.build_keys = .empty;
    self.build_gpa = null;
    self.rec_memo = &.{};
    self.ast_endpoints = .{};
    self.rec_memo_pool = null;
    self.rec_memo_perm = null;
    self.rec_memo_model = null;
    self.rec_memo_gen = 0;
    self.rec_memo_promoted = 0;
    self.rec_memo_sync = .{};
    @memset(&self.rec_memo_probes, 0);
    @memset(&self.rec_memo_hits, 0);
    @memset(std.mem.asBytes(&self.rec0_mru), 0);
    self.dyadic_strings = null;
    self.dyadic_den_str = intern.invalid_id;
    self.dyadic_num_str = intern.invalid_id;
    self.inv_memo = &.{};
    self.inv_memo_gpa = null;
    self.inv_memo_model = null;
    self.inv_memo_pcode = null;
    self.inv_memo_perm = null;
    self.inv_memo_gen = 0;
    @memset(&self.inv_memo_probes, 0);
    @memset(&self.inv_memo_hits, 0);
    self.imp_memo = &.{};
    self.imp_memo_gpa = null;
    @memset(&self.imp_memo_probes, 0);
    @memset(&self.imp_memo_hits, 0);
    self.rec_memo_gpa = null;
    self.nested_vm = null;
    self.nested_vm_gpa = null;
    self.jit_call0_primed_mask = 0;
    @memset(&self.ps_emitted, 0);
    @memset(&self.ps_mark_active, false);
    @memset(&self.loop_mark_active, false);
    @memset(&self.loop_mark_tainted, false);
    self.loop_mark_count = 0;
    self.quant_rewind_ok = false;
    self.err_node = invalid;
    self.disable_jit = false;
    self.skip_top_rec_memo = false;
    self.memo_scale_shift = memo_scale_shift;
    self.interp_steps = 0;
    init_cache_fields(self);
    if (comptime jit_rt.supported) {
        self.jit_ctx = .{};
        @memset(&self.ctor_cache, .{});
    }
    self.jit_st = .{};
    assert(self.except_var == invalid_u16);
    assert(self.nxt_buf[0] == none);
}

fn init_cache_fields(self: *VmExec) void {
    assert(self.interp_steps == 0);
    self.mat_cur_mask = 0;
    self.mat_cur_pctx = 0;
    self.mat_cur_ptr = 0;
    self.mat_cur_epoch = 0;
    self.mat_cur_pool = null;
    self.mat_cur_leaves = null;
    self.mat_cur_wbuf = null;
    self.mat_cur_schema = null;
    self.mat_nxt_edge_mask = 0;
    self.mat_nxt_edge_epoch = 0;
    self.mat_nxt_edge_pool = null;
    self.mat_nxt_edge_leaves = null;
    self.mat_nxt_edge_wbuf = null;
    self.mat_nxt_edge_schema = null;
    self.rec_memo_disabled_mask = 0;
    self.ctor_cache_pool = null;
    self.ctor_cache_perm = null;
    assert(self.mat_cur_mask == 0);
}

pub fn deinit(self: *VmExec, gpa: std.mem.Allocator) void {
    assert(self.build_buf.items.len <= self.build_buf.capacity);
    assert(self.build_keys.items.len <= self.build_keys.capacity);
    const bgpa = self.build_gpa orelse gpa;
    self.build_buf.deinit(bgpa);
    self.build_keys.deinit(bgpa);
    self.build_gpa = null;
    self.ast_endpoints.deinit(gpa);
    if (self.rec_memo.len > 0) (self.rec_memo_gpa orelse gpa).free(self.rec_memo);
    self.rec_memo = &.{};
    if (self.inv_memo.len > 0) (self.inv_memo_gpa orelse gpa).free(self.inv_memo);
    self.inv_memo = &.{};
    if (self.imp_memo.len > 0) (self.imp_memo_gpa orelse gpa).free(self.imp_memo);
    self.imp_memo = &.{};
    if (self.rec_memo_pool) |mp| {
        mp.deinit();
        (self.rec_memo_gpa orelse gpa).destroy(mp);
        self.rec_memo_pool = null;
    }
    if (self.nested_vm) |nvm| {
        const ngpa = self.nested_vm_gpa orelse gpa;
        nvm.deinit(ngpa);
        ngpa.destroy(nvm);
        self.nested_vm = null;
    }
    self.rec_memo_gpa = null;
    self.inv_memo_gpa = null;
    self.imp_memo_gpa = null;
    self.nested_vm_gpa = null;
}

pub inline fn outcome_to_bool(out: RunOutcome, done_is_false: bool) EvalBoolResult {
    return switch (out) {
        .bool_v => |b| .{ .ok = b },
        .action_done => if (done_is_false) .{ .ok = false } else unreachable,
        .fallback => .fallback,
        .eval_failed => .eval_failed,
        else => unreachable,
    };
}

pub inline fn outcome_to_val(out: RunOutcome) EvalValResult {
    return switch (out) {
        .val => |v| .{ .ok = v },
        .fallback => .fallback,
        .eval_failed => .eval_failed,
        else => unreachable,
    };
}

pub inline fn finish_action_outcome(
    out: RunOutcome,
    rows: anytype,
    rows_base: usize,
    acts: *std.ArrayList(u32),
    acts_base: usize,
) ActionResult {
    if (out == .action_done) return .done;
    value.truncate_list(rows, rows_base);
    value.truncate_list(acts, acts_base);
    return switch (out) {
        .fallback => .fallback,
        .eval_failed => .eval_failed,
        else => unreachable,
    };
}

pub fn eval_bool(
    self: *VmExec,
    model: *const CompiledModel,
    entry: u32,
    env: *ModelEnv,
    cur: []const ValueId,
    nxt: ?[]const ValueId,
) error{OutOfMemory}!EvalBoolResult {
    assert(entry < model.code.len);
    assert(cur.len <= max_mask_vars);
    var rc = RunCtx.for_model(model, model.code, model.spans, env, cur);
    rc.nxt = nxt;
    return outcome_to_bool(try self.run(&rc, entry), false);
}

pub fn eval_val(
    self: *VmExec,
    model: *const CompiledModel,
    entry: u32,
    env: *ModelEnv,
    cur: []const ValueId,
    nxt: ?[]const ValueId,
) error{OutOfMemory}!EvalValResult {
    assert(entry < model.code.len);
    assert(cur.len <= max_mask_vars);
    var rc = RunCtx.for_model(model, model.code, model.spans, env, cur);
    rc.nxt = nxt;
    return outcome_to_val(try self.run(&rc, entry));
}

pub fn exec_action(
    self: *VmExec,
    model: *const CompiledModel,
    entry: u32,
    env: *ModelEnv,
    cur: []const ValueId,
    n_vars: u32,
    rows: *std.ArrayList(ValueId),
    acts: *std.ArrayList(u32),
    action_id: u32,
) error{OutOfMemory}!ActionResult {
    assert(entry < model.code.len);
    assert(n_vars <= max_mask_vars);
    assert(cur.len == n_vars);
    assert(n_vars == 0 or self.nxt_buf[0] == none);
    const rows_base = rows.items.len;
    const acts_base = acts.items.len;
    var rc = RunCtx.for_model(model, model.code, model.spans, env, cur);
    rc.n_vars = n_vars;
    rc.rows = rows;
    rc.acts = acts;
    rc.action_id = action_id;
    return finish_action_outcome(try self.run(&rc, entry), rows, rows_base, acts, acts_base);
}

/// Evaluates `ENABLED <<A>>_v` where `A` is compiled at `entry` and `v` resolves to
/// `changed_vars`. Returns `.fallback` if any emitted witness is under-specified.
pub fn exec_enabled(
    self: *VmExec,
    model: *const CompiledModel,
    entry: u32,
    env: *ModelEnv,
    cur: []const ValueId,
    n_vars: u32,
    changed_vars: []const u8,
    enabled_plain: bool,
) error{OutOfMemory}!EvalBoolResult {
    assert(entry < model.code.len);
    assert(n_vars <= max_mask_vars);
    assert(cur.len == n_vars);
    assert(n_vars == 0 or self.nxt_buf[0] == none);
    var rc = RunCtx.for_model(model, model.code, model.spans, env, cur);
    rc.n_vars = n_vars;
    rc.enabled_vars = if (enabled_plain) null else changed_vars;
    rc.enabled_plain = enabled_plain;
    return outcome_to_bool(try self.run(&rc, entry), true);
}

pub fn exec_enabled_packed(
    self: *VmExec,
    model: *const CompiledModel,
    entry: u32,
    env: *ModelEnv,
    pctx: *PackedExecCtx,
    n_vars: u32,
    changed_vars: []const u8,
    enabled_plain: bool,
) error{OutOfMemory}!EvalBoolResult {
    assert(entry < model.code.len);
    assert(n_vars <= max_mask_vars);
    assert(pctx.schema.active);
    var rc = RunCtx.for_model(model, model.code, model.spans, env, &.{});
    rc.n_vars = n_vars;
    rc.enabled_vars = if (enabled_plain) null else changed_vars;
    rc.enabled_plain = enabled_plain;
    rc.packed_ctx = pctx;
    return outcome_to_bool(try self.run(&rc, entry), true);
}

/// Returns `true` iff `cur` provably fails the action's leading dispatch equality filter.
pub fn eval_dispatch_val_skip(
    ca: CompiledAction,
    pool: *ValuePool,
    actual: ValueId,
) error{OutOfMemory}!bool {
    assert(actual != none);
    assert(ca.index_var != invalid_u16);
    const err_len = pool.err_msg.items.len;
    defer pool.restore_err_len(err_len);
    return switch (ca.index_op) {
        .none => false,
        .eq, .ne => blk: {
            const want_eq = ca.index_op == .eq;
            if (actual == ca.index_val) break :blk !want_eq;
            const eq = pool.value_eq(actual, ca.index_val) catch |err|
                if (err == error.OutOfMemory) return error.OutOfMemory else break :blk false;
            break :blk eq != want_eq;
        },
        .elem_in_var => blk: {
            const m = (packed_row.fast_set_mem(pool, ca.index_val, actual) catch |err|
                if (err == error.OutOfMemory)
                    return error.OutOfMemory
                else
                    break :blk false) orelse break :blk false;
            break :blk !m;
        },
        .head_field_eq => eval_head_field_skip(ca, pool, actual),
    };
}

pub fn eval_head_field_skip(
    ca: CompiledAction,
    pool: *ValuePool,
    actual: ValueId,
) error{OutOfMemory}!bool {
    assert(ca.index_op == .head_field_eq);
    assert(actual != none);
    if (actual == pool.empty_tuple) return true;
    const e = pool.get(actual);
    if (e.tag != .tuple or e.n == 0) return false;
    const hd = pool.kid(actual, 0);
    const he = pool.get(hd);
    if (he.tag != .record) return false;
    const fnames = pool.kids_slice(hd)[0..he.n];
    for (fnames, 0..) |fnm, fi| {
        if (fnm == ca.index_head_field) {
            const fv = pool.kid(hd, he.n + @as(u32, @intCast(fi)));
            if (fv == ca.index_head_val) return false;
            const eq = pool.value_eq(fv, ca.index_head_val) catch |err|
                if (err == error.OutOfMemory) return error.OutOfMemory else return false;
            return !eq;
        }
    }
    return false;
}

pub fn lookup_fcn_key(pool: *ValuePool, base: ValueId, key: ValueId) error{OutOfMemory}!?ValueId {
    assert(base != none);
    assert(key != none);
    assert(pool.empty_set != none);
    if (pool.fcn_apply_fast(base, key)) |v| return v;
    if (!pool.is_fcn_like(base)) return null;
    const pos = pool.fcn_find(base, key) catch |err|
        if (err == error.OutOfMemory) return error.OutOfMemory else return null;
    const p = pos orelse return null;
    return pool.fcn_val_at(base, p);
}

pub fn dispatch_skip(
    ca: CompiledAction,
    pool: *ValuePool,
    cur: []const ValueId,
) error{OutOfMemory}!bool {
    assert(ca.index_var != invalid_u16);
    assert(ca.index_var < cur.len);
    if (ca.index_op == .none) return false;
    const err_len = pool.err_msg.items.len;
    defer pool.restore_err_len(err_len);
    var actual = cur[ca.index_var];
    if (ca.index_key != none) {
        actual = (try lookup_fcn_key(pool, actual, ca.index_key)) orelse return false;
        if (ca.index_key2 != none) {
            actual = (try lookup_fcn_key(pool, actual, ca.index_key2)) orelse return false;
        }
    }
    return eval_dispatch_val_skip(ca, pool, actual);
}

pub fn eval_bool_packed(
    self: *VmExec,
    model: *const CompiledModel,
    entry: u32,
    env: *ModelEnv,
    pctx: *PackedExecCtx,
) error{OutOfMemory}!EvalBoolResult {
    const code = pctx.code orelse model.code;
    const spans = pctx.spans orelse model.spans;
    assert(entry < code.len);
    assert(pctx.schema.active);
    var rc = RunCtx.for_model(model, code, spans, env, &.{});
    rc.packed_ctx = pctx;
    if (comptime jit_rt.supported) jit: {
        const pc = (if (self.disable_jit) null else pctx.pcode) orelse break :jit;
        if (@intFromPtr(code.ptr) != pc.jit.buf.code_src_ptr) break :jit;
        const taddr = pc.jit.buf.entry_addr(entry) orelse break :jit;
        const jr = try jit_rt.exec_bool_packed(self, &rc, entry, &pc.jit.buf, taddr);
        return outcome_to_bool(jr, false);
    }
    return outcome_to_bool(try self.run(&rc, entry), false);
}

pub fn eval_val_packed(
    self: *VmExec,
    model: *const CompiledModel,
    entry: u32,
    env: *ModelEnv,
    pctx: *PackedExecCtx,
) error{OutOfMemory}!EvalValResult {
    const code = pctx.code orelse model.code;
    const spans = pctx.spans orelse model.spans;
    assert(entry < code.len);
    assert(pctx.schema.active);
    var rc = RunCtx.for_model(model, code, spans, env, &.{});
    rc.packed_ctx = pctx;
    return outcome_to_val(try self.run(&rc, entry));
}

pub fn eval_bool_with_locals(
    self: *VmExec,
    model: *const CompiledModel,
    entry: u32,
    env: *ModelEnv,
    cur: []const ValueId,
    pctx: ?*PackedExecCtx,
    init_locals: []const ValueId,
) error{OutOfMemory}!EvalBoolResult {
    const code = if (pctx) |p| (p.code orelse model.code) else model.code;
    const spans = if (pctx) |p| (p.spans orelse model.spans) else model.spans;
    assert(entry < code.len);
    assert(init_locals.len <= 4);
    for (init_locals, 0..) |v, i| self.locals[i] = v;
    var rc = RunCtx.for_model(model, code, spans, env, cur);
    rc.packed_ctx = pctx;
    return outcome_to_bool(try self.run(&rc, entry), false);
}

pub fn exec_action_packed(
    self: *VmExec,
    model: *const CompiledModel,
    entry: u32,
    env: *ModelEnv,
    pctx: *PackedExecCtx,
    n_vars: u32,
    acts: *std.ArrayList(u32),
    action_id: u32,
) error{OutOfMemory}!ActionResult {
    const use_code = pctx.code orelse model.code;
    const use_spans = pctx.spans orelse model.spans;
    assert(entry < use_code.len);
    assert(n_vars <= max_mask_vars);
    assert(pctx.schema.active);
    const out_rows = pctx.out_packed_rows.?;
    const rows_base = out_rows.items.len;
    const acts_base = acts.items.len;
    var rc = RunCtx.for_model(model, use_code, use_spans, env, &.{});
    rc.n_vars = n_vars;
    rc.acts = acts;
    rc.action_id = action_id;
    rc.packed_ctx = pctx;
    return finish_action_outcome(
        try self.run(&rc, entry),
        out_rows,
        rows_base,
        acts,
        acts_base,
    );
}

pub inline fn batch_has_native_loop(batch: *const PackedActionBatch) bool {
    assert(batch.jit.code_ptr != null);
    return batch.jit.batch_tramp_off != invalid_pc;
}

pub inline fn exec_action_batch_mask(
    batch: *PackedActionBatch,
    entries: []const u32,
    mask: *u64,
    stutter_out: *u32,
) error{OutOfMemory}!BatchStepResult {
    assert(batch.jit.batch_tramp_off != invalid_pc);
    assert(batch.rc.packed_ctx != null);
    return jit_rt.exec_prepared_batch_step(batch, entries, mask, stutter_out);
}

pub inline fn prepare_action_batch(
    self: *VmExec,
    model: *const CompiledModel,
    env: *ModelEnv,
    pctx: *PackedExecCtx,
    n_vars: u32,
    acts: *std.ArrayList(u32),
    stutter_ok: bool,
) ?PackedActionBatch {
    assert(pctx.schema.active);
    assert(n_vars <= max_mask_vars);
    if (comptime !jit_rt.supported) return null;
    if (self.disable_jit) return null;
    const pcode = pctx.pcode orelse return null;
    const use_code = pctx.code orelse model.code;
    if (pcode.jit.buf.code_ptr == null or
        @intFromPtr(use_code.ptr) != pcode.jit.buf.code_src_ptr)
    {
        return null;
    }
    return jit_rt.prepare_packed_actions(
        self,
        model,
        &env.pool,
        &env.ctx,
        &env.def_cache,
        pctx,
        n_vars,
        acts,
        &pcode.jit.buf,
        stutter_ok,
    );
}

pub inline fn exec_action_batch_one(
    batch: *PackedActionBatch,
    entry: u32,
    action_id: u32,
    stutter_out: *u32,
) error{OutOfMemory}!ActionResult {
    assert(entry < batch.rc.code.len);
    assert(batch.rc.packed_ctx != null);
    const pctx = batch.rc.packed_ctx.?;
    const out_rows = pctx.out_packed_rows.?;
    const acts = batch.rc.acts.?;
    const rows_base = out_rows.items.len;
    const acts_base = acts.items.len;
    const target_addr = batch.jit.entry_addr(entry) orelse {
        batch.rc.action_id = action_id;
        const out = try batch.vm.run_interp(&batch.rc, entry);
        if (out == .action_done) return .done;
        value.truncate_list(out_rows, rows_base);
        value.truncate_list(acts, acts_base);
        return switch (out) {
            .fallback => .fallback,
            .eval_failed => .eval_failed,
            else => unreachable,
        };
    };
    const out = try jit_rt.exec_prepared_action(batch, entry, target_addr, action_id);
    if (out == .action_done) {
        stutter_out.* += batch.vm.jit_ctx.stutter_count;
        return .done;
    }
    value.truncate_list(out_rows, rows_base);
    value.truncate_list(acts, acts_base);
    return switch (out) {
        .fallback => .fallback,
        .eval_failed => .eval_failed,
        else => unreachable,
    };
}

pub inline fn run(self: *VmExec, rc: *const RunCtx, entry: u32) error{OutOfMemory}!RunOutcome {
    assert(entry < rc.code.len);
    if (comptime jit_rt.supported) jit: {
        const unit = self.run_jit_unit(rc) orelse break :jit;
        if (@intFromPtr(rc.code.ptr) != unit.buf.code_src_ptr) break :jit;
        const addr = unit.entry_addr(entry) orelse break :jit;
        return jit_rt.exec_run(self, rc, entry, &unit.buf, addr);
    }
    return self.run_interp(rc, entry);
}

/// The JIT unit that may cover `rc.code`: the packed unit when there is one, else the
/// live unit under a packed context, else the model's own unit.
pub inline fn run_jit_unit(self: *const VmExec, rc: *const RunCtx) ?*const jit_backend.NativeJit {
    assert(rc.code.len > 0);
    assert(rc.code.len == rc.spans.len);
    if (self.disable_jit) return null;
    const pctx = rc.packed_ctx orelse return &rc.model.jit;
    if (pctx.pcode) |pcode| return &pcode.jit;
    return pctx.live_jit;
}

/// Compact non-threaded bytecode loop for wasm32 (no computed-goto; avoids 124x `br_table` bloat).
fn run_interp_wasm(
    self: *VmExec,
    rc: *const RunCtx,
    rc_active: *RunCtx,
    st: *VmState,
    steps: *u64,
) error{OutOfMemory}!RunOutcome {
    assert(st.pc < rc_active.code.len);
    assert(rc.code.len == rc.spans.len);
    while (true) {
        const cur_pc = st.pc;
        const inst = rc_active.code[cur_pc];
        st.pc = cur_pc + 1;
        if (inst.op == .rec_fold_rev_reduce) {
            const base = self.builds[st.bp - 1].buf_base;
            steps.* += 5 * (self.build_buf.items.len - base) + 5;
            if (steps.* >= max_vm_steps) return .fallback;
        }
        if (try self.step_one_interp(rc, rc_active, inst, cur_pc, st)) |out| return out;
        steps.* += 1;
        if (steps.* >= max_vm_steps) return .fallback;
    }
}

pub noinline fn run_interp(
    self: *VmExec,
    rc_ptr: *const RunCtx,
    entry: u32,
) error{OutOfMemory}!RunOutcome {
    @setEvalBranchQuota(20000);
    const rc = rc_ptr.*;
    assert(entry < rc.code.len);
    assert(rc.code.len == rc.spans.len);
    assert(rc.pool.empty_set != none);
    self.err_node = invalid;
    var rc_active = rc;
    const orig_cur_slots = if (rc.packed_ctx) |pctx| pctx.cur_slots else &.{};
    if (rc.packed_ctx) |pctx| {
        if (rc.acts != null or rc.enabled_plain or rc.enabled_vars != null) {
            const stride: usize = pctx.schema.total_slots;
            @memcpy(self.nxt_packed[0..stride], pctx.cur_slots[0..stride]);
        }
    }
    var st: VmState = .{ .base = entry, .pc = entry };
    const prev_quant_rewind_ok = self.quant_rewind_ok;
    self.quant_rewind_ok = rc.pool.shared_perm == null and
        rc.rows == null and rc.acts == null and
        !rc.enabled_plain and rc.enabled_vars == null and
        rc.packed_ctx == null;
    defer self.quant_rewind_ok = prev_quant_rewind_ok;
    defer self.cleanup_run(&rc, orig_cur_slots, st.n_assigned);
    var steps: u64 = 0;
    defer self.interp_steps += steps + 1;
    if (comptime builtin.target.cpu.arch == .wasm32) {
        return run_interp_wasm(self, &rc, &rc_active, &st, &steps);
    }
    var cur_pc: usize = st.pc;
    var inst: Inst = rc_active.code[cur_pc];
    st.pc = cur_pc + 1;
    sw: switch (inst.op) {
        inline else => |op| {
            if (op == .rec_fold_rev_reduce) {
                const base = self.builds[st.bp - 1].buf_base;
                steps += 5 * (self.build_buf.items.len - base) + 5;
                if (steps >= max_vm_steps) return .fallback;
            }
            if (try self.step_op(op, &rc, &rc_active, inst, cur_pc, &st)) |out| return out;
            steps += 1;
            if (steps >= max_vm_steps) return .fallback;
            cur_pc = st.pc;
            inst = rc_active.code[cur_pc];
            st.pc = cur_pc + 1;
            continue :sw inst.op;
        },
    }
}

pub noinline fn exec_in_domain_jit(
    self: *VmExec,
    want_in: bool,
    pool: *ValuePool,
    sp: *usize,
) error{OutOfMemory}!StepStatus {
    assert(sp.* >= 2);
    assert(pool.empty_set != none);
    assert(sp.* <= max_vm_stack);
    return self.exec_in_domain(want_in, pool, sp);
}

pub noinline fn exec_binary_stdlib_jit(
    self: *VmExec,
    op: Op,
    flags: u8,
    rc: *const RunCtx,
    pool: *ValuePool,
    sp: *usize,
) JitStatus {
    assert(sp.* >= 2);
    assert(pool.empty_set != none);
    assert(sp.* <= max_vm_stack);
    inline for ([_]Op{
        .set_cup, .set_cap, .set_diff, .seq_cat, .fcn_single, .fcn_combine, .fcn_set,
    }) |t| {
        if (op == t) return to_jit_status(self.exec_binary_stdlib(t, flags, rc, pool, sp));
    }
    unreachable;
}

pub noinline fn exec_unary_val_jit(
    self: *VmExec,
    op: Op,
    pool: *ValuePool,
    sp: *usize,
) error{OutOfMemory}!StepStatus {
    assert(sp.* >= 1);
    assert(pool.empty_set != none);
    assert(sp.* <= max_vm_stack);
    inline for ([_]Op{ .powerset, .big_union, .domain }) |t| {
        if (op == t) return self.exec_unary_val(t, pool, sp);
    }
    unreachable;
}

pub noinline fn exec_stack_misc_jit(
    self: *VmExec,
    rc: *const RunCtx,
    inst: Inst,
    sp: *usize,
) JitStatus {
    assert(sp.* <= max_vm_stack);
    assert(rc.pool.empty_set != none);
    const pool = rc.pool;
    switch (inst.op) {
        .mk_tuple, .mk_record, .mk_rec_set, .mk_set, .cross => {
            return to_jit_status(self.exec_ctor_op(rc.model, inst, pool, sp));
        },
        .subseteq => return to_jit_status(self.exec_subseteq(pool, sp)),
        .set_enum_subseteq => return to_jit_status(self.exec_set_enum_subseteq(inst, pool, sp)),
        .check_set => return to_jit_status(self.exec_check_set(pool, inst.flags, sp)),
        .eq, .ne => {
            assert(inst.flags != 0);
            return to_jit_status(if ((inst.flags & 3) == 1)
                self.exec_eq_record(rc.model, inst, inst.op == .ne, pool, sp)
            else
                self.exec_eq_tuple(inst, inst.op == .ne, pool, sp));
        },
        .choose_init => {
            assert((inst.flags & 0x40) != 0);
            return to_jit_status(self.exec_choose_extrema(inst, pool, sp));
        },
        .check_in_set => {
            assert(sp.* >= 2);
            const sv = self.stack[sp.* - 1];
            const v = self.stack[sp.* - 2];
            if (try_inline_contains(pool, sv, v)) |has| {
                sp.* -= 2;
                return if (has) .ok else .fallback;
            }
            return to_jit_status(self.exec_check_in_set(pool, sp));
        },
        .assert_true => return to_jit_status(self.exec_assert_true(pool, sp)),
        .fcn_apply => return to_jit_status(self.exec_fcn_apply_slow(inst.a, pool, sp)),
        .call_builtin => return self.exec_builtin_fast_jit(rc, inst, sp),
        else => unreachable,
    }
}

pub noinline fn exec_var_load_jit(
    self: *VmExec,
    rc: *const RunCtx,
    inst: Inst,
    st: *VmState,
) JitStatus {
    assert(st.sp <= max_vm_stack);
    assert(rc.pool.empty_set != none);
    assert(rc.code.len == rc.spans.len);
    if (inst.op == .load_def_cache) {
        if (st.sp >= max_vm_stack) return .fallback;
        const v = rc.def_cache.get(rc.model.def_keys[inst.a]) orelse return .fallback;
        self.stack[st.sp] = v;
        st.sp += 1;
        return .ok;
    }
    inline for ([_]Op{
        .load_cur_var,            .load_nxt_var,           .eq_cur_nxt_var,
        .eq_nxt_var_except1,      .eq_fcn_except1,         .load_cur_var_idx1,
        .load_cur_var_idx2,       .load_cur_var_field,     .load_cur_var_idx1_field,
        .load_cur_var_idx2_field, .load_cur_slot,          .check_cur_fcn,
        .bit_test_slot,           .eq_cur_bitset_const,    .in_cur_bitset,
        .check_packed_type,       .check_packed_type_idx1, .load_packed_const,
        .load_schema_dom_idx1,
    }) |t| {
        if (inst.op == t) return to_jit_status(self.exec_var_load_op(t, rc, inst, st));
    }
    unreachable;
}
