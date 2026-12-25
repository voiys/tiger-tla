//! VmExec interpreter step loop and fingerprint mixing.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const NodeId = ast.NodeId;
const value = @import("value.zig");
const ValuePool = value.ValuePool;
const none = value.none;
const ir_types = @import("general_ir_types.zig");
const packed_row = @import("packed_row.zig");
const Op = ir_types.Op;
const Inst = ir_types.Inst;
const general_ir = @import("general_ir.zig");
const PackedExecCtx = general_ir.PackedExecCtx;
const RunOutcome = general_ir.RunOutcome;
const max_mask_vars = general_ir.max_mask_vars;
const max_vm_loops = general_ir.max_vm_loops;
const max_vm_stack = general_ir.max_vm_stack;
const ir_common = @import("general_ir_common.zig");
const max_vm_cps = ir_common.max_vm_cps;
const ir_vm = @import("general_ir_vm.zig");
const ir_vm_choice = @import("general_ir_vm_choice.zig");
const VmExec = ir_vm.VmExec;
const RunCtx = VmExec.RunCtx;
const StepStatus = VmExec.StepStatus;
const VmState = VmExec.VmState;
const from_jit_status = VmExec.from_jit_status;

pub noinline fn exec_build_jit(
    self: *VmExec,
    inst: Inst,
    pool: *ValuePool,
    st: *VmState,
) error{OutOfMemory}!StepStatus {
    assert(st.sp <= max_vm_stack);
    assert(st.bp <= max_vm_loops);
    assert(pool.empty_set != none);
    return self.exec_build_op(inst, pool, st);
}

pub noinline fn exec_except_jit(
    self: *VmExec,
    rc: *const RunCtx,
    inst: Inst,
    cur_pc: usize,
    st: *VmState,
) error{OutOfMemory}!?RunOutcome {
    assert(cur_pc < rc.spans.len);
    assert(st.sp <= max_vm_stack);
    assert(rc.pool.empty_set != none);
    inline for ([_]Op{
        .except_var_begin, .except_var_step, .except_var_slot,
        .except_var_write, .except_var_end,
    }) |t| {
        if (inst.op == t) return self.exec_except_var_dispatch(t, rc, inst, cur_pc, st);
    }
    const r = switch (inst.op) {
        .except_step => try self.exec_except_step(inst, rc.pool, st),
        .except_unwind => try self.exec_except_unwind(inst, rc.pool, st),
        else => unreachable,
    };
    return if (r != .ok) self.fail_outcome(r, rc.spans[cur_pc]) else null;
}

pub noinline fn exec_action_jit(
    self: *VmExec,
    rc: *const RunCtx,
    inst: Inst,
    cur_pc: usize,
    st: *VmState,
) error{OutOfMemory}!?RunOutcome {
    assert(cur_pc < rc.spans.len);
    assert(st.sp <= max_vm_stack);
    assert(rc.pool.empty_set != none);
    inline for ([_]Op{
        .guard_check,        .assign_nxt,           .assign_nxt_set_add,
        .bitset_nxt_upd,     .assign_nxt_in,        .unchanged_var,
        .unchanged_mask,     .choice_disj,          .choice_iter_init,
        .choice_iter_bitset, .choice_powerset_init, .emit_action,
    }) |t| {
        if (inst.op == t) return self.exec_action_op(t, rc, inst, cur_pc, st);
    }
    unreachable;
}

pub noinline fn exec_loop_jit(
    self: *VmExec,
    rc: *const RunCtx,
    inst: Inst,
    cur_pc: usize,
    st: *VmState,
) error{OutOfMemory}!?RunOutcome {
    assert(cur_pc < rc.spans.len);
    assert(st.sp <= max_vm_stack);
    assert(rc.pool.empty_set != none);
    const r: StepStatus = switch (inst.op) {
        .quant_init => try self.exec_quant_init(inst, rc.pool, st),
        .quant_init_bitset => self.exec_quant_init_bitset(rc, inst, st),
        .pair_quant_init => try self.exec_pair_quant_init(inst, rc.pool, st),
        .quant_next => try self.exec_quant_next(inst, rc.pool, rc.packed_ctx, st),
        .choose_init => try self.exec_choose_init(inst, rc.pool, st),
        .choose_next => try self.exec_choose_next(inst, rc.pool, rc.packed_ctx, st),
        .iter_push => try self.exec_iter_push(inst, rc.pool, st),
        .iter_push_bitset => self.exec_iter_push_bitset(rc, inst, st),
        .pair_iter_push => try self.exec_pair_iter_push(inst, rc.pool, st),
        .iter_next => try self.exec_iter_next(inst, rc.pool, rc.packed_ctx, st),
        .seq_iter_push => try self.exec_seq_iter_push(inst, rc.pool, st),
        .select_idx_next => try self.exec_select_idx_next(inst, rc.pool, st),
        .sort_begin => try self.exec_sort_begin(inst, rc.pool, st),
        .sort_step => try self.exec_sort_step(inst, rc.pool, st),
        else => unreachable,
    };
    return if (r != .ok) self.fail_outcome(r, rc.spans[cur_pc]) else null;
}

pub noinline fn exec_eval_enabled_jit(
    self: *VmExec,
    rc: *const RunCtx,
    inst: Inst,
    cur_pc: usize,
    sp: *usize,
) error{OutOfMemory}!StepStatus {
    assert(cur_pc < rc.spans.len);
    assert(sp.* <= max_vm_stack);
    assert(rc.pool.empty_set != none);
    var st: VmState = .{ .sp = sp.* };
    const maybe = try self.exec_eval_enabled(rc, inst, cur_pc, &st);
    sp.* = st.sp;
    if (maybe) |out| {
        return switch (out) {
            .fallback => .fallback,
            .eval_failed => .eval_failed,
            else => unreachable,
        };
    }
    return .ok;
}

pub noinline fn exec_call_ret_jit(
    self: *VmExec,
    rc_orig: *const RunCtx,
    rc: *RunCtx,
    inst: Inst,
    cur_pc: usize,
    st: *VmState,
) error{OutOfMemory}!?RunOutcome {
    assert(cur_pc < rc.spans.len);
    assert(st.sp <= max_vm_stack);
    assert(rc.pool.empty_set != none);
    switch (inst.op) {
        .call_def => {
            if (self.try_call0_cache(inst, st)) return null;
            return try self.exec_call_def(rc_orig, rc, inst, st);
        },
        .ret_def => try self.exec_ret_def(rc_orig, rc, cur_pc, st),
        .eval_enabled => return try self.exec_eval_enabled(rc, inst, cur_pc, st),
        .load_or_call_thunk => {
            if (!self.exec_stack_op(.load_or_call_thunk, rc, inst, st)) return .fallback;
        },
        .ret_thunk => {
            if (!self.exec_stack_op(.ret_thunk, rc, inst, st)) return .fallback;
        },
        else => unreachable,
    }
    return null;
}

pub noinline fn backtrack_pub(
    self: *VmExec,
    rc: *const RunCtx,
    span: NodeId,
    st: *VmState,
) error{OutOfMemory}!?RunOutcome {
    assert(st.cp <= max_vm_cps);
    assert(st.n_assigned <= max_mask_vars);
    assert(rc.pool.empty_set != none);
    return self.backtrack(rc, span, st);
}

pub noinline fn step_bool_stack_interp(
    self: *VmExec,
    rc: *const RunCtx,
    inst: Inst,
    st: *VmState,
) StepStatus {
    assert(st.sp <= max_vm_stack);
    assert(rc.pool.empty_set != none);
    const p = rc.pool;
    return switch (inst.op) {
        inline .load_const,
        .load_local,
        .store_local,
        .clear_locals,
        .jmp_if_cached,
        .pop,
        .dup,
        => |op| if (self.exec_stack_op(op, rc, inst, st)) .ok else .fallback,
        .jmp => blk: {
            st.pc = st.base + inst.a;
            break :blk .ok;
        },
        inline .jmp_false,
        .jmp_true,
        .jmp_false_keep,
        .jmp_true_keep,
        .imp_check,
        .not_op,
        .to_bool,
        => |op| if (self.exec_bool_op(op, inst, p, st.base, &st.pc, &st.sp))
            .ok
        else
            .eval_failed,
        else => unreachable,
    };
}

pub noinline fn step_arith_eq_interp(
    self: *VmExec,
    rc: *const RunCtx,
    inst: Inst,
    st: *VmState,
) error{OutOfMemory}!StepStatus {
    assert(st.sp <= max_vm_stack);
    assert(rc.pool.empty_set != none);
    assert(st.sp >= 1);
    return switch (inst.op) {
        .eq => self.exec_val_op(.eq, rc, inst, st),
        .ne => self.exec_val_op(.ne, rc, inst, st),
        .eqv => self.exec_val_other(.eqv, rc, inst, st),
        .lt => self.exec_arith_fast(.lt, rc.pool, &st.sp),
        .le => self.exec_arith_fast(.le, rc.pool, &st.sp),
        .gt => self.exec_arith_fast(.gt, rc.pool, &st.sp),
        .ge => self.exec_arith_fast(.ge, rc.pool, &st.sp),
        .add => self.exec_arith_fast(.add, rc.pool, &st.sp),
        .sub => self.exec_arith_fast(.sub, rc.pool, &st.sp),
        .dot_dot => self.exec_arith_fast(.dot_dot, rc.pool, &st.sp),
        .mul => self.exec_arith_slow(.mul, rc.pool, &st.sp),
        .div_floor => self.exec_arith_slow(.div_floor, rc.pool, &st.sp),
        .mod_op => self.exec_arith_slow(.mod_op, rc.pool, &st.sp),
        .pow_op => self.exec_arith_slow(.pow_op, rc.pool, &st.sp),
        .neg => self.exec_val_other(.neg, rc, inst, st),
        .in_set => self.exec_membership(true, rc.pool, &st.sp),
        .not_in_set => self.exec_membership(false, rc.pool, &st.sp),
        .field_access => self.exec_val_op(.field_access, rc, inst, st),
        else => unreachable,
    };
}

pub noinline fn step_one_interp_val(
    self: *VmExec,
    rc: *const RunCtx,
    inst: Inst,
    cur_pc: usize,
    st: *VmState,
) error{OutOfMemory}!?RunOutcome {
    assert(cur_pc < rc.spans.len);
    assert(st.sp <= max_vm_stack);
    assert(rc.pool.empty_set != none);
    const r: StepStatus = switch (inst.op) {
        .load_def_cache,
        .load_cur_var,
        .load_nxt_var,
        .eq_cur_nxt_var,
        .eq_nxt_var_except1,
        .eq_fcn_except1,
        .load_cur_var_idx1,
        .load_cur_var_idx2,
        .load_cur_var_field,
        .load_cur_var_idx1_field,
        .load_cur_var_idx2_field,
        .load_cur_slot,
        .check_cur_fcn,
        .bit_test_slot,
        .eq_cur_bitset_const,
        .in_cur_bitset,
        .check_packed_type,
        .check_packed_type_idx1,
        .load_packed_const,
        .load_schema_dom_idx1,
        => try from_jit_status(self.exec_var_load_jit(rc, inst, st)),
        .in_domain => try self.exec_in_domain_jit(inst.flags == 0, rc.pool, &st.sp),
        .set_cup,
        .set_cap,
        .set_diff,
        .seq_cat,
        .fcn_single,
        .fcn_combine,
        .fcn_set,
        => try from_jit_status(
            self.exec_binary_stdlib_jit(inst.op, inst.flags, rc, rc.pool, &st.sp),
        ),
        .powerset, .big_union, .domain => try self.exec_unary_val_jit(inst.op, rc.pool, &st.sp),
        else => try self.step_one_interp_val_rest(rc, inst, st),
    };
    return if (r != .ok) self.fail_outcome(r, rc.spans[cur_pc]) else null;
}

pub inline fn step_one_interp_val_rest(
    self: *VmExec,
    rc: *const RunCtx,
    inst: Inst,
    st: *VmState,
) error{OutOfMemory}!StepStatus {
    assert(st.sp <= max_vm_stack);
    assert(rc.pool.empty_set != none);
    return switch (inst.op) {
        .mk_tuple,
        .mk_record,
        .mk_rec_set,
        .mk_set,
        .cross,
        .subseteq,
        .set_enum_subseteq,
        .check_set,
        .check_in_set,
        .assert_true,
        .fcn_apply,
        .call_builtin,
        => try from_jit_status(self.exec_stack_misc_jit(rc, inst, &st.sp)),
        .build_begin,
        .build_push_filter,
        .build_push_val,
        .build_push_kv,
        .build_end,
        => try self.exec_build_jit(inst, rc.pool, st),
        .load_const,
        .load_local,
        .store_local,
        .clear_locals,
        .jmp_if_cached,
        .pop,
        .dup,
        .jmp,
        .jmp_false,
        .jmp_true,
        .jmp_false_keep,
        .jmp_true_keep,
        .imp_check,
        .not_op,
        .to_bool,
        => self.step_bool_stack_interp(rc, inst, st),
        else => try self.step_arith_eq_interp(rc, inst, st),
    };
}

pub noinline fn step_one_interp(
    self: *VmExec,
    rc_orig: *const RunCtx,
    rc: *RunCtx,
    inst: Inst,
    cur_pc: usize,
    st: *VmState,
) error{OutOfMemory}!?RunOutcome {
    assert(cur_pc < rc.spans.len);
    assert(st.sp <= max_vm_stack);
    assert(rc.pool.empty_set != none);
    return switch (inst.op) {
        .ret_val => .{ .val = self.stack[st.sp - 1] },
        .ret_bool => blk: {
            const v = self.stack[st.sp - 1];
            if (rc.pool.tag(v) != .bool_v) {
                self.err_node = rc.spans[cur_pc];
                break :blk .eval_failed;
            }
            break :blk .{ .bool_v = rc.pool.bool_of(v) };
        },
        .case_fail => blk: {
            self.err_node = rc.spans[cur_pc];
            break :blk .eval_failed;
        },
        .fallback_ast => .fallback,
        .except_var_begin,
        .except_var_step,
        .except_var_slot,
        .except_var_write,
        .except_var_end,
        .except_step,
        .except_unwind,
        => self.exec_except_jit(rc, inst, cur_pc, st),
        .guard_check,
        .assign_nxt,
        .assign_nxt_set_add,
        .bitset_nxt_upd,
        .assign_nxt_in,
        .unchanged_var,
        .unchanged_mask,
        .choice_disj,
        .choice_iter_init,
        .choice_iter_bitset,
        .choice_powerset_init,
        .emit_action,
        => self.exec_action_jit(rc, inst, cur_pc, st),
        .quant_init,
        .quant_init_bitset,
        .pair_quant_init,
        .quant_next,
        .choose_init,
        .choose_next,
        .iter_push,
        .iter_push_bitset,
        .pair_iter_push,
        .iter_next,
        .seq_iter_push,
        .select_idx_next,
        .sort_begin,
        .sort_step,
        => self.exec_loop_jit(rc, inst, cur_pc, st),
        .call_def, .ret_def, .eval_enabled, .load_or_call_thunk, .ret_thunk => {
            return self.exec_call_ret_jit(rc_orig, rc, inst, cur_pc, st);
        },
        else => self.step_one_interp_val(rc, inst, cur_pc, st),
    };
}

pub inline fn cleanup_run(
    self: *VmExec,
    rc: *const RunCtx,
    orig_cur_slots: []const packed_row.LeafId,
    n_assigned_in: u32,
) void {
    assert(n_assigned_in <= max_mask_vars);
    assert(rc.pool.empty_set != none);
    if (self.loop_mark_count > 0) {
        var li: usize = max_vm_loops;
        while (li > 0) {
            li -= 1;
            if (self.loop_mark_active[li]) {
                rc.pool.pop_scratch_mark(self.loop_marks[li]);
                self.loop_mark_active[li] = false;
                self.loop_mark_tainted[li] = false;
                self.loop_mark_count -= 1;
            }
        }
        assert(self.loop_mark_count == 0);
    }
    ir_vm_choice.pop_all_ps_marks(self, rc.pool);
    if (rc.packed_ctx) |pctx| {
        if (pctx.cur_slots.ptr != orig_cur_slots.ptr or
            pctx.cur_slots.len != orig_cur_slots.len)
        {
            pctx.cur_slots = orig_cur_slots;
            pctx.state_fp_len = 0;
        }
    } else {
        var n_asg = n_assigned_in;
        while (n_asg > 0) {
            n_asg -= 1;
            self.nxt_buf[self.trail[n_asg]] = none;
        }
    }
    self.except_packed = false;
    self.except_direct = false;
    self.except_leaf_depth = 0;
    if (self.build_buf.items.len != 0) value.truncate_list(&self.build_buf, 0);
    if (self.build_keys.items.len != 0) value.truncate_list(&self.build_keys, 0);
}

pub inline fn step_op(
    self: *VmExec,
    comptime op: Op,
    rc_orig: *const RunCtx,
    rc: *RunCtx,
    inst: Inst,
    cur_pc: usize,
    st: *VmState,
) error{OutOfMemory}!?RunOutcome {
    switch (op) {
        .load_const,
        .load_def_cache,
        .load_local,
        .store_local,
        .clear_locals,
        .jmp_if_cached,
        .load_or_call_thunk,
        .ret_thunk,
        .pop,
        .dup,
        => {
            if (!self.exec_stack_op(op, rc, inst, st)) return .fallback;
        },
        .load_cur_var,
        .load_nxt_var,
        .eq_cur_nxt_var,
        .eq_nxt_var_except1,
        .eq_fcn_except1,
        .load_cur_var_idx1,
        .load_cur_var_idx2,
        .load_cur_var_field,
        .load_cur_var_idx1_field,
        .load_cur_var_idx2_field,
        .load_cur_slot,
        .check_cur_fcn,
        .bit_test_slot,
        .eq_cur_bitset_const,
        .in_cur_bitset,
        .check_packed_type,
        .check_packed_type_idx1,
        .load_packed_const,
        .load_schema_dom_idx1,
        => {
            const r = try self.exec_var_load_op(op, rc, inst, st);
            if (r != .ok) return self.fail_outcome(r, rc.spans[cur_pc]);
        },
        .jmp => st.pc = st.base + inst.a,
        .jmp_false,
        .jmp_true,
        .jmp_false_keep,
        .jmp_true_keep,
        .imp_check,
        .not_op,
        .to_bool,
        => {
            if (!self.exec_bool_op(op, inst, rc.pool, st.base, &st.pc, &st.sp)) {
                self.err_node = rc.spans[cur_pc];
                return .eval_failed;
            }
        },
        else => return self.step_op_rest(op, rc_orig, rc, inst, cur_pc, st),
    }
    return null;
}

pub inline fn try_call0_cache(self: *VmExec, inst: Inst, st: *VmState) bool {
    assert(st.sp <= max_vm_stack);
    assert(inst.op == .call_def);
    if (inst.a >= 64 or st.primed_swap_depth != 0 or st.sp >= max_vm_stack) return false;
    const bit = @as(u64, 1) << @intCast(inst.a);
    if (inst.flags == 0 and (st.call0_mask & bit) != 0) {
        self.stack[st.sp] = self.call0_vals[inst.a];
        st.sp += 1;
        return true;
    }
    if (inst.flags != 0 and (st.call0_primed_mask & bit) != 0) {
        self.stack[st.sp] = self.call0_primed_vals[inst.a];
        st.sp += 1;
        return true;
    }
    return false;
}

pub inline fn exec_check_set(
    self: *VmExec,
    pool: *ValuePool,
    flags: u8,
    sp: *usize,
) error{OutOfMemory}!StepStatus {
    assert(sp.* >= 1);
    assert(flags <= 3);
    if (flags == 2) return self.exec_set_nonempty(pool, sp);
    const top = self.stack[sp.* - 1];
    const ok = switch (flags) {
        0 => pool.is_set(top),
        1 => pool.is_fcn_like(top),
        3 => blk: {
            if (!pool.is_set(top) or !pool.enumerable(top)) break :blk false;
            if (pool.is_raw_set(top)) {
                _ = pool.elems(top) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => break :blk false,
                };
            }
            break :blk true;
        },
        else => unreachable,
    };
    return if (ok) .ok else .eval_failed;
}

pub inline fn step_op_rest(
    self: *VmExec,
    comptime op: Op,
    rc_orig: *const RunCtx,
    rc: *RunCtx,
    inst: Inst,
    cur_pc: usize,
    st: *VmState,
) error{OutOfMemory}!?RunOutcome {
    assert(cur_pc < rc.spans.len);
    assert(st.sp <= max_vm_stack);
    switch (op) {
        .check_set => {
            const r = try self.exec_check_set(rc.pool, inst.flags, &st.sp);
            if (r != .ok) return self.fail_outcome(r, rc.spans[cur_pc]);
        },
        .case_fail => {
            self.err_node = rc.spans[cur_pc];
            return .eval_failed;
        },
        .guard_check,
        .assign_nxt,
        .assign_nxt_set_add,
        .bitset_nxt_upd,
        .assign_nxt_in,
        .unchanged_var,
        .unchanged_mask,
        .choice_disj,
        .choice_iter_init,
        .choice_iter_bitset,
        .choice_powerset_init,
        .emit_action,
        => return self.exec_action_op(op, rc, inst, cur_pc, st),
        .except_var_begin,
        .except_var_step,
        .except_var_slot,
        .except_var_write,
        .except_var_end,
        => return self.exec_except_var_dispatch(op, rc, inst, cur_pc, st),
        .call_def => {
            if (self.try_call0_cache(inst, st)) return null;
            return try self.exec_call_def(rc_orig, rc, inst, st);
        },
        .eval_enabled => return try self.exec_eval_enabled(rc, inst, cur_pc, st),
        .ret_def => try self.exec_ret_def(rc_orig, rc, cur_pc, st),
        .ret_val => return .{ .val = self.stack[st.sp - 1] },
        .ret_bool => {
            const v = self.stack[st.sp - 1];
            if (!ValuePool.is_bool(v)) {
                self.err_node = rc.spans[cur_pc];
                return .eval_failed;
            }
            return .{ .bool_v = v == value.true_id };
        },
        .fallback_ast => return .fallback,
        else => {
            const vs = try self.exec_val_op(op, rc, inst, st);
            if (vs != .ok) return self.fail_outcome(vs, rc.spans[cur_pc]);
        },
    }
    return null;
}

pub inline fn mix_fp_u64(h: *value.Fp128, x: u64) void {
    assert(@sizeOf(value.Fp128) == 16);
    assert(@alignOf(value.Fp128) >= 8);
    h.lo = (h.lo ^ x) *% 0x94D0_49BB_1331_11EB;
    h.hi = (h.hi ^ (x +% 0x9E37_79B9_7F4A_7C15) ^ (h.lo >> 23)) *% 0xBF58_476D_1CE4_E5B9;
    h.lo ^= h.hi >> 29;
}

pub inline fn mix_fp_128(h: *value.Fp128, v: value.Fp128) void {
    assert(@sizeOf(value.Fp128) == 16);
    assert(@alignOf(value.Fp128) >= 8);
    h.lo = (h.lo ^ v.lo) *% 0x94D0_49BB_1331_11EB;
    h.hi = (h.hi ^ v.hi ^ (h.lo >> 21)) *% 0xBF58_476D_1CE4_E5B9;
    h.lo ^= h.hi >> 27;
    h.hi ^= h.lo >> 31;
}

/// True when packed slot `si` holds a raw or shared leaf id that hashes as-is.
pub inline fn packed_slot_is_shared(pc: *const PackedExecCtx, si: usize) bool {
    assert(si < pc.cur_slots.len);
    assert(si < pc.schema.slot_is_raw.len);
    return pc.schema.slot_is_raw[si] or pc.leaves.is_shared_leaf(pc.cur_slots[si]);
}

/// Mixes the `cnt` packed slots from `start` into `h`, two shared ids per word.
pub inline fn mix_packed_slots_fp(
    pc: *const PackedExecCtx,
    start: usize,
    cnt: usize,
    h: *value.Fp128,
) bool {
    assert(start <= pc.cur_slots.len);
    assert(cnt <= pc.cur_slots.len - start);
    var k: usize = 0;
    while (k < cnt) : (k += 1) {
        const si = start + k;
        const lid = pc.cur_slots[si];
        if (!packed_slot_is_shared(pc, si)) {
            if (lid == packed_row.leaf_none or pc.wbuf == null) return false;
            mix_fp_u64(h, 0xA5A5_5A5A);
            mix_fp_128(h, packed_row.WorkerLeafBuf.fp_of(pc.leaves, pc.wbuf, lid));
        } else if (k + 1 < cnt and packed_slot_is_shared(pc, si + 1)) {
            mix_fp_u64(h, @as(u64, lid) | (@as(u64, pc.cur_slots[si + 1]) << 32));
            k += 1;
        } else {
            mix_fp_u64(h, lid);
        }
    }
    return true;
}
