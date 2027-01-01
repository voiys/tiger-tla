//! VmExec variable loads, memo victims and backtracking.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const NodeId = ast.NodeId;
const intern = @import("intern.zig");
const invalid = intern.invalid_id;
const value = @import("value.zig");
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const none = value.none;
const ir_types = @import("general_ir_types.zig");
const packed_row = @import("packed_row.zig");
const invalid_u16 = ir_types.invalid_u16;
const Op = ir_types.Op;
const Inst = ir_types.Inst;
const general_ir = @import("general_ir.zig");
const ChoicePoint = general_ir.ChoicePoint;
const CompiledModel = general_ir.CompiledModel;
const PackedExecCtx = general_ir.PackedExecCtx;
const RunOutcome = general_ir.RunOutcome;
const max_mask_vars = general_ir.max_mask_vars;
const max_vm_stack = general_ir.max_vm_stack;
const ir_common = @import("general_ir_common.zig");
const max_vm_cps = ir_common.max_vm_cps;
const ir_vm = @import("general_ir_vm.zig");
const VmExec = ir_vm.VmExec;
const PairLoopStart = VmExec.PairLoopStart;
const RunCtx = VmExec.RunCtx;
const StepStatus = VmExec.StepStatus;
const VmState = VmExec.VmState;
const exec_check_cur_fcn = VmExec.exec_check_cur_fcn;
const map_err = VmExec.map_err;

pub inline fn exec_load_schema_dom_idx1(
    self: *VmExec,
    rc: *const RunCtx,
    inst: Inst,
    st: *VmState,
) StepStatus {
    const pctx = rc.packed_ctx.?;
    const pc = pctx.pcode orelse return .fallback;
    assert(inst.a < pctx.schema.n_vars);
    assert(inst.b < pc.extra_consts.len);
    assert(st.sp >= 1);
    const root = pctx.schema.var_roots[inst.a];
    const key = self.stack[st.sp - 1];
    if (pctx.schema.lookup_key(root, rc.pool, key) == null) return .eval_failed;
    self.stack[st.sp - 1] = pc.extra_consts[inst.b];
    return .ok;
}

pub inline fn exec_var_load_op(
    self: *VmExec,
    comptime op: Op,
    rc: *const RunCtx,
    inst: Inst,
    st: *VmState,
) error{OutOfMemory}!StepStatus {
    assert(st.sp <= max_vm_stack);
    assert(rc.pool.empty_set != none);
    switch (op) {
        .load_cur_var => {
            if (st.sp >= max_vm_stack) return .fallback;
            if (rc.packed_ctx) |pctx| {
                return self.read_cur_var_packed(pctx, rc.pool, inst.a, st);
            }
            self.stack[st.sp] = rc.cur[inst.a];
            st.sp += 1;
            return .ok;
        },
        .load_nxt_var => {
            if (st.sp >= max_vm_stack) return .fallback;
            if (rc.packed_ctx) |pctx| {
                return self.read_nxt_var_packed(pctx, rc.pool, inst.a, st);
            }
            const v = if (rc.nxt) |nr| nr[inst.a] else self.nxt_buf[inst.a];
            if (v == none) return .fallback;
            self.stack[st.sp] = v;
            st.sp += 1;
            return .ok;
        },
        .eq_cur_nxt_var => return self.exec_eq_cur_nxt_var(rc, inst.a, st),
        .eq_nxt_var_except1 => return self.exec_eq_nxt_var_except1(rc, inst.a, inst.flags, st),
        .eq_fcn_except1 => return self.exec_eq_fcn_except1(rc.pool, inst.flags, st),
        .load_cur_var_idx1 => return self.exec_load_var_idx1(rc, inst.a, inst.flags != 0, st),
        .load_cur_var_idx2 => return self.exec_load_var_idx2(rc, inst.a, inst.flags, st),
        .load_cur_var_field => {
            return self.exec_load_var_field(rc, inst.a, inst.b, inst.flags != 0, st);
        },
        .load_cur_var_idx1_field => {
            return self.exec_load_var_idx1_field(rc, inst.a, inst.b, inst.flags != 0, st);
        },
        .load_cur_var_idx2_field => return self.exec_load_cur_var_idx2_field(rc, inst, st),
        .load_cur_slot => {
            if (st.sp >= max_vm_stack) return .fallback;
            const pctx = rc.packed_ctx.?;
            self.stack[st.sp] = packed_row.WorkerLeafBuf.val_of(
                pctx.leaves,
                pctx.wbuf,
                pctx.cur_slots[inst.a],
            );
            st.sp += 1;
            return .ok;
        },
        .check_cur_fcn => return exec_check_cur_fcn(rc, inst.a),
        .bit_test_slot => return self.exec_bit_test_slot(rc, inst, st),
        .eq_cur_bitset_const => return self.exec_eq_cur_bitset_const(rc, inst, st),
        .in_cur_bitset => return self.exec_in_cur_bitset(rc, inst, st),
        .check_packed_type => return self.run_packed_type_check(false, rc, inst, st),
        .check_packed_type_idx1 => return self.run_packed_type_check(true, rc, inst, st),
        .load_packed_const => {
            if (st.sp >= max_vm_stack) return .fallback;
            const pc = rc.packed_ctx.?.pcode orelse return .fallback;
            self.stack[st.sp] = pc.extra_consts[inst.a];
            st.sp += 1;
            return .ok;
        },
        .load_schema_dom_idx1 => return self.exec_load_schema_dom_idx1(rc, inst, st),
        else => unreachable,
    }
}

pub inline fn decay_memo_site(probes: *u16, hits: *u16, cap: u16) void {
    assert(cap > 0);
    assert(std.math.isPowerOfTwo(cap));
    if (probes.* >= cap) {
        probes.* >>= 1;
        hits.* >>= 1;
    }
}

pub inline fn pick_memo_victim(slots: anytype, gen: u64, s0: usize, s1: usize, probes: u16) usize {
    assert(s0 < slots.len);
    assert(s1 < slots.len);
    if (slots[s0].gen != gen) return s0;
    if (slots[s1].gen != gen) return s1;
    return if ((probes & 1) == 0) s0 else s1;
}

pub inline fn read_schema_child_val(
    pctx: *const PackedExecCtx,
    pool: *ValuePool,
    slots: []const packed_row.LeafId,
    child_node: u16,
    off: usize,
) value.Error!ValueId {
    assert(pctx.schema.active);
    assert(off < slots.len);
    if (pctx.schema.nodes[child_node].kind == .leaf) return pctx.leaf_val(slots[off]);
    return pctx.mat_node(pool, child_node, slots[off..]);
}

pub inline fn read_cur_var_val(
    self: *VmExec,
    rc: *const RunCtx,
    vi: u16,
    span: NodeId,
    st: *VmState,
) error{OutOfMemory}!union(enum) { ok: ValueId, out: RunOutcome } {
    assert(span != invalid);
    assert(vi < max_mask_vars);
    if (rc.packed_ctx) |pctx| {
        const r = try self.read_cur_var_packed(pctx, rc.pool, vi, st);
        if (r != .ok) return .{ .out = self.fail_outcome(r, span) };
        st.sp -= 1;
        return .{ .ok = self.stack[st.sp] };
    }
    return .{ .ok = rc.cur[vi] };
}

pub inline fn mark_shape_mismatch(pctx: *PackedExecCtx, vi: u16) RunOutcome {
    assert(vi < max_mask_vars);
    assert(pctx.schema.active);
    pctx.shape_mismatch = true;
    pctx.mismatch_var_mask |= (@as(u64, 1) << @intCast(vi));
    return .fallback;
}

pub inline fn finish_loop_start(
    self: *VmExec,
    res: PairLoopStart,
    pool: *const ValuePool,
    inst: Inst,
    st: *VmState,
    push_empty: bool,
    empty_val: bool,
) StepStatus {
    assert(st.sp <= max_vm_stack);
    assert(pool.empty_set != none);
    return switch (res) {
        .started => .ok,
        .empty => blk: {
            if (push_empty) {
                self.stack[st.sp] = pool.mk_bool(empty_val);
                st.sp += 1;
            }
            st.pc = st.base + inst.b;
            break :blk .ok;
        },
        .fallback => .fallback,
        .eval_failed => .eval_failed,
    };
}

pub inline fn exec_load_var_idx1(
    self: *VmExec,
    rc: *const RunCtx,
    vi: u16,
    is_nxt: bool,
    st: *VmState,
) error{OutOfMemory}!StepStatus {
    assert(st.sp >= 1);
    const key = self.stack[st.sp - 1];
    if (rc.packed_ctx) |pctx| {
        const slots = self.slots_for_var(pctx, vi, is_nxt, st) orelse return .fallback;
        const schema = pctx.schema;
        const root = schema.var_roots[vi];
        const start = schema.var_slot_start[vi];
        if (schema.nodes[root].kind != .leaf) {
            const d = schema.lookup_key(root, rc.pool, key) orelse return .eval_failed;
            const step = schema.child_at(root, d);
            const off = start + step.rel_slot;
            self.stack[st.sp - 1] = read_schema_child_val(
                pctx,
                rc.pool,
                slots,
                step.child_node,
                off,
            ) catch |err| return map_err(err);
            return .ok;
        }
        const leaf_v = pctx.leaf_val(slots[start]);
        return self.apply_one_val(rc.pool, leaf_v, key, &st.sp);
    }
    const fv = self.unpacked_var_val(rc, vi, is_nxt) orelse return .fallback;
    return self.apply_one_val(rc.pool, fv, key, &st.sp);
}

pub inline fn apply_pair_val(
    self: *VmExec,
    pool: *ValuePool,
    fv: ValueId,
    k1: ValueId,
    k2: ValueId,
    sp: *usize,
) error{OutOfMemory}!StepStatus {
    assert(sp.* >= 2);
    assert(fv != none);
    if (pool.fcn_apply_pair_fast(fv, k1, k2)) |r| {
        sp.* -= 1;
        self.stack[sp.* - 1] = r;
        return .ok;
    }
    const pair = pool.mk_tuple(&.{ k1, k2 }) catch |err| return map_err(err);
    sp.* -= 1;
    return self.apply_one_val(pool, fv, pair, sp);
}

pub noinline fn exec_load_var_pair(
    self: *VmExec,
    rc: *const RunCtx,
    vi: u16,
    is_nxt: bool,
    st: *VmState,
) error{OutOfMemory}!StepStatus {
    assert(st.sp >= 2);
    assert(rc.pool.empty_set != none);
    const k2 = self.stack[st.sp - 1];
    const k1 = self.stack[st.sp - 2];
    if (rc.packed_ctx) |pctx| {
        const slots = self.slots_for_var(pctx, vi, is_nxt, st) orelse return .fallback;
        const schema = pctx.schema;
        const root = schema.var_roots[vi];
        const start = schema.var_slot_start[vi];
        if (schema.nodes[root].kind == .fixed_fcn) {
            if (schema.lookup_key_pair(root, rc.pool, k1, k2)) |d| {
                const step = schema.child_at(root, d);
                st.sp -= 1;
                const off = start + step.rel_slot;
                self.stack[st.sp - 1] = read_schema_child_val(
                    pctx,
                    rc.pool,
                    slots,
                    step.child_node,
                    off,
                ) catch |err| return map_err(err);
                return .ok;
            }
        }
        if (schema.nodes[root].kind == .leaf) {
            const leaf_v = pctx.leaf_val(slots[start]);
            return self.apply_pair_val(rc.pool, leaf_v, k1, k2, &st.sp);
        }
        const pair = rc.pool.mk_tuple(&.{ k1, k2 }) catch |err| return map_err(err);
        st.sp -= 1;
        self.stack[st.sp - 1] = pair;
        return self.exec_load_var_idx1(rc, vi, is_nxt, st);
    }
    const fv = self.unpacked_var_val(rc, vi, is_nxt) orelse return .fallback;
    return self.apply_pair_val(rc.pool, fv, k1, k2, &st.sp);
}

pub inline fn exec_load_var_idx2(
    self: *VmExec,
    rc: *const RunCtx,
    vi: u16,
    flags: u8,
    st: *VmState,
) error{OutOfMemory}!StepStatus {
    assert(st.sp >= 2);
    const is_nxt = (flags & 1) != 0;
    if ((flags & 2) != 0) return self.exec_load_var_pair(rc, vi, is_nxt, st);
    const k2 = self.stack[st.sp - 1];
    const k1 = self.stack[st.sp - 2];
    if (rc.packed_ctx) |pctx| {
        const slots = self.slots_for_var(pctx, vi, is_nxt, st) orelse return .fallback;
        const schema = pctx.schema;
        const root = schema.var_roots[vi];
        const start = schema.var_slot_start[vi];
        if (schema.nodes[root].kind != .leaf) {
            const d1 = schema.lookup_key(root, rc.pool, k1) orelse return .eval_failed;
            const s1 = schema.child_at(root, d1);
            if (schema.nodes[s1.child_node].kind != .leaf) {
                const d2 = schema.lookup_key(s1.child_node, rc.pool, k2) orelse
                    return .eval_failed;
                const s2 = schema.child_at(s1.child_node, d2);
                st.sp -= 1;
                const off = start + s1.rel_slot + s2.rel_slot;
                self.stack[st.sp - 1] = read_schema_child_val(
                    pctx,
                    rc.pool,
                    slots,
                    s2.child_node,
                    off,
                ) catch |err| return map_err(err);
                return .ok;
            }
            const mid = pctx.leaf_val(slots[start + s1.rel_slot]);
            st.sp -= 1;
            return self.apply_one_val(rc.pool, mid, k2, &st.sp);
        }
        const leaf_v = pctx.leaf_val(slots[start]);
        return self.apply_two_vals(rc.pool, leaf_v, k1, k2, &st.sp);
    }
    const fv = self.unpacked_var_val(rc, vi, is_nxt) orelse return .fallback;
    return self.apply_two_vals(rc.pool, fv, k1, k2, &st.sp);
}

pub inline fn exec_load_var_field(
    self: *VmExec,
    rc: *const RunCtx,
    vi: u16,
    fi: u16,
    is_nxt: bool,
    st: *VmState,
) error{OutOfMemory}!StepStatus {
    assert(st.sp < max_vm_stack);
    assert(fi < rc.model.field_names.len);
    const fname = rc.model.field_names[fi];
    if (rc.packed_ctx) |pctx| {
        const slots = self.slots_for_var(pctx, vi, is_nxt, st) orelse return .fallback;
        const schema = pctx.schema;
        const root = schema.var_roots[vi];
        const start = schema.var_slot_start[vi];
        if (schema.nodes[root].kind == .fixed_record) {
            const d = schema.lookup_field(root, fname) orelse return .eval_failed;
            const step = schema.child_at(root, d);
            const off = start + step.rel_slot;
            self.stack[st.sp] = read_schema_child_val(
                pctx,
                rc.pool,
                slots,
                step.child_node,
                off,
            ) catch |err| return map_err(err);
            st.sp += 1;
            return .ok;
        }
        const st_r = if (is_nxt)
            try self.read_nxt_var_packed(pctx, rc.pool, vi, st)
        else
            try self.read_cur_var_packed(pctx, rc.pool, vi, st);
        if (st_r != .ok) return st_r;
        return self.apply_field_top(rc.model, fi, rc.pool, &st.sp);
    }
    const fv = self.unpacked_var_val(rc, vi, is_nxt) orelse return .fallback;
    self.stack[st.sp] = fv;
    st.sp += 1;
    return self.apply_field_top(rc.model, fi, rc.pool, &st.sp);
}

pub inline fn exec_load_var_idx1_field(
    self: *VmExec,
    rc: *const RunCtx,
    vi: u16,
    fi: u16,
    is_nxt: bool,
    st: *VmState,
) error{OutOfMemory}!StepStatus {
    assert(st.sp >= 1);
    assert(fi < rc.model.field_names.len);
    const key = self.stack[st.sp - 1];
    const fname = rc.model.field_names[fi];
    if (rc.packed_ctx) |pctx| {
        const slots = self.slots_for_var(pctx, vi, is_nxt, st) orelse return .fallback;
        const schema = pctx.schema;
        const root = schema.var_roots[vi];
        const start = schema.var_slot_start[vi];
        if (schema.nodes[root].kind != .leaf) {
            const d1 = schema.lookup_key(root, rc.pool, key) orelse return .eval_failed;
            const s1 = schema.child_at(root, d1);
            if (schema.nodes[s1.child_node].kind == .fixed_record) {
                const d2 = schema.lookup_field(s1.child_node, fname) orelse
                    return .eval_failed;
                const s2 = schema.child_at(s1.child_node, d2);
                const off = start + s1.rel_slot + s2.rel_slot;
                self.stack[st.sp - 1] = read_schema_child_val(
                    pctx,
                    rc.pool,
                    slots,
                    s2.child_node,
                    off,
                ) catch |err| return map_err(err);
                return .ok;
            }
        }
    }
    const r1 = try self.exec_load_var_idx1(rc, vi, is_nxt, st);
    if (r1 != .ok) return r1;
    return self.apply_field_top(rc.model, fi, rc.pool, &st.sp);
}

pub inline fn apply_one_val(
    self: *VmExec,
    pool: *ValuePool,
    f: ValueId,
    arg: ValueId,
    sp: *usize,
) error{OutOfMemory}!StepStatus {
    assert(sp.* >= 1);
    assert(f != none);
    assert(arg != none);
    if (pool.fcn_apply_fast(f, arg)) |r| {
        self.stack[sp.* - 1] = r;
        return .ok;
    }
    if (pool.tag(f) == .lazy_fcn) return .fallback;
    self.stack[sp.* - 1] = pool.fcn_apply(f, arg) catch |err| return map_err(err);
    return .ok;
}

pub inline fn apply_two_vals(
    self: *VmExec,
    pool: *ValuePool,
    f: ValueId,
    k1: ValueId,
    k2: ValueId,
    sp: *usize,
) error{OutOfMemory}!StepStatus {
    assert(sp.* >= 2);
    assert(f != none);
    assert(k1 != none);
    const mid = pool.fcn_apply_fast(f, k1) orelse blk: {
        if (pool.tag(f) == .lazy_fcn) return .fallback;
        break :blk pool.fcn_apply(f, k1) catch |err| return map_err(err);
    };
    sp.* -= 1;
    return self.apply_one_val(pool, mid, k2, sp);
}

pub inline fn apply_field_top(
    self: *VmExec,
    model: *const CompiledModel,
    fi: u16,
    pool: *ValuePool,
    sp: *usize,
) error{OutOfMemory}!StepStatus {
    assert(sp.* >= 1);
    assert(fi < model.field_names.len);
    const rec = self.stack[sp.* - 1];
    if (pool.record_field_fast(rec, model.field_names[fi])) |v| {
        self.stack[sp.* - 1] = v;
        return .ok;
    }
    return self.exec_field_access_slow(model, fi, pool, sp);
}

pub inline fn next_bitset_desc_bit(pctx: *const PackedExecCtx, desc_idx: u16, start_bit: u16) ?u16 {
    assert(desc_idx < pctx.bitset_descs.len);
    const d = pctx.bitset_descs[desc_idx];
    assert(d.vi < pctx.schema.n_vars);
    const start = pctx.schema.var_slot_start[d.vi];
    const cnt = pctx.schema.var_slot_count[d.vi];
    assert(!d.is_nxt or pctx.nxt_slots != null);
    const slot_slice = if (d.is_nxt) pctx.nxt_slots.? else pctx.cur_slots;
    const words = slot_slice[start..][0..cnt];
    if (d.mask_off != invalid_u16) {
        return packed_row.BitsetUniv.next_set_bit_masked(
            words,
            pctx.bitset_masks[d.mask_off..][0..cnt],
            start_bit,
        );
    }
    return packed_row.BitsetUniv.next_set_bit(words, start_bit);
}

pub noinline fn backtrack_bitset_step(
    pctx: *const PackedExecCtx,
    c: *ChoicePoint,
    cp: *usize,
) ValueId {
    const desc_idx: u16 = @intCast(c.set_c);
    assert(desc_idx < pctx.bitset_descs.len);
    assert(cp.* > 0);
    const vi = pctx.bitset_descs[desc_idx].vi;
    const univ = pctx.schema.bitset_univ_of_var(vi).?;
    const sv = univ.elems[c.idx];
    if (next_bitset_desc_bit(pctx, desc_idx, @intCast(c.idx + 1))) |nb| {
        c.idx = nb;
    } else {
        cp.* -= 1;
    }
    return sv;
}

pub noinline fn backtrack(
    self: *VmExec,
    rc: *const RunCtx,
    span: NodeId,
    st: *VmState,
) error{OutOfMemory}!?RunOutcome {
    assert(st.cp <= max_vm_cps);
    assert(st.n_assigned <= max_mask_vars);
    if (st.cp == 0) return self.backtrack_exhausted(rc, st);
    const c = &self.cps[st.cp - 1];
    self.backtrack_restore(rc, c, st);
    if (c.kind == .disj) {
        st.pc = c.alt_pc;
        st.cp -= 1;
        return null;
    }
    const v: ValueId = switch (c.kind) {
        .iter_intv, .assign_intv => blk: {
            const iv = rc.pool.mk_int(c.cur_i) catch |err| return try self.lift(err, span);
            if (c.cur_i < c.hi_i) c.cur_i += 1 else st.cp -= 1;
            break :blk iv;
        },
        .iter_set, .assign_set => blk: {
            const sv = rc.pool.elem_at(c.set_c, c.idx);
            c.idx += 1;
            if (c.idx >= c.len) st.cp -= 1;
            break :blk sv;
        },
        .iter_fcn_dom => blk: {
            const sv = rc.pool.kid(c.set_c, c.idx);
            c.idx += 1;
            if (c.idx >= c.len) st.cp -= 1;
            break :blk sv;
        },
        .iter_rec_dom => blk: {
            const sv = rc.pool.mk_str(rc.pool.kid(c.set_c, c.idx)) catch |err| {
                return try self.lift(err, span);
            };
            c.idx += 1;
            if (c.idx >= c.len) st.cp -= 1;
            break :blk sv;
        },
        .iter_bitset => backtrack_bitset_step(rc.packed_ctx.?, c, &st.cp),
        .iter_powerset => try self.backtrack_powerset_step(rc, c, st, span) orelse
            return .eval_failed,
        .disj => unreachable,
    };
    st.pc = c.alt_pc;
    return self.backtrack_rebind(rc, c, v, span, st);
}

pub inline fn backtrack_exhausted(self: *VmExec, rc: *const RunCtx, st: *VmState) RunOutcome {
    assert(st.cp == 0);
    assert(st.n_assigned <= max_mask_vars);
    if (rc.packed_ctx == null) {
        while (st.n_assigned > 0) {
            st.n_assigned -= 1;
            self.nxt_buf[self.trail[st.n_assigned]] = none;
        }
    } else {
        st.n_assigned = 0;
        st.nxt_packed_mask = 0;
        st.mat_nxt_mask = 0;
    }
    return if (rc.enabled_vars != null or rc.enabled_plain)
        .{ .bool_v = false }
    else
        .action_done;
}

pub inline fn backtrack_restore(
    self: *VmExec,
    rc: *const RunCtx,
    c: *const ChoicePoint,
    st: *VmState,
) void {
    assert(st.cp > 0);
    assert(st.cp <= max_vm_cps);
    assert(c == &self.cps[st.cp - 1]);
    while (st.n_assigned > c.trail_len) {
        st.n_assigned -= 1;
        const vi = self.trail[st.n_assigned];
        if (rc.packed_ctx) |pctx| {
            const start = pctx.schema.var_slot_start[vi];
            const cnt = pctx.schema.var_slot_count[vi];
            @memcpy(self.nxt_packed[start..][0..cnt], pctx.cur_slots[start..][0..cnt]);
            const vbit = @as(u64, 1) << @intCast(vi);
            st.nxt_packed_mask &= ~vbit;
            st.mat_nxt_mask &= ~vbit;
        } else {
            self.nxt_buf[vi] = none;
        }
    }
    st.sp = c.sp;
    st.lp = c.lp;
    st.ep = c.ep;
    st.bp = c.bp;
    st.tp = c.tp;
    value.truncate_list(&self.build_buf, 0);
    value.truncate_list(&self.build_keys, 0);
}
