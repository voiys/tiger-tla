//! VmExec action ops, set assignments and choice-point setup.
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
const stdlib = @import("stdlib.zig");
const invalid_u16 = ir_types.invalid_u16;
const Op = ir_types.Op;
const Inst = ir_types.Inst;
const general_ir = @import("general_ir.zig");
const ChoicePoint = general_ir.ChoicePoint;
const CpKind = general_ir.CpKind;
const PackedExecCtx = general_ir.PackedExecCtx;
const RunOutcome = general_ir.RunOutcome;
const max_vm_stack = general_ir.max_vm_stack;
const ir_common = @import("general_ir_common.zig");
const max_vm_cps = ir_common.max_vm_cps;
const ir_vm = @import("general_ir_vm.zig");
const VmExec = ir_vm.VmExec;
const RunCtx = VmExec.RunCtx;
const VmState = VmExec.VmState;
const mark_shape_mismatch = VmExec.mark_shape_mismatch;
const next_bitset_desc_bit = VmExec.next_bitset_desc_bit;

pub inline fn backtrack_rebind(
    self: *VmExec,
    rc: *const RunCtx,
    c: *const ChoicePoint,
    v: ValueId,
    span: NodeId,
    st: *VmState,
) error{OutOfMemory}!?RunOutcome {
    assert(c.kind != .disj);
    assert(st.pc == c.alt_pc);
    if (c.kind == .iter_intv or c.kind == .iter_set or c.kind == .iter_fcn_dom or
        c.kind == .iter_rec_dom or c.kind == .iter_bitset or c.kind == .iter_powerset)
    {
        const bs = self.bind_loop_val(rc.pool, c.slot_or_var, c.arity, v);
        if (bs != .ok) return self.fail_outcome(bs, span);
    } else if (rc.packed_ctx) |pctx| {
        const ar = try self.exec_assign_nxt_packed(rc.pool, pctx, c.slot_or_var, v, st);
        if (ar != .val) return if (ar == .eval_failed)
            self.fail_outcome(.eval_failed, span)
        else
            ar;
    } else {
        self.nxt_buf[c.slot_or_var] = v;
        self.trail[st.n_assigned] = @intCast(c.slot_or_var);
        st.n_assigned += 1;
    }
    return null;
}

pub inline fn exec_except_var_dispatch(
    self: *VmExec,
    comptime op: Op,
    rc: *const RunCtx,
    inst: Inst,
    cur_pc: usize,
    st: *VmState,
) error{OutOfMemory}!?RunOutcome {
    assert(cur_pc < rc.spans.len);
    assert(st.sp <= max_vm_stack);
    switch (op) {
        .except_var_begin => {
            if (inst.flags == 1 and !self.check_var_dom_eq_packed(rc, inst.a, st)) {
                st.pc = st.base + inst.b;
                return null;
            }
            const r = self.exec_except_var_begin(rc, inst.a, st);
            if (r != .ok) return self.fail_outcome(r, rc.spans[cur_pc]);
        },
        .except_var_step => {
            const r = try self.exec_except_var_step(rc, inst, st);
            if (r != .ok) return self.fail_outcome(r, rc.spans[cur_pc]);
        },
        .except_var_slot => {
            const pctx = rc.packed_ctx.?;
            assert(self.except_packed);
            assert(inst.c < 16);
            self.except_leaf_depth = 0;
            self.except_nodes[inst.c] = invalid_u16;
            self.except_slots[inst.c] = inst.b;
            if (inst.flags == 1) {
                const dst = self.except_dst(pctx);
                self.locals[st.local_base + inst.a] = pctx.leaf_val(dst[inst.b]);
            }
        },
        .except_var_write => {
            const r = try self.exec_except_var_write(rc, inst, st);
            if (r != .ok) return self.fail_outcome(r, rc.spans[cur_pc]);
        },
        .except_var_end => {
            const res = try self.exec_except_var_end(rc, inst.a, st);
            if (res == .fallback) return .fallback;
            if (res == .eval_failed) {
                self.err_node = rc.spans[cur_pc];
                return .eval_failed;
            }
            if (res == .action_done) return self.backtrack(rc, rc.spans[cur_pc], st);
        },
        else => unreachable,
    }
    return null;
}

pub inline fn exec_action_op(
    self: *VmExec,
    comptime op: Op,
    rc: *const RunCtx,
    inst: Inst,
    cur_pc: usize,
    st: *VmState,
) error{OutOfMemory}!?RunOutcome {
    const span = rc.spans[cur_pc];
    switch (op) {
        .guard_check => {
            st.sp -= 1;
            const v = self.stack[st.sp];
            if (!ValuePool.is_bool(v)) return self.fail_outcome(.eval_failed, span);
            if (v == value.false_id) return self.backtrack(rc, span, st);
        },
        .assign_nxt => {
            const res = if (inst.flags != 0)
                try self.exec_assign_nxt_rec(rc, inst, st)
            else blk: {
                st.sp -= 1;
                const val = self.stack[st.sp];
                break :blk try self.assign_any(rc, inst.a, val, st);
            };
            if (res == .fallback) return .fallback;
            if (res == .eval_failed) return self.fail_outcome(.eval_failed, span);
            if (res == .action_done) return self.backtrack(rc, span, st);
        },
        .unchanged_var => {
            const res = if (rc.packed_ctx) |pctx|
                self.exec_unchanged_packed(pctx, inst.a, st)
            else
                try self.exec_assign_nxt(rc.pool, inst.a, rc.cur[inst.a], &st.n_assigned);
            if (res == .eval_failed) return self.fail_outcome(.eval_failed, span);
            if (res == .action_done) return self.backtrack(rc, span, st);
        },
        .unchanged_mask => {
            const res = self.exec_unchanged_mask_packed(rc.packed_ctx.?, inst, st);
            if (res == .action_done) return self.backtrack(rc, span, st);
        },
        .choice_disj => {
            if (st.cp >= max_vm_cps) return .fallback;
            var cp = choice_point_at(st, .disj, 0, 0);
            cp.alt_pc = @intCast(st.base + inst.a);
            self.cps[st.cp] = cp;
            st.cp += 1;
        },
        .choice_iter_init => return self.exec_choice_iter_init(rc, inst, span, st),
        .choice_iter_bitset => return self.exec_choice_iter_bitset(rc, inst, span, st),
        .choice_powerset_init => return self.exec_choice_powerset_init(rc, inst, span, st),
        .assign_nxt_set_add => return self.exec_assign_nxt_set_add(rc, inst, span, st),
        .bitset_nxt_upd => return self.exec_bitset_nxt_upd(rc, inst, span, st),
        .assign_nxt_in => return self.exec_assign_nxt_in(rc, inst, span, st),
        .emit_action => return self.exec_emit_action(rc, span, st),
        else => unreachable,
    }
    return null;
}

pub noinline fn exec_emit_action(
    self: *VmExec,
    rc: *const RunCtx,
    span: NodeId,
    st: *VmState,
) error{OutOfMemory}!?RunOutcome {
    assert(span != invalid);
    assert(st.n_assigned <= rc.n_vars);
    if (rc.enabled_plain) return .{ .bool_v = true };
    if (st.n_assigned != rc.n_vars) return .fallback;
    if (rc.enabled_vars) |evars| {
        if (rc.packed_ctx) |pctx| {
            var changed = false;
            for (evars) |vi| {
                const start = pctx.schema.var_slot_start[vi];
                const cnt = pctx.schema.var_slot_count[vi];
                if (!std.mem.eql(
                    packed_row.LeafId,
                    pctx.cur_slots[start..][0..cnt],
                    self.nxt_packed[start..][0..cnt],
                )) {
                    changed = true;
                    break;
                }
            }
            if (changed) return .{ .bool_v = true };
            return self.backtrack(rc, span, st);
        }
        var changed = false;
        for (evars) |vi| {
            const cv = rc.cur[vi];
            const nv = self.nxt_buf[vi];
            if (cv == nv) continue;
            const eq = rc.pool.value_eq(cv, nv) catch |err| return try self.lift(err, span);
            if (!eq) {
                changed = true;
                break;
            }
        }
        if (changed) return .{ .bool_v = true };
        return self.backtrack(rc, span, st);
    }
    if (rc.packed_ctx) |pctx| {
        try pctx.out_packed_rows.?.appendSlice(
            pctx.out_packed_gpa orelse rc.pool.gpa,
            self.nxt_packed[0..pctx.schema.total_slots],
        );
        try rc.acts.?.append(rc.pool.gpa, rc.action_id);
        while (st.cp > 0 and self.cps[st.cp - 1].trail_len == rc.n_vars) st.cp -= 1;
        if (st.cp == 0) return .action_done;
        return self.backtrack(rc, span, st);
    }
    try rc.rows.?.appendSlice(rc.pool.gpa, self.nxt_buf[0..rc.n_vars]);
    try rc.acts.?.append(rc.pool.gpa, rc.action_id);
    while (st.cp > 0 and self.cps[st.cp - 1].trail_len == rc.n_vars) st.cp -= 1;
    return self.backtrack(rc, span, st);
}

pub noinline fn exec_choice_iter_bitset(
    self: *VmExec,
    rc: *const RunCtx,
    inst: Inst,
    span: NodeId,
    st: *VmState,
) error{OutOfMemory}!?RunOutcome {
    assert(span != invalid);
    const pctx = rc.packed_ctx.?;
    const desc_idx = inst.b;
    assert(desc_idx < pctx.bitset_descs.len);
    const vi = pctx.bitset_descs[desc_idx].vi;
    const univ = pctx.schema.bitset_univ_of_var(vi).?;
    const first_b = next_bitset_desc_bit(pctx, desc_idx, 0) orelse
        return self.backtrack(rc, span, st);
    const bs = self.bind_loop_val(rc.pool, inst.a, inst.flags, univ.elems[first_b]);
    if (bs != .ok) return self.fail_outcome(bs, span);
    if (next_bitset_desc_bit(pctx, desc_idx, first_b + 1)) |next_b| {
        if (st.cp >= max_vm_cps) return .fallback;
        var cp = choice_point_at(st, .iter_bitset, inst.a, inst.flags);
        cp.set_c = desc_idx;
        cp.idx = next_b;
        self.cps[st.cp] = cp;
        st.cp += 1;
    }
    return null;
}

pub fn exec_assign_bitset_words(
    self: *VmExec,
    rc: *const RunCtx,
    pctx: *PackedExecCtx,
    vi: u16,
    want: []const packed_row.LeafId,
    span: NodeId,
    st: *VmState,
) error{OutOfMemory}!?RunOutcome {
    assert(vi < pctx.schema.n_vars);
    assert(want.len == pctx.schema.var_slot_count[vi]);
    const start = pctx.schema.var_slot_start[vi];
    const vbit = @as(u64, 1) << @intCast(vi);
    if ((st.nxt_packed_mask & vbit) == 0) {
        @memcpy(self.nxt_packed[start..][0..want.len], want);
        st.nxt_packed_mask |= vbit;
        self.trail[st.n_assigned] = @intCast(vi);
        st.n_assigned += 1;
        return null;
    }
    for (want, 0..) |w, k| {
        if (self.nxt_packed[start + k] != w) return self.backtrack(rc, span, st);
    }
    return null;
}

pub noinline fn exec_assign_set_del_add(
    self: *VmExec,
    rc: *const RunCtx,
    vi: u16,
    span: NodeId,
    st: *VmState,
) error{OutOfMemory}!?RunOutcome {
    assert(st.sp >= 2);
    assert(span != invalid);
    st.sp -= 2;
    const del_e = self.stack[st.sp];
    const add_e = self.stack[st.sp + 1];
    if (rc.packed_ctx) |pctx| {
        if (pctx.schema.bitset_univ_of_var(vi)) |univ| {
            const start = pctx.schema.var_slot_start[vi];
            const cnt = pctx.schema.var_slot_count[vi];
            var want: [packed_row.max_bitset_words]packed_row.LeafId = undefined;
            @memcpy(want[0..cnt], pctx.cur_slots[start..][0..cnt]);
            const db = univ.lookup(rc.pool, del_e) catch |err| return try self.lift(err, span);
            if (db) |b| want[b >> 5] &= ~(@as(packed_row.LeafId, 1) << @intCast(b & 31));
            const ab = univ.lookup(rc.pool, add_e) catch |err| return try self.lift(err, span);
            if (ab) |b| {
                want[b >> 5] |= @as(packed_row.LeafId, 1) << @intCast(b & 31);
                return self.exec_assign_bitset_words(rc, pctx, vi, want[0..cnt], span, st);
            }
            return mark_shape_mismatch(pctx, vi);
        }
    }
    const cur_v: ValueId = switch (try self.read_cur_var_val(rc, vi, span, st)) {
        .ok => |v| v,
        .out => |o| return o,
    };
    const ds = rc.pool.mk_set(&.{del_e}) catch |err| return try self.lift(err, span);
    const d1 = stdlib.set_difference(rc.pool, cur_v, ds) catch |err| {
        return try self.lift(err, span);
    };
    const as = rc.pool.mk_set(&.{add_e}) catch |err| return try self.lift(err, span);
    const r = stdlib.set_union(rc.pool, d1, as) catch |err| return try self.lift(err, span);
    const res = try self.assign_any(rc, vi, r, st);
    return self.assign_tail(rc, res, span, st);
}

pub noinline fn exec_assign_set_bulk(
    self: *VmExec,
    rc: *const RunCtx,
    vi: u16,
    is_del: bool,
    span: NodeId,
    st: *VmState,
) error{OutOfMemory}!?RunOutcome {
    assert(st.sp >= 1);
    assert(span != invalid);
    st.sp -= 1;
    const s_val = self.stack[st.sp];
    if (!rc.pool.is_set(s_val)) return self.fail_outcome(.eval_failed, span);
    if (rc.packed_ctx) |pctx| {
        if (pctx.schema.bitset_univ_of_var(vi)) |univ| {
            const start = pctx.schema.var_slot_start[vi];
            const cnt = pctx.schema.var_slot_count[vi];
            var want: [packed_row.max_bitset_words]packed_row.LeafId = undefined;
            @memcpy(want[0..cnt], pctx.cur_slots[start..][0..cnt]);
            const en = rc.pool.elems(s_val) catch |err| return try self.lift(err, span);
            for (rc.pool.kids_slice(en)) |el| {
                const b_opt = univ.lookup(rc.pool, el) catch |err| {
                    return try self.lift(err, span);
                };
                if (b_opt) |b| {
                    const m: packed_row.LeafId = @as(packed_row.LeafId, 1) << @intCast(b & 31);
                    if (is_del) want[b >> 5] &= ~m else want[b >> 5] |= m;
                } else if (!is_del) {
                    return mark_shape_mismatch(pctx, vi);
                }
            }
            return self.exec_assign_bitset_words(rc, pctx, vi, want[0..cnt], span, st);
        }
    }
    const cur_v: ValueId = switch (try self.read_cur_var_val(rc, vi, span, st)) {
        .ok => |v| v,
        .out => |o| return o,
    };
    const r = (if (is_del)
        stdlib.set_difference(rc.pool, cur_v, s_val)
    else
        stdlib.set_union(rc.pool, cur_v, s_val)) catch |err| return try self.lift(err, span);
    const res = try self.assign_any(rc, vi, r, st);
    return self.assign_tail(rc, res, span, st);
}

pub noinline fn exec_bitset_nxt_upd(
    self: *VmExec,
    rc: *const RunCtx,
    inst: Inst,
    span: NodeId,
    st: *VmState,
) error{OutOfMemory}!?RunOutcome {
    assert(span != invalid);
    const pctx = rc.packed_ctx orelse return .fallback;
    const vi = inst.a;
    assert(vi < pctx.schema.n_vars);
    assert(vi < 64);
    if (inst.flags == 3) return null;
    st.mat_nxt_mask &= ~(@as(u64, 1) << @intCast(vi));
    if (inst.flags == 1) {
        const bit: u64 = @as(u64, 1) << @intCast(vi);
        if ((st.nxt_packed_mask & bit) != 0) return .fallback;
        st.nxt_packed_mask |= bit;
        self.trail[st.n_assigned] = @intCast(vi);
        st.n_assigned += 1;
        return null;
    }
    const univ = pctx.schema.bitset_univ_of_var(vi) orelse return .fallback;
    const is_filter = inst.flags >= 4;
    const is_del = (inst.flags & 2) != 0;
    const elem: ValueId = if (is_filter) blk: {
        assert(st.sp > 0);
        st.sp -= 1;
        const bv = self.stack[st.sp];
        if (rc.pool.tag(bv) != .bool_v) return self.fail_outcome(.eval_failed, span);
        if (!rc.pool.bool_of(bv)) return null;
        break :blk self.locals[st.local_base + inst.b];
    } else blk: {
        assert(st.sp > 0);
        st.sp -= 1;
        break :blk self.stack[st.sp];
    };
    const b_opt = univ.lookup(rc.pool, elem) catch |err| return try self.lift(err, span);
    if (b_opt) |b| {
        const start = pctx.schema.var_slot_start[vi];
        const w = &self.nxt_packed[start + (b >> 5)];
        const bmask: packed_row.LeafId = @as(packed_row.LeafId, 1) << @intCast(b & 31);
        if (is_del) w.* &= ~bmask else w.* |= bmask;
        return null;
    }
    if (is_del) return null;
    return mark_shape_mismatch(pctx, vi);
}

pub noinline fn exec_assign_nxt_set_add(
    self: *VmExec,
    rc: *const RunCtx,
    inst: Inst,
    span: NodeId,
    st: *VmState,
) error{OutOfMemory}!?RunOutcome {
    assert(span != invalid);
    const vi = inst.a;
    if (inst.flags == 4) return self.exec_assign_set_del_add(rc, vi, span, st);
    if (inst.flags == 8 or inst.flags == 10) {
        return self.exec_assign_set_bulk(rc, vi, inst.flags == 10, span, st);
    }
    const is_const = (inst.flags & 1) != 0;
    const is_del = (inst.flags & 2) != 0;
    if (is_const) {
        const pctx = rc.packed_ctx.?;
        assert(vi < pctx.schema.n_vars);
        return self.exec_assign_bitset_bit(rc, pctx, vi, inst.b, is_del, span, st);
    }
    assert(st.sp > 0);
    st.sp -= 1;
    const elem = self.stack[st.sp];
    if (rc.packed_ctx) |pctx| {
        if (pctx.schema.bitset_univ_of_var(vi)) |univ| {
            const b_opt = univ.lookup(rc.pool, elem) catch |err| {
                return try self.lift(err, span);
            };
            if (b_opt) |b| {
                return self.exec_assign_bitset_bit(rc, pctx, vi, b, is_del, span, st);
            }
            if (is_del) {
                return self.exec_assign_bitset_bit(
                    rc,
                    pctx,
                    vi,
                    packed_row.BitsetUniv.bit_none,
                    true,
                    span,
                    st,
                );
            }
            return mark_shape_mismatch(pctx, vi);
        }
    }
    return self.exec_assign_set_add_slow(rc, vi, elem, is_del, span, st);
}

pub noinline fn exec_assign_bitset_bit(
    self: *VmExec,
    rc: *const RunCtx,
    pctx: *PackedExecCtx,
    vi: u16,
    b: u16,
    is_del: bool,
    span: NodeId,
    st: *VmState,
) error{OutOfMemory}!?RunOutcome {
    assert(vi < pctx.schema.n_vars);
    assert(span != invalid);
    const start = pctx.schema.var_slot_start[vi];
    const cnt = pctx.schema.var_slot_count[vi];
    const no_bit = b == packed_row.BitsetUniv.bit_none;
    const wi: usize = if (no_bit) 0 else (b >> 5);
    const mask: packed_row.LeafId = if (no_bit)
        0
    else
        (@as(packed_row.LeafId, 1) << @intCast(b & 31));
    const vbit = @as(u64, 1) << @intCast(vi);
    if ((st.nxt_packed_mask & vbit) == 0) {
        if (!no_bit) {
            self.nxt_packed[start + wi] = if (is_del)
                (pctx.cur_slots[start + wi] & ~mask)
            else
                (pctx.cur_slots[start + wi] | mask);
        }
        st.nxt_packed_mask |= vbit;
        self.trail[st.n_assigned] = @intCast(vi);
        st.n_assigned += 1;
        return null;
    }
    for (0..cnt) |k| {
        const cur_w = pctx.cur_slots[start + k];
        const want = if (!no_bit and k == wi)
            (if (is_del) (cur_w & ~mask) else (cur_w | mask))
        else
            cur_w;
        if (self.nxt_packed[start + k] != want) return self.backtrack(rc, span, st);
    }
    return null;
}

pub noinline fn exec_assign_set_add_slow(
    self: *VmExec,
    rc: *const RunCtx,
    vi: u16,
    elem: ValueId,
    is_del: bool,
    span: NodeId,
    st: *VmState,
) error{OutOfMemory}!?RunOutcome {
    assert(elem != none);
    assert(span != invalid);
    const cur_v: ValueId = switch (try self.read_cur_var_val(rc, vi, span, st)) {
        .ok => |v| v,
        .out => |o| return o,
    };
    const s1 = rc.pool.mk_set_raw(&.{elem}) catch |err| return try self.lift(err, span);
    const uval = (if (is_del)
        stdlib.set_difference(rc.pool, cur_v, s1)
    else
        stdlib.set_union(rc.pool, cur_v, s1)) catch |err| return try self.lift(err, span);
    const res = try self.assign_any(rc, vi, uval, st);
    return self.assign_tail(rc, res, span, st);
}

pub inline fn choice_point_at(st: *const VmState, kind: CpKind, slot: u16, arity: u8) ChoicePoint {
    assert(st.cp < max_vm_cps);
    assert(st.pc <= std.math.maxInt(u32));
    return .{
        .kind = kind,
        .alt_pc = @intCast(st.pc),
        .trail_len = st.n_assigned,
        .sp = @intCast(st.sp),
        .lp = @intCast(st.lp),
        .ep = @intCast(st.ep),
        .bp = @intCast(st.bp),
        .tp = @intCast(st.tp),
        .slot_or_var = slot,
        .arity = arity,
    };
}

pub noinline fn exec_choice_domain_init(
    self: *VmExec,
    rc: *const RunCtx,
    slot: u16,
    arity: u8,
    obj: ValueId,
    span: NodeId,
    st: *VmState,
) error{OutOfMemory}!?RunOutcome {
    assert(span != invalid);
    assert(obj != none);
    const pool = rc.pool;
    const eo = pool.get(obj);
    if (eo.tag == .lazy_fcn) return .fallback;
    if (eo.tag == .tuple) {
        if (eo.n == 0) return self.backtrack(rc, span, st);
        const first = pool.mk_int(1) catch |err| return try self.lift(err, span);
        const bs = self.bind_loop_val(pool, slot, arity, first);
        if (bs != .ok) return self.fail_outcome(bs, span);
        if (eo.n > 1) {
            if (st.cp >= max_vm_cps) return .fallback;
            var cp = choice_point_at(st, .iter_intv, slot, arity);
            cp.cur_i = 2;
            cp.hi_i = @intCast(eo.n);
            self.cps[st.cp] = cp;
            st.cp += 1;
        }
        return null;
    }
    if ((eo.tag == .fcn and eo.deep) or eo.tag == .record) {
        if (eo.n == 0) return self.backtrack(rc, span, st);
        const first = if (eo.tag == .fcn)
            pool.kid(obj, 0)
        else
            pool.mk_str(pool.kid(obj, 0)) catch |err| return try self.lift(err, span);
        const bs = self.bind_loop_val(pool, slot, arity, first);
        if (bs != .ok) return self.fail_outcome(bs, span);
        if (eo.n > 1) {
            if (st.cp >= max_vm_cps) return .fallback;
            const kind: CpKind = if (eo.tag == .fcn) .iter_fcn_dom else .iter_rec_dom;
            var cp = choice_point_at(st, kind, slot, arity);
            cp.set_c = obj;
            cp.idx = 1;
            cp.len = eo.n;
            self.cps[st.cp] = cp;
            st.cp += 1;
        }
        return null;
    }
    const dom = pool.domain(obj) catch |err| return try self.lift(err, span);
    return self.exec_choice_set_init(rc, slot, arity, dom, span, st);
}

/// Binds the first element of set `s` to `slot` and pushes a choice point for the rest.
pub inline fn exec_choice_set_init(
    self: *VmExec,
    rc: *const RunCtx,
    slot: u16,
    arity: u8,
    s: ValueId,
    span: NodeId,
    st: *VmState,
) error{OutOfMemory}!?RunOutcome {
    assert(span != invalid);
    assert(s != none);
    if (!rc.pool.is_set(s)) {
        self.err_node = span;
        return .eval_failed;
    }
    return self.start_intv_or_set_cp(false, rc, slot, arity, s, span, st);
}

pub inline fn start_intv_or_set_cp(
    self: *VmExec,
    comptime is_assign: bool,
    rc: *const RunCtx,
    var_or_slot: u16,
    arity: u8,
    s: ValueId,
    span: NodeId,
    st: *VmState,
) error{OutOfMemory}!?RunOutcome {
    assert(span != invalid);
    assert(s != none);
    const pool = rc.pool;
    const is_intv = pool.tag(s) == .interval;
    if (!is_intv and !pool.enumerable(s)) return .fallback;
    const lo: i64 = if (is_intv) pool.get(s).i else 0;
    const hi: i64 = if (is_intv) pool.interval_hi(s) else 0;
    var c: ValueId = none;
    var n: u32 = 0;
    if (is_intv) {
        if (hi < lo) return self.backtrack(rc, span, st);
    } else {
        c = pool.elems(s) catch |err| return try self.lift(err, span);
        n = pool.elem_count(c);
        if (n == 0) return self.backtrack(rc, span, st);
    }
    const first = if (is_intv)
        pool.mk_int(lo) catch |err| return try self.lift(err, span)
    else
        pool.elem_at(c, 0);
    const trail_before = st.n_assigned;
    if (is_assign) {
        if (try self.assign_fresh_first(rc, var_or_slot, first, span, st)) |out| return out;
    } else {
        const bs = self.bind_loop_val(pool, var_or_slot, arity, first);
        if (bs != .ok) return self.fail_outcome(bs, span);
    }
    const has_more = if (is_intv) lo < hi else n > 1;
    if (has_more) {
        if (st.cp >= max_vm_cps) return .fallback;
        const kind: CpKind = if (is_assign)
            (if (is_intv) .assign_intv else .assign_set)
        else
            (if (is_intv) .iter_intv else .iter_set);
        var cp = choice_point_at(st, kind, var_or_slot, if (is_assign) 0 else arity);
        if (is_assign) cp.trail_len = trail_before;
        if (is_intv) {
            cp.cur_i = lo + 1;
            cp.hi_i = hi;
        } else {
            if (is_assign) cp.tp = 0;
            cp.set_c = c;
            cp.idx = 1;
            cp.len = n;
        }
        self.cps[st.cp] = cp;
        st.cp += 1;
    }
    return null;
}
