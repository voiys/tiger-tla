//! VmExec quantifier/CHOOSE loops, set builds and value ops.
const std = @import("std");
const assert = std.debug.assert;
const value = @import("value.zig");
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const none = value.none;
const ir_types = @import("general_ir_types.zig");
const stdlib = @import("stdlib.zig");
const Op = ir_types.Op;
const Inst = ir_types.Inst;
const general_ir = @import("general_ir.zig");
const PackedExecCtx = general_ir.PackedExecCtx;
const max_vm_loops = general_ir.max_vm_loops;
const max_vm_stack = general_ir.max_vm_stack;
const ir_vm = @import("general_ir_vm.zig");
const VmExec = ir_vm.VmExec;
const domain_loop_flag = ir_vm.domain_loop_flag;
const PairLoopStart = VmExec.PairLoopStart;
const RunCtx = VmExec.RunCtx;
const StepStatus = VmExec.StepStatus;
const VmState = VmExec.VmState;
const map_err = VmExec.map_err;
const try_inline_contains = VmExec.try_inline_contains;
const try_int_of = VmExec.try_int_of;

pub fn start_pair_loop_pub(
    self: *VmExec,
    pool: *ValuePool,
    edges: ValueId,
    key: ValueId,
    val_slot: u16,
    is_forall: bool,
    yield_pair: bool,
    lp: *usize,
) error{OutOfMemory}!PairLoopStart {
    assert(edges != none);
    assert(key != none);
    if (is_forall) assert(!yield_pair);
    return self.start_pair_loop(pool, edges, key, val_slot, is_forall, yield_pair, lp);
}

pub fn start_pair_loop(
    self: *VmExec,
    pool: *ValuePool,
    edges: ValueId,
    key: ValueId,
    val_slot: u16,
    is_forall: bool,
    yield_pair: bool,
    lp: *usize,
) error{OutOfMemory}!PairLoopStart {
    assert(lp.* <= max_vm_loops);
    assert(edges != none);
    assert(key != none);
    if (is_forall) assert(!yield_pair);
    if (!pool.is_set(edges)) return .eval_failed;
    if (lp.* >= max_vm_loops) return .fallback;
    const pr = (pool.pair_prefix_range(edges, key) catch |err| {
        return if (try map_err(err) == .eval_failed) .eval_failed else .fallback;
    }) orelse return .fallback;
    if (pr.lo >= pr.hi) return .empty;
    const first_pair = pool.elem_at(pr.set, pr.lo);
    self.locals[val_slot] = if (yield_pair) first_pair else pool.kid(first_pair, 1);
    self.loops[lp.*] = .{
        .is_intv = false,
        .is_pair = !yield_pair,
        .is_forall = is_forall,
        .slot = val_slot,
        .arity = 0,
        .set_c = pr.set,
        .idx = pr.lo,
        .len = pr.hi,
    };
    lp.* += 1;
    return .started;
}

inline fn exec_pair_loop_common(
    self: *VmExec,
    inst: Inst,
    pool: *ValuePool,
    st: *VmState,
    comptime is_quant: bool,
) error{OutOfMemory}!StepStatus {
    assert(st.sp >= 2);
    assert(st.lp <= max_vm_loops);
    const edges = self.stack[st.sp - 1];
    const key = self.stack[st.sp - 2];
    st.sp -= 2;
    const is_forall = if (is_quant) (inst.flags & 1) != 0 else false;
    const yield_pair = if (!is_quant) (inst.flags & 1) != 0 else false;
    const res = try self.start_pair_loop(
        pool,
        edges,
        key,
        st.local_base + inst.a,
        is_forall,
        yield_pair,
        &st.lp,
    );
    return self.finish_loop_start(res, pool, inst, st, is_quant, is_forall);
}

pub noinline fn exec_pair_quant_init(
    self: *VmExec,
    inst: Inst,
    pool: *ValuePool,
    st: *VmState,
) error{OutOfMemory}!StepStatus {
    return exec_pair_loop_common(self, inst, pool, st, true);
}

pub noinline fn exec_pair_iter_push(
    self: *VmExec,
    inst: Inst,
    pool: *ValuePool,
    st: *VmState,
) error{OutOfMemory}!StepStatus {
    return exec_pair_loop_common(self, inst, pool, st, false);
}

pub inline fn start_loop_inst(
    self: *VmExec,
    inst: Inst,
    pool: *ValuePool,
    st: *VmState,
    arity: u8,
    is_forall: bool,
) error{OutOfMemory}!PairLoopStart {
    assert(st.sp > 0);
    assert(st.lp <= max_vm_loops);
    st.sp -= 1;
    const s = self.stack[st.sp];
    const slot = st.local_base + inst.a;
    return if ((inst.flags & domain_loop_flag) != 0)
        self.start_domain_loop(pool, s, slot, arity, is_forall, &st.lp)
    else
        self.start_loop(pool, s, slot, arity, is_forall, &st.lp);
}

inline fn release_loop_mark(
    self: *VmExec,
    pool: *ValuePool,
    idx: usize,
    comptime rewind: bool,
    comptime pop: bool,
    st: *VmState,
) void {
    assert(idx < max_vm_loops);
    if (!self.loop_mark_active[idx]) return;
    const mark = self.loop_marks[idx];
    if (rewind and !self.loop_mark_tainted[idx]) {
        const dirty = pool.arenas[1].entries.items.len != mark.entries or
            pool.arenas[1].ids.items.len != mark.ids or
            pool.scratch_enum_dirty.items.len != mark.dirty_len;
        if (dirty) {
            pool.rewind_scratch(mark);
            st.call0_mask = 0;
            st.call0_primed_mask = 0;
            self.mat_cur_mask = 0;
            self.mat_nxt_edge_mask = 0;
            st.mat_nxt_mask = 0;
        }
    }
    if (pop) {
        pool.pop_scratch_mark(mark);
        self.loop_mark_active[idx] = false;
        self.loop_mark_tainted[idx] = false;
        assert(self.loop_mark_count > 0);
        self.loop_mark_count -= 1;
    }
}

pub noinline fn exec_quant_init(
    self: *VmExec,
    inst: Inst,
    pool: *ValuePool,
    st: *VmState,
) error{OutOfMemory}!StepStatus {
    const is_forall = (inst.flags & 1) != 0;
    const arity: u8 = (inst.flags & ~domain_loop_flag) >> 1;
    const lp_before = st.lp;
    const res = try self.start_loop_inst(inst, pool, st, arity, is_forall);
    const status = self.finish_loop_start(res, pool, inst, st, true, is_forall);
    if (status == .ok and st.lp > lp_before and self.quant_rewind_ok and st.cp == 0) {
        assert(lp_before < max_vm_loops);
        assert(!self.loop_mark_active[lp_before]);
        self.loop_marks[lp_before] = pool.push_scratch_mark();
        self.loop_mark_active[lp_before] = true;
        self.loop_mark_tainted[lp_before] = false;
        self.loop_mark_count += 1;
    }
    return status;
}

pub noinline fn exec_quant_init_bitset(
    self: *VmExec,
    rc: *const RunCtx,
    inst: Inst,
    st: *VmState,
) StepStatus {
    assert(st.lp <= max_vm_loops);
    const is_forall = (inst.flags & 1) != 0;
    const res = self.start_bitset_loop(
        rc.packed_ctx.?,
        rc.pool,
        inst.c,
        st.local_base + inst.a,
        inst.flags >> 1,
        is_forall,
        &st.lp,
    );
    return self.finish_loop_start(res, rc.pool, inst, st, true, is_forall);
}

inline fn release_choose_miss_mark(
    self: *VmExec,
    pool: *ValuePool,
    idx: usize,
    lf: *general_ir.LoopFrame,
    st: *VmState,
) void {
    assert(idx < max_vm_loops);
    assert(lf.slot < self.locals.len);
    if (lf.sort_phase == 1) {
        const hslot: usize = @as(usize, lf.slot) + 1;
        if (hslot < self.locals.len and self.locals[hslot] != none) {
            lf.sort_phase = 0;
            const hv = self.locals[hslot];
            if (self.loop_mark_active[idx] and !self.loop_mark_tainted[idx] and
                ValuePool.is_scratch(hv) and
                pool.local_slot(hv) >= self.loop_marks[idx].entries)
            {
                pool.advance_scratch_mark(&self.loop_marks[idx]);
                return;
            }
        }
    }
    release_loop_mark(self, pool, idx, true, false, st);
}

pub inline fn step_loop_next(
    self: *VmExec,
    comptime is_choose: bool,
    inst: Inst,
    pool: *ValuePool,
    pctx: ?*const PackedExecCtx,
    st: *VmState,
) error{OutOfMemory}!StepStatus {
    assert(st.sp > 0);
    assert(st.lp > 0);
    assert(st.lp <= max_vm_loops);
    st.sp -= 1;
    const bv = self.stack[st.sp];
    if (!ValuePool.is_bool(bv)) return .eval_failed;
    const lf = &self.loops[st.lp - 1];
    const hit = if (is_choose) bv == value.true_id else (bv == value.true_id) != lf.is_forall;
    if (hit) {
        st.lp -= 1;
        release_loop_mark(self, pool, st.lp, !is_choose, true, st);
        self.stack[st.sp] = if (is_choose) self.locals[st.local_base + inst.c] else bv;
        st.sp += 1;
        st.pc = st.base + inst.a;
        return .ok;
    }
    if (is_choose) {
        release_choose_miss_mark(self, pool, st.lp - 1, lf, st);
    } else {
        release_loop_mark(self, pool, st.lp - 1, true, false, st);
    }
    return switch (try self.advance_loop(pool, pctx, lf)) {
        .more => blk: {
            st.pc = st.base + inst.b;
            break :blk .ok;
        },
        .done => blk: {
            st.lp -= 1;
            release_loop_mark(self, pool, st.lp, false, true, st);
            if (is_choose) break :blk .eval_failed;
            self.stack[st.sp] = pool.mk_bool(lf.is_forall);
            st.sp += 1;
            break :blk .ok;
        },
        .eval_failed => blk: {
            st.lp -= 1;
            release_loop_mark(self, pool, st.lp, false, true, st);
            break :blk .eval_failed;
        },
    };
}

pub fn exec_quant_next(
    self: *VmExec,
    inst: Inst,
    pool: *ValuePool,
    pctx: ?*const PackedExecCtx,
    st: *VmState,
) error{OutOfMemory}!StepStatus {
    return self.step_loop_next(false, inst, pool, pctx, st);
}

pub noinline fn exec_choose_init(
    self: *VmExec,
    inst: Inst,
    pool: *ValuePool,
    st: *VmState,
) error{OutOfMemory}!StepStatus {
    assert(st.sp > 0);
    assert(st.lp <= max_vm_loops);
    if ((inst.flags & 0x40) != 0) return self.exec_choose_extrema(inst, pool, &st.sp);
    const lp_before = st.lp;
    const res = try self.start_loop_inst(inst, pool, st, inst.flags & ~domain_loop_flag, false);
    if (res == .started and self.quant_rewind_ok and st.cp == 0) {
        assert(lp_before < max_vm_loops);
        assert(!self.loop_mark_active[lp_before]);
        self.loop_marks[lp_before] = pool.push_scratch_mark();
        self.loop_mark_active[lp_before] = true;
        self.loop_mark_tainted[lp_before] = false;
        self.loop_mark_count += 1;
        const hslot: usize = @as(usize, self.loops[lp_before].slot) + 1;
        self.loops[lp_before].sort_phase =
            @intFromBool(hslot < self.locals.len and self.locals[hslot] == none);
    }
    return switch (res) {
        .started => .ok,
        .empty, .eval_failed => .eval_failed,
        .fallback => .fallback,
    };
}

pub noinline fn exec_choose_next(
    self: *VmExec,
    inst: Inst,
    pool: *ValuePool,
    pctx: ?*const PackedExecCtx,
    st: *VmState,
) error{OutOfMemory}!StepStatus {
    return self.step_loop_next(true, inst, pool, pctx, st);
}

pub fn scan_int_extrema(
    pool: *const ValuePool,
    items: []const ValueId,
    want_max: bool,
    sorted: bool,
) ?ValueId {
    assert(items.len > 0);
    assert(pool.empty_set != none);
    if (sorted) {
        var all_small = true;
        for (items) |v| {
            if (!ValuePool.is_small_int(v)) {
                all_small = false;
                break;
            }
        }
        if (all_small) return if (want_max) items[items.len - 1] else items[0];
    }
    var best_id = items[0];
    var best_v = try_int_of(pool, best_id) orelse return null;
    for (items[1..]) |v| {
        const iv = try_int_of(pool, v) orelse return null;
        if (if (want_max) iv > best_v else iv < best_v) {
            best_v = iv;
            best_id = v;
        }
    }
    return best_id;
}

pub noinline fn exec_set_nonempty(
    self: *VmExec,
    pool: *ValuePool,
    sp: *usize,
) error{OutOfMemory}!StepStatus {
    assert(sp.* >= 1);
    assert(pool.empty_set != none);
    const s = self.stack[sp.* - 1];
    if (!pool.is_set(s)) return .eval_failed;
    if (s == value.empty_set_id) {
        self.stack[sp.* - 1] = value.false_id;
        return .ok;
    }
    const e = pool.get(s);
    const non_empty: bool = switch (e.tag) {
        .set_enum => e.n > 0,
        .interval => pool.interval_hi(s) >= e.i,
        .subset => true,
        .inf_nat, .inf_int, .inf_real, .inf_string, .any_set => true,
        else => blk: {
            if (!pool.enumerable(s)) return .fallback;
            const c = pool.elems(s) catch |err| return map_err(err);
            break :blk pool.elem_count(c) > 0;
        },
    };
    self.stack[sp.* - 1] = @intFromBool(non_empty);
    return .ok;
}

pub noinline fn exec_choose_extrema(
    self: *VmExec,
    inst: Inst,
    pool: *ValuePool,
    sp: *usize,
) error{OutOfMemory}!StepStatus {
    assert(sp.* >= 1);
    assert(pool.empty_set != none);
    if ((inst.flags & 0x20) != 0) {
        return @import("general_ir_vm_perm.zig").exec_seq_perm_in(self, inst, pool, sp);
    }
    const obj = self.stack[sp.* - 1];
    const want_max = (inst.flags & 1) != 0;
    const is_dom = (inst.flags & domain_loop_flag) != 0;
    if (is_dom) {
        const eo = pool.get(obj);
        switch (eo.tag) {
            .tuple => {
                if (eo.n == 0) return .eval_failed;
                const res = pool.mk_int(if (want_max) eo.n else 1) catch |err| {
                    return map_err(err);
                };
                self.stack[sp.* - 1] = res;
                return .ok;
            },
            .fcn => {
                if (eo.n == 0) return .eval_failed;
                const ks = pool.kids_slice(obj)[0..eo.n];
                self.stack[sp.* - 1] = scan_int_extrema(pool, ks, want_max, true) orelse {
                    return .eval_failed;
                };
                return .ok;
            },
            .lazy_fcn => return .fallback,
            else => return .eval_failed,
        }
    }
    if (!pool.is_set(obj)) return .eval_failed;
    const eo = pool.get(obj);
    if (eo.tag == .interval) {
        const lo = eo.i;
        const hi = pool.interval_hi(obj);
        if (hi < lo) return .eval_failed;
        self.stack[sp.* - 1] = pool.mk_int(if (want_max) hi else lo) catch |err| {
            return map_err(err);
        };
        return .ok;
    }
    if (eo.tag == .set_enum and eo.b == 0) {
        if (eo.n == 0) return .eval_failed;
        const ks = pool.set_kids_slice(obj);
        self.stack[sp.* - 1] = scan_int_extrema(pool, ks, want_max, true) orelse {
            return .eval_failed;
        };
        return .ok;
    }
    if (!pool.enumerable(obj)) return .fallback;
    const c = pool.elems(obj) catch |err| return map_err(err);
    const n = pool.elem_count(c);
    if (n == 0) return .eval_failed;
    const ks = pool.set_kids_slice(c);
    self.stack[sp.* - 1] = scan_int_extrema(pool, ks, want_max, true) orelse {
        return .eval_failed;
    };
    return .ok;
}

pub noinline fn exec_iter_push(
    self: *VmExec,
    inst: Inst,
    pool: *ValuePool,
    st: *VmState,
) error{OutOfMemory}!StepStatus {
    const res = try self.start_loop_inst(inst, pool, st, inst.flags & ~domain_loop_flag, false);
    return self.finish_loop_start(res, pool, inst, st, false, false);
}

pub noinline fn exec_iter_push_bitset(
    self: *VmExec,
    rc: *const RunCtx,
    inst: Inst,
    st: *VmState,
) StepStatus {
    assert(st.lp <= max_vm_loops);
    const res = self.start_bitset_loop(
        rc.packed_ctx.?,
        rc.pool,
        inst.c,
        st.local_base + inst.a,
        inst.flags,
        false,
        &st.lp,
    );
    return self.finish_loop_start(res, rc.pool, inst, st, false, false);
}

pub fn exec_iter_next(
    self: *VmExec,
    inst: Inst,
    pool: *ValuePool,
    pctx: ?*const PackedExecCtx,
    st: *VmState,
) error{OutOfMemory}!StepStatus {
    assert(st.lp > 0);
    assert(st.lp <= max_vm_loops);
    const lf = &self.loops[st.lp - 1];
    return switch (try self.advance_loop(pool, pctx, lf)) {
        .more => blk: {
            st.pc = st.base + inst.a;
            break :blk .ok;
        },
        .done => blk: {
            st.lp -= 1;
            break :blk .ok;
        },
        .eval_failed => .eval_failed,
    };
}

pub noinline fn exec_build_op(
    self: *VmExec,
    inst: Inst,
    pool: *ValuePool,
    st: *VmState,
) error{OutOfMemory}!StepStatus {
    assert(st.bp <= max_vm_loops);
    assert(st.sp <= max_vm_stack);
    switch (inst.op) {
        .build_begin => {
            if (st.bp >= max_vm_loops) return .fallback;
            self.builds[st.bp] = .{
                .kind = inst.flags,
                .buf_base = self.build_buf.items.len,
                .keys_base = self.build_keys.items.len,
            };
            st.bp += 1;
        },
        .build_push_filter => {
            st.sp -= 1;
            const bv = self.stack[st.sp];
            if (pool.tag(bv) != .bool_v) return .eval_failed;
            if (pool.bool_of(bv)) {
                const bgpa = self.build_gpa orelse pool.gpa;
                self.build_gpa = bgpa;
                try self.build_buf.append(bgpa, self.locals[st.local_base + inst.a]);
            }
        },
        .build_push_val => {
            st.sp -= 1;
            const bgpa = self.build_gpa orelse pool.gpa;
            self.build_gpa = bgpa;
            try self.build_buf.append(bgpa, self.stack[st.sp]);
        },
        .build_push_kv => {
            st.sp -= 2;
            const bgpa = self.build_gpa orelse pool.gpa;
            self.build_gpa = bgpa;
            try self.build_keys.append(bgpa, self.stack[st.sp]);
            try self.build_buf.append(bgpa, self.stack[st.sp + 1]);
        },
        .build_end => {
            st.bp -= 1;
            const bf = self.builds[st.bp];
            const vals = self.build_buf.items[bf.buf_base..];
            const keys = self.build_keys.items[bf.keys_base..];
            const res = switch (bf.kind) {
                0 => if (vals.len == 0) pool.empty_set else pool.mk_set_sorted(.scratch, vals),
                1 => if (vals.len == 0) pool.empty_set else pool.mk_set(vals),
                2 => pool.mk_fcn_sorted(.scratch, keys, vals),
                3 => pool.mk_tuple(vals),
                else => unreachable,
            } catch |err| return map_err(err);
            value.truncate_list(&self.build_buf, bf.buf_base);
            value.truncate_list(&self.build_keys, bf.keys_base);
            if (st.sp >= max_vm_stack) return .fallback;
            self.stack[st.sp] = res;
            st.sp += 1;
        },
        else => return .fallback,
    }
    return .ok;
}

pub inline fn exec_eq_fast(
    self: *VmExec,
    want_eq: bool,
    pool: *ValuePool,
    sp: *usize,
) error{OutOfMemory}!StepStatus {
    assert(sp.* >= 2);
    assert(pool.empty_set != none);
    const b = self.stack[sp.* - 1];
    const a = self.stack[sp.* - 2];
    const eq = if (a == b)
        true
    else if ((ValuePool.is_small_int(a) and ValuePool.is_small_int(b)) or
        (ValuePool.is_bool(a) and ValuePool.is_bool(b)))
        false
    else blk: {
        const ea = pool.get(a);
        const eb = pool.get(b);
        if (ea.tag == eb.tag) {
            if (ea.tag == .int_v or ea.tag == .bool_v) break :blk ea.i == eb.i;
            if (ea.tag == .str_v or (ea.tag == .model_v and ea.b == eb.b)) {
                break :blk ea.a == eb.a;
            }
        }
        break :blk pool.value_eq(a, b) catch |err| return map_err(err);
    };
    sp.* -= 1;
    self.stack[sp.* - 1] = @intFromBool(if (want_eq) eq else !eq);
    return .ok;
}

pub inline fn exec_val_op(
    self: *VmExec,
    comptime op: Op,
    rc: *const RunCtx,
    inst: Inst,
    st: *VmState,
) error{OutOfMemory}!StepStatus {
    const pool = rc.pool;
    const sp = &st.sp;
    switch (op) {
        .eq, .ne => {
            if (inst.flags != 0) {
                return if ((inst.flags & 3) == 1)
                    self.exec_eq_record(rc.model, inst, op == .ne, pool, sp)
                else
                    self.exec_eq_tuple(inst, op == .ne, pool, sp);
            }
            return self.exec_eq_fast(op == .eq, pool, sp);
        },
        .lt, .le, .gt, .ge, .add, .sub, .dot_dot => {
            return self.exec_arith_fast(op, pool, sp);
        },
        .in_set, .not_in_set => return self.exec_membership(op == .in_set, pool, sp),
        .in_domain => return self.exec_in_domain(inst.flags == 0, pool, sp),
        .fcn_apply => {
            if (inst.a == 1) {
                const f = self.stack[sp.* - 2];
                const arg = self.stack[sp.* - 1];
                if (pool.fcn_apply_fast(f, arg)) |r| {
                    sp.* -= 1;
                    self.stack[sp.* - 1] = r;
                    return .ok;
                }
            } else if (inst.a == 2) {
                const f = self.stack[sp.* - 3];
                const k1 = self.stack[sp.* - 2];
                const k2 = self.stack[sp.* - 1];
                if (pool.fcn_apply_pair_fast(f, k1, k2)) |r| {
                    sp.* -= 2;
                    self.stack[sp.* - 1] = r;
                    return .ok;
                }
            }
            return self.exec_fcn_apply_slow(inst.a, pool, sp);
        },
        .field_access => {
            const rec = self.stack[sp.* - 1];
            if (pool.record_field_fast(rec, rc.model.field_names[inst.a])) |v| {
                self.stack[sp.* - 1] = v;
                return .ok;
            }
            return self.exec_field_access_slow(rc.model, inst.a, pool, sp);
        },
        .call_builtin => return self.exec_builtin_fast(rc, inst, sp),
        else => return self.exec_val_other(op, rc, inst, st),
    }
}

pub inline fn exec_eqv_op(self: *VmExec, sp: *usize) StepStatus {
    assert(sp.* >= 2);
    assert(sp.* <= max_vm_stack);
    const b = self.stack[sp.* - 1];
    const a = self.stack[sp.* - 2];
    if (!ValuePool.is_bool(a) or !ValuePool.is_bool(b)) return .eval_failed;
    sp.* -= 1;
    self.stack[sp.* - 1] = @intFromBool(a == b);
    return .ok;
}

pub inline fn exec_val_other(
    self: *VmExec,
    comptime op: Op,
    rc: *const RunCtx,
    inst: Inst,
    st: *VmState,
) error{OutOfMemory}!StepStatus {
    const pool = rc.pool;
    const sp = &st.sp;
    switch (op) {
        .eqv => return self.exec_eqv_op(sp),
        .mul, .div_floor, .mod_op, .pow_op => return self.exec_arith_slow(op, pool, sp),
        .neg => {
            self.stack[sp.* - 1] = stdlib.negate(pool, self.stack[sp.* - 1]) catch |err| {
                return map_err(err);
            };
        },
        .subseteq => return self.exec_subseteq(pool, sp),
        .set_enum_subseteq => return self.exec_set_enum_subseteq(inst, pool, sp),
        .set_cup, .set_cap, .set_diff, .seq_cat, .fcn_single, .fcn_combine, .fcn_set => {
            return self.exec_binary_stdlib(op, inst.flags, rc, pool, sp);
        },
        .powerset, .big_union, .domain => return self.exec_unary_val(op, pool, sp),
        .except_step => return self.exec_except_step(inst, pool, st),
        .except_unwind => return self.exec_except_unwind(inst, pool, st),
        .mk_tuple, .mk_set, .mk_record, .mk_rec_set, .cross => {
            return self.exec_ctor_op(rc.model, inst, pool, sp);
        },

        .quant_init => return self.exec_quant_init(inst, pool, st),
        .quant_init_bitset => return self.exec_quant_init_bitset(rc, inst, st),
        .pair_quant_init => return self.exec_pair_quant_init(inst, pool, st),
        .quant_next => return self.exec_quant_next(inst, pool, rc.packed_ctx, st),
        .choose_init => return self.exec_choose_init(inst, pool, st),
        .choose_next => return self.exec_choose_next(inst, pool, rc.packed_ctx, st),
        .iter_push => return self.exec_iter_push(inst, pool, st),
        .iter_push_bitset => return self.exec_iter_push_bitset(rc, inst, st),
        .pair_iter_push => return self.exec_pair_iter_push(inst, pool, st),
        .iter_next => return self.exec_iter_next(inst, pool, rc.packed_ctx, st),
        .rec_fold_rev_reduce => return @import("general_ir_recfold_rt.zig").finish(
            self,
            rc,
            inst,
            st.sp,
            &st.bp,
        ),
        .build_begin,
        .build_push_filter,
        .build_push_val,
        .build_push_kv,
        .build_end,
        => return self.exec_build_op(inst, pool, st),
        .assert_true => return self.exec_assert_true(pool, sp),
        .check_in_set => {
            const s = self.stack[sp.* - 1];
            const v = self.stack[sp.* - 2];
            if (try_inline_contains(pool, s, v)) |has| {
                sp.* -= 2;
                return if (has) .ok else .fallback;
            }
            return self.exec_check_in_set(pool, sp);
        },
        .seq_iter_push => return self.exec_seq_iter_push(inst, pool, st),
        .select_idx_next => return self.exec_select_idx_next(inst, pool, st),
        .sort_begin => return self.exec_sort_begin(inst, pool, st),
        .sort_step => return self.exec_sort_step(inst, pool, st),
        else => unreachable,
    }
    return .ok;
}
