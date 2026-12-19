//! VmExec EXCEPT variable writes and loop starts.
const std = @import("std");
const assert = std.debug.assert;
const intern = @import("intern.zig");
const StrId = intern.StrId;
const value = @import("value.zig");
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const none = value.none;
const ir_types = @import("general_ir_types.zig");
const packed_row = @import("packed_row.zig");
const invalid_u16 = ir_types.invalid_u16;
const Inst = ir_types.Inst;
const general_ir = @import("general_ir.zig");
const LoopFrame = general_ir.LoopFrame;
const PackedExecCtx = general_ir.PackedExecCtx;
const RunOutcome = general_ir.RunOutcome;
const max_mask_vars = general_ir.max_mask_vars;
const max_vm_loops = general_ir.max_vm_loops;
const max_vm_stack = general_ir.max_vm_stack;
const ir_common = @import("general_ir_common.zig");
const max_vm_locals = ir_common.max_vm_locals;
const ir_vm = @import("general_ir_vm.zig");
const VmExec = ir_vm.VmExec;
const AdvanceStatus = VmExec.AdvanceStatus;
const PairLoopStart = VmExec.PairLoopStart;
const RunCtx = VmExec.RunCtx;
const StepStatus = VmExec.StepStatus;
const VmState = VmExec.VmState;
const map_err = VmExec.map_err;
const next_bitset_desc_bit = VmExec.next_bitset_desc_bit;

pub noinline fn exec_except_leaf_step(
    self: *VmExec,
    inst: Inst,
    pool: *ValuePool,
    st: *VmState,
) error{OutOfMemory}!StepStatus {
    assert(st.sp >= 2);
    assert(st.ep <= self.except_pos.len);
    return self.except_step_impl(true, inst, pool, st);
}

/// One EXCEPT path step over a function-like value on the stack. `leaf` selects the
/// packed-row leaf walk, which unwinds by `except_leaf_depth` and tracks it, instead
/// of the generic walk, which unwinds by `inst.c`.
pub inline fn except_step_impl(
    self: *VmExec,
    comptime leaf: bool,
    inst: Inst,
    pool: *ValuePool,
    st: *VmState,
) error{OutOfMemory}!StepStatus {
    assert(st.sp >= 2);
    assert(st.ep <= self.except_pos.len);
    const unwind: usize = if (leaf) self.except_leaf_depth else inst.c;
    const key = self.stack[st.sp - 1];
    const base = self.stack[st.sp - 2];
    if (pool.tag(base) == .lazy_fcn) return .fallback;
    if (!pool.is_fcn_like(base)) return .eval_failed;
    if (st.ep >= self.except_pos.len) return .fallback;
    const pos = pool.fcn_find_fast(base, key) orelse
        (pool.fcn_find(base, key) catch |err| return map_err(err)) orelse {
        st.sp -= (if (leaf) 2 else 1) + unwind;
        st.ep -= unwind;
        if (leaf) self.except_leaf_depth = 0;
        st.pc = st.base + inst.b;
        return .ok;
    };
    const child = pool.fcn_val_at(base, pos);
    self.except_pos[st.ep] = pos;
    st.ep += 1;
    st.sp -= 1;
    if (leaf) self.except_leaf_depth = @intCast(unwind + 1);
    if (inst.flags != 0) {
        self.locals[st.local_base + inst.a] = child;
    } else {
        if (st.sp >= max_vm_stack) return .fallback;
        self.stack[st.sp] = child;
        st.sp += 1;
    }
    return .ok;
}

pub inline fn pack_schema_child_into(
    schema: *const packed_row.PackedSchema,
    interner: packed_row.LeafInterner,
    pool: *ValuePool,
    child_node: u16,
    val: ValueId,
    dst: []packed_row.LeafId,
) packed_row.PackError!void {
    assert(schema.active);
    assert(child_node < schema.nodes.len);
    if (schema.nodes[child_node].kind == .leaf) {
        dst[0] = try interner.intern_leaf(pool, val);
    } else {
        try packed_row.pack_node(schema, interner, pool, child_node, val, dst);
    }
}

pub fn pack_record_fields_into(
    schema: *const packed_row.PackedSchema,
    interner: packed_row.LeafInterner,
    pool: *ValuePool,
    target_node: u16,
    fnames: []const StrId,
    vals: []const ValueId,
    dst: []packed_row.LeafId,
) packed_row.PackError!bool {
    assert(fnames.len == vals.len);
    assert(fnames.len >= 1);
    assert(fnames.len <= 16);
    assert(target_node < schema.nodes.len);
    const nd = schema.nodes[target_node];
    if (nd.kind != .fixed_record or nd.len != fnames.len) return false;
    var idxs: [16]u16 = undefined;
    var seen: u16 = 0;
    for (fnames, 0..) |fnm, k| {
        const d = schema.lookup_field(target_node, fnm) orelse return false;
        const bit = @as(u16, 1) << @intCast(d);
        if ((seen & bit) != 0) return false;
        seen |= bit;
        idxs[k] = d;
    }
    for (vals, 0..) |val, k| {
        const st_ch = schema.child_at(target_node, idxs[k]);
        try pack_schema_child_into(
            schema,
            interner,
            pool,
            st_ch.child_node,
            val,
            dst[st_ch.rel_slot..],
        );
    }
    return true;
}

pub noinline fn exec_except_var_write_compound(
    self: *VmExec,
    comptime is_rec: bool,
    rc: *const RunCtx,
    inst: Inst,
    st: *VmState,
) error{OutOfMemory}!StepStatus {
    const depth: u16 = inst.a;
    const n: usize = inst.c;
    assert(depth >= 1);
    assert(depth <= 16);
    assert(n >= 1);
    assert(n <= 16);
    assert(st.sp >= n);
    const base = st.sp - n;
    const vals = self.stack[base .. base + n];
    const fnames: []const StrId = if (is_rec) rc.model.field_names[inst.b..][0..n] else &.{};
    if (self.except_packed and self.except_leaf_depth == 0) {
        const pctx = rc.packed_ctx.?;
        const target_node = self.except_nodes[depth - 1];
        const target_slot = self.except_slots[depth - 1];
        if (target_node != invalid_u16) {
            const dst = self.except_dst(pctx)[target_slot..];
            if (is_rec) {
                const ok = pack_record_fields_into(
                    pctx.schema,
                    pctx.interner.?,
                    rc.pool,
                    target_node,
                    fnames,
                    vals,
                    dst,
                ) catch |err| return map_pack_err_to(StepStatus, pctx, self.except_var, err);
                if (ok) {
                    st.sp = base;
                    return .ok;
                }
            } else if (pctx.schema.nodes[target_node].kind == .fixed_tuple and
                pctx.schema.nodes[target_node].len == n)
            {
                const interner = pctx.interner.?;
                for (vals, 0..) |val, k| {
                    const st_ch = pctx.schema.child_at(target_node, @intCast(k));
                    pack_schema_child_into(
                        pctx.schema,
                        interner,
                        rc.pool,
                        st_ch.child_node,
                        val,
                        dst[st_ch.rel_slot..],
                    ) catch |err|
                        return map_pack_err_to(StepStatus, pctx, self.except_var, err);
                }
                st.sp = base;
                return .ok;
            }
        }
    }
    const v = (if (is_rec)
        rc.pool.mk_record(fnames, vals)
    else
        rc.pool.mk_tuple(vals)) catch |err| return map_err(err);
    self.stack[base] = v;
    st.sp = base + 1;
    return self.exec_except_var_write_val(rc, depth, st);
}

pub noinline fn exec_assign_nxt_rec(
    self: *VmExec,
    rc: *const RunCtx,
    inst: Inst,
    st: *VmState,
) error{OutOfMemory}!RunOutcome {
    const n: usize = inst.flags;
    const vi = inst.a;
    assert(n >= 1);
    assert(n <= 16);
    assert(st.sp >= n);
    const base = st.sp - n;
    const vals = self.stack[base .. base + n];
    const fnames = rc.model.field_names[inst.b..][0..n];
    if (rc.packed_ctx) |pctx| {
        const bit = @as(u64, 1) << @intCast(vi);
        if ((st.nxt_packed_mask & bit) == 0) {
            const root = pctx.schema.var_roots[vi];
            const start = pctx.schema.var_slot_start[vi];
            const packed_ok = pack_record_fields_into(
                pctx.schema,
                pctx.interner.?,
                rc.pool,
                root,
                fnames,
                vals,
                self.nxt_packed[start..],
            ) catch |err| return map_pack_err_to(RunOutcome, pctx, vi, err);
            if (packed_ok) {
                st.nxt_packed_mask |= bit;
                self.trail[st.n_assigned] = @intCast(vi);
                st.n_assigned += 1;
                st.sp = base;
                return .{ .val = value.true_id };
            }
        }
    }
    const rec = rc.pool.mk_record(fnames, vals) catch |err| {
        return if (err == error.OutOfMemory) error.OutOfMemory else .eval_failed;
    };
    st.sp = base;
    return self.assign_any(rc, vi, rec, st);
}

pub noinline fn check_var_dom_eq_packed(
    self: *const VmExec,
    rc: *const RunCtx,
    vi: u16,
    st: *const VmState,
) bool {
    assert(st.sp >= 1);
    assert(vi < max_mask_vars);
    const pctx = rc.packed_ctx orelse return false;
    const schema = pctx.schema;
    if (vi >= schema.n_vars) return false;
    const root = schema.var_roots[vi];
    const nd = schema.nodes[root];
    if (nd.kind != .fixed_fcn and nd.kind != .fixed_tuple) return false;
    const top = self.stack[st.sp - 1];
    const eo = rc.pool.get(top);
    if (eo.tag == .interval) {
        const hi = rc.pool.interval_hi(top);
        return (nd.dom_kind == .int_range or nd.dom_kind == .tuple_idx) and
            eo.i == nd.int_lo and hi - eo.i + 1 == nd.len;
    }
    if (eo.tag == .set_enum and eo.b == 0 and eo.n == nd.len) {
        for (rc.pool.set_kids_slice(top)) |el| {
            if (schema.lookup_key(root, rc.pool, el) == null) return false;
        }
        return true;
    }
    return false;
}

pub inline fn exec_except_var_write(
    self: *VmExec,
    rc: *const RunCtx,
    inst: Inst,
    st: *VmState,
) error{OutOfMemory}!StepStatus {
    assert(inst.op == .except_var_write);
    assert(st.sp >= 1);
    return switch (inst.flags) {
        1 => self.exec_except_var_write_compound(true, rc, inst, st),
        2 => self.exec_except_var_write_compound(false, rc, inst, st),
        else => self.exec_except_var_write_val(rc, inst.a, st),
    };
}

/// Writes the value on top of the stack at EXCEPT path depth `depth`.
pub fn exec_except_var_write_val(
    self: *VmExec,
    rc: *const RunCtx,
    depth: u16,
    st: *VmState,
) error{OutOfMemory}!StepStatus {
    assert(depth >= 1);
    assert(depth <= 16);
    assert(st.sp >= 1);
    const inst: Inst = .{ .op = .except_var_write, .a = depth };
    if (!self.except_packed) return self.exec_except_unwind(inst, rc.pool, st);
    const pctx = rc.packed_ctx.?;
    const interner = pctx.interner.?;
    const dst = self.except_dst(pctx);
    if (self.except_leaf_depth > 0) {
        const unw = try self.exec_except_unwind(
            .{ .op = .except_unwind, .a = self.except_leaf_depth },
            rc.pool,
            st,
        );
        if (unw != .ok) return unw;
        st.sp -= 1;
        const updated = self.stack[st.sp];
        self.except_leaf_depth = 0;
        dst[self.except_leaf_slot] = interner.intern_leaf(
            rc.pool,
            updated,
        ) catch |err| return map_pack_err_to(StepStatus, pctx, self.except_var, err);
        return .ok;
    }
    st.sp -= 1;
    const new_val = self.stack[st.sp];
    const target_node = self.except_nodes[inst.a - 1];
    const target_slot = self.except_slots[inst.a - 1];
    if (target_node == invalid_u16 or pctx.schema.nodes[target_node].kind == .leaf) {
        dst[target_slot] = interner.intern_leaf(
            rc.pool,
            new_val,
        ) catch |err| return map_pack_err_to(StepStatus, pctx, self.except_var, err);
        return .ok;
    }
    pctx.pack_slot(rc.pool, target_node, new_val, dst[target_slot..]) catch |err|
        return map_pack_err_to(StepStatus, pctx, self.except_var, err);
    return .ok;
}

pub fn exec_except_var_end(
    self: *VmExec,
    rc: *const RunCtx,
    vi: u16,
    st: *VmState,
) error{OutOfMemory}!RunOutcome {
    assert(vi < max_mask_vars);
    assert(st.n_assigned <= max_mask_vars);
    if (!self.except_packed) {
        st.sp -= 1;
        const val = self.stack[st.sp];
        return self.assign_any(rc, vi, val, st);
    }
    self.except_packed = false;
    const pctx = rc.packed_ctx.?;
    const bit = @as(u64, 1) << @intCast(vi);
    if (self.except_direct) {
        self.except_direct = false;
        st.nxt_packed_mask |= bit;
        self.trail[st.n_assigned] = @intCast(vi);
        st.n_assigned += 1;
        return .{ .val = none };
    }
    const start = pctx.schema.var_slot_start[vi];
    const cnt = pctx.schema.var_slot_count[vi];
    if ((st.nxt_packed_mask & bit) == 0) {
        @memcpy(self.nxt_packed[start..][0..cnt], self.except_buf[0..cnt]);
        st.nxt_packed_mask |= bit;
        self.trail[st.n_assigned] = @intCast(vi);
        st.n_assigned += 1;
        return .{ .val = none };
    }
    const same = std.mem.eql(
        packed_row.LeafId,
        self.except_buf[0..cnt],
        self.nxt_packed[start..][0..cnt],
    );
    return if (same) .{ .val = none } else .action_done;
}

/// Maps a packed-row error onto the interpreter outcome `R`, recording shape mismatches.
pub fn map_pack_err_to(
    R: type,
    pctx: *PackedExecCtx,
    vi: u16,
    err: packed_row.PackError,
) error{OutOfMemory}!R {
    assert(pctx.schema.active);
    assert(vi < pctx.schema.n_vars);
    return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.ShapeMismatch => blk: {
            pctx.shape_mismatch = true;
            pctx.mismatch_var_mask |= (@as(u64, 1) << @intCast(vi));
            break :blk .fallback;
        },
        error.LeafTableFull => blk: {
            pctx.shape_mismatch = true;
            break :blk .fallback;
        },
        error.EvalFailed => .eval_failed,
    };
}

pub inline fn push_intv_loop(
    self: *VmExec,
    pool: *ValuePool,
    val_slot: u16,
    arity: u8,
    is_forall: bool,
    lo: i64,
    hi: i64,
    lp: *usize,
) error{OutOfMemory}!PairLoopStart {
    assert(lp.* < max_vm_loops);
    if (hi < lo) return .empty;
    const first = pool.mk_int(lo) catch |err| {
        return if (try map_err(err) == .eval_failed) .eval_failed else .fallback;
    };
    if (self.bind_loop_val(pool, val_slot, arity, first) != .ok) return .eval_failed;
    self.loops[lp.*] = .{
        .is_intv = true,
        .is_forall = is_forall,
        .slot = val_slot,
        .arity = arity,
        .cur_i = lo,
        .hi_i = hi,
    };
    lp.* += 1;
    return .started;
}

pub inline fn push_idx_loop(
    self: *VmExec,
    pool: *ValuePool,
    val_slot: u16,
    arity: u8,
    is_forall: bool,
    first: ValueId,
    set_c: ValueId,
    len: u32,
    is_fcn_dom: bool,
    is_rec_dom: bool,
    lp: *usize,
) PairLoopStart {
    assert(lp.* < max_vm_loops);
    assert(len > 0);
    if (self.bind_loop_val(pool, val_slot, arity, first) != .ok) return .eval_failed;
    self.loops[lp.*] = .{
        .is_intv = false,
        .is_fcn_dom = is_fcn_dom,
        .is_rec_dom = is_rec_dom,
        .is_forall = is_forall,
        .slot = val_slot,
        .arity = arity,
        .set_c = set_c,
        .idx = 0,
        .len = len,
    };
    lp.* += 1;
    return .started;
}

pub fn start_domain_loop(
    self: *VmExec,
    pool: *ValuePool,
    obj: ValueId,
    val_slot: u16,
    arity: u8,
    is_forall: bool,
    lp: *usize,
) error{OutOfMemory}!PairLoopStart {
    assert(lp.* <= max_vm_loops);
    assert(obj != none);
    if (lp.* >= max_vm_loops) return .fallback;
    const eo = pool.get(obj);
    if (eo.tag == .lazy_fcn) return .fallback;
    if (eo.tag == .tuple) {
        return self.push_intv_loop(pool, val_slot, arity, is_forall, 1, @intCast(eo.n), lp);
    }
    if ((eo.tag == .fcn and eo.deep) or eo.tag == .record) {
        if (eo.n == 0) return .empty;
        const first = if (eo.tag == .fcn)
            pool.kid(obj, 0)
        else
            pool.mk_str(pool.kid(obj, 0)) catch |err| {
                return if (try map_err(err) == .eval_failed) .eval_failed else .fallback;
            };
        return self.push_idx_loop(
            pool,
            val_slot,
            arity,
            is_forall,
            first,
            obj,
            eo.n,
            eo.tag == .fcn,
            eo.tag == .record,
            lp,
        );
    }
    const dom = pool.domain(obj) catch |err| {
        return if (try map_err(err) == .eval_failed) .eval_failed else .fallback;
    };
    return self.start_loop(pool, dom, val_slot, arity, is_forall, lp);
}

pub fn start_loop(
    self: *VmExec,
    pool: *ValuePool,
    s: ValueId,
    val_slot: u16,
    arity: u8,
    is_forall: bool,
    lp: *usize,
) error{OutOfMemory}!PairLoopStart {
    assert(lp.* <= max_vm_loops);
    assert(s != none);
    if (!pool.is_set(s)) return .eval_failed;
    if (lp.* >= max_vm_loops) return .fallback;
    if (pool.tag(s) == .interval) {
        const lo = pool.get(s).i;
        return self.push_intv_loop(
            pool,
            val_slot,
            arity,
            is_forall,
            lo,
            pool.interval_hi(s),
            lp,
        );
    }
    if (!pool.enumerable(s)) return .fallback;
    const c = pool.elems(s) catch |err| {
        return if (try map_err(err) == .eval_failed) .eval_failed else .fallback;
    };
    const n = pool.elem_count(c);
    if (n == 0) return .empty;
    return self.push_idx_loop(
        pool,
        val_slot,
        arity,
        is_forall,
        pool.elem_at(c, 0),
        c,
        n,
        false,
        false,
        lp,
    );
}

pub noinline fn start_bitset_loop(
    self: *VmExec,
    pctx: *const PackedExecCtx,
    pool: *ValuePool,
    desc_idx: u16,
    val_slot: u16,
    arity: u8,
    is_forall: bool,
    lp: *usize,
) PairLoopStart {
    assert(lp.* <= max_vm_loops);
    assert(desc_idx < pctx.bitset_descs.len);
    if (lp.* >= max_vm_loops) return .fallback;
    const vi = pctx.bitset_descs[desc_idx].vi;
    const univ = pctx.schema.bitset_univ_of_var(vi).?;
    const first_b = next_bitset_desc_bit(pctx, desc_idx, 0) orelse return .empty;
    if (self.bind_loop_val(pool, val_slot, arity, univ.elems[first_b]) != .ok) {
        return .eval_failed;
    }
    self.loops[lp.*] = .{
        .is_intv = false,
        .is_bitset = true,
        .is_forall = is_forall,
        .slot = val_slot,
        .arity = arity,
        .set_c = desc_idx,
        .idx = first_b,
    };
    lp.* += 1;
    return .started;
}

pub inline fn bind_advance_val(
    self: *VmExec,
    pool: *ValuePool,
    lf: *const LoopFrame,
    v: ValueId,
) AdvanceStatus {
    assert(lf.slot < max_vm_locals);
    assert(v != none);
    if (lf.arity == 0) {
        self.locals[lf.slot] = v;
        return .more;
    }
    return if (self.bind_loop_val(pool, lf.slot, lf.arity, v) == .ok) .more else .eval_failed;
}

pub noinline fn advance_loop_bitset(
    self: *VmExec,
    pool: *ValuePool,
    pc: *const PackedExecCtx,
    lf: *LoopFrame,
) AdvanceStatus {
    const desc_idx: u16 = @intCast(lf.set_c);
    assert(desc_idx < pc.bitset_descs.len);
    assert(lf.slot < max_vm_locals);
    const vi = pc.bitset_descs[desc_idx].vi;
    const univ = pc.schema.bitset_univ_of_var(vi).?;
    const nb = next_bitset_desc_bit(pc, desc_idx, @intCast(lf.idx + 1)) orelse return .done;
    lf.idx = nb;
    return self.bind_advance_val(pool, lf, univ.elems[nb]);
}

pub fn advance_loop(
    self: *VmExec,
    pool: *ValuePool,
    pctx: ?*const PackedExecCtx,
    lf: *LoopFrame,
) error{OutOfMemory}!AdvanceStatus {
    assert(lf.slot < max_vm_locals);
    assert(pool.empty_set != none);
    if (lf.is_bitset) return self.advance_loop_bitset(pool, pctx.?, lf);
    if (lf.is_intv) {
        if (lf.cur_i >= lf.hi_i) return .done;
        lf.cur_i += 1;
        const v = pool.mk_int(lf.cur_i) catch |err| {
            _ = try map_err(err);
            return .eval_failed;
        };
        return self.bind_advance_val(pool, lf, v);
    }
    if (lf.is_seq) {
        if (lf.is_seq_rev) {
            if (lf.idx == 0) return .done;
            lf.idx -= 1;
        } else {
            lf.idx += 1;
            if (lf.idx >= lf.len) return .done;
        }
        self.locals[lf.slot] = if (pool.tag(lf.set_c) == .tuple)
            pool.fcn_val_at(lf.set_c, lf.idx)
        else
            pool.elem_at(lf.set_c, lf.idx);
        return .more;
    }
    lf.idx += 1;
    if (lf.idx >= lf.len) return .done;
    const v: ValueId = if (lf.is_fcn_dom)
        pool.kid(lf.set_c, lf.idx)
    else if (lf.is_rec_dom)
        pool.mk_str(pool.kid(lf.set_c, lf.idx)) catch |err| {
            _ = try map_err(err);
            return .eval_failed;
        }
    else blk: {
        const raw = pool.elem_at(lf.set_c, lf.idx);
        break :blk if (lf.is_pair) pool.kid(raw, 1) else raw;
    };
    return self.bind_advance_val(pool, lf, v);
}
