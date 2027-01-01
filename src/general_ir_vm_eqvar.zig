//! VmExec stack ops, current/next variable equality and packed reads.
const std = @import("std");
const assert = std.debug.assert;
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
const PackedExecCtx = general_ir.PackedExecCtx;
const eval_packed_type_slots = general_ir.eval_packed_type_slots;
const max_mask_vars = general_ir.max_mask_vars;
const max_vm_stack = general_ir.max_vm_stack;
const max_vm_thunks = general_ir.max_vm_thunks;
const ir_vm = @import("general_ir_vm.zig");
const VmExec = ir_vm.VmExec;
const Except1Target = VmExec.Except1Target;
const RunCtx = VmExec.RunCtx;
const StepStatus = VmExec.StepStatus;
const VmState = VmExec.VmState;
const map_err = VmExec.map_err;

pub inline fn exec_stack_op(
    self: *VmExec,
    comptime op: Op,
    rc: *const RunCtx,
    inst: Inst,
    st: *VmState,
) bool {
    const sp = &st.sp;
    switch (op) {
        .load_const => {
            if (sp.* >= max_vm_stack) return false;
            self.stack[sp.*] = rc.model.consts[inst.a];
            sp.* += 1;
        },
        .load_def_cache => {
            if (sp.* >= max_vm_stack) return false;
            const v = rc.def_cache.get(rc.model.def_keys[inst.a]) orelse return false;
            self.stack[sp.*] = v;
            sp.* += 1;
        },

        .load_local => {
            if (sp.* >= max_vm_stack) return false;
            self.stack[sp.*] = self.locals[st.local_base + inst.a];
            sp.* += 1;
        },
        .store_local => store_local_val(self, rc.pool, st, inst.a),
        .clear_locals => {
            if (inst.b > 0) @memset(self.locals[st.local_base + inst.a ..][0..inst.b], none);
        },
        .jmp_if_cached => {
            const v = self.locals[st.local_base + inst.a];
            if (v != none) {
                if (sp.* >= max_vm_stack) return false;
                self.stack[sp.*] = v;
                sp.* += 1;
                st.pc = st.base + inst.b;
            }
        },
        .load_or_call_thunk => {
            const v = self.locals[st.local_base + inst.a];
            if (v != none) {
                if (sp.* >= max_vm_stack) return false;
                self.stack[sp.*] = v;
                sp.* += 1;
            } else {
                if (st.tp >= max_vm_thunks) return false;
                self.thunk_ret[st.tp] = @intCast(st.pc);
                st.tp += 1;
                st.pc = st.base + inst.b;
            }
        },
        .ret_thunk => {
            assert(st.tp > 0);
            st.tp -= 1;
            st.pc = self.thunk_ret[st.tp];
        },
        .pop => sp.* -= 1,
        .dup => {
            if (sp.* >= max_vm_stack) return false;
            self.stack[sp.*] = self.stack[sp.* - 1];
            sp.* += 1;
        },
        else => unreachable,
    }
    return true;
}

/// Stores the top stack value into a local slot, tainting any enclosing quantifier scratch mark
/// if a lazily evaluated outer thunk writes a post-mark scratch value outside that loop.
inline fn store_local_val(self: *VmExec, pool: *const ValuePool, st: *VmState, local: u16) void {
    assert(st.sp > 0);
    st.sp -= 1;
    const v = self.stack[st.sp];
    const slot = st.local_base + local;
    self.locals[slot] = v;
    if (self.loop_mark_count == 0 or st.tp == 0 or !ValuePool.is_scratch(v)) return;
    const vslot = pool.local_slot(v);
    var k: usize = st.lp;
    while (k > 0) {
        k -= 1;
        if (self.loop_mark_active[k] and
            slot < self.loops[k].slot and
            vslot >= self.loop_marks[k].entries)
        {
            self.loop_mark_tainted[k] = true;
        }
    }
}

pub fn packed_slots_eql(
    pctx: *const PackedExecCtx,
    pool: *ValuePool,
    start: usize,
    cnt: usize,
    skip_rel: usize,
) error{OutOfMemory}!?bool {
    assert(pctx.nxt_slots != null);
    assert(start + cnt <= pctx.cur_slots.len);
    assert(pool.empty_set != none);
    const ns = pctx.nxt_slots.?;
    for (0..cnt) |k| {
        if (k == skip_rel) continue;
        const si = start + k;
        const a = pctx.cur_slots[si];
        const b = ns[si];
        if (a == b) continue;
        if (pctx.schema.slot_is_raw[si] or
            (pctx.leaves.is_shared_leaf(a) and pctx.leaves.is_shared_leaf(b)))
        {
            return false;
        }
        const va = pctx.leaf_val(a);
        const vb = pctx.leaf_val(b);
        const same = pool.value_eq(va, vb) catch |err|
            if (err == error.OutOfMemory) return error.OutOfMemory else return null;
        if (!same) return false;
    }
    return true;
}

pub fn exec_eq_cur_nxt_var(
    self: *VmExec,
    rc: *const RunCtx,
    vi: u16,
    st: *VmState,
) error{OutOfMemory}!StepStatus {
    assert(st.sp <= max_vm_stack);
    assert(rc.pool.empty_set != none);
    if (st.sp >= max_vm_stack) return .fallback;
    if (rc.packed_ctx) |pctx| {
        if (pctx.nxt_slots == null) return .fallback;
        const start: usize = pctx.schema.var_slot_start[vi];
        const cnt: usize = pctx.schema.var_slot_count[vi];
        const eq = (try packed_slots_eql(pctx, rc.pool, start, cnt, cnt)) orelse
            return .eval_failed;
        self.stack[st.sp] = @intFromBool(eq);
        st.sp += 1;
        return .ok;
    }
    const nr = rc.nxt orelse return .fallback;
    const eq = rc.pool.value_eq(rc.cur[vi], nr[vi]) catch |err| return map_err(err);
    self.stack[st.sp] = @intFromBool(eq);
    st.sp += 1;
    return .ok;
}

pub fn key_compatible_with_dom(
    schema: *const packed_row.PackedSchema,
    pool: *const ValuePool,
    nd: packed_row.ShapeNode,
    key_val: ValueId,
) bool {
    assert(key_val != none);
    assert(nd.len > 0);
    return switch (nd.dom_kind) {
        .int_range, .tuple_idx => ValuePool.is_small_int(key_val) or
            pool.tag(key_val) == .int_v,
        .rec_fields => pool.tag(key_val) == .str_v,
        .perm_keys => blk: {
            const k0 = schema.dom_keys[nd.key_start];
            break :blk pool.tag(key_val) == pool.tag(k0);
        },
    };
}

pub inline fn try_int_of(pool: *const ValuePool, v: ValueId) ?i64 {
    assert(v != none);
    assert(pool.empty_set != none);
    if (ValuePool.is_small_int(v)) return ValuePool.small_int_of(v);
    const ev = pool.get(v);
    return if (ev.tag == .int_v) ev.i else null;
}

pub fn eval_except1_fast(
    pool: *ValuePool,
    old_val: ValueId,
    rhs_val: ValueId,
    mode: u8,
) error{OutOfMemory}!Except1Target {
    assert(old_val != none);
    assert(rhs_val != none);
    assert(mode <= 2);
    if (mode == 0) return .{ .val = rhs_val };
    if (try_int_of(pool, old_val)) |oi| {
        if (try_int_of(pool, rhs_val)) |ri| {
            const sum_opt = if (mode == 1)
                std.math.add(i64, oi, ri) catch null
            else
                std.math.sub(i64, oi, ri) catch null;
            if (sum_opt) |v| {
                if (v >= value.tlc_int_min and v <= value.tlc_int_max) return .{ .int_v = v };
            }
        }
    }
    const fn_id: stdlib.Fn = if (mode == 1) .plus else .minus;
    const r = stdlib.arith(pool, fn_id, old_val, rhs_val) catch |err|
        if (err == error.OutOfMemory) return error.OutOfMemory else return .eval_failed;
    return .{ .val = r };
}

pub fn val_eq_except1_target(pool: *ValuePool, v: ValueId, tgt: Except1Target) value.Error!bool {
    assert(v != none);
    assert(tgt != .eval_failed);
    switch (tgt) {
        .int_v => |ti| {
            if (try_int_of(pool, v)) |vi| return vi == ti;
            const tv = try pool.mk_int(ti);
            return pool.value_eq(v, tv);
        },
        .val => |tv| {
            if (v == tv) return true;
            if (pool.try_cmp_scalar(v, tv)) |ord| return ord == .eq;
            return pool.value_eq(v, tv);
        },
        .eval_failed => unreachable,
    }
}

pub fn eval_except1_target(
    pool: *ValuePool,
    old_val: ValueId,
    rhs_val: ValueId,
    mode: u8,
) error{OutOfMemory}!?ValueId {
    assert(old_val != none);
    assert(rhs_val != none);
    assert(mode <= 2);
    return switch (try eval_except1_fast(pool, old_val, rhs_val, mode)) {
        .int_v => |iv| pool.mk_int(iv) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => null,
        },
        .val => |tv| tv,
        .eval_failed => null,
    };
}

pub fn exec_eq_nxt_var_except1(
    self: *VmExec,
    rc: *const RunCtx,
    vi: u16,
    mode: u8,
    st: *VmState,
) error{OutOfMemory}!StepStatus {
    assert(st.sp >= 2);
    assert(st.sp <= max_vm_stack);
    assert(mode <= 2);
    const rhs_val = self.stack[st.sp - 1];
    const key_val = self.stack[st.sp - 2];
    st.sp -= 2;
    if (rc.packed_ctx) |pctx| {
        if (pctx.nxt_slots) |ns| {
            const root_ni = pctx.schema.var_roots[vi];
            const nd = pctx.schema.nodes[root_ni];
            if ((nd.kind == .fixed_fcn or nd.kind == .fixed_tuple) and
                nd.slot_count == nd.len and
                key_compatible_with_dom(pctx.schema, rc.pool, nd, key_val))
            {
                const start: usize = pctx.schema.var_slot_start[vi];
                const cnt: usize = nd.slot_count;
                if (pctx.schema.lookup_key(root_ni, rc.pool, key_val)) |didx| {
                    const rel: usize = pctx.schema.child_at(root_ni, didx).rel_slot;
                    const old_val = pctx.leaf_val(pctx.cur_slots[start + rel]);
                    const tgt = try eval_except1_fast(rc.pool, old_val, rhs_val, mode);
                    if (tgt == .eval_failed) return .eval_failed;
                    const nxt_val = pctx.leaf_val(ns[start + rel]);
                    const match_at = val_eq_except1_target(rc.pool, nxt_val, tgt) catch |err|
                        return map_err(err);
                    const eq = if (!match_at)
                        false
                    else
                        (try packed_slots_eql(pctx, rc.pool, start, cnt, rel)) orelse
                            return .eval_failed;
                    self.stack[st.sp] = @intFromBool(eq);
                    st.sp += 1;
                    return .ok;
                }
                const eq = (try packed_slots_eql(pctx, rc.pool, start, cnt, cnt)) orelse
                    return .eval_failed;
                self.stack[st.sp] = @intFromBool(eq);
                st.sp += 1;
                return .ok;
            }
        }
    }
    return self.exec_eq_nxt_var_except1_slow(rc, vi, key_val, rhs_val, mode, st);
}

pub noinline fn exec_eq_nxt_var_except1_slow(
    self: *VmExec,
    rc: *const RunCtx,
    vi: u16,
    key_val: ValueId,
    rhs_val: ValueId,
    mode: u8,
    st: *VmState,
) error{OutOfMemory}!StepStatus {
    assert(st.sp < max_vm_stack);
    assert(mode <= 2);
    assert(rc.pool.empty_set != none);
    const cur_v: ValueId = if (rc.packed_ctx) |pctx| blk: {
        const r = try self.read_cur_var_packed(pctx, rc.pool, vi, st);
        if (r != .ok) return r;
        st.sp -= 1;
        break :blk self.stack[st.sp];
    } else rc.cur[vi];
    const nxt_v: ValueId = if (rc.packed_ctx) |pctx| blk: {
        const r = try self.read_nxt_var_packed(pctx, rc.pool, vi, st);
        if (r != .ok) return r;
        st.sp -= 1;
        break :blk self.stack[st.sp];
    } else (rc.nxt orelse return .fallback)[vi];
    const tag = rc.pool.tag(cur_v);
    if (tag != .tuple and tag != .record and tag != .fcn) return .fallback;
    const found = rc.pool.fcn_find(cur_v, key_val) catch |err| return map_err(err);
    const upd = if (found) |k| blk: {
        const old_val = rc.pool.fcn_val_at(cur_v, k);
        const tgt = (try eval_except1_target(rc.pool, old_val, rhs_val, mode)) orelse
            return .eval_failed;
        break :blk rc.pool.fcn_replace(cur_v, k, tgt) catch |err| return map_err(err);
    } else cur_v;
    const eq = rc.pool.value_eq(nxt_v, upd) catch |err| return map_err(err);
    self.stack[st.sp] = @intFromBool(eq);
    st.sp += 1;
    return .ok;
}

pub inline fn vals_eql_fast(pool: *ValuePool, a: ValueId, b: ValueId) error{OutOfMemory}!?bool {
    assert(a != none);
    assert(b != none);
    if (a == b) return true;
    if (pool.try_cmp_scalar(a, b)) |ord| return ord == .eq;
    return pool.value_eq(a, b) catch |err|
        if (err == error.OutOfMemory) return error.OutOfMemory else null;
}

pub fn eq_fcn_except1_inplace(
    pool: *ValuePool,
    lhs_val: ValueId,
    base_val: ValueId,
    k: u32,
    tgt: Except1Target,
) error{OutOfMemory}!?bool {
    assert(lhs_val != none);
    assert(base_val != none);
    assert(tgt != .eval_failed);
    const bt = pool.tag(base_val);
    if (pool.tag(lhs_val) != bt) return null;
    const bn = pool.get(base_val).n;
    if (pool.get(lhs_val).n != bn) return null;
    const bk = pool.kids_slice(base_val);
    const lk = pool.kids_slice(lhs_val);
    const v_off: usize = if (bt == .tuple) 0 else bn;
    if (bt == .record) {
        if (!std.mem.eql(ValueId, bk[0..bn], lk[0..bn])) return false;
    } else if (bt == .fcn) {
        for (0..bn) |j| {
            const same = (try vals_eql_fast(pool, bk[j], lk[j])) orelse return null;
            if (!same) return false;
        }
    }
    const match_k = val_eq_except1_target(pool, lk[v_off + k], tgt) catch |err|
        if (err == error.OutOfMemory) return error.OutOfMemory else return null;
    if (!match_k) return false;
    for (0..bn) |j| {
        if (j == k) continue;
        const same = (try vals_eql_fast(pool, bk[v_off + j], lk[v_off + j])) orelse return null;
        if (!same) return false;
    }
    return true;
}

pub fn exec_eq_fcn_except1(
    self: *VmExec,
    pool: *ValuePool,
    mode: u8,
    st: *VmState,
) error{OutOfMemory}!StepStatus {
    assert(st.sp >= 4);
    assert(st.sp <= max_vm_stack);
    assert(mode <= 2);
    const rhs_val = self.stack[st.sp - 1];
    const key_val = self.stack[st.sp - 2];
    const base_val = self.stack[st.sp - 3];
    const lhs_val = self.stack[st.sp - 4];
    st.sp -= 4;
    const bt = pool.tag(base_val);
    if (bt != .tuple and bt != .record and bt != .fcn) return .fallback;
    const found = pool.fcn_find_fast(base_val, key_val) orelse
        (pool.fcn_find(base_val, key_val) catch |err| return map_err(err));
    const eq = if (found) |k| blk: {
        const old_val = pool.fcn_val_at(base_val, k);
        const tgt = try eval_except1_fast(pool, old_val, rhs_val, mode);
        if (tgt == .eval_failed) return .eval_failed;
        if (try eq_fcn_except1_inplace(pool, lhs_val, base_val, k, tgt)) |fast| {
            break :blk fast;
        }
        const tv: ValueId = switch (tgt) {
            .int_v => |iv| pool.mk_int(iv) catch |err| return map_err(err),
            .val => |v| v,
            .eval_failed => unreachable,
        };
        const upd = pool.fcn_replace(base_val, k, tv) catch |err| return map_err(err);
        break :blk pool.value_eq(lhs_val, upd) catch |err| return map_err(err);
    } else pool.value_eq(lhs_val, base_val) catch |err| return map_err(err);
    self.stack[st.sp] = @intFromBool(eq);
    st.sp += 1;
    return .ok;
}

pub inline fn sync_mat_cur(
    self: *VmExec,
    pctx: *PackedExecCtx,
    pool: *const ValuePool,
) void {
    assert(pctx.schema.active);
    assert(pool.empty_set != none);
    const cur_ptr = @intFromPtr(pctx.cur_slots.ptr);
    const pctx_addr = @intFromPtr(pctx);
    const want_hi: u8 = 0x80 | (@as(u8, @intCast((@intFromPtr(self) >> 6) & 7)) << 4);
    const hit = (pctx.state_fp_len & 0xF0) == want_hi and
        pctx.state_fp_slots_ptr == cur_ptr and
        self.mat_cur_pctx == pctx_addr and
        self.mat_cur_ptr == cur_ptr and
        self.mat_cur_epoch == pool.scratch_epoch and
        self.mat_cur_pool == pool and
        self.mat_cur_leaves == pctx.leaves and
        self.mat_cur_wbuf == pctx.wbuf and
        self.mat_cur_schema == pctx.schema;
    if (hit) return;
    self.mat_cur_mask = 0;
    self.mat_cur_pctx = pctx_addr;
    self.mat_cur_ptr = cur_ptr;
    self.mat_cur_epoch = pool.scratch_epoch;
    self.mat_cur_pool = pool;
    self.mat_cur_leaves = pctx.leaves;
    self.mat_cur_wbuf = pctx.wbuf;
    self.mat_cur_schema = pctx.schema;
    if (pctx.state_fp_slots_ptr != cur_ptr) {
        pctx.state_fp_slots_ptr = cur_ptr;
        pctx.state_fp_len = want_hi;
    } else {
        pctx.state_fp_len = want_hi | (pctx.state_fp_len & 0x0F);
    }
}

pub fn read_cur_var_packed(
    self: *VmExec,
    pctx: *PackedExecCtx,
    pool: *ValuePool,
    vi: u16,
    st: *VmState,
) error{OutOfMemory}!StepStatus {
    assert(vi < pctx.schema.n_vars);
    assert(st.sp < max_vm_stack);
    const root = pctx.schema.var_roots[vi];
    const start = pctx.schema.var_slot_start[vi];
    if (pctx.schema.nodes[root].kind == .leaf) {
        self.stack[st.sp] = pctx.leaf_val(pctx.cur_slots[start]);
        st.sp += 1;
        return .ok;
    }
    const can_cache = st.primed_swap_depth == 0 and vi < 64;
    const bit: u64 = if (can_cache) (@as(u64, 1) << @intCast(vi)) else 0;
    if (can_cache) {
        self.sync_mat_cur(pctx, pool);
        if ((self.mat_cur_mask & bit) != 0) {
            self.stack[st.sp] = self.mat_cur[vi];
            st.sp += 1;
            return .ok;
        }
    }
    const v = pctx.mat_node(pool, root, pctx.cur_slots[start..]) catch |err|
        return map_err(err);
    if (can_cache) {
        self.mat_cur[vi] = v;
        self.mat_cur_mask |= bit;
    }
    self.stack[st.sp] = v;
    st.sp += 1;
    return .ok;
}

inline fn sync_mat_nxt_edge(
    self: *VmExec,
    pctx: *const PackedExecCtx,
    pool: *const ValuePool,
) void {
    assert(pctx.schema.active);
    assert(pool.empty_set != none);
    if (self.mat_nxt_edge_epoch == pool.scratch_epoch and
        self.mat_nxt_edge_pool == pool and
        self.mat_nxt_edge_leaves == pctx.leaves and
        self.mat_nxt_edge_wbuf == pctx.wbuf and
        self.mat_nxt_edge_schema == pctx.schema)
    {
        return;
    }
    self.mat_nxt_edge_mask = 0;
    self.mat_nxt_edge_epoch = pool.scratch_epoch;
    self.mat_nxt_edge_pool = pool;
    self.mat_nxt_edge_leaves = pctx.leaves;
    self.mat_nxt_edge_wbuf = pctx.wbuf;
    self.mat_nxt_edge_schema = pctx.schema;
}

pub fn read_nxt_var_packed(
    self: *VmExec,
    pctx: *const PackedExecCtx,
    pool: *ValuePool,
    vi: u16,
    st: *VmState,
) error{OutOfMemory}!StepStatus {
    assert(vi < pctx.schema.n_vars);
    assert(st.sp < max_vm_stack);
    const root = pctx.schema.var_roots[vi];
    const start: usize = pctx.schema.var_slot_start[vi];
    const cnt: usize = pctx.schema.var_slot_count[vi];
    const can_cache = st.primed_swap_depth == 0 and vi < 64 and
        pctx.schema.nodes[root].kind != .leaf;
    const bit: u64 = if (can_cache) (@as(u64, 1) << @intCast(vi)) else 0;
    if (pctx.nxt_slots) |ns| {
        if (can_cache) {
            sync_mat_nxt_edge(self, pctx, pool);
            if ((self.mat_nxt_edge_mask & bit) != 0 and
                start + cnt <= self.mat_nxt_snap.len and
                std.mem.eql(
                    packed_row.LeafId,
                    ns[start..][0..cnt],
                    self.mat_nxt_snap[start..][0..cnt],
                ))
            {
                st.mat_nxt_mask |= bit;
                self.stack[st.sp] = self.mat_nxt[vi];
                st.sp += 1;
                return .ok;
            }
        }
        const v = pctx.mat_node(pool, root, ns[start..]) catch |err| return map_err(err);
        if (can_cache and start + cnt <= self.mat_nxt_snap.len) {
            @memcpy(self.mat_nxt_snap[start..][0..cnt], ns[start..][0..cnt]);
            self.mat_nxt[vi] = v;
            self.mat_nxt_edge_mask |= bit;
            st.mat_nxt_mask |= bit;
        }
        self.stack[st.sp] = v;
        st.sp += 1;
        return .ok;
    }
    if (vi >= 64 or (st.nxt_packed_mask & (@as(u64, 1) << @intCast(vi))) == 0) return .fallback;
    if (can_cache and (st.mat_nxt_mask & bit) != 0) {
        self.stack[st.sp] = self.mat_nxt[vi];
        st.sp += 1;
        return .ok;
    }
    const slots = self.nxt_packed[0..pctx.schema.total_slots];
    const v = pctx.mat_node(pool, root, slots[start..]) catch |err| return map_err(err);
    if (can_cache) {
        self.mat_nxt[vi] = v;
        st.mat_nxt_mask |= bit;
    }
    self.stack[st.sp] = v;
    st.sp += 1;
    return .ok;
}

pub inline fn slots_for_var(
    self: *const VmExec,
    pctx: *const PackedExecCtx,
    vi: u16,
    is_nxt: bool,
    st: *const VmState,
) ?[]const packed_row.LeafId {
    assert(vi < pctx.schema.n_vars);
    assert(pctx.cur_slots.len == pctx.schema.total_slots);
    if (!is_nxt) return pctx.cur_slots;
    if (pctx.nxt_slots) |ns| return ns;
    if ((st.nxt_packed_mask & (@as(u64, 1) << @intCast(vi))) == 0) return null;
    return self.nxt_packed[0..pctx.schema.total_slots];
}

pub inline fn unpacked_var_val(
    self: *const VmExec,
    rc: *const RunCtx,
    vi: u16,
    is_nxt: bool,
) ?ValueId {
    assert(vi < rc.cur.len);
    assert(rc.cur.len <= max_mask_vars);
    assert(rc.nxt == null or rc.nxt.?.len == rc.cur.len);
    if (!is_nxt) return rc.cur[vi];
    const v = if (rc.nxt) |nr| nr[vi] else self.nxt_buf[vi];
    return if (v == none) null else v;
}

pub noinline fn exec_load_cur_var_idx2_field(
    self: *VmExec,
    rc: *const RunCtx,
    inst: Inst,
    st: *VmState,
) error{OutOfMemory}!StepStatus {
    assert(st.sp >= 2);
    assert(inst.b < rc.model.field_names.len);
    const k2 = self.stack[st.sp - 1];
    const k1 = self.stack[st.sp - 2];
    const fld = rc.model.field_names[inst.b];
    const is_nxt = inst.flags != 0;
    st.sp -= 1;
    const fv: ValueId = if (rc.packed_ctx) |pctx| blk: {
        const slots = self.slots_for_var(pctx, inst.a, is_nxt, st) orelse return .fallback;
        if (pctx.schema.resolve_idx2_field_leaf_slot(rc.pool, inst.a, k1, k2, fld)) |slot| {
            self.stack[st.sp - 1] = pctx.leaf_val(slots[slot]);
            return .ok;
        }
        const r = if (is_nxt)
            try self.read_nxt_var_packed(pctx, rc.pool, inst.a, st)
        else
            try self.read_cur_var_packed(pctx, rc.pool, inst.a, st);
        if (r != .ok) return r;
        st.sp -= 1;
        break :blk self.stack[st.sp];
    } else self.unpacked_var_val(rc, inst.a, is_nxt) orelse return .fallback;
    const m1 = rc.pool.fcn_apply(fv, k1) catch |err| return map_err(err);
    const m2 = rc.pool.fcn_apply(m1, k2) catch |err| return map_err(err);
    self.stack[st.sp - 1] = rc.pool.record_field_fast(m2, fld) orelse
        (rc.pool.fcn_apply(
            m2,
            rc.pool.mk_str(fld) catch |err| return map_err(err),
        ) catch |err| return map_err(err));
    return .ok;
}

pub noinline fn exec_check_cur_fcn(rc: *const RunCtx, vi: u16) StepStatus {
    assert(vi < max_mask_vars);
    assert(rc.pool.empty_set != none);
    if (rc.packed_ctx) |pctx| {
        const nd = pctx.schema.nodes[pctx.schema.var_roots[vi]];
        if (nd.kind == .fixed_fcn or nd.kind == .fixed_tuple or nd.kind == .fixed_record) {
            return .ok;
        }
        if (nd.kind == .bitset_set) return .fallback;
        const v = pctx.leaf_val(pctx.cur_slots[pctx.schema.var_slot_start[vi]]);
        return if (rc.pool.is_fcn_like(v)) .ok else .fallback;
    }
    return if (rc.pool.is_fcn_like(rc.cur[vi])) .ok else .fallback;
}

pub inline fn exec_bit_test_slot(
    self: *VmExec,
    rc: *const RunCtx,
    inst: Inst,
    st: *VmState,
) StepStatus {
    const pctx = rc.packed_ctx.?;
    assert(inst.a < pctx.schema.total_slots);
    assert(st.sp <= max_vm_stack);
    if (st.sp >= max_vm_stack) return .fallback;
    const hit = inst.b != invalid_u16 and
        (pctx.cur_slots[inst.a] & (@as(packed_row.LeafId, 1) << @intCast(inst.b))) != 0;
    self.stack[st.sp] = rc.pool.mk_bool(hit != (inst.flags != 0));
    st.sp += 1;
    return .ok;
}

pub inline fn exec_eq_cur_bitset_const(
    self: *VmExec,
    rc: *const RunCtx,
    inst: Inst,
    st: *VmState,
) StepStatus {
    const pctx = rc.packed_ctx.?;
    assert(inst.a < pctx.schema.n_vars);
    assert(st.sp <= max_vm_stack);
    if (st.sp >= max_vm_stack) return .fallback;
    var eq = false;
    if (inst.b != invalid_u16) {
        const start: usize = pctx.schema.var_slot_start[inst.a];
        const cnt: usize = pctx.schema.var_slot_count[inst.a];
        var diff: packed_row.LeafId = 0;
        for (0..cnt) |w| {
            diff |= pctx.cur_slots[start + w] ^ pctx.bitset_masks[inst.b + w];
        }
        eq = diff == 0;
    }
    self.stack[st.sp] = rc.pool.mk_bool(eq != (inst.flags != 0));
    st.sp += 1;
    return .ok;
}

pub noinline fn exec_in_cur_bitset(
    self: *VmExec,
    rc: *const RunCtx,
    inst: Inst,
    st: *VmState,
) error{OutOfMemory}!StepStatus {
    const pctx = rc.packed_ctx.?;
    assert(st.sp > 0);
    assert(inst.a < pctx.schema.n_vars);
    const is_nxt = (inst.flags & 2) != 0;
    const want_not = (inst.flags & 1) != 0;
    const base_slots = if (!is_nxt) pctx.cur_slots else if (pctx.nxt_slots) |ns| ns else blk: {
        if (inst.a >= 64) return .fallback;
        const bit: u64 = @as(u64, 1) << @intCast(inst.a);
        if ((st.nxt_packed_mask & bit) == 0) return .fallback;
        break :blk self.nxt_packed[0..pctx.schema.total_slots];
    };
    const elem = self.stack[st.sp - 1];
    const univ = pctx.schema.bitset_univ_of_var(inst.a).?;
    const b_opt = univ.lookup(rc.pool, elem) catch |err| return map_err(err);
    const hit = if (b_opt) |b| blk: {
        const start = pctx.schema.var_slot_start[inst.a];
        const cnt = pctx.schema.var_slot_count[inst.a];
        break :blk packed_row.BitsetUniv.test_bit(base_slots[start..][0..cnt], b);
    } else false;
    self.stack[st.sp - 1] = rc.pool.mk_bool(hit != want_not);
    return .ok;
}

pub noinline fn run_packed_type_check(
    self: *VmExec,
    comptime pop_key: bool,
    rc: *const RunCtx,
    inst: Inst,
    st: *VmState,
) error{OutOfMemory}!StepStatus {
    const pctx = rc.packed_ctx.?;
    const pc = pctx.pcode orelse return .fallback;
    assert(inst.a < pc.type_checks.len);
    const tc = pc.type_checks[inst.a];
    const base: u16 = if (pop_key) blk: {
        assert(st.sp >= 1);
        const root = pctx.schema.var_roots[tc.var_idx];
        const ki = pctx.schema.lookup_key(root, rc.pool, self.stack[st.sp - 1]) orelse
            return .eval_failed;
        break :blk pctx.schema.var_slot_start[tc.var_idx] + ki * tc.child_stride;
    } else blk: {
        assert(st.sp <= max_vm_stack);
        if (st.sp >= max_vm_stack) return .fallback;
        break :blk pctx.schema.var_slot_start[tc.var_idx];
    };
    const slots = pc.type_slots[tc.slot_start..][0..tc.slot_len];
    const out = try eval_packed_type_slots(pctx, rc.pool, base, slots, null);
    const want: bool = switch (out) {
        .hold => inst.flags == 0,
        .violated => inst.flags != 0,
        .fallback => return .fallback,
        .eval_failed => return .eval_failed,
    };
    if (pop_key) {
        self.stack[st.sp - 1] = rc.pool.mk_bool(want);
    } else {
        self.stack[st.sp] = rc.pool.mk_bool(want);
        st.sp += 1;
    }
    return .ok;
}
