//! VmExec choice iteration, powerset choice and next-state assignment.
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
const PowersetFilter = ir_types.PowersetFilter;
const general_ir = @import("general_ir.zig");
const ChoicePoint = general_ir.ChoicePoint;
const PackedExecCtx = general_ir.PackedExecCtx;
const RunOutcome = general_ir.RunOutcome;
const max_mask_vars = general_ir.max_mask_vars;
const max_vm_stack = general_ir.max_vm_stack;
const ir_common = @import("general_ir_common.zig");
const max_vm_cps = ir_common.max_vm_cps;
const ir_vm = @import("general_ir_vm.zig");
const VmExec = ir_vm.VmExec;
const domain_loop_flag = ir_vm.domain_loop_flag;
const JitStatus = VmExec.JitStatus;
const RunCtx = VmExec.RunCtx;
const StepStatus = VmExec.StepStatus;
const VmState = VmExec.VmState;
const choice_point_at = VmExec.choice_point_at;
const map_err = VmExec.map_err;
const map_pack_err_to = VmExec.map_pack_err_to;
const set_contains_vm = VmExec.set_contains_vm;

pub noinline fn exec_choice_iter_init(
    self: *VmExec,
    rc: *const RunCtx,
    inst: Inst,
    span: NodeId,
    st: *VmState,
) error{OutOfMemory}!?RunOutcome {
    assert(st.sp > 0);
    assert(span != invalid);
    st.sp -= 1;
    const s = self.stack[st.sp];
    const arity: u8 = inst.flags & ~domain_loop_flag;
    if ((inst.flags & domain_loop_flag) != 0) {
        return self.exec_choice_domain_init(rc, inst.a, arity, s, span, st);
    }
    return self.exec_choice_set_init(rc, inst.a, arity, s, span, st);
}

pub fn build_subset_from_mask(pool: *ValuePool, set_c: ValueId, mask: u64) value.Error!ValueId {
    assert(set_c != none);
    assert(pool.consistent());
    if (mask == 0) return pool.empty_set;
    const buf = pool.mat_vals[0..64];
    var k: usize = 0;
    var m = mask;
    while (m != 0) {
        const bit: u32 = @intCast(@ctz(m));
        m &= m - 1;
        buf[k] = pool.elem_at(set_c, bit);
        k += 1;
    }
    return pool.mk_set_sorted(.scratch, buf[0..k]);
}

pub fn next_ps_mask(start: u64, limit: u64, pf: ?*const PowersetFilter, ebits: []const u16) ?u64 {
    assert(start <= limit);
    assert(pf == null or ebits.len <= 16);
    if (pf == null) return if (start < limit) start else null;
    const f = pf.?;
    var m = start;
    while (m < limit) : (m += 1) {
        var umask: u16 = 0;
        var rem = m;
        var ok = true;
        while (rem != 0) {
            const bit: usize = @intCast(@ctz(rem));
            rem &= rem - 1;
            const eb = ebits[bit];
            if (eb == invalid_u16) {
                ok = false;
                break;
            }
            umask |= eb;
        }
        if (ok and f.accepts(umask)) return m;
    }
    return null;
}

pub fn proj_powerset_elem(
    pool: *ValuePool,
    pf: *const PowersetFilter,
    elem: ValueId,
) error{OutOfMemory}!?u16 {
    assert(elem != none);
    assert(pf.univ_len <= 12);
    const projected: ValueId = switch (pf.proj) {
        .none => elem,
        .tuple_idx => blk: {
            const e = pool.get(elem);
            if (e.tag != .tuple or pf.tuple_idx == 0 or pf.tuple_idx > e.n) return null;
            break :blk pool.kid(elem, pf.tuple_idx - 1);
        },
        .rec_field => blk: {
            const e = pool.get(elem);
            if (e.tag != .record) return null;
            const ks = pool.kids_slice(elem);
            var i: usize = 0;
            while (i < e.n) : (i += 1) {
                if (ks[i] == pf.field_name) break :blk ks[e.n + i];
            }
            return null;
        },
    };
    for (pf.univ_elems[0..pf.univ_len], 0..) |u, idx| {
        if (u == projected) return @as(u16, 1) << @intCast(idx);
        const eq = pool.value_eq(u, projected) catch |err| {
            return ir_common.null_unless_oom(u16, err);
        };
        if (eq) return @as(u16, 1) << @intCast(idx);
    }
    return invalid_u16;
}

fn emitted_count(rc: *const RunCtx) usize {
    assert(rc.pool.empty_set != none);
    return if (rc.acts) |a| a.items.len else 0;
}

/// Pops active powerset scratch marks at cp slots `>= from`, strict LIFO (highest slot first).
fn pop_ps_marks_from(self: *VmExec, pool: *ValuePool, from: usize) void {
    assert(from <= max_vm_cps);
    assert(pool.empty_set != none);
    var i: usize = max_vm_cps;
    while (i > from) {
        i -= 1;
        if (self.ps_mark_active[i]) {
            pool.pop_scratch_mark(self.ps_marks[i]);
            self.ps_mark_active[i] = false;
        }
    }
}

/// Pops every active powerset scratch mark in strict LIFO order.
pub fn pop_all_ps_marks(self: *VmExec, pool: *ValuePool) void {
    assert(max_vm_cps > 0);
    pop_ps_marks_from(self, pool, 0);
}

pub fn backtrack_powerset_step(
    self: *VmExec,
    rc: *const RunCtx,
    c: *ChoicePoint,
    st: *VmState,
    span: NodeId,
) error{OutOfMemory}!?ValueId {
    assert(c.kind == .iter_powerset);
    assert(st.cp > 0);
    const ci = st.cp - 1;
    const mask: u64 = @intCast(c.cur_i);
    const limit: u64 = @intCast(c.hi_i);
    if (self.ps_mark_active[ci]) {
        const cur_emitted = emitted_count(rc);
        if (cur_emitted == self.ps_emitted[ci]) {
            rc.pool.rewind_scratch(self.ps_marks[ci]);
            st.call0_mask = 0;
            st.call0_primed_mask = 0;
            self.mat_cur_mask = 0;
            self.mat_nxt_edge_mask = 0;
            st.mat_nxt_mask = 0;
        } else {
            rc.pool.advance_scratch_mark(&self.ps_marks[ci]);
            self.ps_emitted[ci] = cur_emitted;
        }
    }
    const v = build_subset_from_mask(rc.pool, c.set_c, mask) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => {
            self.err_node = span;
            return null;
        },
    };
    const pf: ?*const PowersetFilter = if (c.idx != invalid_u16)
        &rc.model.ps_filters[c.idx]
    else
        null;
    const cursor = &self.ps_cursors[ci];
    const next = if (pf != null and pf.?.interval.len != 0)
        cursor.bounds.next(mask)
    else
        next_ps_mask(mask + 1, limit, pf, &cursor.elem_bits);
    if (next) |nxt| {
        c.cur_i = @intCast(nxt);
    } else {
        if (self.ps_mark_active[ci]) {
            rc.pool.pop_scratch_mark(self.ps_marks[ci]);
            self.ps_mark_active[ci] = false;
        }
        st.cp -= 1;
    }
    return v;
}

pub noinline fn exec_choice_powerset_init(
    self: *VmExec,
    rc: *const RunCtx,
    inst: Inst,
    span: NodeId,
    st: *VmState,
) error{OutOfMemory}!?RunOutcome {
    assert(st.sp > 0);
    assert(span != invalid);
    assert(inst.b == invalid_u16 or inst.b < rc.model.ps_filters.len);
    st.sp -= 1;
    const base = self.stack[st.sp];
    const pool = rc.pool;
    if (!pool.is_set(base)) {
        self.err_node = span;
        return .eval_failed;
    }
    if (!pool.enumerable(base)) return .fallback;
    const c = pool.elems(base) catch |err| return try self.lift(err, span);
    const n = pool.elem_count(c);
    const pf = if (inst.b != invalid_u16) &rc.model.ps_filters[inst.b] else null;
    const planned = pf != null and pf.?.interval.len != 0;
    if (n > 20 or (!planned and pf != null and n > 16)) return .fallback;
    if (st.cp >= max_vm_cps) return .fallback;
    // Marks at slots >= st.cp belong to choice points already pruned (e.g. emit-time pops).
    pop_ps_marks_from(self, pool, st.cp);
    var ebits: [16]u16 = @splat(invalid_u16);
    var bounds: @import("general_ir_subset_interval.zig").Bounds = undefined;
    if (planned) {
        bounds = try pf.?.interval.resolve(self, rc, st, c);
    } else if (pf) |f| {
        var i: u32 = 0;
        while (i < n) : (i += 1) {
            ebits[i] = (try proj_powerset_elem(pool, f, pool.elem_at(c, i))) orelse
                return .fallback;
        }
    }
    const limit: u64 = @as(u64, 1) << @intCast(n);
    const start = if (planned) bounds.first() else next_ps_mask(0, limit, pf, &ebits);
    const first = start orelse return self.backtrack(rc, span, st);
    const v = build_subset_from_mask(pool, c, first) catch |err| {
        return try self.lift(err, span);
    };
    const bs = self.bind_loop_val(pool, inst.a, inst.flags, v);
    if (bs != .ok) return self.fail_outcome(bs, span);
    const next = if (planned) bounds.next(first) else next_ps_mask(first + 1, limit, pf, &ebits);
    if (next) |nxt| {
        self.ps_cursors[st.cp] = if (planned)
            .{ .bounds = bounds }
        else
            .{ .elem_bits = ebits };
        if (n >= 8 and pool.shared_perm == null and rc.enabled_vars == null and
            !rc.enabled_plain)
        {
            self.ps_marks[st.cp] = pool.push_scratch_mark();
            self.ps_emitted[st.cp] = emitted_count(rc);
            self.ps_mark_active[st.cp] = true;
        }
        var cp = choice_point_at(st, .iter_powerset, inst.a, inst.flags);
        cp.set_c = c;
        cp.idx = inst.b;
        cp.len = n;
        cp.cur_i = @intCast(nxt);
        cp.hi_i = @intCast(limit);
        self.cps[st.cp] = cp;
        st.cp += 1;
    }
    return null;
}

pub noinline fn exec_assign_nxt_in(
    self: *VmExec,
    rc: *const RunCtx,
    inst: Inst,
    span: NodeId,
    st: *VmState,
) error{OutOfMemory}!?RunOutcome {
    assert(st.sp > 0);
    assert(inst.a < max_mask_vars);
    st.sp -= 1;
    const pool = rc.pool;
    var s = self.stack[st.sp];
    if (!pool.is_set(s)) {
        self.err_node = span;
        return .eval_failed;
    }
    if (inst.flags != 0) {
        s = pool.mk_subset(s) catch |err| return try self.lift(err, span);
    }
    const already = if (rc.packed_ctx != null)
        (st.nxt_packed_mask & (@as(u64, 1) << @intCast(inst.a))) != 0
    else
        self.nxt_buf[inst.a] != none;
    if (already) {
        const prev = if (rc.packed_ctx) |pctx| blk: {
            const root = pctx.schema.var_roots[inst.a];
            const start = pctx.schema.var_slot_start[inst.a];
            break :blk pctx.mat_node(pool, root, self.nxt_packed[start..]) catch |err|
                return try self.lift(err, span);
        } else self.nxt_buf[inst.a];
        return switch (try set_contains_vm(pool, s, prev)) {
            .yes => |yes| if (yes) null else self.backtrack(rc, span, st),
            .fallback => .fallback,
            .eval_failed => self.fail_outcome(.eval_failed, span),
        };
    }
    return self.exec_assign_nxt_in_fresh(rc, inst.a, s, span, st);
}

pub fn assign_fresh_first(
    self: *VmExec,
    rc: *const RunCtx,
    var_idx: u16,
    first: ValueId,
    span: NodeId,
    st: *VmState,
) error{OutOfMemory}!?RunOutcome {
    assert(var_idx < max_mask_vars);
    assert(first != none);
    if (rc.packed_ctx) |pctx| {
        const ar = try self.exec_assign_nxt_packed(rc.pool, pctx, var_idx, first, st);
        if (ar != .val) return if (ar == .eval_failed)
            self.fail_outcome(.eval_failed, span)
        else
            ar;
        return null;
    }
    self.nxt_buf[var_idx] = first;
    self.trail[st.n_assigned] = @intCast(var_idx);
    st.n_assigned += 1;
    return null;
}

pub fn exec_assign_nxt_in_fresh(
    self: *VmExec,
    rc: *const RunCtx,
    var_idx: u16,
    s: ValueId,
    span: NodeId,
    st: *VmState,
) error{OutOfMemory}!?RunOutcome {
    assert(self.nxt_buf[var_idx] == none);
    assert(span != invalid);
    return self.start_intv_or_set_cp(true, rc, var_idx, 0, s, span, st);
}

pub inline fn to_jit_status(res: error{OutOfMemory}!StepStatus) JitStatus {
    const st = res catch return .oom;
    assert(@backingInt(st) <= 2);
    return @fromBackingInt(@intCast(@backingInt(st)));
}

pub inline fn from_jit_status(st: JitStatus) error{OutOfMemory}!StepStatus {
    assert(@backingInt(st) <= 3);
    return switch (st) {
        .ok => .ok,
        .fallback => .fallback,
        .eval_failed => .eval_failed,
        .oom => error.OutOfMemory,
    };
}

pub inline fn exec_bool_op(
    self: *VmExec,
    comptime op: Op,
    inst: Inst,
    pool: *ValuePool,
    base: usize,
    pc: *usize,
    sp: *usize,
) bool {
    assert(sp.* > 0);
    _ = pool;
    const v = self.stack[sp.* - 1];
    if (!ValuePool.is_bool(v)) return false;
    const b = v == value.true_id;
    switch (op) {
        .not_op => self.stack[sp.* - 1] = v ^ 1,
        .to_bool => {},
        .jmp_false => {
            sp.* -= 1;
            if (!b) pc.* = base + inst.a;
        },
        .jmp_true => {
            sp.* -= 1;
            if (b) pc.* = base + inst.a;
        },
        .jmp_false_keep => {
            if (!b) {
                pc.* = base + inst.a;
            } else sp.* -= 1;
        },
        .jmp_true_keep => {
            if (b) {
                pc.* = base + inst.a;
            } else sp.* -= 1;
        },
        .imp_check => {
            sp.* -= 1;
            if (!b) {
                self.stack[sp.*] = value.true_id;
                sp.* += 1;
                pc.* = base + inst.a;
            }
        },
        else => unreachable,
    }
    return true;
}

/// Assigns `val` to next-state var `vi` on the packed or plain path.
pub inline fn assign_any(
    self: *VmExec,
    rc: *const RunCtx,
    vi: u16,
    val: ValueId,
    st: *VmState,
) error{OutOfMemory}!RunOutcome {
    assert(vi < max_mask_vars);
    assert(val != none);
    if (rc.packed_ctx) |pctx| return self.exec_assign_nxt_packed(rc.pool, pctx, vi, val, st);
    return self.exec_assign_nxt(rc.pool, vi, val, &st.n_assigned);
}

/// Maps an assignment result to the run loop's outcome; `null` means keep going.
pub inline fn assign_tail(
    self: *VmExec,
    rc: *const RunCtx,
    res: RunOutcome,
    span: NodeId,
    st: *VmState,
) error{OutOfMemory}!?RunOutcome {
    assert(res != .bool_v);
    assert(st.sp <= self.stack.len);
    if (res == .fallback) return .fallback;
    if (res == .eval_failed) return self.fail_outcome(.eval_failed, span);
    if (res == .action_done) return self.backtrack(rc, span, st);
    return null;
}

pub inline fn exec_assign_nxt(
    self: *VmExec,
    pool: *ValuePool,
    var_idx: u16,
    val: ValueId,
    n_assigned: *u32,
) error{OutOfMemory}!RunOutcome {
    assert(var_idx < max_mask_vars);
    assert(val != none);
    const prev = self.nxt_buf[var_idx];
    if (prev == none) {
        self.nxt_buf[var_idx] = val;
        self.trail[n_assigned.*] = @intCast(var_idx);
        n_assigned.* += 1;
        return .{ .val = val };
    }
    if (prev == val) return .{ .val = val };
    return self.exec_assign_nxt_eq(pool, prev, val);
}

pub noinline fn exec_assign_nxt_eq(
    self: *VmExec,
    pool: *ValuePool,
    prev: ValueId,
    val: ValueId,
) error{OutOfMemory}!RunOutcome {
    _ = self;
    assert(prev != none);
    assert(val != none);
    assert(prev != val);
    const eq = pool.value_eq(prev, val) catch |err|
        if (err == error.OutOfMemory) return error.OutOfMemory else return .eval_failed;
    return if (eq) .{ .val = val } else .action_done;
}

pub fn exec_assign_nxt_packed(
    self: *VmExec,
    pool: *ValuePool,
    pctx: *PackedExecCtx,
    vi: u16,
    val: ValueId,
    st: *VmState,
) error{OutOfMemory}!RunOutcome {
    assert(vi < pctx.schema.n_vars);
    assert(val != none);
    const schema = pctx.schema;
    const root = schema.var_roots[vi];
    const start = schema.var_slot_start[vi];
    const cnt = schema.var_slot_count[vi];
    const bit = @as(u64, 1) << @intCast(vi);
    if ((st.nxt_packed_mask & bit) == 0) {
        pctx.pack_slot(pool, root, val, self.nxt_packed[start..][0..cnt]) catch |err|
            return map_pack_err_to(RunOutcome, pctx, vi, err);
        st.nxt_packed_mask |= bit;
        self.trail[st.n_assigned] = @intCast(vi);
        st.n_assigned += 1;
        return .{ .val = val };
    }
    return self.check_assign_nxt_packed_dup(pctx, pool, vi, root, start, cnt, val);
}

pub noinline fn check_assign_nxt_packed_dup(
    self: *VmExec,
    pctx: *PackedExecCtx,
    pool: *ValuePool,
    vi: u16,
    root: u16,
    start: u16,
    cnt: u16,
    val: ValueId,
) error{OutOfMemory}!RunOutcome {
    assert(val != none);
    assert(cnt > 0);
    assert(cnt <= packed_row.max_flat_slots);
    assert(pctx.interner != null);
    var tmp: [packed_row.max_flat_slots]packed_row.LeafId = undefined;
    pctx.pack_slot(pool, root, val, tmp[0..cnt]) catch |err|
        return map_pack_err_to(RunOutcome, pctx, vi, err);
    const same = std.mem.eql(packed_row.LeafId, tmp[0..cnt], self.nxt_packed[start..][0..cnt]);
    return if (same) .{ .val = val } else .action_done;
}

pub inline fn except_dst(self: *VmExec, pctx: *const PackedExecCtx) []packed_row.LeafId {
    assert(self.except_packed);
    assert(self.except_var < pctx.schema.n_vars);
    return if (self.except_direct)
        self.nxt_packed[pctx.schema.var_slot_start[self.except_var]..]
    else
        self.except_buf[0..];
}

pub inline fn exec_unchanged_packed(
    self: *VmExec,
    pctx: *const PackedExecCtx,
    vi: u16,
    st: *VmState,
) RunOutcome {
    assert(vi < pctx.schema.n_vars);
    assert(st.n_assigned <= max_mask_vars);
    const bit = @as(u64, 1) << @intCast(vi);
    if ((st.nxt_packed_mask & bit) == 0) {
        st.nxt_packed_mask |= bit;
        self.trail[st.n_assigned] = @intCast(vi);
        st.n_assigned += 1;
        return .{ .val = none };
    }
    const start = pctx.schema.var_slot_start[vi];
    const cnt = pctx.schema.var_slot_count[vi];
    const same = std.mem.eql(
        packed_row.LeafId,
        self.nxt_packed[start..][0..cnt],
        pctx.cur_slots[start..][0..cnt],
    );
    return if (same) .{ .val = none } else .action_done;
}

pub inline fn exec_unchanged_mask_packed(
    self: *VmExec,
    pctx: *const PackedExecCtx,
    inst: Inst,
    st: *VmState,
) RunOutcome {
    const mask: u64 = @as(u64, inst.a) | (@as(u64, inst.b) << 16);
    assert(mask != 0);
    assert(st.n_assigned <= max_mask_vars);
    if ((st.nxt_packed_mask & mask) == 0) {
        st.nxt_packed_mask |= mask;
        if (st.cp == 0) {
            st.n_assigned += @popCount(mask);
        } else {
            var rem = mask;
            while (rem != 0) {
                const vi: u8 = @intCast(@ctz(rem));
                rem &= rem - 1;
                self.trail[st.n_assigned] = vi;
                st.n_assigned += 1;
            }
        }
        return .{ .val = none };
    }
    var rem = mask;
    while (rem != 0) {
        const vi: u16 = @intCast(@ctz(rem));
        rem &= rem - 1;
        const r = self.exec_unchanged_packed(pctx, vi, st);
        if (r != .val) return r;
    }
    return .{ .val = none };
}

pub inline fn exec_except_var_begin(
    self: *VmExec,
    rc: *const RunCtx,
    vi: u16,
    st: *VmState,
) StepStatus {
    assert(vi < max_mask_vars);
    assert(st.sp <= max_vm_stack);
    self.except_var = vi;
    self.except_leaf_depth = 0;
    self.except_direct = false;
    if (rc.packed_ctx) |pctx| {
        const root = pctx.schema.var_roots[vi];
        const start = pctx.schema.var_slot_start[vi];
        const cnt = pctx.schema.var_slot_count[vi];
        if (pctx.schema.nodes[root].kind != .leaf) {
            const bit = @as(u64, 1) << @intCast(vi);
            if (st.cp == 0 and (st.nxt_packed_mask & bit) == 0) {
                self.except_direct = true;
            } else {
                @memcpy(self.except_buf[0..cnt], pctx.cur_slots[start..][0..cnt]);
            }
            self.except_packed = true;
            return .ok;
        }
        if (st.sp >= max_vm_stack) return .fallback;
        self.except_packed = false;
        self.stack[st.sp] = pctx.leaf_val(pctx.cur_slots[start]);
        st.sp += 1;
        return .ok;
    }
    if (st.sp >= max_vm_stack) return .fallback;
    self.except_packed = false;
    self.stack[st.sp] = rc.cur[vi];
    st.sp += 1;
    return .ok;
}

pub fn exec_except_var_step(
    self: *VmExec,
    rc: *const RunCtx,
    inst: Inst,
    st: *VmState,
) error{OutOfMemory}!StepStatus {
    assert(st.sp >= 1);
    assert(inst.c < 16);
    if (!self.except_packed) return self.exec_except_step(inst, rc.pool, st);
    const pctx = rc.packed_ctx.?;
    const schema = pctx.schema;
    const depth = inst.c;
    if (depth == 0) self.except_leaf_depth = 0;
    if (self.except_leaf_depth > 0) return self.exec_except_leaf_step(inst, rc.pool, st);
    const cur_node: u16 = if (depth == 0)
        schema.var_roots[self.except_var]
    else
        self.except_nodes[depth - 1];
    const cur_slot: u16 = if (depth == 0) 0 else self.except_slots[depth - 1];
    if (schema.nodes[cur_node].kind == .leaf) {
        if (st.sp >= max_vm_stack) return .fallback;
        const key = self.stack[st.sp - 1];
        const dst = self.except_dst(pctx);
        self.stack[st.sp - 1] = pctx.leaf_val(dst[cur_slot]);
        self.stack[st.sp] = key;
        st.sp += 1;
        self.except_leaf_slot = cur_slot;
        return self.exec_except_leaf_step(inst, rc.pool, st);
    }
    st.sp -= 1;
    const key = self.stack[st.sp];
    const dom_idx = schema.lookup_key(cur_node, rc.pool, key) orelse {
        st.pc = st.base + inst.b;
        return .ok;
    };
    const step = schema.child_at(cur_node, dom_idx);
    const next_slot = cur_slot + step.rel_slot;
    self.except_nodes[depth] = step.child_node;
    self.except_slots[depth] = next_slot;
    if (inst.flags == 1) {
        const dst = self.except_dst(pctx);
        self.locals[st.local_base + inst.a] = if (schema.nodes[step.child_node].kind == .leaf)
            pctx.leaf_val(dst[next_slot])
        else
            pctx.mat_node(rc.pool, step.child_node, dst[next_slot..]) catch |err|
                return map_err(err);
    }
    return .ok;
}
