//! VmExec asserts, sorting, ENABLED evaluation and subset tests.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const NodeId = ast.NodeId;
const value = @import("value.zig");
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const none = value.none;
const ir_types = @import("general_ir_types.zig");
const stdlib = @import("stdlib.zig");
const invalid_pc = ir_types.invalid_pc;
const Inst = ir_types.Inst;
const CompiledDef = ir_types.CompiledDef;
const general_ir = @import("general_ir.zig");
const PackedExecCtx = general_ir.PackedExecCtx;
const RunOutcome = general_ir.RunOutcome;
const max_mask_vars = general_ir.max_mask_vars;
const max_vm_loops = general_ir.max_vm_loops;
const max_vm_stack = general_ir.max_vm_stack;
const ir_vm = @import("general_ir_vm.zig");
const VmExec = ir_vm.VmExec;
const RunCtx = VmExec.RunCtx;
const StepStatus = VmExec.StepStatus;
const VmState = VmExec.VmState;
const map_err = VmExec.map_err;

pub noinline fn exec_assert_true(self: *VmExec, pool: *ValuePool, sp: *usize) StepStatus {
    assert(sp.* >= 2);
    assert(pool.empty_set != none);
    const cond = self.stack[sp.* - 2];
    if (pool.tag(cond) != .bool_v or !pool.bool_of(cond)) return .fallback;
    sp.* -= 1;
    self.stack[sp.* - 1] = pool.mk_bool(true);
    return .ok;
}

pub noinline fn exec_check_in_set(
    self: *VmExec,
    pool: *ValuePool,
    sp: *usize,
) error{OutOfMemory}!StepStatus {
    assert(sp.* >= 2);
    assert(pool.empty_set != none);
    const s = self.stack[sp.* - 1];
    const v = self.stack[sp.* - 2];
    sp.* -= 2;
    if (!pool.is_set(s) or pool.tag(s) == .filter_set or pool.tag(s) == .lazy_fcn) {
        return .fallback;
    }
    const fast = pool.try_fast_contains(s, v) catch |err|
        if (err == error.OutOfMemory) return error.OutOfMemory else return .fallback;
    const has = if (fast) |y| y else blk: {
        const mbase = pool.mem_begin(s, v) catch |err|
            if (err == error.OutOfMemory) return error.OutOfMemory else return .fallback;
        switch (pool.mem_step(mbase, null) catch |err|
            if (err == error.OutOfMemory) return error.OutOfMemory else return .fallback) {
            .done => |y| break :blk y,
            .filter => {
                value.truncate_list(&pool.mem_stack, mbase);
                return .fallback;
            },
        }
    };
    return if (has) .ok else .fallback;
}

pub noinline fn exec_seq_iter_push(
    self: *VmExec,
    inst: Inst,
    pool: *ValuePool,
    st: *VmState,
) error{OutOfMemory}!StepStatus {
    assert(st.sp >= 1);
    assert(st.lp <= max_vm_loops);
    assert(pool.empty_set != none);
    st.sp -= 1;
    const seq = self.stack[st.sp];
    const is_set = (inst.flags & 4) != 0;
    const src: ValueId = if (is_set) blk: {
        if (!pool.is_set(seq)) return .eval_failed;
        if (!pool.enumerable(seq)) return .fallback;
        break :blk pool.elems(seq) catch |err| return map_err(err);
    } else blk: {
        if (pool.tag(seq) != .tuple) return .fallback;
        break :blk seq;
    };
    const n: u32 = if (is_set) pool.elem_count(src) else pool.fcn_len(src);
    if (n == 0) {
        if ((inst.flags & 2) != 0) {
            if (st.sp >= max_vm_stack) return .fallback;
            self.stack[st.sp] = pool.mk_int(0) catch |err| return map_err(err);
            st.sp += 1;
        }
        st.pc = st.base + inst.b;
        return .ok;
    }
    if (st.lp >= max_vm_loops) return .fallback;
    const rev = (inst.flags & 1) != 0;
    const idx: u32 = if (rev) n - 1 else 0;
    const slot = st.local_base + inst.a;
    self.locals[slot] = if (is_set) pool.elem_at(src, idx) else pool.fcn_val_at(src, idx);
    self.loops[st.lp] = .{
        .is_intv = false,
        .is_seq = true,
        .is_seq_rev = rev,
        .is_forall = false,
        .slot = slot,
        .set_c = src,
        .idx = idx,
        .len = n,
    };
    st.lp += 1;
    return .ok;
}

pub noinline fn exec_select_idx_next(
    self: *VmExec,
    inst: Inst,
    pool: *ValuePool,
    st: *VmState,
) error{OutOfMemory}!StepStatus {
    assert(st.sp >= 1);
    assert(st.lp >= 1);
    st.sp -= 1;
    const bv = self.stack[st.sp];
    if (pool.tag(bv) != .bool_v) return .fallback;
    const lf = &self.loops[st.lp - 1];
    if (pool.bool_of(bv)) {
        const pos: i64 = @intCast(lf.idx + 1);
        st.lp -= 1;
        self.stack[st.sp] = pool.mk_int(pos) catch |err| return map_err(err);
        st.sp += 1;
        st.pc = st.base + inst.b;
        return .ok;
    }
    if (lf.is_seq_rev) {
        if (lf.idx > 0) {
            lf.idx -= 1;
            self.locals[lf.slot] = pool.fcn_val_at(lf.set_c, lf.idx);
            st.pc = st.base + inst.a;
            return .ok;
        }
    } else if (lf.idx + 1 < lf.len) {
        lf.idx += 1;
        self.locals[lf.slot] = pool.fcn_val_at(lf.set_c, lf.idx);
        st.pc = st.base + inst.a;
        return .ok;
    }
    st.lp -= 1;
    self.stack[st.sp] = pool.mk_int(0) catch |err| return map_err(err);
    st.sp += 1;
    return .ok;
}

pub noinline fn exec_sort_begin(
    self: *VmExec,
    inst: Inst,
    pool: *ValuePool,
    st: *VmState,
) error{OutOfMemory}!StepStatus {
    assert(st.sp >= 1);
    assert(st.lp <= max_vm_loops);
    st.sp -= 1;
    const val = self.stack[st.sp];
    const base = self.build_buf.items.len;
    const bgpa = self.build_gpa orelse pool.gpa;
    self.build_gpa = bgpa;
    if (inst.flags != 0) {
        if (!pool.is_set(val) or !pool.enumerable(val)) return .fallback;
        const c = pool.elems(val) catch |err| return map_err(err);
        const n = pool.elem_count(c);
        try self.build_buf.ensureUnusedCapacity(bgpa, n);
        for (0..n) |k| self.build_buf.appendAssumeCapacity(pool.elem_at(c, @intCast(k)));
    } else {
        if (pool.tag(val) != .tuple) return .fallback;
        const n = pool.fcn_len(val);
        try self.build_buf.ensureUnusedCapacity(bgpa, n);
        for (0..n) |k| self.build_buf.appendAssumeCapacity(pool.fcn_val_at(val, @intCast(k)));
    }
    const elems = self.build_buf.items[base..];
    if (elems.len <= 1) {
        const res = pool.mk_tuple(elems) catch |err| return map_err(err);
        value.truncate_list(&self.build_buf, base);
        self.stack[st.sp] = res;
        st.sp += 1;
        st.pc = st.base + inst.b;
        return .ok;
    }
    if (st.lp >= max_vm_loops or st.bp >= max_vm_loops) {
        value.truncate_list(&self.build_buf, base);
        return .fallback;
    }
    self.builds[st.bp] = .{
        .kind = 4,
        .buf_base = base,
        .keys_base = self.build_keys.items.len,
    };
    st.bp += 1;
    self.locals[st.local_base + inst.a] = elems[1];
    self.locals[st.local_base + inst.c] = elems[0];
    self.loops[st.lp] = .{
        .is_intv = false,
        .is_forall = false,
        .slot = st.local_base + inst.a,
        .sort_phase = 0,
        .set_c = elems[1],
        .idx = 1,
        .len = @intCast(elems.len),
        .sort_j = 1,
        .sort_base = @intCast(base),
    };
    st.lp += 1;
    return .ok;
}

pub noinline fn exec_sort_step(
    self: *VmExec,
    inst: Inst,
    pool: *ValuePool,
    st: *VmState,
) error{OutOfMemory}!StepStatus {
    assert(st.sp >= 1);
    assert(st.lp >= 1);
    assert(st.bp >= 1);
    st.sp -= 1;
    const bv = self.stack[st.sp];
    if (pool.tag(bv) != .bool_v) return .fallback;
    const res = pool.bool_of(bv);
    const lf = &self.loops[st.lp - 1];
    const elems = self.build_buf.items[lf.sort_base .. lf.sort_base + lf.len];
    if (lf.sort_phase == 0) {
        if (res) {
            lf.sort_phase = 1;
            self.locals[st.local_base + inst.b] = elems[lf.sort_j - 1];
            self.locals[st.local_base + inst.c] = lf.set_c;
            st.pc = st.base + inst.a;
            return .ok;
        }
    } else {
        lf.sort_phase = 0;
        if (!res) {
            elems[lf.sort_j] = elems[lf.sort_j - 1];
            lf.sort_j -= 1;
            if (lf.sort_j > 0) {
                self.locals[st.local_base + inst.b] = lf.set_c;
                self.locals[st.local_base + inst.c] = elems[lf.sort_j - 1];
                st.pc = st.base + inst.a;
                return .ok;
            }
        }
    }
    elems[lf.sort_j] = lf.set_c;
    lf.idx += 1;
    if (lf.idx < lf.len) {
        lf.sort_j = lf.idx;
        lf.set_c = elems[lf.idx];
        self.locals[st.local_base + inst.b] = lf.set_c;
        self.locals[st.local_base + inst.c] = elems[lf.idx - 1];
        st.pc = st.base + inst.a;
        return .ok;
    }
    const out = pool.mk_tuple(elems) catch |err| return map_err(err);
    value.truncate_list(&self.build_buf, lf.sort_base);
    st.lp -= 1;
    st.bp -= 1;
    self.stack[st.sp] = out;
    st.sp += 1;
    return .ok;
}

pub fn materialize_enabled_cur(
    nvm: *VmExec,
    pctx: *const PackedExecCtx,
    pool: *ValuePool,
    n_vars: u32,
) error{OutOfMemory}!?StepStatus {
    assert(n_vars <= pctx.schema.n_vars);
    assert(n_vars <= max_mask_vars);
    assert(pctx.cur_slots.len == pctx.schema.total_slots);
    nvm.mat_cur_mask = 0;
    for (0..n_vars) |vi| {
        const start = pctx.schema.var_slot_start[vi];
        nvm.mat_cur[vi] = pctx.mat_node(
            pool,
            pctx.schema.var_roots[vi],
            pctx.cur_slots[start..],
        ) catch |err| return try map_err(err);
    }
    return null;
}

fn init_enabled_sub_pctx(
    pctx: *PackedExecCtx,
    def_id: u16,
    sub_pctx: *PackedExecCtx,
    sub_code: *[]const Inst,
    sub_spans: *[]const NodeId,
    sub_entry: *u32,
) *PackedExecCtx {
    assert(pctx.interner != null);
    assert(sub_entry.* != invalid_pc);
    sub_pctx.* = pctx.*;
    sub_pctx.nxt_slots = null;
    sub_pctx.out_packed_rows = null;
    const use_pcode = pctx.code != null and pctx.spans != null and
        def_id < pctx.rec_entries.len and pctx.rec_entries[def_id] != invalid_pc;
    if (use_pcode) {
        sub_code.* = pctx.code.?;
        sub_spans.* = pctx.spans.?;
        sub_entry.* = pctx.rec_entries[def_id];
    } else {
        sub_pctx.code = null;
        sub_pctx.spans = null;
        sub_pctx.pcode = null;
    }
    sub_pctx.shape_mismatch = false;
    sub_pctx.mismatch_var_mask = 0;
    return sub_pctx;
}

pub noinline fn exec_eval_enabled(
    self: *VmExec,
    rc: *const RunCtx,
    inst: Inst,
    cur_pc: usize,
    st: *VmState,
) error{OutOfMemory}!?RunOutcome {
    assert(inst.a < rc.model.rec_defs.len);
    assert(cur_pc < rc.spans.len);
    if (rc.enabled_plain) return .fallback;
    const def = rc.model.rec_defs[inst.a];
    if (def.entry == invalid_pc or def.kind != .enabled_act) return .fallback;
    const arity: usize = inst.b;
    assert(arity == def.arity);
    assert(st.sp >= arity);
    if (st.sp - arity >= max_vm_stack) return .fallback;
    const nvm = try self.nested_vm_acquire(rc);
    nvm.disable_jit = self.disable_jit;
    nvm.memo_scale_shift = self.memo_scale_shift;
    const n_vars: u32 = if (rc.packed_ctx) |p| p.schema.n_vars else @intCast(rc.cur.len);
    var sub_pctx: PackedExecCtx = undefined;
    var sub_pctx_ptr: ?*PackedExecCtx = null;
    var cur_slice: []const ValueId = rc.cur;
    var sub_code: []const Inst = rc.model.code;
    var sub_spans: []const NodeId = rc.model.spans;
    var sub_entry: u32 = def.entry;
    if (rc.packed_ctx) |pctx| {
        if (pctx.interner != null) {
            sub_pctx_ptr = init_enabled_sub_pctx(
                pctx,
                inst.a,
                &sub_pctx,
                &sub_code,
                &sub_spans,
                &sub_entry,
            );
        } else {
            if (try materialize_enabled_cur(nvm, pctx, rc.pool, n_vars)) |fs| {
                return self.fail_outcome(fs, rc.spans[cur_pc]);
            }
            cur_slice = nvm.mat_cur[0..n_vars];
        }
    }
    const args_slice = self.stack[st.sp - arity .. st.sp];
    if (arity > 0) @memcpy(nvm.locals[0..arity], args_slice);
    if (def.num_locals > arity) @memset(nvm.locals[arity..def.num_locals], none);
    st.sp -= arity;
    const out = try nvm.run(&.{
        .model = rc.model,
        .code = sub_code,
        .spans = sub_spans,
        .pool = rc.pool,
        .ctx = rc.ctx,
        .def_cache = rc.def_cache,
        .cur = cur_slice,
        .n_vars = n_vars,
        .enabled_plain = true,
        .packed_ctx = sub_pctx_ptr,
    }, sub_entry);
    if (out == .fallback and sub_pctx_ptr != null and sub_pctx.shape_mismatch) {
        return self.exec_eval_enabled_rerun(nvm, rc, cur_pc, def, args_slice, n_vars, st);
    }
    return self.exec_eval_enabled_finish(rc, cur_pc, out, st);
}

pub inline fn nested_vm_acquire(self: *VmExec, rc: *const RunCtx) error{OutOfMemory}!*VmExec {
    assert(self.nested_vm == null or self.nested_vm_gpa != null);
    const nvm = self.nested_vm orelse blk: {
        const ptr = try rc.pool.gpa.create(VmExec);
        ptr.* = .{};
        self.nested_vm = ptr;
        self.nested_vm_gpa = rc.pool.gpa;
        break :blk ptr;
    };
    assert(nvm != self);
    return nvm;
}

pub inline fn exec_eval_enabled_rerun(
    self: *VmExec,
    nvm: *VmExec,
    rc: *const RunCtx,
    cur_pc: usize,
    def: CompiledDef,
    args_slice: []const ValueId,
    n_vars: u32,
    st: *VmState,
) error{OutOfMemory}!?RunOutcome {
    assert(rc.packed_ctx != null);
    assert(cur_pc < rc.spans.len);
    assert(def.arity == args_slice.len);
    const arity = args_slice.len;
    if (try materialize_enabled_cur(nvm, rc.packed_ctx.?, rc.pool, n_vars)) |fail_st| {
        return self.fail_outcome(fail_st, rc.spans[cur_pc]);
    }
    if (arity > 0) @memcpy(nvm.locals[0..arity], args_slice);
    if (def.num_locals > arity) @memset(nvm.locals[arity..def.num_locals], none);
    const out = try nvm.run(&.{
        .model = rc.model,
        .code = rc.model.code,
        .spans = rc.model.spans,
        .pool = rc.pool,
        .ctx = rc.ctx,
        .def_cache = rc.def_cache,
        .cur = nvm.mat_cur[0..n_vars],
        .n_vars = n_vars,
        .enabled_plain = true,
        .packed_ctx = null,
    }, def.entry);
    return self.exec_eval_enabled_finish(rc, cur_pc, out, st);
}

pub inline fn exec_eval_enabled_finish(
    self: *VmExec,
    rc: *const RunCtx,
    cur_pc: usize,
    out: RunOutcome,
    st: *VmState,
) ?RunOutcome {
    assert(cur_pc < rc.spans.len);
    assert(st.sp < max_vm_stack);
    assert(out != .val);
    return switch (out) {
        .bool_v => |b| blk: {
            self.stack[st.sp] = rc.pool.mk_bool(b);
            st.sp += 1;
            break :blk null;
        },
        .action_done => blk: {
            self.stack[st.sp] = rc.pool.mk_bool(false);
            st.sp += 1;
            break :blk null;
        },
        .fallback => .fallback,
        .eval_failed => self.fail_outcome(.eval_failed, rc.spans[cur_pc]),
        else => unreachable,
    };
}

pub noinline fn exec_set_enum_subseteq(
    self: *VmExec,
    inst: Inst,
    pool: *ValuePool,
    sp: *usize,
) error{OutOfMemory}!StepStatus {
    const count: usize = inst.a;
    assert(count >= 1);
    assert(count <= 4);
    assert(sp.* >= count + 1);
    assert(pool.empty_set != none);
    const s = self.stack[sp.* - 1];
    if (pool.tag(s) == .filter_set or pool.tag(s) == .lazy_fcn) return .fallback;
    if (!pool.is_set(s)) return .eval_failed;
    const base = sp.* - count - 1;
    var ok = true;
    const es = pool.get(s);
    if (es.tag == .set_enum and es.b == 0 and es.deep) {
        for (self.stack[base..][0..count]) |elem| {
            if (!pool.get(elem).deep) {
                pool.ensure(.deep, elem) catch |err| return map_err(err);
            }
            const has = pool.bsearch_set_enum_deep(s, es.n, elem) catch |err|
                return map_err(err);
            if (!has) {
                ok = false;
                break;
            }
        }
        sp.* = base + 1;
        self.stack[base] = pool.mk_bool(ok);
        return .ok;
    }
    for (self.stack[base..][0..count]) |elem| {
        const fast = pool.try_fast_contains(s, elem) catch |err| return map_err(err);
        const has = if (fast) |y| y else blk: {
            const mbase = pool.mem_begin(s, elem) catch |err| return map_err(err);
            switch (pool.mem_step(mbase, null) catch |err| return map_err(err)) {
                .done => |y| break :blk y,
                .filter => {
                    value.truncate_list(&pool.mem_stack, mbase);
                    return .fallback;
                },
            }
        };
        if (!has) {
            ok = false;
            break;
        }
    }
    sp.* = base + 1;
    self.stack[base] = pool.mk_bool(ok);
    return .ok;
}

pub inline fn cmp_deep_fast_vm(
    pool: *ValuePool,
    va: ValueId,
    vb: ValueId,
) value.Error!std.math.Order {
    assert(va != none);
    assert(vb != none);
    assert(pool.empty_set != none);
    if (va == vb) return .eq;
    if (pool.try_cmp_shallow(va, vb)) |o| return o;
    return pool.core_cmp_deep(va, vb);
}

pub inline fn sorted_set_rel(
    comptime is_subset: bool,
    pool: *ValuePool,
    a: ValueId,
    b: ValueId,
) value.Error!bool {
    assert(pool.is_sorted_set(a));
    assert(pool.is_sorted_set(b));
    assert(pool.get(a).deep);
    assert(pool.get(b).deep);
    const ka = pool.set_kids_slice(a);
    const kb = pool.set_kids_slice(b);
    if (is_subset) {
        if (a == b or ka.len == 0) return true;
        if (kb.len == 0) return false;
    } else {
        if (ka.len == 0 or kb.len == 0) return false;
        if (a == b) return true;
    }
    const na: u32 = @intCast(ka.len);
    const nb: u32 = @intCast(kb.len);
    if (!is_subset) {
        if (try cmp_deep_fast_vm(pool, ka[na - 1], kb[0]) == .lt) return false;
        if (try cmp_deep_fast_vm(pool, kb[nb - 1], ka[0]) == .lt) return false;
        if (na >= nb * 4 or nb <= 4) {
            for (kb) |x| if (try pool.bsearch_set_enum_deep(a, na, x)) return true;
            return false;
        }
    }
    if (nb >= na * 4 or na <= 4) {
        for (ka) |x| {
            const hit = try pool.bsearch_set_enum_deep(b, nb, x);
            if (hit != is_subset) return !is_subset;
        }
        return is_subset;
    }
    var i: usize = 0;
    var j: usize = 0;
    while (i < ka.len and j < kb.len) {
        switch (try cmp_deep_fast_vm(pool, ka[i], kb[j])) {
            .eq => {
                if (!is_subset) return true;
                i += 1;
                j += 1;
            },
            .lt => {
                if (is_subset) return false;
                i += 1;
            },
            .gt => j += 1,
        }
    }
    return if (is_subset) i == ka.len else false;
}

pub fn subseteq_sorted_sets(pool: *ValuePool, a: ValueId, b: ValueId) value.Error!bool {
    return sorted_set_rel(true, pool, a, b);
}

pub noinline fn exec_subseteq(
    self: *VmExec,
    pool: *ValuePool,
    sp: *usize,
) error{OutOfMemory}!StepStatus {
    assert(sp.* >= 2);
    assert(pool.empty_set != none);
    const b = self.stack[sp.* - 1];
    const a = self.stack[sp.* - 2];
    if (pool.tag(b) == .filter_set or pool.tag(a) == .filter_set) return .fallback;
    if (pool.is_set(a) and pool.is_set(b)) {
        if (a == b and pool.enumerable(a)) {
            sp.* -= 1;
            self.stack[sp.* - 1] = value.true_id;
            return .ok;
        }
        if (pool.known_size(a) == 0) {
            sp.* -= 1;
            self.stack[sp.* - 1] = value.true_id;
            return .ok;
        }
        if (pool.is_sorted_set(a) and pool.is_sorted_set(b) and
            pool.get(a).deep and pool.get(b).deep)
        {
            const yes = subseteq_sorted_sets(pool, a, b) catch |err| return map_err(err);
            sp.* -= 1;
            self.stack[sp.* - 1] = pool.mk_bool(yes);
            return .ok;
        }
    }
    const r = stdlib.subseteq(pool, a, b) catch |err| return map_err(err);
    sp.* -= 1;
    self.stack[sp.* - 1] = r;
    return .ok;
}
