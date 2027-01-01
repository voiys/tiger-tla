//! VmExec membership, cached sequence/set ops and structural equality.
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
const stdlib = @import("stdlib.zig");
const Op = ir_types.Op;
const Inst = ir_types.Inst;
const general_ir = @import("general_ir.zig");
const CompiledModel = general_ir.CompiledModel;
const PackedExecCtx = general_ir.PackedExecCtx;
const ir_vm = @import("general_ir_vm.zig");
const VmExec = ir_vm.VmExec;
const RunCtx = VmExec.RunCtx;
const StepStatus = VmExec.StepStatus;
const VmState = VmExec.VmState;
const sorted_set_rel = VmExec.sorted_set_rel;
const try_inline_contains_compound = VmExec.try_inline_contains_compound;

pub inline fn try_inline_contains(pool: *const ValuePool, s: ValueId, v: ValueId) ?bool {
    assert(s != none);
    assert(v != none);
    return try_inline_contains_compound(pool, s, v);
}

pub inline fn exec_membership(
    self: *VmExec,
    want_in: bool,
    pool: *ValuePool,
    sp: *usize,
) error{OutOfMemory}!StepStatus {
    assert(sp.* >= 2);
    assert(pool.empty_set != none);
    const s = self.stack[sp.* - 1];
    const x = self.stack[sp.* - 2];
    if (try_inline_contains(pool, s, x)) |yes| {
        sp.* -= 1;
        self.stack[sp.* - 1] = pool.mk_bool(yes == want_in);
        return .ok;
    }
    if (pool.tag(s) == .lazy_fcn) return .fallback;
    if (pool.try_fast_contains(s, x) catch |err| return map_err(err)) |yes| {
        sp.* -= 1;
        self.stack[sp.* - 1] = pool.mk_bool(yes == want_in);
        return .ok;
    }
    return self.exec_membership_slow(want_in, pool, s, x, sp);
}

pub noinline fn exec_membership_slow(
    self: *VmExec,
    want_in: bool,
    pool: *ValuePool,
    s: ValueId,
    x: ValueId,
    sp: *usize,
) error{OutOfMemory}!StepStatus {
    assert(sp.* >= 2);
    assert(s != none);
    assert(x != none);
    const base = pool.mem_begin(s, x) catch |err| return map_err(err);
    const step = pool.mem_step(base, null) catch |err| return map_err(err);
    switch (step) {
        .done => |yes| {
            sp.* -= 1;
            self.stack[sp.* - 1] = pool.mk_bool(yes == want_in);
            return .ok;
        },
        .filter => {
            value.truncate_list(&pool.mem_stack, base);
            return .fallback;
        },
    }
}

pub inline fn lookup_cached_leaf(
    pctx: *const PackedExecCtx,
    pool: *ValuePool,
    r: ValueId,
) error{OutOfMemory}!?packed_row.LeafId {
    assert(r != none);
    assert(pctx.schema.active);
    return pctx.leaves.lookup_frozen(pool, r) catch |err|
        if (err == error.OutOfMemory) return error.OutOfMemory else null;
}

pub inline fn cached_tuple_op(
    comptime is_append: bool,
    rc: *const RunCtx,
    pool: *ValuePool,
    s: ValueId,
    x: ValueId,
) error{OutOfMemory}!?ValueId {
    assert(s != none);
    assert(pool.tag(s) == .tuple);
    assert(if (is_append) x != none else x == none);
    const pctx = rc.packed_ctx orelse return null;
    const oc = pctx.op_cache orelse return null;
    if (ValuePool.is_scratch(s) or (is_append and ValuePool.is_scratch(x))) return null;
    const cop = if (is_append)
        packed_row.WorkerOpCache.op_append
    else
        packed_row.WorkerOpCache.op_tail;
    if (oc.get(cop, s, x)) |hit| return hit;
    const r = (if (is_append)
        pool.mk_tuple_append(s, x)
    else
        pool.mk_tuple_tail(s)) catch |err|
        if (err == error.OutOfMemory) return error.OutOfMemory else return null;
    if (!is_append and !ValuePool.is_scratch(r)) {
        oc.put(cop, s, x, r);
        return r;
    }
    const lid = (try lookup_cached_leaf(pctx, pool, r)) orelse return r;
    const pv = pctx.leaves.val_of(lid);
    oc.put(cop, s, x, pv);
    return pv;
}

pub inline fn cached_tail(
    rc: *const RunCtx,
    pool: *ValuePool,
    s: ValueId,
) error{OutOfMemory}!?ValueId {
    return cached_tuple_op(false, rc, pool, s, none);
}

pub inline fn cached_append(
    rc: *const RunCtx,
    pool: *ValuePool,
    s: ValueId,
    x: ValueId,
) error{OutOfMemory}!?ValueId {
    return cached_tuple_op(true, rc, pool, s, x);
}

pub inline fn eval_set_cup_diff(
    op: Op,
    is_elem: bool,
    pool: *ValuePool,
    a: ValueId,
    b: ValueId,
) value.Error!ValueId {
    assert(op == .set_cup or op == .set_diff);
    assert(a != none);
    assert(b != none);
    if (op == .set_cup) {
        return if (is_elem) stdlib.set_union_elem(pool, a, b) else stdlib.set_union(pool, a, b);
    }
    return if (is_elem) stdlib.set_diff_elem(pool, a, b) else stdlib.set_difference(pool, a, b);
}

pub fn exec_binary_set_cached(
    self: *VmExec,
    op: Op,
    is_elem: bool,
    pctx: *PackedExecCtx,
    pool: *ValuePool,
    a: ValueId,
    b: ValueId,
    sp: *usize,
) error{OutOfMemory}!?StepStatus {
    assert(op == .set_cup or op == .set_diff);
    assert(sp.* >= 2);
    assert(!ValuePool.is_scratch(a));
    const oc = pctx.op_cache orelse return null;
    const cop_elem = if (op == .set_cup)
        packed_row.WorkerOpCache.op_cup_elem
    else
        packed_row.WorkerOpCache.op_diff_elem;
    const cop_set = if (op == .set_cup)
        packed_row.WorkerOpCache.op_cup
    else
        packed_row.WorkerOpCache.op_diff;
    var cache_b: ValueId = none;
    var cop: u8 = 0;
    if (!ValuePool.is_scratch(b)) {
        cache_b = b;
        cop = if (is_elem) cop_elem else cop_set;
    } else if (!is_elem) {
        const eb = pool.get(b);
        if (eb.tag == .set_enum and eb.n == 1) {
            const elem = pool.kids_slice(b)[0];
            if (!ValuePool.is_scratch(elem)) {
                cache_b = elem;
                cop = cop_elem;
            }
        }
    }
    if (cop == 0) return null;
    if (oc.get(cop, a, cache_b)) |hit| {
        sp.* -= 1;
        self.stack[sp.* - 1] = hit;
        return .ok;
    }
    return try exec_binary_set_miss(self, op, is_elem, pctx, pool, cop, cache_b, sp);
}

/// A native permanent-key miss and the VM's normalized singleton share the same fill path.
pub fn exec_binary_set_miss(
    self: *VmExec,
    op: Op,
    is_elem: bool,
    pctx: *PackedExecCtx,
    pool: *ValuePool,
    cop: u8,
    cache_b: ValueId,
    sp: *usize,
) error{OutOfMemory}!StepStatus {
    assert(sp.* >= 2);
    assert(!ValuePool.is_scratch(cache_b));
    const oc = pctx.op_cache.?;
    const a = self.stack[sp.* - 2];
    const b = self.stack[sp.* - 1];
    assert(!ValuePool.is_scratch(a));
    const r = eval_set_cup_diff(op, is_elem, pool, a, b) catch |err|
        return try map_err(err);
    const final_r = if (!ValuePool.is_scratch(r)) blk: {
        oc.put(cop, a, cache_b, r);
        break :blk r;
    } else blk: {
        const lid_opt = try lookup_cached_leaf(pctx, pool, r);
        const lid = lid_opt orelse break :blk r;
        const pv = pctx.leaves.val_of(lid);
        oc.put(cop, a, cache_b, pv);
        break :blk pv;
    };
    sp.* -= 1;
    self.stack[sp.* - 1] = final_r;
    return .ok;
}

pub fn set_cap_overlaps_sorted(pool: *ValuePool, a: ValueId, b: ValueId) value.Error!bool {
    return sorted_set_rel(false, pool, a, b);
}

pub fn set_contains_vm(pool: *ValuePool, s: ValueId, x: ValueId) error{OutOfMemory}!union(enum) {
    yes: bool,
    fallback,
    eval_failed,
} {
    assert(s != none);
    assert(x != none);
    assert(pool.empty_set != none);
    if (try_inline_contains(pool, s, x)) |hit| return .{ .yes = hit };
    if (pool.try_fast_contains(s, x) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return .eval_failed,
    }) |hit| return .{ .yes = hit };
    const base = pool.mem_begin(s, x) catch |err|
        if (err == error.OutOfMemory) return error.OutOfMemory else return .eval_failed;
    const step = pool.mem_step(base, null) catch |err|
        if (err == error.OutOfMemory) return error.OutOfMemory else return .eval_failed;
    return switch (step) {
        .done => |hit| .{ .yes = hit },
        .filter => blk: {
            value.truncate_list(&pool.mem_stack, base);
            break :blk .fallback;
        },
    };
}

/// Evaluates `(a \cap b) = {}` (`want_empty = true`) or `(a \cap b) # {}` (`false`) without
/// allocating/materializing `a \cap b`, always verifying both operands are sets first.
pub noinline fn exec_set_cap_empty(
    self: *VmExec,
    pool: *ValuePool,
    a: ValueId,
    b: ValueId,
    want_empty: bool,
    sp: *usize,
) error{OutOfMemory}!StepStatus {
    assert(sp.* >= 2);
    assert(pool.empty_set != none);
    if (!pool.is_set(a) or !pool.is_set(b)) return .eval_failed;
    if (pool.tag(a) == .filter_set or pool.tag(b) == .filter_set) return .fallback;
    const sa = pool.known_size(a);
    const sb = pool.known_size(b);
    if (sa == 0 or sb == 0) {
        sp.* -= 1;
        self.stack[sp.* - 1] = pool.mk_bool(want_empty);
        return .ok;
    }
    if (a == b and sa > 0) {
        sp.* -= 1;
        self.stack[sp.* - 1] = pool.mk_bool(!want_empty);
        return .ok;
    }
    if (pool.tag(a) == .interval and pool.tag(b) == .interval) {
        const disjoint = pool.interval_hi(a) < pool.get(b).i or
            pool.interval_hi(b) < pool.get(a).i;
        sp.* -= 1;
        self.stack[sp.* - 1] = pool.mk_bool(disjoint == want_empty);
        return .ok;
    }
    if (pool.is_sorted_set(a) and pool.is_sorted_set(b) and
        pool.get(a).deep and pool.get(b).deep)
    {
        const hit = set_cap_overlaps_sorted(pool, a, b) catch |err| return map_err(err);
        sp.* -= 1;
        self.stack[sp.* - 1] = pool.mk_bool(hit != want_empty);
        return .ok;
    }
    const ea = pool.enumerable(a);
    const eb = pool.enumerable(b);
    if (!ea and !eb) return .fallback;
    const ta = pool.tag(a);
    const tb = pool.tag(b);
    const sym_swap = (ta == .set_enum or ta == .interval) and
        (tb == .set_enum or tb == .interval);
    const swap = !ea or (eb and sym_swap and sb >= 0 and (sa < 0 or sb < sa));
    const small = if (swap) b else a;
    const large = if (swap) a else b;
    const c = pool.elems(small) catch |err| return map_err(err);
    const n = pool.elem_count(c);
    var k: u32 = 0;
    while (k < n) : (k += 1) {
        switch (try set_contains_vm(pool, large, pool.elem_at(c, k))) {
            .yes => |hit| if (hit) {
                sp.* -= 1;
                self.stack[sp.* - 1] = pool.mk_bool(!want_empty);
                return .ok;
            },
            .fallback => return .fallback,
            .eval_failed => return .eval_failed,
        }
    }
    sp.* -= 1;
    self.stack[sp.* - 1] = pool.mk_bool(want_empty);
    return .ok;
}

pub noinline fn exec_binary_stdlib(
    self: *VmExec,
    op: Op,
    flags: u8,
    rc: *const RunCtx,
    pool: *ValuePool,
    sp: *usize,
) error{OutOfMemory}!StepStatus {
    assert(sp.* >= 2);
    assert(pool.empty_set != none);
    const b = self.stack[sp.* - 1];
    const a = self.stack[sp.* - 2];
    if (op == .set_cap and flags != 0) {
        return self.exec_set_cap_empty(pool, a, b, flags == 1, sp);
    }
    const is_elem = flags == 1;
    if ((op == .set_cup or op == .set_diff) and !ValuePool.is_scratch(a)) {
        if (rc.packed_ctx) |pctx| {
            if (try self.exec_binary_set_cached(op, is_elem, pctx, pool, a, b, sp)) |st| {
                return st;
            }
        }
    }
    const r = switch (op) {
        .set_cup => if (is_elem)
            stdlib.set_union_elem(pool, a, b)
        else
            stdlib.set_union(pool, a, b),
        .set_cap => stdlib.set_intersect(pool, a, b),
        .set_diff => if (is_elem)
            stdlib.set_diff_elem(pool, a, b)
        else
            stdlib.set_difference(pool, a, b),
        .seq_cat => stdlib.seq_concat(pool, a, b),
        .fcn_single => stdlib.colon_gt(pool, a, b),
        .fcn_combine => stdlib.at_at(pool, a, b),
        .fcn_set => blk: {
            if (!pool.is_set(a) or !pool.is_set(b)) return .eval_failed;
            break :blk pool.mk_fcn_set(a, b);
        },
        else => unreachable,
    } catch |err| return map_err(err);
    sp.* -= 1;
    self.stack[sp.* - 1] = r;
    return .ok;
}

pub noinline fn exec_unary_val(
    self: *VmExec,
    op: Op,
    pool: *ValuePool,
    sp: *usize,
) error{OutOfMemory}!StepStatus {
    assert(sp.* >= 1);
    assert(pool.empty_set != none);
    const v = self.stack[sp.* - 1];
    const r = switch (op) {
        .powerset => blk: {
            if (!pool.is_set(v)) return .eval_failed;
            break :blk pool.mk_subset(v);
        },
        .big_union => stdlib.big_union(pool, v),
        .domain => blk: {
            if (pool.tag(v) == .lazy_fcn) return .fallback;
            break :blk pool.domain(v);
        },
        else => unreachable,
    } catch |err| return map_err(err);
    self.stack[sp.* - 1] = r;
    return .ok;
}

pub noinline fn exec_fcn_apply_slow(
    self: *VmExec,
    argc: u16,
    pool: *ValuePool,
    sp: *usize,
) error{OutOfMemory}!StepStatus {
    assert(sp.* > argc);
    assert(pool.empty_set != none);
    const f = self.stack[sp.* - argc - 1];
    if (pool.tag(f) == .lazy_fcn) return .fallback;
    const arg = if (argc == 1)
        self.stack[sp.* - 1]
    else
        pool.mk_tuple(self.stack[sp.* - argc .. sp.*]) catch |err| return map_err(err);
    const r = pool.fcn_apply(f, arg) catch |err| return map_err(err);
    sp.* -= argc;
    self.stack[sp.* - 1] = r;
    return .ok;
}

pub noinline fn exec_field_access_slow(
    self: *VmExec,
    model: *const CompiledModel,
    field_idx: u16,
    pool: *ValuePool,
    sp: *usize,
) error{OutOfMemory}!StepStatus {
    assert(sp.* >= 1);
    assert(field_idx < model.field_names.len);
    const rec = self.stack[sp.* - 1];
    if (pool.tag(rec) == .lazy_fcn) return .fallback;
    const key = pool.mk_str(model.field_names[field_idx]) catch |err| return map_err(err);
    self.stack[sp.* - 1] = pool.fcn_apply(rec, key) catch |err| return map_err(err);
    return .ok;
}

pub fn exec_except_step(
    self: *VmExec,
    inst: Inst,
    pool: *ValuePool,
    st: *VmState,
) error{OutOfMemory}!StepStatus {
    assert(st.sp >= 2);
    assert(st.ep <= self.except_pos.len);
    return self.except_step_impl(false, inst, pool, st);
}

pub fn exec_except_unwind(
    self: *VmExec,
    inst: Inst,
    pool: *ValuePool,
    st: *VmState,
) error{OutOfMemory}!StepStatus {
    const path_len = inst.a;
    assert(st.sp >= 1 + path_len);
    assert(st.ep >= path_len);
    assert(st.ep <= self.except_pos.len);
    st.sp -= 1;
    var v = self.stack[st.sp];
    var k: u16 = 0;
    while (k < path_len) : (k += 1) {
        st.ep -= 1;
        const pos = self.except_pos[st.ep];
        st.sp -= 1;
        const g = self.stack[st.sp];
        v = pool.fcn_replace(g, pos, v) catch |err| return map_err(err);
    }
    self.stack[st.sp] = v;
    st.sp += 1;
    return .ok;
}

pub fn match_unsorted_rec_eq(
    pool: *ValuePool,
    rnames: []const StrId,
    rvals: []const ValueId,
    fnames: []const StrId,
    lvals: []const ValueId,
    lit_first: bool,
) value.Error!bool {
    assert(rnames.len == fnames.len);
    assert(rnames.len <= 16);
    var perm: [16]u8 = undefined;
    for (rnames, 0..) |rn, k| {
        var found: u8 = 255;
        for (fnames, 0..) |fnm, j| {
            if (fnm == rn) {
                found = @intCast(j);
                break;
            }
        }
        if (found == 255) return false;
        perm[k] = found;
    }
    for (rvals, 0..) |rv, k| {
        const lv = lvals[perm[k]];
        const a = if (lit_first) lv else rv;
        const b = if (lit_first) rv else lv;
        if (!try pool.value_eq(a, b)) return false;
    }
    return true;
}

pub inline fn eq_vals_ordered(
    pool: *ValuePool,
    rvals: []const ValueId,
    lvals: []const ValueId,
    lit_first: bool,
) value.Error!bool {
    assert(rvals.len == lvals.len);
    assert(pool.empty_set != none);
    for (rvals, lvals) |rv, lv| {
        const a = if (lit_first) lv else rv;
        const b = if (lit_first) rv else lv;
        if (!try pool.value_eq(a, b)) return false;
    }
    return true;
}

pub noinline fn exec_eq_record(
    self: *VmExec,
    model: *const CompiledModel,
    inst: Inst,
    neg: bool,
    pool: *ValuePool,
    sp: *usize,
) error{OutOfMemory}!StepStatus {
    const n: usize = inst.a;
    assert(n >= 1);
    assert(n <= 16);
    assert(sp.* >= n + 1);
    const lit_first = (inst.flags & 4) != 0;
    const sorted = (inst.flags & 8) != 0;
    const base = sp.* - (n + 1);
    const other = if (lit_first) self.stack[sp.* - 1] else self.stack[base];
    const lvals = self.stack[base + @intFromBool(!lit_first) ..][0..n];
    const fnames = model.field_names[inst.b..][0..n];
    var eq = false;
    if (pool.record_kids(other)) |kids| {
        if (kids.len == n * 2) {
            const rnames = kids[0..n];
            const rvals = kids[n .. 2 * n];
            eq = if (sorted)
                std.mem.eql(u32, rnames, fnames) and
                    (eq_vals_ordered(pool, rvals, lvals, lit_first) catch |err|
                        return map_err(err))
            else
                match_unsorted_rec_eq(pool, rnames, rvals, fnames, lvals, lit_first) catch |err|
                    return map_err(err);
        }
    } else {
        const rec = pool.mk_record(fnames, lvals) catch |err| return map_err(err);
        const a = if (lit_first) rec else other;
        const b = if (lit_first) other else rec;
        eq = pool.value_eq(a, b) catch |err| return map_err(err);
    }
    sp.* = base + 1;
    self.stack[base] = @intFromBool(if (neg) !eq else eq);
    return .ok;
}

pub noinline fn exec_eq_tuple(
    self: *VmExec,
    inst: Inst,
    neg: bool,
    pool: *ValuePool,
    sp: *usize,
) error{OutOfMemory}!StepStatus {
    const n: usize = inst.a;
    assert(n >= 1);
    assert(n <= 16);
    assert(sp.* >= n + 1);
    const lit_first = (inst.flags & 4) != 0;
    const base = sp.* - (n + 1);
    const other = if (lit_first) self.stack[sp.* - 1] else self.stack[base];
    const lvals = self.stack[base + @intFromBool(!lit_first) ..][0..n];
    var eq = false;
    if (pool.tuple_kids(other)) |rvals| {
        if (rvals.len == n) {
            eq = eq_vals_ordered(pool, rvals, lvals, lit_first) catch |err| return map_err(err);
        }
    } else {
        const tup = pool.mk_tuple(lvals) catch |err| return map_err(err);
        const a = if (lit_first) tup else other;
        const b = if (lit_first) other else tup;
        eq = pool.value_eq(a, b) catch |err| return map_err(err);
    }
    sp.* = base + 1;
    self.stack[base] = @intFromBool(if (neg) !eq else eq);
    return .ok;
}

fn mk_record_fast(
    pool: *ValuePool,
    names: []const StrId,
    vals: []const ValueId,
) value.Error!ValueId {
    const n = names.len;
    assert(n == vals.len);
    assert(n >= 1);
    assert(n <= 8);
    var kids: [16]u32 = undefined;
    var or_bits: u32 = 0;
    for (0..n) |k| {
        const nm = names[k];
        const vl = vals[k];
        or_bits |= vl;
        var j = k;
        while (j > 0 and kids[j - 1] > nm) : (j -= 1) {
            kids[j] = kids[j - 1];
            kids[n + j] = kids[n + j - 1];
        }
        kids[j] = nm;
        kids[n + j] = vl;
    }
    if ((or_bits & value.scratch_bit) == 0) {
        const p = pool.shared_perm_pool orelse pool;
        if (p.buckets.items.len > 0) {
            var all_deep = true;
            for (kids[n .. 2 * n]) |v| {
                if (!p.get(v).deep) {
                    all_deep = false;
                    break;
                }
            }
            if (all_deep) {
                const e: value.Entry = .{
                    .tag = .record,
                    .n = @intCast(n),
                    .deep = true,
                    .prep = true,
                };
                if (p.intern_find(p.struct_hash(e, kids[0 .. 2 * n]), e, kids[0 .. 2 * n])) |hit| {
                    return hit;
                }
            }
        }
    }
    return pool.mk_record_sorted(.scratch, kids[0..n], kids[n .. 2 * n]);
}

pub noinline fn exec_ctor_op(
    self: *VmExec,
    model: *const CompiledModel,
    inst: Inst,
    pool: *ValuePool,
    sp: *usize,
) error{OutOfMemory}!StepStatus {
    assert(sp.* >= inst.a);
    assert(pool.empty_set != none);
    const n = inst.a;
    const slice = self.stack[sp.* - n .. sp.*];
    if (inst.op == .cross) {
        for (slice) |s| if (!pool.is_set(s)) return .eval_failed;
    }
    const r = switch (inst.op) {
        .mk_tuple => pool.mk_tuple(slice),
        .mk_set => pool.mk_set_raw(slice),
        .mk_record => blk: {
            const names = model.field_names[inst.b .. inst.b + n];
            if (n >= 1 and n <= 8) break :blk mk_record_fast(pool, names, slice);
            break :blk pool.mk_record(names, slice);
        },
        .mk_rec_set => blk: {
            assert(n <= 32);
            const raw_names = model.field_names[inst.b .. inst.b + n];
            var names: [32]StrId = undefined;
            var vals: [32]ValueId = undefined;
            for (raw_names, 0..) |nm, k| {
                var j = k;
                while (j > 0 and names[j - 1] > nm) : (j -= 1) {
                    names[j] = names[j - 1];
                    vals[j] = vals[j - 1];
                }
                names[j] = nm;
                vals[j] = slice[k];
            }
            break :blk pool.mk_rec_set(names[0..n], vals[0..n]);
        },
        .cross => pool.mk_cross(slice),
        else => unreachable,
    } catch |err| return map_err(err);
    sp.* -= n;
    self.stack[sp.*] = r;
    sp.* += 1;
    return .ok;
}

pub fn map_err(err: value.Error) error{OutOfMemory}!StepStatus {
    assert(err == error.EvalFailed or err == error.OutOfMemory);
    if (err == error.OutOfMemory) return error.OutOfMemory;
    assert(err == error.EvalFailed);
    return .eval_failed;
}

test "permanent set miss fills frozen leaves and scratch singleton keeps its element key" {
    const testing = std.testing;
    const gpa = testing.allocator;
    var strings: intern.StringPool = undefined;
    try strings.init_in_place(gpa);
    defer strings.deinit(gpa);
    var pool: ValuePool = undefined;
    try pool.init_in_place(gpa, &strings);
    defer pool.deinit();
    const one = try pool.promote(try pool.mk_int(1));
    const two = try pool.promote(try pool.mk_int(2));
    const a = try pool.promote(try pool.mk_set(&.{one}));
    const b = try pool.promote(try pool.mk_set(&.{two}));
    const both = try pool.promote(try pool.mk_set(&.{ one, two }));
    var leaves: packed_row.PackedLeafPool = .{};
    defer leaves.deinit(gpa);
    for ([_]ValueId{ a, b, both }) |v| _ = try leaves.intern_master(gpa, &pool, v);
    const Cache = packed_row.WorkerOpCache;
    var cache: Cache = .{};
    var pctx: PackedExecCtx = .{
        .schema = &.{ .active = true },
        .leaves = &leaves,
        .op_cache = &cache,
    };
    var vm: VmExec = .{};
    defer vm.deinit(gpa);
    for ([_]Op{ .set_cup, .set_diff }) |op| {
        const cop = if (op == .set_cup) Cache.op_cup else Cache.op_diff;
        const lhs = if (op == .set_cup) a else both;
        const expected = if (op == .set_cup) both else a;
        var sp: usize = 2;
        vm.stack[0] = lhs;
        vm.stack[1] = b;
        const st = try exec_binary_set_miss(&vm, op, false, &pctx, &pool, cop, b, &sp);
        try testing.expectEqual(StepStatus.ok, st);
        try testing.expectEqual(1, sp);
        try testing.expectEqual(expected, vm.stack[0]);
        try testing.expectEqual(expected, cache.get(cop, lhs, b).?);
    }
    const scratch = try pool.mk_set_sorted(.scratch, &.{two});
    try testing.expect(ValuePool.is_scratch(scratch));
    var sp: usize = 2;
    vm.stack[0] = a;
    vm.stack[1] = scratch;
    const st = try exec_binary_set_cached(&vm, .set_cup, false, &pctx, &pool, a, scratch, &sp);
    try testing.expectEqual(StepStatus.ok, st.?);
    try testing.expectEqual(both, cache.get(Cache.op_cup_elem, a, two).?);
    pctx.op_cache = null;
    sp = 2;
    const uncached = try exec_binary_set_cached(&vm, .set_diff, false, &pctx, &pool, both, b, &sp);
    try testing.expectEqual(null, uncached);
}
