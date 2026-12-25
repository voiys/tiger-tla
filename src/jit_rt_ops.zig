//! Tier-A direct C-ABI helpers and `jit_op_pair_loop`/`jit_op_mk_tuple2` for the native JIT.
//! Re-exported from `jit_rt.zig` so callers keep importing `jit_rt.*`.
const std = @import("std");
const assert = std.debug.assert;
const general_ir = @import("general_ir.zig");
const packed_row = @import("packed_row.zig");
const rt = @import("jit_rt.zig");
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");

const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const Inst = general_ir.Inst;
const Op = general_ir.Op;
const VmExec = general_ir.VmExec;
const RunCtx = VmExec.RunCtx;
const JitCtx = rt.JitCtx;
const none: ValueId = value.none;
const err_hi: u64 = rt.err_hi;

pub fn jit_val_of_leaf(ctx: *JitCtx, lid: u32) callconv(.c) u32 {
    const rc: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    const pctx = rc.packed_ctx.?;
    assert(lid != packed_row.leaf_none);
    assert(ctx.rc_ptr != 0);
    return packed_row.WorkerLeafBuf.val_of(pctx.leaves, pctx.wbuf, lid);
}

pub fn jit_intern_leaf(ctx: *JitCtx, val: u32, vi: u32) callconv(.c) u64 {
    const rc: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    const pctx = rc.packed_ctx.?;
    assert(val != none);
    assert(vi < pctx.schema.n_vars);
    const lid = pctx.interner.?.intern_leaf(rc.pool, val) catch |err| {
        return rt.fail_pack_u64(ctx, pctx, @intCast(vi), err);
    };
    rt.refresh_perm(ctx, rc.pool);
    ctx.p2l_ptr = @intFromPtr(pctx.leaves.perm_to_leaf.items.ptr);
    ctx.p2l_len = @intCast(pctx.leaves.perm_to_leaf.items.len);
    ctx.global_leaf_vals = @intFromPtr(pctx.leaves.val_ids.items.ptr);
    return lid;
}

pub fn jit_op_eq_slow(ctx: *JitCtx, a: u32, b: u32) callconv(.c) u64 {
    const rc: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    assert(a != none);
    assert(b != none);
    const pool = rc.pool;
    const eq = pool.value_eq(a, b) catch |err| return rt.fail_u64(ctx, err);
    rt.refresh_perm(ctx, pool);
    return @intFromBool(eq);
}

pub fn jit_op_arith_slow(ctx: *JitCtx, op_u32: u32, a: u32, b: u32) callconv(.c) u64 {
    const rc: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    assert(a != none);
    assert(b != none);
    const op: Op = @fromBackingInt(@intCast(op_u32));
    const fn_id: stdlib.Fn = switch (op) {
        .lt => .lt,
        .le => .le,
        .gt => .gt,
        .ge => .ge,
        .add => .plus,
        .sub => .minus,
        .mul => .times,
        .div_floor => .div_floor,
        .mod_op => .mod_op,
        .pow_op => .pow_op,
        .dot_dot => .dot_dot,
        else => unreachable,
    };
    const r = stdlib.arith(rc.pool, fn_id, a, b) catch |err| return rt.fail_u64(ctx, err);
    rt.refresh_perm(ctx, rc.pool);
    return r;
}

pub fn jit_op_neg_slow(ctx: *JitCtx, v: u32) callconv(.c) u64 {
    const rc: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    assert(v != none);
    assert(ctx.rc_ptr != 0);
    const r = stdlib.negate(rc.pool, v) catch |err| return rt.fail_u64(ctx, err);
    rt.refresh_perm(ctx, rc.pool);
    return r;
}

pub fn jit_op_field_access(ctx: *JitCtx, rec: u32, fi: u32) callconv(.c) u64 {
    const rc: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    assert(rec != none);
    assert(fi < rc.model.field_names.len);
    const pool = rc.pool;
    const fname = rc.model.field_names[fi];
    if (pool.record_field_fast(rec, fname)) |v| return v;
    if (pool.tag(rec) == .lazy_fcn) {
        ctx.outcome_tag = rt.out_fallback;
        return err_hi;
    }
    const key = pool.mk_str(fname) catch |err| return rt.fail_u64(ctx, err);
    const r = pool.fcn_apply(rec, key) catch |err| return rt.fail_u64(ctx, err);
    rt.refresh_perm(ctx, pool);
    return r;
}

pub fn jit_op_fcn_apply1(ctx: *JitCtx, f: u32, arg: u32) callconv(.c) u64 {
    const rc: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    assert(f != none);
    assert(arg != none);
    const pool = rc.pool;
    if (pool.fcn_apply_fast(f, arg)) |v| return v;
    if (pool.tag(f) == .lazy_fcn) {
        ctx.outcome_tag = rt.out_fallback;
        return err_hi;
    }
    const r = pool.fcn_apply(f, arg) catch |err| return rt.fail_u64(ctx, err);
    rt.refresh_perm(ctx, pool);
    return r;
}

pub fn jit_op_fcn_apply2(ctx: *JitCtx, f: u32, k1: u32, k2: u32) callconv(.c) u64 {
    const rc: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    assert(f != none);
    assert(k1 != none);
    const pool = rc.pool;
    if (pool.fcn_apply_pair_fast(f, k1, k2)) |v| return v;
    if (pool.tag(f) == .lazy_fcn) {
        ctx.outcome_tag = rt.out_fallback;
        return err_hi;
    }
    const tup = pool.mk_tuple(&.{ k1, k2 }) catch |err| return rt.fail_u64(ctx, err);
    const r = pool.fcn_apply(f, tup) catch |err| return rt.fail_u64(ctx, err);
    rt.refresh_perm(ctx, pool);
    return r;
}

pub fn jit_op_membership(ctx: *JitCtx, want_in_u32: u32, x: u32, s: u32) callconv(.c) u64 {
    const rc: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    assert(x != none);
    assert(s != none);
    const pool = rc.pool;
    const want_in = want_in_u32 != 0;
    const es = pool.get(s);
    switch (es.tag) {
        .set_enum => if (es.b == 0 and es.deep) {
            if (pool.get(x).deep) {
                const has = pool.bsearch_set_enum_deep(s, es.n, x) catch |err|
                    return rt.fail_u64(ctx, err);
                return @intFromBool(has == want_in);
            }
        },
        .interval => {
            const ev = pool.get(x);
            if (ev.tag == .int_v) {
                const yes = ev.i >= es.i and ev.i <= pool.interval_hi(s);
                return @intFromBool(yes == want_in);
            }
        },
        .inf_nat => {
            const ev = pool.get(x);
            if (ev.tag == .int_v) return @intFromBool((ev.i >= 0) == want_in);
        },
        .inf_int, .inf_real => {
            if (pool.get(x).tag == .int_v) return @intFromBool(want_in);
        },
        .inf_string => {
            if (pool.get(x).tag == .str_v) return @intFromBool(want_in);
        },
        .lazy_fcn => {
            ctx.outcome_tag = rt.out_fallback;
            return err_hi;
        },
        else => {},
    }
    if (VmExec.try_inline_contains(pool, s, x)) |yes| return @intFromBool(yes == want_in);
    const fast = pool.try_fast_contains(s, x) catch |err| return rt.fail_u64(ctx, err);
    if (fast) |yes| {
        rt.refresh_perm(ctx, pool);
        return @intFromBool(yes == want_in);
    }
    const base = pool.mem_begin(s, x) catch |err| return rt.fail_u64(ctx, err);
    const step = pool.mem_step(base, null) catch |err| return rt.fail_u64(ctx, err);
    rt.refresh_perm(ctx, pool);
    return switch (step) {
        .done => |yes| @intFromBool(yes == want_in),
        .filter => blk: {
            value.truncate_list(&pool.mem_stack, base);
            ctx.outcome_tag = rt.out_fallback;
            break :blk err_hi;
        },
    };
}

pub fn jit_op_pair_in_set(
    ctx: *JitCtx,
    want_in_u32: u32,
    a: u32,
    b: u32,
    s: u32,
) callconv(.c) u64 {
    const rc: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    assert(a != none);
    assert(b != none);
    assert(s != none);
    const pool = rc.pool;
    const want_in = want_in_u32 != 0;
    const fast = pool.pair_contains_fast(s, a, b) catch |err| return rt.fail_u64(ctx, err);
    if (fast) |yes| {
        rt.refresh_perm(ctx, pool);
        return @intFromBool(yes == want_in);
    }
    const tup = pool.mk_tuple(&.{ a, b }) catch |err| return rt.fail_u64(ctx, err);
    rt.refresh_perm(ctx, pool);
    return jit_op_membership(ctx, want_in_u32, tup, s);
}

pub fn jit_op_in_domain(ctx: *JitCtx, want_in_u32: u32) callconv(.c) u32 {
    const vm: *VmExec = @ptrFromInt(ctx.vm_ptr);
    const rc: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    var sp: usize = (ctx.sp_ptr - ctx.stack_base) >> 2;
    assert(sp >= 2);
    assert(ctx.vm_ptr != 0);
    const res = vm.exec_in_domain_jit(want_in_u32 != 0, rc.pool, &sp) catch {
        ctx.outcome_tag = rt.out_oom;
        return 1;
    };
    ctx.sp_ptr = ctx.stack_base + sp * @sizeOf(ValueId);
    rt.refresh_perm(ctx, rc.pool);
    return rt.status_to_u32(ctx, res);
}

inline fn try_op_cache_hit(
    vm: *VmExec,
    rc: *const RunCtx,
    op: Op,
    flags: u8,
    sp: usize,
) ?ValueId {
    assert(sp >= 2);
    assert(flags <= 1);
    if (op != .set_cup and op != .set_diff) return null;
    const a = vm.stack[sp - 2];
    const b = vm.stack[sp - 1];
    if (ValuePool.is_scratch(a) or ValuePool.is_scratch(b)) return null;
    const pctx = rc.packed_ctx orelse return null;
    const oc = pctx.op_cache orelse return null;
    const cop: u8 = if (flags == 1)
        (if (op == .set_cup)
            packed_row.WorkerOpCache.op_cup_elem
        else
            packed_row.WorkerOpCache.op_diff_elem)
    else
        (if (op == .set_cup)
            packed_row.WorkerOpCache.op_cup
        else
            packed_row.WorkerOpCache.op_diff);
    return oc.get(cop, a, b);
}

pub fn jit_op_binary_stdlib(ctx: *JitCtx, op_u32: u32) callconv(.c) u32 {
    const vm: *VmExec = @ptrFromInt(ctx.vm_ptr);
    const rc: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    var sp: usize = (ctx.sp_ptr - ctx.stack_base) >> 2;
    assert(sp >= 2);
    assert(rc.pool.empty_set != none);
    const op: Op = @fromBackingInt(@intCast(op_u32 & 0xFF));
    const flags: u8 = @truncate(op_u32 >> 8);
    if (flags <= 1) {
        if (try_op_cache_hit(vm, rc, op, flags, sp)) |hit| {
            vm.stack[sp - 2] = hit;
            ctx.sp_ptr = ctx.stack_base + (sp - 1) * @sizeOf(ValueId);
            return 0;
        }
    }
    const st = vm.exec_binary_stdlib_jit(op, flags, rc, rc.pool, &sp);
    ctx.sp_ptr = ctx.stack_base + sp * @sizeOf(ValueId);
    rt.refresh_perm(ctx, rc.pool);
    return rt.jit_status_to_u32(ctx, st);
}

pub fn jit_op_build(ctx: *JitCtx, inst_bits: u64) callconv(.c) u32 {
    const vm: *VmExec = @ptrFromInt(ctx.vm_ptr);
    const rc: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    const pool = rc.pool;
    const inst: Inst = @bitCast(inst_bits);
    const sp: usize = (ctx.sp_ptr - ctx.stack_base) >> 2;
    assert(ctx.bp <= general_ir.max_vm_loops);
    assert(sp <= general_ir.max_vm_stack);
    return switch (inst.op) {
        .build_begin => blk: {
            if (ctx.bp >= general_ir.max_vm_loops) {
                ctx.outcome_tag = rt.out_fallback;
                break :blk 1;
            }
            ctx.tier_b_used = 1;
            vm.builds[ctx.bp] = .{
                .kind = inst.flags,
                .buf_base = vm.build_buf.items.len,
                .keys_base = vm.build_keys.items.len,
            };
            ctx.bp += 1;
            break :blk 0;
        },
        .build_push_filter, .build_push_val, .build_push_kv => jit_op_build_push(
            ctx,
            vm,
            pool,
            inst,
            sp,
        ),
        .build_end => jit_op_build_end(ctx, vm, pool, sp),
        else => blk: {
            ctx.outcome_tag = rt.out_fallback;
            break :blk 1;
        },
    };
}

fn jit_op_build_push(
    ctx: *JitCtx,
    vm: *VmExec,
    pool: *ValuePool,
    inst: Inst,
    sp_in: usize,
) u32 {
    assert(sp_in >= 1);
    assert(ctx.bp > 0);
    const bgpa = vm.build_gpa orelse pool.gpa;
    vm.build_gpa = bgpa;
    switch (inst.op) {
        .build_push_filter => {
            const sp = sp_in - 1;
            ctx.sp_ptr = ctx.stack_base + sp * @sizeOf(ValueId);
            const bv = vm.stack[sp];
            if (bv > 1) {
                if (pool.tag(bv) != .bool_v) {
                    ctx.outcome_tag = rt.out_eval_failed;
                    return 1;
                }
                if (!pool.bool_of(bv)) return 0;
            } else if (bv == 0) return 0;
            vm.build_buf.append(bgpa, vm.locals[ctx.local_base + inst.a]) catch {
                ctx.outcome_tag = rt.out_oom;
                return 1;
            };
        },
        .build_push_val => {
            const sp = sp_in - 1;
            ctx.sp_ptr = ctx.stack_base + sp * @sizeOf(ValueId);
            vm.build_buf.append(bgpa, vm.stack[sp]) catch {
                ctx.outcome_tag = rt.out_oom;
                return 1;
            };
        },
        .build_push_kv => {
            assert(sp_in >= 2);
            const sp = sp_in - 2;
            ctx.sp_ptr = ctx.stack_base + sp * @sizeOf(ValueId);
            vm.build_keys.append(bgpa, vm.stack[sp]) catch {
                ctx.outcome_tag = rt.out_oom;
                return 1;
            };
            vm.build_buf.append(bgpa, vm.stack[sp + 1]) catch {
                ctx.outcome_tag = rt.out_oom;
                return 1;
            };
        },
        else => unreachable,
    }
    return 0;
}

fn jit_op_build_end(ctx: *JitCtx, vm: *VmExec, pool: *ValuePool, sp: usize) u32 {
    assert(ctx.bp > 0);
    assert(sp <= general_ir.max_vm_stack);
    ctx.bp -= 1;
    const bf = vm.builds[ctx.bp];
    const vals = vm.build_buf.items[bf.buf_base..];
    const keys = vm.build_keys.items[bf.keys_base..];
    const res = switch (bf.kind) {
        0 => if (vals.len == 0) pool.empty_set else pool.mk_set_sorted(.scratch, vals),
        1 => if (vals.len == 0) pool.empty_set else pool.mk_set(vals),
        2 => pool.mk_fcn_sorted(.scratch, keys, vals),
        3 => pool.mk_tuple(vals),
        else => unreachable,
    } catch |err| {
        ctx.outcome_tag = if (err == error.OutOfMemory) rt.out_oom else rt.out_eval_failed;
        return 1;
    };
    value.truncate_list(&vm.build_buf, bf.buf_base);
    value.truncate_list(&vm.build_keys, bf.keys_base);
    if (sp >= general_ir.max_vm_stack) {
        ctx.outcome_tag = rt.out_fallback;
        return 1;
    }
    vm.stack[sp] = res;
    ctx.sp_ptr = ctx.stack_base + (sp + 1) * @sizeOf(ValueId);
    rt.refresh_perm(ctx, pool);
    return 0;
}

pub fn jit_op_unary_val(ctx: *JitCtx, op_u32: u32) callconv(.c) u32 {
    const vm: *VmExec = @ptrFromInt(ctx.vm_ptr);
    const rc: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    var sp: usize = (ctx.sp_ptr - ctx.stack_base) >> 2;
    assert(sp >= 1);
    assert(ctx.vm_ptr != 0);
    const st = vm.exec_unary_val_jit(@fromBackingInt(@intCast(op_u32)), rc.pool, &sp) catch {
        ctx.outcome_tag = rt.out_oom;
        return 1;
    };
    rt.refresh_perm(ctx, rc.pool);
    return rt.status_to_u32(ctx, st);
}

pub fn jit_op_stack_misc(ctx: *JitCtx, inst_bits: u64) callconv(.c) u32 {
    const vm: *VmExec = @ptrFromInt(ctx.vm_ptr);
    const rc: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    const inst: Inst = @bitCast(inst_bits);
    var sp: usize = (ctx.sp_ptr - ctx.stack_base) >> 2;
    assert(sp <= general_ir.max_vm_stack);
    assert(ctx.vm_ptr != 0);
    const st = vm.exec_stack_misc_jit(rc, inst, &sp);
    ctx.sp_ptr = ctx.stack_base + sp * @sizeOf(ValueId);
    rt.refresh_perm(ctx, rc.pool);
    return rt.jit_status_to_u32(ctx, st);
}

inline fn try_call_memo_inner(comptime primed: bool, ctx: *JitCtx, def_id: u32) u32 {
    const vm: *VmExec = @ptrFromInt(ctx.vm_ptr);
    const rc: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    var sp: usize = (ctx.sp_ptr - ctx.stack_base) >> 2;
    assert(sp <= general_ir.max_vm_stack);
    assert(def_id < rc.model.rec_defs.len);
    if (primed) {
        if (ctx.primed_depth != 0) return 1;
    } else if (vm.skip_top_rec_memo) {
        if (ctx.st_inited == 0) return 1;
        const st: *const VmExec.VmState = @ptrFromInt(ctx.st_ptr);
        if (st.call_depth == 0) return 1;
    }
    const maybe_hit = (if (primed)
        vm.try_rec_memo_hit_jit_primed(rc, @intCast(def_id), &sp)
    else
        vm.try_rec_memo_hit_jit(rc, @intCast(def_id), &sp)) catch {
        ctx.outcome_tag = rt.out_oom;
        return 2;
    };
    const hit = maybe_hit orelse return 1;
    ctx.sp_ptr = ctx.stack_base + sp * @sizeOf(ValueId);
    if (rc.model.rec_defs[def_id].arity == 0 and def_id < 64) {
        if (primed) {
            if (rc.acts == null and !rc.enabled_plain and rc.enabled_vars == null) {
                vm.call0_primed_vals[def_id] = hit;
                vm.jit_call0_primed_mask |= (@as(u64, 1) << @intCast(def_id));
            }
        } else if (ctx.primed_depth == 0) {
            vm.call0_vals[def_id] = hit;
            ctx.call0_mask |= (@as(u64, 1) << @intCast(def_id));
        }
    }
    rt.refresh_perm(ctx, rc.pool);
    return 0;
}

pub fn jit_try_call_memo(ctx: *JitCtx, def_id: u32) callconv(.c) u32 {
    return try_call_memo_inner(false, ctx, def_id);
}

pub fn jit_try_call_memo_primed(ctx: *JitCtx, def_id: u32) callconv(.c) u32 {
    return try_call_memo_inner(true, ctx, def_id);
}

pub fn jit_op_eval_enabled(ctx: *JitCtx, inst_bits: u64, abs_pc: u32) callconv(.c) u32 {
    const vm: *VmExec = @ptrFromInt(ctx.vm_ptr);
    const rc: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    const inst: Inst = @bitCast(inst_bits);
    var sp: usize = (ctx.sp_ptr - ctx.stack_base) >> 2;
    assert(sp <= general_ir.max_vm_stack);
    assert(abs_pc < rc.spans.len);
    const st = vm.exec_eval_enabled_jit(rc, inst, abs_pc, &sp) catch {
        ctx.outcome_tag = rt.out_oom;
        return 1;
    };
    ctx.sp_ptr = ctx.stack_base + sp * @sizeOf(ValueId);
    rt.refresh_perm(ctx, rc.pool);
    if (rc.packed_ctx) |pctx| {
        ctx.global_leaf_vals = @intFromPtr(pctx.leaves.val_ids.items.ptr);
        if (pctx.interner != null) {
            ctx.p2l_ptr = @intFromPtr(pctx.leaves.perm_to_leaf.items.ptr);
            ctx.p2l_len = @intCast(pctx.leaves.perm_to_leaf.items.len);
        }
    }
    return rt.status_to_u32(ctx, st);
}

pub fn jit_op_load_var(ctx: *JitCtx, inst_bits: u64) callconv(.c) u32 {
    const vm: *VmExec = @ptrFromInt(ctx.vm_ptr);
    const rc: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    const inst: Inst = @bitCast(inst_bits);
    if (ctx.nxt_copied == 0 and
        (inst.op == .load_nxt_var or inst.op == .eq_cur_nxt_var or
            inst.op == .eq_nxt_var_except1 or inst.flags != 0))
    {
        rt.ensure_nxt_copied(ctx);
    }
    const st = rt.ensure_st(ctx);
    st.sp = (ctx.sp_ptr - ctx.stack_base) >> 2;
    st.nxt_packed_mask = ctx.nxt_packed_mask;
    assert(st.sp <= general_ir.max_vm_stack);
    assert(ctx.vm_ptr != 0);
    const res = vm.exec_var_load_jit(rc, inst, st);
    ctx.sp_ptr = ctx.stack_base + st.sp * @sizeOf(ValueId);
    rt.refresh_perm(ctx, rc.pool);
    return rt.jit_status_to_u32(ctx, res);
}

/// Zero-sync Tier A helper for `.pair_quant_init` and `.pair_iter_push`.
/// `slot_flags`: bits 0..15 = local slot, bit 16 = `is_forall`, bit 17 = `yield_pair`.
/// Returns 0 = started, 1 = empty, 2 = error/fallback (`ctx.outcome_tag` populated).
pub fn jit_op_pair_loop(
    ctx: *JitCtx,
    edges: u32,
    key: u32,
    slot_flags: u32,
) callconv(.c) u32 {
    const vm: *VmExec = @ptrFromInt(ctx.vm_ptr);
    const rc: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    const pool = rc.pool;
    assert(edges != none);
    assert(key != none);
    assert(ctx.lp <= general_ir.max_vm_loops);
    assert((slot_flags >> 18) == 0);
    var lp: usize = ctx.lp;
    const slot_a: u16 = @intCast(slot_flags & 0xFFFF);
    const is_forall = ((slot_flags >> 16) & 1) != 0;
    const yield_pair = ((slot_flags >> 17) & 1) != 0;
    if (is_forall) assert(!yield_pair);
    const slot: u16 = @intCast(ctx.local_base + slot_a);
    const res = vm.start_pair_loop_pub(
        pool,
        edges,
        key,
        slot,
        is_forall,
        yield_pair,
        &lp,
    ) catch {
        ctx.outcome_tag = rt.out_oom;
        return 2;
    };
    ctx.lp = @intCast(lp);
    rt.refresh_perm(ctx, pool);
    return switch (res) {
        .started => 0,
        .empty => 1,
        .fallback => blk: {
            ctx.outcome_tag = rt.out_fallback;
            break :blk 2;
        },
        .eval_failed => blk: {
            ctx.outcome_tag = rt.out_eval_failed;
            break :blk 2;
        },
    };
}

/// Fast Tier A helper for `.mk_tuple` of arity 2 (`<<a, b>>`).
pub fn jit_op_mk_tuple2(ctx: *JitCtx, a: u32, b: u32) callconv(.c) u64 {
    const rc: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    assert(a != none);
    assert(b != none);
    const id = rc.pool.mk_tuple2_scratch(a, b) catch |err| return rt.fail_u64(ctx, err);
    rt.refresh_perm(ctx, rc.pool);
    return id;
}
