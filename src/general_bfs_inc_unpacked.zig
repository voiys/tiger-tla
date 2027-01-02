//! Shared incremental-check primitives, set-grow checks, and unpacked clause checks.
const ast = @import("ast.zig");
const std = @import("std");
const assert = std.debug.assert;
const eval = @import("eval.zig");
const general_ir = @import("general_ir.zig");
const packed_row = @import("packed_row.zig");
const rej_cache_mod = @import("general_bfs_rej_cache.zig");
const value = @import("value.zig");

const ValueId = value.ValueId;
const ModelEnv = eval.ModelEnv;
const none = value.none;

pub const IncCheckOutcome = enum(u8) { hold, violated, fallback };

pub const PackedEntryInfo = struct { entry: u32, use_packed: bool };

pub inline fn outcome_from_bool(res: general_ir.EvalBoolResult) IncCheckOutcome {
    return switch (res) {
        .ok => |b| if (b) .hold else .violated,
        .fallback, .eval_failed => .fallback,
    };
}

/// `v \in set` for an incremental check; null when it cannot be decided (callers fall back).
pub inline fn set_mem_or_null(
    pool: *value.ValuePool,
    v: ValueId,
    set: ValueId,
) error{OutOfMemory}!?bool {
    assert(v != none);
    assert(set != none);
    return packed_row.fast_set_mem(pool, v, set) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return null,
    };
}

pub inline fn slot_key_or_null(
    schema: *const packed_row.PackedSchema,
    pool: *value.ValuePool,
    node_idx: u16,
    i: u16,
) error{OutOfMemory}!?ValueId {
    return schema.slot_key_val(pool, node_idx, i) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return null,
    };
}

pub inline fn packed_clause_single_pc(
    pctx: *const general_ir.PackedExecCtx,
    clause_id: u32,
    fallback_pc: u32,
) PackedEntryInfo {
    assert(pctx.schema.active);
    assert(fallback_pc != general_ir.invalid_pc);
    if (pctx.code != null) {
        if (pctx.pcode) |pc| {
            if (clause_id < pc.clause_single_entries.len and
                pc.clause_single_entries[clause_id] != general_ir.invalid_pc)
            {
                return .{ .entry = pc.clause_single_entries[clause_id], .use_packed = true };
            }
        }
    }
    return .{ .entry = fallback_pc, .use_packed = false };
}

pub fn eval_packed_with_locals(
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    pctx: *general_ir.PackedExecCtx,
    pc_info: PackedEntryInfo,
    locals: []const ValueId,
) error{OutOfMemory}!general_ir.EvalBoolResult {
    assert(pctx.schema.active);
    assert(locals.len <= 2);
    var saved_code: ?[]const general_ir.Inst = null;
    var saved_spans: ?[]const ast.NodeId = null;
    if (!pc_info.use_packed and pctx.code != null) {
        saved_code = pctx.code;
        saved_spans = pctx.spans;
        pctx.code = null;
        pctx.spans = null;
    }
    defer if (saved_code != null) {
        pctx.code = saved_code;
        pctx.spans = saved_spans;
    };
    return vm.eval_bool_with_locals(&env.compiled, pc_info.entry, env, &.{}, pctx, locals);
}

pub fn is_sorted_set_subset(
    pool: *value.ValuePool,
    sub_id: ValueId,
    sup_id: ValueId,
) error{OutOfMemory}!?bool {
    assert(sub_id != none);
    assert(sup_id != none);
    assert(pool.empty_set != none);
    if (sub_id == sup_id) return true;
    const se = pool.get(sub_id);
    const te = pool.get(sup_id);
    if (se.tag != .set_enum or te.tag != .set_enum or se.b != 0 or te.b != 0) return null;
    if (se.n > te.n) return false;
    if (se.n == 0) return true;
    var si: u32 = 0;
    var ti: u32 = 0;
    while (si < se.n and ti < te.n) {
        const sv = pool.kid(sub_id, si);
        const tv = pool.kid(sup_id, ti);
        if (sv == tv) {
            si += 1;
            ti += 1;
            continue;
        }
        const c = pool.value_cmp(sv, tv) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return null,
        };
        if (c == .eq) {
            si += 1;
            ti += 1;
        } else if (c == .gt) {
            ti += 1;
        } else {
            return false;
        }
    }
    return si == se.n;
}

pub fn resolve_packed_leaf_val(
    pctx: *const general_ir.PackedExecCtx,
    lid: packed_row.LeafId,
) ?ValueId {
    assert(pctx.schema.active);
    assert(pctx.leaves.val_ids.items.len == pctx.leaves.val_fps.items.len);
    if (lid == packed_row.leaf_none) return null;
    if (pctx.leaves.is_shared_leaf(lid)) {
        return packed_row.WorkerLeafBuf.val_of_opt(pctx.leaves, pctx.wbuf, lid);
    }
    const wb = pctx.wbuf orelse return null;
    const li: usize = lid & packed_row.leaf_idx_mask;
    if ((lid & packed_row.ephem_leaf_bit) != 0) {
        if (li >= wb.ephem_live_vals.items.len) return null;
        return wb.ephem_live_vals.items[li];
    }
    if (li >= wb.live_epochs.items.len or wb.live_epochs.items[li] != wb.cur_epoch) return null;
    return wb.live_vals.items[li];
}

fn eval_set_grow_elem(
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    t_row: []const ValueId,
    pctx: ?*general_ir.PackedExecCtx,
    clause_id: u32,
    cl: general_ir.CompiledInvClause,
    elem: ValueId,
    elem_memo: ?*const rej_cache_mod.SetGrowElemMemo,
) error{OutOfMemory}!IncCheckOutcome {
    assert(elem != none);
    assert(cl.kind == .forall_set_grow);
    assert(cl.single_entry != general_ir.invalid_pc);
    if (elem_memo) |memo| {
        if (memo.contains(clause_id, elem)) return .hold;
    }
    if (cl.dom1 != none) {
        const excl = (try set_mem_or_null(&env.pool, elem, cl.dom1)) orelse return .fallback;
        if (excl) return .hold;
    }
    const res = if (pctx) |pc| blk: {
        const info = packed_clause_single_pc(pc, clause_id, cl.single_entry);
        break :blk try eval_packed_with_locals(vm, env, pc, info, &.{elem});
    } else try vm.eval_bool_with_locals(
        &env.compiled,
        cl.single_entry,
        env,
        t_row,
        null,
        &.{elem},
    );
    const out = outcome_from_bool(res);
    if (out == .hold) {
        if (elem_memo) |memo| memo.put_hold(clause_id, elem);
    }
    return out;
}

pub fn eval_set_grow_diff(
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    t_row: []const ValueId,
    pctx: ?*general_ir.PackedExecCtx,
    sv: ValueId,
    tv: ValueId,
    clause_id: u32,
    cl: general_ir.CompiledInvClause,
    elem_memo: ?*const rej_cache_mod.SetGrowElemMemo,
) error{OutOfMemory}!IncCheckOutcome {
    assert(sv != none);
    assert(tv != none);
    assert(cl.kind == .forall_set_grow);
    if (sv == tv) return .hold;
    const pool = &env.pool;
    const se = pool.get(sv);
    const te = pool.get(tv);
    if (se.tag != .set_enum or te.tag != .set_enum or se.b != 0 or te.b != 0) return .fallback;
    if (se.n > te.n) return .fallback;
    var si: u32 = 0;
    var ti: u32 = 0;
    while (ti < te.n) {
        const te_v = pool.kid(tv, ti);
        if (si < se.n) {
            const se_v = pool.kid(sv, si);
            if (se_v == te_v) {
                si += 1;
                ti += 1;
                continue;
            }
            const c = pool.value_cmp(se_v, te_v) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return .fallback,
            };
            if (c == .eq) {
                si += 1;
                ti += 1;
                continue;
            }
            if (c == .lt) return .fallback;
        }
        const r = try eval_set_grow_elem(vm, env, t_row, pctx, clause_id, cl, te_v, elem_memo);
        ti += 1;
        if (r != .hold) return r;
    }
    return if (si == se.n) .hold else .fallback;
}

fn same_unpacked_domain(pool: *const value.ValuePool, a: ValueId, b: ValueId) bool {
    assert(a != none);
    assert(b != none);
    assert(pool.empty_set != none);
    const ea = pool.get(a);
    const eb = pool.get(b);
    if (ea.tag != eb.tag or ea.n != eb.n) return false;
    return switch (ea.tag) {
        .tuple => true,
        .record, .fcn => std.mem.eql(
            u32,
            pool.kids_slice(a)[0..ea.n],
            pool.kids_slice(b)[0..eb.n],
        ),
        else => false,
    };
}

inline fn unpacked_val_offset(tag: value.Tag, n: u32) usize {
    assert(tag == .tuple or tag == .record or tag == .fcn);
    assert(n <= std.math.maxInt(u32));
    return if (tag == .tuple) 0 else @intCast(n);
}

fn unpacked_key_val(pool: *value.ValuePool, fvid: ValueId, idx: u32) value.Error!ValueId {
    assert(fvid != none);
    const e = pool.get(fvid);
    assert(idx < e.n);
    return switch (e.tag) {
        .tuple => pool.mk_int(@as(i64, idx) + 1),
        .record => pool.mk_str(pool.kid(fvid, idx)),
        .fcn => pool.kid(fvid, idx),
        else => unreachable,
    };
}

/// Key `idx` of the unpacked function/record `fvid`; null when it cannot be formed.
fn key_or_null(pool: *value.ValuePool, fvid: ValueId, idx: u32) error{OutOfMemory}!?ValueId {
    assert(fvid != none);
    assert(idx < pool.get(fvid).n);
    return unpacked_key_val(pool, fvid, idx) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return null,
    };
}

inline fn eval_unpacked_entry(
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    t_row: []const ValueId,
    cl: general_ir.CompiledInvClause,
    comptime is_fcn_set: bool,
    tv: ValueId,
    fvid: ValueId,
    idx: u32,
    dom: ValueId,
    prefix_key: ?ValueId,
) error{OutOfMemory}!IncCheckOutcome {
    const pool = &env.pool;
    if (is_fcn_set) {
        const m = (try set_mem_or_null(pool, tv, cl.range_set)) orelse return .fallback;
        return if (m) .hold else .violated;
    }
    const kv = (try key_or_null(pool, fvid, idx)) orelse return .fallback;
    const in_d = (try set_mem_or_null(pool, kv, dom)) orelse return .fallback;
    if (!in_d) return .hold;
    const pair = if (prefix_key) |pk| [_]ValueId{ pk, kv } else [_]ValueId{ kv, none };
    const locals: []const ValueId = if (prefix_key != null) pair[0..2] else pair[0..1];
    return outcome_from_bool(
        try vm.eval_bool_with_locals(&env.compiled, cl.single_entry, env, t_row, null, locals),
    );
}

fn eval_clause_1d_unpacked(
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    s_row: []const ValueId,
    t_row: []const ValueId,
    cl: general_ir.CompiledInvClause,
) error{OutOfMemory}!IncCheckOutcome {
    assert(cl.kind == .fcn_set1 or cl.kind == .forall_fcn1);
    assert(cl.target_var < t_row.len);
    assert(s_row.len == t_row.len);
    const pool = &env.pool;
    const sf = s_row[cl.target_var];
    const tf = t_row[cl.target_var];
    if (sf == tf) return .hold;
    if (!same_unpacked_domain(pool, sf, tf)) return .fallback;
    const ef = pool.get(tf);
    const off = unpacked_val_offset(ef.tag, ef.n);
    const sk = pool.kids_slice(sf);
    const tk = pool.kids_slice(tf);
    var i: u32 = 0;
    while (i < ef.n) : (i += 1) {
        const tv = tk[off + i];
        if (tv == sk[off + i]) continue;
        const r = if (cl.kind == .fcn_set1)
            try eval_unpacked_entry(vm, env, t_row, cl, true, tv, tf, i, none, null)
        else
            try eval_unpacked_entry(vm, env, t_row, cl, false, tv, tf, i, cl.dom1, null);
        if (r != .hold) return r;
    }
    return .hold;
}

fn eval_clause_2d_unpacked(
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    s_row: []const ValueId,
    t_row: []const ValueId,
    cl: general_ir.CompiledInvClause,
) error{OutOfMemory}!IncCheckOutcome {
    assert(cl.kind == .fcn_set2 or cl.kind == .forall_fcn2);
    assert(cl.target_var < t_row.len);
    assert(s_row.len == t_row.len);
    const pool = &env.pool;
    const sf = s_row[cl.target_var];
    const tf = t_row[cl.target_var];
    if (sf == tf) return .hold;
    if (!same_unpacked_domain(pool, sf, tf)) return .fallback;
    const ef = pool.get(tf);
    const off1 = unpacked_val_offset(ef.tag, ef.n);
    var i: u32 = 0;
    while (i < ef.n) : (i += 1) {
        const s_in = pool.kid(sf, @intCast(off1 + i));
        const t_in = pool.kid(tf, @intCast(off1 + i));
        if (s_in == t_in) continue;
        if (!same_unpacked_domain(pool, s_in, t_in)) return .fallback;
        const r = try eval_clause_2d_inner(vm, env, t_row, cl, tf, i, s_in, t_in);
        if (r != .hold) return r;
    }
    return .hold;
}

fn eval_clause_2d_inner(
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    t_row: []const ValueId,
    cl: general_ir.CompiledInvClause,
    tf: ValueId,
    i: u32,
    s_in: ValueId,
    t_in: ValueId,
) error{OutOfMemory}!IncCheckOutcome {
    assert(s_in != none);
    assert(t_in != none);
    assert(cl.kind == .fcn_set2 or cl.kind == .forall_fcn2);
    const pool = &env.pool;
    const ei = pool.get(t_in);
    const off2 = unpacked_val_offset(ei.tag, ei.n);
    var k1: ValueId = none;
    if (cl.kind == .forall_fcn2) {
        k1 = (try key_or_null(pool, tf, i)) orelse return .fallback;
        const d1 = (try set_mem_or_null(pool, k1, cl.dom1)) orelse return .fallback;
        if (!d1) return .hold;
    }
    var j: u32 = 0;
    while (j < ei.n) : (j += 1) {
        const tv = pool.kid(t_in, @intCast(off2 + j));
        if (tv == pool.kid(s_in, @intCast(off2 + j))) continue;
        const r = if (cl.kind == .fcn_set2)
            try eval_unpacked_entry(vm, env, t_row, cl, true, tv, t_in, j, none, null)
        else
            try eval_unpacked_entry(vm, env, t_row, cl, false, tv, t_in, j, cl.dom2, k1);
        if (r != .hold) return r;
    }
    return .hold;
}

pub fn unpacked_dirty_mask(
    s_row: []const ValueId,
    t_row: []const ValueId,
    pins_action: ?general_ir.CompiledAction,
) u64 {
    assert(s_row.len == t_row.len);
    const base: u64 = if (pins_action) |pa|
        (if (pa.masks_closed) (pa.write_mask | pa.read_nxt_mask) else std.math.maxInt(u64))
    else
        std.math.maxInt(u64);
    assert(s_row.len <= std.math.maxInt(u32));
    if (s_row.len > 64) return base;
    var dirty: u64 = 0;
    for (s_row, t_row, 0..) |sv, tv, v| {
        const bit = @as(u64, 1) << @intCast(v);
        if ((base & bit) != 0 and sv != tv) dirty |= bit;
    }
    return dirty;
}

fn eval_clause_set_grow_unpacked(
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    s_row: []const ValueId,
    t_row: []const ValueId,
    dirty: u64,
    cl: general_ir.CompiledInvClause,
) error{OutOfMemory}!IncCheckOutcome {
    assert(cl.kind == .forall_set_grow);
    assert(cl.target_var < t_row.len);
    assert(s_row.len == t_row.len);
    var om = cl.other_read_mask & dirty;
    while (om != 0) {
        const w: usize = @intCast(@ctz(om));
        om &= om - 1;
        if (w >= t_row.len) return .fallback;
        const ok = (try is_sorted_set_subset(&env.pool, s_row[w], t_row[w])) orelse
            return .fallback;
        if (!ok) return .fallback;
    }
    return eval_set_grow_diff(
        vm,
        env,
        t_row,
        null,
        s_row[cl.target_var],
        t_row[cl.target_var],
        0,
        cl,
        null,
    );
}

pub fn eval_clauses_unpacked(
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    ci: general_ir.CompiledPred,
    s_row: []const ValueId,
    t_row: []const ValueId,
    dirty: u64,
) error{OutOfMemory}!IncCheckOutcome {
    assert(ci.clause_len > 0);
    assert(s_row.len == t_row.len);
    const clauses = env.compiled.inv_clauses[ci.clause_start..][0..ci.clause_len];
    for (clauses) |cl| {
        if ((dirty & cl.read_cur_mask) == 0) continue;
        const special: IncCheckOutcome = switch (cl.kind) {
            .general, .subset_univ, .forall_pair => .fallback,
            .fcn_set1 => try eval_clause_1d_unpacked(vm, env, s_row, t_row, cl),
            .fcn_set2 => try eval_clause_2d_unpacked(vm, env, s_row, t_row, cl),
            .forall_fcn1 => if ((dirty & cl.other_read_mask) == 0 and
                @popCount(cl.target_mask) <= 1)
                try eval_clause_1d_unpacked(vm, env, s_row, t_row, cl)
            else
                .fallback,
            .forall_fcn2 => if ((dirty & cl.other_read_mask) == 0)
                try eval_clause_2d_unpacked(vm, env, s_row, t_row, cl)
            else
                .fallback,
            .forall_set_grow => try eval_clause_set_grow_unpacked(vm, env, s_row, t_row, dirty, cl),
        };
        if (special == .hold) continue;
        if (special == .violated) return .violated;
        const r = outcome_from_bool(
            try vm.eval_bool_memo(&env.compiled, cl.entry, env, t_row, cl.read_cur_mask),
        );
        if (r != .hold) return r;
    }
    return .hold;
}
