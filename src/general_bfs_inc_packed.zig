//! Packed incremental invariant-clause evaluation helpers.
const ast = @import("ast.zig");
const std = @import("std");
const assert = std.debug.assert;
const dispatch = @import("general_bfs_dispatch.zig");
const eval = @import("eval.zig");
const general_ir = @import("general_ir.zig");
const inc_base = @import("general_bfs_inc_unpacked.zig");
const packed_row = @import("packed_row.zig");
const value = @import("value.zig");

const ValueId = value.ValueId;
const ModelEnv = eval.ModelEnv;
const none = value.none;
const LeafPredEntry = dispatch.LeafPredEntry;
const LeafPredCache = dispatch.LeafPredCache;
const node_all_direct_leaves = dispatch.node_all_direct_leaves;

pub const IncCheckOutcome = inc_base.IncCheckOutcome;
const PackedEntryInfo = inc_base.PackedEntryInfo;
const outcome_from_bool = inc_base.outcome_from_bool;
const set_mem_or_null = inc_base.set_mem_or_null;
const slot_key_or_null = inc_base.slot_key_or_null;
const packed_clause_single_pc = inc_base.packed_clause_single_pc;
const eval_packed_with_locals = inc_base.eval_packed_with_locals;
const clauses_mod = @import("general_ir_packed_clauses.zig");

inline fn check_leaf_in_range(
    pool: *value.ValuePool,
    leaves: *const packed_row.PackedLeafPool,
    wbuf: ?*const packed_row.WorkerLeafBuf,
    range_cache: ?*const packed_row.LeafRangeCache,
    cl: general_ir.CompiledInvClause,
    lid: packed_row.LeafId,
) error{OutOfMemory}!IncCheckOutcome {
    assert(cl.range_set != none);
    assert(lid != packed_row.leaf_none);
    if (range_cache) |rc| {
        switch (rc.query(cl.range_cache_idx, lid)) {
            packed_row.LeafRangeCache.is_member => return .hold,
            packed_row.LeafRangeCache.not_member => return .violated,
            packed_row.LeafRangeCache.fallback => return .fallback,
            else => {},
        }
    }
    const lvid = packed_row.WorkerLeafBuf.val_of(leaves, wbuf, lid);
    const m = (try set_mem_or_null(pool, lvid, cl.range_set)) orelse return .fallback;
    return if (m) .hold else .violated;
}

fn eval_clause_fcn_set_packed(
    pool: *value.ValuePool,
    pctx: *const general_ir.PackedExecCtx,
    s_slots: []const packed_row.LeafId,
    range_cache: ?*const packed_row.LeafRangeCache,
    cl: general_ir.CompiledInvClause,
) error{OutOfMemory}!IncCheckOutcome {
    assert(cl.kind == .fcn_set1 or cl.kind == .fcn_set2);
    assert(pctx.schema.active);
    const schema = pctx.schema;
    if (cl.target_var >= schema.n_vars) return .fallback;
    const root_idx = schema.var_roots[cl.target_var];
    const nd = schema.nodes[root_idx];
    if (nd.kind == .leaf or nd.kind == .bitset_set) return .fallback;
    if (cl.kind == .fcn_set1) {
        if (!node_all_direct_leaves(schema, root_idx)) return .fallback;
    } else {
        if (!nd.uniform or nd.child_node >= schema.nodes.len) return .fallback;
        if (!node_all_direct_leaves(schema, nd.child_node)) return .fallback;
    }
    const st = schema.var_slot_start[cl.target_var];
    var off: usize = 0;
    while (off < nd.slot_count) : (off += 1) {
        const lid = pctx.cur_slots[st + off];
        if (lid == s_slots[st + off]) continue;
        const r = try check_leaf_in_range(pool, pctx.leaves, pctx.wbuf, range_cache, cl, lid);
        if (r != .hold) return r;
    }
    return .hold;
}

fn range_changed_in_mask(
    cur_slots: []const packed_row.LeafId,
    s_slots: []const packed_row.LeafId,
    off: usize,
    stride: usize,
    cmask: packed_row.SlotMask,
    all_mask: bool,
) bool {
    assert(off + stride <= cur_slots.len);
    assert(cur_slots.len == s_slots.len);
    if (all_mask) {
        return !std.mem.eql(
            packed_row.LeafId,
            cur_slots[off..][0..stride],
            s_slots[off..][0..stride],
        );
    }
    var k: usize = 0;
    while (k < stride) : (k += 1) {
        const si = off + k;
        if (cur_slots[si] != s_slots[si] and packed_row.slot_mask_has(cmask, si)) return true;
    }
    return false;
}

fn var_uniform_stride(schema: *const packed_row.PackedSchema, vi: u16) ?u16 {
    assert(schema.active);
    assert(vi < packed_row.max_vars);
    if (vi >= schema.n_vars) return null;
    const root_idx = schema.var_roots[vi];
    const nd = schema.nodes[root_idx];
    if (node_all_direct_leaves(schema, root_idx)) return 1;
    if (nd.kind != .leaf and nd.kind != .bitset_set and
        nd.uniform and nd.child_node < schema.nodes.len)
    {
        return schema.nodes[nd.child_node].slot_count;
    }
    return null;
}

fn push_unique_key(
    pool: *value.ValuePool,
    keys: *[8]ValueId,
    n_keys: *usize,
    kvid: ValueId,
) error{OutOfMemory}!bool {
    assert(n_keys.* <= keys.len);
    assert(kvid != value.none);
    for (keys[0..n_keys.*]) |pk| {
        const eq = pk == kvid or (pool.value_eq(pk, kvid) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => false,
        });
        if (eq) return true;
    }
    if (n_keys.* >= keys.len) return false;
    keys[n_keys.*] = kvid;
    n_keys.* += 1;
    return true;
}

inline fn visit_dirty_var_keys(
    schema: *const packed_row.PackedSchema,
    pool: *value.ValuePool,
    cur_slots: []const packed_row.LeafId,
    s_slots: []const packed_row.LeafId,
    vi: u16,
    cmask: packed_row.SlotMask,
    ctx: anytype,
    comptime body: fn (@TypeOf(ctx), ValueId) error{OutOfMemory}!IncCheckOutcome,
) error{OutOfMemory}!IncCheckOutcome {
    const stride = var_uniform_stride(schema, vi) orelse return .fallback;
    const root_idx = schema.var_roots[vi];
    const nd = schema.nodes[root_idx];
    const st = schema.var_slot_start[vi];
    const all_m = packed_row.slot_mask_is_all(cmask);
    var i: u16 = 0;
    while (i < nd.len) : (i += 1) {
        const off: usize = st + @as(usize, i) * stride;
        if (!range_changed_in_mask(cur_slots, s_slots, off, stride, cmask, all_m)) continue;
        const kvid = (try slot_key_or_null(schema, pool, root_idx, i)) orelse return .fallback;
        const r = try body(ctx, kvid);
        if (r != .hold) return r;
    }
    return .hold;
}

const Forall1SingleCtx = struct {
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    pctx: *general_ir.PackedExecCtx,
    single_pc: PackedEntryInfo,
    dom1: ValueId,
    fn call(self: @This(), kvid: ValueId) error{OutOfMemory}!IncCheckOutcome {
        const in_d = (try set_mem_or_null(&self.env.pool, kvid, self.dom1)) orelse return .fallback;
        if (!in_d) return .hold;
        const ev = try eval_packed_with_locals(
            self.vm,
            self.env,
            self.pctx,
            self.single_pc,
            &.{kvid},
        );
        return outcome_from_bool(ev);
    }
};

const Forall1CollectCtx = struct {
    pool: *value.ValuePool,
    dom1: ValueId,
    keys: *[8]ValueId,
    n_keys: *usize,
    fn call(self: @This(), kvid: ValueId) error{OutOfMemory}!IncCheckOutcome {
        const in_d = (try set_mem_or_null(self.pool, kvid, self.dom1)) orelse return .fallback;
        if (!in_d) return .hold;
        const ok = try push_unique_key(self.pool, self.keys, self.n_keys, kvid);
        return if (ok) .hold else .fallback;
    }
};

fn eval_clause_forall1_packed(
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    pctx: *general_ir.PackedExecCtx,
    s_slots: []const packed_row.LeafId,
    clause_id: u32,
    cl: general_ir.CompiledInvClause,
    changed_mask: u64,
    cmask: packed_row.SlotMask,
) error{OutOfMemory}!IncCheckOutcome {
    assert(cl.kind == .forall_fcn1);
    assert(cl.single_entry != general_ir.invalid_pc);
    assert(pctx.schema.active);
    const tmask: u64 = if (cl.target_mask != 0)
        cl.target_mask
    else
        (@as(u64, 1) << @intCast(cl.target_var));
    var rem = changed_mask & tmask;
    if (rem == 0) return .hold;
    const single_pc = packed_clause_single_pc(pctx, clause_id, cl.single_entry);
    if ((rem & (rem - 1)) == 0) {
        const sc: Forall1SingleCtx = .{
            .vm = vm,
            .env = env,
            .pctx = pctx,
            .single_pc = single_pc,
            .dom1 = cl.dom1,
        };
        return visit_dirty_var_keys(
            pctx.schema,
            &env.pool,
            pctx.cur_slots,
            s_slots,
            @intCast(@ctz(rem)),
            cmask,
            sc,
            Forall1SingleCtx.call,
        );
    }
    var keys: [8]ValueId = @splat(value.none);
    var n_keys: usize = 0;
    const cc: Forall1CollectCtx = .{
        .pool = &env.pool,
        .dom1 = cl.dom1,
        .keys = &keys,
        .n_keys = &n_keys,
    };
    while (rem != 0) {
        const vi: u16 = @intCast(@ctz(rem));
        rem &= rem - 1;
        const r = try visit_dirty_var_keys(
            pctx.schema,
            &env.pool,
            pctx.cur_slots,
            s_slots,
            vi,
            cmask,
            cc,
            Forall1CollectCtx.call,
        );
        if (r != .hold) return r;
    }
    for (keys[0..n_keys]) |kvid| {
        const r = outcome_from_bool(
            try eval_packed_with_locals(vm, env, pctx, single_pc, &.{kvid}),
        );
        if (r != .hold) return r;
    }
    return .hold;
}

fn collect_dirty_dom_bits(
    schema: *const packed_row.PackedSchema,
    pool: *value.ValuePool,
    cur_slots: []const packed_row.LeafId,
    s_slots: []const packed_row.LeafId,
    vmask: u64,
    dom_set: ValueId,
    cmask: packed_row.SlotMask,
    bits_out: *u32,
) error{OutOfMemory}!bool {
    assert(schema.active);
    assert(dom_set != none);
    assert(cur_slots.len == s_slots.len);
    const dn = pool.get(dom_set).n;
    assert(dn <= 32);
    var bits: u32 = 0;
    const BitCtx = struct {
        pool: *value.ValuePool,
        dom_set: ValueId,
        dn: u32,
        bits: *u32,
        fn call(self: @This(), kvid: ValueId) error{OutOfMemory}!IncCheckOutcome {
            var di: u32 = 0;
            while (di < self.dn) : (di += 1) {
                const dv = self.pool.kid(self.dom_set, di);
                const eq = (dv == kvid) or (self.pool.value_eq(dv, kvid) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => return .fallback,
                });
                if (eq) {
                    self.bits.* |= (@as(u32, 1) << @intCast(di));
                    break;
                }
            }
            return .hold;
        }
    };
    const bctx: BitCtx = .{ .pool = pool, .dom_set = dom_set, .dn = dn, .bits = &bits };
    var rem = vmask;
    while (rem != 0) {
        const vi: u16 = @intCast(@ctz(rem));
        rem &= rem - 1;
        const r = try visit_dirty_var_keys(
            schema,
            pool,
            cur_slots,
            s_slots,
            vi,
            cmask,
            bctx,
            BitCtx.call,
        );
        if (r != .hold) return false;
    }
    bits_out.* = bits;
    return true;
}

fn eval_clause_forall_pair_packed(
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    pctx: *general_ir.PackedExecCtx,
    s_slots: []const packed_row.LeafId,
    clause_id: u32,
    cl: general_ir.CompiledInvClause,
    changed_mask: u64,
    cmask: packed_row.SlotMask,
) error{OutOfMemory}!IncCheckOutcome {
    assert(cl.kind == .forall_pair);
    assert(cl.single_entry != general_ir.invalid_pc);
    assert(pctx.schema.active);
    assert(cl.dom1 != none);
    assert(cl.dom2 != none);
    var dirty1: u32 = 0;
    var dirty2: u32 = 0;
    if (!try collect_dirty_dom_bits(
        pctx.schema,
        &env.pool,
        pctx.cur_slots,
        s_slots,
        changed_mask & cl.target_mask,
        cl.dom1,
        cmask,
        &dirty1,
    )) return .fallback;
    if (!try collect_dirty_dom_bits(
        pctx.schema,
        &env.pool,
        pctx.cur_slots,
        s_slots,
        changed_mask & cl.target_mask2,
        cl.dom2,
        cmask,
        &dirty2,
    )) return .fallback;
    if (dirty1 == 0 and dirty2 == 0) return .hold;
    const n1 = env.pool.get(cl.dom1).n;
    const n2 = env.pool.get(cl.dom2).n;
    const single_pc = packed_clause_single_pc(pctx, clause_id, cl.single_entry);
    var i: u32 = 0;
    while (i < n1) : (i += 1) {
        const k1 = env.pool.kid(cl.dom1, i);
        const all_j = (dirty1 & (@as(u32, 1) << @intCast(i))) != 0;
        if (!all_j and dirty2 == 0) continue;
        var rem: u32 = if (all_j) 0 else dirty2;
        var j: u32 = 0;
        while (if (all_j) j < n2 else rem != 0) {
            const jj: u32 = if (all_j) j else @intCast(@ctz(rem));
            if (all_j) j += 1 else rem &= rem - 1;
            const k2 = env.pool.kid(cl.dom2, jj);
            const r = outcome_from_bool(
                try eval_packed_with_locals(vm, env, pctx, single_pc, &.{ k1, k2 }),
            );
            if (r != .hold) return r;
        }
    }
    return .hold;
}

fn eval_clause_forall2_packed(
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    pctx: *general_ir.PackedExecCtx,
    s_slots: []const packed_row.LeafId,
    clause_id: u32,
    cl: general_ir.CompiledInvClause,
) error{OutOfMemory}!IncCheckOutcome {
    assert(cl.kind == .forall_fcn2);
    assert(cl.single_entry != general_ir.invalid_pc);
    assert(pctx.schema.active);
    const schema = pctx.schema;
    if (cl.target_var >= schema.n_vars) return .fallback;
    const root_idx = schema.var_roots[cl.target_var];
    const outer = schema.nodes[root_idx];
    if (outer.kind == .leaf or outer.kind == .bitset_set or !outer.uniform or
        outer.child_node >= schema.nodes.len)
    {
        return .fallback;
    }
    const inner = schema.nodes[outer.child_node];
    if (!node_all_direct_leaves(schema, outer.child_node)) return .fallback;
    const st = schema.var_slot_start[cl.target_var];
    const single_pc = packed_clause_single_pc(pctx, clause_id, cl.single_entry);
    var off: u16 = 0;
    while (off < outer.slot_count) : (off += 1) {
        if (pctx.cur_slots[st + off] == s_slots[st + off]) continue;
        const i: u16 = off / inner.len;
        const j: u16 = off % inner.len;
        const k1 = (try slot_key_or_null(schema, &env.pool, root_idx, i)) orelse return .fallback;
        const d1 = (try set_mem_or_null(&env.pool, k1, cl.dom1)) orelse return .fallback;
        if (!d1) continue;
        const k2 = (try slot_key_or_null(schema, &env.pool, outer.child_node, j)) orelse
            return .fallback;
        const d2 = (try set_mem_or_null(&env.pool, k2, cl.dom2)) orelse return .fallback;
        if (!d2) continue;
        const r = outcome_from_bool(
            try eval_packed_with_locals(vm, env, pctx, single_pc, &.{ k1, k2 }),
        );
        if (r != .hold) return r;
    }
    return .hold;
}

fn eval_clause_cached_pred_packed(
    pctx: *const general_ir.PackedExecCtx,
    s_slots: []const packed_row.LeafId,
    entry: *const LeafPredEntry,
) IncCheckOutcome {
    assert(pctx.schema.active);
    assert(entry.var_idx < pctx.schema.n_vars);
    const st = pctx.schema.var_slot_start[entry.var_idx];
    const cnt = pctx.schema.var_slot_count[entry.var_idx];
    var off: usize = 0;
    while (off < cnt) : (off += 1) {
        const lid = pctx.cur_slots[st + off];
        if (lid == s_slots[st + off]) continue;
        switch (LeafPredCache.query(entry, lid)) {
            LeafPredCache.hold => {},
            LeafPredCache.violated => return .violated,
            else => return .fallback,
        }
    }
    return .hold;
}

fn eval_clause_packed_type_inc(
    pool: *value.ValuePool,
    pctx: *general_ir.PackedExecCtx,
    s_slots: []const packed_row.LeafId,
    clause_id: u32,
) error{OutOfMemory}!IncCheckOutcome {
    assert(pctx.schema.active);
    assert(s_slots.len == pctx.schema.total_slots);
    const pc = pctx.pcode orelse return .fallback;
    if (clause_id >= pc.clause_type_check.len) return .fallback;
    const cid = pc.clause_type_check[clause_id];
    if (cid == general_ir.invalid_u16) return .fallback;
    const tc = pc.type_checks[cid];
    const base = pctx.schema.var_slot_start[tc.var_idx];
    const slots = pc.type_slots[tc.slot_start..][0..tc.slot_len];
    return switch (try general_ir.eval_packed_type_slots(pctx, pool, base, slots, s_slots)) {
        .hold => .hold,
        .violated => .violated,
        .fallback, .eval_failed => .fallback,
    };
}

fn eval_clause_set_grow_packed(
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    pctx: *general_ir.PackedExecCtx,
    s_slots: []const packed_row.LeafId,
    pred_cache: ?*const LeafPredCache,
    changed_mask: u64,
    clause_id: u32,
    cl: general_ir.CompiledInvClause,
) error{OutOfMemory}!IncCheckOutcome {
    assert(cl.kind == .forall_set_grow);
    assert(pctx.schema.active);
    const schema = pctx.schema;
    if (cl.target_var >= schema.n_vars or schema.var_slot_count[cl.target_var] != 1) {
        return .fallback;
    }
    const tst: usize = schema.var_slot_start[cl.target_var];
    if (schema.slot_is_raw[tst]) return .fallback;
    var om = cl.other_read_mask & changed_mask;
    while (om != 0) {
        const w: usize = @intCast(@ctz(om));
        om &= om - 1;
        if (w >= schema.n_vars or schema.var_slot_count[w] != 1) return .fallback;
        const wst: usize = schema.var_slot_start[w];
        if (schema.slot_is_raw[wst]) return .fallback;
        const sw = inc_base.resolve_packed_leaf_val(pctx, s_slots[wst]) orelse return .fallback;
        const tw = inc_base.resolve_packed_leaf_val(pctx, pctx.cur_slots[wst]) orelse
            return .fallback;
        const ok = (try inc_base.is_sorted_set_subset(&env.pool, sw, tw)) orelse return .fallback;
        if (!ok) return .fallback;
    }
    if (s_slots[tst] == pctx.cur_slots[tst]) return .hold;
    const sv = inc_base.resolve_packed_leaf_val(pctx, s_slots[tst]) orelse return .fallback;
    const tv = inc_base.resolve_packed_leaf_val(pctx, pctx.cur_slots[tst]) orelse return .fallback;
    const elem_memo = if (cl.other_read_mask == 0)
        (if (pred_cache) |pc| &pc.set_grow_memo else null)
    else
        null;
    return inc_base.eval_set_grow_diff(vm, env, &.{}, pctx, sv, tv, clause_id, cl, elem_memo);
}

fn eval_clause_special_packed(
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    clause_id: u32,
    cl: general_ir.CompiledInvClause,
    pctx: *general_ir.PackedExecCtx,
    s_slots: []const packed_row.LeafId,
    range_cache: ?*const packed_row.LeafRangeCache,
    pred_cache: ?*const LeafPredCache,
    changed_mask: u64,
    cmask: packed_row.SlotMask,
) error{OutOfMemory}!IncCheckOutcome {
    assert(pctx.schema.active);
    assert(s_slots.len == pctx.schema.total_slots);
    return switch (cl.kind) {
        .general => try eval_clause_packed_type_inc(&env.pool, pctx, s_slots, clause_id),
        .forall_set_grow => eval_clause_set_grow_packed(
            vm,
            env,
            pctx,
            s_slots,
            pred_cache,
            changed_mask,
            clause_id,
            cl,
        ),
        .subset_univ => if (pctx.schema.bitset_univ_of_var(cl.target_var)) |univ|
            (if (univ.univ_set == cl.range_set) .hold else .fallback)
        else
            try eval_clause_packed_type_inc(&env.pool, pctx, s_slots, clause_id),
        .fcn_set1, .fcn_set2 => blk: {
            const r = try eval_clause_fcn_set_packed(
                &env.pool,
                pctx,
                s_slots,
                range_cache,
                cl,
            );
            if (r != .fallback) break :blk r;
            break :blk try eval_clause_packed_type_inc(&env.pool, pctx, s_slots, clause_id);
        },
        .forall_pair => blk: {
            if ((changed_mask & cl.other_read_mask) != 0) break :blk .fallback;
            break :blk try eval_clause_forall_pair_packed(
                vm,
                env,
                pctx,
                s_slots,
                clause_id,
                cl,
                changed_mask,
                cmask,
            );
        },
        .forall_fcn1, .forall_fcn2 => eval_clause_forall_packed_dispatch(
            vm,
            env,
            clause_id,
            cl,
            pctx,
            s_slots,
            pred_cache,
            changed_mask,
            cmask,
        ),
    };
}

fn eval_clause_forall_packed_dispatch(
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    clause_id: u32,
    cl: general_ir.CompiledInvClause,
    pctx: *general_ir.PackedExecCtx,
    s_slots: []const packed_row.LeafId,
    pred_cache: ?*const LeafPredCache,
    changed_mask: u64,
    cmask: packed_row.SlotMask,
) error{OutOfMemory}!IncCheckOutcome {
    assert(cl.kind == .forall_fcn1 or cl.kind == .forall_fcn2);
    assert(pctx.schema.active);
    if ((changed_mask & cl.other_read_mask) != 0) return .fallback;
    const tr = try eval_clause_packed_type_inc(&env.pool, pctx, s_slots, clause_id);
    if (tr != .fallback) return tr;
    if (pred_cache) |pc| {
        if (pc.row_of(clause_id)) |ent| {
            const cr = eval_clause_cached_pred_packed(pctx, s_slots, ent);
            if (cr != .fallback) return cr;
        }
    }
    return if (cl.kind == .forall_fcn1)
        eval_clause_forall1_packed(vm, env, pctx, s_slots, clause_id, cl, changed_mask, cmask)
    else
        eval_clause_forall2_packed(vm, env, pctx, s_slots, clause_id, cl);
}

inline fn eval_clause_general_cached(
    pctx: *const general_ir.PackedExecCtx,
    pred_cache: ?*const LeafPredCache,
    cid: u32,
) IncCheckOutcome {
    assert(pctx.schema.active);
    const pc = pred_cache orelse return .fallback;
    const ent = pc.row_of(cid) orelse return .fallback;
    if (ent.single_slot == general_ir.invalid_u16) return .fallback;
    return switch (LeafPredCache.query(ent, pctx.cur_slots[ent.single_slot])) {
        LeafPredCache.hold => .hold,
        LeafPredCache.violated => .violated,
        else => .fallback,
    };
}

inline fn eval_clause_general_vm(
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    pctx: *general_ir.PackedExecCtx,
    cl: general_ir.CompiledInvClause,
    cid: u32,
    cheaps: []const bool,
) error{OutOfMemory}!IncCheckOutcome {
    assert(pctx.schema.active);
    const use_pc = pctx.code != null and pctx.pcode != null and
        cid < pctx.pcode.?.clause_entries.len and
        pctx.pcode.?.clause_entries[cid] != general_ir.invalid_pc;
    const entry = if (use_pc) pctx.pcode.?.clause_entries[cid] else cl.entry;
    var saved_code: ?[]const general_ir.Inst = null;
    var saved_spans: ?[]const ast.NodeId = null;
    if (!use_pc and pctx.code != null) {
        saved_code = pctx.code;
        saved_spans = pctx.spans;
        pctx.code = null;
        pctx.spans = null;
    }
    defer if (saved_code != null) {
        pctx.code = saved_code;
        pctx.spans = saved_spans;
    };
    const res = if (use_pc and cid < cheaps.len and cheaps[cid])
        try vm.eval_bool_packed(&env.compiled, entry, env, pctx)
    else
        try vm.eval_bool_packed_memo(&env.compiled, entry, env, pctx, cl.read_cur_mask);
    return outcome_from_bool(res);
}

inline fn eval_clause_one(
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    pctx: *general_ir.PackedExecCtx,
    s_slots: []const packed_row.LeafId,
    range_cache: ?*const packed_row.LeafRangeCache,
    pred_cache: ?*const LeafPredCache,
    changed_mask: u64,
    cl: general_ir.CompiledInvClause,
    cid: u32,
    cmask: packed_row.SlotMask,
    tcs: []const u16,
    cheaps: []const bool,
) error{OutOfMemory}!IncCheckOutcome {
    assert(pctx.schema.active);
    assert(cid < env.compiled.inv_clauses.len);
    if (cl.kind == .general) {
        const cr = eval_clause_general_cached(pctx, pred_cache, cid);
        if (cr != .fallback) return cr;
    }
    const special: IncCheckOutcome = if (cl.kind == .general and
        (cid >= tcs.len or tcs[cid] == general_ir.invalid_u16))
        .fallback
    else
        try eval_clause_special_packed(
            vm,
            env,
            cid,
            cl,
            pctx,
            s_slots,
            range_cache,
            pred_cache,
            changed_mask,
            cmask,
        );
    if (special != .fallback) return special;
    return eval_clause_general_vm(vm, env, pctx, cl, cid, cheaps);
}

noinline fn eval_clauses_indexed(
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    ci: general_ir.CompiledPred,
    pctx: *general_ir.PackedExecCtx,
    s_slots: []const packed_row.LeafId,
    range_cache: ?*const packed_row.LeafRangeCache,
    pred_cache: ?*const LeafPredCache,
    changed_mask: u64,
    dirty_mask: packed_row.SlotMask,
) error{OutOfMemory}!?IncCheckOutcome {
    assert(ci.clause_len >= clauses_mod.min_indexed_clauses);
    assert(pctx.schema.active);
    const mask = clauses_mod.active_mask(pctx.pcode, ci, changed_mask, dirty_mask) orelse
        return null;
    const clauses = env.compiled.inv_clauses[ci.clause_start..][0..ci.clause_len];
    const slot_masks = if (pctx.pcode) |pc| pc.clause_slot_masks else &[_]packed_row.SlotMask{};
    const tcs = if (pctx.pcode) |pc| pc.clause_type_check else &[_]u16{};
    const cheaps = if (pctx.pcode) |pc| pc.clause_cheap_jit else &[_]bool{};
    var rem = mask;
    while (rem != 0) : (rem &= rem - 1) {
        const c_off: usize = @ctz(rem);
        const cid = ci.clause_start + @as(u32, @intCast(c_off));
        const cmask = if (cid < slot_masks.len) slot_masks[cid] else packed_row.slot_mask_all;
        const r = try eval_clause_one(
            vm,
            env,
            pctx,
            s_slots,
            range_cache,
            pred_cache,
            changed_mask,
            clauses[c_off],
            cid,
            cmask,
            tcs,
            cheaps,
        );
        if (r != .hold) return r;
    }
    return .hold;
}

pub fn eval_clauses_packed(
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    ci: general_ir.CompiledPred,
    pctx: *general_ir.PackedExecCtx,
    s_slots: []const packed_row.LeafId,
    range_cache: ?*const packed_row.LeafRangeCache,
    pred_cache: ?*const LeafPredCache,
    changed_mask: u64,
    dirty_mask: packed_row.SlotMask,
) error{OutOfMemory}!IncCheckOutcome {
    assert(ci.clause_len > 0);
    assert(pctx.schema.active);
    if (ci.clause_len >= clauses_mod.min_indexed_clauses and ci.clause_len <= 32) {
        if (try eval_clauses_indexed(
            vm,
            env,
            ci,
            pctx,
            s_slots,
            range_cache,
            pred_cache,
            changed_mask,
            dirty_mask,
        )) |res| return res;
    }
    const clauses = env.compiled.inv_clauses[ci.clause_start..][0..ci.clause_len];
    const slot_masks = if (pctx.pcode) |pc| pc.clause_slot_masks else &[_]packed_row.SlotMask{};
    const tcs = if (pctx.pcode) |pc| pc.clause_type_check else &[_]u16{};
    const cheaps = if (pctx.pcode) |pc| pc.clause_cheap_jit else &[_]bool{};
    for (clauses, 0..) |cl, c_off| {
        if ((changed_mask & cl.read_cur_mask) == 0) continue;
        const cid = ci.clause_start + @as(u32, @intCast(c_off));
        const cmask = if (cid < slot_masks.len) slot_masks[cid] else packed_row.slot_mask_all;
        if (packed_row.slot_mask_disjoint(dirty_mask, cmask)) continue;
        const r = try eval_clause_one(
            vm,
            env,
            pctx,
            s_slots,
            range_cache,
            pred_cache,
            changed_mask,
            cl,
            cid,
            cmask,
            tcs,
            cheaps,
        );
        if (r != .hold) return r;
    }
    return .hold;
}
