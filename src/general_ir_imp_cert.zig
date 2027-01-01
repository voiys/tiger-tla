//! Runtime leaf-type & call0 obligation certification and thread-local `ImpOptTable` cache.
const std = @import("std");
const assert = std.debug.assert;
const general_ir = @import("general_ir.zig");
const ir_imp_opt = @import("general_ir_imp_opt.zig");
const ir_packed = @import("general_ir_packed.zig");
const ir_types = @import("general_ir_types.zig");
const packed_row = @import("packed_row.zig");
const value = @import("value.zig");

const Call0Oblig = ir_imp_opt.Call0Oblig;
const CompiledModel = general_ir.CompiledModel;
const DefCache = std.AutoHashMapUnmanaged(u64, ValueId);
const ImpOptPlan = ir_imp_opt.ImpOptPlan;
const Inst = ir_types.Inst;
const PackedCode = ir_packed.PackedCode;
const PackedExecCtx = general_ir.PackedExecCtx;
const PackedSchema = packed_row.PackedSchema;
const ScalarKind = ir_imp_opt.ScalarKind;
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const invalid_pc = ir_types.invalid_pc;
const invalid_u16 = ir_types.invalid_u16;
const max_abs_locals = ir_imp_opt.max_abs_locals;
const safe_int_abs_max = ir_imp_opt.safe_int_abs_max;

pub const max_cached_imps: usize = 32;

const ThunkCall0 = struct {
    def_id: u16 = invalid_u16,
    primed: bool = false,
};

fn scan_thunk_call0(code: []const Inst, body_end: usize, out: *[max_abs_locals]ThunkCall0) void {
    assert(body_end < code.len);
    assert(code[code.len - 1].op == .ret_bool);
    const ret_pc = code.len - 1;
    var p = body_end + 1;
    while (p < ret_pc) {
        var end = p;
        while (end < ret_pc and code[end].op != .ret_thunk) : (end += 1) {}
        if (end >= ret_pc or end < p + 2) break;
        if (end - 2 == p + 1 and code[p].op == .call_def and
            code[end - 2].op == .dup and code[end - 1].op == .store_local)
        {
            const slot = code[end - 1].a;
            if (slot < max_abs_locals) {
                out[slot] = .{ .def_id = code[p].a, .primed = (code[p].flags & 1) != 0 };
            }
        }
        p = end + 1;
    }
}

fn resolve_inst_call0(
    model: *const CompiledModel,
    tcall0: []const ThunkCall0,
    inst: Inst,
) ?ThunkCall0 {
    assert(tcall0.len == max_abs_locals);
    assert(model.code.len == model.spans.len);
    const tc: ThunkCall0 = if (inst.op == .call_def)
        .{ .def_id = inst.a, .primed = (inst.flags & 1) != 0 }
    else if (inst.op == .load_or_call_thunk and inst.a < max_abs_locals)
        tcall0[inst.a]
    else
        return null;
    if (tc.def_id == invalid_u16 or tc.def_id >= model.rec_defs.len) return null;
    const def = model.rec_defs[tc.def_id];
    if (!def.is_pure or def.arity != 0) return null;
    return tc;
}

fn match_mixed_call0_pair(
    model: *const CompiledModel,
    tcall0: []const ThunkCall0,
    code: []const Inst,
    p: usize,
    end: usize,
    acc: u16,
) usize {
    assert(p < end);
    assert(end <= code.len);
    if (p + 1 >= end) return 0;
    const c0 = resolve_inst_call0(model, tcall0, code[p]) orelse return 0;
    const c1 = resolve_inst_call0(model, tcall0, code[p + 1]) orelse return 0;
    if (c0.def_id != c1.def_id or c0.primed == c1.primed) return 0;
    if (p + 9 <= end - 1 and code[p + 2].op == .load_local and code[p + 2].a == acc and
        code[p + 3].op == .jmp_false and code[p + 4].op == .eq and
        code[p + 5].op == .store_local and code[p + 5].a == acc and
        code[p + 6].op == .jmp and code[p + 7].op == .pop and code[p + 8].op == .pop and
        code[p + 3].a == p + 7 and code[p + 6].a == p + 9)
    {
        return 9;
    }
    if (p + 4 <= end - 1 and code[p + 2].op == .eq and
        code[p + 3].op == .store_local and code[p + 3].a == acc)
    {
        return 4;
    }
    return 0;
}

fn match_flat_stutter_tail(
    model: *const CompiledModel,
    tcall0: []const ThunkCall0,
    code: []const Inst,
    start: usize,
    end: usize,
) bool {
    assert(start <= end);
    assert(end <= code.len);
    var p = start;
    var saw_any = false;
    while (p < end) {
        if (code[p].op == .eq_cur_nxt_var) {
            saw_any = true;
            p += 1;
            continue;
        }
        if (code[p].op == .jmp_false_keep and code[p].a == end) {
            p += 1;
            continue;
        }
        if (p + 2 < end and code[p + 2].op == .eq and code[p + 2].flags == 0) {
            const c0 = resolve_inst_call0(model, tcall0, code[p]) orelse return false;
            const c1 = resolve_inst_call0(model, tcall0, code[p + 1]) orelse return false;
            if (c0.def_id == c1.def_id and c0.primed != c1.primed) {
                saw_any = true;
                p += 3;
                continue;
            }
        }
        return false;
    }
    return saw_any;
}

fn match_stutter_tail(
    model: *const CompiledModel,
    tcall0: []const ThunkCall0,
    code: []const Inst,
    start: usize,
    end: usize,
) bool {
    assert(start <= end);
    assert(end <= code.len);
    if (start >= end) return false;
    if (match_flat_stutter_tail(model, tcall0, code, start, end)) return true;
    if (end - start < 3 or code[end - 1].op != .load_local) return false;
    const acc = code[end - 1].a;
    var p = start;
    var saw_any = false;
    while (p < end - 1) {
        if (code[p].op == .eq_cur_nxt_var and p + 1 < end - 1 and
            code[p + 1].op == .store_local and code[p + 1].a == acc)
        {
            saw_any = true;
            p += 2;
            continue;
        }
        if (code[p].op == .load_local and code[p].a == acc and p + 1 < end - 1) {
            if (code[p + 1].op == .jmp_false_keep and code[p + 1].a == end) {
                p += 2;
                continue;
            }
            if (code[p + 1].op == .jmp_false and p + 3 < end - 1 and
                code[p + 2].op == .eq_cur_nxt_var and
                code[p + 3].op == .store_local and code[p + 3].a == acc and
                code[p + 1].a == p + 4)
            {
                saw_any = true;
                p += 4;
                continue;
            }
        }
        const adv = match_mixed_call0_pair(model, tcall0, code, p, end, acc);
        if (adv == 0) return false;
        saw_any = true;
        p += adv;
    }
    return saw_any;
}

/// Returns true iff `code` has a top-level `[A]_v` disjunct ending in a pure stutter tail.
pub fn detect_box_stutter(model: *const CompiledModel, code: []const Inst) bool {
    assert(code.len >= 2);
    assert(code[code.len - 1].op == .ret_bool);
    const body_end = ir_imp_opt.find_body_end(code);
    var tcall0: [max_abs_locals]ThunkCall0 = @splat(.{});
    if (body_end < code.len - 1) scan_thunk_call0(code, body_end, &tcall0);
    var i: usize = body_end;
    while (i > 0) {
        i -= 1;
        if (code[i].op == .jmp_true_keep and code[i].a == body_end) {
            return match_stutter_tail(model, &tcall0, code, i + 1, body_end);
        }
    }
    return false;
}

fn rec_key_val_compat(pool: *const ValuePool, dom_k: ValueId, key_vid: ValueId) bool {
    assert(dom_k != value.none);
    assert(key_vid != value.none);
    const ed = pool.get(dom_k);
    if (ed.tag != .record) return false;
    const ek = pool.get(key_vid);
    if (ek.tag != .record or ed.n != ek.n) return true;
    const dk = pool.kids_slice(dom_k);
    const kk = pool.kids_slice(key_vid);
    if (!std.mem.eql(u32, dk[0..ed.n], kk[0..ek.n])) return true;
    for (0..ed.n) |i| {
        const kv = kk[ek.n + i];
        const dv = dk[ed.n + i];
        if (ValuePool.is_bool(kv)) {
            if (!ValuePool.is_bool(dv)) return false;
        } else if (pool.tag(kv) == .str_v) {
            if (pool.tag(dv) != .str_v) return false;
        } else if (ValuePool.is_small_int(kv) or pool.tag(kv) == .int_v) {
            if (!scalar_val_ok(pool, dv, .small_int)) return false;
        } else {
            return false;
        }
    }
    return true;
}

fn rec_fcn_leaf_ok(pool: *const ValuePool, val: ValueId, key_vid: ValueId) bool {
    assert(val != value.none);
    assert(key_vid != value.none);
    const e = pool.get(val);
    if (e.tag == .tuple and e.n == 0) return true;
    if (e.tag != .fcn) return false;
    if (e.n == 0) return true;
    const kids = pool.kids_slice(val);
    for (0..e.n) |i| {
        if (!rec_key_val_compat(pool, kids[i], key_vid)) return false;
        if (!scalar_val_ok(pool, kids[e.n + i], .small_int)) return false;
    }
    return true;
}

/// Validates a single packed leaf `val` against the scalar and bag-fcn obligations of `vi`.
pub inline fn leaf_matches_obligs(
    pool: *const ValuePool,
    val: ValueId,
    vbit: u64,
    need_bool: u64,
    need_int: u64,
    need_str: u64,
    need_rec_fcn: u64,
    rec_fcn_key: ValueId,
) bool {
    assert(val != value.none);
    assert(pool.consistent());
    if ((vbit & need_bool) != 0 and !ValuePool.is_bool(val)) return false;
    if ((vbit & need_str) != 0 and pool.tag(val) != .str_v) return false;
    if ((vbit & need_int) != 0) {
        if (ValuePool.is_small_int(val)) {
            const iv = ValuePool.small_int_of(val);
            if (iv < -safe_int_abs_max or iv > safe_int_abs_max) return false;
        } else if (pool.tag(val) == .int_v) {
            const iv = pool.get(val).i;
            if (iv < -safe_int_abs_max or iv > safe_int_abs_max) return false;
        } else {
            return false;
        }
    }
    if ((vbit & need_rec_fcn) != 0) {
        if (rec_fcn_key == value.none or !rec_fcn_leaf_ok(pool, val, rec_fcn_key)) return false;
    }
    return true;
}

fn scalar_val_ok(pool: *const ValuePool, v: ValueId, kind: ScalarKind) bool {
    assert(v != value.none);
    assert(pool.consistent());
    return switch (kind) {
        .none => !pool.has_lazy(v),
        .bool_v => ValuePool.is_bool(v),
        .str_v => pool.tag(v) == .str_v,
        .small_int => if (ValuePool.is_small_int(v)) blk: {
            const iv = ValuePool.small_int_of(v);
            break :blk iv >= -safe_int_abs_max and iv <= safe_int_abs_max;
        } else if (pool.tag(v) == .int_v) blk: {
            const iv = pool.get(v).i;
            break :blk iv >= -safe_int_abs_max and iv <= safe_int_abs_max;
        } else false,
    };
}

/// Validates a runtime value returned by a pure 0-arg `rec_def` against its `Call0Oblig`.
pub fn call0_val_satisfies(pool: *const ValuePool, v: ValueId, ob: Call0Oblig) bool {
    assert(v != value.none);
    assert(pool.consistent());
    return switch (ob.kind) {
        .none => !pool.has_lazy(v),
        .bool_v => scalar_val_ok(pool, v, .bool_v),
        .str_v => scalar_val_ok(pool, v, .str_v),
        .small_int => scalar_val_ok(pool, v, .small_int),
        .record => blk: {
            if (pool.tag(v) != .record) break :blk false;
            if (ob.need_eq_self and pool.get(v).n != ob.n_fields) break :blk false;
            for (ob.fields[0..ob.n_fields]) |f| {
                const fv = pool.record_field_fast(v, f.name) orelse break :blk false;
                if (!scalar_val_ok(pool, fv, f.kind)) break :blk false;
            }
            break :blk true;
        },
        .fcn_int => blk: {
            if (pool.tag(v) != .fcn or ob.dom_lo > ob.dom_hi) break :blk false;
            const dom_len: u32 = @intCast(@as(i64, ob.dom_hi) - @as(i64, ob.dom_lo) + 1);
            if (ob.need_eq_self and pool.get(v).n != dom_len) break :blk false;
            var k: i64 = ob.dom_lo;
            while (k <= ob.dom_hi) : (k += 1) {
                const kv = ValuePool.mk_small_int(k);
                const fv = pool.fcn_apply_fast(v, kv) orelse break :blk false;
                if (!scalar_val_ok(pool, fv, .small_int)) break :blk false;
            }
            break :blk true;
        },
    };
}

fn has_appended_opt(pc: *const PackedCode, entry: u32, opt_pc: usize) bool {
    assert(entry < pc.code.len);
    assert(opt_pc <= pc.code.len);
    if (opt_pc >= pc.code.len) return false;
    const arrays = [_][]const u32{
        pc.inv_entries,           pc.con_entries,    pc.acon_entries,
        pc.imp_entries,           pc.action_entries, pc.clause_entries,
        pc.clause_single_entries, pc.rec_entries,
    };
    for (arrays) |arr| {
        for (arr) |e| {
            if (e == opt_pc) return false;
        }
    }
    return true;
}

fn verify_one_nonbase_leaf(
    tbl: *ImpOptTable,
    pool: *const ValuePool,
    pctx: *const PackedExecCtx,
    vi: usize,
    vbit: u64,
    lid: packed_row.LeafId,
    check_rec_fcn: bool,
) bool {
    assert(vi < 64);
    assert(pool.consistent());
    if (packed_row.is_base_leaf(lid)) return true;
    const is_shard = packed_row.is_shard_leaf(lid);
    const sk: u64 = (@as(u64, lid) << 6) | @as(u64, @intCast(vi));
    if (is_shard and tbl.shard_ok_cache[lid & 511] == sk) return true;
    const val = packed_row.WorkerLeafBuf.val_of_opt(pctx.leaves, pctx.wbuf, lid) orelse
        return false;
    const rf_mask = if (check_rec_fcn) tbl.all_rec_fcn_mask else 0;
    if (!leaf_matches_obligs(
        pool,
        val,
        vbit,
        tbl.all_bool_mask,
        tbl.all_int_mask,
        tbl.all_str_mask,
        rf_mask,
        tbl.rec_fcn_key,
    )) return false;
    if (is_shard and (check_rec_fcn or (vbit & tbl.all_rec_fcn_mask) == 0)) {
        tbl.shard_ok_cache[lid & 511] = sk;
    }
    return true;
}

fn verify_row_nonbase_leaves(
    tbl: *ImpOptTable,
    pool: *const ValuePool,
    pctx: *const PackedExecCtx,
    need: u64,
) bool {
    assert(pctx.schema.active);
    assert(pctx.nxt_slots != null);
    const t_slots = pctx.nxt_slots.?;
    const nxt_need = tbl.all_bool_mask | tbl.all_int_mask | tbl.all_str_mask;
    var m = need;
    while (m != 0) : (m &= m - 1) {
        const vi: usize = @intCast(@ctz(m));
        if (vi >= pctx.schema.n_vars) return false;
        const vbit = @as(u64, 1) << @intCast(vi);
        const need_t = (vbit & nxt_need) != 0;
        const st: usize = pctx.schema.var_slot_start[vi];
        const cnt: usize = pctx.schema.var_slot_count[vi];
        for (st..st + cnt) |si| {
            if (pctx.schema.slot_is_raw[si]) return false;
            const clid = pctx.cur_slots[si];
            if (!verify_one_nonbase_leaf(tbl, pool, pctx, vi, vbit, clid, true)) return false;
            if (need_t) {
                const tlid = t_slots[si];
                if (tlid != clid and
                    !verify_one_nonbase_leaf(tbl, pool, pctx, vi, vbit, tlid, false))
                {
                    return false;
                }
            }
        }
    }
    return true;
}

/// Thread-local cached optimization plans for one active `PackedCode` instance,
/// keyed by structural identity + content hash to rule out pointer-reuse ABA.
pub const ImpOptTable = struct {
    key_hash: u64 = 0,
    code_ptr: usize = 0,
    code_len: usize = 0,
    n_imps: usize = 0,
    any_certified: bool = false,
    any_has_opt_rel: bool = false,
    all_box_stutter: bool = false,
    all_box_stutter_no_call0: bool = false,
    all_bool_mask: u64 = 0,
    all_int_mask: u64 = 0,
    all_str_mask: u64 = 0,
    all_rec_fcn_mask: u64 = 0,
    rec_fcn_key: ValueId = value.none,
    all_call0_mask: u64 = 0,
    leaves_ptr: usize = 0,
    leaves_synced: usize = 0,
    leaves_ok: bool = true,
    perm_ptr: usize = 0,
    shard_ok_cache: [512]u64 = @splat(0),
    call0_ok_cache: [512]u64 = @splat(0),
    plans: [max_cached_imps]ImpOptPlan = @splat(.{}),

    pub fn check_call0_cached(
        self: *ImpOptTable,
        pool: *const ValuePool,
        v: ValueId,
        ob: Call0Oblig,
    ) bool {
        assert(v != value.none);
        assert(pool.consistent());
        if ((v & value.scratch_bit) != 0) return call0_val_satisfies(pool, v, ob);
        const pp = @intFromPtr(pool.shared_perm orelse &pool.arenas[0]);
        if (self.perm_ptr != pp) {
            self.perm_ptr = pp;
            @memset(&self.call0_ok_cache, 0);
        }
        const key: u64 = (@as(u64, 1) << 63) | (@as(u64, ob.def_id) << 32) | @as(u64, v);
        const slot: usize = v & 511;
        if (self.call0_ok_cache[slot] == key) return true;
        if (!call0_val_satisfies(pool, v, ob)) return false;
        self.call0_ok_cache[slot] = key;
        return true;
    }

    inline fn fast_key(
        model: *const CompiledModel,
        schema: *const PackedSchema,
        pc: *const PackedCode,
    ) u64 {
        assert(schema.active);
        assert(pc.code.len > 0);
        var h: u64 = 0x9E37_79B9_7F4A_7C15 ^ @as(u64, pc.code.len) ^
            (@as(u64, model.implied_actions.len) << 32) ^
            (@as(u64, schema.total_slots) << 48);
        h = (h ^ @as(u64, @bitCast(pc.code[0]))) *% 0xBF58_476D_1CE4_E5B9;
        h = (h ^ @as(u64, @bitCast(pc.code[pc.code.len - 1]))) *% 0x94D0_49BB_1331_11EB;
        h = (h ^ @as(u64, pc.imp_entries[0])) *% 0xBF58_476D_1CE4_E5B9;
        return h;
    }

    fn certify_one_imp(
        self: *ImpOptTable,
        model: *const CompiledModel,
        schema: *const PackedSchema,
        pool: *const ValuePool,
        def_cache: *const DefCache,
        pc: *const PackedCode,
        k: usize,
    ) bool {
        assert(k < pc.imp_entries.len);
        assert(k < max_cached_imps);
        const entry = pc.imp_entries[k];
        if (entry == invalid_pc or entry >= pc.code.len or k >= model.implied_actions.len) {
            return false;
        }
        var orig_end: usize = entry;
        while (orig_end < pc.code.len and pc.code[orig_end].op != .ret_bool) : (orig_end += 1) {}
        if (orig_end >= pc.code.len) return false;
        const orig_len = orig_end - entry + 1;
        var plan = ir_imp_opt.certify_imp_unit(
            model,
            schema,
            pool,
            def_cache,
            pc.extra_consts,
            model.implied_actions[k],
            pc.code[entry..][0..orig_len],
        );
        if (!plan.certified) return false;
        plan.is_box_stutter = detect_box_stutter(model, pc.code[entry..][0..orig_len]);
        if (has_appended_opt(pc, entry, entry + orig_len)) {
            plan.opt_rel = @intCast(orig_len);
            self.any_has_opt_rel = true;
        }
        if (plan.need_rec_fcn_mask != 0) {
            if (self.rec_fcn_key != value.none and self.rec_fcn_key != plan.rec_fcn_key) {
                return false;
            }
            self.rec_fcn_key = plan.rec_fcn_key;
            self.all_rec_fcn_mask |= plan.need_rec_fcn_mask;
        }
        self.plans[k] = plan;
        self.any_certified = true;
        self.all_bool_mask |= plan.need_bool_mask;
        self.all_int_mask |= plan.need_small_int_mask;
        self.all_str_mask |= plan.need_str_mask;
        self.all_call0_mask |= plan.need_call0_mask;
        return plan.is_box_stutter;
    }

    pub noinline fn prepare_slow(
        self: *ImpOptTable,
        model: *const CompiledModel,
        schema: *const PackedSchema,
        pool: *const ValuePool,
        def_cache: *const DefCache,
        pc: *const PackedCode,
        kh: u64,
    ) void {
        assert(schema.active);
        assert(pool.consistent());
        self.* = .{
            .key_hash = kh,
            .code_ptr = @intFromPtr(pc.code.ptr),
            .code_len = pc.code.len,
            .n_imps = pc.imp_entries.len,
        };
        const lim = @min(pc.imp_entries.len, max_cached_imps);
        var all_box = pc.imp_entries.len > 0 and pc.imp_entries.len <= max_cached_imps;
        for (0..lim) |k| {
            if (!self.certify_one_imp(model, schema, pool, def_cache, pc, k)) {
                all_box = false;
            }
        }
        self.all_box_stutter = all_box;
        self.all_box_stutter_no_call0 = all_box and self.all_call0_mask == 0;
    }

    pub inline fn prepare(
        self: *ImpOptTable,
        model: *const CompiledModel,
        schema: *const PackedSchema,
        pool: *const ValuePool,
        def_cache: *const DefCache,
        pc: *const PackedCode,
    ) void {
        assert(schema.active);
        assert(pool.consistent());
        if (pc.code.len == 0 or pc.imp_entries.len == 0) {
            self.any_certified = false;
            return;
        }
        const kh = fast_key(model, schema, pc);
        if (self.key_hash == kh and self.code_ptr == @intFromPtr(pc.code.ptr) and
            self.code_len == pc.code.len and self.n_imps == pc.imp_entries.len)
        {
            return;
        }
        self.prepare_slow(model, schema, pool, def_cache, pc, kh);
    }

    pub fn verify_leaves(
        self: *ImpOptTable,
        pool: *const ValuePool,
        pctx: *const PackedExecCtx,
    ) bool {
        assert(pctx.schema.active);
        assert(pool.consistent());
        if (!self.any_certified) return false;
        const need = self.all_bool_mask | self.all_int_mask | self.all_str_mask |
            self.all_rec_fcn_mask;
        if (need == 0) return true;
        const lptr = @intFromPtr(pctx.leaves);
        const count = pctx.leaves.count();
        if (self.leaves_ptr != lptr or count < self.leaves_synced) {
            self.leaves_ptr = lptr;
            self.leaves_synced = 0;
            self.leaves_ok = true;
            @memset(&self.shard_ok_cache, 0);
        }
        if (self.leaves_ok and self.leaves_synced < count) {
            var lid: usize = self.leaves_synced;
            while (lid < count) : (lid += 1) {
                const vm = pctx.leaves.var_mask_of(@intCast(lid));
                if ((vm & need) == 0) continue;
                const val = pctx.leaves.val_of(@intCast(lid));
                if (!leaf_matches_obligs(
                    pool,
                    val,
                    vm,
                    self.all_bool_mask,
                    self.all_int_mask,
                    self.all_str_mask,
                    self.all_rec_fcn_mask,
                    self.rec_fcn_key,
                )) {
                    self.leaves_ok = false;
                    break;
                }
            }
            self.leaves_synced = count;
        }
        if (!self.leaves_ok) return false;
        if (pctx.wbuf != null or pctx.leaves.sharded_active()) {
            return verify_row_nonbase_leaves(self, pool, pctx, need);
        }
        return true;
    }
};

threadlocal var tl_imp_opt: ImpOptTable = .{};

pub inline fn get_imp_opt_table(
    model: *const CompiledModel,
    schema: *const PackedSchema,
    pool: *const ValuePool,
    def_cache: *const DefCache,
    pc: *const PackedCode,
) *ImpOptTable {
    assert(schema.active);
    assert(pool.consistent());
    tl_imp_opt.prepare(model, schema, pool, def_cache, pc);
    return &tl_imp_opt;
}
