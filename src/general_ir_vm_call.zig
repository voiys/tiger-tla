//! VmExec memoized predicates, def calls and returns.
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
const eval = @import("eval.zig");
const ModelEnv = eval.ModelEnv;
const ir_types = @import("general_ir_types.zig");
const packed_row = @import("packed_row.zig");
const invalid_pc = ir_types.invalid_pc;
const Inst = ir_types.Inst;
const CompiledPred = ir_types.CompiledPred;
const CompiledDef = ir_types.CompiledDef;
const general_ir = @import("general_ir.zig");
const CompiledModel = general_ir.CompiledModel;
const EvalBoolResult = general_ir.EvalBoolResult;
const endpoint = @import("general_bfs_refinement_cache.zig");
const ImpProjItem = general_ir.ImpProjItem;
const ImpProjMask = general_ir.ImpProjMask;
const PackedExecCtx = general_ir.PackedExecCtx;
const RunOutcome = general_ir.RunOutcome;
const max_mask_vars = general_ir.max_mask_vars;
const ir_common = @import("general_ir_common.zig");
const imp_memo_sites = ir_common.imp_memo_sites;
const imp_memo_size = ir_common.imp_memo_size;
const max_unit_locals = ir_common.max_unit_locals;
const max_vm_calls = ir_common.max_vm_calls;
const max_vm_locals = ir_common.max_vm_locals;
const rec_memo_arena_cap = ir_common.rec_memo_arena_cap;
const rec_memo_size = ir_common.rec_memo_size;
const ir_packed = @import("general_ir_packed.zig");
const PackedCode = ir_packed.PackedCode;
const ir_vm = @import("general_ir_vm.zig");
const CallFrame = ir_vm.CallFrame;
const ImpMemoSlot = ir_vm.ImpMemoSlot;
const VmExec = ir_vm.VmExec;
const RunCtx = VmExec.RunCtx;
const StepStatus = VmExec.StepStatus;
const VmState = VmExec.VmState;
const decay_memo_site = VmExec.decay_memo_site;
const has_jit_entry = VmExec.has_jit_entry;
const inv_mask_is_strict_subset = VmExec.inv_mask_is_strict_subset;
const map_err = VmExec.map_err;
const mix_fp_128 = VmExec.mix_fp_128;
const mix_fp_u64 = VmExec.mix_fp_u64;
const pick_memo_victim = VmExec.pick_memo_victim;

pub fn eval_bool_memo(
    self: *VmExec,
    model: *const CompiledModel,
    entry: u32,
    env: *ModelEnv,
    cur: []const ValueId,
    read_mask: u64,
) error{OutOfMemory}!EvalBoolResult {
    assert(entry < model.code.len);
    assert(cur.len <= max_mask_vars);
    if (!inv_mask_is_strict_subset(@intCast(cur.len), read_mask)) {
        return self.eval_bool(model, entry, env, cur, null);
    }
    var slot: u16 = 0;
    var key = value.Fp128.zero;
    var active = false;
    if (try self.probe_inv_memo(
        model,
        entry,
        &env.pool,
        cur,
        null,
        read_mask,
        &slot,
        &key,
        &active,
    )) |hit| return .{ .ok = hit };
    const res = try self.eval_bool(model, entry, env, cur, null);
    if (active and res == .ok and self.inv_memo_model == model) {
        self.inv_memo[slot] = .{
            .gen = self.inv_memo_gen,
            .key_fp = key,
            .entry = entry,
            .is_packed = false,
            .result = res.ok,
        };
    }
    return res;
}

pub inline fn is_cheap_jit_entry(code: []const Inst, entry: u32) bool {
    assert(entry < code.len);
    const limit = @min(code.len, @as(usize, entry) + 20);
    var i: usize = entry;
    while (i < limit) : (i += 1) {
        switch (code[i].op) {
            .ret_bool, .ret_val => return true,
            .quant_init, .quant_init_bitset, .pair_quant_init, .choose_init => return false,
            .call_def, .build_begin, .set_cup, .set_diff, .set_cap => return false,
            .call_builtin => return false,
            else => {},
        }
    }
    return false;
}

pub fn eval_bool_packed_memo(
    self: *VmExec,
    model: *const CompiledModel,
    entry: u32,
    env: *ModelEnv,
    pctx: *PackedExecCtx,
    read_mask: u64,
) error{OutOfMemory}!EvalBoolResult {
    const code = pctx.code orelse model.code;
    assert(entry < code.len);
    assert(pctx.schema.active);
    if (!inv_mask_is_strict_subset(pctx.schema.n_vars, read_mask)) {
        return self.eval_bool_packed(model, entry, env, pctx);
    }
    if (has_jit_entry(model, pctx, entry) and is_cheap_jit_entry(code, entry)) {
        return self.eval_bool_packed(model, entry, env, pctx);
    }
    var slot: u16 = 0;
    var key = value.Fp128.zero;
    var active = false;
    if (try self.probe_inv_memo(
        model,
        entry,
        &env.pool,
        &.{},
        pctx,
        read_mask,
        &slot,
        &key,
        &active,
    )) |hit| return .{ .ok = hit };
    const res = try self.eval_bool_packed(model, entry, env, pctx);
    if (active and res == .ok and self.inv_memo_model == model and
        (pctx.pcode == null or self.inv_memo_pcode == pctx.pcode))
    {
        self.inv_memo[slot] = .{
            .gen = self.inv_memo_gen,
            .key_fp = key,
            .entry = entry,
            .is_packed = pctx.code != null,
            .result = res.ok,
        };
    }
    return res;
}

inline fn imp_proj_var_unchanged(
    pctx: *const PackedExecCtx,
    s_slots: []const packed_row.LeafId,
    t_slots: []const packed_row.LeafId,
    vi: u16,
) ?bool {
    assert(vi < pctx.schema.n_vars);
    assert(s_slots.len == t_slots.len);
    const start: usize = pctx.schema.var_slot_start[vi];
    const cnt: usize = pctx.schema.var_slot_count[vi];
    assert(start + cnt <= s_slots.len);
    for (start..start + cnt) |si| {
        const sv = s_slots[si];
        const tv = t_slots[si];
        if (sv == tv) continue;
        if (pctx.schema.slot_is_raw[si] or
            (pctx.leaves.is_shared_leaf(sv) and pctx.leaves.is_shared_leaf(tv)))
        {
            return false;
        }
        // Worker-local leaves may hold incomparable types whose `value_eq` errors;
        // bail out of memo key formation so direct evaluation preserves exact TLC errors.
        return null;
    }
    return true;
}

pub fn mix_imp_proj_fp(
    items: []const ImpProjItem,
    pctx: *const PackedExecCtx,
    s_slots: []const packed_row.LeafId,
    t_slots: []const packed_row.LeafId,
    h: *value.Fp128,
) bool {
    assert(s_slots.len == t_slots.len);
    assert(items.len <= packed_row.max_flat_slots + packed_row.max_vars);
    var unch_bits: u64 = 0;
    var has_unch = false;
    for (items) |it| {
        if (it.word_mask == 0) {
            assert(!it.is_raw);
            assert(it.slot < pctx.schema.n_vars);
            assert(it.slot < 64);
            has_unch = true;
            const eq = imp_proj_var_unchanged(pctx, s_slots, t_slots, it.slot) orelse return false;
            if (eq) unch_bits |= @as(u64, 1) << @intCast(it.slot);
            continue;
        }
        const sv = s_slots[it.slot];
        const tv = t_slots[it.slot];
        if (it.is_raw) {
            const ms = sv & it.word_mask;
            const mt = tv & it.word_mask;
            mix_fp_u64(h, @as(u64, ms) | (@as(u64, mt) << 32));
        } else if (pctx.leaves.is_shared_leaf(sv) and pctx.leaves.is_shared_leaf(tv)) {
            mix_fp_u64(h, @as(u64, sv) | (@as(u64, tv) << 32));
        } else {
            if (sv == packed_row.leaf_none or tv == packed_row.leaf_none or pctx.wbuf == null) {
                return false;
            }
            mix_fp_u64(h, 0x5A5A_A5A5);
            mix_fp_128(h, packed_row.WorkerLeafBuf.fp_of(pctx.leaves, pctx.wbuf, sv));
            mix_fp_128(h, packed_row.WorkerLeafBuf.fp_of(pctx.leaves, pctx.wbuf, tv));
        }
    }
    if (has_unch) mix_fp_u64(h, unch_bits ^ 0xA5A5_5A5A_A5A5_5A5A);
    return true;
}

pub fn ensure_imp_memo(
    self: *VmExec,
    model: *const CompiledModel,
    pcode: *const PackedCode,
    pool: *const ValuePool,
) error{OutOfMemory}!void {
    assert(pool.consistent());
    assert(imp_memo_size > 0);
    assert(std.math.isPowerOfTwo(imp_memo_size));
    try self.ensure_inv_memo(model, pcode, pool);
    if (self.imp_memo.len == 0) {
        const want_len = imp_memo_size >> self.memo_scale_shift;
        assert(want_len > 0);
        assert(std.math.isPowerOfTwo(want_len));
        const mem = try pool.gpa.alloc(ImpMemoSlot, want_len);
        @memset(mem, .{});
        self.imp_memo = mem;
        self.imp_memo_gpa = pool.gpa;
    }
}

pub inline fn probe_imp_memo(
    self: *VmExec,
    shared: ?*const general_ir.SharedImpMemo,
    site: usize,
    imp_idx: u16,
    key: value.Fp128,
) ?bool {
    assert(site < imp_memo_sites);
    assert(self.imp_memo.len > 0);
    self.imp_memo_probes[site] += 1;
    if (shared) |sm| {
        if (sm.probe(key)) |ok| {
            self.imp_memo_hits[site] += 1;
            return ok;
        }
    }
    assert(std.math.isPowerOfTwo(self.imp_memo.len));
    const s0: usize = @intCast(key.lo & (self.imp_memo.len - 1));
    for ([_]usize{ s0, s0 ^ 1 }) |idx| {
        const sl = &self.imp_memo[idx];
        if (sl.gen == self.inv_memo_gen and sl.imp_idx == imp_idx and sl.key_fp.eql(key)) {
            self.imp_memo_hits[site] += 1;
            return sl.result;
        }
    }
    return null;
}

pub fn store_imp_memo(
    self: *VmExec,
    shared: ?*const general_ir.SharedImpMemo,
    site: usize,
    imp_idx: u16,
    key: value.Fp128,
    ok: bool,
) void {
    assert(site < imp_memo_sites);
    assert(self.imp_memo.len > 0);
    if (shared) |sm| {
        if (sm.put(key, ok)) return;
    }
    const s0: usize = @intCast(key.lo & (self.imp_memo.len - 1));
    const victim = pick_memo_victim(
        self.imp_memo,
        self.inv_memo_gen,
        s0,
        s0 ^ 1,
        self.imp_memo_probes[site],
    );
    self.imp_memo[victim] = .{
        .gen = self.inv_memo_gen,
        .key_fp = key,
        .imp_idx = imp_idx,
        .result = ok,
    };
}

pub fn eval_imp_packed_memo(
    self: *VmExec,
    model: *const CompiledModel,
    entry: u32,
    imp_idx: u16,
    proj: ImpProjMask,
    env: *ModelEnv,
    pctx: *PackedExecCtx,
) error{OutOfMemory}!EvalBoolResult {
    const pcode = pctx.pcode.?;
    const t_slots = pctx.nxt_slots.?;
    assert(proj.active);
    assert(entry < pcode.code.len);
    assert(pctx.cur_slots.len == t_slots.len);
    const site: usize = @as(usize, imp_idx) & (imp_memo_sites - 1);
    const perm_ptr: *const value.Arena = env.pool.shared_perm orelse &env.pool.arenas[0];
    if (self.inv_memo_model == model and self.inv_memo_pcode == pcode and
        self.inv_memo_perm == perm_ptr)
    {
        const fast_probes = self.imp_memo_probes[site];
        if (fast_probes >= 256 and @as(u32, self.imp_memo_hits[site]) * 8 < fast_probes) {
            return self.eval_bool_packed(model, entry, env, pctx);
        }
    }
    const items = pcode.imp_proj_items[proj.item_start..][0..proj.item_len];
    try self.ensure_imp_memo(model, pcode, &env.pool);
    decay_memo_site(&self.imp_memo_probes[site], &self.imp_memo_hits[site], 1024);
    const probes = self.imp_memo_probes[site];
    if (probes >= 256 and @as(u32, self.imp_memo_hits[site]) * 8 < probes) {
        return self.eval_bool_packed(model, entry, env, pctx);
    }
    var key: value.Fp128 = .{
        .lo = (@as(u64, imp_idx) +% 0x9E37_79B9_7F4A_7C15) *% 0xBF58_476D_1CE4_E5B9,
        .hi = (@as(u64, entry) +% 0x517C_C1B7_2722_0A95) *% 0x94D0_49BB_1331_11EB,
    };
    if (!mix_imp_proj_fp(items, pctx, pctx.cur_slots, t_slots, &key)) {
        return self.eval_bool_packed(model, entry, env, pctx);
    }
    if (probe_imp_memo(self, pctx.shared_imp_memo, site, imp_idx, key)) |ok| {
        return .{ .ok = ok };
    }
    const res = try self.eval_bool_packed(model, entry, env, pctx);
    if (res == .ok and self.inv_memo_model == model and self.inv_memo_pcode == pcode) {
        store_imp_memo(self, pctx.shared_imp_memo, site, imp_idx, key, res.ok);
    }
    return res;
}

pub const ImpLookup = union(enum) {
    unknown,
    non_implied,
    ordinal: u16,
};

pub inline fn resolve_imp_proj_by_ord(
    model: *const CompiledModel,
    pc: *const PackedCode,
    entry: u32,
    ord: u16,
) ?PackedCode.ImpProjHit {
    assert(entry != invalid_pc);
    assert(pc.imp_proj_masks.len == 0 or pc.imp_proj_masks.len == pc.imp_entries.len);
    if (pc.imp_proj_masks.len == 0) return null;
    if (pc.imp_entries.len != model.implied_actions.len) return pc.find_imp_proj(entry);
    if (ord < pc.imp_entries.len and pc.imp_entries[ord] == entry) {
        const proj = pc.imp_proj_masks[ord];
        if (!proj.active) return null;
        return .{ .idx = ord, .proj = proj };
    }
    return pc.find_imp_proj(entry);
}

pub fn eval_pred_packed_indexed(
    self: *VmExec,
    model: *const CompiledModel,
    ci: CompiledPred,
    entry: u32,
    lookup: ImpLookup,
    env: *ModelEnv,
    pctx: *PackedExecCtx,
) error{OutOfMemory}!EvalBoolResult {
    const code = pctx.code orelse model.code;
    assert(entry < code.len);
    assert(pctx.schema.active);
    if (pctx.nxt_slots != null and pctx.code != null) {
        if (pctx.pcode) |pc| {
            const hit: ?PackedCode.ImpProjHit = switch (lookup) {
                .ordinal => |ord| resolve_imp_proj_by_ord(model, pc, entry, ord),
                .non_implied => null,
                .unknown => pc.find_imp_proj(entry),
            };
            if (hit) |ih| {
                return self.eval_imp_packed_memo(model, entry, ih.idx, ih.proj, env, pctx);
            }
        }
    }
    if (pctx.nxt_slots == null and ci.masks_closed and ci.is_pure_total and
        ci.read_cur_mask != 0)
    {
        return self.eval_bool_packed_memo(model, entry, env, pctx, ci.read_cur_mask);
    }
    return self.eval_bool_packed(model, entry, env, pctx);
}

pub fn eval_pred_packed_auto(
    self: *VmExec,
    model: *const CompiledModel,
    ci: CompiledPred,
    entry: u32,
    env: *ModelEnv,
    pctx: *PackedExecCtx,
) error{OutOfMemory}!EvalBoolResult {
    return eval_pred_packed_indexed(self, model, ci, entry, .unknown, env, pctx);
}

pub fn is_tail_call(self: *const VmExec, rc: *const RunCtx, def_id: u16, st: *const VmState) bool {
    assert(st.call_depth <= max_vm_calls);
    assert(st.pc < rc.code.len);
    if (st.call_depth == 0) return false;
    const top = self.calls[st.call_depth - 1];
    if (top.def_id != def_id or top.memo_active) return false;
    if (st.lp != top.lp_base or st.ep != top.ep_base or
        st.bp != top.bp_base or st.cp != top.cp_base or st.tp != top.tp_base) return false;
    var target = st.pc;
    for (0..3) |_| {
        const nxt = rc.code[target];
        if (nxt.op == .ret_def) return true;
        if (nxt.op != .jmp) return false;
        target = st.base + nxt.a;
    }
    return rc.code[target].op == .ret_def;
}

pub inline fn store_call0(
    self: *VmExec,
    rc: *const RunCtx,
    def_id: u16,
    primed_swap: bool,
    res: ValueId,
    st: *VmState,
) void {
    assert(def_id < rc.model.rec_defs.len);
    assert(res != none);
    const def = rc.model.rec_defs[def_id];
    if (!def.is_pure or def.arity != 0 or def_id >= 64 or st.primed_swap_depth != 0) return;
    const bit = @as(u64, 1) << @intCast(def_id);
    if (!primed_swap) {
        self.call0_vals[def_id] = res;
        st.call0_mask |= bit;
    } else if (rc.acts == null and !rc.enabled_plain and rc.enabled_vars == null) {
        self.call0_primed_vals[def_id] = res;
        st.call0_primed_mask |= bit;
    }
}

pub inline fn apply_primed_swap(
    self: *const VmExec,
    rc: *RunCtx,
    def: CompiledDef,
    st: *const VmState,
) bool {
    assert(def.arity == 0);
    if (rc.packed_ctx) |pc| {
        if (pc.nxt_slots) |ns| {
            pc.cur_slots = ns;
            pc.state_fp_len = 0;
            return true;
        }
        if (!def.is_pure or (def.read_cur_mask & ~st.nxt_packed_mask) != 0) return false;
        pc.cur_slots = self.nxt_packed[0..pc.schema.total_slots];
        pc.state_fp_len = 0;
        return true;
    }
    if (rc.nxt) |nxt| {
        rc.cur = nxt;
        return true;
    }
    if (!def.is_pure or rc.n_vars > max_mask_vars) return false;
    var m = def.read_cur_mask;
    while (m != 0) {
        const vi: usize = @intCast(@ctz(m));
        m &= m - 1;
        if (vi >= rc.n_vars or self.nxt_buf[vi] == none) return false;
    }
    rc.cur = self.nxt_buf[0..rc.n_vars];
    return true;
}

pub noinline fn exec_call_def(
    self: *VmExec,
    rc_orig: *const RunCtx,
    rc: *RunCtx,
    inst: Inst,
    st: *VmState,
) error{OutOfMemory}!?RunOutcome {
    assert(inst.a < rc.model.rec_defs.len);
    const def = rc.model.rec_defs[inst.a];
    if (def.entry == invalid_pc) return .fallback;
    const arity: usize = def.arity;
    assert(st.sp >= arity);
    assert(def.num_locals >= arity);
    const primed_swap = inst.flags != 0;
    var frame: CallFrame = .{
        .ret_pc = st.pc,
        .prev_base = st.base,
        .prev_local_base = st.local_base,
        .def_id = inst.a,
        .lp_base = st.lp,
        .ep_base = st.ep,
        .bp_base = st.bp,
        .cp_base = st.cp,
        .tp_base = st.tp,
        .primed_swap = primed_swap,
        .prev_cur = rc.cur,
        .prev_cur_slots = if (rc.packed_ctx) |pc| pc.cur_slots else &.{},
    };
    if (primed_swap) {
        if (arity != 0 or !self.apply_primed_swap(rc, def, st)) return .fallback;
    }
    const args = self.stack[st.sp - arity .. st.sp];
    if (def.is_pure and arity <= 4 and !(self.skip_top_rec_memo and st.call_depth == 0)) {
        const result = if (endpoint.eligible(rc, def))
            try endpoint.probe(self, rc, inst.a, false, &frame)
        else
            try self.probe_rec_memo(
                rc,
                inst.a,
                def.read_cur_mask,
                args,
                &frame.memo_slot,
                &frame.memo_key,
                &frame.memo_active,
            );
        if (result) |hit| {
            if (primed_swap) {
                rc.cur = frame.prev_cur;
                if (rc.packed_ctx) |pc| {
                    pc.cur_slots = frame.prev_cur_slots;
                    pc.state_fp_len = 0;
                }
            }
            self.store_call0(rc, inst.a, primed_swap, hit, st);
            st.sp -= arity;
            self.stack[st.sp] = hit;
            st.sp += 1;
            return null;
        }
    }
    return self.exec_call_enter(rc_orig, rc, inst, st, frame);
}

pub inline fn exec_call_enter(
    self: *VmExec,
    rc_orig: *const RunCtx,
    rc: *RunCtx,
    inst: Inst,
    st: *VmState,
    frame: CallFrame,
) error{OutOfMemory}!?RunOutcome {
    assert(frame.def_id == inst.a);
    assert(frame.ret_pc == st.pc);
    const def = rc.model.rec_defs[inst.a];
    const arity: usize = def.arity;
    assert(st.sp >= arity);
    assert(def.num_locals >= arity);
    const args = self.stack[st.sp - arity .. st.sp];
    const use_packed_rec = if (rc.packed_ctx) |pctx|
        pctx.code != null and rc.code.ptr == pctx.code.?.ptr and
            inst.a < pctx.rec_entries.len and pctx.rec_entries[inst.a] != invalid_pc
    else
        false;
    const target_entry: u32 = if (use_packed_rec)
        rc.packed_ctx.?.rec_entries[inst.a]
    else
        def.entry;
    if (arity > 0 and self.is_tail_call(rc, inst.a, st)) {
        if (st.tail_calls >= 16_384) return .fallback;
        st.tail_calls += 1;
        @memcpy(self.locals[st.local_base..][0..arity], args);
        st.sp -= arity;
        if (def.num_locals > arity) {
            @memset(self.locals[st.local_base + arity .. st.local_base + def.num_locals], none);
        }
        st.base = target_entry;
        st.pc = target_entry;
        return null;
    }
    const new_local_base: u16 = if (st.call_depth == 0)
        @as(u16, max_unit_locals)
    else
        st.local_base + rc.model.rec_defs[self.calls[st.call_depth - 1].def_id].num_locals;
    if (st.call_depth >= max_vm_calls or
        @as(usize, new_local_base) + def.num_locals > max_vm_locals)
    {
        return .fallback;
    }
    self.calls[st.call_depth] = frame;
    if (arity > 0) @memcpy(self.locals[new_local_base..][0..arity], args);
    st.sp -= arity;
    if (def.num_locals > arity) {
        @memset(self.locals[new_local_base + arity .. new_local_base + def.num_locals], none);
    }
    if (st.call_depth == 0 and !use_packed_rec) {
        rc.code = rc_orig.model.code;
        rc.spans = rc_orig.model.spans;
    }
    if (frame.primed_swap) st.primed_swap_depth += 1;
    st.call_depth += 1;
    st.local_base = new_local_base;
    st.base = target_entry;
    st.pc = target_entry;
    return null;
}

pub noinline fn exec_ret_def(
    self: *VmExec,
    rc_orig: *const RunCtx,
    rc: *RunCtx,
    cur_pc: usize,
    st: *VmState,
) error{OutOfMemory}!void {
    assert(st.call_depth > 0);
    assert(st.sp > 0);
    assert(cur_pc < rc.spans.len);
    st.call_depth -= 1;
    const fr = self.calls[st.call_depth];
    assert(st.lp == fr.lp_base);
    assert(st.ep == fr.ep_base);
    assert(st.bp == fr.bp_base);
    assert(st.cp == fr.cp_base);
    assert(st.tp == fr.tp_base);
    const want_rec_len = rec_memo_size >> self.memo_scale_shift;
    if (fr.memo_active and self.rec_memo.len == want_rec_len and
        self.rec_memo_model == rc.model and
        (fr.memo_tag == 0 or !rc.pool.has_lazy(self.stack[st.sp - 1])))
    {
        const res = try normalize_const_memo_set(
            rc.pool,
            rc.model.rec_defs[fr.def_id].read_cur_mask == 0,
            self.stack[st.sp - 1],
        );
        self.stack[st.sp - 1] = res;
        if (!ValuePool.is_scratch(res)) {
            self.rec_memo[fr.memo_slot] = .{
                .gen = self.rec_memo_gen,
                .key_fp = fr.memo_key,
                .def_id = fr.def_id | fr.memo_tag,
                .is_perm = true,
                .result = res,
            };
            self.rec_memo_sync.ver +%= 1;
            if (self.rec_memo_sync.ver == 0) self.rec_memo_sync.ver = 1;
        } else if (!rc.pool.has_lazy_above(res, 0)) {
            if (try self.try_store_rec_memo_perm(rc.pool, fr, res)) {
                self.stack[st.sp - 1] = self.rec_memo[fr.memo_slot].result;
            } else {
                try self.store_rec_memo_scratch(rc, fr, res);
            }
        }
    }
    if (fr.primed_swap) {
        assert(st.primed_swap_depth > 0);
        st.primed_swap_depth -= 1;
        rc.cur = fr.prev_cur;
        if (rc.packed_ctx) |pc| {
            pc.cur_slots = fr.prev_cur_slots;
            pc.state_fp_len = 0;
        }
    }
    self.store_call0(rc, fr.def_id, fr.primed_swap, self.stack[st.sp - 1], st);
    st.pc = fr.ret_pc;
    st.base = fr.prev_base;
    st.local_base = fr.prev_local_base;
    if (st.call_depth == 0) {
        rc.code = rc_orig.code;
        rc.spans = rc_orig.spans;
    }
}

pub fn try_store_rec_memo_perm(
    self: *VmExec,
    pool: *ValuePool,
    fr: CallFrame,
    res: ValueId,
) error{OutOfMemory}!bool {
    assert(res != none);
    assert(pool.empty_set != none);
    if (pool.shared_perm != null or self.rec_memo_promoted >= 4096) return false;
    if (!pool.get(res).fin) return false;
    const err_len = pool.err_msg.items.len;
    const pv = pool.promote(res) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => {
            pool.restore_err_len(err_len);
            return false;
        },
    };
    self.rec_memo_promoted += 1;
    self.rec_memo_sync.ver +%= 1;
    if (self.rec_memo_sync.ver == 0) self.rec_memo_sync.ver = 1;
    self.rec_memo[fr.memo_slot] = .{
        .gen = self.rec_memo_gen,
        .key_fp = fr.memo_key,
        .def_id = fr.def_id | fr.memo_tag,
        .is_perm = true,
        .result = pv,
    };
    return true;
}

pub fn store_rec_memo_scratch(
    self: *VmExec,
    rc: *const RunCtx,
    fr: CallFrame,
    res: ValueId,
) error{OutOfMemory}!void {
    assert(res != none);
    assert(rc.pool.empty_set != none);
    const mp = try self.ensure_rec_memo_pool(rc);
    const arena_cap = rec_memo_arena_cap >> self.memo_scale_shift;
    assert(arena_cap > 0);
    if (mp.scratch_count() >= arena_cap) {
        mp.reset_scratch();
        self.rec_memo_gen +%= 1;
        if (self.rec_memo_gen == 0) self.rec_memo_gen = 1;
    }
    const err_len = mp.err_msg.items.len;
    const cached = mp.clone_to_scratch_from(rc.pool, res) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => blk: {
            mp.restore_err_len(err_len);
            break :blk none;
        },
    };
    if (cached != none) {
        self.rec_memo[fr.memo_slot] = .{
            .gen = self.rec_memo_gen,
            .key_fp = fr.memo_key,
            .def_id = fr.def_id | fr.memo_tag,
            .is_perm = false,
            .result = cached,
            .local_epoch = rc.pool.scratch_epoch,
            .local_pool = rc.pool,
            .local_result = res,
        };
    }
}

pub fn normalize_const_memo_set(
    pool: *ValuePool,
    is_const: bool,
    res: ValueId,
) error{OutOfMemory}!ValueId {
    assert(res != none);
    assert(pool.consistent());
    if (!is_const or !pool.is_set(res)) return res;
    const tg = pool.tag(res);
    if (tg == .set_enum or tg == .interval or !pool.enumerable(res)) return res;
    const ks = pool.known_size(res);
    if (ks < 0 or ks > 128) return res;
    const err_len = pool.err_msg.items.len;
    return pool.elems(res) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => blk: {
            pool.restore_err_len(err_len);
            break :blk res;
        },
    };
}

/// `fail_outcome` for a pool/stdlib error (OOM propagates, anything else maps to `st`).
pub inline fn lift(self: *VmExec, err: value.Error, span: NodeId) error{OutOfMemory}!RunOutcome {
    return self.fail_outcome(try map_err(err), span);
}

pub fn fail_outcome(self: *VmExec, st: StepStatus, span: NodeId) RunOutcome {
    assert(st != .ok);
    assert(span != invalid);
    if (st == .eval_failed) {
        self.err_node = span;
        return .eval_failed;
    }
    return .fallback;
}

pub fn bind_loop_val(
    self: *VmExec,
    pool: *ValuePool,
    val_slot: u16,
    arity: u8,
    elem: ValueId,
) StepStatus {
    assert(val_slot < max_vm_locals);
    assert(elem != none);
    self.locals[val_slot] = elem;
    if (arity == 0) return .ok;
    assert(@as(usize, val_slot) + 1 + arity <= max_vm_locals);
    if (pool.tag(elem) != .tuple or pool.fcn_len(elem) != arity) return .eval_failed;
    const kids = pool.kids_slice(elem);
    var k: usize = 0;
    while (k < arity) : (k += 1) self.locals[val_slot + 1 + k] = kids[k];
    return .ok;
}
