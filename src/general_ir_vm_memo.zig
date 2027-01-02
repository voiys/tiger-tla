//! VmExec recursive-def and invariant memo tables.
const std = @import("std");
const assert = std.debug.assert;
const endpoint = @import("general_bfs_refinement_cache.zig");
const ast = @import("ast.zig");
const NodeId = ast.NodeId;
const intern = @import("intern.zig");
const invalid = intern.invalid_id;
const value = @import("value.zig");
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const none = value.none;
const ir_types = @import("general_ir_types.zig");
const jit_rt = @import("jit_rt.zig");
const packed_row = @import("packed_row.zig");
const invalid_pc = ir_types.invalid_pc;
const general_ir = @import("general_ir.zig");
const CompiledModel = general_ir.CompiledModel;
const PackedExecCtx = general_ir.PackedExecCtx;
const max_mask_vars = general_ir.max_mask_vars;
const max_vm_stack = general_ir.max_vm_stack;
const ir_common = @import("general_ir_common.zig");
const inv_memo_sites = ir_common.inv_memo_sites;
const inv_memo_size = ir_common.inv_memo_size;
const max_rec_defs = ir_common.max_rec_defs;
const rec_memo_size = ir_common.rec_memo_size;
const ir_packed = @import("general_ir_packed.zig");
const PackedCode = ir_packed.PackedCode;
const ir_vm = @import("general_ir_vm.zig");
const InvMemoSlot = ir_vm.InvMemoSlot;
const RecMemoSlot = ir_vm.RecMemoSlot;
const VmExec = ir_vm.VmExec;
const AstInvMemoProbe = VmExec.AstInvMemoProbe;
const Packed0Probe = VmExec.Packed0Probe;
const RunCtx = VmExec.RunCtx;
const decay_memo_site = VmExec.decay_memo_site;
const mix_fp_128 = VmExec.mix_fp_128;
const mix_fp_u64 = VmExec.mix_fp_u64;
const mix_packed_slots_fp = VmExec.mix_packed_slots_fp;
const pick_memo_victim = VmExec.pick_memo_victim;

pub fn mix_state_mask_fp(
    pool: *ValuePool,
    cur: []const ValueId,
    pctx: ?*const PackedExecCtx,
    read_mask: u64,
    h: *value.Fp128,
) error{OutOfMemory}!bool {
    assert(pool.consistent());
    assert(pctx != null or cur.len <= max_mask_vars);
    if (read_mask == 0) return true;
    if (pctx) |pc| {
        var m = read_mask;
        while (m != 0) {
            const vi: usize = @intCast(@ctz(m));
            m &= m - 1;
            if (vi >= pc.schema.n_vars) return false;
            const st: usize = pc.schema.var_slot_start[vi];
            const cnt: usize = pc.schema.var_slot_count[vi];
            if (!mix_packed_slots_fp(pc, st, cnt, h)) return false;
        }
        return true;
    }
    const err_len = pool.err_msg.items.len;
    var m = read_mask;
    while (m != 0) {
        const vi: usize = @intCast(@ctz(m));
        m &= m - 1;
        if (vi >= cur.len) return false;
        const v = cur[vi];
        if (!pool.get(v).fin or pool.has_lazy_above(v, 0)) return false;
        const fp = pool.value_fp(v) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => {
                pool.restore_err_len(err_len);
                return false;
            },
        };
        mix_fp_128(h, fp);
    }
    return true;
}

const state_mask_fp_seed: value.Fp128 = .{
    .lo = 0x517C_C1B7_2722_0A95,
    .hi = 0x94D0_49BB_1331_11EB,
};

fn cached_packed_state_mask_fp(
    pc: *PackedExecCtx,
    read_mask: u64,
) ?value.Fp128 {
    assert(read_mask != 0);
    assert(pc.schema.active);
    const ptr = @intFromPtr(pc.cur_slots.ptr);
    if (pc.state_fp_slots_ptr != ptr) {
        pc.state_fp_len = 0;
        pc.state_fp_slots_ptr = ptr;
    }
    const mat_bits: u8 = pc.state_fp_len & 0xF0;
    const len: usize = pc.state_fp_len & 0x0F;
    assert(len <= pc.state_fp_masks.len);
    for (0..len) |i| {
        if (pc.state_fp_masks[i] == read_mask) return pc.state_fp_vals[i];
    }
    var state_fp = state_mask_fp_seed;
    var m = read_mask;
    while (m != 0) {
        const vi: usize = @intCast(@ctz(m));
        m &= m - 1;
        if (vi >= pc.schema.n_vars) return null;
        const st: usize = pc.schema.var_slot_start[vi];
        const cnt: usize = pc.schema.var_slot_count[vi];
        if (!mix_packed_slots_fp(pc, st, cnt, &state_fp)) return null;
    }
    if (len < pc.state_fp_masks.len) {
        pc.state_fp_masks[len] = read_mask;
        pc.state_fp_vals[len] = state_fp;
        pc.state_fp_len = mat_bits | @as(u8, @intCast(len + 1));
    }
    return state_fp;
}

pub fn compute_def_memo_key(
    rc: *const RunCtx,
    def_id: u16,
    read_mask: u64,
    args: []const ValueId,
) error{OutOfMemory}!?value.Fp128 {
    assert(args.len <= 4);
    assert(rc.pool.consistent());
    var h: value.Fp128 = .{
        .lo = (@as(u64, def_id) +% 0x9E37_79B9_7F4A_7C15) *% 0xBF58_476D_1CE4_E5B9,
        .hi = (@as(u64, args.len) << 1) | @intFromBool(rc.packed_ctx != null),
    };
    if (read_mask != 0) {
        if (rc.packed_ctx) |pc| {
            const sfp = cached_packed_state_mask_fp(pc, read_mask) orelse return null;
            mix_fp_128(&h, sfp);
        } else if (!try mix_state_mask_fp(rc.pool, rc.cur, null, read_mask, &h)) {
            return null;
        }
    }
    var perm_mask: u64 = 0;
    const err_len = rc.pool.err_msg.items.len;
    for (args, 0..) |a, ai| {
        if (ValuePool.is_small_int(a) or ValuePool.is_bool(a)) {
            mix_fp_u64(&h, a);
            continue;
        }
        const ea = rc.pool.get(a);
        if (!ea.fin or rc.pool.has_lazy_above(a, 0)) return null;
        if (!ValuePool.is_scratch(a) and ea.deep) {
            perm_mask |= @as(u64, 1) << @intCast(ai);
            mix_fp_u64(&h, a);
            continue;
        }
        const fp = rc.pool.value_fp(a) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => {
                rc.pool.restore_err_len(err_len);
                return null;
            },
        };
        mix_fp_128(&h, fp);
    }
    if (perm_mask != 0) h.hi ^= (perm_mask << 8) *% 0x9E37_79B9_7F4A_7C15;
    return h;
}

pub fn ensure_rec_memo(self: *VmExec, rc: *const RunCtx) error{OutOfMemory}!void {
    assert(rc.pool.consistent());
    assert(rc.model.rec_defs.len > 0);
    const perm_ptr: *const value.Arena = rc.pool.shared_perm orelse &rc.pool.arenas[0];
    if (self.rec_memo_model != rc.model or self.rec_memo_perm != perm_ptr) {
        if (self.rec_memo_pool) |mp| {
            mp.deinit();
            (self.rec_memo_gpa orelse rc.pool.gpa).destroy(mp);
            self.rec_memo_pool = null;
        }
        self.rec_memo_perm = perm_ptr;
        self.rec_memo_model = rc.model;
        self.rec_memo_gen +%= 1;
        if (self.rec_memo_gen == 0) self.rec_memo_gen = 1;
        self.rec_memo_promoted = 0;
        self.rec_memo_sync = .{};
        @memset(&self.rec_memo_probes, 0);
        @memset(&self.rec_memo_hits, 0);
        self.rec_memo_disabled_mask = 0;
        if (comptime jit_rt.supported) self.jit_ctx.rec_memo_disabled_mask = 0;
    }
    if (self.rec_memo.len == 0) {
        const want_len = rec_memo_size >> self.memo_scale_shift;
        assert(want_len > 0);
        assert(std.math.isPowerOfTwo(want_len));
        const mem = try rc.pool.gpa.alloc(RecMemoSlot, want_len);
        @memset(mem, .{});
        self.rec_memo = mem;
        self.rec_memo_gpa = rc.pool.gpa;
    }
}

pub fn ensure_rec_memo_pool(self: *VmExec, rc: *const RunCtx) error{OutOfMemory}!*ValuePool {
    assert(rc.pool.consistent());
    assert(self.rec_memo_model == rc.model);
    if (self.rec_memo_pool) |mp| return mp;
    const mgpa = self.rec_memo_gpa orelse rc.pool.gpa;
    const master: *const ValuePool = rc.pool.shared_perm_pool orelse rc.pool;
    const mp = try mgpa.create(ValuePool);
    errdefer mgpa.destroy(mp);
    try ValuePool.init_worker(mp, mgpa, master);
    self.rec_memo_pool = mp;
    self.rec_memo_gpa = mgpa;
    return mp;
}

pub fn fetch_rec_memo_slot(
    self: *VmExec,
    pool: *ValuePool,
    slot: *RecMemoSlot,
) error{OutOfMemory}!?ValueId {
    assert(pool.empty_set != none);
    assert(slot.result != none);
    if (slot.is_perm) return slot.result;
    if (slot.local_epoch == pool.scratch_epoch and slot.local_pool == pool and
        slot.local_result != none)
    {
        return slot.local_result;
    }
    const mp = self.rec_memo_pool orelse return null;
    const err_len = pool.err_msg.items.len;
    const local_res = pool.clone_to_scratch_from(mp, slot.result) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => {
            pool.restore_err_len(err_len);
            return null;
        },
    };
    slot.local_epoch = pool.scratch_epoch;
    slot.local_pool = pool;
    slot.local_result = local_res;
    return local_res;
}

pub inline fn hash_packed0_slots(def_id: u16, svals: []const packed_row.LeafId) value.Fp128 {
    assert(svals.len > 0);
    assert(svals.len <= 4);
    assert(def_id < 64);
    var state_fp = state_mask_fp_seed;
    var k: usize = 0;
    while (k < svals.len) : (k += 1) {
        if (k + 1 < svals.len) {
            mix_fp_u64(&state_fp, @as(u64, svals[k]) | (@as(u64, svals[k + 1]) << 32));
            k += 1;
        } else {
            mix_fp_u64(&state_fp, svals[k]);
        }
    }
    var key_fp: value.Fp128 = .{
        .lo = (@as(u64, def_id) +% 0x9E37_79B9_7F4A_7C15) *% 0xBF58_476D_1CE4_E5B9,
        .hi = 1,
    };
    mix_fp_128(&key_fp, state_fp);
    return key_fp;
}

pub fn try_rec_memo_packed0(
    self: *VmExec,
    rc: *const RunCtx,
    pc: *const PackedExecCtx,
    cur_slots: []const packed_row.LeafId,
    def_id: u16,
    read_mask: u64,
    mru_way: u1,
    sp: *usize,
) error{OutOfMemory}!Packed0Probe {
    assert(def_id < 64);
    assert(sp.* <= max_vm_stack);
    assert(read_mask != 0);
    assert(@popCount(read_mask) == 1);
    if (sp.* >= max_vm_stack) return .ineligible;
    const vi: usize = @intCast(@ctz(read_mask));
    if (vi >= pc.schema.n_vars) return .ineligible;
    const st: usize = pc.schema.var_slot_start[vi];
    const cnt: usize = pc.schema.var_slot_count[vi];
    if (cnt == 0 or cnt > 4) return .ineligible;
    var svals: [4]packed_row.LeafId = @splat(0);
    for (0..cnt) |k| {
        const si = st + k;
        const lid = cur_slots[si];
        if (!pc.schema.slot_is_raw[si] and !pc.leaves.is_shared_leaf(lid)) {
            return .ineligible;
        }
        svals[k] = lid;
    }
    const gen = self.rec_memo_gen;
    const cnt_u8: u8 = @intCast(cnt);
    var refill_way: usize = mru_way;
    if (try_rec_memo_mru(self, rc, def_id, cnt, svals, &refill_way)) |res| {
        self.stack[sp.*] = res;
        sp.* += 1;
        return .{ .hit = res };
    }
    const key_fp = hash_packed0_slots(def_id, svals[0..cnt]);
    assert(self.rec_memo.len > 0);
    assert(std.math.isPowerOfTwo(self.rec_memo.len));
    const s0: usize = @intCast(key_fp.lo & (self.rec_memo.len - 1));
    for ([_]usize{ s0, s0 ^ 1 }) |idx| {
        const slot = &self.rec_memo[idx];
        if (slot.gen != gen or slot.def_id != def_id or !slot.key_fp.eql(key_fp)) continue;
        const res = (try self.fetch_rec_memo_slot(rc.pool, slot)) orelse return .miss;
        self.rec0_mru[def_id][refill_way] = .{
            .gen = gen,
            .slot_count = cnt_u8,
            .is_perm = slot.is_perm,
            .slots = svals,
            .result = slot.result,
            .local_epoch = slot.local_epoch,
            .local_pool = slot.local_pool,
            .local_result = slot.local_result,
        };
        self.bump_rec_memo_hit(def_id);
        self.stack[sp.*] = res;
        sp.* += 1;
        return .{ .hit = res };
    }
    return .miss;
}

fn try_rec_memo_mru(
    self: *VmExec,
    rc: *const RunCtx,
    def_id: u16,
    cnt: usize,
    svals: [4]packed_row.LeafId,
    refill_way: *usize,
) ?ValueId {
    assert(def_id < 64);
    assert(cnt > 0);
    assert(cnt <= 4);
    const gen = self.rec_memo_gen;
    const cnt_u8: u8 = @intCast(cnt);
    const want: u128 = @bitCast(svals);
    for (&self.rec0_mru[def_id], 0..) |*mru, wi| {
        if (mru.gen != gen or mru.slot_count != cnt_u8) continue;
        if (@as(u128, @bitCast(mru.slots)) != want) continue;
        if (mru.is_perm) return mru.result;
        if (mru.local_epoch == rc.pool.scratch_epoch and mru.local_pool == rc.pool and
            mru.local_result != none) return mru.local_result;
        refill_way.* = wi;
    }
    return null;
}

pub inline fn bump_rec_memo_hit(self: *VmExec, def_id: u16) void {
    assert(def_id < max_rec_defs);
    assert(self.rec_memo_hits[def_id] <= self.rec_memo_probes[def_id]);
    if (self.rec_memo_probes[def_id] >= 512) {
        self.rec_memo_probes[def_id] >>= 1;
        self.rec_memo_hits[def_id] >>= 1;
    }
    self.rec_memo_probes[def_id] += 1;
    self.rec_memo_hits[def_id] += 1;
}

pub inline fn rec_memo_ready(self: *const VmExec, rc: *const RunCtx, def_id: u16) bool {
    assert(def_id < max_rec_defs);
    assert(rc.pool.empty_set != none);
    const want_len = rec_memo_size >> self.memo_scale_shift;
    if (self.rec_memo.len != want_len or self.rec_memo_model != rc.model) return false;
    const perm_ptr: *const value.Arena = rc.pool.shared_perm orelse &rc.pool.arenas[0];
    if (self.rec_memo_perm != perm_ptr) return false;
    const probes = self.rec_memo_probes[def_id];
    return !(probes >= 64 and @as(u32, self.rec_memo_hits[def_id]) * 6 < probes);
}

fn lookup_rec_memo_slot(
    self: *VmExec,
    def_id: u16,
    key_fp: value.Fp128,
    s0: usize,
) ?*RecMemoSlot {
    assert(s0 < self.rec_memo.len);
    assert((s0 ^ 1) < self.rec_memo.len);
    for ([_]usize{ s0, s0 ^ 1 }) |idx| {
        const slot = &self.rec_memo[idx];
        if (slot.gen == self.rec_memo_gen and slot.def_id == def_id and
            slot.key_fp.eql(key_fp))
        {
            return slot;
        }
    }
    return null;
}

pub noinline fn try_rec_memo_hit_jit(
    self: *VmExec,
    rc: *const RunCtx,
    def_id: u16,
    sp: *usize,
) error{OutOfMemory}!?ValueId {
    assert(def_id < rc.model.rec_defs.len);
    assert(sp.* <= max_vm_stack);
    const def = rc.model.rec_defs[def_id];
    if (!def.is_pure or def.entry == invalid_pc) return null;
    const arity: usize = def.arity;
    if (arity == 0 and def_id < 64 and @popCount(def.read_cur_mask) == 1 and
        self.rec_memo_ready(rc, def_id))
    {
        if (rc.packed_ctx) |pc| {
            switch (try self.try_rec_memo_packed0(
                rc,
                pc,
                pc.cur_slots,
                def_id,
                def.read_cur_mask,
                0,
                sp,
            )) {
                .hit => |v| return v,
                .miss => return null,
                .ineligible => {},
            }
        }
    }
    if (endpoint.eligible(rc, def)) return endpoint.jit(self, rc, def_id, false, sp);
    if (sp.* < arity or !self.rec_memo_ready(rc, def_id)) return null;
    const args = self.stack[sp.* - arity .. sp.*];
    const key_fp = (try compute_def_memo_key(rc, def_id, def.read_cur_mask, args)) orelse
        return null;
    assert(self.rec_memo.len > 0);
    assert(std.math.isPowerOfTwo(self.rec_memo.len));
    const s0: usize = @intCast(key_fp.lo & (self.rec_memo.len - 1));
    const slot = lookup_rec_memo_slot(self, def_id, key_fp, s0) orelse return null;
    const res = (try self.fetch_rec_memo_slot(rc.pool, slot)) orelse return null;
    self.bump_rec_memo_hit(def_id);
    sp.* -= arity;
    self.stack[sp.*] = res;
    sp.* += 1;
    return res;
}

fn mix_slots_slice_fp(
    pc: *const PackedExecCtx,
    slots: []const packed_row.LeafId,
    start: usize,
    cnt: usize,
    h: *value.Fp128,
) bool {
    assert(start <= slots.len);
    assert(cnt <= slots.len - start);
    var k: usize = 0;
    while (k < cnt) : (k += 1) {
        const si = start + k;
        const lid = slots[si];
        const is_sh = pc.schema.slot_is_raw[si] or pc.leaves.is_shared_leaf(lid);
        if (!is_sh) {
            if (lid == packed_row.leaf_none or pc.wbuf == null) return false;
            mix_fp_u64(h, 0xA5A5_5A5A);
            mix_fp_128(h, packed_row.WorkerLeafBuf.fp_of(pc.leaves, pc.wbuf, lid));
        } else if (k + 1 < cnt and
            (pc.schema.slot_is_raw[si + 1] or pc.leaves.is_shared_leaf(slots[si + 1])))
        {
            mix_fp_u64(h, @as(u64, lid) | (@as(u64, slots[si + 1]) << 32));
            k += 1;
        } else {
            mix_fp_u64(h, lid);
        }
    }
    return true;
}

fn compute_def_memo_key_primed(
    rc: *const RunCtx,
    def_id: u16,
    read_mask: u64,
) error{OutOfMemory}!?value.Fp128 {
    assert(rc.pool.consistent());
    assert(def_id < rc.model.rec_defs.len);
    var h: value.Fp128 = .{
        .lo = (@as(u64, def_id) +% 0x9E37_79B9_7F4A_7C15) *% 0xBF58_476D_1CE4_E5B9,
        .hi = @intFromBool(rc.packed_ctx != null),
    };
    if (read_mask != 0) {
        if (rc.packed_ctx) |pc| {
            const ns = pc.nxt_slots orelse return null;
            var state_fp = state_mask_fp_seed;
            var m = read_mask;
            while (m != 0) {
                const vi: usize = @intCast(@ctz(m));
                m &= m - 1;
                if (vi >= pc.schema.n_vars) return null;
                const st: usize = pc.schema.var_slot_start[vi];
                const cnt: usize = pc.schema.var_slot_count[vi];
                if (!mix_slots_slice_fp(pc, ns, st, cnt, &state_fp)) return null;
            }
            mix_fp_128(&h, state_fp);
        } else {
            const nxt = rc.nxt orelse return null;
            if (!try mix_state_mask_fp(rc.pool, nxt, null, read_mask, &h)) return null;
        }
    }
    return h;
}

pub noinline fn try_rec_memo_hit_jit_primed(
    self: *VmExec,
    rc: *const RunCtx,
    def_id: u16,
    sp: *usize,
) error{OutOfMemory}!?ValueId {
    assert(def_id < rc.model.rec_defs.len);
    assert(sp.* <= max_vm_stack);
    const def = rc.model.rec_defs[def_id];
    if (!def.is_pure or def.arity != 0 or def.entry == invalid_pc) return null;
    if (def_id < 64 and @popCount(def.read_cur_mask) == 1 and self.rec_memo_ready(rc, def_id)) {
        if (rc.packed_ctx) |pc| {
            const ns = pc.nxt_slots orelse return null;
            switch (try self.try_rec_memo_packed0(
                rc,
                pc,
                ns,
                def_id,
                def.read_cur_mask,
                1,
                sp,
            )) {
                .hit => |v| return v,
                .miss => return null,
                .ineligible => {},
            }
        }
    }
    if (endpoint.eligible(rc, def)) return endpoint.jit(self, rc, def_id, true, sp);
    if (!self.rec_memo_ready(rc, def_id) or sp.* >= max_vm_stack) return null;
    const key_fp = (try compute_def_memo_key_primed(rc, def_id, def.read_cur_mask)) orelse
        return null;
    assert(self.rec_memo.len > 0);
    assert(std.math.isPowerOfTwo(self.rec_memo.len));
    const s0: usize = @intCast(key_fp.lo & (self.rec_memo.len - 1));
    const slot = lookup_rec_memo_slot(self, def_id, key_fp, s0) orelse return null;
    const res = (try self.fetch_rec_memo_slot(rc.pool, slot)) orelse return null;
    self.bump_rec_memo_hit(def_id);
    self.stack[sp.*] = res;
    sp.* += 1;
    return res;
}

pub fn probe_rec_memo(
    self: *VmExec,
    rc: *const RunCtx,
    def_id: u16,
    read_mask: u64,
    args: []const ValueId,
    slot_out: *u16,
    key_out: *value.Fp128,
    memo_active_out: *bool,
) error{OutOfMemory}!?ValueId {
    assert(args.len <= 4);
    assert(def_id < rc.model.rec_defs.len);
    assert(def_id < max_rec_defs);
    memo_active_out.* = false;
    try self.ensure_rec_memo(rc);
    if (self.rec_memo_probes[def_id] >= 512) {
        self.rec_memo_probes[def_id] >>= 1;
        self.rec_memo_hits[def_id] >>= 1;
    }
    const probes = self.rec_memo_probes[def_id];
    if (probes >= 64 and @as(u32, self.rec_memo_hits[def_id]) * 6 < probes) {
        if (def_id < 64 and !endpoint.eligible(rc, rc.model.rec_defs[def_id])) {
            const bit = @as(u64, 1) << @intCast(def_id);
            self.rec_memo_disabled_mask |= bit;
            if (comptime jit_rt.supported) self.jit_ctx.rec_memo_disabled_mask |= bit;
        }
        return null;
    }
    if (def_id < 64 and (self.rec_memo_disabled_mask & (@as(u64, 1) << @intCast(def_id))) != 0) {
        const bit = @as(u64, 1) << @intCast(def_id);
        self.rec_memo_disabled_mask &= ~bit;
        if (comptime jit_rt.supported) self.jit_ctx.rec_memo_disabled_mask &= ~bit;
    }
    const key_fp = (try compute_def_memo_key(rc, def_id, read_mask, args)) orelse return null;
    self.rec_memo_probes[def_id] += 1;
    assert(self.rec_memo.len > 0);
    assert(std.math.isPowerOfTwo(self.rec_memo.len));
    const s0: usize = @intCast(key_fp.lo & (self.rec_memo.len - 1));
    if (lookup_rec_memo_slot(self, def_id, key_fp, s0)) |slot| {
        const local_res = (try self.fetch_rec_memo_slot(rc.pool, slot)) orelse return null;
        self.rec_memo_hits[def_id] += 1;
        return local_res;
    }
    const victim = pick_memo_victim(
        self.rec_memo,
        self.rec_memo_gen,
        s0,
        s0 ^ 1,
        self.rec_memo_probes[def_id],
    );
    memo_active_out.* = true;
    slot_out.* = @intCast(victim);
    key_out.* = key_fp;
    return null;
}

pub fn ensure_inv_memo(
    self: *VmExec,
    model: *const CompiledModel,
    pcode: ?*const PackedCode,
    pool: *const ValuePool,
) error{OutOfMemory}!void {
    assert(pool.consistent());
    assert(inv_memo_size > 0);
    assert(std.math.isPowerOfTwo(inv_memo_size));
    const perm_ptr: *const value.Arena = pool.shared_perm orelse &pool.arenas[0];
    const pcode_changed = pcode != null and self.inv_memo_pcode != null and
        self.inv_memo_pcode != pcode;
    if (self.inv_memo_model != model or self.inv_memo_perm != perm_ptr or pcode_changed) {
        self.inv_memo_model = model;
        self.inv_memo_pcode = pcode;
        self.inv_memo_perm = perm_ptr;
        self.inv_memo_gen +%= 1;
        if (self.inv_memo_gen == 0) self.inv_memo_gen = 1;
        @memset(&self.inv_memo_probes, 0);
        @memset(&self.inv_memo_hits, 0);
        @memset(&self.imp_memo_probes, 0);
        @memset(&self.imp_memo_hits, 0);
    } else if (pcode != null and self.inv_memo_pcode == null) {
        self.inv_memo_pcode = pcode;
    }
    if (self.inv_memo.len == 0) {
        const want_len = inv_memo_size >> self.memo_scale_shift;
        assert(want_len > 0);
        assert(std.math.isPowerOfTwo(want_len));
        const mem = try pool.gpa.alloc(InvMemoSlot, want_len);
        @memset(mem, .{});
        self.inv_memo = mem;
        self.inv_memo_gpa = pool.gpa;
    }
}

pub inline fn has_jit_entry(
    model: *const CompiledModel,
    pctx: ?*const PackedExecCtx,
    entry: u32,
) bool {
    assert(entry < model.code.len or (pctx != null and pctx.?.code != null));
    if (pctx) |p| {
        if (p.pcode) |pc| return pc.jit.buf.entry_addr(entry) != null;
    }
    return model.jit.buf.entry_addr(entry) != null;
}

pub inline fn lookup_inv_memo(
    self: *VmExec,
    entry: u32,
    is_packed: bool,
    hi: u64,
    site: usize,
    pool: *ValuePool,
    cur: []const ValueId,
    pctx: ?*const PackedExecCtx,
    read_mask: u64,
) error{OutOfMemory}!union(enum) {
    skip,
    hit: bool,
    miss: struct { slot: u16, key: value.Fp128 },
} {
    assert(site < inv_memo_sites);
    assert(read_mask != 0);
    var key: value.Fp128 = .{
        .lo = (@as(u64, entry) +% 0x9E37_79B9_7F4A_7C15) *% 0xBF58_476D_1CE4_E5B9,
        .hi = hi,
    };
    if (!try mix_state_mask_fp(pool, cur, pctx, read_mask, &key)) return .skip;
    self.inv_memo_probes[site] += 1;
    assert(self.inv_memo.len > 0);
    assert(std.math.isPowerOfTwo(self.inv_memo.len));
    const s0: usize = @intCast(key.lo & (self.inv_memo.len - 1));
    const s1 = s0 ^ 1;
    for ([_]usize{ s0, s1 }) |idx| {
        const sl = &self.inv_memo[idx];
        if (sl.gen == self.inv_memo_gen and sl.entry == entry and
            sl.is_packed == is_packed and sl.key_fp.eql(key))
        {
            self.inv_memo_hits[site] += 1;
            return .{ .hit = sl.result };
        }
    }
    const victim = pick_memo_victim(
        self.inv_memo,
        self.inv_memo_gen,
        s0,
        s1,
        self.inv_memo_probes[site],
    );
    return .{ .miss = .{ .slot = @intCast(victim), .key = key } };
}

pub fn probe_inv_memo(
    self: *VmExec,
    model: *const CompiledModel,
    entry: u32,
    pool: *ValuePool,
    cur: []const ValueId,
    pctx: ?*const PackedExecCtx,
    read_mask: u64,
    slot_out: *u16,
    key_out: *value.Fp128,
    active_out: *bool,
) error{OutOfMemory}!?bool {
    const is_packed = pctx != null and pctx.?.code != null;
    const pcode = if (pctx) |p| p.pcode else null;
    const code = if (pctx) |p| (p.code orelse model.code) else model.code;
    assert(entry < code.len);
    assert(read_mask != 0);
    active_out.* = false;
    try self.ensure_inv_memo(model, pcode, pool);
    const site: usize = (@as(usize, entry) ^ (@as(usize, @intFromBool(is_packed)) << 5)) &
        (inv_memo_sites - 1);
    decay_memo_site(&self.inv_memo_probes[site], &self.inv_memo_hits[site], 512);
    const probes = self.inv_memo_probes[site];
    if (has_jit_entry(model, pctx, entry)) {
        if (probes >= 32 and @as(u32, self.inv_memo_hits[site]) * 2 < probes) return null;
    } else if (probes >= 64 and @as(u32, self.inv_memo_hits[site]) * 5 < probes) return null;
    const hi = (@as(u64, @intFromBool(pctx != null)) << 1) | @intFromBool(is_packed);
    return switch (try self.lookup_inv_memo(
        entry,
        is_packed,
        hi,
        site,
        pool,
        cur,
        pctx,
        read_mask,
    )) {
        .skip => null,
        .hit => |h| h,
        .miss => |m| blk: {
            active_out.* = true;
            slot_out.* = m.slot;
            key_out.* = m.key;
            break :blk null;
        },
    };
}

pub inline fn inv_mask_is_strict_subset(n_vars: u32, read_mask: u64) bool {
    assert(n_vars <= max_mask_vars);
    if (read_mask == 0 or n_vars <= 1) return false;
    const all_mask: u64 = if (n_vars == 64)
        std.math.maxInt(u64)
    else
        (@as(u64, 1) << @intCast(n_vars)) - 1;
    return (read_mask & all_mask) != all_mask;
}

pub fn probe_ast_inv_memo(
    self: *VmExec,
    model: *const CompiledModel,
    node_id: NodeId,
    pool: *ValuePool,
    cur: []const ValueId,
    read_mask: u64,
) error{OutOfMemory}!AstInvMemoProbe {
    assert(node_id != invalid);
    assert(read_mask != 0);
    assert(cur.len <= max_mask_vars);
    if (!inv_mask_is_strict_subset(@intCast(cur.len), read_mask)) return .{};
    try self.ensure_inv_memo(model, null, pool);
    const tag_entry: u32 = node_id | 0x8000_0000;
    const site: usize = (@as(usize, node_id) ^ 0x55) & (inv_memo_sites - 1);
    decay_memo_site(&self.inv_memo_probes[site], &self.inv_memo_hits[site], 512);
    const probes = self.inv_memo_probes[site];
    if (probes >= 256 and @as(u32, self.inv_memo_hits[site]) * 16 < probes) return .{};
    return switch (try self.lookup_inv_memo(
        tag_entry,
        false,
        0x4153_544D_454D_4F01,
        site,
        pool,
        cur,
        null,
        read_mask,
    )) {
        .skip => .{},
        .hit => |h| .{ .hit = h },
        .miss => |m| .{ .active = true, .slot = m.slot, .key = m.key },
    };
}

pub fn store_ast_inv_memo(
    self: *VmExec,
    model: *const CompiledModel,
    node_id: NodeId,
    probe: AstInvMemoProbe,
    result: bool,
) void {
    assert(node_id != invalid);
    assert(probe.active);
    assert(probe.slot < self.inv_memo.len);
    if (self.inv_memo_model != model) return;
    self.inv_memo[probe.slot] = .{
        .gen = self.inv_memo_gen,
        .key_fp = probe.key,
        .entry = node_id | 0x8000_0000,
        .is_packed = false,
        .result = result,
    };
}

fn rec_memo_slot_index(slot: RecMemoSlot, len: usize, allow_packed_tag: bool) ?usize {
    assert(len > 1);
    assert(std.math.isPowerOfTwo(len));
    const tag = slot.def_id & 0xC000;
    if (tag == 0) return @intCast(slot.key_fp.lo & (len - 1));
    if (tag == 0x8000 and allow_packed_tag) {
        const k: endpoint.Key = .{ .words = .{
            @truncate(slot.key_fp.lo),
            @truncate(slot.key_fp.lo >> 32),
            @truncate(slot.key_fp.hi),
            @truncate(slot.key_fp.hi >> 32),
        } };
        return k.index(slot.def_id & 0x3FFF, len);
    }
    return null;
}

fn place_perm_rec_slot(
    dst: *VmExec,
    s0: usize,
    def_id: u16,
    key_fp: value.Fp128,
    pv: ValueId,
) void {
    assert(s0 < dst.rec_memo.len);
    assert(pv != none);
    assert(!ValuePool.is_scratch(pv));
    const gen = dst.rec_memo_gen;
    const s1 = s0 ^ 1;
    var target: usize = s0;
    if (dst.rec_memo[s0].gen == gen and dst.rec_memo[s0].def_id == def_id and
        dst.rec_memo[s0].key_fp.eql(key_fp))
    {
        target = s0;
    } else if (dst.rec_memo[s1].gen == gen and dst.rec_memo[s1].def_id == def_id and
        dst.rec_memo[s1].key_fp.eql(key_fp))
    {
        target = s1;
    } else if (dst.rec_memo[s0].gen != gen) {
        target = s0;
    } else if (dst.rec_memo[s1].gen != gen or !dst.rec_memo[s1].is_perm) {
        target = s1;
    }
    dst.rec_memo[target] = .{
        .gen = gen,
        .key_fp = key_fp,
        .def_id = def_id,
        .is_perm = true,
        .result = pv,
    };
}

fn upgrade_worker_slot_perm(slot: *RecMemoSlot, pv: ValueId) void {
    assert(pv != none);
    assert(!ValuePool.is_scratch(pv));
    slot.is_perm = true;
    slot.result = pv;
    slot.local_epoch = 0;
    slot.local_pool = null;
    slot.local_result = none;
}

fn memo_run_ctx(model: *const CompiledModel, pool: *ValuePool) RunCtx {
    assert(pool.consistent());
    assert(model.rec_defs.len > 0);
    return .{
        .model = model,
        .code = &.{},
        .spans = &.{},
        .pool = pool,
        .ctx = undefined,
        .def_cache = undefined,
        .cur = &.{},
    };
}

/// Copies immutable permanent `rec_memo` entries from `master` into a worker `VmExec`
/// before a parallel level so workers hit zero-copy permanent `ValueId`s instead of
/// recomputing and deep-cloning scratch results on every parent.
pub fn sync_perm_rec_memo(
    self: *VmExec,
    master: *const VmExec,
    model: *const CompiledModel,
    pool: *ValuePool,
    allow_packed_tag: bool,
) error{OutOfMemory}!void {
    assert(pool.consistent());
    if (model.rec_defs.len == 0 or master.rec_memo.len == 0 or
        master.rec_memo_model != model or master.rec_memo_sync.ver == 0)
    {
        return;
    }
    const perm_ptr: *const value.Arena = pool.shared_perm orelse &pool.arenas[0];
    if (master.rec_memo_perm != perm_ptr) return;
    if (self.rec_memo.len > 0 and self.rec_memo_model == model and
        self.rec_memo_perm == perm_ptr and self.rec_memo_sync.synced == master.rec_memo_sync.ver)
    {
        return;
    }
    const rc = memo_run_ctx(model, pool);
    try self.ensure_rec_memo(&rc);
    const mgen = master.rec_memo_gen;
    for (master.rec_memo) |slot| {
        if (slot.gen != mgen or !slot.is_perm or slot.result == none) continue;
        if (ValuePool.is_scratch(slot.result)) continue;
        const s0 = rec_memo_slot_index(slot, self.rec_memo.len, allow_packed_tag) orelse continue;
        place_perm_rec_slot(self, s0, slot.def_id, slot.key_fp, slot.result);
    }
    self.rec_memo_sync.synced = master.rec_memo_sync.ver;
}

/// Promotes finite worker-local `rec_memo` results into `master_pool`'s permanent arena
/// serially at level boundaries (capped at 4096 total promotions, matching 1w) and upgrades
/// the worker slot in place so future levels and workers share O(1) permanent hits.
pub fn harvest_worker_rec_memo(
    master: *VmExec,
    model: *const CompiledModel,
    master_pool: *ValuePool,
    worker: *VmExec,
    allow_packed_tag: bool,
) error{OutOfMemory}!void {
    assert(master_pool.consistent());
    assert(master_pool.shared_perm == null);
    if (model.rec_defs.len == 0 or worker.rec_memo.len == 0 or
        worker.rec_memo_model != model or worker.rec_memo_perm != &master_pool.arenas[0])
    {
        return;
    }
    const rc = memo_run_ctx(model, master_pool);
    try master.ensure_rec_memo(&rc);
    const wgen = worker.rec_memo_gen;
    const mp_opt = worker.rec_memo_pool;
    for (worker.rec_memo) |*slot| {
        if (slot.gen != wgen or slot.result == none) continue;
        const s0 = rec_memo_slot_index(slot.*, master.rec_memo.len, allow_packed_tag) orelse
            continue;
        if (lookup_rec_memo_slot(master, slot.def_id, slot.key_fp, s0)) |existing| {
            if (existing.is_perm and !slot.is_perm) upgrade_worker_slot_perm(slot, existing.result);
            continue;
        }
        if (slot.is_perm) {
            if (ValuePool.is_scratch(slot.result)) continue;
            place_perm_rec_slot(master, s0, slot.def_id, slot.key_fp, slot.result);
            master.rec_memo_sync.ver +%= 1;
            if (master.rec_memo_sync.ver == 0) master.rec_memo_sync.ver = 1;
            continue;
        }
        if (master.rec_memo_promoted >= 4096) continue;
        const mp = mp_opt orelse continue;
        if (!mp.get(slot.result).fin or mp.has_lazy_above(slot.result, 0)) continue;
        const err_len = master_pool.err_msg.items.len;
        const pv = master_pool.promote_from(mp, slot.result) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => {
                master_pool.restore_err_len(err_len);
                continue;
            },
        };
        assert(!ValuePool.is_scratch(pv));
        place_perm_rec_slot(master, s0, slot.def_id, slot.key_fp, pv);
        master.rec_memo_promoted += 1;
        master.rec_memo_sync.ver +%= 1;
        if (master.rec_memo_sync.ver == 0) master.rec_memo_sync.ver = 1;
        upgrade_worker_slot_perm(slot, pv);
    }
}
