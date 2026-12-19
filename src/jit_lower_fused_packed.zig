//! Cross-ISA lowering of the packed-schema peephole fusions (P5, P8, P9): record-bitset
//! membership/update (`mk_record + in_cur_bitset / assign_nxt_set_add`), constant assignment into
//! a packed variable and constant `except` steps. Free functions over `self: anytype` (a backend
//! `JitCompiler`) using only `C.mac` / `C.R`; every probe miss falls back to the unfused Tier A/B
//! sequence. x64-only fusions (`del+add`, `bitset_nxt_upd`, `except_var_write`) are gated by
//! `caps.rec_bitset_ext` / `@hasDecl` hooks; a64 never instantiates them.
const std = @import("std");
const assert = std.debug.assert;
const arch = @import("jit_arch.zig");
const general_ir = @import("general_ir.zig");
const jc = @import("jit_common.zig");
const packed_row = @import("packed_row.zig");
const rt = @import("jit_rt.zig");
const value = @import("value.zig");

const ValueId = value.ValueId;
const PackedSchema = packed_row.PackedSchema;
const Inst = general_ir.Inst;
const Miss = arch.Miss;
const Err = error{OutOfMemory};
const invalid_u16 = general_ir.invalid_u16;
const none: ValueId = value.none;

// ---------------------------------------------------------------- constant leaf extraction

const ConstLeafFrame = struct { ni: u16, val: ValueId, base: u16 };

/// Pushes the children of `fr` (record, tuple or function node) onto the explicit walk stack.
fn push_const_children(
    sc: *const PackedSchema,
    pool: *const value.ValuePool,
    fr: ConstLeafFrame,
    stk: *[packed_row.max_shape_depth + 2]ConstLeafFrame,
    sp: *usize,
) bool {
    assert(fr.ni < sc.nodes.len);
    assert(fr.val != none);
    assert(sp.* <= stk.len);
    const nd = sc.nodes[fr.ni];
    const e = pool.get(fr.val);
    var vals_opt: ?[]const ValueId = null;
    if (nd.kind == .fixed_record) {
        const kids = pool.record_kids(fr.val) orelse return false;
        if (e.n != nd.len) return false;
        const sf = sc.field_names[nd.key_start..][0..nd.len];
        if (!std.mem.eql(value.StrId, kids[0..nd.len], sf)) return false;
        vals_opt = kids[nd.len..][0..nd.len];
    } else if (nd.kind == .fixed_tuple) {
        const vals = pool.tuple_kids(fr.val) orelse return false;
        if (vals.len != nd.len) return false;
        vals_opt = vals;
    } else if (nd.kind == .fixed_fcn) {
        if (e.tag != .fcn or e.n != nd.len) return false;
        const keys = sc.dom_keys[nd.key_start..][0..nd.len];
        const vdom = pool.kids_slice(fr.val)[0..nd.len];
        for (0..nd.len) |k| {
            const ki: u16 = @intCast(k);
            if (keys[k] != vdom[k] and sc.lookup_key(fr.ni, pool, vdom[k]) != ki) return false;
        }
    } else return false;
    if (sp.* + nd.len > stk.len) return false;
    for (0..nd.len) |k| {
        const ki: u16 = @intCast(k);
        const step = sc.child_at(fr.ni, ki);
        const cv = if (vals_opt) |vs| vs[k] else pool.fcn_val_at(fr.val, ki);
        stk[sp.*] = .{ .ni = step.child_node, .val = cv, .base = fr.base + step.rel_slot };
        sp.* += 1;
    }
    return true;
}

/// Flattens constant `root_val` against schema node `root_node` into its leaf ValueIds (slot
/// order); null when the constant does not match the node shape or has more than 16 slots.
pub fn extract_const_leaves(
    sc: *const PackedSchema,
    pool: *const value.ValuePool,
    root_node: u16,
    root_val: ValueId,
    out: *[16]ValueId,
) ?usize {
    assert(root_node < sc.nodes.len);
    assert(root_val != none);
    assert(sc.active);
    const total = sc.nodes[root_node].slot_count;
    if (total == 0 or total > 16) return null;
    if (sc.nodes[root_node].kind == .leaf or sc.nodes[root_node].kind == .bitset_set) {
        return null;
    }
    var stk: [packed_row.max_shape_depth + 2]ConstLeafFrame = undefined;
    var sp: usize = 1;
    stk[0] = .{ .ni = root_node, .val = root_val, .base = 0 };
    while (sp > 0) {
        sp -= 1;
        const fr = stk[sp];
        const nd = sc.nodes[fr.ni];
        if (nd.kind == .leaf) {
            if (value.ValuePool.is_scratch(fr.val)) return null;
            out[fr.base] = fr.val;
            continue;
        }
        if (nd.kind == .bitset_set or value.ValuePool.is_scratch(fr.val)) return null;
        if (!push_const_children(sc, pool, fr, &stk, &sp)) return null;
    }
    return total;
}

// ---------------------------------------------------------------- shared tails

/// Records variable `vi` as assigned: `nmask |= 1 << vi` and appends it to the assignment trail.
pub fn emit_mark_var_assigned(self: anytype, vi: u16) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    assert(vi < 64);
    assert(self.code.len > 0);
    assert(self.tos_depth == 0);
    try m.movi64(&self.a, w.w3, @as(u64, 1) << @intCast(vi));
    try m.or_mem64(&self.a, w.ctx, jc.off_nmask, w.w3, w.w2);
    try m.ld32(&self.a, w.w2, w.ctx, jc.off_nasg);
    try m.ld64(&self.a, w.w3, w.ctx, jc.off_trail);
    try m.st8_idx_imm(&self.a, w.w3, w.w2, @intCast(vi), w.w4);
    try m.addi32(&self.a, w.w2, 1);
    try m.st32(&self.a, w.w2, w.ctx, jc.off_nasg);
}

/// Branch (patched later) when variable `vi` is already assigned in this step.
fn emit_assigned_miss(self: anytype, vi: u16) Err!Miss {
    const C = @TypeOf(self.*);
    assert(vi < 64);
    assert(self.tos_depth == 0);
    assert(self.schema != null);
    const bit: u64 = @as(u64, 1) << @intCast(vi);
    return C.mac.jtest_mem64(&self.a, .ne, C.R.ctx, jc.off_nmask, bit, C.R.w0, C.R.w1);
}

// ---------------------------------------------------------------- record bitset (P5)

/// Hashes the `n` record field values on the stack and probes the universe's record table.
/// On a hit `w1` holds the element's bit index; misses (unresolved values, empty slot) are
/// appended to `j_slows`. Uses `w0..w4`, `entry`, `ids` and both TOS registers (cache is empty).
pub fn emit_rec_bitset_probe(
    self: anytype,
    univ: *const packed_row.BitsetUniv,
    shape_id: u16,
    n: usize,
    perm: []const u8,
    j_slows: *[16]Miss,
    n_slow: *usize,
) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(n >= 1);
    assert(n <= 8);
    assert(univ.rec_slots.len > 0);
    assert(n_slow.* <= 1);
    assert(self.tos_depth == 0);
    const init_h: u32 = (packed_row.BitsetUniv.rec_hash_seed ^ shape_id) *%
        packed_row.BitsetUniv.rec_hash_prime;
    try m.movi32(a, w.w3, init_h);
    try m.movi32(a, w.w4, packed_row.BitsetUniv.rec_hash_prime);
    for (0..n) |k| {
        const stk_off: i32 = -@as(i32, @intCast((n - perm[k]) * 4));
        try m.ld32(a, w.w0, w.sp, stk_off);
        j_slows[n_slow.*] = try m.jneg32(a, w.w0);
        n_slow.* += 1;
        try m.xor32(a, w.w3, w.w0);
        try m.mul32(a, w.w3, w.w4);
    }
    try m.movi64(a, w.ids, @intFromPtr(univ.rec_slots.ptr));
    try m.movi64(a, w.tos[0], @intFromPtr(univ.rec_vals.ptr));
    try m.movi32(a, w.tos[1], univ.rec_mask);
    try m.and3_32(a, w.w2, w.w3, w.tos[1]);
    const probe_lp = self.a.pos();
    try m.lea_idx64(a, w.entry, w.ids, w.w2, 4);
    try m.ld16(a, w.w1, w.entry, jc.rbs_off_bit);
    try m.cmpi32(a, w.w1, packed_row.BitsetUniv.bit_none);
    j_slows[n_slow.*] = try m.jcc(a, .eq);
    n_slow.* += 1;
    var j_nexts: [10]Miss = undefined;
    var n_next: usize = 0;
    try m.ld32(a, w.w0, w.entry, jc.rbs_off_hash);
    try m.cmp32(a, w.w3, w.w0);
    j_nexts[n_next] = try m.jcc(a, .ne);
    n_next += 1;
    try m.ld16(a, w.w0, w.entry, jc.rbs_off_shape);
    try m.cmpi32(a, w.w0, shape_id);
    j_nexts[n_next] = try m.jcc(a, .ne);
    n_next += 1;
    try m.ld32(a, w.w0, w.entry, jc.rbs_off_voff);
    try m.lea_idx64(a, w.entry, w.tos[0], w.w0, 2);
    for (0..n) |k| {
        const stk_off: i32 = -@as(i32, @intCast((n - perm[k]) * 4));
        try m.ld32(a, w.w0, w.sp, stk_off);
        try m.ld32(a, w.w4, w.entry, @as(i32, @intCast(k)) * 4);
        try m.cmp32(a, w.w0, w.w4);
        j_nexts[n_next] = try m.jcc(a, .ne);
        n_next += 1;
    }
    const j_hit = try m.jmp(a);
    for (j_nexts[0..n_next]) |jp| m.bind(a, jp);
    try m.addi32(a, w.w2, 1);
    try m.and32(a, w.w2, w.tos[1]);
    try m.jmp_to(a, probe_lp);
    m.bind(a, j_hit);
}

/// `del+add` operand check after the probe: the deleted element's permutation index must map to
/// a bit; on success `w2` = delete bit (`w1` keeps the add bit from the probe).
fn emit_rec_bitset_del_probe(
    self: anytype,
    univ: *const packed_row.BitsetUniv,
    n: usize,
    j_slows: *[16]Miss,
    n_slow: *usize,
) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    assert(n >= 1);
    assert(n <= 8);
    assert(univ.perm_to_bit.len > 0);
    assert(n_slow.* + 2 <= j_slows.len);
    const del_off: i32 = -@as(i32, @intCast((n + 1) * 4));
    try m.ld32(&self.a, w.w0, w.sp, del_off);
    try m.cmpi32(&self.a, w.w0, @intCast(univ.perm_to_bit.len));
    j_slows[n_slow.*] = try m.jcc(&self.a, .hs);
    try m.movi64(&self.a, w.tos[1], @intFromPtr(univ.perm_to_bit.ptr));
    try m.lea_idx64(&self.a, w.entry, w.tos[1], w.w0, 1);
    try m.ld16(&self.a, w.w2, w.entry, 0);
    try m.cmpi32(&self.a, w.w2, packed_row.BitsetUniv.bit_none);
    j_slows[n_slow.* + 1] = try m.jcc(&self.a, .eq);
    n_slow.* += 2;
}

/// `nxt[start + bit / 32]` gets bit `src` cleared or set; clobbers `w0`, `w1`, `w3`, `w4`.
fn emit_nxt_word_op(
    self: anytype,
    nx: anytype,
    src: anytype,
    start: u32,
    comptime clear: bool,
) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    assert(src != w.w0);
    assert(src != w.w1);
    assert(src != w.w3);
    assert(src != w.w4);
    assert(nx != w.w0);
    assert(nx != w.w1);
    assert(nx != w.w3);
    assert(nx != w.w4);
    try m.shri3_32(&self.a, w.w3, src, 5);
    if (start != 0) try m.addi32(&self.a, w.w3, start);
    try m.mov32(&self.a, w.w1, src);
    try m.andi32(&self.a, w.w1, 31);
    try m.movi32(&self.a, w.w4, 1);
    try m.shl_var32(&self.a, w.w4, w.w1);
    try m.ld32_idx(&self.a, w.w0, nx, w.w3, 0);
    if (clear) try m.andn32(&self.a, w.w0, w.w4) else try m.or32(&self.a, w.w0, w.w4);
    try m.st32_idx(&self.a, w.w0, nx, w.w3);
}

/// `del+add` apply: clears the delete bit, sets the add bit (`w1`), pops `n + 1` operands.
fn emit_rec_bitset_del_add(self: anytype, sc: *const PackedSchema, n: usize, vi: u16) Err!void {
    const C = @TypeOf(self.*);
    const w = C.R;
    assert(n >= 1);
    assert(n <= 8);
    assert(vi < sc.n_vars);
    assert(vi < 64);
    assert(self.tos_depth == 0);
    const start: u32 = sc.var_slot_start[vi];
    try C.mac.mov32(&self.a, w.entry, w.w1);
    try self.emit_ensure_nxt_copied();
    const nx = try self.pin_reg(.nxtp, w.tos[0]);
    try emit_nxt_word_op(self, nx, w.w2, start, true);
    try emit_nxt_word_op(self, nx, w.entry, start, false);
    try C.mac.st32_imm(&self.a, w.ctx, jc.off_nxt_dirty, 1, w.w0);
    try C.mac.subi64(&self.a, w.sp, @intCast((n + 1) * 4));
    try emit_mark_var_assigned(self, vi);
}

/// Applies the matched element (`w1` = bit index): pops the `n` operands, then tests (`in_cur`)
/// or sets/clears (`assign_nxt_set_add`) the bit; x64 additionally lowers `del+add` and
/// `bitset_nxt_upd` through backend hooks.
pub fn emit_rec_bitset_apply(
    self: anytype,
    sc: *const PackedSchema,
    op1: Inst,
    n: usize,
    vi: u16,
) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(n >= 1);
    assert(n <= 8);
    assert(vi < sc.n_vars);
    assert(vi < 64);
    assert(self.tos_depth == 0);
    const ext = comptime C.mac.caps.rec_bitset_ext;
    if (ext and op1.op == .assign_nxt_set_add and op1.flags == 4) {
        return emit_rec_bitset_del_add(self, sc, n, vi);
    }
    try m.subi64(a, w.sp, @intCast(n * 4));
    const start: u32 = sc.var_slot_start[vi];
    if (ext and op1.op == .bitset_nxt_upd) {
        return self.emit_nxt_bitset_bit_op(@as(i32, @intCast(start)) * 4, (op1.flags & 2) != 0);
    }
    try m.shri3_32(a, w.w2, w.w1, 5);
    if (start != 0) try m.addi32(a, w.w2, start);
    try m.andi32(a, w.w1, 31);
    if (op1.op == .in_cur_bitset) {
        try m.ld32_idx(a, w.w0, w.cur, w.w2, 0);
        try m.shr_var32(a, w.w0, w.w1);
        try m.lowbit32(a, w.w0, (op1.flags & 1) != 0);
        return self.emit_stack_push_w0();
    }
    const new = w.tos[0];
    try m.movi32(a, w.w3, 1);
    try m.shl_var32(a, w.w3, w.w1);
    try m.ld32_idx(a, w.w0, w.cur, w.w2, 0);
    try m.mov32(a, new, w.w0);
    if ((op1.flags & 2) != 0) try m.andn32(a, new, w.w3) else try m.or32(a, new, w.w3);
    try m.cmp32(a, w.w0, new);
    const j_same = try m.jcc(a, .eq);
    try self.emit_ensure_nxt_copied();
    try m.st32_idx(a, new, try self.pin_reg(.nxtp, w.w4), w.w2);
    if (comptime C.mac.caps.dirty_flags) {
        try m.st32_imm(a, w.ctx, jc.off_nxt_dirty, 1, w.w0);
    }
    m.bind(a, j_same);
    try emit_mark_var_assigned(self, vi);
}

/// Whether `op1` is a record-bitset consumer this backend can fuse behind `mk_record`.
fn rec_bitset_consumer(comptime ext: bool, op1: Inst) bool {
    const set_add = op1.op == .assign_nxt_set_add and
        (((op1.flags & 1) == 0 and op1.flags < 4) or (ext and op1.flags == 4));
    const nxt_upd = ext and op1.op == .bitset_nxt_upd and (op1.flags == 0 or op1.flags == 2);
    const in_cur = op1.op == .in_cur_bitset and (op1.flags & 2) == 0;
    return in_cur or set_add or nxt_upd;
}

pub fn try_emit_fused_rec_bitset(
    self: anytype,
    op0: Inst,
    op1: Inst,
    abs_pc: u32,
    rel: u32,
) Err!bool {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const a = &self.a;
    assert(op0.op == .mk_record);
    assert(self.schema != null);
    assert(abs_pc + 1 < self.code.len);
    assert(rel + 1 < self.unit_len);
    const sc = self.schema.?;
    const n: usize = op0.a;
    const vi = op1.a;
    if (n < 1 or n > 8 or vi >= sc.n_vars or vi >= 64) return false;
    const univ = sc.bitset_univ_of_var(vi) orelse return false;
    const ext = comptime C.mac.caps.rec_bitset_ext;
    const is_del_add = ext and op1.op == .assign_nxt_set_add and op1.flags == 4;
    if (univ.rec_slots.len == 0 or (is_del_add and univ.perm_to_bit.len == 0)) return false;
    var sorted: [8]value.StrId = undefined;
    var perm: [8]u8 = undefined;
    jc.sort_rec_fields_perm(self.model.field_names[op0.b..][0..n], &sorted, &perm);
    const shape_id = univ.find_rec_shape(sorted[0..n]) orelse return false;
    try self.flush_tos();

    var j_slows: [16]Miss = undefined;
    var n_slow: usize = 0;
    if (op1.op == .assign_nxt_set_add) {
        j_slows[n_slow] = try emit_assigned_miss(self, vi);
        n_slow += 1;
    }
    try emit_rec_bitset_probe(self, univ, shape_id, n, perm[0..n], &j_slows, &n_slow);
    if (is_del_add) try emit_rec_bitset_del_probe(self, univ, n, &j_slows, &n_slow);
    try emit_rec_bitset_apply(self, sc, op1, n, vi);
    const j_done = try m.jmp(a);
    for (j_slows[0..n_slow]) |jp| m.bind(a, jp);
    try self.emit_tier_a_inst_stack(@intFromPtr(&rt.jit_op_stack_misc), op0, abs_pc);
    if (op1.op == .in_cur_bitset) {
        try self.emit_tier_a_load_var_inline(op1, abs_pc + 1);
    } else {
        try self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc + 1);
    }
    m.bind(a, j_done);
    return true;
}

// ---------------------------------------------------------------- constant assign / except step

/// `load_const C + assign_nxt vi` with every leaf of `C` already interned: copies the leaf values
/// straight into `nxt_packed`; any unresolved leaf or already-assigned variable takes Tier B.
pub fn try_emit_fused_assign_const_packed(
    self: anytype,
    c_vid: ValueId,
    vi: u16,
    abs_pc: u32,
    rel: u32,
) Err!bool {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(abs_pc < self.code.len);
    assert(self.schema != null);
    assert(c_vid != none);
    assert(rel < self.unit_len);
    const sc = self.schema.?;
    if (vi >= sc.n_vars or vi >= 64) return false;
    var lvids: [16]ValueId = undefined;
    const cnt = extract_const_leaves(sc, self.pool, sc.var_roots[vi], c_vid, &lvids) orelse
        return false;
    try self.flush_tos();
    const start_b: i32 = @as(i32, sc.var_slot_start[vi]) * 4;
    var misses: [1 + 1 + 16]Miss = undefined;
    var n_miss: usize = 0;
    misses[n_miss] = try emit_assigned_miss(self, vi);
    n_miss += 1;
    try m.ld64(a, w.entry, w.ctx, jc.off_p2l_ptr);
    try m.ld32(a, w.w2, w.ctx, jc.off_p2l_len);
    var max_v: u32 = 0;
    for (lvids[0..cnt]) |lv| max_v = @max(max_v, lv);
    try m.cmpi32(a, w.w2, max_v);
    misses[n_miss] = try m.jcc(a, .ls);
    n_miss += 1;
    // Verify every leaf is interned before mutating `nxt_packed`.
    for (lvids[0..cnt]) |lv| {
        try m.ld32(a, w.w3, w.entry, @as(i32, @intCast(lv)) * 4);
        misses[n_miss] = try m.jnone32(a, w.w3);
        n_miss += 1;
    }
    try self.emit_ensure_nxt_copied();
    if (comptime C.mac.caps.dirty_flags) {
        try m.st32_imm(a, w.ctx, jc.off_nxt_dirty, 1, w.w0);
    }
    const nx = try self.pin_reg(.nxtp, w.w4);
    for (lvids[0..cnt], 0..) |lv, k| {
        try m.ld32(a, w.w3, w.entry, @as(i32, @intCast(lv)) * 4);
        try m.st32(a, w.w3, nx, start_b + @as(i32, @intCast(k)) * 4);
    }
    try emit_mark_var_assigned(self, vi);
    const j_ok = try m.jmp(a);
    for (misses[0..n_miss]) |jp| m.bind(a, jp);
    try m.movi32(a, w.w0, c_vid);
    try self.emit_stack_push_w0();
    try self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
    m.bind(a, j_ok);
    return true;
}

const EvOff = struct { packed_: i32, ldepth: i32, nodes: i32, slots: i32 };
const ev_off_rel: EvOff = .{
    .packed_ = jc.ev_rel_packed,
    .ldepth = jc.ev_rel_ldepth,
    .nodes = jc.ev_rel_nodes,
    .slots = jc.ev_rel_slots,
};
const ev_off_abs: EvOff = .{
    .packed_ = jc.vm_off_ev_packed,
    .ldepth = jc.vm_off_ev_ldepth,
    .nodes = jc.vm_off_ev_nodes,
    .slots = jc.vm_off_ev_slots,
};

/// `load_const KEY + except_var_step` descending into constant child `KEY` of the current
/// `except` node: updates the inline `except` metadata (and optionally loads the leaf).
pub fn try_emit_fused_ev_const_step(
    self: anytype,
    key_vid: ValueId,
    inst: Inst,
    abs_pc: u32,
    rel: u32,
) Err!bool {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(abs_pc < self.code.len);
    assert(inst.c >= 1);
    assert(inst.c < 4);
    assert(self.schema != null);
    assert(self.cur_ev_nodes[inst.c - 1] != invalid_u16);
    const sc = self.schema.?;
    const c = inst.c;
    const cni = self.cur_ev_nodes[c - 1];
    if (sc.nodes[cni].kind == .leaf or sc.nodes[cni].kind == .bitset_set) return false;
    const di = sc.lookup_key(cni, self.pool, key_vid) orelse return false;
    const step = sc.child_at(cni, di);
    const gnd = sc.nodes[step.child_node];
    if (inst.flags == 1 and gnd.kind != .leaf) return false;
    try self.flush_tos();
    const ev: EvOff = if (comptime C.mac.caps.ev_meta_rel) ev_off_rel else ev_off_abs;
    const evr = w.tos[0];
    const prev_off: i32 = @as(i32, c - 1) * 2;
    const cur_off: i32 = @as(i32, c) * 2;
    try m.ld64(a, evr, w.ctx, jc.off_vm);
    if (comptime C.mac.caps.ev_meta_rel) try m.addi64(a, evr, jc.vm_ev_meta_base);
    try m.ld8(a, w.w0, evr, ev.packed_);
    const j1 = try m.jz32(a, w.w0);
    try m.ld16(a, w.w0, evr, ev.ldepth);
    const j2 = try m.jnz32(a, w.w0);
    try m.ld16(a, w.w0, evr, ev.nodes + prev_off);
    try m.cmpi32(a, w.w0, cni);
    const j3 = try m.jcc(a, .ne);
    try m.ld16(a, w.w2, evr, ev.slots + prev_off);
    if (step.rel_slot != 0) try m.addi32(a, w.w2, step.rel_slot);
    self.cur_ev_nodes[c] = step.child_node;
    for (c + 1..4) |ci| self.cur_ev_nodes[ci] = invalid_u16;
    try m.movi32(a, w.w3, step.child_node);
    try m.st16(a, w.w3, evr, ev.nodes + cur_off);
    try m.st16(a, w.w2, evr, ev.slots + cur_off);
    try m.st32_imm(a, w.ctx, jc.off_ev_leaf, @intFromBool(gnd.kind == .leaf), w.w3);
    if (inst.flags == 1) {
        try m.ld64(a, w.entry, w.ctx, jc.off_ev_dst);
        try m.ld32_idx(a, w.w0, w.entry, w.w2, 0);
        try self.emit_leaf_resolve_w0(abs_pc, rel);
        try m.st32(a, w.w0, w.loc, @as(i32, inst.a) * 4);
    }
    const j_ok = try m.jmp(a);
    for ([_]Miss{ j1, j2, j3 }) |jp| m.bind(a, jp);
    try m.movi32(a, w.w0, key_vid);
    try self.emit_stack_push_w0();
    try self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
    m.bind(a, j_ok);
    return true;
}

// ---------------------------------------------------------------- dispatch

pub fn try_emit_fused_packed(
    self: anytype,
    op0: Inst,
    op1: Inst,
    abs_pc: u32,
    rel: u32,
) Err!bool {
    const C = @TypeOf(self.*);
    assert(abs_pc + 1 < self.code.len);
    assert(self.schema != null);
    assert(rel + 1 < self.unit_len);
    if (op0.op == .load_const) {
        const c_vid = self.model.consts[op0.a];
        if (op1.op == .except_var_step and op1.c >= 1 and op1.c < 4 and
            self.cur_ev_nodes[op1.c - 1] != invalid_u16)
        {
            return try_emit_fused_ev_const_step(self, c_vid, op1, abs_pc + 1, rel + 1);
        }
        if (op1.op == .assign_nxt and op1.flags == 0) {
            return try_emit_fused_assign_const_packed(self, c_vid, op1.a, abs_pc + 1, rel + 1);
        }
        if (comptime @hasDecl(C, "try_emit_fused_ev_write_const")) {
            if (op1.op == .except_var_write and op1.flags == 0 and op1.a >= 1 and
                op1.a <= 4 and self.cur_ev_nodes[op1.a - 1] != invalid_u16)
            {
                return self.try_emit_fused_ev_write_const(c_vid, op1, abs_pc + 1, rel + 1);
            }
        }
        return false;
    }
    if (op0.op == .mk_record and rec_bitset_consumer(C.mac.caps.rec_bitset_ext, op1)) {
        return try_emit_fused_rec_bitset(self, op0, op1, abs_pc, rel);
    }
    if (comptime @hasDecl(C, "try_emit_fused_ev_write_cur_var")) {
        if (op0.op == .load_cur_var and op1.op == .except_var_write and op1.flags == 0) {
            return self.try_emit_fused_ev_write_cur_var(op0, op1, abs_pc, rel);
        }
    }
    return false;
}

test "rec_bitset_consumer gates the x64-only del+add and bitset_nxt_upd forms" {
    const set_add: Inst = .{ .op = .assign_nxt_set_add, .flags = 0 };
    const del_add: Inst = .{ .op = .assign_nxt_set_add, .flags = 4 };
    const nxt_upd: Inst = .{ .op = .bitset_nxt_upd, .flags = 2 };
    const in_cur: Inst = .{ .op = .in_cur_bitset, .flags = 1 };
    try std.testing.expect(rec_bitset_consumer(false, set_add));
    try std.testing.expect(rec_bitset_consumer(true, set_add));
    try std.testing.expect(!rec_bitset_consumer(false, del_add));
    try std.testing.expect(rec_bitset_consumer(true, del_add));
    try std.testing.expect(!rec_bitset_consumer(false, nxt_upd));
    try std.testing.expect(rec_bitset_consumer(true, nxt_upd));
    try std.testing.expect(rec_bitset_consumer(false, in_cur));
    try std.testing.expect(!rec_bitset_consumer(true, .{ .op = .in_cur_bitset, .flags = 2 }));
}
