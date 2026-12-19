//! Cross-ISA lowering of domain-key mapping, base-row selection, bitset membership/equality,
//! inline record-field / 1-arg application probes, and packed type checks. Free functions over
//! `self: anytype` (a backend `JitCompiler`) using only `C.mac` / `C.R`; every miss falls back to
//! the backend's Tier A/B cold path.
const std = @import("std");
const assert = std.debug.assert;
const arch = @import("jit_arch.zig");
const general_ir = @import("general_ir.zig");
const jc = @import("jit_common.zig");
const packed_row = @import("packed_row.zig");
const value = @import("value.zig");

const PackedSchema = packed_row.PackedSchema;
const Inst = general_ir.Inst;
const ColdKind = arch.ColdKind;
const Miss = arch.Miss;
const Err = error{OutOfMemory};
const invalid_u16 = general_ir.invalid_u16;

// ---------------------------------------------------------------- domain key -> index

/// Maps a permutation-domain key in `key_reg` to its slot index in `out_reg` (linear `cmov` chain
/// for small domains, loop otherwise). Uses `w4` and `entry`; preserves `w0..w3` other than `out`.
pub fn emit_key_to_dom_perm(
    self: anytype,
    sc: *const PackedSchema,
    node_idx: u16,
    key_reg: @TypeOf(self.*).mac.Reg,
    out_reg: @TypeOf(self.*).mac.Reg,
    miss_kind: ColdKind,
    abs_pc: u32,
    rel: u32,
) Err!bool {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(node_idx < sc.nodes.len);
    assert(key_reg != out_reg);
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.unit_base + rel == abs_pc);
    assert(key_reg != w.w4);
    assert(out_reg != w.w4);
    assert(key_reg != w.entry);
    assert(out_reg != w.entry);
    const nd = sc.nodes[node_idx];
    if (nd.len == 0) return false;
    const keys = sc.dom_keys[nd.key_start..][0..nd.len];
    var j_miss: Miss = undefined;
    if (nd.len <= 8) {
        try m.movi32(a, out_reg, 0xFFFF_FFFF);
        for (keys, 0..) |kv, idx| {
            try m.cmpi32(a, key_reg, kv);
            try m.movi32(a, w.w4, @intCast(idx));
            try m.cmovcc32(a, .eq, out_reg, w.w4);
        }
        j_miss = try m.jneg32(a, out_reg);
    } else {
        try m.movi64(a, w.entry, @intFromPtr(keys.ptr));
        try m.movi32(a, out_reg, 0);
        const lp = a.pos();
        try m.cmp_mem32_idx(a, key_reg, w.entry, out_reg);
        const j_hit = try m.jcc(a, .eq);
        try m.addi32(a, out_reg, 1);
        try m.cmpi32(a, out_reg, nd.len);
        try m.jcc_to(a, .lo, lp);
        j_miss = try m.jmp(a);
        m.bind(a, j_hit);
    }
    try self.cold(miss_kind, j_miss, abs_pc, rel, .{ .aux = @bitCast(self.code[abs_pc]) });
    return true;
}

/// Maps `key_reg` to its 0-based domain index in `out_reg`; false if the domain is not inlineable.
pub fn emit_key_to_dom_idx(
    self: anytype,
    sc: *const PackedSchema,
    node_idx: u16,
    key_reg: @TypeOf(self.*).mac.Reg,
    out_reg: @TypeOf(self.*).mac.Reg,
    miss_kind: ColdKind,
    abs_pc: u32,
    rel: u32,
) Err!bool {
    const C = @TypeOf(self.*);
    const m = C.mac;
    assert(node_idx < sc.nodes.len);
    assert(key_reg != out_reg);
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.unit_base + rel == abs_pc);
    const nd = sc.nodes[node_idx];
    switch (nd.dom_kind) {
        .int_range, .tuple_idx => {
            if (nd.int_lo < value.small_int_min) return false;
            if (nd.int_lo + @as(i64, nd.len) - 1 > value.small_int_max) return false;
            const lo_id: i32 = @intCast(@as(i64, jc.small_int_zero) + nd.int_lo);
            try m.lea32(&self.a, out_reg, key_reg, -lo_id);
            try m.cmpi32(&self.a, out_reg, nd.len);
            const j = try m.jcc(&self.a, .hs);
            try self.cold(miss_kind, j, abs_pc, rel, .{ .aux = @bitCast(self.code[abs_pc]) });
            return true;
        },
        .perm_keys => return emit_key_to_dom_perm(
            self,
            sc,
            node_idx,
            key_reg,
            out_reg,
            miss_kind,
            abs_pc,
            rel,
        ),
        else => return false,
    }
}

/// Maps the ValueId in `key` to a domain index in `out`; false when the key is not mappable.
pub fn emit_dom_idx(
    self: anytype,
    sc: *const PackedSchema,
    node_idx: u16,
    key: @TypeOf(self.*).mac.Reg,
    out: @TypeOf(self.*).mac.Reg,
    abs_pc: u32,
    rel: u32,
) Err!bool {
    assert(node_idx < sc.nodes.len);
    assert(key != out);
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.unit_base + rel == abs_pc);
    return emit_key_to_dom_idx(self, sc, node_idx, key, out, .tier_a_load_var, abs_pc, rel);
}

// ---------------------------------------------------------------- base row & bitset helpers

/// Returns the row pointer for `vi` (`cur` when `!is_nxt`, else `tos[0]` loaded with the nxt row).
pub fn emit_load_base_reg(
    self: anytype,
    vi: u16,
    is_nxt: bool,
    inst: Inst,
    abs_pc: u32,
    rel: u32,
) Err!@TypeOf(self.*).mac.Reg {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.unit_base + rel == abs_pc);
    assert(!is_nxt or self.tos_depth == 0);
    if (!is_nxt) return w.cur;
    try m.ld64(a, w.tos[0], w.ctx, jc.off_nxts);
    const j_have = try m.jnz64(a, w.tos[0]);
    if (self.schema != null) {
        const bit: u64 = @as(u64, 1) << @intCast(vi);
        const m1 = try m.jtest_mem64(a, .eq, w.ctx, jc.off_nmask, bit, w.w0, w.w1);
        const m2 = try m.jz_mem32(a, w.ctx, jc.off_ncopied);
        const nx = try self.pin_reg(.nxtp, w.tos[0]);
        if (nx != w.tos[0]) try m.mov64(a, w.tos[0], nx);
        try self.push_load_colds(&.{ m1, m2 }, inst, abs_pc, rel, 0);
    } else {
        try m.ld64(a, w.tos[0], w.ctx, jc.off_nxtb);
    }
    m.bind(a, j_have);
    return w.tos[0];
}

pub fn emit_eq_cur_bitset_const(self: anytype, inst: Inst, abs_pc: u32) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    assert(abs_pc < self.code.len);
    assert(inst.op == .eq_cur_bitset_const);
    assert(self.tos_depth <= 2);
    if (comptime !C.mac.caps.eq_cur_bitset_const_inline) {
        return self.emit_tier_a_load_var_inline(inst, abs_pc);
    }
    const sc = self.schema orelse return self.emit_tier_a_load_var_inline(inst, abs_pc);
    const pcode = self.pcode orelse return self.emit_tier_a_load_var_inline(inst, abs_pc);
    if (inst.b == invalid_u16) return self.tos_push_imm(@intFromBool(inst.flags != 0));
    const start: usize = sc.var_slot_start[inst.a];
    const cnt: usize = sc.var_slot_count[inst.a];
    if (cnt == 0 or cnt > 8) return self.emit_tier_a_load_var_inline(inst, abs_pc);
    try self.flush_to_max(1);
    try m.ld32(&self.a, w.w0, w.cur, @as(i32, @intCast(start)) * 4);
    const w0 = pcode.bitset_masks[inst.b];
    if (w0 != 0) try m.xori32(&self.a, w.w0, w0);
    for (1..cnt) |k| {
        try m.ld32(&self.a, w.w2, w.cur, @as(i32, @intCast(start + k)) * 4);
        const wk = pcode.bitset_masks[inst.b + k];
        if (wk != 0) try m.xori32(&self.a, w.w2, wk);
        try m.or32(&self.a, w.w0, w.w2);
    }
    try m.cmpi32(&self.a, w.w0, 0);
    try m.setcc(&self.a, if (inst.flags != 0) .ne else .eq, w.w0);
    try self.tos_push_reg(w.w0);
}

pub fn emit_in_cur_bitset(self: anytype, inst: Inst, abs_pc: u32, rel: u32) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.unit_base + rel == abs_pc);
    const is_nxt = (inst.flags & 2) != 0;
    if (comptime !C.mac.caps.in_nxt_bitset) {
        if (is_nxt) return self.emit_tier_a_load_var_inline(inst, abs_pc);
    }
    const sc = self.schema orelse return self.emit_tier_a_load_var_inline(inst, abs_pc);
    if (inst.a >= sc.n_vars or inst.a >= 64) {
        return self.emit_tier_a_load_var_inline(inst, abs_pc);
    }
    const univ = sc.bitset_univ_of_var(inst.a) orelse {
        return self.emit_tier_a_load_var_inline(inst, abs_pc);
    };
    if (univ.perm_to_bit.len == 0) return self.emit_tier_a_load_var_inline(inst, abs_pc);
    if (is_nxt) try self.flush_tos();
    const tos_in = self.tos_depth;
    const saved_c = self.colds.items.len;
    const base = try emit_load_base_reg(self, inst.a, is_nxt, inst, abs_pc, rel);
    try self.tos_load_1(w.w0);
    try m.cmpi32(a, w.w0, @intCast(univ.perm_to_bit.len));
    const j1 = try m.jcc(a, .hs);
    try m.movi64(a, w.entry, @intFromPtr(univ.perm_to_bit.ptr));
    try m.ld16_idx(a, w.w1, w.entry, w.w0);
    try m.cmpi32(a, w.w1, packed_row.BitsetUniv.bit_none);
    const j2 = try m.jcc(a, .eq);
    try m.shri3_32(a, w.w2, w.w1, 5);
    try m.ld32_idx(a, w.w0, base, w.w2, sc.var_slot_start[inst.a]);
    try m.andi32(a, w.w1, 31);
    try m.shr_var32(a, w.w0, w.w1);
    try m.lowbit32(a, w.w0, (inst.flags & 1) != 0);
    try self.tos_replace_1(w.w0);
    try self.push_load_colds(&.{ j1, j2 }, inst, abs_pc, rel, self.a.pos());
    self.patch_load_colds(saved_c, self.a.pos(), tos_in, self.tos_depth);
}

// ---------------------------------------------------------------- inline record / apply1

/// Input: `w0` = record ValueId. Output: `w0` = field ValueId. Preserves `tos`, `cur..pent`.
pub fn emit_inline_rec_field_w0(self: anytype, fname: u32, misses: *[4]Miss) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(self.code.len > 0);
    assert(self.shared_resolve_scratch_pos > 0);
    assert(a.pos() > 0);
    try self.emit_resolve_entry();
    try m.ld8(a, w.w2, w.entry, jc.entry_off_tag);
    try m.cmpi32(a, w.w2, jc.tag_record);
    misses[0] = try m.jcc(a, .ne);
    try m.ld32(a, w.w1, w.entry, jc.entry_off_n);
    misses[1] = try m.jz32(a, w.w1);
    try m.ld32(a, w.w2, w.entry, jc.entry_off_a);
    try m.lea_idx64(a, w.ids, w.ids, w.w2, 2);
    try m.movi32(a, w.w0, fname);
    try m.cmpi32(a, w.w1, 8);
    const j_bs = try m.jcc(a, .hi);
    try m.movi32(a, w.w3, 0);
    const lp = a.pos();
    try m.cmp_mem32_idx(a, w.w0, w.ids, w.w3);
    const j_hit1 = try m.jcc(a, .eq);
    try m.addi32(a, w.w3, 1);
    try m.cmp32(a, w.w3, w.w1);
    try m.jcc_to(a, .lo, lp);
    misses[2] = try m.jmp(a);

    m.bind(a, j_bs);
    try m.movi32(a, w.w2, 0);
    try m.mov32(a, w.w4, w.w1);
    const blp = a.pos();
    try m.cmp32(a, w.w2, w.w4);
    misses[3] = try m.jcc(a, .hs);
    try m.mov32(a, w.w3, w.w2);
    try m.add32(a, w.w3, w.w4);
    try m.shri32(a, w.w3, 1);
    try m.ld32_idx(a, w.entry, w.ids, w.w3, 0);
    try m.cmp32(a, w.entry, w.w0);
    const j_hit2 = try m.jcc(a, .eq);
    const j_hi = try m.jcc(a, .hi);
    try m.lea32(a, w.w2, w.w3, 1);
    try m.jmp_to(a, blp);
    m.bind(a, j_hi);
    try m.mov32(a, w.w4, w.w3);
    try m.jmp_to(a, blp);

    m.bind(a, j_hit1);
    m.bind(a, j_hit2);
    try m.add32(a, w.w3, w.w1);
    try m.ld32_idx(a, w.w0, w.ids, w.w3, 0);
}

/// Input: `w0` = f, `w1` = arg. Output: `w0` = result. Preserves `w1`, `tos`, `cur..pent`.
pub fn emit_inline_apply1_w0_w1(self: anytype, misses: *[5]Miss) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(self.code.len > 0);
    assert(self.shared_resolve_scratch_pos > 0);
    assert(a.pos() > 0);
    try self.emit_resolve_entry();
    try m.ld8(a, w.w2, w.entry, jc.entry_off_tag);
    try m.cmpi32(a, w.w2, jc.tag_tuple);
    const j_not_tup = try m.jcc(a, .ne);
    try m.lea32(a, w.w3, w.w1, -@as(i32, jc.small_int_zero + 1));
    try m.cmp_mem32(a, w.w3, w.entry, jc.entry_off_n);
    misses[0] = try m.jcc(a, .hs);
    try m.ld32(a, w.w2, w.entry, jc.entry_off_a);
    try m.add32(a, w.w2, w.w3);
    try m.ld32_idx(a, w.w0, w.ids, w.w2, 0);
    const j_done = try m.jmp(a);

    m.bind(a, j_not_tup);
    try m.cmpi32(a, w.w2, jc.tag_fcn);
    misses[1] = try m.jcc(a, .ne);
    try m.ld32(a, w.w4, w.entry, jc.entry_off_n);
    try m.cmpi32(a, w.w4, 16);
    misses[2] = try m.jcc(a, .hi);
    misses[3] = try m.jz32(a, w.w4);
    try m.ld32(a, w.w2, w.entry, jc.entry_off_a);
    try m.lea_idx64(a, w.ids, w.ids, w.w2, 2);
    try m.movi32(a, w.w3, 0);
    const lp = a.pos();
    try m.cmp_mem32_idx(a, w.w1, w.ids, w.w3);
    const j_hit = try m.jcc(a, .eq);
    try m.addi32(a, w.w3, 1);
    try m.cmp32(a, w.w3, w.w4);
    try m.jcc_to(a, .lo, lp);
    misses[4] = try m.jmp(a);
    m.bind(a, j_hit);
    try m.add32(a, w.w3, w.w4);
    try m.ld32_idx(a, w.w0, w.ids, w.w3, 0);
    m.bind(a, j_done);
}

// ---------------------------------------------------------------- packed type checks

/// Input: `w0` = leaf_id from `cur_slots`. Checks cached membership in `type_cache[set_idx]`.
fn emit_check_packed_type_slot(
    self: anytype,
    set_idx: u16,
    neg: bool,
    push_new: bool,
    inst: Inst,
    abs_pc: u32,
    rel: u32,
) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.unit_base + rel == abs_pc);
    const j1 = try m.jneg32(a, w.w0);
    try m.ld64(a, w.entry, w.ctx, jc.off_tcache);
    const j2 = try m.jz64(a, w.entry);
    const row_off: i32 = jc.lrc_off_rows + @as(i32, set_idx) * jc.lrc_row_size;
    try m.cmp_mem64(a, w.w0, w.entry, row_off + jc.al_off_len);
    const j3 = try m.jcc(a, .hs);
    try m.ld64(a, w.ids, w.entry, row_off + jc.al_off_ptr);
    try m.ld8_idx(a, w.w2, w.ids, w.w0);
    try m.subi32(a, w.w2, 1);
    try m.cmpi32(a, w.w2, 1);
    const j4 = try m.jcc(a, .hi);
    if (neg) try m.xori32(a, w.w2, 1);
    const tos_in = self.tos_depth;
    if (push_new) try self.tos_push_reg(w.w2) else try self.tos_replace_1(w.w2);
    const res_pos = a.pos();
    for ([_]Miss{ j1, j2, j3, j4 }) |jp| {
        try self.cold(.tier_a_load_var, jp, abs_pc, rel, .{
            .resume_pos = res_pos,
            .aux = @bitCast(inst),
            .tos_in = tos_in,
            .tos_out = self.tos_depth,
        });
    }
}

pub fn emit_check_packed_type(self: anytype, inst: Inst, abs_pc: u32, rel: u32) Err!void {
    const C = @TypeOf(self.*);
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.unit_base + rel == abs_pc);
    const sc = self.schema orelse return self.emit_tier_a_load_var_inline(inst, abs_pc);
    const pc = self.pcode orelse return self.emit_tier_a_load_var_inline(inst, abs_pc);
    assert(inst.a < pc.type_checks.len);
    const tc = pc.type_checks[inst.a];
    if (tc.slot_len != 1) return self.emit_tier_a_load_var_inline(inst, abs_pc);
    const ts = pc.type_slots[tc.slot_start];
    try self.flush_to_max(1);
    const slot: i32 = (@as(i32, sc.var_slot_start[tc.var_idx]) + @as(i32, ts.rel_slot)) * 4;
    try C.mac.ld32(&self.a, C.R.w0, C.R.cur, slot);
    try emit_check_packed_type_slot(self, ts.set_idx, inst.flags != 0, true, inst, abs_pc, rel);
}

pub fn emit_check_packed_type_idx1(self: anytype, inst: Inst, abs_pc: u32, rel: u32) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.unit_base + rel == abs_pc);
    const sc = self.schema orelse return self.emit_tier_a_load_var_inline(inst, abs_pc);
    const pc = self.pcode orelse return self.emit_tier_a_load_var_inline(inst, abs_pc);
    assert(inst.a < pc.type_checks.len);
    const tc = pc.type_checks[inst.a];
    if (tc.slot_len != 1) return self.emit_tier_a_load_var_inline(inst, abs_pc);
    const tos_in = self.tos_depth;
    const saved = self.a.pos();
    const saved_c = self.colds.items.len;
    try self.tos_load_1(w.w0);
    if (!try emit_key_to_dom_idx(
        self,
        sc,
        sc.var_roots[tc.var_idx],
        w.w0,
        w.w2,
        .tier_a_load_var,
        abs_pc,
        rel,
    )) {
        self.a.buf.items.len = saved;
        self.colds.items.len = saved_c;
        return self.emit_tier_a_load_var_inline(inst, abs_pc);
    }
    if (tc.child_stride != 1) try m.muli32(&self.a, w.w2, tc.child_stride);
    const ts = pc.type_slots[tc.slot_start];
    const base_s: u32 = @as(u32, sc.var_slot_start[tc.var_idx]) + ts.rel_slot;
    try m.ld32_idx(&self.a, w.w0, w.cur, w.w2, base_s);
    try emit_check_packed_type_slot(self, ts.set_idx, inst.flags != 0, false, inst, abs_pc, rel);
    self.patch_load_colds(saved_c, self.a.pos(), tos_in, self.tos_depth);
}
