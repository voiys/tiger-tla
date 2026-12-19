//! Cross-ISA lowering of choice points (`choice_disj`, `choice_iter_init`, `choice_iter_bitset`).
//! Free functions over `self: anytype` (a backend `JitCompiler`) using only `C.mac` / `C.R`.
const std = @import("std");
const assert = std.debug.assert;
const arch = @import("jit_arch.zig");
const general_ir = @import("general_ir.zig");
const jc = @import("jit_common.zig");
const lm = @import("jit_lower_member.zig");
const value = @import("value.zig");

const ValueId = value.ValueId;
const Inst = general_ir.Inst;
const Miss = arch.Miss;
const Err = error{OutOfMemory};

/// Computes `dst = &vm.cps[idx]`; clobbers `tmp`.
fn emit_cp_addr(
    self: anytype,
    dst: @TypeOf(self.*).mac.Reg,
    idx: @TypeOf(self.*).mac.Reg,
    tmp: @TypeOf(self.*).mac.Reg,
) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    assert(dst != tmp);
    assert(idx != tmp);
    assert(self.code.len > 0);
    assert(dst != C.R.ctx);
    assert(tmp != C.R.ctx);
    try m.mul_idx64(&self.a, dst, idx, jc.cp_size);
    try m.ld64(&self.a, tmp, C.R.ctx, jc.off_vm);
    try m.addi64(&self.a, tmp, jc.vm_off_cps);
    try m.add64(&self.a, dst, tmp);
}

/// Checks `cp_idx < 64` (else exits to fallback) and returns `cp_reg = &vm.cps[cp_idx]`.
fn emit_cp_alloc(
    self: anytype,
    cp_idx: @TypeOf(self.*).mac.Reg,
    cp_reg: @TypeOf(self.*).mac.Reg,
    tmp: @TypeOf(self.*).mac.Reg,
) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    assert(cp_idx != cp_reg);
    assert(cp_idx != tmp);
    assert(cp_reg != tmp);
    assert(self.exit_fallback_pos > 0);
    try m.ld32(&self.a, cp_idx, C.R.ctx, jc.off_cp);
    try m.cmpi32(&self.a, cp_idx, 64);
    try m.jcc_to(&self.a, .hs, self.exit_fallback_pos);
    try emit_cp_addr(self, cp_reg, cp_idx, tmp);
}

/// Writes the common `ChoicePoint` header at `cp_reg`; clobbers `tmp` (and `tmp2` on x64).
fn emit_fill_cp_header(
    self: anytype,
    cp_reg: @TypeOf(self.*).mac.Reg,
    kind: u8,
    alt_pc: u32,
    tmp: @TypeOf(self.*).mac.Reg,
    tmp2: @TypeOf(self.*).mac.Reg,
) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(cp_reg != tmp);
    assert(cp_reg != tmp2);
    assert(tmp != tmp2);
    assert(self.code.len > 0);
    assert(self.tos_depth == 0);
    try m.st8_imm(a, cp_reg, jc.cp_off_kind, kind, tmp);
    try m.st32_imm(a, cp_reg, jc.cp_off_alt, alt_pc, tmp);
    try m.ld32(a, tmp, w.ctx, jc.off_nasg);
    try m.st32(a, tmp, cp_reg, jc.cp_off_trail);
    const sbase = try self.pin_reg(.sbase, tmp2);
    try m.mov64(a, tmp, w.sp);
    try m.sub64(a, tmp, sbase);
    try m.shri32(a, tmp, 2);
    try m.st16(a, tmp, cp_reg, jc.cp_off_sp);
    for ([_][2]i32{
        .{ jc.off_lp, jc.cp_off_lp },
        .{ jc.off_bp, jc.cp_off_bp },
        .{ jc.off_ep, jc.cp_off_ep },
        .{ jc.off_tp, jc.cp_off_tp },
    }) |pair| {
        try m.ld32(a, tmp, w.ctx, pair[0]);
        try m.st16(a, tmp, cp_reg, pair[1]);
    }
}

pub fn emit_choice_disj(self: anytype, target_rel: u16, abs_pc: u32) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    assert(abs_pc < self.code.len);
    assert(target_rel < self.unit_len);
    assert(self.tos_depth == 0);
    try emit_cp_alloc(self, w.w0, w.w1, w.w2);
    try emit_fill_cp_header(self, w.w1, 0, self.unit_base + target_rel, w.w2, w.w3);
    try m.addi32(&self.a, w.w0, 1);
    try m.st32(&self.a, w.w0, w.ctx, jc.off_cp);
}

fn emit_choice_iter_intv(self: anytype, inst: Inst, abs_pc: u32, j_intv: Miss) Err![3]Miss {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(abs_pc < self.code.len);
    assert(j_intv.pos < a.pos());
    assert(self.tos_depth == 0);
    m.bind(a, j_intv);
    try m.ld64(a, w.w0, w.entry, jc.entry_off_i);
    try lm.emit_load_intv_hi(self, w.w2, w.w3);
    try m.cmp64(a, w.w2, w.w0);
    const j_empty2 = try m.jcc(a, .lt);
    try m.lea64(a, w.w3, w.w0, 1024);
    try m.cmpi64(a, w.w3, jc.small_int_count);
    const j_slow = try m.jcc(a, .hs);
    try m.subi64(a, w.sp, 4);
    try m.lea32(a, w.w4, w.w0, @intCast(jc.small_int_zero));
    try m.ld64(a, w.entry, w.ctx, jc.off_all_loc);
    try m.st32(a, w.w4, w.entry, @as(i32, inst.a) * 4);
    try m.cmp64(a, w.w0, w.w2);
    const j_single = try m.jcc(a, .ge);
    try emit_cp_alloc(self, w.w3, w.w1, w.w4);
    try emit_fill_cp_header(self, w.w1, 2, abs_pc + 1, w.w4, w.entry);
    try m.st16_imm(a, w.w1, jc.cp_off_slot, inst.a, w.w4);
    try m.st8_imm(a, w.w1, jc.cp_off_arity, 0, w.w4);
    try m.addi64(a, w.w0, 1);
    try m.st64(a, w.w0, w.w1, jc.cp_off_cur_i);
    try m.st64(a, w.w2, w.w1, jc.cp_off_hi_i);
    try m.addi32(a, w.w3, 1);
    try m.st32(a, w.w3, w.ctx, jc.off_cp);
    m.bind(a, j_single);
    return .{ j_empty2, j_slow, try m.jmp(a) };
}

pub fn emit_choice_iter_init(self: anytype, inst: Inst, abs_pc: u32, rel: u32) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.tos_depth == 0);
    if (inst.flags != 0 or rel + 1 >= self.unit_len) {
        return self.emit_tier_b_direct(@intFromPtr(&@import("jit_rt.zig").jit_op_action), abs_pc);
    }
    try m.ld32(a, w.w0, w.sp, -4);
    try m.mov32(a, w.tos[0], w.w0); // preserve set ValueId across resolve
    try self.emit_resolve_entry();
    try m.ld8(a, w.w2, w.entry, jc.entry_off_tag);
    try m.cmpi32(a, w.w2, jc.tag_interval);
    const j_intv = try m.jcc(a, .eq);
    try m.cmpi32(a, w.w2, jc.tag_set_enum);
    const j2 = try m.jcc(a, .ne);
    const j3 = try m.jnz_mem32(a, w.entry, jc.entry_off_b);
    try m.ld32(a, w.w2, w.entry, jc.entry_off_n);
    const j_empty1 = try m.jz32(a, w.w2);
    try m.subi64(a, w.sp, 4);
    try m.ld32(a, w.w3, w.entry, jc.entry_off_a);
    try m.ld32_idx(a, w.w4, w.ids, w.w3, 0);
    try m.ld64(a, w.entry, w.ctx, jc.off_all_loc);
    try m.st32(a, w.w4, w.entry, @as(i32, inst.a) * 4);
    try m.cmpi32(a, w.w2, 1);
    const j_single1 = try m.jcc(a, .ls);
    try emit_cp_alloc(self, w.w3, w.w1, w.w4);
    try emit_fill_cp_header(self, w.w1, 1, abs_pc + 1, w.w4, w.entry);
    try m.st16_imm(a, w.w1, jc.cp_off_slot, inst.a, w.w4);
    try m.st8_imm(a, w.w1, jc.cp_off_arity, 0, w.w4);
    try m.st32(a, w.tos[0], w.w1, jc.cp_off_set_c);
    try m.st32_imm(a, w.w1, jc.cp_off_idx, 1, w.w4);
    try m.st32(a, w.w2, w.w1, jc.cp_off_len);
    try m.addi32(a, w.w3, 1);
    try m.st32(a, w.w3, w.ctx, jc.off_cp);
    m.bind(a, j_single1);
    const j_done1 = try m.jmp(a);

    const iv = try emit_choice_iter_intv(self, inst, abs_pc, j_intv);
    m.bind(a, j_empty1);
    m.bind(a, iv[0]);
    try m.subi64(a, w.sp, 4);
    try self.push_cold_at(.guard_fail, try m.jmp(a), abs_pc, rel);
    m.bind(a, j_done1);
    m.bind(a, iv[2]);
    for ([_]Miss{ j2, j3, iv[1] }) |jp| try self.push_cold_at(.tier_b_action, jp, abs_pc, rel);
}

/// Input: `next_bit` in `w0`. Allocates a kind-3 bitset choice point pointing at `abs_pc + 1`.
fn emit_choice_iter_bitset_push_cp(self: anytype, inst: Inst, abs_pc: u32) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(abs_pc + 1 < self.code.len);
    assert(self.exit_fallback_pos > 0);
    assert(self.tos_depth == 0);
    try emit_cp_alloc(self, w.w3, w.w1, w.w4);
    try emit_fill_cp_header(self, w.w1, 3, abs_pc + 1, w.w4, w.entry);
    try m.st16_imm(a, w.w1, jc.cp_off_slot, inst.a, w.w4);
    try m.st8_imm(a, w.w1, jc.cp_off_arity, 0, w.w4);
    try m.st32_imm(a, w.w1, jc.cp_off_set_c, inst.b, w.w4);
    try m.st32(a, w.w0, w.w1, jc.cp_off_idx);
    try m.addi32(a, w.w3, 1);
    try m.st32(a, w.w3, w.ctx, jc.off_cp);
}

pub fn emit_choice_iter_bitset(self: anytype, inst: Inst, abs_pc: u32, rel: u32) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    const rt = @import("jit_rt.zig");
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.tos_depth == 0);
    const sc = self.schema orelse {
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
    };
    const pc = self.pcode orelse {
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
    };
    if (inst.flags != 0 or rel + 1 >= self.unit_len or inst.b >= pc.bitset_descs.len) {
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
    }
    const desc = pc.bitset_descs[inst.b];
    const univ = sc.bitset_univ_of_var(desc.vi) orelse {
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
    };
    const bnd = jc.bitset_mask_bounds(pc, sc, inst.b);
    if (bnd.lo >= bnd.hi) return self.push_cold_at(.guard_fail, try m.jmp(a), abs_pc, rel);
    if (bnd.lo + 1 == bnd.hi and @as(usize, bnd.lo) * 32 < univ.elems.len) {
        const slot_b: i32 = (@as(i32, sc.var_slot_start[desc.vi]) + @as(i32, @intCast(bnd.lo))) * 4;
        try m.ld32(a, w.w2, w.cur, slot_b);
        if (bnd.single_mask != 0xFFFF_FFFF) try m.andi32(a, w.w2, bnd.single_mask);
        try self.push_cold_at(.guard_fail, try m.jz32(a, w.w2), abs_pc, rel);
        try m.ctz32(a, w.w1, w.w2);
        const eptr = @intFromPtr(univ.elems.ptr) + @as(usize, bnd.lo) * 32 * @sizeOf(ValueId);
        try m.movi64(a, w.entry, eptr);
        try m.ld32_idx(a, w.w3, w.entry, w.w1, 0);
        try m.ld64(a, w.w4, w.ctx, jc.off_all_loc);
        try m.st32(a, w.w3, w.w4, @as(i32, inst.a) * 4);
        try m.lea32(a, w.w3, w.w2, -1);
        try m.and32(a, w.w2, w.w3);
        const j_single = try m.jz32(a, w.w2);
        try m.ctz32(a, w.w0, w.w2);
        if (bnd.lo > 0) try m.addi32(a, w.w0, bnd.lo * 32);
        try emit_choice_iter_bitset_push_cp(self, inst, abs_pc);
        m.bind(a, j_single);
        return;
    }
    try m.movi32(a, w.w0, inst.b);
    try m.movi32(a, w.w1, bnd.lo * 32);
    try m.call_to(a, self.shared_next_bitset_pos);
    try self.push_cold_at(.guard_fail, try m.jneg32(a, w.w0), abs_pc, rel);
    try m.ld64(a, w.w4, w.ctx, jc.off_all_loc);
    try m.st32(a, w.w2, w.w4, @as(i32, inst.a) * 4);
    try m.lea32(a, w.w1, w.w0, 1);
    try m.movi32(a, w.w0, inst.b);
    try m.call_to(a, self.shared_next_bitset_pos);
    const j_single = try m.jneg32(a, w.w0);
    try emit_choice_iter_bitset_push_cp(self, inst, abs_pc);
    m.bind(a, j_single);
}
