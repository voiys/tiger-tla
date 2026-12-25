//! Cross-ISA lowering of loops and quantifiers (`quant_init*`, `iter_push*`, `pair_*`,
//! `choose_init`, `quant_next`, `iter_next`, `choose_next`). Free functions over `self: anytype`
//! (a backend `JitCompiler`) using only `C.mac` / `C.R`.
const std = @import("std");
const assert = std.debug.assert;
const arch = @import("jit_arch.zig");
const general_ir = @import("general_ir.zig");
const jc = @import("jit_common.zig");
const lm = @import("jit_lower_member.zig");
const rt = @import("jit_rt.zig");

const Inst = general_ir.Inst;
const Miss = arch.Miss;
const Err = error{OutOfMemory};

const LoopMode = enum(u8) { quant, iter, choose };

/// Computes `lf_reg = &loops[lp_reg]` using `tmp`.
fn emit_lf_addr(
    self: anytype,
    lf_reg: @TypeOf(self.*).mac.Reg,
    lp_reg: @TypeOf(self.*).mac.Reg,
    tmp: @TypeOf(self.*).mac.Reg,
) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    assert(lf_reg != tmp);
    assert(lp_reg != tmp);
    assert(self.code.len > 0);
    assert(lf_reg != C.R.ctx);
    assert(tmp != C.R.ctx);
    try m.mul_idx64(&self.a, lf_reg, lp_reg, jc.lf_size);
    try m.ld64(&self.a, tmp, C.R.ctx, jc.off_loops);
    try m.add64(&self.a, lf_reg, tmp);
}

fn emit_zero_lf_flags(
    self: anytype,
    lf_reg: @TypeOf(self.*).mac.Reg,
    is_intv: u8,
    is_bs: u8,
    is_fa: u8,
    tmp: @TypeOf(self.*).mac.Reg,
) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const a = &self.a;
    assert(is_intv <= 1);
    assert(is_bs <= 1);
    assert(is_fa <= 1);
    assert(lf_reg != tmp);
    try m.st8_imm(a, lf_reg, jc.lf_off_intv, is_intv, tmp);
    try m.st8_imm(a, lf_reg, jc.lf_off_bitset, is_bs, tmp);
    try m.st8_imm(a, lf_reg, jc.lf_off_pair, 0, tmp);
    try m.st8_imm(a, lf_reg, jc.lf_off_seq, 0, tmp);
    try m.st8_imm(a, lf_reg, jc.lf_off_seq_rev, 0, tmp);
    try m.st8_imm(a, lf_reg, jc.lf_off_fcn_dom, 0, tmp);
    try m.st8_imm(a, lf_reg, jc.lf_off_rec_dom, 0, tmp);
    try m.st8_imm(a, lf_reg, jc.lf_off_forall, is_fa, tmp);
    try m.st8_imm(a, lf_reg, jc.lf_off_arity, 0, tmp);
}

fn emit_loop_empty_exit(
    self: anytype,
    mode: LoopMode,
    is_fa: u8,
    inst: Inst,
    abs_pc: u32,
    rel: u32,
) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(is_fa <= 1);
    assert(self.tos_depth == 0);
    switch (mode) {
        .quant => {
            try m.st32_imm(&self.a, C.R.sp, -4, is_fa, C.R.w0);
            try self.emit_jump_to_rel(rel, inst.b);
        },
        .iter => {
            try m.subi64(&self.a, C.R.sp, 4);
            try self.emit_jump_to_rel(rel, inst.b);
        },
        .choose => try self.push_cold_at(.eval_failed, try m.jmp(&self.a), abs_pc, rel),
    }
}

/// Pushes a loop frame; `w.tos[0]` = `lp`, returns `w.w3` = `&loops[lp]`.
/// When `intv`: `w.w1` = lo, `w.w2` = hi; otherwise `w.tos[1]` = set_c, `w.w2` = len.
fn emit_push_loop_frame(self: anytype, comptime intv: bool, slot: u16, is_fa: u8) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(is_fa <= 1);
    assert(self.code.len > 0);
    assert(self.tos_depth == 0);
    try emit_lf_addr(self, w.w3, w.tos[0], w.w4);
    try emit_zero_lf_flags(self, w.w3, @intFromBool(intv), 0, is_fa, w.w4);
    try m.ld32(a, w.w4, w.ctx, jc.off_lbase);
    if (slot != 0) try m.addi32(a, w.w4, slot);
    try m.st16(a, w.w4, w.w3, jc.lf_off_slot);
    if (intv) {
        try m.st64(a, w.w1, w.w3, jc.lf_off_cur_i);
        try m.st64(a, w.w2, w.w3, jc.lf_off_hi_i);
    } else {
        try m.st32(a, w.tos[1], w.w3, jc.lf_off_set_c);
        try m.st32_imm(a, w.w3, jc.lf_off_idx, 0, w.w4);
        try m.st32(a, w.w2, w.w3, jc.lf_off_len);
    }
    try m.addi32(a, w.tos[0], 1);
    try m.st32(a, w.tos[0], w.ctx, jc.off_lp);
}

pub fn emit_loop_op(self: anytype, inst: Inst, abs_pc: u32, rel: u32) Err!void {
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.unit_base + rel == abs_pc);
    try self.flush_tos();
    switch (inst.op) {
        .quant_init => try emit_quant_init(self, inst, abs_pc, rel, .quant),
        .iter_push => try emit_quant_init(self, inst, abs_pc, rel, .iter),
        .choose_init => try emit_quant_init(self, inst, abs_pc, rel, .choose),
        .quant_init_bitset => try emit_quant_init_bitset(self, inst, abs_pc, rel, true),
        .iter_push_bitset => try emit_quant_init_bitset(self, inst, abs_pc, rel, false),
        .quant_next => try emit_quant_next(self, inst, abs_pc, rel, .quant),
        .iter_next => try emit_quant_next(self, inst, abs_pc, rel, .iter),
        .choose_next => try emit_quant_next(self, inst, abs_pc, rel, .choose),
        else => unreachable,
    }
}

fn emit_domain_loop_tuple(self: anytype, inst: Inst, is_fa: u8, j_tup: Miss) Err![2]Miss {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(j_tup.pos < a.pos());
    assert(is_fa <= 1);
    assert(self.tos_depth == 0);
    m.bind(a, j_tup);
    try m.ld32(a, w.w2, w.entry, jc.entry_off_n);
    const j_empty2 = try m.jz32(a, w.w2);
    try m.subi64(a, w.sp, 4);
    try m.st32_imm(a, w.loc, @as(i32, inst.a) * 4, jc.small_int_zero + 1, w.w4);
    try m.movi64(a, w.w1, 1);
    try emit_push_loop_frame(self, true, inst.a, is_fa);
    return .{ j_empty2, try m.jmp(a) };
}

fn emit_loop_init_body(
    self: anytype,
    comptime is_dom: bool,
    inst: Inst,
    abs_pc: u32,
    rel: u32,
    mode: LoopMode,
    is_fa: u8,
) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(is_fa <= 1);
    assert(self.tos_depth == 0);
    try m.ld32(a, w.tos[0], w.ctx, jc.off_lp);
    try m.cmpi32(a, w.tos[0], @intCast(general_ir.max_vm_loops));
    const m0 = try m.jcc(a, .hs);
    try m.ld32(a, w.w0, w.sp, -4);
    try m.mov32(a, w.tos[1], w.w0); // preserve set/domain ValueId
    try self.emit_resolve_entry();
    try m.ld8(a, w.w1, w.entry, jc.entry_off_tag);
    try m.cmpi32(a, w.w1, if (is_dom) jc.tag_tuple else jc.tag_interval);
    const j_alt = try m.jcc(a, .eq);
    try m.cmpi32(a, w.w1, if (is_dom) jc.tag_fcn else jc.tag_set_enum);
    const m1 = try m.jcc(a, .ne);
    const m2 = if (is_dom)
        try m.jz_mem8(a, w.entry, jc.entry_off_deep)
    else
        try m.jnz_mem32(a, w.entry, jc.entry_off_b);
    try m.ld32(a, w.w2, w.entry, jc.entry_off_n);
    const j_empty1 = try m.jz32(a, w.w2);
    try m.subi64(a, w.sp, 4);
    try m.ld32(a, w.w3, w.entry, jc.entry_off_a);
    try m.ld32_idx(a, w.w4, w.ids, w.w3, 0);
    try m.st32(a, w.w4, w.loc, @as(i32, inst.a) * 4);
    try emit_push_loop_frame(self, false, inst.a, is_fa);
    if (is_dom) try m.st8_imm(a, w.w3, jc.lf_off_fcn_dom, 1, w.w4);
    const j_done1 = try m.jmp(a);

    const j_empty2: Miss, const j_done2: Miss, const m_extra: ?Miss = if (is_dom) blk: {
        const tup_j = try emit_domain_loop_tuple(self, inst, is_fa, j_alt);
        break :blk .{ tup_j[0], tup_j[1], null };
    } else blk: {
        const iv = try emit_quant_init_intv(self, inst, is_fa, j_alt);
        break :blk .{ iv[0], iv[2], iv[1] };
    };
    m.bind(a, j_empty1);
    m.bind(a, j_empty2);
    try emit_loop_empty_exit(self, mode, is_fa, inst, abs_pc, rel);
    m.bind(a, j_done1);
    m.bind(a, j_done2);
    for ([_]Miss{ m0, m1, m2 }) |jp| try self.push_cold_at(.tier_b_loop, jp, abs_pc, rel);
    if (m_extra) |jp| try self.push_cold_at(.tier_b_loop, jp, abs_pc, rel);
}

fn emit_quant_init_bitset(
    self: anytype,
    inst: Inst,
    abs_pc: u32,
    rel: u32,
    is_quant: bool,
) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.tos_depth == 0);
    const sc = self.schema orelse {
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_loop), abs_pc);
    };
    const pc = self.pcode orelse {
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_loop), abs_pc);
    };
    const is_fa: u8 = if (is_quant) (inst.flags & 1) else 0;
    const arity: u8 = if (is_quant) (inst.flags >> 1) else inst.flags;
    if (arity != 0 or inst.b >= self.unit_len or inst.c >= pc.bitset_descs.len) {
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_loop), abs_pc);
    }
    const desc = pc.bitset_descs[inst.c];
    if (sc.bitset_univ_of_var(desc.vi) == null) {
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_loop), abs_pc);
    }
    try m.ld32(a, w.w0, w.ctx, jc.off_lp);
    try m.cmpi32(a, w.w0, @intCast(general_ir.max_vm_loops));
    try self.push_cold_at(.tier_b_loop, try m.jcc(a, .hs), abs_pc, rel);
    const bnd = jc.bitset_mask_bounds(pc, sc, inst.c);
    if (bnd.lo >= bnd.hi) {
        if (is_quant) {
            try m.movi32(a, w.w0, is_fa);
            try self.emit_stack_push_w0();
        }
        try self.emit_jump_to_rel(rel, inst.b);
        return;
    }
    try m.movi32(a, w.w0, inst.c);
    try m.movi32(a, w.w1, bnd.lo * 32);
    try m.call_to(a, self.shared_next_bitset_pos);
    try m.test32(a, w.w0);
    const j_ne = try m.jcc(a, .pl);
    if (is_quant) {
        try m.movi32(a, w.w0, is_fa);
        try self.emit_stack_push_w0();
    }
    try self.emit_jump_to_rel(rel, inst.b);
    m.bind(a, j_ne);
    try m.st32(a, w.w2, w.loc, @as(i32, inst.a) * 4);
    try m.ld32(a, w.w1, w.ctx, jc.off_lp);
    try emit_lf_addr(self, w.w3, w.w1, w.w4);
    try emit_zero_lf_flags(self, w.w3, 0, 1, is_fa, w.w4);
    try m.ld32(a, w.w4, w.ctx, jc.off_lbase);
    if (inst.a != 0) try m.addi32(a, w.w4, inst.a);
    try m.st16(a, w.w4, w.w3, jc.lf_off_slot);
    try m.st32_imm(a, w.w3, jc.lf_off_set_c, inst.c, w.w4);
    try m.st32(a, w.w0, w.w3, jc.lf_off_idx);
    try m.addi32(a, w.w1, 1);
    try m.st32(a, w.w1, w.ctx, jc.off_lp);
}

fn emit_quant_init_intv(self: anytype, inst: Inst, is_fa: u8, j_intv: Miss) Err![3]Miss {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(j_intv.pos < a.pos());
    assert(is_fa <= 1);
    assert(self.tos_depth == 0);
    m.bind(a, j_intv);
    try m.ld64(a, w.w1, w.entry, jc.entry_off_i); // lo
    try lm.emit_load_intv_hi(self, w.w2, w.w3); // hi
    try m.cmp64(a, w.w2, w.w1);
    const j_empty2 = try m.jcc(a, .lt);
    try m.lea64(a, w.w3, w.w1, 1024);
    try m.cmpi64(a, w.w3, jc.small_int_count);
    const m3 = try m.jcc(a, .hs);
    try m.subi64(a, w.sp, 4);
    try m.lea32(a, w.w4, w.w1, @intCast(jc.small_int_zero));
    try m.st32(a, w.w4, w.loc, @as(i32, inst.a) * 4);
    try emit_push_loop_frame(self, true, inst.a, is_fa);
    return .{ j_empty2, m3, try m.jmp(a) };
}

fn emit_quant_init(self: anytype, inst: Inst, abs_pc: u32, rel: u32, mode: LoopMode) Err!void {
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.tos_depth == 0);
    const is_dom = (inst.flags & jc.domain_loop_flag) != 0;
    const is_fa: u8 = if (mode == .quant) (inst.flags & 1) else 0;
    const raw_f: u8 = inst.flags & ~jc.domain_loop_flag;
    const arity: u8 = if (mode == .quant) (raw_f >> 1) else raw_f;
    if (arity != 0 or (mode != .choose and inst.b >= self.unit_len)) {
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_loop), abs_pc);
    }
    if (is_dom) return emit_loop_init_body(self, true, inst, abs_pc, rel, mode, is_fa);
    return emit_loop_init_body(self, false, inst, abs_pc, rel, mode, is_fa);
}

fn emit_quant_next(self: anytype, inst: Inst, abs_pc: u32, rel: u32, mode: LoopMode) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.tos_depth == 0);
    const loop_target: u32 = if (mode == .iter) inst.a else inst.b;
    if (inst.a >= self.unit_len or (mode != .iter and inst.b >= self.unit_len)) {
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_loop), abs_pc);
    }
    try m.ld32(a, w.tos[0], w.ctx, jc.off_lp);
    try m.subi32(a, w.tos[0], 1);
    try emit_lf_addr(self, w.tos[1], w.tos[0], w.w4);
    if (mode == .quant or mode == .choose) {
        try m.ld32(a, w.w0, w.sp, -4);
        try m.cmpi32(a, w.w0, 1);
        try self.push_cold_at(.eval_failed, try m.jcc(a, .hi), abs_pc, rel);
        if (mode == .quant) {
            try m.ld8(a, w.w1, w.tos[1], jc.lf_off_forall);
            try m.cmp32(a, w.w0, w.w1);
            const j_cont = try m.jcc(a, .eq);
            try m.st32(a, w.tos[0], w.ctx, jc.off_lp);
            try self.emit_jump_to_rel(rel, inst.a);
            m.bind(a, j_cont);
        } else {
            const j_false = try m.jz32(a, w.w0);
            try m.st32(a, w.tos[0], w.ctx, jc.off_lp);
            try m.ld32(a, w.w0, w.loc, @as(i32, inst.c) * 4);
            try m.st32(a, w.w0, w.sp, -4);
            try self.emit_jump_to_rel(rel, inst.a);
            m.bind(a, j_false);
        }
    }
    try emit_quant_next_advance(self, loop_target, abs_pc, rel, mode);
}

fn emit_quant_next_tail(
    self: anytype,
    loop_target: u32,
    abs_pc: u32,
    rel: u32,
    mode: LoopMode,
    j_intv: Miss,
    j_bs: Miss,
    j_done1: Miss,
) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(abs_pc < self.code.len);
    assert(loop_target < self.unit_len);
    assert(self.tos_depth == 0);
    assert(self.shared_next_bitset_pos > 0);
    const pop_more = mode == .quant or mode == .choose;
    const lf = w.tos[1];
    m.bind(a, j_intv);
    try m.ld64(a, w.w1, lf, jc.lf_off_cur_i);
    try m.cmp_mem64(a, w.w1, lf, jc.lf_off_hi_i);
    const j_done2 = try m.jcc(a, .ge);
    try m.addi64(a, w.w1, 1);
    try m.lea64(a, w.w3, w.w1, 1024);
    try m.cmpi64(a, w.w3, jc.small_int_count);
    const m1 = try m.jcc(a, .hs);
    if (pop_more) try m.subi64(a, w.sp, 4);
    try m.st64(a, w.w1, lf, jc.lf_off_cur_i);
    try m.lea32(a, w.w0, w.w1, @intCast(jc.small_int_zero));
    try m.ld16(a, w.w3, lf, jc.lf_off_slot);
    try m.ld64(a, w.w4, w.ctx, jc.off_all_loc);
    try m.st32_idx(a, w.w0, w.w4, w.w3);
    try self.emit_jump_to_rel(rel, loop_target);

    m.bind(a, j_bs);
    try emit_quant_next_bitset(self, loop_target, abs_pc, rel, mode, lf, j_done1, j_done2);
    try self.push_cold_at(.tier_b_loop, m1, abs_pc, rel);
}

fn emit_quant_next_bitset(
    self: anytype,
    loop_target: u32,
    abs_pc: u32,
    rel: u32,
    mode: LoopMode,
    lf: anytype,
    j_done1: Miss,
    j_done2: Miss,
) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(abs_pc < self.code.len);
    assert(self.shared_next_bitset_pos > 0);
    const pop_more = mode == .quant or mode == .choose;
    try m.ld32(a, w.w0, lf, jc.lf_off_set_c);
    try m.ld32(a, w.w1, lf, jc.lf_off_idx);
    try m.addi32(a, w.w1, 1);
    try m.call_to(a, self.shared_next_bitset_pos);
    const j_bs_done = try m.jneg32(a, w.w0);
    // `shared_next_bitset_pos` clobbers `r10`/`r11` on x64, so reload `lf` from `ctx`.
    try m.ld32(a, w.w1, w.ctx, jc.off_lp);
    try m.subi32(a, w.w1, 1);
    try emit_lf_addr(self, w.w3, w.w1, w.w4);
    try m.st32(a, w.w0, w.w3, jc.lf_off_idx);
    try m.ld16(a, w.w1, w.w3, jc.lf_off_slot);
    try m.ld64(a, w.w4, w.ctx, jc.off_all_loc);
    try m.st32_idx(a, w.w2, w.w4, w.w1);
    if (pop_more) try m.subi64(a, w.sp, 4);
    try self.emit_jump_to_rel(rel, loop_target);

    m.bind(a, j_bs_done);
    try m.ld32(a, w.w0, w.ctx, jc.off_lp);
    try m.subi32(a, w.w0, 1);
    try emit_lf_addr(self, w.w3, w.w0, w.w4);
    const j_bs_exit = try m.jmp(a);
    m.bind(a, j_done1);
    m.bind(a, j_done2);
    try m.mov32(a, w.w0, w.tos[0]);
    try m.mov64(a, w.w3, lf);
    m.bind(a, j_bs_exit);
    try m.st32(a, w.w0, w.ctx, jc.off_lp);
    if (mode == .quant) {
        try m.ld8(a, w.w0, w.w3, jc.lf_off_forall);
        try m.st32(a, w.w0, w.sp, -4);
    } else if (mode == .choose) {
        try self.push_cold_at(.eval_failed, try m.jmp(a), abs_pc, rel);
    }
}

fn emit_quant_next_advance(
    self: anytype,
    loop_target: u32,
    abs_pc: u32,
    rel: u32,
    mode: LoopMode,
) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(abs_pc < self.code.len);
    assert(loop_target < self.unit_len);
    assert(self.tos_depth == 0);
    const lf = w.tos[1];
    const j_ar = try m.jnz_mem8(a, lf, jc.lf_off_arity);
    const j_bs = try m.jnz_mem8(a, lf, jc.lf_off_bitset);
    const j_intv = try m.jnz_mem8(a, lf, jc.lf_off_intv);
    try m.ld8(a, w.w1, lf, jc.lf_off_seq);
    try m.ld8(a, w.w2, lf, jc.lf_off_rec_dom);
    try m.or32(a, w.w1, w.w2);
    const j_oth = try m.jnz32(a, w.w1);
    try m.ld32(a, w.w1, lf, jc.lf_off_idx);
    try m.addi32(a, w.w1, 1);
    try m.cmp_mem32(a, w.w1, lf, jc.lf_off_len);
    const j_done1 = try m.jcc(a, .hs);
    try m.st32(a, w.w1, lf, jc.lf_off_idx);
    try m.ld32(a, w.w0, lf, jc.lf_off_set_c);
    try self.emit_resolve_entry();
    try m.ld32(a, w.w3, w.entry, jc.entry_off_a);
    try m.add32(a, w.w3, w.w1);
    try m.ld32_idx(a, w.w0, w.ids, w.w3, 0);
    const j_np = try m.jz_mem8(a, lf, jc.lf_off_pair);
    try self.emit_resolve_entry();
    try m.ld32(a, w.w2, w.entry, jc.entry_off_a);
    try m.addi32(a, w.w2, 1);
    try m.ld32_idx(a, w.w0, w.ids, w.w2, 0);
    m.bind(a, j_np);
    try m.ld16(a, w.w3, lf, jc.lf_off_slot);
    try m.ld64(a, w.w4, w.ctx, jc.off_all_loc);
    try m.st32_idx(a, w.w0, w.w4, w.w3);
    if (mode == .quant or mode == .choose) try m.subi64(a, w.sp, 4);
    try self.emit_jump_to_rel(rel, loop_target);

    try emit_quant_next_tail(self, loop_target, abs_pc, rel, mode, j_intv, j_bs, j_done1);
    try self.push_cold_at(.tier_b_loop, j_ar, abs_pc, rel);
    try self.push_cold_at(.tier_b_loop, j_oth, abs_pc, rel);
}

pub fn emit_pair_loop_init(self: anytype, inst: Inst, abs_pc: u32, rel: u32) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const ar = C.R.arg;
    const a = &self.a;
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(inst.op == .pair_quant_init or inst.op == .pair_iter_push);
    if (inst.b >= self.unit_len) {
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_loop), abs_pc);
    }
    const is_quant = inst.op == .pair_quant_init;
    const is_fa: u32 = if (is_quant) (inst.flags & 1) else 0;
    const yield_pair: u32 = if (!is_quant) (inst.flags & 1) else 0;
    const slot_flags: u32 = @as(u32, inst.a) | (is_fa << 16) | (yield_pair << 17);
    try self.flush_tos();
    try m.ld32(a, ar[1], w.sp, -4);
    try m.ld32(a, ar[2], w.sp, -8);
    try m.subi64(a, w.sp, 8);
    try m.st64(a, w.sp, w.ctx, jc.off_sp);
    try m.mov64(a, ar[0], w.ctx);
    try m.movi32(a, ar[3], slot_flags);
    try m.call_abs(a, @intFromPtr(&rt.jit_op_pair_loop));
    try self.emit_reload_perm();
    const j_started = try m.jz32(a, w.ret);
    try m.cmpi32(a, w.ret, 1);
    try self.push_cold_at(.err_ret, try m.jcc(a, .ne), abs_pc, rel);
    if (is_quant) {
        try m.st32_imm(a, w.sp, 0, is_fa, w.w1);
        try m.addi64(a, w.sp, 4);
    }
    try self.emit_jump_to_rel(rel, inst.b);
    m.bind(a, j_started);
    assert(self.tos_depth == 0);
}
