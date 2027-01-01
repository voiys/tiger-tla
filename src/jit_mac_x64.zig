//! x86_64 macro namespace over `x64_asm.Asm`: 1:1 comptime wrappers the cross-ISA `jit_lower_*`
//! modules call as `C.mac.op(&self.a, ...)`. Reproduces today's instruction selection exactly.
//! Hazards: ALU/imul/shift/test clobber flags (only mov/lea preserve them); `call_abs` clobbers
//! `r11` (TOS1), so the TOS cache must be flushed before any call.
const std = @import("std");
const assert = std.debug.assert;
const arch = @import("jit_arch.zig");
const x64 = @import("x64_asm.zig");

pub const Asm = x64.Asm;
pub const Reg = x64.Reg;
const Err = error{OutOfMemory};
const Miss = arch.Miss;
const Cond = arch.Cond;

pub const R = struct {
    pub const ctx: Reg = .rbx;
    pub const cur: Reg = .r12;
    pub const sp: Reg = .r13;
    pub const loc: Reg = .r14;
    pub const gleaf: Reg = .r15;
    pub const pent: Reg = .rbp;
    pub const tos = [2]Reg{ .r10, .r11 };
    pub const arg = [6]Reg{ .rdi, .rsi, .rdx, .rcx, .r8, .r9 };
    pub const ret: Reg = .rax;
    /// Neutral work registers, disjoint from `tos` (`r10`/`r11`), `sp` and `ctx`.
    pub const w0: Reg = .rax;
    pub const w1: Reg = .rcx;
    pub const w2: Reg = .rdx;
    pub const w3: Reg = .rsi;
    pub const w4: Reg = .rdi;
    /// `emit_resolve_entry` output: `&entry` and the matching ids base.
    pub const entry: Reg = .r8;
    pub const ids: Reg = .r9;
};

pub const caps = struct {
    /// `r10`/`r11` double as TOS cache and scratch: scratch users must see `tos_depth == 0`.
    pub const scratch_overlaps_tos = true;
    /// `tos_replace_1_imm` writes the immediate straight into the TOS register.
    pub const replace_imm_via_w0 = false;
    /// `mov [mem], imm32` exists, so `st32_imm` needs no scratch register.
    pub const st_imm_direct = true;
    /// Writes to `nxt_packed`/`ev_dst` set `nxt_dirty`/`ev_dirty` (dense / ev-materialise stubs).
    pub const dirty_flags = true;
    /// `except_*` metadata is addressed by absolute `VmExec` offsets.
    pub const ev_meta_rel = false;
    /// Record-bitset `del+add` / `bitset_nxt_upd` fusions are lowered.
    pub const rec_bitset_ext = true;
    /// `in_cur_bitset` with `flags & 2` (nxt state) lowers inline on x64.
    pub const in_nxt_bitset = true;
    /// `eq_cur_bitset_const` lowers inline on x64.
    pub const eq_cur_bitset_const_inline = true;
    /// `emit_action` checks the dense visited table and stutter counter on x64.
    pub const dense_check = true;
};

pub fn cc(c: Cond) x64.Cc {
    const r: x64.Cc = switch (c) {
        .eq => .e,
        .ne => .ne,
        .lo => .b,
        .hs => .ae,
        .hi => .a,
        .ls => .be,
        .mi => .s,
        .pl => .ns,
        .lt => .l,
        .ge => .ge,
        .gt => .g,
        .le => .le,
    };
    assert(@backingInt(c) <= @backingInt(Cond.le));
    return r;
}

fn LdSt(comptime is_load: bool, comptime op: anytype) type {
    return struct {
        pub fn emit(a: *Asm, r: Reg, base: Reg, disp: i32) Err!void {
            assert(base != .rsp);
            assert(r != .rsp);
            const at = a.pos();
            if (is_load) try op(a, r, base, disp) else try op(a, base, disp, r);
            assert(a.pos() > at);
        }
    };
}

pub const ld8 = LdSt(true, Asm.mov_rm8_zx).emit;
pub const ld16 = LdSt(true, Asm.mov_rm16_zx).emit;
pub const ld32 = LdSt(true, Asm.mov_rm32).emit;
pub const ld64 = LdSt(true, Asm.mov_rm64).emit;
pub const st16 = LdSt(false, Asm.mov_mr16).emit;
pub const st32 = LdSt(false, Asm.mov_mr32).emit;
pub const st64 = LdSt(false, Asm.mov_mr64).emit;

pub fn mov32(a: *Asm, dst: Reg, src: Reg) Err!void {
    assert(dst != .rsp);
    assert(src != .rsp);
    const at = a.pos();
    try a.mov_rr32(dst, src);
    assert(a.pos() > at);
}

/// Emits nothing when `dst == src`.
pub fn mov64(a: *Asm, dst: Reg, src: Reg) Err!void {
    assert(dst != .rsp);
    assert(src != .rsp);
    const at = a.pos();
    try a.mov_rr64(dst, src);
    assert((dst == src) == (a.pos() == at));
}

pub fn movi32(a: *Asm, dst: Reg, imm: u32) Err!void {
    assert(dst != .rsp);
    const at = a.pos();
    try a.mov_ri32(dst, imm);
    assert(a.pos() >= at + 5);
}

pub fn movi64(a: *Asm, dst: Reg, imm: u64) Err!void {
    assert(dst != .rsp);
    const at = a.pos();
    try a.mov_ri64(dst, imm);
    assert(a.pos() >= at + 5);
}

/// `dst = [base + (idx + slot_off) * 4]`; keeps `idx` intact (the displacement carries `slot_off`).
pub fn ld32_idx(a: *Asm, dst: Reg, base: Reg, idx: Reg, slot_off: u32) Err!void {
    assert(idx != .rsp);
    assert(slot_off < (1 << 28));
    const at = a.pos();
    try a.mov_rm32_sib(dst, base, idx, 2, @as(i32, @intCast(slot_off)) * 4);
    assert(a.pos() > at);
}

/// `*base = src; base += n`.
pub fn st32_post(a: *Asm, src: Reg, base: Reg, n: u8) Err!void {
    assert(n > 0);
    assert(src != base);
    const at = a.pos();
    try a.mov_mr32(base, 0, src);
    try a.alu_ri64(.add, base, n);
    assert(a.pos() > at);
}

/// `base -= n; dst = *base`.
pub fn ld32_pre(a: *Asm, dst: Reg, base: Reg, n: u8) Err!void {
    assert(n > 0);
    assert(dst != base);
    const at = a.pos();
    try a.alu_ri64(.sub, base, n);
    try a.mov_rm32(dst, base, 0);
    assert(a.pos() > at);
}

fn AluImm(comptime w64: bool, comptime op: x64.AluOp) type {
    return struct {
        pub fn emit(a: *Asm, r: Reg, imm: u32) Err!void {
            assert(r != .rsp);
            assert(imm <= std.math.maxInt(i32));
            const at = a.pos();
            if (w64) try a.alu_ri64(op, r, @intCast(imm)) else try a.alu_ri32(op, r, @intCast(imm));
            assert(a.pos() >= at + 3);
        }
    };
}

pub const addi32 = AluImm(false, .add).emit;
pub const addi64 = AluImm(true, .add).emit;
pub const subi32 = AluImm(false, .sub).emit;
pub const subi64 = AluImm(true, .sub).emit;

fn Alu2(comptime op: x64.AluOp) type {
    return struct {
        pub fn emit(a: *Asm, dst: Reg, src: Reg) Err!void {
            assert(dst != .rsp);
            assert(src != .rsp);
            const at = a.pos();
            try a.alu_rr32(op, dst, src);
            assert(a.pos() >= at + 2);
        }
    };
}

pub const add32 = Alu2(.add).emit;
pub const sub32 = Alu2(.sub).emit;
pub const and32 = Alu2(.and_op).emit;
pub const or32 = Alu2(.or_op).emit;
pub const xor32 = Alu2(.xor_op).emit;

pub fn shli32(a: *Asm, r: Reg, n: u5) Err!void {
    assert(r != .rsp);
    assert(n > 0);
    const at = a.pos();
    try a.shift_ri32(.shl, r, n);
    assert(a.pos() >= at + 3);
}

pub fn shri32(a: *Asm, r: Reg, n: u5) Err!void {
    assert(r != .rsp);
    assert(n > 0);
    const at = a.pos();
    try a.shift_ri32(.shr, r, n);
    assert(a.pos() >= at + 3);
}

pub fn muli32(a: *Asm, r: Reg, n: u32) Err!void {
    assert(r != .rsp);
    assert(n >= 1);
    assert(n < (1 << 20));
    const at = a.pos();
    try a.imul_rri32(r, r, @intCast(n));
    assert(a.pos() >= at + 3);
}

/// `r &= 1`, then `r ^= 1` when `invert`.
pub fn lowbit32(a: *Asm, r: Reg, invert: bool) Err!void {
    assert(r != .rsp);
    const at = a.pos();
    try a.alu_ri32(.and_op, r, 1);
    if (invert) try a.alu_ri32(.xor_op, r, 1);
    assert(a.pos() >= at + 3);
}

/// `r ^= imm`.
pub fn xori32(a: *Asm, r: Reg, imm: u32) Err!void {
    assert(r != .rsp);
    const at = a.pos();
    try a.alu_ri32(.xor_op, r, @bitCast(imm));
    assert(a.pos() >= at + 3);
}

pub fn cmpi32(a: *Asm, r: Reg, imm: u32) Err!void {
    assert(r != .rsp);
    const at = a.pos();
    try a.alu_ri32(.cmp, r, @bitCast(imm));
    assert(a.pos() >= at + 3);
}

pub fn cmpi64(a: *Asm, r: Reg, imm: u32) Err!void {
    assert(r != .rsp);
    assert(imm <= std.math.maxInt(i32));
    const at = a.pos();
    try a.alu_ri64(.cmp, r, @intCast(imm));
    assert(a.pos() >= at + 4);
}

pub fn cmp32(a: *Asm, x: Reg, y: Reg) Err!void {
    assert(x != .rsp);
    assert(y != .rsp);
    const at = a.pos();
    try a.alu_rr32(.cmp, x, y);
    assert(a.pos() >= at + 2);
}

pub fn cmp64(a: *Asm, x: Reg, y: Reg) Err!void {
    assert(x != .rsp);
    assert(y != .rsp);
    const at = a.pos();
    try a.alu_rr64(.cmp, x, y);
    assert(a.pos() >= at + 3);
}

/// Sets Z/S from `r` (`test r, r`).
pub fn test32(a: *Asm, r: Reg) Err!void {
    assert(r != .rsp);
    const at = a.pos();
    try a.test_rr32(r, r);
    assert(a.pos() >= at + 2);
}

pub fn setcc(a: *Asm, c: Cond, dst: Reg) Err!void {
    assert(dst != .rsp);
    const at = a.pos();
    try a.setcc(cc(c), dst);
    try a.movzx_r32_r8(dst, dst);
    assert(a.pos() >= at + 6);
}

pub fn jcc(a: *Asm, c: Cond) Err!Miss {
    const at = a.pos();
    const pos = try a.jcc_rel32(cc(c));
    assert(pos == at + 2);
    assert(a.pos() == at + 6);
    return .{ .pos = pos };
}

fn TestMiss(comptime is64: bool, comptime c: Cond) type {
    return struct {
        pub fn emit(a: *Asm, r: Reg) Err!Miss {
            assert(r != .rsp);
            if (is64) try a.test_rr64(r, r) else try a.test_rr32(r, r);
            const m = try jcc(a, c);
            assert(m.is_cond);
            assert(m.pos > 0);
            return m;
        }
    };
}

pub const jz32 = TestMiss(false, .eq).emit;
pub const jnz32 = TestMiss(false, .ne).emit;
pub const jz64 = TestMiss(true, .eq).emit;
pub const jnz64 = TestMiss(true, .ne).emit;

/// Branch when the sign bit of `r` is set.
pub fn jneg32(a: *Asm, r: Reg) Err!Miss {
    assert(r != .rsp);
    try a.test_rr32(r, r);
    const m = try jcc(a, .mi);
    assert(m.is_cond);
    assert(m.pos > 0);
    return m;
}

/// Branch when `r` is the all-ones `none` ValueId.
pub fn jnone32(a: *Asm, r: Reg) Err!Miss {
    assert(r != .rsp);
    try a.alu_ri32(.cmp, r, -1);
    const m = try jcc(a, .eq);
    assert(m.is_cond);
    assert(m.pos > 0);
    return m;
}

/// Branch when the `u32` at `[base + off]` is non-zero.
pub fn jnz_mem32(a: *Asm, base: Reg, off: i32) Err!Miss {
    assert(base != .rsp);
    try a.alu_mi32(.cmp, base, off, 0);
    const m = try jcc(a, .ne);
    assert(m.is_cond);
    assert(m.pos > 0);
    return m;
}

/// Unconditional forward branch; `is_cond` is exact (`false`).
pub fn jmp(a: *Asm) Err!Miss {
    const at = a.pos();
    const pos = try a.jmp_rel32();
    assert(pos == at + 1);
    assert(a.pos() == at + 5);
    return .{ .pos = pos, .is_cond = false };
}

pub fn patch(a: *Asm, m: Miss, target: u32) void {
    assert(@as(usize, m.pos) + 4 <= a.buf.items.len);
    assert(target <= a.pos());
    a.patch_rel32(m.pos, target);
}

pub fn bind(a: *Asm, m: Miss) void {
    assert(@as(usize, m.pos) + 4 <= a.buf.items.len);
    patch(a, m, a.pos());
}

pub fn jmp_to(a: *Asm, target: u32) Err!void {
    assert(target <= a.pos());
    const at = a.pos();
    a.patch_rel32(try a.jmp_rel32(), target);
    assert(a.pos() == at + 5);
}

pub fn jcc_to(a: *Asm, c: Cond, target: u32) Err!void {
    assert(target <= a.pos());
    const at = a.pos();
    a.patch_rel32(try a.jcc_rel32(cc(c)), target);
    assert(a.pos() == at + 6);
}

/// `test r, r; jnz target`.
pub fn jnz32_to(a: *Asm, r: Reg, target: u32) Err!void {
    assert(r != .rsp);
    assert(target <= a.pos());
    try a.test_rr32(r, r);
    try jcc_to(a, .ne, target);
}

/// Absolute call; clobbers `r11` (TOS1).
pub fn call_abs(a: *Asm, addr: usize) Err!void {
    assert(addr != 0);
    const at = a.pos();
    try a.call_abs(addr);
    assert(a.pos() >= at + 8);
}

pub fn call_to(a: *Asm, target: u32) Err!void {
    assert(target <= a.pos());
    const at = a.pos();
    a.patch_rel32(try a.call_rel32(), target);
    assert(a.pos() == at + 5);
}

pub fn ret(a: *Asm) Err!void {
    const at = a.pos();
    try a.ret();
    assert(a.pos() == at + 1);
}

/// Pops two 32-bit stack slots and pushes `src` (`mov [sp-8], src; sub sp, 4`).
pub fn replace2(a: *Asm, src: Reg) Err!void {
    assert(src != R.sp);
    assert(src != .rsp);
    const at = a.pos();
    try st32(a, src, R.sp, -8);
    try subi64(a, R.sp, 4);
    assert(a.pos() > at);
}

/// Indirect jump (`jmp r`).
pub fn jmp_reg(a: *Asm, r: Reg) Err!void {
    assert(r != .rsp);
    const at = a.pos();
    try a.jmp_r(r);
    assert(a.pos() > at);
}

/// `dst = src + disp` (32-bit `lea`, flags preserved).
pub fn lea32(a: *Asm, dst: Reg, src: Reg, disp: i32) Err!void {
    assert(dst != .rsp);
    assert(src != .rsp);
    const at = a.pos();
    try a.lea32(dst, src, disp);
    assert(a.pos() > at);
}

/// `dst = base + disp` (64-bit `lea`, flags preserved).
pub fn lea64(a: *Asm, dst: Reg, base: Reg, disp: u32) Err!void {
    assert(dst != .rsp);
    assert(disp <= std.math.maxInt(i32));
    const at = a.pos();
    try a.lea64(dst, base, @intCast(disp));
    assert(a.pos() > at);
}

/// `dst = base + (idx << shift)`; shifts above 3 go through `dst` (`dst != base`, clobbers flags).
pub fn lea_idx64(a: *Asm, dst: Reg, base: Reg, idx: Reg, shift: u6) Err!void {
    assert(dst != .rsp);
    assert((shift <= 3 or dst != base));
    assert(idx != .rsp);
    assert(shift <= 4);
    const at = a.pos();
    if (shift <= 3) {
        try a.lea64_sib(dst, base, idx, @intCast(shift), 0);
    } else {
        try a.mov_rr32(dst, idx);
        try a.shift_ri64(.shl, dst, @intCast(shift));
        try a.lea64_sib(dst, base, dst, 0, 0);
    }
    assert(a.pos() > at);
}

/// `dst = pent + idx * 24` (`@sizeOf(value.Entry)`).
pub fn entry_addr(a: *Asm, dst: Reg, idx: Reg) Err!void {
    assert(dst != idx);
    assert(dst != R.pent);
    assert(dst != .rsp);
    assert(idx != .rsp);
    const at = a.pos();
    try a.lea64_sib(dst, idx, idx, 1, 0);
    try a.lea64_sib(dst, R.pent, dst, 3, 0);
    assert(a.pos() > at);
}

/// `[base + disp] = imm` (32-bit); `t` is unused (immediate stores exist on x64).
pub fn st32_imm(a: *Asm, base: Reg, disp: i32, imm: u32, t: Reg) Err!void {
    assert(base != .rsp);
    assert(t != base);
    const at = a.pos();
    try a.mov_mi32(base, disp, imm);
    assert(a.pos() > at);
}

/// `[base + idx * 4] = src` (32-bit).
pub fn st32_idx(a: *Asm, src: Reg, base: Reg, idx: Reg) Err!void {
    assert(base != .rsp);
    assert(idx != .rsp);
    const at = a.pos();
    try a.mov_mr32_sib(base, idx, 2, 0, src);
    assert(a.pos() > at);
}

/// `byte [base + idx] = imm`; `t` is unused.
pub fn st8_idx_imm(a: *Asm, base: Reg, idx: Reg, imm: u8, t: Reg) Err!void {
    assert(base != .rsp);
    assert(idx != .rsp);
    assert(t != base);
    const at = a.pos();
    try a.mov_mi8_sib(base, idx, 0, 0, imm);
    assert(a.pos() > at);
}

/// Branch to `target` when `r` is zero (`test r, r; je`).
pub fn jz64_to(a: *Asm, r: Reg, target: u32) Err!void {
    assert(r != .rsp);
    assert(target <= a.pos());
    const at = a.pos();
    try a.test_rr64(r, r);
    try jcc_to(a, .eq, target);
    assert(a.pos() == at + 9);
}

/// Branch to `target` when the `u32` at `[base + off]` is zero.
pub fn jz_mem32_to(a: *Asm, base: Reg, off: i32, target: u32) Err!void {
    assert(base != .rsp);
    assert(target <= a.pos());
    const at = a.pos();
    try a.alu_mi32(.cmp, base, off, 0);
    try jcc_to(a, .eq, target);
    assert(a.pos() > at + 6);
}

/// Compares `r` with the `u64` at `[base + off]`.
pub fn cmp_mem64(a: *Asm, r: Reg, base: Reg, off: i32) Err!void {
    assert(r != .rsp);
    assert(base != .rsp);
    const at = a.pos();
    try a.alu_rm64(.cmp, r, base, off);
    assert(a.pos() > at);
}

/// Branches on `c` (`eq`/`ne`) after testing `[base + off] & mask`; `t0` holds the mask.
pub fn jtest_mem64(
    a: *Asm,
    c: Cond,
    base: Reg,
    off: i32,
    mask: u64,
    t0: Reg,
    t1: Reg,
) Err!Miss {
    assert(c == .eq or c == .ne);
    assert(t0 != base);
    assert(t1 != base);
    try movi64(a, t0, mask);
    try a.test_mr64(base, off, t0);
    return jcc(a, c);
}

/// `[base + off] |= src`; `t` is unused (`or [mem], reg`).
pub fn or_mem64(a: *Asm, base: Reg, off: i32, src: Reg, t: Reg) Err!void {
    assert(base != .rsp);
    assert(t != src);
    const at = a.pos();
    try a.alu_mr64(.or_op, base, off, src);
    assert(a.pos() > at);
}

pub fn mul32(a: *Asm, dst: Reg, src: Reg) Err!void {
    assert(dst != .rsp);
    assert(src != .rsp);
    const at = a.pos();
    try a.imul_rr32(dst, src);
    assert(a.pos() > at);
}

pub fn add64(a: *Asm, dst: Reg, src: Reg) Err!void {
    assert(dst != .rsp);
    assert(src != .rsp);
    const at = a.pos();
    try a.alu_rr64(.add, dst, src);
    assert(a.pos() > at);
}

pub fn sub64(a: *Asm, dst: Reg, src: Reg) Err!void {
    assert(dst != .rsp);
    assert(src != .rsp);
    const at = a.pos();
    try a.alu_rr64(.sub, dst, src);
    assert(a.pos() > at);
}

pub fn or64(a: *Asm, dst: Reg, src: Reg) Err!void {
    assert(dst != .rsp);
    assert(src != .rsp);
    const at = a.pos();
    try a.alu_rr64(.or_op, dst, src);
    assert(a.pos() > at);
}

/// `dst = @as(u64, @as(u32, src *% imm))` (32-bit `imul` zero-extended; for bounded small indices).
pub fn mul_idx64(a: *Asm, dst: Reg, src: Reg, imm: u32) Err!void {
    assert(dst != .rsp);
    assert(src != .rsp);
    assert(imm > 0);
    assert(imm <= std.math.maxInt(i32));
    const at = a.pos();
    try a.imul_rri32(dst, src, @intCast(imm));
    assert(a.pos() >= at + 3);
}

/// `if (cond) dst = src` (32-bit `cmovcc`).
pub fn cmovcc32(a: *Asm, c: Cond, dst: Reg, src: Reg) Err!void {
    assert(dst != .rsp);
    assert(src != .rsp);
    const at = a.pos();
    try a.cmovcc32(cc(c), dst, src);
    assert(a.pos() > at);
}

pub fn ld8_idx(a: *Asm, dst: Reg, base: Reg, idx: Reg) Err!void {
    assert(dst != .rsp);
    assert(base != .rsp);
    assert(idx != .rsp);
    const at = a.pos();
    try a.mov_rm8_zx_sib(dst, base, idx, 0, 0);
    assert(a.pos() > at);
}

pub fn ld16_idx(a: *Asm, dst: Reg, base: Reg, idx: Reg) Err!void {
    assert(dst != .rsp);
    assert(base != .rsp);
    assert(idx != .rsp);
    const at = a.pos();
    try a.mov_rm16_zx_sib(dst, base, idx, 1, 0);
    assert(a.pos() > at);
}

/// Compares `r` with `u32 [base + idx * 4]`.
pub fn cmp_mem32_idx(a: *Asm, r: Reg, base: Reg, idx: Reg) Err!void {
    assert(r != .rsp);
    assert(base != .rsp);
    assert(idx != .rsp);
    const at = a.pos();
    try a.alu_rm32_sib(.cmp, r, base, idx, 2, 0);
    assert(a.pos() > at);
}

/// Compares `r` with `u32 [base + off]`.
pub fn cmp_mem32(a: *Asm, r: Reg, base: Reg, off: i32) Err!void {
    assert(r != .rsp);
    assert(base != .rsp);
    const at = a.pos();
    try a.alu_rm32(.cmp, r, base, off);
    assert(a.pos() > at);
}

pub fn sext32_to_64(a: *Asm, dst: Reg, src: Reg) Err!void {
    assert(dst != .rsp);
    assert(src != .rsp);
    const at = a.pos();
    try a.movsx_r64_r32(dst, src);
    assert(a.pos() > at);
}

pub fn shli64(a: *Asm, r: Reg, n: u6) Err!void {
    assert(r != .rsp);
    assert(n > 0);
    const at = a.pos();
    try a.shift_ri64(.shl, r, n);
    assert(a.pos() > at);
}

/// Count trailing zeros of non-zero 32-bit `src` (`bsf`).
pub fn ctz32(a: *Asm, dst: Reg, src: Reg) Err!void {
    assert(dst != .rsp);
    assert(src != .rsp);
    const at = a.pos();
    try a.bsf32(dst, src);
    assert(a.pos() > at);
}

/// `[base + disp] = imm` (8-bit); `t` is unused.
pub fn st8_imm(a: *Asm, base: Reg, disp: i32, imm: u8, t: Reg) Err!void {
    assert(base != .rsp);
    assert(t != base);
    const at = a.pos();
    try a.mov_mi8(base, disp, imm);
    assert(a.pos() > at);
}

/// `[base + disp] = imm` (16-bit); `t` is unused.
pub fn st16_imm(a: *Asm, base: Reg, disp: i32, imm: u16, t: Reg) Err!void {
    assert(base != .rsp);
    assert(t != base);
    const at = a.pos();
    try a.mov_mi16(base, disp, imm);
    assert(a.pos() > at);
}

fn MemBr(comptime is8: bool, comptime c: Cond) type {
    return struct {
        pub fn emit(a: *Asm, base: Reg, off: i32) Err!Miss {
            assert(base != .rsp);
            if (is8) try a.cmp_mi8(base, off, 0) else try a.alu_mi32(.cmp, base, off, 0);
            const m = try jcc(a, c);
            assert(m.is_cond);
            assert(m.pos > 0);
            return m;
        }
    };
}

pub const jz_mem8 = MemBr(true, .eq).emit;
pub const jnz_mem8 = MemBr(true, .ne).emit;
pub const jz_mem32 = MemBr(false, .eq).emit;

fn Alu3(comptime op: x64.AluOp) type {
    return struct {
        pub fn emit(a: *Asm, dst: Reg, x: Reg, y: Reg) Err!void {
            assert(dst != .rsp);
            assert(x != .rsp);
            assert(y != .rsp);
            assert(dst != y or x == y);
            const at = a.pos();
            if (dst != x) try a.mov_rr32(dst, x);
            try a.alu_rr32(op, dst, y);
            assert(a.pos() > at);
        }
    };
}

pub const or3_32 = Alu3(.or_op).emit;
pub const and3_32 = Alu3(.and_op).emit;

/// `dst = src >> n` (logical, 32-bit).
pub fn shri3_32(a: *Asm, dst: Reg, src: Reg, n: u5) Err!void {
    assert(dst != .rsp);
    assert(src != .rsp);
    assert(n > 0);
    const at = a.pos();
    if (dst != src) try a.mov_rr32(dst, src);
    try a.shift_ri32(.shr, dst, n);
    assert(a.pos() > at);
}

/// `r &= imm`.
pub fn andi32(a: *Asm, r: Reg, imm: u32) Err!void {
    assert(r != .rsp);
    const at = a.pos();
    try a.alu_ri32(.and_op, r, @bitCast(imm));
    assert(a.pos() >= at + 3);
}

/// `r <<= cl`; the count must live in `rcx`.
pub fn shl_var32(a: *Asm, r: Reg, cnt: Reg) Err!void {
    assert(cnt == .rcx);
    assert(r != .rcx);
    const at = a.pos();
    try a.shl_cl32(r);
    assert(a.pos() > at);
}

/// `r >>= cl` (logical); the count must live in `rcx`.
pub fn shr_var32(a: *Asm, r: Reg, cnt: Reg) Err!void {
    assert(cnt == .rcx);
    assert(r != .rcx);
    const at = a.pos();
    try a.shr_cl32(r);
    assert(a.pos() > at);
}

/// `dst &= ~mask`; clobbers `mask` (`not` in place).
pub fn andn32(a: *Asm, dst: Reg, mask: Reg) Err!void {
    assert(dst != mask);
    assert(dst != .rsp);
    assert(mask != .rsp);
    const at = a.pos();
    try a.not_r32(mask);
    try a.alu_rr32(.and_op, dst, mask);
    assert(a.pos() > at);
}

/// `dst = x + y - bias` for re-biased small ints (a single `lea`).
pub fn add_rebias32(a: *Asm, dst: Reg, x: Reg, y: Reg, bias: u32) Err!void {
    assert(dst != .rsp);
    assert(bias <= std.math.maxInt(i32));
    assert(x != .rsp);
    assert(y != .rsp);
    const at = a.pos();
    try a.lea32_sib(dst, x, y, 0, -@as(i32, @intCast(bias)));
    assert(a.pos() > at);
}

/// `x = (x == y)` for two booleans (`xor; xor 1`).
pub fn eq_bool32(a: *Asm, x: Reg, y: Reg) Err!void {
    assert(x != .rsp);
    assert(y != .rsp);
    const at = a.pos();
    try a.alu_rr32(.xor_op, x, y);
    try a.alu_ri32(.xor_op, x, 1);
    assert(a.pos() > at);
}

/// Euclidean `a \div b` / `a % b` for signed `R.w0 = eax = a` and positive `R.w1 = ecx = b`.
/// Writes signed result to `R.w0 = eax`; clobbers `rcx, rdx, rsi`.
pub fn div_mod_euclid32(a: *Asm, want_mod: bool) Err!void {
    assert(a.buf.items.len <= a.buf.capacity);
    const at = a.pos();
    // cdq (0x99); idiv ecx (0xF7 0xF9): eax = trunc(a/b), edx = rem(a/b)
    try a.buf.appendSlice(a.gpa, &.{ 0x99, 0xF7, 0xF9 });
    try a.test_rr32(.rdx, .rdx);
    if (want_mod) {
        try a.lea32_sib(.rsi, .rdx, .rcx, 0, 0);
        try a.cmovcc32(.s, .rdx, .rsi);
        try a.mov_rr32(.rax, .rdx);
    } else {
        try a.lea32(.rsi, .rax, -1);
        try a.cmovcc32(.s, .rax, .rsi);
    }
    assert(a.pos() > at + 8);
}

fn bytes_eq(a: *const Asm, want: []const u8) !void {
    try std.testing.expectEqualSlices(u8, want, a.buf.items);
}

test "x64 mac: encodings match today's instruction selection" {
    var m = Asm.init(std.testing.allocator);
    defer m.deinit();
    try movi32(&m, .rax, 5);
    try ld32(&m, .rax, R.sp, -4);
    try st32_post(&m, R.tos[0], R.sp, 4);
    try ld32_pre(&m, R.tos[0], R.sp, 4);
    try replace2(&m, .rax);
    var raw = Asm.init(std.testing.allocator);
    defer raw.deinit();
    try raw.mov_ri32(.rax, 5);
    try raw.mov_rm32(.rax, .r13, -4);
    try raw.mov_mr32(.r13, 0, .r10);
    try raw.alu_ri64(.add, .r13, 4);
    try raw.alu_ri64(.sub, .r13, 4);
    try raw.mov_rm32(.r10, .r13, 0);
    try raw.mov_mr32(.r13, -8, .rax);
    try raw.alu_ri64(.sub, .r13, 4);
    try bytes_eq(&m, raw.buf.items);
    try std.testing.expectEqualSlices(u8, &.{ 0xB8, 5, 0, 0, 0 }, m.buf.items[0..5]);
}

test "x64 mac: Miss.is_cond is exact, patches and macros hit the right bytes" {
    var m = Asm.init(std.testing.allocator);
    defer m.deinit();
    const j = try jmp(&m);
    const c = try jcc(&m, .lo);
    try std.testing.expect(!j.is_cond and c.is_cond);
    try ret(&m);
    bind(&m, j);
    bind(&m, c);
    try bytes_eq(&m, &.{ 0xE9, 7, 0, 0, 0, 0x0F, 0x82, 1, 0, 0, 0, 0xC3 });
    var d = Asm.init(std.testing.allocator);
    defer d.deinit();
    try mov64(&d, .rax, .rax);
    try std.testing.expectEqual(@as(u32, 0), d.pos());
    try test32(&d, .rax);
    try std.testing.expectEqual(@as(u32, 2), d.pos());
}

test "x64 mac: entry address and re-biased add select lea forms" {
    var m = Asm.init(std.testing.allocator);
    defer m.deinit();
    var raw = Asm.init(std.testing.allocator);
    defer raw.deinit();
    try entry_addr(&m, .r8, .rax);
    try add_rebias32(&m, .rax, .rax, .rcx, 1033);
    try raw.lea64_sib(.r8, .rax, .rax, 1, 0);
    try raw.lea64_sib(.r8, R.pent, .r8, 3, 0);
    try raw.lea32_sib(.rax, .rax, .rcx, 0, -1033);
    try bytes_eq(&m, raw.buf.items);
}

test "x64 mac: div_mod_euclid32 emits cdq, idiv ecx and branchless floor/mod adjust" {
    var d = Asm.init(std.testing.allocator);
    defer d.deinit();
    try div_mod_euclid32(&d, false);
    var r = Asm.init(std.testing.allocator);
    defer r.deinit();
    try div_mod_euclid32(&r, true);
    try std.testing.expectEqualSlices(u8, &.{ 0x99, 0xF7, 0xF9 }, d.buf.items[0..3]);
    try std.testing.expectEqualSlices(u8, &.{ 0x99, 0xF7, 0xF9 }, r.buf.items[0..3]);
    try std.testing.expectEqual(@as(usize, 11), d.buf.items.len);
    try std.testing.expectEqual(@as(usize, 13), r.buf.items.len);
}
