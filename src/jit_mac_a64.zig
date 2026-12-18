//! AArch64 macro namespace over `a64_asm.Asm`: 1:1 comptime wrappers the cross-ISA `jit_lower_*`
//! modules call as `C.mac.op(&self.a, ...)`. In-range operands emit exactly the raw assembler
//! instruction; out-of-range immediates fall back through `x17`. No function pointers, no state.
const std = @import("std");
const assert = std.debug.assert;
const a64 = @import("a64_asm.zig");
const arch = @import("jit_arch.zig");

pub const Asm = a64.Asm;
pub const Reg = a64.Reg;
const Err = error{OutOfMemory};
const Miss = arch.Miss;
const Cond = arch.Cond;

/// Register roles shared with the lowering modules (`x18`, the macOS platform register, is unused).
pub const R = struct {
    pub const ctx: Reg = .x19;
    pub const cur: Reg = .x20;
    pub const sp: Reg = .x21;
    pub const loc: Reg = .x22;
    pub const gleaf: Reg = .x23;
    pub const pent: Reg = .x24;
    pub const tos = [2]Reg{ .x14, .x15 };
    pub const arg = [4]Reg{ .x0, .x1, .x2, .x3 };
    pub const ret: Reg = .x0;
};

pub const caps = struct {
    /// a64 macro scratch (`x9`, `x17`) never aliases the TOS cache (`x14`, `x15`).
    pub const scratch_overlaps_tos = false;
    /// `tos_replace_1_imm` materialises the immediate in `w0` first (today's a64 selection).
    pub const replace_imm_via_w0 = true;
};

const tmp: Reg = .x17;
const scratch: Reg = .x9;

pub fn cc(c: Cond) a64.Cc {
    const r: a64.Cc = switch (c) {
        .eq => .eq,
        .ne => .ne,
        .lo => .cc,
        .hs => .cs,
        .hi => .hi,
        .ls => .ls,
        .mi => .mi,
        .pl => .pl,
        .lt => .lt,
        .ge => .ge,
        .gt => .gt,
        .le => .le,
    };
    assert(@backingInt(c) <= @backingInt(Cond.le));
    assert(@backingInt(r) <= 0xD);
    return r;
}

fn mem_fits(disp: i32, comptime size: i32) bool {
    if (disp >= -256 and disp <= 255) return true;
    return disp > 0 and disp <= 4095 * size and @rem(disp, size) == 0;
}

fn far_addr(a: *Asm, base: Reg, disp: i32) Err!void {
    assert(base != .sp_zr and base != tmp);
    assert((a.pos() & 3) == 0);
    try a.mov_ri64(tmp, @bitCast(@as(i64, disp)));
    try a.add_rr64(tmp, base, tmp);
}

fn LdSt(comptime size: i32, comptime is_load: bool, comptime op: anytype) type {
    return struct {
        pub fn emit(a: *Asm, r: Reg, base: Reg, disp: i32) Err!void {
            assert(!is_load or r != .sp_zr);
            assert(is_load or r != tmp);
            if (mem_fits(disp, size)) return op(a, r, base, disp);
            const at = a.pos();
            try far_addr(a, base, disp);
            try op(a, r, tmp, 0);
            assert(a.pos() >= at + 12);
        }
    };
}

pub const ld8 = LdSt(1, true, Asm.ldrb_u).emit;
pub const ld16 = LdSt(2, true, Asm.ldrh_u).emit;
pub const ld32 = LdSt(4, true, Asm.ldr_u32).emit;
pub const ld64 = LdSt(8, true, Asm.ldr_u64).emit;
pub const st16 = LdSt(2, false, Asm.strh_u).emit;
pub const st32 = LdSt(4, false, Asm.str_u32).emit;
pub const st64 = LdSt(8, false, Asm.str_u64).emit;

fn Mov(comptime op: anytype) type {
    return struct {
        pub fn emit(a: *Asm, dst: Reg, src: Reg) Err!void {
            assert(dst != .sp_zr and src != .sp_zr);
            const at = a.pos();
            try op(a, dst, src);
            assert(a.pos() > at or dst == src);
        }
    };
}

pub const mov32 = Mov(Asm.mov_rr32).emit;
pub const mov64 = Mov(Asm.mov_rr64).emit;

fn MovI(comptime T: type, comptime op: anytype) type {
    return struct {
        pub fn emit(a: *Asm, dst: Reg, imm: T) Err!void {
            assert(dst != .sp_zr);
            const at = a.pos();
            try op(a, dst, imm);
            assert(a.pos() > at);
        }
    };
}

pub const movi32 = MovI(u32, Asm.mov_ri32).emit;
pub const movi64 = MovI(u64, Asm.mov_ri64).emit;

pub fn ld32_idx(a: *Asm, dst: Reg, base: Reg, idx: Reg, slot_off: u32) Err!void {
    assert(idx != .sp_zr);
    assert(idx != tmp and dst != .sp_zr);
    assert(base != tmp);
    assert(slot_off == 0 or base != idx);
    assert(slot_off < (1 << 28));
    const at = a.pos();
    if (slot_off != 0) try addi32(a, idx, slot_off);
    try a.ldr_reg32_lsl2(dst, base, idx);
    assert(a.pos() > at);
}

pub fn st32_post(a: *Asm, src: Reg, base: Reg, n: u8) Err!void {
    assert(n > 0);
    assert(src != base);
    const at = a.pos();
    try a.str_u32_post(src, base, @intCast(n));
    assert(a.pos() == at + 4);
}

pub fn ld32_pre(a: *Asm, dst: Reg, base: Reg, n: u8) Err!void {
    assert(n > 0);
    assert(dst != base);
    const at = a.pos();
    const imm: i9 = -@as(i9, @intCast(n));
    try a.ldr_u32_pre(dst, base, imm);
    assert(a.pos() == at + 4);
}

fn AluImm(comptime is64: bool, comptime is_sub: bool) type {
    return struct {
        const ri = if (is64)
            (if (is_sub) Asm.sub_ri64 else Asm.add_ri64)
        else
            (if (is_sub) Asm.sub_ri32 else Asm.add_ri32);
        const rr = if (is64)
            (if (is_sub) Asm.sub_rr64 else Asm.add_rr64)
        else
            (if (is_sub) Asm.sub_rr32 else Asm.add_rr32);

        pub fn emit(a: *Asm, r: Reg, imm: u32) Err!void {
            assert(r != .sp_zr);
            assert(r != tmp);
            const at = a.pos();
            if (imm <= 4095) {
                try ri(a, r, r, imm);
            } else {
                try a.mov_ri32(tmp, imm);
                try rr(a, r, r, tmp);
            }
            assert(a.pos() > at);
        }
    };
}

pub const addi32 = AluImm(false, false).emit;
pub const addi64 = AluImm(true, false).emit;
pub const subi32 = AluImm(false, true).emit;
pub const subi64 = AluImm(true, true).emit;

fn Alu2(comptime op: anytype) type {
    return struct {
        pub fn emit(a: *Asm, dst: Reg, src: Reg) Err!void {
            assert(dst != .sp_zr);
            assert(src != .sp_zr);
            const at = a.pos();
            try op(a, dst, dst, src);
            assert(a.pos() == at + 4);
        }
    };
}

pub const add32 = Alu2(Asm.add_rr32).emit;
pub const sub32 = Alu2(Asm.sub_rr32).emit;
pub const and32 = Alu2(Asm.and_rr32).emit;
pub const or32 = Alu2(Asm.orr_rr32).emit;
pub const xor32 = Alu2(Asm.eor_rr32).emit;

fn ShiftI(comptime op: anytype) type {
    return struct {
        pub fn emit(a: *Asm, r: Reg, n: u5) Err!void {
            assert(r != .sp_zr);
            assert(n > 0);
            const at = a.pos();
            try op(a, r, r, n);
            assert(a.pos() == at + 4);
        }
    };
}

pub const shli32 = ShiftI(Asm.lsl_ri32).emit;
pub const shri32 = ShiftI(Asm.lsr_ri32).emit;

/// `r *= n` (32-bit) through `x9`.
pub fn muli32(a: *Asm, r: Reg, n: u32) Err!void {
    assert(r != scratch);
    assert(r != .sp_zr);
    assert(n >= 1);
    const at = a.pos();
    try a.mov_ri32(scratch, n);
    try a.mul32(r, r, scratch);
    assert(a.pos() > at);
}

/// `r &= 1`, then `r ^= 1` when `invert`; the mask is built once in `x9`.
pub fn lowbit32(a: *Asm, r: Reg, invert: bool) Err!void {
    assert(r != scratch);
    assert(r != .sp_zr);
    const at = a.pos();
    try a.mov_ri32(scratch, 1);
    try a.and_rr32(r, r, scratch);
    if (invert) try a.eor_rr32(r, r, scratch);
    assert(a.pos() >= at + 8);
}

pub fn xori32(a: *Asm, r: Reg, imm: u32) Err!void {
    assert(r != scratch);
    assert(r != .sp_zr);
    const at = a.pos();
    try a.mov_ri32(scratch, imm);
    try a.eor_rr32(r, r, scratch);
    assert(a.pos() >= at + 8);
}

fn CmpImm(comptime is64: bool) type {
    return struct {
        const ri = if (is64) Asm.cmp_ri64 else Asm.cmp_ri32;
        const rr = if (is64) Asm.cmp_rr64 else Asm.cmp_rr32;

        pub fn emit(a: *Asm, r: Reg, imm: u32) Err!void {
            assert(r != .sp_zr and r != tmp);
            const at = a.pos();
            if (imm <= 4095) {
                try ri(a, r, imm);
            } else {
                try a.mov_ri32(tmp, imm);
                try rr(a, r, tmp);
            }
            assert(a.pos() > at);
        }
    };
}

pub const cmpi32 = CmpImm(false).emit;
pub const cmpi64 = CmpImm(true).emit;

fn Cmp2(comptime op: anytype) type {
    return struct {
        pub fn emit(a: *Asm, x: Reg, y: Reg) Err!void {
            assert(x != .sp_zr and y != .sp_zr);
            const at = a.pos();
            try op(a, x, y);
            assert(a.pos() == at + 4);
        }
    };
}

pub const cmp32 = Cmp2(Asm.cmp_rr32).emit;
pub const cmp64 = Cmp2(Asm.cmp_rr64).emit;

pub fn test32(a: *Asm, r: Reg) Err!void {
    assert(r != .sp_zr);
    const at = a.pos();
    try a.cmp_ri32(r, 0);
    assert(a.pos() == at + 4);
}

pub fn setcc(a: *Asm, c: Cond, dst: Reg) Err!void {
    assert(dst != .sp_zr);
    const at = a.pos();
    try a.cset32(dst, cc(c));
    assert(a.pos() == at + 4);
}

pub fn jcc(a: *Asm, c: Cond) Err!Miss {
    const at = a.pos();
    const pos = try a.b_cond_placeholder(cc(c));
    assert(pos == at and a.pos() == at + 4);
    return .{ .pos = pos };
}

fn CbMiss(comptime nonzero: bool, comptime is64: bool) type {
    return struct {
        const place = if (nonzero) Asm.cbnz_placeholder else Asm.cbz_placeholder;

        pub fn emit(a: *Asm, r: Reg) Err!Miss {
            assert(r != .sp_zr);
            const at = a.pos();
            const pos = try place(a, is64, r);
            assert(pos == at and a.pos() == at + 4);
            return .{ .pos = pos };
        }
    };
}

pub const jz32 = CbMiss(false, false).emit;
pub const jnz32 = CbMiss(true, false).emit;
pub const jz64 = CbMiss(false, true).emit;
pub const jnz64 = CbMiss(true, true).emit;

pub fn jneg32(a: *Asm, r: Reg) Err!Miss {
    assert(r != .sp_zr);
    try a.cmp_ri32(r, 0);
    const m = try jcc(a, .mi);
    assert(m.is_cond and m.pos > 0);
    return m;
}

pub fn jnone32(a: *Asm, r: Reg) Err!Miss {
    assert(r != .sp_zr);
    try a.cmn_ri32(r, 1);
    const m = try jcc(a, .eq);
    assert(m.is_cond and m.pos > 0);
    return m;
}

/// Branch when the `u32` at `[base + off]` is non-zero (loads it through `x9`).
pub fn jnz_mem32(a: *Asm, base: Reg, off: i32) Err!Miss {
    assert(base != scratch);
    try ld32(a, scratch, base, off);
    const m = try jnz32(a, scratch);
    assert(m.is_cond and m.pos > 0);
    return m;
}

pub fn jmp(a: *Asm) Err!Miss {
    const at = a.pos();
    const pos = try a.b_placeholder();
    assert(pos == at and a.pos() == at + 4);
    return .{ .pos = pos, .is_cond = false };
}

pub fn patch(a: *Asm, m: Miss, target: u32) void {
    assert((target & 3) == 0 and m.pos < a.pos());
    if (m.is_cond) a.patch_cond_to(m.pos, target) else a.patch_b_to(m.pos, target);
}

pub fn bind(a: *Asm, m: Miss) void {
    assert(m.pos < a.pos());
    patch(a, m, a.pos());
}

pub fn jmp_to(a: *Asm, target: u32) Err!void {
    assert((target & 3) == 0);
    const at = a.pos();
    try a.b_to(target);
    assert(a.pos() == at + 4);
}

fn near_cond(a: *const Asm, target: u32) bool {
    const diff = @as(i64, target) - @as(i64, a.pos());
    return diff > -(1 << 19) and diff < (1 << 19);
}

/// Conditional branch to a known target; an inverted skip over `b` when beyond `b.cond` range.
pub fn jcc_to(a: *Asm, c: Cond, target: u32) Err!void {
    assert((target & 3) == 0);
    if (near_cond(a, target)) return a.b_cond_to(cc(c), target);
    const skip = try a.b_cond_placeholder(cc(c).invert());
    try a.b_to(target);
    a.patch_cond(skip);
    assert(a.pos() > skip);
}

pub fn jnz32_to(a: *Asm, r: Reg, target: u32) Err!void {
    assert((target & 3) == 0 and r != .sp_zr);
    if (near_cond(a, target)) return a.cbnz_to(false, r, target);
    const skip = try a.cbz_placeholder(false, r);
    try a.b_to(target);
    a.patch_cond(skip);
    assert(a.pos() > skip);
}

pub fn call_abs(a: *Asm, addr: usize) Err!void {
    assert(addr != 0);
    const at = a.pos();
    try a.call_abs(addr);
    assert(a.pos() >= at + 8);
}

pub fn call_to(a: *Asm, target: u32) Err!void {
    assert((target & 3) == 0);
    const at = a.pos();
    try a.bl_to(target);
    assert(a.pos() == at + 4);
}

pub fn ret(a: *Asm) Err!void {
    const at = a.pos();
    try a.ret();
    assert(a.pos() == at + 4);
}

/// Pops two 32-bit stack slots and pushes `src` (`sub sp, 4; str src, [sp, -4]`).
pub fn replace2(a: *Asm, src: Reg) Err!void {
    assert(src != R.sp and src != tmp);
    const at = a.pos();
    try subi64(a, R.sp, 4);
    try st32(a, src, R.sp, -4);
    assert(a.pos() == at + 8);
}

fn expect_same(m: *const Asm, raw: *const Asm) !void {
    try std.testing.expectEqualSlices(u8, raw.buf.items, m.buf.items);
}

test "a64 mac: in-range ops are byte-identical to the raw assembler" {
    const gpa = std.testing.allocator;
    var m = Asm.init(gpa);
    defer m.deinit();
    var raw = Asm.init(gpa);
    defer raw.deinit();
    try ld32(&m, .x1, R.sp, -4);
    try raw.ldr_u32(.x1, R.sp, -4);
    try cmpi32(&m, .x0, 7);
    try raw.cmp_ri32(.x0, 7);
    try st32_post(&m, R.tos[0], R.sp, 4);
    try raw.str_u32_post(R.tos[0], R.sp, 4);
    try ld32_pre(&m, R.tos[0], R.sp, 4);
    try raw.ldr_u32_pre(R.tos[0], R.sp, -4);
    try replace2(&m, .x0);
    try raw.sub_ri64(R.sp, R.sp, 4);
    try raw.str_u32(.x0, R.sp, -4);
    try expect_same(&m, &raw);
}

test "a64 mac: out-of-range immediates fall back through x17" {
    const gpa = std.testing.allocator;
    var m = Asm.init(gpa);
    defer m.deinit();
    var raw = Asm.init(gpa);
    defer raw.deinit();
    try ld32(&m, .x1, .x2, 70000);
    try raw.mov_ri64(.x17, 70000);
    try raw.add_rr64(.x17, .x2, .x17);
    try raw.ldr_u32(.x1, .x17, 0);
    try st32(&m, .x1, .x2, -300);
    try raw.mov_ri64(.x17, @bitCast(@as(i64, -300)));
    try raw.add_rr64(.x17, .x2, .x17);
    try raw.str_u32(.x1, .x17, 0);
    try expect_same(&m, &raw);
}
