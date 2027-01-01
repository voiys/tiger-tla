//! x86_64 macro namespace over `x64_asm.Asm` for the shared `gpu_jit_lower_*` modules.
//! Preserves exact SysV AMD64 ABI, `popcnt`/SWAR, `lea rip`, and register allocations.
//! Out-of-range immediates fall back through `rcx`, so callers must not pass `rcx` as target.

const std = @import("std");
const assert = std.debug.assert;
const arch = @import("gpu_jit_arch.zig");
const common = @import("gpu_jit_common.zig");
const ir = @import("bitpack_ir.zig");
const mc = @import("gpu_jit_mac_common.zig");
const x64 = @import("x64_asm.zig");

pub const mul_idx64 = @import("jit_mac_x64.zig").mul_idx64;
pub const Asm = x64.Asm;
pub const Reg = x64.Reg;
pub const Cc = x64.Cc;
pub const Cond = arch.Cond;
pub const LogicOp = arch.LogicOp;
pub const Error = common.Error;
pub const Patch = u32;
pub const Cb = enum { z, nz };

pub const R = struct {
    pub const ctx: Reg = .rbx;
    pub const cur: Reg = .r12;
    pub const nx: Reg = .r13;
    pub const val: Reg = .r13;
    pub const out_ok: Reg = .r14;
    pub const tos = [2]Reg{ .r10, .r11 };
    pub const arg = [6]Reg{ .rdi, .rsi, .rdx, .rcx, .r8, .r9 };
    pub const acc: Reg = .rax;
    pub const t1: Reg = .rcx;
    pub const t2: Reg = .rdx;
    pub const t3: Reg = .rsi;
    pub const t4: Reg = .rdi;
    pub const t5: Reg = .r8;
    pub const t6: Reg = .r9;
    pub const pacc: Reg = .r8;
    pub const rel_rhs: Reg = .r9;
    pub const tbl_ptr: Reg = .r10;
    pub const mult_tmp: Reg = .r8;
    pub const wval: Reg = .rsi;
    pub const state_arg: Reg = .rsi;
    pub const out_ok_arg: Reg = .rcx;
    pub const out_ok_leaf: Reg = .r11;
    pub const maps_arg: Reg = .rdx;
    pub const sym_len: Reg = .r8;
    pub const sym_val: Reg = .rax;
    pub const sym_tmp: Reg = .rcx;
    pub const sp: Reg = .rsp;
};

pub const caps = struct {
    pub const is_a64 = false;
    pub const has_loops = false;
    pub const use_far_patches = false;
    pub const inline_divmod = true;
    pub const int_in_range_unsigned = true;
    pub const set_rem_oob_nop = false;
    pub const zero_action_on_empty_tail = true;
    pub const action_id_24bit = false;
    pub const linear_cap: usize = 16;
    pub const linear_below: usize = 4;
};

pub fn cc(c: Cond) Cc {
    return switch (c) {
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
}

fn AluRR(comptime op: x64.AluOp, comptime is32: bool) type {
    return struct {
        pub fn emit(a: *Asm, d: Reg, l: Reg, r: Reg) Error!void {
            assert(d == l);
            assert(r != .rsp);
            const at = a.pos();
            if (is32) try a.alu_rr32(op, d, r) else try a.alu_rr64(op, d, r);
            assert(a.pos() > at);
        }
    };
}

fn AluRI(comptime op: x64.AluOp, comptime is32: bool) type {
    return struct {
        pub fn emit(a: *Asm, d: Reg, s: Reg, imm: i32) Error!void {
            assert(d == s);
            assert(d != .rsp);
            const at = a.pos();
            if (is32) try a.alu_ri32(op, d, imm) else try a.alu_ri64(op, d, imm);
            assert(a.pos() > at);
        }
    };
}

fn ShiftI(comptime op: x64.ShiftOp) type {
    return struct {
        pub fn emit(a: *Asm, d: Reg, s: Reg, sh: u6) Error!void {
            assert(d == s);
            assert(d != .rsp);
            if (sh == 0) return;
            const at = a.pos();
            try a.shift_ri64(op, d, sh);
            assert(a.pos() > at);
        }
    };
}

fn ShiftR(comptime is_shl: bool) type {
    return struct {
        pub fn emit(a: *Asm, d: Reg, s: Reg, sh: Reg) Error!void {
            assert(d != .rcx);
            assert(s != .rcx);
            const at = a.pos();
            try a.mov_rr64(.rcx, sh);
            if (d != s) try a.mov_rr64(d, s);
            if (is_shl) try a.shl_cl64(d) else try a.shr_cl64(d);
            assert(a.pos() > at);
        }
    };
}

fn Ld(comptime is32: bool) type {
    return struct {
        pub fn emit(a: *Asm, dst: Reg, base: Reg, disp: i32) Error!void {
            assert(dst != .rsp);
            assert(disp >= 0);
            const at = a.pos();
            if (is32) try a.mov_rm32(dst, base, disp) else try a.mov_rm64(dst, base, disp);
            assert(a.pos() > at);
        }
    };
}

fn St(comptime is32: bool) type {
    return struct {
        pub fn emit(a: *Asm, base: Reg, disp: i32, src: Reg) Error!void {
            assert(src != .rsp);
            assert(disp >= 0);
            const at = a.pos();
            if (is32) try a.mov_mr32(base, disp, src) else try a.mov_mr64(base, disp, src);
            assert(a.pos() > at);
        }
    };
}

fn CmpRR(comptime is32: bool) type {
    return struct {
        pub fn emit(a: *Asm, l: Reg, r: Reg) Error!void {
            assert(l != .rsp);
            assert(r != .rsp);
            const at = a.pos();
            if (is32) try a.alu_rr32(.cmp, l, r) else try a.alu_rr64(.cmp, l, r);
            assert(a.pos() > at);
        }
    };
}

fn TestRR(comptime is32: bool) type {
    return struct {
        pub fn emit(a: *Asm, r: Reg) Error!void {
            assert(r != .rsp);
            const at = a.pos();
            if (is32) try a.test_rr32(r, r) else try a.test_rr64(r, r);
            assert(a.pos() > at);
        }
    };
}

pub const add64 = AluRR(.add, false).emit;
pub const sub64 = AluRR(.sub, false).emit;
pub const and64 = AluRR(.and_op, false).emit;
pub const or64 = AluRR(.or_op, false).emit;
pub const xor64 = AluRR(.xor_op, false).emit;
pub const xor32 = AluRR(.xor_op, true).emit;
pub const addi64 = AluRI(.add, false).emit;
pub const subi64 = AluRI(.sub, false).emit;
pub const addi32 = AluRI(.add, true).emit;
pub const shl_i64 = ShiftI(.shl).emit;
pub const shr_i64 = ShiftI(.shr).emit;
pub const shl_r64 = ShiftR(true).emit;
pub const shr_r64 = ShiftR(false).emit;
pub const ld32 = Ld(true).emit;
pub const ld64 = Ld(false).emit;
pub const st32 = St(true).emit;
pub const st64 = St(false).emit;
pub const cmp64 = CmpRR(false).emit;
pub const cmp32 = CmpRR(true).emit;
pub const test64 = TestRR(false).emit;
pub const test32 = TestRR(true).emit;

/// Emits `lea dst, [rip + disp32]` and returns the patch position for `patch_rel32`.
pub fn lea_rip(a: *Asm, dst: Reg) Error!u32 {
    assert(dst != .rsp);
    const before = a.pos();
    const rex: u8 = 0x48 | (@as(u8, dst.hi()) << 2);
    const modrm: u8 = (@as(u8, dst.lo()) << 3) | 5;
    try a.buf.appendSlice(a.gpa, &.{ rex, 0x8D, modrm, 0, 0, 0, 0 });
    assert(a.pos() == before + 7);
    return before + 3;
}

/// Emits `cqo` (`48 99`): sign-extends `rax` into `rdx:rax`.
pub fn cqo(a: *Asm) Error!void {
    const before = a.pos();
    try a.buf.appendSlice(a.gpa, &.{ 0x48, 0x99 });
    assert(a.pos() == before + 2);
}

/// Emits 64-bit signed `idiv reg` (`REX.W F7 /7`): `rax = rdx:rax / reg`, `rdx = remainder`.
pub fn idiv64(a: *Asm, reg: Reg) Error!void {
    assert(reg != .rsp);
    const before = a.pos();
    const rex: u8 = 0x48 | @as(u8, reg.hi());
    const modrm: u8 = 0xF8 | @as(u8, reg.lo());
    try a.buf.appendSlice(a.gpa, &.{ rex, 0xF7, modrm });
    assert(a.pos() == before + 3);
}

/// Emits native 64-bit `popcnt dst, src` (`F3 REX.W 0F B8 /r`).
pub fn popcnt64_hw(a: *Asm, dst: Reg, src: Reg) Error!void {
    assert(dst != .rsp);
    assert(src != .rsp);
    const before = a.pos();
    const rex: u8 = 0x48 | (@as(u8, dst.hi()) << 2) | @as(u8, src.hi());
    const modrm: u8 = 0xC0 | (@as(u8, dst.lo()) << 3) | @as(u8, src.lo());
    try a.buf.appendSlice(a.gpa, &.{ 0xF3, rex, 0x0F, 0xB8, modrm });
    assert(a.pos() == before + 5);
}

/// Branchless baseline-x86_64 SWAR 64-bit popcount on `rax` (clobbers `rcx`, `rdx`).
pub fn popcnt64_swar(a: *Asm) Error!void {
    const before = a.pos();
    assert(before <= std.math.maxInt(u32) - 128);
    try a.mov_rr64(.rcx, .rax);
    try a.shift_ri64(.shr, .rcx, 1);
    try a.mov_ri64(.rdx, 0x5555_5555_5555_5555);
    try a.alu_rr64(.and_op, .rcx, .rdx);
    try a.alu_rr64(.sub, .rax, .rcx);
    try a.mov_ri64(.rdx, 0x3333_3333_3333_3333);
    try a.mov_rr64(.rcx, .rax);
    try a.shift_ri64(.shr, .rcx, 2);
    try a.alu_rr64(.and_op, .rax, .rdx);
    try a.alu_rr64(.and_op, .rcx, .rdx);
    try a.alu_rr64(.add, .rax, .rcx);
    try a.mov_rr64(.rcx, .rax);
    try a.shift_ri64(.shr, .rcx, 4);
    try a.alu_rr64(.add, .rax, .rcx);
    try a.mov_ri64(.rdx, 0x0f0f_0f0f_0f0f_0f0f);
    try a.alu_rr64(.and_op, .rax, .rdx);
    try a.mov_ri64(.rdx, 0x0101_0101_0101_0101);
    try a.imul_rr64(.rax, .rdx);
    try a.shift_ri64(.shr, .rax, 56);
    assert(a.pos() > before);
}

pub fn mov64(a: *Asm, dst: Reg, src: Reg) Error!void {
    assert(dst != .rsp);
    assert(src != .rsp);
    if (dst == src) return;
    const at = a.pos();
    try a.mov_rr64(dst, src);
    assert(a.pos() > at);
}

pub fn movi32(a: *Asm, dst: Reg, v: u32) Error!void {
    assert(dst != .rsp);
    const at = a.pos();
    if (v == 0) try a.alu_rr32(.xor_op, dst, dst) else try a.mov_ri32(dst, v);
    assert(a.pos() > at);
}

pub fn movi64(a: *Asm, dst: Reg, v: u64) Error!void {
    assert(dst != .rsp);
    const at = a.pos();
    if (v == 0) try a.alu_rr32(.xor_op, dst, dst) else try a.mov_ri64(dst, v);
    assert(a.pos() > at);
}

pub fn set_bool(a: *Asm, dst: Reg, v: bool) Error!void {
    assert(dst != .rsp);
    const at = a.pos();
    if (v) try a.mov_ri32(dst, 1) else try a.alu_rr32(.xor_op, dst, dst);
    assert(a.pos() > at);
}

pub fn lea64(a: *Asm, dst: Reg, base: Reg, disp: i32) Error!void {
    assert(dst != .rsp);
    const at = a.pos();
    try a.lea64(dst, base, disp);
    assert(a.pos() > at);
}

pub fn ld64_idx_lsl3(a: *Asm, dst: Reg, base: Reg, idx: Reg) Error!void {
    assert(dst != .rsp);
    assert(base != .rsp);
    const at = a.pos();
    try a.mov_rm64_sib(dst, base, idx, 3, 0);
    assert(a.pos() > at);
}

pub fn ld16_idx_lsl1(a: *Asm, dst: Reg, base: Reg, idx: Reg) Error!void {
    assert(dst != .rsp);
    assert(base != .rsp);
    const at = a.pos();
    try a.mov_rm16_zx_sib(dst, base, idx, 1, 0);
    assert(a.pos() > at);
}

fn alu_u64_imm(a: *Asm, op: x64.AluOp, reg: Reg, v: u64) Error!void {
    assert(reg != .rcx);
    assert(reg != .rsp);
    const at = a.pos();
    const sv: i64 = @bitCast(v);
    if (std.math.cast(i32, sv)) |imm| {
        try a.alu_ri64(op, reg, imm);
    } else {
        try a.mov_ri64(.rcx, v);
        try a.alu_rr64(op, reg, .rcx);
    }
    assert(a.pos() > at);
}

pub fn add_i64_imm(a: *Asm, dst: Reg, src: Reg, delta: i64) Error!void {
    assert(dst != .rcx);
    assert(src != .rcx);
    assert(dst == src);
    if (delta == 0) return;
    const at = a.pos();
    try alu_u64_imm(a, .add, dst, @bitCast(delta));
    assert(a.pos() > at);
}

pub fn sub_imm64(a: *Asm, dst: Reg, src: Reg, v: u64) Error!void {
    assert(dst == src);
    assert(dst != .rcx);
    assert(dst != .rsp);
    if (v == 0) return;
    const at = a.pos();
    try alu_u64_imm(a, .sub, dst, v);
    assert(a.pos() > at);
}

/// Computes `dst &= ~rhs`; clobbers `rhs` in place (`not rhs`).
pub fn bic64(a: *Asm, dst: Reg, lhs: Reg, rhs: Reg) Error!void {
    assert(dst == lhs);
    assert(lhs != rhs);
    const at = a.pos();
    try a.not_r64(rhs);
    try a.alu_rr64(.and_op, dst, rhs);
    assert(a.pos() > at);
}

pub fn and_imm64(a: *Asm, dst: Reg, src: Reg, v: u64) Error!void {
    assert(dst == src);
    assert(dst != .rcx);
    if (v == std.math.maxInt(u64)) return;
    const at = a.pos();
    if (v == 0) try a.alu_rr32(.xor_op, dst, dst) else try alu_u64_imm(a, .and_op, dst, v);
    assert(a.pos() > at);
}

pub fn or_imm64(a: *Asm, dst: Reg, src: Reg, v: u64) Error!void {
    assert(dst == src);
    assert(dst != .rcx);
    if (v == 0) return;
    const at = a.pos();
    try alu_u64_imm(a, .or_op, dst, v);
    assert(a.pos() > at);
}

pub fn bic_imm64(a: *Asm, dst: Reg, src: Reg, v: u64) Error!void {
    assert(dst == src);
    assert(dst != .rcx);
    if (v == 0) return;
    const at = a.pos();
    try alu_u64_imm(a, .and_op, dst, ~v);
    assert(a.pos() > at);
}

pub fn or_mem64_imm(a: *Asm, base: Reg, disp: i32, _: Reg, v: u64) Error!void {
    assert(base != .rcx);
    assert(base != .rsp);
    const at = a.pos();
    try a.mov_ri64(.rcx, v);
    try a.alu_mr64(.or_op, base, disp, .rcx);
    assert(a.pos() > at);
}

pub fn inc_mem32(a: *Asm, base: Reg, disp: i32, _: Reg) Error!void {
    assert(base != .rsp);
    const at = a.pos();
    try a.alu_mi32(.add, base, disp, 1);
    assert(a.pos() > at);
}

pub fn cmp_u64_imm(a: *Asm, reg: Reg, v: u64) Error!void {
    assert(reg != .rcx);
    assert(reg != .rsp);
    const at = a.pos();
    try alu_u64_imm(a, .cmp, reg, v);
    assert(a.pos() > at);
}

pub fn cmp_i32_imm(a: *Asm, reg: Reg, iv: i32) Error!void {
    assert(reg != .rsp);
    const at = a.pos();
    try a.alu_ri32(.cmp, reg, iv);
    assert(a.pos() > at);
}

pub fn setcc32(a: *Asm, dst: Reg, c: Cond) Error!void {
    assert(dst != .rsp);
    const at = a.pos();
    try a.setcc(cc(c), dst);
    try a.movzx_r32_r8(dst, dst);
    assert(a.pos() > at);
}

pub fn cmov64(a: *Asm, dst: Reg, src_t: Reg, src_f: Reg, c: Cond) Error!void {
    assert(dst == src_f);
    assert(src_t != .rsp);
    const at = a.pos();
    try a.cmovcc64(cc(c), dst, src_t);
    assert(a.pos() > at);
}

pub fn jump_fwd(a: *Asm, c: ?Cond) Error!u32 {
    const at = a.pos();
    const p = if (c) |cond| try a.jcc_rel32(cc(cond)) else try a.jmp_rel32();
    assert(p > at);
    assert(p + 4 == a.pos());
    return p;
}

pub fn jcc_fwd(a: *Asm, c: Cond) Error!u32 {
    const at = a.pos();
    const p = try a.jcc_rel32(cc(c));
    assert(p == at + 2);
    assert(p + 4 == a.pos());
    return p;
}

pub const jcc_far = jcc_fwd;
pub const patch_cond = patch_fwd;
pub const patch_handle = patch_fwd;

pub fn cb_far(a: *Asm, comptime k: Cb, is64: bool, reg: Reg) Error!u32 {
    assert(reg != .rsp);
    if (is64) try a.test_rr64(reg, reg) else try a.test_rr32(reg, reg);
    const p = try a.jcc_rel32(if (k == .z) .e else .ne);
    assert(p + 4 == a.pos());
    return p;
}

pub const jz_far = mc.CbFar(@This(), .z).emit;
pub const jnz_far = mc.CbFar(@This(), .nz).emit;

pub inline fn patch_jcc(a: *Asm, use_far: bool, c: Cond) Error!Patch {
    assert(!use_far);
    const p = try jcc_fwd(a, c);
    assert(p + 4 == a.pos());
    return p;
}

pub inline fn patch_cb(
    a: *Asm,
    use_far: bool,
    comptime k: Cb,
    is64: bool,
    reg: Reg,
) Error!Patch {
    assert(!use_far);
    assert(reg != .rsp);
    const p = try cb_far(a, k, is64, reg);
    assert(p + 4 == a.pos());
    return p;
}

pub fn patch_fwd(a: *Asm, p: u32, target: u32) void {
    assert(p + 4 <= a.pos());
    assert(target <= a.pos());
    a.patch_rel32(p, target);
}

pub inline fn bail_patch_from_fwd(p: u32) Patch {
    assert(p > 0);
    return p;
}

pub fn call_reg(a: *Asm, r: Reg) Error!void {
    assert(r != .rsp);
    const at = a.pos();
    try a.call_r(r);
    assert(a.pos() > at);
}

pub fn as_bool_jcc(a: *Asm, reg: Reg) Error!void {
    assert(reg != .rsp);
    const at = a.pos();
    try a.alu_ri64(.cmp, reg, 1);
    assert(a.pos() > at);
}

pub fn as_int_jcc(a: *Asm, reg: Reg, tmp: Reg) Error!void {
    assert(reg != tmp);
    const at = a.pos();
    try a.movsx_r64_r32(tmp, reg);
    try a.alu_rr64(.cmp, reg, tmp);
    assert(a.pos() > at);
}

pub fn gf(a: *Asm, base: Reg, off: u16, width: u8, dst: Reg, tmp: Reg) Error!void {
    assert(dst != base);
    assert(tmp != base);
    assert(dst != tmp);
    assert(width <= 64);
    const at = a.pos();
    if (width == 0) {
        try a.alu_rr32(.xor_op, dst, dst);
        return;
    }
    const ln: i32 = @intCast((off >> 6) * 8);
    const sh: u6 = @truncate(off);
    try a.mov_rm64(dst, base, ln);
    if (sh > 0) try a.shift_ri64(.shr, dst, sh);
    if (@as(u32, sh) + width > 64) {
        const rem: u6 = @intCast(64 - @as(u32, sh));
        try a.mov_rm64(tmp, base, ln + 8);
        try a.shift_ri64(.shl, tmp, rem);
        try a.alu_rr64(.or_op, dst, tmp);
    }
    if (width < 64) {
        const m = ir.mask64(width);
        if (m <= 0x7fff_ffff) {
            try a.alu_ri64(.and_op, dst, @intCast(m));
        } else {
            try a.mov_ri64(tmp, m);
            try a.alu_rr64(.and_op, dst, tmp);
        }
    }
    assert(a.pos() > at);
}

pub fn setf_os(a: *Asm, off: u16, width: u8, val: Reg) Error!void {
    assert(width <= 64);
    assert(val != .rcx);
    assert(val != .rdx);
    assert(val != .r8);
    if (width == 0) return;
    const at = a.pos();
    const ln: usize = off >> 6;
    const sh: u6 = @truncate(off);
    const m = ir.mask64(width);
    const lo_m = m << sh;
    const d0: i32 = arch.off_os + @as(i32, @intCast(ln * 8));
    try a.mov_rm64(.r8, R.ctx, d0);
    try alu_u64_imm(a, .and_op, .r8, ~lo_m);
    try a.mov_rr64(.rdx, val);
    if (sh > 0) try a.shift_ri64(.shl, .rdx, sh);
    try alu_u64_imm(a, .and_op, .rdx, lo_m);
    try a.alu_rr64(.or_op, .r8, .rdx);
    try a.mov_mr64(R.ctx, d0, .r8);
    if (@as(u32, sh) + width > 64) {
        const rem: u6 = @intCast(64 - @as(u32, sh));
        const hi_m = m >> rem;
        const d1: i32 = arch.off_os + @as(i32, @intCast((ln + 1) * 8));
        try a.mov_rm64(.r8, R.ctx, d1);
        try alu_u64_imm(a, .and_op, .r8, ~hi_m);
        try a.mov_rr64(.rdx, val);
        try a.shift_ri64(.shr, .rdx, rem);
        try alu_u64_imm(a, .and_op, .rdx, hi_m);
        try a.alu_rr64(.or_op, .r8, .rdx);
        try a.mov_mr64(R.ctx, d1, .r8);
    }
    assert(a.pos() > at);
}

pub fn jtab_dispatch(a: *Asm) Error!u32 {
    const lea_patch = try lea_rip(a, .rcx);
    try a.mov_rm32_sib(.rax, .rcx, .rax, 2, 0);
    try a.alu_rr64(.add, .rax, .rcx);
    try a.jmp_r(.rax);
    a.patch_rel32(lea_patch, a.pos());
    assert(lea_patch < a.pos());
    return lea_patch;
}

const shared = mc.Ops(@This());
pub const mtest_fail = shared.mtest_fail;
pub const write_lane = shared.write_lane;
pub const write_lane_fast = shared.write_lane_fast;

pub fn set_host_out(a: *Asm, slot_disp_val: ?i32) Error!void {
    assert(slot_disp_val == null or slot_disp_val.? >= 0);
    const at = a.pos();
    if (slot_disp_val) |sd| {
        try a.alu_rr32(.xor_op, .r8, .r8);
        try a.alu_rr32(.xor_op, .r9, .r9);
        try a.lea64(.rax, .rsp, sd);
        try a.mov_mr64(.rsp, 0, .rax);
    } else {
        try a.lea64(.r8, R.ctx, arch.off_os);
        try a.lea64(.r9, R.ctx, arch.off_oa);
        try a.alu_rr32(.xor_op, .rax, .rax);
        try a.mov_mr64(.rsp, 0, .rax);
    }
    assert(a.pos() > at);
}

pub const jtab_open = shared.jtab_open;
pub const bit_test_skip = shared.bit_test_skip;
pub const load_val_masked = shared.load_val_masked;
pub const mem_bit_test = shared.mem_bit_test;

pub fn test_bit_skip(a: *Asm, bit_reg: Reg) Error!u32 {
    assert(bit_reg == .rax);
    try a.test_rr32(.rax, .rax);
    const p = try a.jcc_rel32(.e);
    assert(p + 4 == a.pos());
    return p;
}

pub fn cmp_mem_zero(a: *Asm, base: Reg, disp: i32) Error!u32 {
    assert(base != .rsp);
    try a.alu_mi32(.cmp, base, disp, 0);
    const p = try a.jcc_rel32(.ne);
    assert(p + 4 == a.pos());
    return p;
}

/// Zeroes two 64-bit slots; caller must have zeroed `rax` (`R.acc`) first.
pub const clear_out_pair = shared.clear_out_pair;
pub const call_abs = shared.call_abs;
pub const ret = shared.ret;

comptime {
    arch.conform_mac(@This());
}

test "gpu_jit_mac_x64: cqo and idiv64 encodings are byte-exact" {
    const testing = std.testing;
    var a = Asm.init(testing.allocator);
    defer a.deinit();
    try cqo(&a);
    try testing.expectEqualSlices(u8, &.{ 0x48, 0x99 }, a.buf.items);
    a.buf.clearRetainingCapacity();
    try idiv64(&a, .rcx);
    try testing.expectEqualSlices(u8, &.{ 0x48, 0xF7, 0xF9 }, a.buf.items);
    a.buf.clearRetainingCapacity();
    try idiv64(&a, .r8);
    try testing.expectEqualSlices(u8, &.{ 0x49, 0xF7, 0xF8 }, a.buf.items);
}
