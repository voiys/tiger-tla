//! AArch64 macro namespace over `a64_asm.Asm` for the shared `gpu_jit_lower_*` modules.
//! Out-of-range immediates fall back through `x17`, never aliasing `x0..x16` or `x19..x22`.

const std = @import("std");
const assert = std.debug.assert;
const a64 = @import("a64_asm.zig");
const a64_imm = @import("gpu_jit_a64_imm.zig");
const arch = @import("gpu_jit_arch.zig");
const common = @import("gpu_jit_common.zig");
const gpu_ir = @import("gpu_ir.zig");
const mc = @import("gpu_jit_mac_common.zig");

pub const mul_idx64 = @import("jit_mac_a64.zig").mul_idx64;
pub const Asm = a64.Asm;
pub const Reg = a64.Reg;
pub const Cc = a64.Cc;
pub const Cond = arch.Cond;
pub const LogicOp = arch.LogicOp;
pub const Error = common.Error;
pub const Patch = struct { pos: u32, is_cond: bool };
pub const Cb = enum { z, nz };

/// Register roles for `gpu_jit_lower_*` (`x18`, the macOS platform register, is never used).
pub const R = struct {
    pub const ctx: Reg = .x19;
    pub const cur: Reg = .x20;
    pub const nx: Reg = .x21;
    pub const val: Reg = .x21;
    pub const out_ok: Reg = .x22;
    pub const os_regs = [4]Reg{ .x21, .x22, .x23, .x24 };
    pub const cur_regs = [4]Reg{ .x23, .x24, .x25, .x26 };
    pub const tos = [2]Reg{ .x14, .x15 };
    pub const arg = [7]Reg{ .x0, .x1, .x2, .x3, .x4, .x5, .x6 };
    pub const acc: Reg = .x0;
    pub const t1: Reg = .x1;
    pub const t2: Reg = .x2;
    pub const t3: Reg = .x3;
    pub const t4: Reg = .x4;
    pub const t5: Reg = .x5;
    pub const t6: Reg = .x6;
    pub const pacc: Reg = .x8;
    pub const rel_rhs: Reg = .x9;
    pub const tbl_ptr: Reg = .x4;
    pub const mult_tmp: Reg = .x3;
    pub const wval: Reg = .x1;
    pub const state_arg: Reg = .x1;
    pub const out_ok_arg: Reg = .x3;
    pub const out_ok_leaf: Reg = .x13;
    pub const maps_arg: Reg = .x2;
    pub const sym_len: Reg = .x0;
    pub const sym_val: Reg = .x15;
    pub const sym_tmp: Reg = .x16;
    pub const sp: Reg = a64.sp;
    pub const zr: Reg = a64.xzr;
};

pub const caps = struct {
    pub const is_a64 = true;
    pub const has_loops = true;
    pub const use_far_patches = true;
    pub const inline_divmod = true;
    pub const int_in_range_unsigned = true;
    pub const set_rem_oob_nop = true;
    pub const zero_action_on_empty_tail = false;
    pub const action_id_24bit = true;
    pub const linear_cap: usize = 4;
    pub const linear_below: usize = 4;
};

pub const sym_fixed_regs = struct {
    pub const active: usize = 0;
    pub const state_in_regs = true;
    pub const state = [4]Reg{ .x3, .x4, .x5, .x6 };
    pub const best = [4]Reg{ .x7, .x8, .x9, .x10 };
    pub const cand = [4]Reg{ .x11, .x12, .x13, .x14 };
};

pub fn cc(c: Cond) Cc {
    return switch (c) {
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
}

fn Rrr(comptime op: anytype) type {
    return struct {
        pub fn emit(a: *Asm, d: Reg, l: Reg, r: Reg) Error!void {
            assert(d != .sp_zr);
            assert(l != .sp_zr);
            const at = a.pos();
            try op(a, d, l, r);
            assert(a.pos() == at + 4);
        }
    };
}

fn Rr(comptime op: anytype) type {
    return struct {
        pub fn emit(a: *Asm, d: Reg, s: Reg) Error!void {
            assert(d != .sp_zr);
            assert(s != .sp_zr);
            const at = a.pos();
            try op(a, d, s);
            assert(a.pos() == at + 4);
        }
    };
}

fn Rri(comptime op: anytype, Imm: type) type {
    return struct {
        pub fn emit(a: *Asm, d: Reg, s: Reg, imm: Imm) Error!void {
            assert(d != .sp_zr);
            assert(s != .sp_zr);
            const at = a.pos();
            try op(a, d, s, imm);
            assert(a.pos() == at + 4);
        }
    };
}

fn Ld(comptime op: anytype) type {
    return struct {
        pub fn emit(a: *Asm, dst: Reg, base: Reg, disp: i32) Error!void {
            assert(disp >= 0);
            assert(base != .x17);
            assert(dst != .sp_zr);
            const at = a.pos();
            try op(a, dst, base, disp);
            assert(a.pos() == at + 4);
        }
    };
}

fn St(comptime op: anytype) type {
    return struct {
        pub fn emit(a: *Asm, base: Reg, disp: i32, src: Reg) Error!void {
            assert(disp >= 0);
            assert(base != .x17);
            assert(src != .x17);
            const at = a.pos();
            try op(a, src, base, disp);
            assert(a.pos() == at + 4);
        }
    };
}

pub const cmp64 = Rr(Asm.cmp_rr64).emit;
pub const cmp32 = Rr(Asm.cmp_rr32).emit;
pub const add64 = Rrr(Asm.add_rr64).emit;
pub const sub64 = Rrr(Asm.sub_rr64).emit;
pub const and64 = Rrr(Asm.and_rr64).emit;
pub const or64 = Rrr(Asm.orr_rr64).emit;
pub const xor64 = Rrr(Asm.eor_rr64).emit;
pub const xor32 = Rrr(Asm.eor_rr32).emit;
pub const bic64 = Rrr(Asm.bic_rr64).emit;
pub const shr_r64 = Rrr(Asm.lsr_rr64).emit;
pub const shl_r64 = Rrr(Asm.lsl_rr64).emit;
pub const ld64_idx_lsl3 = Rrr(Asm.ldr_reg64_lsl3).emit;
pub const ld16_idx_lsl1 = Rrr(Asm.ldrh_reg_lsl1).emit;
pub const addi64 = Rri(Asm.add_ri64, u12).emit;
pub const subi64 = Rri(Asm.sub_ri64, u12).emit;
pub const addi32 = Rri(Asm.add_ri32, u12).emit;
pub const ld32 = Ld(Asm.ldr_u32).emit;
pub const ld64 = Ld(Asm.ldr_u64).emit;
pub const st32 = St(Asm.str_u32).emit;
pub const st64 = St(Asm.str_u64).emit;

pub fn mov64(a: *Asm, dst: Reg, src: Reg) Error!void {
    assert(dst != .sp_zr);
    assert(src != .sp_zr);
    if (dst == src) return;
    const at = a.pos();
    try a.mov_rr64(dst, src);
    assert(a.pos() == at + 4);
}

pub fn shl_i64(a: *Asm, dst: Reg, src: Reg, sh: u6) Error!void {
    assert(dst != .sp_zr);
    assert(src != .sp_zr);
    if (dst == src and sh == 0) return;
    const at = a.pos();
    try a.lsl_ri64(dst, src, sh);
    assert(a.pos() == at + 4);
}

pub fn shr_i64(a: *Asm, dst: Reg, src: Reg, sh: u6) Error!void {
    assert(dst != .sp_zr);
    assert(src != .sp_zr);
    if (dst == src and sh == 0) return;
    const at = a.pos();
    try a.lsr_ri64(dst, src, sh);
    assert(a.pos() == at + 4);
}

pub fn movi32(a: *Asm, dst: Reg, v: u32) Error!void {
    assert(dst != .sp_zr);
    const at = a.pos();
    try a.mov_ri32(dst, v);
    assert(a.pos() > at);
}

pub fn movi64(a: *Asm, dst: Reg, v: u64) Error!void {
    assert(dst != .sp_zr);
    const at = a.pos();
    if (!a64_imm.fits_single_mov_wide(v)) {
        if (a64_imm.encode_logical_imm64(v)) |enc| {
            try a64_imm.emit_mov_bitmask64(a, dst, enc);
            assert(a.pos() == at + 4);
            return;
        }
    }
    try a.mov_ri64(dst, v);
    assert(a.pos() > at);
}

pub fn set_bool(a: *Asm, dst: Reg, v: bool) Error!void {
    assert(dst != .sp_zr);
    const at = a.pos();
    try a.movz(false, dst, @intFromBool(v), 0);
    assert(a.pos() == at + 4);
}

pub fn lea64(a: *Asm, dst: Reg, base: Reg, disp: i32) Error!void {
    assert(dst != .sp_zr);
    assert(disp >= 0);
    assert(disp <= 4095);
    const at = a.pos();
    try a.add_ri64(dst, base, @intCast(disp));
    assert(a.pos() == at + 4);
}

/// ASR Xd, Xn, #shift is SBFM Xd, Xn, #shift, #63.
pub fn asr64(a: *Asm, reg: Reg, shift: u6) Error!void {
    assert(reg != .sp_zr);
    assert(shift > 0);
    try a.emit(0x9340fc00 | (@as(u32, shift) << 16) | (reg.enc() << 5) | reg.enc());
}

/// 1-instruction `EOR Xd, Xd, #1` (64-bit logical immediate `N=1, immr=0, imms=0`).
pub fn eor_imm1(a: *Asm, reg: Reg) Error!void {
    assert(reg != .sp_zr);
    const at = a.pos();
    try a.emit(0xD2400000 | (reg.enc() << 5) | reg.enc());
    assert(a.pos() == at + 4);
}

/// 1-instruction `TST Xn, #mask` when `mask` is an AArch64 logical immediate; returns false else.
pub fn try_tst_imm64(a: *Asm, src: Reg, mask: u64) Error!bool {
    assert(src != .sp_zr);
    const enc = a64_imm.encode_logical_imm64(mask) orelse return false;
    const at = a.pos();
    try a64_imm.emit_tst_imm64(a, src, enc);
    assert(a.pos() == at + 4);
    return true;
}

pub fn add_i64_imm(a: *Asm, dst: Reg, src: Reg, delta: i64) Error!void {
    assert(dst != .x17);
    assert(src != .x17);
    assert(dst != .sp_zr);
    assert(src != .sp_zr);
    if (delta == 0) {
        if (dst != src) try a.mov_rr64(dst, src);
        return;
    }
    const at = a.pos();
    if (delta > 0 and delta <= 4095) {
        try a.add_ri64(dst, src, @intCast(delta));
    } else if (delta < 0 and delta >= -4095) {
        try a.sub_ri64(dst, src, @intCast(-delta));
    } else {
        try movi64(a, .x17, @bitCast(delta));
        try a.add_rr64(dst, src, .x17);
    }
    assert(a.pos() > at);
}

fn logic_imm(a: *Asm, comptime op: LogicOp, dst: Reg, src: Reg, v: u64) Error!void {
    assert(dst != .x17);
    assert(src != .x17);
    assert(dst != .sp_zr);
    assert(src != .sp_zr);
    const identity: u64 = if (op == .and_) std.math.maxInt(u64) else 0;
    if (v == identity) {
        if (dst != src) try a.mov_rr64(dst, src);
        return;
    }
    const at = a.pos();
    if ((op == .and_ and v == 0) or (op == .bic and v == std.math.maxInt(u64))) {
        try a.movz(false, dst, 0, 0);
    } else if (op == .orr and v == std.math.maxInt(u64)) {
        try a.movn(true, dst, 0, 0);
    } else if (op == .and_ and a64_imm.encode_logical_imm64(v) != null) {
        try a64_imm.emit_and_imm64(a, dst, src, a64_imm.encode_logical_imm64(v).?);
    } else if (op == .orr and a64_imm.encode_logical_imm64(v) != null) {
        try a64_imm.emit_orr_imm64(a, dst, src, a64_imm.encode_logical_imm64(v).?);
    } else if (op == .bic and a64_imm.encode_logical_imm64(~v) != null) {
        try a64_imm.emit_and_imm64(a, dst, src, a64_imm.encode_logical_imm64(~v).?);
    } else if (op == .sub and v <= 4095) {
        try a.sub_ri64(dst, src, @intCast(v));
    } else {
        try movi64(a, .x17, v);
        switch (op) {
            .and_ => try a.and_rr64(dst, src, .x17),
            .orr => try a.orr_rr64(dst, src, .x17),
            .bic => try a.bic_rr64(dst, src, .x17),
            .sub => try a.sub_rr64(dst, src, .x17),
        }
    }
    assert(a.pos() > at);
}

fn LogicImm(comptime op: LogicOp) type {
    return struct {
        pub fn emit(a: *Asm, dst: Reg, src: Reg, v: u64) Error!void {
            assert(dst != .x17);
            assert(src != .x17);
            assert(dst != .sp_zr);
            assert(src != .sp_zr);
            try logic_imm(a, op, dst, src, v);
            assert((a.pos() & 3) == 0);
        }
    };
}

pub const and_imm64 = LogicImm(.and_).emit;
pub const or_imm64 = LogicImm(.orr).emit;
pub const bic_imm64 = LogicImm(.bic).emit;
pub const sub_imm64 = LogicImm(.sub).emit;

pub fn or_mem64_imm(a: *Asm, base: Reg, disp: i32, scratch: Reg, v: u64) Error!void {
    assert(base != scratch);
    assert(scratch != .x17);
    assert(disp >= 0);
    const at = a.pos();
    try a.ldr_u64(scratch, base, disp);
    try logic_imm(a, .orr, scratch, scratch, v);
    try a.str_u64(scratch, base, disp);
    assert(a.pos() > at + 4);
}

pub fn inc_mem32(a: *Asm, base: Reg, disp: i32, scratch: Reg) Error!void {
    assert(base != scratch);
    assert(disp >= 0);
    const at = a.pos();
    try a.ldr_u32(scratch, base, disp);
    try a.add_ri32(scratch, scratch, 1);
    try a.str_u32(scratch, base, disp);
    assert(a.pos() == at + 12);
}

pub fn cmp_u64_imm(a: *Asm, reg: Reg, v: u64) Error!void {
    assert(reg != .x17);
    assert(reg != .sp_zr);
    const at = a.pos();
    if (v <= 4095) {
        try a.cmp_ri64(reg, @intCast(v));
    } else {
        try movi64(a, .x17, v);
        try a.cmp_rr64(reg, .x17);
    }
    assert(a.pos() > at);
}

pub fn cmp_i32_imm(a: *Asm, reg: Reg, iv: i32) Error!void {
    assert(reg != .x17);
    assert(reg != .sp_zr);
    const at = a.pos();
    if (iv >= 0 and iv <= 4095) {
        try a.cmp_ri32(reg, @intCast(iv));
    } else if (iv < 0 and iv >= -4095) {
        try a.cmn_ri32(reg, @intCast(-@as(i64, iv)));
    } else {
        try a.mov_ri32(.x17, @bitCast(iv));
        try a.cmp_rr32(reg, .x17);
    }
    assert(a.pos() > at);
}

pub fn test64(a: *Asm, r: Reg) Error!void {
    assert(r != .sp_zr);
    const at = a.pos();
    try a.cmp_ri64(r, 0);
    assert(a.pos() == at + 4);
}

pub fn test32(a: *Asm, r: Reg) Error!void {
    assert(r != .sp_zr);
    const at = a.pos();
    try a.cmp_ri32(r, 0);
    assert(a.pos() == at + 4);
}

pub fn setcc32(a: *Asm, dst: Reg, c: Cond) Error!void {
    assert(dst != .sp_zr);
    const at = a.pos();
    try a.cset32(dst, cc(c));
    assert(a.pos() == at + 4);
}

pub fn cmov64(a: *Asm, dst: Reg, src_t: Reg, src_f: Reg, c: Cond) Error!void {
    assert(dst != .sp_zr);
    assert(src_t != .sp_zr);
    assert(src_f != .sp_zr);
    const at = a.pos();
    try a.csel64(dst, src_t, src_f, cc(c));
    assert(a.pos() == at + 4);
}

pub fn jump_fwd(a: *Asm, c: ?Cond) Error!u32 {
    const at = a.pos();
    const p = if (c) |cond| try jcc_far(a, cond) else try a.b_placeholder();
    assert((p & 3) == 0);
    assert(p >= at);
    assert(p + 4 == a.pos());
    return p;
}

pub fn jcc_fwd(a: *Asm, c: Cond) Error!u32 {
    const at = a.pos();
    const p = try a.b_cond_placeholder(cc(c));
    assert(p == at);
    assert(p + 4 == a.pos());
    return p;
}

pub fn jcc_far(a: *Asm, c: Cond) Error!u32 {
    const at = a.pos();
    const skip = try a.b_cond_placeholder(cc(c).invert());
    const p = try a.b_placeholder();
    a.patch_cond(skip);
    assert(p == at + 4);
    assert(a.pos() == p + 4);
    return p;
}

pub fn cb_far(a: *Asm, comptime k: Cb, is64: bool, reg: Reg) Error!u32 {
    assert(reg != .sp_zr);
    const skip = switch (k) {
        .z => try a.cbnz_placeholder(is64, reg),
        .nz => try a.cbz_placeholder(is64, reg),
    };
    const p = try a.b_placeholder();
    a.patch_cond(skip);
    assert(a.pos() == p + 4);
    return p;
}

pub const jz_far = mc.CbFar(@This(), .z).emit;
pub const jnz_far = mc.CbFar(@This(), .nz).emit;

pub fn patch_cb(a: *Asm, use_far: bool, comptime k: Cb, is64: bool, reg: Reg) Error!Patch {
    assert(reg != .sp_zr);
    if (use_far) return .{ .pos = try cb_far(a, k, is64, reg), .is_cond = false };
    const p = switch (k) {
        .z => try a.cbz_placeholder(is64, reg),
        .nz => try a.cbnz_placeholder(is64, reg),
    };
    assert(p + 4 == a.pos());
    return .{ .pos = p, .is_cond = true };
}

pub fn patch_jcc(a: *Asm, use_far: bool, c: Cond) Error!Patch {
    const at = a.pos();
    if (use_far) return .{ .pos = try jcc_far(a, c), .is_cond = false };
    const p = try a.b_cond_placeholder(cc(c));
    assert(p == at);
    assert(p + 4 == a.pos());
    return .{ .pos = p, .is_cond = true };
}

pub fn patch_fwd(a: *Asm, p: u32, target: u32) void {
    assert(p < a.pos());
    assert(target <= a.pos());
    assert((p & 3) == 0);
    assert((target & 3) == 0);
    a.patch_b_to(p, target);
}

pub fn patch_cond(a: *Asm, p: u32, target: u32) void {
    assert(p < a.pos());
    assert(target <= a.pos());
    assert((p & 3) == 0);
    assert((target & 3) == 0);
    a.patch_cond_to(p, target);
}

/// True iff a signed 19-bit word offset (`b.cond`/`cbz`/`cbnz`, ±1 MiB) fits.
pub fn cond_in_range(from_off: u32, to_off: u32) bool {
    assert((from_off & 3) == 0);
    assert((to_off & 3) == 0);
    const words = @divExact(@as(i64, to_off) - @as(i64, from_off), 4);
    const lim: i64 = 1 << 18;
    return words >= -lim and words < lim;
}

/// True iff a signed 14-bit word offset (`tbz`/`tbnz`, ±32 KiB) fits.
pub fn tb_in_range(from_off: u32, to_off: u32) bool {
    assert((from_off & 3) == 0);
    assert((to_off & 3) == 0);
    const words = @divExact(@as(i64, to_off) - @as(i64, from_off), 4);
    const lim: i64 = 1 << 13;
    return words >= -lim and words < lim;
}

/// True iff a signed 26-bit word offset (`b`/`bl`, ±128 MiB) fits.
pub fn b_in_range(from_off: u32, to_off: u32) bool {
    assert((from_off & 3) == 0);
    assert((to_off & 3) == 0);
    const words = @divExact(@as(i64, to_off) - @as(i64, from_off), 4);
    const lim: i64 = 1 << 25;
    return words >= -lim and words < lim;
}

pub fn patch_handle(a: *Asm, p: Patch, target: u32) void {
    assert((p.pos & 3) == 0);
    assert((target & 3) == 0);
    assert(p.pos < a.pos());
    assert(target <= a.pos());
    if (p.is_cond) a.patch_cond_to(p.pos, target) else a.patch_b_to(p.pos, target);
}

pub inline fn bail_patch_from_fwd(p: u32) Patch {
    assert((p & 3) == 0);
    return .{ .pos = p, .is_cond = false };
}

pub fn call_reg(a: *Asm, r: Reg) Error!void {
    assert(r != .sp_zr);
    const at = a.pos();
    try a.blr(r);
    assert(a.pos() == at + 4);
}

pub fn as_bool_jcc(a: *Asm, reg: Reg) Error!void {
    assert(reg != .sp_zr);
    const at = a.pos();
    try a.cmp_ri64(reg, 1);
    assert(a.pos() == at + 4);
}

pub fn as_int_jcc(a: *Asm, reg: Reg, tmp: Reg) Error!void {
    assert(reg != tmp);
    assert(reg != .sp_zr);
    assert(tmp != .sp_zr);
    const at = a.pos();
    try a.sxtw(tmp, reg);
    try a.cmp_rr64(reg, tmp);
    assert(a.pos() == at + 8);
}

pub fn gf(a: *Asm, base: Reg, off: u16, width: u8, dst: Reg, tmp: Reg) Error!void {
    assert(dst != base);
    assert(tmp != base);
    assert(dst != tmp);
    assert(width <= 64);
    const at = a.pos();
    if (width == 0) {
        try a.movz(false, dst, 0, 0);
        return;
    }
    const ln: i32 = @intCast((off >> 6) * 8);
    const sh: u6 = @truncate(off);
    try a.ldr_u64(dst, base, ln);
    if (@as(u32, sh) + width <= 64) {
        if (sh != 0 or width != 64) try a.ubfx64(dst, dst, sh, @intCast(width));
        assert(a.pos() > at);
        return;
    }
    try a.ldr_u64(tmp, base, ln + 8);
    try a.extr64(dst, tmp, dst, sh);
    if (width < 64) try a.ubfx64(dst, dst, 0, @intCast(width));
    assert(a.pos() > at);
}

/// Extracts `(off, width)` directly from register-cached `R.cur_regs[0..3]` (zero loads).
pub fn gf_pinned(a: *Asm, off: u16, width: u8, dst: Reg) Error!void {
    assert(dst != .sp_zr);
    assert(width <= 64);
    const at = a.pos();
    if (width == 0) {
        try a.movz(false, dst, 0, 0);
        return;
    }
    const ln: usize = off >> 6;
    const sh: u6 = @truncate(off);
    assert(ln < 4);
    if (@as(u32, sh) + width <= 64) {
        if (sh == 0 and width == 64) {
            try a.mov_rr64(dst, R.cur_regs[ln]);
        } else {
            try a.ubfx64(dst, R.cur_regs[ln], sh, @intCast(width));
        }
        assert(a.pos() > at);
        return;
    }
    assert(ln + 1 < 4);
    try a.extr64(dst, R.cur_regs[ln + 1], R.cur_regs[ln], sh);
    if (width < 64) try a.ubfx64(dst, dst, 0, @intCast(width));
    assert(a.pos() > at);
}

/// Tests `(cur_regs[ln] & mask[ln]) == val[ln]` across lanes using register-cached `cur`.
pub fn mtest_fail_pinned(
    a: *Asm,
    gpa: std.mem.Allocator,
    lanes: u8,
    mask: gpu_ir.WordVal,
    val: gpu_ir.WordVal,
    fails: *std.ArrayList(u32),
) Error!void {
    assert(lanes >= 1);
    assert(lanes <= 4);
    for (0..lanes) |ln| {
        const m = mask[ln];
        const v = val[ln];
        if (m == 0) {
            if (v != 0) {
                try fails.append(gpa, try jump_fwd(a, null));
                return;
            }
            continue;
        }
        const cr = R.cur_regs[ln];
        if (v == 0) {
            if (a64_imm.encode_logical_imm64(m)) |enc| {
                try a64_imm.emit_tst_imm64(a, cr, enc);
                try fails.append(gpa, try jcc_far(a, .ne));
                continue;
            }
        }
        if (m == std.math.maxInt(u64)) {
            if (v == 0) {
                try fails.append(gpa, try cb_far(a, .nz, true, cr));
            } else {
                try cmp_u64_imm(a, cr, v);
                try fails.append(gpa, try jcc_far(a, .ne));
            }
            continue;
        }
        try and_imm64(a, R.acc, cr, m);
        if (v == 0) {
            try fails.append(gpa, try cb_far(a, .nz, true, R.acc));
        } else {
            try cmp_u64_imm(a, R.acc, v);
            try fails.append(gpa, try jcc_far(a, .ne));
        }
    }
    assert(a.pos() > 0);
}

/// Bit-test skip directly from register-cached `cur_regs[0..3]`.
pub fn bit_test_skip_pinned(a: *Asm, lanes: u8, bt: common.BitTest) Error!u32 {
    assert(lanes >= 1);
    assert(lanes <= 4);
    const ln: usize = bt.bit >> 6;
    assert(ln < lanes);
    const sh: u6 = @truncate(bt.bit);
    try a.ubfx64(.x0, R.cur_regs[ln], sh, 1);
    const p = if (bt.want == 1)
        try cb_far(a, .z, false, .x0)
    else
        try cb_far(a, .nz, false, .x0);
    assert(p + 4 == a.pos());
    return p;
}

/// Widens `kp` with unused bits `~state_mask` (always 0 in valid `cur` words) when doing so
/// yields all-ones (0-insn no-op) or a 1-insn AArch64 logical immediate.
pub fn effective_keep_mask(kp: u64, state_mask: u64) u64 {
    if (kp == 0 or (kp & ~state_mask) != 0) return kp;
    if (kp == state_mask) return std.math.maxInt(u64);
    if (a64_imm.encode_logical_imm64(kp) != null) return kp;
    const wide = kp | ~state_mask;
    const res = if (a64_imm.encode_logical_imm64(wide) != null) wide else kp;
    assert((res & state_mask) == kp);
    assert((res & kp) == kp);
    return res;
}

pub fn setf_os(a: *Asm, off: u16, width: u8, val: Reg) Error!void {
    assert(width <= 64);
    assert(val != .x2);
    assert(val != .x3);
    assert(val != .sp_zr);
    if (width == 0) return;
    const at = a.pos();
    const ln: usize = off >> 6;
    const sh: u6 = @truncate(off);
    const d0: i32 = arch.off_os + @as(i32, @intCast(ln * 8));
    if (@as(u32, sh) + width <= 64) {
        if (sh == 0 and width == 64) {
            try a.str_u64(val, R.ctx, d0);
            return;
        }
        try a.ldr_u64(.x2, R.ctx, d0);
        try a.bfi64(.x2, val, sh, @intCast(width));
        try a.str_u64(.x2, R.ctx, d0);
        return;
    }
    const lo_w: u6 = @intCast(64 - @as(u32, sh));
    const hi_w: u7 = @intCast(@as(u32, width) - lo_w);
    try a.ldr_u64(.x2, R.ctx, d0);
    try a.bfi64(.x2, val, sh, lo_w);
    try a.str_u64(.x2, R.ctx, d0);
    try a.lsr_ri64(.x3, val, lo_w);
    try a.ldr_u64(.x2, R.ctx, d0 + 8);
    try a.bfi64(.x2, .x3, 0, hi_w);
    try a.str_u64(.x2, R.ctx, d0 + 8);
    assert(a.pos() > at);
}

pub fn jtab_dispatch(a: *Asm) Error!u32 {
    const adr_pos = try a.adr_placeholder(.x1);
    try a.ldrsw_reg_lsl2(.x2, .x1, .x0);
    try a.add_rr64(.x2, .x1, .x2);
    try a.br(.x2);
    a.patch_adr_to(adr_pos, a.pos());
    assert(adr_pos < a.pos());
    return adr_pos;
}

const shared = mc.Ops(@This());
pub const mtest_fail = shared.mtest_fail;
pub const write_lane = shared.write_lane;
pub const write_lane_fast = shared.write_lane_fast;

pub fn set_host_out(a: *Asm, slot_disp_val: ?i32) Error!void {
    assert(slot_disp_val == null or slot_disp_val.? >= 0);
    const at = a.pos();
    if (slot_disp_val) |sd| {
        try a.movz(true, .x4, 0, 0);
        try a.movz(true, .x5, 0, 0);
        try a.add_ri64(.x6, a64.sp, @intCast(sd));
    } else {
        try a.add_ri64(.x4, R.ctx, arch.off_os);
        try a.add_ri64(.x5, R.ctx, arch.off_oa);
        try a.movz(true, .x6, 0, 0);
    }
    assert(a.pos() == at + 12);
}

pub const jtab_open = shared.jtab_open;
pub const bit_test_skip = shared.bit_test_skip;
pub const load_val_masked = shared.load_val_masked;
pub const mem_bit_test = shared.mem_bit_test;

pub fn test_bit_skip(a: *Asm, bit_reg: Reg) Error!u32 {
    assert(bit_reg == .x0);
    const p = try cb_far(a, .z, false, .x0);
    assert(p + 4 == a.pos());
    return p;
}

pub fn cmp_mem_zero(a: *Asm, base: Reg, disp: i32) Error!u32 {
    assert(disp >= 0);
    assert(base != .x17);
    try a.ldr_u32(.x0, base, disp);
    const p = try a.cbnz_placeholder(false, .x0);
    assert(p + 4 == a.pos());
    return p;
}

pub const clear_out_pair = shared.clear_out_pair;
pub const call_abs = shared.call_abs;
pub const ret = shared.ret;

comptime {
    arch.conform_mac(@This());
}

test {
    _ = a64_imm;
}

test "gpu_jit_mac_a64: branch range boundaries match ARM64 19-bit, 14-bit, and 26-bit limits" {
    const testing = std.testing;
    // Signed 19-bit words: [-262144, +262143] words -> [-1048576, +1048572] bytes.
    try testing.expect(cond_in_range(0, 1048572));
    try testing.expect(!cond_in_range(0, 1048576));
    try testing.expect(cond_in_range(1048576, 0));
    try testing.expect(!cond_in_range(1048580, 0));
    // Signed 14-bit words: [-8192, +8191] words -> [-32768, +32764] bytes.
    try testing.expect(tb_in_range(0, 32764));
    try testing.expect(!tb_in_range(0, 32768));
    try testing.expect(tb_in_range(32768, 0));
    try testing.expect(!tb_in_range(32772, 0));
    // Signed 26-bit words: [-33554432, +33554431] words -> [-134217728, +134217724] bytes.
    try testing.expect(b_in_range(0, 134217724));
    try testing.expect(!b_in_range(0, 134217728));
    try testing.expect(b_in_range(134217728, 0));
    try testing.expect(!b_in_range(134217732, 0));
}
