//! Pure-Zig ARM64 (AArch64) machine-code assembler for the in-process native JIT.
//! Zero external dependencies; works on all hosts (for encoding tests) and emits AArch64 AAPCS64
//! machine code for macOS Apple Silicon and Linux ARM64.
const std = @import("std");
const assert = std.debug.assert;

pub const Reg = enum(u5) {
    x0 = 0,
    x1 = 1,
    x2 = 2,
    x3 = 3,
    x4 = 4,
    x5 = 5,
    x6 = 6,
    x7 = 7,
    x8 = 8,
    x9 = 9,
    x10 = 10,
    x11 = 11,
    x12 = 12,
    x13 = 13,
    x14 = 14,
    x15 = 15,
    x16 = 16,
    x17 = 17,
    x18 = 18,
    x19 = 19,
    x20 = 20,
    x21 = 21,
    x22 = 22,
    x23 = 23,
    x24 = 24,
    x25 = 25,
    x26 = 26,
    x27 = 27,
    x28 = 28,
    fp = 29,
    lr = 30,
    /// Encoding 31: means SP in base/add-sub-imm positions, XZR/WZR in ALU/store-val positions.
    sp_zr = 31,

    pub inline fn enc(self: Reg) u32 {
        comptime assert(@bitSizeOf(Reg) == 5);
        assert(@backingInt(self) <= 31);
        return @backingInt(self);
    }
};

pub const sp: Reg = .sp_zr;
pub const xzr: Reg = .sp_zr;

pub const Cc = enum(u4) {
    eq = 0x0,
    ne = 0x1,
    cs = 0x2, // unsigned >= (hs)
    cc = 0x3, // unsigned <  (lo)
    mi = 0x4,
    pl = 0x5,
    vs = 0x6,
    vc = 0x7,
    hi = 0x8, // unsigned >
    ls = 0x9, // unsigned <=
    ge = 0xA, // signed >=
    lt = 0xB, // signed <
    gt = 0xC, // signed >
    le = 0xD, // signed <=

    pub inline fn invert(self: Cc) Cc {
        assert(@backingInt(self) <= 0xD);
        const inv: u4 = @backingInt(self) ^ 1;
        assert(inv <= 0xD);
        return @fromBackingInt(@intCast(inv));
    }
};

pub const Shift = enum(u2) {
    lsl = 0,
    lsr = 1,
    asr = 2,
};

/// Load/store of `1 << size_log2` bytes: unsigned scaled-imm12 form when the offset allows it,
/// otherwise the unscaled imm9 form.
fn MemOp(comptime is_load: bool, comptime size_log2: u2) type {
    return struct {
        const scale: i32 = @as(i32, 1) << size_log2;
        const size_bits: u32 = @as(u32, size_log2) << 30;
        const load_bit: u32 = if (is_load) 1 << 22 else 0;

        pub fn emit(self: *Asm, rt: Reg, base: Reg, off: i32) error{OutOfMemory}!void {
            assert(!is_load or rt != .sp_zr);
            assert(off >= -256);
            assert(off <= 4095 * scale);
            const at = self.pos();
            const common: u32 = size_bits | load_bit | (base.enc() << 5) | rt.enc();
            if (off >= 0 and @rem(off, scale) == 0 and off <= 4095 * scale) {
                const imm12: u32 = @intCast(@divExact(off, scale));
                try self.emit(0x39000000 | (imm12 << 10) | common);
                assert(self.pos() == at + 4);
                return;
            }
            assert(off >= -256);
            assert(off <= 255);
            const imm9: u32 = @as(u9, @bitCast(@as(i9, @intCast(off))));
            try self.emit(0x38000000 | (imm9 << 12) | common);
            assert(self.pos() == at + 4);
        }
    };
}

/// Three-register data-processing word `opc | Rm << 16 | Rn << 5 | Rd` (logical, shifts, mul, div).
fn Rrr(comptime opc: u32) type {
    return struct {
        pub fn emit(self: *Asm, dst: Reg, rn: Reg, rm: Reg) error{OutOfMemory}!void {
            assert(dst != .sp_zr);
            assert(rn != .sp_zr);
            assert(rm != .sp_zr);
            const at = self.pos();
            try self.emit(opc | (rm.enc() << 16) | (rn.enc() << 5) | dst.enc());
            assert(self.pos() == at + 4);
        }
    };
}

/// Two-register data-processing word `opc | Rn << 5 | Rd` (sxtw, rbit, clz).
fn Rr(comptime opc: u32) type {
    return struct {
        pub fn emit(self: *Asm, dst: Reg, src: Reg) error{OutOfMemory}!void {
            assert(dst != .sp_zr);
            assert(src != .sp_zr);
            const at = self.pos();
            try self.emit(opc | (src.enc() << 5) | dst.enc());
            assert(self.pos() == at + 4);
        }
    };
}

/// Conditional select word `opc | Rm << 16 | cond << 12 | Rn << 5 | Rd`.
fn Csel(comptime opc: u32) type {
    return struct {
        pub fn emit(self: *Asm, dst: Reg, rn: Reg, rm: Reg, cc: Cc) error{OutOfMemory}!void {
            assert(dst != .sp_zr);
            assert(rn != .sp_zr);
            assert(rm != .sp_zr);
            const at = self.pos();
            const cond: u32 = @backingInt(cc);
            try self.emit(opc | (rm.enc() << 16) | (cond << 12) | (rn.enc() << 5) | dst.enc());
            assert(self.pos() == at + 4);
            assert(cond <= 0xD);
        }
    };
}

/// Register-offset load/store word (`[Xn, Xm{, LSL #n}]`): `opc | Rm << 16 | Rn << 5 | Rt`.
fn RegOff(comptime opc: u32, comptime is_load: bool) type {
    return struct {
        pub fn emit(self: *Asm, rt: Reg, base: Reg, idx: Reg) error{OutOfMemory}!void {
            assert(idx != .sp_zr);
            assert((!is_load or rt != .sp_zr));
            const at = self.pos();
            try self.emit(opc | (idx.enc() << 16) | (base.enc() << 5) | rt.enc());
            assert(self.pos() == at + 4);
        }
    };
}

/// Load/store pair with a signed 7-bit immediate scaled by 8.
fn Pair(comptime opc: u32) type {
    return struct {
        pub fn emit(self: *Asm, rt1: Reg, rt2: Reg, base: Reg, imm: i32) error{OutOfMemory}!void {
            assert(rt1 != .sp_zr);
            assert(rt2 != .sp_zr);
            assert(@mod(imm, 8) == 0);
            assert(imm >= -512);
            assert(imm <= 504);
            const at = self.pos();
            const imm7: u32 = @as(u7, @bitCast(@as(i7, @intCast(@divExact(imm, 8)))));
            try self.emit(opc | (imm7 << 15) | (rt2.enc() << 10) | (base.enc() << 5) | rt1.enc());
            assert(self.pos() == at + 4);
        }
    };
}

/// `MOVZ`/`MOVK`/`MOVN` with a 16-bit chunk at `hw * 16`.
fn MoveWide(comptime opc: u32) type {
    return struct {
        pub fn emit(self: *Asm, is64: bool, dst: Reg, imm16: u16, hw: u2) error{OutOfMemory}!void {
            assert(dst != .sp_zr);
            assert(is64 or hw < 2);
            const at = self.pos();
            const sf: u32 = if (is64) 1 else 0;
            const chunk = (@as(u32, hw) << 21) | (@as(u32, imm16) << 5);
            try self.emit((sf << 31) | opc | chunk | dst.enc());
            assert(self.pos() == at + 4);
        }
    };
}

fn flag(comptime on: bool, comptime shift: u5) u32 {
    return if (on) @as(u32, 1) << shift else 0;
}

/// `ADD`/`SUB`(`S`) immediate; `imm` is either `<= 4095` or a 4096-multiple up to `0xFFF000`.
fn AddSubImm(comptime is64: bool, comptime is_sub: bool, comptime set_flags: bool) type {
    return struct {
        const hdr: u32 = flag(is64, 31) | flag(is_sub, 30) | flag(set_flags, 29) | 0x11000000;

        fn word(dst: Reg, src: Reg, imm: u32) u32 {
            assert(imm <= 0xFFF000);
            const shifted = imm > 4095;
            assert(!shifted or (imm & 0xFFF) == 0);
            const imm12 = if (shifted) imm >> 12 else imm;
            const sh: u32 = if (shifted) 1 << 22 else 0;
            return hdr | sh | (imm12 << 10) | (src.enc() << 5) | dst.enc();
        }

        pub fn emit(self: *Asm, dst: Reg, src: Reg, imm: u32) error{OutOfMemory}!void {
            assert(imm <= 0xFFF000);
            const at = self.pos();
            try self.emit(word(dst, src, imm));
            assert(self.pos() == at + 4);
        }

        /// `CMP`/`CMN` form: result discarded into `xzr`.
        pub fn emit_cmp(self: *Asm, src: Reg, imm: u32) error{OutOfMemory}!void {
            assert(imm <= 0xFFF000);
            const at = self.pos();
            try emit(self, xzr, src, imm);
            assert(self.pos() == at + 4);
        }
    };
}

/// `ADD`/`SUB`(`S`) shifted-register.
fn AddSubReg(comptime is64: bool, comptime is_sub: bool, comptime set_flags: bool) type {
    return struct {
        const hdr: u32 = flag(is64, 31) | flag(is_sub, 30) | flag(set_flags, 29) | 0x0B000000;

        fn word(dst: Reg, rn: Reg, rm: Reg, sh: Shift, amt: u6) u32 {
            assert(is64 or amt < 32);
            assert(rn != .sp_zr);
            assert(rm != .sp_zr);
            const shift = (@as(u32, @backingInt(sh)) << 22) | (@as(u32, amt) << 10);
            return hdr | shift | (rm.enc() << 16) | (rn.enc() << 5) | dst.enc();
        }

        pub fn emit(self: *Asm, dst: Reg, rn: Reg, rm: Reg) error{OutOfMemory}!void {
            assert(dst != .sp_zr);
            const at = self.pos();
            try self.emit(word(dst, rn, rm, .lsl, 0));
            assert(self.pos() == at + 4);
        }

        pub fn emit_sh(
            self: *Asm,
            dst: Reg,
            rn: Reg,
            rm: Reg,
            sh: Shift,
            amt: u6,
        ) error{OutOfMemory}!void {
            assert(dst != .sp_zr);
            const at = self.pos();
            try self.emit(word(dst, rn, rm, sh, amt));
            assert(self.pos() == at + 4);
        }

        /// `CMP`/`CMN` form: result discarded into `xzr`.
        pub fn emit_cmp(self: *Asm, rn: Reg, rm: Reg) error{OutOfMemory}!void {
            assert(rn != .sp_zr);
            assert(rm != .sp_zr);
            const at = self.pos();
            try self.emit(word(xzr, rn, rm, .lsl, 0));
            assert(self.pos() == at + 4);
        }
    };
}

/// Immediate shifts as `UBFM`; `amt == 0` degenerates to a register move.
fn ShiftImm(comptime is64: bool, comptime is_lsl: bool) type {
    return struct {
        const Amt = if (is64) u6 else u5;
        const bits: u32 = if (is64) 64 else 32;
        const base: u32 = if (is64) 0xD3400000 else 0x53000000;

        pub fn emit(self: *Asm, dst: Reg, src: Reg, amt: Amt) error{OutOfMemory}!void {
            assert(dst != .sp_zr);
            assert(src != .sp_zr);
            if (amt == 0) return if (is64) self.mov_rr64(dst, src) else self.mov_rr32(dst, src);
            const a: u32 = amt;
            const immr: u32 = if (is_lsl) bits - a else a;
            const imms: u32 = if (is_lsl) bits - 1 - a else bits - 1;
            assert(immr < bits);
            assert(imms < bits);
            try self.emit(base | (immr << 16) | (imms << 10) | (src.enc() << 5) | dst.enc());
        }
    };
}

/// `CBZ`/`CBNZ`: `opc` is the opcode without `sf`.
fn Cb(comptime opc: u32) type {
    return struct {
        pub fn placeholder(self: *Asm, is64: bool, reg: Reg) error{OutOfMemory}!u32 {
            assert(reg != .sp_zr);
            const at = self.pos();
            const sf: u32 = if (is64) 1 else 0;
            try self.emit((sf << 31) | opc | reg.enc());
            assert(self.pos() == at + 4);
            return at;
        }

        pub fn to(self: *Asm, is64: bool, reg: Reg, target: u32) error{OutOfMemory}!void {
            assert(reg != .sp_zr);
            const at = self.pos();
            const sf: u32 = if (is64) 1 else 0;
            try self.emit((sf << 31) | opc | (enc_imm(19, at, target) << 5) | reg.enc());
            assert(self.pos() == at + 4);
        }
    };
}

/// `TBZ`/`TBNZ` placeholder (patched later with `patch_tb`/`patch_tb_to`).
fn Tb(comptime opc: u32) type {
    return struct {
        pub fn placeholder(self: *Asm, reg: Reg, bit: u6) error{OutOfMemory}!u32 {
            assert(reg != .sp_zr);
            const at = self.pos();
            const b5: u32 = bit >> 5;
            try self.emit((b5 << 31) | opc | (@as(u32, bit & 0x1F) << 19) | reg.enc());
            assert(self.pos() == at + 4);
            return at;
        }
    };
}

/// `B`/`BL` to an already-known target.
fn BrTo(comptime opc: u32) type {
    return struct {
        pub fn emit(self: *Asm, target: u32) error{OutOfMemory}!void {
            const at = self.pos();
            assert((target & 3) == 0);
            try self.emit(opc | enc_imm(26, at, target));
            assert(self.pos() == at + 4);
        }
    };
}

/// Branch displacement in words, truncated to `bits` (14, 19 or 26) two's-complement bits.
fn enc_imm(comptime bits: u5, from_off: u32, to_off: u32) u32 {
    comptime assert(bits == 14 or bits == 19 or bits == 26);
    assert((from_off & 3) == 0);
    assert((to_off & 3) == 0);
    const words = @divExact(@as(i64, to_off) - @as(i64, from_off), 4);
    const lim: i64 = @as(i64, 1) << (bits - 1);
    assert(words >= -lim);
    assert(words < lim);
    const mask: u32 = (@as(u32, 1) << bits) - 1;
    return @as(u32, @truncate(@as(u64, @bitCast(words)))) & mask;
}

pub const Asm = struct {
    gpa: std.mem.Allocator,
    buf: std.ArrayList(u8) = .empty,

    pub fn init(gpa: std.mem.Allocator) Asm {
        comptime assert(@sizeOf(Reg) == 1);
        comptime assert(@sizeOf(Cc) == 1);
        return .{ .gpa = gpa, .buf = .empty };
    }

    pub fn deinit(self: *Asm) void {
        assert(self.buf.items.len <= self.buf.capacity);
        assert((self.buf.items.len & 3) == 0);
        self.buf.deinit(self.gpa);
    }

    pub fn pos(self: *const Asm) u32 {
        assert((self.buf.items.len & 3) == 0);
        assert(self.buf.items.len <= std.math.maxInt(u32));
        return @intCast(self.buf.items.len);
    }

    pub fn emit(self: *Asm, word: u32) error{OutOfMemory}!void {
        assert((self.buf.items.len & 3) == 0);
        const bytes: [4]u8 = @bitCast(std.mem.nativeToLittle(u32, word));
        try self.buf.appendSlice(self.gpa, &bytes);
        assert((self.buf.items.len & 3) == 0);
    }

    fn read_word(self: *const Asm, off: u32) u32 {
        assert((off & 3) == 0);
        assert(@as(usize, off) + 4 <= self.buf.items.len);
        const p: *const [4]u8 = @ptrCast(self.buf.items[off .. off + 4].ptr);
        return std.mem.littleToNative(u32, @bitCast(p.*));
    }

    fn write_word(self: *Asm, off: u32, word: u32) void {
        assert((off & 3) == 0);
        assert(@as(usize, off) + 4 <= self.buf.items.len);
        const bytes: [4]u8 = @bitCast(std.mem.nativeToLittle(u32, word));
        @memcpy(self.buf.items[off .. off + 4], &bytes);
    }

    // ---------------------------------------------------------------- control & stack pairs

    pub fn nop(self: *Asm) error{OutOfMemory}!void {
        assert((self.buf.items.len & 3) == 0);
        try self.emit(0xD503201F);
        assert(self.buf.items.len >= 4);
    }

    pub fn ret(self: *Asm) error{OutOfMemory}!void {
        assert((self.buf.items.len & 3) == 0);
        try self.emit(0xD65F03C0);
        assert(self.buf.items.len >= 4);
    }

    pub fn br(self: *Asm, rn: Reg) error{OutOfMemory}!void {
        assert(rn != .sp_zr);
        try self.emit(0xD61F0000 | (rn.enc() << 5));
        assert(self.buf.items.len >= 4);
    }

    pub fn blr(self: *Asm, rn: Reg) error{OutOfMemory}!void {
        assert(rn != .sp_zr);
        try self.emit(0xD63F0000 | (rn.enc() << 5));
        assert(self.buf.items.len >= 4);
    }

    pub fn call_abs(self: *Asm, addr: usize) error{OutOfMemory}!void {
        assert(addr != 0);
        try self.mov_ri64(.x16, addr);
        try self.blr(.x16);
        assert(self.buf.items.len >= 8);
    }

    pub const stp_pre = Pair(0xA9800000).emit;
    pub const stp_post = Pair(0xA8800000).emit;
    pub const ldp_post = Pair(0xA8C00000).emit;
    pub const stp_off = Pair(0xA9000000).emit;
    pub const ldp_off = Pair(0xA9400000).emit;

    // ---------------------------------------------------------------- moves & immediates

    pub fn mov_rr64(self: *Asm, dst: Reg, src: Reg) error{OutOfMemory}!void {
        assert(dst.enc() <= 31);
        assert(src.enc() <= 31);
        if (dst == src) return;
        if (dst == sp or src == sp) {
            try self.add_ri64(dst, src, 0);
            return;
        }
        try self.emit(0xAA0003E0 | (src.enc() << 16) | dst.enc());
        assert(self.buf.items.len >= 4);
    }

    pub fn mov_rr32(self: *Asm, dst: Reg, src: Reg) error{OutOfMemory}!void {
        assert(dst != .sp_zr);
        assert(src.enc() <= 31);
        try self.emit(0x2A0003E0 | (src.enc() << 16) | dst.enc());
        assert(self.buf.items.len >= 4);
    }

    pub const movz = MoveWide(0x52800000).emit;
    pub const movk = MoveWide(0x72800000).emit;
    pub const movn = MoveWide(0x12800000).emit;

    pub fn mov_ri32(self: *Asm, dst: Reg, imm: u32) error{OutOfMemory}!void {
        assert(dst != .sp_zr);
        const lo: u16 = @truncate(imm);
        const hi: u16 = @truncate(imm >> 16);
        if (hi == 0) {
            try self.movz(false, dst, lo, 0);
        } else if (hi == 0xFFFF) {
            try self.movn(false, dst, ~lo, 0);
        } else if (lo == 0) {
            try self.movz(false, dst, hi, 1);
        } else {
            try self.movz(false, dst, lo, 0);
            try self.movk(false, dst, hi, 1);
        }
        assert(self.buf.items.len >= 4);
    }

    pub fn mov_ri64(self: *Asm, dst: Reg, imm: u64) error{OutOfMemory}!void {
        assert(dst != .sp_zr);
        if (imm <= std.math.maxInt(u32)) {
            try self.mov_ri32(dst, @intCast(imm));
            return;
        }
        var emitted = false;
        var hw: u2 = 0;
        while (true) : (hw += 1) {
            const chunk: u16 = @truncate(imm >> (@as(u6, hw) * 16));
            if (chunk != 0) {
                if (!emitted) {
                    try self.movz(true, dst, chunk, hw);
                    emitted = true;
                } else {
                    try self.movk(true, dst, chunk, hw);
                }
            }
            if (hw == 3) break;
        }
        if (!emitted) try self.movz(true, dst, 0, 0);
        assert(self.buf.items.len >= 4);
    }

    // ---------------------------------------------------------------- loads & stores

    pub const ldr_u64 = MemOp(true, 3).emit;
    pub const str_u64 = MemOp(false, 3).emit;
    pub const ldr_u32 = MemOp(true, 2).emit;
    pub const str_u32 = MemOp(false, 2).emit;
    pub const ldrh_u = MemOp(true, 1).emit;
    pub const strh_u = MemOp(false, 1).emit;
    pub const ldrb_u = MemOp(true, 0).emit;
    pub const strb_u = MemOp(false, 0).emit;

    pub fn ldr_u32_pre(self: *Asm, dst: Reg, base: Reg, imm9_s: i9) error{OutOfMemory}!void {
        assert(dst != .sp_zr);
        assert(dst != base);
        const imm9: u32 = @as(u9, @bitCast(imm9_s));
        try self.emit(0xB8400C00 | (imm9 << 12) | (base.enc() << 5) | dst.enc());
        assert(self.buf.items.len >= 4);
    }

    pub fn str_u32_post(self: *Asm, src: Reg, base: Reg, imm9_s: i9) error{OutOfMemory}!void {
        assert(src != base or src == xzr);
        const imm9: u32 = @as(u9, @bitCast(imm9_s));
        try self.emit(0xB8000400 | (imm9 << 12) | (base.enc() << 5) | src.enc());
        assert(self.buf.items.len >= 4);
    }

    /// `LDRH Wt, [Xn, Xm, LSL #1]`
    pub const ldrh_reg_lsl1 = RegOff(0x78607800, true).emit;
    /// `LDR Wt, [Xn, Xm, LSL #2]`
    pub const ldr_reg32_lsl2 = RegOff(0xB8607800, true).emit;
    /// `LDRSW Xt, [Xn, Xm, LSL #2]`
    pub const ldrsw_reg_lsl2 = RegOff(0xB8A07800, true).emit;
    /// `STR Wt, [Xn, Xm, LSL #2]`
    pub const str_reg32_lsl2 = RegOff(0xB8207800, false).emit;
    /// `LDR Xt, [Xn, Xm, LSL #3]`
    pub const ldr_reg64_lsl3 = RegOff(0xF8607800, true).emit;
    /// `LDRB Wt, [Xn, Xm]`
    pub const ldrb_reg = RegOff(0x38606800, true).emit;
    /// `STRB Wt, [Xn, Xm]`
    pub const strb_reg = RegOff(0x38206800, false).emit;

    // ---------------------------------------------------------------- ALU (imm & reg)

    pub const add_ri64 = AddSubImm(true, false, false).emit;
    pub const sub_ri64 = AddSubImm(true, true, false).emit;
    pub const add_ri32 = AddSubImm(false, false, false).emit;
    pub const sub_ri32 = AddSubImm(false, true, false).emit;
    pub const subs_ri64 = AddSubImm(true, true, true).emit;
    pub const cmp_ri32 = AddSubImm(false, true, true).emit_cmp;
    pub const cmp_ri64 = AddSubImm(true, true, true).emit_cmp;
    pub const cmn_ri32 = AddSubImm(false, false, true).emit_cmp;
    pub const cmn_ri64 = AddSubImm(true, false, true).emit_cmp;

    pub const add_rr64 = AddSubReg(true, false, false).emit;
    pub const add_rr64_sh = AddSubReg(true, false, false).emit_sh;
    pub const sub_rr64 = AddSubReg(true, true, false).emit;
    pub const add_rr32 = AddSubReg(false, false, false).emit;
    pub const sub_rr32 = AddSubReg(false, true, false).emit;
    pub const adds_rr32 = AddSubReg(false, false, true).emit;
    pub const subs_rr32 = AddSubReg(false, true, true).emit;
    pub const cmp_rr32 = AddSubReg(false, true, true).emit_cmp;
    pub const cmp_rr64 = AddSubReg(true, true, true).emit_cmp;

    pub fn negs32(self: *Asm, dst: Reg, src: Reg) error{OutOfMemory}!void {
        assert(dst != .sp_zr);
        assert(src != .sp_zr);
        try self.emit(0x6B0003E0 | (src.enc() << 16) | dst.enc());
        assert(self.buf.items.len >= 4);
    }

    // ---------------------------------------------------------------- logical, shifts, bit ops

    pub const and_rr64 = Rrr(0x8A000000).emit;
    pub const and_rr32 = Rrr(0x0A000000).emit;
    pub const orr_rr64 = Rrr(0xAA000000).emit;
    pub const orr_rr32 = Rrr(0x2A000000).emit;
    pub const eor_rr64 = Rrr(0xCA000000).emit;
    pub const eor_rr32 = Rrr(0x4A000000).emit;
    pub const bic_rr64 = Rrr(0x8A200000).emit;
    pub const bic_rr32 = Rrr(0x0A200000).emit;

    pub fn tst_rr64(self: *Asm, rn: Reg, rm: Reg) error{OutOfMemory}!void {
        assert(rn != .sp_zr);
        assert(rm != .sp_zr);
        try self.emit(0xEA00001F | (rm.enc() << 16) | (rn.enc() << 5));
        assert(self.buf.items.len >= 4);
    }

    pub const lsl_ri64 = ShiftImm(true, true).emit;
    pub const lsr_ri64 = ShiftImm(true, false).emit;
    pub const lsl_ri32 = ShiftImm(false, true).emit;
    pub const lsr_ri32 = ShiftImm(false, false).emit;

    pub const lsl_rr64 = Rrr(0x9AC02000).emit;
    pub const lsr_rr64 = Rrr(0x9AC02400).emit;
    pub const lsl_rr32 = Rrr(0x1AC02000).emit;
    pub const lsr_rr32 = Rrr(0x1AC02400).emit;

    pub const sxtw = Rr(0x93407C00).emit;
    pub const mul32 = Rrr(0x1B007C00).emit;
    pub const mul64 = Rrr(0x9B007C00).emit;
    pub const smull = Rrr(0x9B207C00).emit;
    pub const sdiv64 = Rrr(0x9AC00C00).emit;

    /// `MSUB Xd, Xn, Xm, Xa` (`Xd = Xa - Xn * Xm`).
    pub fn msub64(self: *Asm, dst: Reg, rn: Reg, rm: Reg, ra: Reg) error{OutOfMemory}!void {
        assert(dst != .sp_zr);
        assert(rn != .sp_zr);
        assert(rm != .sp_zr);
        assert(ra != .sp_zr);
        try self.emit(0x9B008000 | (rm.enc() << 16) | (ra.enc() << 10) |
            (rn.enc() << 5) | dst.enc());
        assert(self.buf.items.len >= 4);
    }

    /// `UBFX Xd, Xn, #lsb, #width` (`(Xn >> lsb) & mask(width)`).
    pub fn ubfx64(self: *Asm, dst: Reg, src: Reg, lsb: u6, width: u7) error{OutOfMemory}!void {
        assert(dst != .sp_zr);
        assert(src != .sp_zr);
        assert(width >= 1);
        assert(@as(u32, lsb) + width <= 64);
        const imms: u32 = @as(u32, lsb) + @as(u32, width) - 1;
        try self.emit(0xD3400000 | (@as(u32, lsb) << 16) | (imms << 10) |
            (src.enc() << 5) | dst.enc());
    }

    /// `BFI Xd, Xn, #lsb, #width` (inserts `Xn[width-1:0]` into `Xd[lsb+width-1:lsb]`).
    pub fn bfi64(self: *Asm, dst: Reg, src: Reg, lsb: u6, width: u7) error{OutOfMemory}!void {
        assert(dst != .sp_zr);
        assert(src != .sp_zr);
        assert(width >= 1);
        assert(@as(u32, lsb) + width <= 64);
        const immr: u32 = (64 - @as(u32, lsb)) & 63;
        const imms: u32 = @as(u32, width) - 1;
        try self.emit(0xB3400000 | (immr << 16) | (imms << 10) | (src.enc() << 5) | dst.enc());
    }

    /// `EXTR Xd, Xhi, Xlo, #lsb` (`(Xlo >> lsb) | (Xhi << (64 - lsb))`).
    pub fn extr64(self: *Asm, dst: Reg, hi: Reg, lo: Reg, lsb: u6) error{OutOfMemory}!void {
        assert(dst != .sp_zr);
        assert(hi != .sp_zr);
        assert(lo != .sp_zr);
        try self.emit(0x93C00000 | (lo.enc() << 16) | (@as(u32, lsb) << 10) |
            (hi.enc() << 5) | dst.enc());
        assert(self.buf.items.len >= 4);
    }

    /// Hardware NEON 64-bit popcount (`dst = @popCount(src)`): `fmov d0; cnt; addv; umov`.
    pub fn popcnt64_neon(self: *Asm, dst: Reg, src: Reg) error{OutOfMemory}!void {
        assert(dst != .sp_zr);
        assert(src != .sp_zr);
        const before = self.pos();
        try self.emit(0x9E670000 | (src.enc() << 5)); // fmov d0, src
        try self.emit(0x0E205800); // cnt v0.8b, v0.8b
        try self.emit(0x0E31B800); // addv b0, v0.8b
        try self.emit(0x0E013C00 | dst.enc()); // umov w_dst, v0.b[0]
        assert(self.pos() == before + 16);
    }

    pub const rbit64 = Rr(0xDAC00000).emit;
    pub const clz64 = Rr(0xDAC01000).emit;

    pub fn cset32(self: *Asm, dst: Reg, cc: Cc) error{OutOfMemory}!void {
        assert(dst != .sp_zr);
        const inv = cc.invert();
        try self.emit(0x1A9F07E0 | (@as(u32, @backingInt(inv)) << 12) | dst.enc());
        assert(self.buf.items.len >= 4);
    }

    pub const csel32 = Csel(0x1A800000).emit;
    pub const csel64 = Csel(0x9A800000).emit;

    // ---------------------------------------------------------------- branches & patching

    pub fn b_placeholder(self: *Asm) error{OutOfMemory}!u32 {
        const at = self.pos();
        try self.emit(0x14000000);
        assert(self.pos() == at + 4);
        assert((at & 3) == 0);
        return at;
    }

    pub const b_to = BrTo(0x14000000).emit;
    pub const bl_to = BrTo(0x94000000).emit;

    pub fn patch_b(self: *Asm, at: u32) void {
        assert((at & 3) == 0);
        assert(at < self.pos());
        self.patch_b_to(at, self.pos());
    }

    pub fn patch_b_to(self: *Asm, at: u32, target: u32) void {
        const w = self.read_word(at);
        assert((w & 0x7C000000) == 0x14000000);
        assert((target & 3) == 0);
        self.write_word(at, (w & 0xFC000000) | enc_imm(26, at, target));
    }

    pub fn b_cond_placeholder(self: *Asm, cc: Cc) error{OutOfMemory}!u32 {
        const at = self.pos();
        assert(@backingInt(cc) <= 0xD);
        try self.emit(0x54000000 | @as(u32, @backingInt(cc)));
        assert(self.pos() == at + 4);
        return at;
    }

    pub fn b_cond_to(self: *Asm, cc: Cc, target: u32) error{OutOfMemory}!void {
        const at = self.pos();
        assert(@backingInt(cc) <= 0xD);
        try self.emit(0x54000000 | (enc_imm(19, at, target) << 5) | @as(u32, @backingInt(cc)));
        assert(self.pos() == at + 4);
    }

    pub const cbz_placeholder = Cb(0x34000000).placeholder;
    pub const cbnz_placeholder = Cb(0x35000000).placeholder;
    pub const cbz_to = Cb(0x34000000).to;
    pub const cbnz_to = Cb(0x35000000).to;

    pub fn patch_cond(self: *Asm, at: u32) void {
        assert((at & 3) == 0);
        assert(at < self.pos());
        self.patch_cond_to(at, self.pos());
    }

    pub fn patch_cond_to(self: *Asm, at: u32, target: u32) void {
        const w = self.read_word(at);
        const is_bcond = (w & 0xFF000010) == 0x54000000;
        const is_cb = (w & 0x7E000000) == 0x34000000;
        assert(is_bcond or is_cb);
        assert((target & 3) == 0);
        self.write_word(at, (w & 0xFF00001F) | (enc_imm(19, at, target) << 5));
    }

    pub const tbz_placeholder = Tb(0x36000000).placeholder;
    pub const tbnz_placeholder = Tb(0x37000000).placeholder;

    pub fn patch_tb(self: *Asm, at: u32) void {
        assert((at & 3) == 0);
        assert(at < self.pos());
        self.patch_tb_to(at, self.pos());
    }

    pub fn patch_tb_to(self: *Asm, at: u32, target: u32) void {
        const w = self.read_word(at);
        assert((w & 0x7E000000) == 0x36000000);
        assert((target & 3) == 0);
        self.write_word(at, (w & 0xFFF8001F) | (enc_imm(14, at, target) << 5));
    }

    pub fn adr_placeholder(self: *Asm, dst: Reg) error{OutOfMemory}!u32 {
        assert(dst != .sp_zr);
        const at = self.pos();
        try self.emit(0x10000000 | dst.enc());
        assert(self.pos() == at + 4);
        return at;
    }

    pub fn patch_adr_to(self: *Asm, at: u32, target: u32) void {
        const w = self.read_word(at);
        assert((w & 0x9F000000) == 0x10000000);
        const diff: i64 = @as(i64, target) - @as(i64, at);
        assert(diff >= -(1 << 20));
        assert(diff < (1 << 20));
        const imm21: u32 = @as(u21, @bitCast(@as(i21, @intCast(diff))));
        const immlo: u32 = imm21 & 3;
        const immhi: u32 = (imm21 >> 2) & 0x7FFFF;
        self.write_word(at, (w & 0x9F00001F) | (immlo << 29) | (immhi << 5));
    }
};

/// Unwraps one emit result and checks that the word it appended last is `want`.
fn ck(a: *Asm, emitted: error{OutOfMemory}!void, want: u32) !void {
    try emitted;
    const words: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, a.buf.items));
    try std.testing.expectEqual(want, words[words.len - 1]);
}

test "a64_asm: core instruction encodings match ARMv8-A" {
    const testing = std.testing;
    var a = Asm.init(testing.allocator);
    defer a.deinit();

    try a.stp_pre(.fp, .lr, sp, -16);
    try a.mov_rr64(.fp, sp);
    try a.mov_ri32(.x0, 0x1234);
    try a.mov_ri32(.x1, 0x12345678);
    try a.add_rr64(.x0, .x0, .x1);
    try a.ldr_u32(.x2, .x19, 16);
    try a.str_u64(.x0, .x19, 24);
    try a.ldp_post(.fp, .lr, sp, 16);
    try a.ret();

    const words: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, a.buf.items));
    try testing.expectEqual(@as(u32, 0xA9BF7BFD), words[0]); // stp x29, x30, [sp, #-16]!
    try testing.expectEqual(@as(u32, 0x910003FD), words[1]); // mov x29, sp
    try testing.expectEqual(@as(u32, 0x52824680), words[2]); // movz w0, #0x1234
    try testing.expectEqual(@as(u32, 0x528ACF01), words[3]); // movz w1, #0x5678
    try testing.expectEqual(@as(u32, 0x72A24681), words[4]); // movk w1, #0x1234, lsl #16
    try testing.expectEqual(@as(u32, 0x8B010000), words[5]); // add x0, x0, x1
    try testing.expectEqual(@as(u32, 0xB9401262), words[6]); // ldr w2, [x19, #16]
    try testing.expectEqual(@as(u32, 0xF9000E60), words[7]); // str x0, [x19, #24]
    try testing.expectEqual(@as(u32, 0xA8C17BFD), words[8]); // ldp x29, x30, [sp], #16
    try testing.expectEqual(@as(u32, 0xD65F03C0), words[9]); // ret
}

test "a64_asm: branches, shifts, bit ops, and patching" {
    const testing = std.testing;
    var a = Asm.init(testing.allocator);
    defer a.deinit();

    const j0 = try a.cbz_placeholder(true, .x0);
    const j1 = try a.b_cond_placeholder(.lt);
    const j2 = try a.tbz_placeholder(.x1, 31);
    try a.rbit64(.x2, .x0);
    try a.clz64(.x2, .x2);
    try a.cset32(.x3, .eq);
    a.patch_cond(j0);
    a.patch_cond(j1);
    a.patch_tb(j2);
    const j3 = try a.b_placeholder();
    try a.bic_rr32(.x0, .x1, .x2);
    a.patch_b(j3);
    try a.stp_post(.x9, .x10, .x8, 16);

    const words: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, a.buf.items));
    try testing.expectEqual(@as(u32, 0xB40000C0), words[0]); // cbz x0, +24 (+6 insns)
    try testing.expectEqual(@as(u32, 0x540000AB), words[1]); // b.lt +20 (+5 insns)
    try testing.expectEqual(@as(u32, 0x36F80081), words[2]); // tbz w1, #31, +16 (+4 insns)
    try testing.expectEqual(@as(u32, 0xDAC00002), words[3]); // rbit x2, x0
    try testing.expectEqual(@as(u32, 0xDAC01042), words[4]); // clz x2, x2
    try testing.expectEqual(@as(u32, 0x1A9F17E3), words[5]); // cset w3, eq (csinc w3, wzr, wzr, ne)
    try testing.expectEqual(@as(u32, 0x14000002), words[6]); // b +8 (+2 insns)
    try testing.expectEqual(@as(u32, 0x0A220020), words[7]); // bic w0, w1, w2
    try testing.expectEqual(@as(u32, 0xA8812909), words[8]); // stp x9, x10, [x8], #16
}

test "a64_asm: popcnt neon, div/msub, bitfields, overflow flags, and adr jump-table ops" {
    const testing = std.testing;
    var a = Asm.init(testing.allocator);
    defer a.deinit();

    try a.popcnt64_neon(.x3, .x5);
    try a.sdiv64(.x2, .x3, .x4);
    try a.msub64(.x5, .x2, .x4, .x3);
    try a.adds_rr32(.x1, .x2, .x3);
    try a.subs_rr32(.x1, .x2, .x3);
    try a.negs32(.x1, .x2);
    try a.ubfx64(.x1, .x2, 7, 13);
    try a.bfi64(.x1, .x2, 7, 13);
    try a.bfi64(.x1, .x2, 0, 13);
    try a.extr64(.x1, .x3, .x2, 50);
    const adr_at = try a.adr_placeholder(.x9);
    try a.ldrsw_reg_lsl2(.x0, .x9, .x1);
    try a.cmn_ri64(.x2, 5);
    try a.nop();
    a.patch_adr_to(adr_at, a.pos());

    const words: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, a.buf.items));
    try testing.expectEqual(@as(u32, 0x9E6700A0), words[0]); // fmov d0, x5
    try testing.expectEqual(@as(u32, 0x0E205800), words[1]); // cnt v0.8b, v0.8b
    try testing.expectEqual(@as(u32, 0x0E31B800), words[2]); // addv b0, v0.8b
    try testing.expectEqual(@as(u32, 0x0E013C03), words[3]); // umov w3, v0.b[0]
    try testing.expectEqual(@as(u32, 0x9AC40C62), words[4]); // sdiv x2, x3, x4
    try testing.expectEqual(@as(u32, 0x9B048C45), words[5]); // msub x5, x2, x4, x3
    try testing.expectEqual(@as(u32, 0x2B030041), words[6]); // adds w1, w2, w3
    try testing.expectEqual(@as(u32, 0x6B030041), words[7]); // subs w1, w2, w3
    try testing.expectEqual(@as(u32, 0x6B0203E1), words[8]); // negs w1, w2
    try testing.expectEqual(@as(u32, 0xD3474C41), words[9]); // ubfx x1, x2, #7, #13
    try testing.expectEqual(@as(u32, 0xB3793041), words[10]); // bfi x1, x2, #7, #13
    try testing.expectEqual(@as(u32, 0xB3403041), words[11]); // bfxil x1, x2, #0, #13
    try testing.expectEqual(@as(u32, 0x93C2C861), words[12]); // extr x1, x3, x2, #50
    try testing.expectEqual(@as(u32, 0x10000089), words[13]); // adr x9, .+16
    try testing.expectEqual(@as(u32, 0xB8A17920), words[14]); // ldrsw x0, [x9, x1, lsl #2]
    try testing.expectEqual(@as(u32, 0xB100145F), words[15]); // cmn x2, #5
}

test "a64_asm: logical, shift, mul, and csel families are byte-exact" {
    var a = Asm.init(std.testing.allocator);
    defer a.deinit();
    try ck(&a, a.and_rr64(.x1, .x2, .x3), 0x8A030041); // and x1, x2, x3
    try ck(&a, a.and_rr32(.x1, .x2, .x3), 0x0A030041); // and w1, w2, w3
    try ck(&a, a.orr_rr64(.x4, .x5, .x6), 0xAA0600A4); // orr x4, x5, x6
    try ck(&a, a.orr_rr32(.x4, .x5, .x6), 0x2A0600A4); // orr w4, w5, w6
    try ck(&a, a.eor_rr64(.x7, .x8, .x9), 0xCA090107); // eor x7, x8, x9
    try ck(&a, a.eor_rr32(.x7, .x8, .x9), 0x4A090107); // eor w7, w8, w9
    try ck(&a, a.bic_rr64(.x1, .x2, .x3), 0x8A230041); // bic x1, x2, x3
    try ck(&a, a.bic_rr32(.x1, .x2, .x3), 0x0A230041); // bic w1, w2, w3
    try ck(&a, a.lsl_rr64(.x1, .x2, .x3), 0x9AC32041); // lsl x1, x2, x3
    try ck(&a, a.lsr_rr64(.x1, .x2, .x3), 0x9AC32441); // lsr x1, x2, x3
    try ck(&a, a.lsl_rr32(.x1, .x2, .x3), 0x1AC32041); // lsl w1, w2, w3
    try ck(&a, a.lsr_rr32(.x1, .x2, .x3), 0x1AC32441); // lsr w1, w2, w3
    try ck(&a, a.mul32(.x1, .x2, .x3), 0x1B037C41); // mul w1, w2, w3
    try ck(&a, a.mul64(.x1, .x2, .x3), 0x9B037C41); // mul x1, x2, x3
    try ck(&a, a.smull(.x1, .x2, .x3), 0x9B237C41); // smull x1, w2, w3
    try ck(&a, a.sdiv64(.x1, .x2, .x3), 0x9AC30C41); // sdiv x1, x2, x3
    try ck(&a, a.sxtw(.x1, .x2), 0x93407C41); // sxtw x1, w2
    try ck(&a, a.rbit64(.x1, .x2), 0xDAC00041); // rbit x1, x2
    try ck(&a, a.clz64(.x1, .x2), 0xDAC01041); // clz x1, x2
    try ck(&a, a.lsl_ri64(.x1, .x2, 5), 0xD37BE841); // lsl x1, x2, #5
    try ck(&a, a.lsr_ri64(.x1, .x2, 63), 0xD37FFC41); // lsr x1, x2, #63
    try ck(&a, a.lsl_ri32(.x1, .x2, 31), 0x53010041); // lsl w1, w2, #31
    try ck(&a, a.lsr_ri32(.x1, .x2, 7), 0x53077C41); // lsr w1, w2, #7
    try ck(&a, a.lsl_ri64(.x3, .x4, 0), 0xAA0403E3); // mov x3, x4
    try ck(&a, a.csel32(.x1, .x2, .x3, .lt), 0x1A83B041); // csel w1, w2, w3, lt
    try ck(&a, a.csel64(.x1, .x2, .x3, .hi), 0x9A838041); // csel x1, x2, x3, hi
}

test "a64_asm: add/sub/cmp, pair, wide-move, and register-offset ld/st families are byte-exact" {
    var a = Asm.init(std.testing.allocator);
    defer a.deinit();
    try ck(&a, a.add_ri64(.x1, .x2, 12), 0x91003041); // add x1, x2, #12
    try ck(&a, a.sub_ri64(.x1, .x2, 4095), 0xD13FFC41); // sub x1, x2, #4095
    try ck(&a, a.add_ri32(.x1, .x2, 0x5000), 0x11401441); // add w1, w2, #5, lsl #12
    try ck(&a, a.sub_ri32(sp, sp, 0xFFF000), 0x517FFFFF); // sub wsp, wsp, #4095, lsl #12
    try ck(&a, a.subs_ri64(.x1, .x2, 9), 0xF1002441); // subs x1, x2, #9
    try ck(&a, a.cmp_ri32(.x1, 5), 0x7100143F); // cmp w1, #5
    try ck(&a, a.cmp_ri64(.x1, 0x3000), 0xF1400C3F); // cmp x1, #3, lsl #12
    try ck(&a, a.cmn_ri32(.x1, 5), 0x3100143F); // cmn w1, #5
    try ck(&a, a.cmn_ri64(.x1, 6), 0xB100183F); // cmn x1, #6
    try ck(&a, a.add_rr64(.x1, .x2, .x3), 0x8B030041); // add x1, x2, x3
    try ck(&a, a.add_rr64_sh(.x1, .x2, .x3, .lsl, 3), 0x8B030C41); // add x1, x2, x3, lsl #3
    try ck(&a, a.add_rr64_sh(.x1, .x2, .x3, .asr, 9), 0x8B832441); // add x1, x2, x3, asr #9
    try ck(&a, a.sub_rr64(.x1, .x2, .x3), 0xCB030041); // sub x1, x2, x3
    try ck(&a, a.add_rr32(.x1, .x2, .x3), 0x0B030041); // add w1, w2, w3
    try ck(&a, a.sub_rr32(.x1, .x2, .x3), 0x4B030041); // sub w1, w2, w3
    try ck(&a, a.adds_rr32(.x1, .x2, .x3), 0x2B030041); // adds w1, w2, w3
    try ck(&a, a.subs_rr32(.x1, .x2, .x3), 0x6B030041); // subs w1, w2, w3
    try ck(&a, a.cmp_rr32(.x1, .x2), 0x6B02003F); // cmp w1, w2
    try ck(&a, a.cmp_rr64(.x1, .x2), 0xEB02003F); // cmp x1, x2
    try ck(&a, a.stp_post(.x1, .x2, .x3, 504), 0xA89F8861); // stp x1, x2, [x3], #504
    try ck(&a, a.ldp_post(.x1, .x2, .x3, -512), 0xA8E00861); // ldp x1, x2, [x3], #-512
    try ck(&a, a.stp_off(.x1, .x2, .x3, 24), 0xA9018861); // stp x1, x2, [x3, #24]
    try ck(&a, a.ldp_off(.x1, .x2, .x3, -8), 0xA97F8861); // ldp x1, x2, [x3, #-8]
    try ck(&a, a.movz(true, .x1, 0xBEEF, 3), 0xD2F7DDE1); // movz x1, #0xbeef, lsl #48
    try ck(&a, a.movz(false, .x1, 0x1234, 1), 0x52A24681); // movz w1, #0x1234, lsl #16
    try ck(&a, a.movk(true, .x1, 0xBEEF, 2), 0xF2D7DDE1); // movk x1, #0xbeef, lsl #32
    try ck(&a, a.movk(false, .x1, 0x1234, 1), 0x72A24681); // movk w1, #0x1234, lsl #16
    try ck(&a, a.movn(true, .x1, 0x00FF, 1), 0x92A01FE1); // movn x1, #0xff, lsl #16
    try ck(&a, a.movn(false, .x1, 0x00FF, 0), 0x12801FE1); // movn w1, #0xff
    try ck(&a, a.ldrh_reg_lsl1(.x1, .x2, .x3), 0x78637841); // ldrh w1, [x2, x3, lsl #1]
    try ck(&a, a.ldr_reg32_lsl2(.x1, .x2, .x3), 0xB8637841); // ldr w1, [x2, x3, lsl #2]
    try ck(&a, a.ldrsw_reg_lsl2(.x1, .x2, .x3), 0xB8A37841); // ldrsw x1, [x2, x3, lsl #2]
    try ck(&a, a.str_reg32_lsl2(.x1, .x2, .x3), 0xB8237841); // str w1, [x2, x3, lsl #2]
    try ck(&a, a.ldr_reg64_lsl3(.x1, .x2, .x3), 0xF8637841); // ldr x1, [x2, x3, lsl #3]
    try ck(&a, a.ldrb_reg(.x1, .x2, .x3), 0x38636841); // ldrb w1, [x2, x3]
    try ck(&a, a.strb_reg(.x1, .x2, .x3), 0x38236841); // strb w1, [x2, x3]
}

test "a64_asm: cb/tb/b/bl/b.cond placeholders and targets are byte-exact" {
    var a = Asm.init(std.testing.allocator);
    defer a.deinit();

    try a.cbz_to(true, .x1, 16);
    try a.cbnz_to(false, .x2, 16);
    try a.b_to(16);
    try a.bl_to(0);
    const tbz = try a.tbz_placeholder(.x3, 40);
    const tbnz = try a.tbnz_placeholder(.x3, 5);
    const cbz = try a.cbz_placeholder(false, .x4);
    const cbnz = try a.cbnz_placeholder(true, .x5);
    try a.b_cond_to(.ge, 4);
    a.patch_tb_to(tbz, 0);
    a.patch_tb_to(tbnz, 0);
    a.patch_cond_to(cbz, 0);
    a.patch_cond_to(cbnz, 8);

    const want = [_]u32{
        0xB4000081, // cbz x1, +16
        0x35000062, // cbnz w2, +12
        0x14000002, // b +8
        0x97FFFFFD, // bl -12
        0xB647FF83, // tbz x3, #40, -16
        0x372FFF63, // tbnz w3, #5, -20
        0x34FFFF44, // cbz w4, -24
        0xB5FFFF65, // cbnz x5, -20
        0x54FFFF2A, // b.ge -28
    };
    const words: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, a.buf.items));
    try std.testing.expectEqualSlices(u32, &want, words);
}
