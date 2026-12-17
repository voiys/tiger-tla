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

    fn enc_pair_imm7(imm_bytes: i32) u32 {
        assert(@mod(imm_bytes, 8) == 0);
        const scaled = @divExact(imm_bytes, 8);
        assert(scaled >= -64 and scaled <= 63);
        return @as(u32, @as(u7, @bitCast(@as(i7, @intCast(scaled)))));
    }

    pub fn stp_pre(self: *Asm, rt1: Reg, rt2: Reg, base: Reg, imm: i32) error{OutOfMemory}!void {
        assert(rt1 != .sp_zr and rt2 != .sp_zr);
        const imm7 = enc_pair_imm7(imm);
        const w = 0xA9800000 | (imm7 << 15) | (rt2.enc() << 10) | (base.enc() << 5) | rt1.enc();
        try self.emit(w);
        assert(self.buf.items.len >= 4);
    }

    pub fn stp_post(self: *Asm, rt1: Reg, rt2: Reg, base: Reg, imm: i32) error{OutOfMemory}!void {
        assert(rt1 != .sp_zr and rt2 != .sp_zr);
        const imm7 = enc_pair_imm7(imm);
        const w = 0xA8800000 | (imm7 << 15) | (rt2.enc() << 10) | (base.enc() << 5) | rt1.enc();
        try self.emit(w);
        assert(self.buf.items.len >= 4);
    }

    pub fn ldp_post(self: *Asm, rt1: Reg, rt2: Reg, base: Reg, imm: i32) error{OutOfMemory}!void {
        assert(rt1 != .sp_zr and rt2 != .sp_zr);
        const imm7 = enc_pair_imm7(imm);
        const w = 0xA8C00000 | (imm7 << 15) | (rt2.enc() << 10) | (base.enc() << 5) | rt1.enc();
        try self.emit(w);
        assert(self.buf.items.len >= 4);
    }

    pub fn stp_off(self: *Asm, rt1: Reg, rt2: Reg, base: Reg, imm: i32) error{OutOfMemory}!void {
        assert(rt1 != .sp_zr and rt2 != .sp_zr);
        const imm7 = enc_pair_imm7(imm);
        const w = 0xA9000000 | (imm7 << 15) | (rt2.enc() << 10) | (base.enc() << 5) | rt1.enc();
        try self.emit(w);
        assert(self.buf.items.len >= 4);
    }

    pub fn ldp_off(self: *Asm, rt1: Reg, rt2: Reg, base: Reg, imm: i32) error{OutOfMemory}!void {
        assert(rt1 != .sp_zr and rt2 != .sp_zr);
        const imm7 = enc_pair_imm7(imm);
        const w = 0xA9400000 | (imm7 << 15) | (rt2.enc() << 10) | (base.enc() << 5) | rt1.enc();
        try self.emit(w);
        assert(self.buf.items.len >= 4);
    }

    // ---------------------------------------------------------------- moves & immediates

    pub fn mov_rr64(self: *Asm, dst: Reg, src: Reg) error{OutOfMemory}!void {
        assert(dst.enc() <= 31 and src.enc() <= 31);
        if (dst == src) return;
        if (dst == sp or src == sp) {
            try self.add_ri64(dst, src, 0);
            return;
        }
        try self.emit(0xAA0003E0 | (src.enc() << 16) | dst.enc());
        assert(self.buf.items.len >= 4);
    }

    pub fn mov_rr32(self: *Asm, dst: Reg, src: Reg) error{OutOfMemory}!void {
        assert(dst != .sp_zr and src.enc() <= 31);
        try self.emit(0x2A0003E0 | (src.enc() << 16) | dst.enc());
        assert(self.buf.items.len >= 4);
    }

    pub fn movz(self: *Asm, is64: bool, dst: Reg, imm16: u16, hw: u2) error{OutOfMemory}!void {
        assert(dst != .sp_zr);
        assert(is64 or hw < 2);
        const sf: u32 = if (is64) 1 else 0;
        const w = (sf << 31) | 0x52800000 | (@as(u32, hw) << 21) |
            (@as(u32, imm16) << 5) | dst.enc();
        try self.emit(w);
    }

    pub fn movk(self: *Asm, is64: bool, dst: Reg, imm16: u16, hw: u2) error{OutOfMemory}!void {
        assert(dst != .sp_zr);
        assert(is64 or hw < 2);
        const sf: u32 = if (is64) 1 else 0;
        const w = (sf << 31) | 0x72800000 | (@as(u32, hw) << 21) |
            (@as(u32, imm16) << 5) | dst.enc();
        try self.emit(w);
    }

    pub fn movn(self: *Asm, is64: bool, dst: Reg, imm16: u16, hw: u2) error{OutOfMemory}!void {
        assert(dst != .sp_zr);
        assert(is64 or hw < 2);
        const sf: u32 = if (is64) 1 else 0;
        const w = (sf << 31) | 0x12800000 | (@as(u32, hw) << 21) |
            (@as(u32, imm16) << 5) | dst.enc();
        try self.emit(w);
    }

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

    pub fn ldr_u64(self: *Asm, dst: Reg, base: Reg, off: i32) error{OutOfMemory}!void {
        assert(dst != .sp_zr);
        if (off >= 0 and (off & 7) == 0 and off <= 32760) {
            const imm12: u32 = @intCast(@divExact(off, 8));
            try self.emit(0xF9400000 | (imm12 << 10) | (base.enc() << 5) | dst.enc());
            return;
        }
        assert(off >= -256 and off <= 255);
        const imm9: u32 = @as(u9, @bitCast(@as(i9, @intCast(off))));
        try self.emit(0xF8400000 | (imm9 << 12) | (base.enc() << 5) | dst.enc());
    }

    pub fn str_u64(self: *Asm, src: Reg, base: Reg, off: i32) error{OutOfMemory}!void {
        assert(src.enc() <= 31 and base.enc() <= 31);
        if (off >= 0 and (off & 7) == 0 and off <= 32760) {
            const imm12: u32 = @intCast(@divExact(off, 8));
            try self.emit(0xF9000000 | (imm12 << 10) | (base.enc() << 5) | src.enc());
            return;
        }
        assert(off >= -256 and off <= 255);
        const imm9: u32 = @as(u9, @bitCast(@as(i9, @intCast(off))));
        try self.emit(0xF8000000 | (imm9 << 12) | (base.enc() << 5) | src.enc());
    }

    pub fn ldr_u32(self: *Asm, dst: Reg, base: Reg, off: i32) error{OutOfMemory}!void {
        assert(dst != .sp_zr);
        if (off >= 0 and (off & 3) == 0 and off <= 16380) {
            const imm12: u32 = @intCast(@divExact(off, 4));
            try self.emit(0xB9400000 | (imm12 << 10) | (base.enc() << 5) | dst.enc());
            return;
        }
        assert(off >= -256 and off <= 255);
        const imm9: u32 = @as(u9, @bitCast(@as(i9, @intCast(off))));
        try self.emit(0xB8400000 | (imm9 << 12) | (base.enc() << 5) | dst.enc());
    }

    pub fn str_u32(self: *Asm, src: Reg, base: Reg, off: i32) error{OutOfMemory}!void {
        assert(src.enc() <= 31 and base.enc() <= 31);
        if (off >= 0 and (off & 3) == 0 and off <= 16380) {
            const imm12: u32 = @intCast(@divExact(off, 4));
            try self.emit(0xB9000000 | (imm12 << 10) | (base.enc() << 5) | src.enc());
            return;
        }
        assert(off >= -256 and off <= 255);
        const imm9: u32 = @as(u9, @bitCast(@as(i9, @intCast(off))));
        try self.emit(0xB8000000 | (imm9 << 12) | (base.enc() << 5) | src.enc());
    }

    pub fn ldrh_u(self: *Asm, dst: Reg, base: Reg, off: i32) error{OutOfMemory}!void {
        assert(dst != .sp_zr);
        if (off >= 0 and (off & 1) == 0 and off <= 8190) {
            const imm12: u32 = @intCast(@divExact(off, 2));
            try self.emit(0x79400000 | (imm12 << 10) | (base.enc() << 5) | dst.enc());
            return;
        }
        assert(off >= -256 and off <= 255);
        const imm9: u32 = @as(u9, @bitCast(@as(i9, @intCast(off))));
        try self.emit(0x78400000 | (imm9 << 12) | (base.enc() << 5) | dst.enc());
    }

    pub fn strh_u(self: *Asm, src: Reg, base: Reg, off: i32) error{OutOfMemory}!void {
        assert(src.enc() <= 31 and base.enc() <= 31);
        if (off >= 0 and (off & 1) == 0 and off <= 8190) {
            const imm12: u32 = @intCast(@divExact(off, 2));
            try self.emit(0x79000000 | (imm12 << 10) | (base.enc() << 5) | src.enc());
            return;
        }
        assert(off >= -256 and off <= 255);
        const imm9: u32 = @as(u9, @bitCast(@as(i9, @intCast(off))));
        try self.emit(0x78000000 | (imm9 << 12) | (base.enc() << 5) | src.enc());
    }

    pub fn ldrb_u(self: *Asm, dst: Reg, base: Reg, off: i32) error{OutOfMemory}!void {
        assert(dst != .sp_zr);
        if (off >= 0 and off <= 4095) {
            const imm12: u32 = @intCast(off);
            try self.emit(0x39400000 | (imm12 << 10) | (base.enc() << 5) | dst.enc());
            return;
        }
        assert(off >= -256 and off <= 255);
        const imm9: u32 = @as(u9, @bitCast(@as(i9, @intCast(off))));
        try self.emit(0x38400000 | (imm9 << 12) | (base.enc() << 5) | dst.enc());
    }

    pub fn strb_u(self: *Asm, src: Reg, base: Reg, off: i32) error{OutOfMemory}!void {
        assert(src.enc() <= 31 and base.enc() <= 31);
        if (off >= 0 and off <= 4095) {
            const imm12: u32 = @intCast(off);
            try self.emit(0x39000000 | (imm12 << 10) | (base.enc() << 5) | src.enc());
            return;
        }
        assert(off >= -256 and off <= 255);
        const imm9: u32 = @as(u9, @bitCast(@as(i9, @intCast(off))));
        try self.emit(0x38000000 | (imm9 << 12) | (base.enc() << 5) | src.enc());
    }

    pub fn ldr_u32_pre(self: *Asm, dst: Reg, base: Reg, imm9_s: i9) error{OutOfMemory}!void {
        assert(dst != .sp_zr and dst != base);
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
    pub fn ldrh_reg_lsl1(self: *Asm, dst: Reg, base: Reg, idx: Reg) error{OutOfMemory}!void {
        assert(dst != .sp_zr and idx != .sp_zr);
        try self.emit(0x78607800 | (idx.enc() << 16) | (base.enc() << 5) | dst.enc());
        assert(self.buf.items.len >= 4);
    }

    /// `LDR Wt, [Xn, Xm, LSL #2]`
    pub fn ldr_reg32_lsl2(self: *Asm, dst: Reg, base: Reg, idx: Reg) error{OutOfMemory}!void {
        assert(dst != .sp_zr and idx != .sp_zr);
        try self.emit(0xB8607800 | (idx.enc() << 16) | (base.enc() << 5) | dst.enc());
        assert(self.buf.items.len >= 4);
    }

    /// `LDRSW Xt, [Xn, Xm, LSL #2]`
    pub fn ldrsw_reg_lsl2(self: *Asm, dst: Reg, base: Reg, idx: Reg) error{OutOfMemory}!void {
        assert(dst != .sp_zr and idx != .sp_zr);
        try self.emit(0xB8A07800 | (idx.enc() << 16) | (base.enc() << 5) | dst.enc());
        assert(self.buf.items.len >= 4);
    }

    /// `STR Wt, [Xn, Xm, LSL #2]`
    pub fn str_reg32_lsl2(self: *Asm, src: Reg, base: Reg, idx: Reg) error{OutOfMemory}!void {
        assert(idx != .sp_zr);
        try self.emit(0xB8207800 | (idx.enc() << 16) | (base.enc() << 5) | src.enc());
        assert(self.buf.items.len >= 4);
    }

    /// `LDR Xt, [Xn, Xm, LSL #3]`
    pub fn ldr_reg64_lsl3(self: *Asm, dst: Reg, base: Reg, idx: Reg) error{OutOfMemory}!void {
        assert(dst != .sp_zr and idx != .sp_zr);
        try self.emit(0xF8607800 | (idx.enc() << 16) | (base.enc() << 5) | dst.enc());
        assert(self.buf.items.len >= 4);
    }

    /// `LDRB Wt, [Xn, Xm]`
    pub fn ldrb_reg(self: *Asm, dst: Reg, base: Reg, idx: Reg) error{OutOfMemory}!void {
        assert(dst != .sp_zr and idx != .sp_zr);
        try self.emit(0x38606800 | (idx.enc() << 16) | (base.enc() << 5) | dst.enc());
        assert(self.buf.items.len >= 4);
    }

    /// `STRB Wt, [Xn, Xm]`
    pub fn strb_reg(self: *Asm, src: Reg, base: Reg, idx: Reg) error{OutOfMemory}!void {
        assert(idx != .sp_zr);
        try self.emit(0x38206800 | (idx.enc() << 16) | (base.enc() << 5) | src.enc());
        assert(self.buf.items.len >= 4);
    }

    // ---------------------------------------------------------------- ALU (imm & reg)

    fn emit_addsub_imm(
        self: *Asm,
        is64: bool,
        is_sub: bool,
        set_flags: bool,
        dst: Reg,
        src: Reg,
        imm: u32,
    ) error{OutOfMemory}!void {
        const sf: u32 = if (is64) 1 else 0;
        const op: u32 = if (is_sub) 1 else 0;
        const s: u32 = if (set_flags) 1 else 0;
        var sh: u32 = 0;
        var imm12: u32 = imm;
        if (imm > 4095) {
            assert((imm & 0xFFF) == 0 and (imm >> 12) <= 4095);
            sh = 1;
            imm12 = imm >> 12;
        }
        assert(imm12 <= 4095);
        try self.emit((sf << 31) | (op << 30) | (s << 29) | 0x11000000 |
            (sh << 22) | (imm12 << 10) | (src.enc() << 5) | dst.enc());
        assert(self.buf.items.len >= 4);
    }

    pub fn add_ri64(self: *Asm, dst: Reg, src: Reg, imm: u32) error{OutOfMemory}!void {
        assert(imm <= 0xFFF000);
        try self.emit_addsub_imm(true, false, false, dst, src, imm);
        assert(self.buf.items.len >= 4);
    }

    pub fn sub_ri64(self: *Asm, dst: Reg, src: Reg, imm: u32) error{OutOfMemory}!void {
        assert(imm <= 0xFFF000);
        try self.emit_addsub_imm(true, true, false, dst, src, imm);
        assert(self.buf.items.len >= 4);
    }

    pub fn add_ri32(self: *Asm, dst: Reg, src: Reg, imm: u32) error{OutOfMemory}!void {
        assert(imm <= 0xFFF000);
        try self.emit_addsub_imm(false, false, false, dst, src, imm);
        assert(self.buf.items.len >= 4);
    }

    pub fn sub_ri32(self: *Asm, dst: Reg, src: Reg, imm: u32) error{OutOfMemory}!void {
        assert(imm <= 0xFFF000);
        try self.emit_addsub_imm(false, true, false, dst, src, imm);
        assert(self.buf.items.len >= 4);
    }

    pub fn subs_ri64(self: *Asm, dst: Reg, src: Reg, imm: u32) error{OutOfMemory}!void {
        assert(imm <= 0xFFF000);
        try self.emit_addsub_imm(true, true, true, dst, src, imm);
        assert(self.buf.items.len >= 4);
    }

    pub fn cmp_ri32(self: *Asm, src: Reg, imm: u32) error{OutOfMemory}!void {
        assert(imm <= 0xFFF000);
        try self.emit_addsub_imm(false, true, true, xzr, src, imm);
        assert(self.buf.items.len >= 4);
    }

    pub fn cmp_ri64(self: *Asm, src: Reg, imm: u32) error{OutOfMemory}!void {
        assert(imm <= 0xFFF000);
        try self.emit_addsub_imm(true, true, true, xzr, src, imm);
        assert(self.buf.items.len >= 4);
    }

    pub fn cmn_ri32(self: *Asm, src: Reg, imm: u32) error{OutOfMemory}!void {
        assert(imm <= 0xFFF000);
        try self.emit_addsub_imm(false, false, true, xzr, src, imm);
        assert(self.buf.items.len >= 4);
    }

    pub fn cmn_ri64(self: *Asm, src: Reg, imm: u32) error{OutOfMemory}!void {
        assert(imm <= 0xFFF000);
        try self.emit_addsub_imm(true, false, true, xzr, src, imm);
        assert(self.buf.items.len >= 4);
    }

    fn emit_addsub_reg(
        self: *Asm,
        is64: bool,
        is_sub: bool,
        set_flags: bool,
        dst: Reg,
        rn: Reg,
        rm: Reg,
        sh: Shift,
        amt: u6,
    ) error{OutOfMemory}!void {
        assert(is64 or amt < 32);
        assert(rn != .sp_zr and rm != .sp_zr);
        const sf: u32 = if (is64) 1 else 0;
        const op: u32 = if (is_sub) 1 else 0;
        const s: u32 = if (set_flags) 1 else 0;
        try self.emit((sf << 31) | (op << 30) | (s << 29) | 0x0B000000 |
            (@as(u32, @backingInt(sh)) << 22) | (rm.enc() << 16) |
            (@as(u32, amt) << 10) | (rn.enc() << 5) | dst.enc());
    }

    pub fn add_rr64(self: *Asm, dst: Reg, rn: Reg, rm: Reg) error{OutOfMemory}!void {
        assert(dst != .sp_zr);
        try self.emit_addsub_reg(true, false, false, dst, rn, rm, .lsl, 0);
        assert(self.buf.items.len >= 4);
    }

    pub fn add_rr64_sh(
        self: *Asm,
        dst: Reg,
        rn: Reg,
        rm: Reg,
        sh: Shift,
        amt: u6,
    ) error{OutOfMemory}!void {
        assert(dst != .sp_zr);
        try self.emit_addsub_reg(true, false, false, dst, rn, rm, sh, amt);
        assert(self.buf.items.len >= 4);
    }

    pub fn sub_rr64(self: *Asm, dst: Reg, rn: Reg, rm: Reg) error{OutOfMemory}!void {
        assert(dst != .sp_zr);
        try self.emit_addsub_reg(true, true, false, dst, rn, rm, .lsl, 0);
        assert(self.buf.items.len >= 4);
    }

    pub fn add_rr32(self: *Asm, dst: Reg, rn: Reg, rm: Reg) error{OutOfMemory}!void {
        assert(dst != .sp_zr);
        try self.emit_addsub_reg(false, false, false, dst, rn, rm, .lsl, 0);
        assert(self.buf.items.len >= 4);
    }

    pub fn sub_rr32(self: *Asm, dst: Reg, rn: Reg, rm: Reg) error{OutOfMemory}!void {
        assert(dst != .sp_zr);
        try self.emit_addsub_reg(false, true, false, dst, rn, rm, .lsl, 0);
        assert(self.buf.items.len >= 4);
    }

    pub fn adds_rr32(self: *Asm, dst: Reg, rn: Reg, rm: Reg) error{OutOfMemory}!void {
        assert(dst != .sp_zr);
        try self.emit_addsub_reg(false, false, true, dst, rn, rm, .lsl, 0);
        assert(self.buf.items.len >= 4);
    }

    pub fn subs_rr32(self: *Asm, dst: Reg, rn: Reg, rm: Reg) error{OutOfMemory}!void {
        assert(dst != .sp_zr);
        try self.emit_addsub_reg(false, true, true, dst, rn, rm, .lsl, 0);
        assert(self.buf.items.len >= 4);
    }

    pub fn cmp_rr32(self: *Asm, rn: Reg, rm: Reg) error{OutOfMemory}!void {
        assert(rn != .sp_zr and rm != .sp_zr);
        try self.emit_addsub_reg(false, true, true, xzr, rn, rm, .lsl, 0);
        assert(self.buf.items.len >= 4);
    }

    pub fn cmp_rr64(self: *Asm, rn: Reg, rm: Reg) error{OutOfMemory}!void {
        assert(rn != .sp_zr and rm != .sp_zr);
        try self.emit_addsub_reg(true, true, true, xzr, rn, rm, .lsl, 0);
        assert(self.buf.items.len >= 4);
    }

    pub fn negs32(self: *Asm, dst: Reg, src: Reg) error{OutOfMemory}!void {
        assert(dst != .sp_zr and src != .sp_zr);
        try self.emit(0x6B0003E0 | (src.enc() << 16) | dst.enc());
        assert(self.buf.items.len >= 4);
    }

    // ---------------------------------------------------------------- logical, shifts, bit ops

    pub fn and_rr64(self: *Asm, dst: Reg, rn: Reg, rm: Reg) error{OutOfMemory}!void {
        assert(dst != .sp_zr and rn != .sp_zr and rm != .sp_zr);
        try self.emit(0x8A000000 | (rm.enc() << 16) | (rn.enc() << 5) | dst.enc());
        assert(self.buf.items.len >= 4);
    }

    pub fn and_rr32(self: *Asm, dst: Reg, rn: Reg, rm: Reg) error{OutOfMemory}!void {
        assert(dst != .sp_zr and rn != .sp_zr and rm != .sp_zr);
        try self.emit(0x0A000000 | (rm.enc() << 16) | (rn.enc() << 5) | dst.enc());
        assert(self.buf.items.len >= 4);
    }

    pub fn orr_rr64(self: *Asm, dst: Reg, rn: Reg, rm: Reg) error{OutOfMemory}!void {
        assert(dst != .sp_zr and rn != .sp_zr and rm != .sp_zr);
        try self.emit(0xAA000000 | (rm.enc() << 16) | (rn.enc() << 5) | dst.enc());
        assert(self.buf.items.len >= 4);
    }

    pub fn orr_rr32(self: *Asm, dst: Reg, rn: Reg, rm: Reg) error{OutOfMemory}!void {
        assert(dst != .sp_zr and rn != .sp_zr and rm != .sp_zr);
        try self.emit(0x2A000000 | (rm.enc() << 16) | (rn.enc() << 5) | dst.enc());
        assert(self.buf.items.len >= 4);
    }

    pub fn eor_rr64(self: *Asm, dst: Reg, rn: Reg, rm: Reg) error{OutOfMemory}!void {
        assert(dst != .sp_zr and rn != .sp_zr and rm != .sp_zr);
        try self.emit(0xCA000000 | (rm.enc() << 16) | (rn.enc() << 5) | dst.enc());
        assert(self.buf.items.len >= 4);
    }

    pub fn eor_rr32(self: *Asm, dst: Reg, rn: Reg, rm: Reg) error{OutOfMemory}!void {
        assert(dst != .sp_zr and rn != .sp_zr and rm != .sp_zr);
        try self.emit(0x4A000000 | (rm.enc() << 16) | (rn.enc() << 5) | dst.enc());
        assert(self.buf.items.len >= 4);
    }

    pub fn bic_rr64(self: *Asm, dst: Reg, rn: Reg, rm: Reg) error{OutOfMemory}!void {
        assert(dst != .sp_zr and rn != .sp_zr and rm != .sp_zr);
        try self.emit(0x8A200000 | (rm.enc() << 16) | (rn.enc() << 5) | dst.enc());
        assert(self.buf.items.len >= 4);
    }

    pub fn bic_rr32(self: *Asm, dst: Reg, rn: Reg, rm: Reg) error{OutOfMemory}!void {
        assert(dst != .sp_zr and rn != .sp_zr and rm != .sp_zr);
        try self.emit(0x0A200000 | (rm.enc() << 16) | (rn.enc() << 5) | dst.enc());
        assert(self.buf.items.len >= 4);
    }

    pub fn tst_rr64(self: *Asm, rn: Reg, rm: Reg) error{OutOfMemory}!void {
        assert(rn != .sp_zr and rm != .sp_zr);
        try self.emit(0xEA00001F | (rm.enc() << 16) | (rn.enc() << 5));
        assert(self.buf.items.len >= 4);
    }

    pub fn lsl_ri64(self: *Asm, dst: Reg, src: Reg, amt: u6) error{OutOfMemory}!void {
        assert(dst != .sp_zr and src != .sp_zr);
        if (amt == 0) return self.mov_rr64(dst, src);
        const immr: u32 = @as(u32, 64) - @as(u32, amt);
        const imms: u32 = @as(u32, 63) - @as(u32, amt);
        try self.emit(0xD3400000 | (immr << 16) | (imms << 10) | (src.enc() << 5) | dst.enc());
        assert(self.buf.items.len >= 4);
    }

    pub fn lsr_ri64(self: *Asm, dst: Reg, src: Reg, amt: u6) error{OutOfMemory}!void {
        assert(dst != .sp_zr and src != .sp_zr);
        if (amt == 0) return self.mov_rr64(dst, src);
        try self.emit(0xD340FC00 | (@as(u32, amt) << 16) | (src.enc() << 5) | dst.enc());
        assert(self.buf.items.len >= 4);
    }

    pub fn lsl_ri32(self: *Asm, dst: Reg, src: Reg, amt: u5) error{OutOfMemory}!void {
        assert(dst != .sp_zr and src != .sp_zr);
        if (amt == 0) return self.mov_rr32(dst, src);
        const immr: u32 = @as(u32, 32) - @as(u32, amt);
        const imms: u32 = @as(u32, 31) - @as(u32, amt);
        try self.emit(0x53000000 | (immr << 16) | (imms << 10) | (src.enc() << 5) | dst.enc());
        assert(self.buf.items.len >= 4);
    }

    pub fn lsr_ri32(self: *Asm, dst: Reg, src: Reg, amt: u5) error{OutOfMemory}!void {
        assert(dst != .sp_zr and src != .sp_zr);
        if (amt == 0) return self.mov_rr32(dst, src);
        try self.emit(0x53007C00 | (@as(u32, amt) << 16) | (src.enc() << 5) | dst.enc());
        assert(self.buf.items.len >= 4);
    }

    pub fn lsl_rr64(self: *Asm, dst: Reg, rn: Reg, rm: Reg) error{OutOfMemory}!void {
        assert(dst != .sp_zr and rn != .sp_zr and rm != .sp_zr);
        try self.emit(0x9AC02000 | (rm.enc() << 16) | (rn.enc() << 5) | dst.enc());
        assert(self.buf.items.len >= 4);
    }

    pub fn lsr_rr64(self: *Asm, dst: Reg, rn: Reg, rm: Reg) error{OutOfMemory}!void {
        assert(dst != .sp_zr and rn != .sp_zr and rm != .sp_zr);
        try self.emit(0x9AC02400 | (rm.enc() << 16) | (rn.enc() << 5) | dst.enc());
        assert(self.buf.items.len >= 4);
    }

    pub fn lsl_rr32(self: *Asm, dst: Reg, rn: Reg, rm: Reg) error{OutOfMemory}!void {
        assert(dst != .sp_zr and rn != .sp_zr and rm != .sp_zr);
        try self.emit(0x1AC02000 | (rm.enc() << 16) | (rn.enc() << 5) | dst.enc());
        assert(self.buf.items.len >= 4);
    }

    pub fn lsr_rr32(self: *Asm, dst: Reg, rn: Reg, rm: Reg) error{OutOfMemory}!void {
        assert(dst != .sp_zr and rn != .sp_zr and rm != .sp_zr);
        try self.emit(0x1AC02400 | (rm.enc() << 16) | (rn.enc() << 5) | dst.enc());
        assert(self.buf.items.len >= 4);
    }

    pub fn sxtw(self: *Asm, dst: Reg, src: Reg) error{OutOfMemory}!void {
        assert(dst != .sp_zr and src != .sp_zr);
        try self.emit(0x93407C00 | (src.enc() << 5) | dst.enc());
        assert(self.buf.items.len >= 4);
    }

    pub fn mul32(self: *Asm, dst: Reg, rn: Reg, rm: Reg) error{OutOfMemory}!void {
        assert(dst != .sp_zr and rn != .sp_zr and rm != .sp_zr);
        try self.emit(0x1B007C00 | (rm.enc() << 16) | (rn.enc() << 5) | dst.enc());
        assert(self.buf.items.len >= 4);
    }

    pub fn mul64(self: *Asm, dst: Reg, rn: Reg, rm: Reg) error{OutOfMemory}!void {
        assert(dst != .sp_zr and rn != .sp_zr and rm != .sp_zr);
        try self.emit(0x9B007C00 | (rm.enc() << 16) | (rn.enc() << 5) | dst.enc());
        assert(self.buf.items.len >= 4);
    }

    pub fn smull(self: *Asm, dst: Reg, rn: Reg, rm: Reg) error{OutOfMemory}!void {
        assert(dst != .sp_zr and rn != .sp_zr and rm != .sp_zr);
        try self.emit(0x9B207C00 | (rm.enc() << 16) | (rn.enc() << 5) | dst.enc());
        assert(self.buf.items.len >= 4);
    }

    pub fn sdiv64(self: *Asm, dst: Reg, rn: Reg, rm: Reg) error{OutOfMemory}!void {
        assert(dst != .sp_zr and rn != .sp_zr and rm != .sp_zr);
        try self.emit(0x9AC00C00 | (rm.enc() << 16) | (rn.enc() << 5) | dst.enc());
        assert(self.buf.items.len >= 4);
    }

    /// `MSUB Xd, Xn, Xm, Xa` (`Xd = Xa - Xn * Xm`).
    pub fn msub64(self: *Asm, dst: Reg, rn: Reg, rm: Reg, ra: Reg) error{OutOfMemory}!void {
        assert(dst != .sp_zr and rn != .sp_zr and rm != .sp_zr and ra != .sp_zr);
        try self.emit(0x9B008000 | (rm.enc() << 16) | (ra.enc() << 10) |
            (rn.enc() << 5) | dst.enc());
        assert(self.buf.items.len >= 4);
    }

    /// `UBFX Xd, Xn, #lsb, #width` (`(Xn >> lsb) & mask(width)`).
    pub fn ubfx64(self: *Asm, dst: Reg, src: Reg, lsb: u6, width: u7) error{OutOfMemory}!void {
        assert(dst != .sp_zr and src != .sp_zr);
        assert(width >= 1 and @as(u32, lsb) + width <= 64);
        const imms: u32 = @as(u32, lsb) + @as(u32, width) - 1;
        try self.emit(0xD3400000 | (@as(u32, lsb) << 16) | (imms << 10) |
            (src.enc() << 5) | dst.enc());
    }

    /// `BFI Xd, Xn, #lsb, #width` (inserts `Xn[width-1:0]` into `Xd[lsb+width-1:lsb]`).
    pub fn bfi64(self: *Asm, dst: Reg, src: Reg, lsb: u6, width: u7) error{OutOfMemory}!void {
        assert(dst != .sp_zr and src != .sp_zr);
        assert(width >= 1 and @as(u32, lsb) + width <= 64);
        const immr: u32 = (64 - @as(u32, lsb)) & 63;
        const imms: u32 = @as(u32, width) - 1;
        try self.emit(0xB3400000 | (immr << 16) | (imms << 10) | (src.enc() << 5) | dst.enc());
    }

    /// `EXTR Xd, Xhi, Xlo, #lsb` (`(Xlo >> lsb) | (Xhi << (64 - lsb))`).
    pub fn extr64(self: *Asm, dst: Reg, hi: Reg, lo: Reg, lsb: u6) error{OutOfMemory}!void {
        assert(dst != .sp_zr and hi != .sp_zr and lo != .sp_zr);
        try self.emit(0x93C00000 | (lo.enc() << 16) | (@as(u32, lsb) << 10) |
            (hi.enc() << 5) | dst.enc());
        assert(self.buf.items.len >= 4);
    }

    /// Hardware NEON 64-bit popcount (`dst = @popCount(src)`): `fmov d0; cnt; addv; umov`.
    pub fn popcnt64_neon(self: *Asm, dst: Reg, src: Reg) error{OutOfMemory}!void {
        assert(dst != .sp_zr and src != .sp_zr);
        const before = self.pos();
        try self.emit(0x9E670000 | (src.enc() << 5)); // fmov d0, src
        try self.emit(0x0E205800); // cnt v0.8b, v0.8b
        try self.emit(0x0E31B800); // addv b0, v0.8b
        try self.emit(0x0E013C00 | dst.enc()); // umov w_dst, v0.b[0]
        assert(self.pos() == before + 16);
    }

    pub fn rbit64(self: *Asm, dst: Reg, src: Reg) error{OutOfMemory}!void {
        assert(dst != .sp_zr and src != .sp_zr);
        try self.emit(0xDAC00000 | (src.enc() << 5) | dst.enc());
        assert(self.buf.items.len >= 4);
    }

    pub fn clz64(self: *Asm, dst: Reg, src: Reg) error{OutOfMemory}!void {
        assert(dst != .sp_zr and src != .sp_zr);
        try self.emit(0xDAC01000 | (src.enc() << 5) | dst.enc());
        assert(self.buf.items.len >= 4);
    }

    pub fn cset32(self: *Asm, dst: Reg, cc: Cc) error{OutOfMemory}!void {
        assert(dst != .sp_zr);
        const inv = cc.invert();
        try self.emit(0x1A9F07E0 | (@as(u32, @backingInt(inv)) << 12) | dst.enc());
        assert(self.buf.items.len >= 4);
    }

    pub fn csel32(self: *Asm, dst: Reg, rn: Reg, rm: Reg, cc: Cc) error{OutOfMemory}!void {
        assert(dst != .sp_zr and rn != .sp_zr and rm != .sp_zr);
        try self.emit(0x1A800000 | (rm.enc() << 16) |
            (@as(u32, @backingInt(cc)) << 12) | (rn.enc() << 5) | dst.enc());
        assert(self.buf.items.len >= 4);
    }

    pub fn csel64(self: *Asm, dst: Reg, rn: Reg, rm: Reg, cc: Cc) error{OutOfMemory}!void {
        assert(dst != .sp_zr and rn != .sp_zr and rm != .sp_zr);
        try self.emit(0x9A800000 | (rm.enc() << 16) |
            (@as(u32, @backingInt(cc)) << 12) | (rn.enc() << 5) | dst.enc());
        assert(self.buf.items.len >= 4);
    }

    // ---------------------------------------------------------------- branches & patching

    fn enc_imm26(from_off: u32, to_off: u32) u32 {
        assert((from_off & 3) == 0 and (to_off & 3) == 0);
        const diff: i64 = @as(i64, to_off) - @as(i64, from_off);
        const words = @divExact(diff, 4);
        assert(words >= -(1 << 25) and words < (1 << 25));
        return @as(u32, @as(u26, @bitCast(@as(i26, @intCast(words)))));
    }

    fn enc_imm19(from_off: u32, to_off: u32) u32 {
        assert((from_off & 3) == 0 and (to_off & 3) == 0);
        const diff: i64 = @as(i64, to_off) - @as(i64, from_off);
        const words = @divExact(diff, 4);
        assert(words >= -(1 << 18) and words < (1 << 18));
        return @as(u32, @as(u19, @bitCast(@as(i19, @intCast(words)))));
    }

    fn enc_imm14(from_off: u32, to_off: u32) u32 {
        assert((from_off & 3) == 0 and (to_off & 3) == 0);
        const diff: i64 = @as(i64, to_off) - @as(i64, from_off);
        const words = @divExact(diff, 4);
        assert(words >= -(1 << 13) and words < (1 << 13));
        return @as(u32, @as(u14, @bitCast(@as(i14, @intCast(words)))));
    }

    pub fn b_placeholder(self: *Asm) error{OutOfMemory}!u32 {
        const at = self.pos();
        try self.emit(0x14000000);
        assert(self.pos() == at + 4);
        assert((at & 3) == 0);
        return at;
    }

    pub fn b_to(self: *Asm, target: u32) error{OutOfMemory}!void {
        const at = self.pos();
        assert((target & 3) == 0);
        try self.emit(0x14000000 | enc_imm26(at, target));
        assert(self.pos() == at + 4);
    }

    pub fn bl_to(self: *Asm, target: u32) error{OutOfMemory}!void {
        const at = self.pos();
        assert((target & 3) == 0);
        try self.emit(0x94000000 | enc_imm26(at, target));
        assert(self.pos() == at + 4);
    }

    pub fn patch_b(self: *Asm, at: u32) void {
        assert((at & 3) == 0);
        assert(at < self.pos());
        self.patch_b_to(at, self.pos());
    }

    pub fn patch_b_to(self: *Asm, at: u32, target: u32) void {
        const w = self.read_word(at);
        assert((w & 0x7C000000) == 0x14000000);
        assert((target & 3) == 0);
        self.write_word(at, (w & 0xFC000000) | enc_imm26(at, target));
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
        try self.emit(0x54000000 | (enc_imm19(at, target) << 5) | @as(u32, @backingInt(cc)));
        assert(self.pos() == at + 4);
    }

    pub fn cbz_placeholder(self: *Asm, is64: bool, reg: Reg) error{OutOfMemory}!u32 {
        assert(reg != .sp_zr);
        const at = self.pos();
        const sf: u32 = if (is64) 1 else 0;
        try self.emit((sf << 31) | 0x34000000 | reg.enc());
        assert(self.pos() == at + 4);
        return at;
    }

    pub fn cbnz_placeholder(self: *Asm, is64: bool, reg: Reg) error{OutOfMemory}!u32 {
        assert(reg != .sp_zr);
        const at = self.pos();
        const sf: u32 = if (is64) 1 else 0;
        try self.emit((sf << 31) | 0x35000000 | reg.enc());
        assert(self.pos() == at + 4);
        return at;
    }

    pub fn cbz_to(self: *Asm, is64: bool, reg: Reg, target: u32) error{OutOfMemory}!void {
        assert(reg != .sp_zr);
        const at = self.pos();
        const sf: u32 = if (is64) 1 else 0;
        try self.emit((sf << 31) | 0x34000000 | (enc_imm19(at, target) << 5) | reg.enc());
        assert(self.pos() == at + 4);
    }

    pub fn cbnz_to(self: *Asm, is64: bool, reg: Reg, target: u32) error{OutOfMemory}!void {
        assert(reg != .sp_zr);
        const at = self.pos();
        const sf: u32 = if (is64) 1 else 0;
        try self.emit((sf << 31) | 0x35000000 | (enc_imm19(at, target) << 5) | reg.enc());
        assert(self.pos() == at + 4);
    }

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
        self.write_word(at, (w & 0xFF00001F) | (enc_imm19(at, target) << 5));
    }

    pub fn tbz_placeholder(self: *Asm, reg: Reg, bit: u6) error{OutOfMemory}!u32 {
        assert(reg != .sp_zr);
        const at = self.pos();
        const b5: u32 = @as(u32, bit >> 5);
        const b40: u32 = @as(u32, bit & 0x1F);
        try self.emit((b5 << 31) | 0x36000000 | (b40 << 19) | reg.enc());
        assert(self.pos() == at + 4);
        return at;
    }

    pub fn tbnz_placeholder(self: *Asm, reg: Reg, bit: u6) error{OutOfMemory}!u32 {
        assert(reg != .sp_zr);
        const at = self.pos();
        const b5: u32 = @as(u32, bit >> 5);
        const b40: u32 = @as(u32, bit & 0x1F);
        try self.emit((b5 << 31) | 0x37000000 | (b40 << 19) | reg.enc());
        assert(self.buf.items.len >= 4);
        return at;
    }

    pub fn patch_tb(self: *Asm, at: u32) void {
        assert((at & 3) == 0);
        assert(at < self.pos());
        self.patch_tb_to(at, self.pos());
    }

    pub fn patch_tb_to(self: *Asm, at: u32, target: u32) void {
        const w = self.read_word(at);
        assert((w & 0x7E000000) == 0x36000000);
        assert((target & 3) == 0);
        self.write_word(at, (w & 0xFFF8001F) | (enc_imm14(at, target) << 5));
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
        assert(diff >= -(1 << 20) and diff < (1 << 20));
        const imm21: u32 = @as(u21, @bitCast(@as(i21, @intCast(diff))));
        const immlo: u32 = imm21 & 3;
        const immhi: u32 = (imm21 >> 2) & 0x7FFFF;
        self.write_word(at, (w & 0x9F00001F) | (immlo << 29) | (immhi << 5));
    }
};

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
