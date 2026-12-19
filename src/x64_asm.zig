//! Pure-Zig x86_64 machine-code assembler for the in-process native JIT.
//! Zero external dependencies; works on all hosts (for encoding tests) and emits SysV AMD64 code.
const std = @import("std");
const assert = std.debug.assert;

pub const Reg = enum(u4) {
    rax = 0,
    rcx = 1,
    rdx = 2,
    rbx = 3,
    rsp = 4,
    rbp = 5,
    rsi = 6,
    rdi = 7,
    r8 = 8,
    r9 = 9,
    r10 = 10,
    r11 = 11,
    r12 = 12,
    r13 = 13,
    r14 = 14,
    r15 = 15,

    pub inline fn lo(self: Reg) u3 {
        comptime assert(@bitSizeOf(Reg) == 4);
        assert(@backingInt(self) <= 15);
        return @truncate(@backingInt(self));
    }

    pub inline fn hi(self: Reg) u1 {
        comptime assert(@bitSizeOf(Reg) == 4);
        assert(@backingInt(self) <= 15);
        return @intCast(@backingInt(self) >> 3);
    }
};

pub const Cc = enum(u4) {
    o = 0x0,
    no = 0x1,
    b = 0x2,
    ae = 0x3,
    e = 0x4,
    ne = 0x5,
    be = 0x6,
    a = 0x7,
    s = 0x8,
    ns = 0x9,
    l = 0xC,
    ge = 0xD,
    le = 0xE,
    g = 0xF,
};

pub const AluOp = enum(u3) {
    add = 0,
    or_op = 1,
    and_op = 4,
    sub = 5,
    xor_op = 6,
    cmp = 7,
};

pub const ShiftOp = enum(u3) {
    shl = 4,
    shr = 5,
    sar = 7,
};

fn fits_i8(imm: i32) bool {
    return imm >= -128 and imm <= 127;
}

/// Register-register form (`reg_first`: ModRM `reg` is the first operand, `rm` the second).
fn Rr(comptime w: u1, comptime opc: u16, comptime reg_first: bool) type {
    return struct {
        pub fn emit(self: *Asm, x: Reg, y: Reg) error{OutOfMemory}!void {
            const at = self.pos();
            const rf: u4 = @backingInt(if (reg_first) x else y);
            try self.emit_rr(w, opc, rf, if (reg_first) y else x);
            assert(self.pos() - at >= 2);
            assert(self.pos() - at <= 15);
        }
    };
}

/// One-operand register form selected by the ModRM `reg` opcode extension `ext`.
fn Ext(comptime w: u1, comptime opc: u16, comptime ext: u4) type {
    return struct {
        pub fn emit(self: *Asm, dst: Reg) error{OutOfMemory}!void {
            const at = self.pos();
            try self.emit_rr(w, opc, ext, dst);
            assert(self.pos() - at >= 2);
            assert(self.pos() - at <= 15);
        }
    };
}

/// `shl`/`shr`/`sar` by an immediate count; a zero count emits nothing.
fn ShiftImm(comptime w: u1, Count: type) type {
    return struct {
        pub fn emit(self: *Asm, op: ShiftOp, dst: Reg, count: Count) error{OutOfMemory}!void {
            if (count == 0) return;
            const at = self.pos();
            try self.emit_rr(w, 0xC1, @backingInt(op), dst);
            try self.emit_imm(u8, count);
            assert(self.pos() - at >= 3);
            assert(self.pos() - at <= 15);
        }
    };
}

/// `[base + disp]` and `[base + index*scale + disp]` forms; `r` is the ModRM `reg` register.
fn Mem(comptime w: u1, comptime pre: u8, comptime opc: u16) type {
    return struct {
        pub fn ld(self: *Asm, r: Reg, base: Reg, disp: i32) error{OutOfMemory}!void {
            const at = self.pos();
            try self.emit_mem(w, pre, opc, @backingInt(r), base, null, 0, disp);
            assert(self.pos() - at >= 2);
            assert(self.pos() - at <= 15);
        }

        pub fn st(self: *Asm, base: Reg, disp: i32, r: Reg) error{OutOfMemory}!void {
            const at = self.pos();
            try self.emit_mem(w, pre, opc, @backingInt(r), base, null, 0, disp);
            assert(self.pos() - at >= 2);
            assert(self.pos() - at <= 15);
        }

        pub fn ld_sib(
            self: *Asm,
            r: Reg,
            base: Reg,
            index: Reg,
            scale: u2,
            disp: i32,
        ) error{OutOfMemory}!void {
            assert(index != .rsp);
            const at = self.pos();
            try self.emit_mem(w, pre, opc, @backingInt(r), base, index, scale, disp);
            assert(self.pos() - at >= 3);
        }

        pub fn st_sib(
            self: *Asm,
            base: Reg,
            index: Reg,
            scale: u2,
            disp: i32,
            r: Reg,
        ) error{OutOfMemory}!void {
            assert(index != .rsp);
            const at = self.pos();
            try self.emit_mem(w, pre, opc, @backingInt(r), base, index, scale, disp);
            assert(self.pos() - at >= 3);
        }
    };
}

/// Store of an immediate of type `Imm` to memory, opcode-extension `ext` in ModRM `reg`.
fn MemImm(
    comptime w: u1,
    comptime pre: u8,
    comptime opc: u16,
    comptime ext: u4,
    Imm: type,
) type {
    return struct {
        pub fn emit(self: *Asm, base: Reg, disp: i32, imm: Imm) error{OutOfMemory}!void {
            const at = self.pos();
            try self.emit_mem(w, pre, opc, ext, base, null, 0, disp);
            try self.emit_imm(Imm, imm);
            assert(self.pos() - at >= 2 + @sizeOf(Imm));
            assert(self.pos() - at <= 15);
        }

        pub fn emit_sib(
            self: *Asm,
            base: Reg,
            index: Reg,
            scale: u2,
            disp: i32,
            imm: Imm,
        ) error{OutOfMemory}!void {
            assert(index != .rsp);
            const at = self.pos();
            try self.emit_mem(w, pre, opc, ext, base, index, scale, disp);
            try self.emit_imm(Imm, imm);
            assert(self.pos() - at >= 3 + @sizeOf(Imm));
        }
    };
}

/// The classic `add/or/and/sub/xor/cmp` encodings in every operand form.
fn Alu(comptime w: u1) type {
    return struct {
        fn opc(op: AluOp, comptime form: u16) u16 {
            return (@as(u16, @backingInt(op)) << 3) | form;
        }

        pub fn rr(self: *Asm, op: AluOp, dst: Reg, src: Reg) error{OutOfMemory}!void {
            const at = self.pos();
            try self.emit_rr(w, opc(op, 1), @backingInt(src), dst);
            assert(self.pos() - at >= 2);
            assert(self.pos() - at <= 15);
        }

        pub fn ri(self: *Asm, op: AluOp, dst: Reg, imm: i32) error{OutOfMemory}!void {
            const at = self.pos();
            try self.emit_rr(w, @as(u16, if (fits_i8(imm)) 0x83 else 0x81), @backingInt(op), dst);
            try self.emit_simm(imm, fits_i8(imm));
            assert(self.pos() - at >= 3);
            assert(self.pos() - at <= 15);
        }

        pub fn rm(self: *Asm, op: AluOp, dst: Reg, base: Reg, disp: i32) error{OutOfMemory}!void {
            const at = self.pos();
            try self.emit_mem(w, 0, opc(op, 3), @backingInt(dst), base, null, 0, disp);
            assert(self.pos() - at >= 2);
            assert(self.pos() - at <= 15);
        }

        pub fn rm_sib(
            self: *Asm,
            op: AluOp,
            dst: Reg,
            base: Reg,
            index: Reg,
            scale: u2,
            disp: i32,
        ) error{OutOfMemory}!void {
            assert(index != .rsp);
            const at = self.pos();
            try self.emit_mem(w, 0, opc(op, 3), @backingInt(dst), base, index, scale, disp);
            assert(self.pos() - at >= 3);
        }

        pub fn mi(self: *Asm, op: AluOp, base: Reg, disp: i32, imm: i32) error{OutOfMemory}!void {
            const at = self.pos();
            const small = fits_i8(imm);
            const imm_op: u16 = if (small) 0x83 else 0x81;
            try self.emit_mem(w, 0, imm_op, @backingInt(op), base, null, 0, disp);
            try self.emit_simm(imm, small);
            assert(self.pos() - at >= 3);
            assert(self.pos() - at <= 15);
        }

        pub fn mr(self: *Asm, op: AluOp, base: Reg, disp: i32, src: Reg) error{OutOfMemory}!void {
            const at = self.pos();
            try self.emit_mem(w, 0, opc(op, 1), @backingInt(src), base, null, 0, disp);
            assert(self.pos() - at >= 2);
            assert(self.pos() - at <= 15);
        }
    };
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
        assert(self.buf.items.len <= 64 * 1024 * 1024);
        self.buf.deinit(self.gpa);
    }

    pub fn pos(self: *const Asm) u32 {
        assert(self.buf.items.len <= std.math.maxInt(u32));
        assert(self.buf.items.len <= self.buf.capacity);
        return @intCast(self.buf.items.len);
    }

    fn emit1(self: *Asm, b: u8) error{OutOfMemory}!void {
        assert(self.buf.items.len <= self.buf.capacity);
        try self.buf.append(self.gpa, b);
        assert(self.buf.items.len > 0);
    }

    fn emit2(self: *Asm, b0: u8, b1: u8) error{OutOfMemory}!void {
        assert(self.buf.items.len <= self.buf.capacity);
        try self.buf.appendSlice(self.gpa, &.{ b0, b1 });
        assert(self.buf.items.len >= 2);
    }

    /// Appends `imm` as little-endian bytes (`u8`/`i8`, `u16`, `u32`/`i32`, `u64`).
    fn emit_imm(self: *Asm, T: type, imm: T) error{OutOfMemory}!void {
        comptime assert(@sizeOf(T) == 1 or @sizeOf(T) == 2 or @sizeOf(T) == 4 or @sizeOf(T) == 8);
        assert(self.buf.items.len <= self.buf.capacity);
        const le = std.mem.nativeToLittle(T, imm);
        try self.buf.appendSlice(self.gpa, std.mem.asBytes(&le));
        assert(self.buf.items.len >= @sizeOf(T));
    }

    /// `imm` as a sign-extended 8-bit immediate when `small`, otherwise a 32-bit one.
    fn emit_simm(self: *Asm, imm: i32, small: bool) error{OutOfMemory}!void {
        assert(!small or fits_i8(imm));
        if (small) {
            try self.emit_imm(i8, @intCast(imm));
        } else {
            try self.emit_imm(i32, imm);
        }
    }

    /// One- or two-byte opcode (`0x0F xx` when `opc > 0xFF`).
    fn emit_opc(self: *Asm, opc: u16) error{OutOfMemory}!void {
        assert(opc != 0);
        if (opc > 0xFF) {
            assert((opc >> 8) == 0x0F);
            try self.emit2(@truncate(opc >> 8), @truncate(opc));
        } else {
            try self.emit1(@truncate(opc));
        }
    }

    fn emit_rex(self: *Asm, w: u1, r: u1, x: u1, b: u1, force: bool) error{OutOfMemory}!void {
        const bits: u8 = (@as(u8, w) << 3) | (@as(u8, r) << 2) | (@as(u8, x) << 1) | @as(u8, b);
        assert(bits <= 0x0F);
        if (force or bits != 0) {
            try self.emit1(0x40 | bits);
        }
        assert(self.buf.items.len <= self.buf.capacity);
    }

    inline fn modrm(mod: u2, reg_f: u3, rm: u3) u8 {
        comptime assert(@bitSizeOf(u2) + @bitSizeOf(u3) + @bitSizeOf(u3) == 8);
        assert(mod <= 3);
        assert(reg_f <= 7);
        return (@as(u8, mod) << 6) | (@as(u8, reg_f) << 3) | @as(u8, rm);
    }

    inline fn sib(scale: u2, index: u3, base: u3) u8 {
        comptime assert(@bitSizeOf(u2) + @bitSizeOf(u3) + @bitSizeOf(u3) == 8);
        assert(scale <= 3);
        assert(index <= 7);
        return (@as(u8, scale) << 6) | (@as(u8, index) << 3) | @as(u8, base);
    }

    /// ModRM, optional SIB and displacement for `[base + disp]`, or for
    /// `[base + index*scale + disp]` when `idx` is set.
    fn emit_modrm_mem(
        self: *Asm,
        reg_f: u3,
        base: Reg,
        idx: ?Reg,
        scale: u2,
        disp: i32,
    ) error{OutOfMemory}!void {
        assert(idx == null or idx.? != .rsp);
        const blo = base.lo();
        const mod: u2 = if (disp == 0 and blo != 5) 0 else if (fits_i8(disp)) 1 else 2;
        assert(mod != 0 or blo != 5);
        const need_sib = idx != null or blo == 4;
        try self.emit1(modrm(mod, reg_f, if (need_sib) 4 else blo));
        if (need_sib) {
            const index: u3 = if (idx) |i| i.lo() else 4;
            try self.emit1(sib(if (idx != null) scale else 0, index, blo));
        }
        if (mod == 1) try self.emit_imm(i8, @intCast(disp));
        if (mod == 2) try self.emit_imm(i32, disp);
    }

    /// `[pre] [REX] opc ModRM(rf, [base + idx*scale + disp])`; `rf` is a register or opcode ext.
    fn emit_mem(
        self: *Asm,
        w: u1,
        pre: u8,
        opc: u16,
        rf: u4,
        base: Reg,
        idx: ?Reg,
        scale: u2,
        disp: i32,
    ) error{OutOfMemory}!void {
        assert(idx == null or idx.? != .rsp);
        const at = self.pos();
        if (pre != 0) try self.emit1(pre);
        const x: u1 = if (idx) |i| i.hi() else 0;
        try self.emit_rex(w, @truncate(rf >> 3), x, base.hi(), w == 1);
        try self.emit_opc(opc);
        try self.emit_modrm_mem(@truncate(rf), base, idx, scale, disp);
        assert(self.pos() - at >= 2);
        assert(self.pos() - at <= 11);
    }

    /// `[REX] opc ModRM(3, rf, rm)`; `rf` is a register or opcode extension.
    fn emit_rr(self: *Asm, w: u1, opc: u16, rf: u4, rm: Reg) error{OutOfMemory}!void {
        const at = self.pos();
        try self.emit_rex(w, @truncate(rf >> 3), 0, rm.hi(), w == 1);
        try self.emit_opc(opc);
        try self.emit1(modrm(3, @truncate(rf), rm.lo()));
        assert(self.pos() - at >= 2);
        assert(self.pos() - at <= 4);
    }

    // ---------------------------------------------------------------- stack & returns

    pub fn push_r(self: *Asm, r: Reg) error{OutOfMemory}!void {
        assert(@backingInt(r) <= 15);
        try self.emit_rex(0, 0, 0, r.hi(), false);
        try self.emit1(0x50 | @as(u8, r.lo()));
        assert(self.buf.items.len > 0);
    }

    pub fn pop_r(self: *Asm, r: Reg) error{OutOfMemory}!void {
        assert(@backingInt(r) <= 15);
        try self.emit_rex(0, 0, 0, r.hi(), false);
        try self.emit1(0x58 | @as(u8, r.lo()));
        assert(self.buf.items.len > 0);
    }

    pub fn ret(self: *Asm) error{OutOfMemory}!void {
        assert(self.buf.items.len <= self.buf.capacity);
        try self.emit1(0xC3);
        assert(self.buf.items[self.buf.items.len - 1] == 0xC3);
    }

    // ---------------------------------------------------------------- moves & loads

    pub fn mov_rr64(self: *Asm, dst: Reg, src: Reg) error{OutOfMemory}!void {
        assert(@backingInt(dst) <= 15);
        assert(@backingInt(src) <= 15);
        if (dst == src) return;
        try self.emit_rr(1, 0x89, @backingInt(src), dst);
        assert(self.buf.items.len >= 3);
    }

    pub const mov_rr32 = Rr(0, 0x89, false).emit;

    pub fn mov_ri32(self: *Asm, dst: Reg, imm: u32) error{OutOfMemory}!void {
        assert(@backingInt(dst) <= 15);
        try self.emit_rex(0, 0, 0, dst.hi(), false);
        try self.emit1(0xB8 | @as(u8, dst.lo()));
        try self.emit_imm(u32, imm);
        assert(self.buf.items.len >= 5);
    }

    pub const cmp_mi8 = MemImm(0, 0, 0x80, 7, u8).emit;

    pub fn mov_ri64(self: *Asm, dst: Reg, imm: u64) error{OutOfMemory}!void {
        assert(@backingInt(dst) <= 15);
        if (imm <= std.math.maxInt(u32)) {
            try self.mov_ri32(dst, @intCast(imm));
            return;
        }
        try self.emit_rex(1, 0, 0, dst.hi(), true);
        try self.emit1(0xB8 | @as(u8, dst.lo()));
        try self.emit_imm(u64, imm);
        assert(self.buf.items.len >= 10);
    }

    pub const mov_rm32 = Mem(0, 0, 0x8B).ld;
    pub const mov_rm64 = Mem(1, 0, 0x8B).ld;
    pub const mov_rm8_zx = Mem(0, 0, 0x0FB6).ld;
    pub const mov_rm16_zx = Mem(0, 0, 0x0FB7).ld;
    pub const mov_mr32 = Mem(0, 0, 0x89).st;
    pub const mov_mr64 = Mem(1, 0, 0x89).st;
    pub const mov_mr16 = Mem(0, 0x66, 0x89).st;
    pub const mov_mi32 = MemImm(0, 0, 0xC7, 0, u32).emit;
    pub const mov_mi8 = MemImm(0, 0, 0xC6, 0, u8).emit;
    pub const mov_mi16 = MemImm(0, 0x66, 0xC7, 0, u16).emit;

    pub const mov_rm32_sib = Mem(0, 0, 0x8B).ld_sib;
    pub const mov_rm64_sib = Mem(1, 0, 0x8B).ld_sib;
    pub const mov_rm8_zx_sib = Mem(0, 0, 0x0FB6).ld_sib;
    pub const mov_rm16_zx_sib = Mem(0, 0, 0x0FB7).ld_sib;
    pub const mov_mr32_sib = Mem(0, 0, 0x89).st_sib;
    pub const mov_mi8_sib = MemImm(0, 0, 0xC6, 0, u8).emit_sib;
    pub const cmp_mi32_sib = MemImm(0, 0, 0x81, 7, i32).emit_sib;

    pub const alu_rm32_sib = Alu(0).rm_sib;
    pub const alu_rm64_sib = Alu(1).rm_sib;

    pub const shift_ri64 = ShiftImm(1, u6).emit;
    pub const movsx_r64_r32 = Rr(1, 0x63, true).emit;

    pub const lea32 = Mem(0, 0, 0x8D).ld;
    pub const lea64 = Mem(1, 0, 0x8D).ld;
    pub const lea32_sib = Mem(0, 0, 0x8D).ld_sib;
    pub const lea64_sib = Mem(1, 0, 0x8D).ld_sib;

    // ---------------------------------------------------------------- ALU & bit ops

    pub const alu_rr32 = Alu(0).rr;
    pub const alu_rr64 = Alu(1).rr;
    pub const alu_ri32 = Alu(0).ri;
    pub const alu_ri64 = Alu(1).ri;
    pub const alu_rm32 = Alu(0).rm;
    pub const alu_rm64 = Alu(1).rm;
    pub const alu_mi32 = Alu(0).mi;
    pub const alu_mi64 = Alu(1).mi;
    pub const alu_mr64 = Alu(1).mr;

    pub const test_rr32 = Rr(0, 0x85, false).emit;
    pub const test_rr64 = Rr(1, 0x85, false).emit;
    pub const test_mr64 = Mem(1, 0, 0x85).st;

    pub fn test_ri32(self: *Asm, a: Reg, imm: u32) error{OutOfMemory}!void {
        assert(@backingInt(a) <= 15);
        try self.emit_rr(0, 0xF7, 0, a);
        try self.emit_imm(u32, imm);
        assert(self.buf.items.len >= 6);
    }

    pub const imul_rr32 = Rr(0, 0x0FAF, true).emit;
    pub const imul_rr64 = Rr(1, 0x0FAF, true).emit;

    pub fn imul_rri32(self: *Asm, dst: Reg, src: Reg, imm: i32) error{OutOfMemory}!void {
        assert(@backingInt(dst) <= 15);
        assert(@backingInt(src) <= 15);
        try self.emit_rr(0, @as(u16, if (fits_i8(imm)) 0x6B else 0x69), @backingInt(dst), src);
        try self.emit_simm(imm, fits_i8(imm));
        assert(self.buf.items.len >= 3);
    }

    pub const shift_ri32 = ShiftImm(0, u5).emit;
    pub const shr_cl32 = Ext(0, 0xD3, 5).emit;
    pub const shl_cl32 = Ext(0, 0xD3, 4).emit;
    pub const not_r32 = Ext(0, 0xF7, 2).emit;
    pub const shr_cl64 = Ext(1, 0xD3, 5).emit;
    pub const shl_cl64 = Ext(1, 0xD3, 4).emit;
    pub const not_r64 = Ext(1, 0xF7, 2).emit;
    pub const neg_r64 = Ext(1, 0xF7, 3).emit;

    pub const bsf32 = Rr(0, 0x0FBC, true).emit;
    pub const bsf64 = Rr(1, 0x0FBC, true).emit;

    pub fn setcc(self: *Asm, cc: Cc, dst: Reg) error{OutOfMemory}!void {
        assert(@backingInt(dst) <= 15);
        try self.emit_rex(0, 0, 0, dst.hi(), @backingInt(dst) >= 4);
        try self.emit2(0x0F, 0x90 | @as(u8, @backingInt(cc)));
        try self.emit1(modrm(3, 0, dst.lo()));
        assert(self.buf.items.len >= 3);
    }

    pub fn movzx_r32_r8(self: *Asm, dst: Reg, src: Reg) error{OutOfMemory}!void {
        assert(@backingInt(dst) <= 15);
        assert(@backingInt(src) <= 15);
        try self.emit_rex(0, dst.hi(), 0, src.hi(), @backingInt(src) >= 4);
        try self.emit2(0x0F, 0xB6);
        try self.emit1(modrm(3, dst.lo(), src.lo()));
        assert(self.buf.items.len >= 3);
    }

    pub fn cmovcc32(self: *Asm, cc: Cc, dst: Reg, src: Reg) error{OutOfMemory}!void {
        assert(@backingInt(dst) <= 15);
        assert(@backingInt(src) <= 15);
        try self.emit_rr(0, 0x0F40 | @as(u16, @backingInt(cc)), @backingInt(dst), src);
        assert(self.buf.items.len >= 3);
    }

    pub fn cmovcc64(self: *Asm, cc: Cc, dst: Reg, src: Reg) error{OutOfMemory}!void {
        assert(@backingInt(dst) <= 15);
        assert(@backingInt(src) <= 15);
        try self.emit_rr(1, 0x0F40 | @as(u16, @backingInt(cc)), @backingInt(dst), src);
        assert(self.buf.items.len >= 4);
    }

    // ---------------------------------------------------------------- control flow

    pub fn jmp_rel32(self: *Asm) error{OutOfMemory}!u32 {
        assert(self.buf.items.len <= std.math.maxInt(u32) - 5);
        try self.emit1(0xE9);
        const patch_pos = self.pos();
        try self.emit_imm(u32, 0);
        assert(self.pos() == patch_pos + 4);
        return patch_pos;
    }

    pub fn jcc_rel32(self: *Asm, cc: Cc) error{OutOfMemory}!u32 {
        assert(self.buf.items.len <= std.math.maxInt(u32) - 6);
        try self.emit2(0x0F, 0x80 | @as(u8, @backingInt(cc)));
        const patch_pos = self.pos();
        try self.emit_imm(u32, 0);
        assert(self.pos() == patch_pos + 4);
        return patch_pos;
    }

    pub fn patch_rel32(self: *Asm, patch_pos: u32, target_pos: u32) void {
        assert(@as(usize, patch_pos) + 4 <= self.buf.items.len);
        assert(target_pos <= self.buf.items.len);
        const rel: i64 = @as(i64, target_pos) - @as(i64, patch_pos + 4);
        assert(rel >= std.math.minInt(i32));
        assert(rel <= std.math.maxInt(i32));
        const bytes: [4]u8 = @bitCast(std.mem.nativeToLittle(i32, @intCast(rel)));
        @memcpy(self.buf.items[patch_pos..][0..4], &bytes);
    }

    pub const jmp_r = Ext(0, 0xFF, 4).emit;
    pub const call_r = Ext(0, 0xFF, 2).emit;

    pub fn call_abs(self: *Asm, addr: usize) error{OutOfMemory}!void {
        assert(addr != 0);
        try self.mov_ri64(.r11, addr);
        try self.call_r(.r11);
        assert(self.buf.items.len >= 3);
    }

    pub fn call_rel32(self: *Asm) error{OutOfMemory}!u32 {
        const before = self.buf.items.len;
        assert(before <= std.math.maxInt(u32) - 5);
        try self.emit1(0xE8);
        const patch_pos = self.pos();
        try self.emit_imm(u32, 0);
        assert(self.buf.items.len == before + 5);
        return patch_pos;
    }

    pub fn repe_cmpsd(self: *Asm) error{OutOfMemory}!void {
        const before = self.buf.items.len;
        try self.emit2(0xF3, 0xA7);
        assert(self.buf.items.len == before + 2);
        assert(self.buf.items[before] == 0xF3);
    }

    pub const btr_rr64 = Rr(1, 0x0FB3, false).emit;

    pub fn movdqu_xm(self: *Asm, xmm: u3, base: Reg, disp: i32) error{OutOfMemory}!void {
        assert(@backingInt(base) <= 15);
        try self.emit_mem(0, 0xF3, 0x0F6F, xmm, base, null, 0, disp);
        assert(self.buf.items.len >= 4);
    }

    pub fn movdqu_mx(self: *Asm, base: Reg, disp: i32, xmm: u3) error{OutOfMemory}!void {
        assert(@backingInt(base) <= 15);
        try self.emit_mem(0, 0xF3, 0x0F7F, xmm, base, null, 0, disp);
        assert(self.buf.items.len >= 4);
    }
};

const testing = std.testing;

test "x64_asm encodes tricky addressing modes (r12, r13 disp0, rbp disp0, SIB)" {
    var a = Asm.init(testing.allocator);
    defer a.deinit();

    // mov eax, [r12] -> REX.B=41, 8B, ModRM(0,0,4)=04, SIB(0,4,4)=24
    try a.mov_rm32(.rax, .r12, 0);
    try testing.expectEqualSlices(u8, &.{ 0x41, 0x8B, 0x04, 0x24 }, a.buf.items);

    a.buf.clearRetainingCapacity();
    // mov eax, [r13] -> REX.B=41, 8B, ModRM(1,0,5)=45, disp8=00
    try a.mov_rm32(.rax, .r13, 0);
    try testing.expectEqualSlices(u8, &.{ 0x41, 0x8B, 0x45, 0x00 }, a.buf.items);

    a.buf.clearRetainingCapacity();
    // mov [r13], eax -> REX.B=41, 89, ModRM(1,0,5)=45, disp8=00
    try a.mov_mr32(.r13, 0, .rax);
    try testing.expectEqualSlices(u8, &.{ 0x41, 0x89, 0x45, 0x00 }, a.buf.items);

    a.buf.clearRetainingCapacity();
    // mov eax, [r15 + rax*4] -> REX.B=41, 8B, ModRM(0,0,4)=04, SIB(2,0,7)=87
    try a.mov_rm32_sib(.rax, .r15, .rax, 2, 0);
    try testing.expectEqualSlices(u8, &.{ 0x41, 0x8B, 0x04, 0x87 }, a.buf.items);

    a.buf.clearRetainingCapacity();
    // movzx edx, byte [rbp + r8*8 + 0] -> REX.X=42, 0F B6, ModRM(1,2,4)=54, SIB(3,0,5)=C5, 00
    try a.mov_rm8_zx_sib(.rdx, .rbp, .r8, 3, 0);
    try testing.expectEqualSlices(u8, &.{ 0x42, 0x0F, 0xB6, 0x54, 0xC5, 0x00 }, a.buf.items);
}

test "x64_asm encodes ALU, branches, and patch_rel32" {
    var a = Asm.init(testing.allocator);
    defer a.deinit();

    const p = try a.jcc_rel32(.b);
    try a.alu_ri32(.add, .rax, 1033);
    const target = a.pos();
    a.patch_rel32(p, target);
    // jcc is 6 bytes, add eax, 1033 is 6 bytes (81 C0 09 04 00 00) -> rel = 6
    try testing.expectEqual(@as(u32, 12), target);
    try testing.expectEqualSlices(u8, &.{ 0x0F, 0x82, 0x06, 0x00, 0x00, 0x00 }, a.buf.items[0..6]);
    try testing.expectEqualSlices(u8, &.{ 0x81, 0xC0, 0x09, 0x04, 0x00, 0x00 }, a.buf.items[6..12]);

    a.buf.clearRetainingCapacity();
    try a.shl_cl32(.rdx);
    try a.not_r32(.rdx);
    try testing.expectEqualSlices(u8, &.{ 0xD3, 0xE2, 0xF7, 0xD2 }, a.buf.items);

    a.buf.clearRetainingCapacity();
    // movdqu xmm0, [r12 + 16] -> F3 41 0F 6F 44 24 10
    try a.movdqu_xm(0, .r12, 16);
    try testing.expectEqualSlices(
        u8,
        &.{ 0xF3, 0x41, 0x0F, 0x6F, 0x44, 0x24, 0x10 },
        a.buf.items,
    );
    a.buf.clearRetainingCapacity();
    // movdqu [rdi], xmm0 -> F3 0F 7F 07
    try a.movdqu_mx(.rdi, 0, 0);
    try testing.expectEqualSlices(u8, &.{ 0xF3, 0x0F, 0x7F, 0x07 }, a.buf.items);

    a.buf.clearRetainingCapacity();
    // bsf rcx, rax -> 48 0F BC C8; btr r8, rax -> 49 0F B3 C0
    try a.bsf64(.rcx, .rax);
    try a.btr_rr64(.r8, .rax);
    try testing.expectEqualSlices(
        u8,
        &.{ 0x48, 0x0F, 0xBC, 0xC8, 0x49, 0x0F, 0xB3, 0xC0 },
        a.buf.items,
    );

    a.buf.clearRetainingCapacity();
    // cmovb r9, r10 -> 4D 0F 42 CA; cmovae rax, rcx -> 48 0F 43 C1
    try a.cmovcc64(.b, .r9, .r10);
    try a.cmovcc64(.ae, .rax, .rcx);
    try testing.expectEqualSlices(
        u8,
        &.{ 0x4D, 0x0F, 0x42, 0xCA, 0x48, 0x0F, 0x43, 0xC1 },
        a.buf.items,
    );
}

/// Unwraps one emit result and checks the emitted bytes equal the space-separated hex `hex`.
fn ckx(a: *Asm, emitted: error{OutOfMemory}!void, hex: []const u8) !void {
    try emitted;
    var want: [16]u8 = @splat(0);
    const n = (hex.len + 1) / 3;
    for (0..n) |i| want[i] = try std.fmt.parseInt(u8, hex[i * 3 ..][0..2], 16);
    try testing.expectEqualSlices(u8, want[0..n], a.buf.items);
    a.buf.clearRetainingCapacity();
}

test "x64_asm: reg-reg, one-operand, and shift families are byte-exact" {
    var a = Asm.init(testing.allocator);
    defer a.deinit();
    try ckx(&a, a.mov_rr32(.r9, .rax), "41 89 C1");
    try ckx(&a, a.mov_rr64(.rbx, .r10), "4C 89 D3");
    try ckx(&a, a.test_rr32(.rcx, .r8), "44 85 C1");
    try ckx(&a, a.test_rr64(.r9, .rdx), "49 85 D1");
    try ckx(&a, a.imul_rr32(.rcx, .r11), "41 0F AF CB");
    try ckx(&a, a.imul_rr64(.r12, .rdx), "4C 0F AF E2");
    try ckx(&a, a.bsf32(.rcx, .r9), "41 0F BC C9");
    try ckx(&a, a.movsx_r64_r32(.r9, .rcx), "4C 63 C9");
    try ckx(&a, a.cmovcc32(.l, .rcx, .r9), "41 0F 4C C9");
    try ckx(&a, a.test_ri32(.rbx, 0x12345678), "F7 C3 78 56 34 12");
    try ckx(&a, a.imul_rri32(.rcx, .r9, 7), "41 6B C9 07");
    try ckx(&a, a.imul_rri32(.rcx, .rdx, 1000), "69 CA E8 03 00 00");
    try ckx(&a, a.shr_cl32(.r9), "41 D3 E9");
    try ckx(&a, a.shl_cl64(.rcx), "48 D3 E1");
    try ckx(&a, a.shr_cl64(.r12), "49 D3 EC");
    try ckx(&a, a.not_r32(.rbx), "F7 D3");
    try ckx(&a, a.not_r64(.r14), "49 F7 D6");
    try ckx(&a, a.neg_r64(.rcx), "48 F7 D9");
    try ckx(&a, a.jmp_r(.r9), "41 FF E1");
    try ckx(&a, a.call_r(.rbx), "FF D3");
    try ckx(&a, a.shift_ri64(.shl, .rcx, 5), "48 C1 E1 05");
    try ckx(&a, a.shift_ri64(.shr, .r9, 63), "49 C1 E9 3F");
    try ckx(&a, a.shift_ri64(.sar, .rbx, 2), "48 C1 FB 02");
    try ckx(&a, a.shift_ri32(.shl, .rcx, 31), "C1 E1 1F");
    try ckx(&a, a.shift_ri32(.sar, .r10, 3), "41 C1 FA 03");
}

test "x64_asm: ALU families are byte-exact" {
    var a = Asm.init(testing.allocator);
    defer a.deinit();
    try ckx(&a, a.alu_rr32(.add, .rcx, .r9), "44 01 C9");
    try ckx(&a, a.alu_rr64(.xor_op, .r8, .rbx), "49 31 D8");
    try ckx(&a, a.alu_rr64(.cmp, .rcx, .rdx), "48 39 D1");
    try ckx(&a, a.alu_ri32(.sub, .rcx, 100), "83 E9 64");
    try ckx(&a, a.alu_ri32(.and_op, .r9, -5), "41 83 E1 FB");
    try ckx(&a, a.alu_ri32(.or_op, .rbx, 0x1000), "81 CB 00 10 00 00");
    try ckx(&a, a.alu_ri64(.add, .r12, 128), "49 81 C4 80 00 00 00");
    try ckx(&a, a.alu_ri64(.cmp, .rcx, -129), "48 81 F9 7F FF FF FF");
    try ckx(&a, a.alu_ri64(.sub, .rdx, -128), "48 83 EA 80");
    try ckx(&a, a.alu_rm32(.add, .rcx, .rbx, 8), "03 4B 08");
    try ckx(&a, a.alu_rm32(.cmp, .r9, .r13, 0), "45 3B 4D 00");
    try ckx(&a, a.alu_rm64(.sub, .rdx, .r12, 0x100), "49 2B 94 24 00 01 00 00");
    try ckx(&a, a.alu_mi32(.add, .rbx, 4, 1), "83 43 04 01");
    try ckx(&a, a.alu_mi32(.cmp, .r12, 0, 1000), "41 81 3C 24 E8 03 00 00");
    try ckx(&a, a.alu_mi64(.sub, .r9, -8, 16), "49 83 69 F8 10");
    try ckx(&a, a.alu_mi64(.and_op, .rcx, 0x200, 0x7FFF), "48 81 A1 00 02 00 00 FF 7F 00 00");
    try ckx(&a, a.alu_mr64(.add, .rbx, 16, .r9), "4C 01 4B 10");
    try ckx(&a, a.alu_mr64(.xor_op, .r13, 0, .rcx), "49 31 4D 00");
}

test "x64_asm: disp, imm-store, and SIB memory families are byte-exact" {
    var a = Asm.init(testing.allocator);
    defer a.deinit();
    try ckx(&a, a.mov_rm32(.rbx, .rax, 8), "8B 58 08");
    try ckx(&a, a.mov_rm32(.r9, .rsp, 0x1000), "44 8B 8C 24 00 10 00 00");
    try ckx(&a, a.mov_rm64(.r10, .r12, -4), "4D 8B 54 24 FC");
    try ckx(&a, a.mov_rm64(.rcx, .rbp, 0), "48 8B 4D 00");
    try ckx(&a, a.mov_rm8_zx(.r9, .rbx, 3), "44 0F B6 4B 03");
    try ckx(&a, a.mov_rm16_zx(.rcx, .r13, 0), "41 0F B7 4D 00");
    try ckx(&a, a.mov_mr32(.rbx, 12, .r9), "44 89 4B 0C");
    try ckx(&a, a.mov_mr64(.r12, 0x80, .rcx), "49 89 8C 24 80 00 00 00");
    try ckx(&a, a.mov_mr16(.rbx, 2, .r9), "66 44 89 4B 02");
    try ckx(&a, a.mov_mr16(.rax, 0, .rcx), "66 89 08");
    try ckx(&a, a.lea32(.rcx, .rbx, 0x10), "8D 4B 10");
    try ckx(&a, a.lea64(.r9, .r12, 0), "4D 8D 0C 24");
    try ckx(&a, a.test_mr64(.rbx, 8, .r9), "4C 85 4B 08");
    try ckx(&a, a.mov_mi32(.rbx, 8, 0xDEADBEEF), "C7 43 08 EF BE AD DE");
    try ckx(&a, a.mov_mi32(.r12, 0, 1), "41 C7 04 24 01 00 00 00");
    try ckx(&a, a.mov_mi8(.r9, 0x80, 0xAB), "41 C6 81 80 00 00 00 AB");
    try ckx(&a, a.mov_mi16(.rbx, 2, 0x1234), "66 C7 43 02 34 12");
    try ckx(&a, a.mov_mi16(.r13, 0, 7), "66 41 C7 45 00 07 00");
    try ckx(&a, a.cmp_mi8(.r9, 4, 0x7F), "41 80 79 04 7F");
    try ckx(&a, a.mov_rm32_sib(.r9, .r13, .r10, 3, 0x1000), "47 8B 8C D5 00 10 00 00");
    try ckx(&a, a.mov_rm64_sib(.rcx, .rbx, .r12, 1, 8), "4A 8B 4C 63 08");
    try ckx(&a, a.mov_rm64_sib(.r8, .rbp, .rax, 0, 0), "4C 8B 44 05 00");
    try ckx(&a, a.mov_rm16_zx_sib(.rdx, .r9, .rcx, 1, 0), "41 0F B7 14 49");
    try ckx(&a, a.mov_mr32_sib(.rbx, .rcx, 2, 4, .r9), "44 89 4C 8B 04");
    try ckx(&a, a.mov_mi8_sib(.r12, .rcx, 0, 1, 0x55), "41 C6 44 0C 01 55");
    try ckx(&a, a.cmp_mi32_sib(.rbx, .r9, 2, 0, 1000), "42 81 3C 8B E8 03 00 00");
    try ckx(&a, a.lea32_sib(.rcx, .rbx, .rdx, 3, 0), "8D 0C D3");
    try ckx(&a, a.lea64_sib(.r9, .r12, .r13, 2, 0x100), "4F 8D 8C AC 00 01 00 00");
    try ckx(&a, a.alu_rm32_sib(.add, .rcx, .rbx, .r9, 2, 0), "42 03 0C 8B");
    try ckx(&a, a.alu_rm64_sib(.cmp, .r9, .r13, .rdx, 3, 8), "4D 3B 4C D5 08");
    try ckx(&a, a.mov_ri32(.r9, 0xCAFEF00D), "41 B9 0D F0 FE CA");
    try ckx(&a, a.mov_ri64(.r10, 0x1122334455667788), "49 BA 88 77 66 55 44 33 22 11");
    try ckx(&a, a.movdqu_xm(2, .r12, 0x20), "F3 41 0F 6F 54 24 20");
    try ckx(&a, a.movdqu_mx(.rbx, 0x100, 7), "F3 0F 7F BB 00 01 00 00");
}
