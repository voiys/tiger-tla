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
        assert(@intFromEnum(self) <= 15);
        return @truncate(@intFromEnum(self));
    }

    pub inline fn hi(self: Reg) u1 {
        comptime assert(@bitSizeOf(Reg) == 4);
        assert(@intFromEnum(self) <= 15);
        return @intCast(@intFromEnum(self) >> 3);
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

    fn emit_u16(self: *Asm, v: u16) error{OutOfMemory}!void {
        assert(self.buf.items.len <= self.buf.capacity);
        const bytes: [2]u8 = @bitCast(std.mem.nativeToLittle(u16, v));
        try self.buf.appendSlice(self.gpa, &bytes);
        assert(self.buf.items.len >= 2);
    }

    fn emit_u32(self: *Asm, v: u32) error{OutOfMemory}!void {
        assert(self.buf.items.len <= self.buf.capacity);
        const bytes: [4]u8 = @bitCast(std.mem.nativeToLittle(u32, v));
        try self.buf.appendSlice(self.gpa, &bytes);
        assert(self.buf.items.len >= 4);
    }

    fn emit_u64(self: *Asm, v: u64) error{OutOfMemory}!void {
        assert(self.buf.items.len <= self.buf.capacity);
        const bytes: [8]u8 = @bitCast(std.mem.nativeToLittle(u64, v));
        try self.buf.appendSlice(self.gpa, &bytes);
        assert(self.buf.items.len >= 8);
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
        assert(mod <= 3 and reg_f <= 7);
        return (@as(u8, mod) << 6) | (@as(u8, reg_f) << 3) | @as(u8, rm);
    }

    inline fn sib(scale: u2, index: u3, base: u3) u8 {
        comptime assert(@bitSizeOf(u2) + @bitSizeOf(u3) + @bitSizeOf(u3) == 8);
        assert(scale <= 3 and index <= 7);
        return (@as(u8, scale) << 6) | (@as(u8, index) << 3) | @as(u8, base);
    }

    fn emit_modrm_disp(self: *Asm, reg_f: u3, base: Reg, disp: i32) error{OutOfMemory}!void {
        assert(reg_f <= 7);
        const blo = base.lo();
        const need_sib = blo == 4;
        if (disp == 0 and blo != 5) {
            try self.emit1(modrm(0, reg_f, blo));
            if (need_sib) try self.emit1(sib(0, 4, 4));
            assert(self.buf.items.len > 0);
            return;
        }
        if (disp >= -128 and disp <= 127) {
            try self.emit1(modrm(1, reg_f, blo));
            if (need_sib) try self.emit1(sib(0, 4, 4));
            try self.emit1(@bitCast(@as(i8, @intCast(disp))));
            return;
        }
        try self.emit1(modrm(2, reg_f, blo));
        if (need_sib) try self.emit1(sib(0, 4, 4));
        try self.emit_u32(@bitCast(disp));
    }

    fn emit_modrm_sib(
        self: *Asm,
        reg_f: u3,
        base: Reg,
        index: Reg,
        scale: u2,
        disp: i32,
    ) error{OutOfMemory}!void {
        assert(index != .rsp);
        assert(reg_f <= 7);
        const blo = base.lo();
        const sb = sib(scale, index.lo(), blo);
        if (disp == 0 and blo != 5) {
            try self.emit2(modrm(0, reg_f, 4), sb);
            return;
        }
        if (disp >= -128 and disp <= 127) {
            try self.emit2(modrm(1, reg_f, 4), sb);
            try self.emit1(@bitCast(@as(i8, @intCast(disp))));
            return;
        }
        try self.emit2(modrm(2, reg_f, 4), sb);
        try self.emit_u32(@bitCast(disp));
    }

    // ---------------------------------------------------------------- stack & returns

    pub fn push_r(self: *Asm, r: Reg) error{OutOfMemory}!void {
        assert(@intFromEnum(r) <= 15);
        try self.emit_rex(0, 0, 0, r.hi(), false);
        try self.emit1(0x50 | @as(u8, r.lo()));
        assert(self.buf.items.len > 0);
    }

    pub fn pop_r(self: *Asm, r: Reg) error{OutOfMemory}!void {
        assert(@intFromEnum(r) <= 15);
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
        assert(@intFromEnum(dst) <= 15 and @intFromEnum(src) <= 15);
        if (dst == src) return;
        try self.emit_rex(1, src.hi(), 0, dst.hi(), true);
        try self.emit2(0x89, modrm(3, src.lo(), dst.lo()));
        assert(self.buf.items.len >= 3);
    }

    pub fn mov_rr32(self: *Asm, dst: Reg, src: Reg) error{OutOfMemory}!void {
        assert(@intFromEnum(dst) <= 15 and @intFromEnum(src) <= 15);
        try self.emit_rex(0, src.hi(), 0, dst.hi(), false);
        try self.emit2(0x89, modrm(3, src.lo(), dst.lo()));
        assert(self.buf.items.len >= 2);
    }

    pub fn mov_ri32(self: *Asm, dst: Reg, imm: u32) error{OutOfMemory}!void {
        assert(@intFromEnum(dst) <= 15);
        try self.emit_rex(0, 0, 0, dst.hi(), false);
        try self.emit1(0xB8 | @as(u8, dst.lo()));
        try self.emit_u32(imm);
        assert(self.buf.items.len >= 5);
    }

    pub fn cmp_mi8(self: *Asm, base: Reg, disp: i32, imm: u8) error{OutOfMemory}!void {
        assert(@intFromEnum(base) <= 15);
        try self.emit_rex(0, 0, 0, base.hi(), false);
        try self.emit1(0x80);
        try self.emit_modrm_disp(7, base, disp);
        try self.emit1(imm);
        assert(self.buf.items.len >= 3);
    }

    pub fn mov_ri64(self: *Asm, dst: Reg, imm: u64) error{OutOfMemory}!void {
        assert(@intFromEnum(dst) <= 15);
        if (imm <= std.math.maxInt(u32)) {
            try self.mov_ri32(dst, @intCast(imm));
            return;
        }
        try self.emit_rex(1, 0, 0, dst.hi(), true);
        try self.emit1(0xB8 | @as(u8, dst.lo()));
        try self.emit_u64(imm);
        assert(self.buf.items.len >= 10);
    }

    pub fn mov_rm32(self: *Asm, dst: Reg, base: Reg, disp: i32) error{OutOfMemory}!void {
        assert(@intFromEnum(dst) <= 15 and @intFromEnum(base) <= 15);
        try self.emit_rex(0, dst.hi(), 0, base.hi(), false);
        try self.emit1(0x8B);
        try self.emit_modrm_disp(dst.lo(), base, disp);
        assert(self.buf.items.len >= 2);
    }

    pub fn mov_rm64(self: *Asm, dst: Reg, base: Reg, disp: i32) error{OutOfMemory}!void {
        assert(@intFromEnum(dst) <= 15 and @intFromEnum(base) <= 15);
        try self.emit_rex(1, dst.hi(), 0, base.hi(), true);
        try self.emit1(0x8B);
        try self.emit_modrm_disp(dst.lo(), base, disp);
        assert(self.buf.items.len >= 3);
    }

    pub fn mov_rm8_zx(self: *Asm, dst: Reg, base: Reg, disp: i32) error{OutOfMemory}!void {
        assert(@intFromEnum(dst) <= 15 and @intFromEnum(base) <= 15);
        try self.emit_rex(0, dst.hi(), 0, base.hi(), false);
        try self.emit2(0x0F, 0xB6);
        try self.emit_modrm_disp(dst.lo(), base, disp);
        assert(self.buf.items.len >= 3);
    }

    pub fn mov_rm16_zx(self: *Asm, dst: Reg, base: Reg, disp: i32) error{OutOfMemory}!void {
        assert(@intFromEnum(dst) <= 15 and @intFromEnum(base) <= 15);
        try self.emit_rex(0, dst.hi(), 0, base.hi(), false);
        try self.emit2(0x0F, 0xB7);
        try self.emit_modrm_disp(dst.lo(), base, disp);
        assert(self.buf.items.len >= 3);
    }

    pub fn mov_mr32(self: *Asm, base: Reg, disp: i32, src: Reg) error{OutOfMemory}!void {
        assert(@intFromEnum(base) <= 15 and @intFromEnum(src) <= 15);
        try self.emit_rex(0, src.hi(), 0, base.hi(), false);
        try self.emit1(0x89);
        try self.emit_modrm_disp(src.lo(), base, disp);
        assert(self.buf.items.len >= 2);
    }

    pub fn mov_mr64(self: *Asm, base: Reg, disp: i32, src: Reg) error{OutOfMemory}!void {
        assert(@intFromEnum(base) <= 15 and @intFromEnum(src) <= 15);
        try self.emit_rex(1, src.hi(), 0, base.hi(), true);
        try self.emit1(0x89);
        try self.emit_modrm_disp(src.lo(), base, disp);
        assert(self.buf.items.len >= 3);
    }

    pub fn mov_mr8(self: *Asm, base: Reg, disp: i32, src: Reg) error{OutOfMemory}!void {
        assert(@intFromEnum(base) <= 15 and @intFromEnum(src) <= 15);
        try self.emit_rex(0, src.hi(), 0, base.hi(), @intFromEnum(src) >= 4);
        try self.emit1(0x88);
        try self.emit_modrm_disp(src.lo(), base, disp);
        assert(self.buf.items.len >= 2);
    }

    pub fn mov_mr16(self: *Asm, base: Reg, disp: i32, src: Reg) error{OutOfMemory}!void {
        assert(@intFromEnum(base) <= 15 and @intFromEnum(src) <= 15);
        try self.emit1(0x66);
        try self.emit_rex(0, src.hi(), 0, base.hi(), false);
        try self.emit1(0x89);
        try self.emit_modrm_disp(src.lo(), base, disp);
        assert(self.buf.items.len >= 3);
    }

    pub fn mov_mi32(self: *Asm, base: Reg, disp: i32, imm: u32) error{OutOfMemory}!void {
        assert(@intFromEnum(base) <= 15);
        try self.emit_rex(0, 0, 0, base.hi(), false);
        try self.emit1(0xC7);
        try self.emit_modrm_disp(0, base, disp);
        try self.emit_u32(imm);
        assert(self.buf.items.len >= 6);
    }

    pub fn mov_mi8(self: *Asm, base: Reg, disp: i32, imm: u8) error{OutOfMemory}!void {
        assert(@intFromEnum(base) <= 15);
        try self.emit_rex(0, 0, 0, base.hi(), false);
        try self.emit1(0xC6);
        try self.emit_modrm_disp(0, base, disp);
        try self.emit1(imm);
        assert(self.buf.items.len >= 3);
    }

    pub fn mov_mi16(self: *Asm, base: Reg, disp: i32, imm: u16) error{OutOfMemory}!void {
        assert(@intFromEnum(base) <= 15);
        try self.emit1(0x66);
        try self.emit_rex(0, 0, 0, base.hi(), false);
        try self.emit1(0xC7);
        try self.emit_modrm_disp(0, base, disp);
        try self.emit_u16(imm);
        assert(self.buf.items.len >= 5);
    }

    pub fn mov_rm32_sib(
        self: *Asm,
        dst: Reg,
        base: Reg,
        index: Reg,
        scale: u2,
        disp: i32,
    ) error{OutOfMemory}!void {
        assert(index != .rsp);
        try self.emit_rex(0, dst.hi(), index.hi(), base.hi(), false);
        try self.emit1(0x8B);
        try self.emit_modrm_sib(dst.lo(), base, index, scale, disp);
        assert(self.buf.items.len >= 3);
    }

    pub fn mov_rm64_sib(
        self: *Asm,
        dst: Reg,
        base: Reg,
        index: Reg,
        scale: u2,
        disp: i32,
    ) error{OutOfMemory}!void {
        assert(index != .rsp);
        try self.emit_rex(1, dst.hi(), index.hi(), base.hi(), true);
        try self.emit1(0x8B);
        try self.emit_modrm_sib(dst.lo(), base, index, scale, disp);
        assert(self.buf.items.len >= 4);
    }

    pub fn mov_rm8_zx_sib(
        self: *Asm,
        dst: Reg,
        base: Reg,
        index: Reg,
        scale: u2,
        disp: i32,
    ) error{OutOfMemory}!void {
        assert(index != .rsp);
        try self.emit_rex(0, dst.hi(), index.hi(), base.hi(), false);
        try self.emit2(0x0F, 0xB6);
        try self.emit_modrm_sib(dst.lo(), base, index, scale, disp);
        assert(self.buf.items.len >= 4);
    }

    pub fn mov_mr32_sib(
        self: *Asm,
        base: Reg,
        index: Reg,
        scale: u2,
        disp: i32,
        src: Reg,
    ) error{OutOfMemory}!void {
        assert(index != .rsp);
        try self.emit_rex(0, src.hi(), index.hi(), base.hi(), false);
        try self.emit1(0x89);
        try self.emit_modrm_sib(src.lo(), base, index, scale, disp);
        assert(self.buf.items.len >= 3);
    }

    pub fn mov_mi8_sib(
        self: *Asm,
        base: Reg,
        index: Reg,
        scale: u2,
        disp: i32,
        imm: u8,
    ) error{OutOfMemory}!void {
        assert(index != .rsp);
        try self.emit_rex(0, 0, index.hi(), base.hi(), false);
        try self.emit1(0xC6);
        try self.emit_modrm_sib(0, base, index, scale, disp);
        try self.emit1(imm);
        assert(self.buf.items.len >= 4);
    }

    pub fn cmp_mi32_sib(
        self: *Asm,
        base: Reg,
        index: Reg,
        scale: u2,
        disp: i32,
        imm: i32,
    ) error{OutOfMemory}!void {
        assert(index != .rsp);
        try self.emit_rex(0, 0, index.hi(), base.hi(), false);
        try self.emit1(0x81);
        try self.emit_modrm_sib(7, base, index, scale, disp);
        try self.emit_u32(@bitCast(imm));
        assert(self.buf.items.len >= 7);
    }

    pub fn alu_rm32_sib(
        self: *Asm,
        op: AluOp,
        dst: Reg,
        base: Reg,
        index: Reg,
        scale: u2,
        disp: i32,
    ) error{OutOfMemory}!void {
        assert(index != .rsp);
        try self.emit_rex(0, dst.hi(), index.hi(), base.hi(), false);
        const opcode: u8 = (@as(u8, @intFromEnum(op)) << 3) | 0x03;
        try self.emit1(opcode);
        try self.emit_modrm_sib(dst.lo(), base, index, scale, disp);
        assert(self.buf.items.len >= 3);
    }

    pub fn alu_rm64_sib(
        self: *Asm,
        op: AluOp,
        dst: Reg,
        base: Reg,
        index: Reg,
        scale: u2,
        disp: i32,
    ) error{OutOfMemory}!void {
        assert(index != .rsp);
        try self.emit_rex(1, dst.hi(), index.hi(), base.hi(), true);
        const opcode: u8 = (@as(u8, @intFromEnum(op)) << 3) | 0x03;
        try self.emit1(opcode);
        try self.emit_modrm_sib(dst.lo(), base, index, scale, disp);
        assert(self.buf.items.len >= 4);
    }

    pub fn shift_ri64(self: *Asm, op: ShiftOp, dst: Reg, count: u6) error{OutOfMemory}!void {
        assert(@intFromEnum(dst) <= 15);
        if (count == 0) return;
        try self.emit_rex(1, 0, 0, dst.hi(), true);
        try self.emit2(0xC1, modrm(3, @intFromEnum(op), dst.lo()));
        try self.emit1(count);
        assert(self.buf.items.len >= 4);
    }

    pub fn movsx_r64_r32(self: *Asm, dst: Reg, src: Reg) error{OutOfMemory}!void {
        assert(@intFromEnum(dst) <= 15 and @intFromEnum(src) <= 15);
        try self.emit_rex(1, dst.hi(), 0, src.hi(), true);
        try self.emit2(0x63, modrm(3, dst.lo(), src.lo()));
        assert(self.buf.items.len >= 3);
    }

    pub fn mov_rm32_sib_or(
        self: *Asm,
        base: Reg,
        disp: i32,
        imm: u32,
    ) error{OutOfMemory}!void {
        assert(@intFromEnum(base) <= 15);
        try self.emit_rex(0, 0, 0, base.hi(), false);
        try self.emit1(0x81);
        try self.emit_modrm_disp(1, base, disp);
        try self.emit_u32(imm);
        assert(self.buf.items.len >= 6);
    }

    pub fn mov_rm32_sib_and(
        self: *Asm,
        base: Reg,
        disp: i32,
        imm: u32,
    ) error{OutOfMemory}!void {
        assert(@intFromEnum(base) <= 15);
        try self.emit_rex(0, 0, 0, base.hi(), false);
        try self.emit1(0x81);
        try self.emit_modrm_disp(4, base, disp);
        try self.emit_u32(imm);
        assert(self.buf.items.len >= 6);
    }

    pub fn lea32(self: *Asm, dst: Reg, base: Reg, disp: i32) error{OutOfMemory}!void {
        assert(@intFromEnum(dst) <= 15 and @intFromEnum(base) <= 15);
        try self.emit_rex(0, dst.hi(), 0, base.hi(), false);
        try self.emit1(0x8D);
        try self.emit_modrm_disp(dst.lo(), base, disp);
        assert(self.buf.items.len >= 2);
    }

    pub fn lea64(self: *Asm, dst: Reg, base: Reg, disp: i32) error{OutOfMemory}!void {
        assert(@intFromEnum(dst) <= 15 and @intFromEnum(base) <= 15);
        try self.emit_rex(1, dst.hi(), 0, base.hi(), true);
        try self.emit1(0x8D);
        try self.emit_modrm_disp(dst.lo(), base, disp);
        assert(self.buf.items.len >= 3);
    }

    pub fn lea32_sib(
        self: *Asm,
        dst: Reg,
        base: Reg,
        index: Reg,
        scale: u2,
        disp: i32,
    ) error{OutOfMemory}!void {
        assert(index != .rsp);
        try self.emit_rex(0, dst.hi(), index.hi(), base.hi(), false);
        try self.emit1(0x8D);
        try self.emit_modrm_sib(dst.lo(), base, index, scale, disp);
        assert(self.buf.items.len >= 3);
    }

    pub fn lea64_sib(
        self: *Asm,
        dst: Reg,
        base: Reg,
        index: Reg,
        scale: u2,
        disp: i32,
    ) error{OutOfMemory}!void {
        assert(index != .rsp);
        try self.emit_rex(1, dst.hi(), index.hi(), base.hi(), true);
        try self.emit1(0x8D);
        try self.emit_modrm_sib(dst.lo(), base, index, scale, disp);
        assert(self.buf.items.len >= 4);
    }

    // ---------------------------------------------------------------- ALU & bit ops

    pub fn alu_rr32(self: *Asm, op: AluOp, dst: Reg, src: Reg) error{OutOfMemory}!void {
        assert(@intFromEnum(dst) <= 15 and @intFromEnum(src) <= 15);
        try self.emit_rex(0, src.hi(), 0, dst.hi(), false);
        const opcode: u8 = (@as(u8, @intFromEnum(op)) << 3) | 0x01;
        try self.emit2(opcode, modrm(3, src.lo(), dst.lo()));
        assert(self.buf.items.len >= 2);
    }

    pub fn alu_rr64(self: *Asm, op: AluOp, dst: Reg, src: Reg) error{OutOfMemory}!void {
        assert(@intFromEnum(dst) <= 15 and @intFromEnum(src) <= 15);
        try self.emit_rex(1, src.hi(), 0, dst.hi(), true);
        const opcode: u8 = (@as(u8, @intFromEnum(op)) << 3) | 0x01;
        try self.emit2(opcode, modrm(3, src.lo(), dst.lo()));
        assert(self.buf.items.len >= 3);
    }

    pub fn alu_ri32(self: *Asm, op: AluOp, dst: Reg, imm: i32) error{OutOfMemory}!void {
        assert(@intFromEnum(dst) <= 15);
        try self.emit_rex(0, 0, 0, dst.hi(), false);
        if (imm >= -128 and imm <= 127) {
            try self.emit2(0x83, modrm(3, @intFromEnum(op), dst.lo()));
            try self.emit1(@bitCast(@as(i8, @intCast(imm))));
            return;
        }
        try self.emit2(0x81, modrm(3, @intFromEnum(op), dst.lo()));
        try self.emit_u32(@bitCast(imm));
        assert(self.buf.items.len >= 6);
    }

    pub fn alu_ri64(self: *Asm, op: AluOp, dst: Reg, imm: i32) error{OutOfMemory}!void {
        assert(@intFromEnum(dst) <= 15);
        try self.emit_rex(1, 0, 0, dst.hi(), true);
        if (imm >= -128 and imm <= 127) {
            try self.emit2(0x83, modrm(3, @intFromEnum(op), dst.lo()));
            try self.emit1(@bitCast(@as(i8, @intCast(imm))));
            return;
        }
        try self.emit2(0x81, modrm(3, @intFromEnum(op), dst.lo()));
        try self.emit_u32(@bitCast(imm));
        assert(self.buf.items.len >= 7);
    }

    pub fn alu_rm32(self: *Asm, op: AluOp, dst: Reg, base: Reg, disp: i32) error{OutOfMemory}!void {
        assert(@intFromEnum(dst) <= 15 and @intFromEnum(base) <= 15);
        try self.emit_rex(0, dst.hi(), 0, base.hi(), false);
        const opcode: u8 = (@as(u8, @intFromEnum(op)) << 3) | 0x03;
        try self.emit1(opcode);
        try self.emit_modrm_disp(dst.lo(), base, disp);
        assert(self.buf.items.len >= 2);
    }

    pub fn alu_rm64(self: *Asm, op: AluOp, dst: Reg, base: Reg, disp: i32) error{OutOfMemory}!void {
        assert(@intFromEnum(dst) <= 15 and @intFromEnum(base) <= 15);
        try self.emit_rex(1, dst.hi(), 0, base.hi(), true);
        const opcode: u8 = (@as(u8, @intFromEnum(op)) << 3) | 0x03;
        try self.emit1(opcode);
        try self.emit_modrm_disp(dst.lo(), base, disp);
        assert(self.buf.items.len >= 3);
    }

    pub fn alu_mi32(self: *Asm, op: AluOp, base: Reg, disp: i32, imm: i32) error{OutOfMemory}!void {
        assert(@intFromEnum(base) <= 15);
        try self.emit_rex(0, 0, 0, base.hi(), false);
        if (imm >= -128 and imm <= 127) {
            try self.emit1(0x83);
            try self.emit_modrm_disp(@intFromEnum(op), base, disp);
            try self.emit1(@bitCast(@as(i8, @intCast(imm))));
            return;
        }
        try self.emit1(0x81);
        try self.emit_modrm_disp(@intFromEnum(op), base, disp);
        try self.emit_u32(@bitCast(imm));
        assert(self.buf.items.len >= 6);
    }

    pub fn alu_mi64(self: *Asm, op: AluOp, base: Reg, disp: i32, imm: i32) error{OutOfMemory}!void {
        assert(@intFromEnum(base) <= 15);
        try self.emit_rex(1, 0, 0, base.hi(), true);
        if (imm >= -128 and imm <= 127) {
            try self.emit1(0x83);
            try self.emit_modrm_disp(@intFromEnum(op), base, disp);
            try self.emit1(@bitCast(@as(i8, @intCast(imm))));
            return;
        }
        try self.emit1(0x81);
        try self.emit_modrm_disp(@intFromEnum(op), base, disp);
        try self.emit_u32(@bitCast(imm));
        assert(self.buf.items.len >= 7);
    }

    pub fn alu_mr64(self: *Asm, op: AluOp, base: Reg, disp: i32, src: Reg) error{OutOfMemory}!void {
        assert(@intFromEnum(base) <= 15 and @intFromEnum(src) <= 15);
        try self.emit_rex(1, src.hi(), 0, base.hi(), true);
        const opcode: u8 = (@as(u8, @intFromEnum(op)) << 3) | 0x01;
        try self.emit1(opcode);
        try self.emit_modrm_disp(src.lo(), base, disp);
        assert(self.buf.items.len >= 3);
    }

    pub fn test_rr32(self: *Asm, a: Reg, b: Reg) error{OutOfMemory}!void {
        assert(@intFromEnum(a) <= 15 and @intFromEnum(b) <= 15);
        try self.emit_rex(0, b.hi(), 0, a.hi(), false);
        try self.emit2(0x85, modrm(3, b.lo(), a.lo()));
        assert(self.buf.items.len >= 2);
    }

    pub fn test_rr64(self: *Asm, a: Reg, b: Reg) error{OutOfMemory}!void {
        assert(@intFromEnum(a) <= 15 and @intFromEnum(b) <= 15);
        try self.emit_rex(1, b.hi(), 0, a.hi(), true);
        try self.emit2(0x85, modrm(3, b.lo(), a.lo()));
        assert(self.buf.items.len >= 3);
    }

    pub fn test_ri32(self: *Asm, a: Reg, imm: u32) error{OutOfMemory}!void {
        assert(@intFromEnum(a) <= 15);
        try self.emit_rex(0, 0, 0, a.hi(), false);
        try self.emit2(0xF7, modrm(3, 0, a.lo()));
        try self.emit_u32(imm);
        assert(self.buf.items.len >= 6);
    }

    pub fn test_mr64(self: *Asm, base: Reg, disp: i32, src: Reg) error{OutOfMemory}!void {
        assert(@intFromEnum(base) <= 15 and @intFromEnum(src) <= 15);
        try self.emit_rex(1, src.hi(), 0, base.hi(), true);
        try self.emit1(0x85);
        try self.emit_modrm_disp(src.lo(), base, disp);
        assert(self.buf.items.len >= 3);
    }

    pub fn imul_rr32(self: *Asm, dst: Reg, src: Reg) error{OutOfMemory}!void {
        assert(@intFromEnum(dst) <= 15 and @intFromEnum(src) <= 15);
        try self.emit_rex(0, dst.hi(), 0, src.hi(), false);
        try self.emit2(0x0F, 0xAF);
        try self.emit1(modrm(3, dst.lo(), src.lo()));
        assert(self.buf.items.len >= 3);
    }

    pub fn imul_rri32(self: *Asm, dst: Reg, src: Reg, imm: i32) error{OutOfMemory}!void {
        assert(@intFromEnum(dst) <= 15 and @intFromEnum(src) <= 15);
        try self.emit_rex(0, dst.hi(), 0, src.hi(), false);
        if (imm >= -128 and imm <= 127) {
            try self.emit2(0x6B, modrm(3, dst.lo(), src.lo()));
            try self.emit1(@bitCast(@as(i8, @intCast(imm))));
            return;
        }
        try self.emit2(0x69, modrm(3, dst.lo(), src.lo()));
        try self.emit_u32(@bitCast(imm));
        assert(self.buf.items.len >= 6);
    }

    pub fn shift_ri32(self: *Asm, op: ShiftOp, dst: Reg, count: u5) error{OutOfMemory}!void {
        assert(@intFromEnum(dst) <= 15);
        if (count == 0) return;
        try self.emit_rex(0, 0, 0, dst.hi(), false);
        try self.emit2(0xC1, modrm(3, @intFromEnum(op), dst.lo()));
        try self.emit1(count);
        assert(self.buf.items.len >= 3);
    }

    pub fn shr_cl32(self: *Asm, dst: Reg) error{OutOfMemory}!void {
        assert(@intFromEnum(dst) <= 15);
        try self.emit_rex(0, 0, 0, dst.hi(), false);
        try self.emit2(0xD3, modrm(3, 5, dst.lo()));
        assert(self.buf.items.len >= 2);
    }

    pub fn shl_cl32(self: *Asm, dst: Reg) error{OutOfMemory}!void {
        assert(@intFromEnum(dst) <= 15);
        try self.emit_rex(0, 0, 0, dst.hi(), false);
        try self.emit2(0xD3, modrm(3, 4, dst.lo()));
        assert(self.buf.items.len >= 2);
    }

    pub fn not_r32(self: *Asm, dst: Reg) error{OutOfMemory}!void {
        assert(@intFromEnum(dst) <= 15);
        try self.emit_rex(0, 0, 0, dst.hi(), false);
        try self.emit2(0xF7, modrm(3, 2, dst.lo()));
        assert(self.buf.items.len >= 2);
    }

    pub fn shr_cl64(self: *Asm, dst: Reg) error{OutOfMemory}!void {
        assert(@intFromEnum(dst) <= 15);
        try self.emit_rex(1, 0, 0, dst.hi(), true);
        try self.emit2(0xD3, modrm(3, 5, dst.lo()));
        assert(self.buf.items.len >= 3);
    }

    pub fn shl_cl64(self: *Asm, dst: Reg) error{OutOfMemory}!void {
        assert(@intFromEnum(dst) <= 15);
        try self.emit_rex(1, 0, 0, dst.hi(), true);
        try self.emit2(0xD3, modrm(3, 4, dst.lo()));
        assert(self.buf.items.len >= 3);
    }

    pub fn not_r64(self: *Asm, dst: Reg) error{OutOfMemory}!void {
        assert(@intFromEnum(dst) <= 15);
        try self.emit_rex(1, 0, 0, dst.hi(), true);
        try self.emit2(0xF7, modrm(3, 2, dst.lo()));
        assert(self.buf.items.len >= 3);
    }

    pub fn neg_r64(self: *Asm, dst: Reg) error{OutOfMemory}!void {
        assert(@intFromEnum(dst) <= 15);
        try self.emit_rex(1, 0, 0, dst.hi(), true);
        try self.emit2(0xF7, modrm(3, 3, dst.lo()));
        assert(self.buf.items.len >= 3);
    }

    pub fn imul_rr64(self: *Asm, dst: Reg, src: Reg) error{OutOfMemory}!void {
        assert(@intFromEnum(dst) <= 15 and @intFromEnum(src) <= 15);
        try self.emit_rex(1, dst.hi(), 0, src.hi(), true);
        try self.emit2(0x0F, 0xAF);
        try self.emit1(modrm(3, dst.lo(), src.lo()));
        assert(self.buf.items.len >= 4);
    }

    pub fn bsf32(self: *Asm, dst: Reg, src: Reg) error{OutOfMemory}!void {
        assert(@intFromEnum(dst) <= 15 and @intFromEnum(src) <= 15);
        try self.emit_rex(0, dst.hi(), 0, src.hi(), false);
        try self.emit2(0x0F, 0xBC);
        try self.emit1(modrm(3, dst.lo(), src.lo()));
        assert(self.buf.items.len >= 3);
    }

    pub fn bsf64(self: *Asm, dst: Reg, src: Reg) error{OutOfMemory}!void {
        assert(@intFromEnum(dst) <= 15 and @intFromEnum(src) <= 15);
        try self.emit_rex(1, dst.hi(), 0, src.hi(), true);
        try self.emit2(0x0F, 0xBC);
        try self.emit1(modrm(3, dst.lo(), src.lo()));
        assert(self.buf.items.len >= 4);
    }

    pub fn setcc(self: *Asm, cc: Cc, dst: Reg) error{OutOfMemory}!void {
        assert(@intFromEnum(dst) <= 15);
        try self.emit_rex(0, 0, 0, dst.hi(), @intFromEnum(dst) >= 4);
        try self.emit2(0x0F, 0x90 | @as(u8, @intFromEnum(cc)));
        try self.emit1(modrm(3, 0, dst.lo()));
        assert(self.buf.items.len >= 3);
    }

    pub fn movzx_r32_r8(self: *Asm, dst: Reg, src: Reg) error{OutOfMemory}!void {
        assert(@intFromEnum(dst) <= 15 and @intFromEnum(src) <= 15);
        try self.emit_rex(0, dst.hi(), 0, src.hi(), @intFromEnum(src) >= 4);
        try self.emit2(0x0F, 0xB6);
        try self.emit1(modrm(3, dst.lo(), src.lo()));
        assert(self.buf.items.len >= 3);
    }

    pub fn cmovcc32(self: *Asm, cc: Cc, dst: Reg, src: Reg) error{OutOfMemory}!void {
        assert(@intFromEnum(dst) <= 15 and @intFromEnum(src) <= 15);
        try self.emit_rex(0, dst.hi(), 0, src.hi(), false);
        try self.emit2(0x0F, 0x40 | @as(u8, @intFromEnum(cc)));
        try self.emit1(modrm(3, dst.lo(), src.lo()));
        assert(self.buf.items.len >= 3);
    }

    // ---------------------------------------------------------------- control flow

    pub fn jmp_rel32(self: *Asm) error{OutOfMemory}!u32 {
        assert(self.buf.items.len <= std.math.maxInt(u32) - 5);
        try self.emit1(0xE9);
        const patch_pos = self.pos();
        try self.emit_u32(0);
        assert(self.pos() == patch_pos + 4);
        return patch_pos;
    }

    pub fn jcc_rel32(self: *Asm, cc: Cc) error{OutOfMemory}!u32 {
        assert(self.buf.items.len <= std.math.maxInt(u32) - 6);
        try self.emit2(0x0F, 0x80 | @as(u8, @intFromEnum(cc)));
        const patch_pos = self.pos();
        try self.emit_u32(0);
        assert(self.pos() == patch_pos + 4);
        return patch_pos;
    }

    pub fn patch_rel32(self: *Asm, patch_pos: u32, target_pos: u32) void {
        assert(@as(usize, patch_pos) + 4 <= self.buf.items.len);
        assert(target_pos <= self.buf.items.len);
        const rel: i64 = @as(i64, target_pos) - @as(i64, patch_pos + 4);
        assert(rel >= std.math.minInt(i32) and rel <= std.math.maxInt(i32));
        const bytes: [4]u8 = @bitCast(std.mem.nativeToLittle(i32, @intCast(rel)));
        @memcpy(self.buf.items[patch_pos..][0..4], &bytes);
    }

    pub fn jmp_r(self: *Asm, r: Reg) error{OutOfMemory}!void {
        assert(@intFromEnum(r) <= 15);
        try self.emit_rex(0, 0, 0, r.hi(), false);
        try self.emit2(0xFF, modrm(3, 4, r.lo()));
        assert(self.buf.items.len >= 2);
    }

    pub fn call_r(self: *Asm, r: Reg) error{OutOfMemory}!void {
        assert(@intFromEnum(r) <= 15);
        try self.emit_rex(0, 0, 0, r.hi(), false);
        try self.emit2(0xFF, modrm(3, 2, r.lo()));
        assert(self.buf.items.len >= 2);
    }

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
        try self.emit_u32(0);
        assert(self.buf.items.len == before + 5);
        return patch_pos;
    }

    pub fn rep_movsd(self: *Asm) error{OutOfMemory}!void {
        const before = self.buf.items.len;
        try self.emit2(0xF3, 0xA5);
        assert(self.buf.items.len == before + 2);
        assert(self.buf.items[before] == 0xF3);
    }

    pub fn repe_cmpsd(self: *Asm) error{OutOfMemory}!void {
        const before = self.buf.items.len;
        try self.emit2(0xF3, 0xA7);
        assert(self.buf.items.len == before + 2);
        assert(self.buf.items[before] == 0xF3);
    }

    pub fn btr_mr64(self: *Asm, base: Reg, disp: i32, bit_reg: Reg) error{OutOfMemory}!void {
        assert(@intFromEnum(base) <= 15 and @intFromEnum(bit_reg) <= 15);
        try self.emit_rex(1, bit_reg.hi(), 0, base.hi(), true);
        try self.emit2(0x0F, 0xB3);
        try self.emit_modrm_disp(bit_reg.lo(), base, disp);
        assert(self.buf.items.len >= 4);
    }

    pub fn btr_rr64(self: *Asm, dst: Reg, bit_reg: Reg) error{OutOfMemory}!void {
        assert(@intFromEnum(dst) <= 15 and @intFromEnum(bit_reg) <= 15);
        try self.emit_rex(1, bit_reg.hi(), 0, dst.hi(), true);
        try self.emit2(0x0F, 0xB3);
        try self.emit1(modrm(3, bit_reg.lo(), dst.lo()));
        assert(self.buf.items.len >= 4);
    }

    pub fn movdqu_xm(self: *Asm, xmm: u3, base: Reg, disp: i32) error{OutOfMemory}!void {
        assert(@intFromEnum(base) <= 15);
        try self.emit1(0xF3);
        try self.emit_rex(0, 0, 0, base.hi(), false);
        try self.emit2(0x0F, 0x6F);
        try self.emit_modrm_disp(xmm, base, disp);
        assert(self.buf.items.len >= 4);
    }

    pub fn movdqu_mx(self: *Asm, base: Reg, disp: i32, xmm: u3) error{OutOfMemory}!void {
        assert(@intFromEnum(base) <= 15);
        try self.emit1(0xF3);
        try self.emit_rex(0, 0, 0, base.hi(), false);
        try self.emit2(0x0F, 0x7F);
        try self.emit_modrm_disp(xmm, base, disp);
        assert(self.buf.items.len >= 4);
    }

    pub fn mov_rm16_zx_sib(
        self: *Asm,
        dst: Reg,
        base: Reg,
        index: Reg,
        scale: u2,
        disp: i32,
    ) error{OutOfMemory}!void {
        assert(index != .rsp and @intFromEnum(dst) <= 15);
        try self.emit_rex(0, dst.hi(), index.hi(), base.hi(), false);
        try self.emit2(0x0F, 0xB7);
        try self.emit_modrm_sib(dst.lo(), base, index, scale, disp);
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
}
