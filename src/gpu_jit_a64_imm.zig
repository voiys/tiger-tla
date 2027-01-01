//! AArch64 64-bit bitmask (logical immediate) `N:immr:imms` encoder, decoder, and emitters.
//! Pure value logic; usable on every host for exhaustive encoding/decoding tests.

const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const a64 = @import("a64_asm.zig");
const common = @import("gpu_jit_common.zig");
const jit_common = @import("jit_common.zig");

const Asm = a64.Asm;
const Reg = a64.Reg;
const Error = common.Error;

pub const LogicalImm = struct {
    n: u1,
    immr: u6,
    imms: u6,

    pub inline fn bits(self: LogicalImm) u32 {
        assert(self.n == 1 or self.imms < 62);
        return (@as(u32, self.n) << 22) | (@as(u32, self.immr) << 16) | (@as(u32, self.imms) << 10);
    }
};

/// Encodes a 64-bit value as an AArch64 logical immediate (`N:immr:imms`), or `null` if not
/// representable (all-zeros, all-ones, or not a single rotated run of 1s repeating over size
/// 2, 4, 8, 16, 32, or 64).
pub fn encode_logical_imm64(val: u64) ?LogicalImm {
    if (val == 0 or val == std.math.maxInt(u64)) return null;
    var size: u32 = 64;
    while (size > 2) {
        const half: u32 = size >> 1;
        const hmask: u64 = (@as(u64, 1) << @intCast(half)) - 1;
        if ((val & hmask) != ((val >> @intCast(half)) & hmask)) break;
        size = half;
    }
    const emask: u64 = if (size == 64)
        std.math.maxInt(u64)
    else
        (@as(u64, 1) << @intCast(size)) - 1;
    const elem: u64 = val & emask;
    const ones: u32 = @popCount(elem);
    assert(ones >= 1);
    assert(ones < size);
    const start: u32 = find_run_start(elem, emask, size, ones) orelse return null;
    const immr: u6 = @intCast((size - start) & (size - 1));
    const n: u1 = if (size == 64) 1 else 0;
    const prefix: u32 = if (size == 64) 0 else (~(size * 2 - 1)) & 0x3F;
    const imms: u6 = @intCast(prefix | (ones - 1));
    const out: LogicalImm = .{ .n = n, .immr = immr, .imms = imms };
    assert(decode_logical_imm64(out).? == val);
    return out;
}

fn find_run_start(elem: u64, emask: u64, size: u32, ones: u32) ?u32 {
    assert(size >= 2);
    assert(size <= 64);
    assert(ones >= 1);
    assert(ones < size);
    if ((elem & 1) == 0) {
        const start: u32 = @ctz(elem);
        const run_mask: u64 = (@as(u64, 1) << @intCast(ones)) - 1;
        if ((elem >> @intCast(start)) != run_mask) return null;
        return start;
    }
    const inv: u64 = (~elem) & emask;
    assert(inv != 0);
    assert((inv & 1) == 0);
    const z_start: u32 = @ctz(inv);
    const z_len: u32 = size - ones;
    const z_mask: u64 = (@as(u64, 1) << @intCast(z_len)) - 1;
    if ((inv >> @intCast(z_start)) != z_mask) return null;
    return (z_start + z_len) & (size - 1);
}

/// Independent ARMv8-A `DecodeBitMasks(immN, imms, immr)` decoder for 64-bit immediates.
/// Returns `null` on reserved encodings (all-ones element or `len < 1`).
pub fn decode_logical_imm64(enc: LogicalImm) ?u64 {
    const combo: u7 = (@as(u7, enc.n) << 6) | @as(u7, (~enc.imms) & 0x3F);
    if (combo == 0) return null;
    const len: u32 = 6 - @as(u32, @clz(combo));
    if (len < 1) return null;
    assert(len <= 6);
    const esize: u32 = @as(u32, 1) << @intCast(len);
    const levels: u32 = esize - 1;
    const s: u32 = @as(u32, enc.imms) & levels;
    if (s == levels) return null;
    const r: u32 = @as(u32, enc.immr) & levels;
    const emask: u64 = if (esize == 64)
        std.math.maxInt(u64)
    else
        (@as(u64, 1) << @intCast(esize)) - 1;
    const welem: u64 = (@as(u64, 1) << @intCast(s + 1)) - 1;
    const rot: u64 = if (r == 0)
        welem
    else
        ((welem >> @intCast(r)) | (welem << @intCast(esize - r))) & emask;
    var out: u64 = rot;
    var step: u32 = esize;
    while (step < 64) : (step <<= 1) {
        out |= out << @intCast(step);
    }
    assert(out != 0);
    assert(out != std.math.maxInt(u64));
    return out;
}

/// Returns true if `val` can be materialized by a single `MOVZ` or `MOVN` instruction.
pub fn fits_single_mov_wide(val: u64) bool {
    var nz_pos: u32 = 0;
    var nz_neg: u32 = 0;
    const inv = ~val;
    for (0..4) |hw| {
        const sh: u6 = @intCast(hw * 16);
        if (@as(u16, @truncate(val >> sh)) != 0) nz_pos += 1;
        if (@as(u16, @truncate(inv >> sh)) != 0) nz_neg += 1;
    }
    assert(nz_pos <= 4);
    assert(nz_neg <= 4);
    return nz_pos <= 1 or nz_neg <= 1;
}

/// Emits 1-insn `AND Xd, Xn, #imm` (`0x92000000`).
pub fn emit_and_imm64(a: *Asm, dst: Reg, src: Reg, enc: LogicalImm) Error!void {
    assert(dst != .sp_zr);
    assert(src != .sp_zr);
    const at = a.pos();
    try a.emit(0x92000000 | enc.bits() | (src.enc() << 5) | dst.enc());
    assert(a.pos() == at + 4);
}

/// Emits 1-insn `ORR Xd, Xn, #imm` (`0xB2000000`).
pub fn emit_orr_imm64(a: *Asm, dst: Reg, src: Reg, enc: LogicalImm) Error!void {
    assert(dst != .sp_zr);
    assert(src != .sp_zr);
    const at = a.pos();
    try a.emit(0xB2000000 | enc.bits() | (src.enc() << 5) | dst.enc());
    assert(a.pos() == at + 4);
}

/// Emits 1-insn `ORR Xd, XZR, #imm` (`MOV Xd, #bitmask_imm`).
pub fn emit_mov_bitmask64(a: *Asm, dst: Reg, enc: LogicalImm) Error!void {
    assert(dst != .sp_zr);
    const at = a.pos();
    try a.emit(0xB20003E0 | enc.bits() | dst.enc());
    assert(a.pos() == at + 4);
}

/// Emits 1-insn `TST Xn, #imm` (`ANDS XZR, Xn, #imm`, `0xF200001F`).
pub fn emit_tst_imm64(a: *Asm, src: Reg, enc: LogicalImm) Error!void {
    assert(src != .sp_zr);
    const at = a.pos();
    try a.emit(0xF200001F | enc.bits() | (src.enc() << 5));
    assert(a.pos() == at + 4);
}

test "gpu_jit_a64_imm: exhaustive round-trip across all 5,334 valid 64-bit bitmask encodings" {
    const testing = std.testing;
    var canonical_valid: u32 = 0;
    for (0..2) |n_i| {
        const n: u1 = @intCast(n_i);
        for (0..64) |imms_i| {
            const imms: u6 = @intCast(imms_i);
            for (0..64) |immr_i| {
                const immr: u6 = @intCast(immr_i);
                const enc: LogicalImm = .{ .n = n, .immr = immr, .imms = imms };
                const val = decode_logical_imm64(enc) orelse continue;
                const re = encode_logical_imm64(val) orelse return error.TestUnexpectedResult;
                try testing.expectEqual(val, decode_logical_imm64(re).?);
                const combo: u7 = (@as(u7, n) << 6) | @as(u7, (~imms) & 0x3F);
                const esize: u32 = @as(u32, 1) << @intCast(6 - @as(u32, @clz(combo)));
                if (immr < esize) canonical_valid += 1;
            }
        }
    }
    try testing.expectEqual(@as(u32, 5334), canonical_valid);
    // Reject all-zeros, all-ones, and non-representable bit patterns.
    const invalid = [_]u64{
        0,
        std.math.maxInt(u64),
        0b101,
        0x7f9fffff,
        0x0007ffffffc3ffff,
        0x1234_5678_9abc_def0,
        0x0001_0001_0001_0002,
        0x8000_0000_0000_0002,
    };
    for (invalid) |bad| try testing.expectEqual(@as(?LogicalImm, null), encode_logical_imm64(bad));
    // Verify common bit-packed masks (fields, single bits, inverted fields, repeating patterns).
    const valid_samples = [_]u64{
        1,
        @as(u64, 1) << 63,
        0x1fff,
        0x7ff8_0000,
        ~@as(u64, 0x003c_0000),
        ~@as(u64, 0x0060_0000),
        0x8000_0000_0000_0001,
        0x5555_5555_5555_5555,
        0x3333_3333_3333_3333,
        0x0f0f_0f0f_0f0f_0f0f,
        0x00ff_00ff_00ff_00ff,
        0x0000_ffff_0000_ffff,
    };
    for (valid_samples) |v| {
        const enc = encode_logical_imm64(v) orelse return error.TestUnexpectedResult;
        try testing.expectEqual(v, decode_logical_imm64(enc).?);
    }
}

test "gpu_jit_a64_imm: hardware execution of AND/ORR/MOV-bitmask immediates on AArch64" {
    if (comptime builtin.target.cpu.arch != .aarch64 or
        (builtin.target.os.tag != .macos and builtin.target.os.tag != .linux))
    {
        return error.SkipZigTest;
    }
    const testing = std.testing;
    const cases = [_]u64{
        1,
        @as(u64, 1) << 63,
        0x003c_0000,
        ~@as(u64, 0x003c_0000),
        0x8000_0000_0000_0001,
        0x5555_5555_5555_5555,
        0x0f0f_0f0f_0f0f_0f0f,
        0x7ff8_0000,
    };
    const inputs = [_]u64{ 0, std.math.maxInt(u64), 0xDEAD_BEEF_CAFE_BABE, 0x0123_4567_89AB_CDEF };
    const Fn = *const fn (u64) callconv(.c) u64;
    for (cases) |imm| {
        const enc = encode_logical_imm64(imm) orelse return error.TestUnexpectedResult;
        var a = Asm.init(testing.allocator);
        defer a.deinit();
        const off_and = a.pos();
        try emit_and_imm64(&a, .x0, .x0, enc);
        try a.ret();
        const off_orr = a.pos();
        try emit_orr_imm64(&a, .x0, .x0, enc);
        try a.ret();
        const off_mov = a.pos();
        try emit_mov_bitmask64(&a, .x0, enc);
        try a.ret();
        const mem = jit_common.alloc_exec_mem(a.buf.items) orelse return error.SkipZigTest;
        defer jit_common.free_a64_exec_mem(mem.ptr, mem.len);
        const base = @intFromPtr(mem.ptr);
        const f_and: Fn = @ptrFromInt(base + off_and);
        const f_orr: Fn = @ptrFromInt(base + off_orr);
        const f_mov: Fn = @ptrFromInt(base + off_mov);
        for (inputs) |x| {
            try testing.expectEqual(x & imm, f_and(x));
            try testing.expectEqual(x | imm, f_orr(x));
            try testing.expectEqual(imm, f_mov(x));
        }
    }
}
