//! ISA-neutral macro builders shared by `gpu_jit_mac_a64.zig` and `gpu_jit_mac_x64.zig`.
//! Every helper dispatches purely at `comptime` over `M`, emitting the exact same native
//! instruction sequences and register assignments as the original per-ISA implementations.

const std = @import("std");
const assert = std.debug.assert;
const arch = @import("gpu_jit_arch.zig");
const common = @import("gpu_jit_common.zig");
const gpu_ir = @import("gpu_ir.zig");

const WordVal = gpu_ir.WordVal;
const Error = common.Error;

pub fn CbFar(M: type, comptime k: M.Cb) type {
    return struct {
        pub fn emit(a: *M.Asm, is64: bool, reg: M.Reg) Error!u32 {
            assert(reg != M.R.sp);
            const p = try M.cb_far(a, k, is64, reg);
            assert(p + 4 == a.pos());
            return p;
        }
    };
}

pub fn mtest_fail(
    M: type,
    a: *M.Asm,
    gpa: std.mem.Allocator,
    lanes: u8,
    base: M.Reg,
    mask: WordVal,
    val: WordVal,
    fails: *std.ArrayList(u32),
) Error!void {
    assert(lanes >= 1);
    assert(lanes <= 8);
    assert(base != M.R.acc);
    for (0..lanes) |ln| {
        const m = mask[ln];
        const v = val[ln];
        if (m == 0) {
            if (v != 0) {
                try fails.append(gpa, try M.jump_fwd(a, null));
                return;
            }
            continue;
        }
        try M.ld64(a, M.R.acc, base, @intCast(ln * 8));
        if (m != std.math.maxInt(u64)) try M.and_imm64(a, M.R.acc, M.R.acc, m);
        if (v == 0) {
            try fails.append(gpa, try M.cb_far(a, .nz, true, M.R.acc));
        } else {
            try M.cmp_u64_imm(a, M.R.acc, v);
            try fails.append(gpa, try M.jcc_far(a, .ne));
        }
    }
    assert(a.pos() > 0);
}

/// Static-knowledge fast paths for `write_lane`: skips conflict/assignment checks and `ctx.oa`
/// updates when the forward dataflow proves the lane bits are unassigned or already assigned.
pub fn write_lane_fast(
    M: type,
    a: *M.Asm,
    lanes: u8,
    ln: usize,
    mask: u64,
    val_reg: M.Reg,
    patch: bool,
    elide_oa: bool,
    first_touch: bool,
) Error!void {
    assert(ln < lanes);
    assert(mask != 0);
    assert(val_reg == M.R.wval);
    const at = a.pos();
    const d: i32 = @intCast(ln * 8);
    if (comptime M.caps.is_a64) {
        if (!patch and first_touch) {
            try M.and_imm64(a, .x5, val_reg, mask);
            try a.str_u64(.x5, M.R.ctx, arch.off_os + d);
        } else {
            try a.ldr_u64(.x6, M.R.ctx, arch.off_os + d);
            if (patch) try M.bic_imm64(a, .x6, .x6, mask);
            try M.and_imm64(a, .x5, val_reg, mask);
            try a.orr_rr64(.x6, .x6, .x5);
            try a.str_u64(.x6, M.R.ctx, arch.off_os + d);
        }
        if (!patch and !elide_oa) {
            if (first_touch) {
                try M.movi64(a, .x3, mask);
                try a.str_u64(.x3, M.R.ctx, arch.off_oa + d);
            } else {
                try M.or_mem64_imm(a, M.R.ctx, arch.off_oa + d, .x3, mask);
            }
        }
    } else {
        if (!patch and first_touch) {
            try a.mov_rr64(.r9, val_reg);
            try M.and_imm64(a, .r9, .r9, mask);
            try a.mov_mr64(M.R.ctx, arch.off_os + d, .r9);
        } else {
            try a.mov_rm64(.r9, M.R.ctx, arch.off_os + d);
            if (patch) try M.bic_imm64(a, .r9, .r9, mask);
            try a.mov_rr64(.rdx, val_reg);
            try M.and_imm64(a, .rdx, .rdx, mask);
            try a.alu_rr64(.or_op, .r9, .rdx);
            try a.mov_mr64(M.R.ctx, arch.off_os + d, .r9);
        }
        if (!patch and !elide_oa) {
            if (first_touch) {
                try M.movi64(a, .rdx, mask);
                try a.mov_mr64(M.R.ctx, arch.off_oa + d, .rdx);
            } else {
                try M.or_mem64_imm(a, M.R.ctx, arch.off_oa + d, .rcx, mask);
            }
        }
    }
    assert(a.pos() > at);
}

pub fn write_lane(
    M: type,
    a: *M.Asm,
    lanes: u8,
    ln: usize,
    mask: u64,
    val_reg: M.Reg,
    patch: bool,
    on_fail: anytype,
) Error!void {
    assert(ln < lanes);
    assert(mask != 0);
    assert(val_reg == M.R.wval);
    const at = a.pos();
    const d: i32 = @intCast(ln * 8);
    if (comptime M.caps.is_a64) {
        try a.mov_ri64(.x2, mask);
        try a.ldr_u64(.x3, M.R.ctx, arch.off_oa + d);
        try a.and_rr64(.x4, .x3, .x2);
        try a.ldr_u64(.x6, M.R.ctx, arch.off_os + d);
        if (patch) {
            try a.cmp_rr64(.x4, .x2);
        } else {
            try a.and_rr64(.x5, .x4, val_reg);
            try a.and_rr64(.x4, .x4, .x6);
            try a.cmp_rr64(.x5, .x4);
        }
        try on_fail.bail_jcc(.ne);
        try a.bic_rr64(.x6, .x6, .x2);
        try a.and_rr64(.x5, val_reg, .x2);
        try a.orr_rr64(.x6, .x6, .x5);
        try a.str_u64(.x6, M.R.ctx, arch.off_os + d);
        try a.orr_rr64(.x3, .x3, .x2);
        try a.str_u64(.x3, M.R.ctx, arch.off_oa + d);
    } else {
        try a.mov_ri64(.rcx, mask);
        try a.mov_rm64(.rdx, M.R.ctx, arch.off_oa + d);
        try a.alu_rr64(.and_op, .rdx, .rcx);
        if (patch) {
            try a.alu_rr64(.cmp, .rdx, .rcx);
        } else {
            try a.mov_rr64(.r8, .rdx);
            try a.alu_rr64(.and_op, .r8, val_reg);
            try a.mov_rm64(.r9, M.R.ctx, arch.off_os + d);
            try a.alu_rr64(.and_op, .r9, .rdx);
            try a.alu_rr64(.cmp, .r8, .r9);
        }
        try on_fail.bail_jcc(.ne);
        try a.mov_rr64(.r8, .rcx);
        try a.not_r64(.r8);
        try a.mov_rm64(.r9, M.R.ctx, arch.off_os + d);
        try a.alu_rr64(.and_op, .r9, .r8);
        try a.mov_rr64(.rdx, val_reg);
        try a.alu_rr64(.and_op, .rdx, .rcx);
        try a.alu_rr64(.or_op, .r9, .rdx);
        try a.mov_mr64(M.R.ctx, arch.off_os + d, .r9);
        try a.alu_mr64(.or_op, M.R.ctx, arch.off_oa + d, .rcx);
    }
    assert(a.pos() > at);
}

pub fn jtab_open(M: type, a: *M.Asm, min_v: u64, span: u64) Error!u32 {
    assert(span >= 4);
    assert(span <= common.max_jtab_span);
    assert(min_v <= std.math.maxInt(u64) - (span - 1));
    try M.mov64(a, M.R.acc, M.R.val);
    if (min_v != 0) try M.sub_imm64(a, M.R.acc, M.R.acc, min_v);
    try M.cmp_u64_imm(a, M.R.acc, span);
    const j_oob = try M.jcc_far(a, .hs);
    const disp_patch = try M.jtab_dispatch(a);
    assert(j_oob < disp_patch);
    return j_oob;
}

pub fn bit_test_skip(M: type, a: *M.Asm, lanes: u8, bt: common.BitTest) Error!u32 {
    assert(lanes >= 1);
    assert((bt.bit >> 6) < lanes);
    const ln: i32 = @intCast((bt.bit >> 6) * 8);
    const sh: u6 = @truncate(bt.bit);
    try M.ld64(a, M.R.acc, M.R.cur, ln);
    if (comptime M.caps.is_a64) {
        try a.ubfx64(.x0, .x0, sh, 1);
        const p = if (bt.want == 1)
            try M.cb_far(a, .z, false, .x0)
        else
            try M.cb_far(a, .nz, false, .x0);
        assert(p + 4 == a.pos());
        return p;
    } else {
        if (sh > 0) try a.shift_ri64(.shr, .rax, sh);
        try a.test_ri32(.rax, 1);
        const p = try a.jcc_rel32(if (bt.want == 1) .e else .ne);
        assert(p + 4 == a.pos());
        return p;
    }
}

pub fn load_val_masked(M: type, a: *M.Asm, lanes: u8, ln: usize, m: u64) Error!void {
    assert(ln < lanes);
    assert(m != 0);
    const at = a.pos();
    try M.ld64(a, M.R.val, M.R.cur, @intCast(ln * 8));
    if (m != std.math.maxInt(u64)) try M.and_imm64(a, M.R.val, M.R.val, m);
    assert(a.pos() > at);
}

pub fn mem_bit_test(
    M: type,
    a: *M.Asm,
    base: M.Reg,
    off: u16,
    width: u8,
    imm: u64,
) Error!u32 {
    assert(width > 0);
    assert(width <= 64);
    const sh_reg: M.Reg = if (comptime M.caps.is_a64) .x2 else .rcx;
    const tmp_reg: M.Reg = if (comptime M.caps.is_a64) .x4 else .rdx;
    try M.gf(a, base, off, width, sh_reg, tmp_reg);
    if (comptime M.caps.is_a64) {
        try a.cmp_ri64(sh_reg, 64);
    } else {
        try a.alu_ri64(.cmp, sh_reg, 64);
    }
    const j_oob = try M.jcc_far(a, .hs);
    try M.movi64(a, M.R.acc, imm);
    if (comptime M.caps.is_a64) {
        try a.lsr_rr64(.x0, .x0, .x2);
        try a.ubfx64(.x0, .x0, 0, 1);
    } else {
        try a.shr_cl64(.rax);
        try a.alu_ri32(.and_op, .rax, 1);
    }
    assert(j_oob < a.pos());
    return j_oob;
}

pub fn clear_out_pair(M: type, a: *M.Asm, base: M.Reg, off_a: i32, off_b: i32) Error!void {
    assert(off_a >= 0);
    assert(off_b >= 0);
    const at = a.pos();
    const zero: M.Reg = if (comptime M.caps.is_a64) M.R.zr else M.R.acc;
    try M.st64(a, base, off_a, zero);
    try M.st64(a, base, off_b, zero);
    assert(a.pos() > at);
}

/// Comptime-bound facade so ISA macro files export shared ops without wrapper boilerplate.
pub fn Ops(M: type) type {
    return struct {
        pub fn mtest_fail(
            a: *M.Asm,
            gpa: std.mem.Allocator,
            lanes: u8,
            base: M.Reg,
            mask: WordVal,
            val: WordVal,
            fails: *std.ArrayList(u32),
        ) Error!void {
            return @import("gpu_jit_mac_common.zig").mtest_fail(
                M,
                a,
                gpa,
                lanes,
                base,
                mask,
                val,
                fails,
            );
        }
        pub fn write_lane_fast(
            a: *M.Asm,
            lanes: u8,
            ln: usize,
            mask: u64,
            val_reg: M.Reg,
            patch: bool,
            elide_oa: bool,
            first_touch: bool,
        ) Error!void {
            return @import("gpu_jit_mac_common.zig").write_lane_fast(
                M,
                a,
                lanes,
                ln,
                mask,
                val_reg,
                patch,
                elide_oa,
                first_touch,
            );
        }
        pub fn write_lane(
            a: *M.Asm,
            lanes: u8,
            ln: usize,
            mask: u64,
            val_reg: M.Reg,
            patch: bool,
            on_fail: anytype,
        ) Error!void {
            return @import("gpu_jit_mac_common.zig").write_lane(
                M,
                a,
                lanes,
                ln,
                mask,
                val_reg,
                patch,
                on_fail,
            );
        }
        pub fn jtab_open(a: *M.Asm, min_v: u64, span: u64) Error!u32 {
            return @import("gpu_jit_mac_common.zig").jtab_open(M, a, min_v, span);
        }
        pub fn bit_test_skip(a: *M.Asm, lanes: u8, bt: common.BitTest) Error!u32 {
            return @import("gpu_jit_mac_common.zig").bit_test_skip(M, a, lanes, bt);
        }
        pub fn load_val_masked(a: *M.Asm, lanes: u8, ln: usize, m: u64) Error!void {
            return @import("gpu_jit_mac_common.zig").load_val_masked(M, a, lanes, ln, m);
        }
        pub fn mem_bit_test(a: *M.Asm, base: M.Reg, off: u16, width: u8, imm: u64) Error!u32 {
            return @import("gpu_jit_mac_common.zig").mem_bit_test(M, a, base, off, width, imm);
        }
        pub fn clear_out_pair(a: *M.Asm, base: M.Reg, off_a: i32, off_b: i32) Error!void {
            return @import("gpu_jit_mac_common.zig").clear_out_pair(M, a, base, off_a, off_b);
        }
        pub fn call_abs(a: *M.Asm, addr: usize) Error!void {
            assert(addr != 0);
            const at = a.pos();
            try a.call_abs(addr);
            assert(a.pos() > at);
        }
        pub fn ret(a: *M.Asm) Error!void {
            const at = a.pos();
            try a.ret();
            assert(a.pos() > at);
        }
    };
}
