//! ISA-neutral GPU JIT vocabulary shared by `gpu_jit_a64` and `gpu_jit_x64`.
//! Everything here is plain data or comptime-only; there are no function pointers or vtables.

const std = @import("std");
const assert = std.debug.assert;
const aot = @import("aot.zig");
const common = @import("gpu_jit_common.zig");
const ir = @import("bitpack_ir.zig");
const jit_arch = @import("jit_arch.zig");
const jrt = @import("gpu_jit_rt.zig");

pub const Cond = jit_arch.Cond;
pub const LogicOp = enum { and_, orr, bic, sub };

const ExecCtx = jrt.ExecCtx;

pub const off_sh: i32 = @intCast(@offsetOf(ExecCtx, "sh"));
pub const off_cur: i32 = @intCast(@offsetOf(ExecCtx, "cur"));
pub const off_wid: i32 = @intCast(@offsetOf(ExecCtx, "wid"));
pub const off_os: i32 = @intCast(@offsetOf(ExecCtx, "os"));
pub const off_oa: i32 = @intCast(@offsetOf(ExecCtx, "oa"));
pub const off_locals: i32 = @intCast(@offsetOf(ExecCtx, "locals"));
pub const off_lm: i32 = @intCast(@offsetOf(ExecCtx, "lm"));
pub const off_lg: i32 = @intCast(@offsetOf(ExecCtx, "lg"));
pub const off_atv: i32 = @intCast(@offsetOf(ExecCtx, "atv"));
pub const off_ath: i32 = @intCast(@offsetOf(ExecCtx, "ath"));
pub const off_emit_cnt: i32 = @intCast(@offsetOf(ExecCtx, "emit_count"));

pub const off_sh_host_ctx: i32 = @intCast(@offsetOf(aot.Shared, "host_ctx"));
pub const off_sh_host_eval: i32 = @intCast(@offsetOf(aot.Shared, "host_eval"));

pub fn cmp_cond(cmp: ir.IntCmp) Cond {
    return switch (cmp) {
        .eq => .eq,
        .ne => .ne,
        .lt => .lt,
        .le => .le,
        .gt => .gt,
        .ge => .ge,
    };
}

pub fn ucmp_cond(cmp: ir.IntCmp) Cond {
    return switch (cmp) {
        .eq => .eq,
        .ne => .ne,
        .lt => .lo,
        .le => .ls,
        .gt => .hi,
        .ge => .hs,
    };
}

/// Comptime check that a GPU JIT macro backend satisfies the shared lowering contract.
pub fn conform_mac(M: type) void {
    comptime assert(@typeInfo(M) == .@"struct");
    const req = [_][]const u8{
        "Asm",           "Reg",            "R",             "caps",
        "Patch",         "cc",             "mov64",         "movi32",
        "movi64",        "set_bool",       "ld32",          "ld64",
        "st32",          "st64",           "lea64",         "ld64_idx_lsl3",
        "ld16_idx_lsl1", "add64",          "sub64",         "addi64",
        "subi64",        "addi32",         "add_i64_imm",   "and64",
        "or64",          "xor64",          "xor32",         "bic64",
        "and_imm64",     "or_imm64",       "bic_imm64",     "or_mem64_imm",
        "inc_mem32",     "shl_i64",        "shr_i64",       "shr_r64",
        "shl_r64",       "cmp64",          "cmp32",         "cmp_u64_imm",
        "cmp_i32_imm",   "test64",         "test32",        "setcc32",
        "cmov64",        "jump_fwd",       "jcc_fwd",       "jcc_far",
        "jz_far",        "jnz_far",        "patch_fwd",     "patch_cond",
        "patch_handle",  "call_abs",       "call_reg",      "ret",
        "gf",            "setf_os",        "mtest_fail",    "write_lane",
        "set_host_out",  "jtab_open",      "bit_test_skip", "load_val_masked",
        "as_bool_jcc",   "as_int_jcc",     "mem_bit_test",  "cmp_mem_zero",
        "test_bit_skip", "clear_out_pair",
    };
    inline for (req) |name| {
        if (!@hasDecl(M, name)) @compileError(@typeName(M) ++ " lacks macro `" ++ name ++ "`");
    }
    comptime assert(M.R.tos.len == 2);
}

// ---------------------------------------------------------------- shared 2-reg slot cache & bails

pub fn flush_cache(self: anytype, t: anytype, live_h: u32) common.Error!void {
    const C = @TypeOf(self.*);
    const M = C.mac;
    assert(live_h <= common.max_stack);
    common.discard_above(t, live_h);
    for (0..2) |k| {
        const s = t.cache_slot[k];
        if (s >= 0) {
            try M.st64(&self.a, M.R.sp, C.slot_disp(@intCast(s)), M.R.tos[k]);
            t.cache_slot[k] = -1;
        }
    }
    assert(t.cache_slot[0] == -1);
    assert(t.cache_slot[1] == -1);
}

pub fn alloc_slot(self: anytype, t: anytype, h: u32) common.Error!@TypeOf(self.*).mac.Reg {
    const C = @TypeOf(self.*);
    const M = C.mac;
    assert(h < common.max_stack);
    common.discard_above(t, h + 1);
    const hi: i32 = @intCast(h);
    if (t.cache_slot[0] == hi) return M.R.tos[0];
    if (t.cache_slot[1] == hi) return M.R.tos[1];
    if (t.cache_slot[0] < 0) {
        t.cache_slot[0] = hi;
        return M.R.tos[0];
    }
    if (t.cache_slot[1] < 0) {
        t.cache_slot[1] = hi;
        return M.R.tos[1];
    }
    const ev: usize = if (t.cache_slot[0] < t.cache_slot[1]) 0 else 1;
    const reg = M.R.tos[ev];
    try M.st64(&self.a, M.R.sp, C.slot_disp(@intCast(t.cache_slot[ev])), reg);
    t.cache_slot[ev] = hi;
    assert(t.cache_slot[0] != t.cache_slot[1]);
    return reg;
}

/// Returns the cached TOS register holding slot `h`, or loads it into `fallback` without
/// altering `t.cache_slot`.
pub fn peek_slot(
    self: anytype,
    t: anytype,
    h: u32,
    fallback: @TypeOf(self.*).mac.Reg,
) common.Error!@TypeOf(self.*).mac.Reg {
    const C = @TypeOf(self.*);
    const M = C.mac;
    assert(h < common.max_stack);
    assert(fallback != M.R.tos[0]);
    assert(fallback != M.R.tos[1]);
    const hi: i32 = @intCast(h);
    if (t.cache_slot[0] == hi) return M.R.tos[0];
    if (t.cache_slot[1] == hi) return M.R.tos[1];
    try M.ld64(&self.a, fallback, M.R.sp, C.slot_disp(h));
    return fallback;
}

/// Ensures slot `h` resides in a TOS register for in-place unary updates (0 moves if cached).
pub fn load_inplace_slot(self: anytype, t: anytype, h: u32) common.Error!@TypeOf(self.*).mac.Reg {
    const C = @TypeOf(self.*);
    const M = C.mac;
    assert(h < common.max_stack);
    assert(t.cache_slot[0] == -1 or t.cache_slot[0] != t.cache_slot[1]);
    const hi: i32 = @intCast(h);
    if (t.cache_slot[0] == hi) return M.R.tos[0];
    if (t.cache_slot[1] == hi) return M.R.tos[1];
    const dst = try alloc_slot(self, t, h);
    try M.ld64(&self.a, dst, M.R.sp, C.slot_disp(h));
    return dst;
}

pub fn BinopRegs(Reg: type) type {
    return struct { dst: Reg, rhs: Reg };
}

/// Prepares `(dst = slot h-2 in TOS, rhs = slot h-1)` for binary ops writing back to `h-2`.
/// Discards `h-1` from `t.cache_slot` without clobbering `rhs`; guarantees `dst != rhs`.
pub fn prepare_binop_slots(
    self: anytype,
    t: anytype,
    h: u32,
) common.Error!BinopRegs(@TypeOf(self.*).mac.Reg) {
    const C = @TypeOf(self.*);
    const M = C.mac;
    assert(h >= 2);
    assert(h <= common.max_stack);
    const rhs = try peek_slot(self, t, h - 1, M.R.t1);
    const hi2: i32 = @intCast(h - 2);
    const dst: M.Reg = if (t.cache_slot[0] == hi2)
        M.R.tos[0]
    else if (t.cache_slot[1] == hi2)
        M.R.tos[1]
    else blk: {
        const ev: usize = if (rhs == M.R.tos[0])
            1
        else if (rhs == M.R.tos[1])
            0
        else if (t.cache_slot[0] < 0)
            0
        else if (t.cache_slot[1] < 0)
            1
        else if (t.cache_slot[0] < t.cache_slot[1])
            0
        else
            1;
        const old = t.cache_slot[ev];
        if (old >= 0 and old < @as(i32, @intCast(h - 1))) {
            try M.st64(&self.a, M.R.sp, C.slot_disp(@intCast(old)), M.R.tos[ev]);
        }
        t.cache_slot[ev] = hi2;
        try M.ld64(&self.a, M.R.tos[ev], M.R.sp, C.slot_disp(h - 2));
        break :blk M.R.tos[ev];
    };
    common.discard_above(t, h - 1);
    assert(dst != rhs);
    assert(t.cache_slot[0] == hi2 or t.cache_slot[1] == hi2);
    return .{ .dst = dst, .rhs = rhs };
}

pub fn load_slot(
    self: anytype,
    t: anytype,
    dst: @TypeOf(self.*).mac.Reg,
    h: u32,
) common.Error!void {
    const C = @TypeOf(self.*);
    const M = C.mac;
    assert(h < common.max_stack);
    assert(dst != M.R.tos[0]);
    assert(dst != M.R.tos[1]);
    const at = self.a.pos();
    const hi: i32 = @intCast(h);
    if (t.cache_slot[0] == hi) {
        try M.mov64(&self.a, dst, M.R.tos[0]);
    } else if (t.cache_slot[1] == hi) {
        try M.mov64(&self.a, dst, M.R.tos[1]);
    } else {
        try M.ld64(&self.a, dst, M.R.sp, C.slot_disp(h));
    }
    assert(self.a.pos() > at);
}

pub fn store_slot(
    self: anytype,
    t: anytype,
    h: u32,
    src: @TypeOf(self.*).mac.Reg,
) common.Error!void {
    const M = @TypeOf(self.*).mac;
    assert(h < common.max_stack);
    assert(src != M.R.tos[0]);
    assert(src != M.R.tos[1]);
    const at = self.a.pos();
    const dst = try alloc_slot(self, t, h);
    try M.mov64(&self.a, dst, src);
    assert(self.a.pos() > at);
}

pub fn store_imm_slot(self: anytype, t: anytype, h: u32, v: u64) common.Error!void {
    const M = @TypeOf(self.*).mac;
    assert(h < common.max_stack);
    const at = self.a.pos();
    const dst = try alloc_slot(self, t, h);
    try M.movi64(&self.a, dst, v);
    assert(self.a.pos() > at);
}

pub fn emit_bail_cond(self: anytype, t: anytype, c: Cond) common.Error!void {
    const M = @TypeOf(self.*).mac;
    assert(t.ops.len > 0);
    const far = if (comptime M.caps.use_far_patches) t.use_far else false;
    try t.bail_patches.append(self.gpa, try M.patch_jcc(&self.a, far, c));
    assert(t.bail_patches.items.len > 0);
}

fn BailCb(comptime zero: bool) type {
    return struct {
        pub fn emit(
            self: anytype,
            t: anytype,
            is64: bool,
            reg: @TypeOf(self.*).mac.Reg,
        ) common.Error!void {
            const M = @TypeOf(self.*).mac;
            assert(t.ops.len > 0);
            const far = if (comptime M.caps.use_far_patches) t.use_far else false;
            const kind = if (zero) M.Cb.z else M.Cb.nz;
            try t.bail_patches.append(self.gpa, try M.patch_cb(&self.a, far, kind, is64, reg));
            assert(t.bail_patches.items.len > 0);
        }
    };
}

pub const emit_bail_zero = BailCb(true).emit;
pub const emit_bail_nonzero = BailCb(false).emit;

pub fn emit_bail_jmp(self: anytype, t: anytype) common.Error!void {
    const M = @TypeOf(self.*).mac;
    assert(t.ops.len > 0);
    const p = M.bail_patch_from_fwd(try M.jump_fwd(&self.a, null));
    try t.bail_patches.append(self.gpa, p);
    assert(t.bail_patches.items.len > 0);
}

pub fn emit_done_jmp(self: anytype, t: anytype) common.Error!void {
    const M = @TypeOf(self.*).mac;
    assert(t.ops.len > 0);
    const p = M.bail_patch_from_fwd(try M.jump_fwd(&self.a, null));
    try t.done_patches.append(self.gpa, p);
    assert(t.done_patches.items.len > 0);
}
