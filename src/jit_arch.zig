//! ISA-neutral JIT vocabulary shared by `jit_a64` and `jit_x64`: condition codes, miss patches,
//! cold stubs, jump patches and the comptime contract (`conform`) each backend must satisfy.
//! Everything here is plain data or comptime-only; there are no function pointers or vtables.
const std = @import("std");
const assert = std.debug.assert;

/// Neutral condition codes. Adjacent pairs are logical inverses (`raw ^ 1`); each `jit_mac_*`
/// maps them onto its native condition-code enum.
pub const Cond = enum(u8) {
    eq,
    ne,
    lo,
    hs,
    hi,
    ls,
    mi,
    pl,
    lt,
    ge,
    gt,
    le,

    pub fn invert(self: Cond) Cond {
        const raw: u8 = @backingInt(self);
        assert(raw <= @backingInt(Cond.le));
        const inv: u8 = raw ^ 1;
        assert(inv <= @backingInt(Cond.le));
        assert(inv != raw);
        return @fromBackingInt(inv);
    }
};

/// A forward branch to be patched later (a cold stub target or a deferred join).
/// `is_cond` is exact: `b.cond`/`cbz`/`cbnz`/`jcc` are conditional, plain `b`/`jmp` are not.
pub const Miss = struct {
    pos: u32,
    is_cond: bool = true,
};

/// Pinned per-run pointers: callee-saved registers on a64, loaded from the context on x64.
pub const Pin = enum(u8) { pids, nxtp, sbase, cbase };

pub const ColdKind = enum(u8) {
    leaf,
    eval_failed,
    guard_fail,
    err_ret,
    tier_a_arith,
    tier_a_neg,
    tier_a_eq_push,
    tier_a_load_var,
    tier_a_field,
    tier_a_apply1,
    tier_a_mem,
    tier_a_stack_misc,
    tier_a_mk_record,
    tier_a_mk_tuple,
    tier_a_mk_set,
    tier_a_intern_ev,
    tier_a_intern_ev_rec,
    tier_a_intern_assign,
    tier_a_intern_assign_rec,
    tier_b_except,
    tier_b_action,
    tier_b_loop,
    tier_b_call_ret,
    fused_cmp_slow,
    fused_eq_slow,
    fused_eq_const_slow,
    fused_cmp_const_slow,
    fused_add_const_slow,
};

pub const ColdStub = struct {
    kind: ColdKind,
    patch_pos: u32,
    is_cond: bool = true,
    abs_pc: u32,
    rel_pc: u32,
    resume_pos: u32 = 0,
    aux: u64 = 0,
    aux2: u32 = 0,
    aux3: u32 = 0,
    tos_in: u8 = 0,
    tos_out: u8 = 0,
};

/// Optional `ColdStub` payload for the positional `cold(...)` builder.
pub const ColdOpts = struct {
    resume_pos: u32 = 0,
    aux: u64 = 0,
    aux2: u32 = 0,
    aux3: u32 = 0,
    tos_in: u8 = 0,
    tos_out: u8 = 0,
};

/// A forward bytecode jump awaiting its target (`target_rel` is the unit-relative pc).
pub const JumpPatch = struct {
    patch_pos: u32,
    target_rel: u32,
    is_cond: bool = true,
};

/// One runtime-helper argument of a cold call plan; `Reg` is the backend register type.
pub fn Arg(Reg: type) type {
    return union(enum) {
        ctx,
        reg: Reg,
        imm32: u32,
        imm64: u64,
        /// 32-bit load from `[sp + off]` (negative offsets address the stack top).
        sp_load32: i32,
    };
}

/// Normalises a patch handle (`Miss`, a struct literal, or a bare conditional position).
pub inline fn as_miss(patch: anytype) Miss {
    const T = @TypeOf(patch);
    comptime assert(T == u32 or T == Miss or @typeInfo(T) == .@"struct");
    const m: Miss = if (T == u32)
        .{ .pos = patch }
    else if (T == Miss)
        patch
    else
        .{ .pos = patch.pos, .is_cond = if (@hasField(T, "is_cond")) patch.is_cond else true };
    assert(m.pos < std.math.maxInt(u32));
    return m;
}

const required_decls = [_][]const u8{
    "mac",                      "R",                        "Miss",
    "reg_w0",                   "reg_w1",                   "reg_w2",
    "reg_w3",                   "arch_supported",           "finalize_exec",
    "emit_shared_stubs",        "compile_unit",             "deinit",
    "emit_check_u64_err",       "emit_check_u32_err",       "emit_step_budget_check",
    "emit_tier_a_arith_direct", "emit_tier_a_inst_stack",   "emit_tier_b_direct",
    "emit_one_cold_arch",       "emit_load_pinned",         "emit_reload_perm",
    "emit_resolve_entry",       "pin_reg",                  "emit_copy_slots",
    "emit_membership",          "emit_check_in_set",        "emit_check_set",
    "emit_inline_rec_field_w0", "emit_inline_apply1_w0_w1",
};

const required_mac = [_][]const u8{
    "Asm",              "Reg",          "R",        "caps",         "mov32",     "mov64",
    "movi32",           "movi64",       "ld8",      "ld16",         "ld32",      "ld64",
    "st16",             "st32",         "st64",     "ld32_idx",     "st32_post", "ld32_pre",
    "addi32",           "addi64",       "subi32",   "subi64",       "add32",     "sub32",
    "and32",            "or32",         "xor32",    "shli32",       "shri32",    "muli32",
    "lowbit32",         "xori32",       "cmpi32",   "cmpi64",       "cmp32",     "cmp64",
    "test32",           "setcc",        "jcc",      "jz32",         "jnz32",     "jz64",
    "jnz64",            "jneg32",       "jnone32",  "jnz_mem32",    "jmp",       "patch",
    "bind",             "jmp_to",       "jcc_to",   "jnz32_to",     "call_abs",  "call_to",
    "ret",              "replace2",     "lea32",    "lea64",        "lea_idx64", "st32_imm",
    "st32_idx",         "st8_idx_imm",  "jz64_to",  "jz_mem32_to",  "jmp_reg",   "cmp_mem64",
    "jtest_mem64",      "or_mem64",     "mul32",    "add_rebias32", "eq_bool32", "or3_32",
    "and3_32",          "andi32",       "andn32",   "shri3_32",     "shl_var32", "shr_var32",
    "add64",            "entry_addr",   "cmovcc32", "ld8_idx",      "ld16_idx",  "cmp_mem32_idx",
    "cmp_mem32",        "sext32_to_64", "shli64",   "or64",         "sub64",     "ctz32",
    "st8_imm",          "st16_imm",     "jz_mem8",  "jnz_mem8",     "jz_mem32",  "mul_idx64",
    "div_mod_euclid32",
};

/// Comptime proof that backend `C` provides every hook the shared `jit_lower_*` modules call.
pub fn conform(C: type) void {
    comptime assert(@typeInfo(C) == .@"struct");
    inline for (required_decls) |name| {
        if (!@hasDecl(C, name)) {
            @compileError(@typeName(C) ++ " lacks backend decl `" ++ name ++ "`");
        }
    }
    inline for (required_mac) |name| {
        if (!@hasDecl(C.mac, name)) @compileError(@typeName(C) ++ ".mac lacks `" ++ name ++ "`");
    }
    comptime assert(C.R.tos.len == 2);
    comptime assert(C.R.arg.len >= 6);
    inline for (.{ C.R.w0, C.R.w1, C.R.w2, C.R.w3, C.R.w4 }) |w| {
        comptime assert(w != C.R.tos[0]);
        comptime assert(w != C.R.tos[1]);
        comptime assert(w != C.R.sp);
        comptime assert(w != C.R.ctx);
    }
    comptime assert(C.R.w0 == C.R.ret);
    comptime assert(C.R.entry != C.R.ids);
    inline for (.{ C.R.entry, C.R.ids }) |e| {
        comptime assert(e != C.R.tos[0]);
        comptime assert(e != C.R.tos[1]);
        comptime assert(e != C.R.sp);
        comptime assert(e != C.R.pent);
    }
}

test "Cond.invert pairs and as_miss normalisation" {
    try std.testing.expectEqual(Cond.ne, Cond.eq.invert());
    try std.testing.expectEqual(Cond.lo, Cond.hs.invert());
    try std.testing.expectEqual(Cond.gt, Cond.le.invert());
    inline for (@typeInfo(Cond).@"enum".field_names) |name| {
        const c: Cond = @field(Cond, name);
        try std.testing.expectEqual(c, c.invert().invert());
    }
    const a = as_miss(@as(u32, 12));
    try std.testing.expect(a.pos == 12 and a.is_cond);
    const b = as_miss(Miss{ .pos = 8, .is_cond = false });
    try std.testing.expect(b.pos == 8 and !b.is_cond);
}
