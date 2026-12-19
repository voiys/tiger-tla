//! Cross-ISA lowering of set membership (`in_set`/`not_in_set`) and type/set checks
//! (`check_in_set`, `check_set`). Free functions over `self: anytype` (a backend `JitCompiler`)
//! using only `C.mac` / `C.R`; every probe miss falls back to the Tier A cold path.
const std = @import("std");
const assert = std.debug.assert;
const arch = @import("jit_arch.zig");
const general_ir = @import("general_ir.zig");
const jc = @import("jit_common.zig");

const Inst = general_ir.Inst;
const Miss = arch.Miss;
const Err = error{OutOfMemory};

/// Loads the signed 64-bit interval upper bound `(hi_hi << 32) | hi_lo` from `entry` into `dst`.
pub fn emit_load_intv_hi(
    self: anytype,
    dst: @TypeOf(self.*).mac.Reg,
    tmp: @TypeOf(self.*).mac.Reg,
) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    assert(dst != tmp);
    assert(dst != C.R.entry);
    assert(tmp != C.R.entry);
    assert(self.code.len > 0);
    try m.ld32(&self.a, dst, C.R.entry, jc.entry_off_a);
    try m.ld32(&self.a, tmp, C.R.entry, jc.entry_off_b);
    try m.shli64(&self.a, tmp, 32);
    try m.or64(&self.a, dst, tmp);
}

/// Shared interval-entry probe: binds `j_intv`, rejects non-small-ints (`not_small`) and values
/// below `lo` (`below_lo`), and leaves flags set for `w1 <=> hi` (`w2`, `w3` clobbered).
fn emit_intv_probe(self: anytype, j_intv: Miss) Err![2]Miss {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(j_intv.is_cond);
    assert(j_intv.pos < a.pos());
    assert(self.code.len > 0);
    m.bind(a, j_intv);
    try m.lea32(a, w.w2, w.w1, -@as(i32, jc.small_int_base));
    try m.cmpi32(a, w.w2, jc.small_int_count);
    const not_small = try m.jcc(a, .hs);
    try m.subi32(a, w.w1, jc.small_int_zero);
    try m.sext32_to_64(a, w.w1, w.w1);
    try m.cmp_mem64(a, w.w1, w.entry, jc.entry_off_i);
    const below_lo = try m.jcc(a, .lt);
    try emit_load_intv_hi(self, w.w2, w.w3);
    try m.cmp64(a, w.w1, w.w2);
    return .{ not_small, below_lo };
}

const MemDefMiss = struct {
    j_nd: Miss,
    j_bool: Miss,
    j_int: Miss,
    j_other: Miss,
};

/// Fast definite-miss proof after a linear scan of a small `set_enum` misses: sound for two
/// booleans (`x <= 1` and `or_all <= 1`) or when `x` and every element are small ints.
fn emit_membership_def_miss(self: anytype) Err!MemDefMiss {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(self.code.len > 0);
    assert(a.pos() > 0);
    assert(jc.small_int_base > 1);
    assert(jc.small_int_count > 0);
    const j_nd = try m.jz_mem8(a, w.entry, jc.entry_off_deep);
    try m.cmpi32(a, w.w1, 1);
    const j_not_bool = try m.jcc(a, .hi);
    try m.cmpi32(a, w.w2, 1);
    const j_bool = try m.jcc(a, .ls);
    const j_bool_bad = try m.jmp(a);
    m.bind(a, j_not_bool);
    try m.lea32(a, w.w3, w.w1, -@as(i32, jc.small_int_base));
    try m.cmpi32(a, w.w3, jc.small_int_count);
    const j_not_int = try m.jcc(a, .hs);
    try m.movi32(a, w.w3, 0);
    const chk_lp = a.pos();
    try m.ld32_idx(a, w.w0, w.ids, w.w3, 0);
    try m.lea32(a, w.w0, w.w0, -@as(i32, jc.small_int_base));
    try m.cmpi32(a, w.w0, jc.small_int_count);
    const j_elem_bad = try m.jcc(a, .hs);
    try m.addi32(a, w.w3, 1);
    try m.cmp32(a, w.w3, w.w4);
    try m.jcc_to(a, .lo, chk_lp);
    const j_int = try m.jmp(a);
    m.bind(a, j_bool_bad);
    m.bind(a, j_not_int);
    m.bind(a, j_elem_bad);
    return .{ .j_nd = j_nd, .j_bool = j_bool, .j_int = j_int, .j_other = try m.jmp(a) };
}

pub fn emit_membership(self: anytype, inst: Inst, abs_pc: u32, rel: u32) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.unit_base + rel == abs_pc);
    const tos_in = self.tos_depth;
    const want_in: u32 = @intFromBool(inst.op == .in_set);
    try self.tos_load_2(w.w1, w.w0); // w1 = elem, w0 = set
    try self.emit_resolve_entry();
    try m.ld8(a, w.w2, w.entry, jc.entry_off_tag);
    try m.cmpi32(a, w.w2, jc.tag_interval);
    const j_intv = try m.jcc(a, .eq);
    try m.cmpi32(a, w.w2, jc.tag_set_enum);
    const m0 = try m.jcc(a, .ne);
    const m1 = try m.jnz_mem32(a, w.entry, jc.entry_off_b);
    try m.ld32(a, w.w4, w.entry, jc.entry_off_n);
    try m.cmpi32(a, w.w4, 32);
    const m2 = try m.jcc(a, .hi);
    const j_empty = try m.jz32(a, w.w4);
    try m.ld32(a, w.w2, w.entry, jc.entry_off_a);
    try m.lea_idx64(a, w.ids, w.ids, w.w2, 2);
    try m.movi32(a, w.w3, 0);
    try m.movi32(a, w.w2, 0); // or_all for bool fast-miss
    const lp = a.pos();
    try m.ld32_idx(a, w.w0, w.ids, w.w3, 0);
    try m.cmp32(a, w.w0, w.w1);
    const j_hit = try m.jcc(a, .eq);
    try m.or32(a, w.w2, w.w0);
    try m.addi32(a, w.w3, 1);
    try m.cmp32(a, w.w3, w.w4);
    try m.jcc_to(a, .lo, lp);
    const dm = try emit_membership_def_miss(self);

    const probe = try emit_intv_probe(self, j_intv);
    const j_hi_miss = try m.jcc(a, .gt);
    m.bind(a, j_hit);
    try m.movi32(a, w.w0, want_in);
    const j_done = try m.jmp(a);
    for ([_]Miss{ j_empty, dm.j_bool, dm.j_int, probe[1], j_hi_miss }) |jm| m.bind(a, jm);
    try m.movi32(a, w.w0, 1 - want_in);
    m.bind(a, j_done);
    try self.tos_replace_2_with_1(w.w0);
    const res_pos = a.pos();
    for ([_]Miss{ m0, m1, m2, dm.j_nd, dm.j_other, probe[0] }) |jp| {
        try self.cold(.tier_a_mem, jp, abs_pc, rel, .{
            .resume_pos = res_pos,
            .aux = want_in,
            .tos_in = tos_in,
            .tos_out = self.tos_depth,
        });
    }
    assert(self.tos_depth == 1);
}

pub fn emit_check_in_set(self: anytype, inst: Inst, abs_pc: u32, rel: u32) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.unit_base + rel == abs_pc);
    const tos_in = self.tos_depth;
    try self.tos_load_2(w.w1, w.w0); // w1 = elem, w0 = set
    const j1 = try m.jneg32(a, w.w0);
    try m.entry_addr(a, w.entry, w.w0);
    try m.ld8(a, w.w2, w.entry, jc.entry_off_tag);
    try m.cmpi32(a, w.w2, jc.tag_interval);
    const j_intv = try m.jcc(a, .eq);
    try m.cmpi32(a, w.w2, jc.tag_set_enum);
    const j2 = try m.jcc(a, .ne);
    const j3 = try m.jnz_mem32(a, w.entry, jc.entry_off_b);
    try m.ld32(a, w.w4, w.entry, jc.entry_off_n);
    try m.cmpi32(a, w.w4, 16);
    const j4 = try m.jcc(a, .hi);
    const j5 = try m.jz32(a, w.w4);
    try m.ld32(a, w.w2, w.entry, jc.entry_off_a);
    const pids = try self.pin_reg(.pids, w.ids);
    try m.lea_idx64(a, w.ids, pids, w.w2, 2);
    try m.movi32(a, w.w3, 0);
    const lp = a.pos();
    try m.cmp_mem32_idx(a, w.w1, w.ids, w.w3);
    const j_hit = try m.jcc(a, .eq);
    try m.addi32(a, w.w3, 1);
    try m.cmp32(a, w.w3, w.w4);
    try m.jcc_to(a, .lo, lp);
    const j6 = try m.jmp(a);

    const probe = try emit_intv_probe(self, j_intv);
    const j_hi_ok = try m.jcc(a, .le);
    m.bind(a, probe[1]);
    try m.jmp_to(a, self.exit_fallback_pos);
    m.bind(a, j_hit);
    m.bind(a, j_hi_ok);
    try self.tos_pop_2_commit();
    const res_pos = a.pos();
    const ibits: u64 = @bitCast(inst);
    for ([_]Miss{ j1, j2, j3, j4, j5, j6, probe[0] }) |jp| {
        try self.cold(.tier_a_stack_misc, jp, abs_pc, rel, .{
            .resume_pos = res_pos,
            .aux = ibits,
            .tos_in = tos_in,
            .tos_out = self.tos_depth,
        });
    }
}

pub fn emit_check_set(self: anytype, inst: Inst, abs_pc: u32, rel: u32) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(abs_pc < self.code.len);
    assert(inst.flags <= 2);
    assert(self.unit_base + rel == abs_pc);
    const tos_in = self.tos_depth;
    try self.tos_load_1(w.w0);
    try self.emit_resolve_entry();
    try m.ld8(a, w.w2, w.entry, jc.entry_off_tag);
    if (inst.flags != 2) {
        const base_t: i32 = if (inst.flags == 0) jc.tag_set_enum else jc.tag_tuple;
        const span_t: u32 = if (inst.flags == 0)
            jc.tag_any_set - jc.tag_set_enum
        else
            jc.tag_fcn - jc.tag_tuple;
        try m.lea32(a, w.w2, w.w2, -base_t);
        try m.cmpi32(a, w.w2, span_t);
        try self.push_cold_at(.eval_failed, try m.jcc(a, .hi), abs_pc, rel);
        return;
    }
    try m.cmpi32(a, w.w2, jc.tag_interval);
    const j_intv = try m.jcc(a, .eq);
    try m.cmpi32(a, w.w2, jc.tag_set_enum);
    const j2 = try m.jcc(a, .ne);
    try m.ld32(a, w.w1, w.entry, jc.entry_off_n);
    try m.cmpi32(a, w.w1, 0);
    try m.setcc(a, .ne, w.w0);
    const j_done = try m.jmp(a);

    m.bind(a, j_intv);
    try emit_load_intv_hi(self, w.w1, w.w2);
    try m.cmp_mem64(a, w.w1, w.entry, jc.entry_off_i);
    try m.setcc(a, .ge, w.w0);
    m.bind(a, j_done);
    try self.tos_replace_1(w.w0);
    try self.cold(.tier_a_stack_misc, j2, abs_pc, rel, .{
        .resume_pos = a.pos(),
        .aux = @bitCast(inst),
        .tos_in = tos_in,
        .tos_out = self.tos_depth,
    });
}
