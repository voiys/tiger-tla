//! Cross-ISA lowering of widened integer fast paths (T1691):
//! - Inline Euclidean `div_floor` (`\div`) and `mod_op` (`%`) for small ints (`b in 1..1024`).
//! - Pooled-int cold-stub fast paths (`shared_load_two_ints` + `jit_mk_int`) for `lt`/`le`/`gt`/
//!   `ge`/`add`/`sub`/`eq`/`ne` and fused constant comparisons/arithmetic outside `[-1024, 1024]`.
const std = @import("std");
const assert = std.debug.assert;
const arch = @import("jit_arch.zig");
const general_ir = @import("general_ir.zig");
const jc = @import("jit_common.zig");
const lc = @import("jit_lower_cold.zig");
const lo = @import("jit_lower_ops.zig");
const rt = @import("jit_rt.zig");
const rt_ops = @import("jit_rt_ops.zig");
const value = @import("value.zig");

const ValueId = value.ValueId;
const Inst = general_ir.Inst;
const Op = general_ir.Op;
const ColdStub = arch.ColdStub;
const Miss = arch.Miss;
const Err = error{OutOfMemory};

comptime {
    assert(value.tlc_int_min == std.math.minInt(i32));
    assert(value.tlc_int_max == std.math.maxInt(i32));
}

pub fn signed_cmp_cond(op: Op) arch.Cond {
    assert(op == .lt or op == .le or op == .gt or op == .ge);
    return switch (op) {
        .lt => .lt,
        .le => .le,
        .gt => .gt,
        .ge => .ge,
        else => unreachable,
    };
}

/// Inline small-int `\div` and `%` for `a in [-1024, 1024]` and `b in [1, 1024]`.
/// Any `b <= 0`, non-small-int, or non-integer operand bails cleanly to `jit_op_arith_slow`.
pub fn emit_div_mod_op(self: anytype, inst: Inst, abs_pc: u32, rel: u32) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(inst.op == .div_floor or inst.op == .mod_op);
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    const tos_in = self.tos_depth;
    try self.tos_load_2(w.w0, w.w1);
    const j1 = try lo.small_miss(self, w.w2, w.w0);
    // `(b - (small_int_zero + 1)) < 1024` holds iff `b` is a small int in `[1, 1024]`.
    try m.lea32(a, w.w2, w.w1, -@as(i32, jc.small_int_zero + 1));
    try m.cmpi32(a, w.w2, 1024);
    const j2 = try m.jcc(a, .hs);
    try m.subi32(a, w.w0, jc.small_int_zero);
    try m.subi32(a, w.w1, jc.small_int_zero);
    try m.div_mod_euclid32(a, inst.op == .mod_op);
    try m.addi32(a, w.w0, jc.small_int_zero);
    try self.tos_replace_2_with_1(w.w0);
    const res_pos = a.pos();
    for ([_]Miss{ j1, j2 }) |jp| {
        try self.cold(.tier_a_arith, jp, abs_pc, rel, .{
            .resume_pos = res_pos,
            .aux = @backingInt(inst.op),
            .tos_in = tos_in,
            .tos_out = self.tos_depth,
        });
    }
    assert(self.tos_depth == 1);
}

/// Converts `i64` result in `R.w3` to a `ValueId` in `R.w0`:
/// - small int `[-1024, 1024]` inline (zero C call, zero allocation);
/// - TLC i32 range via `jit_mk_int` (lock-free perm lookup before scratch alloc);
/// - outside TLC i32 range jumps to the caller's overflow miss patch (for exact TLC error).
fn emit_box_i64_w3(self: anytype, abs_pc: u32) Err!Miss {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(abs_pc < self.code.len);
    assert(self.tos_depth == 0);
    try m.mov64(a, w.w0, w.w3);
    try m.addi64(a, w.w0, 1024);
    try m.cmpi64(a, w.w0, jc.small_int_count);
    const j_big = try m.jcc(a, .hs);
    try m.addi32(a, w.w0, jc.small_int_base);
    const j_done = try m.jmp(a);
    m.bind(a, j_big);
    try m.sext32_to_64(a, w.w0, w.w3);
    try m.cmp64(a, w.w0, w.w3);
    const j_ovf = try m.jcc(a, .ne);
    try m.mov64(a, w.arg[0], w.ctx);
    try m.mov64(a, w.arg[1], w.w3);
    try m.call_abs(a, @intFromPtr(&rt_ops.jit_mk_int));
    try self.emit_check_u64_err(abs_pc);
    m.bind(a, j_done);
    return j_ovf;
}

/// Loads two operand ValueIds (from stack or stack+const), calls `shared_load_two_ints_pos`,
/// and returns the miss branch when either operand is not an `int_v`.
fn emit_probe_two_ints(self: anytype, comptime is_const: bool, c_vid: u32) Err!Miss {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(self.shared_load_two_ints_pos > 0);
    assert(self.tos_depth == 0);
    if (is_const) {
        try m.ld32(a, w.w0, w.sp, -4);
        try m.movi32(a, w.w1, c_vid);
    } else {
        try m.ld32(a, w.w0, w.sp, -8);
        try m.ld32(a, w.w1, w.sp, -4);
    }
    try m.call_to(a, self.shared_load_two_ints_pos);
    return m.jnz32(a, w.w0);
}

/// Cold `.tier_a_arith`: tries pooled-int `lt/le/gt/ge/add/sub` via `shared_load_two_ints` before
/// falling back to `jit_op_arith_slow`. Leaves result on top of the flushed stack (`replace2`).
pub fn emit_cold_arith(self: anytype, cs: ColdStub) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(self.shared_load_two_ints_pos > 0);
    assert(self.tos_depth == 0);
    const op: Op = @fromBackingInt(@intCast(cs.aux));
    const is_cmp = op == .lt or op == .le or op == .gt or op == .ge;
    const is_addsub = op == .add or op == .sub;
    if (!is_cmp and !is_addsub) return self.emit_tier_a_arith_direct(op, cs.abs_pc);

    const j_miss = try emit_probe_two_ints(self, false, 0);
    var j_ovf: ?Miss = null;
    if (is_cmp) {
        try m.cmp64(a, w.w3, w.w4);
        try m.setcc(a, signed_cmp_cond(op), w.w0);
    } else {
        if (op == .add) try m.add64(a, w.w3, w.w4) else try m.sub64(a, w.w3, w.w4);
        j_ovf = try emit_box_i64_w3(self, cs.abs_pc);
    }
    try m.replace2(a, w.w0);
    const j_ok = try m.jmp(a);
    m.bind(a, j_miss);
    if (j_ovf) |jo| m.bind(a, jo);
    try self.emit_tier_a_arith_direct(op, cs.abs_pc);
    m.bind(a, j_ok);
}

/// Cold `.tier_a_eq_push`: compares pooled `int_v` pairs directly before calling `jit_op_eq_slow`.
pub fn emit_cold_eq_push(self: anytype, cs: ColdStub) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(self.shared_load_two_ints_pos > 0);
    assert(self.tos_depth == 0);
    const j_miss = try emit_probe_two_ints(self, false, 0);
    try m.cmp64(a, w.w3, w.w4);
    try m.setcc(a, if (cs.aux != 0) .ne else .eq, w.w0);
    try m.replace2(a, w.w0);
    const j_ok = try m.jmp(a);
    m.bind(a, j_miss);
    const f = @intFromPtr(&rt.jit_op_eq_slow);
    try lc.call_checked(self, cs, f, &.{ .ctx, .{ .sp_load32 = -8 }, .{ .sp_load32 = -4 } });
    if (cs.aux != 0) try m.xori32(a, w.ret, 1);
    try m.replace2(a, w.ret);
    m.bind(a, j_ok);
}

/// Cold `.fused_add_const_slow`: pooled-int `x + c` / `x - c` before `jit_op_arith_slow`.
pub fn emit_cold_fused_add_const(self: anytype, cs: ColdStub) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(self.shared_load_two_ints_pos > 0);
    assert(self.tos_depth == 0);
    const op: Op = @fromBackingInt(@intCast(cs.aux2));
    assert(op == .add or op == .sub);
    const j_miss = try emit_probe_two_ints(self, true, @intCast(cs.aux));
    if (op == .add) try m.add64(a, w.w3, w.w4) else try m.sub64(a, w.w3, w.w4);
    const j_ovf = try emit_box_i64_w3(self, cs.abs_pc);
    try m.st32(a, w.w0, w.sp, -4);
    const j_ok = try m.jmp(a);
    m.bind(a, j_miss);
    m.bind(a, j_ovf);
    const arith = @intFromPtr(&rt.jit_op_arith_slow);
    try lc.call_checked(self, cs, arith, &.{
        .ctx, .{ .imm32 = cs.aux2 }, .{ .sp_load32 = -4 }, .{ .imm32 = @intCast(cs.aux) },
    });
    try m.st32(a, w.ret, w.sp, -4);
    m.bind(a, j_ok);
}

/// Cold `.fused_cmp_slow` (`is_const = false`) and `.fused_cmp_const_slow` (`is_const = true`).
pub fn emit_cold_fused_cmp(self: anytype, cs: ColdStub, comptime is_const: bool) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(self.shared_load_two_ints_pos > 0);
    assert(self.tos_depth == 0);
    const op_u32: u32 = if (is_const) @truncate(cs.aux) else @intCast(cs.aux);
    const cmp_op: Op = @fromBackingInt(@intCast(op_u32));
    const sc = signed_cmp_cond(cmp_op);
    const take_cc = if (cs.aux3 != 0) sc else sc.invert();
    const c_vid: u32 = if (is_const) @truncate(cs.aux >> 32) else 0;
    const j_miss = try emit_probe_two_ints(self, is_const, c_vid);
    try m.subi64(a, w.sp, if (is_const) 4 else 8);
    try m.cmp64(a, w.w3, w.w4);
    try m.jcc_to(a, take_cc, cs.aux2);
    try m.jmp_to(a, cs.resume_pos);
    m.bind(a, j_miss);
    const arith = @intFromPtr(&rt.jit_op_arith_slow);
    if (is_const) {
        try lc.call_checked(self, cs, arith, &.{
            .ctx, .{ .imm32 = op_u32 }, .{ .sp_load32 = -4 }, .{ .imm32 = c_vid },
        });
    } else {
        try lc.call_checked(self, cs, arith, &.{
            .ctx, .{ .imm32 = op_u32 }, .{ .sp_load32 = -8 }, .{ .sp_load32 = -4 },
        });
    }
    try m.subi64(a, w.sp, if (is_const) 4 else 8);
    try m.cmpi32(a, w.ret, cs.aux3);
    try m.jcc_to(a, .eq, cs.aux2);
    try m.jmp_to(a, cs.resume_pos);
}

/// Cold `.fused_eq_slow` (`is_const = false`) and `.fused_eq_const_slow` (`is_const = true`).
pub fn emit_cold_fused_eq(self: anytype, cs: ColdStub, comptime is_const: bool) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(self.shared_load_two_ints_pos > 0);
    assert(self.tos_depth == 0);
    const c_vid: u32 = if (is_const) @intCast(cs.aux) else 0;
    const j_miss = try emit_probe_two_ints(self, is_const, c_vid);
    try m.subi64(a, w.sp, if (is_const) 4 else 8);
    try m.cmp64(a, w.w3, w.w4);
    try m.jcc_to(a, .eq, cs.resume_pos);
    try m.jmp_to(a, cs.aux2);
    m.bind(a, j_miss);
    const eq = @intFromPtr(&rt.jit_op_eq_slow);
    if (is_const) {
        try lc.call_checked(self, cs, eq, &.{ .ctx, .{ .sp_load32 = -4 }, .{ .imm32 = c_vid } });
    } else {
        try lc.call_checked(self, cs, eq, &.{
            .ctx, .{ .sp_load32 = -8 }, .{ .sp_load32 = -4 },
        });
    }
    try m.subi64(a, w.sp, if (is_const) 4 else 8);
    try m.jnz32_to(a, w.ret, cs.resume_pos);
    try m.jmp_to(a, cs.aux2);
}

/// Fused `load_const(big_int) + lt/le/gt/ge + jmp/guard`: resolves `x` inline and compares 64-bit.
pub fn emit_fused_cmp_bigint_const_br(
    self: anytype,
    c_vid: ValueId,
    c_val: i64,
    cmp_op: Op,
    br: Inst,
    cmp_abs: u32,
    cmp_rel: u32,
) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(cmp_abs + 1 < self.code.len);
    assert(cmp_rel + 1 < self.unit_len);
    assert(!value.ValuePool.is_scratch(c_vid));
    try self.flush_to_max(1);
    const tos_in = self.tos_depth;
    try self.tos_load_1(w.w0);
    try self.emit_resolve_entry();
    try m.ld8(a, w.w2, w.entry, jc.entry_off_tag);
    try m.cmpi32(a, w.w2, jc.tag_int_v);
    const j1 = try m.jcc(a, .ne);
    try self.tos_pop_1_commit();
    try m.ld64(a, w.w3, w.entry, jc.entry_off_i);
    try m.movi64(a, w.w4, @bitCast(c_val));
    try m.cmp64(a, w.w3, w.w4);
    const take_cc = if (br.op == .jmp_true)
        signed_cmp_cond(cmp_op)
    else
        signed_cmp_cond(cmp_op).invert();
    const j_take = try m.jcc(a, take_cc);
    const fall_pos = a.pos();
    const j_end = try m.jmp(a);
    const take_pos = a.pos();
    m.bind(a, j_take);
    try lo.emit_branch_outcome(self, br, br.op == .jmp_true, cmp_abs + 1, cmp_rel + 1);
    m.bind(a, j_end);
    try self.cold(.fused_cmp_const_slow, j1, cmp_abs, cmp_rel, .{
        .resume_pos = fall_pos,
        .aux = (@as(u64, c_vid) << 32) | @backingInt(cmp_op),
        .aux2 = take_pos,
        .aux3 = @intFromBool(br.op == .jmp_true),
        .tos_in = tos_in,
    });
}
