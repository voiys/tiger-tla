//! Cross-ISA lowering of the compare/equality/branch peephole fusions (P1..P4, P6, P7, P10):
//! `add/sub const`, `not + br`, `cmp (const) + br`, `eq (const) + br` and `mk_tuple(2) + in_set`.
//! Free functions over `self: anytype` (a backend `JitCompiler`) using only `C.mac` / `C.R`; each
//! fusion keeps the unfused slow path as a cold stub that resumes into the inline fall-through.
//! Backends expose these as methods with `pub const emit_fused_not_br = lf.emit_fused_not_br;`.
const std = @import("std");
const assert = std.debug.assert;
const arch = @import("jit_arch.zig");
const general_ir = @import("general_ir.zig");
const jc = @import("jit_common.zig");
const lo = @import("jit_lower_ops.zig");
const rt = @import("jit_rt.zig");
const value = @import("value.zig");

const ValueId = value.ValueId;
const Inst = general_ir.Inst;
const Op = general_ir.Op;
const Miss = arch.Miss;
const Err = error{OutOfMemory};

/// Condition under which a fused compare branches: `true_cc` for `jmp_true`, else its inverse.
pub fn take_cond(true_cc: arch.Cond, br_op: Op) arch.Cond {
    assert(br_op == .jmp_true or br_op == .jmp_false or br_op == .guard_check);
    return if (br_op == .jmp_true) true_cc else true_cc.invert();
}

/// Whether the branch is taken on the "equal" outcome of an `eq`/`ne` fused with `br_op`.
pub fn take_on_eq(is_eq: bool, br_op: Op) bool {
    assert(br_op == .jmp_true or br_op == .jmp_false or br_op == .guard_check);
    return (is_eq and br_op == .jmp_true) or (!is_eq and br_op != .jmp_true);
}

pub fn emit_fused_add_const(
    self: anytype,
    c_vid: ValueId,
    is_add: bool,
    arith_abs: u32,
    arith_rel: u32,
) Err!void {
    const C = @TypeOf(self.*);
    const w = C.R;
    assert(c_vid >= jc.small_int_base);
    assert(c_vid < jc.small_int_base + jc.small_int_count);
    assert(arith_abs < self.code.len);
    assert(arith_rel < self.unit_len);
    const tos_in = self.tos_depth;
    const signed_c: i32 = @as(i32, @intCast(c_vid)) - @as(i32, @intCast(jc.small_int_zero));
    const delta: i32 = if (is_add) signed_c else -signed_c;
    try self.tos_load_1(w.w0);
    const j1 = try lo.small_miss(self, w.w2, w.w0);
    try C.mac.lea32(&self.a, w.w1, w.w0, delta);
    const j2 = try lo.small_miss(self, w.w2, w.w1);
    try self.tos_replace_1(w.w1);
    const res_pos = self.a.pos();
    const op_u32: u32 = @backingInt(if (is_add) Op.add else Op.sub);
    for ([_]Miss{ j1, j2 }) |jp| {
        try self.cold(.fused_add_const_slow, jp, arith_abs, arith_rel, .{
            .resume_pos = res_pos,
            .aux = c_vid,
            .aux2 = op_u32,
            .tos_in = tos_in,
            .tos_out = self.tos_depth,
        });
    }
}

pub fn emit_fused_not_br(self: anytype, br: Inst, not_abs: u32, not_rel: u32) Err!void {
    const C = @TypeOf(self.*);
    assert(not_abs + 1 < self.code.len);
    assert(not_rel + 1 < self.unit_len);
    assert(br.op == .jmp_false or br.op == .jmp_true or br.op == .guard_check);
    try self.flush_to_max(1);
    try self.tos_load_1(C.R.w0);
    try self.tos_pop_1_commit();
    try self.cold(.eval_failed, try lo.bool_miss(self, C.R.w0), not_abs, not_rel, .{});
    if (br.op == .guard_check) {
        const j_ok = try C.mac.jcc(&self.a, .lo);
        try lo.emit_guard_exit(self, not_abs + 1, not_rel + 1);
        C.mac.bind(&self.a, j_ok);
        return;
    }
    const cond: arch.Cond = if (br.op == .jmp_false) .eq else .lo;
    try self.emit_cond_jump_to_rel(cond, not_rel + 1, br.a);
}

const CmpTail = struct { fall_pos: u32, take_pos: u32 };

/// Flags are set: branch to the taken block on `cc`, otherwise fall through to `fall_pos`.
fn emit_cmp_tail(self: anytype, cc: arch.Cond, br: Inst, abs: u32, rel: u32) Err!CmpTail {
    const C = @TypeOf(self.*);
    assert(abs + 1 < self.code.len);
    assert(rel + 1 < self.unit_len);
    assert(self.tos_depth == 0);
    const j_take = try C.mac.jcc(&self.a, cc);
    const fall_pos = self.a.pos();
    const j_end = try C.mac.jmp(&self.a);
    const take_pos = self.a.pos();
    C.mac.bind(&self.a, j_take);
    try lo.emit_branch_outcome(self, br, br.op == .jmp_true, abs + 1, rel + 1);
    C.mac.bind(&self.a, j_end);
    return .{ .fall_pos = fall_pos, .take_pos = take_pos };
}

pub fn emit_fused_cmp_const_br(
    self: anytype,
    c_vid: ValueId,
    cmp_op: Op,
    br: Inst,
    cmp_abs: u32,
    cmp_rel: u32,
) Err!void {
    const C = @TypeOf(self.*);
    assert(cmp_abs + 1 < self.code.len);
    assert(cmp_rel + 1 < self.unit_len);
    assert(c_vid >= jc.small_int_base);
    assert(c_vid < jc.small_int_base + jc.small_int_count);
    try self.flush_to_max(1);
    const tos_in = self.tos_depth;
    try self.tos_load_1(C.R.w0);
    const j1 = try lo.small_miss(self, C.R.w2, C.R.w0);
    try self.tos_pop_1_commit();
    try C.mac.cmpi32(&self.a, C.R.w0, c_vid);
    const t = try emit_cmp_tail(self, take_cond(lo.cmp_cond(cmp_op), br.op), br, cmp_abs, cmp_rel);
    try self.cold(.fused_cmp_const_slow, j1, cmp_abs, cmp_rel, .{
        .resume_pos = t.fall_pos,
        .aux = (@as(u64, c_vid) << 32) | @backingInt(cmp_op),
        .aux2 = t.take_pos,
        .aux3 = @intFromBool(br.op == .jmp_true),
        .tos_in = tos_in,
    });
}

pub fn emit_fused_cmp_br(
    self: anytype,
    cmp_op: Op,
    br: Inst,
    cmp_abs: u32,
    cmp_rel: u32,
) Err!void {
    const C = @TypeOf(self.*);
    assert(cmp_abs + 1 < self.code.len);
    assert(cmp_rel + 1 < self.unit_len);
    assert(self.unit_base + cmp_rel == cmp_abs);
    const tos_in = self.tos_depth;
    try self.tos_load_2(C.R.w0, C.R.w1);
    const j1 = try lo.small_miss(self, C.R.w2, C.R.w0);
    const j2 = try lo.small_miss(self, C.R.w2, C.R.w1);
    try self.tos_pop_2_commit();
    try C.mac.cmp32(&self.a, C.R.w0, C.R.w1);
    const t = try emit_cmp_tail(self, take_cond(lo.cmp_cond(cmp_op), br.op), br, cmp_abs, cmp_rel);
    for ([_]Miss{ j1, j2 }) |jp| {
        try self.cold(.fused_cmp_slow, jp, cmp_abs, cmp_rel, .{
            .resume_pos = t.fall_pos,
            .aux = @backingInt(cmp_op),
            .aux2 = t.take_pos,
            .aux3 = @intFromBool(br.op == .jmp_true),
            .tos_in = tos_in,
        });
    }
}

// ---------------------------------------------------------------- eq + branch

/// Untyped model value or string constant: unequal tags of a non-model value are decided inline.
fn emit_eq_const_str_or_untyped_mv(
    self: anytype,
    ce: value.Entry,
    slow_j: *[3]Miss,
    j_eq2: *?Miss,
) Err!usize {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(ce.tag == .str_v or (ce.tag == .model_v and ce.b == 0));
    assert(self.a.pos() > 0);
    if (ce.tag == .model_v) {
        try m.cmpi32(a, w.w2, jc.tag_model_v);
        const j_not_mv = try m.jcc(a, .ne);
        try m.ld32(a, w.w3, w.entry, jc.entry_off_b);
        slow_j[0] = try m.jnz32(a, w.w3);
        try m.ld32(a, w.w2, w.entry, jc.entry_off_a);
        try m.cmpi32(a, w.w2, ce.a);
        j_eq2.* = try m.jcc(a, .eq);
        m.bind(a, j_not_mv);
        return 1;
    }
    try m.cmpi32(a, w.w2, jc.tag_str_v);
    const j_not_str = try m.jcc(a, .ne);
    try m.ld32(a, w.w2, w.entry, jc.entry_off_a);
    try m.cmpi32(a, w.w2, ce.a);
    j_eq2.* = try m.jcc(a, .eq);
    const j_ne = try m.jmp(a);
    m.bind(a, j_not_str);
    try m.cmpi32(a, w.w2, jc.tag_model_v);
    slow_j[0] = try m.jcc(a, .ne);
    try m.ld32(a, w.w3, w.entry, jc.entry_off_b);
    slow_j[1] = try m.jnz32(a, w.w3);
    m.bind(a, j_ne);
    return 2;
}

/// Type guard of `eq` against constant `c_vid` (value in `w0`, not identical): emits the inline
/// decision and returns how many `slow_j` entries need a cold stub; `j_eq2` is the equal exit.
fn emit_eq_const_tag_guard(
    self: anytype,
    c_vid: ValueId,
    ce: value.Entry,
    is_small: bool,
    slow_j: *[3]Miss,
    j_eq2: *?Miss,
) Err!usize {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(self.code.len > 0);
    assert(self.a.pos() > 0);
    assert(!value.ValuePool.is_scratch(c_vid));
    if (c_vid <= 1) {
        slow_j[0] = try lo.bool_miss(self, w.w0);
        return 1;
    }
    if (is_small) {
        slow_j[0] = try lo.small_miss(self, w.w2, w.w0);
        return 1;
    }
    try self.emit_resolve_entry();
    try m.ld8(a, w.w2, w.entry, jc.entry_off_tag);
    if ((ce.tag == .model_v and ce.b == 0) or ce.tag == .str_v) {
        return emit_eq_const_str_or_untyped_mv(self, ce, slow_j, j_eq2);
    }
    try m.cmpi32(a, w.w2, @backingInt(ce.tag));
    slow_j[0] = try m.jcc(a, .ne);
    if (ce.tag == .int_v) {
        try m.ld64(a, w.w3, w.entry, jc.entry_off_i);
        try m.movi64(a, w.w4, @bitCast(ce.i));
        try m.cmp64(a, w.w3, w.w4);
        j_eq2.* = try m.jcc(a, .eq);
        return 1;
    }
    if (ce.tag == .tuple and ce.n == 0) {
        try m.ld32(a, w.w2, w.entry, jc.entry_off_n);
        j_eq2.* = try m.jz32(a, w.w2);
        return 1;
    }
    if (ce.tag == .set_enum and ce.b == 0 and ce.n == 0) {
        try m.ld32(a, w.w2, w.entry, jc.entry_off_b);
        slow_j[1] = try m.jnz32(a, w.w2);
        try m.ld32(a, w.w2, w.entry, jc.entry_off_n);
        j_eq2.* = try m.jz32(a, w.w2);
        return 2;
    }
    var n_slow: usize = 1;
    if (ce.tag == .model_v) {
        try m.ld32(a, w.w2, w.entry, jc.entry_off_b);
        try m.cmpi32(a, w.w2, ce.b);
        slow_j[1] = try m.jcc(a, .ne);
        n_slow = 2;
    }
    try m.ld32(a, w.w2, w.entry, jc.entry_off_a);
    try m.cmpi32(a, w.w2, ce.a);
    j_eq2.* = try m.jcc(a, .eq);
    return n_slow;
}

pub fn try_emit_fused_eq_const_br(
    self: anytype,
    c_vid: ValueId,
    is_eq: bool,
    br: Inst,
    eq_abs: u32,
    eq_rel: u32,
) Err!bool {
    const C = @TypeOf(self.*);
    const m = C.mac;
    assert(eq_abs + 1 < self.code.len);
    assert(eq_rel + 1 < self.unit_len);
    assert(self.unit_base + eq_rel == eq_abs);
    if (value.ValuePool.is_scratch(c_vid)) return false;
    const ce = self.pool.get(c_vid);
    const is_small = c_vid >= jc.small_int_base and
        c_vid < jc.small_int_base + jc.small_int_count;
    const is_empty_col = (ce.tag == .tuple and ce.n == 0) or
        (ce.tag == .set_enum and ce.b == 0 and ce.n == 0);
    if (!(c_vid <= 1 or is_small or ce.tag == .int_v or ce.tag == .str_v or
        ce.tag == .model_v or is_empty_col))
    {
        return false;
    }
    try self.flush_to_max(1);
    const tos_in = self.tos_depth;
    const on_eq = take_on_eq(is_eq, br.op);
    try self.tos_load_1(C.R.w0);
    try m.cmpi32(&self.a, C.R.w0, c_vid);
    const j_eq1 = try m.jcc(&self.a, .eq);
    var slow_j: [3]Miss = undefined;
    var j_eq2: ?Miss = null;
    const n_slow = try emit_eq_const_tag_guard(self, c_vid, ce, is_small, &slow_j, &j_eq2);
    if (tos_in == 0) try m.subi64(&self.a, C.R.sp, 4);
    const ne_after = self.a.pos();
    self.tos_depth = 0;
    if (!on_eq) try lo.emit_branch_outcome(self, br, !is_eq, eq_abs + 1, eq_rel + 1);
    const j_done = try m.jmp(&self.a);

    m.bind(&self.a, j_eq1);
    if (j_eq2) |j| m.bind(&self.a, j);
    if (tos_in == 0) try m.subi64(&self.a, C.R.sp, 4);
    const eq_after = self.a.pos();
    if (on_eq) try lo.emit_branch_outcome(self, br, is_eq, eq_abs + 1, eq_rel + 1);
    m.bind(&self.a, j_done);
    for (slow_j[0..n_slow]) |jp| {
        try self.cold(.fused_eq_const_slow, jp, eq_abs, eq_rel, .{
            .resume_pos = eq_after,
            .aux = c_vid,
            .aux2 = ne_after,
            .tos_in = tos_in,
        });
    }
    return true;
}

pub fn emit_fused_eq_br(
    self: anytype,
    is_eq: bool,
    br: Inst,
    eq_abs: u32,
    eq_rel: u32,
) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    assert(eq_abs + 1 < self.code.len);
    assert(eq_rel + 1 < self.unit_len);
    assert(br.op == .jmp_false or br.op == .jmp_true or br.op == .guard_check);
    const tos_in = self.tos_depth;
    const on_eq = take_on_eq(is_eq, br.op);
    const j = try lo.emit_eq_core_checks(self);
    const pop_bytes: u32 = if (tos_in < 2) @as(u32, 2 - tos_in) * 4 else 0;

    m.bind(&self.a, j.j_ne1);
    m.bind(&self.a, j.j_ne2);
    if (tos_in < 2) try m.subi64(&self.a, C.R.sp, pop_bytes);
    const ne_after = self.a.pos();
    self.tos_depth = 0;
    if (!on_eq) try lo.emit_branch_outcome(self, br, !is_eq, eq_abs + 1, eq_rel + 1);
    const j_done = try m.jmp(&self.a);

    m.bind(&self.a, j.j_eq1);
    m.bind(&self.a, j.j_eq2);
    m.bind(&self.a, j.j_eq3);
    if (tos_in < 2) try m.subi64(&self.a, C.R.sp, pop_bytes);
    const eq_after = self.a.pos();
    if (on_eq) try lo.emit_branch_outcome(self, br, is_eq, eq_abs + 1, eq_rel + 1);

    m.bind(&self.a, j_done);
    for (j.slow) |jp| {
        try self.cold(.fused_eq_slow, jp, eq_abs, eq_rel, .{
            .resume_pos = eq_after,
            .aux2 = ne_after,
            .tos_in = tos_in,
        });
    }
}

/// P10: `mk_tuple(2) + load + in_set/not_in_set` becomes one zero-allocation helper call.
pub fn try_emit_fused_pair_in_set(
    self: anytype,
    op0: Inst,
    op1: Inst,
    abs_pc: u32,
    rel: u32,
) Err!bool {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const ar = C.R.arg;
    assert(abs_pc + 1 < self.code.len);
    assert(rel + 1 < self.unit_len);
    assert(self.unit_base + rel == abs_pc);
    if (op0.op != .mk_tuple or op0.a != 2) return false;
    if (rel + 2 >= self.unit_len or self.is_target.items[rel + 2]) return false;
    const op2 = self.code[abs_pc + 2];
    if (op2.op != .in_set and op2.op != .not_in_set) return false;
    if (!jc.is_safe_pair_set_load(self, op1)) return false;
    try self.flush_tos();
    try jc.emit_inst(self, op1, abs_pc + 1, rel + 1);
    try self.flush_tos();
    try m.ld32(&self.a, ar[4], C.R.sp, -4);
    try m.ld32(&self.a, ar[3], C.R.sp, -8);
    try m.ld32(&self.a, ar[2], C.R.sp, -12);
    try m.subi64(&self.a, C.R.sp, 12);
    try m.st64(&self.a, C.R.sp, C.R.ctx, jc.off_sp);
    try m.mov64(&self.a, ar[0], C.R.ctx);
    try m.movi32(&self.a, ar[1], @intFromBool(op2.op == .in_set));
    try m.call_abs(&self.a, @intFromPtr(&rt.jit_op_pair_in_set));
    try self.emit_check_u64_err(abs_pc + 2);
    try self.tos_push_reg(C.R.ret);
    return true;
}

test "take_cond and take_on_eq pick the branch-taken outcome" {
    try std.testing.expectEqual(arch.Cond.lo, take_cond(.lo, .jmp_true));
    try std.testing.expectEqual(arch.Cond.hs, take_cond(.lo, .jmp_false));
    try std.testing.expectEqual(arch.Cond.ls, take_cond(.hi, .guard_check));
    try std.testing.expect(take_on_eq(true, .jmp_true) and !take_on_eq(true, .jmp_false));
    try std.testing.expect(take_on_eq(false, .jmp_false) and !take_on_eq(false, .jmp_true));
    try std.testing.expect(take_on_eq(false, .guard_check));
}
