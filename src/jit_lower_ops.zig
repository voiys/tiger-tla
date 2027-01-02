//! Cross-ISA lowering of unit compilation and the stack, arithmetic, equality and boolean/control
//! instruction families. Free functions over `self: anytype` (a backend `JitCompiler`); the ISA
//! lives behind `C.mac` / `C.R`, so instruction selection per backend is unchanged and nothing is
//! indirect. Work registers are the neutral `R.w0..w4` (disjoint from the TOS cache on both ISAs).
//! Backends expose these as methods with `pub const compile_unit = lo.compile_unit;`.
const std = @import("std");
const assert = std.debug.assert;
const arch = @import("jit_arch.zig");
const general_ir = @import("general_ir.zig");
const jc = @import("jit_common.zig");
const lb = @import("jit_lower_build.zig");
const lc = @import("jit_lower_cold.zig");
const lcl = @import("jit_lower_call.zig");
const lct = @import("jit_lower_ctor.zig");
const lid = @import("jit_lower_indom.zig");
const ll = @import("jit_lower_load.zig");
const lt = @import("jit_lower_tos.zig");
const rt = @import("jit_rt.zig");
const value = @import("value.zig");

const Inst = general_ir.Inst;
const Op = general_ir.Op;
const UnitSpan = jc.UnitSpan;
const Miss = arch.Miss;
const Err = error{OutOfMemory};
const invalid_u16 = general_ir.invalid_u16;

// ---------------------------------------------------------------- shared tiny helpers

/// Unsigned condition under which the small-int comparison `op` holds (encodings are monotonic).
pub fn cmp_cond(op: Op) arch.Cond {
    assert(op == .lt or op == .le or op == .gt or op == .ge);
    return switch (op) {
        .lt => .lo,
        .le => .ls,
        .gt => .hi,
        else => .hs,
    };
}

/// Branch (patched later) when `src` is not a small-int ValueId; clobbers `tmp`.
pub fn small_miss(self: anytype, tmp: anytype, src: anytype) Err!Miss {
    const C = @TypeOf(self.*);
    assert(tmp != src);
    assert(self.tos_depth <= 2);
    try C.mac.lea32(&self.a, tmp, src, -@as(i32, jc.small_int_base));
    try C.mac.cmpi32(&self.a, tmp, jc.small_int_count);
    const m = try C.mac.jcc(&self.a, .hs);
    assert(m.is_cond);
    assert(m.pos < self.a.pos());
    return m;
}

/// Compares `r` against 1 and branches (patched later) when it is not a boolean (`r > 1`).
pub fn bool_miss(self: anytype, r: anytype) Err!Miss {
    const C = @TypeOf(self.*);
    assert(self.tos_depth <= 2);
    assert(r != C.R.sp);
    try C.mac.cmpi32(&self.a, r, 1);
    const m = try C.mac.jcc(&self.a, .hi);
    assert(m.is_cond);
    assert(m.pos < self.a.pos());
    return m;
}

// ---------------------------------------------------------------- unit compilation

pub fn compile_unit(self: anytype, u: UnitSpan) Err!void {
    const C = @TypeOf(self.*);
    assert(u.len > 0);
    assert(@as(usize, u.entry) + u.len <= self.code.len);
    assert(self.exit_epilogue_pos > 0);
    assert(self.exit_fallback_pos > 0);
    self.unit_base = u.entry;
    self.unit_len = u.len;
    self.cur_ev = invalid_u16;
    self.cur_ev_child = invalid_u16;
    self.cur_ev_nodes = @splat(invalid_u16);
    self.rel_offs.clearRetainingCapacity();
    self.jumps.clearRetainingCapacity();
    self.colds.clearRetainingCapacity();
    self.tos_depth = 0;
    try self.rel_offs.resize(self.gpa, u.len);
    @memset(self.rel_offs.items, rt.invalid_pc);
    try jc.mark_branch_targets(self.gpa, self.code, u, &self.is_target);
    try jc.compute_block_high_waters(
        self.gpa,
        self.code,
        u,
        self.is_target.items,
        &self.block_hw,
    );

    var rel: u32 = 0;
    while (rel < u.len) {
        const abs_pc = u.entry + rel;
        if (self.is_target.items[rel]) {
            try self.flush_tos();
            self.cur_ev_child = invalid_u16;
            self.cur_ev_nodes = @splat(invalid_u16);
        }
        const hw = self.block_hw.items[rel];
        if (hw > 0) try self.flush_tos();
        const off = self.a.pos();
        self.rel_offs.items[rel] = off;
        self.pc_to_off[abs_pc] = off;
        if (hw > 0) {
            assert(self.tos_depth == 0);
            try C.mac.lea64(&self.a, C.R.w0, C.R.sp, @as(u32, hw) * 4);
            try C.mac.cmp_mem64(&self.a, C.R.w0, C.R.ctx, jc.off_send);
            try C.mac.jcc_to(&self.a, .hi, self.exit_fallback_pos);
        }
        const step: u32 = if (try lt.try_emit_fused(self, abs_pc, rel)) |extra|
            1 + extra
        else if (try lid.try_emit_fused_load_in_domain(self, abs_pc, rel))
            2
        else blk: {
            try jc.emit_inst(self, self.code[abs_pc], abs_pc, rel);
            break :blk 1;
        };
        rel += step;
        if (rel < u.len and self.is_target.items[rel]) try self.flush_tos();
    }
    try self.flush_tos();
    try lc.emit_cold_stubs(self);
    lt.patch_unit_jumps(self);
}

// ---------------------------------------------------------------- branch tails

/// Guard failure tail: an exhausted choice stack finishes the action, otherwise the shared
/// `guard_fail` cold stub backtracks.
pub fn emit_guard_exit(self: anytype, abs_pc: u32, rel: u32) Err!void {
    const C = @TypeOf(self.*);
    assert(self.exit_action_done_pos > 0);
    assert(self.tos_depth == 0);
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    try C.mac.jz_mem32_to(&self.a, C.R.ctx, jc.off_cp, self.exit_action_done_pos);
    try self.cold(.guard_fail, try C.mac.jmp(&self.a), abs_pc, rel, .{});
}

/// Emits the taken-branch tail of a fused compare/eq: a jump, or the guard failure exit.
pub fn emit_branch_outcome(
    self: anytype,
    br: Inst,
    cond_true: bool,
    br_abs: u32,
    br_rel: u32,
) Err!void {
    assert(br_abs < self.code.len);
    assert(br_rel < self.unit_len);
    assert(self.tos_depth == 0);
    const take_branch = switch (br.op) {
        .jmp_false, .guard_check => !cond_true,
        .jmp_true => cond_true,
        else => unreachable,
    };
    if (!take_branch) return;
    if (br.op == .guard_check) return emit_guard_exit(self, br_abs, br_rel);
    try self.emit_jump_to_rel(br_rel, br.a);
}

// ---------------------------------------------------------------- generic instruction tail

pub fn emit_inst_rest(self: anytype, inst: Inst, abs_pc: u32, rel: u32) Err!void {
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.unit_base + rel == abs_pc);
    const misc = @intFromPtr(&rt.jit_op_stack_misc);
    switch (inst.op) {
        .eq_cur_nxt_var => return ll.emit_eq_cur_nxt_var(self, inst, abs_pc, rel),
        .eq_nxt_var_except1, .eq_fcn_except1 => {
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        },
        .field_access => return lcl.emit_field_access(self, inst, abs_pc, rel),
        .fcn_apply => return lcl.emit_fcn_apply(self, inst, abs_pc, rel),
        .in_set, .not_in_set => return self.emit_membership(inst, abs_pc, rel),
        .in_domain => return lid.emit_in_domain(self, inst, abs_pc),
        .set_cup, .set_diff => {
            if (inst.flags <= 1) return lct.emit_set_cup_diff_cached(self, inst, abs_pc);
            const arg = @as(u32, @backingInt(inst.op)) | (@as(u32, inst.flags) << 8);
            const bin = @intFromPtr(&rt.jit_op_binary_stdlib);
            return lcl.emit_tier_a_u32_stack(self, bin, arg, abs_pc);
        },
        .set_cap, .seq_cat, .fcn_single, .fcn_combine, .fcn_set => {
            const arg = @as(u32, @backingInt(inst.op)) | (@as(u32, inst.flags) << 8);
            const bin = @intFromPtr(&rt.jit_op_binary_stdlib);
            return lcl.emit_tier_a_u32_stack(self, bin, arg, abs_pc);
        },
        .powerset, .big_union, .domain => return lcl.emit_tier_a_u32_stack(
            self,
            @intFromPtr(&rt.jit_op_unary_val),
            @backingInt(inst.op),
            abs_pc,
        ),
        .call_builtin => return lcl.emit_builtin_op(self, inst, abs_pc, rel),
        .check_in_set => return self.emit_check_in_set(inst, abs_pc, rel),
        .check_set => if (inst.flags == 3)
            return self.emit_tier_a_inst_stack(misc, inst, abs_pc)
        else
            return self.emit_check_set(inst, abs_pc, rel),
        .mk_tuple, .mk_record, .mk_set => return lct.emit_ctor_op(self, inst, abs_pc, rel),
        .mk_rec_set, .cross, .subseteq, .set_enum_subseteq, .assert_true => {
            return self.emit_tier_a_inst_stack(misc, inst, abs_pc);
        },
        .rec_fold_rev_reduce => {
            const reduce = @import("general_ir_recfold_rt.zig").jit_reduce;
            return self.emit_tier_a_inst_stack(@intFromPtr(&reduce), inst, abs_pc);
        },
        .build_begin, .build_push_filter, .build_push_val, .build_push_kv, .build_end => {
            if (inst.flags == 4 and (inst.op == .build_begin or inst.op == .build_push_val))
                return @import("jit_lower_recfold.zig").emit(self, inst, abs_pc);
            return lb.emit_build_op(self, inst, abs_pc);
        },
        else => return lc.emit_inst_tier_b(self, inst, abs_pc, rel),
    }
}

// ---------------------------------------------------------------- stack & local ops

pub fn emit_stack_op(self: anytype, inst: Inst, abs_pc: u32, rel: u32) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.unit_base + rel == abs_pc);
    switch (inst.op) {
        .load_const => try self.tos_push_imm(self.model.consts[inst.a]),
        .load_packed_const => {
            const pc = self.pcode orelse return self.emit_tier_a_load_var_inline(inst, abs_pc);
            try self.tos_push_imm(pc.extra_consts[inst.a]);
        },
        .load_local => {
            try self.flush_to_max(1);
            try m.ld32(&self.a, C.R.tos[self.tos_depth], C.R.loc, @as(i32, inst.a) * 4);
            self.tos_depth += 1;
        },
        .store_local => {
            const off: i32 = @as(i32, inst.a) * 4;
            if (self.tos_depth == 0) {
                try m.ld32_pre(&self.a, C.R.w0, C.R.sp, 4);
                try m.st32(&self.a, C.R.w0, C.R.loc, off);
            } else {
                try m.st32(&self.a, C.R.tos[self.tos_depth - 1], C.R.loc, off);
                self.tos_depth -= 1;
            }
        },
        .clear_locals => {
            if (comptime !C.mac.caps.st_imm_direct) try m.movi32(&self.a, C.R.w0, value.none);
            var k: u16 = 0;
            while (k < inst.b) : (k += 1) {
                const off: i32 = @as(i32, inst.a + k) * 4;
                if (comptime C.mac.caps.st_imm_direct) {
                    try m.st32_imm(&self.a, C.R.loc, off, value.none, C.R.w0);
                } else {
                    try m.st32(&self.a, C.R.w0, C.R.loc, off);
                }
            }
        },
        .pop => try self.tos_pop_1_commit(),
        .dup => {
            try self.tos_load_1(C.R.w0);
            try self.tos_push_reg(C.R.w0);
        },
        .jmp_if_cached => {
            try self.flush_tos();
            if (inst.b >= self.unit_len) {
                return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_call_ret), abs_pc);
            }
            try m.ld32(&self.a, C.R.w0, C.R.loc, @as(i32, inst.a) * 4);
            const j_miss = try m.jnone32(&self.a, C.R.w0);
            try self.emit_stack_push_w0();
            try self.emit_jump_to_rel(rel, inst.b);
            m.bind(&self.a, j_miss);
        },
        else => unreachable,
    }
}

// ---------------------------------------------------------------- arithmetic & comparisons

pub fn emit_neg_op(self: anytype, abs_pc: u32, rel: u32) Err!void {
    const C = @TypeOf(self.*);
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.unit_base + rel == abs_pc);
    const tos_in = self.tos_depth;
    try self.tos_load_1(C.R.w0);
    const j1 = try small_miss(self, C.R.w2, C.R.w0);
    try C.mac.movi32(&self.a, C.R.w1, jc.small_int_zero * 2);
    try C.mac.sub32(&self.a, C.R.w1, C.R.w0);
    try self.tos_replace_1(C.R.w1);
    try self.cold(.tier_a_neg, j1, abs_pc, rel, .{
        .resume_pos = self.a.pos(),
        .tos_in = tos_in,
        .tos_out = self.tos_depth,
    });
    assert(self.tos_depth >= 1);
    assert(self.tos_depth <= 2);
}

pub fn emit_arith_op(self: anytype, inst: Inst, abs_pc: u32, rel: u32) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.unit_base + rel == abs_pc);
    if (inst.op == .neg) return emit_neg_op(self, abs_pc, rel);
    const tos_in = self.tos_depth;
    try self.tos_load_2(w.w0, w.w1);
    const j1 = try small_miss(self, w.w2, w.w0);
    const j2 = try small_miss(self, w.w2, w.w1);
    var j3: ?Miss = null;
    switch (inst.op) {
        .lt, .le, .gt, .ge => {
            try m.cmp32(&self.a, w.w0, w.w1);
            try m.setcc(&self.a, cmp_cond(inst.op), w.w0);
        },
        .add => try m.add_rebias32(&self.a, w.w0, w.w0, w.w1, jc.small_int_zero),
        .sub => {
            try m.sub32(&self.a, w.w0, w.w1);
            try m.addi32(&self.a, w.w0, jc.small_int_zero);
        },
        .mul => {
            try m.subi32(&self.a, w.w0, jc.small_int_zero);
            try m.subi32(&self.a, w.w1, jc.small_int_zero);
            try m.mul32(&self.a, w.w0, w.w1);
            try m.addi32(&self.a, w.w0, jc.small_int_zero);
        },
        else => unreachable,
    }
    if (inst.op == .add or inst.op == .sub or inst.op == .mul) {
        j3 = try small_miss(self, w.w2, w.w0);
    }
    try self.tos_replace_2_with_1(w.w0);
    const res_pos = self.a.pos();
    for ([_]?Miss{ j1, j2, j3 }) |mj| {
        const jp = mj orelse continue;
        try self.cold(.tier_a_arith, jp, abs_pc, rel, .{
            .resume_pos = res_pos,
            .aux = @backingInt(inst.op),
            .tos_in = tos_in,
            .tos_out = self.tos_depth,
        });
    }
    assert(self.tos_depth == 1);
}

// ---------------------------------------------------------------- equality

pub const EqJumps = struct {
    j_eq1: Miss,
    j_eq2: Miss,
    j_eq3: Miss,
    j_ne1: Miss,
    j_ne2: Miss,
    slow: [6]Miss,
};

fn emit_eq_diff_tag_checks(self: anytype, j_diff: Miss, slow_out: *[3]Miss) Err!Miss {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(j_diff.is_cond);
    assert(self.code.len > 0);
    m.bind(a, j_diff);
    try m.cmpi32(a, w.w2, jc.tag_model_v);
    const j_chk_b = try m.jcc(a, .ne);
    try m.ld32(a, w.w4, w.entry, jc.entry_off_b);
    slow_out[0] = try m.jnz32(a, w.w4);
    const j_ne4 = try m.jmp(a);
    m.bind(a, j_chk_b);
    try m.cmpi32(a, w.w3, jc.tag_model_v);
    slow_out[1] = try m.jcc(a, .ne);
    try m.ld32(a, w.w4, w.ids, jc.entry_off_b);
    slow_out[2] = try m.jnz32(a, w.w4);
    return j_ne4;
}

/// Inline equality of the two stack tops: identical ids, small ints, scalar booleans, and equal
/// or provably different entries; everything else is returned in `slow` for the cold runtime path.
pub fn emit_eq_core_checks(self: anytype) Err!EqJumps {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(self.tos_depth <= 2);
    assert(self.shared_resolve_scratch_pos > 0);
    assert(self.code.len > 0);
    try self.tos_load_2(w.w0, w.w1);
    try m.cmp32(a, w.w0, w.w1);
    const j_eq1 = try m.jcc(a, .eq);
    const j_nsi = try small_miss(self, w.w2, w.w0);
    try m.lea32(a, w.w3, w.w1, -@as(i32, jc.small_int_base));
    try m.cmpi32(a, w.w3, jc.small_int_count);
    const j_ne1 = try m.jcc(a, .lo);

    m.bind(a, j_nsi);
    try m.or3_32(a, w.w2, w.w0, w.w1);
    const j_s1 = try m.jneg32(a, w.w2);
    try m.cmpi32(a, w.w2, 1);
    const j_ne2 = try m.jcc(a, .ls);
    try m.entry_addr(a, w.entry, w.w0);
    try m.entry_addr(a, w.ids, w.w1);
    try m.ld8(a, w.w2, w.entry, jc.entry_off_tag);
    try m.ld8(a, w.w3, w.ids, jc.entry_off_tag);
    try m.cmp32(a, w.w2, w.w3);
    const j_diff = try m.jcc(a, .ne);
    try m.cmpi32(a, w.w2, jc.tag_int_v);
    const j_int = try m.jcc(a, .eq);
    try m.cmpi32(a, w.w2, jc.tag_str_v);
    const j_str = try m.jcc(a, .eq);
    try m.cmpi32(a, w.w2, jc.tag_model_v);
    const j_s3 = try m.jcc(a, .ne);
    try m.ld32(a, w.w4, w.entry, jc.entry_off_b);
    try m.ld32(a, w.w3, w.ids, jc.entry_off_b);
    try m.cmp32(a, w.w4, w.w3);
    const j_s4 = try m.jcc(a, .ne);
    m.bind(a, j_str);
    try m.ld32(a, w.w4, w.entry, jc.entry_off_a);
    try m.ld32(a, w.w3, w.ids, jc.entry_off_a);
    try m.cmp32(a, w.w4, w.w3);
    const j_eq2 = try m.jcc(a, .eq);
    const j_ne3 = try m.jmp(a);

    m.bind(a, j_int);
    try m.ld64(a, w.w4, w.entry, jc.entry_off_i);
    try m.ld64(a, w.w3, w.ids, jc.entry_off_i);
    try m.cmp64(a, w.w4, w.w3);
    const j_eq3 = try m.jcc(a, .eq);
    const j_ne5 = try m.jmp(a);

    var diff_slow: [3]Miss = undefined;
    const j_ne4 = try emit_eq_diff_tag_checks(self, j_diff, &diff_slow);
    m.bind(a, j_ne3);
    m.bind(a, j_ne4);
    m.bind(a, j_ne5);
    return .{
        .j_eq1 = j_eq1,
        .j_eq2 = j_eq2,
        .j_eq3 = j_eq3,
        .j_ne1 = j_ne1,
        .j_ne2 = j_ne2,
        .slow = .{ j_s1, diff_slow[0], diff_slow[1], diff_slow[2], j_s3, j_s4 },
    };
}

pub fn emit_eq_op(self: anytype, inst: Inst, abs_pc: u32, rel: u32) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.unit_base + rel == abs_pc);
    if (inst.op == .eqv) {
        try self.tos_load_2(w.w0, w.w1);
        try self.push_cold_at(.eval_failed, try bool_miss(self, w.w0), abs_pc, rel);
        try self.push_cold_at(.eval_failed, try bool_miss(self, w.w1), abs_pc, rel);
        try m.eq_bool32(&self.a, w.w0, w.w1);
        return self.tos_replace_2_with_1(w.w0);
    }
    if (inst.flags != 0) {
        return lct.emit_eq_compound(self, inst, abs_pc, rel);
    }
    const tos_in = self.tos_depth;
    const eq_val: u32 = @intFromBool(inst.op == .eq);
    const j = try emit_eq_core_checks(self);
    m.bind(&self.a, j.j_ne1);
    m.bind(&self.a, j.j_ne2);
    try m.movi32(&self.a, w.w0, 1 - eq_val);
    const j_done = try m.jmp(&self.a);
    m.bind(&self.a, j.j_eq1);
    m.bind(&self.a, j.j_eq2);
    m.bind(&self.a, j.j_eq3);
    try m.movi32(&self.a, w.w0, eq_val);
    m.bind(&self.a, j_done);
    try self.tos_replace_2_with_1(w.w0);
    const res_pos = self.a.pos();
    for (j.slow) |jp| {
        try self.cold(.tier_a_eq_push, jp, abs_pc, rel, .{
            .resume_pos = res_pos,
            .aux = @intFromBool(inst.op == .ne),
            .tos_in = tos_in,
            .tos_out = self.tos_depth,
        });
    }
}

// ---------------------------------------------------------------- bool & control flow

/// `ret_val` / `ret_bool`: records the outcome tag and value, then leaves through the epilogue.
pub fn emit_ret_exit(
    self: anytype,
    tag: u32,
    check_bool: bool,
    abs_pc: u32,
    rel: u32,
) Err!void {
    const C = @TypeOf(self.*);
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(tag == rt.out_val or tag == rt.out_bool);
    try self.tos_load_1(C.R.w0);
    if (check_bool) {
        try self.push_cold_at(.eval_failed, try bool_miss(self, C.R.w0), abs_pc, rel);
    }
    try C.mac.st32_imm(&self.a, C.R.ctx, jc.off_otag, tag, C.R.w1);
    try C.mac.st32(&self.a, C.R.w0, C.R.ctx, jc.off_oval);
    try C.mac.jmp_to(&self.a, self.exit_epilogue_pos);
    self.tos_depth = 0;
}

pub fn emit_bool_ctrl_op(self: anytype, inst: Inst, abs_pc: u32, rel: u32) Err!void {
    const C = @TypeOf(self.*);
    const w0 = C.R.w0;
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.unit_base + rel == abs_pc);
    switch (inst.op) {
        .not_op => {
            try self.tos_load_1(w0);
            try self.push_cold_at(.eval_failed, try bool_miss(self, w0), abs_pc, rel);
            try C.mac.xori32(&self.a, w0, 1);
            try self.tos_replace_1(w0);
        },
        .to_bool => {
            try self.tos_load_1(w0);
            try self.push_cold_at(.eval_failed, try bool_miss(self, w0), abs_pc, rel);
        },
        .jmp => {
            try self.flush_tos();
            try self.emit_jump_to_rel(rel, inst.a);
        },
        .jmp_false, .jmp_true => try emit_jmp_cond(self, inst, abs_pc, rel),
        .jmp_false_keep, .jmp_true_keep => try emit_jmp_keep(self, inst, abs_pc, rel),
        .imp_check => try emit_imp_check(self, inst, abs_pc, rel),
        .guard_check => try emit_guard_check(self, abs_pc, rel),
        .ret_val => try emit_ret_exit(self, rt.out_val, false, abs_pc, rel),
        .ret_bool => try emit_ret_exit(self, rt.out_bool, true, abs_pc, rel),
        .case_fail => {
            try self.push_cold_at(.eval_failed, try C.mac.jmp(&self.a), abs_pc, rel);
            self.tos_depth = 0;
        },
        .fallback_ast => {
            try C.mac.jmp_to(&self.a, self.exit_fallback_pos);
            self.tos_depth = 0;
        },
        else => unreachable,
    }
    assert(self.tos_depth <= 2);
}

/// Consumes the stack top into a register: the cached TOS register, or `w0` popped from memory.
fn pop_cond_reg(self: anytype) Err!@TypeOf(self.*).mac.Reg {
    const C = @TypeOf(self.*);
    assert(self.tos_depth <= 1);
    assert(self.code.len > 0);
    if (self.tos_depth == 1) {
        self.tos_depth = 0;
        return C.R.tos[0];
    }
    try C.mac.ld32_pre(&self.a, C.R.w0, C.R.sp, 4);
    return C.R.w0;
}

pub fn emit_jmp_cond(self: anytype, inst: Inst, abs_pc: u32, rel: u32) Err!void {
    assert(inst.op == .jmp_false or inst.op == .jmp_true);
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    try self.flush_to_max(1);
    const reg = try pop_cond_reg(self);
    try self.cold(.eval_failed, try bool_miss(self, reg), abs_pc, rel, .{});
    const cond: arch.Cond = if (inst.op == .jmp_false) .lo else .eq;
    try self.emit_cond_jump_to_rel(cond, rel, inst.a);
}

pub fn emit_jmp_keep(self: anytype, inst: Inst, abs_pc: u32, rel: u32) Err!void {
    const C = @TypeOf(self.*);
    assert(inst.op == .jmp_false_keep or inst.op == .jmp_true_keep);
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    try self.flush_tos();
    try C.mac.ld32(&self.a, C.R.w0, C.R.sp, -4);
    try self.cold(.eval_failed, try bool_miss(self, C.R.w0), abs_pc, rel, .{});
    const cond: arch.Cond = if (inst.op == .jmp_false_keep) .lo else .eq;
    try self.emit_cond_jump_to_rel(cond, rel, inst.a);
    try C.mac.subi64(&self.a, C.R.sp, 4);
}

pub fn emit_imp_check(self: anytype, inst: Inst, abs_pc: u32, rel: u32) Err!void {
    const C = @TypeOf(self.*);
    assert(inst.op == .imp_check);
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    try self.flush_tos();
    try C.mac.ld32(&self.a, C.R.w0, C.R.sp, -4);
    try self.cold(.eval_failed, try bool_miss(self, C.R.w0), abs_pc, rel, .{});
    const j_true = try C.mac.jcc(&self.a, .eq);
    try C.mac.st32_imm(&self.a, C.R.sp, -4, 1, C.R.w1);
    try self.emit_jump_to_rel(rel, inst.a);
    C.mac.bind(&self.a, j_true);
    try C.mac.subi64(&self.a, C.R.sp, 4);
}

pub fn emit_guard_check(self: anytype, abs_pc: u32, rel: u32) Err!void {
    const C = @TypeOf(self.*);
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    try self.flush_to_max(1);
    const reg = try pop_cond_reg(self);
    try self.cold(.eval_failed, try bool_miss(self, reg), abs_pc, rel, .{});
    const j_ok = try C.mac.jcc(&self.a, .eq);
    try emit_guard_exit(self, abs_pc, rel);
    C.mac.bind(&self.a, j_ok);
    assert(self.tos_depth == 0);
}

test "cmp_cond maps small-int comparisons onto unsigned conditions" {
    try std.testing.expectEqual(arch.Cond.lo, cmp_cond(.lt));
    try std.testing.expectEqual(arch.Cond.ls, cmp_cond(.le));
    try std.testing.expectEqual(arch.Cond.hi, cmp_cond(.gt));
    try std.testing.expectEqual(arch.Cond.hs, cmp_cond(.ge));
    try std.testing.expectEqual(arch.Cond.hs, cmp_cond(.lt).invert());
}
