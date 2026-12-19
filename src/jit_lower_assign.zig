//! Cross-ISA lowering of `UNCHANGED`, next-state variable/bitset assignments, and `emit_action`.
//! Free functions over `self: anytype` (a backend `JitCompiler`) using only `C.mac` / `C.R`;
//! x64-only `dirty_flags` and `dense_check` fast paths stay behind comptime `caps`.
const std = @import("std");
const assert = std.debug.assert;
const arch = @import("jit_arch.zig");
const general_ir = @import("general_ir.zig");
const jc = @import("jit_common.zig");
const le = @import("jit_lower_ev.zig");
const lpk = @import("jit_lower_fused_packed.zig");
const packed_row = @import("packed_row.zig");
const rt = @import("jit_rt.zig");

const PackedSchema = packed_row.PackedSchema;
const Inst = general_ir.Inst;
const ColdKind = arch.ColdKind;
const Miss = arch.Miss;
const Err = error{OutOfMemory};

// ---------------------------------------------------------------- unchanged

pub fn emit_unchanged_var(self: anytype, vi: u16, abs_pc: u32, rel: u32) Err!void {
    const C = @TypeOf(self.*);
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.tos_depth == 0);
    if (self.schema == null or vi >= 64) {
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
    }
    const bit: u64 = @as(u64, 1) << @intCast(vi);
    const j_dup = try C.mac.jtest_mem64(&self.a, .ne, C.R.ctx, jc.off_nmask, bit, C.R.w0, C.R.w1);
    try self.push_cold_at(.tier_b_action, j_dup, abs_pc, rel);
    try lpk.emit_mark_var_assigned(self, vi);
}

pub fn emit_unchanged_mask(self: anytype, inst: Inst, abs_pc: u32, rel: u32) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.tos_depth == 0);
    if (self.schema == null) {
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
    }
    const mask: u64 = @as(u64, inst.a) | (@as(u64, inst.b) << 16);
    const j_dup = try m.jtest_mem64(a, .ne, w.ctx, jc.off_nmask, mask, w.w0, w.w1);
    try m.movi64(a, w.w0, mask);
    try m.or_mem64(a, w.ctx, jc.off_nmask, w.w0, w.w1);
    try m.ld32(a, w.w2, w.ctx, jc.off_nasg);
    const j_cp = try m.jnz_mem32(a, w.ctx, jc.off_cp);
    try m.addi32(a, w.w2, @intCast(@popCount(mask)));
    try m.st32(a, w.w2, w.ctx, jc.off_nasg);
    const j_done = try m.jmp(a);
    m.bind(a, j_cp);
    try m.ld64(a, w.w3, w.ctx, jc.off_trail);
    var rem = mask;
    while (rem != 0) {
        const vi: u8 = @intCast(@ctz(rem));
        rem &= rem - 1;
        try m.st8_idx_imm(a, w.w3, w.w2, vi, w.w4);
        try m.addi32(a, w.w2, 1);
    }
    try m.st32(a, w.w2, w.ctx, jc.off_nasg);
    m.bind(a, j_done);
    try self.push_cold_at(.tier_b_action, j_dup, abs_pc, rel);
}

// ---------------------------------------------------------------- set_add / assign_nxt

pub fn emit_assign_set_add(self: anytype, inst: Inst, abs_pc: u32, rel: u32) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.tos_depth == 0);
    const sc = self.schema orelse {
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
    };
    if (inst.flags >= 4 or inst.a >= sc.n_vars or inst.a >= 64) {
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
    }
    const is_const = (inst.flags & 1) != 0;
    const is_del = (inst.flags & 2) != 0;
    if (!is_const) return emit_assign_set_add_dyn(self, sc, inst.a, is_del, abs_pc, rel);
    if (inst.b == packed_row.BitsetUniv.bit_none) {
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
    }
    const bit: u64 = @as(u64, 1) << @intCast(inst.a);
    const j_dup = try m.jtest_mem64(a, .ne, w.ctx, jc.off_nmask, bit, w.w0, w.w1);
    const slot_off: i32 = (@as(i32, sc.var_slot_start[inst.a]) + @as(i32, inst.b >> 5)) * 4;
    const bmask: u32 = @as(u32, 1) << @intCast(inst.b & 31);
    try m.ld32(a, w.w0, w.cur, slot_off);
    try m.mov32(a, w.w2, w.w0);
    try m.movi32(a, w.w3, bmask);
    if (is_del) try m.andn32(a, w.w2, w.w3) else try m.or32(a, w.w2, w.w3);
    try m.cmp32(a, w.w0, w.w2);
    const j_same = try m.jcc(a, .eq);
    try self.emit_ensure_nxt_copied();
    try m.st32(a, w.w2, try self.pin_reg(.nxtp, w.w3), slot_off);
    if (comptime C.mac.caps.dirty_flags) try m.st32_imm(a, w.ctx, jc.off_nxt_dirty, 1, w.w0);
    m.bind(a, j_same);
    try lpk.emit_mark_var_assigned(self, inst.a);
    try self.push_cold_at(.tier_b_action, j_dup, abs_pc, rel);
}

fn emit_assign_set_add_dyn(
    self: anytype,
    sc: *const PackedSchema,
    vi: u16,
    is_del: bool,
    abs_pc: u32,
    rel: u32,
) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(abs_pc < self.code.len);
    assert(vi < sc.n_vars);
    assert(vi < 64);
    assert(self.tos_depth == 0);
    const univ = sc.bitset_univ_of_var(vi) orelse {
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
    };
    if (univ.perm_to_bit.len == 0) {
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
    }
    const bit: u64 = @as(u64, 1) << @intCast(vi);
    const j1 = try m.jtest_mem64(a, .ne, w.ctx, jc.off_nmask, bit, w.w0, w.w1);
    try m.ld32(a, w.w0, w.sp, -4);
    try m.cmpi32(a, w.w0, @intCast(univ.perm_to_bit.len));
    const j2 = try m.jcc(a, .hs);
    try m.movi64(a, w.entry, @intFromPtr(univ.perm_to_bit.ptr));
    try m.ld16_idx(a, w.w1, w.entry, w.w0);
    try m.cmpi32(a, w.w1, packed_row.BitsetUniv.bit_none);
    const j3 = try m.jcc(a, .eq);
    try m.subi64(a, w.sp, 4);
    try m.shri3_32(a, w.w2, w.w1, 5);
    const start: u32 = sc.var_slot_start[vi];
    if (start != 0) try m.addi32(a, w.w2, start);
    try m.andi32(a, w.w1, 31);
    try m.movi32(a, w.w3, 1);
    try m.shl_var32(a, w.w3, w.w1);
    try m.ld32_idx(a, w.w0, w.cur, w.w2, 0);
    try m.mov32(a, w.entry, w.w0);
    if (is_del) try m.andn32(a, w.entry, w.w3) else try m.or32(a, w.entry, w.w3);
    try m.cmp32(a, w.w0, w.entry);
    const j_same = try m.jcc(a, .eq);
    try self.emit_ensure_nxt_copied();
    try m.st32_idx(a, w.entry, try self.pin_reg(.nxtp, w.tos[0]), w.w2);
    if (comptime C.mac.caps.dirty_flags) try m.st32_imm(a, w.ctx, jc.off_nxt_dirty, 1, w.w0);
    m.bind(a, j_same);
    try lpk.emit_mark_var_assigned(self, vi);
    for ([_]Miss{ j1, j2, j3 }) |jp| try self.push_cold_at(.tier_b_action, jp, abs_pc, rel);
}

pub fn emit_assign_nxt_rec(self: anytype, inst: Inst, abs_pc: u32, rel: u32) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(abs_pc < self.code.len);
    assert(inst.flags >= 1);
    assert(inst.flags <= 16);
    assert(self.tos_depth == 0);
    const sc = self.schema orelse {
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
    };
    const vi = inst.a;
    const n: usize = inst.flags;
    if (vi >= sc.n_vars or vi >= 64) {
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
    }
    var rel_slots: [16]u16 = undefined;
    if (!jc.resolve_compound_leaf_slots(self, sc, sc.var_roots[vi], true, inst.b, n, &rel_slots)) {
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
    }
    const bit: u64 = @as(u64, 1) << @intCast(vi);
    const start_b: u32 = @as(u32, sc.var_slot_start[vi]) * 4;
    const j_dup = try m.jtest_mem64(a, .ne, w.ctx, jc.off_nmask, bit, w.w0, w.w1);
    try self.push_cold_at(.tier_b_action, j_dup, abs_pc, rel);
    try self.emit_ensure_nxt_copied();
    if (comptime C.mac.caps.dirty_flags) try m.st32_imm(a, w.ctx, jc.off_nxt_dirty, 1, w.w0);
    try m.lea64(a, w.entry, try self.pin_reg(.nxtp, w.entry), start_b);
    try le.emit_intern_rec_leaves(
        self,
        rel_slots[0..n],
        .tier_a_intern_assign_rec,
        abs_pc,
        rel,
        vi,
        start_b,
    );
    try m.subi64(a, w.sp, @intCast(n * 4));
    try lpk.emit_mark_var_assigned(self, vi);
}

fn emit_assign_nxt_unpacked(self: anytype, vi: u16, abs_pc: u32, rel: u32) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.schema == null);
    if (vi >= general_ir.max_mask_vars) {
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
    }
    try self.flush_to_max(1);
    const tos_in = self.tos_depth;
    try m.ld64(a, w.entry, w.ctx, jc.off_nxtb);
    try m.ld32(a, w.w1, w.entry, @as(i32, vi) * 4);
    try m.cmpi32(a, w.w1, 0xFFFF_FFFF);
    const j_dup = try m.jcc(a, .ne);
    if (tos_in == 0) {
        try m.ld32_pre(a, w.w0, w.sp, 4);
        try m.st32(a, w.w0, w.entry, @as(i32, vi) * 4);
    } else {
        try m.st32(a, w.tos[0], w.entry, @as(i32, vi) * 4);
        self.tos_depth = 0;
    }
    try m.ld32(a, w.w2, w.ctx, jc.off_nasg);
    try m.ld64(a, w.w3, w.ctx, jc.off_trail);
    try m.st8_idx_imm(a, w.w3, w.w2, @intCast(vi), w.w4);
    try m.addi32(a, w.w2, 1);
    try m.st32(a, w.w2, w.ctx, jc.off_nasg);
    try self.cold(.tier_b_action, j_dup, abs_pc, rel, .{ .tos_in = tos_in });
    assert(self.tos_depth == 0);
}

pub fn emit_assign_nxt_leaf(
    self: anytype,
    sc: *const PackedSchema,
    vi: u16,
    dup_cold: ColdKind,
    abs_pc: u32,
    rel: u32,
) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(abs_pc < self.code.len);
    assert(vi < sc.n_vars);
    assert(vi < 64);
    assert(sc.nodes[sc.var_roots[vi]].kind == .leaf);
    try self.flush_to_max(1);
    const tos_in = self.tos_depth;
    const bit: u64 = @as(u64, 1) << @intCast(vi);
    const j_dup = try m.jtest_mem64(a, .ne, w.ctx, jc.off_nmask, bit, w.w0, w.w1);
    try self.tos_load_1(w.w0);
    try m.cmp_mem32(a, w.w0, w.ctx, jc.off_p2l_len);
    const j1 = try m.jcc(a, .hs);
    try m.ld64(a, w.w4, w.ctx, jc.off_p2l_ptr);
    try m.ld32_idx(a, w.w1, w.w4, w.w0, 0);
    const j2 = try m.jnone32(a, w.w1);
    const store_pos = a.pos();
    try self.tos_pop_1_commit();
    const slot_b: i32 = @as(i32, sc.var_slot_start[vi]) * 4;
    try m.cmp_mem32(a, w.w1, w.cur, slot_b);
    const j_same = try m.jcc(a, .eq);
    try m.mov32(a, w.entry, w.w1); // preserved by `emit_ensure_nxt_copied` on both ISAs
    try self.emit_ensure_nxt_copied();
    try m.st32(a, w.entry, try self.pin_reg(.nxtp, w.w2), slot_b);
    if (comptime C.mac.caps.dirty_flags) try m.st32_imm(a, w.ctx, jc.off_nxt_dirty, 1, w.w0);
    m.bind(a, j_same);
    try lpk.emit_mark_var_assigned(self, vi);
    try self.cold(dup_cold, j_dup, abs_pc, rel, .{ .tos_in = tos_in });
    for ([_]Miss{ j1, j2 }) |jp| {
        try self.cold(.tier_a_intern_assign, jp, abs_pc, rel, .{
            .resume_pos = store_pos,
            .aux = vi,
            .tos_in = tos_in,
        });
    }
    assert(self.tos_depth == 0);
}

pub fn emit_assign_nxt(self: anytype, vi: u16, abs_pc: u32, rel: u32) Err!void {
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.unit_base + rel == abs_pc);
    const sc = self.schema orelse return emit_assign_nxt_unpacked(self, vi, abs_pc, rel);
    if (vi >= sc.n_vars or vi >= 64 or sc.nodes[sc.var_roots[vi]].kind != .leaf) {
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
    }
    return emit_assign_nxt_leaf(self, sc, vi, .tier_b_action, abs_pc, rel);
}

// ---------------------------------------------------------------- emit_action

fn emit_emit_action_finish(self: anytype, abs_pc: u32) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(abs_pc < self.code.len);
    assert(self.exit_action_done_pos > 0);
    assert(self.shared_guard_fail_pos > 0);
    try m.ld32(a, w.w0, w.ctx, jc.off_cp);
    try m.ld32(a, w.w2, w.ctx, jc.off_nvars);
    try m.ld64(a, w.w3, w.ctx, jc.off_vm);
    try m.addi64(a, w.w3, jc.vm_off_cps);
    const drop_lp = a.pos();
    const j_done = try m.jz32(a, w.w0);
    try m.lea32(a, w.w1, w.w0, -1);
    try m.mul_idx64(a, w.w4, w.w1, jc.cp_size);
    try m.add64(a, w.w4, w.w3);
    try m.cmp_mem32(a, w.w2, w.w4, jc.cp_off_trail);
    const j_bt = try m.jcc(a, .ne);
    try m.mov32(a, w.w0, w.w1);
    try m.jmp_to(a, drop_lp);
    m.bind(a, j_done);
    try m.st32(a, w.w0, w.ctx, jc.off_cp);
    try m.jmp_to(a, self.exit_action_done_pos);
    m.bind(a, j_bt);
    try m.st32(a, w.w0, w.ctx, jc.off_cp);
    try m.movi32(a, w.arg[1], abs_pc);
    try m.jmp_to(a, self.shared_guard_fail_pos);
}

fn emit_emit_action_enabled(self: anytype, abs_pc: u32, rel: u32) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.exit_epilogue_pos > 0);
    assert(self.shared_guard_fail_pos > 0);
    try m.ld32(a, w.w0, w.ctx, jc.off_en_mode);
    const j_tb1 = try m.jz32(a, w.w0);
    try m.cmpi32(a, w.w0, 2);
    const j_plain = try m.jcc(a, .eq);
    try m.ld32(a, w.w0, w.ctx, jc.off_nasg);
    try m.cmp_mem32(a, w.w0, w.ctx, jc.off_nvars);
    const j_tb2 = try m.jcc(a, .ne);
    const j_stut0 = try m.jz_mem32(a, w.ctx, jc.off_ncopied);
    try m.ld32(a, w.w1, w.ctx, jc.off_stride);
    const j_stut1 = try m.jz32(a, w.w1);
    const nx = try self.pin_reg(.nxtp, w.entry);
    try m.movi32(a, w.w2, 0);
    const cmp_lp = a.pos();
    try m.ld32_idx(a, w.w3, w.cur, w.w2, 0);
    try m.cmp_mem32_idx(a, w.w3, nx, w.w2);
    const j_changed = try m.jcc(a, .ne);
    try m.addi32(a, w.w2, 1);
    try m.cmp32(a, w.w2, w.w1);
    try m.jcc_to(a, .lo, cmp_lp);
    m.bind(a, j_stut0);
    m.bind(a, j_stut1);
    try m.jz_mem32_to(a, w.ctx, jc.off_cp, self.exit_action_done_pos);
    try m.movi32(a, w.arg[1], abs_pc);
    try m.jmp_to(a, self.shared_guard_fail_pos);
    m.bind(a, j_plain);
    m.bind(a, j_changed);
    try m.st32_imm(a, w.ctx, jc.off_otag, rt.out_bool, w.w0);
    try m.st32_imm(a, w.ctx, jc.off_oval, 1, w.w0);
    try m.jmp_to(a, self.exit_epilogue_pos);
    try self.push_cold_at(.tier_b_action, j_tb1, abs_pc, rel);
    try self.push_cold_at(.tier_b_action, j_tb2, abs_pc, rel);
}

/// Emits the x64 stuttering and dense-table duplicate checks; returns `{ j_stutter, j_dup }`.
fn emit_action_dense_check(self: anytype, total_slots: u32) Err![2]?Miss {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(comptime C.mac.caps.dense_check);
    assert(self.tos_depth == 0);
    assert(total_slots > 0);
    const j_d1 = try m.jnz_mem32(a, w.ctx, jc.off_nxt_dirty);
    const j_d2 = try m.jz_mem32(a, w.ctx, jc.off_stutter_ok);
    try m.ld32(a, w.w0, w.ctx, jc.off_stutter_cnt);
    try m.addi32(a, w.w0, 1);
    try m.st32(a, w.w0, w.ctx, jc.off_stutter_cnt);
    const j_stutter = try m.jmp(a);
    m.bind(a, j_d1);
    m.bind(a, j_d2);
    var j_dup: ?Miss = null;
    if (total_slots <= 64) {
        try m.ld64(a, w.tos[0], w.ctx, jc.off_dense_bits);
        const j_nd = try m.jz64(a, w.tos[0]);
        try m.call_to(a, self.shared_dense_check_pos);
        const j_new = try m.jz32(a, w.w0);
        try m.ld32(a, w.w0, w.ctx, jc.off_stutter_cnt);
        try m.addi32(a, w.w0, 1);
        try m.st32(a, w.w0, w.ctx, jc.off_stutter_cnt);
        j_dup = try m.jmp(a);
        m.bind(a, j_nd);
        m.bind(a, j_new);
    }
    return .{ j_stutter, j_dup };
}

pub fn emit_emit_action(self: anytype, abs_pc: u32, rel: u32) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.tos_depth == 0);
    const sc = self.schema orelse {
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
    };
    try m.ld64(a, w.entry, w.ctx, jc.off_orows);
    const j_no_emit = try m.jz64(a, w.entry);
    try m.ld32(a, w.w0, w.ctx, jc.off_nasg);
    try m.cmp_mem32(a, w.w0, w.ctx, jc.off_nvars);
    const j_incomp = try m.jcc(a, .ne);

    const skips: [2]?Miss = if (comptime C.mac.caps.dense_check)
        try emit_action_dense_check(self, sc.total_slots)
    else
        .{ null, null };
    try m.ld64(a, w.w0, w.entry, jc.al_off_len);
    try m.ld32(a, w.w1, w.ctx, jc.off_stride);
    try m.mov64(a, w.tos[0], w.w0);
    try m.add64(a, w.tos[0], w.w1);
    try m.cmp_mem64(a, w.tos[0], w.entry, jc.al_off_cap);
    const j_grow1 = try m.jcc(a, .hi);
    try m.ld64(a, w.w2, w.ctx, jc.off_acts);
    try m.ld64(a, w.tos[1], w.w2, jc.al_off_len);
    try m.cmp_mem64(a, w.tos[1], w.w2, jc.al_off_cap);
    const j_grow2 = try m.jcc(a, .hs);

    try m.ld64(a, w.w4, w.entry, jc.al_off_ptr);
    try m.lea_idx64(a, w.w4, w.w4, w.w0, 2);
    try m.ld32(a, w.w1, w.ctx, jc.off_ncopied);
    const j_nc = try m.jz32(a, w.w1);
    try m.mov64(a, w.w3, try self.pin_reg(.nxtp, w.w3));
    const j_cp = try m.jmp(a);
    m.bind(a, j_nc);
    try m.mov64(a, w.w3, w.cur);
    m.bind(a, j_cp);
    try self.emit_copy_slots(w.w4, w.w3, sc.total_slots);
    try m.st64(a, w.tos[0], w.entry, jc.al_off_len);
    try m.ld64(a, w.w4, w.w2, jc.al_off_ptr);
    try m.ld32(a, w.w0, w.ctx, jc.off_actid);
    try m.st32_idx(a, w.w0, w.w4, w.tos[1]);
    try m.addi64(a, w.tos[1], 1);
    try m.st64(a, w.tos[1], w.w2, jc.al_off_len);
    if (skips[0]) |js| m.bind(a, js);
    if (skips[1]) |jd| m.bind(a, jd);
    try emit_emit_action_finish(self, abs_pc);
    m.bind(a, j_no_emit);
    try emit_emit_action_enabled(self, abs_pc, rel);
    for ([_]Miss{ j_incomp, j_grow1, j_grow2 }) |jp| {
        try self.push_cold_at(.tier_b_action, jp, abs_pc, rel);
    }
}
