//! Cross-ISA packed-JIT fast paths shared by `jit_a64` and `jit_x64`: native `bitset_nxt_upd`
//! and fused `load_cur_var / load_const + except_var_write` over structurally-matched subtrees.
const std = @import("std");
const assert = std.debug.assert;
const arch = @import("jit_arch.zig");
const general_ir = @import("general_ir.zig");
const jc = @import("jit_common.zig");
const lex = @import("jit_lower_except.zig");
const lpk = @import("jit_lower_fused_packed.zig");
const packed_row = @import("packed_row.zig");
const rt = @import("jit_rt.zig");
const value = @import("value.zig");

const Inst = general_ir.Inst;
const Miss = arch.Miss;
const ValueId = value.ValueId;
const Err = error{OutOfMemory};
const invalid_u16 = general_ir.invalid_u16;

fn emit_bitset_nxt_upd_clear(self: anytype, vi: u32) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(vi < 64);
    assert(self.exit_fallback_pos > 0);
    const bit: u64 = @as(u64, 1) << @intCast(vi);
    const j_ok = try m.jtest_mem64(a, .eq, w.ctx, jc.off_nmask, bit, w.w0, w.w1);
    try m.jmp_to(a, self.exit_fallback_pos);
    m.bind(a, j_ok);
    try self.emit_ensure_nxt_copied();
    try m.movi64(a, w.w1, bit);
    try m.or_mem64(a, w.ctx, jc.off_nmask, w.w1, w.w0);
    try m.ld32(a, w.w2, w.ctx, jc.off_nasg);
    try m.ld64(a, w.entry, w.ctx, jc.off_trail);
    try m.st8_idx_imm(a, w.entry, w.w2, @intCast(vi), w.w0);
    try m.addi32(a, w.w2, 1);
    try m.st32(a, w.w2, w.ctx, jc.off_nasg);
    try m.st8_imm(a, w.ctx, jc.ctx_off("mat_nxt_armed"), 0, w.w0);
}

/// Cross-ISA native `bitset_nxt_upd`: updates bitset word directly in `nxt_packed`.
pub fn emit_bitset_nxt_upd(self: anytype, inst: Inst, abs_pc: u32) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(abs_pc < self.code.len);
    assert(self.tos_depth == 0);
    if (inst.flags == 3) return;
    const sc = self.schema orelse {
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
    };
    const vi = inst.a;
    if (vi >= sc.n_vars or vi >= 64) {
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
    }
    if (inst.flags == 1) return emit_bitset_nxt_upd_clear(self, vi);
    const univ = sc.bitset_univ_of_var(vi) orelse {
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
    };
    if (univ.perm_to_bit.len == 0) {
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
    }
    const is_filter = inst.flags >= 4;
    const is_del = (inst.flags & 2) != 0;
    var slows: lex.MissList(4) = .{};
    var j_false: ?Miss = null;
    if (is_filter) {
        try m.ld32(a, w.w0, w.sp, -4);
        try m.cmpi32(a, w.w0, 1);
        slows.add(try m.jcc(a, .hi));
        j_false = try m.jz32(a, w.w0);
        try m.ld32(a, w.w0, w.loc, @as(i32, inst.b) * 4);
    } else {
        try m.ld32(a, w.w0, w.sp, -4);
    }
    try m.cmpi32(a, w.w0, @intCast(univ.perm_to_bit.len));
    slows.add(try m.jcc(a, .hs));
    try m.movi64(a, w.entry, @intFromPtr(univ.perm_to_bit.ptr));
    try m.ld16_idx(a, w.w1, w.entry, w.w0);
    try m.cmpi32(a, w.w1, packed_row.BitsetUniv.bit_none);
    slows.add(try m.jcc(a, .eq));
    try m.shri3_32(a, w.w2, w.w1, 5);
    const start_s: u32 = sc.var_slot_start[vi];
    if (start_s != 0) try m.addi32(a, w.w2, start_s);
    try m.andi32(a, w.w1, 31);
    try m.movi32(a, w.w3, 1);
    try m.shl_var32(a, w.w3, w.w1);
    const nx = try self.pin_reg(.nxtp, w.ids);
    try m.ld32_idx(a, w.w0, nx, w.w2, 0);
    if (is_del) try m.andn32(a, w.w0, w.w3) else try m.or32(a, w.w0, w.w3);
    try m.st32_idx(a, w.w0, nx, w.w2);
    if (comptime C.mac.caps.dirty_flags) try m.st32_imm(a, w.ctx, jc.off_nxt_dirty, 1, w.w4);
    try m.st8_imm(a, w.ctx, jc.ctx_off("mat_nxt_armed"), 0, w.w4);
    if (j_false) |jf| m.bind(a, jf);
    try m.subi64(a, w.sp, 4);
    const j_ok = try m.jmp(a);
    slows.bind_all(m, a);
    try self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
    m.bind(a, j_ok);
}

fn emit_ev_packed_node_guards(
    self: anytype,
    evr: @TypeOf(self.*).mac.Reg,
    depth: u16,
    tnode: u16,
    misses: anytype,
) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(depth >= 1);
    assert(depth <= 4);
    misses.add(try m.jz_mem8(a, evr, lex.ev_off(C, .packed_)));
    try m.ld16(a, w.w0, evr, lex.ev_off(C, .ldepth));
    misses.add(try m.jnz32(a, w.w0));
    try m.ld16(a, w.w0, evr, lex.ev_off(C, .nodes) + @as(i32, depth - 1) * 2);
    try m.cmpi32(a, w.w0, tnode);
    misses.add(try m.jcc(a, .ne));
}

pub fn try_emit_fused_ev_write_cur_var(
    self: anytype,
    op0: Inst,
    op1: Inst,
    abs_pc: u32,
    rel: u32,
) Err!bool {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(op0.op == .load_cur_var);
    assert(op1.op == .except_var_write);
    assert(self.schema != null);
    const sc = self.schema.?;
    const depth = op1.a;
    if (op0.a >= sc.n_vars or depth < 1 or depth > 4) return false;
    const tnode = self.cur_ev_nodes[depth - 1];
    if (tnode == invalid_u16) return false;
    const tnd = sc.nodes[tnode];
    if (tnd.kind == .leaf or tnd.slot_count == 0 or tnd.slot_count > 32) return false;
    if (!lex.nodes_structurally_equal(sc, sc.var_roots[op0.a], tnode)) return false;
    try self.flush_tos();
    const evr = try lex.emit_ev_load_meta(self);
    var misses: lex.MissList(4) = .{};
    try emit_ev_packed_node_guards(self, evr, depth, tnode, &misses);
    try lex.emit_ev_mat_if_needed(self);
    try m.ld16(a, w.w2, evr, lex.ev_off(C, .slots) + @as(i32, depth - 1) * 2);
    try m.ld64(a, w.entry, w.ctx, jc.off_ev_dst);
    try m.lea_idx64(a, w.entry, w.entry, w.w2, 2);
    const src_off: u32 = @as(u32, sc.var_slot_start[op0.a]) * 4;
    try m.lea64(a, w.w3, w.cur, src_off);
    try self.emit_copy_slots(w.entry, w.w3, tnd.slot_count);
    try m.st32_imm(a, w.ctx, jc.off_ev_leaf, 0, w.w0);
    if (comptime C.mac.caps.dirty_flags) try m.st32_imm(a, w.ctx, jc.off_ev_dirty, 1, w.w0);
    const j_ok = try m.jmp(a);
    misses.bind_all(m, a);
    try self.emit_tier_a_load_var_inline(op0, abs_pc);
    try self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc + 1);
    m.bind(a, j_ok);
    _ = rel;
    return true;
}

pub fn try_emit_fused_ev_write_const(
    self: anytype,
    c_vid: ValueId,
    op1: Inst,
    abs_pc: u32,
    rel: u32,
) Err!bool {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(abs_pc < self.code.len);
    assert(self.schema != null);
    assert(op1.a >= 1);
    assert(op1.a <= 4);
    const sc = self.schema.?;
    const depth = op1.a;
    const tnode = self.cur_ev_nodes[depth - 1];
    var lvids: [16]ValueId = undefined;
    const cnt = lpk.extract_const_leaves(sc, self.pool, tnode, c_vid, &lvids) orelse return false;
    try self.flush_tos();
    const evr = try lex.emit_ev_load_meta(self);
    var misses: lex.MissList(4 + 16) = .{};
    try emit_ev_packed_node_guards(self, evr, depth, tnode, &misses);
    try m.ld64(a, w.entry, w.ctx, jc.off_p2l_ptr);
    try m.ld32(a, w.w1, w.ctx, jc.off_p2l_len);
    var max_v: u32 = 0;
    for (lvids[0..cnt]) |lv| max_v = @max(max_v, lv);
    try m.cmpi32(a, w.w1, max_v);
    misses.add(try m.jcc(a, .ls));
    for (lvids[0..cnt]) |lv| {
        try m.ld32(a, w.w0, w.entry, @as(i32, @intCast(lv)) * 4);
        misses.add(try m.jnone32(a, w.w0));
    }
    try lex.emit_ev_mat_if_needed(self);
    try m.ld64(a, w.entry, w.ctx, jc.off_p2l_ptr);
    try m.ld16(a, w.w2, evr, lex.ev_off(C, .slots) + @as(i32, depth - 1) * 2);
    try m.ld64(a, w.ids, w.ctx, jc.off_ev_dst);
    try m.lea_idx64(a, w.ids, w.ids, w.w2, 2);
    for (lvids[0..cnt], 0..) |lv, k| {
        try m.ld32(a, w.w0, w.entry, @as(i32, @intCast(lv)) * 4);
        try m.st32(a, w.w0, w.ids, @as(i32, @intCast(k)) * 4);
    }
    try m.st32_imm(a, w.ctx, jc.off_ev_leaf, 0, w.w0);
    if (comptime C.mac.caps.dirty_flags) try m.st32_imm(a, w.ctx, jc.off_ev_dirty, 1, w.w0);
    const j_ok = try m.jmp(a);
    misses.bind_all(m, a);
    try m.movi32(a, w.w0, c_vid);
    try self.emit_stack_push_w0();
    try self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
    m.bind(a, j_ok);
    _ = rel;
    return true;
}
