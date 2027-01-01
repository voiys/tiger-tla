//! Shared x86_64 JIT runtime stubs: trampoline, epilogue, batch dispatcher, dense-set check,
//! lazy EXCEPT materialization, scratch resolution, bitset cursor, and fast-path backtrack.
//! Parameterized over `self: anytype` (`jit_x64.JitCompiler`) to avoid circular imports.
const std = @import("std");
const assert = std.debug.assert;
const general_ir = @import("general_ir.zig");
const jc = @import("jit_common.zig");
const packed_row = @import("packed_row.zig");
const rt = @import("jit_rt.zig");
const value = @import("value.zig");

const PackedSchema = packed_row.PackedSchema;
const Err = error{OutOfMemory};

fn emit_push_callee_saved(self: anytype) Err!void {
    assert(self.code.len > 0);
    assert(self.a.pos() == 0 or self.exit_epilogue_pos > 0);
    try self.a.push_r(.rbx);
    try self.a.push_r(.rbp);
    try self.a.push_r(.r12);
    try self.a.push_r(.r13);
    try self.a.push_r(.r14);
    try self.a.push_r(.r15);
    try self.a.alu_ri64(.sub, .rsp, 8);
    try self.a.mov_rr64(.rbx, .rdi);
    try self.emit_load_pinned();
}

pub fn emit_shared_stubs(self: anytype) Err!void {
    assert(self.a.pos() == 0);
    assert(self.code.len > 0);
    try emit_push_callee_saved(self);
    try self.a.jmp_r(.rsi);

    self.exit_epilogue_pos = self.a.pos();
    try self.a.mov_mr64(.rbx, jc.off_sp, .r13);
    try self.a.alu_ri64(.add, .rsp, 8);
    try self.a.pop_r(.r15);
    try self.a.pop_r(.r14);
    try self.a.pop_r(.r13);
    try self.a.pop_r(.r12);
    try self.a.pop_r(.rbp);
    try self.a.pop_r(.rbx);
    try self.a.ret();

    self.exit_action_done_pos = self.a.pos();
    try self.a.alu_mi32(.cmp, .rbx, jc.off_batch_active, 0);
    const j_batch_done = try self.a.jcc_rel32(.ne);
    try self.a.mov_mi32(.rbx, jc.off_otag, rt.out_action_done);
    const p1 = try self.a.jmp_rel32();
    self.a.patch_rel32(p1, self.exit_epilogue_pos);

    self.exit_fallback_pos = self.a.pos();
    try self.a.mov_mi32(.rbx, jc.off_otag, rt.out_fallback);
    const p2 = try self.a.jmp_rel32();
    self.a.patch_rel32(p2, self.exit_epilogue_pos);

    // shared_err_exit(esi = abs_pc): records abs_pc and exits epilogue.
    self.shared_err_exit_pos = self.a.pos();
    try self.a.mov_mr32(.rbx, jc.off_oval, .rsi);
    const p3 = try self.a.jmp_rel32();
    self.a.patch_rel32(p3, self.exit_epilogue_pos);

    // shared_copy_nxt: copies cur_slots[0..stride] into nxt_packed. Clobbers rax,rdi,rsi,rcx.
    self.shared_ensure_nxt_pos = self.a.pos();
    try self.a.mov_rm64(.rdi, .rbx, jc.off_nxtp);
    if (self.schema) |sc| {
        try self.emit_copy_dwords_fixed(.rdi, 0, .r12, 0, sc.total_slots);
    } else {
        try self.a.mov_rr64(.rsi, .r12);
        try self.a.mov_rm32(.rcx, .rbx, jc.off_stride);
        try self.emit_copy_dwords_dyn();
    }
    try self.a.mov_mi32(.rbx, jc.off_ncopied, 1);
    try self.a.ret();

    try emit_shared_ev_materialize(self);
    try emit_shared_resolve_scratch(self);
    try emit_shared_load_two_ints(self);
    try emit_shared_next_bitset(self);
    try emit_shared_guard_fail(self);
    if (self.schema) |sc| {
        if (sc.total_slots <= 64) try emit_shared_dense_check(self, sc);
    }
    try emit_batch_tramp(self, j_batch_done);
    assert(self.shared_guard_fail_pos > self.shared_next_bitset_pos);
}

/// Checks whether `nxt_packed` is already set in `dense_bits_ptr`.
/// Entry: r10 = dense_bits_ptr (non-null). Preserves r8, r10, rbx, r12-r15.
/// Returns eax = 1 if already visited (duplicate), 0 if new or OOB.
fn emit_shared_dense_check(self: anytype, sc: *const PackedSchema) Err!void {
    assert(sc.active);
    assert(sc.total_slots > 0);
    assert(sc.total_slots <= 64);
    assert(self.shared_ensure_nxt_pos > 0);
    self.shared_dense_check_pos = self.a.pos();
    try self.emit_ensure_nxt_copied();
    try self.a.mov_rm64(.rsi, .rbx, jc.off_nxtp);
    try self.a.mov_rm64(.r9, .rbx, jc.off_dense_table);
    try self.a.alu_rr32(.xor_op, .r11, .r11);
    try self.a.alu_rr32(.xor_op, .rdi, .rdi);
    var misses: [65]u32 = undefined;
    var n_miss: usize = 0;
    if (sc.total_slots <= 32) {
        for (0..sc.total_slots) |si| {
            try self.a.mov_rm32(.rax, .rsi, @as(i32, @intCast(si)) * 4);
            try self.a.alu_ri32(.cmp, .rax, 256);
            misses[n_miss] = try self.a.jcc_rel32(.ae);
            n_miss += 1;
            try self.a.mov_rm32_sib(.rdx, .r9, .rax, 2, @as(i32, @intCast(si)) * 1024);
            try self.a.alu_rr32(.or_op, .rdi, .rdx);
            try self.a.alu_rr32(.add, .r11, .rdx);
        }
    } else {
        try self.a.alu_rr32(.xor_op, .rcx, .rcx);
        const lp = self.a.pos();
        try self.a.mov_rm32_sib(.rax, .rsi, .rcx, 2, 0);
        try self.a.alu_ri32(.cmp, .rax, 256);
        misses[n_miss] = try self.a.jcc_rel32(.ae);
        n_miss += 1;
        try self.a.mov_rm32_sib(.rdx, .r9, .rax, 2, 0);
        try self.a.alu_rr32(.or_op, .rdi, .rdx);
        try self.a.alu_rr32(.add, .r11, .rdx);
        try self.a.alu_ri64(.add, .r9, 1024);
        try self.a.alu_ri32(.add, .rcx, 1);
        try self.a.alu_ri32(.cmp, .rcx, sc.total_slots);
        self.a.patch_rel32(try self.a.jcc_rel32(.b), lp);
    }
    try self.a.test_rr32(.rdi, .rdi);
    misses[n_miss] = try self.a.jcc_rel32(.s);
    n_miss += 1;
    try self.a.mov_rr32(.rax, .r11);
    try self.a.shift_ri32(.shr, .rax, 5);
    try self.a.mov_rm32_sib(.rax, .r10, .rax, 2, 0);
    try self.a.mov_rr32(.rcx, .r11);
    try self.a.alu_ri32(.and_op, .rcx, 31);
    try self.a.shr_cl32(.rax);
    try self.a.alu_ri32(.and_op, .rax, 1);
    try self.a.ret();
    const miss_pos = self.a.pos();
    for (misses[0..n_miss]) |jp| self.a.patch_rel32(jp, miss_pos);
    try self.a.alu_rr32(.xor_op, .rax, .rax);
    try self.a.ret();
}

/// Materializes lazy direct EXCEPT target into nxt_packed[var_start..] on first dirty write.
/// Entry: r10 = vm_ptr. Preserves r10, rsi, rdx; returns r9 = ctx.except_dst.
fn emit_shared_ev_materialize(self: anytype) Err!void {
    assert(self.shared_ensure_nxt_pos > 0);
    assert(self.code.len > 0);
    self.shared_ev_mat_pos = self.a.pos();
    try self.a.cmp_mi8(.r10, jc.vm_off_ev_direct, 0);
    const j_buf = try self.a.jcc_rel32(.e);
    try self.a.mov_rr64(.r11, .rsi);
    try self.emit_ensure_nxt_copied();
    try self.a.mov_rr64(.rsi, .r11);
    try self.a.mov_rm16_zx(.rax, .r10, jc.vm_off_ev_var);
    try self.a.mov_rm64(.r8, .rbx, jc.off_vstarts);
    try self.a.mov_rm16_zx_sib(.rax, .r8, .rax, 1, 0);
    try self.a.mov_rm64(.r9, .rbx, jc.off_nxtp);
    try self.a.lea64_sib(.r9, .r9, .rax, 2, 0);
    try self.a.mov_mr64(.rbx, jc.off_ev_dst, .r9);
    try self.a.mov_mi32(.rbx, jc.off_ev_dirty, 1);
    try self.a.ret();
    self.a.patch_rel32(j_buf, self.a.pos());
    try self.a.mov_rm64(.r9, .rbx, jc.off_ev_dst);
    try self.a.mov_mi32(.rbx, jc.off_ev_dirty, 1);
    try self.a.ret();
}

fn emit_batch_tramp(self: anytype, j_batch_done: u32) Err!void {
    assert(self.exit_epilogue_pos > 0);
    assert(self.code.len > 0);
    self.batch_tramp_pos = self.a.pos();
    try emit_push_callee_saved(self);
    const next_pos = self.a.pos();
    try emit_batch_next_action(self, next_pos);
    self.batch_after_action_pos = self.a.pos();
    self.a.patch_rel32(j_batch_done, self.batch_after_action_pos);
    try emit_batch_after_action(self, next_pos);
}

fn emit_batch_next_action(self: anytype, _: u32) Err!void {
    assert(self.exit_epilogue_pos > 0);
    assert(self.code.len > 0);
    try self.a.mov_rm64(.rax, .rbx, jc.off_batch_mask);
    try self.a.test_rr64(.rax, .rax);
    const j_done = try self.a.jcc_rel32(.e);
    try self.a.bsf64(.rcx, .rax);
    try self.a.lea64(.rdx, .rax, -1);
    try self.a.alu_rr64(.and_op, .rax, .rdx);
    try self.a.mov_mr64(.rbx, jc.off_batch_mask, .rax);
    try self.a.mov_mr32(.rbx, jc.off_actid, .rcx);
    try self.a.alu_rm32(.cmp, .rcx, .rbx, jc.off_batch_elen);
    const j_unc1 = try self.a.jcc_rel32(.ae);
    try self.a.mov_rm64(.rdx, .rbx, jc.off_batch_eptr);
    try self.a.mov_rm32_sib(.rax, .rdx, .rcx, 2, 0);
    try self.a.alu_ri32(.cmp, .rax, -1);
    const j_unc2 = try self.a.jcc_rel32(.e);
    try self.a.mov_mr32(.rbx, jc.off_epc, .rax);
    try self.a.mov_rm64(.r8, .rbx, jc.off_p2o);
    try self.a.mov_rm32_sib(.rdx, .r8, .rax, 2, 0);
    try self.a.alu_ri32(.cmp, .rdx, -1);
    const j_unc3 = try self.a.jcc_rel32(.e);
    try self.a.mov_rm64(.r8, .rbx, jc.off_orows);
    try self.a.mov_rm64(.rax, .r8, jc.al_off_len);
    try self.a.mov_mr64(.rbx, jc.off_batch_rbase, .rax);
    try self.a.mov_rm64(.r9, .rbx, jc.off_acts);
    try self.a.mov_rm64(.rax, .r9, jc.al_off_len);
    try self.a.mov_mr64(.rbx, jc.off_batch_abase, .rax);
    try self.a.mov_rm32(.rax, .rbx, jc.off_stutter_cnt);
    try self.a.mov_mr32(.rbx, jc.off_batch_sbase, .rax);
    try self.a.mov_rm64(.rbp, .rbx, jc.off_pent);
    try self.a.mov_rm64(.r15, .rbx, jc.off_gleaf);
    try self.a.mov_rm64(.r13, .rbx, jc.off_sbase);
    try self.a.mov_mi32(.rbx, jc.off_otag, rt.out_none);
    try self.a.mov_ri32(.rax, @intCast(general_ir.max_vm_steps));
    try self.a.mov_mr64(.rbx, jc.off_steps, .rax);
    try self.a.alu_rm64(.add, .rdx, .rbx, jc.off_cbase);
    try self.a.jmp_r(.rdx);
    const unc_pos = self.a.pos();
    for ([_]u32{ j_unc1, j_unc2, j_unc3 }) |jp| self.a.patch_rel32(jp, unc_pos);
    try self.a.mov_mi32(.rbx, jc.off_otag, rt.out_batch_uncompiled);
    self.a.patch_rel32(try self.a.jmp_rel32(), self.exit_epilogue_pos);
    self.a.patch_rel32(j_done, self.a.pos());
    try self.a.mov_mi32(.rbx, jc.off_otag, rt.out_batch_all_done);
    self.a.patch_rel32(try self.a.jmp_rel32(), self.exit_epilogue_pos);
}

fn emit_batch_after_action(self: anytype, next_pos: u32) Err!void {
    assert(next_pos > 0);
    assert(self.exit_epilogue_pos > 0);
    try self.a.mov_rm32(.rax, .rbx, jc.off_tb_used);
    try self.a.alu_rm32(.or_op, .rax, .rbx, jc.off_ev_touched);
    const j_clean = try self.a.jcc_rel32(.ne);
    try self.a.mov_rm32(.rax, .rbx, jc.off_nasg);
    try self.a.alu_rm32(.or_op, .rax, .rbx, jc.off_ncopied);
    try self.a.alu_rm32(.or_op, .rax, .rbx, jc.off_cp);
    try self.a.alu_rm32(.or_op, .rax, .rbx, jc.off_lp);
    try self.a.alu_rm32(.or_op, .rax, .rbx, jc.off_tp);
    try self.a.mov_rm8_zx(.rcx, .rbx, jc.off_st_inited);
    try self.a.alu_rr32(.or_op, .rax, .rcx);
    try self.a.mov_rm8_zx(.rcx, .rbx, jc.ctx_off("mat_nxt_armed"));
    try self.a.alu_rr32(.or_op, .rax, .rcx);
    self.a.patch_rel32(try self.a.jcc_rel32(.e), next_pos);
    try self.a.alu_rr32(.xor_op, .rax, .rax);
    try self.a.mov_mr64(.rbx, jc.off_nmask, .rax);
    try self.a.mov_mr32(.rbx, jc.off_nasg, .rax);
    try self.a.mov_mr32(.rbx, jc.off_cp, .rax);
    try self.a.mov_mr32(.rbx, jc.off_lp, .rax);
    try self.a.mov_mr32(.rbx, jc.off_tp, .rax);
    try self.a.mov_mr32(.rbx, jc.off_ncopied, .rax);
    try self.a.mov_mr32(.rbx, jc.off_nxt_dirty, .rax);
    try self.a.mov_mr32(.rbx, jc.off_ev_dirty, .rax);
    try self.a.mov_mi8(.rbx, jc.off_st_inited, 0);
    try self.a.mov_mi8(.rbx, jc.ctx_off("mat_nxt_armed"), 0);
    self.a.patch_rel32(try self.a.jmp_rel32(), next_pos);
    self.a.patch_rel32(j_clean, self.a.pos());
    try self.a.mov_mi32(.rbx, jc.off_otag, rt.out_batch_step);
    self.a.patch_rel32(try self.a.jmp_rel32(), self.exit_epilogue_pos);
}

/// shared_resolve_scratch(eax = scratch ValueId) -> r8 = &entry, r9 = ids_base.
/// Clobbers rax, rdx, r8, r9, flags; preserves rcx, rsi, rdi, r10..r15, rbx, rbp.
fn emit_shared_resolve_scratch(self: anytype) Err!void {
    assert(self.shared_ensure_nxt_pos > 0);
    assert(@sizeOf(value.Entry) == 24);
    self.shared_resolve_scratch_pos = self.a.pos();
    try self.a.alu_ri32(.and_op, .rax, 0x7FFF_FFFF);
    try self.a.alu_rm32(.sub, .rax, .rbx, jc.off_clen);
    const j_curr = try self.a.jcc_rel32(.b);
    try self.a.lea64_sib(.rdx, .rax, .rax, 1, 0);
    try self.a.mov_rm64(.r8, .rbx, jc.off_sent);
    try self.a.lea64_sib(.r8, .r8, .rdx, 3, 0);
    try self.a.mov_rm64(.r9, .rbx, jc.off_sids);
    try self.a.ret();

    self.a.patch_rel32(j_curr, self.a.pos());
    try self.a.alu_rm32(.add, .rax, .rbx, jc.off_clen);
    try self.a.lea64_sib(.rdx, .rax, .rax, 1, 0);
    try self.a.mov_rm64(.r8, .rbx, jc.off_cent);
    try self.a.lea64_sib(.r8, .r8, .rdx, 3, 0);
    try self.a.mov_rm64(.r9, .rbx, jc.off_cids);
    try self.a.ret();
}

/// shared_load_two_ints(eax = a_vid, ecx = b_vid) -> eax = 0 (ok) / 1 (miss),
/// rsi = a_i64 (`R.w3`), rdi = b_i64 (`R.w4`).
fn emit_shared_load_two_ints(self: anytype) Err!void {
    assert(self.shared_resolve_scratch_pos > 0);
    assert(self.code.len > 0);
    self.shared_load_two_ints_pos = self.a.pos();
    try self.emit_resolve_entry();
    try self.a.cmp_mi8(.r8, jc.entry_off_tag, jc.tag_int_v);
    const j_miss1 = try self.a.jcc_rel32(.ne);
    try self.a.mov_rm64(.rsi, .r8, jc.entry_off_i);
    try self.a.mov_rr32(.rax, .rcx);
    try self.emit_resolve_entry();
    try self.a.cmp_mi8(.r8, jc.entry_off_tag, jc.tag_int_v);
    const j_miss2 = try self.a.jcc_rel32(.ne);
    try self.a.mov_rm64(.rdi, .r8, jc.entry_off_i);
    try self.a.alu_rr32(.xor_op, .rax, .rax);
    try self.a.ret();
    const miss_pos = self.a.pos();
    self.a.patch_rel32(j_miss1, miss_pos);
    self.a.patch_rel32(j_miss2, miss_pos);
    try self.a.mov_ri32(.rax, 1);
    try self.a.ret();
}

/// shared_next_bitset(eax = desc_idx, ecx = start_bit) -> eax = next_bit or -1, edx = elem.
/// Preserves rbx, rbp, r12, r13, r14, r15, r9.
fn emit_shared_next_bitset(self: anytype) Err!void {
    assert(self.shared_ensure_nxt_pos > 0);
    assert(@sizeOf(rt.JitBitsetDesc) == 32);
    self.shared_next_bitset_pos = self.a.pos();
    try self.a.shift_ri32(.shl, .rax, 5);
    try self.a.alu_rm64(.add, .rax, .rbx, jc.off_bs_descs);
    try self.a.mov_rr64(.r8, .rax);
    try self.a.mov_rm32(.rdi, .r8, jc.bs_off_cnt);
    try self.a.mov_rm32(.r10, .r8, jc.bs_off_start);
    try self.a.mov_rr64(.rax, .r12);
    try self.a.cmp_mi8(.r8, jc.bs_off_is_nxt, 0);
    const j_cur = try self.a.jcc_rel32(.e);
    try self.a.mov_rm64(.rax, .rbx, jc.off_nxts);
    self.a.patch_rel32(j_cur, self.a.pos());
    try self.a.lea64_sib(.r10, .rax, .r10, 2, 0);
    try self.a.mov_rm64(.rsi, .r8, jc.bs_off_mask);

    try self.a.mov_rr32(.r11, .rcx);
    try self.a.shift_ri32(.shr, .r11, 5);
    try self.a.alu_rr32(.cmp, .r11, .rdi);
    const j_none1 = try self.a.jcc_rel32(.ae);

    try self.a.mov_rm32_sib(.rax, .r10, .r11, 2, 0);
    try self.a.test_rr64(.rsi, .rsi);
    const j_nm1 = try self.a.jcc_rel32(.e);
    try self.a.mov_rm32_sib(.rdx, .rsi, .r11, 2, 0);
    try self.a.alu_rr32(.and_op, .rax, .rdx);
    self.a.patch_rel32(j_nm1, self.a.pos());
    try self.a.mov_rr32(.rdx, .rcx);
    try self.a.alu_ri32(.and_op, .rcx, 31);
    try self.a.shr_cl32(.rax);
    try self.a.test_rr32(.rax, .rax);
    const j_lp = try self.a.jcc_rel32(.e);
    try self.a.bsf32(.rax, .rax);
    try self.a.alu_rr32(.add, .rax, .rdx);
    const j_found1 = try self.a.jmp_rel32();

    const lp_pos = self.a.pos();
    self.a.patch_rel32(j_lp, lp_pos);
    try self.a.alu_ri32(.add, .r11, 1);
    try self.a.alu_rr32(.cmp, .r11, .rdi);
    const j_none2 = try self.a.jcc_rel32(.ae);
    try self.a.mov_rm32_sib(.rax, .r10, .r11, 2, 0);
    try self.a.test_rr64(.rsi, .rsi);
    const j_nm2 = try self.a.jcc_rel32(.e);
    try self.a.mov_rm32_sib(.rdx, .rsi, .r11, 2, 0);
    try self.a.alu_rr32(.and_op, .rax, .rdx);
    self.a.patch_rel32(j_nm2, self.a.pos());
    try self.a.test_rr32(.rax, .rax);
    self.a.patch_rel32(try self.a.jcc_rel32(.e), lp_pos);
    try self.a.bsf32(.rax, .rax);
    try self.a.shift_ri32(.shl, .r11, 5);
    try self.a.alu_rr32(.add, .rax, .r11);

    self.a.patch_rel32(j_found1, self.a.pos());
    try self.a.mov_rm64(.r8, .r8, jc.bs_off_elems);
    try self.a.mov_rm32_sib(.rdx, .r8, .rax, 2, 0);
    try self.a.ret();

    const none_pos = self.a.pos();
    self.a.patch_rel32(j_none1, none_pos);
    self.a.patch_rel32(j_none2, none_pos);
    try self.a.mov_ri32(.rax, 0xFFFF_FFFF);
    try self.a.ret();
}

fn emit_bt_unwind_trail(self: anytype) Err!void {
    assert(self.a.pos() > 0);
    assert(self.code.len > 0);
    // On entry: r9 = &cps[cp-1], edx = n_assigned, r10d = c.trail_len.
    // Guaranteed: edx > r10d and stride != 0.
    try self.a.test_rr32(.r10, .r10);
    const j_part = try self.a.jcc_rel32(.ne);
    try self.a.alu_rr32(.xor_op, .rax, .rax);
    try self.a.mov_mr64(.rbx, jc.off_nmask, .rax);
    try self.a.mov_mr32(.rbx, jc.off_nasg, .rax);
    try self.a.mov_mr32(.rbx, jc.off_ncopied, .rax);
    try self.a.mov_mr32(.rbx, jc.off_nxt_dirty, .rax);
    const j_done = try self.a.jmp_rel32();

    self.a.patch_rel32(j_part, self.a.pos());
    try self.a.mov_rm64(.r11, .rbx, jc.off_trail);
    const lp = self.a.pos();
    try self.a.alu_ri32(.sub, .rdx, 1);
    try self.a.mov_rm8_zx_sib(.rax, .r11, .rdx, 0, 0);
    try self.a.mov_rm64(.r8, .rbx, jc.off_nmask);
    try self.a.btr_rr64(.r8, .rax);
    try self.a.mov_mr64(.rbx, jc.off_nmask, .r8);
    try self.a.alu_mi32(.cmp, .rbx, jc.off_nxt_dirty, 0);
    const j_skip = try self.a.jcc_rel32(.e);
    try self.a.mov_rm64(.r8, .rbx, jc.off_vstarts);
    try self.a.mov_rm16_zx_sib(.r8, .r8, .rax, 1, 0);
    try self.a.mov_rm64(.rdi, .rbx, jc.off_vcnts);
    try self.a.mov_rm16_zx_sib(.rcx, .rdi, .rax, 1, 0);
    try self.a.mov_rm64(.rdi, .rbx, jc.off_nxtp);
    try self.a.lea64_sib(.rdi, .rdi, .r8, 2, 0);
    try self.a.lea64_sib(.rsi, .r12, .r8, 2, 0);
    try self.emit_copy_dwords_dyn();
    self.a.patch_rel32(j_skip, self.a.pos());
    try self.a.alu_rr32(.cmp, .rdx, .r10);
    const j_more = try self.a.jcc_rel32(.a);
    self.a.patch_rel32(j_more, lp);
    try self.a.mov_mr32(.rbx, jc.off_nasg, .rdx);
    self.a.patch_rel32(j_done, self.a.pos());
    try self.a.mov_mi8(.rbx, jc.ctx_off("mat_nxt_armed"), 0);
}

fn emit_bt_jump_alt(self: anytype) Err!void {
    assert(self.a.pos() > 0);
    assert(self.code.len > 0);
    try self.a.mov_rm32(.rax, .r9, jc.cp_off_alt);
    try self.a.mov_rm64(.r8, .rbx, jc.off_p2o);
    try self.a.mov_rm32_sib(.rax, .r8, .rax, 2, 0);
    try self.a.alu_rm64(.add, .rax, .rbx, jc.off_cbase);
    try self.a.jmp_r(.rax);
}

fn emit_bt_dispatch_kind(self: anytype) Err!void {
    assert(self.a.pos() > 0);
    assert(self.exit_fallback_pos > 0);
    // On entry: r9 = &cps[cp-1], r13/lp/trail already restored, steps_rem already checked.
    try self.a.mov_rm8_zx(.rcx, .r9, jc.cp_off_kind);
    try self.a.test_rr32(.rcx, .rcx);
    const j_not_disj = try self.a.jcc_rel32(.ne);
    // .disj: pop cp, dedicated indirect branch for BTB separation.
    try self.a.alu_mi32(.sub, .rbx, jc.off_cp, 1);
    try emit_bt_jump_alt(self);

    self.a.patch_rel32(j_not_disj, self.a.pos());
    try self.a.alu_ri32(.cmp, .rcx, 1);
    const j_intv = try self.a.jcc_rel32(.ne);
    // .iter_set: perm/curr/scratch set_c, arity == 0
    try self.a.mov_rr64(.rsi, .r9);
    try self.a.mov_rm32(.rax, .rsi, jc.cp_off_set_c);
    try self.emit_resolve_entry();
    try self.a.mov_rm32(.rax, .r8, jc.entry_off_a);
    try self.a.mov_rm32(.rdx, .rsi, jc.cp_off_idx);
    try self.a.alu_rr32(.add, .rax, .rdx);
    try self.a.mov_rm32_sib(.rax, .r9, .rax, 2, 0);
    try self.a.mov_rr64(.r9, .rsi);
    try self.a.mov_rm16_zx(.rdi, .r9, jc.cp_off_slot);
    try self.a.mov_rm64(.r11, .rbx, jc.off_all_loc);
    try self.a.mov_mr32_sib(.r11, .rdi, 2, 0, .rax);
    try self.a.alu_ri32(.add, .rdx, 1);
    try self.a.mov_mr32(.r9, jc.cp_off_idx, .rdx);
    try self.a.alu_rm32(.cmp, .rdx, .r9, jc.cp_off_len);
    const j_keep1 = try self.a.jcc_rel32(.b);
    try self.a.alu_mi32(.sub, .rbx, jc.off_cp, 1);
    self.a.patch_rel32(j_keep1, self.a.pos());
    try emit_bt_jump_alt(self);

    self.a.patch_rel32(j_intv, self.a.pos());
    try self.a.alu_ri32(.cmp, .rcx, 2);
    const j_bs = try self.a.jcc_rel32(.ne);
    // .iter_intv: cur_i in small_int range, arity == 0
    try self.a.mov_rm64(.rax, .r9, jc.cp_off_cur_i);
    try self.a.lea32(.rdx, .rax, @intCast(jc.small_int_zero));
    try self.a.mov_rm16_zx(.rdi, .r9, jc.cp_off_slot);
    try self.a.mov_rm64(.r11, .rbx, jc.off_all_loc);
    try self.a.mov_mr32_sib(.r11, .rdi, 2, 0, .rdx);
    try self.a.alu_rm64(.cmp, .rax, .r9, jc.cp_off_hi_i);
    const j_pop2 = try self.a.jcc_rel32(.ge);
    try self.a.alu_ri64(.add, .rax, 1);
    try self.a.mov_mr64(.r9, jc.cp_off_cur_i, .rax);
    const j_go3 = try self.a.jmp_rel32();
    self.a.patch_rel32(j_pop2, self.a.pos());
    try self.a.alu_mi32(.sub, .rbx, jc.off_cp, 1);
    self.a.patch_rel32(j_go3, self.a.pos());
    try emit_bt_jump_alt(self);

    // .iter_bitset (kind == 3): yield elems[c.idx], advance via shared_next_bitset.
    self.a.patch_rel32(j_bs, self.a.pos());
    const j_go5 = try emit_bt_dispatch_bitset(self);
    self.a.patch_rel32(j_go5, self.a.pos());
    try emit_bt_jump_alt(self);
}

fn emit_bt_dispatch_bitset(self: anytype) Err!u32 {
    assert(self.shared_next_bitset_pos > 0);
    assert(self.code.len > 0);
    try self.a.mov_rm32(.rax, .r9, jc.cp_off_set_c);
    try self.a.mov_rm32(.rcx, .r9, jc.cp_off_idx);
    try self.a.mov_rr32(.rdx, .rax);
    try self.a.shift_ri32(.shl, .rdx, 5);
    try self.a.alu_rm64(.add, .rdx, .rbx, jc.off_bs_descs);
    try self.a.mov_rm64(.r8, .rdx, jc.bs_off_elems);
    try self.a.mov_rm32_sib(.rdx, .r8, .rcx, 2, 0);
    try self.a.mov_rm16_zx(.rdi, .r9, jc.cp_off_slot);
    try self.a.mov_rm64(.r11, .rbx, jc.off_all_loc);
    try self.a.mov_mr32_sib(.r11, .rdi, 2, 0, .rdx);
    try self.a.alu_ri32(.add, .rcx, 1);
    self.a.patch_rel32(try self.a.call_rel32(), self.shared_next_bitset_pos);
    try self.a.test_rr32(.rax, .rax);
    const j_bs_pop = try self.a.jcc_rel32(.s);
    try self.a.mov_mr32(.r9, jc.cp_off_idx, .rax);
    const j_go5 = try self.a.jmp_rel32();
    self.a.patch_rel32(j_bs_pop, self.a.pos());
    try self.a.alu_mi32(.sub, .rbx, jc.off_cp, 1);
    return j_go5;
}

fn emit_bt_validate_cp(self: anytype) Err![4]u32 {
    assert(self.a.pos() > 0);
    assert(jc.small_int_count == 2049);
    try self.a.mov_rm8_zx(.rcx, .r9, jc.cp_off_kind);
    try self.a.alu_ri32(.cmp, .rcx, 3);
    const js4 = try self.a.jcc_rel32(.a);
    try self.a.test_rr32(.rcx, .rcx);
    const j_ok_kind = try self.a.jcc_rel32(.e);
    try self.a.cmp_mi8(.r9, jc.cp_off_arity, 0);
    const js5 = try self.a.jcc_rel32(.ne);
    try self.a.alu_ri32(.cmp, .rcx, 1);
    const j_ok2 = try self.a.jcc_rel32(.e);
    try self.a.alu_ri32(.cmp, .rcx, 2);
    const j_chk_bs = try self.a.jcc_rel32(.ne);
    try self.a.mov_rm64(.rax, .r9, jc.cp_off_cur_i);
    try self.a.lea64(.rdx, .rax, 1024);
    try self.a.alu_ri64(.cmp, .rdx, @intCast(jc.small_int_count));
    const js7 = try self.a.jcc_rel32(.ae);
    const j_ok3 = try self.a.jmp_rel32();
    self.a.patch_rel32(j_chk_bs, self.a.pos());
    try self.a.mov_rm64(.rax, .rbx, jc.off_bs_descs);
    try self.a.test_rr64(.rax, .rax);
    const js_bs = try self.a.jcc_rel32(.e);
    self.a.patch_rel32(j_ok_kind, self.a.pos());
    self.a.patch_rel32(j_ok2, self.a.pos());
    self.a.patch_rel32(j_ok3, self.a.pos());
    return .{ js4, js5, js7, js_bs };
}

fn emit_shared_guard_fail(self: anytype) Err!void {
    assert(self.exit_action_done_pos > 0);
    assert(self.exit_fallback_pos > 0);
    self.shared_guard_fail_pos = self.a.pos();
    try self.a.mov_rm32(.rax, .rbx, jc.off_cp);
    try self.a.test_rr32(.rax, .rax);
    const j_done = try self.a.jcc_rel32(.e);
    self.a.patch_rel32(j_done, self.exit_action_done_pos);
    try self.a.mov_mr32(.rbx, jc.off_oval, .rsi);

    try self.a.alu_mi32(.cmp, .rbx, jc.off_bp, 0);
    const js1 = try self.a.jcc_rel32(.ne);
    try self.a.alu_mi32(.cmp, .rbx, jc.off_ev_touched, 0);
    const js_ev = try self.a.jcc_rel32(.ne);
    try self.a.alu_ri32(.sub, .rax, 1);
    try self.a.imul_rri32(.r9, .rax, jc.cp_size);
    try self.a.alu_rm64(.add, .r9, .rbx, jc.off_vm);
    try self.a.alu_ri64(.add, .r9, jc.vm_off_cps);
    try self.a.mov_rm16_zx(.rdx, .r9, jc.cp_off_ep);
    try self.a.alu_rm32(.cmp, .rdx, .rbx, jc.off_ep);
    const js2 = try self.a.jcc_rel32(.ne);
    try self.a.mov_rm16_zx(.rdx, .r9, jc.cp_off_tp);
    try self.a.alu_rm32(.cmp, .rdx, .rbx, jc.off_tp);
    const js3 = try self.a.jcc_rel32(.ne);
    const vjs = try emit_bt_validate_cp(self);

    try self.a.mov_rm32(.rdx, .rbx, jc.off_nasg);
    try self.a.mov_rm32(.r10, .r9, jc.cp_off_trail);
    try self.a.alu_rr32(.cmp, .rdx, .r10);
    const j_no_unw = try self.a.jcc_rel32(.be);
    try self.a.alu_mi32(.cmp, .rbx, jc.off_stride, 0);
    const js8 = try self.a.jcc_rel32(.e);
    try emit_bt_unwind_trail(self);

    self.a.patch_rel32(j_no_unw, self.a.pos());
    try self.a.mov_rm16_zx(.rdx, .r9, jc.cp_off_sp);
    try self.a.mov_rm64(.r13, .rbx, jc.off_sbase);
    try self.a.lea64_sib(.r13, .r13, .rdx, 2, 0);
    try self.a.mov_rm16_zx(.rdx, .r9, jc.cp_off_lp);
    try self.a.mov_mr32(.rbx, jc.off_lp, .rdx);
    try self.a.alu_mi64(.sub, .rbx, jc.off_steps, 1);
    const j_step = try self.a.jcc_rel32(.le);
    self.a.patch_rel32(j_step, self.exit_fallback_pos);
    try emit_bt_dispatch_kind(self);

    const slow_pos = self.a.pos();
    for ([_]u32{ js1, js_ev, js2, js3, vjs[0], vjs[1], vjs[2], vjs[3], js8 }) |jp| {
        self.a.patch_rel32(jp, slow_pos);
    }
    try self.a.mov_mr64(.rbx, jc.off_sp, .r13);
    try self.a.mov_rr64(.rdi, .rbx);
    try self.a.mov_rm32(.rsi, .rbx, jc.off_oval);
    try self.a.call_abs(@intFromPtr(&rt.jit_backtrack));
    try self.emit_load_pinned();
    try self.a.test_rr64(.rax, .rax);
    const j_ex = try self.a.jcc_rel32(.e);
    self.a.patch_rel32(j_ex, self.exit_epilogue_pos);
    try self.a.jmp_r(.rax);
}
