//! Shared AArch64 JIT runtime stubs: trampoline, epilogue, batch dispatcher, lazy nxt copy,
//! scratch resolution, bitset cursor, and fast-path backtrack.
//! Parameterized over `self: anytype` (`jit_a64.JitCompiler`) to avoid circular imports.
const std = @import("std");
const assert = std.debug.assert;
const a64 = @import("a64_asm.zig");
const general_ir = @import("general_ir.zig");
const jc = @import("jit_common.zig");
const mac_a64 = @import("jit_mac_a64.zig");
const rt = @import("jit_rt.zig");
const value = @import("value.zig");

const Err = error{OutOfMemory};
const R = mac_a64.R;
const r_ctx = R.ctx;
const r_cur = R.cur;
const r_sp = R.sp;
const r_gleaf = R.gleaf;
const r_pent = R.pent;
const extra_pins = .{
    .pids = a64.Reg.x25,
    .nxtp = a64.Reg.x26,
    .sbase = a64.Reg.x27,
    .cbase = a64.Reg.x28,
};
const r_pids = extra_pins.pids;
const r_nxtp = extra_pins.nxtp;
const r_sbase = extra_pins.sbase;
const r_cbase = extra_pins.cbase;

fn emit_push_callee_saved(self: anytype) Err!void {
    assert(self.code.len > 0);
    assert(self.a.pos() == 0 or self.exit_epilogue_pos > 0);
    try self.a.stp_pre(.fp, .lr, a64.sp, -96);
    try self.a.mov_rr64(.fp, a64.sp);
    try self.a.stp_off(.x19, .x20, a64.sp, 16);
    try self.a.stp_off(.x21, .x22, a64.sp, 32);
    try self.a.stp_off(.x23, .x24, a64.sp, 48);
    try self.a.stp_off(.x25, .x26, a64.sp, 64);
    try self.a.stp_off(.x27, .x28, a64.sp, 80);
    try self.a.mov_rr64(r_ctx, .x0);
    try self.emit_load_pinned();
    try self.a.ldr_u64(r_nxtp, r_ctx, jc.off_nxtp);
    try self.a.ldr_u64(r_sbase, r_ctx, jc.off_sbase);
    try self.a.ldr_u64(r_cbase, r_ctx, jc.off_cbase);
}

pub fn emit_shared_stubs(self: anytype) Err!void {
    assert(self.a.pos() == 0);
    assert(self.code.len > 0);
    // Trampoline at offset 0: fn(ctx: *JitCtx [x0], target_addr: usize [x1]) callconv(.c) void
    try emit_push_callee_saved(self);
    try self.a.br(.x1);

    // Shared epilogue:
    self.exit_epilogue_pos = self.a.pos();
    try self.a.ldp_off(.x27, .x28, a64.sp, 80);
    try self.a.ldp_off(.x25, .x26, a64.sp, 64);
    try self.a.ldp_off(.x23, .x24, a64.sp, 48);
    try self.a.ldp_off(.x21, .x22, a64.sp, 32);
    try self.a.ldp_off(.x19, .x20, a64.sp, 16);
    try self.a.ldp_post(.fp, .lr, a64.sp, 96);
    try self.a.ret();

    // Shared exit_action_done:
    self.exit_action_done_pos = self.a.pos();
    try self.a.ldr_u32(.x0, r_ctx, jc.off_batch_active);
    const j_batch_done = try self.a.cbnz_placeholder(false, .x0);
    try self.a.mov_ri32(.x0, rt.out_action_done);
    try self.a.str_u32(.x0, r_ctx, jc.off_otag);
    try self.a.b_to(self.exit_epilogue_pos);

    // Shared exit_fallback:
    self.exit_fallback_pos = self.a.pos();
    try self.a.mov_ri32(.x0, rt.out_fallback);
    try self.a.str_u32(.x0, r_ctx, jc.off_otag);
    try self.a.b_to(self.exit_epilogue_pos);

    try emit_shared_ensure_nxt(self);
    try emit_shared_resolve_scratch(self);
    try emit_shared_load_two_ints(self);
    try emit_shared_next_bitset(self);
    try emit_shared_guard_fail(self);
    try emit_batch_tramp(self, j_batch_done);
    assert(self.shared_guard_fail_pos > self.shared_next_bitset_pos);
}

/// shared_load_two_ints(w0 = a_vid, w1 = b_vid) -> w0 = 0 (ok) / 1 (miss), x3 = a_i64, x4 = b_i64.
/// Saves/restores `lr` in `x13` because `emit_resolve_entry` may `bl shared_resolve_scratch_pos`.
fn emit_shared_load_two_ints(self: anytype) Err!void {
    assert(self.shared_resolve_scratch_pos > 0);
    assert(self.code.len > 0);
    self.shared_load_two_ints_pos = self.a.pos();
    try self.a.mov_rr64(.x13, .lr);
    try self.emit_resolve_entry();
    try self.a.ldrb_u(.x2, .x8, jc.entry_off_tag);
    try self.a.cmp_ri32(.x2, jc.tag_int_v);
    const j_miss1 = try self.a.b_cond_placeholder(.ne);
    try self.a.ldr_u64(.x3, .x8, jc.entry_off_i);
    try self.a.mov_rr32(.x0, .x1);
    try self.emit_resolve_entry();
    try self.a.ldrb_u(.x2, .x8, jc.entry_off_tag);
    try self.a.cmp_ri32(.x2, jc.tag_int_v);
    const j_miss2 = try self.a.b_cond_placeholder(.ne);
    try self.a.ldr_u64(.x4, .x8, jc.entry_off_i);
    try self.a.mov_ri32(.x0, 0);
    try self.a.mov_rr64(.lr, .x13);
    try self.a.ret();
    const miss_pos = self.a.pos();
    self.a.patch_cond_to(j_miss1, miss_pos);
    self.a.patch_cond_to(j_miss2, miss_pos);
    try self.a.mov_ri32(.x0, 1);
    try self.a.mov_rr64(.lr, .x13);
    try self.a.ret();
}

fn emit_batch_tramp(self: anytype, j_batch_done: u32) Err!void {
    assert(self.exit_epilogue_pos > 0);
    assert(self.code.len > 0);
    self.batch_tramp_pos = self.a.pos();
    try emit_push_callee_saved(self);
    const next_pos = self.a.pos();
    try emit_batch_next_action(self);
    self.batch_after_action_pos = self.a.pos();
    self.a.patch_cond_to(j_batch_done, self.batch_after_action_pos);
    try emit_batch_after_action(self, next_pos);
}

fn emit_batch_next_action(self: anytype) Err!void {
    assert(self.exit_epilogue_pos > 0);
    assert(self.code.len > 0);
    try self.a.ldr_u64(.x0, r_ctx, jc.off_batch_mask);
    const j_done = try self.a.cbz_placeholder(true, .x0);
    try self.a.rbit64(.x1, .x0);
    try self.a.clz64(.x1, .x1);
    try self.a.sub_ri64(.x2, .x0, 1);
    try self.a.and_rr64(.x0, .x0, .x2);
    try self.a.str_u64(.x0, r_ctx, jc.off_batch_mask);
    try self.a.str_u32(.x1, r_ctx, jc.off_actid);
    try self.a.ldr_u32(.x2, r_ctx, jc.off_batch_elen);
    try self.a.cmp_rr32(.x1, .x2);
    const j_unc1 = try self.a.b_cond_placeholder(.cs);
    try self.a.ldr_u64(.x2, r_ctx, jc.off_batch_eptr);
    try self.a.ldr_reg32_lsl2(.x0, .x2, .x1);
    try self.a.cmn_ri32(.x0, 1);
    const j_unc2 = try self.a.b_cond_placeholder(.eq);
    try self.a.str_u32(.x0, r_ctx, jc.off_epc);
    try self.a.ldr_u64(.x2, r_ctx, jc.off_p2o);
    try self.a.ldr_reg32_lsl2(.x2, .x2, .x0);
    try self.a.cmn_ri32(.x2, 1);
    const j_unc3 = try self.a.b_cond_placeholder(.eq);
    try self.a.ldr_u64(.x3, r_ctx, jc.off_orows);
    try self.a.ldr_u64(.x0, .x3, jc.al_off_len);
    try self.a.str_u64(.x0, r_ctx, jc.off_batch_rbase);
    try self.a.ldr_u64(.x3, r_ctx, jc.off_acts);
    try self.a.ldr_u64(.x0, .x3, jc.al_off_len);
    try self.a.str_u64(.x0, r_ctx, jc.off_batch_abase);
    try self.a.ldr_u32(.x0, r_ctx, jc.off_stutter_cnt);
    try self.a.str_u32(.x0, r_ctx, jc.off_batch_sbase);
    try self.a.ldp_off(r_pent, r_pids, r_ctx, jc.off_pent);
    try self.a.ldr_u64(r_gleaf, r_ctx, jc.off_gleaf);
    try self.a.mov_rr64(r_sp, r_sbase);
    try self.a.mov_ri32(.x0, rt.out_none);
    try self.a.str_u32(.x0, r_ctx, jc.off_otag);
    try self.a.mov_ri32(.x0, @intCast(general_ir.max_vm_steps));
    try self.a.str_u64(.x0, r_ctx, jc.off_steps);
    try self.a.add_rr64(.x2, .x2, r_cbase);
    try self.a.br(.x2);

    const unc_pos = self.a.pos();
    for ([_]u32{ j_unc1, j_unc2, j_unc3 }) |jp| self.a.patch_cond_to(jp, unc_pos);
    try self.a.mov_ri32(.x0, rt.out_batch_uncompiled);
    try self.a.str_u32(.x0, r_ctx, jc.off_otag);
    try self.a.b_to(self.exit_epilogue_pos);

    self.a.patch_cond(j_done);
    try self.a.mov_ri32(.x0, rt.out_batch_all_done);
    try self.a.str_u32(.x0, r_ctx, jc.off_otag);
    try self.a.b_to(self.exit_epilogue_pos);
}

fn emit_batch_after_action(self: anytype, next_pos: u32) Err!void {
    assert(next_pos > 0);
    assert(self.exit_epilogue_pos > 0);
    try self.a.ldr_u32(.x0, r_ctx, jc.off_tb_used);
    try self.a.ldr_u32(.x1, r_ctx, jc.off_ev_touched);
    try self.a.orr_rr32(.x0, .x0, .x1);
    const j_clean = try self.a.cbnz_placeholder(false, .x0);
    try self.a.ldr_u32(.x0, r_ctx, jc.off_nasg);
    try self.a.ldr_u32(.x1, r_ctx, jc.off_ncopied);
    try self.a.orr_rr32(.x0, .x0, .x1);
    try self.a.ldr_u32(.x1, r_ctx, jc.off_cp);
    try self.a.orr_rr32(.x0, .x0, .x1);
    try self.a.ldr_u32(.x1, r_ctx, jc.off_lp);
    try self.a.orr_rr32(.x0, .x0, .x1);
    try self.a.ldr_u32(.x1, r_ctx, jc.off_tp);
    try self.a.orr_rr32(.x0, .x0, .x1);
    try self.a.ldrb_u(.x1, r_ctx, jc.off_st_inited);
    try self.a.orr_rr32(.x0, .x0, .x1);
    try self.a.ldrb_u(.x1, r_ctx, jc.ctx_off("mat_nxt_armed"));
    try self.a.orr_rr32(.x0, .x0, .x1);
    try self.a.cbz_to(false, .x0, next_pos);
    try self.a.mov_ri32(.x0, 0);
    try self.a.str_u64(.x0, r_ctx, jc.off_nmask);
    try self.a.str_u32(.x0, r_ctx, jc.off_nasg);
    try self.a.str_u32(.x0, r_ctx, jc.off_cp);
    try self.a.str_u32(.x0, r_ctx, jc.off_lp);
    try self.a.str_u32(.x0, r_ctx, jc.off_tp);
    try self.a.str_u32(.x0, r_ctx, jc.off_ncopied);
    try self.a.str_u32(.x0, r_ctx, jc.off_nxt_dirty);
    try self.a.str_u32(.x0, r_ctx, jc.off_ev_dirty);
    try self.a.strb_u(.x0, r_ctx, jc.off_st_inited);
    try self.a.strb_u(.x0, r_ctx, jc.ctx_off("mat_nxt_armed"));
    try self.a.b_to(next_pos);
    self.a.patch_cond(j_clean);
    try self.a.mov_ri32(.x0, rt.out_batch_step);
    try self.a.str_u32(.x0, r_ctx, jc.off_otag);
    try self.a.b_to(self.exit_epilogue_pos);
}

fn emit_shared_ensure_nxt(self: anytype) Err!void {
    assert(self.a.pos() > 0);
    assert(self.code.len > 0);
    // Called via `bl`; copies `stride` u32s from r_cur to r_nxtp if nxt_copied == 0.
    // Clobbers x9, x10, x11, x16, x17. Preserves x0..x8, x12..x15, x19..x28.
    self.shared_ensure_nxt_pos = self.a.pos();
    if (self.schema) |sc| {
        try self.emit_copy_slots_u32(r_nxtp, r_cur, sc.total_slots);
    } else {
        try self.a.ldr_u32(.x11, r_ctx, jc.off_stride);
        const j_done = try self.a.cbz_placeholder(false, .x11);
        try self.a.mov_rr64(.x16, r_cur);
        try self.a.mov_rr64(.x17, r_nxtp);
        try self.emit_copy_slots_dyn_x17_x16_x11();
        self.a.patch_cond(j_done);
    }
    try self.a.mov_ri32(.x9, 1);
    try self.a.str_u32(.x9, r_ctx, jc.off_ncopied);
    try self.a.ret();
}

fn emit_shared_resolve_scratch(self: anytype) Err!void {
    assert(self.a.pos() > 0);
    assert(self.code.len > 0);
    assert(@sizeOf(value.Entry) == 24);
    // Input: w0 = scratch/curr ValueId (bit 31 set).
    // Output: x8 = &entry, x9 = ids. Clobbers w0, x8, x9, x10. Preserves x1..x7, x14..x28.
    self.shared_resolve_scratch_pos = self.a.pos();
    try self.a.mov_ri32(.x10, 0x7FFF_FFFF);
    try self.a.and_rr32(.x0, .x0, .x10);
    try self.a.ldr_u32(.x10, r_ctx, jc.off_clen);
    try self.a.cmp_rr32(.x0, .x10);
    const j_scr = try self.a.b_cond_placeholder(.cs);
    try self.a.ldr_u64(.x8, r_ctx, jc.off_cent);
    try self.a.ldr_u64(.x9, r_ctx, jc.off_cids);
    const j_mul = try self.a.b_placeholder();
    self.a.patch_cond(j_scr);
    try self.a.sub_rr32(.x0, .x0, .x10);
    try self.a.ldr_u64(.x8, r_ctx, jc.off_sent);
    try self.a.ldr_u64(.x9, r_ctx, jc.off_sids);
    self.a.patch_b(j_mul);
    try self.a.add_rr64_sh(.x10, .x0, .x0, .lsl, 1);
    try self.a.add_rr64_sh(.x8, .x8, .x10, .lsl, 3);
    try self.a.ret();
}

fn emit_load_masked_bs_word(self: anytype) Err!void {
    assert(self.shared_resolve_scratch_pos > 0);
    assert(self.code.len > 0);
    try self.a.ldr_reg32_lsl2(.x0, .x10, .x11);
    const j_nm = try self.a.cbz_placeholder(true, .x9);
    try self.a.ldr_reg32_lsl2(.x2, .x9, .x11);
    try self.a.and_rr32(.x0, .x0, .x2);
    self.a.patch_cond(j_nm);
}

/// shared_next_bitset(w0 = desc_idx, w1 = start_bit) -> w0 = next_bit or -1, w2 = elem.
/// Clobbers x0..x3, x8..x11. Preserves x4..x7, x12..x15, x19..x28.
fn emit_shared_next_bitset(self: anytype) Err!void {
    assert(self.shared_resolve_scratch_pos > 0);
    assert(self.code.len > 0);
    assert(@sizeOf(rt.JitBitsetDesc) == 32);
    self.shared_next_bitset_pos = self.a.pos();
    try self.a.ldr_u64(.x8, r_ctx, jc.off_bs_descs);
    try self.a.add_rr64_sh(.x8, .x8, .x0, .lsl, 5);
    try self.a.ldr_u32(.x3, .x8, jc.bs_off_cnt);
    try self.a.ldr_u32(.x10, .x8, jc.bs_off_start);
    try self.a.ldr_u32(.x2, .x8, jc.bs_off_is_nxt);
    try self.a.mov_rr64(.x0, r_cur);
    const j_cur = try self.a.cbz_placeholder(false, .x2);
    try self.a.ldr_u64(.x0, r_ctx, jc.off_nxts);
    self.a.patch_cond(j_cur);
    try self.a.add_rr64_sh(.x10, .x0, .x10, .lsl, 2);
    try self.a.ldr_u64(.x9, .x8, jc.bs_off_mask);

    try self.a.lsr_ri32(.x11, .x1, 5);
    try self.a.cmp_rr32(.x11, .x3);
    const j_none1 = try self.a.b_cond_placeholder(.cs);

    try emit_load_masked_bs_word(self);
    try self.a.mov_ri32(.x2, 31);
    try self.a.and_rr32(.x2, .x1, .x2);
    try self.a.lsr_rr32(.x0, .x0, .x2);
    const j_lp = try self.a.cbz_placeholder(false, .x0);
    try self.a.rbit64(.x0, .x0);
    try self.a.clz64(.x0, .x0);
    try self.a.add_rr32(.x0, .x0, .x1);
    const j_found1 = try self.a.b_placeholder();

    const lp_pos = self.a.pos();
    self.a.patch_cond(j_lp);
    try self.a.add_ri32(.x11, .x11, 1);
    try self.a.cmp_rr32(.x11, .x3);
    const j_none2 = try self.a.b_cond_placeholder(.cs);
    try emit_load_masked_bs_word(self);
    try self.a.cbz_to(false, .x0, lp_pos);
    try self.a.rbit64(.x0, .x0);
    try self.a.clz64(.x0, .x0);
    try self.a.lsl_ri32(.x11, .x11, 5);
    try self.a.add_rr32(.x0, .x0, .x11);

    self.a.patch_b(j_found1);
    try self.a.ldr_u64(.x8, .x8, jc.bs_off_elems);
    try self.a.ldr_reg32_lsl2(.x2, .x8, .x0);
    try self.a.ret();

    self.a.patch_cond(j_none1);
    self.a.patch_cond(j_none2);
    try self.a.mov_ri32(.x0, 0xFFFF_FFFF);
    try self.a.ret();
}

fn emit_bt_unwind_trail(self: anytype) Err!void {
    assert(self.a.pos() > 0);
    assert(self.code.len > 0);
    assert(jc.off_trail > 0);
    assert(jc.off_vstarts > 0);
    // On entry: x12 = &cps[cp - 1], w2 = n_assigned (> w3 = c.trail_len), stride != 0.
    try self.a.ldr_u64(.x4, r_ctx, jc.off_trail);
    try self.a.ldr_u64(.x5, r_ctx, jc.off_nmask);
    try self.a.ldr_u32(.x6, r_ctx, jc.off_ncopied);
    try self.a.ldr_u64(.x7, r_ctx, jc.off_vstarts);
    try self.a.ldr_u64(.x8, r_ctx, jc.off_vcnts);
    const lp = self.a.pos();
    try self.a.sub_ri32(.x2, .x2, 1);
    try self.a.ldrb_reg(.x0, .x4, .x2);
    try self.a.mov_ri64(.x9, 1);
    try self.a.lsl_rr64(.x9, .x9, .x0);
    try self.a.bic_rr64(.x5, .x5, .x9);
    const j_skip = try self.a.cbz_placeholder(false, .x6);
    try self.a.ldrh_reg_lsl1(.x9, .x7, .x0);
    try self.a.ldrh_reg_lsl1(.x11, .x8, .x0);
    const j_skip2 = try self.a.cbz_placeholder(false, .x11);
    try self.a.add_rr64_sh(.x16, r_cur, .x9, .lsl, 2);
    try self.a.add_rr64_sh(.x17, r_nxtp, .x9, .lsl, 2);
    try self.emit_copy_slots_dyn_x17_x16_x11();
    self.a.patch_cond(j_skip);
    self.a.patch_cond(j_skip2);
    try self.a.cmp_rr32(.x2, .x3);
    try self.a.b_cond_to(.hi, lp);
    try self.a.str_u64(.x5, r_ctx, jc.off_nmask);
    try self.a.str_u32(.x2, r_ctx, jc.off_nasg);
    try self.a.strb_u(.sp_zr, r_ctx, jc.ctx_off("mat_nxt_armed"));
}

fn emit_bt_validate_cp(self: anytype) Err![4]u32 {
    assert(self.a.pos() > 0);
    assert(self.code.len > 0);
    assert(jc.small_int_count == 2049);
    // Input: x12 = &vm.cps[cp - 1].
    try self.a.ldrb_u(.x2, .x12, jc.cp_off_kind);
    try self.a.cmp_ri32(.x2, 3);
    const js4 = try self.a.b_cond_placeholder(.hi);
    const j_ok_kind = try self.a.cbz_placeholder(false, .x2);
    try self.a.ldrb_u(.x3, .x12, jc.cp_off_arity);
    const js5 = try self.a.cbnz_placeholder(false, .x3);
    try self.a.cmp_ri32(.x2, 1);
    const j_ok2 = try self.a.b_cond_placeholder(.eq);
    try self.a.cmp_ri32(.x2, 2);
    const j_chk_bs = try self.a.b_cond_placeholder(.ne);
    try self.a.ldr_u64(.x0, .x12, jc.cp_off_cur_i);
    try self.a.add_ri64(.x3, .x0, 1024);
    try self.a.cmp_ri64(.x3, jc.small_int_count);
    const js7 = try self.a.b_cond_placeholder(.cs);
    const j_ok3 = try self.a.b_placeholder();
    self.a.patch_cond(j_chk_bs);
    try self.a.ldr_u64(.x0, r_ctx, jc.off_bs_descs);
    const js_bs = try self.a.cbz_placeholder(true, .x0);
    self.a.patch_cond(j_ok_kind);
    self.a.patch_cond(j_ok2);
    self.a.patch_b(j_ok3);
    return .{ js4, js5, js7, js_bs };
}

fn emit_bt_store_slot(self: anytype, val_reg: a64.Reg) Err!void {
    assert(val_reg != .x4);
    assert(val_reg != .x5);
    try self.a.ldrh_u(.x4, .x12, jc.cp_off_slot);
    try self.a.ldr_u64(.x5, r_ctx, jc.off_all_loc);
    try self.a.str_reg32_lsl2(val_reg, .x5, .x4);
}

fn emit_bt_pop_cp(self: anytype) Err!void {
    assert(self.a.pos() > 0);
    assert(self.code.len > 0);
    try self.a.ldr_u32(.x3, r_ctx, jc.off_cp);
    try self.a.sub_ri32(.x3, .x3, 1);
    try self.a.str_u32(.x3, r_ctx, jc.off_cp);
}

fn emit_bt_dispatch_bitset(self: anytype) Err!u32 {
    assert(self.shared_next_bitset_pos > 0);
    assert(self.a.pos() > 0);
    assert(self.code.len > 0);
    try self.a.ldr_u32(.x0, .x12, jc.cp_off_set_c);
    try self.a.ldr_u32(.x1, .x12, jc.cp_off_idx);
    try self.a.ldr_u64(.x8, r_ctx, jc.off_bs_descs);
    try self.a.add_rr64_sh(.x8, .x8, .x0, .lsl, 5);
    try self.a.ldr_u64(.x8, .x8, jc.bs_off_elems);
    try self.a.ldr_reg32_lsl2(.x2, .x8, .x1);
    try emit_bt_store_slot(self, .x2);
    try self.a.add_ri32(.x1, .x1, 1);
    try self.a.bl_to(self.shared_next_bitset_pos);
    try self.a.cmp_ri32(.x0, 0);
    const j_bs_pop = try self.a.b_cond_placeholder(.mi);
    try self.a.str_u32(.x0, .x12, jc.cp_off_idx);
    const j_go5 = try self.a.b_placeholder();
    self.a.patch_cond(j_bs_pop);
    try emit_bt_pop_cp(self);
    return j_go5;
}

fn emit_bt_dispatch_kind(self: anytype) Err!void {
    assert(self.a.pos() > 0);
    assert(self.shared_next_bitset_pos > 0);
    assert(self.shared_resolve_scratch_pos > 0);
    try self.a.ldrb_u(.x2, .x12, jc.cp_off_kind);
    const j_not_disj = try self.a.cbnz_placeholder(false, .x2);
    try emit_bt_pop_cp(self);
    const j_go1 = try self.a.b_placeholder();

    self.a.patch_cond(j_not_disj);
    try self.a.cmp_ri32(.x2, 1);
    const j_intv = try self.a.b_cond_placeholder(.ne);
    try self.a.ldr_u32(.x0, .x12, jc.cp_off_set_c);
    try self.emit_resolve_entry();
    try self.a.ldr_u32(.x0, .x8, jc.entry_off_a);
    try self.a.ldr_u32(.x3, .x12, jc.cp_off_idx);
    try self.a.add_rr32(.x0, .x0, .x3);
    try self.a.ldr_reg32_lsl2(.x0, .x9, .x0);
    try emit_bt_store_slot(self, .x0);
    try self.a.add_ri32(.x3, .x3, 1);
    try self.a.str_u32(.x3, .x12, jc.cp_off_idx);
    try self.a.ldr_u32(.x4, .x12, jc.cp_off_len);
    try self.a.cmp_rr32(.x3, .x4);
    const j_keep1 = try self.a.b_cond_placeholder(.cc);
    try emit_bt_pop_cp(self);
    const j_go2 = try self.a.b_placeholder();

    self.a.patch_cond(j_intv);
    try self.a.cmp_ri32(.x2, 2);
    const j_bs = try self.a.b_cond_placeholder(.ne);
    try self.a.ldr_u64(.x0, .x12, jc.cp_off_cur_i);
    try self.a.add_ri32(.x3, .x0, jc.small_int_zero);
    try emit_bt_store_slot(self, .x3);
    try self.a.ldr_u64(.x3, .x12, jc.cp_off_hi_i);
    try self.a.cmp_rr64(.x0, .x3);
    const j_pop2 = try self.a.b_cond_placeholder(.ge);
    try self.a.add_ri64(.x0, .x0, 1);
    try self.a.str_u64(.x0, .x12, jc.cp_off_cur_i);
    const j_go3 = try self.a.b_placeholder();
    self.a.patch_cond(j_pop2);
    try emit_bt_pop_cp(self);
    const j_go4 = try self.a.b_placeholder();

    self.a.patch_cond(j_bs);
    const j_go5 = try emit_bt_dispatch_bitset(self);

    self.a.patch_b(j_go1);
    self.a.patch_cond(j_keep1);
    self.a.patch_b(j_go2);
    self.a.patch_b(j_go3);
    self.a.patch_b(j_go4);
    self.a.patch_b(j_go5);
    try self.a.ldr_u32(.x0, .x12, jc.cp_off_alt);
    try self.a.ldr_u64(.x8, r_ctx, jc.off_p2o);
    try self.a.ldr_reg32_lsl2(.x0, .x8, .x0);
    try self.a.add_rr64(.x0, .x0, r_cbase);
    try self.a.br(.x0);
}

fn emit_shared_guard_fail(self: anytype) Err!void {
    assert(self.exit_action_done_pos > 0);
    assert(self.exit_epilogue_pos > 0);
    assert(self.shared_next_bitset_pos > 0);
    // Input: w1 = abs_pc. Assumes TOS already flushed to r_sp.
    self.shared_guard_fail_pos = self.a.pos();
    try self.a.ldr_u32(.x0, r_ctx, jc.off_cp);
    try self.emit_cb_far(false, false, .x0, self.exit_action_done_pos);
    try self.a.str_u32(.x1, r_ctx, jc.off_oval);

    try self.a.ldr_u32(.x2, r_ctx, jc.off_bp);
    const js1 = try self.a.cbnz_placeholder(false, .x2);
    try self.a.sub_ri32(.x0, .x0, 1);
    try self.a.mov_ri32(.x9, @intCast(jc.cp_size));
    try self.a.mul64(.x12, .x0, .x9);
    try self.a.ldr_u64(.x2, r_ctx, jc.off_vm);
    try self.emit_alu_imm(.add64, .x2, .x2, jc.vm_off_cps);
    try self.a.add_rr64(.x12, .x12, .x2);
    try self.a.ldrh_u(.x2, .x12, jc.cp_off_ep);
    try self.a.ldr_u32(.x3, r_ctx, jc.off_ep);
    try self.a.cmp_rr32(.x2, .x3);
    const js2 = try self.a.b_cond_placeholder(.ne);
    try self.a.ldrh_u(.x2, .x12, jc.cp_off_tp);
    try self.a.ldr_u32(.x3, r_ctx, jc.off_tp);
    try self.a.cmp_rr32(.x2, .x3);
    const js3 = try self.a.b_cond_placeholder(.ne);
    const vjs = try emit_bt_validate_cp(self);

    try self.a.ldr_u32(.x2, r_ctx, jc.off_nasg);
    try self.a.ldr_u32(.x3, .x12, jc.cp_off_trail);
    try self.a.cmp_rr32(.x2, .x3);
    const j_no_unw = try self.a.b_cond_placeholder(.ls);
    try self.a.ldr_u32(.x4, r_ctx, jc.off_stride);
    const js8 = try self.a.cbz_placeholder(false, .x4);
    try emit_bt_unwind_trail(self);

    self.a.patch_cond(j_no_unw);
    try self.a.ldrh_u(.x2, .x12, jc.cp_off_sp);
    try self.a.add_rr64_sh(r_sp, r_sbase, .x2, .lsl, 2);
    try self.a.ldrh_u(.x2, .x12, jc.cp_off_lp);
    try self.a.str_u32(.x2, r_ctx, jc.off_lp);
    try self.emit_step_budget_check();
    try emit_bt_dispatch_kind(self);

    for ([_]u32{ js1, js2, js3, vjs[0], vjs[1], vjs[2], vjs[3], js8 }) |jp| {
        self.a.patch_cond(jp);
    }
    try self.a.str_u64(r_sp, r_ctx, jc.off_sp);
    try self.a.mov_rr64(.x0, r_ctx);
    try self.a.ldr_u32(.x1, r_ctx, jc.off_oval);
    try self.a.call_abs(@intFromPtr(&rt.jit_backtrack));
    try self.emit_load_pinned();
    try self.emit_cb_far(false, true, .x0, self.exit_epilogue_pos);
    try self.a.br(.x0);
}
