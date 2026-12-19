//! Native ARM64 (AArch64) JIT compiler for `general_ir` bytecode (macOS Apple Silicon & Linux).
//! Shares `jit_rt.zig` (`JitCtx`, `CodeBuf`, `exec_run`, Tier A/B C-ABI helpers) with `jit_x64`.
//! Exploits ARM64's 10 callee-saved registers (`x19..x28`) plus a 2-reg TOS cache (`w14`, `w15`).
const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const a64 = @import("a64_asm.zig");
const arch = @import("jit_arch.zig");
const general_ir = @import("general_ir.zig");
const jc = @import("jit_common.zig");
const mac_a64 = @import("jit_mac_a64.zig");
const packed_row = @import("packed_row.zig");
const lt = @import("jit_lower_tos.zig");
const rt = @import("jit_rt.zig");
const value = @import("value.zig");
const lc = @import("jit_lower_cold.zig");
const lo = @import("jit_lower_ops.zig");
const lcl = @import("jit_lower_call.zig");
const lf = @import("jit_lower_fused_br.zig");
const lpk = @import("jit_lower_fused_packed.zig");
const ld = @import("jit_lower_dom.zig");
const lm = @import("jit_lower_member.zig");
const le = @import("jit_lower_ev.zig");
const la = @import("jit_lower_assign.zig");
const lch = @import("jit_lower_choice.zig");
const llp = @import("jit_lower_loop.zig");

const PackedSchema = packed_row.PackedSchema;
const Inst = general_ir.Inst;
const CompiledModel = general_ir.CompiledModel;
const PackedCode = general_ir.PackedCode;

pub const supported: bool = builtin.target.cpu.arch == .aarch64 and
    (builtin.target.os.tag == .macos or builtin.target.os.tag == .linux);
pub const exec_run = rt.exec_run;
const invalid_u16: u16 = general_ir.invalid_u16;

comptime {
    if (supported) assert(jc.layout_ok);
}

// Pinned callee-saved registers:
const r_ctx: a64.Reg = mac_a64.R.ctx;
const r_cur: a64.Reg = mac_a64.R.cur;
const r_sp: a64.Reg = mac_a64.R.sp;
const r_loc: a64.Reg = mac_a64.R.loc;
const r_gleaf: a64.Reg = mac_a64.R.gleaf;
const r_pent: a64.Reg = mac_a64.R.pent;
const r_pids: a64.Reg = .x25;
const r_nxtp: a64.Reg = .x26;
const r_sbase: a64.Reg = .x27;
const r_cbase: a64.Reg = .x28;
// TOS cache register (the second one is `mac_a64.R.tos[1]`):
const r_tos0: a64.Reg = mac_a64.R.tos[0];

pub const NativeJit = jc.NativeJit(
    supported,
    lc.CompileUnit(JitCompiler).run,
    jc.free_a64_exec_mem,
);

const JumpPatch = arch.JumpPatch;
const ColdStub = arch.ColdStub;

const AluImmOp = enum { add32, sub32, add64 };

const JitCompiler = struct {
    gpa: std.mem.Allocator,
    model: *const CompiledModel,
    pool: *const value.ValuePool,
    pcode: ?*const PackedCode,
    schema: ?*const PackedSchema,
    code: []const Inst,
    a: a64.Asm,
    pc_to_off: []u32,
    unit_base: u32 = 0,
    unit_len: u32 = 0,
    cur_ev: u16 = invalid_u16,
    cur_ev_child: u16 = invalid_u16,
    cur_ev_nodes: [4]u16 = @splat(invalid_u16),
    rel_offs: std.ArrayList(u32) = .empty,
    jumps: std.ArrayList(JumpPatch) = .empty,
    colds: std.ArrayList(ColdStub) = .empty,
    is_target: std.ArrayList(bool) = .empty,
    block_hw: std.ArrayList(u16) = .empty,
    tos_depth: u8 = 0,
    exit_epilogue_pos: u32 = 0,
    exit_action_done_pos: u32 = 0,
    exit_fallback_pos: u32 = 0,
    shared_guard_fail_pos: u32 = 0,
    shared_ensure_nxt_pos: u32 = 0,
    shared_resolve_scratch_pos: u32 = 0,
    shared_next_bitset_pos: u32 = 0,

    pub fn deinit(self: *JitCompiler) void {
        assert(self.code.len == self.pc_to_off.len);
        assert(self.tos_depth <= 2);
        self.a.deinit();
        self.rel_offs.deinit(self.gpa);
        self.jumps.deinit(self.gpa);
        self.colds.deinit(self.gpa);
        self.is_target.deinit(self.gpa);
        self.block_hw.deinit(self.gpa);
    }

    // ---------------------------------------------------------------- shared lowering hooks
    // TOS/cold plumbing and slot loaders live in `jit_lower_tos`; they resolve at comptime here.

    pub const mac = mac_a64;
    pub const R = mac_a64.R;
    pub const Miss = arch.Miss;
    pub const arch_supported = supported;
    pub const finalize_exec = jc.alloc_exec_mem;
    pub const flush_tos = lt.flush_tos;
    pub const flush_to_max = lt.flush_to_max;
    pub const tos_push_imm = lt.tos_push_imm;
    pub const tos_push_reg = lt.tos_push_reg;
    pub const tos_load_1 = lt.tos_load_1;
    pub const tos_load_at = lt.tos_load_at;
    pub const tos_load_2 = lt.tos_load_2;
    pub const tos_replace_1 = lt.tos_replace_1;
    pub const tos_replace_1_imm = lt.tos_replace_1_imm;
    pub const tos_replace_2_with_1 = lt.tos_replace_2_with_1;
    pub const tos_pop_1_commit = lt.tos_pop_1_commit;
    pub const tos_pop_2_commit = lt.tos_pop_2_commit;
    pub const emit_stack_push_w0 = lt.emit_stack_push_w0;
    pub const emit_load_cur_tos_slot = lt.emit_load_cur_tos_slot;
    pub const push_cold = lt.push_cold;
    pub const cold = lt.cold;
    pub const push_cold_at = lt.push_cold_at;
    pub const patch_load_colds = lt.patch_load_colds;
    pub const push_load_colds = lt.push_load_colds;
    pub const emit_leaf_resolve_w0 = lt.emit_leaf_resolve_w0;
    pub const emit_load_w0_slot = lt.emit_load_w0_slot;
    pub const emit_load_w0_indexed = lt.emit_load_w0_indexed;
    pub const emit_scale_reg = lt.emit_scale_reg;
    pub const emit_add_regs = lt.emit_add_regs;
    pub const emit_jump_if_w0_none = lt.emit_jump_if_w0_none;
    pub const emit_bit_test_slot = lt.emit_bit_test_slot;
    pub const emit_ensure_nxt_copied = lt.emit_ensure_nxt_copied;
    pub const emit_jump_to_rel = lt.emit_jump_to_rel;
    pub const emit_cond_jump_to_rel = lt.emit_cond_jump_to_rel;
    // Cross-ISA op, call and fusion lowering (`jit_lower_{ops,call,fused_br,fused_packed}`).
    pub const compile_unit = lo.compile_unit;
    pub const emit_stack_op = lo.emit_stack_op;
    pub const emit_arith_op = lo.emit_arith_op;
    pub const emit_eq_op = lo.emit_eq_op;
    pub const emit_bool_ctrl_op = lo.emit_bool_ctrl_op;
    pub const emit_inst_rest = lo.emit_inst_rest;
    pub const emit_tier_a_inst_stack = lcl.emit_tier_a_inst_stack;
    pub const emit_tier_a_load_var_inline = lcl.emit_tier_a_load_var_inline;
    pub const emit_tier_a_eval_enabled = lcl.emit_tier_a_eval_enabled;
    pub const emit_tier_a_arith_direct = lcl.emit_tier_a_arith_direct;
    pub const emit_tier_b_direct = lcl.emit_tier_b_direct;
    pub const emit_call_def = lcl.emit_call_def;
    pub const emit_load_or_call_thunk = lcl.emit_load_or_call_thunk;
    pub const emit_ret_thunk = lcl.emit_ret_thunk;
    pub const emit_fused_add_const = lf.emit_fused_add_const;
    pub const emit_fused_not_br = lf.emit_fused_not_br;
    pub const emit_fused_cmp_const_br = lf.emit_fused_cmp_const_br;
    pub const emit_fused_cmp_br = lf.emit_fused_cmp_br;
    pub const try_emit_fused_eq_const_br = lf.try_emit_fused_eq_const_br;
    pub const emit_fused_eq_br = lf.emit_fused_eq_br;
    pub const try_emit_fused_pair_in_set = lf.try_emit_fused_pair_in_set;
    pub const try_emit_fused_packed = lpk.try_emit_fused_packed;
    pub const emit_dom_idx = ld.emit_dom_idx;
    pub const emit_load_base_reg = ld.emit_load_base_reg;
    pub const emit_eq_cur_bitset_const = ld.emit_eq_cur_bitset_const;
    pub const emit_in_cur_bitset = ld.emit_in_cur_bitset;
    pub const emit_inline_rec_field_w0 = ld.emit_inline_rec_field_w0;
    pub const emit_inline_apply1_w0_w1 = ld.emit_inline_apply1_w0_w1;
    pub const emit_check_packed_type = ld.emit_check_packed_type;
    pub const emit_check_packed_type_idx1 = ld.emit_check_packed_type_idx1;
    pub const emit_membership = lm.emit_membership;
    pub const emit_check_in_set = lm.emit_check_in_set;
    pub const emit_check_set = lm.emit_check_set;
    pub const emit_except_var_op = le.emit_except_var_op;
    pub const emit_unchanged_var = la.emit_unchanged_var;
    pub const emit_unchanged_mask = la.emit_unchanged_mask;
    pub const emit_assign_set_add = la.emit_assign_set_add;
    pub const emit_assign_nxt_rec = la.emit_assign_nxt_rec;
    pub const emit_assign_nxt = la.emit_assign_nxt;
    pub const emit_emit_action = la.emit_emit_action;
    pub const emit_choice_disj = lch.emit_choice_disj;
    pub const emit_choice_iter_init = lch.emit_choice_iter_init;
    pub const emit_choice_iter_bitset = lch.emit_choice_iter_bitset;
    pub const emit_loop_op = llp.emit_loop_op;
    pub const emit_resolve_entry = emit_resolve_entry_x8_ids_x9;
    pub const emit_copy_slots = emit_copy_slots_u32;
    pub const reg_w0: a64.Reg = .x0;
    pub const reg_w1: a64.Reg = .x1;
    pub const reg_w2: a64.Reg = .x2;
    pub const reg_w3: a64.Reg = .x3;
    pub const native_bitset_nxt_upd = false;
    pub const native_pair_loop = false;

    /// The pinned callee-saved pointer for `which`; `tmp` is unused (no load needed on a64).
    pub fn pin_reg(
        _: *JitCompiler,
        comptime which: arch.Pin,
        _: a64.Reg,
    ) error{OutOfMemory}!a64.Reg {
        return switch (which) {
            .pids => r_pids,
            .nxtp => r_nxtp,
            .sbase => r_sbase,
            .cbase => r_cbase,
        };
    }

    /// Reloads the perm-entry/ids pair after a helper call may have refreshed them.
    pub fn emit_reload_perm(self: *JitCompiler) error{OutOfMemory}!void {
        assert(jc.off_pids == jc.off_pent + 8);
        assert(self.a.pos() > 0);
        try self.a.ldp_off(r_pent, r_pids, r_ctx, jc.off_pent);
    }

    // ---------------------------------------------------------------- encoding helpers

    fn emit_b_cond_far(self: *JitCompiler, cc: a64.Cc, target: u32) error{OutOfMemory}!void {
        assert((target & 3) == 0);
        assert(self.code.len > 0);
        const diff = @as(i64, target) - @as(i64, self.a.pos());
        if (diff > -(1 << 19) and diff < (1 << 19)) {
            try self.a.b_cond_to(cc, target);
            return;
        }
        const skip = try self.a.b_cond_placeholder(cc.invert());
        try self.a.b_to(target);
        self.a.patch_cond(skip);
        assert(self.a.pos() > skip);
    }

    /// `dst = src op imm` for an arbitrary 32-bit immediate (materialised in x17 when > 4095).
    fn emit_alu_imm(
        self: *JitCompiler,
        comptime op: AluImmOp,
        dst: a64.Reg,
        src: a64.Reg,
        imm: u32,
    ) error{OutOfMemory}!void {
        assert(dst != .sp_zr);
        assert(src != .sp_zr);
        if (imm == 0) {
            if (dst == src) return;
            return if (op == .add64) self.a.mov_rr64(dst, src) else self.a.mov_rr32(dst, src);
        }
        if (imm <= 4095) {
            try switch (op) {
                .add32 => self.a.add_ri32(dst, src, imm),
                .sub32 => self.a.sub_ri32(dst, src, imm),
                .add64 => self.a.add_ri64(dst, src, imm),
            };
        } else {
            try self.a.mov_ri32(.x17, imm);
            try switch (op) {
                .add32 => self.a.add_rr32(dst, src, .x17),
                .sub32 => self.a.sub_rr32(dst, src, .x17),
                .add64 => self.a.add_rr64(dst, src, .x17),
            };
        }
        assert(self.a.pos() > 0);
    }

    /// `cbz`/`cbnz` to `target`, via an inverted skip + `b` when out of conditional range.
    fn emit_cb_far(
        self: *JitCompiler,
        comptime nonzero: bool,
        is64: bool,
        reg: a64.Reg,
        target: u32,
    ) error{OutOfMemory}!void {
        assert((target & 3) == 0);
        assert(reg != .sp_zr);
        const diff = @as(i64, target) - @as(i64, self.a.pos());
        if (diff > -(1 << 19) and diff < (1 << 19)) {
            if (nonzero) return self.a.cbnz_to(is64, reg, target);
            return self.a.cbz_to(is64, reg, target);
        }
        const skip = if (nonzero)
            try self.a.cbz_placeholder(is64, reg)
        else
            try self.a.cbnz_placeholder(is64, reg);
        try self.a.b_to(target);
        self.a.patch_cond(skip);
        assert(self.a.pos() > skip);
    }

    fn emit_load_ev_meta_x7(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.code.len > 0);
        assert(self.a.pos() > 0);
        assert((jc.vm_ev_meta_base & 7) == 0);
        try self.a.ldr_u64(.x7, r_ctx, jc.off_vm);
        try self.emit_alu_imm(.add64, .x7, .x7, jc.vm_ev_meta_base);
    }

    fn emit_copy_slots_dyn_x17_x16_x11(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.a.pos() > 0);
        assert(self.code.len > 0);
        // Input: x17 = dst, x16 = src, w11 = cnt. Clobbers x9, x10, x11, x16, x17.
        try self.a.cmp_ri32(.x11, 4);
        const j_lt4 = try self.a.b_cond_placeholder(.cc);
        const lp4 = self.a.pos();
        try self.a.ldp_post(.x9, .x10, .x16, 16);
        try self.a.stp_post(.x9, .x10, .x17, 16);
        try self.a.sub_ri32(.x11, .x11, 4);
        try self.a.cmp_ri32(.x11, 4);
        try self.a.b_cond_to(.cs, lp4);
        self.a.patch_cond(j_lt4);
        try self.a.cmp_ri32(.x11, 2);
        const j_lt2 = try self.a.b_cond_placeholder(.cc);
        try self.a.ldr_u64(.x9, .x16, 0);
        try self.a.str_u64(.x9, .x17, 0);
        try self.a.add_ri64(.x16, .x16, 8);
        try self.a.add_ri64(.x17, .x17, 8);
        try self.a.sub_ri32(.x11, .x11, 2);
        self.a.patch_cond(j_lt2);
        const j_done = try self.a.cbz_placeholder(false, .x11);
        try self.a.ldr_u32(.x9, .x16, 0);
        try self.a.str_u32(.x9, .x17, 0);
        self.a.patch_cond(j_done);
    }

    fn emit_copy_slots_u32(
        self: *JitCompiler,
        dst_reg: a64.Reg,
        src_reg: a64.Reg,
        cnt: u32,
    ) error{OutOfMemory}!void {
        assert(dst_reg != .x9);
        assert(dst_reg != .x10);
        assert(dst_reg != .x11);
        assert(src_reg != .x9);
        assert(src_reg != .x10);
        assert(src_reg != .x11);
        assert(dst_reg != .x16);
        assert(dst_reg != .x17);
        assert(src_reg != .x16);
        assert(src_reg != .x17);
        assert(cnt <= packed_row.max_flat_slots);
        if (cnt == 0) return;
        if (cnt > 32) {
            try self.a.mov_rr64(.x17, dst_reg);
            try self.a.mov_rr64(.x16, src_reg);
            try self.a.mov_ri32(.x11, cnt);
            return self.emit_copy_slots_dyn_x17_x16_x11();
        }
        var off: i32 = 0;
        var rem: u32 = cnt;
        while (rem >= 4) : ({
            rem -= 4;
            off += 16;
        }) {
            try self.a.ldp_off(.x9, .x10, src_reg, off);
            try self.a.stp_off(.x9, .x10, dst_reg, off);
        }
        if (rem >= 2) {
            try self.a.ldr_u64(.x9, src_reg, off);
            try self.a.str_u64(.x9, dst_reg, off);
            rem -= 2;
            off += 8;
        }
        if (rem == 1) {
            try self.a.ldr_u32(.x9, src_reg, off);
            try self.a.str_u32(.x9, dst_reg, off);
        }
    }

    pub fn emit_load_pinned(self: *JitCompiler) error{OutOfMemory}!void {
        assert(jc.off_cur == 0);
        assert(jc.off_sp == 8);
        assert(jc.off_loc == 16);
        assert(jc.off_gleaf == 24);
        assert(jc.off_pent == 32);
        assert(jc.off_pids == 40);
        try self.a.ldp_off(r_cur, r_sp, r_ctx, jc.off_cur);
        try self.a.ldp_off(r_loc, r_gleaf, r_ctx, jc.off_loc);
        try self.a.ldp_off(r_pent, r_pids, r_ctx, jc.off_pent);
    }

    pub fn emit_shared_stubs(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.a.pos() == 0);
        assert(self.code.len > 0);
        // Trampoline at offset 0: fn(ctx: *JitCtx [x0], target_addr: usize [x1]) callconv(.c) void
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
        try self.a.mov_ri32(.x0, rt.out_action_done);
        try self.a.str_u32(.x0, r_ctx, jc.off_otag);
        try self.a.b_to(self.exit_epilogue_pos);

        // Shared exit_fallback:
        self.exit_fallback_pos = self.a.pos();
        try self.a.mov_ri32(.x0, rt.out_fallback);
        try self.a.str_u32(.x0, r_ctx, jc.off_otag);
        try self.a.b_to(self.exit_epilogue_pos);

        try self.emit_shared_ensure_nxt();
        try self.emit_shared_resolve_scratch();
        try self.emit_shared_next_bitset();
        try self.emit_shared_guard_fail();
        assert(self.shared_guard_fail_pos > self.shared_next_bitset_pos);
    }

    fn emit_shared_ensure_nxt(self: *JitCompiler) error{OutOfMemory}!void {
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

    fn emit_shared_resolve_scratch(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.a.pos() > 0);
        assert(self.code.len > 0);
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

    /// shared_next_bitset(w0 = desc_idx, w1 = start_bit) -> w0 = next_bit or -1, w2 = elem.
    /// Clobbers x0..x3, x8..x11. Preserves x4..x7, x12..x15, x19..x28.
    fn emit_shared_next_bitset(self: *JitCompiler) error{OutOfMemory}!void {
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

        try self.a.ldr_reg32_lsl2(.x0, .x10, .x11);
        const j_nm1 = try self.a.cbz_placeholder(true, .x9);
        try self.a.ldr_reg32_lsl2(.x2, .x9, .x11);
        try self.a.and_rr32(.x0, .x0, .x2);
        self.a.patch_cond(j_nm1);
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
        try self.a.ldr_reg32_lsl2(.x0, .x10, .x11);
        const j_nm2 = try self.a.cbz_placeholder(true, .x9);
        try self.a.ldr_reg32_lsl2(.x2, .x9, .x11);
        try self.a.and_rr32(.x0, .x0, .x2);
        self.a.patch_cond(j_nm2);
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

    fn emit_bt_unwind_trail(self: *JitCompiler) error{OutOfMemory}!void {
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
    }

    fn emit_bt_validate_cp(self: *JitCompiler) error{OutOfMemory}![4]u32 {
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

    fn emit_bt_dispatch_bitset(self: *JitCompiler) error{OutOfMemory}!u32 {
        assert(self.shared_next_bitset_pos > 0);
        assert(self.a.pos() > 0);
        assert(self.code.len > 0);
        try self.a.ldr_u32(.x0, .x12, jc.cp_off_set_c);
        try self.a.ldr_u32(.x1, .x12, jc.cp_off_idx);
        try self.a.ldr_u64(.x8, r_ctx, jc.off_bs_descs);
        try self.a.add_rr64_sh(.x8, .x8, .x0, .lsl, 5);
        try self.a.ldr_u64(.x8, .x8, jc.bs_off_elems);
        try self.a.ldr_reg32_lsl2(.x2, .x8, .x1);
        try self.a.ldrh_u(.x4, .x12, jc.cp_off_slot);
        try self.a.ldr_u64(.x5, r_ctx, jc.off_all_loc);
        try self.a.str_reg32_lsl2(.x2, .x5, .x4);
        try self.a.add_ri32(.x1, .x1, 1);
        try self.a.bl_to(self.shared_next_bitset_pos);
        try self.a.cmp_ri32(.x0, 0);
        const j_bs_pop = try self.a.b_cond_placeholder(.mi);
        try self.a.str_u32(.x0, .x12, jc.cp_off_idx);
        const j_go5 = try self.a.b_placeholder();
        self.a.patch_cond(j_bs_pop);
        try self.a.ldr_u32(.x3, r_ctx, jc.off_cp);
        try self.a.sub_ri32(.x3, .x3, 1);
        try self.a.str_u32(.x3, r_ctx, jc.off_cp);
        return j_go5;
    }

    fn emit_bt_dispatch_kind(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.a.pos() > 0);
        assert(self.shared_next_bitset_pos > 0);
        assert(self.shared_resolve_scratch_pos > 0);
        try self.a.ldrb_u(.x2, .x12, jc.cp_off_kind);
        const j_not_disj = try self.a.cbnz_placeholder(false, .x2);
        try self.a.ldr_u32(.x3, r_ctx, jc.off_cp);
        try self.a.sub_ri32(.x3, .x3, 1);
        try self.a.str_u32(.x3, r_ctx, jc.off_cp);
        const j_go1 = try self.a.b_placeholder();

        self.a.patch_cond(j_not_disj);
        try self.a.cmp_ri32(.x2, 1);
        const j_intv = try self.a.b_cond_placeholder(.ne);
        try self.a.ldr_u32(.x0, .x12, jc.cp_off_set_c);
        try self.emit_resolve_entry_x8_ids_x9();
        try self.a.ldr_u32(.x0, .x8, jc.entry_off_a);
        try self.a.ldr_u32(.x3, .x12, jc.cp_off_idx);
        try self.a.add_rr32(.x0, .x0, .x3);
        try self.a.ldr_reg32_lsl2(.x0, .x9, .x0);
        try self.a.ldrh_u(.x4, .x12, jc.cp_off_slot);
        try self.a.ldr_u64(.x5, r_ctx, jc.off_all_loc);
        try self.a.str_reg32_lsl2(.x0, .x5, .x4);
        try self.a.add_ri32(.x3, .x3, 1);
        try self.a.str_u32(.x3, .x12, jc.cp_off_idx);
        try self.a.ldr_u32(.x4, .x12, jc.cp_off_len);
        try self.a.cmp_rr32(.x3, .x4);
        const j_keep1 = try self.a.b_cond_placeholder(.cc);
        try self.a.ldr_u32(.x3, r_ctx, jc.off_cp);
        try self.a.sub_ri32(.x3, .x3, 1);
        try self.a.str_u32(.x3, r_ctx, jc.off_cp);
        const j_go2 = try self.a.b_placeholder();

        self.a.patch_cond(j_intv);
        try self.a.cmp_ri32(.x2, 2);
        const j_bs = try self.a.b_cond_placeholder(.ne);
        try self.a.ldr_u64(.x0, .x12, jc.cp_off_cur_i);
        try self.a.add_ri32(.x3, .x0, jc.small_int_zero);
        try self.a.ldrh_u(.x4, .x12, jc.cp_off_slot);
        try self.a.ldr_u64(.x5, r_ctx, jc.off_all_loc);
        try self.a.str_reg32_lsl2(.x3, .x5, .x4);
        try self.a.ldr_u64(.x3, .x12, jc.cp_off_hi_i);
        try self.a.cmp_rr64(.x0, .x3);
        const j_pop2 = try self.a.b_cond_placeholder(.ge);
        try self.a.add_ri64(.x0, .x0, 1);
        try self.a.str_u64(.x0, .x12, jc.cp_off_cur_i);
        const j_go3 = try self.a.b_placeholder();
        self.a.patch_cond(j_pop2);
        try self.a.ldr_u32(.x3, r_ctx, jc.off_cp);
        try self.a.sub_ri32(.x3, .x3, 1);
        try self.a.str_u32(.x3, r_ctx, jc.off_cp);
        const j_go4 = try self.a.b_placeholder();

        self.a.patch_cond(j_bs);
        const j_go5 = try self.emit_bt_dispatch_bitset();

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

    fn emit_shared_guard_fail(self: *JitCompiler) error{OutOfMemory}!void {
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
        const vjs = try self.emit_bt_validate_cp();

        try self.a.ldr_u32(.x2, r_ctx, jc.off_nasg);
        try self.a.ldr_u32(.x3, .x12, jc.cp_off_trail);
        try self.a.cmp_rr32(.x2, .x3);
        const j_no_unw = try self.a.b_cond_placeholder(.ls);
        try self.a.ldr_u32(.x4, r_ctx, jc.off_stride);
        const js8 = try self.a.cbz_placeholder(false, .x4);
        try self.emit_bt_unwind_trail();

        self.a.patch_cond(j_no_unw);
        try self.a.ldrh_u(.x2, .x12, jc.cp_off_sp);
        try self.a.add_rr64_sh(r_sp, r_sbase, .x2, .lsl, 2);
        try self.a.ldrh_u(.x2, .x12, jc.cp_off_lp);
        try self.a.str_u32(.x2, r_ctx, jc.off_lp);
        try self.emit_step_budget_check();
        try self.emit_bt_dispatch_kind();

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

    // ---------------------------------------------------------------- 2-reg TOS cache (w14, w15)

    // ---------------------------------------------------------------- unit compilation

    // ---------------------------------------------------------------- peephole fusion (P1-P10)

    pub fn emit_step_budget_check(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.exit_fallback_pos > 0);
        assert(self.code.len > 0);
        try self.a.ldr_u64(.x9, r_ctx, jc.off_steps);
        try self.a.subs_ri64(.x9, .x9, 1);
        try self.a.str_u64(.x9, r_ctx, jc.off_steps);
        try self.emit_b_cond_far(.le, self.exit_fallback_pos);
    }

    /// Resolves ValueId in w0 to x8 = &entry, x9 = ids. Clobbers w0 (on scratch), x8, x9, x10.
    fn emit_resolve_entry_x8_ids_x9(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.shared_resolve_scratch_pos > 0);
        assert(self.code.len > 0);
        const j_scr = try self.a.tbnz_placeholder(.x0, 31);
        try self.a.add_rr64_sh(.x10, .x0, .x0, .lsl, 1);
        try self.a.add_rr64_sh(.x8, r_pent, .x10, .lsl, 3);
        try self.a.mov_rr64(.x9, r_pids);
        const j_done = try self.a.b_placeholder();
        self.a.patch_tb(j_scr);
        try self.a.bl_to(self.shared_resolve_scratch_pos);
        self.a.patch_b(j_done);
    }

    // ---------------------------------------------------------------- Tier A/B inline call helpers

    fn emit_check_err(
        self: *JitCompiler,
        comptime is_u32: bool,
        abs_pc: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len);
        assert(self.exit_epilogue_pos > 0);
        const j_ok = if (is_u32)
            try self.a.cbz_placeholder(false, .x0)
        else blk: {
            try self.a.lsr_ri64(.x9, .x0, 32);
            break :blk try self.a.cbz_placeholder(true, .x9);
        };
        try self.a.mov_ri32(.x9, abs_pc);
        try self.a.str_u32(.x9, r_ctx, jc.off_oval);
        try self.a.b_to(self.exit_epilogue_pos);
        self.a.patch_cond(j_ok);
        if (is_u32) try self.a.ldr_u64(r_sp, r_ctx, jc.off_sp);
        try self.a.ldp_off(r_pent, r_pids, r_ctx, jc.off_pent);
    }

    pub fn emit_check_u64_err(self: *JitCompiler, abs_pc: u32) error{OutOfMemory}!void {
        return self.emit_check_err(false, abs_pc);
    }

    pub fn emit_check_u32_err(self: *JitCompiler, abs_pc: u32) error{OutOfMemory}!void {
        return self.emit_check_err(true, abs_pc);
    }

    // ---------------------------------------------------------------- ISA-specific cold stubs

    /// Cold kinds whose entry/exit sequence is a64-specific; the rest live in `jit_lower_cold`.
    pub fn emit_one_cold_arch(self: *JitCompiler, cs: ColdStub) error{OutOfMemory}!void {
        assert(cs.abs_pc < self.code.len);
        assert(self.exit_epilogue_pos > 0);
        assert(cs.tos_in <= 2);
        assert(cs.tos_out <= 2);
        switch (cs.kind) {
            .eval_failed => {
                try self.a.mov_ri32(.x9, rt.out_eval_failed);
                try self.a.str_u32(.x9, r_ctx, jc.off_otag);
                try self.a.mov_ri32(.x9, cs.abs_pc);
                try self.a.str_u32(.x9, r_ctx, jc.off_oval);
                try self.a.b_to(self.exit_epilogue_pos);
            },
            .guard_fail => {
                try self.a.mov_ri32(.x1, cs.abs_pc);
                try self.a.b_to(self.shared_guard_fail_pos);
            },
            .err_ret => {
                try self.a.mov_ri32(.x9, cs.abs_pc);
                try self.a.str_u32(.x9, r_ctx, jc.off_oval);
                try self.a.b_to(self.exit_epilogue_pos);
            },
            .leaf => {
                try lt.emit_flush_tos_exact(self, cs.tos_in);
                try self.a.mov_rr32(.x1, .x0);
                try self.a.mov_rr64(.x0, r_ctx);
                try self.a.call_abs(@intFromPtr(&rt.jit_val_of_leaf));
                try self.a.mov_rr32(.x0, .x0);
                try lt.emit_reload_tos_exact(self, cs.tos_out);
                try self.a.b_to(cs.resume_pos);
            },
            .tier_a_intern_ev,
            .tier_a_intern_ev_rec,
            .tier_a_intern_assign,
            .tier_a_intern_assign_rec,
            => try self.emit_one_cold_intern(cs),
            else => unreachable,
        }
    }

    fn emit_one_cold_intern(self: *JitCompiler, cs: ColdStub) error{OutOfMemory}!void {
        assert(cs.abs_pc < self.code.len);
        assert(cs.resume_pos > 0);
        assert(cs.tos_in <= 1);
        const is_rec = cs.kind == .tier_a_intern_ev_rec or cs.kind == .tier_a_intern_assign_rec;
        if (!is_rec and cs.tos_in == 1) {
            try self.a.mov_rr32(.x1, r_tos0);
        } else {
            const stk_off: i32 = if (is_rec) @bitCast(@as(u32, @truncate(cs.aux))) else -4;
            try self.a.ldr_u32(.x1, r_sp, stk_off);
        }
        if (cs.kind == .tier_a_intern_ev or cs.kind == .tier_a_intern_ev_rec) {
            try self.emit_load_ev_meta_x7();
            try self.a.ldrh_u(.x2, .x7, jc.ev_rel_var);
        } else {
            const vi: u32 = if (cs.kind == .tier_a_intern_assign_rec) cs.aux2 else @intCast(cs.aux);
            try self.a.mov_ri32(.x2, vi);
        }
        try self.a.mov_rr64(.x0, r_ctx);
        try self.a.call_abs(@intFromPtr(&rt.jit_intern_leaf));
        try self.emit_check_u64_err(cs.abs_pc);
        try self.a.ldr_u64(r_gleaf, r_ctx, jc.off_gleaf);
        try self.a.mov_rr32(.x1, .x0);
        if (cs.kind == .tier_a_intern_ev_rec) {
            try self.emit_load_ev_meta_x7();
            try self.a.ldrh_u(.x2, .x7, jc.ev_rel_slots + @as(i32, @intCast(cs.aux2)) * 2);
            try self.a.ldr_u64(.x8, r_ctx, jc.off_ev_dst);
            try self.a.add_rr64_sh(.x8, .x8, .x2, .lsl, 2);
        } else if (cs.kind == .tier_a_intern_assign_rec) {
            try self.emit_alu_imm(.add64, .x8, r_nxtp, cs.aux3);
        }
        try self.a.b_to(cs.resume_pos);
    }
};

comptime {
    arch.conform(JitCompiler);
}

test "a64 lowering paths type-check on every host" {
    var emit = &lc.Emitter(JitCompiler).run;
    _ = &emit;
    try std.testing.expect(@intFromPtr(emit) != 0);
}
