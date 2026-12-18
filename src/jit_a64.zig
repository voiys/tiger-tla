//! Native ARM64 (AArch64) JIT compiler for `general_ir` bytecode (macOS Apple Silicon & Linux).
//! Shares `jit_rt.zig` (`JitCtx`, `CodeBuf`, `exec_run`, Tier A/B C-ABI helpers) with `jit_x64`.
//! Exploits ARM64's 10 callee-saved registers (`x19..x28`) plus a 2-reg TOS cache (`w14`, `w15`).
const std = @import("std");
const builtin = @import("builtin");
const assert = std.debug.assert;
const value = @import("value.zig");
const packed_row = @import("packed_row.zig");
const general_ir = @import("general_ir.zig");
const a64 = @import("a64_asm.zig");
const jc = @import("jit_common.zig");
const rt = @import("jit_rt.zig");
const arch = @import("jit_arch.zig");
const mac_a64 = @import("jit_mac_a64.zig");
const lt = @import("jit_lower_tos.zig");
const lc = @import("jit_lower_cold.zig");
const lo = @import("jit_lower_ops.zig");
const lcl = @import("jit_lower_call.zig");
const lf = @import("jit_lower_fused_br.zig");
const lpk = @import("jit_lower_fused_packed.zig");

const ValueId = value.ValueId;
const PackedSchema = packed_row.PackedSchema;
const Inst = general_ir.Inst;
const CompiledModel = general_ir.CompiledModel;
const PackedCode = general_ir.PackedCode;
const UnitSpan = jc.UnitSpan;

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

pub const NativeJit = jc.NativeJit(supported, compile_units, jc.free_a64_exec_mem);

const JumpPatch = arch.JumpPatch;
const ColdKind = arch.ColdKind;
const ColdStub = arch.ColdStub;

const AluImmOp = enum { add32, sub32, add64 };

const LoopMode = enum(u8) { quant, iter, choose };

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
    pub const emit_resolve_entry = emit_resolve_entry_x8_ids_x9;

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
        assert(jc.off_pids == jc.off_pent + 8 and self.a.pos() > 0);
        try self.a.ldp_off(r_pent, r_pids, r_ctx, jc.off_pent);
    }

    // ---------------------------------------------------------------- encoding helpers

    fn emit_b_cond_far(self: *JitCompiler, cc: a64.Cc, target: u32) error{OutOfMemory}!void {
        assert((target & 3) == 0 and self.code.len > 0);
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
        assert(dst != .sp_zr and src != .sp_zr);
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
        assert((target & 3) == 0 and reg != .sp_zr);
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

    fn emit_cmp_u32(self: *JitCompiler, reg: a64.Reg, imm: u32) error{OutOfMemory}!void {
        assert(reg != .sp_zr and self.code.len > 0);
        if (imm <= 4095) {
            try self.a.cmp_ri32(reg, imm);
        } else {
            try self.a.mov_ri32(.x17, imm);
            try self.a.cmp_rr32(reg, .x17);
        }
        assert(self.a.pos() > 0);
    }

    // ---------------------------------------------------------------- shared stubs

    fn emit_load_ev_meta_x7(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.code.len > 0 and self.a.pos() > 0);
        assert((jc.vm_ev_meta_base & 7) == 0);
        try self.a.ldr_u64(.x7, r_ctx, jc.off_vm);
        try self.emit_alu_imm(.add64, .x7, .x7, jc.vm_ev_meta_base);
    }

    fn emit_copy_slots_dyn_x17_x16_x11(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.a.pos() > 0 and self.code.len > 0);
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
        assert(dst_reg != .x9 and dst_reg != .x10 and dst_reg != .x11);
        assert(src_reg != .x9 and src_reg != .x10 and src_reg != .x11);
        assert(dst_reg != .x16 and dst_reg != .x17 and src_reg != .x16 and src_reg != .x17);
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
        assert(jc.off_cur == 0 and jc.off_sp == 8 and jc.off_loc == 16 and jc.off_gleaf == 24);
        assert(jc.off_pent == 32 and jc.off_pids == 40);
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
        assert(self.shared_resolve_scratch_pos > 0 and self.code.len > 0);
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
        assert(self.a.pos() > 0 and self.code.len > 0);
        assert(jc.off_trail > 0 and jc.off_vstarts > 0);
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
        assert(self.a.pos() > 0 and self.code.len > 0);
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
        assert(self.shared_next_bitset_pos > 0 and self.a.pos() > 0);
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
        assert(self.a.pos() > 0 and self.shared_next_bitset_pos > 0);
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
        assert(self.exit_action_done_pos > 0 and self.exit_epilogue_pos > 0);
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
        assert(self.exit_fallback_pos > 0 and self.code.len > 0);
        try self.a.ldr_u64(.x9, r_ctx, jc.off_steps);
        try self.a.subs_ri64(.x9, .x9, 1);
        try self.a.str_u64(.x9, r_ctx, jc.off_steps);
        try self.emit_b_cond_far(.le, self.exit_fallback_pos);
    }

    /// Resolves ValueId in w0 to x8 = &entry, x9 = ids. Clobbers w0 (on scratch), x8, x9, x10.
    fn emit_resolve_entry_x8_ids_x9(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.shared_resolve_scratch_pos > 0 and self.code.len > 0);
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

    pub fn emit_check_u64_err(self: *JitCompiler, abs_pc: u32) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and self.exit_epilogue_pos > 0);
        try self.a.lsr_ri64(.x9, .x0, 32);
        const j_ok = try self.a.cbz_placeholder(true, .x9);
        try self.a.mov_ri32(.x9, abs_pc);
        try self.a.str_u32(.x9, r_ctx, jc.off_oval);
        try self.a.b_to(self.exit_epilogue_pos);
        self.a.patch_cond(j_ok);
        try self.a.ldp_off(r_pent, r_pids, r_ctx, jc.off_pent);
    }

    pub fn emit_check_u32_err(self: *JitCompiler, abs_pc: u32) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and self.exit_epilogue_pos > 0);
        const j_ok = try self.a.cbz_placeholder(false, .x0);
        try self.a.mov_ri32(.x9, abs_pc);
        try self.a.str_u32(.x9, r_ctx, jc.off_oval);
        try self.a.b_to(self.exit_epilogue_pos);
        self.a.patch_cond(j_ok);
        try self.a.ldr_u64(r_sp, r_ctx, jc.off_sp);
        try self.a.ldp_off(r_pent, r_pids, r_ctx, jc.off_pent);
    }

    // ---------------------------------------------------------------- instruction dispatch

    // ---------------------------------------------------------------- stack & local ops

    // ---------------------------------------------------------------- var & packed loads

    fn emit_key_to_dom_perm(
        self: *JitCompiler,
        sc: *const PackedSchema,
        node_idx: u16,
        key_reg: a64.Reg,
        out_reg: a64.Reg,
        miss_kind: ColdKind,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!bool {
        assert(node_idx < sc.nodes.len and key_reg != out_reg);
        assert(abs_pc < self.code.len and rel < self.unit_len);
        const nd = sc.nodes[node_idx];
        if (nd.len == 0) return false;
        const keys = sc.dom_keys[nd.key_start..][0..nd.len];
        var j_miss: u32 = 0;
        const is_cond = nd.len <= 8;
        if (is_cond) {
            try self.a.mov_ri32(out_reg, 0xFFFF_FFFF);
            for (keys, 0..) |kv, idx| {
                try self.a.mov_ri32(.x10, kv);
                try self.a.cmp_rr32(key_reg, .x10);
                try self.a.mov_ri32(.x11, @intCast(idx));
                try self.a.csel32(out_reg, .x11, out_reg, .eq);
            }
            try self.a.cmn_ri32(out_reg, 1);
            j_miss = try self.a.b_cond_placeholder(.eq);
        } else {
            try self.a.mov_ri64(.x10, @intFromPtr(keys.ptr));
            try self.a.mov_ri32(out_reg, 0);
            const lp = self.a.pos();
            try self.a.ldr_reg32_lsl2(.x11, .x10, out_reg);
            try self.a.cmp_rr32(key_reg, .x11);
            const j_hit = try self.a.b_cond_placeholder(.eq);
            try self.a.add_ri32(out_reg, out_reg, 1);
            try self.emit_cmp_u32(out_reg, nd.len);
            try self.a.b_cond_to(.cc, lp);
            j_miss = try self.a.b_placeholder();
            self.a.patch_cond(j_hit);
        }
        try self.cold(miss_kind, .{ .pos = j_miss, .is_cond = is_cond }, abs_pc, rel, .{
            .aux = @bitCast(self.code[abs_pc]),
        });
        return true;
    }

    fn emit_key_to_dom_idx(
        self: *JitCompiler,
        sc: *const PackedSchema,
        node_idx: u16,
        key_reg: a64.Reg,
        out_reg: a64.Reg,
        miss_kind: ColdKind,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!bool {
        assert(node_idx < sc.nodes.len and key_reg != out_reg);
        assert(abs_pc < self.code.len and rel < self.unit_len);
        const nd = sc.nodes[node_idx];
        switch (nd.dom_kind) {
            .int_range, .tuple_idx => {
                if (nd.int_lo < value.small_int_min) return false;
                if (nd.int_lo + @as(i64, nd.len) - 1 > value.small_int_max) return false;
                const lo_id: u32 = @intCast(@as(i64, jc.small_int_zero) + nd.int_lo);
                try self.emit_alu_imm(.sub32, out_reg, key_reg, lo_id);
                try self.emit_cmp_u32(out_reg, nd.len);
                try self.cold(miss_kind, try self.a.b_cond_placeholder(.cs), abs_pc, rel, .{
                    .aux = @bitCast(self.code[abs_pc]),
                });
                return true;
            },
            .perm_keys => return self.emit_key_to_dom_perm(
                sc,
                node_idx,
                key_reg,
                out_reg,
                miss_kind,
                abs_pc,
                rel,
            ),
            else => return false,
        }
    }

    pub const reg_w0: a64.Reg = .x0;
    pub const reg_w1: a64.Reg = .x1;
    pub const reg_w2: a64.Reg = .x2;
    pub const reg_w3: a64.Reg = .x3;
    pub const native_bitset_nxt_upd = false;
    pub const native_pair_loop = false;

    /// Maps the ValueId in `key` to a domain index in `out`; false when the key is not mappable.
    pub fn emit_dom_idx(
        self: *JitCompiler,
        sc: *const PackedSchema,
        node_idx: u16,
        key: a64.Reg,
        out: a64.Reg,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!bool {
        assert(node_idx < sc.nodes.len and key != out);
        return self.emit_key_to_dom_idx(sc, node_idx, key, out, .tier_a_load_var, abs_pc, rel);
    }

    pub fn emit_eq_cur_bitset_const(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and inst.op == .eq_cur_bitset_const);
        return self.emit_tier_a_load_var_inline(inst, abs_pc);
    }

    pub fn emit_load_base_reg(
        self: *JitCompiler,
        vi: u16,
        is_nxt: bool,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!a64.Reg {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(!is_nxt or self.tos_depth == 0);
        if (!is_nxt) return r_cur;
        try self.a.ldr_u64(.x6, r_ctx, jc.off_nxts);
        const j_have = try self.a.cbnz_placeholder(true, .x6);
        if (self.schema != null) {
            const bit: u64 = @as(u64, 1) << @intCast(vi);
            try self.a.mov_ri64(.x9, bit);
            try self.a.ldr_u64(.x10, r_ctx, jc.off_nmask);
            try self.a.tst_rr64(.x10, .x9);
            const j1 = try self.a.b_cond_placeholder(.eq);
            try self.a.ldr_u32(.x10, r_ctx, jc.off_ncopied);
            const j2 = try self.a.cbz_placeholder(false, .x10);
            try self.a.mov_rr64(.x6, r_nxtp);
            try self.push_load_colds(&.{ .{ .pos = j1 }, .{ .pos = j2 } }, inst, abs_pc, rel, 0);
        } else {
            try self.a.ldr_u64(.x6, r_ctx, jc.off_nxtb);
        }
        self.a.patch_cond(j_have);
        return .x6;
    }

    /// Input: w0 = rec ValueId. Output: w0 = field ValueId. Preserves x6, x7, x12..x28.
    pub fn emit_inline_rec_field_w0(
        self: *JitCompiler,
        fname: u32,
        misses: *[4]Miss,
    ) error{OutOfMemory}!void {
        assert(self.code.len > 0 and self.a.pos() > 0);
        assert(self.shared_resolve_scratch_pos > 0);
        try self.emit_resolve_entry_x8_ids_x9();
        try self.a.ldrb_u(.x2, .x8, jc.entry_off_tag);
        try self.a.cmp_ri32(.x2, jc.tag_record);
        misses[0] = .{ .pos = try self.a.b_cond_placeholder(.ne) };
        try self.a.ldr_u32(.x1, .x8, jc.entry_off_n);
        misses[1] = .{ .pos = try self.a.cbz_placeholder(false, .x1) };
        try self.a.ldr_u32(.x2, .x8, jc.entry_off_a);
        try self.a.add_rr64_sh(.x9, .x9, .x2, .lsl, 2);
        try self.a.mov_ri32(.x4, fname);
        try self.a.cmp_ri32(.x1, 8);
        const j_bs = try self.a.b_cond_placeholder(.hi);
        try self.a.mov_ri32(.x3, 0);
        const lp = self.a.pos();
        try self.a.ldr_reg32_lsl2(.x5, .x9, .x3);
        try self.a.cmp_rr32(.x5, .x4);
        const j_hit1 = try self.a.b_cond_placeholder(.eq);
        try self.a.add_ri32(.x3, .x3, 1);
        try self.a.cmp_rr32(.x3, .x1);
        try self.a.b_cond_to(.cc, lp);
        misses[2] = try mac_a64.jmp(&self.a);

        self.a.patch_cond(j_bs);
        try self.a.mov_ri32(.x2, 0);
        try self.a.mov_rr32(.x5, .x1);
        const blp = self.a.pos();
        try self.a.cmp_rr32(.x2, .x5);
        misses[3] = .{ .pos = try self.a.b_cond_placeholder(.cs) };
        try self.a.add_rr32(.x3, .x2, .x5);
        try self.a.lsr_ri32(.x3, .x3, 1);
        try self.a.ldr_reg32_lsl2(.x0, .x9, .x3);
        try self.a.cmp_rr32(.x0, .x4);
        const j_hit2 = try self.a.b_cond_placeholder(.eq);
        const j_hi = try self.a.b_cond_placeholder(.hi);
        try self.a.add_ri32(.x2, .x3, 1);
        try self.a.b_to(blp);
        self.a.patch_cond(j_hi);
        try self.a.mov_rr32(.x5, .x3);
        try self.a.b_to(blp);

        self.a.patch_cond(j_hit1);
        self.a.patch_cond(j_hit2);
        try self.a.add_rr32(.x3, .x3, .x1);
        try self.a.ldr_reg32_lsl2(.x0, .x9, .x3);
    }

    /// Input: w0 = f, w1 = arg. Output: w0 = result. Preserves x1, x6, x7, x12..x28.
    pub fn emit_inline_apply1_w0_w1(
        self: *JitCompiler,
        misses: *[5]Miss,
    ) error{OutOfMemory}!void {
        assert(self.code.len > 0 and self.a.pos() > 0);
        assert(self.shared_resolve_scratch_pos > 0);
        try self.emit_resolve_entry_x8_ids_x9();
        try self.a.ldrb_u(.x2, .x8, jc.entry_off_tag);
        try self.a.cmp_ri32(.x2, jc.tag_tuple);
        const j_not_tup = try self.a.b_cond_placeholder(.ne);
        try self.a.sub_ri32(.x2, .x1, jc.small_int_zero + 1);
        try self.a.ldr_u32(.x3, .x8, jc.entry_off_n);
        try self.a.cmp_rr32(.x2, .x3);
        misses[0] = .{ .pos = try self.a.b_cond_placeholder(.cs) };
        try self.a.ldr_u32(.x3, .x8, jc.entry_off_a);
        try self.a.add_rr32(.x2, .x2, .x3);
        try self.a.ldr_reg32_lsl2(.x0, .x9, .x2);
        const j_done = try self.a.b_placeholder();

        self.a.patch_cond(j_not_tup);
        try self.a.cmp_ri32(.x2, jc.tag_fcn);
        misses[1] = .{ .pos = try self.a.b_cond_placeholder(.ne) };
        try self.a.ldr_u32(.x3, .x8, jc.entry_off_n);
        try self.a.cmp_ri32(.x3, 16);
        misses[2] = .{ .pos = try self.a.b_cond_placeholder(.hi) };
        misses[3] = .{ .pos = try self.a.cbz_placeholder(false, .x3) };
        try self.a.ldr_u32(.x2, .x8, jc.entry_off_a);
        try self.a.add_rr64_sh(.x9, .x9, .x2, .lsl, 2);
        try self.a.mov_ri32(.x4, 0);
        const lp = self.a.pos();
        try self.a.ldr_reg32_lsl2(.x5, .x9, .x4);
        try self.a.cmp_rr32(.x5, .x1);
        const j_hit = try self.a.b_cond_placeholder(.eq);
        try self.a.add_ri32(.x4, .x4, 1);
        try self.a.cmp_rr32(.x4, .x3);
        try self.a.b_cond_to(.cc, lp);
        misses[4] = try mac_a64.jmp(&self.a);
        self.a.patch_cond(j_hit);
        try self.a.add_rr32(.x4, .x4, .x3);
        try self.a.ldr_reg32_lsl2(.x0, .x9, .x4);
        self.a.patch_b(j_done);
    }

    pub fn emit_in_cur_bitset(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        if ((inst.flags & 2) != 0) return self.emit_tier_a_load_var_inline(inst, abs_pc);
        const sc = self.schema orelse return self.emit_tier_a_load_var_inline(inst, abs_pc);
        if (inst.a >= sc.n_vars) return self.emit_tier_a_load_var_inline(inst, abs_pc);
        const univ = sc.bitset_univ_of_var(inst.a) orelse {
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        };
        if (univ.perm_to_bit.len == 0) return self.emit_tier_a_load_var_inline(inst, abs_pc);
        const tos_in = self.tos_depth;
        const saved_c = self.colds.items.len;
        try self.tos_load_1(.x0);
        try self.a.mov_ri32(.x9, @intCast(univ.perm_to_bit.len));
        try self.a.cmp_rr32(.x0, .x9);
        const j1 = try self.a.b_cond_placeholder(.cs);
        try self.a.mov_ri64(.x8, @intFromPtr(univ.perm_to_bit.ptr));
        try self.a.ldrh_reg_lsl1(.x1, .x8, .x0);
        try self.a.mov_ri32(.x9, packed_row.BitsetUniv.bit_none);
        try self.a.cmp_rr32(.x1, .x9);
        const j2 = try self.a.b_cond_placeholder(.eq);
        try self.a.lsr_ri32(.x2, .x1, 5);
        const base_slot: u32 = sc.var_slot_start[inst.a];
        if (base_slot > 0) try self.emit_alu_imm(.add32, .x2, .x2, base_slot);
        try self.a.ldr_reg32_lsl2(.x0, r_cur, .x2);
        try self.a.mov_ri32(.x9, 31);
        try self.a.and_rr32(.x1, .x1, .x9);
        try self.a.lsr_rr32(.x0, .x0, .x1);
        try self.a.mov_ri32(.x9, 1);
        try self.a.and_rr32(.x0, .x0, .x9);
        if (inst.flags != 0) try self.a.eor_rr32(.x0, .x0, .x9);
        try self.tos_replace_1(.x0);
        const res_pos = self.a.pos();
        for ([_]u32{ j1, j2 }) |jp| {
            try self.cold(.tier_a_load_var, jp, abs_pc, rel, .{
                .resume_pos = res_pos,
                .aux = @bitCast(inst),
                .tos_in = tos_in,
                .tos_out = self.tos_depth,
            });
        }
        self.patch_load_colds(saved_c, res_pos, tos_in, self.tos_depth);
    }

    fn emit_check_packed_type_slot(
        self: *JitCompiler,
        set_idx: u16,
        neg: bool,
        push_new: bool,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        // Input: w0 = leaf_id from cur_slots.
        try self.a.cmp_ri32(.x0, 0);
        const j1 = try self.a.b_cond_placeholder(.mi);
        try self.a.ldr_u64(.x8, r_ctx, jc.off_tcache);
        const j2 = try self.a.cbz_placeholder(true, .x8);
        const row_off: i32 = jc.lrc_off_rows + @as(i32, set_idx) * jc.lrc_row_size;
        try self.a.ldr_u64(.x9, .x8, row_off + jc.al_off_len);
        try self.a.cmp_rr64(.x0, .x9);
        const j3 = try self.a.b_cond_placeholder(.cs);
        try self.a.ldr_u64(.x9, .x8, row_off + jc.al_off_ptr);
        try self.a.ldrb_reg(.x2, .x9, .x0);
        try self.a.sub_ri32(.x2, .x2, 1);
        try self.a.cmp_ri32(.x2, 1);
        const j4 = try self.a.b_cond_placeholder(.hi);
        if (neg) {
            try self.a.mov_ri32(.x9, 1);
            try self.a.eor_rr32(.x2, .x2, .x9);
        }
        const tos_in = self.tos_depth;
        if (push_new) try self.tos_push_reg(.x2) else try self.tos_replace_1(.x2);
        const res_pos = self.a.pos();
        for ([_]u32{ j1, j2, j3, j4 }) |jp| {
            try self.cold(.tier_a_load_var, jp, abs_pc, rel, .{
                .resume_pos = res_pos,
                .aux = @bitCast(inst),
                .tos_in = tos_in,
                .tos_out = self.tos_depth,
            });
        }
    }

    pub fn emit_check_packed_type(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        const sc = self.schema orelse return self.emit_tier_a_load_var_inline(inst, abs_pc);
        const pc = self.pcode orelse return self.emit_tier_a_load_var_inline(inst, abs_pc);
        const tc = pc.type_checks[inst.a];
        if (tc.slot_len != 1) return self.emit_tier_a_load_var_inline(inst, abs_pc);
        const ts = pc.type_slots[tc.slot_start];
        try self.flush_to_max(1);
        const slot: i32 = (@as(i32, sc.var_slot_start[tc.var_idx]) + @as(i32, ts.rel_slot)) * 4;
        try self.a.ldr_u32(.x0, r_cur, slot);
        try self.emit_check_packed_type_slot(ts.set_idx, inst.flags != 0, true, inst, abs_pc, rel);
    }

    pub fn emit_check_packed_type_idx1(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        const sc = self.schema orelse return self.emit_tier_a_load_var_inline(inst, abs_pc);
        const pc = self.pcode orelse return self.emit_tier_a_load_var_inline(inst, abs_pc);
        const tc = pc.type_checks[inst.a];
        if (tc.slot_len != 1) return self.emit_tier_a_load_var_inline(inst, abs_pc);
        const tos_in = self.tos_depth;
        const saved = self.a.pos();
        const saved_c = self.colds.items.len;
        try self.tos_load_1(.x0);
        if (!try self.emit_key_to_dom_idx(
            sc,
            sc.var_roots[tc.var_idx],
            .x0,
            .x2,
            .tier_a_load_var,
            abs_pc,
            rel,
        )) {
            self.a.buf.items.len = saved;
            self.colds.items.len = saved_c;
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        }
        if (tc.child_stride != 1) {
            try self.a.mov_ri32(.x9, tc.child_stride);
            try self.a.mul32(.x2, .x2, .x9);
        }
        const ts = pc.type_slots[tc.slot_start];
        const base_s: u32 = @as(u32, sc.var_slot_start[tc.var_idx]) + ts.rel_slot;
        if (base_s > 0) try self.emit_alu_imm(.add32, .x2, .x2, base_s);
        try self.a.ldr_reg32_lsl2(.x0, r_cur, .x2);
        try self.emit_check_packed_type_slot(ts.set_idx, inst.flags != 0, false, inst, abs_pc, rel);
        self.patch_load_colds(saved_c, self.a.pos(), tos_in, self.tos_depth);
    }

    // ---------------------------------------------------------------- arithmetic & comparisons

    // ---------------------------------------------------------------- equality & bool ops

    // ---------------------------------------------------------------- field, apply, mem, builtins

    /// Interval-entry probe shared by membership checks: patches `j_intv` here, then branches
    /// (cs) when w1 is not a small int and (lt) when it is below the interval's low bound; leaves
    /// flags set for `w1 <=> hi` in x2/x4. Returns `{ not_small, below_lo }`.
    fn emit_intv_probe(self: *JitCompiler, j_intv: u32) error{OutOfMemory}![2]u32 {
        assert(j_intv < self.a.pos());
        assert(self.code.len > 0);
        self.a.patch_cond(j_intv);
        try self.a.sub_ri32(.x2, .x1, jc.small_int_base);
        try self.a.cmp_ri32(.x2, jc.small_int_count);
        const not_small = try self.a.b_cond_placeholder(.cs);
        try self.a.sub_ri32(.x2, .x1, jc.small_int_zero);
        try self.a.sxtw(.x2, .x2);
        try self.a.ldr_u64(.x3, .x8, jc.entry_off_i);
        try self.a.cmp_rr64(.x2, .x3);
        const below_lo = try self.a.b_cond_placeholder(.lt);
        try self.a.ldr_u32(.x4, .x8, jc.entry_off_a);
        try self.a.ldr_u32(.x5, .x8, jc.entry_off_b);
        try self.a.lsl_ri64(.x5, .x5, 32);
        try self.a.orr_rr64(.x4, .x4, .x5);
        try self.a.cmp_rr64(.x2, .x4);
        return .{ not_small, below_lo };
    }

    fn emit_membership_intv(self: *JitCompiler, j_intv: u32) error{OutOfMemory}![3]u32 {
        const probe = try self.emit_intv_probe(j_intv);
        const j_miss4 = try self.a.b_cond_placeholder(.gt);
        assert(j_miss4 > probe[1]);
        return .{ probe[0], probe[1], j_miss4 };
    }

    const MemDefMiss = struct {
        m3: u32,
        j_bool: u32,
        j_int: u32,
        m4: u32,
    };

    fn emit_membership_def_miss(self: *JitCompiler) error{OutOfMemory}!MemDefMiss {
        assert(self.code.len > 0 and self.a.pos() > 0);
        assert(jc.small_int_base > 1 and jc.small_int_count > 0);
        try self.a.ldrb_u(.x2, .x8, jc.entry_off_deep);
        const m3 = try self.a.cbz_placeholder(false, .x2);
        // Bool fast-miss: sound iff x <= 1 and every set element <= 1 (or_all in x6 <= 1).
        try self.a.cmp_ri32(.x1, 1);
        const j_not_bool = try self.a.b_cond_placeholder(.hi);
        try self.a.cmp_ri32(.x6, 1);
        const j_bool = try self.a.b_cond_placeholder(.ls);
        const j_bool_bad = try self.a.b_placeholder();
        self.a.patch_cond(j_not_bool);
        // Small-int fast-miss: sound iff x and every set element are small ints.
        try self.a.sub_ri32(.x2, .x1, jc.small_int_base);
        try self.a.cmp_ri32(.x2, jc.small_int_count);
        const j_not_int = try self.a.b_cond_placeholder(.cs);
        try self.a.mov_ri32(.x4, 0);
        const chk_lp = self.a.pos();
        try self.a.ldr_reg32_lsl2(.x5, .x9, .x4);
        try self.a.sub_ri32(.x2, .x5, jc.small_int_base);
        try self.a.cmp_ri32(.x2, jc.small_int_count);
        const j_elem_bad = try self.a.b_cond_placeholder(.cs);
        try self.a.add_ri32(.x4, .x4, 1);
        try self.a.cmp_rr32(.x4, .x3);
        try self.a.b_cond_to(.cc, chk_lp);
        const j_int = try self.a.b_placeholder();
        self.a.patch_b(j_bool_bad);
        self.a.patch_cond(j_not_int);
        self.a.patch_cond(j_elem_bad);
        const m4 = try self.a.b_placeholder();
        return .{ .m3 = m3, .j_bool = j_bool, .j_int = j_int, .m4 = m4 };
    }

    pub fn emit_membership(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.unit_base + rel == abs_pc);
        const tos_in = self.tos_depth;
        const want_in: u32 = @intFromBool(inst.op == .in_set);
        try self.tos_load_2(.x1, .x0); // x1 = elem, x0 = set
        try self.emit_resolve_entry_x8_ids_x9();
        try self.a.ldrb_u(.x2, .x8, jc.entry_off_tag);
        try self.a.cmp_ri32(.x2, jc.tag_interval);
        const j_intv = try self.a.b_cond_placeholder(.eq);
        try self.a.cmp_ri32(.x2, jc.tag_set_enum);
        const m0 = try self.a.b_cond_placeholder(.ne);
        try self.a.ldr_u32(.x2, .x8, jc.entry_off_b);
        const m1 = try self.a.cbnz_placeholder(false, .x2);
        try self.a.ldr_u32(.x3, .x8, jc.entry_off_n);
        try self.a.cmp_ri32(.x3, 32);
        const m2 = try self.a.b_cond_placeholder(.hi);
        const j_empty = try self.a.cbz_placeholder(false, .x3);
        try self.a.ldr_u32(.x2, .x8, jc.entry_off_a);
        try self.a.add_rr64_sh(.x9, .x9, .x2, .lsl, 2);
        try self.a.mov_ri32(.x4, 0);
        try self.a.mov_ri32(.x6, 0);
        const lp = self.a.pos();
        try self.a.ldr_reg32_lsl2(.x5, .x9, .x4);
        try self.a.cmp_rr32(.x5, .x1);
        const j_hit = try self.a.b_cond_placeholder(.eq);
        try self.a.orr_rr32(.x6, .x6, .x5);
        try self.a.add_ri32(.x4, .x4, 1);
        try self.a.cmp_rr32(.x4, .x3);
        try self.a.b_cond_to(.cc, lp);
        const dm = try self.emit_membership_def_miss();

        const iv = try self.emit_membership_intv(j_intv);
        self.a.patch_cond(j_hit);
        try self.a.mov_ri32(.x0, want_in);
        const j_done = try self.a.b_placeholder();
        for ([_]u32{ j_empty, dm.j_bool, iv[1], iv[2] }) |jm| self.a.patch_cond(jm);
        self.a.patch_b(dm.j_int);
        try self.a.mov_ri32(.x0, 1 - want_in);
        self.a.patch_b(j_done);
        try self.tos_replace_2_with_1(.x0);
        const res_pos = self.a.pos();
        const patches = [_]u32{ m0, m1, m2, dm.m3, dm.m4, iv[0] };
        for (patches, 0..) |jp, idx| {
            try self.cold(.tier_a_mem, .{ .pos = jp, .is_cond = idx != 4 }, abs_pc, rel, .{
                .resume_pos = res_pos,
                .aux = want_in,
                .tos_in = tos_in,
                .tos_out = self.tos_depth,
            });
        }
        assert(self.tos_depth == 1);
    }

    fn emit_check_in_set_intv(
        self: *JitCompiler,
        j_intv: u32,
        j_hit: u32,
    ) error{OutOfMemory}!u32 {
        assert(self.exit_fallback_pos > 0);
        const probe = try self.emit_intv_probe(j_intv);
        const j_hi_ok = try self.a.b_cond_placeholder(.le);
        self.a.patch_cond(probe[1]);
        try self.a.b_to(self.exit_fallback_pos);
        self.a.patch_cond(j_hit);
        self.a.patch_cond(j_hi_ok);
        try self.tos_pop_2_commit();
        return probe[0];
    }

    pub fn emit_check_in_set(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.unit_base + rel == abs_pc);
        const tos_in = self.tos_depth;
        try self.tos_load_2(.x1, .x0); // x1 = elem, x0 = set
        try self.a.cmp_ri32(.x0, 0);
        const j1 = try self.a.b_cond_placeholder(.mi);
        try self.a.add_rr64_sh(.x10, .x0, .x0, .lsl, 1);
        try self.a.add_rr64_sh(.x8, r_pent, .x10, .lsl, 3);
        try self.a.ldrb_u(.x2, .x8, jc.entry_off_tag);
        try self.a.cmp_ri32(.x2, jc.tag_interval);
        const j_intv = try self.a.b_cond_placeholder(.eq);
        try self.a.cmp_ri32(.x2, jc.tag_set_enum);
        const j2 = try self.a.b_cond_placeholder(.ne);
        try self.a.ldr_u32(.x2, .x8, jc.entry_off_b);
        const j3 = try self.a.cbnz_placeholder(false, .x2);
        try self.a.ldr_u32(.x3, .x8, jc.entry_off_n);
        try self.a.cmp_ri32(.x3, 16);
        const j4 = try self.a.b_cond_placeholder(.hi);
        const j5 = try self.a.cbz_placeholder(false, .x3);
        try self.a.ldr_u32(.x2, .x8, jc.entry_off_a);
        try self.a.add_rr64_sh(.x9, r_pids, .x2, .lsl, 2);
        try self.a.mov_ri32(.x4, 0);
        const lp = self.a.pos();
        try self.a.ldr_reg32_lsl2(.x5, .x9, .x4);
        try self.a.cmp_rr32(.x5, .x1);
        const j_hit = try self.a.b_cond_placeholder(.eq);
        try self.a.add_ri32(.x4, .x4, 1);
        try self.a.cmp_rr32(.x4, .x3);
        try self.a.b_cond_to(.cc, lp);
        const j6 = try self.a.b_placeholder();
        const j7 = try self.emit_check_in_set_intv(j_intv, j_hit);
        const res_pos = self.a.pos();
        const ibits: u64 = @bitCast(inst);
        const patches = [_]Miss{
            .{ .pos = j1 },
            .{ .pos = j2 },
            .{ .pos = j3 },
            .{ .pos = j4 },
            .{ .pos = j5 },
            .{ .pos = j6, .is_cond = false },
            .{ .pos = j7 },
        };
        for (patches) |jp| {
            try self.cold(
                .tier_a_stack_misc,
                jp,
                abs_pc,
                rel,
                .{
                    .resume_pos = res_pos,
                    .aux = ibits,
                    .tos_in = tos_in,
                    .tos_out = self.tos_depth,
                },
            );
        }
    }

    pub fn emit_check_set(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and inst.flags <= 2);
        assert(self.unit_base + rel == abs_pc);
        const tos_in = self.tos_depth;
        try self.tos_load_1(.x0);
        try self.emit_resolve_entry_x8_ids_x9();
        try self.a.ldrb_u(.x2, .x8, jc.entry_off_tag);
        if (inst.flags != 2) {
            const base_t: u32 = if (inst.flags == 0) jc.tag_set_enum else jc.tag_tuple;
            const span_t: u32 = if (inst.flags == 0)
                jc.tag_any_set - jc.tag_set_enum
            else
                jc.tag_fcn - jc.tag_tuple;
            try self.a.sub_ri32(.x2, .x2, base_t);
            try self.a.cmp_ri32(.x2, span_t);
            try self.push_cold_at(.eval_failed, try self.a.b_cond_placeholder(.hi), abs_pc, rel);
            return;
        }
        try self.a.cmp_ri32(.x2, jc.tag_interval);
        const j_intv = try self.a.b_cond_placeholder(.eq);
        try self.a.cmp_ri32(.x2, jc.tag_set_enum);
        const j2 = try self.a.b_cond_placeholder(.ne);
        try self.a.ldr_u32(.x1, .x8, jc.entry_off_n);
        try self.a.cmp_ri32(.x1, 0);
        try self.a.cset32(.x0, .ne);
        const j_done = try self.a.b_placeholder();

        self.a.patch_cond(j_intv);
        try self.a.ldr_u32(.x1, .x8, jc.entry_off_a);
        try self.a.ldr_u32(.x2, .x8, jc.entry_off_b);
        try self.a.lsl_ri64(.x2, .x2, 32);
        try self.a.orr_rr64(.x1, .x1, .x2);
        try self.a.ldr_u64(.x3, .x8, jc.entry_off_i);
        try self.a.cmp_rr64(.x1, .x3);
        try self.a.cset32(.x0, .ge);
        self.a.patch_b(j_done);
        try self.tos_replace_1(.x0);
        try self.cold(.tier_a_stack_misc, j2, abs_pc, rel, .{
            .resume_pos = self.a.pos(),
            .aux = @bitCast(inst),
            .tos_in = tos_in,
            .tos_out = self.tos_depth,
        });
    }

    // ---------------------------------------------------------------- inline except_var_*

    pub fn emit_except_var_op(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.unit_base + rel == abs_pc);
        const sc = self.schema orelse {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        };
        if (inst.op != .except_var_write or inst.flags != 0) try self.flush_tos();
        switch (inst.op) {
            .except_var_begin => if (inst.flags != 0) {
                self.cur_ev = invalid_u16;
                self.cur_ev_child = invalid_u16;
                self.cur_ev_nodes = @splat(invalid_u16);
                try self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
            } else try self.emit_ev_begin(sc, inst.a, abs_pc, rel),
            .except_var_slot => try self.emit_ev_slot(inst, abs_pc, rel),
            .except_var_step => try self.emit_ev_step(sc, inst, abs_pc, rel),
            .except_var_write => if (inst.flags != 0)
                try self.emit_ev_write_compound(sc, inst, abs_pc, rel)
            else
                try self.emit_ev_write(inst, abs_pc, rel),
            .except_var_end => try self.emit_ev_end(sc, inst.a, abs_pc, rel),
            else => unreachable,
        }
    }

    fn emit_ev_begin(
        self: *JitCompiler,
        sc: *const PackedSchema,
        vi: u16,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.tos_depth == 0);
        self.cur_ev_child = invalid_u16;
        self.cur_ev_nodes = @splat(invalid_u16);
        if (vi >= sc.n_vars or vi >= 64) {
            self.cur_ev = invalid_u16;
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        }
        try self.emit_load_ev_meta_x7();
        try self.a.mov_ri32(.x9, vi);
        try self.a.strh_u(.x9, .x7, jc.ev_rel_var);
        try self.a.strh_u(a64.xzr, .x7, jc.ev_rel_ldepth);
        try self.a.mov_ri32(.x9, 1);
        try self.a.str_u32(.x9, r_ctx, jc.off_ev_touched);
        try self.a.str_u32(a64.xzr, r_ctx, jc.off_ev_leaf);
        if (sc.nodes[sc.var_roots[vi]].kind == .leaf) {
            self.cur_ev = invalid_u16;
            try self.a.strb_u(a64.xzr, .x7, jc.ev_rel_direct);
            try self.a.strb_u(a64.xzr, .x7, jc.ev_rel_packed);
            try self.a.ldr_u32(.x0, r_cur, @as(i32, sc.var_slot_start[vi]) * 4);
            try self.emit_leaf_resolve_w0(abs_pc, rel);
            try self.emit_stack_push_w0();
            return;
        }
        self.cur_ev = vi;
        const start_b: u32 = @as(u32, sc.var_slot_start[vi]) * 4;
        const cnt: u32 = sc.var_slot_count[vi];
        const bit: u64 = @as(u64, 1) << @intCast(vi);
        try self.a.strb_u(.x9, .x7, jc.ev_rel_packed);
        try self.a.ldr_u32(.x0, r_ctx, jc.off_cp);
        const j_buf1 = try self.a.cbnz_placeholder(false, .x0);
        try self.a.mov_ri64(.x1, bit);
        try self.a.ldr_u64(.x0, r_ctx, jc.off_nmask);
        try self.a.tst_rr64(.x0, .x1);
        const j_buf2 = try self.a.b_cond_placeholder(.ne);

        try self.emit_ensure_nxt_copied();
        try self.a.mov_ri32(.x9, 1);
        try self.a.strb_u(.x9, .x7, jc.ev_rel_direct);
        try self.emit_alu_imm(.add64, .x8, r_nxtp, start_b);
        try self.a.str_u64(.x8, r_ctx, jc.off_ev_dst);
        const j_done = try self.a.b_placeholder();

        self.a.patch_cond(j_buf1);
        self.a.patch_cond(j_buf2);
        try self.a.strb_u(a64.xzr, .x7, jc.ev_rel_direct);
        try self.a.ldr_u64(.x0, r_ctx, jc.off_vm);
        try self.emit_alu_imm(.add64, .x0, .x0, jc.vm_off_ev_buf);
        try self.a.str_u64(.x0, r_ctx, jc.off_ev_dst);
        try self.emit_alu_imm(.add64, .x1, r_cur, start_b);
        try self.emit_copy_slots_u32(.x0, .x1, cnt);
        self.a.patch_b(j_done);
    }

    fn emit_ev_slot(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.tos_depth == 0);
        self.cur_ev_child = invalid_u16;
        try self.emit_load_ev_meta_x7();
        try self.a.ldrb_u(.x0, .x7, jc.ev_rel_packed);
        const j1 = try self.a.cbz_placeholder(false, .x0);
        try self.a.strh_u(a64.xzr, .x7, jc.ev_rel_ldepth);
        try self.a.mov_ri32(.x9, invalid_u16);
        try self.a.strh_u(.x9, .x7, jc.ev_rel_nodes + @as(i32, inst.c) * 2);
        try self.a.mov_ri32(.x9, inst.b);
        try self.a.strh_u(.x9, .x7, jc.ev_rel_slots + @as(i32, inst.c) * 2);
        try self.a.mov_ri32(.x9, 1);
        try self.a.str_u32(.x9, r_ctx, jc.off_ev_leaf);
        if (inst.flags == 1) {
            try self.a.ldr_u64(.x8, r_ctx, jc.off_ev_dst);
            try self.a.ldr_u32(.x0, .x8, @as(i32, inst.b) * 4);
            try self.emit_leaf_resolve_w0(abs_pc, rel);
            try self.a.str_u32(.x0, r_loc, @as(i32, inst.a) * 4);
        }
        try self.push_cold_at(.tier_b_except, j1, abs_pc, rel);
    }

    fn emit_ev_step(
        self: *JitCompiler,
        sc: *const PackedSchema,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.tos_depth == 0);
        if (inst.c >= 1 and inst.c < 4) return self.emit_ev_step_nested(sc, inst, abs_pc, rel);
        self.cur_ev_child = invalid_u16;
        if (inst.c != 0 or self.cur_ev == invalid_u16) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        }
        const root = sc.var_roots[self.cur_ev];
        const nd = sc.nodes[root];
        if (nd.kind == .leaf or !nd.uniform) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        }
        const cnd = sc.nodes[nd.child_node];
        if (inst.flags == 1 and cnd.kind != .leaf) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        }
        const saved = self.a.pos();
        const saved_c = self.colds.items.len;
        try self.emit_load_ev_meta_x7();
        try self.a.ldrb_u(.x0, .x7, jc.ev_rel_packed);
        const j_nd = try self.a.cbz_placeholder(false, .x0);
        try self.a.ldrh_u(.x0, .x7, jc.ev_rel_var);
        try self.emit_cmp_u32(.x0, self.cur_ev);
        const j_ev_mm = try self.a.b_cond_placeholder(.ne);
        try self.a.ldr_u32(.x0, r_sp, -4);
        if (!try self.emit_key_to_dom_idx(sc, root, .x0, .x2, .tier_b_except, abs_pc, rel)) {
            self.a.buf.items.len = saved;
            self.colds.items.len = saved_c;
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        }
        self.cur_ev_child = nd.child_node;
        self.cur_ev_nodes = .{ nd.child_node, invalid_u16, invalid_u16, invalid_u16 };
        try self.a.sub_ri64(r_sp, r_sp, 4);
        if (cnd.slot_count != 1) {
            try self.a.mov_ri32(.x9, cnd.slot_count);
            try self.a.mul32(.x2, .x2, .x9);
        }
        try self.a.strh_u(a64.xzr, .x7, jc.ev_rel_ldepth);
        try self.a.mov_ri32(.x9, nd.child_node);
        try self.a.strh_u(.x9, .x7, jc.ev_rel_nodes);
        try self.a.strh_u(.x2, .x7, jc.ev_rel_slots);
        try self.a.mov_ri32(.x9, @intFromBool(cnd.kind == .leaf));
        try self.a.str_u32(.x9, r_ctx, jc.off_ev_leaf);
        if (inst.flags == 1) {
            try self.a.ldr_u64(.x8, r_ctx, jc.off_ev_dst);
            try self.a.ldr_reg32_lsl2(.x0, .x8, .x2);
            try self.emit_leaf_resolve_w0(abs_pc, rel);
            try self.a.str_u32(.x0, r_loc, @as(i32, inst.a) * 4);
        }
        try self.push_cold_at(.tier_b_except, j_nd, abs_pc, rel);
        try self.push_cold_at(.tier_b_except, j_ev_mm, abs_pc, rel);
    }

    fn emit_ev_step_nested(
        self: *JitCompiler,
        sc: *const PackedSchema,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and inst.c >= 1 and inst.c < 4);
        assert(self.tos_depth == 0);
        const c = inst.c;
        const cni = self.cur_ev_nodes[c - 1];
        if (cni == invalid_u16) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        }
        const cnd = sc.nodes[cni];
        if (cnd.kind == .leaf or !cnd.uniform) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        }
        const gnd = sc.nodes[cnd.child_node];
        if (inst.flags == 1 and gnd.kind != .leaf) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        }
        const saved = self.a.pos();
        const saved_c = self.colds.items.len;
        const prev_off: i32 = @as(i32, c - 1) * 2;
        const cur_off: i32 = @as(i32, c) * 2;
        try self.emit_load_ev_meta_x7();
        try self.a.ldrb_u(.x0, .x7, jc.ev_rel_packed);
        const j1 = try self.a.cbz_placeholder(false, .x0);
        try self.a.ldrh_u(.x0, .x7, jc.ev_rel_ldepth);
        const j2 = try self.a.cbnz_placeholder(false, .x0);
        try self.a.ldrh_u(.x0, .x7, jc.ev_rel_nodes + prev_off);
        try self.emit_cmp_u32(.x0, cni);
        const j3 = try self.a.b_cond_placeholder(.ne);
        try self.a.ldr_u32(.x0, r_sp, -4);
        if (!try self.emit_key_to_dom_idx(sc, cni, .x0, .x2, .tier_b_except, abs_pc, rel)) {
            self.a.buf.items.len = saved;
            self.colds.items.len = saved_c;
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        }
        try self.a.sub_ri64(r_sp, r_sp, 4);
        if (gnd.slot_count != 1) {
            try self.a.mov_ri32(.x9, gnd.slot_count);
            try self.a.mul32(.x2, .x2, .x9);
        }
        try self.a.ldrh_u(.x3, .x7, jc.ev_rel_slots + prev_off);
        try self.a.add_rr32(.x2, .x2, .x3);
        self.cur_ev_nodes[c] = cnd.child_node;
        for (c + 1..4) |ci| self.cur_ev_nodes[ci] = invalid_u16;
        try self.a.mov_ri32(.x9, cnd.child_node);
        try self.a.strh_u(.x9, .x7, jc.ev_rel_nodes + cur_off);
        try self.a.strh_u(.x2, .x7, jc.ev_rel_slots + cur_off);
        try self.a.mov_ri32(.x9, @intFromBool(gnd.kind == .leaf));
        try self.a.str_u32(.x9, r_ctx, jc.off_ev_leaf);
        if (inst.flags == 1) {
            try self.a.ldr_u64(.x8, r_ctx, jc.off_ev_dst);
            try self.a.ldr_reg32_lsl2(.x0, .x8, .x2);
            try self.emit_leaf_resolve_w0(abs_pc, rel);
            try self.a.str_u32(.x0, r_loc, @as(i32, inst.a) * 4);
        }
        for ([_]u32{ j1, j2, j3 }) |jp| {
            try self.push_cold_at(.tier_b_except, jp, abs_pc, rel);
        }
    }

    fn emit_intern_rec_leaves(
        self: *JitCompiler,
        rel_slots: []const u16,
        kind: ColdKind,
        abs_pc: u32,
        rel: u32,
        aux2: u32,
        aux3: u32,
    ) error{OutOfMemory}!void {
        assert(rel_slots.len >= 1 and rel_slots.len <= 16);
        assert(abs_pc < self.code.len and rel < self.unit_len);
        const n = rel_slots.len;
        for (0..n) |k| {
            const stk_off: i32 = -@as(i32, @intCast((n - k) * 4));
            try self.a.ldr_u32(.x0, r_sp, stk_off);
            try self.a.ldr_u32(.x2, r_ctx, jc.off_p2l_len);
            try self.a.cmp_rr32(.x0, .x2);
            const jc1 = try self.a.b_cond_placeholder(.cs);
            try self.a.ldr_u64(.x5, r_ctx, jc.off_p2l_ptr);
            try self.a.ldr_reg32_lsl2(.x1, .x5, .x0);
            try self.a.cmn_ri32(.x1, 1);
            const jc2 = try self.a.b_cond_placeholder(.eq);
            const st_pos = self.a.pos();
            try self.a.str_u32(.x1, .x8, @as(i32, rel_slots[k]) * 4);
            for ([_]u32{ jc1, jc2 }) |jp| {
                try self.cold(kind, jp, abs_pc, rel, .{
                    .resume_pos = st_pos,
                    .aux = @as(u64, @as(u32, @bitCast(stk_off))),
                    .aux2 = aux2,
                    .aux3 = aux3,
                });
            }
        }
    }

    fn emit_ev_write_compound(
        self: *JitCompiler,
        sc: *const PackedSchema,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and (inst.flags == 1 or inst.flags == 2));
        assert(self.tos_depth == 0);
        const depth = inst.a;
        const n: usize = inst.c;
        if (depth < 1 or depth > 4 or n < 1 or n > 16) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        }
        const tnode = self.cur_ev_nodes[depth - 1];
        if (tnode == invalid_u16) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        }
        var rel_slots: [16]u16 = undefined;
        if (!jc.resolve_compound_leaf_slots(
            self,
            sc,
            tnode,
            inst.flags == 1,
            inst.b,
            n,
            &rel_slots,
        )) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        }
        try self.emit_load_ev_meta_x7();
        try self.a.ldrb_u(.x0, .x7, jc.ev_rel_packed);
        const j1 = try self.a.cbz_placeholder(false, .x0);
        try self.a.ldrh_u(.x0, .x7, jc.ev_rel_ldepth);
        const j2 = try self.a.cbnz_placeholder(false, .x0);
        try self.a.ldrh_u(.x0, .x7, jc.ev_rel_nodes + @as(i32, depth - 1) * 2);
        try self.emit_cmp_u32(.x0, tnode);
        const j3 = try self.a.b_cond_placeholder(.ne);
        for ([_]u32{ j1, j2, j3 }) |jp| {
            try self.push_cold_at(.tier_b_except, jp, abs_pc, rel);
        }

        try self.a.ldrh_u(.x2, .x7, jc.ev_rel_slots + @as(i32, depth - 1) * 2);
        try self.a.ldr_u64(.x8, r_ctx, jc.off_ev_dst);
        try self.a.add_rr64_sh(.x8, .x8, .x2, .lsl, 2);
        try self.emit_intern_rec_leaves(
            rel_slots[0..n],
            .tier_a_intern_ev_rec,
            abs_pc,
            rel,
            depth - 1,
            0,
        );
        try self.a.sub_ri64(r_sp, r_sp, @intCast(n * 4));
        try self.a.str_u32(a64.xzr, r_ctx, jc.off_ev_leaf);
    }

    fn emit_ev_write(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and inst.a >= 1 and inst.a <= 16);
        assert(rel < self.unit_len);
        try self.flush_to_max(1);
        const tos_in = self.tos_depth;
        try self.a.ldr_u32(.x9, r_ctx, jc.off_ev_leaf);
        const j1 = try self.a.cbz_placeholder(false, .x9);
        try self.tos_load_1(.x0);
        try self.a.ldr_u32(.x2, r_ctx, jc.off_p2l_len);
        try self.a.cmp_rr32(.x0, .x2);
        const j2 = try self.a.b_cond_placeholder(.cs);
        try self.a.ldr_u64(.x5, r_ctx, jc.off_p2l_ptr);
        try self.a.ldr_reg32_lsl2(.x1, .x5, .x0);
        try self.a.cmn_ri32(.x1, 1);
        const j3 = try self.a.b_cond_placeholder(.eq);
        const store_pos = self.a.pos();
        try self.tos_pop_1_commit();
        try self.emit_load_ev_meta_x7();
        try self.a.ldrh_u(.x2, .x7, jc.ev_rel_slots + @as(i32, inst.a - 1) * 2);
        try self.a.ldr_u64(.x8, r_ctx, jc.off_ev_dst);
        try self.a.str_reg32_lsl2(.x1, .x8, .x2);
        try self.a.str_u32(a64.xzr, r_ctx, jc.off_ev_leaf);
        try self.cold(.tier_b_except, j1, abs_pc, rel, .{ .tos_in = tos_in });
        for ([_]u32{ j2, j3 }) |jp| {
            try self.cold(.tier_a_intern_ev, jp, abs_pc, rel, .{
                .resume_pos = store_pos,
                .tos_in = tos_in,
            });
        }
    }

    fn emit_ev_end(
        self: *JitCompiler,
        sc: *const PackedSchema,
        vi: u16,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.tos_depth == 0);
        self.cur_ev = invalid_u16;
        self.cur_ev_child = invalid_u16;
        self.cur_ev_nodes = @splat(invalid_u16);
        if (vi >= 64 or vi >= sc.n_vars) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        }
        try self.emit_load_ev_meta_x7();
        if (sc.nodes[sc.var_roots[vi]].kind == .leaf) {
            try self.a.ldrb_u(.x0, .x7, jc.ev_rel_packed);
            const j_pk = try self.a.cbnz_placeholder(false, .x0);
            try self.push_cold_at(.tier_b_except, j_pk, abs_pc, rel);
            try self.a.str_u32(a64.xzr, r_ctx, jc.off_ev_touched);
            try self.a.str_u32(a64.xzr, r_ctx, jc.off_ev_leaf);
            return self.emit_assign_nxt_leaf(sc, vi, .tier_b_except, abs_pc, rel);
        }
        const bit: u64 = @as(u64, 1) << @intCast(vi);
        const start_b: u32 = @as(u32, sc.var_slot_start[vi]) * 4;
        const cnt: u32 = sc.var_slot_count[vi];
        try self.a.ldrb_u(.x0, .x7, jc.ev_rel_packed);
        const j1 = try self.a.cbz_placeholder(false, .x0);
        try self.a.ldrb_u(.x0, .x7, jc.ev_rel_direct);
        const j_dir = try self.a.cbnz_placeholder(false, .x0);

        try self.a.mov_ri64(.x1, bit);
        try self.a.ldr_u64(.x0, r_ctx, jc.off_nmask);
        try self.a.tst_rr64(.x0, .x1);
        const j2 = try self.a.b_cond_placeholder(.ne);
        try self.emit_ensure_nxt_copied();
        try self.emit_alu_imm(.add64, .x0, r_nxtp, start_b);
        try self.a.ldr_u64(.x1, r_ctx, jc.off_vm);
        try self.emit_alu_imm(.add64, .x1, .x1, jc.vm_off_ev_buf);
        try self.emit_copy_slots_u32(.x0, .x1, cnt);

        self.a.patch_cond(j_dir);
        try self.a.strb_u(a64.xzr, .x7, jc.ev_rel_packed);
        try self.a.strb_u(a64.xzr, .x7, jc.ev_rel_direct);
        try self.a.str_u32(a64.xzr, r_ctx, jc.off_ev_leaf);
        try self.a.str_u32(a64.xzr, r_ctx, jc.off_ev_touched);
        try self.a.mov_ri64(.x1, bit);
        try self.a.ldr_u64(.x0, r_ctx, jc.off_nmask);
        try self.a.orr_rr64(.x0, .x0, .x1);
        try self.a.str_u64(.x0, r_ctx, jc.off_nmask);
        try self.a.ldr_u32(.x2, r_ctx, jc.off_nasg);
        try self.a.ldr_u64(.x3, r_ctx, jc.off_trail);
        try self.a.mov_ri32(.x4, vi);
        try self.a.strb_reg(.x4, .x3, .x2);
        try self.a.add_ri32(.x2, .x2, 1);
        try self.a.str_u32(.x2, r_ctx, jc.off_nasg);
        try self.push_cold_at(.tier_b_except, j1, abs_pc, rel);
        try self.push_cold_at(.tier_b_except, j2, abs_pc, rel);
    }

    // ---------------------------------------------------------------- actions & choice points

    pub fn emit_unchanged_var(
        self: *JitCompiler,
        vi: u16,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.tos_depth == 0);
        if (self.schema == null or vi >= 64) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        }
        const bit: u64 = @as(u64, 1) << @intCast(vi);
        try self.a.mov_ri64(.x1, bit);
        try self.a.ldr_u64(.x0, r_ctx, jc.off_nmask);
        try self.a.tst_rr64(.x0, .x1);
        try self.push_cold_at(.tier_b_action, try self.a.b_cond_placeholder(.ne), abs_pc, rel);
        try self.a.orr_rr64(.x0, .x0, .x1);
        try self.a.str_u64(.x0, r_ctx, jc.off_nmask);
        try self.a.ldr_u32(.x2, r_ctx, jc.off_nasg);
        try self.a.ldr_u64(.x3, r_ctx, jc.off_trail);
        try self.a.mov_ri32(.x4, vi);
        try self.a.strb_reg(.x4, .x3, .x2);
        try self.a.add_ri32(.x2, .x2, 1);
        try self.a.str_u32(.x2, r_ctx, jc.off_nasg);
    }

    pub fn emit_unchanged_mask(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.tos_depth == 0);
        if (self.schema == null) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        }
        const mask: u64 = @as(u64, inst.a) | (@as(u64, inst.b) << 16);
        try self.a.mov_ri64(.x1, mask);
        try self.a.ldr_u64(.x0, r_ctx, jc.off_nmask);
        try self.a.tst_rr64(.x0, .x1);
        const j_dup = try self.a.b_cond_placeholder(.ne);
        try self.a.orr_rr64(.x0, .x0, .x1);
        try self.a.str_u64(.x0, r_ctx, jc.off_nmask);
        try self.a.ldr_u32(.x2, r_ctx, jc.off_nasg);
        try self.a.ldr_u32(.x5, r_ctx, jc.off_cp);
        const j_cp = try self.a.cbnz_placeholder(false, .x5);
        try self.a.add_ri32(.x2, .x2, @intCast(@popCount(mask)));
        try self.a.str_u32(.x2, r_ctx, jc.off_nasg);
        const j_done = try self.a.b_placeholder();
        self.a.patch_cond(j_cp);
        try self.a.ldr_u64(.x3, r_ctx, jc.off_trail);
        var rem = mask;
        while (rem != 0) {
            const vi: u32 = @intCast(@ctz(rem));
            rem &= rem - 1;
            try self.a.mov_ri32(.x4, vi);
            try self.a.strb_reg(.x4, .x3, .x2);
            try self.a.add_ri32(.x2, .x2, 1);
        }
        try self.a.str_u32(.x2, r_ctx, jc.off_nasg);
        self.a.patch_b(j_done);
        try self.push_cold_at(.tier_b_action, j_dup, abs_pc, rel);
    }

    pub fn emit_assign_set_add(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.tos_depth == 0);
        const sc = self.schema orelse {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        };
        if (inst.flags >= 4 or inst.a >= sc.n_vars or inst.a >= 64) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        }
        const is_const = (inst.flags & 1) != 0;
        const is_del = (inst.flags & 2) != 0;
        if (!is_const) return self.emit_assign_set_add_dyn(sc, inst.a, is_del, abs_pc, rel);
        if (inst.b == packed_row.BitsetUniv.bit_none) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        }
        const bit: u64 = @as(u64, 1) << @intCast(inst.a);
        try self.a.mov_ri64(.x1, bit);
        try self.a.ldr_u64(.x0, r_ctx, jc.off_nmask);
        try self.a.tst_rr64(.x0, .x1);
        const j_dup = try self.a.b_cond_placeholder(.ne);
        const slot_off: i32 = (@as(i32, sc.var_slot_start[inst.a]) + @as(i32, inst.b >> 5)) * 4;
        const bmask: u32 = @as(u32, 1) << @intCast(inst.b & 31);
        try self.a.ldr_u32(.x2, r_cur, slot_off);
        if (is_del) {
            try self.a.mov_ri32(.x4, ~bmask);
            try self.a.and_rr32(.x3, .x2, .x4);
        } else {
            try self.a.mov_ri32(.x4, bmask);
            try self.a.orr_rr32(.x3, .x2, .x4);
        }
        try self.a.cmp_rr32(.x2, .x3);
        const j_same = try self.a.b_cond_placeholder(.eq);
        try self.emit_ensure_nxt_copied();
        try self.a.str_u32(.x3, r_nxtp, slot_off);
        self.a.patch_cond(j_same);
        try self.a.orr_rr64(.x0, .x0, .x1);
        try self.a.str_u64(.x0, r_ctx, jc.off_nmask);
        try self.a.ldr_u32(.x2, r_ctx, jc.off_nasg);
        try self.a.ldr_u64(.x3, r_ctx, jc.off_trail);
        try self.a.mov_ri32(.x4, inst.a);
        try self.a.strb_reg(.x4, .x3, .x2);
        try self.a.add_ri32(.x2, .x2, 1);
        try self.a.str_u32(.x2, r_ctx, jc.off_nasg);
        try self.push_cold_at(.tier_b_action, j_dup, abs_pc, rel);
    }

    fn emit_assign_set_add_dyn(
        self: *JitCompiler,
        sc: *const PackedSchema,
        vi: u16,
        is_del: bool,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and vi < sc.n_vars);
        assert(self.tos_depth == 0 and vi < 64);
        const univ = sc.bitset_univ_of_var(vi) orelse {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        };
        if (univ.perm_to_bit.len == 0) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        }
        const bit: u64 = @as(u64, 1) << @intCast(vi);
        try self.a.mov_ri64(.x1, bit);
        try self.a.ldr_u64(.x6, r_ctx, jc.off_nmask);
        try self.a.tst_rr64(.x6, .x1);
        const j1 = try self.a.b_cond_placeholder(.ne);
        try self.a.ldr_u32(.x0, r_sp, -4);
        try self.emit_cmp_u32(.x0, @intCast(univ.perm_to_bit.len));
        const j2 = try self.a.b_cond_placeholder(.cs);
        try self.a.mov_ri64(.x8, @intFromPtr(univ.perm_to_bit.ptr));
        try self.a.ldrh_reg_lsl1(.x2, .x8, .x0);
        try self.emit_cmp_u32(.x2, packed_row.BitsetUniv.bit_none);
        const j3 = try self.a.b_cond_placeholder(.eq);
        try self.a.sub_ri64(r_sp, r_sp, 4);
        try self.a.lsr_ri32(.x3, .x2, 5);
        try self.emit_alu_imm(.add32, .x3, .x3, sc.var_slot_start[vi]);
        try self.a.mov_ri32(.x9, 31);
        try self.a.and_rr32(.x2, .x2, .x9);
        try self.a.mov_ri32(.x4, 1);
        try self.a.lsl_rr32(.x4, .x4, .x2);
        try self.a.ldr_reg32_lsl2(.x5, r_cur, .x3);
        if (is_del) {
            try self.a.bic_rr32(.x7, .x5, .x4);
        } else {
            try self.a.orr_rr32(.x7, .x5, .x4);
        }
        try self.a.cmp_rr32(.x5, .x7);
        const j_same = try self.a.b_cond_placeholder(.eq);
        try self.emit_ensure_nxt_copied();
        try self.a.str_reg32_lsl2(.x7, r_nxtp, .x3);
        self.a.patch_cond(j_same);
        try self.a.orr_rr64(.x6, .x6, .x1);
        try self.a.str_u64(.x6, r_ctx, jc.off_nmask);
        try self.a.ldr_u32(.x2, r_ctx, jc.off_nasg);
        try self.a.ldr_u64(.x3, r_ctx, jc.off_trail);
        try self.a.mov_ri32(.x4, vi);
        try self.a.strb_reg(.x4, .x3, .x2);
        try self.a.add_ri32(.x2, .x2, 1);
        try self.a.str_u32(.x2, r_ctx, jc.off_nasg);
        for ([_]u32{ j1, j2, j3 }) |jp| {
            try self.push_cold_at(.tier_b_action, jp, abs_pc, rel);
        }
    }

    pub fn emit_assign_nxt_rec(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and inst.flags >= 1 and inst.flags <= 16);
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
        if (!jc.resolve_compound_leaf_slots(
            self,
            sc,
            sc.var_roots[vi],
            true,
            inst.b,
            n,
            &rel_slots,
        )) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        }
        const bit: u64 = @as(u64, 1) << @intCast(vi);
        const start_b: u32 = @as(u32, sc.var_slot_start[vi]) * 4;
        try self.a.mov_ri64(.x3, bit);
        try self.a.ldr_u64(.x4, r_ctx, jc.off_nmask);
        try self.a.tst_rr64(.x4, .x3);
        try self.push_cold_at(.tier_b_action, try self.a.b_cond_placeholder(.ne), abs_pc, rel);
        try self.emit_ensure_nxt_copied();
        try self.emit_alu_imm(.add64, .x8, r_nxtp, start_b);
        try self.emit_intern_rec_leaves(
            rel_slots[0..n],
            .tier_a_intern_assign_rec,
            abs_pc,
            rel,
            vi,
            start_b,
        );
        try self.a.sub_ri64(r_sp, r_sp, @intCast(n * 4));
        try self.emit_mark_var_assigned(vi);
    }

    fn emit_mark_var_assigned(self: *JitCompiler, vi: u16) error{OutOfMemory}!void {
        assert(vi < 64 and self.code.len > 0);
        assert(self.a.pos() > 0);
        try self.a.mov_ri64(.x3, @as(u64, 1) << @intCast(vi));
        try self.a.ldr_u64(.x4, r_ctx, jc.off_nmask);
        try self.a.orr_rr64(.x4, .x4, .x3);
        try self.a.str_u64(.x4, r_ctx, jc.off_nmask);
        try self.a.ldr_u32(.x2, r_ctx, jc.off_nasg);
        try self.a.ldr_u64(.x5, r_ctx, jc.off_trail);
        try self.a.mov_ri32(.x6, vi);
        try self.a.strb_reg(.x6, .x5, .x2);
        try self.a.add_ri32(.x2, .x2, 1);
        try self.a.str_u32(.x2, r_ctx, jc.off_nasg);
    }

    fn emit_assign_nxt_unpacked(
        self: *JitCompiler,
        vi: u16,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.schema == null);
        if (vi >= general_ir.max_mask_vars) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        }
        try self.flush_to_max(1);
        const tos_in = self.tos_depth;
        try self.a.ldr_u64(.x8, r_ctx, jc.off_nxtb);
        try self.a.ldr_u32(.x1, .x8, @as(i32, vi) * 4);
        try self.a.cmn_ri32(.x1, 1);
        const j_dup = try self.a.b_cond_placeholder(.ne);
        if (tos_in == 0) {
            try self.a.ldr_u32_pre(.x0, r_sp, -4);
            try self.a.str_u32(.x0, .x8, @as(i32, vi) * 4);
        } else {
            try self.a.str_u32(r_tos0, .x8, @as(i32, vi) * 4);
            self.tos_depth = 0;
        }
        try self.a.ldr_u32(.x2, r_ctx, jc.off_nasg);
        try self.a.ldr_u64(.x5, r_ctx, jc.off_trail);
        try self.a.mov_ri32(.x6, vi);
        try self.a.strb_reg(.x6, .x5, .x2);
        try self.a.add_ri32(.x2, .x2, 1);
        try self.a.str_u32(.x2, r_ctx, jc.off_nasg);
        try self.cold(.tier_b_action, j_dup, abs_pc, rel, .{ .tos_in = tos_in });
        assert(self.tos_depth == 0);
    }

    fn emit_assign_nxt_leaf(
        self: *JitCompiler,
        sc: *const PackedSchema,
        vi: u16,
        dup_cold: ColdKind,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and vi < sc.n_vars and vi < 64);
        assert(sc.nodes[sc.var_roots[vi]].kind == .leaf);
        try self.flush_to_max(1);
        const tos_in = self.tos_depth;
        const bit: u64 = @as(u64, 1) << @intCast(vi);
        try self.a.mov_ri64(.x3, bit);
        try self.a.ldr_u64(.x4, r_ctx, jc.off_nmask);
        try self.a.tst_rr64(.x4, .x3);
        const j_dup = try self.a.b_cond_placeholder(.ne);
        try self.tos_load_1(.x0);
        try self.a.ldr_u32(.x2, r_ctx, jc.off_p2l_len);
        try self.a.cmp_rr32(.x0, .x2);
        const j1 = try self.a.b_cond_placeholder(.cs);
        try self.a.ldr_u64(.x5, r_ctx, jc.off_p2l_ptr);
        try self.a.ldr_reg32_lsl2(.x1, .x5, .x0);
        try self.a.cmn_ri32(.x1, 1);
        const j2 = try self.a.b_cond_placeholder(.eq);
        const store_pos = self.a.pos();
        try self.tos_pop_1_commit();
        const slot_b: i32 = @as(i32, sc.var_slot_start[vi]) * 4;
        try self.a.ldr_u32(.x2, r_cur, slot_b);
        try self.a.cmp_rr32(.x1, .x2);
        const j_same = try self.a.b_cond_placeholder(.eq);
        try self.emit_ensure_nxt_copied();
        try self.a.str_u32(.x1, r_nxtp, slot_b);
        self.a.patch_cond(j_same);
        try self.a.mov_ri64(.x3, bit);
        try self.a.ldr_u64(.x4, r_ctx, jc.off_nmask);
        try self.a.orr_rr64(.x4, .x4, .x3);
        try self.a.str_u64(.x4, r_ctx, jc.off_nmask);
        try self.a.ldr_u32(.x2, r_ctx, jc.off_nasg);
        try self.a.ldr_u64(.x5, r_ctx, jc.off_trail);
        try self.a.mov_ri32(.x6, vi);
        try self.a.strb_reg(.x6, .x5, .x2);
        try self.a.add_ri32(.x2, .x2, 1);
        try self.a.str_u32(.x2, r_ctx, jc.off_nasg);
        try self.cold(dup_cold, j_dup, abs_pc, rel, .{ .tos_in = tos_in });
        for ([_]u32{ j1, j2 }) |jp| {
            try self.cold(.tier_a_intern_assign, jp, abs_pc, rel, .{
                .resume_pos = store_pos,
                .aux = vi,
                .tos_in = tos_in,
            });
        }
        assert(self.tos_depth == 0);
    }

    pub fn emit_assign_nxt(
        self: *JitCompiler,
        vi: u16,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.unit_base + rel == abs_pc);
        const sc = self.schema orelse return self.emit_assign_nxt_unpacked(vi, abs_pc, rel);
        if (vi >= sc.n_vars or vi >= 64 or sc.nodes[sc.var_roots[vi]].kind != .leaf) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        }
        return self.emit_assign_nxt_leaf(sc, vi, .tier_b_action, abs_pc, rel);
    }

    fn emit_fill_cp_header(
        self: *JitCompiler,
        cp_reg: a64.Reg,
        kind: u8,
        alt_pc: u32,
    ) error{OutOfMemory}!void {
        assert(cp_reg != .x9 and cp_reg != .sp_zr);
        assert(self.code.len > 0 and self.tos_depth == 0);
        // Only clobbers x9!
        if (kind == 0) {
            try self.a.strb_u(a64.xzr, cp_reg, jc.cp_off_kind);
        } else {
            try self.a.mov_ri32(.x9, kind);
            try self.a.strb_u(.x9, cp_reg, jc.cp_off_kind);
        }
        try self.a.mov_ri32(.x9, alt_pc);
        try self.a.str_u32(.x9, cp_reg, jc.cp_off_alt);
        try self.a.ldr_u32(.x9, r_ctx, jc.off_nasg);
        try self.a.str_u32(.x9, cp_reg, jc.cp_off_trail);
        try self.a.sub_rr64(.x9, r_sp, r_sbase);
        try self.a.lsr_ri32(.x9, .x9, 2);
        try self.a.strh_u(.x9, cp_reg, jc.cp_off_sp);
        try self.a.ldr_u32(.x9, r_ctx, jc.off_lp);
        try self.a.strh_u(.x9, cp_reg, jc.cp_off_lp);
        try self.a.ldr_u32(.x9, r_ctx, jc.off_bp);
        try self.a.strh_u(.x9, cp_reg, jc.cp_off_bp);
        try self.a.ldr_u32(.x9, r_ctx, jc.off_ep);
        try self.a.strh_u(.x9, cp_reg, jc.cp_off_ep);
        try self.a.ldr_u32(.x9, r_ctx, jc.off_tp);
        try self.a.strh_u(.x9, cp_reg, jc.cp_off_tp);
    }

    fn emit_cp_addr_x1(self: *JitCompiler, cp_idx_reg: a64.Reg) error{OutOfMemory}!void {
        assert(cp_idx_reg != .x1 and cp_idx_reg != .x9 and cp_idx_reg != .x10);
        assert(self.code.len > 0);
        try self.a.mov_ri32(.x9, @intCast(jc.cp_size));
        try self.a.mul64(.x1, cp_idx_reg, .x9);
        try self.a.ldr_u64(.x10, r_ctx, jc.off_vm);
        try self.emit_alu_imm(.add64, .x10, .x10, jc.vm_off_cps);
        try self.a.add_rr64(.x1, .x1, .x10);
    }

    pub fn emit_choice_disj(
        self: *JitCompiler,
        target_rel: u16,
        abs_pc: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and target_rel < self.unit_len);
        assert(self.tos_depth == 0);
        try self.a.ldr_u32(.x0, r_ctx, jc.off_cp);
        try self.a.cmp_ri32(.x0, 64);
        try self.emit_b_cond_far(.cs, self.exit_fallback_pos);
        try self.emit_cp_addr_x1(.x0);
        try self.emit_fill_cp_header(.x1, 0, self.unit_base + target_rel);
        try self.a.add_ri32(.x0, .x0, 1);
        try self.a.str_u32(.x0, r_ctx, jc.off_cp);
    }

    fn emit_choice_iter_intv(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        j_intv: u32,
    ) error{OutOfMemory}![3]u32 {
        assert(abs_pc < self.code.len and j_intv < self.a.pos());
        assert(self.tos_depth == 0);
        self.a.patch_cond(j_intv);
        try self.a.ldr_u64(.x0, .x8, jc.entry_off_i);
        try self.a.ldr_u32(.x2, .x8, jc.entry_off_a);
        try self.a.ldr_u32(.x3, .x8, jc.entry_off_b);
        try self.a.lsl_ri64(.x3, .x3, 32);
        try self.a.orr_rr64(.x2, .x2, .x3);
        try self.a.cmp_rr64(.x2, .x0);
        const j_empty2 = try self.a.b_cond_placeholder(.lt);
        try self.a.add_ri64(.x3, .x0, 1024);
        try self.a.cmp_ri64(.x3, jc.small_int_count);
        const j_slow = try self.a.b_cond_placeholder(.cs);
        try self.a.sub_ri64(r_sp, r_sp, 4);
        try self.a.add_ri32(.x4, .x0, jc.small_int_zero);
        try self.a.ldr_u64(.x5, r_ctx, jc.off_all_loc);
        try self.a.str_u32(.x4, .x5, @as(i32, inst.a) * 4);
        try self.a.cmp_rr64(.x0, .x2);
        const j_single = try self.a.b_cond_placeholder(.ge);
        try self.a.ldr_u32(.x5, r_ctx, jc.off_cp);
        try self.a.cmp_ri32(.x5, 64);
        try self.emit_b_cond_far(.cs, self.exit_fallback_pos);
        try self.emit_cp_addr_x1(.x5);
        try self.emit_fill_cp_header(.x1, 2, abs_pc + 1);
        try self.a.mov_ri32(.x9, inst.a);
        try self.a.strh_u(.x9, .x1, jc.cp_off_slot);
        try self.a.strb_u(a64.xzr, .x1, jc.cp_off_arity);
        try self.a.add_ri64(.x0, .x0, 1);
        try self.a.str_u64(.x0, .x1, jc.cp_off_cur_i);
        try self.a.str_u64(.x2, .x1, jc.cp_off_hi_i);
        try self.a.add_ri32(.x5, .x5, 1);
        try self.a.str_u32(.x5, r_ctx, jc.off_cp);
        self.a.patch_cond(j_single);
        return .{ j_empty2, j_slow, try self.a.b_placeholder() };
    }

    pub fn emit_choice_iter_init(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.tos_depth == 0);
        if (inst.flags != 0 or rel + 1 >= self.unit_len) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        }
        try self.a.ldr_u32(.x0, r_sp, -4);
        try self.a.mov_rr32(.x6, .x0);
        try self.emit_resolve_entry_x8_ids_x9();
        try self.a.ldrb_u(.x2, .x8, jc.entry_off_tag);
        try self.a.cmp_ri32(.x2, jc.tag_interval);
        const j_intv = try self.a.b_cond_placeholder(.eq);
        try self.a.cmp_ri32(.x2, jc.tag_set_enum);
        const j2 = try self.a.b_cond_placeholder(.ne);
        try self.a.ldr_u32(.x2, .x8, jc.entry_off_b);
        const j3 = try self.a.cbnz_placeholder(false, .x2);
        try self.a.ldr_u32(.x3, .x8, jc.entry_off_n);
        const j_empty1 = try self.a.cbz_placeholder(false, .x3);
        try self.a.sub_ri64(r_sp, r_sp, 4);
        try self.a.ldr_u32(.x2, .x8, jc.entry_off_a);
        try self.a.ldr_reg32_lsl2(.x4, .x9, .x2);
        try self.a.ldr_u64(.x5, r_ctx, jc.off_all_loc);
        try self.a.str_u32(.x4, .x5, @as(i32, inst.a) * 4);
        try self.a.cmp_ri32(.x3, 1);
        const j_single1 = try self.a.b_cond_placeholder(.ls);
        try self.a.ldr_u32(.x5, r_ctx, jc.off_cp);
        try self.a.cmp_ri32(.x5, 64);
        try self.emit_b_cond_far(.cs, self.exit_fallback_pos);
        try self.emit_cp_addr_x1(.x5);
        try self.emit_fill_cp_header(.x1, 1, abs_pc + 1);
        try self.a.mov_ri32(.x9, inst.a);
        try self.a.strh_u(.x9, .x1, jc.cp_off_slot);
        try self.a.strb_u(a64.xzr, .x1, jc.cp_off_arity);
        try self.a.str_u32(.x6, .x1, jc.cp_off_set_c);
        try self.a.mov_ri32(.x9, 1);
        try self.a.str_u32(.x9, .x1, jc.cp_off_idx);
        try self.a.str_u32(.x3, .x1, jc.cp_off_len);
        try self.a.add_ri32(.x5, .x5, 1);
        try self.a.str_u32(.x5, r_ctx, jc.off_cp);
        self.a.patch_cond(j_single1);
        const j_done1 = try self.a.b_placeholder();

        const iv = try self.emit_choice_iter_intv(inst, abs_pc, j_intv);
        self.a.patch_cond(j_empty1);
        self.a.patch_cond(iv[0]);
        try self.a.sub_ri64(r_sp, r_sp, 4);
        try self.push_cold_at(.guard_fail, try mac_a64.jmp(&self.a), abs_pc, rel);
        self.a.patch_b(j_done1);
        self.a.patch_b(iv[2]);
        for ([_]u32{ j2, j3, iv[1] }) |jp| {
            try self.push_cold_at(.tier_b_action, jp, abs_pc, rel);
        }
    }

    fn emit_choice_iter_bitset_push_cp(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc + 1 < self.code.len and self.exit_fallback_pos > 0);
        assert(self.tos_depth == 0);
        // Input: w6 = next_bit index.
        try self.a.ldr_u32(.x5, r_ctx, jc.off_cp);
        try self.a.cmp_ri32(.x5, 64);
        try self.emit_b_cond_far(.cs, self.exit_fallback_pos);
        try self.emit_cp_addr_x1(.x5);
        try self.emit_fill_cp_header(.x1, 3, abs_pc + 1);
        try self.a.mov_ri32(.x9, inst.a);
        try self.a.strh_u(.x9, .x1, jc.cp_off_slot);
        try self.a.strb_u(a64.xzr, .x1, jc.cp_off_arity);
        try self.a.mov_ri32(.x9, inst.b);
        try self.a.str_u32(.x9, .x1, jc.cp_off_set_c);
        try self.a.str_u32(.x6, .x1, jc.cp_off_idx);
        try self.a.add_ri32(.x5, .x5, 1);
        try self.a.str_u32(.x5, r_ctx, jc.off_cp);
    }

    pub fn emit_choice_iter_bitset(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.tos_depth == 0);
        const sc = self.schema orelse {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        };
        const pc = self.pcode orelse {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        };
        if (inst.flags != 0 or rel + 1 >= self.unit_len or inst.b >= pc.bitset_descs.len) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        }
        const desc = pc.bitset_descs[inst.b];
        const univ = sc.bitset_univ_of_var(desc.vi) orelse {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        };
        const bnd = jc.bitset_mask_bounds(pc, sc, inst.b);
        if (bnd.lo >= bnd.hi) {
            try self.push_cold_at(.guard_fail, try mac_a64.jmp(&self.a), abs_pc, rel);
            return;
        }
        if (bnd.lo + 1 == bnd.hi and @as(usize, bnd.lo) * 32 < univ.elems.len) {
            const slot_b: i32 = (@as(i32, sc.var_slot_start[desc.vi]) +
                @as(i32, @intCast(bnd.lo))) * 4;
            try self.a.ldr_u32(.x0, r_cur, slot_b);
            if (bnd.single_mask != 0xFFFF_FFFF) {
                try self.a.mov_ri32(.x9, bnd.single_mask);
                try self.a.and_rr32(.x0, .x0, .x9);
            }
            const j_empty = try self.a.cbz_placeholder(false, .x0);
            try self.push_cold_at(.guard_fail, j_empty, abs_pc, rel);
            try self.a.rbit64(.x1, .x0);
            try self.a.clz64(.x1, .x1);
            const eptr = @intFromPtr(univ.elems.ptr) + @as(usize, bnd.lo) * 32 * @sizeOf(ValueId);
            try self.a.mov_ri64(.x8, eptr);
            try self.a.ldr_reg32_lsl2(.x2, .x8, .x1);
            try self.a.ldr_u64(.x5, r_ctx, jc.off_all_loc);
            try self.a.str_u32(.x2, .x5, @as(i32, inst.a) * 4);
            try self.a.sub_ri32(.x3, .x0, 1);
            try self.a.and_rr32(.x0, .x0, .x3);
            const j_single = try self.a.cbz_placeholder(false, .x0);
            try self.a.rbit64(.x6, .x0);
            try self.a.clz64(.x6, .x6);
            if (bnd.lo > 0) try self.emit_alu_imm(.add32, .x6, .x6, bnd.lo * 32);
            try self.emit_choice_iter_bitset_push_cp(inst, abs_pc);
            self.a.patch_cond(j_single);
            return;
        }
        try self.a.mov_ri32(.x0, inst.b);
        try self.a.mov_ri32(.x1, bnd.lo * 32);
        try self.a.bl_to(self.shared_next_bitset_pos);
        try self.a.cmp_ri32(.x0, 0);
        const j_empty = try self.a.b_cond_placeholder(.mi);
        try self.push_cold_at(.guard_fail, j_empty, abs_pc, rel);
        try self.a.ldr_u64(.x5, r_ctx, jc.off_all_loc);
        try self.a.str_u32(.x2, .x5, @as(i32, inst.a) * 4);
        try self.a.add_ri32(.x1, .x0, 1);
        try self.a.mov_ri32(.x0, inst.b);
        try self.a.bl_to(self.shared_next_bitset_pos);
        try self.a.cmp_ri32(.x0, 0);
        const j_single = try self.a.b_cond_placeholder(.mi);
        try self.a.mov_rr32(.x6, .x0);
        try self.emit_choice_iter_bitset_push_cp(inst, abs_pc);
        self.a.patch_cond(j_single);
    }

    fn emit_emit_action_finish(self: *JitCompiler, abs_pc: u32) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and self.exit_action_done_pos > 0);
        assert(self.shared_guard_fail_pos > 0);
        try self.a.ldr_u32(.x0, r_ctx, jc.off_cp);
        try self.a.ldr_u32(.x2, r_ctx, jc.off_nvars);
        try self.a.ldr_u64(.x3, r_ctx, jc.off_vm);
        try self.emit_alu_imm(.add64, .x3, .x3, jc.vm_off_cps);
        try self.a.mov_ri32(.x4, @intCast(jc.cp_size));
        const drop_lp = self.a.pos();
        const j_done = try self.a.cbz_placeholder(false, .x0);
        try self.a.sub_ri32(.x5, .x0, 1);
        try self.a.mul64(.x6, .x5, .x4);
        try self.a.add_rr64(.x6, .x6, .x3);
        try self.a.ldr_u32(.x7, .x6, jc.cp_off_trail);
        try self.a.cmp_rr32(.x2, .x7);
        const j_bt = try self.a.b_cond_placeholder(.ne);
        try self.a.mov_rr32(.x0, .x5);
        try self.a.b_to(drop_lp);
        self.a.patch_cond(j_done);
        try self.a.str_u32(.x0, r_ctx, jc.off_cp);
        try self.a.b_to(self.exit_action_done_pos);
        self.a.patch_cond(j_bt);
        try self.a.str_u32(.x0, r_ctx, jc.off_cp);
        try self.a.mov_ri32(.x1, abs_pc);
        try self.a.b_to(self.shared_guard_fail_pos);
    }

    fn emit_emit_action_enabled(
        self: *JitCompiler,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.exit_epilogue_pos > 0 and self.shared_guard_fail_pos > 0);
        try self.a.ldr_u32(.x0, r_ctx, jc.off_en_mode);
        const j_tb1 = try self.a.cbz_placeholder(false, .x0);
        try self.a.cmp_ri32(.x0, 2);
        const j_plain = try self.a.b_cond_placeholder(.eq);
        try self.a.ldr_u32(.x0, r_ctx, jc.off_nasg);
        try self.a.ldr_u32(.x1, r_ctx, jc.off_nvars);
        try self.a.cmp_rr32(.x0, .x1);
        const j_tb2 = try self.a.b_cond_placeholder(.ne);
        try self.a.ldr_u32(.x0, r_ctx, jc.off_ncopied);
        const j_stut0 = try self.a.cbz_placeholder(false, .x0);
        try self.a.ldr_u32(.x1, r_ctx, jc.off_stride);
        const j_stut1 = try self.a.cbz_placeholder(false, .x1);
        try self.a.mov_ri32(.x2, 0);
        const cmp_lp = self.a.pos();
        try self.a.ldr_reg32_lsl2(.x3, r_cur, .x2);
        try self.a.ldr_reg32_lsl2(.x4, r_nxtp, .x2);
        try self.a.cmp_rr32(.x3, .x4);
        const j_changed = try self.a.b_cond_placeholder(.ne);
        try self.a.add_ri32(.x2, .x2, 1);
        try self.a.cmp_rr32(.x2, .x1);
        try self.a.b_cond_to(.cc, cmp_lp);
        self.a.patch_cond(j_stut0);
        self.a.patch_cond(j_stut1);
        try self.a.ldr_u32(.x0, r_ctx, jc.off_cp);
        try self.emit_cb_far(false, false, .x0, self.exit_action_done_pos);
        try self.a.mov_ri32(.x1, abs_pc);
        try self.a.b_to(self.shared_guard_fail_pos);
        self.a.patch_cond(j_plain);
        self.a.patch_cond(j_changed);
        try self.a.mov_ri32(.x0, rt.out_bool);
        try self.a.str_u32(.x0, r_ctx, jc.off_otag);
        try self.a.mov_ri32(.x0, 1);
        try self.a.str_u32(.x0, r_ctx, jc.off_oval);
        try self.a.b_to(self.exit_epilogue_pos);
        try self.push_cold_at(.tier_b_action, j_tb1, abs_pc, rel);
        try self.push_cold_at(.tier_b_action, j_tb2, abs_pc, rel);
    }

    pub fn emit_emit_action(self: *JitCompiler, abs_pc: u32, rel: u32) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.tos_depth == 0);
        const sc = self.schema orelse {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        };
        try self.a.ldr_u64(.x0, r_ctx, jc.off_orows);
        const j_no_emit = try self.a.cbz_placeholder(true, .x0);
        try self.a.ldr_u32(.x1, r_ctx, jc.off_nasg);
        try self.a.ldr_u32(.x2, r_ctx, jc.off_nvars);
        try self.a.cmp_rr32(.x1, .x2);
        const j_incomp = try self.a.b_cond_placeholder(.ne);
        try self.a.ldr_u32(.x3, r_ctx, jc.off_stride);
        try self.a.ldr_u64(.x4, .x0, jc.al_off_len);
        try self.a.add_rr64(.x5, .x4, .x3);
        try self.a.ldr_u64(.x6, .x0, jc.al_off_cap);
        try self.a.cmp_rr64(.x5, .x6);
        const j_grow1 = try self.a.b_cond_placeholder(.hi);
        try self.a.ldr_u64(.x1, r_ctx, jc.off_acts);
        try self.a.ldr_u64(.x7, .x1, jc.al_off_len);
        try self.a.ldr_u64(.x6, .x1, jc.al_off_cap);
        try self.a.cmp_rr64(.x7, .x6);
        const j_grow2 = try self.a.b_cond_placeholder(.cs);
        try self.a.ldr_u64(.x8, .x0, jc.al_off_ptr);
        try self.a.add_rr64_sh(.x8, .x8, .x4, .lsl, 2);
        try self.a.ldr_u32(.x9, r_ctx, jc.off_ncopied);
        try self.a.cmp_ri32(.x9, 0);
        try self.a.csel64(.x2, r_cur, r_nxtp, .eq);
        try self.emit_copy_slots_u32(.x8, .x2, sc.total_slots);
        try self.a.str_u64(.x5, .x0, jc.al_off_len);
        try self.a.ldr_u64(.x8, .x1, jc.al_off_ptr);
        try self.a.ldr_u32(.x9, r_ctx, jc.off_actid);
        try self.a.str_reg32_lsl2(.x9, .x8, .x7);
        try self.a.add_ri64(.x7, .x7, 1);
        try self.a.str_u64(.x7, .x1, jc.al_off_len);
        try self.emit_emit_action_finish(abs_pc);
        self.a.patch_cond(j_no_emit);
        try self.emit_emit_action_enabled(abs_pc, rel);
        for ([_]u32{ j_incomp, j_grow1, j_grow2 }) |jp| {
            try self.push_cold_at(.tier_b_action, jp, abs_pc, rel);
        }
    }

    // ---------------------------------------------------------------- loops, calls & thunks

    pub fn emit_loop_op(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.unit_base + rel == abs_pc);
        try self.flush_tos();
        switch (inst.op) {
            .quant_init => try self.emit_quant_init(inst, abs_pc, rel, .quant),
            .iter_push => try self.emit_quant_init(inst, abs_pc, rel, .iter),
            .choose_init => try self.emit_quant_init(inst, abs_pc, rel, .choose),
            .quant_init_bitset => try self.emit_quant_init_bitset(inst, abs_pc, rel, true),
            .iter_push_bitset => try self.emit_quant_init_bitset(inst, abs_pc, rel, false),
            .quant_next => try self.emit_quant_next(inst, abs_pc, rel, .quant),
            .iter_next => try self.emit_quant_next(inst, abs_pc, rel, .iter),
            .choose_next => try self.emit_quant_next(inst, abs_pc, rel, .choose),
            else => unreachable,
        }
    }

    fn emit_zero_lf_flags(
        self: *JitCompiler,
        lf_reg: a64.Reg,
        is_intv: u8,
        is_bs: u8,
        is_fa: u8,
    ) error{OutOfMemory}!void {
        assert(is_intv <= 1 and is_bs <= 1 and is_fa <= 1);
        assert(lf_reg != .sp_zr);
        try self.a.mov_ri32(.x9, is_intv);
        try self.a.strb_u(.x9, lf_reg, jc.lf_off_intv);
        try self.a.mov_ri32(.x9, is_bs);
        try self.a.strb_u(.x9, lf_reg, jc.lf_off_bitset);
        try self.a.strb_u(a64.xzr, lf_reg, jc.lf_off_pair);
        try self.a.strb_u(a64.xzr, lf_reg, jc.lf_off_seq);
        try self.a.strb_u(a64.xzr, lf_reg, jc.lf_off_seq_rev);
        try self.a.strb_u(a64.xzr, lf_reg, jc.lf_off_fcn_dom);
        try self.a.strb_u(a64.xzr, lf_reg, jc.lf_off_rec_dom);
        try self.a.mov_ri32(.x9, is_fa);
        try self.a.strb_u(.x9, lf_reg, jc.lf_off_forall);
        try self.a.strb_u(a64.xzr, lf_reg, jc.lf_off_arity);
    }

    fn emit_loop_empty_exit(
        self: *JitCompiler,
        mode: LoopMode,
        is_fa: u8,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(is_fa <= 1 and self.tos_depth == 0);
        switch (mode) {
            .quant => {
                try self.a.mov_ri32(.x9, is_fa);
                try self.a.str_u32(.x9, r_sp, -4);
                try self.emit_jump_to_rel(rel, inst.b);
            },
            .iter => {
                try self.a.sub_ri64(r_sp, r_sp, 4);
                try self.emit_jump_to_rel(rel, inst.b);
            },
            .choose => try self.push_cold_at(
                .eval_failed,
                try mac_a64.jmp(&self.a),
                abs_pc,
                rel,
            ),
        }
    }

    fn emit_domain_loop_tuple(
        self: *JitCompiler,
        inst: Inst,
        is_fa: u8,
        j_tup: u32,
    ) error{OutOfMemory}![2]u32 {
        assert(j_tup < self.a.pos() and is_fa <= 1);
        assert(self.tos_depth == 0);
        self.a.patch_cond(j_tup);
        try self.a.ldr_u32(.x2, .x8, jc.entry_off_n);
        const j_empty2 = try self.a.cbz_placeholder(false, .x2);
        try self.a.sub_ri64(r_sp, r_sp, 4);
        try self.a.mov_ri32(.x4, jc.small_int_zero + 1);
        try self.a.str_u32(.x4, r_loc, @as(i32, inst.a) * 4);
        try self.a.mov_ri64(.x1, 1);
        try self.emit_push_loop_frame(true, inst.a, is_fa);
        return .{ j_empty2, try self.a.b_placeholder() };
    }

    fn emit_domain_loop_init(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
        mode: LoopMode,
        is_fa: u8,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(is_fa <= 1 and self.tos_depth == 0);
        try self.a.ldr_u32(.x5, r_ctx, jc.off_lp);
        try self.a.cmp_ri32(.x5, @intCast(general_ir.max_vm_loops));
        const m0 = try self.a.b_cond_placeholder(.cs);
        try self.a.ldr_u32(.x0, r_sp, -4);
        try self.a.mov_rr32(.x6, .x0);
        try self.emit_resolve_entry_x8_ids_x9();
        try self.a.ldrb_u(.x1, .x8, jc.entry_off_tag);
        try self.a.cmp_ri32(.x1, jc.tag_tuple);
        const j_tup = try self.a.b_cond_placeholder(.eq);
        try self.a.cmp_ri32(.x1, jc.tag_fcn);
        const m1 = try self.a.b_cond_placeholder(.ne);
        try self.a.ldrb_u(.x1, .x8, jc.entry_off_deep);
        const m2 = try self.a.cbz_placeholder(false, .x1);
        try self.a.ldr_u32(.x2, .x8, jc.entry_off_n);
        const j_empty1 = try self.a.cbz_placeholder(false, .x2);
        try self.a.sub_ri64(r_sp, r_sp, 4);
        try self.a.ldr_u32(.x3, .x8, jc.entry_off_a);
        try self.a.ldr_reg32_lsl2(.x4, .x9, .x3);
        try self.a.str_u32(.x4, r_loc, @as(i32, inst.a) * 4);
        try self.emit_push_loop_frame(false, inst.a, is_fa);
        try self.a.mov_ri32(.x9, 1);
        try self.a.strb_u(.x9, .x3, jc.lf_off_fcn_dom);
        const j_done1 = try self.a.b_placeholder();

        const tup_j = try self.emit_domain_loop_tuple(inst, is_fa, j_tup);
        self.a.patch_cond(j_empty1);
        self.a.patch_cond(tup_j[0]);
        try self.emit_loop_empty_exit(mode, is_fa, inst, abs_pc, rel);
        self.a.patch_b(j_done1);
        self.a.patch_b(tup_j[1]);
        for ([_]u32{ m0, m1, m2 }) |jp| {
            try self.push_cold_at(.tier_b_loop, jp, abs_pc, rel);
        }
    }

    fn emit_quant_init_bitset(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
        is_quant: bool,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.tos_depth == 0);
        const sc = self.schema orelse {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_loop), abs_pc);
        };
        const pc = self.pcode orelse {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_loop), abs_pc);
        };
        const is_fa: u8 = if (is_quant) (inst.flags & 1) else 0;
        const arity: u8 = if (is_quant) (inst.flags >> 1) else inst.flags;
        if (arity != 0 or inst.b >= self.unit_len or inst.c >= pc.bitset_descs.len) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_loop), abs_pc);
        }
        const desc = pc.bitset_descs[inst.c];
        if (sc.bitset_univ_of_var(desc.vi) == null) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_loop), abs_pc);
        }
        try self.a.ldr_u32(.x5, r_ctx, jc.off_lp);
        try self.a.cmp_ri32(.x5, @intCast(general_ir.max_vm_loops));
        try self.push_cold_at(.tier_b_loop, try self.a.b_cond_placeholder(.cs), abs_pc, rel);
        const bnd = jc.bitset_mask_bounds(pc, sc, inst.c);
        if (bnd.lo >= bnd.hi) {
            if (is_quant) {
                try self.a.mov_ri32(.x9, is_fa);
                try self.a.str_u32_post(.x9, r_sp, 4);
            }
            try self.emit_jump_to_rel(rel, inst.b);
            return;
        }
        try self.a.mov_ri32(.x0, inst.c);
        try self.a.mov_ri32(.x1, bnd.lo * 32);
        try self.a.bl_to(self.shared_next_bitset_pos);
        try self.a.cmp_ri32(.x0, 0);
        const j_ne = try self.a.b_cond_placeholder(.pl);
        if (is_quant) {
            try self.a.mov_ri32(.x9, is_fa);
            try self.a.str_u32_post(.x9, r_sp, 4);
        }
        try self.emit_jump_to_rel(rel, inst.b);
        self.a.patch_cond(j_ne);
        try self.a.str_u32(.x2, r_loc, @as(i32, inst.a) * 4);
        try self.a.mov_ri32(.x9, @intCast(jc.lf_size));
        try self.a.mul64(.x3, .x5, .x9);
        try self.a.ldr_u64(.x4, r_ctx, jc.off_loops);
        try self.a.add_rr64(.x3, .x3, .x4);
        try self.emit_zero_lf_flags(.x3, 0, 1, is_fa);
        try self.a.ldr_u32(.x9, r_ctx, jc.off_lbase);
        try self.emit_alu_imm(.add32, .x9, .x9, inst.a);
        try self.a.strh_u(.x9, .x3, jc.lf_off_slot);
        try self.a.mov_ri32(.x9, inst.c);
        try self.a.str_u32(.x9, .x3, jc.lf_off_set_c);
        try self.a.str_u32(.x0, .x3, jc.lf_off_idx);
        try self.a.add_ri32(.x5, .x5, 1);
        try self.a.str_u32(.x5, r_ctx, jc.off_lp);
    }

    fn emit_quant_init_intv(
        self: *JitCompiler,
        inst: Inst,
        is_fa: u8,
        j_intv: u32,
    ) error{OutOfMemory}![3]u32 {
        assert(j_intv < self.a.pos() and is_fa <= 1);
        assert(self.tos_depth == 0);
        self.a.patch_cond(j_intv);
        try self.a.ldr_u64(.x1, .x8, jc.entry_off_i); // lo
        try self.a.ldr_u32(.x2, .x8, jc.entry_off_a);
        try self.a.ldr_u32(.x3, .x8, jc.entry_off_b);
        try self.a.lsl_ri64(.x3, .x3, 32);
        try self.a.orr_rr64(.x2, .x2, .x3); // hi
        try self.a.cmp_rr64(.x2, .x1);
        const j_empty2 = try self.a.b_cond_placeholder(.lt);
        try self.a.add_ri64(.x3, .x1, 1024);
        try self.a.cmp_ri64(.x3, jc.small_int_count);
        const m3 = try self.a.b_cond_placeholder(.cs);
        try self.a.sub_ri64(r_sp, r_sp, 4);
        try self.a.add_ri32(.x4, .x1, jc.small_int_zero);
        try self.a.str_u32(.x4, r_loc, @as(i32, inst.a) * 4);
        try self.emit_push_loop_frame(true, inst.a, is_fa);
        const j_done2 = try self.a.b_placeholder();
        return .{ j_empty2, m3, j_done2 };
    }

    fn emit_quant_init(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
        mode: LoopMode,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.tos_depth == 0);
        const is_dom = (inst.flags & jc.domain_loop_flag) != 0;
        const is_fa: u8 = if (mode == .quant) (inst.flags & 1) else 0;
        const raw_f: u8 = inst.flags & ~jc.domain_loop_flag;
        const arity: u8 = if (mode == .quant) (raw_f >> 1) else raw_f;
        if (arity != 0 or (mode != .choose and inst.b >= self.unit_len)) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_loop), abs_pc);
        }
        if (is_dom) return self.emit_domain_loop_init(inst, abs_pc, rel, mode, is_fa);
        try self.a.ldr_u32(.x5, r_ctx, jc.off_lp);
        try self.a.cmp_ri32(.x5, @intCast(general_ir.max_vm_loops));
        const m0 = try self.a.b_cond_placeholder(.cs);
        try self.a.ldr_u32(.x0, r_sp, -4);
        try self.a.mov_rr32(.x6, .x0); // save set ValueId
        try self.emit_resolve_entry_x8_ids_x9();
        try self.a.ldrb_u(.x1, .x8, jc.entry_off_tag);
        try self.a.cmp_ri32(.x1, jc.tag_interval);
        const j_intv = try self.a.b_cond_placeholder(.eq);
        try self.a.cmp_ri32(.x1, jc.tag_set_enum);
        const m1 = try self.a.b_cond_placeholder(.ne);
        try self.a.ldr_u32(.x1, .x8, jc.entry_off_b);
        const m2 = try self.a.cbnz_placeholder(false, .x1);
        try self.a.ldr_u32(.x2, .x8, jc.entry_off_n);
        const j_empty1 = try self.a.cbz_placeholder(false, .x2);
        try self.a.sub_ri64(r_sp, r_sp, 4);
        try self.a.ldr_u32(.x3, .x8, jc.entry_off_a);
        try self.a.ldr_reg32_lsl2(.x4, .x9, .x3);
        try self.a.str_u32(.x4, r_loc, @as(i32, inst.a) * 4);
        try self.emit_push_loop_frame(false, inst.a, is_fa);
        const j_done1 = try self.a.b_placeholder();

        const iv = try self.emit_quant_init_intv(inst, is_fa, j_intv);
        self.a.patch_cond(j_empty1);
        self.a.patch_cond(iv[0]);
        try self.emit_loop_empty_exit(mode, is_fa, inst, abs_pc, rel);
        self.a.patch_b(j_done1);
        self.a.patch_b(iv[2]);
        for ([_]u32{ m0, m1, m2, iv[1] }) |jp| {
            try self.push_cold_at(.tier_b_loop, jp, abs_pc, rel);
        }
    }

    /// Pushes a loop frame; x5 = lp, x3 returns &loops[lp]. `intv`: x1 = lo, x2 = hi; otherwise
    /// x6 = set_c, x2 = len.
    fn emit_push_loop_frame(
        self: *JitCompiler,
        comptime intv: bool,
        slot: u16,
        is_fa: u8,
    ) error{OutOfMemory}!void {
        assert(is_fa <= 1 and self.code.len > 0);
        assert(self.tos_depth == 0);
        try self.a.mov_ri32(.x9, @intCast(jc.lf_size));
        try self.a.mul64(.x3, .x5, .x9);
        try self.a.ldr_u64(.x4, r_ctx, jc.off_loops);
        try self.a.add_rr64(.x3, .x3, .x4);
        try self.emit_zero_lf_flags(.x3, @intFromBool(intv), 0, is_fa);
        try self.a.ldr_u32(.x9, r_ctx, jc.off_lbase);
        try self.emit_alu_imm(.add32, .x9, .x9, slot);
        try self.a.strh_u(.x9, .x3, jc.lf_off_slot);
        if (intv) {
            try self.a.str_u64(.x1, .x3, jc.lf_off_cur_i);
            try self.a.str_u64(.x2, .x3, jc.lf_off_hi_i);
        } else {
            try self.a.str_u32(.x6, .x3, jc.lf_off_set_c);
            try self.a.str_u32(a64.xzr, .x3, jc.lf_off_idx);
            try self.a.str_u32(.x2, .x3, jc.lf_off_len);
        }
        try self.a.add_ri32(.x5, .x5, 1);
        try self.a.str_u32(.x5, r_ctx, jc.off_lp);
    }

    fn emit_quant_next(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
        mode: LoopMode,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.tos_depth == 0);
        const loop_target: u32 = if (mode == .iter) inst.a else inst.b;
        if (inst.a >= self.unit_len or (mode != .iter and inst.b >= self.unit_len)) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_loop), abs_pc);
        }
        try self.a.ldr_u32(.x5, r_ctx, jc.off_lp);
        try self.a.sub_ri32(.x5, .x5, 1);
        try self.a.mov_ri32(.x9, @intCast(jc.lf_size));
        try self.a.mul64(.x6, .x5, .x9);
        try self.a.ldr_u64(.x4, r_ctx, jc.off_loops);
        try self.a.add_rr64(.x6, .x6, .x4); // x6 = &loops[lp - 1]
        if (mode == .quant or mode == .choose) {
            try self.a.ldr_u32(.x0, r_sp, -4);
            try self.a.cmp_ri32(.x0, 1);
            try self.push_cold_at(.eval_failed, try self.a.b_cond_placeholder(.hi), abs_pc, rel);
            if (mode == .quant) {
                try self.a.ldrb_u(.x1, .x6, jc.lf_off_forall);
                try self.a.cmp_rr32(.x0, .x1);
                const j_cont = try self.a.b_cond_placeholder(.eq);
                try self.a.str_u32(.x5, r_ctx, jc.off_lp);
                try self.emit_jump_to_rel(rel, inst.a);
                self.a.patch_cond(j_cont);
            } else {
                const j_false = try self.a.cbz_placeholder(false, .x0);
                try self.a.str_u32(.x5, r_ctx, jc.off_lp);
                try self.a.ldr_u32(.x0, r_loc, @as(i32, inst.c) * 4);
                try self.a.str_u32(.x0, r_sp, -4);
                try self.emit_jump_to_rel(rel, inst.a);
                self.a.patch_cond(j_false);
            }
        }
        try self.emit_quant_next_advance(loop_target, abs_pc, rel, mode);
    }

    fn emit_quant_next_tail(
        self: *JitCompiler,
        loop_target: u32,
        abs_pc: u32,
        rel: u32,
        mode: LoopMode,
        j_intv: u32,
        j_bs: u32,
        j_done1: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and loop_target < self.unit_len);
        assert(self.tos_depth == 0 and self.shared_next_bitset_pos > 0);
        const pop_more = mode == .quant or mode == .choose;
        self.a.patch_cond(j_intv);
        try self.a.ldr_u64(.x1, .x6, jc.lf_off_cur_i);
        try self.a.ldr_u64(.x2, .x6, jc.lf_off_hi_i);
        try self.a.cmp_rr64(.x1, .x2);
        const j_done2 = try self.a.b_cond_placeholder(.ge);
        try self.a.add_ri64(.x1, .x1, 1);
        try self.a.add_ri64(.x3, .x1, 1024);
        try self.a.cmp_ri64(.x3, jc.small_int_count);
        const m1 = try self.a.b_cond_placeholder(.cs);
        if (pop_more) try self.a.sub_ri64(r_sp, r_sp, 4);
        try self.a.str_u64(.x1, .x6, jc.lf_off_cur_i);
        try self.a.add_ri32(.x0, .x1, jc.small_int_zero);
        try self.a.ldrh_u(.x3, .x6, jc.lf_off_slot);
        try self.a.ldr_u64(.x4, r_ctx, jc.off_all_loc);
        try self.a.str_reg32_lsl2(.x0, .x4, .x3);
        try self.emit_jump_to_rel(rel, loop_target);

        self.a.patch_cond(j_bs);
        try self.a.ldr_u32(.x0, .x6, jc.lf_off_set_c);
        try self.a.ldr_u32(.x1, .x6, jc.lf_off_idx);
        try self.a.add_ri32(.x1, .x1, 1);
        try self.a.bl_to(self.shared_next_bitset_pos);
        try self.a.cmp_ri32(.x0, 0);
        const j_bs_done = try self.a.b_cond_placeholder(.mi);
        try self.a.str_u32(.x0, .x6, jc.lf_off_idx);
        try self.a.ldrh_u(.x3, .x6, jc.lf_off_slot);
        try self.a.ldr_u64(.x4, r_ctx, jc.off_all_loc);
        try self.a.str_reg32_lsl2(.x2, .x4, .x3);
        if (pop_more) try self.a.sub_ri64(r_sp, r_sp, 4);
        try self.emit_jump_to_rel(rel, loop_target);

        self.a.patch_cond(j_done1);
        self.a.patch_cond(j_done2);
        self.a.patch_cond(j_bs_done);
        try self.a.str_u32(.x5, r_ctx, jc.off_lp);
        if (mode == .quant) {
            try self.a.ldrb_u(.x0, .x6, jc.lf_off_forall);
            try self.a.str_u32(.x0, r_sp, -4);
        } else if (mode == .choose) {
            try self.push_cold_at(.eval_failed, try mac_a64.jmp(&self.a), abs_pc, rel);
        }
        try self.push_cold_at(.tier_b_loop, m1, abs_pc, rel);
    }

    fn emit_quant_next_advance(
        self: *JitCompiler,
        loop_target: u32,
        abs_pc: u32,
        rel: u32,
        mode: LoopMode,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and loop_target < self.unit_len);
        assert(self.tos_depth == 0);
        const pop_more = mode == .quant or mode == .choose;
        try self.a.ldrb_u(.x1, .x6, jc.lf_off_arity);
        const j_ar = try self.a.cbnz_placeholder(false, .x1);
        try self.a.ldrb_u(.x1, .x6, jc.lf_off_bitset);
        const j_bs = try self.a.cbnz_placeholder(false, .x1);
        try self.a.ldrb_u(.x1, .x6, jc.lf_off_intv);
        const j_intv = try self.a.cbnz_placeholder(false, .x1);
        try self.a.ldrb_u(.x1, .x6, jc.lf_off_seq);
        try self.a.ldrb_u(.x2, .x6, jc.lf_off_rec_dom);
        try self.a.orr_rr32(.x1, .x1, .x2);
        const j_oth = try self.a.cbnz_placeholder(false, .x1);
        // Set enum / pair / fcn_dom advance:
        try self.a.ldr_u32(.x1, .x6, jc.lf_off_idx);
        try self.a.add_ri32(.x1, .x1, 1);
        try self.a.ldr_u32(.x2, .x6, jc.lf_off_len);
        try self.a.cmp_rr32(.x1, .x2);
        const j_done1 = try self.a.b_cond_placeholder(.cs);
        try self.a.str_u32(.x1, .x6, jc.lf_off_idx);
        try self.a.ldr_u32(.x0, .x6, jc.lf_off_set_c);
        try self.emit_resolve_entry_x8_ids_x9();
        try self.a.ldr_u32(.x3, .x8, jc.entry_off_a);
        try self.a.add_rr32(.x3, .x3, .x1);
        try self.a.ldr_reg32_lsl2(.x0, .x9, .x3);
        try self.a.ldrb_u(.x2, .x6, jc.lf_off_pair);
        const j_np = try self.a.cbz_placeholder(false, .x2);
        try self.emit_resolve_entry_x8_ids_x9();
        try self.a.ldr_u32(.x2, .x8, jc.entry_off_a);
        try self.a.add_ri32(.x2, .x2, 1);
        try self.a.ldr_reg32_lsl2(.x0, .x9, .x2);
        self.a.patch_cond(j_np);
        try self.a.ldrh_u(.x3, .x6, jc.lf_off_slot);
        try self.a.ldr_u64(.x4, r_ctx, jc.off_all_loc);
        try self.a.str_reg32_lsl2(.x0, .x4, .x3);
        if (pop_more) try self.a.sub_ri64(r_sp, r_sp, 4);
        try self.emit_jump_to_rel(rel, loop_target);

        try self.emit_quant_next_tail(loop_target, abs_pc, rel, mode, j_intv, j_bs, j_done1);
        try self.push_cold_at(.tier_b_loop, j_ar, abs_pc, rel);
        try self.push_cold_at(.tier_b_loop, j_oth, abs_pc, rel);
    }

    // ---------------------------------------------------------------- cold stubs

    // ---------------------------------------------------------------- ISA-specific cold stubs

    /// Cold kinds whose entry/exit sequence is a64-specific; the rest live in `jit_lower_cold`.
    pub fn emit_one_cold_arch(self: *JitCompiler, cs: ColdStub) error{OutOfMemory}!void {
        assert(cs.abs_pc < self.code.len and self.exit_epilogue_pos > 0);
        assert(cs.tos_in <= 2 and cs.tos_out <= 2);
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
        assert(cs.abs_pc < self.code.len and cs.resume_pos > 0);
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

fn compile_units(
    gpa: std.mem.Allocator,
    model: *const CompiledModel,
    pool: *const value.ValuePool,
    pcode: ?*const PackedCode,
    schema: ?*const PackedSchema,
    code: []const Inst,
    units: []const UnitSpan,
) error{OutOfMemory}!rt.CodeBuf {
    return lc.compile_units(JitCompiler, gpa, model, pool, pcode, schema, code, units);
}

comptime {
    arch.conform(JitCompiler);
}

test "a64 lowering paths type-check on every host" {
    var emit = &lc.Emitter(JitCompiler).run;
    _ = &emit;
    try std.testing.expect(@intFromPtr(emit) != 0);
}
