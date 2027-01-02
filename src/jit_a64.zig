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
const lex = @import("jit_lower_except.zig");
const la = @import("jit_lower_assign.zig");
const lch = @import("jit_lower_choice.zig");
const a64_ops = @import("jit_a64_ops.zig");
const stubs = @import("jit_a64_stubs.zig");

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
    rec_descs: std.ArrayList(rt.JitRecDesc) = .empty,
    next_ctor_site: u32 = 0,
    ctor_buf_tag: u32 = 1,
    tos_depth: u8 = 0,
    exit_epilogue_pos: u32 = 0,
    exit_action_done_pos: u32 = 0,
    exit_fallback_pos: u32 = 0,
    shared_guard_fail_pos: u32 = 0,
    shared_ensure_nxt_pos: u32 = 0,
    shared_resolve_scratch_pos: u32 = 0,
    shared_load_two_ints_pos: u32 = 0,
    shared_next_bitset_pos: u32 = 0,
    batch_tramp_pos: u32 = rt.invalid_pc,
    batch_after_action_pos: u32 = 0,

    pub fn deinit(self: *JitCompiler) void {
        assert(self.code.len == self.pc_to_off.len);
        assert(self.tos_depth <= 2);
        jc.deinit_compiler(self);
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
    pub const emit_resolve_entry = emit_resolve_entry_x8_ids_x9;
    pub const emit_copy_slots = emit_copy_slots_u32;
    pub const reg_w0: a64.Reg = .x0;
    pub const reg_w1: a64.Reg = .x1;
    pub const reg_w2: a64.Reg = .x2;
    pub const reg_w3: a64.Reg = .x3;
    pub const native_bitset_nxt_upd = true;
    pub const emit_ev_begin_dom = lex.emit_ev_begin_dom;
    pub const emit_bitset_nxt_upd = a64_ops.emit_bitset_nxt_upd;
    pub const try_emit_fused_ev_write_cur_var = a64_ops.try_emit_fused_ev_write_cur_var;
    pub const try_emit_fused_ev_write_const = a64_ops.try_emit_fused_ev_write_const;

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
    pub fn emit_alu_imm(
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
    pub fn emit_cb_far(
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

    pub fn emit_copy_slots_dyn_x17_x16_x11(self: *JitCompiler) error{OutOfMemory}!void {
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

    pub fn emit_copy_slots_u32(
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
        return stubs.emit_shared_stubs(self);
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

test {
    _ = @import("jit_t1692_tests.zig");
}

test "a64 lowering paths type-check on every host" {
    var emit = &lc.Emitter(JitCompiler).run;
    _ = &emit;
    try std.testing.expect(@intFromPtr(emit) != 0);
}

pub const A64TestEnv = struct {
    const intern = @import("intern.zig");
    const stdlib = @import("stdlib.zig");

    strings: intern.StringPool,
    pool: value.ValuePool,
    ectx: stdlib.Ctx,
    dcache: std.AutoHashMapUnmanaged(u64, value.ValueId),
    vm: general_ir.VmExec,

    pub fn init(self: *A64TestEnv, gpa: std.mem.Allocator) !void {
        try intern.StringPool.init_in_place(&self.strings, gpa);
        errdefer self.strings.deinit(gpa);
        try value.ValuePool.init_in_place(&self.pool, gpa, &self.strings);
        self.ectx = .{ .gpa = gpa, .pool = &self.pool };
        self.dcache = .empty;
        self.vm.init_in_place(0);
        assert(self.ectx.pool == &self.pool);
        assert(self.dcache.count() == 0);
    }

    pub fn deinit(self: *A64TestEnv, gpa: std.mem.Allocator) void {
        assert(self.ectx.pool == &self.pool);
        assert(self.vm.loop_mark_count == 0);
        self.vm.deinit(gpa);
        self.dcache.deinit(gpa);
        self.pool.deinit();
        self.strings.deinit(gpa);
    }

    pub fn run_ctx(
        self: *A64TestEnv,
        model: *const CompiledModel,
        code: []const Inst,
        spans: []const u32,
    ) general_ir.VmExec.RunCtx {
        assert(code.len > 0);
        assert(spans.len == code.len);
        return .{
            .model = model,
            .code = code,
            .spans = spans,
            .pool = &self.pool,
            .ctx = &self.ectx,
            .def_cache = &self.dcache,
            .cur = &.{},
        };
    }

    pub fn diff_val(
        self: *A64TestEnv,
        rc: *const general_ir.VmExec.RunCtx,
        jit: *const NativeJit,
        entry: u32,
    ) !general_ir.RunOutcome {
        assert(entry < rc.code.len);
        assert(jit.entry_addr(entry) != null);
        const interp = try self.vm.run_interp(rc, entry);
        const native = try exec_run(&self.vm, rc, entry, &jit.buf, jit.entry_addr(entry).?);
        try std.testing.expectEqual(@backingInt(interp), @backingInt(native));
        if (interp == .val) {
            try std.testing.expect(try rc.pool.value_eq(interp.val, native.val));
        } else if (interp == .bool_v) {
            try std.testing.expectEqual(interp.bool_v, native.bool_v);
        }
        return native;
    }
};

test "w2b-l5: a64 div_floor, mod_op and pooled big-int arithmetic match interpreter" {
    if (comptime !supported) return;
    const gpa = std.testing.allocator;
    var env: A64TestEnv = undefined;
    try env.init(gpa);
    defer env.deinit(gpa);
    const consts = [_]value.ValueId{try env.pool.mk_int_in(.perm, 5000)};
    const code = [_]Inst{
        .{ .op = .load_local, .a = 0 }, .{ .op = .load_local, .a = 1 },
        .{ .op = .div_floor },          .{ .op = .ret_val },
        .{ .op = .load_local, .a = 0 }, .{ .op = .load_local, .a = 1 },
        .{ .op = .mod_op },             .{ .op = .ret_val },
        .{ .op = .load_local, .a = 0 }, .{ .op = .load_local, .a = 1 },
        .{ .op = .add },                .{ .op = .ret_val },
        .{ .op = .load_local, .a = 0 }, .{ .op = .load_local, .a = 1 },
        .{ .op = .sub },                .{ .op = .ret_val },
        .{ .op = .load_local, .a = 0 }, .{ .op = .load_local, .a = 1 },
        .{ .op = .lt },                 .{ .op = .ret_bool },
        .{ .op = .load_local, .a = 0 }, .{ .op = .load_local, .a = 1 },
        .{ .op = .eq },                 .{ .op = .ret_bool },
        .{ .op = .load_local, .a = 0 }, .{ .op = .load_const, .a = 0 },
        .{ .op = .lt },                 .{ .op = .jmp_false, .a = 6 },
        .{ .op = .load_const, .a = 0 }, .{ .op = .ret_val },
        .{ .op = .load_local, .a = 0 }, .{ .op = .ret_val },
    };
    const spans: [code.len]u32 = @splat(0);
    const preds = [_]general_ir.CompiledPred{
        .{ .entry = 0, .code_len = 4 },  .{ .entry = 4, .code_len = 4 },
        .{ .entry = 8, .code_len = 4 },  .{ .entry = 12, .code_len = 4 },
        .{ .entry = 16, .code_len = 4 }, .{ .entry = 20, .code_len = 4 },
        .{ .entry = 24, .code_len = 8 },
    };
    const model: CompiledModel = .{
        .code = &code,
        .spans = &spans,
        .consts = &consts,
        .invariants = &preds,
    };
    var jit = try NativeJit.build_model(gpa, &model, &env.pool);
    defer jit.deinit(gpa);
    const rc = env.run_ctx(&model, &code, &spans);
    const as = [_]i64{ -1025, -1024, -7, -6, -1, 0, 1, 7, 1024, 1025, 5000, value.tlc_int_max };
    const bs = [_]i64{ -3, -1, 0, 1, 2, 4, 1024, 1025 };
    for (as) |av| {
        for (bs) |bv| {
            env.vm.locals[0] = try env.pool.mk_int(av);
            env.vm.locals[1] = try env.pool.mk_int(bv);
            for ([_]u32{ 0, 4, 8, 12, 16, 20 }) |ep| _ = try env.diff_val(&rc, &jit, ep);
        }
        env.vm.locals[0] = try env.pool.mk_int(av);
        _ = try env.diff_val(&rc, &jit, 24);
    }
}

test "w2b-l5: a64 constructors, folded eq, and ctor_cache across scratch resets" {
    if (comptime !supported) return;
    const gpa = std.testing.allocator;
    var env: A64TestEnv = undefined;
    try env.init(gpa);
    defer env.deinit(gpa);
    const fnames = [_]value.StrId{
        try env.strings.intern(gpa, "b"),
        try env.strings.intern(gpa, "a"),
    };
    const code = [_]Inst{
        .{ .op = .load_local, .a = 0 },        .{ .op = .load_local, .a = 1 },
        .{ .op = .mk_record, .a = 2, .b = 0 }, .{ .op = .ret_val },
        .{ .op = .load_local, .a = 0 },        .{ .op = .load_local, .a = 1 },
        .{ .op = .mk_tuple, .a = 2 },          .{ .op = .ret_val },
        .{ .op = .load_local, .a = 2 },        .{ .op = .load_local, .a = 0 },
        .{ .op = .load_local, .a = 1 },        .{ .op = .eq, .a = 2, .b = 0, .flags = 1 },
        .{ .op = .ret_bool },                  .{ .op = .load_local, .a = 0 },
        .{ .op = .load_local, .a = 1 },        .{ .op = .mk_record, .a = 2, .b = 0 },
        .{ .op = .field_access, .a = 1 },      .{ .op = .ret_val },
    };
    const spans: [code.len]u32 = @splat(0);
    const preds = [_]general_ir.CompiledPred{
        .{ .entry = 0, .code_len = 4 }, .{ .entry = 4, .code_len = 4 },
        .{ .entry = 8, .code_len = 5 }, .{ .entry = 13, .code_len = 5 },
    };
    const model: CompiledModel = .{
        .code = &code,
        .spans = &spans,
        .field_names = &fnames,
        .invariants = &preds,
    };
    var jit = try NativeJit.build_model(gpa, &model, &env.pool);
    defer jit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 1), jit.buf.rec_descs.len);
    const rc = env.run_ctx(&model, &code, &spans);
    for (0..2) |_| {
        env.vm.locals[0] = try env.pool.mk_int(10);
        env.vm.locals[1] = try env.pool.mk_int(20);
        const rec = (try env.diff_val(&rc, &jit, 0)).val;
        _ = try env.diff_val(&rc, &jit, 4);
        env.vm.locals[2] = rec;
        try std.testing.expect((try env.diff_val(&rc, &jit, 8)).bool_v);
        env.vm.locals[0] = try env.pool.mk_int(11);
        try std.testing.expect(!(try env.diff_val(&rc, &jit, 8)).bool_v);
        try std.testing.expectEqual(
            try env.pool.mk_int(20),
            (try env.diff_val(&rc, &jit, 13)).val,
        );
        env.pool.reset_scratch();
    }
}

test "w2b-l5: a64 state-scoped mat_cur invalidation and native batch loop" {
    if (comptime !supported) return;
    const gpa = std.testing.allocator;
    var env: A64TestEnv = undefined;
    try env.init(gpa);
    defer env.deinit(gpa);
    var fnames = [_]value.StrId{
        try env.strings.intern(gpa, "a"),
        try env.strings.intern(gpa, "b"),
    };
    var nodes = [_]packed_row.ShapeNode{
        .{
            .kind = .fixed_record,
            .dom_kind = .rec_fields,
            .len = 2,
            .uniform = true,
            .child_node = 1,
            .slot_count = 2,
        },
        .{ .kind = .leaf, .len = 1, .slot_count = 1 },
    };
    var schema: PackedSchema = .{
        .active = true,
        .n_vars = 1,
        .total_slots = 2,
        .nodes = &nodes,
        .field_names = &fnames,
    };
    schema.var_roots[0] = 0;
    schema.var_slot_start[0] = 0;
    schema.var_slot_count[0] = 2;
    var leaves: packed_row.PackedLeafPool = .{};
    defer leaves.deinit(gpa);
    const l1 = try leaves.intern_master(gpa, &env.pool, try env.pool.mk_int(1));
    const l2 = try leaves.intern_master(gpa, &env.pool, try env.pool.mk_int(2));
    const l3 = try leaves.intern_master(gpa, &env.pool, try env.pool.mk_int(3));
    var code = [_]Inst{
        .{ .op = .load_cur_var, .a = 0 },  .{ .op = .pop },
        .{ .op = .load_cur_var, .a = 0 },  .{ .op = .field_access, .a = 0 },
        .{ .op = .load_const, .a = 0 },    .{ .op = .eq },
        .{ .op = .guard_check },           .{ .op = .unchanged_var, .a = 0 },
        .{ .op = .emit_action },           .{ .op = .load_cur_var, .a = 0 },
        .{ .op = .field_access, .a = 1 },  .{ .op = .load_const, .a = 1 },
        .{ .op = .eq },                    .{ .op = .guard_check },
        .{ .op = .unchanged_var, .a = 0 }, .{ .op = .emit_action },
    };
    var spans: [code.len]u32 = @splat(0);
    const consts = [_]value.ValueId{ try env.pool.mk_int(1), try env.pool.mk_int(3) };
    var act_entries = [_]u32{ 0, 9 };
    const model: CompiledModel = .{
        .code = &code,
        .spans = &spans,
        .consts = &consts,
        .field_names = &fnames,
    };
    var pcode: PackedCode = .{ .code = &code, .spans = &spans, .action_entries = &act_entries };
    pcode.jit = try NativeJit.build_packed(gpa, &model, &env.pool, &pcode, &schema);
    defer pcode.jit.deinit(gpa);
    try std.testing.expect(pcode.jit.buf.batch_tramp_off != rt.invalid_pc);

    var cur_buf = [_]packed_row.LeafId{ l1, l2 };
    var out_rows: std.ArrayList(packed_row.LeafId) = .empty;
    defer out_rows.deinit(gpa);
    var acts: std.ArrayList(u32) = .empty;
    defer acts.deinit(gpa);
    var pctx: general_ir.PackedExecCtx = .{
        .schema = &schema,
        .leaves = &leaves,
        .cur_slots = &cur_buf,
        .out_packed_rows = &out_rows,
        .out_packed_gpa = gpa,
        .code = &code,
        .spans = &spans,
        .pcode = &pcode,
    };
    var batch = rt.prepare_packed_actions(
        &env.vm,
        &model,
        &env.pool,
        &env.ectx,
        &env.dcache,
        &pctx,
        1,
        &acts,
        &pcode.jit.buf,
        false,
    );
    var mask: u64 = 0b11;
    var stut: u32 = 0;
    const step1 = try rt.exec_prepared_batch_step(&batch, &act_entries, &mask, &stut);
    try std.testing.expectEqual(rt.BatchStepResult.done, step1);
    try std.testing.expectEqualSlices(u32, &.{0}, acts.items);
    acts.clearRetainingCapacity();
    out_rows.clearRetainingCapacity();
    cur_buf = .{ l2, l3 };
    pctx.state_fp_len = 0;
    mask = 0b11;
    const step2 = try rt.exec_prepared_batch_step(&batch, &act_entries, &mask, &stut);
    try std.testing.expectEqual(rt.BatchStepResult.done, step2);
    try std.testing.expectEqualSlices(u32, &.{1}, acts.items);
}
