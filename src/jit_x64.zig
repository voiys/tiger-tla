//! Pure-Zig in-process native x86_64 machine-code JIT compiler over `general_ir` bytecode.
//! Round 2 architecture: basic-block stack headroom guards, peephole comparison+branch and
//! const-arith fusion, inline `except_var_*`, inline `choice_disj` + fast `.disj` backtrack,
//! inline `set_enum`/`interval`/`bitset` quantifiers, inline `field_access`/`fcn_apply`/`in_set`,
//! and direct Tier A / Tier B specialized helpers (zero `step_op_dyn`, zero `zig_probe_stack`).
const std = @import("std");
const builtin = @import("builtin");
const assert = std.debug.assert;
const value = @import("value.zig");
const packed_row = @import("packed_row.zig");
const general_ir = @import("general_ir.zig");
const x64 = @import("x64_asm.zig");
const jc = @import("jit_common.zig");
const rt = @import("jit_rt.zig");
const arch = @import("jit_arch.zig");
const mac_x64 = @import("jit_mac_x64.zig");
const lt = @import("jit_lower_tos.zig");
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

const ValueId = value.ValueId;
const PackedSchema = packed_row.PackedSchema;
const Inst = general_ir.Inst;
const CompiledModel = general_ir.CompiledModel;
const PackedCode = general_ir.PackedCode;
const UnitSpan = jc.UnitSpan;

pub const supported: bool = builtin.target.cpu.arch == .x86_64 and builtin.target.os.tag == .linux;
pub const exec_run = rt.exec_run;
const page_size: usize = rt.page_size;
const invalid_pc: u32 = rt.invalid_pc;
const invalid_u16: u16 = general_ir.invalid_u16;
const none: ValueId = value.none;

comptime {
    if (supported) assert(jc.layout_ok);
}

pub const NativeJit = jc.NativeJit(supported, compile_units, free_exec_mem);

// ---------------------------------------------------------------- codegen compiler

const ColdStub = arch.ColdStub;
const JumpPatch = arch.JumpPatch;

pub const JitCompiler = struct {
    gpa: std.mem.Allocator,
    model: *const CompiledModel,
    pool: *const value.ValuePool,
    pcode: ?*const PackedCode,
    schema: ?*const PackedSchema,
    code: []const Inst,
    a: x64.Asm,
    pc_to_off: []u32,
    exit_epilogue_pos: u32 = 0,
    exit_action_done_pos: u32 = 0,
    exit_fallback_pos: u32 = 0,
    shared_err_exit_pos: u32 = 0,
    shared_ensure_nxt_pos: u32 = 0,
    shared_ev_mat_pos: u32 = 0,
    shared_resolve_scratch_pos: u32 = 0,
    shared_next_bitset_pos: u32 = 0,
    shared_guard_fail_pos: u32 = 0,
    shared_dense_check_pos: u32 = 0,
    batch_tramp_pos: u32 = invalid_pc,
    batch_after_action_pos: u32 = 0,
    unit_base: u32 = 0,
    unit_len: u32 = 0,
    cur_ev: u16 = invalid_u16,
    cur_ev_child: u16 = invalid_u16,
    cur_ev_nodes: [4]u16 = @splat(invalid_u16),
    tos_depth: u8 = 0,
    is_target: std.ArrayList(bool) = .empty,
    block_hw: std.ArrayList(u16) = .empty,
    rel_offs: std.ArrayList(u32) = .empty,
    jumps: std.ArrayList(JumpPatch) = .empty,
    colds: std.ArrayList(ColdStub) = .empty,

    pub fn deinit(self: *JitCompiler) void {
        assert(self.rel_offs.items.len <= self.rel_offs.capacity);
        assert(self.colds.items.len <= self.colds.capacity);
        self.a.deinit();
        self.is_target.deinit(self.gpa);
        self.block_hw.deinit(self.gpa);
        self.rel_offs.deinit(self.gpa);
        self.jumps.deinit(self.gpa);
        self.colds.deinit(self.gpa);
    }

    // ---------------------------------------------------------------- shared lowering hooks
    // TOS/cold plumbing and slot loaders live in `jit_lower_tos`; they resolve at comptime here.

    pub const mac = mac_x64;
    pub const R = mac_x64.R;
    pub const Miss = arch.Miss;
    pub const arch_supported = supported;
    pub const finalize_exec = map_exec;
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
    pub const emit_tier_a_stack_call = lcl.emit_tier_a_stack_call;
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
    pub const emit_ev_begin = le.emit_ev_begin;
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
    pub const emit_resolve_entry = emit_resolve_entry_r8_ids_r9;
    pub const reg_w0: x64.Reg = .rax;
    pub const reg_w1: x64.Reg = .rcx;
    pub const reg_w2: x64.Reg = .rdx;
    pub const reg_w3: x64.Reg = .rsi;
    pub const native_bitset_nxt_upd = true;
    pub const native_pair_loop = true;

    pub fn emit_copy_slots(
        self: *JitCompiler,
        dst: x64.Reg,
        src: x64.Reg,
        cnt: u32,
    ) error{OutOfMemory}!void {
        return self.emit_copy_dwords_fixed(dst, 0, src, 0, cnt);
    }

    /// Loads the pinned pointer for `which` from the context into `tmp` (x64 pins none).
    pub fn pin_reg(
        self: *JitCompiler,
        comptime which: arch.Pin,
        tmp: x64.Reg,
    ) error{OutOfMemory}!x64.Reg {
        assert(tmp != .rbx and tmp != .rsp);
        const off: i32 = switch (which) {
            .pids => jc.off_pids,
            .nxtp => jc.off_nxtp,
            .sbase => jc.off_sbase,
            .cbase => jc.off_cbase,
        };
        try self.a.mov_rm64(tmp, .rbx, off);
        return tmp;
    }

    /// Reloads the perm-entry base after a helper call may have refreshed it.
    pub fn emit_reload_perm(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.a.pos() > 0);
        try self.a.mov_rm64(.rbp, .rbx, jc.off_pent);
    }

    /// After a Tier-A helper returned `eax` (0 = ok): reloads `sp`/`pent`, error exit otherwise.
    pub fn emit_check_u32_err(self: *JitCompiler, abs_pc: u32) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and self.shared_err_exit_pos > 0);
        try self.a.mov_rm64(.r13, .rbx, jc.off_sp);
        try self.a.mov_rm64(.rbp, .rbx, jc.off_pent);
        try self.a.test_rr32(.rax, .rax);
        const j_err = try self.a.jcc_rel32(.ne);
        try self.cold(.err_ret, j_err, abs_pc, abs_pc - self.unit_base, .{});
    }

    /// Back-edge step budget: falls back to the interpreter once `steps_rem` runs out.
    pub fn emit_step_budget_check(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.exit_fallback_pos > 0 and self.code.len > 0);
        try self.a.alu_mi64(.sub, .rbx, jc.off_steps, 1);
        const jf = try self.a.jcc_rel32(.le);
        self.a.patch_rel32(jf, self.exit_fallback_pos);
    }

    // ---------------------------------------------------------------- shared stubs

    pub fn emit_shared_stubs(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.a.pos() == 0);
        try self.a.push_r(.rbx);
        try self.a.push_r(.rbp);
        try self.a.push_r(.r12);
        try self.a.push_r(.r13);
        try self.a.push_r(.r14);
        try self.a.push_r(.r15);
        try self.a.alu_ri64(.sub, .rsp, 8);
        try self.a.mov_rr64(.rbx, .rdi);
        try self.emit_load_pinned();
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

        try self.emit_shared_ev_materialize();
        try self.emit_shared_resolve_scratch();
        try self.emit_shared_next_bitset();
        try self.emit_shared_guard_fail();
        if (self.schema) |sc| {
            if (sc.total_slots <= 64) try self.emit_shared_dense_check(sc);
        }
        try self.emit_batch_tramp(j_batch_done);
        assert(self.shared_guard_fail_pos > self.shared_next_bitset_pos);
    }

    /// Checks whether `nxt_packed` is already set in `dense_bits_ptr`.
    /// Entry: r10 = dense_bits_ptr (non-null). Preserves r8, r10, rbx, r12-r15.
    /// Returns eax = 1 if already visited (duplicate), 0 if new or OOB.
    fn emit_shared_dense_check(
        self: *JitCompiler,
        sc: *const PackedSchema,
    ) error{OutOfMemory}!void {
        assert(sc.active and sc.total_slots > 0 and sc.total_slots <= 64);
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
    fn emit_shared_ev_materialize(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.shared_ensure_nxt_pos > 0 and self.code.len > 0);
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

    fn emit_batch_tramp(self: *JitCompiler, j_batch_done: u32) error{OutOfMemory}!void {
        assert(self.exit_epilogue_pos > 0 and self.code.len > 0);
        self.batch_tramp_pos = self.a.pos();
        try self.a.push_r(.rbx);
        try self.a.push_r(.rbp);
        try self.a.push_r(.r12);
        try self.a.push_r(.r13);
        try self.a.push_r(.r14);
        try self.a.push_r(.r15);
        try self.a.alu_ri64(.sub, .rsp, 8);
        try self.a.mov_rr64(.rbx, .rdi);
        try self.emit_load_pinned();
        const next_pos = self.a.pos();
        try self.emit_batch_next_action(next_pos);
        self.batch_after_action_pos = self.a.pos();
        self.a.patch_rel32(j_batch_done, self.batch_after_action_pos);
        try self.emit_batch_after_action(next_pos);
    }

    fn emit_batch_next_action(self: *JitCompiler, _: u32) error{OutOfMemory}!void {
        assert(self.exit_epilogue_pos > 0 and self.code.len > 0);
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

    fn emit_batch_after_action(self: *JitCompiler, next_pos: u32) error{OutOfMemory}!void {
        assert(next_pos > 0 and self.exit_epilogue_pos > 0);
        try self.a.mov_rm32(.rax, .rbx, jc.off_tb_used);
        try self.a.alu_rm32(.or_op, .rax, .rbx, jc.off_ev_touched);
        const j_clean = try self.a.jcc_rel32(.ne);
        try self.a.mov_rm32(.rax, .rbx, jc.off_nasg);
        try self.a.alu_rm32(.or_op, .rax, .rbx, jc.off_ncopied);
        try self.a.alu_rm32(.or_op, .rax, .rbx, jc.off_cp);
        try self.a.alu_rm32(.or_op, .rax, .rbx, jc.off_lp);
        try self.a.alu_rm32(.or_op, .rax, .rbx, jc.off_tp);
        try self.a.alu_rm32(.or_op, .rax, .rbx, jc.off_st_inited);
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
        try self.a.mov_mr32(.rbx, jc.off_st_inited, .rax);
        self.a.patch_rel32(try self.a.jmp_rel32(), next_pos);
        self.a.patch_rel32(j_clean, self.a.pos());
        try self.a.mov_mi32(.rbx, jc.off_otag, rt.out_batch_step);
        self.a.patch_rel32(try self.a.jmp_rel32(), self.exit_epilogue_pos);
    }

    /// Copies `cnt` u32 dwords from `[src + src_off]` to `[dst + dst_off]`.
    /// Clobbers `rcx` (and `rax, rsi, rdi` when `cnt > 64`) and `xmm0, xmm1`.
    fn emit_copy_dwords_fixed(
        self: *JitCompiler,
        dst: x64.Reg,
        dst_off: i32,
        src: x64.Reg,
        src_off: i32,
        cnt: u32,
    ) error{OutOfMemory}!void {
        assert(cnt <= packed_row.max_flat_slots);
        assert(dst != src or dst_off != src_off or cnt == 0);
        if (cnt == 0) return;
        if (cnt > 64) {
            if (dst != .rdi or dst_off != 0) try self.a.lea64(.rdi, dst, dst_off);
            if (src != .rsi or src_off != 0) try self.a.lea64(.rsi, src, src_off);
            try self.a.mov_ri32(.rcx, cnt);
            return self.emit_copy_dwords_dyn();
        }
        var off: i32 = 0;
        var rem: u32 = cnt;
        while (rem >= 8) : ({
            rem -= 8;
            off += 32;
        }) {
            try self.a.movdqu_xm(0, src, src_off + off);
            try self.a.movdqu_xm(1, src, src_off + off + 16);
            try self.a.movdqu_mx(dst, dst_off + off, 0);
            try self.a.movdqu_mx(dst, dst_off + off + 16, 1);
        }
        if (rem >= 4) {
            try self.a.movdqu_xm(0, src, src_off + off);
            try self.a.movdqu_mx(dst, dst_off + off, 0);
            rem -= 4;
            off += 16;
        }
        if (rem >= 2) {
            try self.a.mov_rm64(.rcx, src, src_off + off);
            try self.a.mov_mr64(dst, dst_off + off, .rcx);
            rem -= 2;
            off += 8;
        }
        if (rem == 1) {
            try self.a.mov_rm32(.rcx, src, src_off + off);
            try self.a.mov_mr32(dst, dst_off + off, .rcx);
        }
    }

    /// Copies `ecx` u32 dwords from `[rsi]` to `[rdi]`. Clobbers `rax, rcx, rsi, rdi, xmm0`.
    fn emit_copy_dwords_dyn(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.a.pos() > 0 and self.code.len > 0);
        try self.a.alu_ri32(.cmp, .rcx, 4);
        const j_lt4 = try self.a.jcc_rel32(.b);
        const lp4 = self.a.pos();
        try self.a.movdqu_xm(0, .rsi, 0);
        try self.a.movdqu_mx(.rdi, 0, 0);
        try self.a.alu_ri64(.add, .rsi, 16);
        try self.a.alu_ri64(.add, .rdi, 16);
        try self.a.alu_ri32(.sub, .rcx, 4);
        try self.a.alu_ri32(.cmp, .rcx, 4);
        self.a.patch_rel32(try self.a.jcc_rel32(.ae), lp4);
        self.a.patch_rel32(j_lt4, self.a.pos());
        try self.a.alu_ri32(.cmp, .rcx, 2);
        const j_lt2 = try self.a.jcc_rel32(.b);
        try self.a.mov_rm64(.rax, .rsi, 0);
        try self.a.mov_mr64(.rdi, 0, .rax);
        try self.a.alu_ri64(.add, .rsi, 8);
        try self.a.alu_ri64(.add, .rdi, 8);
        try self.a.alu_ri32(.sub, .rcx, 2);
        self.a.patch_rel32(j_lt2, self.a.pos());
        try self.a.test_rr32(.rcx, .rcx);
        const j_done = try self.a.jcc_rel32(.e);
        try self.a.mov_rm32(.rax, .rsi, 0);
        try self.a.mov_mr32(.rdi, 0, .rax);
        self.a.patch_rel32(j_done, self.a.pos());
    }

    /// shared_resolve_scratch(eax = scratch ValueId) -> r8 = &entry, r9 = ids_base.
    /// Clobbers rax, rdx, r8, r9, flags; preserves rcx, rsi, rdi, r10..r15, rbx, rbp.
    fn emit_shared_resolve_scratch(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.shared_ensure_nxt_pos > 0 and self.code.len > 0);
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

    /// shared_next_bitset(eax = desc_idx, ecx = start_bit) -> eax = next_bit or -1, edx = elem.
    /// Preserves rbx, rbp, r12, r13, r14, r15, r9.
    fn emit_shared_next_bitset(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.shared_ensure_nxt_pos > 0 and self.code.len > 0);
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

    fn emit_bt_unwind_trail(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.a.pos() > 0 and self.code.len > 0);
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
    }

    fn emit_bt_jump_alt(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.a.pos() > 0 and self.code.len > 0);
        try self.a.mov_rm32(.rax, .r9, jc.cp_off_alt);
        try self.a.mov_rm64(.r8, .rbx, jc.off_p2o);
        try self.a.mov_rm32_sib(.rax, .r8, .rax, 2, 0);
        try self.a.alu_rm64(.add, .rax, .rbx, jc.off_cbase);
        try self.a.jmp_r(.rax);
    }

    fn emit_bt_dispatch_kind(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.a.pos() > 0 and self.exit_fallback_pos > 0);
        // On entry: r9 = &cps[cp-1], r13/lp/trail already restored, steps_rem already checked.
        try self.a.mov_rm8_zx(.rcx, .r9, jc.cp_off_kind);
        try self.a.test_rr32(.rcx, .rcx);
        const j_not_disj = try self.a.jcc_rel32(.ne);
        // .disj: pop cp, dedicated indirect branch for BTB separation.
        try self.a.alu_mi32(.sub, .rbx, jc.off_cp, 1);
        try self.emit_bt_jump_alt();

        self.a.patch_rel32(j_not_disj, self.a.pos());
        try self.a.alu_ri32(.cmp, .rcx, 1);
        const j_intv = try self.a.jcc_rel32(.ne);
        // .iter_set: perm/curr/scratch set_c, arity == 0
        try self.a.mov_rr64(.rsi, .r9);
        try self.a.mov_rm32(.rax, .rsi, jc.cp_off_set_c);
        try self.emit_resolve_entry_r8_ids_r9();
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
        try self.emit_bt_jump_alt();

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
        try self.emit_bt_jump_alt();

        // .iter_bitset (kind == 3): yield elems[c.idx], advance via shared_next_bitset.
        self.a.patch_rel32(j_bs, self.a.pos());
        const j_go5 = try self.emit_bt_dispatch_bitset();
        self.a.patch_rel32(j_go5, self.a.pos());
        try self.emit_bt_jump_alt();
    }

    fn emit_bt_dispatch_bitset(self: *JitCompiler) error{OutOfMemory}!u32 {
        assert(self.shared_next_bitset_pos > 0 and self.a.pos() > 0);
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

    fn emit_bt_validate_cp(self: *JitCompiler) error{OutOfMemory}![4]u32 {
        assert(self.a.pos() > 0 and self.code.len > 0);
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

    fn emit_shared_guard_fail(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.exit_action_done_pos > 0 and self.exit_fallback_pos > 0);
        assert(self.code.len > 0);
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
        const vjs = try self.emit_bt_validate_cp();

        try self.a.mov_rm32(.rdx, .rbx, jc.off_nasg);
        try self.a.mov_rm32(.r10, .r9, jc.cp_off_trail);
        try self.a.alu_rr32(.cmp, .rdx, .r10);
        const j_no_unw = try self.a.jcc_rel32(.be);
        try self.a.alu_mi32(.cmp, .rbx, jc.off_stride, 0);
        const js8 = try self.a.jcc_rel32(.e);
        try self.emit_bt_unwind_trail();

        self.a.patch_rel32(j_no_unw, self.a.pos());
        try self.a.mov_rm16_zx(.rdx, .r9, jc.cp_off_sp);
        try self.a.mov_rm64(.r13, .rbx, jc.off_sbase);
        try self.a.lea64_sib(.r13, .r13, .rdx, 2, 0);
        try self.a.mov_rm16_zx(.rdx, .r9, jc.cp_off_lp);
        try self.a.mov_mr32(.rbx, jc.off_lp, .rdx);
        try self.a.alu_mi64(.sub, .rbx, jc.off_steps, 1);
        const j_step = try self.a.jcc_rel32(.le);
        self.a.patch_rel32(j_step, self.exit_fallback_pos);
        try self.emit_bt_dispatch_kind();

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

    pub fn emit_load_pinned(self: *JitCompiler) error{OutOfMemory}!void {
        assert(jc.off_cur == 0 and jc.off_sp == 8);
        try self.a.mov_rm64(.r12, .rbx, jc.off_cur);
        try self.a.mov_rm64(.r13, .rbx, jc.off_sp);
        try self.a.mov_rm64(.r14, .rbx, jc.off_loc);
        try self.a.mov_rm64(.r15, .rbx, jc.off_gleaf);
        try self.a.mov_rm64(.rbp, .rbx, jc.off_pent);
        assert(self.a.pos() > 0);
    }

    // ---------------------------------------------------------------- 2-reg TOS cache (r10d, r11d)

    // ---------------------------------------------------------------- unit analysis

    // ---------------------------------------------------------------- unit compilation

    // ---------------------------------------------------------------- peephole fusion

    fn nodes_structurally_equal(sc: *const PackedSchema, a0: u16, b0: u16) bool {
        assert(a0 < sc.nodes.len and b0 < sc.nodes.len);
        assert(sc.active);
        var stk: [32]struct { a: u16, b: u16 } = undefined;
        var sp: usize = 1;
        stk[0] = .{ .a = a0, .b = b0 };
        while (sp > 0) {
            sp -= 1;
            const pair = stk[sp];
            if (pair.a == pair.b) continue;
            const na = sc.nodes[pair.a];
            const nb = sc.nodes[pair.b];
            if (na.kind != nb.kind or na.len != nb.len or na.dom_kind != nb.dom_kind or
                na.slot_count != nb.slot_count) return false;
            switch (na.kind) {
                .leaf => continue,
                .bitset_set => if (na.key_start != nb.key_start) return false else continue,
                .fixed_record => {
                    const fa = sc.field_names[na.key_start..][0..na.len];
                    const fb = sc.field_names[nb.key_start..][0..nb.len];
                    if (!std.mem.eql(value.StrId, fa, fb)) return false;
                },
                .fixed_fcn => switch (na.dom_kind) {
                    .int_range => if (na.int_lo != nb.int_lo) return false,
                    .perm_keys => {
                        const ka = sc.dom_keys[na.key_start..][0..na.len];
                        const kb = sc.dom_keys[nb.key_start..][0..nb.len];
                        if (!std.mem.eql(ValueId, ka, kb)) return false;
                    },
                    else => return false,
                },
                .fixed_tuple => {},
            }
            if (na.uniform and nb.uniform) {
                if (sp >= stk.len) return false;
                stk[sp] = .{ .a = na.child_node, .b = nb.child_node };
                sp += 1;
            } else {
                for (0..na.len) |k| {
                    const sa = sc.child_at(pair.a, @intCast(k));
                    const sb = sc.child_at(pair.b, @intCast(k));
                    if (sa.rel_slot != sb.rel_slot or sp >= stk.len) return false;
                    stk[sp] = .{ .a = sa.child_node, .b = sb.child_node };
                    sp += 1;
                }
            }
        }
        return true;
    }

    pub fn try_emit_fused_ev_write_cur_var(
        self: *JitCompiler,
        op0: Inst,
        op1: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!bool {
        assert(op0.op == .load_cur_var and op1.op == .except_var_write);
        assert(abs_pc + 1 < self.code.len and self.schema != null);
        const sc = self.schema.?;
        const depth = op1.a;
        if (op0.a >= sc.n_vars or depth < 1 or depth > 4) return false;
        const tnode = self.cur_ev_nodes[depth - 1];
        if (tnode == invalid_u16) return false;
        const tnd = sc.nodes[tnode];
        if (tnd.kind == .leaf or tnd.slot_count == 0 or tnd.slot_count > 32) return false;
        if (!nodes_structurally_equal(sc, sc.var_roots[op0.a], tnode)) return false;
        try self.flush_tos();
        try self.a.mov_rm64(.r10, .rbx, jc.off_vm);
        try self.a.cmp_mi8(.r10, jc.vm_off_ev_packed, 0);
        const j1 = try self.a.jcc_rel32(.e);
        try self.a.mov_rm16_zx(.rax, .r10, jc.vm_off_ev_ldepth);
        try self.a.test_rr32(.rax, .rax);
        const j2 = try self.a.jcc_rel32(.ne);
        try self.a.mov_rm16_zx(.rax, .r10, jc.vm_off_ev_nodes + @as(i32, depth - 1) * 2);
        try self.a.alu_ri32(.cmp, .rax, tnode);
        const j3 = try self.a.jcc_rel32(.ne);
        try self.a.alu_mi32(.cmp, .rbx, jc.off_ev_dirty, 0);
        const j_mat = try self.a.jcc_rel32(.ne);
        self.a.patch_rel32(try self.a.call_rel32(), self.shared_ev_mat_pos);
        self.a.patch_rel32(j_mat, self.a.pos());
        try self.a.mov_rm16_zx(.rdx, .r10, jc.vm_off_ev_slots + @as(i32, depth - 1) * 2);
        try self.a.mov_rm64(.r9, .rbx, jc.off_ev_dst);
        try self.a.lea64_sib(.r9, .r9, .rdx, 2, 0);
        const src_off: i32 = @as(i32, sc.var_slot_start[op0.a]) * 4;
        try self.emit_copy_dwords_fixed(.r9, 0, .r12, src_off, tnd.slot_count);
        try self.a.mov_mi32(.rbx, jc.off_ev_leaf, 0);
        try self.a.mov_mi32(.rbx, jc.off_ev_dirty, 1);
        const j_ok = try self.a.jmp_rel32();
        const slow_pos = self.a.pos();
        for ([_]u32{ j1, j2, j3 }) |jp| self.a.patch_rel32(jp, slow_pos);
        try self.emit_tier_a_load_var_inline(op0, abs_pc);
        try self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc + 1);
        self.a.patch_rel32(j_ok, self.a.pos());
        _ = rel;
        return true;
    }

    pub fn try_emit_fused_ev_write_const(
        self: *JitCompiler,
        c_vid: ValueId,
        op1: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!bool {
        assert(abs_pc < self.code.len and self.schema != null);
        assert(c_vid != none and op1.a >= 1 and op1.a <= 4);
        const sc = self.schema.?;
        const depth = op1.a;
        const tnode = self.cur_ev_nodes[depth - 1];
        var lvids: [16]ValueId = undefined;
        const cnt = lpk.extract_const_leaves(sc, self.pool, tnode, c_vid, &lvids) orelse
            return false;
        try self.flush_tos();
        var misses: [4 + 16]u32 = undefined;
        var n_miss: usize = 0;
        try self.a.mov_rm64(.r10, .rbx, jc.off_vm);
        try self.a.cmp_mi8(.r10, jc.vm_off_ev_packed, 0);
        misses[n_miss] = try self.a.jcc_rel32(.e);
        n_miss += 1;
        try self.a.mov_rm16_zx(.rax, .r10, jc.vm_off_ev_ldepth);
        try self.a.test_rr32(.rax, .rax);
        misses[n_miss] = try self.a.jcc_rel32(.ne);
        n_miss += 1;
        try self.a.mov_rm16_zx(.rax, .r10, jc.vm_off_ev_nodes + @as(i32, depth - 1) * 2);
        try self.a.alu_ri32(.cmp, .rax, tnode);
        misses[n_miss] = try self.a.jcc_rel32(.ne);
        n_miss += 1;
        try self.a.mov_rm64(.r8, .rbx, jc.off_p2l_ptr);
        try self.a.mov_rm32(.rcx, .rbx, jc.off_p2l_len);
        var max_v: u32 = 0;
        for (lvids[0..cnt]) |lv| max_v = @max(max_v, lv);
        try self.a.alu_ri32(.cmp, .rcx, @bitCast(max_v));
        misses[n_miss] = try self.a.jcc_rel32(.be);
        n_miss += 1;
        for (lvids[0..cnt]) |lv| {
            try self.a.alu_mi32(.cmp, .r8, @as(i32, @intCast(lv)) * 4, -1);
            misses[n_miss] = try self.a.jcc_rel32(.e);
            n_miss += 1;
        }
        try self.a.alu_mi32(.cmp, .rbx, jc.off_ev_dirty, 0);
        const j_mat = try self.a.jcc_rel32(.ne);
        self.a.patch_rel32(try self.a.call_rel32(), self.shared_ev_mat_pos);
        self.a.patch_rel32(j_mat, self.a.pos());
        try self.a.mov_rm16_zx(.rdx, .r10, jc.vm_off_ev_slots + @as(i32, depth - 1) * 2);
        try self.a.mov_rm64(.r9, .rbx, jc.off_ev_dst);
        try self.a.lea64_sib(.r9, .r9, .rdx, 2, 0);
        try self.a.mov_rm64(.r8, .rbx, jc.off_p2l_ptr);
        for (lvids[0..cnt], 0..) |lv, k| {
            try self.a.mov_rm32(.rax, .r8, @as(i32, @intCast(lv)) * 4);
            try self.a.mov_mr32(.r9, @as(i32, @intCast(k)) * 4, .rax);
        }
        try self.a.mov_mi32(.rbx, jc.off_ev_leaf, 0);
        try self.a.mov_mi32(.rbx, jc.off_ev_dirty, 1);
        const j_ok = try self.a.jmp_rel32();
        const slow_pos = self.a.pos();
        for (misses[0..n_miss]) |jp| self.a.patch_rel32(jp, slow_pos);
        try self.a.mov_ri32(.rax, c_vid);
        try self.emit_stack_push_w0();
        try self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        self.a.patch_rel32(j_ok, self.a.pos());
        _ = rel;
        return true;
    }

    // ---------------------------------------------------------------- instruction dispatch

    // ---------------------------------------------------------------- Tier A / B callers

    pub fn emit_check_u64_err(self: *JitCompiler, abs_pc: u32) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and self.shared_err_exit_pos > 0);
        assert(self.code.len > 0);
        try self.a.mov_rm64(.rbp, .rbx, jc.off_pent);
        try self.a.mov_rr64(.rdx, .rax);
        try self.a.shift_ri64(.shr, .rdx, 32);
        const j_err = try self.a.jcc_rel32(.ne);
        try self.cold(.err_ret, j_err, abs_pc, abs_pc - self.unit_base, .{});
    }

    pub fn emit_mk_tuple2(self: *JitCompiler, abs_pc: u32) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len);
        assert(self.shared_err_exit_pos > 0);
        try self.flush_tos();
        try self.a.mov_rm32(.rdx, .r13, -4);
        try self.a.mov_rm32(.rsi, .r13, -8);
        try self.a.alu_ri64(.sub, .r13, 8);
        try self.a.mov_rr64(.rdi, .rbx);
        try self.a.call_abs(@intFromPtr(&rt.jit_op_mk_tuple2));
        try self.emit_check_u64_err(abs_pc);
        try self.tos_push_reg(.rax);
    }

    // ---------------------------------------------------------------- stack & local ops

    // ---------------------------------------------------------------- var & packed slot loads

    /// Resolves any `eax` ValueId (perm, shared_curr, or scratch) to `r8 = &entry`, `r9 = ids`.
    /// Clobbers rax (on scratch), rdx, r8, r9, flags; preserves rcx, rsi, rdi, r10..r15.
    fn emit_resolve_entry_r8_ids_r9(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.code.len > 0 and self.shared_resolve_scratch_pos > 0);
        assert(self.a.pos() > 0);
        try self.a.test_rr32(.rax, .rax);
        const j_perm = try self.a.jcc_rel32(.ns);
        self.a.patch_rel32(try self.a.call_rel32(), self.shared_resolve_scratch_pos);
        const j_done = try self.a.jmp_rel32();
        self.a.patch_rel32(j_perm, self.a.pos());
        try self.a.lea64_sib(.rdx, .rax, .rax, 1, 0);
        try self.a.lea64_sib(.r8, .rbp, .rdx, 3, 0);
        try self.a.mov_rm64(.r9, .rbx, jc.off_pids);
        self.a.patch_rel32(j_done, self.a.pos());
    }

    pub fn emit_ev_begin_dom(
        self: *JitCompiler,
        sc: *const PackedSchema,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(inst.flags != 0 and self.tos_depth == 0);
        const vi = inst.a;
        const ok = inst.flags == 1 and vi < sc.n_vars and vi < 64 and blk: {
            const nd = sc.nodes[sc.var_roots[vi]];
            break :blk nd.kind == .fixed_fcn and nd.dom_kind == .perm_keys and
                nd.len > 0 and nd.len <= 8;
        };
        if (!ok) {
            self.cur_ev = invalid_u16;
            self.cur_ev_child = invalid_u16;
            self.cur_ev_nodes = @splat(invalid_u16);
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        }
        const nd = sc.nodes[sc.var_roots[vi]];
        const keys = sc.dom_keys[nd.key_start..][0..nd.len];
        var j_slow: [12]u32 = undefined;
        var n_slow: usize = 0;
        try self.a.mov_rm32(.rax, .r13, -4);
        try self.a.test_rr32(.rax, .rax);
        j_slow[n_slow] = try self.a.jcc_rel32(.s);
        n_slow += 1;
        try self.a.lea64_sib(.rdx, .rax, .rax, 1, 0);
        try self.a.lea64_sib(.r8, .rbp, .rdx, 3, 0);
        try self.a.mov_rm8_zx(.rdx, .r8, jc.entry_off_tag);
        try self.a.alu_ri32(.cmp, .rdx, jc.tag_set_enum);
        j_slow[n_slow] = try self.a.jcc_rel32(.ne);
        n_slow += 1;
        try self.a.alu_mi32(.cmp, .r8, jc.entry_off_b, 0);
        j_slow[n_slow] = try self.a.jcc_rel32(.ne);
        n_slow += 1;
        try self.a.alu_mi32(.cmp, .r8, jc.entry_off_n, nd.len);
        j_slow[n_slow] = try self.a.jcc_rel32(.ne);
        n_slow += 1;
        try self.a.mov_rm64(.r9, .rbx, jc.off_pids);
        try self.a.mov_rm32(.rdx, .r8, jc.entry_off_a);
        for (keys, 0..) |kv, k| {
            try self.a.mov_rm32_sib(.rax, .r9, .rdx, 2, @as(i32, @intCast(k)) * 4);
            try self.a.alu_ri32(.cmp, .rax, @bitCast(kv));
            j_slow[n_slow] = try self.a.jcc_rel32(.ne);
            n_slow += 1;
        }
        try self.emit_ev_begin(sc, vi, abs_pc, rel);
        for (j_slow[0..n_slow]) |jp| {
            try self.push_cold_at(.tier_b_except, jp, abs_pc, rel);
        }
    }

    pub fn emit_nxt_bitset_bit_op(
        self: *JitCompiler,
        start_b: i32,
        is_del: bool,
    ) error{OutOfMemory}!void {
        assert(start_b >= 0 and self.code.len > 0);
        try self.a.mov_rr32(.r8, .rcx);
        try self.a.shift_ri32(.shr, .r8, 5);
        try self.a.alu_ri32(.and_op, .rcx, 31);
        try self.a.mov_ri32(.rsi, 1);
        try self.a.shl_cl32(.rsi);
        try self.a.mov_rm64(.r10, .rbx, jc.off_nxtp);
        try self.a.mov_rm32_sib(.rax, .r10, .r8, 2, start_b);
        if (is_del) {
            try self.a.not_r32(.rsi);
            try self.a.alu_rr32(.and_op, .rax, .rsi);
        } else {
            try self.a.alu_rr32(.or_op, .rax, .rsi);
        }
        try self.a.mov_mr32_sib(.r10, .r8, 2, start_b, .rax);
        try self.a.mov_mi32(.rbx, jc.off_nxt_dirty, 1);
    }

    pub fn emit_set_cup_diff_cached(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and (inst.op == .set_cup or inst.op == .set_diff));
        assert(inst.flags <= 1);
        try self.flush_tos();
        const cop: u8 = if (inst.flags == 1)
            (if (inst.op == .set_cup)
                packed_row.WorkerOpCache.op_cup_elem
            else
                packed_row.WorkerOpCache.op_diff_elem)
        else
            (if (inst.op == .set_cup)
                packed_row.WorkerOpCache.op_cup
            else
                packed_row.WorkerOpCache.op_diff);
        const op_term: u32 = @as(u32, cop) *% packed_row.WorkerOpCache.hash_mul_op;
        try self.a.mov_rm64(.r9, .rbx, jc.off_op_cache);
        try self.a.test_rr64(.r9, .r9);
        const j1 = try self.a.jcc_rel32(.e);
        try self.a.mov_rm32(.rax, .r13, -8);
        try self.a.mov_rm32(.rcx, .r13, -4);
        try self.a.mov_rr32(.rdx, .rax);
        try self.a.alu_rr32(.or_op, .rdx, .rcx);
        try self.a.test_rr32(.rdx, .rdx);
        const j2 = try self.a.jcc_rel32(.s);
        try self.a.imul_rri32(.r8, .rax, @bitCast(packed_row.WorkerOpCache.hash_mul_a));
        try self.a.imul_rri32(.rdx, .rcx, @bitCast(packed_row.WorkerOpCache.hash_mul_b));
        try self.a.alu_rr32(.xor_op, .r8, .rdx);
        try self.a.alu_ri32(.xor_op, .r8, @bitCast(op_term));
        try self.a.mov_rr32(.rdx, .r8);
        try self.a.shift_ri32(.shr, .rdx, 16);
        try self.a.alu_rr32(.xor_op, .r8, .rdx);
        try self.a.alu_ri32(.and_op, .r8, @intCast(packed_row.WorkerOpCache.mask));
        try self.a.shift_ri32(.shl, .r8, 4);
        try self.a.lea64_sib(.r9, .r9, .r8, 0, 0);
        try self.a.cmp_mi8(.r9, 12, cop);
        const j3 = try self.a.jcc_rel32(.ne);
        try self.a.alu_rm32(.cmp, .rax, .r9, 0);
        const j4 = try self.a.jcc_rel32(.ne);
        try self.a.alu_rm32(.cmp, .rcx, .r9, 4);
        const j5 = try self.a.jcc_rel32(.ne);
        try self.a.mov_rm32(.rax, .r9, 8);
        try self.a.mov_mr32(.r13, -8, .rax);
        try self.a.alu_ri64(.sub, .r13, 4);
        const j_ok = try self.a.jmp_rel32();
        const miss_pos = self.a.pos();
        for ([_]u32{ j1, j2, j3, j4, j5 }) |jp| self.a.patch_rel32(jp, miss_pos);
        try self.emit_tier_a_stack_call(
            .u32_arg,
            @intFromPtr(&rt.jit_op_binary_stdlib),
            @as(u32, @backingInt(inst.op)) | (@as(u32, inst.flags) << 8),
            abs_pc,
        );
        self.a.patch_rel32(j_ok, self.a.pos());
    }

    pub fn emit_bitset_nxt_upd(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and self.code.len > 0);
        if (inst.flags == 3) return;
        const sc = self.schema orelse {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        };
        const vi = inst.a;
        if (vi >= sc.n_vars or vi >= 64) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        }
        if (inst.flags == 1) {
            const bit: u64 = @as(u64, 1) << @intCast(vi);
            try self.a.mov_ri64(.r10, bit);
            try self.a.test_mr64(.rbx, jc.off_nmask, .r10);
            const j_dup = try self.a.jcc_rel32(.ne);
            self.a.patch_rel32(j_dup, self.exit_fallback_pos);
            try self.emit_ensure_nxt_copied();
            try self.a.mov_ri64(.r10, bit);
            try self.a.alu_mr64(.or_op, .rbx, jc.off_nmask, .r10);
            try self.a.mov_rm32(.rdx, .rbx, jc.off_nasg);
            try self.a.mov_rm64(.r8, .rbx, jc.off_trail);
            try self.a.mov_mi8_sib(.r8, .rdx, 0, 0, @intCast(vi));
            try self.a.alu_ri32(.add, .rdx, 1);
            try self.a.mov_mr32(.rbx, jc.off_nasg, .rdx);
            return;
        }
        const univ = sc.bitset_univ_of_var(vi) orelse {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        };
        if (univ.perm_to_bit.len == 0) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        }
        const is_filter = inst.flags >= 4;
        const is_del = (inst.flags & 2) != 0;
        var j_slow: [4]u32 = undefined;
        var n_slow: usize = 0;
        var j_false: u32 = 0;
        if (is_filter) {
            try self.a.mov_rm32(.rax, .r13, -4);
            try self.a.alu_ri32(.cmp, .rax, 1);
            j_slow[n_slow] = try self.a.jcc_rel32(.a);
            n_slow += 1;
            try self.a.test_rr32(.rax, .rax);
            j_false = try self.a.jcc_rel32(.e);
            try self.a.mov_rm32(.rax, .r14, @as(i32, inst.b) * 4);
        } else {
            try self.a.mov_rm32(.rax, .r13, -4);
        }
        try self.a.alu_ri32(.cmp, .rax, @intCast(univ.perm_to_bit.len));
        j_slow[n_slow] = try self.a.jcc_rel32(.ae);
        n_slow += 1;
        try self.a.mov_ri64(.r11, @intFromPtr(univ.perm_to_bit.ptr));
        try self.a.mov_rm16_zx_sib(.rcx, .r11, .rax, 1, 0);
        try self.a.alu_ri32(.cmp, .rcx, packed_row.BitsetUniv.bit_none);
        j_slow[n_slow] = try self.a.jcc_rel32(.e);
        n_slow += 1;
        const start_b: i32 = @as(i32, sc.var_slot_start[vi]) * 4;
        try self.emit_nxt_bitset_bit_op(start_b, is_del);
        if (j_false != 0) self.a.patch_rel32(j_false, self.a.pos());
        try self.a.alu_ri64(.sub, .r13, 4);
        const j_ok = try self.a.jmp_rel32();
        const slow_pos = self.a.pos();
        for (j_slow[0..n_slow]) |jp| self.a.patch_rel32(jp, slow_pos);
        try self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        self.a.patch_rel32(j_ok, self.a.pos());
    }

    pub fn emit_pair_loop_init(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(inst.op == .pair_quant_init or inst.op == .pair_iter_push);
        if (inst.b >= self.unit_len) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_loop), abs_pc);
        }
        const is_quant = inst.op == .pair_quant_init;
        const is_fa: u32 = if (is_quant) (inst.flags & 1) else 0;
        const slot_flags: u32 = @as(u32, inst.a) | (is_fa << 16);
        try self.flush_tos();
        try self.a.mov_rm32(.rsi, .r13, -4);
        try self.a.mov_rm32(.rdx, .r13, -8);
        try self.a.alu_ri64(.sub, .r13, 8);
        try self.a.mov_mr64(.rbx, jc.off_sp, .r13);
        try self.a.mov_rr64(.rdi, .rbx);
        try self.a.mov_ri32(.rcx, slot_flags);
        try self.a.call_abs(@intFromPtr(&rt.jit_op_pair_loop));
        try self.a.mov_rm64(.rbp, .rbx, jc.off_pent);
        try self.a.test_rr32(.rax, .rax);
        const j_started = try self.a.jcc_rel32(.e);
        try self.a.alu_ri32(.cmp, .rax, 1);
        try self.push_cold_at(.err_ret, try self.a.jcc_rel32(.ne), abs_pc, rel);
        if (is_quant) {
            try self.a.mov_mi32(.r13, 0, is_fa);
            try self.a.alu_ri64(.add, .r13, 4);
        }
        try self.emit_jump_to_rel(rel, inst.b);
        self.a.patch_rel32(j_started, self.a.pos());
    }

    // ---------------------------------------------------------------- ISA-specific cold stubs

    /// Cold kinds whose entry/exit sequence is x64-specific; the rest live in `jit_lower_cold`.
    pub fn emit_one_cold_arch(self: *JitCompiler, cs: ColdStub) error{OutOfMemory}!void {
        assert(cs.abs_pc < self.code.len and self.tos_depth == 0);
        assert(cs.tos_in <= 2);
        switch (cs.kind) {
            .leaf => {
                if (cs.tos_in >= 1) try self.a.mov_mr32(.r13, 0, .r10);
                if (cs.tos_in == 2) try self.a.mov_mr32(.r13, 4, .r11);
                try self.a.mov_rr64(.rdi, .rbx);
                try self.a.mov_rr32(.rsi, .rax);
                try self.a.call_abs(@intFromPtr(&rt.jit_val_of_leaf));
                if (cs.tos_in >= 1) try self.a.mov_rm32(.r10, .r13, 0);
                if (cs.tos_in == 2) try self.a.mov_rm32(.r11, .r13, 4);
                const j = try self.a.jmp_rel32();
                self.a.patch_rel32(j, cs.resume_pos);
            },
            .eval_failed => {
                try self.a.mov_mi32(.rbx, jc.off_otag, rt.out_eval_failed);
                try self.a.mov_ri32(.rsi, cs.abs_pc);
                self.a.patch_rel32(try self.a.jmp_rel32(), self.shared_err_exit_pos);
            },
            .err_ret => {
                try self.a.mov_ri32(.rsi, cs.abs_pc);
                self.a.patch_rel32(try self.a.jmp_rel32(), self.shared_err_exit_pos);
            },
            .guard_fail => {
                try self.a.mov_ri32(.rsi, cs.abs_pc);
                self.a.patch_rel32(try self.a.jmp_rel32(), self.shared_guard_fail_pos);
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
        assert(self.code.len > 0);
        try self.a.mov_rr64(.rdi, .rbx);
        const is_rec = cs.kind == .tier_a_intern_ev_rec or cs.kind == .tier_a_intern_assign_rec;
        if (!is_rec and cs.tos_in == 1) {
            try self.a.mov_rr32(.rsi, .r10);
        } else {
            const stk_off: i32 = if (is_rec) @bitCast(@as(u32, @truncate(cs.aux))) else -4;
            try self.a.mov_rm32(.rsi, .r13, stk_off);
        }
        if (cs.kind == .tier_a_intern_ev or cs.kind == .tier_a_intern_ev_rec) {
            try self.a.mov_rm64(.r10, .rbx, jc.off_vm);
            try self.a.mov_rm16_zx(.rdx, .r10, jc.vm_off_ev_var);
        } else {
            const vi: u32 = if (cs.kind == .tier_a_intern_assign_rec) cs.aux2 else @intCast(cs.aux);
            try self.a.mov_ri32(.rdx, vi);
        }
        try self.a.call_abs(@intFromPtr(&rt.jit_intern_leaf));
        try self.emit_check_u64_err(cs.abs_pc);
        try self.a.mov_rm64(.r15, .rbx, jc.off_gleaf);
        try self.a.mov_rr32(.rcx, .rax);
        if (cs.kind == .tier_a_intern_ev_rec) {
            try self.a.mov_rm64(.r10, .rbx, jc.off_vm);
            const es_off: i32 = jc.vm_off_ev_slots + @as(i32, @intCast(cs.aux2)) * 2;
            try self.a.mov_rm16_zx(.rdx, .r10, es_off);
            try self.a.mov_rm64(.r8, .rbx, jc.off_ev_dst);
            try self.a.lea64_sib(.r8, .r8, .rdx, 2, 0);
        } else if (cs.kind == .tier_a_intern_assign_rec) {
            try self.a.mov_rm64(.r8, .rbx, jc.off_nxtp);
            if (cs.aux3 != 0) try self.a.alu_ri64(.add, .r8, @intCast(cs.aux3));
        }
        const j = try self.a.jmp_rel32();
        self.a.patch_rel32(j, cs.resume_pos);
    }
};

fn free_exec_mem(ptr: [*]align(page_size) u8, len: usize) void {
    assert(len > 0 and len % page_size == 0);
    _ = std.os.linux.munmap(ptr, len);
}

/// Maps `bytes` read+execute (null on mmap/mprotect failure).
fn map_exec(bytes: []const u8) ?struct { ptr: [*]align(page_size) u8, len: usize } {
    assert(bytes.len > 0 and page_size >= 4096);
    const map_len = std.mem.alignForward(usize, bytes.len, page_size);
    const raw = std.os.linux.mmap(
        null,
        map_len,
        .{ .READ = true, .WRITE = true },
        .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
        -1,
        0,
    );
    if (std.os.linux.errno(raw) != .SUCCESS) return null;
    const ptr: [*]align(page_size) u8 = @ptrFromInt(raw);
    @memcpy(ptr[0..bytes.len], bytes);
    const mp = std.os.linux.mprotect(ptr, map_len, .{ .READ = true, .EXEC = true });
    if (std.os.linux.errno(mp) != .SUCCESS) {
        _ = std.os.linux.munmap(ptr, map_len);
        return null;
    }
    return .{ .ptr = ptr, .len = map_len };
}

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
