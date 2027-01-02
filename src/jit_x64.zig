//! Pure-Zig in-process native x86_64 machine-code JIT compiler over `general_ir` bytecode.
//! Round 2 architecture: basic-block stack headroom guards, peephole comparison+branch and
//! const-arith fusion, inline `except_var_*`, inline `choice_disj` + fast `.disj` backtrack,
//! inline `set_enum`/`interval`/`bitset` quantifiers, inline `field_access`/`fcn_apply`/`in_set`,
//! and direct Tier A / Tier B specialized helpers (zero `step_op_dyn`, zero `zig_probe_stack`).
const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const arch = @import("jit_arch.zig");
const general_ir = @import("general_ir.zig");
const jc = @import("jit_common.zig");
const mac_x64 = @import("jit_mac_x64.zig");
const packed_row = @import("packed_row.zig");
const rt = @import("jit_rt.zig");
const value = @import("value.zig");
const lt = @import("jit_lower_tos.zig");
const x64 = @import("x64_asm.zig");
const lc = @import("jit_lower_cold.zig");
const lo = @import("jit_lower_ops.zig");
const lcl = @import("jit_lower_call.zig");
const lf = @import("jit_lower_fused_br.zig");
const lpk = @import("jit_lower_fused_packed.zig");
const ld = @import("jit_lower_dom.zig");
const lm = @import("jit_lower_member.zig");
const le = @import("jit_lower_ev.zig");
const lex = @import("jit_lower_except.zig");
const a64_ops = @import("jit_a64_ops.zig");
const la = @import("jit_lower_assign.zig");
const lch = @import("jit_lower_choice.zig");
const exec_mem = @import("jit_exec_mem.zig");
const stubs = @import("jit_x64_stubs.zig");

const PackedSchema = packed_row.PackedSchema;
const Inst = general_ir.Inst;
const CompiledModel = general_ir.CompiledModel;
const PackedCode = general_ir.PackedCode;

pub const supported: bool = builtin.target.cpu.arch == .x86_64 and builtin.target.os.tag == .linux;
pub const exec_run = rt.exec_run;
const invalid_pc: u32 = rt.invalid_pc;
const invalid_u16: u16 = general_ir.invalid_u16;

comptime {
    if (supported) assert(jc.layout_ok);
}

pub const NativeJit = jc.NativeJit(
    supported,
    lc.CompileUnit(JitCompiler).run,
    exec_mem.free_linux_exec_mem,
);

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
    shared_load_two_ints_pos: u32 = 0,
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
    rec_descs: std.ArrayList(rt.JitRecDesc) = .empty,
    next_ctor_site: u32 = 0,
    ctor_buf_tag: u32 = 1,

    pub const deinit = jc.deinit_compiler;

    // ---------------------------------------------------------------- shared lowering hooks
    // TOS/cold plumbing and slot loaders live in `jit_lower_tos`; they resolve at comptime here.

    pub const mac = mac_x64;
    pub const R = mac_x64.R;
    pub const Miss = arch.Miss;
    pub const arch_supported = supported;
    pub const finalize_exec = exec_mem.map_linux_exec;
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
    pub const emit_resolve_entry = emit_resolve_entry_r8_ids_r9;
    pub const reg_w0: x64.Reg = .rax;
    pub const reg_w1: x64.Reg = .rcx;
    pub const reg_w2: x64.Reg = .rdx;
    pub const reg_w3: x64.Reg = .rsi;
    pub const native_bitset_nxt_upd = true;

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
        assert(tmp != .rbx);
        assert(tmp != .rsp);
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
        assert(abs_pc < self.code.len);
        assert(self.shared_err_exit_pos > 0);
        try self.a.mov_rm64(.r13, .rbx, jc.off_sp);
        try self.a.mov_rm64(.rbp, .rbx, jc.off_pent);
        try self.a.test_rr32(.rax, .rax);
        const j_err = try self.a.jcc_rel32(.ne);
        try self.cold(.err_ret, j_err, abs_pc, abs_pc - self.unit_base, .{});
    }

    /// Back-edge step budget: falls back to the interpreter once `steps_rem` runs out.
    pub fn emit_step_budget_check(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.exit_fallback_pos > 0);
        assert(self.code.len > 0);
        try self.a.alu_mi64(.sub, .rbx, jc.off_steps, 1);
        const jf = try self.a.jcc_rel32(.le);
        self.a.patch_rel32(jf, self.exit_fallback_pos);
    }

    // ---------------------------------------------------------------- shared stubs

    pub fn emit_shared_stubs(self: *JitCompiler) error{OutOfMemory}!void {
        return stubs.emit_shared_stubs(self);
    }

    /// Copies `cnt` u32 dwords from `[src + src_off]` to `[dst + dst_off]`.
    /// Clobbers `rcx` (and `rax, rsi, rdi` when `cnt > 64`) and `xmm0, xmm1`.
    pub fn emit_copy_dwords_fixed(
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
    pub fn emit_copy_dwords_dyn(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.a.pos() > 0);
        assert(self.code.len > 0);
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

    pub fn emit_load_pinned(self: *JitCompiler) error{OutOfMemory}!void {
        assert(jc.off_cur == 0);
        assert(jc.off_sp == 8);
        try self.a.mov_rm64(.r12, .rbx, jc.off_cur);
        try self.a.mov_rm64(.r13, .rbx, jc.off_sp);
        try self.a.mov_rm64(.r14, .rbx, jc.off_loc);
        try self.a.mov_rm64(.r15, .rbx, jc.off_gleaf);
        try self.a.mov_rm64(.rbp, .rbx, jc.off_pent);
        assert(self.a.pos() > 0);
    }

    // ---------------------------------------------------------------- peephole fusion

    pub const emit_ev_begin_dom = lex.emit_ev_begin_dom;
    pub const emit_bitset_nxt_upd = a64_ops.emit_bitset_nxt_upd;
    pub const try_emit_fused_ev_write_cur_var = a64_ops.try_emit_fused_ev_write_cur_var;
    pub const try_emit_fused_ev_write_const = a64_ops.try_emit_fused_ev_write_const;

    // ---------------------------------------------------------------- instruction dispatch

    // ---------------------------------------------------------------- Tier A / B callers

    pub fn emit_check_u64_err(self: *JitCompiler, abs_pc: u32) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len);
        assert(self.shared_err_exit_pos > 0);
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
        assert(self.code.len > 0);
        assert(self.shared_resolve_scratch_pos > 0);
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

    pub fn emit_nxt_bitset_bit_op(
        self: *JitCompiler,
        start_b: i32,
        is_del: bool,
    ) error{OutOfMemory}!void {
        assert(start_b >= 0);
        assert(self.code.len > 0);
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
        try self.a.mov_mi8(.rbx, jc.ctx_off("mat_nxt_armed"), 0);
    }

    // ---------------------------------------------------------------- ISA-specific cold stubs

    /// Cold kinds whose entry/exit sequence is x64-specific; the rest live in `jit_lower_cold`.
    pub fn emit_one_cold_arch(self: *JitCompiler, cs: ColdStub) error{OutOfMemory}!void {
        assert(cs.abs_pc < self.code.len);
        assert(self.tos_depth == 0);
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
        assert(cs.abs_pc < self.code.len);
        assert(cs.resume_pos > 0);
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

comptime {
    arch.conform(JitCompiler);
}
