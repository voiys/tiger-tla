//! Emitter state for the MSL 3.1 / CUDA C++ kernel emitter. The `emit_*` methods live in the
//! `gpu_msl_emit_*` siblings and are re-exposed here as method aliases so call sites stay
//! `self.emit_x(...)`.

const std = @import("std");
const assert = std.debug.assert;
const gpu_ir = @import("gpu_ir.zig");

const guard = @import("gpu_msl_emit_guard.zig");
const hash = @import("gpu_msl_emit_hash.zig");
const kernel = @import("gpu_msl_emit_kernel.zig");
const tables = @import("gpu_msl_emit_tables.zig");
const types = @import("gpu_msl_types.zig");
const direct = @import("gpu_msl_emit_direct.zig");
const direct_val = @import("gpu_msl_emit_direct_val.zig");
const update = @import("gpu_msl_emit_update.zig");
const vm = @import("gpu_msl_emit_vm.zig");
const words = @import("gpu_msl_emit_words.zig");
const direct_ops = @import("gpu_msl_emit_direct_ops.zig");
const direct_wr = @import("gpu_msl_emit_direct_wr.zig");

const Allocator = std.mem.Allocator;
const GpuProgram = gpu_ir.GpuProgram;
const Target = types.Target;
const ProgUsage = types.ProgUsage;
const DirectActPlan = types.DirectActPlan;

/// Kernel-text builder: owns the output buffer and the per-program analysis state.
pub const Emitter = struct {
    gpa: Allocator,
    buf: std.ArrayList(u8) = .empty,
    prog: *const GpuProgram,
    target: Target,
    visited_mode: gpu_ir.VisitedMode = .hash,
    trace_parents: bool = false,
    usage: ProgUsage = .{},
    direct_plans: []?DirectActPlan = &.{},
    constraint_plan: ?DirectActPlan = null,
    inv_plans: []?DirectActPlan = &.{},
    implied_plans: []?DirectActPlan = &.{},
    in_value_mode: bool = false,
    val_has_nxt: bool = false,

    pub fn free_plans(self: *Emitter) void {
        assert(self.prog.total_bits < gpu_ir.kind_bits(self.prog.word_kind));
        if (self.constraint_plan) |*cp| cp.deinit(self.gpa);
        self.constraint_plan = null;
        for (self.inv_plans) |*p| if (p.*) |*ip| ip.deinit(self.gpa);
        if (self.inv_plans.len > 0) self.gpa.free(self.inv_plans);
        self.inv_plans = &.{};
        for (self.implied_plans) |*p| if (p.*) |*ip| ip.deinit(self.gpa);
        if (self.implied_plans.len > 0) self.gpa.free(self.implied_plans);
        self.implied_plans = &.{};
        for (self.direct_plans) |*p| if (p.*) |*dp| dp.deinit(self.gpa);
        if (self.direct_plans.len > 0) self.gpa.free(self.direct_plans);
        self.direct_plans = &.{};
        assert(self.direct_plans.len == 0);
    }

    pub fn deinit(self: *Emitter) void {
        assert(self.buf.items.len <= self.buf.capacity);
        assert(self.prog.total_bits < gpu_ir.kind_bits(self.prog.word_kind));
        self.free_plans();
        self.buf.deinit(self.gpa);
    }

    pub fn str(self: *Emitter, text: []const u8) Allocator.Error!void {
        assert(text.len <= 1024 * 1024);
        assert(self.buf.items.len <= self.buf.capacity);
        try self.buf.appendSlice(self.gpa, text);
    }

    pub fn fmt(self: *Emitter, comptime pattern: []const u8, args: anytype) Allocator.Error!void {
        assert(pattern.len > 0);
        assert(self.buf.items.len <= self.buf.capacity);
        try self.buf.print(self.gpa, pattern, args);
    }

    pub fn fn_qual(self: *const Emitter) []const u8 {
        assert(@backingInt(self.target) <= 1);
        const q = if (self.target == .msl) "static inline" else "__device__ __forceinline__";
        assert(q.len > 0);
        return q;
    }

    pub fn const_qual(self: *const Emitter) []const u8 {
        assert(@backingInt(self.target) <= 1);
        const q = if (self.target == .msl) "constant" else "static __constant__";
        assert(q.len > 0);
        return q;
    }

    pub fn thr_ref(self: *const Emitter) []const u8 {
        assert(@backingInt(self.target) <= 1);
        const q = if (self.target == .msl) "thread " else "";
        assert(self.target != .cuda or q.len == 0);
        return q;
    }

    pub fn vis_param_type(self: *const Emitter) []const u8 {
        assert(@backingInt(self.target) <= 1);
        if (self.target == .msl) {
            assert(self.target == .msl);
            return "device atomic_uint*";
        }
        if (self.visited_mode == .dense_bitmap or self.visited_mode == .quotient_u32) {
            return "u32*";
        }
        const s = switch (self.prog.hash_layout.strategy) {
            .exact_u32 => "u32*",
            .exact_u64, .fp64_verify_slot => "unsigned long long*",
        };
        assert(s.len > 0);
        return s;
    }

    // gpu_msl_emit_words.zig
    pub const emit_word_lit = words.emit_word_lit;
    pub const emit_banner = words.emit_banner;
    pub const emit_preamble = words.emit_preamble;
    pub const emit_word_type_and_ops = words.emit_word_type_and_ops;
    pub const emit_msl_simd_helpers = words.emit_msl_simd_helpers;
    pub const emit_scalar_word_ops = words.emit_scalar_word_ops;
    pub const emit_wide_word_ops = words.emit_wide_word_ops;
    pub const emit_tpl = words.emit_tpl;
    pub const emit_tpl_table = words.emit_tpl_table;
    pub const emit_wide_field_ops = words.emit_wide_field_ops;
    // gpu_msl_emit_hash.zig
    pub const emit_structs_and_hash_table = hash.emit_structs_and_hash_table;
    pub const emit_violation_recorder = hash.emit_violation_recorder;
    pub const emit_hash_exact = hash.emit_hash_exact;
    pub const emit_hash_dense = hash.emit_hash_dense;
    pub const emit_hash_quotient = hash.emit_hash_quotient;
    pub const emit_hash_wide = hash.emit_hash_wide;
    pub const emit_msl_slot_helpers = hash.emit_msl_slot_helpers;
    pub const emit_msl_load_slot = hash.emit_msl_load_slot;
    pub const emit_hash_wide_msl = hash.emit_hash_wide_msl;
    pub const emit_cuda_slot_helpers = hash.emit_cuda_slot_helpers;
    pub const emit_hash_wide_cuda = hash.emit_hash_wide_cuda;
    // gpu_msl_emit_tables.zig
    pub const emit_model_constants = tables.emit_model_constants;
    pub const emit_u64_table = tables.emit_u64_table;
    pub const emit_word_table = tables.emit_word_table;
    pub const emit_seq_table = tables.emit_seq_table;
    pub const emit_fcn_table = tables.emit_fcn_table;
    pub const emit_bit_rule_tables = tables.emit_bit_rule_tables;
    pub const emit_pop_grid_table = tables.emit_pop_grid_table;
    pub const emit_bytecode_table = tables.emit_bytecode_table;
    pub const emit_op_rec = tables.emit_op_rec;
    pub const emit_zop = tables.emit_zop;
    pub const emit_rop = tables.emit_rop;
    pub const emit_layout_op = tables.emit_layout_op;
    pub const emit_field_op = tables.emit_field_op;
    pub const emit_loop_op = tables.emit_loop_op;
    pub const emit_range_op = tables.emit_range_op;
    pub const emit_one_op_rec = tables.emit_one_op_rec;
    pub const emit_one_op_rec_mid = tables.emit_one_op_rec_mid;
    pub const emit_seq_write_op = tables.emit_seq_write_op;
    pub const emit_one_op_rec_hi = tables.emit_one_op_rec_hi;
    // gpu_msl_emit_vm.zig
    pub const emit_pred_test_expr = vm.emit_pred_test_expr;
    pub const emit_fast_pred_fn = vm.emit_fast_pred_fn;
    pub const emit_vm_helpers = vm.emit_vm_helpers;
    pub const emit_seq_write_helper = vm.emit_seq_write_helper;
    pub const emit_vm_shared_cases = vm.emit_vm_shared_cases;
    pub const emit_vm_eval_fn = vm.emit_vm_eval_fn;
    pub const noinline_qual = vm.noinline_qual;
    pub const emit_vm_action_sig = vm.emit_vm_action_sig;
    pub const emit_vm_action_fn = vm.emit_vm_action_fn;
    pub const emit_invariants_and_constraints = vm.emit_invariants_and_constraints;
    pub const emit_check_all_invariants = vm.emit_check_all_invariants;
    pub const emit_implied_actions_and_key = vm.emit_implied_actions_and_key;
    // gpu_msl_emit_guard.zig
    pub const emit_delta_helpers = guard.emit_delta_helpers;
    pub const emit_compact_guard_cond = guard.emit_compact_guard_cond;
    pub const emit_lane_expr = guard.emit_lane_expr;
    pub const emit_swar_2bit_all = guard.emit_swar_2bit_all;
    pub const emit_compact_guards_opt = guard.emit_compact_guards_opt;
    pub const emit_swar_disj_check = guard.emit_swar_disj_check;
    pub const emit_pat_group_any = guard.emit_pat_group_any;
    pub const emit_reject_patterns_body = guard.emit_reject_patterns_body;
    pub const emit_one_delta_fn = guard.emit_one_delta_fn;
    // gpu_msl_emit_update.zig
    pub const emit_rule_update_stmt = update.emit_rule_update_stmt;
    pub const emit_update_val_assign = update.emit_update_val_assign;
    pub const emit_seq_update_stmt = update.emit_seq_update_stmt;
    pub const emit_seq_update_dense = update.emit_seq_update_dense;
    pub const emit_reencode_elem = update.emit_reencode_elem;
    pub const emit_seq_update_slow_hdr = update.emit_seq_update_slow_hdr;
    pub const emit_seq_update_slow = update.emit_seq_update_slow;
    // gpu_msl_emit_kernel.zig
    pub const emit_candidate_helper = kernel.emit_candidate_helper;
    pub const emit_kernel_entry = kernel.emit_kernel_entry;
    pub const emit_kernel_entry_msl = kernel.emit_kernel_entry_msl;
    pub const emit_kernel_entry_cuda = kernel.emit_kernel_entry_cuda;
    pub const emit_msl_aux_kernels = kernel.emit_msl_aux_kernels;
    pub const emit_kernel_expand_body = kernel.emit_kernel_expand_body;
    pub const emit_kernel_action_call = kernel.emit_kernel_action_call;
    // gpu_msl_emit_direct.zig
    pub const emit_direct_action_sig = direct.emit_direct_action_sig;
    pub const emit_direct_action_fn = direct.emit_direct_action_fn;
    pub const emit_direct_action_body = direct.emit_direct_action_body;
    pub const emit_direct_action_cfg = direct.emit_direct_action_cfg;
    pub const emit_direct_value_fn = direct_val.emit_direct_value_fn;
    pub const try_emit_direct_ne_run = direct.try_emit_direct_ne_run;
    pub const emit_direct_loop_hdr = direct.emit_direct_loop_hdr;
    pub const emit_direct_loop_open = direct.emit_direct_loop_open;
    pub const emit_direct_loop_close = direct.emit_direct_loop_close;
    // gpu_msl_emit_direct_ops.zig
    pub const emit_direct_op_lo = direct_ops.emit_direct_op_lo;
    pub const emit_direct_read_field = direct_ops.emit_direct_read_field;
    pub const emit_direct_op_arith = direct_ops.emit_direct_op_arith;
    pub const emit_direct_int_bin = direct_ops.emit_direct_int_bin;
    pub const emit_direct_op_mid = direct_ops.emit_direct_op_mid;
    pub const emit_direct_op_seq = direct_ops.emit_direct_op_seq;
    pub const emit_direct_op_hi = direct_ops.emit_direct_op_hi;
    pub const emit_direct_field_write = direct_ops.emit_direct_field_write;
    // gpu_msl_emit_direct_wr.zig
    pub const emit_direct_op_write = direct_wr.emit_direct_op_write;
    pub const emit_direct_mask_write = direct_wr.emit_direct_mask_write;
    pub const emit_direct_op_extra = direct_wr.emit_direct_op_extra;
    pub const emit_direct_fcn_key_lookup = direct_wr.emit_direct_fcn_key_lookup;
    pub const emit_direct_fcn_index = direct_wr.emit_direct_fcn_index;
    pub const emit_direct_except_upd = direct_wr.emit_direct_except_upd;
};
