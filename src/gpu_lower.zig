//! General Composite-Domain GPU Lowerer (`gpu_lower.zig`).
//!
//! Invoked by `gpu_ir.lower_env` for every finite-domain model: flat and composite domains,
//! nested functions `[D1 -> [D2 -> T]]`, nested records, bounded sequences inside functions,
//! wide bitsets `SUBSET M` with >64 elements, flat `SYMMETRY`/`VIEW`, and recursive `Sum`.
//!
//! Lowers any finite-domain TLA+ safety specification generally (zero spec-name hacks, zero
//! runtime recursion) into `gpu_ir.GpuProgram`, ready for MSL 3.1 / CUDA codegen and `gpu_sim`.

const actions_mod = @import("gpu_lower_actions.zig");
const apply_mod = @import("gpu_lower_apply.zig");
const assign_mod = @import("gpu_lower_assign.zig");
const assign_seq_mod = @import("gpu_lower_assign_seq.zig");
const choose_mod = @import("gpu_lower_choose.zig");
const coerce_mod = @import("gpu_lower_coerce.zig");
const ctx_mod = @import("gpu_lower_ctx.zig");
const dompool_mod = @import("gpu_lower_dompool.zig");
const drive_mod = @import("gpu_lower_drive.zig");
const dyn_mod = @import("gpu_lower_dyn.zig");
const emit_mod = @import("gpu_lower_emit.zig");
const except_mod = @import("gpu_lower_except.zig");
const fold_mod = @import("gpu_lower_fold.zig");
const gpu_ir = @import("gpu_ir.zig");
const std = @import("std");
const GpuOp = gpu_ir.GpuOp;
const WordKind = gpu_ir.WordKind;
const WordVal = gpu_ir.WordVal;
const ir = @import("bitpack_ir.zig");
const layout_mod = @import("gpu_lower_layout.zig");
const lower_types = @import("gpu_lower_types.zig");
const ExprFrame = lower_types.ExprFrame;
const SymBinding = lower_types.SymBinding;
const multi_mod = @import("gpu_lower_multi.zig");
const node_mod = @import("gpu_lower_node.zig");
const pointeq_mod = @import("gpu_lower_pointeq.zig");
const plan = @import("plan.zig");
const program_mod = @import("gpu_lower_program.zig");
const rules = @import("gpu_lower_rules.zig");
const setmap_mod = @import("gpu_lower_setmap.zig");
const split_mod = @import("gpu_lower_split.zig");
const static_mod = @import("gpu_lower_static.zig");
const steps_mod = @import("gpu_lower_steps.zig");
const witness_mod = @import("gpu_lower_witness.zig");

pub const max_items: u32 = 512;
pub const max_subset_elems: u32 = plan.AotThresholds.max_subset_elems;
pub const max_work = lower_types.max_work;
pub const max_total_branches: u32 = plan.AotThresholds.max_total_branches;
pub const max_total_ops: u32 = plan.AotThresholds.max_total_ops;
pub const max_host_regions: u32 = plan.AotThresholds.max_host_regions;
pub const max_host_root_actions: u32 = plan.AotThresholds.max_host_root_actions;
pub const max_const_steps: u64 = 1 << 17;
pub const max_flat_sym_perms: u32 = 256;
pub const Term = lower_types.Term;
pub const DomId = lower_types.DomId;
pub const RecFieldDom = lower_types.RecFieldDom;
pub const DomKind = lower_types.DomKind;
pub const DomNode = lower_types.DomNode;
pub const VarLayoutInfo = lower_types.VarLayoutInfo;
pub const ValKind = lower_types.ValKind;
pub const Place = lower_types.Place;
pub const Err = lower_types.Err;
pub const BtorScalar = rules.BtorScalar;
pub const BtorVarDom = rules.BtorVarDom;
pub const RetainedBtorLayout = rules.RetainedBtorLayout;
pub const infer_btor_layout = rules.infer_btor_layout;
pub const ExtCtx = ctx_mod.ExtCtx;
pub const map_eval_err = dompool_mod.map_eval_err;
pub const range_of_ints = dompool_mod.range_of_ints;
pub const DomPool = dompool_mod.DomPool;
pub const scan_term_for_domains = layout_mod.scan_term_for_domains;
pub const record_seq_cap = layout_mod.record_seq_cap;
pub const LayoutTables = layout_mod.LayoutTables;

pub const ExtCompiler = struct {
    ctx: ExtCtx,
    pool: *DomPool,
    vars: []const VarLayoutInfo,
    tables: *LayoutTables,
    word_kind: WordKind,
    total_bits: u32,
    state_mask: WordVal,
    ops: std.ArrayList(GpuOp) = .empty,
    actions: std.ArrayList(gpu_ir.GpuAction) = .empty,
    bit_rules: std.ArrayList(gpu_ir.GpuBitRule) = .empty,
    delta_rules: std.ArrayList(gpu_ir.GpuDeltaRule) = .empty,
    rule_updates: std.ArrayList(gpu_ir.GpuRuleUpdate) = .empty,
    compact_guards: std.ArrayList(ir.CompactGuard) = .empty,
    pred_ops: std.ArrayList(gpu_ir.GpuPredOp) = .empty,
    pattern_masks: std.ArrayList(WordVal) = .empty,
    pattern_values: std.ArrayList(WordVal) = .empty,
    action_inv_indices: []const ir.Range = &.{},
    inv_indices: []const u32 = &.{},
    constraints_fast: ?gpu_ir.GpuFastPred = null,
    host_regions: std.ArrayList(gpu_ir.HostRegion) = .empty,
    tape_start: u32 = 0,
    binds: std.ArrayList(SymBinding) = .empty,
    next_local: u4 = 0,
    prime_depth: u32 = 0,
    at_place: ?Place = null,
    at_val_kind: ?ValKind = null,
    /// Catch snapshot of the node `eval_node_or_host` is compiling right now (null otherwise).
    cur_eval: ?ExprFrame = null,
    exact_generated: bool = true,
    decline_reason: ?[]const u8 = null,

    // gpu_lower_emit.zig
    pub const host_region_budget_ok = emit_mod.host_region_budget_ok;
    pub const emit = emit_mod.emit;
    pub const pc = emit_mod.pc;
    pub const emit_jump = emit_mod.emit_jump;
    pub const patch_jump = emit_mod.patch_jump;
    pub const begin_tape = emit_mod.begin_tape;
    pub const end_tape = emit_mod.end_tape;
    pub const read_bit_op = emit_mod.read_bit_op;
    pub const read_bit_item_op = emit_mod.read_bit_item_op;
    pub const find_bit_item = emit_mod.find_bit_item;
    pub const patch_all = emit_mod.patch_all;
    pub const emit_quant_finish = emit_mod.emit_quant_finish;
    pub const push_eval = emit_mod.push_eval;
    pub const push_assign = emit_mod.push_assign;
    pub const emit_bail_unless = emit_mod.emit_bail_unless;
    pub const emit_bail_if = emit_mod.emit_bail_if;
    pub const emit_else_push = emit_mod.emit_else_push;
    pub const emit_push_cmp = emit_mod.emit_push_cmp;
    pub const emit_write_field = emit_mod.emit_write_field;
    pub const seq_elem_field = emit_mod.seq_elem_field;
    pub const resolve_matching_seq = emit_mod.resolve_matching_seq;
    pub const emit_seq_cap_guard = emit_mod.emit_seq_cap_guard;
    pub const emit_seq_slice_load = emit_mod.emit_seq_slice_load;
    pub const push_assign_at = emit_mod.push_assign_at;
    pub const lookup_sym = emit_mod.lookup_sym;
    pub const has_local_bind = emit_mod.has_local_bind;
    pub const var_mask = emit_mod.var_mask;
    pub const dom_mask = emit_mod.dom_mask;
    pub const eval_const_fcn_key = emit_mod.eval_const_fcn_key;
    pub const resolve_place = emit_mod.resolve_place;
    pub const apply_place_steps = emit_mod.apply_place_steps;
    pub const resolve_bit_set = emit_mod.resolve_bit_set;
    pub const lookup_bit_set_sym = emit_mod.lookup_bit_set_sym;
    pub const place_bit_items = emit_mod.place_bit_items;
    pub const apply_bit_set_layers = emit_mod.apply_bit_set_layers;
    pub const eval_static_filter = emit_mod.eval_static_filter;
    pub const val_kind_of_dom = emit_mod.val_kind_of_dom;
    pub const encode_const_for_kind = emit_mod.encode_const_for_kind;
    pub const infer_const_val_kind = emit_mod.infer_const_val_kind;

    // gpu_lower_drive.zig
    pub const compile_expr = drive_mod.compile_expr;
    pub const compile_bool_expr = drive_mod.compile_bool_expr;
    pub const compile_int_expr = drive_mod.compile_int_expr;
    pub const compile_expr_inner = drive_mod.compile_expr_inner;
    pub const drive_expr_work = drive_mod.drive_expr_work;
    pub const unwind_expr_bail = drive_mod.unwind_expr_bail;
    pub const recover_expr_frame = drive_mod.recover_expr_frame;
    pub const snap_frame = drive_mod.snap_frame;
    pub const push_sub_expr = drive_mod.push_sub_expr;
    pub const new_prog = drive_mod.new_prog;
    pub const push_prog = drive_mod.push_prog;
    pub const val_kind_to_dom = drive_mod.val_kind_to_dom;
    pub const try_emit_host_scalar = drive_mod.try_emit_host_scalar;
    pub const emit_host_write_place = drive_mod.emit_host_write_place;
    pub const eval_node_or_host = drive_mod.eval_node_or_host;
    pub const run_expr_task = drive_mod.run_expr_task;
    pub const step_after_if = drive_mod.step_after_if;
    pub const step_after_if_yes = drive_mod.step_after_if_yes;
    pub const step_after_if_no = drive_mod.step_after_if_no;
    pub const run_expr_task_ext = drive_mod.run_expr_task_ext;
    pub const run_expr_task_quant = drive_mod.run_expr_task_quant;
    pub const run_expr_task_prog = drive_mod.run_expr_task_prog;

    // gpu_lower_steps.zig
    pub const emit_lbl_jump = steps_mod.emit_lbl_jump;
    pub const emit_lbl_else_push = steps_mod.emit_lbl_else_push;
    pub const emit_expr_op = steps_mod.emit_expr_op;
    pub const step_case_after_guard = steps_mod.step_case_after_guard;
    pub const merge_case_branch_kind = steps_mod.merge_case_branch_kind;
    pub const step_case_after_body = steps_mod.step_case_after_body;
    pub const step_case_after_tail = steps_mod.step_case_after_tail;
    pub const step_junc = steps_mod.step_junc;
    pub const step_quant_item = steps_mod.step_quant_item;
    pub const step_quant_after = steps_mod.step_quant_after;
    pub const quant_body_after = steps_mod.quant_body_after;
    pub const step_choose_item = steps_mod.step_choose_item;
    pub const step_choose_check = steps_mod.step_choose_check;
    pub const step_set_mask = steps_mod.step_set_mask;
    pub const step_set_mask_or = steps_mod.step_set_mask_or;
    pub const begin_box_unchanged = steps_mod.begin_box_unchanged;
    pub const push_unchanged_check = steps_mod.push_unchanged_check;
    pub const emit_enum_field_proj = steps_mod.emit_enum_field_proj;
    pub const emit_fold_lut = steps_mod.emit_fold_lut;
    pub const step_dyn_rec = steps_mod.step_dyn_rec;
    pub const step_dyn_rec_after = steps_mod.step_dyn_rec_after;
    pub const finish_dyn_rec = steps_mod.finish_dyn_rec;
    pub const try_emit_bound_sym = steps_mod.try_emit_bound_sym;

    // gpu_lower_node.zig
    pub const compile_node = node_mod.compile_node;
    pub const compile_compound_node = node_mod.compile_compound_node;
    pub const compile_imp_op = node_mod.compile_imp_op;
    pub const compile_op_node = node_mod.compile_op_node;
    pub const compile_int_cmp_op = node_mod.compile_int_cmp_op;
    pub const compile_int_arith_op = node_mod.compile_int_arith_op;
    pub const compile_op_node_ext = node_mod.compile_op_node_ext;
    pub const compile_dyn_tuple = node_mod.compile_dyn_tuple;
    pub const compile_set_enum_node = node_mod.compile_set_enum_node;
    pub const try_compile_seq_empty_eq = node_mod.try_compile_seq_empty_eq;
    pub const compile_eq_node = node_mod.compile_eq_node;
    pub const unwrap_prime_term = node_mod.unwrap_prime_term;
    pub const resolve_place_at = node_mod.resolve_place_at;
    pub const resolve_static_domain = node_mod.resolve_static_domain;
    pub const resolve_const_set_elems = node_mod.resolve_const_set_elems;
    pub const enum_vals_equal = node_mod.enum_vals_equal;

    // gpu_lower_coerce.zig
    pub const emit_bail_if_sentinel = coerce_mod.emit_bail_if_sentinel;
    pub const emit_coerce_lut = coerce_mod.emit_coerce_lut;
    pub const emit_unbounded_int_to_enum = coerce_mod.emit_unbounded_int_to_enum;
    pub const emit_coerce_to_enum = coerce_mod.emit_coerce_to_enum;
    pub const emit_coerce_kind = coerce_mod.emit_coerce_kind;
    pub const can_coerce_lossless = coerce_mod.can_coerce_lossless;
    pub const emit_coerce_lossless = coerce_mod.emit_coerce_lossless;
    pub const step_eq_after_lhs = coerce_mod.step_eq_after_lhs;
    pub const emit_eq_const = coerce_mod.emit_eq_const;
    pub const emit_eq_const_narrow = coerce_mod.emit_eq_const_narrow;
    pub const emit_enum_to_scalar_eq_lut = coerce_mod.emit_enum_to_scalar_eq_lut;
    pub const emit_eq_enum_enum = coerce_mod.emit_eq_enum_enum;
    pub const emit_eq_kinds = coerce_mod.emit_eq_kinds;
    pub const emit_word_chunks_eq = coerce_mod.emit_word_chunks_eq;
    pub const try_compile_composite_eq = coerce_mod.try_compile_composite_eq;
    pub const collect_point_eq_pairs = coerce_mod.collect_point_eq_pairs;
    pub const is_record_term = coerce_mod.is_record_term;
    pub const project_comp_at = coerce_mod.project_comp_at;
    pub const match_except_key = coerce_mod.match_except_key;
    pub const sub_place_for_key = coerce_mod.sub_place_for_key;

    // gpu_lower_pointeq.zig
    pub const step_point_eq = pointeq_mod.step_point_eq;
    pub const step_point_eq_rhs = pointeq_mod.step_point_eq_rhs;
    pub const emit_member_in_narrow_test = pointeq_mod.emit_member_in_narrow_test;
    pub const step_member_in_narrow = pointeq_mod.step_member_in_narrow;
    pub const step_narrow_quant_after = pointeq_mod.step_narrow_quant_after;
    pub const step_narrow_quant_item = pointeq_mod.step_narrow_quant_item;
    pub const step_narrow_quant_body_after = pointeq_mod.step_narrow_quant_body_after;
    pub const compile_in_set = pointeq_mod.compile_in_set;
    pub const dom_contained_in_const_set = pointeq_mod.dom_contained_in_const_set;
    pub const step_dom_contained = pointeq_mod.step_dom_contained;
    pub const val_in_const_set = pointeq_mod.val_in_const_set;
    pub const scalar_dom_contained = pointeq_mod.scalar_dom_contained;
    pub const try_compile_place_in_const_set = pointeq_mod.try_compile_place_in_const_set;
    pub const step_set_bin = pointeq_mod.step_set_bin;
    pub const try_compile_const_subseteq_bitset = pointeq_mod.try_compile_const_subseteq_bitset;
    pub const try_compile_in_seq_domain = pointeq_mod.try_compile_in_seq_domain;
    pub const compile_in_set_filter = pointeq_mod.compile_in_set_filter;
    pub const finish_member_in_set = pointeq_mod.finish_member_in_set;

    // gpu_lower_apply.zig
    pub const member_elem_code = apply_mod.member_elem_code;
    pub const emit_member_in_elems = apply_mod.emit_member_in_elems;
    pub const compile_apply_node = apply_mod.compile_apply_node;
    pub const compile_field_access = apply_mod.compile_field_access;
    pub const try_compile_fcn_rec_field = apply_mod.try_compile_fcn_rec_field;
    pub const compile_choose_or_minmax = apply_mod.compile_choose_or_minmax;
    pub const compile_case_expr = apply_mod.compile_case_expr;
    pub const infer_case_hint = apply_mod.infer_case_hint;
    pub const step_expr_case = apply_mod.step_expr_case;
    pub const compile_len_apply = apply_mod.compile_len_apply;
    pub const try_compile_minmax_choose = apply_mod.try_compile_minmax_choose;
    pub const collect_minmax_cands = apply_mod.collect_minmax_cands;
    pub const match_minmax_cmp = apply_mod.match_minmax_cmp;
    pub const match_range_minmax_other = apply_mod.match_range_minmax_other;

    // gpu_lower_choose.zig
    pub const compile_choose_node = choose_mod.compile_choose_node;
    pub const match_narrow_minmax = choose_mod.match_narrow_minmax;
    pub const emit_narrow_minmax_select = choose_mod.emit_narrow_minmax_select;
    pub const compile_choose_narrow = choose_mod.compile_choose_narrow;
    pub const step_choose_narrow_after = choose_mod.step_choose_narrow_after;
    pub const prog_choose_item = choose_mod.prog_choose_item;
    pub const flatten_bounds = choose_mod.flatten_bounds;
    pub const compile_quant_node = choose_mod.compile_quant_node;
    pub const try_compile_seq_dom_quant = choose_mod.try_compile_seq_dom_quant;
    pub const infer_seq_hi_cap = choose_mod.infer_seq_hi_cap;
    pub const seq_hi_cap_step = choose_mod.seq_hi_cap_step;
    pub const emit_bounded_int_quant = choose_mod.emit_bounded_int_quant;
    pub const compile_filtered_const_quant = choose_mod.compile_filtered_const_quant;
    pub const compile_filtered_bitset_quant = choose_mod.compile_filtered_bitset_quant;
    pub const resolve_fold_binop = choose_mod.resolve_fold_binop;
    pub const compile_fold_fcn_on_set = choose_mod.compile_fold_fcn_on_set;

    // gpu_lower_multi.zig
    pub const compile_bitset_quant = multi_mod.compile_bitset_quant;
    pub const resolve_diff_quant_set = multi_mod.resolve_diff_quant_set;
    pub const compile_multi_quant = multi_mod.compile_multi_quant;
    pub const step_mquant_item = multi_mod.step_mquant_item;
    pub const step_mquant_after = multi_mod.step_mquant_after;
    pub const push_quant_frame = multi_mod.push_quant_frame;
    pub const compile_set_filter_node = multi_mod.compile_set_filter_node;
    pub const compile_set_map_node = multi_mod.compile_set_map_node;
    pub const emit_union_bit_if = multi_mod.emit_union_bit_if;
    pub const emit_set_map_const_bits = multi_mod.emit_set_map_const_bits;
    pub const compile_set_map_non_bitems = multi_mod.compile_set_map_non_bitems;
    pub const resolve_seq_set_src = multi_mod.resolve_seq_set_src;
    pub const resolve_seq_dom_src = multi_mod.resolve_seq_dom_src;
    pub const unwrap_op_term = multi_mod.unwrap_op_term;
    pub const eval_select_seq_mask = multi_mod.eval_select_seq_mask;
    pub const resolve_unary_op_ref = multi_mod.resolve_unary_op_ref;
    pub const seq_elem_univ = multi_mod.seq_elem_univ;
    pub const seq_set_srcs_equal = multi_mod.seq_set_srcs_equal;

    // gpu_lower_setmap.zig
    pub const try_compile_seq_to_set = setmap_mod.try_compile_seq_to_set;
    pub const emit_local_bit_test = setmap_mod.emit_local_bit_test;
    pub const compile_set_map_bitems_dyn = setmap_mod.compile_set_map_bitems_dyn;
    pub const compile_set_map_narrow = setmap_mod.compile_set_map_narrow;
    pub const step_set_map_narrow_after = setmap_mod.step_set_map_narrow_after;
    pub const compile_set_map_narrow_dyn = setmap_mod.compile_set_map_narrow_dyn;
    pub const bind_let_def = setmap_mod.bind_let_def;
    pub const compile_let_expr = setmap_mod.compile_let_expr;
    pub const let_def_should_inline = setmap_mod.let_def_should_inline;
    pub const append_unique_vals = setmap_mod.append_unique_vals;
    pub const append_kind_vals = setmap_mod.append_kind_vals;
    pub const merge_hint_kinds = setmap_mod.merge_hint_kinds;
    pub const accum_hint_kind = setmap_mod.accum_hint_kind;
    pub const finalize_inferred_hint = setmap_mod.finalize_inferred_hint;
    pub const infer_if_hint = setmap_mod.infer_if_hint;
    pub const peek_expr_kind = setmap_mod.peek_expr_kind;
    pub const peek_kind_or_null = setmap_mod.peek_kind_or_null;

    // gpu_lower_dyn.zig
    pub const make_dyn_rec_state = dyn_mod.make_dyn_rec_state;
    pub const compile_dyn_record = dyn_mod.compile_dyn_record;
    pub const compile_dyn_record_wide = dyn_mod.compile_dyn_record_wide;
    pub const compile_dyn_fcn_apply = dyn_mod.compile_dyn_fcn_apply;
    pub const try_compile_dyn_fcn_def = dyn_mod.try_compile_dyn_fcn_def;
    pub const step_dyn_def_arg = dyn_mod.step_dyn_def_arg;
    pub const step_dyn_def_item = dyn_mod.step_dyn_def_item;
    pub const step_dyn_def_body = dyn_mod.step_dyn_def_body;
    pub const match_tuple_key_const = dyn_mod.match_tuple_key_const;
    pub const compile_dyn_tuple_fcn = dyn_mod.compile_dyn_tuple_fcn;
    pub const step_dyn_tuple_after = dyn_mod.step_dyn_tuple_after;
    pub const encode_dyn_tuple_key = dyn_mod.encode_dyn_tuple_key;
    pub const extract_const_index = dyn_mod.extract_const_index;
    pub const compile_enum_index_lut = dyn_mod.compile_enum_index_lut;
    pub const step_enum_lut_after = dyn_mod.step_enum_lut_after;

    // gpu_lower_actions.zig
    pub const compile_all_actions = actions_mod.compile_all_actions;
    pub const compile_action_root = actions_mod.compile_action_root;
    pub const flatten_action_terms = actions_mod.flatten_action_terms;
    pub const remove_at = actions_mod.remove_at;
    pub const replace_at = actions_mod.replace_at;
    pub const splice2_at = actions_mod.splice2_at;
    pub const branch_is_unsat = actions_mod.branch_is_unsat;
    pub const extract_int_bound = actions_mod.extract_int_bound;
    pub const apply_int_bound = actions_mod.apply_int_bound;
    pub const has_prime_in_term = actions_mod.has_prime_in_term;
    pub const has_bare_case = actions_mod.has_bare_case;
    pub const tape_has_bail = actions_mod.tape_has_bail;
    pub const emit_branch_bit_guards = actions_mod.emit_branch_bit_guards;
    pub const finish_unsat_branch = actions_mod.finish_unsat_branch;
    pub const compile_flat_branch = actions_mod.compile_flat_branch;
    pub const compile_ordered_terms = actions_mod.compile_ordered_terms;
    pub const finish_flat_branch = actions_mod.finish_flat_branch;
    pub const compile_pred_list = actions_mod.compile_pred_list;
    pub const enumerate_or_bail = actions_mod.enumerate_or_bail;
    pub const all_vals_in_set = actions_mod.all_vals_in_set;
    pub const all_members = actions_mod.all_members;
    pub const int_range_in_set = actions_mod.int_range_in_set;
    pub const fcn_keys_match = actions_mod.fcn_keys_match;
    pub const set_has_both_bools = actions_mod.set_has_both_bools;
    pub const int_dom_in_set = actions_mod.int_dom_in_set;
    pub const dom_included_in_set = actions_mod.dom_included_in_set;
    pub const is_tautology_type_conj = actions_mod.is_tautology_type_conj;
    pub const compile_constraints = actions_mod.compile_constraints;

    // gpu_lower_split.zig
    pub const split_branch = split_mod.split_branch;
    pub const split_disj_branch = split_mod.split_disj_branch;
    pub const try_split_imp_branch = split_mod.try_split_imp_branch;
    pub const split_if_branch = split_mod.split_if_branch;
    pub const splice_many_at = split_mod.splice_many_at;
    pub const truncate_with_tail = split_mod.truncate_with_tail;
    pub const split_case_branch = split_mod.split_case_branch;
    pub const split_let_branch = split_mod.split_let_branch;
    pub const try_split_exists = split_mod.try_split_exists;
    pub const try_split_exists_extra = split_mod.try_split_exists_extra;
    pub const split_exists_bitset_union = split_mod.split_exists_bitset_union;
    pub const static_conjs_ok = split_mod.static_conjs_ok;
    pub const split_exists_powerset = split_mod.split_exists_powerset;
    pub const push_exists_branch = split_mod.push_exists_branch;
    pub const split_exists_bitset = split_mod.split_exists_bitset;
    pub const split_multi_exists = split_mod.split_multi_exists;

    // gpu_lower_witness.zig
    pub const assigned_vars_mask = witness_mod.assigned_vars_mask;
    pub const has_positive_exists = witness_mod.has_positive_exists;
    pub const compile_weighted_guard = witness_mod.compile_weighted_guard;
    pub const compile_witness_count = witness_mod.compile_witness_count;
    pub const step_witness_eval = witness_mod.step_witness_eval;
    pub const step_witness_and = witness_mod.step_witness_and;
    pub const after_witness_and = witness_mod.after_witness_and;
    pub const start_witness_if = witness_mod.start_witness_if;
    pub const start_witness_let = witness_mod.start_witness_let;
    pub const start_witness_quant = witness_mod.start_witness_quant;
    pub const push_witness_quant_bounds = witness_mod.push_witness_quant_bounds;
    pub const bit_item_vals = witness_mod.bit_item_vals;
    pub const step_witness_quant = witness_mod.step_witness_quant;
    pub const try_fast_witness_item = witness_mod.try_fast_witness_item;
    pub const step_witness_after = witness_mod.step_witness_after;

    // gpu_lower_assign.zig
    pub const is_assignment_term = assign_mod.is_assignment_term;
    pub const compile_assignment = assign_mod.compile_assignment;
    pub const compile_unchanged_assign = assign_mod.compile_unchanged_assign;
    pub const assign_place = assign_mod.assign_place;
    pub const finish_assign_arm = assign_mod.finish_assign_arm;
    pub const step_assign_task = assign_mod.step_assign_task;
    pub const assign_place_one = assign_mod.assign_place_one;
    pub const assign_if_one = assign_mod.assign_if_one;
    pub const assign_case_one = assign_mod.assign_case_one;
    pub const step_assign_case = assign_mod.step_assign_case;
    pub const slices_val_equal = assign_mod.slices_val_equal;
    pub const dom_exact_equal = assign_mod.dom_exact_equal;
    pub const try_assign_place_alias = assign_mod.try_assign_place_alias;
    pub const emit_copy_raw_place = assign_mod.emit_copy_raw_place;
    pub const assign_tuple_to_fcn = assign_mod.assign_tuple_to_fcn;
    pub const assign_composite_one = assign_mod.assign_composite_one;
    pub const assign_fcn_def_one = assign_mod.assign_fcn_def_one;

    // gpu_lower_except.zig
    pub const assign_except_one = except_mod.assign_except_one;
    pub const has_at_in_term = except_mod.has_at_in_term;
    pub const step_except_static_elem = except_mod.step_except_static_elem;
    pub const run_except_update = except_mod.run_except_update;
    pub const emit_leaf_dyn_except = except_mod.emit_leaf_dyn_except;
    pub const step_dyn_except = except_mod.step_dyn_except;
    pub const field_word_mask = except_mod.field_word_mask;
    pub const strided_mask = except_mod.strided_mask;
    pub const seq_layout_mask = except_mod.seq_layout_mask;
    pub const fcn_layout_mask = except_mod.fcn_layout_mask;
    pub const tape_read_bits = except_mod.tape_read_bits;
    pub const tape_may_error = except_mod.tape_may_error;
    pub const tape_write_bits = except_mod.tape_write_bits;
    pub const compute_action_inv_masks = except_mod.compute_action_inv_masks;

    // aliases onto sibling modules
    pub const FoldMatch = lower_types.FoldMatch;
    pub const FoldVal = lower_types.FoldVal;
    pub const GuardMerge = lower_types.GuardMerge;
    pub const PredTask = lower_types.PredTask;
    pub const assign_sequence = assign_seq_mod.assign_sequence;
    pub const assign_wide_subset = assign_seq_mod.assign_wide_subset;
    pub const fold_gpu_op = fold_mod.fold_gpu_op;
    pub const fold_mask_into_guard = fold_mod.fold_mask_into_guard;
    pub const fold_val_to_mask_test = fold_mod.fold_val_to_mask_test;
    pub const hoist_action_guards = fold_mod.hoist_action_guards;
    pub const try_fold_fast_pred = fold_mod.try_fold_fast_pred;
};

pub const push_term_kids = static_mod.push_term_kids;
pub const walk_scope = static_mod.walk_scope;
pub const push_ast_children = static_mod.push_ast_children;
pub const try_lower_extended = program_mod.try_lower_extended;
pub const try_lower_extended_with_sym = program_mod.try_lower_extended_with_sym;
pub const try_lower_extended_mode = program_mod.try_lower_extended_mode;
pub const StaticDomPlan = program_mod.StaticDomPlan;
pub const LowerOutcome = program_mod.LowerOutcome;
pub const ExtendedLowerOpts = program_mod.ExtendedLowerOpts;
pub const has_missing_dom = static_mod.has_missing_dom;
pub const unconfigured_type_ok = static_mod.unconfigured_type_ok;
pub const scan_unconfigured_type_ok = static_mod.scan_unconfigured_type_ok;
pub const view_sym_reason = "extended GPU lowerer does not yet lower composite symmetry/view";
