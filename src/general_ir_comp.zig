//! CoreIR -> slot-bytecode `Compiler` state; methods live in `general_ir_comp_*.zig`.
//! Zero imports of `ast.zig` or `eval.zig`.
const std = @import("std");
const core_ir = @import("core_ir.zig");
const general_ir = @import("general_ir.zig");
const intern = @import("intern.zig");
const ir_common = @import("general_ir_common.zig");
const ir_comp_actions = @import("general_ir_comp_actions.zig");
const ir_comp_apply = @import("general_ir_comp_apply.zig");
const ir_comp_assign = @import("general_ir_comp_assign.zig");
const ir_comp_capture = @import("general_ir_comp_capture.zig");
const ir_comp_clauses = @import("general_ir_comp_clauses.zig");
const ir_comp_ctx = @import("general_ir_comp_ctx.zig");
const ir_comp_emit = @import("general_ir_comp_emit.zig");
const ir_comp_enabled = @import("general_ir_comp_enabled.zig");
const ir_comp_except = @import("general_ir_comp_except.zig");
const ir_comp_hofold = @import("general_ir_comp_hofold.zig");
const ir_comp_hoist = @import("general_ir_comp_hoist.zig");
const ir_comp_infilter = @import("general_ir_comp_infilter.zig");
const ir_comp_inline = @import("general_ir_comp_inline.zig");
const ir_comp_model = @import("general_ir_comp_model.zig");
const ir_comp_powerset = @import("general_ir_comp_powerset.zig");
const ir_comp_pure = @import("general_ir_comp_pure.zig");
const ir_comp_qfilter = @import("general_ir_comp_qfilter.zig");
const ir_comp_quant = @import("general_ir_comp_quant.zig");
const ir_comp_recdef = @import("general_ir_comp_recdef.zig");
const ir_comp_recfold = @import("general_ir_comp_recfold.zig");
const ir_comp_setempty = @import("general_ir_comp_setempty.zig");
const ir_comp_setfilter = @import("general_ir_comp_setfilter.zig");
const ir_comp_tasks = @import("general_ir_comp_tasks.zig");
const ir_comp_unchanged = @import("general_ir_comp_unchanged.zig");
const ir_comp_unroll = @import("general_ir_comp_unroll.zig");
const ir_comp_varref = @import("general_ir_comp_varref.zig");
const ir_types = @import("general_ir_types.zig");
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");

const ExprId = core_ir.ExprId;
const StrId = intern.StrId;
const ValueId = value.ValueId;
const invalid = core_ir.invalid_id;
const invalid_pc = ir_types.invalid_pc;
const invalid_u16 = ir_types.invalid_u16;
const none = value.none;
const max_mask_vars = general_ir.max_mask_vars;

pub const Compiler = struct {
    gpa: std.mem.Allocator,
    model: *const core_ir.CoreModel,
    pool: *value.ValuePool,
    strings: *const intern.StringPool,
    ctx: stdlib.Ctx,
    code: std.ArrayList(ir_types.Inst) = .empty,
    spans: std.ArrayList(u32) = .empty,
    consts: std.ArrayList(ValueId) = .empty,
    def_keys: std.ArrayList(u64) = .empty,
    field_names: std.ArrayList(StrId) = .empty,
    tasks: std.ArrayList(ir_comp_ctx.Task) = .empty,
    binds: std.ArrayList(ir_comp_ctx.LexBind) = .empty,
    patches: std.ArrayList(u32) = .empty,
    qf_ctxs: std.ArrayList(ir_comp_ctx.QuantFilterCtx) = .empty,
    ff_ctxs: std.ArrayList(ir_comp_ctx.FoldFilterCtx) = .empty,
    unroll_ctxs: std.ArrayList(ir_comp_ctx.UnrollQuantCtx) = .empty,
    beta_ctxs: std.ArrayList(ir_comp_ctx.BetaFcnCtx) = .empty,
    ho_ctxs: std.ArrayList(ir_comp_ctx.HoSeqCtx) = .empty,
    hf_ctxs: std.ArrayList(ir_comp_ctx.HoFoldCtx) = .empty,
    rf_ctxs: std.ArrayList(ir_comp_ctx.RecSetFoldCtx) = .empty,
    qh_ctxs: std.ArrayList(ir_comp_ctx.QuantHoistCtx) = .empty,
    op_ctxs: std.ArrayList(ir_comp_ctx.OnePointCtx) = .empty,
    mf_ctxs: std.ArrayList(ir_comp_ctx.MapFilterCtx) = .empty,
    cf_ctxs: std.ArrayList(ir_comp_ctx.CardFilterCtx) = .empty,
    flat_except: std.ArrayList(ir_comp_ctx.FlatExceptStep) = .empty,
    ev_ctxs: std.ArrayList(ir_comp_ctx.ExceptVarCtx) = .empty,
    inv_clauses: std.ArrayList(ir_types.CompiledInvClause) = .empty,
    range_sets: std.ArrayList(ValueId) = .empty,
    rec_defs: std.ArrayList(ir_types.CompiledDef) = .empty,
    rec_exprs: std.ArrayList(ExprId) = .empty,
    rec_caps: std.ArrayList(ir_comp_ctx.RecCap) = .empty,
    ps_filters: std.ArrayList(ir_types.PowersetFilter) = .empty,
    dead_ranges: std.ArrayList(ir_types.DeadRange) = .empty,
    const_cache: []ValueId = &.{},
    unit_dead_start: usize = 0,
    var_subset_univ: [max_mask_vars]ValueId = @splat(none),
    choose_hoist_expr: ExprId = invalid,
    choose_hoist_slot: u16 = invalid_u16,
    choose_hoist_pc: u32 = invalid_pc,
    allow_const_fold: bool = true,
    in_enabled_def: bool = false,
    next_local: u16 = 0,
    max_unit_local: u16 = 0,
    inline_depth: u8 = 0,
    aborted: bool = false,
    oom: bool = false,
    assigned_mask: u64 = 0,
    all_assigned: bool = true,
    allow_nxt_reads: bool = false,
    is_action_unit: bool = false,
    unit_code_start: usize = 0,
    max_rec_defs_cap: usize = ir_common.max_rec_defs,

    pub const init = ir_comp_model.init;
    pub const deinit = ir_comp_model.deinit;
    pub const compile_model = ir_comp_model.compile_model;
    pub const compile_host_exprs = ir_comp_model.compile_host_exprs;
    pub const compile_live_atoms = ir_comp_model.compile_live_atoms;
    pub const finish_model = ir_comp_model.finish_model;
    pub const take_base_model = ir_comp_model.take_base_model;
    pub const build_var_inv_masks = ir_comp_model.build_var_inv_masks;
    pub const build_range_var_masks = ir_comp_model.build_range_var_masks;
    pub const compile_preds = ir_comp_model.compile_preds;
    pub const compile_one_pred = ir_comp_model.compile_one_pred;
    pub const collect_pred_conjuncts = ir_comp_model.collect_pred_conjuncts;
    pub const eval_pure_const_expr = ir_comp_model.eval_pure_const_expr;
    pub const eval_promoted_const = ir_comp_model.eval_promoted_const;
    pub const eval_promoted_const_set = ir_comp_model.eval_promoted_const_set;
    pub const promote_const_or_null = ir_comp_model.promote_const_or_null;
    pub const intern_range_set = ir_comp_model.intern_range_set;
    pub const has_seen_clause = ir_comp_model.has_seen_clause;
    pub const try_split_forall_conj = ir_comp_model.try_split_forall_conj;
    pub const compile_unit_forall_const = ir_comp_model.compile_unit_forall_const;
    pub const expand_pred_items = ir_comp_model.expand_pred_items;

    pub const ir = ir_comp_emit.ir;
    pub const tag_of = ir_comp_emit.tag_of;
    pub const op_of = ir_comp_emit.op_of;
    pub const ids_of = ir_comp_emit.ids_of;
    pub const fields_of = ir_comp_emit.fields_of;
    pub const syms_of = ir_comp_emit.syms_of;
    pub const sym_info = ir_comp_emit.sym_info;
    pub const def_of = ir_comp_emit.def_of;
    pub const def_params = ir_comp_emit.def_params;
    pub const resolve_const_val = ir_comp_emit.resolve_const_val;
    pub const clear_unit_scratch = ir_comp_emit.clear_unit_scratch;
    pub const reset_unit = ir_comp_emit.reset_unit;
    pub const rollback_unit = ir_comp_emit.rollback_unit;
    pub const rollback_checked = ir_comp_emit.rollback_checked;
    pub const rel_pc = ir_comp_emit.rel_pc;
    pub const alloc_locals = ir_comp_emit.alloc_locals;
    pub const release_locals = ir_comp_emit.release_locals;
    pub const emit = ir_comp_emit.emit;
    pub const emit_op = ir_comp_emit.emit_op;
    pub const emit_loc = ir_comp_emit.emit_loc;
    pub const emit_fa = ir_comp_emit.emit_fa;
    pub const emit_ab = ir_comp_emit.emit_ab;
    pub const emit_seq = ir_comp_emit.emit_seq;
    pub const patch_a = ir_comp_emit.patch_a;
    pub const patch_b = ir_comp_emit.patch_b;
    pub const intern_u16_key = ir_comp_emit.intern_u16_key;
    pub const intern_const = ir_comp_emit.intern_const;
    pub const intern_def_key = ir_comp_emit.intern_def_key;
    pub const intern_field = ir_comp_emit.intern_field;
    pub const push_apply_cleanup = ir_comp_emit.push_apply_cleanup;
    pub const pop_ctx_task = ir_comp_emit.pop_ctx_task;
    pub const compile_guard_prefix = ir_comp_emit.compile_guard_prefix;

    pub const analyze_mask = ir_comp_pure.analyze_mask;
    pub const analyze_mask_bounds = ir_comp_pure.analyze_mask_bounds;
    pub const expr_is_pure_guard = ir_comp_pure.expr_is_pure_guard;
    pub const expr_refs_sym = ir_comp_pure.expr_refs_sym;
    pub const expr_refs_any_sym = ir_comp_pure.expr_refs_any_sym;
    pub const is_error_free_expr = ir_comp_pure.is_error_free_expr;
    pub const compile_action_quant = ir_comp_pure.compile_action_quant;
    pub const emit_choice_iters = ir_comp_pure.emit_choice_iters;
    pub const push_bind = ir_comp_pure.push_bind;
    pub const bind_slot = ir_comp_pure.bind_slot;

    pub const compile_unit_expr = ir_comp_tasks.compile_unit_expr;
    pub const compile_unit_action = ir_comp_tasks.compile_unit_action;
    pub const compile_unit_expr_with_locals = ir_comp_tasks.compile_unit_expr_with_locals;
    pub const compile_subexpr = ir_comp_tasks.compile_subexpr;
    pub const push_task = ir_comp_tasks.push_task;
    pub const task_at = ir_comp_tasks.task_at;
    pub const push_child = ir_comp_tasks.push_child;
    pub const push_expr_lazy = ir_comp_tasks.push_expr_lazy;
    pub const step_push = ir_comp_tasks.step_push;
    pub const push_at = ir_comp_tasks.push_at;
    pub const run_tasks = ir_comp_tasks.run_tasks;
    pub const step_pop_task = ir_comp_tasks.step_pop_task;
    pub const step_emit_simple = ir_comp_tasks.step_emit_simple;
    pub const step_compile_action = ir_comp_tasks.step_compile_action;
    pub const finish_action_call = ir_comp_tasks.finish_action_call;

    pub const compile_actions = ir_comp_actions.compile_actions;
    pub const match_var_path = ir_comp_actions.match_var_path;
    pub const extract_dispatch_index = ir_comp_actions.extract_dispatch_index;
    pub const match_index_cmp = ir_comp_actions.match_index_cmp;
    pub const match_index_side = ir_comp_actions.match_index_side;
    pub const match_index_in_set = ir_comp_actions.match_index_in_set;
    pub const try_refine_head_field = ir_comp_actions.try_refine_head_field;
    pub const find_indexed_target = ir_comp_actions.find_indexed_target;

    pub const compile_one_clause_item = ir_comp_clauses.compile_one_clause_item;
    pub const compile_pred_clauses = ir_comp_clauses.compile_pred_clauses;
    pub const match_clause_var_bin = ir_comp_clauses.match_clause_var_bin;
    pub const match_fcn_set_clause = ir_comp_clauses.match_fcn_set_clause;
    pub const product_set_upper = ir_comp_clauses.product_set_upper;
    pub const leaf_set_upper = ir_comp_clauses.leaf_set_upper;
    pub const set_upper_impl = ir_comp_clauses.set_upper_impl;
    pub const flat_set_upper = ir_comp_clauses.flat_set_upper;
    pub const bounded_set_upper = ir_comp_clauses.bounded_set_upper;
    pub const match_subset_univ_clause = ir_comp_clauses.match_subset_univ_clause;
    pub const extract_forall_parts = ir_comp_clauses.extract_forall_parts;
    pub const match_forall_parts_clause = ir_comp_clauses.match_forall_parts_clause;
    pub const match_forall_fcn_clause = ir_comp_clauses.match_forall_fcn_clause;
    pub const body_is_mono_wrt_vars = ir_comp_clauses.body_is_mono_wrt_vars;
    pub const match_forall_set_grow_clause = ir_comp_clauses.match_forall_set_grow_clause;

    pub const step_compile_expr = ir_comp_varref.step_compile_expr;
    pub const lookup_bind = ir_comp_varref.lookup_bind;
    pub const as_cur_var_id = ir_comp_varref.as_cur_var_id;
    pub const as_primed_var_id = ir_comp_varref.as_primed_var_id;
    pub const as_var_ref = ir_comp_varref.as_var_ref;
    pub const singleton_elem = ir_comp_varref.singleton_elem;
    pub const as_self_bin_op = ir_comp_varref.as_self_bin_op;
    pub const as_self_set_add = ir_comp_varref.as_self_set_add;
    pub const as_self_set_del = ir_comp_varref.as_self_set_del;
    pub const as_self_set_del_add = ir_comp_varref.as_self_set_del_add;
    pub const as_self_set_bulk = ir_comp_varref.as_self_set_bulk;
    pub const as_self_except = ir_comp_varref.as_self_except;
    pub const safe_to_promote_const = ir_comp_varref.safe_to_promote_const;
    pub const const_fold_candidate = ir_comp_varref.const_fold_candidate;

    pub const try_const_fold = ir_comp_inline.try_const_fold;
    pub const emit_const_and_pop = ir_comp_inline.emit_const_and_pop;
    pub const compile_local_ref = ir_comp_inline.compile_local_ref;
    pub const compile_let_bind = ir_comp_inline.compile_let_bind;
    pub const inline_def_body = ir_comp_inline.inline_def_body;
    pub const inline_lambda_body = ir_comp_inline.inline_lambda_body;

    pub const compile_short_circuit = ir_comp_apply.compile_short_circuit;
    pub const compile_implies = ir_comp_apply.compile_implies;
    pub const compile_if = ir_comp_apply.compile_if;
    pub const compile_box_angle_expr = ir_comp_apply.compile_box_angle_expr;
    pub const compile_tuple_proj = ir_comp_apply.compile_tuple_proj;
    pub const try_compile_direct_apply = ir_comp_apply.try_compile_direct_apply;
    pub const try_compile_beta_fcn_apply = ir_comp_apply.try_compile_beta_fcn_apply;
    pub const step_beta_fcn = ir_comp_apply.step_beta_fcn;
    pub const try_compile_rec_fcn_apply = ir_comp_apply.try_compile_rec_fcn_apply;

    pub const compile_action_assign = ir_comp_assign.compile_action_assign;
    pub const try_start_fcn_self_update = ir_comp_assign.try_start_fcn_self_update;
    pub const step_compile_fcn_self_update = ir_comp_assign.step_compile_fcn_self_update;
    pub const step_compile_fcn_self_update_br = ir_comp_assign.step_compile_fcn_self_update_br;
    pub const try_start_assign_set_rhs = ir_comp_assign.try_start_assign_set_rhs;
    pub const step_compile_assign_rhs = ir_comp_assign.step_compile_assign_rhs;
    pub const compile_action_disj = ir_comp_assign.compile_action_disj;
    pub const compile_action_imp = ir_comp_assign.compile_action_imp;
    pub const compile_action_box = ir_comp_assign.compile_action_box;
    pub const compile_action_angle = ir_comp_assign.compile_action_angle;

    pub const compile_action_guard = ir_comp_enabled.compile_action_guard;
    pub const compile_action_op = ir_comp_enabled.compile_action_op;
    pub const order_action_conj_args = ir_comp_enabled.order_action_conj_args;
    pub const is_simple_primed_assign = ir_comp_enabled.is_simple_primed_assign;
    pub const step_compile_enabled_guard = ir_comp_enabled.step_compile_enabled_guard;
    pub const extract_changed_vars = ir_comp_enabled.extract_changed_vars;

    pub const compile_fcn_apply = ir_comp_except.compile_fcn_apply;
    pub const compile_field_access = ir_comp_except.compile_field_access;
    pub const try_compile_fused_field_access = ir_comp_except.try_compile_fused_field_access;
    pub const compile_record_like = ir_comp_except.compile_record_like;
    pub const compile_except_one = ir_comp_except.compile_except_one;
    pub const flatten_except_chain = ir_comp_except.flatten_except_chain;
    pub const try_compile_except_var = ir_comp_except.try_compile_except_var;
    pub const step_compile_except_var = ir_comp_except.step_compile_except_var;
    pub const step_compile_field_proj = ir_comp_except.step_compile_field_proj;

    pub const expr_op_to_vm = ir_comp_capture.expr_op_to_vm;
    pub const compile_expr_op = ir_comp_capture.compile_expr_op;
    pub const try_compile_expr_in_set = ir_comp_capture.try_compile_expr_in_set;
    pub const try_compile_card_filter = ir_comp_capture.try_compile_card_filter;
    pub const step_card_filter = ir_comp_capture.step_card_filter;

    pub const compile_pending_rec_defs = ir_comp_hofold.compile_pending_rec_defs;
    pub const mark_pure_rec_defs = ir_comp_hofold.mark_pure_rec_defs;
    pub const compile_builtin = ir_comp_hofold.compile_builtin;
    pub const try_compile_ho_seq = ir_comp_hofold.try_compile_ho_seq;
    pub const step_ho_seq = ir_comp_hofold.step_ho_seq;
    pub const try_compile_ho_fold = ir_comp_hofold.try_compile_ho_fold;
    pub const step_ho_fold = ir_comp_hofold.step_ho_fold;
    pub const try_compile_fold_filter = ir_comp_hofold.try_compile_fold_filter;
    pub const step_fold_filter = ir_comp_hofold.step_fold_filter;
    pub const is_cheap_set_expr = ir_comp_hofold.is_cheap_set_expr;

    pub const try_hoist_action_quant_guards = ir_comp_hoist.try_hoist_action_quant_guards;
    pub const start_action_quant = ir_comp_hoist.start_action_quant;
    pub const try_compile_action_quant_filter = ir_comp_hoist.try_compile_action_quant_filter;
    pub const step_action_quant_filter = ir_comp_hoist.step_action_quant_filter;
    pub const flatten_pred_conjs = ir_comp_hoist.flatten_pred_conjs;

    pub const try_compile_in_filter = ir_comp_infilter.try_compile_in_filter;
    pub const step_compile_in_filter = ir_comp_infilter.step_compile_in_filter;
    pub const try_compile_eq_struct = ir_comp_infilter.try_compile_eq_struct;
    pub const compile_simple_op = ir_comp_infilter.compile_simple_op;
    pub const short_circuit_arg_cost = ir_comp_infilter.short_circuit_arg_cost;

    pub const unwrap_powerset_base = ir_comp_powerset.unwrap_powerset_base;
    pub const find_ps_filter_in_body = ir_comp_powerset.find_ps_filter_in_body;
    pub const finish_action_powerset = ir_comp_powerset.finish_action_powerset;
    pub const try_find_narrow_bitset_var = ir_comp_powerset.try_find_narrow_bitset_var;

    pub const try_compile_quant_filter = ir_comp_qfilter.try_compile_quant_filter;
    pub const try_compile_quant_diff = ir_comp_qfilter.try_compile_quant_diff;
    pub const step_quant_filter = ir_comp_qfilter.step_quant_filter;

    pub const try_compile_quant_hoisted_guard = ir_comp_quant.try_compile_quant_hoisted_guard;
    pub const step_quant_hoist = ir_comp_quant.step_quant_hoist;
    pub const try_compile_quant_one_point = ir_comp_quant.try_compile_quant_one_point;
    pub const step_quant_one_point = ir_comp_quant.step_quant_one_point;
    pub const compile_quant = ir_comp_quant.compile_quant;

    pub const try_compile_op_call = ir_comp_recdef.try_compile_op_call;
    pub const try_compile_def_special = ir_comp_recdef.try_compile_def_special;
    pub const get_or_register_rec_def = ir_comp_recdef.get_or_register_rec_def;
    pub const compile_one_rec_def = ir_comp_recdef.compile_one_rec_def;
    pub const compile_rec_fcn_def = ir_comp_recdef.compile_rec_fcn_def;
    pub const compile_enabled_act_def = ir_comp_recdef.compile_enabled_act_def;

    pub const try_compile_rec_fcn_let = ir_comp_recfold.try_compile_rec_fcn_let;
    pub const compile_rec_set_extrema = ir_comp_recfold.compile_rec_set_extrema;
    pub const resolve_fold_combiner = ir_comp_recfold.resolve_fold_combiner;
    pub const try_compile_rec_set_fold = ir_comp_recfold.try_compile_rec_set_fold;
    pub const try_compile_rec_def_set_fold = ir_comp_recfold.try_compile_rec_def_set_fold;
    pub const step_rec_set_fold = ir_comp_recfold.step_rec_set_fold;

    pub const try_compile_eq_nxt_var_except1 = ir_comp_setempty.try_compile_eq_nxt_var_except1;
    pub const try_compile_eq_fcn_except1 = ir_comp_setempty.try_compile_eq_fcn_except1;
    pub const try_compile_set_empty_op = ir_comp_setempty.try_compile_set_empty_op;
    pub const try_compile_set_empty_cmp = ir_comp_setempty.try_compile_set_empty_cmp;
    pub const try_compile_in_small_set_lit = ir_comp_setempty.try_compile_in_small_set_lit;
    pub const try_compile_in_bin_set = ir_comp_setempty.try_compile_in_bin_set;
    pub const step_compile_in_small_set_lit = ir_comp_setempty.step_compile_in_small_set_lit;
    pub const step_compile_in_bin_set = ir_comp_setempty.step_compile_in_bin_set;
    pub const step_compile_set_empty_cap = ir_comp_setempty.step_compile_set_empty_cap;
    pub const step_compile_set_empty_cup = ir_comp_setempty.step_compile_set_empty_cup;
    pub const step_compile_set_empty_cmp = ir_comp_setempty.step_compile_set_empty_cmp;

    pub const compile_set_filter = ir_comp_setfilter.compile_set_filter;
    pub const try_compile_map_filter = ir_comp_setfilter.try_compile_map_filter;
    pub const step_map_filter = ir_comp_setfilter.step_map_filter;
    pub const compile_build_comp = ir_comp_setfilter.compile_build_comp;
    pub const find_choose_hoist = ir_comp_setfilter.find_choose_hoist;
    pub const step_set_filter_pair = ir_comp_setfilter.step_set_filter_pair;

    pub const compile_expr_enabled = ir_comp_unchanged.compile_expr_enabled;
    pub const try_compile_unch_eq = ir_comp_unchanged.try_compile_unch_eq;
    pub const emit_unch_eq_vars = ir_comp_unchanged.emit_unch_eq_vars;
    pub const unwrap_pure_expr = ir_comp_unchanged.unwrap_pure_expr;
    pub const is_empty_set_lit = ir_comp_unchanged.is_empty_set_lit;
    pub const match_except1_rhs = ir_comp_unchanged.match_except1_rhs;
    pub const match_single_except1 = ir_comp_unchanged.match_single_except1;

    pub const start_unroll = ir_comp_unroll.start_unroll;
    pub const step_unroll_quant = ir_comp_unroll.step_unroll_quant;
    pub const try_compile_choose_extrema = ir_comp_unroll.try_compile_choose_extrema;
    pub const compile_choose = ir_comp_unroll.compile_choose;
    pub const match_choose_extrema = ir_comp_unroll.match_choose_extrema;
};
