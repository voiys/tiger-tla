//! `ExprLowerer` core: iterative TLA+ expression lowering state (methods in `btor2_lower_*`).
const std = @import("std");
const assert = std.debug.assert;
const btor2_builder = @import("btor2_builder.zig");
const btor2_lower_bind = @import("btor2_lower_bind.zig");
const btor2_lower_core = @import("btor2_lower_core.zig");
const btor2_types = @import("btor2_types.zig");
const btor2_lower_ctl = @import("btor2_lower_ctl.zig");
const eval = @import("eval.zig");
const intern = @import("intern.zig");
const value = @import("value.zig");
const btor2_lower_eq = @import("btor2_lower_eq.zig");

const Allocator = std.mem.Allocator;
const BoolFrame = btor2_types.BoolFrame;
const BtorBuilder = btor2_builder.BtorBuilder;
const BtorError = btor2_types.BtorError;
const CatchMark = btor2_types.CatchMark;
const LocalBind = btor2_types.LocalBind;
const LowerFrame = btor2_types.LowerFrame;
const ModelEnv = eval.ModelEnv;
const RecFieldVal = btor2_types.RecFieldVal;
const StrId = intern.StrId;
const SymVal = btor2_types.SymVal;
const ValueId = value.ValueId;
const invalid = intern.invalid_id;
const none_val = value.none;

// ==================================================================== Symbolic values & lowerer

pub const ExprLowerer = struct {
    arena: Allocator,
    env: *ModelEnv,
    b: *BtorBuilder,
    int_width: u32,
    max_quant: u32,
    cur_vars: []const SymVal,
    nxt_vars: ?[]const SymVal = null,
    prime_active: bool = false,
    locals: std.ArrayList(LocalBind) = .empty,
    at_stack: std.ArrayList(SymVal) = .empty,
    frames: std.ArrayList(LowerFrame) = .empty,
    vstack: std.ArrayList(SymVal) = .empty,
    catch_marks: std.ArrayList(CatchMark) = .empty,
    bool_frames: std.ArrayList(BoolFrame) = .empty,
    call_depth: u32 = 0,
    steps: u32 = 0,

    // ---- control flow & records ----

    // ---- functions, sequences, except ----

    // ---- quantifiers, choose, set_filter, set_map ----

    // ---- operator calls & standard library ----

    pub const lower = btor2_lower_core.lower;
    pub const lower_step = btor2_lower_core.lower_step;
    pub const recover_bound = btor2_lower_core.recover_bound;
    pub const lower_bool = btor2_lower_core.lower_bool;
    pub const step_frame = btor2_lower_core.step_frame;
    pub const step_expr = btor2_lower_core.step_expr;
    pub const push_expr = btor2_lower_core.push_expr;
    pub const step_expr_compound = btor2_lower_core.step_expr_compound;
    pub const lower_const_fallback = btor2_lower_core.lower_const_fallback;
    pub const sym_from_const = btor2_lower_core.sym_from_const;
    pub const lookup_local = btor2_lower_core.lookup_local;
    pub const lower_ident = btor2_lower_core.lower_ident;
    pub const start_op = btor2_lower_core.start_op;
    pub const lower_unchanged_pred = btor2_lower_core.lower_unchanged_pred;
    pub const step_op_eval = btor2_lower_core.step_op_eval;
    pub const eval_op = btor2_lower_core.eval_op;
    pub const eval_op_int = btor2_lower_core.eval_op_int;
    pub const eval_op_const = btor2_lower_core.eval_op_const;
    pub const eval_div_floor = btor2_lower_core.eval_div_floor;
    pub const fold_bool = btor2_lower_core.fold_bool;
    pub const as_bool = btor2_lower_core.as_bool;
    pub const as_int = btor2_lower_core.as_int;
    pub const const_of_sym = btor2_lower_core.const_of_sym;
    pub const try_const_record = btor2_lower_core.try_const_record;
    pub const sym_eq = btor2_lower_core.sym_eq;
    pub const bool_run = btor2_lower_eq.bool_run;
    pub const bool_open = btor2_lower_eq.bool_open;
    pub const bool_push = btor2_lower_eq.bool_push;
    pub const bool_advance = btor2_lower_eq.bool_advance;
    pub const bool_combine = btor2_lower_eq.bool_combine;
    pub const bool_child = btor2_lower_eq.bool_child;
    pub const open_eq = btor2_lower_eq.open_eq;
    pub const enum_eq_enum = btor2_lower_eq.enum_eq_enum;
    pub const enum_eq_other = btor2_lower_eq.enum_eq_other;
    pub const set_eq_set = btor2_lower_eq.set_eq_set;
    pub const set_eq_other = btor2_lower_eq.set_eq_other;
    pub const const_set_as_mask = btor2_lower_eq.const_set_as_mask;
    pub const rec_eq_rec = btor2_lower_eq.rec_eq_rec;
    pub const rec_eq_const = btor2_lower_eq.rec_eq_const;
    pub const fcn_eq_fcn = btor2_lower_eq.fcn_eq_fcn;
    pub const seq_eq_seq = btor2_lower_eq.seq_eq_seq;
    pub const eval_in_set = btor2_lower_eq.eval_in_set;
    pub const open_in_set = btor2_lower_eq.open_in_set;
    pub const eval_in_bv_set = btor2_lower_eq.eval_in_bv_set;
    pub const eval_in_const_set = btor2_lower_eq.eval_in_const_set;
    pub const eval_subseteq = btor2_lower_eq.eval_subseteq;
    pub const open_subseteq = btor2_lower_eq.open_subseteq;
    pub const eval_set_bin = btor2_lower_eq.eval_set_bin;
    pub const eval_const_set_bin = btor2_lower_eq.eval_const_set_bin;
    pub const sym_set_to_mask = btor2_lower_eq.sym_set_to_mask;
    pub const eval_set_enum = btor2_lower_eq.eval_set_enum;
    pub const eval_tuple = btor2_lower_eq.eval_tuple;
    pub const eval_domain = btor2_lower_eq.eval_domain;
    pub const step_if_cond = btor2_lower_ctl.step_if_cond;
    pub const step_if_then = btor2_lower_ctl.step_if_then;
    pub const step_if_else = btor2_lower_ctl.step_if_else;
    pub const sym_ite = btor2_lower_ctl.sym_ite;
    pub const sym_ite_leaf = btor2_lower_ctl.sym_ite_leaf;
    pub const sym_ite_enum_const = btor2_lower_ctl.sym_ite_enum_const;
    pub const sym_ite_set_const = btor2_lower_ctl.sym_ite_set_const;
    pub const sym_ite_compound = btor2_lower_ctl.sym_ite_compound;
    pub const sym_ite_scalar = btor2_lower_ctl.sym_ite_scalar;
    pub const start_case = btor2_lower_ctl.start_case;
    pub const push_case_guard = btor2_lower_ctl.push_case_guard;
    pub const step_case_other = btor2_lower_ctl.step_case_other;
    pub const step_case_guard = btor2_lower_ctl.step_case_guard;
    pub const step_case_body = btor2_lower_ctl.step_case_body;
    pub const start_record = btor2_lower_ctl.start_record;
    pub const step_rec_field = btor2_lower_ctl.step_rec_field;
    pub const step_field_access = btor2_lower_ctl.step_field_access;
    pub const start_fcn_def = btor2_lower_ctl.start_fcn_def;
    pub const fcn_def_body = btor2_lower_ctl.fcn_def_body;
    pub const begin_elem_iter = btor2_lower_ctl.begin_elem_iter;
    pub const step_elem_iter = btor2_lower_ctl.step_elem_iter;
    pub const step_fcn_def = btor2_lower_ctl.step_fcn_def;
    pub const start_fcn_apply = btor2_lower_ctl.start_fcn_apply;
    pub const step_fcn_apply = btor2_lower_ctl.step_fcn_apply;
    pub const apply_fcn_val = btor2_lower_ctl.apply_fcn_val;
    pub const step_except_base = btor2_lower_ctl.step_except_base;
    pub const start_except_update = btor2_lower_ctl.start_except_update;
    pub const step_except_key = btor2_lower_ctl.step_except_key;
    pub const step_except_val = btor2_lower_ctl.step_except_val;
    pub const apply_except_fcn = btor2_lower_ctl.apply_except_fcn;
    pub const eval_bound_set = btor2_lower_bind.eval_bound_set;
    pub const const_set_elems = btor2_lower_bind.const_set_elems;
    pub const bound_fallback = btor2_lower_bind.bound_fallback;
    pub const expand_quant_tuples = btor2_lower_bind.expand_quant_tuples;
    pub const quant_rows = btor2_lower_bind.quant_rows;
    pub const push_bound = btor2_lower_bind.push_bound;
    pub const step_bound_set = btor2_lower_bind.step_bound_set;
    pub const finish_bound = btor2_lower_bind.finish_bound;
    pub const start_quant = btor2_lower_bind.start_quant;
    pub const quant_bound_done = btor2_lower_bind.quant_bound_done;
    pub const quant_begin = btor2_lower_bind.quant_begin;
    pub const bind_quant_row = btor2_lower_bind.bind_quant_row;
    pub const quant_names = btor2_lower_bind.quant_names;
    pub const step_quant = btor2_lower_bind.step_quant;
    pub const start_choose = btor2_lower_bind.start_choose;
    pub const choose_body = btor2_lower_bind.choose_body;
    pub const step_choose = btor2_lower_bind.step_choose;
    pub const start_set_filter = btor2_lower_bind.start_set_filter;
    pub const set_filter_body = btor2_lower_bind.set_filter_body;
    pub const step_set_filter = btor2_lower_bind.step_set_filter;
    pub const start_set_map = btor2_lower_bind.start_set_map;
    pub const set_map_body = btor2_lower_bind.set_map_body;
    pub const step_set_map = btor2_lower_bind.step_set_map;
    pub const start_apply = btor2_lower_bind.start_apply;
    pub const step_call_arg = btor2_lower_bind.step_call_arg;
    pub const try_builtin_apply = btor2_lower_bind.try_builtin_apply;
    pub const eval_cardinality = btor2_lower_bind.eval_cardinality;
    pub const eval_seq_tail = btor2_lower_bind.eval_seq_tail;
    pub const eval_seq_append = btor2_lower_bind.eval_seq_append;
};

pub fn find_val_index(
    pool: *value.ValuePool,
    slice: []const ValueId,
    target: ValueId,
) BtorError!?u32 {
    assert(target != none_val);
    assert(slice.len <= 1024);
    for (slice, 0..) |v, i| {
        if (pool.value_eq(v, target) catch |e|
            if (e == error.OutOfMemory) return error.OutOfMemory else false) return @intCast(i);
    }
    return null;
}

pub fn find_rec_field(fields: []const RecFieldVal, name: StrId) ?SymVal {
    assert(name != invalid);
    assert(fields.len <= 64);
    for (fields) |f| {
        if (f.name == name) return f.val;
    }
    return null;
}
