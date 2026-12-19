//! Static read/write mask analysis: `MaskAnalyzer` state and worklist types.
const ast = @import("ast.zig");
const NodeId = ast.NodeId;
const intern = @import("intern.zig");
const StrId = intern.StrId;
const invalid = intern.invalid_id;
const eval = @import("eval.zig");
const ModelEnv = eval.ModelEnv;
const ir_mask_refs = @import("general_ir_mask_refs.zig");
const ir_mask_step = @import("general_ir_mask_step.zig");
const por = @import("por.zig");

// ==================================================================== static mask analyzer

pub const MaskInfo = struct {
    read_cur: u64 = 0,
    read_nxt: u64 = 0,
    write: u64 = 0,
    closed: bool = true,
    pure_total: bool = true,
    parallel_safe: bool = true,
    has_partial: bool = false,
    has_arith: bool = false,
    /// An evaluator call hit `error.OutOfMemory`; the other fields are only conservative.
    oom: bool = false,
};

const MaskWorkKind = enum(u8) {
    expr,
    action,
    unchanged,
    let_def,
    pop_bound,
    pop_depth,
    pop_enabled,
};

pub const MaskWork = struct {
    kind: MaskWorkKind,
    node: NodeId = invalid,
    env: u32 = invalid,
    primed: bool = false,
    count: u16 = 0,
};

pub const MaskAnalyzer = struct {
    env: *ModelEnv,
    work: [512]MaskWork = undefined,
    wsp: usize = 0,
    bound: [128]StrId = undefined,
    bound_is_thunk: [128]bool = undefined,
    bsp: usize = 0,
    depth: u8 = 0,
    in_enabled: u8 = 0,
    visited_rec: [32]u64 = undefined,
    visited_rec_len: usize = 0,
    info: MaskInfo = .{},

    pub const analyze = ir_mask_step.analyze;
    pub const analyze_with_bound = ir_mask_step.analyze_with_bound;
    pub const analyze_with_bounds = ir_mask_step.analyze_with_bounds;
    pub const analyze_inner = ir_mask_step.analyze_inner;
    pub const run_analyze = ir_mask_step.run_analyze;

    pub const bound_thunk = por.ScopeOps.bound_thunk;
    pub const is_bound = por.ScopeOps.is_bound;
    pub const resolve_var = por.ScopeOps.resolve_var;
    pub const as_primed_var = por.ScopeOps.as_primed_var;
    pub const step_except = por.ScopeOps.step_except;
    pub const push_bound_names = por.ScopeOps.push_bound_names;
    pub const step_quant = por.ScopeOps.step_quant;
    pub const step_single_bound = por.ScopeOps.step_single_bound;
    pub const push = ir_mask_step.push;
    pub const mark_opaque = ir_mask_step.mark_opaque;
    pub const note_oom = ir_mask_step.note_oom;
    pub const step_unchanged = ir_mask_step.step_unchanged;
    pub const step_action = ir_mask_step.step_action;
    pub const push_expr = ir_mask_step.push_expr;
    pub const push_act = ir_mask_step.push_act;
    pub const is_pure_bin_builtin_id = ir_mask_step.is_pure_bin_builtin_id;
    pub const mod_binds_const_or_var = ir_mask_step.mod_binds_const_or_var;
    pub const step_action_op = ir_mask_step.step_action_op;
    pub const try_expand_action_call = ir_mask_step.try_expand_action_call;
    pub const step_expr = ir_mask_step.step_expr;
    pub const step_case = ir_mask_step.step_case;
    pub const step_expr_op = ir_mask_step.step_expr_op;
    pub const is_overflow_arith_op = ir_mask_step.is_overflow_arith_op;
    pub const is_partial_op = ir_mask_step.is_partial_op;
    pub const bind_mask_let_insts = ir_mask_step.bind_mask_let_insts;
    pub const step_let = ir_mask_refs.step_let;
    pub const step_let_def = ir_mask_refs.step_let_def;
    pub const step_ref = ir_mask_refs.step_ref;
    pub const try_step_ho_fold = ir_mask_refs.try_step_ho_fold;
    pub const step_local_ref = ir_mask_refs.step_local_ref;
    pub const step_lambda = ir_mask_refs.step_lambda;
    pub const push_args = ir_mask_refs.push_args;
    pub const step_local_let = ir_mask_refs.step_local_let;
    pub const note_builtin_override = ir_mask_refs.note_builtin_override;
    pub const step_sym = ir_mask_refs.step_sym;
    pub const note_rec_def_visit = ir_mask_refs.note_rec_def_visit;
    pub const step_def_sym = ir_mask_refs.step_def_sym;
    pub const push_def_body = ir_mask_refs.push_def_body;
    pub const record_read = ir_mask_refs.record_read;
    pub const record_write = ir_mask_refs.record_write;
};
