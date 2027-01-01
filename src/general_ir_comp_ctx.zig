//! CoreIR compiler lexical binds, task kinds, masks, and per-construct lowering contexts.
//! Zero imports of `ast.zig` or `eval.zig`.
const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const intern = @import("intern.zig");
const ir_types = @import("general_ir_types.zig");
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");

pub const ExprId = core_ir.ExprId;
pub const SymId = core_ir.SymId;
pub const DefIdx = u32;
pub const CoreOp = core_ir.CoreOp;
pub const ExprTag = core_ir.ExprTag;
pub const StrId = intern.StrId;
pub const ValueId = value.ValueId;
pub const invalid: u32 = core_ir.invalid_id;
pub const invalid_u16 = ir_types.invalid_u16;
pub const invalid_pc = ir_types.invalid_pc;
pub const none = value.none;
pub const Op = ir_types.Op;

pub const MaskInfo = struct {
    read_cur: u64 = 0,
    read_nxt: u64 = 0,
    write: u64 = 0,
    closed: bool = true,
    parallel_safe: bool = true,
    pure_total: bool = true,
    nxt_loss: bool = false,
};

pub const ClauseItem = struct {
    expr: ExprId,
    q_arity: u8 = 0,
    q_syms: [2]SymId = .{ invalid, invalid },
    q_doms: [2]ValueId = .{ none, none },
    q_span: ExprId = invalid,
};

pub const SeenClause = struct {
    expr: ExprId,
};

pub const LexBindKind = enum(u8) {
    slot,
    const_val,
    thunk,
    op_lambda,
    op_def,
    rec_fcn,
};

pub const ThunkPatch = struct {
    slot: u16,
    pc: u32,
};

pub const DefThunk = struct {
    def_idx: u32,
    expr: ExprId,
    slot: u16,
    pc: u32 = invalid_pc,
};

pub const LexBind = struct {
    sym: SymId,
    kind: LexBindKind,
    prev: u16 = 0,
    slot: u16 = 0,
    cache_slot: u16 = invalid_u16,
    aux: u8 = 0,
    val: ValueId = none,
    expr: ExprId = invalid,
    bind_base: u16 = 0,
    def_idx: DefIdx = invalid,
};

pub const TaskKind = enum(u8) {
    expr,
    action,
    enabled_guard,
    field_proj,
    fcn_self_update,
    fcn_self_update_br,
    set_empty_cmp,
    set_empty_cup,
    set_empty_cap,
    union_check,
    in_bin_set,
    in_small_set_lit,
    pop_binds,
    pop_local,
    pop_depth,
    finish_thunk_ret,
    emit_let_thunks,
    except_var,
    assign_rhs,
    emit_call_def,
    emit_eq_nxt_var_except1,
    emit_eq_fcn_except1,
    emit_load_local,
    emit_load_const,
    emit_store_local,
    emit_eval_enabled,
    emit_bin_op,
    emit_load_var_field,
    eq_fixed_rec,
    beta_fcn,
    ho_seq,
    ho_fold,
    is_dyadic,
    rec_set_fold,
    in_filter,
    quant_filter,
    fold_filter,
    set_filter_pair,
    unroll_quant,
    quant_hoist,
    quant_one_point,
    map_filter,
    emit_guard_check,
    emit_cmp_guard,
    emit_load_cur_var,
    emit_narrow_check,
    action_quant_filter,
    card_filter,
};

pub const UnionCheckCtx = struct {
    is_cap: bool,
    want_eq: bool,
    union_first: bool = false,
    lhs_expr: ExprId,
    base_expr: ExprId,
    excl_expr: ExprId = invalid,
    saved_local: u16 = 0,
    lhs_slot: u16 = 0,
    s_slot: u16 = 0,
    res_slot: u16 = 0,
    excl_slot: u16 = 0,
};

pub const CardFilterCtx = struct {
    outer_sym: SymId,
    outer_set: ExprId,
    outer_pred: ExprId,
    outer_bind: u16,
    has_inner: bool,
    inner_sym: SymId = invalid,
    inner_set: ExprId = invalid,
    inner_pred: ExprId = invalid,
    inner_bind: u16 = 0,
    saved_local: u16 = 0,
    acc_slot: u16 = 0,
    init_pc: u32 = 0,
    body_rel: u16 = 0,
    skip_pc1: u32 = 0,
    bind_base: u32 = 0,
};

pub const MapFilterCtx = struct {
    set_expr: ExprId,
    pred_expr: ExprId,
    body_expr: ExprId,
    set_bind: u16,
    body_bind: u16,
    pred_sym: SymId,
    body_sym: SymId,
    primed: bool,
    is_dom: bool = false,
    saved_local: u16 = 0,
    vslot: u16 = 0,
    iter_pc: u32 = 0,
    body_rel: u32 = 0,
    bbase: u32 = 0,
    skip_pc: u32 = 0,
};

pub const SetFilterPairCtx = struct {
    has_exists: bool = false,
    is_key_in_set: bool = false,
    vset_expr: ExprId = invalid,
    key_or_s_expr: ExprId = invalid,
    edge_expr: ExprId = invalid,
    bind_limit: u16 = 0,
    primed: bool = false,
    saved_local: u16 = 0,
    vset_slot: u16 = 0,
    c_slot: u16 = 0,
    eset_slot: u16 = 0,
    v_slot: u16 = 0,
    empty_jmp1: u32 = ir_types.invalid_pc,
    empty_jmp2: u32 = ir_types.invalid_pc,
};

pub const OnePointCtx = struct {
    is_forall: bool,
    is_action: bool = false,
    bound_sym: SymId,
    set_expr: ExprId,
    eq_expr: ExprId,
    eq_bind: u16,
    body_expr: ExprId,
    bind_limit: u16,
    saved_local: u16 = 0,
    set_slot: u16 = 0,
    val_slot: u16 = 0,
    skip_pc: u32 = 0,
    bind_base: u32 = 0,
};

pub const QuantHoistGuard = struct {
    expr: ExprId,
    bind_limit: u16,
};

pub const QuantHoistCtx = struct {
    guards: [4]QuantHoistGuard = undefined,
    n_guards: u8 = 0,
    is_forall: bool = false,
    quant_expr: ExprId = invalid,
    bind_limit: u16 = 0,
};

pub const BetaFcnCtx = struct {
    fd_idx: u32,
    call_bl: u16,
    args_start: u32,
    args_len: u8,
    saved_local: u16 = 0,
    arg_slot: u16 = 0,
    set_slot: u16 = 0,
    empty_cmp: u8 = 0,
};

pub const HoSeqKind = enum(u8) {
    select_seq,
    select_in_seq,
    select_last_in_seq,
    sort_seq,
    set_to_sort_seq,
};

pub const HoSeqCtx = struct {
    kind: HoSeqKind,
    seq_expr: ExprId,
    op_expr: ExprId,
    call_bl: u16,
    primed: bool = false,
    saved_local: u16 = 0,
    slot0: u16 = 0,
    slot1: u16 = 0,
    patch_pc: u32 = 0,
    body_rel: u16 = 0,
    bind_base: u32 = 0,
};

pub const HoFoldCtx = struct {
    id: stdlib.Fn,
    base_expr: ExprId,
    col_expr: ExprId,
    set_expr: ExprId = invalid,
    op_kind: enum(u8) { lambda, def_ref, builtin, bin_op },
    op_builtin: stdlib.Fn = .plus,
    op_bin: Op = .add,
    op_expr: ExprId = invalid,
    op_def_idx: DefIdx = invalid,
    call_bl: u16 = 0,
    primed: bool = false,
    saved_local: u16 = 0,
    acc_slot: u16 = 0,
    key_slot: u16 = 0,
    elem_slot: u16 = 0,
    fun_slot: u16 = 0,
    col_var: u16 = invalid_u16,
    ipc: u32 = 0,
    loop_pc: u16 = 0,
    bind_base: u32 = 0,
};

pub const RecSetFoldCtx = struct {
    is_def_fold: bool = false,
    acc_first: bool = false,
    comb_expr: ExprId = invalid,
    comb_is_builtin: bool = false,
    comb_op: Op = .add,
    comb_builtin: stdlib.Fn = .plus,
    set_expr: ExprId = invalid,
    base_expr: ExprId = invalid,
    item_expr: ExprId = invalid,
    x_sym: SymId = invalid,
    p_sym: SymId = invalid,
    call_bl: u16 = 0,
    primed: bool = false,
    saved_local: u16 = 0,
    slot0: u16 = 0,
    bind_base: u32 = 0,
    param_head: u16 = 0,
    x_bind_base: u32 = 0,
    ipc: u32 = 0,
    loop_pc: u16 = 0,
    flatten_col: ExprId = invalid,
    prefix_var: u16 = invalid_u16,
    prefix_expr: ExprId = invalid,
};

pub const FoldFilterCtx = struct {
    is_set: bool,
    bin_op: Op,
    base_expr: ExprId,
    fun_expr: ExprId,
    outer_bind: u16,
    sf_sym: SymId,
    sf_set: ExprId,
    sf_pred: ExprId,
    sf_bind: u16,
    saved_local: u16 = 0,
    acc_slot: u16 = 0,
    ipc: u32 = 0,
    loop_pc: u16 = 0,
    bind_base: u32 = 0,
};

pub const QuantFilterCtx = struct {
    is_forall: bool,
    is_diff: bool = false,
    outer_sym: SymId,
    outer_body: ExprId,
    outer_bind: u16,
    sf_sym: SymId,
    sf_set: ExprId,
    sf_pred: ExprId,
    sf_bind: u16,
    saved_local: u16 = 0,
    val_slot: u16 = 0,
    set_slot: u16 = 0,
    init_pc: u32 = 0,
    body_rel: u16 = 0,
    skip_pc: u32 = 0,
    bind_base: u32 = 0,
};

pub const ExceptPathKey = struct {
    is_field: bool,
    key_or_field: u32,
};

pub const FlatExceptStep = struct {
    path_len: u8 = 0,
    path: [8]ExceptPathKey = undefined,
    val_sym: SymId,
    val_expr: ExprId,
};

pub const ExceptVarCtx = struct {
    var_idx: u16,
    ubase: u32,
    uend: u32,
};

pub const RecCap = struct {
    count: u8 = 0,
    syms: [3]SymId = .{ invalid, invalid, invalid },
};

pub const UnrollQuantCtx = struct {
    is_forall: bool,
    is_action: bool,
    sym: SymId,
    set_val: ValueId,
    len: u16,
    idx: u16 = 0,
    choice_pc: u32 = 0,
    body: ExprId,
    bind_limit: u16,
    patch_base: u32,
};

pub const Task = struct {
    kind: TaskKind,
    expr: ExprId = invalid,
    primed: bool = false,
    lazy: bool = false,
    enum_const_set: bool = false,
    step: u16 = 0,
    aux1: u32 = 0,
    aux2: u32 = 0,
    aux3: u32 = 0,
    aux4: u32 = 0,
    slot: u16 = 0,
    bind_limit: u16 = 0,

    pub const Child = struct {
        kind: TaskKind,
        expr: ExprId = invalid,
        primed: ?bool = null,
        lazy: bool = false,
        enum_const_set: bool = false,
        step: u16 = 0,
        aux1: u32 = 0,
        aux2: u32 = 0,
        aux3: u32 = 0,
        aux4: u32 = 0,
        slot: u16 = 0,
        bind_limit: ?u16 = null,
    };

    pub fn child(t: Task, c: Child) Task {
        assert(c.kind == .pop_binds or c.kind == .pop_local or c.kind == .pop_depth or
            c.expr != invalid or t.expr != invalid);
        assert(t.bind_limit <= std.math.maxInt(u16));
        return .{
            .kind = c.kind,
            .expr = c.expr,
            .primed = c.primed orelse t.primed,
            .lazy = c.lazy,
            .enum_const_set = c.enum_const_set,
            .step = c.step,
            .aux1 = c.aux1,
            .aux2 = c.aux2,
            .aux3 = c.aux3,
            .aux4 = c.aux4,
            .slot = c.slot,
            .bind_limit = c.bind_limit orelse t.bind_limit,
        };
    }
};
