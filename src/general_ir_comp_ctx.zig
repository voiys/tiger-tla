//! Compiler lexical binds, task kinds and per-construct lowering contexts.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const builtin = @import("builtin");
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const intern = @import("intern.zig");
const StrId = intern.StrId;
const invalid = intern.invalid_id;
const value = @import("value.zig");
const ValueId = value.ValueId;
const none = value.none;
const ir_types = @import("general_ir_types.zig");
const stdlib = @import("stdlib.zig");
const invalid_u16 = ir_types.invalid_u16;
const Op = ir_types.Op;

// ==================================================================== bytecode compiler

const LexBindKind = enum(u8) {
    slot,
    const_val,
    thunk,
    let_def,
    op_lambda,
    op_def,
    op_bin,
    rec_fcn,
};

pub const LexBind = struct {
    name: StrId,
    kind: LexBindKind,
    prev: u16 = 0,
    slot: u16 = 0,
    cache_slot: u16 = invalid_u16,
    aux: u8 = 0,
    val: ValueId = none,
    node: NodeId = invalid,
    env: u32 = invalid,
    bind_base: u16 = 0,
    def_id: DefId = invalid,
};

pub const FlatBound = struct {
    set_slot: u16,
    val_slot: u16,
    arity: u8,
    is_domain: bool = false,
    names: ast.RangeSlice,
    name_idx: u16,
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
    in_bin_set,
    in_small_set_lit,
    pop_binds,
    pop_local,
    pop_depth,
    pop_fbounds,
    finish_inst_cache,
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
    beta_fcn,
    ho_seq,
    ho_fold,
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
    action_second_bound,
    card_filter,
};

pub const CardFilterCtx = struct {
    outer_bound: ast.Bound,
    outer_pred: NodeId,
    outer_env: u32,
    outer_bind: u16,
    has_inner: bool,
    inner_bound: ast.Bound = undefined,
    inner_pred: NodeId = invalid,
    inner_env: u32 = invalid,
    inner_bind: u16 = 0,
    saved_local: u16 = 0,
    acc_slot: u16 = 0,
    init_pc: u32 = 0,
    body_rel: u16 = 0,
    skip_pc1: u32 = 0,
    bind_base: u32 = 0,
};

pub const MapFilterCtx = struct {
    set_node: NodeId,
    pred_node: NodeId,
    body_node: NodeId,
    set_env: u32,
    set_bind: u16,
    body_env: u32,
    body_bind: u16,
    pred_name: StrId,
    body_name: StrId,
    primed: bool,
    is_dom: bool = false,
    saved_local: u16 = 0,
    vslot: u16 = 0,
    iter_pc: u32 = 0,
    body_rel: u32 = 0,
    bbase: u32 = 0,
    skip_pc: u32 = 0,
};

pub const OnePointCtx = struct {
    is_forall: bool,
    is_action: bool = false,
    bound_name: StrId,
    set_node: NodeId,
    eq_node: NodeId,
    eq_env: u32,
    eq_bind: u16,
    body_node: NodeId,
    body_env: u32,
    bind_limit: u16,
    saved_local: u16 = 0,
    set_slot: u16 = 0,
    val_slot: u16 = 0,
    skip_pc: u32 = 0,
    bind_base: u32 = 0,
};

pub const QuantHoistGuard = struct {
    node: NodeId,
    env: u32,
    bind_limit: u16,
};

pub const QuantHoistCtx = struct {
    guards: [4]QuantHoistGuard = undefined,
    n_guards: u8 = 0,
    is_forall: bool = false,
    quant_node: NodeId = invalid,
    quant_env: u32 = 0,
    bind_limit: u16 = 0,
};

pub const BetaFcnCtx = struct {
    fd_bounds: ast.RangeSlice,
    fd_body: NodeId,
    fd_env: u32,
    fd_bl: u16,
    call_env: u32,
    call_bl: u16,
    args_r: ast.RangeSlice,
    n_args: u8,
    n_bounds: u8,
    saved_local: u16 = 0,
    arg_base: u16 = 0,
    set_slot: u16 = 0,
    arg_cursor: u8 = 0,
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
    seq_node: NodeId,
    op_kind: enum(u8) { lambda, def_ref },
    op_node: NodeId = invalid,
    op_def: DefId = invalid,
    op_env: u32 = invalid,
    op_bl: u16 = 0,
    call_env: u32 = invalid,
    call_bl: u16 = 0,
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
    base_node: NodeId,
    col_node: NodeId,
    set_node: NodeId = invalid,
    op_kind: enum(u8) { lambda, def_ref, builtin, bin_op },
    op_builtin: stdlib.Fn = .plus,
    op_bin: Op = .add,
    op_node: NodeId = invalid,
    op_def: DefId = invalid,
    op_scope: u32 = invalid,
    op_env: u32 = invalid,
    op_bl: u16 = 0,
    call_env: u32 = invalid,
    call_bl: u16 = 0,
    primed: bool = false,
    saved_local: u16 = 0,
    acc_slot: u16 = 0,
    key_slot: u16 = 0,
    elem_slot: u16 = 0,
    fun_slot: u16 = 0,
    ipc: u32 = 0,
    loop_pc: u16 = 0,
    bind_base: u32 = 0,
};

pub const RecSetFoldCtx = struct {
    is_def_fold: bool = false,
    acc_first: bool = false,
    comb_is_builtin: bool = false,
    comb_op: Op = .add,
    comb_builtin: stdlib.Fn = .plus,
    set_node: NodeId = invalid,
    base_node: NodeId = invalid,
    item_node: NodeId = invalid,
    x_name: StrId = invalid,
    call_env: u32 = invalid,
    call_bl: u16 = 0,
    def_env: u32 = invalid,
    primed: bool = false,
    saved_local: u16 = 0,
    slot0: u16 = 0,
    bind_base: u32 = 0,
    param_head: u16 = 0,
    x_bind_base: u32 = 0,
    ipc: u32 = 0,
    loop_pc: u16 = 0,
};

pub const UnrollQuantCtx = struct {
    is_forall: bool,
    is_action: bool,
    n_vars: u8,
    names: [2]StrId,
    sets: [2]ValueId,
    lens: [2]u16,
    total: u16,
    idx: u16 = 0,
    choice_pc: u32 = 0,
    body: NodeId,
    env: u32,
    bind_limit: u16,
    patch_base: u32,
};

pub const FoldFilterCtx = struct {
    is_set: bool,
    bin_op: Op,
    base_node: NodeId,
    fun_node: NodeId,
    outer_env: u32,
    outer_bind: u16,
    fvar: u32,
    sf_name: StrId,
    sf_set: NodeId,
    sf_pred: NodeId,
    sf_env: u32,
    sf_bind: u16,
    saved_local: u16 = 0,
    acc_slot: u16 = 0,
    ipc: u32 = 0,
    loop_pc: u16 = 0,
    bind_base: u32 = 0,
};

pub const QuantFilterCtx = struct {
    is_forall: bool,
    is_pair: bool = false,
    is_diff: bool = false,
    outer_name: StrId,
    outer_body: NodeId,
    outer_env: u32,
    outer_bind: u16,
    sf_name: StrId,
    sf_set: NodeId,
    sf_pred: NodeId,
    sf_env: u32,
    sf_bind: u16,
    key_node: NodeId = invalid,
    edge_node: NodeId = invalid,
    saved_local: u16 = 0,
    val_slot: u16 = 0,
    set_slot: u16 = 0,
    init_pc: u32 = 0,
    body_rel: u16 = 0,
    skip_pc: u32 = 0,
    bind_base: u32 = 0,
};

pub const SetFilterPairCtx = struct {
    has_exists: bool,
    is_key_in_set: bool = false,
    vset_node: NodeId,
    key_or_s_node: NodeId,
    edge_node: NodeId,
    env: u32,
    bind_limit: u16,
    primed: bool,
    saved_local: u16 = 0,
    vset_slot: u16 = 0,
    eset_slot: u16 = 0,
    v_slot: u16 = 0,
    c_slot: u16 = 0,
};

pub const ThunkPatch = struct {
    slot: u16,
    pc: u32,
};

pub const InstCacheEntry = struct {
    node: NodeId,
    env: u32,
    primed: bool,
    slot: u16,
};

pub const EnvThunkEntry = struct {
    cell: u32,
    node: NodeId,
    env: u32,
    slot: u16,
    pc: u32 = none,
};

pub const FlatExceptUpdate = struct {
    path_start: u32,
    path_len: u8,
    value: NodeId,
};

pub const ExceptVarCtx = struct {
    var_idx: u16,
    ubase: u32,
    uend: u32,
    pbase: u32,
};

pub const Task = struct {
    kind: TaskKind,
    node: NodeId = invalid,
    env: u32 = invalid,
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

    /// Fields a child task sets itself; `env`, `primed` and `bind_limit` default to the
    /// parent's, everything else to the `Task` defaults.
    pub const Child = struct {
        kind: TaskKind,
        node: NodeId = invalid,
        env: ?u32 = null,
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
        assert(t.env != invalid);
        assert(c.env == null or c.env.? != invalid);
        return .{
            .kind = c.kind,
            .node = c.node,
            .env = c.env orelse t.env,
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
