//! Plain data of the general IR: the slot-bytecode instruction set and the compiled
//! invariant, predicate, action and definition records it is lowered into.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const intern = @import("intern.zig");
const value = @import("value.zig");

const NodeId = ast.NodeId;
const DefId = ast.DefId;
const StrId = intern.StrId;
const ValueId = value.ValueId;
const invalid = intern.invalid_id;
const none = value.none;

pub const invalid_pc: u32 = std.math.maxInt(u32);
pub const invalid_u16: u16 = std.math.maxInt(u16);

pub const Op = enum(u8) {
    load_const,
    load_def_cache,
    load_cur_var,
    load_nxt_var,
    eq_cur_nxt_var,
    eq_nxt_var_except1,
    eq_fcn_except1,
    load_cur_var_idx1,
    load_cur_var_idx2,
    load_cur_var_field,
    load_cur_var_idx1_field,
    load_cur_var_idx2_field,
    load_cur_slot,
    check_cur_fcn,
    bit_test_slot,
    eq_cur_bitset_const,
    in_cur_bitset,
    check_packed_type,
    check_packed_type_idx1,
    load_packed_const,
    load_schema_dom_idx1,
    load_local,
    store_local,
    clear_locals,
    jmp_if_cached,
    load_or_call_thunk,
    ret_thunk,
    pop,
    dup,
    eq,
    ne,
    eqv,
    lt,
    le,
    gt,
    ge,
    add,
    sub,
    mul,
    div_floor,
    mod_op,
    pow_op,
    neg,
    dot_dot,
    not_op,
    to_bool,
    check_set,
    jmp,
    jmp_false,
    jmp_true,
    jmp_false_keep,
    jmp_true_keep,
    imp_check,
    case_fail,
    in_set,
    not_in_set,
    in_domain,
    subseteq,
    set_enum_subseteq,
    set_cup,
    set_cap,
    set_diff,
    powerset,
    big_union,
    domain,
    seq_cat,
    fcn_single,
    fcn_combine,
    cross,
    fcn_set,
    call_builtin,
    fcn_apply,
    field_access,
    except_step,
    except_unwind,
    except_var_begin,
    except_var_step,
    except_var_slot,
    except_var_write,
    except_var_end,
    mk_tuple,
    mk_record,
    mk_rec_set,
    mk_set,
    quant_init,
    quant_init_bitset,
    pair_quant_init,
    quant_next,
    choose_init,
    choose_next,
    build_begin,
    iter_push,
    iter_push_bitset,
    pair_iter_push,
    iter_next,
    build_push_filter,
    build_push_val,
    build_push_kv,
    build_end,
    choice_disj,
    choice_iter_init,
    choice_iter_bitset,
    choice_powerset_init,
    guard_check,
    assign_nxt,
    assign_nxt_set_add,
    bitset_nxt_upd,
    assign_nxt_in,
    unchanged_var,
    unchanged_mask,
    emit_action,
    fallback_ast,
    assert_true,
    check_in_set,
    seq_iter_push,
    select_idx_next,
    sort_begin,
    sort_step,
    eval_enabled,
    call_def,
    ret_def,
    ret_val,
    ret_bool,
};

pub const Inst = packed struct(u64) {
    op: Op,
    flags: u8 = 0,
    a: u16 = 0,
    b: u16 = 0,
    c: u16 = 0,
};

comptime {
    assert(@sizeOf(Inst) == 8);
    assert(@typeInfo(Op).@"enum".field_names.len <= 255);
}

pub const ClauseKind = enum(u8) {
    general,
    forall_fcn1,
    forall_fcn2,
    forall_pair,
    fcn_set1,
    fcn_set2,
    subset_univ,
    forall_set_grow,
};

pub const CompiledInvClause = struct {
    kind: ClauseKind = .general,
    entry: u32 = invalid_pc,
    code_len: u32 = 0,
    single_entry: u32 = invalid_pc,
    single_len: u32 = 0,
    read_cur_mask: u64 = 0,
    other_read_mask: u64 = 0,
    target_mask: u64 = 0,
    target_mask2: u64 = 0,
    target_var: u16 = invalid_u16,
    masks_closed: bool = false,
    is_pure_total: bool = false,
    dom1: ValueId = none,
    dom2: ValueId = none,
    range_set: ValueId = none,
    range_cache_idx: u16 = invalid_u16,
    value_only: bool = false,
};

pub const CompiledPred = struct {
    entry: u32 = invalid_pc,
    code_len: u32 = 0,
    source_node: NodeId = invalid,
    read_cur_mask: u64 = 0,
    read_nxt_mask: u64 = 0,
    masks_closed: bool = false,
    is_pure_total: bool = false,
    all_covered: bool = false,
    clause_start: u32 = 0,
    clause_len: u16 = 0,
};

pub const DispatchOp = enum(u8) { none, eq, ne, elem_in_var, head_field_eq };

pub const CompiledAction = struct {
    action_id: u32 = 0,
    guard_entry: u32 = invalid_pc,
    guard_len: u32 = 0,
    fast_body_entry: u32 = invalid_pc,
    fast_body_len: u32 = 0,
    read_cur_mask: u64 = 0,
    read_nxt_mask: u64 = 0,
    write_mask: u64 = 0,
    masks_closed: bool = false,
    is_pure_total: bool = false,
    /// Optional exact sound dispatch filter on `cur[index_var]` / `[index_key]` / `[index_key2]`.
    index_var: u16 = invalid_u16,
    index_op: DispatchOp = .none,
    index_key: ValueId = none,
    index_key2: ValueId = none,
    index_val: ValueId = none,
    index_head_field: StrId = invalid,
    index_head_val: ValueId = none,
};

pub const PowersetProj = enum(u8) { none, tuple_idx, rec_field };

pub const PowersetFilter = struct {
    proj: PowersetProj = .none,
    tuple_idx: u16 = 0,
    field_name: StrId = invalid,
    univ_len: u8 = 0,
    univ_elems: [12]ValueId = @splat(none),
    accept_bits: [64]u64 = @splat(0),

    pub inline fn accepts(self: *const PowersetFilter, mask: u16) bool {
        assert(self.univ_len <= 12);
        assert(mask < 4096);
        const w: usize = mask >> 6;
        const b: u6 = @intCast(mask & 63);
        return (self.accept_bits[w] & (@as(u64, 1) << b)) != 0;
    }
};

pub const DefKind = enum(u8) { def, rec_fcn, enabled_act };

pub const CompiledDef = struct {
    kind: DefKind = .def,
    def_id: DefId = invalid,
    scope: u32 = invalid,
    node: NodeId = invalid,
    env: u32 = invalid,
    entry: u32 = invalid_pc,
    code_len: u32 = 0,
    arity: u8 = 0,
    num_locals: u16 = 0,
    read_cur_mask: u64 = 0,
    is_pure: bool = false,
    is_recursive: bool = false,
    primed: bool = false,
    rec_fcn_name: StrId = invalid,
    param_names: [4]StrId = @splat(invalid),
};

pub const DeadRange = struct {
    start: u32,
    end: u32,
};
