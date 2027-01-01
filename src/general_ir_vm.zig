//! Stack-allocated `VmExec` state, frames and memo slots.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const NodeId = ast.NodeId;
const intern = @import("intern.zig");
const StrId = intern.StrId;
const invalid = intern.invalid_id;
const value = @import("value.zig");
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const none = value.none;
const eval = @import("eval.zig");
const stdlib = @import("stdlib.zig");
const ModelEnv = eval.ModelEnv;
const ir_types = @import("general_ir_types.zig");
const jit_rt = @import("jit_rt.zig");
const packed_row = @import("packed_row.zig");
const invalid_pc = ir_types.invalid_pc;
const invalid_u16 = ir_types.invalid_u16;
const Inst = ir_types.Inst;
const general_ir = @import("general_ir.zig");
const ChoicePoint = general_ir.ChoicePoint;
const CompiledModel = general_ir.CompiledModel;
const LoopFrame = general_ir.LoopFrame;
const PackedExecCtx = general_ir.PackedExecCtx;
const max_mask_vars = general_ir.max_mask_vars;
const max_vm_loops = general_ir.max_vm_loops;
const max_vm_stack = general_ir.max_vm_stack;
const max_vm_thunks = general_ir.max_vm_thunks;
const ir_common = @import("general_ir_common.zig");
const imp_memo_sites = ir_common.imp_memo_sites;
const inv_memo_sites = ir_common.inv_memo_sites;
const max_rec_defs = ir_common.max_rec_defs;
const max_vm_calls = ir_common.max_vm_calls;
const max_vm_cps = ir_common.max_vm_cps;
const max_vm_locals = ir_common.max_vm_locals;
const ir_packed = @import("general_ir_packed.zig");
const PackedCode = ir_packed.PackedCode;
const ir_vm_assign = @import("general_ir_vm_assign.zig");
const ir_vm_builtin = @import("general_ir_vm_builtin.zig");
const ir_vm_call = @import("general_ir_vm_call.zig");
const ir_vm_choice = @import("general_ir_vm_choice.zig");
const ir_vm_enabled = @import("general_ir_vm_enabled.zig");
const ir_vm_entry = @import("general_ir_vm_entry.zig");
const ir_vm_eqvar = @import("general_ir_vm_eqvar.zig");
const ir_vm_except = @import("general_ir_vm_except.zig");
const ir_vm_interp = @import("general_ir_vm_interp.zig");
const ir_vm_load = @import("general_ir_vm_load.zig");
const ir_vm_loop = @import("general_ir_vm_loop.zig");
const ir_vm_memo = @import("general_ir_vm_memo.zig");
const ir_vm_setops = @import("general_ir_vm_setops.zig");

pub const domain_loop_flag: u8 = 0x80;

const BuildFrame = struct {
    kind: u8,
    buf_base: usize,
    keys_base: usize,
};

pub const CallFrame = struct {
    ret_pc: usize,
    prev_base: usize,
    prev_local_base: u16,
    def_id: u16,
    lp_base: usize,
    ep_base: usize,
    bp_base: usize,
    cp_base: usize,
    tp_base: usize,
    memo_active: bool = false,
    memo_tag: u16 = 0,
    memo_slot: u16 = 0,
    memo_key: value.Fp128 = value.Fp128.zero,
    primed_swap: bool = false,
    prev_cur: []const ValueId = &.{},
    prev_cur_slots: []const packed_row.LeafId = &.{},
};

pub const RecMemoSlot = struct {
    gen: u64 = 0,
    key_fp: value.Fp128 = value.Fp128.zero,
    def_id: u16 = 0,
    is_perm: bool = false,
    result: ValueId = none,
    local_epoch: u64 = 0,
    local_pool: ?*const ValuePool = null,
    local_result: ValueId = none,
};

const Rec0Mru = struct {
    gen: u64 = 0,
    slot_count: u8 = 0,
    is_perm: bool = false,
    slots: [4]packed_row.LeafId = @splat(0),
    result: ValueId = 0,
    local_epoch: u64 = 0,
    local_pool: ?*const ValuePool = null,
    local_result: ValueId = 0,
};

pub const InvMemoSlot = struct {
    gen: u64 = 0,
    key_fp: value.Fp128 = value.Fp128.zero,
    entry: u32 = invalid_pc,
    is_packed: bool = false,
    result: bool = false,
};

pub const ImpMemoSlot = struct {
    gen: u64 = 0,
    key_fp: value.Fp128 = value.Fp128.zero,
    imp_idx: u16 = 0,
    result: bool = false,
};

pub const VmExec = struct {
    // Scratch buffers (`= undefined`) grouped ahead of initialized fields of matching alignment
    // so comptime default templates keep zero-heavy prefixes compact on wasm32.
    calls: [max_vm_calls]CallFrame = undefined,
    loops: [max_vm_loops]LoopFrame = undefined,
    builds: [max_vm_loops]BuildFrame = undefined,
    cps: [max_vm_cps]ChoicePoint = undefined,
    // The filter index on the choice point determines the active cursor representation.
    ps_cursors: [max_vm_cps]union {
        bounds: @import("general_ir_subset_interval.zig").Bounds,
        elem_bits: [16]u16,
    } = undefined,
    ps_marks: [max_vm_cps]value.PoolScratchMark = undefined,
    loop_marks: [max_vm_loops]value.PoolScratchMark = undefined,
    jit_rc: RunCtx = undefined,
    stack: [max_vm_stack]ValueId = undefined,
    locals: [max_vm_locals]ValueId = undefined,
    thunk_ret: [max_vm_thunks]u32 = undefined,
    mat_cur: [max_mask_vars]ValueId = undefined,
    mat_nxt: [max_mask_vars]ValueId = undefined,
    mat_nxt_snap: [packed_row.max_flat_slots]packed_row.LeafId = undefined,
    nxt_packed: [packed_row.max_flat_slots]packed_row.LeafId = undefined,
    except_buf: [packed_row.max_flat_slots]packed_row.LeafId = undefined,
    except_pos: [64]u32 = undefined,
    call0_vals: [64]ValueId = undefined,
    call0_primed_vals: [64]ValueId = undefined,
    except_nodes: [16]u16 = undefined,
    except_slots: [16]u16 = undefined,
    trail: [max_mask_vars]u8 = undefined,
    nxt_buf: [max_mask_vars]ValueId = @splat(none),
    except_var: u16 = invalid_u16,
    except_packed: bool = false,
    except_direct: bool = false,
    except_leaf_depth: u16 = 0,
    except_leaf_slot: u16 = 0,
    build_buf: std.ArrayList(ValueId) = .empty,
    build_keys: std.ArrayList(ValueId) = .empty,
    build_gpa: ?std.mem.Allocator = null,
    rec_memo: []RecMemoSlot = &.{},
    ast_endpoints: @import("general_bfs_refinement_cache.zig").AstCache = .{},
    rec_memo_pool: ?*ValuePool = null,
    rec_memo_perm: ?*const value.Arena = null,
    rec_memo_model: ?*const CompiledModel = null,
    rec_memo_gen: u64 = 0,
    rec_memo_promoted: u32 = 0,
    rec_memo_probes: [max_rec_defs]u16 = @splat(0),
    rec_memo_hits: [max_rec_defs]u16 = @splat(0),
    rec0_mru: [64][2]Rec0Mru = @splat(@splat(.{})),
    dyadic_strings: ?*const intern.StringPool = null,
    dyadic_den_str: StrId = intern.invalid_id,
    dyadic_num_str: StrId = intern.invalid_id,
    inv_memo: []InvMemoSlot = &.{},
    inv_memo_gpa: ?std.mem.Allocator = null,
    inv_memo_model: ?*const CompiledModel = null,
    inv_memo_pcode: ?*const PackedCode = null,
    inv_memo_perm: ?*const value.Arena = null,
    inv_memo_gen: u64 = 0,
    inv_memo_probes: [inv_memo_sites]u16 = @splat(0),
    inv_memo_hits: [inv_memo_sites]u16 = @splat(0),
    imp_memo: []ImpMemoSlot = &.{},
    imp_memo_gpa: ?std.mem.Allocator = null,
    imp_memo_probes: [imp_memo_sites]u16 = @splat(0),
    imp_memo_hits: [imp_memo_sites]u16 = @splat(0),
    rec_memo_gpa: ?std.mem.Allocator = null,
    nested_vm: ?*VmExec = null,
    nested_vm_gpa: ?std.mem.Allocator = null,
    jit_call0_primed_mask: u64 = 0,
    ps_emitted: [max_vm_cps]usize = @splat(0),
    ps_mark_active: [max_vm_cps]bool = @splat(false),
    loop_mark_active: [max_vm_loops]bool = @splat(false),
    loop_mark_tainted: [max_vm_loops]bool = @splat(false),
    loop_mark_count: u8 = 0,
    quant_rewind_ok: bool = false,
    err_node: NodeId = invalid,
    disable_jit: bool = false,
    skip_top_rec_memo: bool = false,
    memo_scale_shift: u3 = 0,
    interp_steps: u64 = 0,
    mat_cur_mask: u64 = 0,
    mat_cur_pctx: usize = 0,
    mat_cur_ptr: usize = 0,
    mat_cur_epoch: u64 = 0,
    mat_cur_pool: ?*const ValuePool = null,
    mat_cur_leaves: ?*const packed_row.PackedLeafPool = null,
    mat_cur_wbuf: ?*const packed_row.WorkerLeafBuf = null,
    mat_cur_schema: ?*const packed_row.PackedSchema = null,
    mat_nxt_edge_mask: u64 = 0,
    mat_nxt_edge_epoch: u64 = 0,
    mat_nxt_edge_pool: ?*const ValuePool = null,
    mat_nxt_edge_leaves: ?*const packed_row.PackedLeafPool = null,
    mat_nxt_edge_wbuf: ?*const packed_row.WorkerLeafBuf = null,
    mat_nxt_edge_schema: ?*const packed_row.PackedSchema = null,
    rec_memo_disabled_mask: u64 = 0,
    ctor_cache_pool: ?*const ValuePool = null,
    ctor_cache_perm: ?*const value.Arena = null,
    ctor_cache: if (jit_rt.supported) [jit_rt.max_ctor_cache_sites]jit_rt.CtorCacheSlot else void =
        if (jit_rt.supported) undefined else {},
    jit_ctx: jit_rt.JitCtx = if (jit_rt.supported) .{} else undefined,
    jit_st: VmState = .{},

    pub fn memo_shift_for_workers(wcount: u32, fp_mem_limited: bool) u3 {
        assert(wcount >= 1);
        if (fp_mem_limited or wcount >= 9) return 3;
        if (wcount >= 4) return 2;
        if (wcount >= 2) return 1;
        return 0;
    }

    pub const init_in_place = ir_vm_entry.init_in_place;
    pub const deinit = ir_vm_entry.deinit;

    pub const RunCtx = struct {
        model: *const CompiledModel,
        code: []const Inst,
        spans: []const NodeId,
        pool: *ValuePool,
        ctx: *stdlib.Ctx,
        def_cache: *const std.AutoHashMapUnmanaged(u64, ValueId),
        cur: []const ValueId,
        nxt: ?[]const ValueId = null,
        n_vars: u32 = 0,
        rows: ?*std.ArrayList(ValueId) = null,
        acts: ?*std.ArrayList(u32) = null,
        action_id: u32 = 0,
        enabled_vars: ?[]const u8 = null,
        enabled_plain: bool = false,
        packed_ctx: ?*PackedExecCtx = null,

        /// Context for `code`/`spans` of `model` over `env`; entry points set the rest.
        pub inline fn for_model(
            model: *const CompiledModel,
            code: []const Inst,
            spans: []const NodeId,
            env: *ModelEnv,
            cur: []const ValueId,
        ) RunCtx {
            assert(code.len == spans.len);
            assert(env.frozen);
            assert(cur.len == 0 or cur.len == env.var_count());
            return .{
                .model = model,
                .code = code,
                .spans = spans,
                .pool = &env.pool,
                .ctx = &env.ctx,
                .def_cache = &env.def_cache,
                .cur = cur,
            };
        }
    };

    pub const outcome_to_bool = ir_vm_entry.outcome_to_bool;
    pub const outcome_to_val = ir_vm_entry.outcome_to_val;
    pub const finish_action_outcome = ir_vm_entry.finish_action_outcome;
    pub const eval_bool = ir_vm_entry.eval_bool;
    pub const eval_val = ir_vm_entry.eval_val;
    pub const exec_action = ir_vm_entry.exec_action;
    pub const exec_enabled = ir_vm_entry.exec_enabled;
    pub const exec_enabled_packed = ir_vm_entry.exec_enabled_packed;
    pub const eval_dispatch_val_skip = ir_vm_entry.eval_dispatch_val_skip;
    pub const eval_head_field_skip = ir_vm_entry.eval_head_field_skip;
    pub const lookup_fcn_key = ir_vm_entry.lookup_fcn_key;
    pub const dispatch_skip = ir_vm_entry.dispatch_skip;
    pub const eval_bool_packed = ir_vm_entry.eval_bool_packed;
    pub const eval_val_packed = ir_vm_entry.eval_val_packed;
    pub const eval_bool_with_locals = ir_vm_entry.eval_bool_with_locals;
    pub const exec_action_packed = ir_vm_entry.exec_action_packed;

    pub const PackedActionBatch = jit_rt.PackedActionBatch;
    pub const BatchStepResult = jit_rt.BatchStepResult;
    pub const batch_has_native_loop = ir_vm_entry.batch_has_native_loop;
    pub const exec_action_batch_mask = ir_vm_entry.exec_action_batch_mask;
    pub const prepare_action_batch = ir_vm_entry.prepare_action_batch;
    pub const exec_action_batch_one = ir_vm_entry.exec_action_batch_one;
    pub const run = ir_vm_entry.run;
    pub const run_jit_unit = ir_vm_entry.run_jit_unit;
    pub const run_interp = ir_vm_entry.run_interp;
    pub const exec_in_domain_jit = ir_vm_entry.exec_in_domain_jit;
    pub const exec_binary_stdlib_jit = ir_vm_entry.exec_binary_stdlib_jit;
    pub const exec_unary_val_jit = ir_vm_entry.exec_unary_val_jit;
    pub const exec_stack_misc_jit = ir_vm_entry.exec_stack_misc_jit;
    pub const exec_var_load_jit = ir_vm_entry.exec_var_load_jit;
    pub const exec_build_jit = ir_vm_interp.exec_build_jit;
    pub const exec_except_jit = ir_vm_interp.exec_except_jit;
    pub const exec_action_jit = ir_vm_interp.exec_action_jit;
    pub const exec_loop_jit = ir_vm_interp.exec_loop_jit;
    pub const exec_eval_enabled_jit = ir_vm_interp.exec_eval_enabled_jit;
    pub const exec_call_ret_jit = ir_vm_interp.exec_call_ret_jit;
    pub const backtrack_pub = ir_vm_interp.backtrack_pub;
    pub const step_bool_stack_interp = ir_vm_interp.step_bool_stack_interp;
    pub const step_arith_eq_interp = ir_vm_interp.step_arith_eq_interp;
    pub const step_one_interp_val = ir_vm_interp.step_one_interp_val;
    pub const step_one_interp_val_rest = ir_vm_interp.step_one_interp_val_rest;
    pub const step_one_interp = ir_vm_interp.step_one_interp;
    pub const cleanup_run = ir_vm_interp.cleanup_run;
    pub const step_op = ir_vm_interp.step_op;
    pub const try_call0_cache = ir_vm_interp.try_call0_cache;
    pub const exec_check_set = ir_vm_interp.exec_check_set;
    pub const step_op_rest = ir_vm_interp.step_op_rest;

    pub const VmState = struct {
        base: usize = 0,
        pc: usize = 0,
        sp: usize = 0,
        lp: usize = 0,
        ep: usize = 0,
        bp: usize = 0,
        cp: usize = 0,
        tp: usize = 0,
        call_depth: usize = 0,
        tail_calls: u32 = 0,
        local_base: u16 = 0,
        n_assigned: u32 = 0,
        mat_nxt_mask: u64 = 0,
        nxt_packed_mask: u64 = 0,
        call0_mask: u64 = 0,
        call0_primed_mask: u64 = 0,
        primed_swap_depth: u8 = 0,
    };

    pub const mix_fp_u64 = ir_vm_interp.mix_fp_u64;
    pub const mix_fp_128 = ir_vm_interp.mix_fp_128;
    pub const packed_slot_is_shared = ir_vm_interp.packed_slot_is_shared;
    pub const mix_packed_slots_fp = ir_vm_interp.mix_packed_slots_fp;
    pub const mix_state_mask_fp = ir_vm_memo.mix_state_mask_fp;
    pub const compute_def_memo_key = ir_vm_memo.compute_def_memo_key;
    pub const ensure_rec_memo = ir_vm_memo.ensure_rec_memo;
    pub const ensure_rec_memo_pool = ir_vm_memo.ensure_rec_memo_pool;
    pub const fetch_rec_memo_slot = ir_vm_memo.fetch_rec_memo_slot;
    pub const hash_packed0_slots = ir_vm_memo.hash_packed0_slots;

    pub const Packed0Probe = union(enum) { hit: ValueId, miss, ineligible };

    pub const try_rec_memo_packed0 = ir_vm_memo.try_rec_memo_packed0;
    pub const bump_rec_memo_hit = ir_vm_memo.bump_rec_memo_hit;
    pub const rec_memo_ready = ir_vm_memo.rec_memo_ready;
    pub const try_rec_memo_hit_jit = ir_vm_memo.try_rec_memo_hit_jit;
    pub const try_rec_memo_hit_jit_primed = ir_vm_memo.try_rec_memo_hit_jit_primed;
    pub const probe_rec_memo = ir_vm_memo.probe_rec_memo;
    pub const ensure_inv_memo = ir_vm_memo.ensure_inv_memo;
    pub const has_jit_entry = ir_vm_memo.has_jit_entry;
    pub const lookup_inv_memo = ir_vm_memo.lookup_inv_memo;
    pub const probe_inv_memo = ir_vm_memo.probe_inv_memo;
    pub const inv_mask_is_strict_subset = ir_vm_memo.inv_mask_is_strict_subset;

    pub const AstInvMemoProbe = struct {
        hit: ?bool = null,
        active: bool = false,
        slot: u16 = 0,
        key: value.Fp128 = value.Fp128.zero,
    };

    pub const probe_ast_inv_memo = ir_vm_memo.probe_ast_inv_memo;
    pub const store_ast_inv_memo = ir_vm_memo.store_ast_inv_memo;
    pub const eval_bool_memo = ir_vm_call.eval_bool_memo;
    pub const is_cheap_jit_entry = ir_vm_call.is_cheap_jit_entry;
    pub const eval_bool_packed_memo = ir_vm_call.eval_bool_packed_memo;
    pub const mix_imp_proj_fp = ir_vm_call.mix_imp_proj_fp;
    pub const ensure_imp_memo = ir_vm_call.ensure_imp_memo;
    pub const eval_imp_packed_memo = ir_vm_call.eval_imp_packed_memo;
    pub const eval_pred_packed_auto = ir_vm_call.eval_pred_packed_auto;
    pub const is_tail_call = ir_vm_call.is_tail_call;
    pub const store_call0 = ir_vm_call.store_call0;
    pub const apply_primed_swap = ir_vm_call.apply_primed_swap;
    pub const exec_call_def = ir_vm_call.exec_call_def;
    pub const exec_call_enter = ir_vm_call.exec_call_enter;
    pub const exec_ret_def = ir_vm_call.exec_ret_def;
    pub const try_store_rec_memo_perm = ir_vm_call.try_store_rec_memo_perm;
    pub const store_rec_memo_scratch = ir_vm_call.store_rec_memo_scratch;
    pub const normalize_const_memo_set = ir_vm_call.normalize_const_memo_set;
    pub const lift = ir_vm_call.lift;
    pub const fail_outcome = ir_vm_call.fail_outcome;
    pub const bind_loop_val = ir_vm_call.bind_loop_val;
    pub const exec_stack_op = ir_vm_eqvar.exec_stack_op;
    pub const packed_slots_eql = ir_vm_eqvar.packed_slots_eql;
    pub const exec_eq_cur_nxt_var = ir_vm_eqvar.exec_eq_cur_nxt_var;
    pub const key_compatible_with_dom = ir_vm_eqvar.key_compatible_with_dom;

    pub const Except1Target = union(enum) { int_v: i64, val: ValueId, eval_failed };

    pub const try_int_of = ir_vm_eqvar.try_int_of;
    pub const eval_except1_fast = ir_vm_eqvar.eval_except1_fast;
    pub const val_eq_except1_target = ir_vm_eqvar.val_eq_except1_target;
    pub const eval_except1_target = ir_vm_eqvar.eval_except1_target;
    pub const exec_eq_nxt_var_except1 = ir_vm_eqvar.exec_eq_nxt_var_except1;
    pub const exec_eq_nxt_var_except1_slow = ir_vm_eqvar.exec_eq_nxt_var_except1_slow;
    pub const vals_eql_fast = ir_vm_eqvar.vals_eql_fast;
    pub const eq_fcn_except1_inplace = ir_vm_eqvar.eq_fcn_except1_inplace;
    pub const exec_eq_fcn_except1 = ir_vm_eqvar.exec_eq_fcn_except1;
    pub const sync_mat_cur = ir_vm_eqvar.sync_mat_cur;
    pub const read_cur_var_packed = ir_vm_eqvar.read_cur_var_packed;
    pub const read_nxt_var_packed = ir_vm_eqvar.read_nxt_var_packed;
    pub const slots_for_var = ir_vm_eqvar.slots_for_var;
    pub const unpacked_var_val = ir_vm_eqvar.unpacked_var_val;
    pub const exec_load_cur_var_idx2_field = ir_vm_eqvar.exec_load_cur_var_idx2_field;
    pub const exec_check_cur_fcn = ir_vm_eqvar.exec_check_cur_fcn;
    pub const exec_bit_test_slot = ir_vm_eqvar.exec_bit_test_slot;
    pub const exec_eq_cur_bitset_const = ir_vm_eqvar.exec_eq_cur_bitset_const;
    pub const exec_in_cur_bitset = ir_vm_eqvar.exec_in_cur_bitset;
    pub const run_packed_type_check = ir_vm_eqvar.run_packed_type_check;
    pub const exec_load_schema_dom_idx1 = ir_vm_load.exec_load_schema_dom_idx1;
    pub const exec_var_load_op = ir_vm_load.exec_var_load_op;
    pub const decay_memo_site = ir_vm_load.decay_memo_site;
    pub const pick_memo_victim = ir_vm_load.pick_memo_victim;
    pub const read_schema_child_val = ir_vm_load.read_schema_child_val;
    pub const read_cur_var_val = ir_vm_load.read_cur_var_val;
    pub const mark_shape_mismatch = ir_vm_load.mark_shape_mismatch;
    pub const finish_loop_start = ir_vm_load.finish_loop_start;
    pub const exec_load_var_idx1 = ir_vm_load.exec_load_var_idx1;
    pub const apply_pair_val = ir_vm_load.apply_pair_val;
    pub const exec_load_var_pair = ir_vm_load.exec_load_var_pair;
    pub const exec_load_var_idx2 = ir_vm_load.exec_load_var_idx2;
    pub const exec_load_var_field = ir_vm_load.exec_load_var_field;
    pub const exec_load_var_idx1_field = ir_vm_load.exec_load_var_idx1_field;
    pub const apply_one_val = ir_vm_load.apply_one_val;
    pub const apply_two_vals = ir_vm_load.apply_two_vals;
    pub const apply_field_top = ir_vm_load.apply_field_top;
    pub const next_bitset_desc_bit = ir_vm_load.next_bitset_desc_bit;
    pub const backtrack_bitset_step = ir_vm_load.backtrack_bitset_step;
    pub const backtrack = ir_vm_load.backtrack;
    pub const backtrack_exhausted = ir_vm_load.backtrack_exhausted;
    pub const backtrack_restore = ir_vm_load.backtrack_restore;
    pub const backtrack_rebind = ir_vm_assign.backtrack_rebind;
    pub const exec_except_var_dispatch = ir_vm_assign.exec_except_var_dispatch;
    pub const exec_action_op = ir_vm_assign.exec_action_op;
    pub const exec_emit_action = ir_vm_assign.exec_emit_action;
    pub const exec_choice_iter_bitset = ir_vm_assign.exec_choice_iter_bitset;
    pub const exec_assign_bitset_words = ir_vm_assign.exec_assign_bitset_words;
    pub const exec_assign_set_del_add = ir_vm_assign.exec_assign_set_del_add;
    pub const exec_assign_set_bulk = ir_vm_assign.exec_assign_set_bulk;
    pub const exec_bitset_nxt_upd = ir_vm_assign.exec_bitset_nxt_upd;
    pub const exec_assign_nxt_set_add = ir_vm_assign.exec_assign_nxt_set_add;
    pub const exec_assign_bitset_bit = ir_vm_assign.exec_assign_bitset_bit;
    pub const exec_assign_set_add_slow = ir_vm_assign.exec_assign_set_add_slow;
    pub const choice_point_at = ir_vm_assign.choice_point_at;
    pub const exec_choice_domain_init = ir_vm_assign.exec_choice_domain_init;
    pub const exec_choice_set_init = ir_vm_assign.exec_choice_set_init;
    pub const start_intv_or_set_cp = ir_vm_assign.start_intv_or_set_cp;
    pub const exec_choice_iter_init = ir_vm_choice.exec_choice_iter_init;
    pub const build_subset_from_mask = ir_vm_choice.build_subset_from_mask;
    pub const next_ps_mask = ir_vm_choice.next_ps_mask;
    pub const proj_powerset_elem = ir_vm_choice.proj_powerset_elem;
    pub const backtrack_powerset_step = ir_vm_choice.backtrack_powerset_step;
    pub const exec_choice_powerset_init = ir_vm_choice.exec_choice_powerset_init;
    pub const exec_assign_nxt_in = ir_vm_choice.exec_assign_nxt_in;
    pub const assign_fresh_first = ir_vm_choice.assign_fresh_first;
    pub const exec_assign_nxt_in_fresh = ir_vm_choice.exec_assign_nxt_in_fresh;

    pub const StepStatus = enum(u8) { ok, fallback, eval_failed };
    pub const JitStatus = enum(u8) { ok = 0, fallback = 1, eval_failed = 2, oom = 3 };
    pub const to_jit_status = ir_vm_choice.to_jit_status;
    pub const from_jit_status = ir_vm_choice.from_jit_status;
    pub const exec_bool_op = ir_vm_choice.exec_bool_op;
    pub const assign_any = ir_vm_choice.assign_any;
    pub const assign_tail = ir_vm_choice.assign_tail;
    pub const exec_assign_nxt = ir_vm_choice.exec_assign_nxt;
    pub const exec_assign_nxt_eq = ir_vm_choice.exec_assign_nxt_eq;
    pub const exec_assign_nxt_packed = ir_vm_choice.exec_assign_nxt_packed;
    pub const check_assign_nxt_packed_dup = ir_vm_choice.check_assign_nxt_packed_dup;
    pub const except_dst = ir_vm_choice.except_dst;
    pub const exec_unchanged_packed = ir_vm_choice.exec_unchanged_packed;
    pub const exec_unchanged_mask_packed = ir_vm_choice.exec_unchanged_mask_packed;
    pub const exec_except_var_begin = ir_vm_choice.exec_except_var_begin;
    pub const exec_except_var_step = ir_vm_choice.exec_except_var_step;
    pub const exec_except_leaf_step = ir_vm_except.exec_except_leaf_step;
    pub const except_step_impl = ir_vm_except.except_step_impl;
    pub const pack_schema_child_into = ir_vm_except.pack_schema_child_into;
    pub const pack_record_fields_into = ir_vm_except.pack_record_fields_into;
    pub const exec_except_var_write_compound = ir_vm_except.exec_except_var_write_compound;
    pub const exec_assign_nxt_rec = ir_vm_except.exec_assign_nxt_rec;
    pub const check_var_dom_eq_packed = ir_vm_except.check_var_dom_eq_packed;
    pub const exec_except_var_write = ir_vm_except.exec_except_var_write;
    pub const exec_except_var_write_val = ir_vm_except.exec_except_var_write_val;
    pub const exec_except_var_end = ir_vm_except.exec_except_var_end;
    pub const map_pack_err_to = ir_vm_except.map_pack_err_to;
    pub const push_intv_loop = ir_vm_except.push_intv_loop;
    pub const push_idx_loop = ir_vm_except.push_idx_loop;
    pub const start_domain_loop = ir_vm_except.start_domain_loop;
    pub const start_loop = ir_vm_except.start_loop;
    pub const start_bitset_loop = ir_vm_except.start_bitset_loop;

    pub const AdvanceStatus = enum(u8) { more, done, eval_failed };
    pub const bind_advance_val = ir_vm_except.bind_advance_val;
    pub const advance_loop_bitset = ir_vm_except.advance_loop_bitset;
    pub const advance_loop = ir_vm_except.advance_loop;

    pub const PairLoopStart = enum(u8) { started, empty, fallback, eval_failed };
    pub const start_pair_loop_pub = ir_vm_loop.start_pair_loop_pub;
    pub const start_pair_loop = ir_vm_loop.start_pair_loop;
    pub const exec_pair_quant_init = ir_vm_loop.exec_pair_quant_init;
    pub const exec_pair_iter_push = ir_vm_loop.exec_pair_iter_push;
    pub const start_loop_inst = ir_vm_loop.start_loop_inst;
    pub const exec_quant_init = ir_vm_loop.exec_quant_init;
    pub const exec_quant_init_bitset = ir_vm_loop.exec_quant_init_bitset;
    pub const step_loop_next = ir_vm_loop.step_loop_next;
    pub const exec_quant_next = ir_vm_loop.exec_quant_next;
    pub const exec_choose_init = ir_vm_loop.exec_choose_init;
    pub const exec_choose_next = ir_vm_loop.exec_choose_next;
    pub const scan_int_extrema = ir_vm_loop.scan_int_extrema;
    pub const exec_set_nonempty = ir_vm_loop.exec_set_nonempty;
    pub const exec_choose_extrema = ir_vm_loop.exec_choose_extrema;
    pub const exec_iter_push = ir_vm_loop.exec_iter_push;
    pub const exec_iter_push_bitset = ir_vm_loop.exec_iter_push_bitset;
    pub const exec_iter_next = ir_vm_loop.exec_iter_next;
    pub const exec_build_op = ir_vm_loop.exec_build_op;
    pub const exec_eq_fast = ir_vm_loop.exec_eq_fast;
    pub const exec_val_op = ir_vm_loop.exec_val_op;
    pub const exec_eqv_op = ir_vm_loop.exec_eqv_op;
    pub const exec_val_other = ir_vm_loop.exec_val_other;
    pub const exec_assert_true = ir_vm_enabled.exec_assert_true;
    pub const exec_check_in_set = ir_vm_enabled.exec_check_in_set;
    pub const exec_seq_iter_push = ir_vm_enabled.exec_seq_iter_push;
    pub const exec_select_idx_next = ir_vm_enabled.exec_select_idx_next;
    pub const exec_sort_begin = ir_vm_enabled.exec_sort_begin;
    pub const exec_sort_step = ir_vm_enabled.exec_sort_step;
    pub const materialize_enabled_cur = ir_vm_enabled.materialize_enabled_cur;
    pub const exec_eval_enabled = ir_vm_enabled.exec_eval_enabled;
    pub const nested_vm_acquire = ir_vm_enabled.nested_vm_acquire;
    pub const exec_eval_enabled_rerun = ir_vm_enabled.exec_eval_enabled_rerun;
    pub const exec_eval_enabled_finish = ir_vm_enabled.exec_eval_enabled_finish;
    pub const exec_set_enum_subseteq = ir_vm_enabled.exec_set_enum_subseteq;
    pub const cmp_deep_fast_vm = ir_vm_enabled.cmp_deep_fast_vm;
    pub const sorted_set_rel = ir_vm_enabled.sorted_set_rel;
    pub const subseteq_sorted_sets = ir_vm_enabled.subseteq_sorted_sets;
    pub const exec_subseteq = ir_vm_enabled.exec_subseteq;
    pub const exec_arith_fast = ir_vm_builtin.exec_arith_fast;
    pub const exec_arith_slow = ir_vm_builtin.exec_arith_slow;
    pub const map_err_jit = ir_vm_builtin.map_err_jit;
    pub const exec_builtin_fast_jit = ir_vm_builtin.exec_builtin_fast_jit;
    pub const exec_ext_builtin_fast_jit = ir_vm_builtin.exec_ext_builtin_fast_jit;

    pub const FastDyadic = struct { num: i64, den: i64, fnames: [2]StrId, den_first: bool };

    pub const read_dyadic_cached = ir_vm_builtin.read_dyadic_cached;
    pub const mk_dyadic_fast = ir_vm_builtin.mk_dyadic_fast;
    pub const reduce_dyadic = ir_vm_builtin.reduce_dyadic;
    pub const exec_dyadic_add_fast = ir_vm_builtin.exec_dyadic_add_fast;
    pub const exec_dyadic_half_fast = ir_vm_builtin.exec_dyadic_half_fast;
    pub const exec_dyadic_is_fast = ir_vm_builtin.exec_dyadic_is_fast;
    pub const exec_builtin_fast = ir_vm_builtin.exec_builtin_fast;

    pub const SubSeqJit = enum(u8) { ok = 0, fallback = 1, eval_failed = 2, oom = 3, miss = 4 };

    pub const exec_sub_seq_fast_jit = ir_vm_builtin.exec_sub_seq_fast_jit;
    pub const exec_builtin_slow = ir_vm_builtin.exec_builtin_slow;
    pub const exec_in_domain = ir_vm_builtin.exec_in_domain;
    pub const exec_in_domain_slow = ir_vm_builtin.exec_in_domain_slow;
    pub const try_inline_contains_leaf = ir_vm_builtin.try_inline_contains_leaf;
    pub const try_inline_contains_scalar = ir_vm_builtin.try_inline_contains_scalar;
    pub const try_inline_contains_mid = ir_vm_builtin.try_inline_contains_mid;
    pub const try_inline_fcn_dom_match = ir_vm_builtin.try_inline_fcn_dom_match;
    pub const try_inline_fcn_vals = ir_vm_builtin.try_inline_fcn_vals;
    pub const try_inline_contains_compound = ir_vm_builtin.try_inline_contains_compound;
    pub const try_inline_contains = ir_vm_setops.try_inline_contains;
    pub const exec_membership = ir_vm_setops.exec_membership;
    pub const exec_membership_slow = ir_vm_setops.exec_membership_slow;
    pub const lookup_cached_leaf = ir_vm_setops.lookup_cached_leaf;
    pub const cached_tuple_op = ir_vm_setops.cached_tuple_op;
    pub const cached_tail = ir_vm_setops.cached_tail;
    pub const cached_append = ir_vm_setops.cached_append;
    pub const eval_set_cup_diff = ir_vm_setops.eval_set_cup_diff;
    pub const exec_binary_set_cached = ir_vm_setops.exec_binary_set_cached;
    pub const set_cap_overlaps_sorted = ir_vm_setops.set_cap_overlaps_sorted;
    pub const set_contains_vm = ir_vm_setops.set_contains_vm;
    pub const exec_set_cap_empty = ir_vm_setops.exec_set_cap_empty;
    pub const exec_binary_stdlib = ir_vm_setops.exec_binary_stdlib;
    pub const exec_unary_val = ir_vm_setops.exec_unary_val;
    pub const exec_fcn_apply_slow = ir_vm_setops.exec_fcn_apply_slow;
    pub const exec_field_access_slow = ir_vm_setops.exec_field_access_slow;
    pub const exec_except_step = ir_vm_setops.exec_except_step;
    pub const exec_except_unwind = ir_vm_setops.exec_except_unwind;
    pub const match_unsorted_rec_eq = ir_vm_setops.match_unsorted_rec_eq;
    pub const eq_vals_ordered = ir_vm_setops.eq_vals_ordered;
    pub const exec_eq_record = ir_vm_setops.exec_eq_record;
    pub const exec_eq_tuple = ir_vm_setops.exec_eq_tuple;
    pub const exec_ctor_op = ir_vm_setops.exec_ctor_op;
    pub const map_err = ir_vm_setops.map_err;
};
