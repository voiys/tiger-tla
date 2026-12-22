//! Per-thread BFS worker state for parallel level expansion.
const disk_store = @import("disk_store.zig");
const eval = @import("eval.zig");
const dispatch_mod = @import("general_bfs_dispatch.zig");
const frontier_mod = @import("general_bfs_frontier.zig");
const general_ir = @import("general_ir.zig");
const packed_row = @import("packed_row.zig");
const plan = @import("plan.zig");
const std = @import("std");
const value = @import("value.zig");
const ValueId = value.ValueId;
const ModelEnv = eval.ModelEnv;
const Pred = eval.Pred;
const ValueArena = frontier_mod.ValueArena;
const PackedFpKey = dispatch_mod.PackedFpKey;

const gb_checker = @import("general_bfs_checker.zig");
const gb_common = @import("general_bfs_common.zig");
const gb_dsym = @import("general_bfs_dsym.zig");
const gb_shared_eval = @import("general_bfs_shared_eval.zig");
const gb_sym_util = @import("general_bfs_sym_util.zig");
const Checker = gb_checker.Checker;
const PackedOldEdge = gb_common.PackedOldEdge;
const PackedPendingSucc = gb_common.PackedPendingSucc;
const PendingParent = gb_common.PendingParent;
const PendingSucc = gb_common.PendingSucc;
const PermFrame = gb_common.PermFrame;
const StageFrame = gb_common.StageFrame;
const StageSlot = gb_common.StageSlot;
const DirectSym = gb_dsym.DirectSym;
const SharedEval = gb_shared_eval.SharedEval;
const FlatPerm = gb_sym_util.FlatPerm;
const PermMap = gb_sym_util.PermMap;
const WorkerLocalSym = gb_sym_util.WorkerLocalSym;

const gb_worker_stage = @import("general_bfs_worker_stage.zig");
const gb_worker_succ = @import("general_bfs_worker_succ.zig");
const gb_worker_packed = @import("general_bfs_worker_packed.zig");
const gb_worker_packed_succ = @import("general_bfs_worker_packed_succ.zig");

pub const GeneralWorker = struct {
    gpa: std.mem.Allocator align(64),
    env_storage: ModelEnv,
    env: *ModelEnv,
    n: u32,
    vm: general_ir.VmExec = .{},
    rows: std.ArrayList(ValueId) = .empty,
    acts: std.ArrayList(u32) = .empty,
    stutter_count: u32 = 0,
    por_ords: std.ArrayList(u32) = .empty,
    por_keys: std.ArrayList(Checker.StateKey) = .empty,
    perms: []const PermMap = &.{},
    flat_perms: []const FlatPerm = &.{},
    direct_sym: DirectSym = .{},
    perm_memo: value.EpochMap(u64, ValueId) = .empty,
    perm_work: std.ArrayList(PermFrame) = .empty,
    perm_keys: std.ArrayList(ValueId) = .empty,
    perm_values: std.ArrayList(ValueId) = .empty,
    perm_order: std.ArrayList(u32) = .empty,
    perm_best: std.ArrayList(ValueId) = .empty,
    perm_candidate: std.ArrayList(ValueId) = .empty,
    kept_arena: ValueArena = .{},
    staged_rows: std.ArrayList(ValueId) = .empty,
    parents: std.ArrayList(PendingParent) = .empty,
    succs: std.ArrayList(PendingSucc) = .empty,
    stage_work: std.ArrayList(StageFrame) = .empty,
    temp_stage: std.ArrayList(StageSlot) = .empty,
    temp_epoch: u32 = 1,
    curr_stage: std.ArrayList(StageSlot) = .empty,
    curr_epoch: u32 = 1,
    curr_stage_flat: bool = true,
    curr_stage_remap: value.EpochMap(u32, ValueId) = .empty,
    dedup_scratch: ?disk_store.LookupScratch = null,
    packed_rows: std.ArrayList(packed_row.LeafId) = .empty,
    staged_packed: std.ArrayList(packed_row.LeafId) = .empty,
    packed_succs: std.ArrayList(PackedPendingSucc) = .empty,
    packed_old_edges: std.ArrayList(PackedOldEdge) = .empty,
    outdeg: std.ArrayList(u32) = .empty,
    outdeg_count: u32 = 0,
    outdeg_sum: u64 = 0,

    packed_batch: [16]PackedBatchItem = @splat(PackedBatchItem{
        .key = .{ .fp = .zero, .acc = .zero },
        .cm = 0,
        .dmask = packed_row.slot_mask_empty,
    }),
    seen_fp_cache: []value.Fp128 = &.{},
    seen_probes: u32 = 0,
    seen_hits: u32 = 0,
    seen_disabled: bool = false,
    leaf_buf: packed_row.WorkerLeafBuf = .empty,
    local_sym: WorkerLocalSym = .{},
    op_cache: packed_row.WorkerOpCache = .{},
    packed_shape_mismatch: bool = false,
    packed_mismatch_mask: u64 = 0,
    had_table_full: bool = false,
    had_high_deg: bool = false,
    hit_level_fail: bool = false,
    failed_inserted_fps: std.ArrayList(value.Fp128) = .empty,
    has_shallow: bool = false,
    local_atomic_ins: u32 = 0,
    local_leaf_ins: u32 = 0,
    shard_id: u6 = 0,
    had_leaf_index_full: bool = false,
    worker_count: u32 = 1,
    eval_fallbacks: u64 = 0,
    initialized: bool = false,
    cur_slots_buf: [packed_row.max_flat_slots]packed_row.LeafId = undefined,
    mat_cur_buf: [packed_row.max_vars]ValueId = undefined,
    mat_nxt_buf: [packed_row.max_vars]ValueId = undefined,

    pub const eval_view = SharedEval.eval_view;
    pub const eval_packed_compiled = SharedEval.eval_packed_compiled;
    pub const eval_compiled_pred = SharedEval.eval_compiled_pred;
    pub const eval_pred_unpacked_inc = SharedEval.eval_pred_unpacked_inc;
    pub const all_hold_compiled = SharedEval.all_hold_compiled;
    pub const expand_one_action = SharedEval.expand_one_action;
    pub const expand_actions = SharedEval.expand_actions;
    pub const permuted = SharedEval.permuted;
    pub const permuted_model_slow = SharedEval.permuted_model_slow;
    pub const permute = SharedEval.permute;
    pub const permute_push_children = SharedEval.permute_push_children;
    pub const permute_build = SharedEval.permute_build;
    pub const permute_build_fcn = SharedEval.permute_build_fcn;
    pub const try_perm_lazy = SharedEval.try_perm_lazy;
    pub const canonical = SharedEval.canonical;
    pub const canonical_order = SharedEval.canonical_order;
    pub const WorkerPorAttempt = enum(u8) { empty_or_c3_fail, committed, failed_parent };

    pub const WorkerInternCtx = struct {
        w: *GeneralWorker,
        leaves: *const packed_row.PackedLeafPool,
    };

    pub const seen_cache_len: usize = plan.GeneralThresholds.seen_cache_len;

    pub const PackedBatchItem = struct {
        key: PackedFpKey,
        cm: u64,
        dmask: packed_row.SlotMask,
        seen_cached: bool = false,
    };

    pub const PackedPredGroup = struct {
        preds: []const Pred,
        compiled: []const general_ir.CompiledPred,
        entries: []const u32,
        masks: []const packed_row.SlotMask = &.{},
    };

    pub const init_in_place = gb_worker_stage.init_in_place;
    pub const deinit = gb_worker_stage.deinit;
    pub const reset_temp_stage = gb_worker_stage.reset_temp_stage;
    pub const reserve_packed_level = gb_worker_stage.reserve_packed_level;
    pub const reset_level = gb_worker_stage.reset_level;
    pub const weight = gb_worker_stage.weight;
    pub const stage_resolved = gb_worker_stage.stage_resolved;
    pub const stage_put = gb_worker_stage.stage_put;
    pub const stage_source = gb_worker_stage.stage_source;
    pub const stage_copy_kids = gb_worker_stage.stage_copy_kids;
    pub const stage_try_direct = gb_worker_stage.stage_try_direct;
    pub const stage_value = gb_worker_stage.stage_value;
    pub const stage_value_nested = gb_worker_stage.stage_value_nested;
    pub const stage_push_one_fixed = gb_worker_stage.stage_push_one_fixed;
    pub const stage_push_fixed = gb_worker_stage.stage_push_fixed;
    pub const stage_value_slow = gb_worker_stage.stage_value_slow;
    pub const stage_push_one_dyn = gb_worker_stage.stage_push_one_dyn;
    pub const stage_push_children = gb_worker_stage.stage_push_children;
    pub const stage_copy_entry = gb_worker_stage.stage_copy_entry;
    pub const stage_set_flags = gb_worker_stage.stage_set_flags;
    pub const stage_row = gb_worker_stage.stage_row;
    pub const any_false_compiled = gb_worker_stage.any_false_compiled;
    pub const fingerprint_full = gb_worker_stage.fingerprint_full;
    pub const fingerprint_succ = gb_worker_stage.fingerprint_succ;
    pub const probe_frozen = gb_worker_stage.probe_frozen;
    pub const try_worker_por_component = gb_worker_succ.try_worker_por_component;
    pub const process_staged_succs = gb_worker_succ.process_staged_succs;
    pub const process_parent_por = gb_worker_succ.process_parent_por;
    pub const process_parent = gb_worker_succ.process_parent;
    pub const parent_has_staged = gb_worker_succ.parent_has_staged;
    pub const process_self_succ = gb_worker_succ.process_self_succ;
    pub const check_succ_constraints = gb_worker_succ.check_succ_constraints;
    pub const process_succ = gb_worker_succ.process_succ;
    pub const process_succ_atomic_fp = gb_worker_succ.process_succ_atomic_fp;
    pub const process_succ_level_set = gb_worker_succ.process_succ_level_set;
    pub const note_seen_succ = gb_worker_succ.note_seen_succ;
    pub const check_succ_preds = gb_worker_succ.check_succ_preds;
    pub const stage_pending_succ = gb_worker_succ.stage_pending_succ;
    pub const append_worker_sym_orbit = gb_worker_succ.append_worker_sym_orbit;
    pub const intern_leaf_worker_cb = gb_worker_succ.intern_leaf_worker_cb;
    pub const eval_compiled_pred_packed = gb_worker_packed.eval_compiled_pred_packed;
    pub const any_false_packed = gb_worker_packed.any_false_packed;
    pub const expand_actions_packed = gb_worker_packed.expand_actions_packed;
    pub const expand_action_packed_fallback = gb_worker_packed.expand_action_packed_fallback;
    pub const ensure_seen_fp_cache = gb_worker_packed.ensure_seen_fp_cache;
    pub const seen_cache_hit = gb_worker_packed.seen_cache_hit;
    pub const seen_cache_put = gb_worker_packed.seen_cache_put;
    pub const invalidate_seen_cache = gb_worker_packed.invalidate_seen_cache;
    pub const compute_packed_succ_key = gb_worker_packed.compute_packed_succ_key;
    pub const process_one_batch_succ = gb_worker_packed.process_one_batch_succ;
    pub const prefetch_fp_lanes = gb_worker_packed.prefetch_fp_lanes;
    pub const process_parent_packed_batch = gb_worker_packed.process_parent_packed_batch;
    pub const process_parent_packed = gb_worker_packed.process_parent_packed;
    pub const parent_has_old_edge = gb_worker_packed.parent_has_old_edge;
    pub const parent_has_staged_fp = gb_worker_packed.parent_has_staged_fp;
    pub const stage_packed_edge_only = gb_worker_packed.stage_packed_edge_only;
    pub const finish_atomic_succ_packed = gb_worker_packed.finish_atomic_succ_packed;
    pub const process_succ_packed_record_atomic =
        gb_worker_packed.process_succ_packed_record_atomic;
    pub const process_succ_packed_record = gb_worker_packed.process_succ_packed_record;
    pub const eval_packed_pred_pair_ok = gb_worker_packed_succ.eval_packed_pred_pair_ok;
    pub const check_constraints_packed = gb_worker_packed_succ.check_constraints_packed;
    pub const try_lookup_seen_before_constraints =
        gb_worker_packed_succ.try_lookup_seen_before_constraints;
    pub const check_fast_constraints = gb_worker_packed_succ.check_fast_constraints;
    pub const process_succ_packed = gb_worker_packed_succ.process_succ_packed;
    pub const check_succ_preds_packed = gb_worker_packed_succ.check_succ_preds_packed;
    pub const promote_ephem_leaf = gb_worker_packed_succ.promote_ephem_leaf;
    pub const stage_packed_succ = gb_worker_packed_succ.stage_packed_succ;
    pub const record_outdeg_local = gb_worker_packed_succ.record_outdeg_local;
};

comptime {
    std.debug.assert(@alignOf(GeneralWorker) == 64);
    std.debug.assert(@sizeOf(GeneralWorker) % 64 == 0);
}
