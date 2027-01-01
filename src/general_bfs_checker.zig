//! Serial BFS checker state; methods live in the `general_bfs_ck_*` siblings.
const build_options = @import("build_options");
const builtin = @import("builtin");
const ast = @import("ast.zig");
const is_wasm = builtin.target.cpu.arch == .wasm32;
const disk_store = @import("disk_store.zig");
const eval = @import("eval.zig");
const general_ir = @import("general_ir.zig");
const packed_row = @import("packed_row.zig");
const plan = @import("plan.zig");
const por = @import("por.zig");
const std = @import("std");
const types = @import("types.zig");
const value = @import("value.zig");
const fpset_mod = @import("general_bfs_fpset.zig");
const fast_fpset_mod = @import("general_bfs_fast_fpset.zig");
const frontier_mod = @import("general_bfs_frontier.zig");
const live_obs_mod = @import("live_dom_obs.zig");
const dispatch_mod = @import("general_bfs_dispatch.zig");
const ValueId = value.ValueId;
const ModelEnv = eval.ModelEnv;
const none = value.none;
const no_parent = fpset_mod.no_parent;
const FastFpSet128 = fast_fpset_mod.FastFpSet128;
const Frontier = frontier_mod.Frontier;
const PackedDispatchTable = dispatch_mod.PackedDispatchTable;
const LeafPredCache = dispatch_mod.LeafPredCache;

const gb_common = @import("general_bfs_common.zig");
const gb_dsym = @import("general_bfs_dsym.zig");
const general_bfs = @import("general_bfs.zig");
const gb_pool = @import("general_bfs_pool.zig");
const gb_psym = @import("general_bfs_psym.zig");
const gb_shared_eval = @import("general_bfs_shared_eval.zig");
const gb_sym_util = @import("general_bfs_sym_util.zig");
const FastConSlot = gb_common.FastConSlot;
const PermFrame = gb_common.PermFrame;
const parallel_frontier_min_default = gb_common.parallel_frontier_min_default;
const DirectSym = gb_dsym.DirectSym;
const FpSet128 = general_bfs.FpSet128;
const TemporalHooks = general_bfs.TemporalHooks;
const GeneralWorkerPool = gb_pool.GeneralWorkerPool;
const PackedSymPlan = gb_psym.PackedSymPlan;
const SharedEval = gb_shared_eval.SharedEval;
const Failure = gb_sym_util.Failure;
const FlatPerm = gb_sym_util.FlatPerm;
const PermMap = gb_sym_util.PermMap;

const gb_ck_init = @import("general_bfs_ck_init.zig");
const gb_ck_wasm = @import("general_bfs_ck_wasm.zig");
const gb_ck_store = @import("general_bfs_ck_store.zig");
const gb_ck_run = @import("general_bfs_ck_run.zig");
const gb_ck_ckpt_save = @import("general_bfs_ck_ckpt_save.zig");
const gb_ck_ckpt_load = @import("general_bfs_ck_ckpt_load.zig");
const gb_ck_relaxed = @import("general_bfs_ck_relaxed.zig");
const gb_ck_packed_init = @import("general_bfs_ck_packed_init.zig");
const gb_ck_packed_expand = @import("general_bfs_ck_packed_expand.zig");
const gb_ck_packed_batch = @import("general_bfs_ck_packed_batch.zig");
const gb_ck_packed_serial = @import("general_bfs_ck_packed_serial.zig");
const gb_ck_par_packed = @import("general_bfs_ck_par_packed.zig");
const gb_ck_par_commit = @import("general_bfs_ck_par_commit.zig");
const gb_ck_checks = @import("general_bfs_ck_checks.zig");
const gb_ck_expand = @import("general_bfs_ck_expand.zig");
const gb_ck_trace = @import("general_bfs_ck_trace.zig");

pub const Checker = struct {
    evidence: ?*@import("pipeline_live_enabled_opt.zig").Evidence = null,
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    opts: types.CheckOptions,
    n: u32,
    states: std.ArrayList(ValueId),
    parent: std.ArrayList(u32),
    level: std.ArrayList(u32),
    act: std.ArrayList(i32),
    /// Packed frontiers store a target tag here. Unpacked and disk traces use ordinals.
    step: std.ArrayList(u32),
    step_act: std.ArrayList(u16) = .empty,
    frontier: ?Frontier,
    packed_active: bool = false,
    packed_disabled: bool = false,
    allow_packed_record: bool = false,
    pure_state_constraints_only: bool = false,
    fast_constraints_only: bool = false,
    fast_con_slots: []FastConSlot = &.{},
    fast_con_mask: packed_row.SlotMask = packed_row.slot_mask_empty,
    seed_rows: ?[]const ValueId = null,
    max_distinct_cap: u64 = 0,
    hit_distinct_cap: bool = false,
    cancelled: bool = false,
    need_restart_unpacked: bool = false,
    packed_var_max_depth: [packed_row.max_vars]u8 = @splat(packed_row.max_shape_depth),
    packed_mismatch_mask: u64 = 0,
    packed_restarts: u8 = 0,
    packed_schema: packed_row.PackedSchema = .empty,
    packed_leaves: packed_row.PackedLeafPool = .empty,
    pending_leaves: packed_row.WorkerLeafBuf = .empty,
    packed_all: packed_row.PackedRowStore = .empty,
    record_curr_accs: std.ArrayList(value.Fp128) = .empty,
    record_next_accs: std.ArrayList(value.Fp128) = .empty,
    record_accs_first: u32 = 0,
    packed_rows: std.ArrayList(packed_row.LeafId) = .empty,
    packed_op_cache: packed_row.WorkerOpCache = .{},
    leaf_range_cache: packed_row.LeafRangeCache = .empty,
    packed_type_cache: packed_row.LeafRangeCache = .empty,
    packed_dispatch: PackedDispatchTable = .{},
    packed_code: general_ir.PackedCode = .empty,
    shared_imp_memo: general_ir.SharedImpMemo = .{},
    packed_sym: PackedSymPlan = .{},
    leaf_pred_cache: LeafPredCache = .{},
    leaf_range_synced: u32 = 0,
    inits: std.ArrayList(u32),
    fps: FpSet128,
    state_accs: std.ArrayList(value.Fp128) = .empty,
    view_keys: std.ArrayList(ValueId) = .empty,
    canon_keys: std.ArrayList(ValueId) = .empty,
    generated: u64,
    init_generated: u64,
    init_distinct: u64,
    depth: u32,
    head: u32,
    outdeg: std.ArrayList(u32),
    outdeg_count: u32,
    outdeg_sum: u64,
    expand_row: std.ArrayList(ValueId),
    record: bool,
    edge_deg: std.ArrayList(u32),
    edge_to: std.ArrayList(u32),
    edge_act: std.ArrayList(i32),
    last_edge_from: u32 = no_parent,
    last_edge_start: usize = 0,
    edge_raw_rows: std.ArrayList(ValueId) = .empty,
    bsgs: ?@import("general_bfs_sym_bsgs.zig").BsgsGroup = null,
    perms: std.ArrayList(PermMap),
    flat_perms: std.ArrayList(FlatPerm) = .empty,
    state_perm: std.ArrayList(u32) = .empty,
    direct_sym: DirectSym = .{},
    history: @import("general_bfs_history_summary.zig").Summary = .{},
    rows: std.ArrayList(ValueId),
    acts: std.ArrayList(u32),
    perm_memo: value.EpochMap(u64, ValueId) = .empty,
    perm_work: std.ArrayList(PermFrame) = .empty,
    perm_keys: std.ArrayList(ValueId) = .empty,
    perm_values: std.ArrayList(ValueId) = .empty,
    perm_order: std.ArrayList(u32) = .empty,
    perm_best: std.ArrayList(ValueId) = .empty,
    perm_candidate: std.ArrayList(ValueId) = .empty,
    possible_hits: std.ArrayList(u64) = .empty,
    hooks: ?TemporalHooks = null,
    hook_lvl_start: u32 = 0,
    hook_lvl_edge_start: usize = 0,
    skip_step_hooks: bool = false,
    fail_sid_passed_step: bool = false,
    fail_sid_passed_edges: u32 = 0,
    next_live_check: u64 = plan.GeneralThresholds.next_live_check,
    next_live_gen: u64 = plan.GeneralThresholds.next_live_gen,
    cached_level: u32 = 0,
    cached_level_end: u32 = 0,
    last_live_ms: i64 = 0,
    live_interval_ms: i64 = plan.GeneralThresholds.live_interval_ms,
    vm: general_ir.VmExec = .{},
    eval_fallbacks: u64 = 0,
    worker_pool: ?*GeneralWorkerPool = null,
    parallel_disabled: bool = false,
    parallel_min_frontier: u32 = parallel_frontier_min_default,
    narrow_streak: u32 = 0,
    por_plan: por.PorPlan = .empty,
    por_ample_commits: u64 = 0,
    por_ords: std.ArrayList(u32) = .empty,
    por_keys: std.ArrayList(StateKey) = .empty,
    disk_writer: ?disk_store.DiskLevelWriter = null,
    disk_reader: ?disk_store.DiskLevelReader = null,
    disk_batch_first: u32 = 0,
    disk_batch_end: u32 = 0,
    disk_written_lvl: u32 = 0,
    disk_reading_lvl: u32 = 0,
    last_ckpt_ms: i64 = 0,

    /// Full model content identity (`content_signature`), set only when checkpointing or
    /// recovering. Part of `model_signature`; never depends on the worker count.
    content_sig: u64 = 0,
    total_distinct: u32 = 0,
    disk_fp: ?disk_store.DiskFpStore = null,
    disk_fp_id: ?disk_store.DiskFpIdStore = null,
    use_disk_fp_id: bool = false,
    disk_rows: ?*disk_store.DiskRowStore = null,
    fp_budget: ?disk_store.FpBudget = null,
    fp_spill_limit: u32 = 0,
    disk_fp_dir: ?[]const u8 = null,
    trace_log: ?disk_store.DiskTraceLog = null,
    dedup_queries: std.ArrayList(disk_store.BatchQuery) = .empty,
    dedup_refs: std.ArrayList(DedupRef) = .empty,
    dedup_hits: std.ArrayList(bool) = .empty,
    spill_buf: std.ArrayList(value.Fp128) = .empty,
    spill_id_buf: std.ArrayList(disk_store.FpIdPair) = .empty,
    exact_id_buf: std.ArrayList(u32) = .empty,
    recent_fps: []value.Fp128 = &.{},
    fast_fps: FastFpSet128 = .{},
    fast_fps_active: bool = false,
    fast_fps_blocked: bool = false,
    packed_cur_buf: [packed_row.max_flat_slots]packed_row.LeafId = @splat(0),
    fast_cands: [64]FastPackedCand = undefined,
    dense_cands: [32]DenseCand = undefined,
    batch_sids: [16]u32 = @splat(0),
    batch_accs: [16]value.Fp128 = @splat(value.Fp128.zero),
    batch_succ_end: [16]u32 = @splat(0),
    batch_fresh: [16]u32 = @splat(0),
    batch_stutters: [16]u32 = @splat(0),
    packed_inv_read_mask: u64 = std.math.maxInt(u64),
    dense_active: bool = false,
    dense_bits: []u64 = &.{},
    dense_flat_table: []u32 = &.{},
    dense_slot_radix: [64]u16 = @splat(0),
    dense_slot_weight: [64]u32 = @splat(0),
    dense_slot_rc: [64]u16 = @splat(general_ir.invalid_u16),
    dense_rc_elems: [packed_row.max_range_caches][]ValueId = @splat(&.{}),
    dense_ord_rows: [packed_row.max_range_caches]std.ArrayList(u16) = @splat(.empty),
    /// Successors of the state being expanded that went through an `EmitFn` (streamed
    /// `\E s \in SUBSET S`) instead of `rows` / `acts`.
    stream_emitted: u64 = 0,
    /// Some action streams subsets: the packed batch path defers to single-state expansion.
    has_streaming_subset: bool = false,
    has_action_preserves: bool = false,
    /// Optional live domain observer armed only after native static lowering returned `needs_obs`.
    live_obs: ?*live_obs_mod.LiveObs = null,
    /// True once `live_obs` handed off the search to `aot_handoff` (promoted or declined).
    promoted_to_jit: bool = false,
    /// Bounded 500 MiB memory accountant shared across seen/frontier/trace/worker_memo.
    mem: plan.MemAccountant = plan.MemAccountant.init(plan.default_mem_cap_bytes),
    action_preserves_inv: [64]u64 = @splat(0),

    pub const DedupRef = struct { worker_id: u16, succ_idx: u32 };
    pub const recent_fp_len: usize = plan.GeneralThresholds.recent_fp_len;
    pub const recent_fp_mask: usize = recent_fp_len - 1;
    pub const recent_fp_min_states: u32 = plan.GeneralThresholds.recent_fp_min_states;
    pub const fast_fp_min_states: u32 = plan.GeneralThresholds.fast_fp_min_states;
    pub const dense_max_states: u64 = plan.GeneralThresholds.dense_max_states;
    pub const dense_min_states: u64 = plan.GeneralThresholds.dense_min_states;

    pub const PackedChanges = struct {
        cm: u64,
        dmask: packed_row.SlotMask,

        pub const all: PackedChanges = .{
            .cm = std.math.maxInt(u64),
            .dmask = packed_row.slot_mask_all,
        };
    };

    pub const FastPackedCand = struct {
        k: usize,
        fp: value.Fp128,
        acc: value.Fp128,
        changed_mask: u64,
        parent_idx: u8 = 0,
    };

    pub const DenseCand = struct {
        k: usize,
        idx: u32,
    };

    pub const ckpt_format_version: u32 = 2;
    pub const ckpt_flag_frontier: u8 = 0x01;
    pub const ckpt_flag_disk_fp: u8 = 0x02;
    pub const ckpt_flag_trace_log: u8 = 0x04;

    pub const CkptHeader = struct {
        version: u32,
        sig: u64,
        n_vars: u32,
        flags: u8,
        generated: u64,
        init_generated: u64,
        init_distinct: u64,
        depth: u32,
        head: u32,
        total: u32,
        outdeg_count: u32,
        outdeg_sum: u64,
        fl: u32,
        ff: u32,
        fe: u32,
    };

    pub const disk_batch_max: u32 = plan.GeneralThresholds.disk_batch_max;
    pub const disk_parallel_batch_max: u32 = plan.GeneralThresholds.disk_parallel_batch_max;
    pub const disk_parallel_batch_tight: u32 = plan.GeneralThresholds.disk_parallel_batch_tight;
    pub const disk_batch_arena_cap: usize = plan.GeneralThresholds.disk_batch_arena_cap;

    pub const InitFpCfg = struct {
        budget: ?disk_store.FpBudget = null,
        spill_limit: u32 = 0,
        init_cap: u64 = 1 << 12,
        fp_dir: ?[]const u8 = null,
        trace_log: ?disk_store.DiskTraceLog = null,
        use_fp_id: bool = false,
        disk_rows: ?*disk_store.DiskRowStore = null,
    };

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

    pub const SymSetNode = struct {
        node: ast.NodeId,
        env: u32,
    };

    pub const StateKey = struct {
        fp: value.Fp128,
        acc: value.Fp128 = .zero,
        best_perm: u32 = 0,
        trace_level: u32 = 0,
        view_val: ValueId = none,
        canon_row: []const ValueId = &.{},
    };

    pub const StateStoreError = value.Error || disk_store.StoreError;

    // ---------------------------------------------------------------- the search

    pub const max_packed_restarts: u8 = plan.GeneralThresholds.max_packed_restarts;

    pub const ViewHead = struct { nid: ast.NodeId, env_id: u32, var_idx: ?u6 = null };

    pub const PackedExpandResult = union(enum) {
        ok,
        failure: Failure,
        fallback_unpacked,
    };

    pub const MasterInternCtx = struct {
        ck: *Checker,
    };

    /// `stream_fail`: a streamed successor failed a check (already reported in full);
    /// `defer_single`: the batch path met a streaming action and leaves the state to
    /// single-state expansion.
    pub const MasterExpRes = union(enum) {
        ok,
        shape_mismatch,
        eval_err: Failure,
        stream_fail: Failure,
        defer_single,
    };
    /// Remaining batched successors and fresh states already counted by streaming.
    pub const SuccRange = struct { first: usize = 0, fresh: u32 = 0 };
    pub const BatchStepOut = struct { n_states: usize, keep_going: bool };
    pub const PorC3Result = union(enum) { pass, fail_c3, failure: Failure };

    /// One generated successor `t` (by action `ai`) of state `sid` (`s`, at level `lvl`).
    pub const Succ = struct {
        sid: u32,
        lvl: u32,
        s: []const ValueId,
        t: []const ValueId,
        ai: i32,
    };

    pub const TraceStep = struct {
        sid: u32,
        target_or_ordinal: u32,
        step_act: u16,
    };

    pub const init_fp_cfg = if (is_wasm) gb_ck_wasm.init_fp_cfg else gb_ck_init.init_fp_cfg;
    pub const create = gb_ck_init.create;
    pub const init = gb_ck_init.init;
    pub const init_in_place = if (is_wasm) gb_ck_wasm.init_in_place else gb_ck_init.init_in_place;
    pub const deinit = if (is_wasm) gb_ck_wasm.deinit else gb_ck_init.deinit;
    pub const metadata_valid = gb_ck_init.metadata_valid;
    pub const count = gb_ck_init.count;
    pub const has_spilled_fps = if (is_wasm)
        gb_ck_wasm.has_spilled_fps
    else
        gb_ck_init.has_spilled_fps;
    pub const spill_hot_fps = if (is_wasm) gb_ck_wasm.spill_hot_fps else gb_ck_init.spill_hot_fps;
    pub const put_fp = if (is_wasm) gb_ck_wasm.put_fp else gb_ck_init.put_fp;
    pub const append_trace_rec = if (is_wasm)
        gb_ck_wasm.append_trace_rec
    else
        gb_ck_init.append_trace_rec;
    pub const get_trace_rec = if (is_wasm) gb_ck_wasm.get_trace_rec else gb_ck_init.get_trace_rec;
    pub const row = gb_ck_init.row;
    pub const load_row = if (is_wasm) gb_ck_wasm.load_row else gb_ck_init.load_row;
    pub const sync_stats = gb_ck_init.sync_stats;
    pub const perm_key = gb_ck_init.perm_key;
    pub const compose_perm = gb_ck_init.compose_perm;
    pub const load_perm = gb_ck_init.load_perm;
    pub const add_unique_perm = gb_ck_init.add_unique_perm;
    pub const has_symmetry = gb_ck_init.has_symmetry;
    pub const push_sym_nodes_rev = gb_ck_init.push_sym_nodes_rev;
    pub const extract_direct_perm_sets = gb_ck_init.extract_direct_perm_sets;
    pub const try_load_direct_sym_ast = gb_ck_init.try_load_direct_sym_ast;
    pub const try_init_direct_from_gens = gb_ck_store.try_init_direct_from_gens;
    pub const build_direct_from_orbits = gb_ck_store.build_direct_from_orbits;
    pub const load_symmetry = gb_ck_store.load_symmetry;
    pub const build_flat_perms = gb_ck_store.build_flat_perms;
    pub const weight = gb_ck_store.weight;
    pub const exact_keys_active = gb_ck_store.exact_keys_active;
    pub const can_delta_fp = gb_ck_store.can_delta_fp;
    pub const state_acc = gb_ck_store.state_acc;
    pub const fingerprint_full = gb_ck_store.fingerprint_full;
    pub const fingerprint_succ = gb_ck_store.fingerprint_succ;
    pub const rows_equal = gb_ck_store.rows_equal;
    pub const key_matches_stored = gb_ck_store.key_matches_stored;
    pub const find_existing_exact = gb_ck_store.find_existing_exact;
    pub const fingerprint_value = gb_ck_store.fingerprint_value;
    pub const first_false_compiled = gb_ck_store.first_false_compiled;
    pub const first_false = gb_ck_store.first_false;
    pub const store_exact_key = gb_ck_store.store_exact_key;
    pub const store_state = gb_ck_store.store_state;
    pub const store_permanent_row = gb_ck_store.store_permanent_row;
    pub const run = gb_ck_store.run;
    pub const compute_demoted_depths = gb_ck_store.compute_demoted_depths;
    pub const reset_for_retry = gb_ck_store.reset_for_retry;
    pub const effective_deadlock_check = gb_ck_store.effective_deadlock_check;
    pub const is_cancelled = gb_ck_store.is_cancelled;
    pub const should_stop_search = gb_ck_store.should_stop_search;
    pub const run_initial_phase = gb_ck_store.run_initial_phase;
    pub const checkpoint_blocked_for_graph = gb_ck_store.checkpoint_blocked_for_graph;
    pub const validate_checkpoint_config = gb_ck_store.validate_checkpoint_config;
    pub const run_once = gb_ck_run.run_once;
    pub const active_jit_tried = gb_ck_run.active_jit_tried;
    pub const fold_worker_interp_steps = if (!build_options.enable_threads)
        gb_ck_wasm.fold_worker_interp_steps
    else
        gb_ck_run.fold_worker_interp_steps;
    pub const maybe_compile_jit = gb_ck_run.maybe_compile_jit;
    pub const maybe_handoff_live_obs = gb_ck_run.maybe_handoff_live_obs;
    pub const advance_packed_level_if_done = gb_ck_run.advance_packed_level_if_done;
    pub const step_serial_state = gb_ck_run.step_serial_state;
    pub const post_expand_step = gb_ck_run.post_expand_step;
    pub const disk_frontier_active = gb_ck_run.disk_frontier_active;
    pub const now_ms = gb_ck_run.now_ms;
    pub const store_failure = gb_ck_run.store_failure;
    pub const prepare_disk_state = gb_ck_run.prepare_disk_state;
    pub const disk_flush_next = gb_ck_run.disk_flush_next;
    pub const disk_advance = gb_ck_run.disk_advance;
    pub const disk_batch_cap = gb_ck_run.disk_batch_cap;
    pub const current_batch_end = gb_ck_run.current_batch_end;
    pub const disk_refill_batch = gb_ck_run.disk_refill_batch;
    pub const index_frontier_arena = gb_ck_run.index_frontier_arena;
    pub const model_signature = if (is_wasm)
        gb_ck_wasm.model_signature
    else
        gb_ck_ckpt_save.model_signature;
    pub const maybe_save_checkpoint = if (is_wasm)
        gb_ck_wasm.maybe_save_checkpoint
    else
        gb_ck_ckpt_save.maybe_save_checkpoint;
    pub const reset_partial_ckpt = if (is_wasm)
        gb_ck_wasm.reset_partial_ckpt
    else
        gb_ck_ckpt_load.reset_partial_ckpt;
    pub const load_checkpoint = if (is_wasm)
        gb_ck_wasm.load_checkpoint
    else
        gb_ck_ckpt_load.load_checkpoint;
    pub const read_ckpt_header = gb_ck_ckpt_load.read_ckpt_header;
    pub const validate_ckpt_header = gb_ck_ckpt_load.validate_ckpt_header;
    pub const decode_ckpt_all = gb_ck_ckpt_load.decode_ckpt_all;
    pub const decode_ckpt_disk_fp = gb_ck_ckpt_load.decode_ckpt_disk_fp;
    pub const decode_ckpt_meta = gb_ck_ckpt_load.decode_ckpt_meta;
    pub const decode_ckpt_perm_outdeg = gb_ck_ckpt_load.decode_ckpt_perm_outdeg;
    pub const decode_ckpt_ram_trace = gb_ck_ckpt_load.decode_ckpt_ram_trace;
    pub const decode_ckpt_frontier_trace = gb_ck_ckpt_load.decode_ckpt_frontier_trace;
    pub const decode_ckpt_full_trace = gb_ck_ckpt_load.decode_ckpt_full_trace;
    pub const decode_ckpt_fps = gb_ck_ckpt_load.decode_ckpt_fps;
    pub const decode_ckpt_states = gb_ck_ckpt_load.decode_ckpt_states;
    pub const current_level_end = gb_ck_ckpt_load.current_level_end;
    pub const can_parallel_base = gb_ck_ckpt_load.can_parallel_base;
    pub const setup_unpacked_pool = if (!build_options.enable_threads)
        gb_ck_wasm.setup_unpacked_pool
    else
        gb_ck_ckpt_load.setup_unpacked_pool;
    pub const parallel_work_ready = gb_ck_ckpt_load.parallel_work_ready;
    pub const can_parallel_level = gb_ck_ckpt_load.can_parallel_level;
    pub const can_relaxed_level = gb_ck_ckpt_load.can_relaxed_level;
    pub const run_relaxed_bfs = if (!build_options.enable_threads)
        gb_ck_wasm.run_relaxed_bfs
    else
        gb_ck_relaxed.run_relaxed_bfs;
    pub const read_packed_row = gb_ck_ckpt_load.read_packed_row;
    pub const advance_record_accs = gb_ck_ckpt_load.advance_record_accs;
    pub const peel_view_node = gb_ck_packed_init.peel_view_node;
    pub const resolve_view_var_mask = gb_ck_packed_init.resolve_view_var_mask;
    pub const can_init_packed = gb_ck_packed_init.can_init_packed;
    pub const try_init_packed = gb_ck_packed_init.try_init_packed;
    pub const compute_packed_inv_read_mask = gb_ck_packed_init.compute_packed_inv_read_mask;
    pub const find_var_dense_rc = gb_ck_packed_init.find_var_dense_rc;
    pub const sync_dense_ords = gb_ck_packed_init.sync_dense_ords;
    pub const rebuild_dense_flat_table = gb_ck_packed_init.rebuild_dense_flat_table;
    pub const encode_dense_state = gb_ck_packed_init.encode_dense_state;
    pub const init_dense_rc_elems = gb_ck_packed_init.init_dense_rc_elems;
    pub const clear_dense_plan = gb_ck_packed_init.clear_dense_plan;
    pub const try_init_dense_bitmap = gb_ck_packed_init.try_init_dense_bitmap;
    pub const activate_dense_bitmap = gb_ck_packed_init.activate_dense_bitmap;
    pub const compute_pure_state_constraints_only =
        gb_ck_packed_init.compute_pure_state_constraints_only;
    pub const init_packed_sym_plan = gb_ck_packed_init.init_packed_sym_plan;
    pub const pack_init_rows = gb_ck_packed_init.pack_init_rows;
    pub const init_packed_tables = gb_ck_packed_expand.init_packed_tables;
    pub const build_fast_con_slots = gb_ck_packed_expand.build_fast_con_slots;
    pub const rehash_inits_packed = gb_ck_packed_expand.rehash_inits_packed;
    pub const make_pred_pctx = gb_ck_packed_expand.make_pred_pctx;
    pub const sync_leaf_range_cache = gb_ck_packed_expand.sync_leaf_range_cache;
    pub const intern_leaf_master_cb = gb_ck_packed_expand.intern_leaf_master_cb;
    pub const maybe_reset_packed_scratch = gb_ck_packed_expand.maybe_reset_packed_scratch;
    pub const expand_packed = gb_ck_packed_expand.expand_packed;
    pub const can_fast_stutter = gb_ck_packed_expand.can_fast_stutter;
    pub const finish_packed_eval_err = gb_ck_packed_expand.finish_packed_eval_err;
    pub const expand_actions_packed_master = gb_ck_packed_expand.expand_actions_packed_master;
    pub const expand_actions_packed_master_dispatch =
        gb_ck_packed_expand.expand_actions_packed_master_dispatch;
    pub const expand_action_packed_master_fb = gb_ck_packed_expand.expand_action_packed_master_fb;
    pub const pack_fb_rows = gb_ck_packed_expand.pack_fb_rows;
    pub const ensure_recent_fps = gb_ck_packed_expand.ensure_recent_fps;
    pub const recent_fp_hit = gb_ck_packed_expand.recent_fp_hit;
    pub const recent_fp_insert = gb_ck_packed_expand.recent_fp_insert;
    pub const can_use_fast_fps = gb_ck_packed_expand.can_use_fast_fps;
    pub const ensure_fast_fps = gb_ck_packed_expand.ensure_fast_fps;
    pub const ensure_fast_fps_mode = gb_ck_packed_expand.ensure_fast_fps_mode;
    pub const migrate_fast_fps_to_fps = gb_ck_packed_expand.migrate_fast_fps_to_fps;
    pub const sync_packed_batch_leaves = gb_ck_packed_expand.sync_packed_batch_leaves;
    pub const collect_fast_packed_cands = gb_ck_packed_expand.collect_fast_packed_cands;
    pub const prefetch_fp_table = gb_ck_packed_expand.prefetch_fp_table;
    pub const put_fast_or_fps = gb_ck_packed_expand.put_fast_or_fps;
    pub const prefetch_fp_lanes = gb_ck_packed_expand.prefetch_fp_lanes;
    pub const commit_serial_packed_fast = gb_ck_packed_batch.commit_serial_packed_fast;
    pub const can_fast_serial_batch = gb_ck_packed_batch.can_fast_serial_batch;
    pub const collect_batch_packed_cands = gb_ck_packed_batch.collect_batch_packed_cands;
    pub const check_batch_cand_preds = gb_ck_packed_batch.check_batch_cand_preds;
    pub const commit_batch_packed = gb_ck_packed_batch.commit_batch_packed;
    pub const init_batch_pctx = gb_ck_packed_batch.init_batch_pctx;
    pub const expand_one_in_batch = gb_ck_packed_batch.expand_one_in_batch;
    pub const record_batch_slot = gb_ck_packed_batch.record_batch_slot;
    pub const expand_batch_packed_loop = gb_ck_packed_batch.expand_batch_packed_loop;
    pub const handle_batch_step_res = gb_ck_packed_batch.handle_batch_step_res;
    pub const step_serial_packed_batch = gb_ck_packed_batch.step_serial_packed_batch;
    pub const changes_for_pred = gb_ck_packed_batch.changes_for_pred;
    pub const changed_masks_fast = gb_ck_packed_batch.changed_masks_fast;
    pub const collect_dense_cands = gb_ck_packed_batch.collect_dense_cands;
    pub const check_dense_cand_preds = gb_ck_packed_batch.check_dense_cand_preds;
    pub const commit_serial_packed_dense = gb_ck_packed_batch.commit_serial_packed_dense;
    pub const commit_serial_packed_succs = gb_ck_packed_serial.commit_serial_packed_succs;
    pub const check_serial_packed_constraints = gb_ck_packed_serial.check_serial_packed_constraints;
    pub const store_serial_packed_state = gb_ck_packed_serial.store_serial_packed_state;
    pub const serial_packed_fp = gb_ck_packed_serial.serial_packed_fp;
    pub const sync_packed_one_leaves = gb_ck_packed_serial.sync_packed_one_leaves;
    pub const process_serial_packed_one = gb_ck_packed_serial.process_serial_packed_one;
    pub const check_serial_packed_implied = gb_ck_packed_serial.check_serial_packed_implied;
    pub const check_serial_packed_preds = gb_ck_packed_serial.check_serial_packed_preds;
    pub const eval_pred_packed_master = gb_ck_packed_serial.eval_pred_packed_master;
    pub const all_hold_packed_master = gb_ck_packed_serial.all_hold_packed_master;
    pub const first_false_packed_master = gb_ck_packed_serial.first_false_packed_master;
    pub const materialize_extra_row = gb_ck_packed_serial.materialize_extra_row;
    pub const packed_eval_err = gb_ck_packed_serial.packed_eval_err;
    pub const packed_inv_err = gb_ck_packed_serial.packed_inv_err;
    pub const packed_violation = gb_ck_packed_serial.packed_violation;
    pub const can_use_atomic_record = gb_ck_packed_serial.can_use_atomic_record;
    pub const setup_pool_batch = gb_ck_packed_serial.setup_pool_batch;
    pub const prepare_parallel_packed_pool = gb_ck_par_packed.prepare_parallel_packed_pool;
    pub const run_parallel_level_packed = if (!build_options.enable_threads)
        gb_ck_wasm.run_parallel_level_packed
    else
        gb_ck_par_packed.run_parallel_level_packed;
    pub const mark_used_worker_leaves = gb_ck_par_packed.mark_used_worker_leaves;
    pub const merge_worker_leaves = gb_ck_par_packed.merge_worker_leaves;
    pub const commit_parallel_packed_level = gb_ck_par_packed.commit_parallel_packed_level;
    pub const prefetch_packed_slot = gb_ck_par_packed.prefetch_packed_slot;
    pub const commit_one_packed_succ = gb_ck_par_packed.commit_one_packed_succ;
    pub const can_parallel_commit_packed = gb_ck_par_packed.can_parallel_commit_packed;
    pub const can_parallel_commit_packed_record =
        gb_ck_par_packed.can_parallel_commit_packed_record;
    pub const scatter_packed_record_states = gb_ck_par_packed.scatter_packed_record_states;
    pub const dispatch_and_sum_commit_chunks = gb_ck_par_packed.dispatch_and_sum_commit_chunks;
    pub const commit_chunks_packed_record_parallel =
        gb_ck_par_packed.commit_chunks_packed_record_parallel;
    pub const merge_worker_outdegrees = gb_ck_par_packed.merge_worker_outdegrees;
    pub const commit_chunks_packed_parallel = gb_ck_par_packed.commit_chunks_packed_parallel;
    pub const commit_chunks_packed = gb_ck_par_packed.commit_chunks_packed;
    pub const remap_packed_row = gb_ck_par_packed.remap_packed_row;
    pub const append_edge_fast = gb_ck_par_packed.append_edge_fast;
    pub const commit_one_packed_succ_record = gb_ck_par_commit.commit_one_packed_succ_record;
    pub const commit_chunks_packed_record = gb_ck_par_commit.commit_chunks_packed_record;
    pub const run_parallel_level = if (!build_options.enable_threads)
        gb_ck_wasm.run_parallel_level
    else
        gb_ck_par_commit.run_parallel_level;
    pub const dedup_parallel_batch_on_disk = gb_ck_par_commit.dedup_parallel_batch_on_disk;
    pub const commit_parallel_level = gb_ck_par_commit.commit_parallel_level;
    pub const commit_parallel_chunks_phase = gb_ck_par_commit.commit_parallel_chunks_phase;
    pub const advance_or_flush_frontier = gb_ck_par_commit.advance_or_flush_frontier;
    pub const finish_parallel_batch_end = gb_ck_par_commit.finish_parallel_batch_end;
    pub const bulk_merge_worker_arenas = gb_ck_par_commit.bulk_merge_worker_arenas;
    pub const rebase_merged_entries = gb_ck_par_commit.rebase_merged_entries;
    pub const commit_chunks = gb_ck_par_commit.commit_chunks;
    pub const prefetch_commit_succ = gb_ck_par_commit.prefetch_commit_succ;
    pub const reserve_chunk_storage = gb_ck_par_commit.reserve_chunk_storage;
    pub const commit_one_succ = gb_ck_par_commit.commit_one_succ;
    pub const find_existing_exact_worker = gb_ck_checks.find_existing_exact_worker;
    pub const store_state_from_worker = gb_ck_checks.store_state_from_worker;
    pub const store_exact_key_from_worker = gb_ck_checks.store_exact_key_from_worker;
    pub const store_permanent_row_from_worker = gb_ck_checks.store_permanent_row_from_worker;
    pub const append_edge_meta = gb_ck_checks.append_edge_meta;
    pub const add_edge_from_worker = gb_ck_checks.add_edge_from_worker;
    pub const maybe_periodic_live = gb_ck_checks.maybe_periodic_live;
    pub const maybe_level_commit_hook = gb_ck_checks.maybe_level_commit_hook;
    pub const finish_ok = gb_ck_checks.finish_ok;
    pub const publish_possible = gb_ck_checks.publish_possible;
    pub const check_postconditions = gb_ck_checks.check_postconditions;
    pub const check_possible = gb_ck_checks.check_possible;
    pub const assumptions = gb_ck_checks.assumptions;
    pub const spec_eval_failure = gb_ck_checks.spec_eval_failure;
    pub const eval_failure = gb_ck_checks.eval_failure;
    pub const invariant_failure = gb_ck_checks.invariant_failure;
    pub const initial = gb_ck_checks.initial;
    pub const initial_one = gb_ck_checks.initial_one;
    pub const initial_checks = gb_ck_checks.initial_checks;
    pub const temporal_hit_failure = gb_ck_expand.temporal_hit_failure;
    pub const violation = gb_ck_expand.violation;
    pub const prepare_expand_cur = gb_ck_expand.prepare_expand_cur;
    pub const commit_unpacked_succs = gb_ck_expand.commit_unpacked_succs;
    pub const expand = gb_ck_expand.expand;
    pub const check_por_c3 = if (is_wasm) gb_ck_wasm.check_por_c3 else gb_ck_expand.check_por_c3;
    pub const commit_por_ample = if (is_wasm)
        gb_ck_wasm.commit_por_ample
    else
        gb_ck_expand.commit_por_ample;
    pub const expand_por = if (is_wasm) gb_ck_wasm.expand_por else gb_ck_expand.expand_por;
    pub const successor_constraints = gb_ck_expand.successor_constraints;
    pub const successor = gb_ck_expand.successor;
    pub const successor_checks = gb_ck_expand.successor_checks;
    pub const check_step_hooks = gb_ck_expand.check_step_hooks;
    pub const violation_at = gb_ck_expand.violation_at;
    pub const add_edge = gb_ck_expand.add_edge;
    pub const record_outdegree = gb_ck_expand.record_outdegree;
    pub const outdegree = gb_ck_expand.outdegree;
    pub const result = gb_ck_expand.result;
    pub const collect_perf_stats = gb_ck_trace.collect_perf_stats;
    pub const collect_prefix = gb_ck_trace.collect_prefix;
    pub const trace_text = gb_ck_trace.trace_text;
    pub const trace_packed_recorded = gb_ck_trace.trace_packed_recorded;
    pub const verify_retained_por_trace = if (is_wasm)
        gb_ck_wasm.verify_retained_por_trace
    else
        gb_ck_trace.verify_retained_por_trace;
    pub const trace_replay = gb_ck_trace.trace_replay;
    pub const emit_replayed_trace = gb_ck_trace.emit_replayed_trace;
    pub const expand_replay_action = gb_ck_trace.expand_replay_action;
    pub const packed_trace_tag = gb_ck_trace.packed_trace_tag;
    pub const pack_replay_row = gb_ck_trace.pack_replay_row;
    pub const trace_replay_steps = gb_ck_trace.trace_replay_steps;
    pub const trace_state = gb_ck_trace.trace_state;
    pub const emit_trace_var_line = gb_ck_trace.emit_trace_var_line;
    pub const trace_diff_vars = gb_ck_trace.trace_diff_vars;
    pub const location_text = gb_ck_trace.location_text;
    pub const format_trace_value = gb_ck_trace.format_trace_value;
    pub const alias_text = gb_ck_trace.alias_text;
    pub const fill_offsets = gb_ck_trace.fill_offsets;
    pub const build_graph = gb_ck_trace.build_graph;
    pub const emit_graph = gb_ck_trace.emit_graph;
    pub const graph_slice = gb_ck_trace.graph_slice;
    pub const release_search_scratch = if (is_wasm)
        gb_ck_wasm.release_search_scratch
    else
        gb_ck_trace.release_search_scratch;
    pub const take_packed_graph = gb_ck_trace.take_packed_graph;
    pub const take_disk_row_graph = if (is_wasm)
        gb_ck_wasm.take_disk_row_graph
    else
        gb_ck_trace.take_disk_row_graph;
    pub const materialize_disk_rows_into = if (is_wasm)
        gb_ck_wasm.materialize_disk_rows_into
    else
        gb_ck_trace.materialize_disk_rows_into;
    pub const take_graph = gb_ck_trace.take_graph;
};

comptime {
    if (builtin.is_test) _ = gb_ck_wasm;
}
