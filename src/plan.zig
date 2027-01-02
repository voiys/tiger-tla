//! Unlayered L0 execution planning, consolidated thresholds, and bounded memory accounting.
//! Imports only `builtin` and `std` so every layer can import it with zero DAG cycles.
//! Zero recursion, pure deterministic planning, and atomic 500 MiB RSS accounting.

const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;

/// Default memory cap: 500 MiB (524,288,000 B; decimal 500 MB is 500,000,000 B).
/// Matches `tools/perf_gate/scale_report.zig:12` (`jail_max_rss_kb = 500 * 1024`).
pub const default_mem_cap_bytes: u64 = 500 * 1024 * 1024;
pub const soft_pressure_pct: u8 = 75;
pub const hard_pressure_pct: u8 = 90;
pub const is_wasm_or_freestanding: bool =
    builtin.target.cpu.arch == .wasm32 or builtin.target.os.tag == .freestanding;

// ========================================================================= A. Thresholds
pub const AotThresholds = struct {
    pub const workers_max: u32 = 256;
    pub const max_fresh: u32 = 4096;
    pub const seg_cap: u32 = 32768;
    pub const worker_stack_size: usize = 2 * 1024 * 1024;
    pub const grow_quad_max_bytes: u64 = 16 * 1024 * 1024;
    pub const dense_load_min_bytes: u64 = 128 * 1024 * 1024;
    pub const par_seed_min_inits: usize = 4096;
    pub const hugepage_min_bytes: usize = 2 * 1024 * 1024;
    pub const host_rt_max_actions: u32 = 256;
    pub const host_rt_max_ops: u32 = 32_768;
    pub const free_pool_max_bytes: usize = 4 * 1024 * 1024;
    pub const wasm_free_pool_max_bytes: usize = 4 * 1024 * 1024;
    pub const max_total_branches: u32 = 2048;
    pub const max_total_ops: u32 = 131_072;
    pub const max_host_regions: u32 = 32;
    pub const max_host_root_actions: u32 = 24;
    pub const max_subset_elems: u32 = 448;
};
pub const GeneralThresholds = struct {
    pub const max_general_workers: u32 = 64;
    pub const worker_spin_limit: u32 = 64;
    pub const parallel_frontier_min_default: u32 = 512;
    pub const parallel_packed_level_min: u32 = 1024;
    pub const parallel_packed_spawn_min: u32 = 4096;
    pub const parallel_packed_large_frontier: u32 = 32_768;
    pub const parallel_packed_large_level: u32 = 8_192;
    pub const parallel_commit_min_staged: usize = 4096;
    pub const parallel_commit_custom_min: usize = 256;
    pub const relaxed_narrow_streak_min: u32 = 4;
    pub const relaxed_narrow_per_worker: u32 = 32;
    pub const relaxed_min_states: u32 = 1024;
    pub const relaxed_max_entry_states: u32 = 32_768;
    pub const relaxed_min_vm_steps: u64 = 50_000;
    pub const max_flat_curr_stage: u32 = 65_536;
    pub const curr_stage_total_budget_bytes: usize = 32 * 1024 * 1024;
    pub const curr_stage_worker_min_bytes: usize = 256 * 1024;
    pub const curr_stage_worker_max_bytes: usize = 4 * 1024 * 1024;
    pub const curr_stage_retain_bytes: usize = 256 * 1024;
    pub const curr_stage_pressure_retain_bytes: usize = 64 * 1024;
    pub const parallel_fast_fp_rehash_min_buckets: usize = 65_536;
    pub const narrow_min_frontier: u32 = 8;
    pub const narrow_min_steps_per_parent: u64 = 200;
    pub const narrow_min_level_steps: u64 = 2_000;
    pub const narrow_min_level_gen: u64 = 128;
    pub const scratch_reset_min: usize = 4096;
    pub const implied_actions_parallel_min: u32 = 64;
    pub const default_fp_mem_mib: u32 = 64;
    pub const tight_batch_fp_mem_mib: u32 = 32;
    pub const recent_fp_len: usize = 2048;
    pub const recent_fp_min_states: u32 = 2048;
    pub const fast_fp_min_states: u32 = 4096;
    pub const dense_max_states: u64 = @as(u64, 1) << 28;
    pub const dense_min_states: u64 = 4096;
    pub const disk_batch_max: u32 = 512;
    pub const disk_parallel_batch_max: u32 = 4096;
    pub const disk_parallel_batch_tight: u32 = 2048;
    pub const disk_batch_arena_cap: usize = 65536;
    pub const max_packed_restarts: u8 = 8;
    pub const next_live_check: u64 = 16384;
    pub const next_live_gen: u64 = 262144;
    pub const live_interval_ms: i64 = 5_000;
    pub const live_interval_max_ms: i64 = 30_000;
    pub const seen_cache_len: usize = 4096;
    pub const leaf_pool_rss_limit_bytes: usize = 128 * 1024 * 1024;
    pub const jit_step_thresh: u64 = 50_000;
    pub const jit_state_thresh: u32 = 1024;
    pub const jit_frontier_thresh: u32 = 256;
    pub const init_jit_step_thresh: u64 = 50_000;
    pub const par_jit_frontier_min: u32 = 64;
};
pub const GpuThresholds = struct {
    pub const dense_visited_max_bits: u32 = 28;
    pub const max_init_states: usize = 1 << 22;
    pub const threadgroup_stage_cap: u32 = 256;
    pub const max_probe: u32 = 4096;
    pub const static_walk_cap: u32 = 8192;
};
pub const RehashPreset = enum(u8) { aot, fast_fp, leaf_shard };
pub const RehashPolicy = struct {
    chunk_bytes: u64,
    dontneed_min_bytes: u64,
    pub fn for_preset(preset: RehashPreset) RehashPolicy {
        assert(@backingInt(preset) <= @backingInt(RehashPreset.leaf_shard));
        const mib: u64 = 1024 * 1024;
        const pol: RehashPolicy = switch (preset) {
            .aot => .{ .chunk_bytes = 2 * mib, .dontneed_min_bytes = 8 * mib },
            .fast_fp => .{ .chunk_bytes = 4 * mib, .dontneed_min_bytes = 16 * mib },
            .leaf_shard => .{ .chunk_bytes = 4 * mib, .dontneed_min_bytes = 8 * mib },
        };
        assert(pol.dontneed_min_bytes >= pol.chunk_bytes);
        return pol;
    }
};
pub const FpBudgetPolicy = struct {
    pub const hot_cap_min: u64 = 1024;
    pub const hot_cap_max: u64 = @as(u64, 1) << 27;
    pub const bloom_min_bytes: u64 = 32 * 1024;
    pub const bloom_max_bytes: u64 = 64 * 1024 * 1024;
    pub const cache_slots_min: usize = 4;
    pub const cache_slots_max: usize = 4096;
    pub const num_partitions: u64 = 64;
};
pub const FpBudgetSpec = struct {
    hot_cap: u64,
    hot_limit: u32,
    bloom_words_per_part: usize,
    cache_slots: usize,
};
pub fn compute_fp_budget(fp_mem_mib: u32, fp_spill_thr: u32, fp_chunk_size: u64) FpBudgetSpec {
    assert(fp_mem_mib > 0 or fp_spill_thr > 0);
    assert(fp_chunk_size > 0);
    const p = FpBudgetPolicy;
    if (fp_spill_thr > 0) {
        const min_s = @max(@as(u64, 64), (@as(u64, fp_spill_thr) * 4 + 2) / 3);
        const cap = std.math.ceilPowerOfTwo(u64, min_s) catch (@as(u64, 1) << 26);
        return .{
            .hot_cap = cap,
            .hot_limit = fp_spill_thr,
            .bloom_words_per_part = 64,
            .cache_slots = 4,
        };
    }
    const bytes: u64 = @as(u64, fp_mem_mib) * 1024 * 1024;
    var hot_cap: u64 = p.hot_cap_min;
    while (hot_cap < p.hot_cap_max and hot_cap * 2 * 29 <= bytes / 2) : (hot_cap *= 2) {}
    const bloom_tot = @min(p.bloom_max_bytes, @max(p.bloom_min_bytes, bytes / 4));
    var bloom_b: usize = 512;
    while (bloom_b * 2 <= bloom_tot / p.num_partitions) : (bloom_b *= 2) {}
    var slots: usize = p.cache_slots_min;
    while (slots < p.cache_slots_max and
        @as(u64, slots * 2) * fp_chunk_size <= bytes / 8) : (slots *= 2)
    {}
    return .{
        .hot_cap = hot_cap,
        .hot_limit = @intCast((hot_cap / 4) * 3),
        .bloom_words_per_part = bloom_b / 8,
        .cache_slots = slots,
    };
}

// ========================================================================= B. TargetGeometry
pub const TargetKind = enum(u8) { cpu, wasm, metal, btor2 };
pub const TargetGeometry = struct {
    kind: TargetKind,
    max_state_bits: u32 = 511,
    max_lanes: u8 = 8,
    max_workers: u32 = 1,
    max_general_workers: u32 = 1,
    max_init_states: usize = GpuThresholds.max_init_states,
    max_dense_bits: u32 = GpuThresholds.dense_visited_max_bits,
    max_frontier_cap: u32 = 1 << 25,
    max_table_pow2: u6 = 27,
    page_bytes: usize = 4096,
    free_pool_max_bytes: usize = AotThresholds.free_pool_max_bytes,
    hugepage_min_bytes: usize = 0,
    threadgroup_stage_cap: u32 = GpuThresholds.threadgroup_stage_cap,
    max_actions: u32 = AotThresholds.max_total_branches,
    max_ops: u32 = AotThresholds.max_total_ops,
    max_host_regions: u32 = AotThresholds.max_host_regions,
    max_host_root_actions: u32 = AotThresholds.max_host_root_actions,
    max_bv_bits: u32 = 0,
    supports_disk: bool = false,
    supports_mmap: bool = false,
    supports_threads: bool = false,
};
pub fn for_target(kind: TargetKind) TargetGeometry {
    assert(@backingInt(kind) <= @backingInt(TargetKind.btor2));
    const g: TargetGeometry = switch (kind) {
        .cpu => .{
            .kind = .cpu,
            .max_workers = AotThresholds.workers_max,
            .max_general_workers = GeneralThresholds.max_general_workers,
            .max_table_pow2 = 40,
            .hugepage_min_bytes = AotThresholds.hugepage_min_bytes,
            .supports_disk = true,
            .supports_mmap = true,
            .supports_threads = true,
        },
        .wasm => .{
            .kind = .wasm,
            .max_frontier_cap = 1 << 22,
            .max_table_pow2 = 31,
            .page_bytes = 65536,
            .free_pool_max_bytes = AotThresholds.wasm_free_pool_max_bytes,
        },
        .metal => .{ .kind = .metal, .page_bytes = 16384 },
        .btor2 => .{
            .kind = .btor2,
            .max_state_bits = 0,
            .max_lanes = 1,
            .max_init_states = 0,
            .max_dense_bits = 0,
            .max_frontier_cap = 0,
            .max_table_pow2 = 0,
            .free_pool_max_bytes = 0,
            .threadgroup_stage_cap = 0,
            .max_actions = 512,
            .max_ops = 250_000,
            .max_host_regions = 0,
            .max_host_root_actions = 0,
            .max_bv_bits = 256,
        },
    };
    assert(g.kind == kind);
    return g;
}

// ========================================================================= C. Planning Types
pub const VarRepr = enum(u8) { bitpacked, fixed_fcn, bitset_word, interned_leaf };
pub const VisitedRepr = enum(u8) { dense_bitmap, compact_key, fast_fp128, disk_fp };
pub const VarSignal = struct {
    bits: u32 = 0,
    is_bitset: bool = false,
    bitset_elems: u16 = 0,
    is_fixed_shape: bool = false,
    is_bounded: bool = false,
    speculative: bool = false,
};
pub const LayoutSummary = struct {
    bitpacked_bits: u32,
    overflow_count: u16,
    has_hybrid: bool,
    fits_jit_word: bool,
};
pub const CostSignals = struct {
    n_vars: u16 = 0,
    total_bits: u32 = 0,
    est_cartesian_states: u64 = 0,
    max_bitset_elems: u16 = 0,
    has_view: bool = false,
    has_sym: bool = false,
    has_record_graph: bool = false,
    has_liveness: bool = false,
    has_constraints: bool = false,
    has_action_constraints: bool = false,
    has_implied_actions: bool = false,
    exact_keys: bool = false,
    force_zero_fp: bool = false,
    has_store_dir: bool = false,
    has_checkpoint: bool = false,
    fp_mem_mib: u32 = 0,
    fp_spill_threshold: u32 = 0,
    workers: u32 = 1,
    n_actions: u32 = 0,
    n_ops: u32 = 0,
    n_host_regions: u32 = 0,
    n_inits: usize = 0,
    total_distinct: u64 = 0,
    eval_fallbacks: u64 = 0,
    est_branch_factor: u64 = 0,
    obs_valid: bool = false,
    obs_branch_factor: u64 = 0,
    speculative_mask: u64 = 0,
    unbounded_mask: u64 = 0,
    target: TargetKind = .cpu,
};
pub const ExecutionPlan = struct {
    target: TargetGeometry,
    var_reprs: [64]VarRepr = @splat(.interned_leaf),
    var_count: u16 = 0,
    speculative_mask: u64 = 0,
    visited: VisitedRepr = .compact_key,
    mem_cap_bytes: u64 = default_mem_cap_bytes,
    use_parallel_seed: bool = false,
    use_fast_fp: bool = false,
    disk_batch_cap: u32 = GeneralThresholds.disk_batch_max,
    route_general_oversized: bool = false,
    degrade_reason: ?[]const u8 = null,
};
pub fn classify_var(sig: VarSignal, remaining_bits: u32) VarRepr {
    assert(remaining_bits <= 512);
    assert(sig.bitset_elems <= 65535);
    if (sig.is_bounded and sig.bits <= remaining_bits) return .bitpacked;
    if (sig.is_bitset and sig.bitset_elems > 0 and sig.bitset_elems <= 512) return .bitset_word;
    if (sig.is_fixed_shape) return .fixed_fcn;
    return .interned_leaf;
}
pub fn plan_var_layout(vars: []const VarSignal, max_bits: u32, out: *[64]VarRepr) LayoutSummary {
    assert(vars.len <= 64);
    assert(max_bits <= 512);
    @memset(out, .interned_leaf);
    var used: u32 = 0;
    var overflow: u16 = 0;
    var hybrid = false;
    for (vars, 0..) |v, i| {
        const r = classify_var(v, max_bits -| used);
        out[i] = r;
        if (r == .bitpacked) {
            used += v.bits;
        } else {
            hybrid = true;
            if (v.is_bounded and v.bits > 0) overflow += 1;
        }
    }
    return .{
        .bitpacked_bits = used,
        .overflow_count = overflow,
        .has_hybrid = hybrid,
        .fits_jit_word = !hybrid and overflow == 0 and used <= max_bits,
    };
}
/// Prefers live Umbra frontier observation over static branch-factor estimate.
pub fn effective_branch_factor(sig: CostSignals) u64 {
    assert(sig.workers <= 1024);
    assert(sig.n_vars <= 4096);
    return if (sig.obs_valid) sig.obs_branch_factor else sig.est_branch_factor;
}
pub fn fast_fp_eligible(sig: CostSignals) bool {
    assert(sig.workers <= 1024);
    assert(sig.n_vars <= 4096);
    return !sig.has_record_graph and !sig.exact_keys and !sig.force_zero_fp and
        sig.fp_spill_threshold == 0 and !sig.has_checkpoint and !sig.has_store_dir;
}
pub fn choose_plan(sig: CostSignals, cap_bytes: u64) ExecutionPlan {
    assert(sig.n_vars <= 4096);
    const eff_cap = if (cap_bytes == 0) default_mem_cap_bytes else cap_bytes;
    assert(eff_cap > 0);
    const geom = for_target(sig.target);
    const can_fast = fast_fp_eligible(sig);
    var p: ExecutionPlan = .{
        .target = geom,
        .var_count = @min(sig.n_vars, 64),
        .speculative_mask = sig.speculative_mask,
        .mem_cap_bytes = eff_cap,
        .use_parallel_seed = geom.supports_threads and sig.workers > 1 and !sig.has_sym and
            sig.n_inits >= AotThresholds.par_seed_min_inits,
        .disk_batch_cap = select_disk_batch(sig, geom),
        .use_fast_fp = can_fast and sig.total_distinct >= GeneralThresholds.fast_fp_min_states,
        .visited = select_visited(sig, geom, eff_cap, can_fast),
    };
    if (geom.max_state_bits > 0 and sig.total_bits > geom.max_state_bits) {
        p.route_general_oversized = true;
        p.degrade_reason = "packed state bit width exceeds 511-bit word limit";
    } else if (sig.unbounded_mask != 0) {
        p.route_general_oversized = true;
        p.degrade_reason = "unbounded variable routed to hybrid packed schema";
    }
    return p;
}
fn select_disk_batch(sig: CostSignals, geom: TargetGeometry) u32 {
    const gt = GeneralThresholds;
    assert(geom.max_workers >= 1);
    assert(gt.disk_batch_max <= gt.disk_parallel_batch_tight);
    if (!geom.supports_threads or sig.workers <= 1 or sig.fp_spill_threshold > 0) {
        return gt.disk_batch_max;
    }
    if (sig.fp_mem_mib > 0 and sig.fp_mem_mib <= gt.tight_batch_fp_mem_mib) {
        return gt.disk_parallel_batch_tight;
    }
    return gt.disk_parallel_batch_max;
}
fn select_visited(sig: CostSignals, geom: TargetGeometry, cap: u64, can_fast: bool) VisitedRepr {
    assert(cap > 0);
    assert(geom.max_dense_bits <= 32);
    const gt = GeneralThresholds;
    if (geom.supports_disk and sig.has_store_dir and !sig.has_record_graph and
        (sig.fp_mem_mib > 0 or sig.fp_spill_threshold > 0)) return .disk_fp;
    const max_dense: u64 = if (geom.max_dense_bits == 0)
        0
    else
        @as(u64, 1) << @intCast(geom.max_dense_bits);
    const est = sig.est_cartesian_states;
    const dense_ok = sig.workers <= 1 and !sig.has_record_graph and !sig.has_sym and
        !sig.has_view and sig.fp_spill_threshold == 0 and !sig.has_constraints and
        !sig.has_action_constraints and !sig.has_implied_actions and
        est >= gt.dense_min_states and est <= max_dense and dense_bitmap_bytes(est) <= cap;
    if (dense_ok) return .dense_bitmap;
    if (can_fast and sig.total_distinct >= gt.fast_fp_min_states) return .fast_fp128;
    return .compact_key;
}
pub const ParallelReadyCtx = struct {
    spawned: bool,
    packed_active: bool,
    packed_jit: bool,
    record: bool,
    has_sym: bool,
    spilled_disk: bool,
    has_implied_actions: bool,
    parallel_min_frontier: u32,
    frontier_len: u32,
    head: u32,
    generated: u64,
    n_actions: usize,
    eval_fallbacks: u64,
    workers: u32,
    narrow_eligible: bool = false,
    steps_per_parent: u64 = 0,
};
/// Exact extraction of `general_bfs_ck_ckpt_load.zig`'s parallel readiness heuristic.
/// Preserves T437 Stage 2's `implied_actions` >= 64 rule and T1629 cost-gated narrow corridors.
pub fn parallel_work_ready(c: ParallelReadyCtx) bool {
    assert(c.workers >= 1);
    assert(c.parallel_min_frontier >= 1);
    const gt = GeneralThresholds;
    if (c.parallel_min_frontier != gt.parallel_frontier_min_default or c.spilled_disk) {
        return c.frontier_len >= c.parallel_min_frontier;
    }
    if (c.has_implied_actions and c.frontier_len >= gt.implied_actions_parallel_min) return true;
    if (!c.packed_active or c.has_sym) return c.frontier_len >= gt.parallel_frontier_min_default;
    if (!c.record and !c.has_implied_actions and
        c.steps_per_parent >= gt.narrow_min_steps_per_parent and
        c.frontier_len >= (if (c.spawned or c.narrow_eligible)
            gt.narrow_min_frontier
        else
            gt.narrow_min_frontier * 2) and
        @as(u64, c.frontier_len) * c.steps_per_parent >= gt.narrow_min_level_steps)
    {
        return true;
    }
    if (c.narrow_eligible and c.frontier_len >= gt.narrow_min_frontier) {
        const avg_gen_n: u64 = if (c.head >= 16) @max(c.generated / c.head, 1) else 1;
        const est_steps: u64 = @as(u64, c.frontier_len) * c.steps_per_parent;
        return c.eval_fallbacks >= 16 or
            est_steps >= gt.narrow_min_level_steps or
            @as(u64, c.frontier_len) * avg_gen_n >= gt.narrow_min_level_gen;
    }
    if (c.record or !c.packed_jit or c.eval_fallbacks >= 64) {
        const min_lvl = if (c.spawned)
            gt.parallel_packed_level_min
        else
            gt.parallel_packed_level_min * 2;
        return c.frontier_len >= min_lvl;
    }
    const min_f = if (c.spawned) gt.parallel_packed_level_min else gt.parallel_packed_spawn_min;
    if (c.frontier_len < min_f) return false;
    const w_eff: u64 = @min(@as(u64, c.workers), 8);
    // Do not assume `n_actions` fanout before observing 16 transitions (even if parallel Init
    // already spawned the pool): PlusCal models with many pc labels have true avg_gen == 1.
    if (c.head < 16) {
        return @as(u64, c.frontier_len) >= @as(u64, gt.parallel_packed_large_frontier) * w_eff;
    }
    const avg_gen: u64 = @max(c.generated / c.head, 1);
    const large_f = if (c.spawned)
        gt.parallel_packed_large_level
    else
        gt.parallel_packed_large_frontier;
    if (avg_gen > 1 and c.frontier_len >= large_f) return true;
    const bias: u64 = if (c.spawned) 0 else 65_536;
    if (avg_gen <= 1) {
        const min_narrow: u64 = if (w_eff <= 2)
            16_384 * w_eff
        else
            @max(@as(u64, 8_192), 1_024 * w_eff);
        return @as(u64, c.frontier_len) >= bias + min_narrow;
    }
    return @as(u64, c.frontier_len) * avg_gen >= bias + 8_192 * w_eff;
}

/// Shared byte budget for unpacked worker `curr_stage` remaps divided across workers (T1619).
pub fn stage_remap_budget_bytes(workers: u32, pressure: Pressure) usize {
    assert(workers >= 1);
    assert(workers <= GeneralThresholds.max_general_workers);
    const gt = GeneralThresholds;
    const raw = gt.curr_stage_total_budget_bytes / @as(usize, workers);
    const clamped = @max(gt.curr_stage_worker_min_bytes, @min(gt.curr_stage_worker_max_bytes, raw));
    return switch (pressure) {
        .ok => clamped,
        .soft => @max(gt.curr_stage_pressure_retain_bytes, clamped / 2),
        .hard => @max(gt.curr_stage_pressure_retain_bytes, clamped / 4),
    };
}

/// Direct flat indexing cutoff (entries) for unpacked worker `curr_stage` remaps (T1619).
pub fn stage_flat_cutoff_entries(workers: u32, pressure: Pressure) u32 {
    assert(workers >= 1);
    assert(workers <= GeneralThresholds.max_general_workers);
    const budget = stage_remap_budget_bytes(workers, pressure);
    const by_budget: usize = budget / 16; // <= budget/2 bytes at 8 bytes per StageSlot
    return @intCast(@min(@as(usize, GeneralThresholds.max_flat_curr_stage), by_budget));
}

// ========================================================================= D. MemAccountant
pub const MemBucket = enum(u8) { seen, frontier, trace, worker_memo };
pub const Pressure = enum(u8) { ok, soft, hard };
pub const DegradeAction = enum(u8) {
    none,
    shrink_memos,
    tighten_batch,
    cap_leaf_pool,
    spill_disk,
    refuse_grow,
};
pub fn worker_memo_bytes(workers: u32, seen_cache_len: usize, extra_slot_bytes: u64) u64 {
    assert(seen_cache_len <= 1 << 24);
    assert(extra_slot_bytes <= 1 << 30);
    return @as(u64, workers) *| (@as(u64, seen_cache_len) * 16 +| extra_slot_bytes);
}
pub fn dense_bitmap_bytes(states: u64) u64 {
    assert(states <= (@as(u64, 1) << 40));
    const out = ((states +| 63) / 64) *| 8;
    assert(out >= (states / 8));
    return out;
}
pub const MemAccountant = struct {
    cap_bytes: u64,
    used: [4]std.atomic.Value(u64),
    total_used: std.atomic.Value(u64) = .init(0),
    soft_pct: u8 = soft_pressure_pct,
    hard_pct: u8 = hard_pressure_pct,
    pub fn init(cap_bytes: u64) MemAccountant {
        const eff = if (cap_bytes == 0) default_mem_cap_bytes else cap_bytes;
        assert(eff > 0);
        assert(soft_pressure_pct < hard_pressure_pct);
        return .{
            .cap_bytes = eff,
            .used = .{ .init(0), .init(0), .init(0), .init(0) },
            .total_used = .init(0),
        };
    }
    inline fn ld(slot: *const std.atomic.Value(u64)) u64 {
        return if (comptime !is_wasm_or_freestanding) slot.load(.acquire) else slot.raw;
    }
    inline fn add_total_sat(slot: *std.atomic.Value(u64), delta: u64) void {
        if (delta == 0) return;
        if (comptime is_wasm_or_freestanding) {
            slot.raw +|= delta;
            return;
        }
        var cur = slot.load(.acquire);
        while (slot.cmpxchgWeak(cur, cur +| delta, .acq_rel, .acquire)) |actual| cur = actual;
    }
    inline fn sub_total_sat(slot: *std.atomic.Value(u64), delta: u64) void {
        if (delta == 0) return;
        if (comptime is_wasm_or_freestanding) {
            slot.raw -|= delta;
            return;
        }
        var cur = slot.load(.acquire);
        while (slot.cmpxchgWeak(cur, cur -| delta, .acq_rel, .acquire)) |actual| cur = actual;
    }
    pub fn bucket_used(self: *const MemAccountant, bucket: MemBucket) u64 {
        assert(self.cap_bytes > 0);
        assert(@backingInt(bucket) < 4);
        return ld(&self.used[@backingInt(bucket)]);
    }
    pub fn total(self: *const MemAccountant) u64 {
        assert(self.cap_bytes > 0);
        assert(self.hard_pct <= 100);
        return ld(&self.total_used);
    }
    pub fn try_reserve(self: *MemAccountant, bucket: MemBucket, bytes: u64) bool {
        assert(self.cap_bytes > 0);
        assert(self.hard_pct <= 100);
        if (bytes == 0) return true;
        if (bytes > self.cap_bytes) return false;
        const idx: usize = @backingInt(bucket);
        if (comptime is_wasm_or_freestanding) {
            if (self.total_used.raw > self.cap_bytes - bytes) return false;
            self.total_used.raw += bytes;
            self.used[idx].raw +|= bytes;
            return true;
        }
        var cur = self.total_used.load(.acquire);
        while (true) {
            if (cur > self.cap_bytes - bytes) return false;
            if (self.total_used.cmpxchgWeak(cur, cur + bytes, .acq_rel, .acquire)) |actual| {
                cur = actual;
                continue;
            }
            _ = self.used[idx].fetchAdd(bytes, .acq_rel);
            return true;
        }
    }
    pub fn set_usage(self: *MemAccountant, bucket: MemBucket, bytes: u64) void {
        assert(self.cap_bytes > 0);
        assert(@backingInt(bucket) < 4);
        const idx: usize = @backingInt(bucket);
        const prev = if (comptime !is_wasm_or_freestanding)
            self.used[idx].swap(bytes, .acq_rel)
        else blk: {
            const old = self.used[idx].raw;
            self.used[idx].raw = bytes;
            break :blk old;
        };
        if (bytes >= prev) {
            add_total_sat(&self.total_used, bytes - prev);
        } else {
            sub_total_sat(&self.total_used, prev - bytes);
        }
    }
    pub fn release(self: *MemAccountant, bucket: MemBucket, bytes: u64) void {
        assert(self.cap_bytes > 0);
        assert(@backingInt(bucket) < 4);
        if (bytes == 0) return;
        const idx: usize = @backingInt(bucket);
        if (comptime is_wasm_or_freestanding) {
            assert(self.used[idx].raw >= bytes);
            self.used[idx].raw -|= bytes;
            self.total_used.raw -|= bytes;
            return;
        }
        var cur = self.used[idx].load(.acquire);
        while (true) {
            assert(cur >= bytes);
            if (self.used[idx].cmpxchgWeak(cur, cur -| bytes, .acq_rel, .acquire)) |actual| {
                cur = actual;
                continue;
            }
            sub_total_sat(&self.total_used, bytes);
            return;
        }
    }
    pub fn pressure(self: *const MemAccountant) Pressure {
        assert(self.cap_bytes > 0);
        assert(self.soft_pct < self.hard_pct);
        const used_now: u128 = self.total();
        const cap: u128 = self.cap_bytes;
        if (used_now * 100 >= cap * self.hard_pct) return .hard;
        if (used_now * 100 >= cap * self.soft_pct) return .soft;
        return .ok;
    }
    pub fn headroom(self: *const MemAccountant, bucket: MemBucket) u64 {
        assert(self.cap_bytes > 0);
        assert(@backingInt(bucket) < 4);
        return self.cap_bytes -| self.total();
    }
    pub fn recommend_degrade(self: *const MemAccountant, has_store_dir: bool) DegradeAction {
        assert(self.cap_bytes > 0);
        assert(self.hard_pct <= 100);
        return switch (self.pressure()) {
            .ok => .none,
            .soft => if (self.bucket_used(.worker_memo) > 0) .shrink_memos else .tighten_batch,
            .hard => if (has_store_dir) .spill_disk else .refuse_grow,
        };
    }
    pub fn leaf_cap_for_pressure(self: *const MemAccountant, default_cap: usize) usize {
        assert(self.cap_bytes > 0);
        assert(default_cap > 0);
        return switch (self.pressure()) {
            .ok => default_cap,
            .soft => @intCast(@min(@as(u64, default_cap), self.cap_bytes / 2)),
            .hard => @intCast(@min(@as(u64, default_cap), self.headroom(.seen))),
        };
    }
    pub fn free_pool_cap_for_pressure(self: *const MemAccountant, default_cap: usize) usize {
        assert(self.cap_bytes > 0);
        assert(default_cap > 0);
        return switch (self.pressure()) {
            .ok => default_cap,
            .soft => default_cap / 2,
            .hard => 0,
        };
    }
    pub fn grow_factor_for_pressure(self: *const MemAccountant, bytes: u64, quad_max: u64) u64 {
        assert(bytes > 0);
        assert(quad_max > 0);
        return if (self.pressure() == .ok and bytes < quad_max) 4 else 2;
    }
};

// ========================================================================= E. Unit Tests
test "plan: threshold parity, targets, and fp budget" {
    const t = std.testing;
    const mib: u64 = 1024 * 1024;
    try t.expectEqual(500 * mib, default_mem_cap_bytes);
    try t.expectEqual(@as(u32, 256), AotThresholds.workers_max);
    try t.expectEqual(@as(u32, 64), GeneralThresholds.max_general_workers);
    try t.expectEqual(@as(u32, 64), GeneralThresholds.implied_actions_parallel_min);
    try t.expectEqual(@as(u32, 28), GpuThresholds.dense_visited_max_bits);
    try t.expectEqual(2 * mib, RehashPolicy.for_preset(.aot).chunk_bytes);
    try t.expectEqual(16 * mib, RehashPolicy.for_preset(.fast_fp).dontneed_min_bytes);
    try t.expectEqual(8 * mib, RehashPolicy.for_preset(.leaf_shard).dontneed_min_bytes);
    try t.expectEqual(@as(u32, 511), for_target(.cpu).max_state_bits);
    try t.expect(!for_target(.wasm).supports_threads);
    try t.expectEqual(@as(usize, 65536), for_target(.wasm).page_bytes);
    try t.expectEqual(@as(u32, 256), for_target(.metal).threadgroup_stage_cap);
    try t.expectEqual(@as(u32, 256), for_target(.btor2).max_bv_bits);
    const b = compute_fp_budget(64, 0, 4096 * 16);
    try t.expect(b.hot_cap >= 1024 and b.hot_limit > 0 and b.cache_slots >= 4);
}
test "plan: choose_plan, layout, live obs, 511-bit, and parallel_work_ready" {
    const t = std.testing;
    var reprs: [64]VarRepr = undefined;
    const vars = [_]VarSignal{
        .{ .bits = 200, .is_bounded = true },
        .{ .bits = 400, .is_bounded = true, .is_bitset = true, .bitset_elems = 400 },
        .{ .is_fixed_shape = true },
        .{},
    };
    const lay = plan_var_layout(&vars, 511, &reprs);
    try t.expect(reprs[0] == .bitpacked and reprs[1] == .bitset_word);
    try t.expect(reprs[2] == .fixed_fcn and reprs[3] == .interned_leaf);
    try t.expect(lay.has_hybrid and !lay.fits_jit_word and lay.overflow_count == 1);
    const bf = effective_branch_factor(.{
        .est_branch_factor = 3,
        .obs_valid = true,
        .obs_branch_factor = 42,
    });
    try t.expectEqual(@as(u64, 42), bf);
    const d_ok = choose_plan(.{ .est_cartesian_states = 8192 }, 0);
    const d_sym = choose_plan(.{ .est_cartesian_states = 8192, .has_sym = true }, 0);
    const rec = choose_plan(.{ .total_distinct = 10_000, .has_record_graph = true }, 0);
    const fast = choose_plan(.{ .total_distinct = 10_000 }, 0);
    try t.expect(d_ok.visited == .dense_bitmap and d_sym.visited == .compact_key);
    try t.expect(rec.visited == .compact_key and fast.visited == .fast_fp128);
    const sp = choose_plan(.{ .has_store_dir = true, .fp_spill_threshold = 1000 }, 0);
    try t.expect(sp.visited == .disk_fp and sp.disk_batch_cap == GeneralThresholds.disk_batch_max);
    try t.expect(choose_plan(.{ .total_bits = 512 }, 0).route_general_oversized);
    try t.expect(!choose_plan(.{ .total_bits = 511 }, 0).route_general_oversized);
    const pr: ParallelReadyCtx = .{
        .spawned = false,
        .packed_active = true,
        .packed_jit = true,
        .record = false,
        .has_sym = false,
        .spilled_disk = false,
        .has_implied_actions = true,
        .parallel_min_frontier = 512,
        .frontier_len = 64,
        .head = 0,
        .generated = 0,
        .n_actions = 2,
        .eval_fallbacks = 0,
        .workers = 4,
    };
    try t.expect(parallel_work_ready(pr));
    var pr2 = pr;
    pr2.frontier_len = 63;
    try t.expect(!parallel_work_ready(pr2));
    // Implied-action specs keep their >=64 warm-up even with high steps_per_parent so
    // base leaves intern before sharded leaf activation.
    pr2.steps_per_parent = 500;
    try t.expect(!parallel_work_ready(pr2));
    // Narrow fanout (avg_gen == 1) and unobserved Level 1 must not pay w=2 parallel overhead,
    // even when parallel Init already spawned the worker pool; w>=4 still amortizes >=8192 states.
    var pr_narrow = pr;
    pr_narrow.has_implied_actions = false;
    pr_narrow.spawned = true;
    pr_narrow.frontier_len = 9_841;
    pr_narrow.head = 0;
    pr_narrow.generated = 0;
    pr_narrow.n_actions = 13;
    pr_narrow.workers = 2;
    try t.expect(!parallel_work_ready(pr_narrow));
    pr_narrow.head = 16;
    pr_narrow.generated = 16;
    try t.expect(!parallel_work_ready(pr_narrow));
    pr_narrow.workers = 4;
    try t.expect(parallel_work_ready(pr_narrow));
    pr_narrow.workers = 2;
    pr_narrow.generated = 40;
    try t.expect(parallel_work_ready(pr_narrow));
}
test "plan: MemAccountant reserve, rollback, release, pressure, and degrade" {
    const t = std.testing;
    var acc = MemAccountant.init(1000);
    try t.expect(acc.pressure() == .ok);
    try t.expect(acc.try_reserve(.seen, 740) and acc.pressure() == .ok);
    try t.expect(acc.try_reserve(.frontier, 10) and acc.pressure() == .soft);
    try t.expect(acc.recommend_degrade(false) == .tighten_batch);
    try t.expect(acc.try_reserve(.worker_memo, 10));
    try t.expect(acc.recommend_degrade(false) == .shrink_memos);
    try t.expect(acc.try_reserve(.trace, 140) and acc.pressure() == .hard);
    try t.expect(acc.recommend_degrade(false) == .refuse_grow);
    try t.expect(acc.recommend_degrade(true) == .spill_disk);
    try t.expect(!acc.try_reserve(.seen, 200) and acc.total() == 900);
    try t.expectEqual(@as(usize, 100), acc.leaf_cap_for_pressure(500));
    try t.expectEqual(@as(usize, 0), acc.free_pool_cap_for_pressure(500));
    try t.expectEqual(@as(u64, 2), acc.grow_factor_for_pressure(1024, 4096));
    acc.release(.seen, 740);
    acc.release(.frontier, 10);
    acc.release(.worker_memo, 10);
    acc.release(.trace, 140);
    try t.expect(acc.total() == 0 and acc.grow_factor_for_pressure(1024, 4096) == 4);
    try t.expectEqual(@as(u64, 4096 * 16 * 2), worker_memo_bytes(2, 4096, 0));
    try t.expectEqual(@as(u64, 512), dense_bitmap_bytes(4096));
    // Overflow & cross-bucket linearizability checks + set_usage delta tracking.
    var small = MemAccountant.init(500);
    try t.expect(!small.try_reserve(.seen, std.math.maxInt(u64)));
    try t.expectEqual(@as(u64, 0), small.total());
    try t.expect(small.try_reserve(.seen, 400));
    try t.expect(!small.try_reserve(.frontier, 400));
    try t.expectEqual(@as(u64, 400), small.total());
    small.set_usage(.seen, 150);
    try t.expectEqual(@as(u64, 150), small.total());
    small.set_usage(.seen, 300);
    try t.expectEqual(@as(u64, 300), small.total());
    small.release(.seen, 300);
    try t.expectEqual(@as(u64, 0), small.total());
    // u64 clamp before @intCast + 0-bit bounded singleton.
    var huge = MemAccountant.init(@as(u64, 1) << 40);
    try t.expectEqual(@as(usize, 500), huge.leaf_cap_for_pressure(500));
    try t.expect(classify_var(.{ .is_bounded = true, .bits = 0 }, 511) == .bitpacked);
}
