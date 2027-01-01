//! Compact visited-table mode selection, sizing, and growth policy for `aot.Engine`.
//! Keeps `aot.zig` under the file-length limit while sharing exact layout math with `gpu_jit_rt`.

const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const eval = @import("eval.zig");
const gpu_ir = @import("gpu_ir.zig");
const gpu_lower = @import("gpu_lower.zig");
const intern = @import("intern.zig");
const plan = @import("plan.zig");
const types = @import("types.zig");

const is_wasm_or_freestanding = builtin.target.cpu.arch == .wasm32 or
    builtin.target.os.tag == .freestanding;

pub const TabMode = enum(u8) {
    /// Legacy exact multi-word open-addressing table (`lanes * 8` B/slot). Always used on WASM.
    u64_lanes = 0,
    /// Exact 1-bit-per-state bitmap (`1b/state`, zero hashing/probing, `total_bits <= 28`).
    dense_bitmap = 1,
    /// Exact 4B/slot open-addressing table (`bit31 = occupied`, `total_bits <= 31`).
    exact_u32 = 2,
    /// Exact 4B/slot bijective triangular-probed quotient table (`5b disp + 27b quot`).
    quotient_u32 = 3,
    /// 4-way 64B cache-line 127-bit fingerprint set (`16 B/slot`, 75% load, `lanes >= 2`).
    fp128 = 4,
    /// 8B/slot triangular-probed 82-bit quotiented fingerprint set (`5b disp + 59b quot`).
    fp_quot64 = 5,
};

/// 32 KiB overflow stash (`mmap` demand-paged: 0 RSS when unused) for rare `d > 30` spills.
pub const ovf_tab_words: u64 = 4096;
pub const ovf_u64_mask: u64 = ovf_tab_words - 1;
pub const ovf_u128_mask: u64 = (ovf_tab_words / 2) - 1;

pub const dense_start_max_bits: u32 = 24;
pub const dense_grow_max_bits: u32 = gpu_ir.dense_visited_max_bits;
pub const quot32_max_bits: u32 = 56;
pub const fp_quot64_min_pow2: u32 = 23;
pub const dense_grow_sentinel: u64 = @as(u64, 1) << 40;

const dense_load_min_bytes: u64 = plan.AotThresholds.dense_load_min_bytes;
const grow_quad_max_bytes: u64 = plan.AotThresholds.grow_quad_max_bytes;
const reserve_block: u32 = plan.AotThresholds.max_fresh;

pub fn decode_mode(raw: u8) TabMode {
    assert(raw <= @backingInt(TabMode.fp_quot64));
    assert(@backingInt(TabMode.u64_lanes) == 0);
    return @fromBackingInt(@intCast(raw));
}

pub fn needs_ovf(mode: TabMode) bool {
    assert(@backingInt(mode) <= @backingInt(TabMode.fp_quot64));
    assert(@backingInt(TabMode.u64_lanes) == 0);
    return mode == .quotient_u32 or mode == .fp_quot64;
}

pub fn select_initial_mode(
    lanes: u8,
    total_bits: u32,
    n_init: usize,
    is_wasm_jit: bool,
) TabMode {
    assert(lanes >= 1);
    assert(lanes <= 8);
    if (comptime is_wasm_or_freestanding) return .u64_lanes;
    if (is_wasm_jit or total_bits == 0) return .u64_lanes;
    if (lanes == 1) {
        if (total_bits <= dense_start_max_bits) return .dense_bitmap;
        if (total_bits <= dense_grow_max_bits and n_init >= 65536) return .dense_bitmap;
        if (total_bits <= 31) return .exact_u32;
        if (total_bits <= 16 + @as(u32, gpu_ir.quot_cpu_q_bits)) return .quotient_u32;
        return .u64_lanes;
    }
    return .fp128;
}

pub fn quot32_min_pow2(total_bits: u32) u6 {
    assert(total_bits >= 2);
    assert(total_bits <= quot32_max_bits);
    const need: u32 = if (total_bits > gpu_ir.quot_cpu_q_bits)
        total_bits - gpu_ir.quot_cpu_q_bits
    else
        16;
    const clamped: u6 = @intCast(@max(need, 16));
    assert(@as(u32, clamped) + gpu_ir.quot_cpu_q_bits >= total_bits);
    return clamped;
}

pub fn initial_slots(
    mode: TabMode,
    workers: u32,
    n_init: usize,
    total_bits: u32,
) u64 {
    assert(workers >= 1);
    assert(n_init <= gpu_ir.max_init_states);
    if (mode == .dense_bitmap) {
        assert(total_bits >= 1);
        assert(total_bits <= dense_grow_max_bits);
        return @as(u64, 1) << @intCast(total_bits);
    }
    const per_worker: u64 = @as(u64, workers) * reserve_block * 2;
    var need: u64 = switch (mode) {
        .u64_lanes => @max(@as(u64, 1) << 16, @as(u64, n_init) * 4, per_worker),
        .exact_u32, .quotient_u32 => @max(@as(u64, 1) << 16, @as(u64, n_init) * 2 + per_worker),
        .fp128, .fp_quot64 => @max(@as(u64, 1) << 16, @as(u64, n_init) * 2, per_worker),
        .dense_bitmap => unreachable,
    };
    if (mode == .quotient_u32) {
        need = @max(need, @as(u64, 1) << quot32_min_pow2(total_bits));
    } else if (mode == .fp_quot64) {
        need = @max(need, @as(u64, 1) << @intCast(fp_quot64_min_pow2));
    }
    const slots = std.math.ceilPowerOfTwo(u64, need) catch unreachable;
    assert(slots >= need);
    return slots;
}

pub fn tab_words(mode: TabMode, n_slots: u64, lanes: usize, total_bits: u32) u64 {
    assert(lanes >= 1);
    assert(lanes <= 8);
    assert(std.math.isPowerOfTwo(n_slots));
    return switch (mode) {
        .dense_bitmap => blk: {
            assert(total_bits >= 1);
            assert(total_bits <= dense_grow_max_bits);
            break :blk @max(@as(u64, 8), (@as(u64, 1) << @intCast(total_bits)) >> 6);
        },
        .exact_u32, .quotient_u32 => @max(@as(u64, 8), n_slots >> 1),
        .fp_quot64 => n_slots,
        .fp128 => n_slots * 2,
        .u64_lanes => n_slots * lanes,
    };
}

pub fn slot_bytes(mode: TabMode, lanes: usize) u64 {
    assert(lanes >= 1);
    assert(lanes <= 8);
    return switch (mode) {
        .exact_u32, .quotient_u32 => 4,
        .fp_quot64, .dense_bitmap => 8,
        .fp128 => 16,
        .u64_lanes => @as(u64, lanes) * @sizeOf(u64),
    };
}

pub fn slots_from_words(mode: TabMode, words: u64, lanes: usize, total_bits: u32) u64 {
    assert(words > 0);
    assert(lanes >= 1);
    return switch (mode) {
        // Report 2x state space so `aot_handoff`'s `slots >= words.len * 2` always holds.
        .dense_bitmap => @as(u64, 1) << @intCast(total_bits + 1),
        .exact_u32, .quotient_u32 => words * 2,
        .fp_quot64 => words,
        .fp128 => words / 2,
        .u64_lanes => words / lanes,
    };
}

pub fn grow_limit(mode: TabMode, n_slots: u64, lanes: usize) u64 {
    assert(lanes >= 1);
    assert(lanes <= 8);
    if (mode == .dense_bitmap) return dense_grow_sentinel;
    assert(n_slots >= 8);
    assert(std.math.isPowerOfTwo(n_slots));
    return switch (mode) {
        .dense_bitmap => unreachable,
        .fp128 => (n_slots >> 2) * 3,
        .fp_quot64 => (n_slots >> 3) * 5,
        .quotient_u32, .exact_u32 => blk: {
            const bytes = n_slots * 4;
            break :blk if (bytes >= 64 * 1024 * 1024) (n_slots >> 3) * 5 else n_slots >> 1;
        },
        .u64_lanes => blk: {
            const bytes = n_slots * lanes * @sizeOf(u64);
            break :blk if (bytes >= dense_load_min_bytes) (n_slots >> 3) * 5 else n_slots >> 1;
        },
    };
}

pub const GrowPlan = struct {
    mode: TabMode,
    slots: u64,
};

pub fn plan_grow(
    old_mode: TabMode,
    old_slots: u64,
    factor: u64,
    lanes: usize,
    total_bits: u32,
    old_ovf_used: u64,
    use_compact_tab: bool,
) GrowPlan {
    assert(old_mode != .dense_bitmap);
    assert(factor == 2 or factor == 4);
    assert(std.math.isPowerOfTwo(old_slots));
    const base_slots = old_slots * factor;
    if (comptime is_wasm_or_freestanding) return .{ .mode = .u64_lanes, .slots = base_slots };
    if (!use_compact_tab) return .{ .mode = .u64_lanes, .slots = base_slots };
    const base_pow2: u32 = @ctz(base_slots);
    switch (old_mode) {
        .dense_bitmap => unreachable,
        .exact_u32 => {
            if (total_bits >= 1 and total_bits <= dense_grow_max_bits) {
                const dense_bytes = (@as(u64, 1) << @intCast(total_bits)) >> 3;
                if (base_slots * 4 >= dense_bytes) {
                    return .{
                        .mode = .dense_bitmap,
                        .slots = @as(u64, 1) << @intCast(total_bits),
                    };
                }
            }
            return .{ .mode = .exact_u32, .slots = base_slots };
        },
        .u64_lanes => {
            if (lanes == 1 and total_bits >= 32 and total_bits <= quot32_max_bits) {
                if (base_pow2 + gpu_ir.quot_cpu_q_bits >= total_bits) {
                    return .{ .mode = .quotient_u32, .slots = base_slots };
                }
                // Same byte footprint (`2 * base_slots * 4 == base_slots * 8`) skips one rehash.
                if (base_pow2 + 1 + gpu_ir.quot_cpu_q_bits >= total_bits) {
                    return .{ .mode = .quotient_u32, .slots = base_slots * 2 };
                }
            }
            return .{ .mode = .u64_lanes, .slots = base_slots };
        },
        .quotient_u32 => {
            if (old_ovf_used > 64) return .{ .mode = .u64_lanes, .slots = base_slots };
            return .{ .mode = .quotient_u32, .slots = base_slots };
        },
        .fp128 => {
            if (base_pow2 >= fp_quot64_min_pow2) {
                return .{ .mode = .fp_quot64, .slots = base_slots };
            }
            // Same 64 MiB byte footprint as 2^22 fp128, but holds 5.24M vs 3.15M and skips 1 grow.
            if (base_pow2 + 1 >= fp_quot64_min_pow2) {
                return .{ .mode = .fp_quot64, .slots = base_slots * 2 };
            }
            return .{ .mode = .fp128, .slots = base_slots };
        },
        .fp_quot64 => return .{ .mode = .fp_quot64, .slots = base_slots },
    }
}

pub fn ovf_mask_for(mode: TabMode) u64 {
    assert(@backingInt(mode) <= @backingInt(TabMode.fp_quot64));
    assert(ovf_u128_mask < ovf_u64_mask);
    return switch (mode) {
        .quotient_u32 => ovf_u64_mask,
        .fp_quot64 => ovf_u128_mask,
        else => 0,
    };
}

/// Initializes `eng.shared` fields and table-mode metadata after `Engine.init` allocates `tab`.
pub fn init_engine_shared(eng: anytype, mode: TabMode, n_slots: u64, roll_out: anytype) void {
    assert(eng.tab.len > 0);
    assert(std.math.isPowerOfTwo(n_slots));
    eng.shared = .{
        .tab = eng.tab.ptr,
        .tab_mask = n_slots - 1,
        .tab_last_mask = eng.lib.tab_last_mask,
        .grow_at = grow_limit(mode, n_slots, eng.lanes),
        .reserved = &eng.reserved,
        .stop = &eng.stop,
        .front = eng.tab.ptr,
        .front_len = 0,
        .cursor = &eng.cursor,
        .chunk = 1,
        .roll_ctx = @ptrCast(eng),
        .roll_out = roll_out,
        .seed_min_fail = &eng.seed_min_fail,
        .compact_front_u32 = @intFromBool(eng.lib.compact_front_u32),
        .total_bits = eng.lib.total_bits,
        .ovf_used = &eng.ovf_used,
    };
    apply_shared_table(
        &eng.shared,
        mode,
        n_slots,
        mode,
        n_slots,
        eng.lanes,
        eng.tab.ptr,
        eng.ovf_tab,
    );
}

/// Updates all table-mode metadata fields on `sh` after `Engine.init` or `Engine.grow`.
pub fn apply_shared_table(
    sh: anytype,
    old_mode: TabMode,
    old_slots: u64,
    mode: TabMode,
    n_slots: u64,
    lanes: usize,
    tab_ptr: [*]u64,
    ovf_tab: []u64,
) void {
    assert(std.math.isPowerOfTwo(old_slots));
    assert(std.math.isPowerOfTwo(n_slots));
    sh.old_tab_mode = @backingInt(old_mode);
    sh.old_tab_pow2 = @intCast(@ctz(old_slots));
    sh.tab = tab_ptr;
    sh.tab_mask = n_slots - 1;
    sh.tab_mode = @backingInt(mode);
    sh.tab_pow2 = @intCast(@ctz(n_slots));
    sh.grow_at = grow_limit(mode, n_slots, lanes);
    sh.ovf_tab = if (ovf_tab.len > 0) ovf_tab.ptr else null;
    sh.ovf_mask = if (ovf_tab.len > 0) ovf_mask_for(mode) else 0;
    sh.valid_key_mask = if (lanes == 1 and sh.total_bits >= 1 and sh.total_bits <= 63)
        (@as(u64, 1) << @intCast(sh.total_bits)) - 1
    else
        std.math.maxInt(u63);
    if (sh.total_bits >= 2 and sh.total_bits <= 63) {
        const qsh = gpu_ir.quotient_shifts(sh.total_bits);
        sh.quot_sh = .{ qsh[0], qsh[1], qsh[2] };
    } else {
        sh.quot_sh = .{ 0, 0, 0 };
    }
}

pub fn status_reason(r: c_int, viol_kind: u32) []const u8 {
    assert(r == 4 or r == 5);
    assert(viol_kind <= 255);
    if (r == 5) {
        return "the compiled module bailed (a runtime value left the bit-packed domain)";
    }
    return switch (viol_kind) {
        1 => "AOT found an invariant violation; the default engine renders the TLC trace",
        2 => "AOT found a deadlock; the default engine renders the TLC trace",
        else => "AOT found an action-property violation; the default engine renders the TLC trace",
    };
}

pub fn legacy_grow_limit(n_slots: u64, lanes: usize) u64 {
    assert(n_slots >= 8);
    assert(lanes >= 1);
    assert(lanes <= 8);
    assert(std.math.isPowerOfTwo(n_slots));
    const bytes = n_slots * lanes * @sizeOf(u64);
    return if (bytes >= dense_load_min_bytes) (n_slots >> 3) * 5 else n_slots >> 1;
}

pub fn grow_factor(table_bytes: u64) u64 {
    assert(table_bytes > 0);
    assert(table_bytes % @sizeOf(u64) == 0);
    return if (table_bytes < grow_quad_max_bytes) 4 else 2;
}

pub fn table_slots(workers: u32, n_init: usize) u64 {
    assert(workers >= 1);
    assert(n_init <= gpu_ir.max_init_states);
    const per_worker: u64 = @as(u64, workers) * reserve_block * 2;
    const need = @max(@as(u64, 1) << 16, @as(u64, n_init) * 4, per_worker);
    const slots = std.math.ceilPowerOfTwo(u64, need) catch unreachable;
    assert(slots >= need);
    return slots;
}

pub fn jit_budget_decline(
    env: *const eval.ModelEnv,
    prog: *const gpu_ir.GpuProgram,
) ?[]const u8 {
    assert(env.frozen);
    assert(prog.vars.len > 0);
    const high_host = prog.host_regions.len > 0 and
        (env.actions.items.len >= gpu_lower.max_host_root_actions or
            prog.host_regions.len > gpu_lower.max_host_regions or
            prog.actions.len > plan.AotThresholds.host_rt_max_actions or
            prog.ops.len > plan.AotThresholds.host_rt_max_ops);
    if (high_host) return "JIT lowering budget exceeded (high-action host-runtime spec)";
    if (prog.actions.len > gpu_lower.max_total_branches or prog.ops.len > gpu_lower.max_total_ops)
        return "JIT lowering budget exceeded (IR graph size)";
    return null;
}

pub fn jit_pre_decline(
    env: *const eval.ModelEnv,
    opts: types.CheckOptions,
) ?[]const u8 {
    assert(env.frozen);
    assert(opts.workers >= 1);
    if (opts.record_graph) return "state-graph recording needs the default engine";
    if (opts.force_zero_fp or opts.fp_spill_threshold > 0 or opts.exact_keys)
        return "exact-key, spill, or zero-fp mode needs the default engine";
    if (env.any_shadowed_ops != 0) return "shadowed standard-library operators need default engine";
    return options_decline(opts) orelse env_decline(env);
}

pub fn options_decline(opts: types.CheckOptions) ?[]const u8 {
    assert(opts.workers >= 1);
    assert(opts.dump_traces.len <= 64);
    if (opts.simulate) return "-simulate is not compiled ahead of time";
    if (opts.dump_path != null or opts.dump_traces.len > 0 or opts.capture_graph_max > 0)
        return "state-graph and trace dumps need the default engine";
    if (opts.load_trace_path != null) return "-loadTrace needs the default engine";
    if (opts.por or opts.symbolic or opts.auto_symmetry or opts.prove)
        return "--por/--symbolic/--auto-symmetry/--prove need the default engine";
    if (opts.dfid_depth > 0 or opts.store_dir != null or opts.recover_dir != null or
        opts.checkpoint_dir != null or opts.checkpoint_mins > 0 or opts.checkpoint_levels > 0)
        return "-dfid/-store/-checkpoint/-recover need the default engine";
    if (opts.tier_mode != .auto) return "--tier forces a default-engine tier";
    if (opts.continue_on_error or opts.apply_view or opts.use_cache or opts.max_set_size > 0)
        return "-continue/-view/--cache/-maxSetSize need the default engine";
    return null;
}

fn env_decline(env: *const eval.ModelEnv) ?[]const u8 {
    assert(env.frozen);
    assert(env.cfg.invariants.items.len < std.math.maxInt(u32));
    const invalid = intern.invalid_id;
    if (env.cfg.spec_name == invalid and env.cfg.init_name == invalid)
        return "constant-only models need the default engine";
    if (env.var_count() == 0) return "a spec without variables needs the default engine";
    if (env.live_props.items.len != 0) return "temporal properties need the default engine";
    if (env.action_constraints.items.len != 0 or env.postconditions.items.len != 0 or
        env.cfg.postconditions.items.len != 0)
        return "ACTION_CONSTRAINT/POSTCONDITION need the default engine";
    if (env.view != null) return if (env.symmetry != null)
        "SYMMETRY + VIEW need the default engine"
    else
        "VIEW needs the default engine";
    if (env.possible.items.len != 0 or env.rl_reward != null)
        return "POSSIBLE/RL_REWARD need the default engine";
    return null;
}

test "aot_compact: mode selection, sizing, and transition byte footprints" {
    const t = std.testing;
    if (comptime is_wasm_or_freestanding) return;
    // MCBakery: 24b -> dense_bitmap (2 MiB).
    const m_bak = select_initial_mode(1, 24, 655_200, false);
    try t.expectEqual(TabMode.dense_bitmap, m_bak);
    try t.expectEqual(@as(u64, 2 * 1024 * 1024), tab_words(m_bak, 1 << 24, 1, 24) * 8);

    // MCKVSSafetySmall: 31b -> exact_u32 (32 MiB at 2^23 slots).
    const m_kvs = select_initial_mode(1, 31, 1, false);
    try t.expectEqual(TabMode.exact_u32, m_kvs);
    try t.expectEqual(@as(u64, 32 * 1024 * 1024), tab_words(m_kvs, 1 << 23, 1, 31) * 8);

    // MCBoulanger: 51b -> starts u64_lanes, jumps 2^22 (32 MiB) -> 2^24 quotient_u32 (64 MiB).
    const m_bou = select_initial_mode(1, 51, 1, false);
    try t.expectEqual(TabMode.u64_lanes, m_bou);
    const gp_bou = plan_grow(.u64_lanes, 1 << 22, 2, 1, 51, 0, true);
    try t.expectEqual(TabMode.quotient_u32, gp_bou.mode);
    try t.expectEqual(@as(u64, 1 << 24), gp_bou.slots);
    try t.expectEqual(@as(u64, 64 * 1024 * 1024), tab_words(gp_bou.mode, gp_bou.slots, 1, 51) * 8);

    // PaxosCommit: L=4, 178b -> fp128 (75% load -> 2^21 fits 1.57M in 32 MiB).
    const m_pax = select_initial_mode(4, 178, 1, false);
    try t.expectEqual(TabMode.fp128, m_pax);
    try t.expectEqual(@as(u64, 1_572_864), grow_limit(m_pax, 1 << 21, 4));
    try t.expectEqual(@as(u64, 32 * 1024 * 1024), tab_words(m_pax, 1 << 21, 4, 178) * 8);

    // SlushMedium: L=2 -> fp128 jumps 2^21 (32 MiB) -> 2^23 fp_quot64 (64 MiB), 2^24 (128 MiB).
    const gp_slu = plan_grow(.fp128, 1 << 21, 2, 2, 96, 0, true);
    try t.expectEqual(TabMode.fp_quot64, gp_slu.mode);
    try t.expectEqual(@as(u64, 1 << 23), gp_slu.slots);
    try t.expectEqual(@as(u64, 64 * 1024 * 1024), tab_words(gp_slu.mode, gp_slu.slots, 2, 96) * 8);
    try t.expectEqual(@as(u64, 128 * 1024 * 1024), tab_words(.fp_quot64, 1 << 24, 2, 96) * 8);
}
