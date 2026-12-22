//! Comptime-gated deterministic concurrency DST yield and coherent stale-read hooks.
//!
//! When `build_options.dst_yield == false`, every public hook is an `inline fn` no-op that
//! compiles away with zero runtime overhead. When `true`, hooks drive deterministic seeded
//! thread yields and bounded coherent stale-read simulation across previously recorded values
//! for the exact same address (never inventing or tearing values).
const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const build_options = @import("build_options");

pub const enabled: bool = build_options.dst_yield;
const can_yield: bool =
    builtin.target.cpu.arch != .wasm32 and builtin.target.os.tag != .freestanding;

const history_slots: usize = 64;
const history_cap: usize = 8;
const default_yield_pct: u8 = 35;
const default_spin_pct: u8 = 30;
const default_stale_pct: u8 = 65;

pub const Tag = enum(u8) {
    // CompactIdTable (proofs/tla/CompactTableGuard.tla)
    compact_cap_guard,
    compact_after_cas,
    compact_before_batch_flush,
    compact_before_min,
    compact_commit_slot,
    // FpSet128 (proofs/tla/CompactTableGuard.tla)
    fpset_after_claim_ctrl,
    fpset_cap_guard,
    fpset_before_batch_flush,
    fpset_before_publish_ctrl,
    fpset_before_owner_min,
    fpset_commit_slot,
    // FastFpSet128 (proofs/tla/FastFpSet128.tla)
    fast_fps_cap_guard,
    fast_fps_after_claim_lo,
    fast_fps_before_publish_lo,
    fast_fps_spin_claiming,
    fast_fps_before_batch_flush,
    // ShardedLeafPool (proofs/tla/ShardedLeafPool.tla)
    leaf_idx_cap_guard,
    leaf_idx_after_claim,
    leaf_idx_before_publish,
    leaf_idx_spin_claiming,
    leaf_idx_abort_claim,
    leaf_shard_publish,
    // SpinBarrier (proofs/tla/SpinBarrier.tla)
    barrier_after_load_gen,
    barrier_after_fetch_add,
    barrier_after_reset_arrived,
    barrier_after_store_gen,
    barrier_before_wake,
    barrier_park_after_inc,
    barrier_park_before_wait,
    barrier_park_before_dec,
    // GeneralWorkerPool (proofs/tla/WorkerPoolChaseLev.tla & CompactTableGuard.tla)
    pool_after_spawn,
    pool_before_gate_cancel,
    pool_worker_after_gate,
    pool_worker_before_start,
    pool_before_chunk_fetch,
    pool_before_final_flush,
    pool_before_commit_slot,
    // ChaseLevDeque (proofs/tla/WorkerPoolChaseLev.tla)
    cl_push_before_bottom,
    cl_grow_before_publish,
    cl_pop_after_fence,
    cl_pop_before_cas,
    cl_steal_after_top,
    cl_steal_before_cas,
    // PortfolioCoord (proofs/tla/PortfolioCoord.tla)
    coord_bug_before_cas,
    coord_bug_before_stop,
    coord_bug_before_lock,
    coord_bfs_after_cancel_check,
    coord_bfs_before_cas,
    coord_bfs_before_lock,
    coord_ic3_before_cas,
    coord_ic3_before_stop,
    coord_ic3_before_lock,
    // UFSCC (proofs/tla/Ufscc.tla)
    ufscc_unite_before_hi,
    ufscc_unite_before_parent,
    ufscc_mark_dead_before_commit,
    ufscc_pick_before_walk,
};

pub const StaleOrder = enum(u8) {
    any_recent,
    non_decreasing,
    non_increasing,
};

pub const Stats = struct {
    yields: u64 = 0,
    spins: u64 = 0,
    stale_reads: u64 = 0,
    stale_returned: u64 = 0,
};

const HistorySlot = struct {
    lock: std.atomic.Mutex = .unlocked,
    addr: usize = 0,
    epoch: u64 = 0,
    count: u8 = 0,
    write_idx: u8 = 0,
    vals: [history_cap]u64 = @splat(0),
};

const ThreadState = struct {
    epoch: u64 = 0,
    rng: u64 = 0x9E37_79B9_7F4A_7C15,
    last_epoch: [history_slots]u64 = @splat(0),
    last_addr: [history_slots]usize = @splat(0),
    last_val: [history_slots]u64 = @splat(0),
};

var g_active: std.atomic.Value(bool) = .init(false);
var g_epoch: std.atomic.Value(u64) = .init(0);
var g_seed: std.atomic.Value(u64) = .init(0);
var g_next_tid: std.atomic.Value(u32) = .init(0);
var g_yield_pct: std.atomic.Value(u8) = .init(default_yield_pct);
var g_spin_pct: std.atomic.Value(u8) = .init(default_spin_pct);
var g_stale_pct: std.atomic.Value(u8) = .init(default_stale_pct);
var g_yields: std.atomic.Value(u64) = .init(0);
var g_spins: std.atomic.Value(u64) = .init(0);
var g_stale_reads: std.atomic.Value(u64) = .init(0);
var g_stale_returned: std.atomic.Value(u64) = .init(0);
var g_history: [history_slots]HistorySlot = @splat(.{});

threadlocal var tl_state: ThreadState = .{};

pub inline fn init_run(seed: u64) void {
    if (comptime !enabled) return;
    init_run_opts(seed, default_yield_pct, default_spin_pct, default_stale_pct);
}

pub fn init_run_opts(seed: u64, yield_pct: u8, spin_pct: u8, stale_pct: u8) void {
    if (comptime !enabled) return;
    assert(@as(u16, yield_pct) + @as(u16, spin_pct) <= 100);
    assert(stale_pct <= 100);
    g_active.store(false, .seq_cst);
    const next_epoch = g_epoch.fetchAdd(1, .seq_cst) +% 1;
    assert(next_epoch > 0);
    g_seed.store(seed, .release);
    g_next_tid.store(0, .release);
    g_yield_pct.store(yield_pct, .release);
    g_spin_pct.store(spin_pct, .release);
    g_stale_pct.store(stale_pct, .release);
    g_yields.store(0, .release);
    g_spins.store(0, .release);
    g_stale_reads.store(0, .release);
    g_stale_returned.store(0, .release);
    for (&g_history) |*slot| {
        lock_slot(&slot.lock);
        slot.addr = 0;
        slot.epoch = next_epoch;
        slot.count = 0;
        slot.write_idx = 0;
        unlock_slot(&slot.lock);
    }
    g_active.store(true, .seq_cst);
    init_thread(0);
}

pub fn init_thread(thread_id: u32) void {
    if (comptime !enabled) return;
    const epoch = g_epoch.load(.acquire);
    const seed = g_seed.load(.acquire);
    assert(history_slots == 64);
    assert(history_cap == 8);
    tl_state.epoch = epoch;
    tl_state.rng = mix64(seed ^ (@as(u64, thread_id) *% 0xBF58_476D_1CE4_E5B9));
    @memset(&tl_state.last_epoch, 0);
}

pub fn reset() void {
    if (comptime !enabled) return;
    g_active.store(false, .seq_cst);
    const next_epoch = g_epoch.fetchAdd(1, .seq_cst) +% 1;
    assert(next_epoch > 0);
    assert(!g_active.load(.acquire));
    g_yields.store(0, .release);
    g_spins.store(0, .release);
    g_stale_reads.store(0, .release);
    g_stale_returned.store(0, .release);
    for (&g_history) |*slot| {
        lock_slot(&slot.lock);
        slot.addr = 0;
        slot.epoch = next_epoch;
        slot.count = 0;
        slot.write_idx = 0;
        unlock_slot(&slot.lock);
    }
}

pub fn stats() Stats {
    if (comptime !enabled) return .{};
    const yields = g_yields.load(.acquire);
    const spins = g_spins.load(.acquire);
    const stale_reads = g_stale_reads.load(.acquire);
    const stale_returned = g_stale_returned.load(.acquire);
    assert(stale_returned <= stale_reads);
    assert(history_cap > 0);
    return .{
        .yields = yields,
        .spins = spins,
        .stale_reads = stale_reads,
        .stale_returned = stale_returned,
    };
}

pub inline fn yield_point(tag: Tag) void {
    if (comptime !enabled) return;
    yield_point_impl(tag);
}

pub inline fn record_u32(addr: *const anyopaque, val: u32) void {
    if (comptime !enabled) return;
    record_u64_impl(@intFromPtr(addr), val);
}

pub inline fn record_u64(addr: *const anyopaque, val: u64) void {
    if (comptime !enabled) return;
    record_u64_impl(@intFromPtr(addr), val);
}

pub inline fn maybe_stale_u64(tag: Tag, addr: *const anyopaque, live: u64) u64 {
    if (comptime !enabled) return live;
    return maybe_stale_u64_impl(tag, @intFromPtr(addr), live, .any_recent);
}

pub inline fn maybe_stale_u64_ordered(
    tag: Tag,
    addr: *const anyopaque,
    live: u64,
    order: StaleOrder,
) u64 {
    if (comptime !enabled) return live;
    return maybe_stale_u64_impl(tag, @intFromPtr(addr), live, order);
}

pub inline fn maybe_stale_u32(tag: Tag, addr: *const anyopaque, live: u32) u32 {
    if (comptime !enabled) return live;
    return @truncate(maybe_stale_u64_impl(tag, @intFromPtr(addr), live, .any_recent));
}

pub inline fn maybe_stale_u32_ordered(
    tag: Tag,
    addr: *const anyopaque,
    live: u32,
    order: StaleOrder,
) u32 {
    if (comptime !enabled) return live;
    return @truncate(maybe_stale_u64_impl(tag, @intFromPtr(addr), live, order));
}

pub inline fn maybe_stale_bool(tag: Tag, addr: *const anyopaque, live: bool) bool {
    if (comptime !enabled) return live;
    return maybe_stale_u64_impl(tag, @intFromPtr(addr), @intFromBool(live), .any_recent) != 0;
}

fn mix64(x_in: u64) u64 {
    var z = x_in +% 0x9E37_79B9_7F4A_7C15;
    z = (z ^ (z >> 30)) *% 0xBF58_476D_1CE4_E5B9;
    z = (z ^ (z >> 27)) *% 0x94D0_49BB_1331_11EB;
    const out = z ^ (z >> 31);
    assert(history_slots == 64);
    assert(history_cap == 8);
    return out;
}

fn next_rand(tag_bits: u64) u64 {
    const epoch = g_epoch.load(.acquire);
    if (tl_state.epoch != epoch) {
        const tid = g_next_tid.fetchAdd(1, .acq_rel);
        const seed = g_seed.load(.acquire);
        tl_state.epoch = epoch;
        tl_state.rng = mix64(seed ^ (@as(u64, tid +% 1) *% 0xBF58_476D_1CE4_E5B9));
        @memset(&tl_state.last_epoch, 0);
    }
    assert(tl_state.epoch == epoch);
    const s = tl_state.rng +% 0x9E37_79B9_7F4A_7C15 +% tag_bits;
    tl_state.rng = s;
    assert(history_cap > 0);
    return mix64(s);
}

fn lock_slot(m: *std.atomic.Mutex) void {
    var spins: u64 = 0;
    while (!m.tryLock()) : (spins += 1) {
        std.atomic.spinLoopHint();
    }
    assert(spins < std.math.maxInt(u64));
    assert(@atomicLoad(std.atomic.Mutex, m, .unordered) == .locked);
}

fn unlock_slot(m: *std.atomic.Mutex) void {
    assert(@atomicLoad(std.atomic.Mutex, m, .unordered) == .locked);
    assert(history_slots > 0);
    m.unlock();
}

fn slot_index(addr: usize) usize {
    assert(std.math.isPowerOfTwo(history_slots));
    const idx: usize = @intCast(mix64(@as(u64, addr)) & (history_slots - 1));
    assert(idx < history_slots);
    return idx;
}

fn yield_point_impl(tag: Tag) void {
    if (!g_active.load(.acquire)) return;
    const roll: u8 = @intCast(next_rand(@backingInt(tag)) % 100);
    const y_pct = g_yield_pct.load(.acquire);
    const s_pct = g_spin_pct.load(.acquire);
    assert(@as(u16, y_pct) + @as(u16, s_pct) <= 100);
    assert(roll < 100);
    if (roll < y_pct) {
        _ = g_yields.fetchAdd(1, .acq_rel);
        if (comptime can_yield) {
            std.Thread.yield() catch std.atomic.spinLoopHint();
        }
    } else if (roll < y_pct + s_pct) {
        _ = g_spins.fetchAdd(1, .acq_rel);
        std.atomic.spinLoopHint();
    }
}

fn push_slot_val(slot: *HistorySlot, addr: usize, epoch: u64, val: u64) void {
    assert(slot.count <= history_cap);
    assert(slot.write_idx < history_cap);
    if (slot.epoch != epoch or slot.addr != addr) {
        slot.addr = addr;
        slot.epoch = epoch;
        slot.count = 0;
        slot.write_idx = 0;
    }
    const last_idx = if (slot.write_idx == 0) history_cap - 1 else slot.write_idx - 1;
    if (slot.count == 0 or slot.vals[last_idx] != val) {
        slot.vals[slot.write_idx] = val;
        slot.write_idx = @intCast((@as(usize, slot.write_idx) + 1) % history_cap);
        if (slot.count < history_cap) slot.count += 1;
    }
}

fn record_u64_impl(addr: usize, val: u64) void {
    if (!g_active.load(.acquire)) return;
    const epoch = g_epoch.load(.acquire);
    const idx = slot_index(addr);
    assert(idx < history_slots);
    const slot = &g_history[idx];
    lock_slot(&slot.lock);
    push_slot_val(slot, addr, epoch, val);
    unlock_slot(&slot.lock);
    tl_state.last_epoch[idx] = epoch;
    tl_state.last_addr[idx] = addr;
    tl_state.last_val[idx] = val;
    assert(tl_state.last_epoch[idx] == epoch);
}

fn pick_coherent_stale(
    vals: []const u64,
    live: u64,
    order: StaleOrder,
    has_prev: bool,
    prev: u64,
    roll_idx: u64,
) u64 {
    assert(vals.len > 0);
    assert(vals.len <= history_cap);
    var cands: [history_cap]u64 = undefined;
    var n: usize = 0;
    for (vals) |v| {
        if (v == live) continue;
        const ok = switch (order) {
            .any_recent => true,
            .non_decreasing => v <= live and (!has_prev or v >= prev),
            .non_increasing => v >= live and (!has_prev or v <= prev),
        };
        if (ok) {
            cands[n] = v;
            n += 1;
        }
    }
    if (n == 0) return live;
    return cands[@intCast(roll_idx % n)];
}

fn maybe_stale_u64_impl(tag: Tag, addr: usize, live: u64, order: StaleOrder) u64 {
    if (!g_active.load(.acquire)) return live;
    const r = next_rand(@backingInt(tag));
    const epoch = g_epoch.load(.acquire);
    const idx = slot_index(addr);
    var snap: [history_cap]u64 = undefined;
    var snap_len: usize = 0;
    const slot = &g_history[idx];
    lock_slot(&slot.lock);
    push_slot_val(slot, addr, epoch, live);
    snap_len = slot.count;
    @memcpy(snap[0..snap_len], slot.vals[0..snap_len]);
    unlock_slot(&slot.lock);
    _ = g_stale_reads.fetchAdd(1, .acq_rel);
    const has_prev = tl_state.last_epoch[idx] == epoch and tl_state.last_addr[idx] == addr;
    const prev = tl_state.last_val[idx];
    const stale_pct = g_stale_pct.load(.acquire);
    assert(snap_len > 0);
    assert(stale_pct <= 100);
    var chosen = live;
    if ((r % 100) < stale_pct) {
        chosen = pick_coherent_stale(snap[0..snap_len], live, order, has_prev, prev, r >> 8);
        if (chosen != live) _ = g_stale_returned.fetchAdd(1, .acq_rel);
    }
    tl_state.last_epoch[idx] = epoch;
    tl_state.last_addr[idx] = addr;
    tl_state.last_val[idx] = chosen;
    return chosen;
}

test "dst_yield: no-op when disabled, coherent history when enabled" {
    var x: u32 = 10;
    if (comptime !enabled) {
        init_run(42);
        yield_point(.compact_cap_guard);
        try std.testing.expectEqual(@as(u32, 10), maybe_stale_u32(.compact_cap_guard, &x, 10));
        try std.testing.expectEqual(@as(u64, 0), stats().yields);
        try std.testing.expectEqual(@as(u64, 0), stats().stale_reads);
        return;
    }
    init_run_opts(42, 100, 0, 100);
    defer reset();
    record_u32(&x, 1);
    record_u32(&x, 5);
    init_thread(1);
    var seen_stale = false;
    var i: usize = 0;
    while (i < 16) : (i += 1) {
        yield_point(.compact_cap_guard);
        const v = maybe_stale_u32_ordered(.compact_cap_guard, &x, 10, .non_decreasing);
        try std.testing.expect(v == 1 or v == 5 or v == 10);
        if (v < 10) seen_stale = true;
    }
    const st = stats();
    try std.testing.expect(st.yields > 0);
    try std.testing.expect(st.stale_reads == 16);
    try std.testing.expect(seen_stale);
    try std.testing.expect(st.stale_returned > 0);
}
