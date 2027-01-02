//! Initial-state seeding into the Metal visited set and frontier (parity with `gpu_sim`).

const std = @import("std");
const assert = std.debug.assert;
const gpu_ir = @import("gpu_ir.zig");
const gpu_sim = @import("gpu_sim.zig");
const types = @import("types.zig");
const WordVal = gpu_ir.WordVal;
const GpuProgram = gpu_ir.GpuProgram;
const GpuRunResult = gpu_sim.GpuRunResult;
const mbufs = @import("gpu_metal_bufs.zig");
const mwords = @import("gpu_metal_words.zig");

const MetalBuffers = mbufs.MetalBuffers;
const buf_as = mbufs.buf_as;
const dense_bitmap_claim = mwords.dense_bitmap_claim;
const insert_visited_quotient = mwords.insert_visited_quotient;
const insert_visited_slot = mwords.insert_visited_slot;
const store_word_at = mwords.store_word_at;

/// Exact BFS level-boundary snapshot seeded into Metal/HIP visited table and frontier.
pub const HandoffSeed = struct {
    visited_words: []const WordVal,
    frontier_words: []const WordVal,
    prior_generated: u64,
    prior_distinct: u64,
    init_generated: u64,
    init_distinct: u64,
    prior_depth: u32,
    prior_peak_frontier: u32,
    handoff_complete_level: bool = true,
    expect_unique_visited: bool = true,
    visited_already_canonical: bool = false,
};

threadlocal var active_handoff_seed: ?*const HandoffSeed = null;

pub fn set_handoff_seed(hs: ?*const HandoffSeed) ?*const HandoffSeed {
    const prev = active_handoff_seed;
    active_handoff_seed = hs;
    assert(active_handoff_seed == hs);
    assert(hs == null or hs.?.visited_words.len <= gpu_ir.max_init_states * 64);
    return prev;
}

pub fn get_handoff_seed() ?*const HandoffSeed {
    const cur = active_handoff_seed;
    assert(cur == active_handoff_seed);
    assert(cur == null or cur.?.prior_generated >= cur.?.prior_distinct or
        !cur.?.handoff_complete_level);
    return cur;
}

/// Validates protocol invariants on a level-boundary handoff seed before seeding the GPU.
pub fn validate_handoff_seed(hs: *const HandoffSeed) bool {
    assert(hs.prior_depth < std.math.maxInt(u32));
    assert(hs.prior_peak_frontier <= std.math.maxInt(u32));
    if (!hs.handoff_complete_level) return false;
    if (hs.visited_words.len == 0 or hs.frontier_words.len == 0) return false;
    if (hs.frontier_words.len > hs.visited_words.len) return false;
    if (hs.prior_distinct != hs.visited_words.len) return false;
    if (hs.prior_generated < hs.prior_distinct) return false;
    if (hs.init_distinct > hs.init_generated or hs.init_distinct > hs.prior_distinct) return false;
    return true;
}

fn insert_metal_visited_word(
    prog: *const GpuProgram,
    bufs: *const MetalBuffers,
    p_ptr: [*]u8,
    s_ptr: [*]u8,
    mask: usize,
    dense_words: []u32,
    key: WordVal,
) ?bool {
    assert(bufs.table_pow2 >= 8);
    assert(mask == (@as(usize, 1) << bufs.table_pow2) - 1);
    return switch (bufs.mode) {
        .dense_bitmap => dense_bitmap_claim(dense_words, prog.total_bits, @truncate(key[0])),
        .quotient_u32 => insert_visited_quotient(prog.total_bits, bufs.table_pow2, p_ptr, key[0]),
        .hash => insert_visited_slot(
            prog.word_kind,
            prog.hash_layout.strategy,
            p_ptr,
            s_ptr,
            mask,
            key,
        ),
    };
}

fn copy_and_verify_handoff_frontier(
    prog: *const GpuProgram,
    bufs: *MetalBuffers,
    hs: *const HandoffSeed,
    p_ptr: [*]u8,
    s_ptr: [*]u8,
    mask: usize,
    dense_words: []u32,
    res: *GpuRunResult,
) bool {
    assert(hs.frontier_words.len > 0);
    assert(hs.frontier_words.len <= bufs.frontier_cap);
    const f_ptr = buf_as([*]u8, bufs.frontier_a);
    for (hs.frontier_words, 0..) |fst, idx| {
        const fkey = gpu_sim.canonicalize_key(prog, fst) catch {
            record_init_violation(prog, res, .runtime_bail, .runtime_error, fst, null);
            return false;
        };
        const fresh = insert_metal_visited_word(
            prog,
            bufs,
            p_ptr,
            s_ptr,
            mask,
            dense_words,
            fkey,
        ) orelse {
            record_init_violation(prog, res, .table_full, .runtime_error, fst, null);
            return false;
        };
        if (fresh) {
            record_init_violation(prog, res, .runtime_bail, .runtime_error, fst, null);
            return false;
        }
        store_word_at(prog.word_kind, f_ptr, idx, fst);
    }
    return true;
}

fn seed_handoff_visited_words(
    prog: *const GpuProgram,
    bufs: *const MetalBuffers,
    hs: *const HandoffSeed,
    p_ptr: [*]u8,
    s_ptr: [*]u8,
    mask: usize,
    dense_words: []u32,
    res: *GpuRunResult,
) bool {
    assert(hs.visited_words.len > 0);
    assert(bufs.table_pow2 >= 8);
    for (hs.visited_words) |st| {
        const key = if (hs.visited_already_canonical)
            st
        else
            gpu_sim.canonicalize_key(prog, st) catch {
                record_init_violation(prog, res, .runtime_bail, .runtime_error, st, null);
                return false;
            };
        const fresh = insert_metal_visited_word(
            prog,
            bufs,
            p_ptr,
            s_ptr,
            mask,
            dense_words,
            key,
        ) orelse {
            record_init_violation(prog, res, .table_full, .runtime_error, st, null);
            return false;
        };
        if (!fresh and hs.expect_unique_visited) {
            record_init_violation(prog, res, .runtime_bail, .runtime_error, st, null);
            return false;
        }
    }
    return true;
}

/// Seeds a complete-level CPU snapshot into the Metal visited set and frontier without
/// re-evaluating `Init`, `CONSTRAINT`, or invariants (already verified on CPU).
pub fn seed_handoff_into_metal(
    prog: *const GpuProgram,
    bufs: *MetalBuffers,
    hs: *const HandoffSeed,
    res: *GpuRunResult,
) u32 {
    assert(bufs.table_pow2 >= 8);
    assert(res.status == .ok);
    if (!validate_handoff_seed(hs)) {
        record_init_violation(prog, res, .runtime_bail, .runtime_error, gpu_ir.word_zero, null);
        return 0;
    }
    if (hs.frontier_words.len > bufs.frontier_cap) {
        const f0 = hs.frontier_words[0];
        record_init_violation(prog, res, .frontier_overflow, .runtime_error, f0, null);
        return 0;
    }
    const p_ptr = buf_as([*]u8, bufs.vis_primary);
    const s_ptr = buf_as([*]u8, bufs.vis_slots);
    const mask: usize = (@as(usize, 1) << bufs.table_pow2) - 1;
    const dense_words: []u32 = if (bufs.mode == .dense_bitmap)
        buf_as([*]u32, bufs.vis_primary)[0..gpu_ir.dense_visited_words(prog.total_bits)]
    else
        &.{};
    if (!seed_handoff_visited_words(prog, bufs, hs, p_ptr, s_ptr, mask, dense_words, res)) {
        return 0;
    }
    if (!copy_and_verify_handoff_frontier(prog, bufs, hs, p_ptr, s_ptr, mask, dense_words, res)) {
        return 0;
    }
    res.generated = hs.prior_generated;
    res.distinct = hs.prior_distinct;
    res.init_generated = hs.init_generated;
    res.init_distinct = hs.init_distinct;
    res.depth = hs.prior_depth;
    res.peak_frontier = @max(hs.prior_peak_frontier, @as(u32, @intCast(hs.frontier_words.len)));
    return @intCast(hs.frontier_words.len);
}

pub fn record_init_violation(
    prog: *const GpuProgram,
    res: *GpuRunResult,
    kind: gpu_sim.GpuViolationKind,
    status: types.CheckStatus,
    state: WordVal,
    inv_idx: ?u32,
) void {
    assert(status != .ok);
    assert(kind != .none);
    res.status = status;
    res.violation = kind;
    res.violation_state = state;
    res.violation_inv_idx = inv_idx;
    if (inv_idx) |idx| {
        if (idx < prog.invariants.len) res.violated_name = prog.invariants[idx].name;
    }
}

fn seed_dense_u32_fast(
    prog: *const GpuProgram,
    bufs: *MetalBuffers,
    res: *GpuRunResult,
) u32 {
    assert(bufs.mode == .dense_bitmap);
    assert(prog.word_kind == .w32);
    assert(prog.constraints == null);
    assert(prog.constraints_fast == null);
    assert(prog.view == null);
    const f_u32 = buf_as([*]u32, bufs.frontier_a);
    const words = buf_as([*]u32, bufs.vis_primary)[0..gpu_ir.dense_visited_words(prog.total_bits)];
    const shift: u5 = @intCast(prog.total_bits);
    var count: u32 = 0;
    for (prog.init_states) |st| {
        res.generated += 1;
        const k: u32 = @truncate(st[0]);
        if ((k >> shift) != 0) {
            record_init_violation(prog, res, .table_full, .runtime_error, st, null);
            return count;
        }
        const idx: usize = k >> 5;
        const bit: u32 = @as(u32, 1) << @intCast(k & 31);
        if ((words[idx] & bit) == 0) {
            words[idx] |= bit;
            res.distinct += 1;
            f_u32[count] = k;
            count += 1;
        }
    }
    return count;
}

pub fn seed_check_invs(prog: *const GpuProgram, st: WordVal, res: *GpuRunResult) bool {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(res.status == .ok);
    const inv = gpu_sim.check_init_invariants(prog, st) catch {
        record_init_violation(prog, res, .runtime_bail, .runtime_error, st, null);
        return false;
    };
    if (inv) |idx| {
        record_init_violation(prog, res, .invariant, .invariant, st, idx);
        return false;
    }
    return true;
}

pub const InitStep = enum { emit, skip, abort };

/// Checks `CONSTRAINT`, canonicalizes `st`, and returns whether to insert `key_out`.
pub fn filter_init_state(
    prog: *const GpuProgram,
    st: WordVal,
    res: *GpuRunResult,
    key_out: *WordVal,
) InitStep {
    assert(res.status == .ok);
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    res.generated += 1;
    const allowed = gpu_sim.check_constraints(prog, st) catch {
        record_init_violation(prog, res, .runtime_bail, .runtime_error, st, null);
        return .abort;
    };
    if (!allowed) return if (seed_check_invs(prog, st, res)) .skip else .abort;
    key_out.* = gpu_sim.canonicalize_key(prog, st) catch {
        record_init_violation(prog, res, .runtime_bail, .runtime_error, st, null);
        return .abort;
    };
    return .emit;
}

/// Seeds initial states identically to `gpu_sim`: checks `CONSTRAINT`, canonicalizes visited
/// keys (`VIEW`), inserts into `vis_primary`/`vis_slots`, and checks all invariants before BFS.
pub fn seed_init_into_metal(
    prog: *const GpuProgram,
    bufs: *MetalBuffers,
    res: *GpuRunResult,
) u32 {
    assert(active_handoff_seed != null or prog.init_states.len <= bufs.frontier_cap);
    assert(bufs.table_pow2 >= 8);
    if (active_handoff_seed) |hs| return seed_handoff_into_metal(prog, bufs, hs, res);
    defer {
        res.init_generated = res.generated;
        res.init_distinct = res.distinct;
    }
    if (bufs.mode == .dense_bitmap and prog.word_kind == .w32 and
        prog.constraints == null and prog.constraints_fast == null and
        prog.view == null and prog.invariants.len == 0)
    {
        return seed_dense_u32_fast(prog, bufs, res);
    }
    const kind = prog.word_kind;
    const f_ptr = buf_as([*]u8, bufs.frontier_a);
    const p_ptr = buf_as([*]u8, bufs.vis_primary);
    const s_ptr = buf_as([*]u8, bufs.vis_slots);
    const mask: usize = (@as(usize, 1) << bufs.table_pow2) - 1;
    const dense_words: []u32 = if (bufs.mode == .dense_bitmap)
        buf_as([*]u32, bufs.vis_primary)[0..gpu_ir.dense_visited_words(prog.total_bits)]
    else
        &.{};
    var count: u32 = 0;
    for (prog.init_states) |st| {
        var key: WordVal = undefined;
        switch (filter_init_state(prog, st, res, &key)) {
            .emit => {},
            .skip => continue,
            .abort => return count,
        }
        const ins = insert_metal_visited_word(
            prog,
            bufs,
            p_ptr,
            s_ptr,
            mask,
            dense_words,
            key,
        );
        const fresh = ins orelse {
            record_init_violation(prog, res, .table_full, .runtime_error, st, null);
            return count;
        };
        if (!fresh) continue;
        res.distinct += 1;
        if (!seed_check_invs(prog, st, res)) return count;
        store_word_at(kind, f_ptr, count, st);
        count += 1;
    }
    return count;
}
