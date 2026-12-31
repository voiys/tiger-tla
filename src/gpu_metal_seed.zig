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
    assert(prog.init_states.len <= bufs.frontier_cap);
    assert(bufs.table_pow2 >= 8);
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
        const ins = switch (bufs.mode) {
            .dense_bitmap => dense_bitmap_claim(dense_words, prog.total_bits, @truncate(key[0])),
            .quotient_u32 => insert_visited_quotient(
                prog.total_bits,
                bufs.table_pow2,
                p_ptr,
                key[0],
            ),
            .hash => insert_visited_slot(kind, prog.hash_layout.strategy, p_ptr, s_ptr, mask, key),
        };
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
