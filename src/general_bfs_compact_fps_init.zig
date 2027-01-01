//! No-promote packed Init using `FpSet128` + early packed JIT when `CompactIdTable` cannot fit.
//!
//! Avoids permanent `arenas[0]` compound promotion and un-JIT'd Init invariant loops for
//! large-Init record-mode models (`MCBinarySearch`, `YoYoAllGraphs`) rejected by `CompactIdTable`.
const build_options = @import("build_options");
const std = @import("std");
const assert = std.debug.assert;
const fast_fpset_mod = @import("general_bfs_fast_fpset.zig");
const fpset_mod = @import("general_bfs_fpset.zig");
const gb_checker = @import("general_bfs_checker.zig");
const gb_compact_init = @import("general_bfs_compact_init.zig");
const gb_sym_util = @import("general_bfs_sym_util.zig");
const general_bfs = @import("general_bfs.zig");
const packed_row = @import("packed_row.zig");

const BfsError = general_bfs.BfsError;
const Checker = gb_checker.Checker;
const Failure = gb_sym_util.Failure;
const FpSet128 = fpset_mod.FpSet128;
const LeafId = packed_row.LeafId;

pub const min_packed_fps_inits: usize = 128;

pub const PackedFpsInitOutcome = union(enum) {
    fallback,
    ready,
    finished: Failure,
};

pub fn try_init_packed_fps_inits(ck: *Checker, total: usize) BfsError!PackedFpsInitOutcome {
    assert(ck.head == 0);
    assert(!ck.packed_active);
    if (total < min_packed_fps_inits or ck.n == 0 or ck.n > packed_row.max_vars) return .fallback;
    if (!ck.record or ck.frontier != null) return .fallback;
    var schema = (try gb_compact_init.infer_init_schema(ck, total)) orelse return .fallback;
    errdefer schema.deinit(ck.gpa);
    schema.view_var_mask = (try ck.resolve_view_var_mask()) orelse {
        schema.deinit(ck.gpa);
        return .fallback;
    };
    return pack_and_check_fps_inits(ck, &schema, total);
}

fn pack_and_check_fps_inits(
    ck: *Checker,
    schema: *packed_row.PackedSchema,
    total: usize,
) BfsError!PackedFpsInitOutcome {
    assert(schema.active);
    assert(total >= min_packed_fps_inits);
    var leaves: packed_row.PackedLeafPool = .empty;
    errdefer leaves.deinit(ck.gpa);
    var store = packed_row.PackedRowStore.init(schema.total_slots, schema.has_raw_slots);
    errdefer store.deinit(ck.gpa);
    if ((try gb_compact_init.pack_all_init_rows(ck, schema, &leaves, &store, total)) == null) {
        store.deinit(ck.gpa);
        leaves.deinit(ck.gpa);
        schema.deinit(ck.gpa);
        return .fallback;
    }
    const min_cap: u64 = @max(@as(u64, total) * 2, 1024);
    const cap = std.math.ceilPowerOfTwo(u64, min_cap) catch return error.OutOfMemory;
    var fresh = try FpSet128.init_mode(ck.gpa, cap, true);
    var fps_moved = false;
    errdefer if (!fps_moved) fresh.deinit(ck.gpa);
    try ck.parent.ensureUnusedCapacity(ck.gpa, total);
    try ck.level.ensureUnusedCapacity(ck.gpa, total);
    try ck.act.ensureUnusedCapacity(ck.gpa, total);
    try ck.inits.ensureUnusedCapacity(ck.gpa, total);
    try ck.record_curr_accs.ensureUnusedCapacity(ck.gpa, total);
    ck.packed_schema = schema.*;
    schema.* = .empty;
    ck.packed_leaves = leaves;
    leaves = .empty;
    ck.packed_all = store;
    store = .empty;
    ck.packed_active = true;
    ck.record_accs_first = 0;
    ck.state_accs.clearAndFree(ck.gpa);
    ck.fps.deinit(ck.gpa);
    ck.fps = fresh;
    fps_moved = true;
    try init_tables_and_jit(ck);
    if (try dedup_fps_init_loop(ck, total)) |f| return .{ .finished = f };
    gb_compact_init.release_scratch_arena(ck);
    return .ready;
}

fn init_tables_and_jit(ck: *Checker) BfsError!void {
    assert(ck.packed_active);
    assert(ck.record);
    const saved_count = ck.packed_all.count;
    ck.packed_all.count = 0;
    defer ck.packed_all.count = saved_count;
    ck.pure_state_constraints_only = ck.compute_pure_state_constraints_only();
    try ck.init_packed_tables();
    ck.packed_inv_read_mask = ck.compute_packed_inv_read_mask();
    if (comptime build_options.enable_jit) {
        if (!ck.packed_code.jit_tried and ck.live_obs == null) {
            try ck.packed_code.ensure_jit(
                ck.gpa,
                &ck.env.compiled,
                &ck.env.pool,
                &ck.packed_schema,
            );
        }
    }
}

fn dedup_fps_init_loop(ck: *Checker, total: usize) BfsError!?Failure {
    assert(ck.packed_active);
    assert(ck.packed_all.count == total);
    const flags = gb_compact_init.init_check_flags(ck);
    var slot_buf: [packed_row.max_flat_slots]LeafId = undefined;
    var unique: u32 = 0;
    for (0..total) |k| {
        ck.generated += 1;
        ck.init_generated += 1;
        if (ck.depth == 0) ck.depth = 1;
        const row_slots = ck.packed_all.read_row(@intCast(k), &slot_buf);
        const acc = packed_row.slot_fp_full(&ck.packed_schema, &ck.packed_leaves, row_slots);
        const fp = fast_fpset_mod.mix128(acc);
        if ((try ck.fps.put(ck.gpa, fp, unique)) != null) continue;
        const id = unique;
        gb_compact_init.append_unique_init_meta(ck, id, k, row_slots);
        ck.record_curr_accs.appendAssumeCapacity(acc);
        unique += 1;
        if (!flags.need_checks) continue;
        if (try gb_compact_init.check_unique_init_row(
            ck,
            id,
            k,
            unique,
            row_slots,
            flags.has_on_init,
        )) |f| return f;
    }
    gb_compact_init.shrink_row_store(&ck.packed_all, unique);
    ck.sync_stats(1);
    return null;
}
