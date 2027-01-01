//! No-promote packed init for compact record-mode BFS (`general_bfs_compact_rec.zig`).
const std = @import("std");
const assert = std.debug.assert;
const fpset_mod = @import("general_bfs_fpset.zig");
const frontier_mod = @import("general_bfs_frontier.zig");
const packed_row = @import("packed_row.zig");
const value = @import("value.zig");
const gb_checker = @import("general_bfs_checker.zig");
const gb_ck_checks = @import("general_bfs_ck_checks.zig");
const gb_compact_tbl = @import("general_bfs_compact_tbl.zig");
const gb_sym_util = @import("general_bfs_sym_util.zig");
const general_bfs = @import("general_bfs.zig");

const BfsError = general_bfs.BfsError;
const Checker = gb_checker.Checker;
const CompactIdTable = gb_compact_tbl.CompactIdTable;
const Failure = gb_sym_util.Failure;
const FpSet128 = fpset_mod.FpSet128;
const Frontier = frontier_mod.Frontier;
const LeafId = packed_row.LeafId;
const ValueId = value.ValueId;
const no_parent = fpset_mod.no_parent;

pub const InitOutcome = union(enum) {
    fallback,
    ready,
    finished: Failure,
};

pub fn release_scratch_arena(ck: *Checker) void {
    assert(ck.env.frozen);
    assert(ck.env.frames.items.len == 0);
    ck.env.reset_scratch();
    Frontier.release_arena(&ck.env.pool.arenas[1], ck.env.gpa);
    ck.rows.clearAndFree(ck.env.gpa);
}

pub fn infer_init_schema(ck: *Checker, total: usize) BfsError!?packed_row.PackedSchema {
    assert(total > 0);
    assert(ck.n > 0);
    assert(ck.n <= packed_row.max_vars);
    const schema = packed_row.PackedSchema.infer_from_inits_ext(
        ck.gpa,
        &ck.env.pool,
        ck.rows.items[0 .. total * ck.n],
        ck.n,
        &ck.env.compiled.var_subset_univ,
        &ck.packed_var_max_depth,
    ) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return null,
    };
    if (!schema.active) {
        if (ck.packed_restarts > 0) ck.packed_disabled = true;
        return null;
    }
    return schema;
}

pub fn try_init_compact_table(
    ck: *Checker,
    total: usize,
    out_tbl: *CompactIdTable,
) BfsError!InitOutcome {
    assert(total > 0);
    assert(ck.n > 0);
    assert(ck.n <= packed_row.max_vars);
    if (total > gb_compact_tbl.max_state_id) return .fallback;
    var schema = (try infer_init_schema(ck, total)) orelse return .fallback;
    errdefer schema.deinit(ck.gpa);
    if (!gb_compact_tbl.can_fit_slots(schema.total_slots)) {
        schema.deinit(ck.gpa);
        return .fallback;
    }
    schema.view_var_mask = (try ck.resolve_view_var_mask()).?;
    return pack_and_activate_inits(ck, &schema, total, out_tbl);
}

fn pack_and_activate_inits(
    ck: *Checker,
    schema: *packed_row.PackedSchema,
    total: usize,
    out_tbl: *CompactIdTable,
) BfsError!InitOutcome {
    assert(schema.active);
    assert(total > 0);
    assert(total <= gb_compact_tbl.max_state_id);
    var leaves: packed_row.PackedLeafPool = .empty;
    errdefer leaves.deinit(ck.gpa);
    var store = packed_row.PackedRowStore.init(schema.total_slots, schema.has_raw_slots);
    errdefer store.deinit(ck.gpa);
    const max_val = (try pack_all_init_rows(ck, schema, &leaves, &store, total)) orelse {
        store.deinit(ck.gpa);
        leaves.deinit(ck.gpa);
        schema.deinit(ck.gpa);
        return .fallback;
    };
    var tbl = (try CompactIdTable.init_for_inits(
        ck.gpa,
        schema.total_slots,
        schema.has_raw_slots,
        max_val,
        @intCast(total),
    )) orelse {
        store.deinit(ck.gpa);
        leaves.deinit(ck.gpa);
        schema.deinit(ck.gpa);
        return .fallback;
    };
    errdefer tbl.deinit(ck.gpa);
    var tables_inited = false;
    if (try dedup_and_check_inits(ck, schema, &leaves, &store, &tbl, total, &tables_inited)) |f| {
        tbl.deinit(ck.gpa);
        return .{ .finished = f };
    }
    out_tbl.* = tbl;
    release_scratch_arena(ck);
    if (!tables_inited) try init_compact_tables_and_jit(ck, total, false);
    return .ready;
}

fn init_compact_tables_and_jit(ck: *Checker, total: usize, compile_jit: bool) BfsError!void {
    assert(ck.packed_active);
    assert(total > 0);
    ck.pure_state_constraints_only = ck.compute_pure_state_constraints_only();
    try ck.init_packed_tables();
    ck.packed_inv_read_mask = ck.compute_packed_inv_read_mask();
    if (compile_jit) {
        try ck.maybe_compile_jit(@intCast(total));
    }
}

pub fn pack_all_init_rows(
    ck: *Checker,
    schema: *const packed_row.PackedSchema,
    leaves: *packed_row.PackedLeafPool,
    store: *packed_row.PackedRowStore,
    total: usize,
) BfsError!?LeafId {
    assert(schema.active);
    assert(total > 0);
    const stride: usize = schema.total_slots;
    var slot_buf: [packed_row.max_flat_slots]LeafId = undefined;
    const dst = slot_buf[0..stride];
    var max_val: LeafId = 0;
    var k: usize = 0;
    while (k < total) : (k += 1) {
        const src = ck.rows.items[k * ck.n ..][0..ck.n];
        var vi: u16 = 0;
        while (vi < ck.n) : (vi += 1) {
            const st = schema.var_slot_start[vi];
            const cnt = schema.var_slot_count[vi];
            packed_row.pack_node_master(
                schema,
                leaves,
                ck.gpa,
                &ck.env.pool,
                schema.var_roots[vi],
                src[vi],
                dst[st..][0..cnt],
            ) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.ShapeMismatch, error.LeafTableFull, error.EvalFailed => return null,
            };
            const var_bit = @as(u64, 1) << @intCast(vi);
            var s: usize = st;
            while (s < st + cnt) : (s += 1) {
                const lid = dst[s];
                if (!schema.slot_is_raw[s] and (leaves.var_mask_of(lid) & var_bit) == 0) {
                    leaves.mark_var(lid, vi);
                }
                max_val = @max(max_val, lid);
            }
        }
        try store.append_row(ck.gpa, dst);
    }
    return max_val;
}

pub fn shrink_row_store(store: *packed_row.PackedRowStore, keep: u32) void {
    assert(keep <= store.count);
    assert(store.stride > 0);
    const total = @as(usize, keep) * store.stride;
    switch (store.width) {
        .w8 => store.b8.shrinkRetainingCapacity(total),
        .w16 => store.b16.shrinkRetainingCapacity(total),
        .w32 => store.b32.shrinkRetainingCapacity(total),
    }
    store.count = keep;
}

fn dedup_and_check_inits(
    ck: *Checker,
    schema: *packed_row.PackedSchema,
    leaves: *packed_row.PackedLeafPool,
    store: *packed_row.PackedRowStore,
    tbl: *CompactIdTable,
    total: usize,
    tables_inited: *bool,
) BfsError!?Failure {
    assert(schema.active);
    assert(store.count == total);
    var stub_fps = try FpSet128.init_mode(ck.gpa, 16, false);
    var fps_moved = false;
    errdefer if (!fps_moved) stub_fps.deinit(ck.gpa);
    stub_fps.compact_bytes = tbl.allocated_bytes();
    try ck.parent.ensureUnusedCapacity(ck.gpa, total);
    try ck.level.ensureUnusedCapacity(ck.gpa, total);
    try ck.act.ensureUnusedCapacity(ck.gpa, total);
    try ck.inits.ensureUnusedCapacity(ck.gpa, total);
    ck.packed_schema = schema.*;
    schema.* = .empty;
    ck.packed_leaves = leaves.*;
    leaves.* = .empty;
    ck.packed_all = store.*;
    store.* = .empty;
    ck.packed_active = true;
    ck.fps.deinit(ck.gpa);
    ck.fps = stub_fps;
    fps_moved = true;
    if (ck.env.invariants.items.len > 0 or ck.env.implied_inits.items.len > 0) {
        const saved_count = ck.packed_all.count;
        ck.packed_all.count = 0;
        defer ck.packed_all.count = saved_count;
        try init_compact_tables_and_jit(ck, total, true);
        tables_inited.* = true;
    }
    return dedup_init_loop(ck, tbl, total);
}

pub const InitCheckFlags = struct {
    has_on_init: bool,
    need_checks: bool,
};

pub inline fn init_check_flags(ck: *const Checker) InitCheckFlags {
    assert(ck.packed_active);
    assert(ck.record);
    const has_on_init = if (ck.hooks) |h| h.on_init_fn != null else false;
    const need_checks = has_on_init or ck.env.invariants.items.len > 0 or
        ck.env.implied_inits.items.len > 0;
    return .{ .has_on_init = has_on_init, .need_checks = need_checks };
}

pub fn append_unique_init_meta(
    ck: *Checker,
    id: u32,
    k: usize,
    row_slots: []const LeafId,
) void {
    assert(ck.packed_active);
    assert(id <= k);
    if (id < k) ck.packed_all.write_row(id, row_slots);
    ck.parent.appendAssumeCapacity(no_parent);
    ck.level.appendAssumeCapacity(1);
    ck.act.appendAssumeCapacity(-1);
    ck.inits.appendAssumeCapacity(id);
    ck.init_distinct += 1;
    ck.total_distinct += 1;
}

pub fn check_unique_init_row(
    ck: *Checker,
    id: u32,
    k: usize,
    unique: u32,
    row_slots: []const LeafId,
    has_on_init: bool,
) BfsError!?Failure {
    assert(ck.packed_active);
    assert(unique == id + 1);
    const n = ck.n;
    if (id < k and has_on_init) {
        @memcpy(ck.rows.items[id * n ..][0..n], ck.rows.items[k * n ..][0..n]);
    }
    const row_off = if (has_on_init) id * n else k * n;
    const saved_count = ck.packed_all.count;
    ck.packed_all.count = unique;
    const fail_opt = try initial_checks_compact(
        ck,
        id,
        ck.rows.items[row_off..][0..n],
        row_slots,
    );
    ck.packed_all.count = saved_count;
    if (fail_opt) |f| {
        shrink_row_store(&ck.packed_all, unique);
        return f;
    }
    return null;
}

fn dedup_init_loop(ck: *Checker, tbl: *CompactIdTable, total: usize) BfsError!?Failure {
    assert(ck.packed_active);
    assert(ck.packed_all.count == total);
    const flags = init_check_flags(ck);
    var slot_buf: [packed_row.max_flat_slots]LeafId = undefined;
    var unique: u32 = 0;
    var k: usize = 0;
    while (k < total) : (k += 1) {
        ck.generated += 1;
        ck.init_generated += 1;
        if (ck.depth == 0) ck.depth = 1;
        const row_slots = ck.packed_all.read_row(@intCast(k), &slot_buf);
        const key = tbl.encode_key(row_slots).?;
        if ((try tbl.put_serial(ck.gpa, key, unique)) == .hit) continue;
        const id = unique;
        append_unique_init_meta(ck, id, k, row_slots);
        unique += 1;
        if (!flags.need_checks) continue;
        if (try check_unique_init_row(ck, id, k, unique, row_slots, flags.has_on_init)) |f| {
            return f;
        }
    }
    shrink_row_store(&ck.packed_all, unique);
    ck.sync_stats(1);
    return null;
}

pub fn initial_checks_compact(
    ck: *Checker,
    id: u32,
    r: []const ValueId,
    row_slots: []const LeafId,
) BfsError!?Failure {
    assert(ck.packed_active);
    assert(r.len == ck.n);
    ck.sync_stats(1);
    if (ck.hooks) |h| {
        if (h.on_init_fn) |cb| {
            const all_rows = ck.rows.items[0 .. (@as(usize, id) + 1) * ck.n];
            if (try cb(h.ctx, id, r, all_rows, ck.n)) |hit| {
                if (hit == .violated) try promote_init_rows_for_hit(ck, all_rows);
                return try gb_ck_checks.initial_temporal_failure(ck, hit, id, r);
            }
        }
    }
    var which: usize = 0;
    const env = ck.env;
    if (env.invariants.items.len > 0) {
        var ictx = ck.make_pred_pctx(row_slots, null, null, &ck.packed_op_cache);
        const bad_p = ck.first_false_packed_master(
            env.invariants.items,
            env.compiled.invariants,
            ck.packed_code.inv_entries,
            &ictx,
            null,
            &Checker.PackedChanges.all,
            &which,
        ) catch |err| {
            const p = env.invariants.items[which];
            const at: Checker.Succ = .{ .sid = no_parent, .lvl = 1, .s = r, .t = r, .ai = -1 };
            return try ck.invariant_failure(err, p, at, true);
        };
        if (bad_p) |p| {
            var f = try ck.violation(.invariant, p, id, r, -1, 0);
            f.initial_violation = true;
            f.violated_inv_idx = @intCast(which);
            return f;
        }
    }
    if (env.implied_inits.items.len == 0) return null;
    const bad_p = ck.first_false(env.implied_inits.items, r, null, &which) catch |err| {
        return try ck.spec_eval_failure(err, "Evaluating a property failed.\n", no_parent, r, -1);
    };
    if (bad_p) {
        var f = try ck.violation(.property, env.implied_inits.items[which], id, r, -1, 0);
        f.initial_violation = true;
        return f;
    }
    return null;
}

fn promote_init_rows_for_hit(ck: *Checker, all_rows: []const ValueId) BfsError!void {
    assert(ck.packed_active);
    assert(all_rows.len == @as(usize, ck.total_distinct) * ck.n);
    try ck.states.ensureTotalCapacity(ck.gpa, all_rows.len);
    for (all_rows) |v| {
        const pv = ck.env.pool.promote(v) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => unreachable,
        };
        ck.states.appendAssumeCapacity(pv);
    }
}
