//! Shared BFS checker types: replay bindings, staging frames and store-error codes.
const ast = @import("ast.zig");
const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const disk_store = @import("disk_store.zig");
const eval = @import("eval.zig");
const fpset_mod = @import("general_bfs_fpset.zig");
const intern = @import("intern.zig");
const plan = @import("plan.zig");
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");
const ValueId = value.ValueId;
const ModelEnv = eval.ModelEnv;
const none = value.none;
const invalid = intern.invalid_id;
const no_parent = fpset_mod.no_parent;

const general_bfs = @import("general_bfs.zig");
const BfsError = general_bfs.BfsError;

/// Content identity of a loaded model for checkpoint recovery, mirroring the result cache's
/// Stage 1 key (`cache.zig`): every interned string (so each `StrId` stands for its text),
/// the full AST of every loaded module (root, EXTENDS, INSTANCE and library modules, with
/// every definition body and ASSUME), and the parsed configuration (constant values and
/// overrides, INIT/NEXT/INVARIANT/PROPERTY/CONSTRAINT names). Editing an invariant body, a
/// constant value, or an imported operator changes it. The worker count and on-disk options
/// (`-workers`, `-store`, `-dfid`) never enter it, so a resume may use a different worker count.
pub fn content_signature(env: *const ModelEnv) u64 {
    assert(env.frozen);
    assert(env.store.modules.items.len > 0);
    var h = std.hash.Wyhash.init(0x636b_7074_636f_6e74);
    const pool = env.strings;
    const n_str = pool.count();
    h.update(std.mem.asBytes(&n_str));
    var sid: u32 = 0;
    while (sid < n_str) : (sid += 1) {
        const text = pool.get(sid);
        const len: u32 = @intCast(text.len);
        h.update(std.mem.asBytes(&len));
        h.update(text);
    }
    hash_struct_lists(&h, ast.AstStore, env.store);
    hash_struct_lists(&h, ast.CfgSpec, env.cfg);
    return h.final();
}

/// Hashes every field of `obj` field-by-field (never raw struct bytes, so padding is ignored):
/// list fields element-wise with their length, scalar fields with `std.hash.autoHash`.
pub fn hash_struct_lists(h: *std.hash.Wyhash, T: type, obj: *const T) void {
    comptime assert(@typeInfo(T) == .@"struct");
    const st = @typeInfo(T).@"struct";
    comptime assert(st.field_names.len > 0);
    inline for (st.field_names, st.field_types) |fname, ftype| {
        const fv = @field(obj, fname);
        if (comptime @typeInfo(ftype) == .@"struct" and @hasField(ftype, "items")) {
            hash_list_items(h, fv.items);
        } else {
            // Pointers would hash addresses, which differ between the saving and resuming run.
            comptime assert(@typeInfo(ftype) != .pointer);
            std.hash.autoHash(h, fv);
        }
    }
}

pub fn hash_list_items(h: *std.hash.Wyhash, items: anytype) void {
    const E = @typeInfo(@TypeOf(items)).pointer.child;
    comptime assert(@typeInfo(@TypeOf(items)).pointer.size == .slice);
    const len: u64 = items.len;
    assert(len <= std.math.maxInt(u32));
    h.update(std.mem.asBytes(&len));
    if (comptime E == u32) {
        h.update(std.mem.sliceAsBytes(items));
        return;
    }
    for (items) |it| std.hash.autoHash(h, it);
}

/// Re-executing an effectful transition may change its successors or repeat a side effect.
pub fn needs_retained_trace(env: *const ModelEnv) bool {
    assert(env.frozen);
    assert(env.root_module < env.store.modules.items.len);
    if (env.compiled.parallel_safe) return false;
    const count = comptime blk: {
        var n: usize = 0;
        for (stdlib.table) |entry| {
            if (entry.info.kind == .impure and entry.info.id != .assert_op and
                entry.info.id != .assert_eq) n += 1;
        }
        break :blk n;
    };
    comptime assert(count > 0);
    var blocked: [count]intern.StrId = @splat(invalid);
    var n_blocked: usize = 0;
    inline for (stdlib.table) |entry| {
        if (entry.info.kind == .impure and entry.info.id != .assert_op and
            entry.info.id != .assert_eq)
        {
            if (env.strings.lookup(entry.name)) |id| {
                blocked[n_blocked] = id;
                n_blocked += 1;
            }
        }
    }
    if (n_blocked == 0) return false;
    const active = blocked[0..n_blocked];
    for (env.store.nodes.items) |node| {
        const name = switch (node) {
            .ident => |n| n.name,
            .apply => |n| n.op_name,
            else => continue,
        };
        assert(name != invalid);
        if (std.mem.indexOfScalar(intern.StrId, active, name) != null) return true;
    }
    return false;
}

/// Keep the original expansion's closures alive when its rejected row will be used by ALIAS.
pub const ReplayBindings = struct {
    cells: @FieldType(ModelEnv, "cells") = .empty,
    scopes: @FieldType(ModelEnv, "scopes") = .empty,
    lazy_fns: @FieldType(ModelEnv, "lazy_fns") = .empty,

    pub fn save(self: *ReplayBindings, gpa: std.mem.Allocator, env: *const ModelEnv) BfsError!void {
        assert(env.frozen);
        assert(env.frames.items.len == 0);
        try self.cells.appendSlice(gpa, env.cells.items[env.cells_frozen..]);
        try self.scopes.appendSlice(gpa, env.scopes.items[env.scopes_frozen..]);
        try self.lazy_fns.appendSlice(gpa, env.lazy_fns.items[env.lazy_frozen..]);
    }

    pub fn restore(self: *const ReplayBindings, env: *ModelEnv) void {
        assert(env.cells.items.len == env.cells_frozen);
        assert(env.scopes.items.len == env.scopes_frozen);
        assert(env.lazy_fns.items.len == env.lazy_frozen);
        env.cells.appendSliceAssumeCapacity(self.cells.items);
        env.scopes.appendSliceAssumeCapacity(self.scopes.items);
        env.lazy_fns.appendSliceAssumeCapacity(self.lazy_fns.items);
    }

    pub fn deinit(self: *ReplayBindings, gpa: std.mem.Allocator) void {
        assert(self.cells.items.len == 0 or self.cells.items[0].name != invalid);
        assert(self.scopes.items.len == 0 or self.scopes.items[0].root != invalid);
        self.cells.deinit(gpa);
        self.scopes.deinit(gpa);
        self.lazy_fns.deinit(gpa);
    }
};

pub const worker_spin_limit: u32 = plan.GeneralThresholds.worker_spin_limit;
pub const parallel_frontier_min_default: u32 = plan.GeneralThresholds.parallel_frontier_min_default;
pub const parallel_packed_level_min: u32 = plan.GeneralThresholds.parallel_packed_level_min;
pub const parallel_packed_spawn_min: u32 = plan.GeneralThresholds.parallel_packed_spawn_min;
pub const parallel_packed_large_frontier: u32 =
    plan.GeneralThresholds.parallel_packed_large_frontier;
pub const parallel_packed_large_level: u32 = plan.GeneralThresholds.parallel_packed_large_level;
pub const parallel_commit_min_staged: usize = plan.GeneralThresholds.parallel_commit_min_staged;
pub const relaxed_narrow_streak_min: u32 = plan.GeneralThresholds.relaxed_narrow_streak_min;
pub const relaxed_narrow_per_worker: u32 = plan.GeneralThresholds.relaxed_narrow_per_worker;
pub const relaxed_min_states: u32 = plan.GeneralThresholds.relaxed_min_states;
pub const relaxed_max_entry_states: u32 = plan.GeneralThresholds.relaxed_max_entry_states;
pub const relaxed_min_vm_steps: u64 = plan.GeneralThresholds.relaxed_min_vm_steps;

pub const PendingSucc = struct {
    ordinal: u32,
    ai: i32,
    old_id: u32,
    fp_slot: u32 = no_parent,
    fp: value.Fp128,
    acc: value.Fp128,
    best_perm: u32,
    row_start: u32,
    view_val: ValueId,
    canon_start: u32,
};

pub const PackedPendingSucc = struct {
    ordinal: u32,
    ai: i32,
    old_id: u32 = no_parent,
    fp_slot: u32,
    row_start: u32,
    has_local_leaf: bool,
    fp: value.Fp128,
    acc: value.Fp128,
};

pub const PackedOldEdge = struct {
    to: u32,
    ai: i32,
};

pub const PendingParent = struct {
    sid: u32,
    gen_count: u32,
    succ_start: u32,
    succ_len: u32,
    old_start: u32 = 0,
    old_len: u32 = 0,
    por_ample: bool = false,
};

pub const ChunkMeta = struct {
    worker_id: u16 = 0,
    parent_start: u32 = 0,
    parent_count: u32 = 0,
    won_count: u32 = 0,
    gen_count: u64 = 0,
    dst_offset: u32 = 0,
    edge_count: u32 = 0,
    edge_offset: usize = 0,
};

pub const StageSlot = struct {
    val: ValueId = none,
    epoch: u32 = 0,
};

pub const StageFrame = struct {
    id: ValueId,
    src: ValueId = none,
    expanded: bool = false,
};

pub const PermFrame = struct {
    id: ValueId,
    src: ValueId = none,
    expanded: bool = false,
};

pub const max_flat_curr_stage: u32 = plan.GeneralThresholds.max_flat_curr_stage;
pub const ovf_winner_slot: u32 = no_parent - 1;
pub const special_winner_slot: u32 = no_parent - 2;

pub const WorkerThread = if (builtin.target.os.tag == .freestanding) void else std.Thread;

pub const PoolTask = enum(u8) {
    expand,
    dedup_disk,
    commit_count_packed,
    commit_scatter_packed,
    commit_count_packed_record,
    commit_scatter_record_states,
    commit_scatter_record_edges,
    rehash_fast_fps,
};

pub fn encode_store_err(err: disk_store.StoreError) u8 {
    assert(err != error.OutOfMemory);
    const code: u8 = switch (err) {
        error.CorruptChunk => 1,
        error.BadMagic => 2,
        error.TruncatedStream => 3,
        error.CorruptData => 4,
        error.SignatureMismatch => 5,
        error.Unsupported => 6,
        error.IoError => 7,
        error.OutOfMemory => unreachable,
    };
    assert(code >= 1);
    assert(code <= 7);
    return code;
}

pub fn decode_store_err(code: u8) disk_store.StoreError {
    assert(code >= 1);
    assert(code <= 7);
    return switch (code) {
        1 => error.CorruptChunk,
        2 => error.BadMagic,
        3 => error.TruncatedStream,
        4 => error.CorruptData,
        5 => error.SignatureMismatch,
        6 => error.Unsupported,
        else => error.IoError,
    };
}

pub fn maybe_reset_packed_scratch_env(env: *ModelEnv) void {
    assert(env.frozen);
    assert(env.pool.empty_set != none);
    if (env.pool.scratch_count() >= plan.GeneralThresholds.scratch_reset_min or
        env.cells.items.len > env.cells_frozen or
        env.scopes.items.len > env.scopes_frozen or
        env.lazy_fns.items.len > env.lazy_frozen or
        env.lazy_state_vals.items.len > env.lazy_vals_frozen or
        env.pool.scratch_lazy_end > 0 or
        env.pool.scratch_rewind_depth > 0 or
        env.pool.err_msg.items.len > 0 or
        env.memo.len > 0 or
        env.scratch_op_memo.len > 0 or
        env.frames.items.len > 0 or
        env.eval_marks.items.len > 0 or
        env.goals.items.len > 0 or
        env.cdot_extra_generated > 0)
    {
        env.reset_scratch();
    }
}

pub const FastConSlot = struct {
    slot: u16,
    pred_row: u16,
};
