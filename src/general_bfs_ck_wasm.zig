//! Compact `wasm32` Checker initialization, cleanup, and dead-subsystem stubs.
//!
//! Eliminates large zero-heavy `.rodata` struct-default templates (`Checker`, `DirectSym`,
//! `PackedSymPlan`, `WorkerOpCache`, `VmExec`) via in-place zeroing + sentinel writes, and
//! comptime-gates disk-store, checkpoint, POR, and multi-worker paths out of `wasm32` builds.
const std = @import("std");
const assert = std.debug.assert;
const disk_store = @import("disk_store.zig");
const eval = @import("eval.zig");
const fpset_mod = @import("general_bfs_fpset.zig");
const frontier_mod = @import("general_bfs_frontier.zig");
const general_ir = @import("general_ir.zig");
const intern = @import("intern.zig");
const mem_util = @import("mem_util.zig");
const packed_row = @import("packed_row.zig");
const plan = @import("plan.zig");
const types = @import("types.zig");
const value = @import("value.zig");

const gb_checker = @import("general_bfs_checker.zig");
const gb_common = @import("general_bfs_common.zig");
const gb_dsym = @import("general_bfs_dsym.zig");
const gb_pool = @import("general_bfs_pool.zig");
const gb_psym = @import("general_bfs_psym.zig");
const gb_sym_util = @import("general_bfs_sym_util.zig");
const general_bfs = @import("general_bfs.zig");

const Checker = gb_checker.Checker;
const BfsError = general_bfs.BfsError;
const FpSet128 = general_bfs.FpSet128;
const Frontier = frontier_mod.Frontier;
const GeneralWorkerPool = gb_pool.GeneralWorkerPool;
const ModelEnv = eval.ModelEnv;
const PackedGraph = general_bfs.PackedGraph;
const TemporalHooks = general_bfs.TemporalHooks;
const ValueId = value.ValueId;
const Failure = gb_sym_util.Failure;
const InitFpCfg = Checker.InitFpCfg;
const PorC3Result = Checker.PorC3Result;
const none = value.none;
const no_parent = fpset_mod.no_parent;
const disk_seen_id = fpset_mod.disk_seen_id;
const needs_retained_trace = gb_common.needs_retained_trace;

/// Repairs empty-slice pointers, `ArrayList`, and `EpochMap` fields inside a zero-filled struct
/// so non-null slice pointer alignment and `EpochMap.epoch == 1` invariants hold without `.rodata`.
fn fix_struct_fields(ptr: anytype, comptime descend: anytype) void {
    const T = @typeInfo(@TypeOf(ptr)).pointer.child;
    comptime assert(@typeInfo(T) == .@"struct");
    comptime assert(@sizeOf(T) > 0);
    const info = @typeInfo(T).@"struct";
    inline for (info.field_names, info.field_types) |name, FT| {
        if (@sizeOf(FT) == 0) continue;
        if (FT == std.mem.Allocator or FT == general_ir.VmExec or FT == FpSet128 or
            FT == plan.MemAccountant or FT == packed_row.WorkerOpCache or
            FT == types.CheckOptions) continue;
        const fp = &@field(ptr, name);
        switch (@typeInfo(FT)) {
            .pointer => |pi| {
                if (pi.size == .slice) fp.* = &.{};
            },
            .array => |ai| {
                switch (@typeInfo(ai.child)) {
                    .pointer => |pi| if (pi.size == .slice) {
                        for (fp) |*elem| elem.* = &.{};
                    },
                    .@"struct" => if (@hasField(ai.child, "items") and
                        @hasField(ai.child, "capacity"))
                    {
                        for (fp) |*elem| elem.* = .empty;
                    },
                    else => {},
                }
            },
            .@"struct" => |si| {
                if (si.layout != .auto) continue;
                if (@hasField(FT, "items") and @hasField(FT, "capacity")) {
                    fp.* = .empty;
                } else if (@hasField(FT, "slots") and @hasField(FT, "epoch") and
                    @hasField(FT, "mask"))
                {
                    fp.* = .empty;
                } else if (@TypeOf(descend) != @TypeOf(null)) {
                    descend(fp);
                }
            },
            else => {},
        }
    }
}

fn fix_slices_depth3(ptr: anytype) void {
    comptime assert(@typeInfo(@TypeOf(ptr)) == .pointer);
    comptime assert(@sizeOf(@typeInfo(@TypeOf(ptr)).pointer.child) > 0);
    fix_struct_fields(ptr, null);
}

fn fix_slices_depth2(ptr: anytype) void {
    comptime assert(@typeInfo(@TypeOf(ptr)) == .pointer);
    comptime assert(@sizeOf(@typeInfo(@TypeOf(ptr)).pointer.child) > 0);
    fix_struct_fields(ptr, fix_slices_depth3);
}

fn fix_slices_depth1(ptr: anytype) void {
    comptime assert(@typeInfo(@TypeOf(ptr)) == .pointer);
    comptime assert(@sizeOf(@typeInfo(@TypeOf(ptr)).pointer.child) > 0);
    fix_struct_fields(ptr, fix_slices_depth2);
}

fn fix_empty_slices(ptr: anytype) void {
    comptime assert(@typeInfo(@TypeOf(ptr)) == .pointer);
    comptime assert(@sizeOf(@typeInfo(@TypeOf(ptr)).pointer.child) > 0);
    fix_struct_fields(ptr, fix_slices_depth1);
}

fn init_frontier_in_place(dst: *?Frontier) void {
    assert(dst.* == null);
    dst.* = @as(Frontier, undefined);
    const front = &dst.*.?;
    @memset(std.mem.asBytes(front), 0);
    fix_empty_slices(front);
    front.level = 1;
    assert(front.level == 1);
}

fn init_checker_defaults(self: *Checker, ms: u3) void {
    assert(ms <= 7);
    @memset(std.mem.asBytes(self), 0);
    fix_empty_slices(self);
    @memset(&self.packed_var_max_depth, packed_row.max_shape_depth);
    self.packed_schema.view_var_mask = std.math.maxInt(u64);
    self.pending_leaves.cur_epoch = 1;
    self.packed_code.jit.buf.batch_tramp_off = general_ir.invalid_pc;
    self.last_edge_from = no_parent;
    @memset(&self.direct_sym.elem_strs, intern.invalid_id);
    self.direct_sym.orbit_level_epoch = 1;
    self.direct_sym.orbit_parent_sid = no_parent;
    self.direct_sym.term_local_epoch = 1;
    self.history.parent = none;
    self.history.sample = none;
    self.history.sid = none;
    self.next_live_check = plan.GeneralThresholds.next_live_check;
    self.next_live_gen = plan.GeneralThresholds.next_live_gen;
    self.live_interval_ms = plan.GeneralThresholds.live_interval_ms;
    self.parallel_min_frontier = gb_common.parallel_frontier_min_default;
    self.packed_inv_read_mask = std.math.maxInt(u64);
    @memset(&self.dense_slot_rc, general_ir.invalid_u16);
    self.mem = plan.MemAccountant.init(plan.default_mem_cap_bytes);
    self.vm.init_in_place(ms);
    assert(self.last_edge_from == no_parent);
    assert(self.vm.except_var == general_ir.invalid_u16);
}

pub fn init_in_place(
    self: *Checker,
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    opts: types.CheckOptions,
    record: bool,
    keep_rows: bool,
    hooks: ?TemporalHooks,
) BfsError!void {
    assert(env.frozen);
    assert(env.var_count() <= std.math.maxInt(u16));
    var possible_hits: std.ArrayList(u64) = .empty;
    errdefer possible_hits.deinit(gpa);
    if (env.possible.items.len > 0) {
        try possible_hits.resize(gpa, env.possible.items.len);
        @memset(possible_hits.items, 0);
    }
    const exact = opts.exact_keys;
    const save_ids = record or exact or hooks != null;
    const iterate = !record and hooks == null and opts.iterate_depths();
    const retain_rows = record or keep_rows or exact or hooks != null or iterate or
        needs_retained_trace(env);
    const fps = try FpSet128.init_mode(gpa, 1 << 12, save_ids);
    const ms = general_ir.VmExec.memo_shift_for_workers(@max(opts.workers, 1), opts.fp_mem_mib > 0);
    init_checker_defaults(self, ms);
    self.gpa = gpa;
    self.env = env;
    self.opts = opts;
    self.n = env.var_count();
    self.record = record;
    self.hooks = hooks;
    self.possible_hits = possible_hits;
    self.fps = fps;
    if (!retain_rows) init_frontier_in_place(&self.frontier);
    @import("general_bfs_smt_preserve.zig").init(self);
    assert(self.metadata_valid());
}

/// Frees `DirectSym` allocations without emitting the 27 KiB `DirectSym = .{}` `.rodata` copy.
fn deinit_direct_sym_wasm(ds: *gb_dsym.DirectSym, gpa: std.mem.Allocator) void {
    assert(ds.block_count <= gb_sym_util.max_sym_blocks);
    assert(ds.elem_count <= general_bfs.max_sym_elems);
    ds.lazy.deinit(gpa);
    ds.memo.deinit(gpa);
    ds.support.deinit(gpa);
    mem_util.deinit_fields(ds, gpa);
    if (ds.orbit_slots.len > 0) gpa.free(ds.orbit_slots);
    if (ds.orbit_fps.len > 0) gpa.free(ds.orbit_fps);
    if (ds.term_cache_keys.len > 0) gpa.free(ds.term_cache_keys);
    if (ds.term_cache_lo.len > 0) gpa.free(ds.term_cache_lo);
    if (ds.term_cache_hi.len > 0) gpa.free(ds.term_cache_hi);
}

/// Frees `PackedSymPlan` allocations without emitting the 5.8 KiB `PackedSymPlan = .{}` copy.
fn deinit_packed_sym_wasm(ps: *gb_psym.PackedSymPlan, gpa: std.mem.Allocator) void {
    assert(ps.m <= gb_sym_util.max_small_group);
    assert(ps.synced_leaves <= ps.leaf_orbs.items.len);
    inline for (&.{
        "node_meta_off",
        "key_is_sym",
        "key_fps",
        "univ_off",
        "univ_has_sym",
        "univ_is_sym",
        "univ_fps",
        "slot_perm_lo",
        "slot_perm_hi",
        "slot_orb_basis",
        "slot_orb_idx",
        "bit_perm_lo",
        "bit_perm_hi",
    }) |f| {
        if (@field(ps, f).len > 0) gpa.free(@field(ps, f));
    }
    if (ps.view) |view| {
        for (view.bits) |bits| gpa.free(bits);
        gpa.destroy(view);
    }
    if (ps.general) |gen| gen.deinit(gpa);
    mem_util.deinit_fields(ps, gpa);
}

pub fn deinit(self: *Checker) void {
    assert(self.metadata_valid());
    assert(self.head <= self.count());
    const gpa = self.gpa;
    if (self.frontier) |*front| front.deinit(self.env, gpa);
    self.vm.deinit(gpa);
    self.perm_memo.deinit(gpa);
    mem_util.deinit_fields_except(self, gpa, &.{ "rows", "acts", "perms" });
    deinit_direct_sym_wasm(&self.direct_sym, gpa);
    deinit_packed_sym_wasm(&self.packed_sym, gpa);
    if (self.bsgs) |*group| group.deinit();
    self.rows.deinit(self.env.gpa);
    self.acts.deinit(self.env.gpa);
    for (self.perms.items) |*m| m.deinit(gpa);
    self.perms.deinit(gpa);
    inline for (&.{
        "leaf_pred_cache",
        "shared_imp_memo",
        "packed_code",
        "packed_dispatch",
        "packed_type_cache",
        "leaf_range_cache",
        "packed_schema",
        "pending_leaves",
        "packed_leaves",
        "packed_all",
        "fast_fps",
        "fps",
    }) |f| @field(self, f).deinit(gpa);
    inline for (&.{
        "fast_con_slots",
        "recent_fps",
        "dense_bits",
        "dense_flat_table",
    }) |f| if (@field(self, f).len > 0) gpa.free(@field(self, f));
    for (&self.dense_rc_elems) |*sl| if (sl.len > 0) gpa.free(sl.*);
    for (&self.dense_ord_rows) |*r| r.deinit(gpa);
}

pub fn release_search_scratch(self: *Checker) void {
    assert(self.metadata_valid());
    assert(self.head <= self.count());
    const gpa = self.gpa;
    inline for (&.{
        "fps",
        "leaf_pred_cache",
        "shared_imp_memo",
        "packed_code",
        "packed_dispatch",
        "packed_type_cache",
        "leaf_range_cache",
    }) |f| @field(self, f).deinit(gpa);
    inline for (&.{
        "spill_id_buf",
        "exact_id_buf",
        "outdeg",
        "state_accs",
        "record_curr_accs",
        "record_next_accs",
        "expand_row",
        "packed_rows",
    }) |f| @field(self, f).clearAndFree(gpa);
    if (self.fast_con_slots.len > 0) {
        gpa.free(self.fast_con_slots);
        self.fast_con_slots = &.{};
    }
    self.fast_con_mask = packed_row.slot_mask_empty;
    self.fast_constraints_only = false;
    self.vm.inv_memo_model = null;
}

pub inline fn init_fp_cfg(
    gpa: std.mem.Allocator,
    env: *const ModelEnv,
    opts: types.CheckOptions,
    retain_rows: bool,
    save_ids: bool,
) BfsError!InitFpCfg {
    assert(env.frozen);
    assert(opts.workers >= 1);
    _ = gpa;
    _ = retain_rows;
    _ = save_ids;
    return .{};
}

pub inline fn has_spilled_fps(self: *const Checker) bool {
    assert(self.metadata_valid());
    assert(self.disk_fp == null);
    return false;
}

pub fn spill_hot_fps(self: *Checker) disk_store.StoreError!void {
    assert(self.fp_spill_limit == 0);
    assert(self.disk_fp == null);
    unreachable;
}

pub fn put_fp(
    self: *Checker,
    fp: value.Fp128,
    id: u32,
    check_disk: bool,
) disk_store.StoreError!?u32 {
    assert(self.fps.groups.len == self.fps.group_mask + 1);
    assert(id < disk_seen_id);
    _ = check_disk;
    return try self.fps.put(self.gpa, fp, id);
}

pub fn append_trace_rec(
    self: *Checker,
    parent: u32,
    ordinal: u32,
    act: i32,
) disk_store.StoreError!void {
    assert(self.total_distinct < disk_seen_id);
    assert(self.trace_log == null);
    _ = act;
    self.parent.appendAssumeCapacity(parent);
    if (self.frontier != null and parent != no_parent) {
        self.step.appendAssumeCapacity(ordinal);
    }
    self.total_distinct += 1;
    assert(self.parent.items.len == self.total_distinct);
}

pub fn get_trace_rec(
    self: *const Checker,
    sid: u32,
) disk_store.StoreError!disk_store.TraceRec {
    assert(sid < self.count());
    assert(self.metadata_valid());
    if (self.frontier != null and sid >= self.init_distinct) {
        const slot: usize = @intCast(sid - self.init_distinct);
        return .{
            .parent = self.parent.items[sid],
            .ordinal = self.step.items[slot],
            .step_act = 0,
        };
    }
    return .{ .parent = self.parent.items[sid], .ordinal = 0, .step_act = 0 };
}

pub fn load_row(
    self: *Checker,
    id: u32,
    buf: *[packed_row.max_vars]ValueId,
) disk_store.StoreError![]const ValueId {
    assert(id < self.count());
    assert(self.disk_rows == null);
    _ = buf;
    return self.row(id);
}

pub inline fn model_signature(self: *const Checker) u64 {
    assert(self.env.frozen);
    assert(self.n == self.env.var_count());
    return 0;
}

pub inline fn maybe_save_checkpoint(self: *Checker, completed_lvl: u32) BfsError!?Failure {
    assert(self.metadata_valid());
    assert(completed_lvl >= 1);
    return null;
}

pub fn reset_partial_ckpt(self: *Checker) void {
    assert(self.count() == 0);
    assert(self.n == self.env.var_count());
    unreachable;
}

pub fn load_checkpoint(self: *Checker, dir: []const u8) BfsError!?Failure {
    assert(dir.len > 0);
    assert(self.count() == 0);
    return .{
        .status = .config_error,
        .message = try self.gpa.dupe(u8, "Checkpoint recovery is unavailable in WASM."),
    };
}

pub fn check_por_c3(
    self: *Checker,
    sid: u32,
    lvl: u32,
    level_end: u32,
    cur: []const ValueId,
) BfsError!PorC3Result {
    assert(!self.por_plan.active());
    assert(sid < level_end);
    _ = lvl;
    _ = cur;
    unreachable;
}

pub fn commit_por_ample(
    self: *Checker,
    sid: u32,
    lvl: u32,
    level_end: u32,
    cur: []const ValueId,
) BfsError!?Failure {
    assert(!self.por_plan.active());
    assert(sid < level_end);
    _ = lvl;
    _ = cur;
    unreachable;
}

pub fn expand_por(self: *Checker, sid: u32, lvl: u32, level_end: u32) BfsError!?Failure {
    assert(!self.por_plan.active());
    assert(sid < level_end);
    _ = lvl;
    unreachable;
}

pub fn verify_retained_por_trace(self: *Checker, ids: []const u32, f: Failure) BfsError!void {
    assert(!self.por_plan.active());
    assert(ids.len > 0);
    _ = f;
    unreachable;
}

pub fn take_disk_row_graph(self: *Checker, n: u32, out: *PackedGraph) void {
    assert(self.disk_rows == null);
    assert(n == self.count());
    _ = out;
    unreachable;
}

pub fn materialize_disk_rows_into(
    self: *Checker,
    n: u32,
    out_rows: *std.ArrayList(ValueId),
) BfsError!void {
    assert(self.disk_rows == null);
    assert(n == self.count());
    _ = out_rows;
    unreachable;
}

pub fn run_parallel_level_packed(
    self: *Checker,
    batch_end: u32,
    level_end: u32,
    lvl: u32,
    deadlock: bool,
) BfsError!?Failure {
    assert(batch_end <= level_end);
    assert(lvl >= 1);
    _ = self;
    _ = deadlock;
    unreachable;
}

pub fn run_parallel_level(
    self: *Checker,
    batch_end: u32,
    level_end: u32,
    lvl: u32,
    deadlock: bool,
) BfsError!?Failure {
    assert(batch_end <= level_end);
    assert(lvl >= 1);
    _ = self;
    _ = deadlock;
    unreachable;
}

pub fn run_relaxed_bfs(
    self: *Checker,
    level_end: u32,
    lvl: u32,
    deadlock: bool,
) BfsError!?Failure {
    assert(level_end <= self.count());
    assert(lvl >= 1);
    _ = deadlock;
    unreachable;
}

pub fn setup_unpacked_pool(
    self: *Checker,
    pool: *GeneralWorkerPool,
    wcount: u32,
    batch_len: u32,
    batch_end: u32,
    level_end: u32,
    deadlock: bool,
) BfsError!void {
    assert(batch_end <= level_end);
    assert(wcount >= 1);
    _ = self;
    _ = pool;
    _ = batch_len;
    _ = deadlock;
    unreachable;
}

pub fn fold_worker_interp_steps(self: *Checker, pool: *GeneralWorkerPool) void {
    assert(self.metadata_valid());
    assert(self.worker_pool == null);
    _ = pool;
    unreachable;
}

test "general_bfs_ck_wasm: VmExec.init_in_place matches struct default fields" {
    const testing = std.testing;
    const ref: general_ir.VmExec = .{ .memo_scale_shift = 2 };
    var vm: general_ir.VmExec = undefined;
    @memset(std.mem.asBytes(&vm), 0xA5);
    vm.init_in_place(2);
    defer vm.deinit(testing.allocator);

    try testing.expectEqualSlices(ValueId, &ref.nxt_buf, &vm.nxt_buf);
    try testing.expectEqual(ref.except_var, vm.except_var);
    try testing.expectEqual(ref.except_packed, vm.except_packed);
    try testing.expectEqual(ref.except_direct, vm.except_direct);
    try testing.expectEqual(ref.except_leaf_depth, vm.except_leaf_depth);
    try testing.expectEqual(ref.except_leaf_slot, vm.except_leaf_slot);
    try testing.expectEqual(@as(usize, 0), vm.build_buf.items.len);
    try testing.expectEqual(@as(usize, 0), vm.build_keys.items.len);
    try testing.expectEqual(@as(usize, 0), vm.rec_memo.len);
    try testing.expectEqual(@as(usize, 0), vm.inv_memo.len);
    try testing.expectEqual(@as(usize, 0), vm.imp_memo.len);
    try testing.expectEqual(@as(usize, 0), vm.ast_endpoints.entries.len);
    try testing.expectEqual(ref.ast_endpoints.pure, vm.ast_endpoints.pure);
    try testing.expectEqual(ref.dyadic_den_str, vm.dyadic_den_str);
    try testing.expectEqual(ref.dyadic_num_str, vm.dyadic_num_str);
    try testing.expectEqual(ref.err_node, vm.err_node);
    try testing.expectEqual(ref.memo_scale_shift, vm.memo_scale_shift);
    try testing.expectEqual(ref.interp_steps, vm.interp_steps);
    try testing.expectEqual(ref.loop_mark_count, vm.loop_mark_count);
    try testing.expectEqual(ref.rec0_mru[0][0].gen, vm.rec0_mru[0][0].gen);
    try testing.expectEqual(ref.rec0_mru[63][1].slot_count, vm.rec0_mru[63][1].slot_count);
    try testing.expectEqual(ref.jit_st, vm.jit_st);
}

test "general_bfs_ck_wasm: init_in_place matches native init_in_place on all sentinel fields" {
    const testing = std.testing;
    const gb_ck_init = @import("general_bfs_ck_init.zig");
    const helpers = @import("general_bfs_test_helpers.zig");
    var m: helpers.Model = undefined;
    try helpers.open_model(
        &m,
        "---- MODULE WasmInitEq ----\nEXTENDS Naturals\nVARIABLE x\n" ++
            "Init == x = 0\nNext == x < 2 /\\ x' = x + 1\n====\n",
        "INIT Init\nNEXT Next\n",
    );
    defer m.deinit();

    inline for ([2]bool{ false, true }) |record| {
        const ref = try testing.allocator.create(Checker);
        defer testing.allocator.destroy(ref);
        try gb_ck_init.init_in_place(ref, testing.allocator, &m.env, .{}, record, record, null);
        defer gb_ck_init.deinit(ref);

        const got = try testing.allocator.create(Checker);
        defer testing.allocator.destroy(got);
        @memset(std.mem.asBytes(got), 0xA5);
        try init_in_place(got, testing.allocator, &m.env, .{}, record, record, null);
        defer deinit(got);

        try testing.expectEqual(ref.n, got.n);
        try testing.expectEqual(ref.record, got.record);
        try testing.expectEqual(ref.frontier != null, got.frontier != null);
        if (got.frontier) |*gf| {
            const rf = &ref.frontier.?;
            try testing.expectEqual(rf.level, gf.level);
            try testing.expectEqual(rf.curr_remap.epoch, gf.curr_remap.epoch);
            try testing.expectEqual(rf.temp_remap.epoch, gf.temp_remap.epoch);
            try testing.expectEqual(@as(usize, 0), gf.curr_rows.items.len);
        }
        try testing.expectEqualSlices(u8, &ref.packed_var_max_depth, &got.packed_var_max_depth);
        try testing.expectEqual(ref.packed_schema.view_var_mask, got.packed_schema.view_var_mask);
        try testing.expectEqual(ref.pending_leaves.cur_epoch, got.pending_leaves.cur_epoch);
        try testing.expectEqual(
            ref.packed_code.jit.buf.batch_tramp_off,
            got.packed_code.jit.buf.batch_tramp_off,
        );
        try testing.expectEqual(ref.last_edge_from, got.last_edge_from);
        try testing.expectEqual(ref.perm_memo.epoch, got.perm_memo.epoch);
        try testing.expectEqual(ref.direct_sym.memo.epoch, got.direct_sym.memo.epoch);
        try testing.expectEqual(ref.direct_sym.support.epoch, got.direct_sym.support.epoch);
        try testing.expectEqualSlices(u32, &ref.direct_sym.elem_strs, &got.direct_sym.elem_strs);
        try testing.expectEqual(ref.direct_sym.orbit_level_epoch, got.direct_sym.orbit_level_epoch);
        try testing.expectEqual(ref.direct_sym.orbit_parent_sid, got.direct_sym.orbit_parent_sid);
        try testing.expectEqual(ref.direct_sym.term_local_epoch, got.direct_sym.term_local_epoch);
        try testing.expectEqual(ref.history.parent, got.history.parent);
        try testing.expectEqual(ref.history.sample, got.history.sample);
        try testing.expectEqual(ref.history.sid, got.history.sid);
        try testing.expectEqual(ref.next_live_check, got.next_live_check);
        try testing.expectEqual(ref.next_live_gen, got.next_live_gen);
        try testing.expectEqual(ref.live_interval_ms, got.live_interval_ms);
        try testing.expectEqual(ref.parallel_min_frontier, got.parallel_min_frontier);
        try testing.expectEqual(ref.packed_inv_read_mask, got.packed_inv_read_mask);
        try testing.expectEqualSlices(u16, &ref.dense_slot_rc, &got.dense_slot_rc);
        try testing.expectEqual(ref.mem.cap_bytes, got.mem.cap_bytes);
        try testing.expectEqual(ref.vm.except_var, got.vm.except_var);
        try testing.expectEqual(ref.vm.nxt_buf[0], got.vm.nxt_buf[0]);
    }
}
