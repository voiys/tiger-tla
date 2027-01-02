//! Checker construction, fingerprint storage and AST symmetry detection.
const ast = @import("ast.zig");
const std = @import("std");
const assert = std.debug.assert;
const eval = @import("eval.zig");
const disk_store = @import("disk_store.zig");
const eval_cold = @import("eval_cold.zig");
const general_ir = @import("general_ir.zig");
const intern = @import("intern.zig");
const mem_util = @import("mem_util.zig");
const packed_row = @import("packed_row.zig");
const por = @import("por.zig");
const stdlib = @import("stdlib.zig");
const types = @import("types.zig");
const value = @import("value.zig");
const fpset_mod = @import("general_bfs_fpset.zig");
const ValueId = value.ValueId;
const ModelEnv = eval.ModelEnv;
const Pred = eval.Pred;
const none = value.none;
const invalid = intern.invalid_id;
const no_parent = fpset_mod.no_parent;
const disk_seen_id = fpset_mod.disk_seen_id;

const gb_checker = @import("general_bfs_checker.zig");
const gb_common = @import("general_bfs_common.zig");
const general_bfs = @import("general_bfs.zig");
const gb_sym_util = @import("general_bfs_sym_util.zig");
const Checker = gb_checker.Checker;
const content_signature = gb_common.content_signature;
const needs_retained_trace = gb_common.needs_retained_trace;
const BfsError = general_bfs.BfsError;
const FpSet128 = general_bfs.FpSet128;
const TemporalHooks = general_bfs.TemporalHooks;
const max_sym_elems = general_bfs.max_sym_elems;
const sym_group_max = general_bfs.sym_group_max;
const PermMap = gb_sym_util.PermMap;
const direct_sym_threshold = gb_sym_util.direct_sym_threshold;
const max_sym_blocks = gb_sym_util.max_sym_blocks;
const sat_factorial = gb_sym_util.sat_factorial;

const InitFpCfg = Checker.InitFpCfg;
const SymSetNode = Checker.SymSetNode;

fn has_active_checkpoint(opts: types.CheckOptions) bool {
    assert(opts.workers >= 1);
    assert(opts.fp_index < 131);
    return opts.checkpoint_dir != null and
        (opts.checkpoint_mins > 0 or opts.checkpoint_levels > 0);
}

pub fn init_fp_cfg(
    gpa: std.mem.Allocator,
    env: *const ModelEnv,
    opts: types.CheckOptions,
    retain_rows: bool,
    save_ids: bool,
) BfsError!InitFpCfg {
    assert(env.frozen);
    const has_budget = !disk_store.is_wasm and opts.store_dir != null and env.ctx.io != null and
        (opts.fp_mem_mib > 0 or opts.fp_spill_threshold > 0);
    if (!has_budget) return .{};
    const budget = disk_store.compute_fp_budget(opts.fp_mem_mib, opts.fp_spill_threshold);
    const init_cap = @max(@as(u64, 64), @min(@as(u64, 1 << 12), budget.hot_cap));
    assert(budget.hot_limit > 0);
    if (!retain_rows and !save_ids) {
        const tl = disk_store.DiskTraceLog.init(
            gpa,
            env.ctx.io,
            opts.store_dir.?,
            "trace.tgrd",
        ) catch |e| return if (e == error.OutOfMemory) error.OutOfMemory else .{};
        return .{
            .budget = budget,
            .spill_limit = budget.hot_limit,
            .init_cap = init_cap,
            .fp_dir = opts.store_dir,
            .trace_log = tl,
        };
    }
    const want_id_store = retain_rows and !opts.iterate_depths() and !opts.por and
        !has_active_checkpoint(opts) and opts.recover_dir == null and
        env.view == null and env.var_count() <= packed_row.max_vars;
    if (!want_id_store) return .{};
    const dr = try gpa.create(disk_store.DiskRowStore);
    errdefer gpa.destroy(dr);
    dr.* = disk_store.DiskRowStore.init_budget(
        gpa,
        env.ctx.io,
        opts.store_dir.?,
        "rows.tgrd",
        env.var_count(),
        opts.fp_mem_mib,
    ) catch |e| return if (e == error.OutOfMemory) error.OutOfMemory else blk: {
        gpa.destroy(dr);
        break :blk .{};
    };
    return .{
        .budget = budget,
        .spill_limit = budget.hot_limit,
        .init_cap = init_cap,
        .fp_dir = opts.store_dir,
        .use_fp_id = true,
        .disk_rows = dr,
    };
}

pub fn create(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    opts: types.CheckOptions,
    record: bool,
    keep_rows: bool,
    hooks: ?TemporalHooks,
) BfsError!*Checker {
    assert(env.frozen);
    assert(env.var_count() <= std.math.maxInt(u16));
    const ck = try gpa.create(Checker);
    errdefer gpa.destroy(ck);
    try ck.init_in_place(gpa, env, opts, record, keep_rows, hooks);
    return ck;
}

pub fn init(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    opts: types.CheckOptions,
    record: bool,
    keep_rows: bool,
    hooks: ?TemporalHooks,
) BfsError!Checker {
    assert(env.frozen);
    assert(env.var_count() <= std.math.maxInt(u16));
    var ck: Checker = undefined;
    try ck.init_in_place(gpa, env, opts, record, keep_rows, hooks);
    return ck;
}

fn deinit_fp_cfg(gpa: std.mem.Allocator, fp_cfg: *InitFpCfg) void {
    assert(fp_cfg.init_cap >= 64);
    assert(!fp_cfg.use_fp_id or fp_cfg.trace_log == null);
    if (fp_cfg.trace_log) |*tl| tl.deinit(gpa);
    if (fp_cfg.disk_rows) |dr| {
        dr.deinit(gpa);
        gpa.destroy(dr);
    }
}

fn init_possible_hits(
    gpa: std.mem.Allocator,
    env: *const ModelEnv,
) BfsError!std.ArrayList(u64) {
    assert(env.frozen);
    assert(env.possible.items.len <= std.math.maxInt(u32));
    var hits: std.ArrayList(u64) = .empty;
    errdefer hits.deinit(gpa);
    if (env.possible.items.len > 0) {
        try hits.resize(gpa, env.possible.items.len);
        @memset(hits.items, 0);
    }
    return hits;
}

fn apply_fp_cfg(self: *Checker, fp_cfg: InitFpCfg) void {
    assert(fp_cfg.init_cap >= 64);
    assert(!fp_cfg.use_fp_id or fp_cfg.trace_log == null);
    const use_disk_id = fp_cfg.disk_rows != null;
    self.packed_disabled = use_disk_id;
    self.parallel_disabled = use_disk_id;
    self.use_disk_fp_id = fp_cfg.use_fp_id;
    self.disk_rows = fp_cfg.disk_rows;
    self.fp_budget = fp_cfg.budget;
    self.fp_spill_limit = fp_cfg.spill_limit;
    self.disk_fp_dir = fp_cfg.fp_dir;
    self.trace_log = fp_cfg.trace_log;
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
    var possible_hits = try init_possible_hits(gpa, env);
    errdefer possible_hits.deinit(gpa);
    var por_plan: por.PorPlan = .empty;
    if (opts.por) por_plan = try por.PorPlan.build(gpa, env, opts);
    errdefer por_plan.deinit(gpa);
    const exact = opts.exact_keys;
    const save_ids = record or exact or hooks != null or por_plan.active();
    const iterate = !record and hooks == null and opts.iterate_depths();
    const retain_rows = record or keep_rows or exact or hooks != null or iterate or
        needs_retained_trace(env);
    var fp_cfg = try init_fp_cfg(gpa, env, opts, retain_rows, save_ids);
    errdefer deinit_fp_cfg(gpa, &fp_cfg);
    const want_sig = has_active_checkpoint(opts) or opts.recover_dir != null;
    const ms = general_ir.VmExec.memo_shift_for_workers(1, opts.fp_mem_mib > 0);
    self.* = .{
        .gpa = gpa,
        .env = env,
        .opts = opts,
        .n = env.var_count(),
        .states = .empty,
        .parent = .empty,
        .level = .empty,
        .act = .empty,
        .step = .empty,
        .frontier = if (retain_rows) null else .{},
        .inits = .empty,
        .fps = try FpSet128.init_mode(gpa, fp_cfg.init_cap, save_ids or fp_cfg.use_fp_id),
        .generated = 0,
        .init_generated = 0,
        .init_distinct = 0,
        .depth = 0,
        .head = 0,
        .outdeg = .empty,
        .outdeg_count = 0,
        .outdeg_sum = 0,
        .expand_row = .empty,
        .record = record,
        .edge_deg = .empty,
        .edge_to = .empty,
        .edge_act = .empty,
        .perms = .empty,
        .rows = .empty,
        .acts = .empty,
        .possible_hits = possible_hits,
        .hooks = hooks,
        .vm = .{ .memo_scale_shift = ms },
        .por_plan = por_plan,
        .content_sig = if (want_sig) content_signature(env) else 0,
    };
    apply_fp_cfg(self, fp_cfg);
    @import("general_bfs_smt_preserve.zig").init(self);
}

pub fn deinit(self: *Checker) void {
    assert(self.metadata_valid());
    assert(self.head <= self.count());
    const gpa = self.gpa;
    if (self.disk_writer) |*dw| {
        dw.deinit(gpa);
        self.disk_writer = null;
        if (self.opts.store_dir) |d| {
            disk_store.delete_level_file(gpa, self.env.ctx.io, d, self.disk_written_lvl);
        }
    }
    if (self.disk_reader) |*dr| {
        dr.deinit(gpa);
        self.disk_reader = null;
        if (self.opts.store_dir) |d| {
            disk_store.delete_level_file(gpa, self.env.ctx.io, d, self.disk_reading_lvl);
        }
    }
    if (self.disk_fp) |*dfp| {
        dfp.deinit(gpa);
        self.disk_fp = null;
    }
    if (self.disk_fp_id) |*dfpid| {
        dfpid.deinit(gpa);
        self.disk_fp_id = null;
    }
    if (self.disk_rows) |dr| {
        dr.deinit(gpa);
        gpa.destroy(dr);
        self.disk_rows = null;
    }
    if (self.trace_log) |*tl| {
        tl.deinit(gpa);
        self.trace_log = null;
    }
    if (self.worker_pool) |pool| pool.deinit();
    if (self.frontier) |*front| front.deinit(self.env, gpa);
    self.por_plan.deinit(gpa);
    self.vm.deinit(gpa);
    self.perm_memo.deinit(gpa);
    mem_util.deinit_fields_except(self, gpa, &.{ "rows", "acts", "perms" });
    self.direct_sym.deinit(gpa);
    if (self.bsgs) |*group| group.deinit();
    self.rows.deinit(self.env.gpa);
    self.acts.deinit(self.env.gpa);
    for (self.perms.items) |*m| m.deinit(gpa);
    self.perms.deinit(gpa);
    self.leaf_pred_cache.deinit(gpa);
    if (self.fast_con_slots.len > 0) gpa.free(self.fast_con_slots);
    self.packed_sym.deinit(gpa);
    self.shared_imp_memo.deinit(gpa);
    self.packed_code.deinit(gpa);
    self.packed_dispatch.deinit(gpa);
    self.packed_type_cache.deinit(gpa);
    self.leaf_range_cache.deinit(gpa);
    self.packed_schema.deinit(gpa);
    self.pending_leaves.deinit(gpa);
    self.packed_leaves.deinit(gpa);
    self.packed_all.deinit(gpa);
    if (self.recent_fps.len > 0) gpa.free(self.recent_fps);
    self.fast_fps.deinit(gpa);
    if (self.dense_bits.len > 0) gpa.free(self.dense_bits);
    if (self.dense_flat_table.len > 0) gpa.free(self.dense_flat_table);
    for (&self.dense_rc_elems) |*sl| if (sl.len > 0) gpa.free(sl.*);
    for (&self.dense_ord_rows) |*r| r.deinit(gpa);
    self.fps.deinit(gpa);
}

pub inline fn metadata_valid(self: *const Checker) bool {
    assert(self.total_distinct <= disk_seen_id);
    assert(self.level.items.len == self.act.items.len);
    if (self.trace_log) |*tl| {
        return self.frontier != null and self.parent.items.len == 0 and
            self.step.items.len == 0 and tl.total_count == self.total_distinct;
    }
    if (self.parent.items.len != self.total_distinct) return false;
    if (self.frontier != null) {
        if (self.por_plan.active() and self.step_act.items.len != self.step.items.len) {
            return false;
        }
        return self.step.items.len + self.init_distinct == self.parent.items.len;
    }
    if (self.packed_active) {
        return self.level.items.len == self.parent.items.len and
            self.packed_all.count == self.parent.items.len;
    }
    if (self.disk_rows) |dr| {
        return self.level.items.len == self.parent.items.len and
            dr.total_count == self.parent.items.len and
            self.states.items.len == 0;
    }
    return self.level.items.len == self.parent.items.len and
        self.states.items.len == self.parent.items.len * self.n;
}

pub fn count(self: *const Checker) u32 {
    assert(self.metadata_valid());
    assert(self.init_distinct <= self.total_distinct);
    return self.total_distinct;
}

pub fn has_spilled_fps(self: *const Checker) bool {
    assert(self.metadata_valid());
    assert(self.fps.groups.len == self.fps.group_mask + 1);
    if (self.disk_fp_id) |*dfpid| return dfpid.on_disk_count > 0;
    const dfp = self.disk_fp orelse return false;
    return dfp.on_disk_count > 0;
}

pub fn spill_hot_fps(self: *Checker) disk_store.StoreError!void {
    assert(self.fp_spill_limit > 0);
    assert(self.fp_budget != null);
    assert(self.disk_fp_dir != null);
    if (self.fps.size == 0) return;
    if (self.use_disk_fp_id) {
        if (self.disk_fp_id == null) {
            self.disk_fp_id = try disk_store.DiskFpIdStore.init(
                self.gpa,
                self.env.ctx.io,
                self.disk_fp_dir.?,
                self.fp_budget.?,
            );
        }
        self.spill_id_buf.clearRetainingCapacity();
        try self.fps.collect_all_pairs(self.gpa, &self.spill_id_buf);
        try self.disk_fp_id.?.spill_unsorted(self.gpa, self.spill_id_buf.items);
        self.spill_id_buf.clearRetainingCapacity();
    } else {
        if (self.disk_fp == null) {
            self.disk_fp = try disk_store.DiskFpStore.init(
                self.gpa,
                self.env.ctx.io,
                self.disk_fp_dir.?,
                self.fp_budget.?,
            );
            self.disk_fp.?.durable_runs = has_active_checkpoint(self.opts);
        }
        self.spill_buf.clearRetainingCapacity();
        try self.fps.collect_all(self.gpa, &self.spill_buf);
        try self.disk_fp.?.spill_unsorted(self.gpa, self.spill_buf.items);
        self.spill_buf.clearRetainingCapacity();
    }
    self.fps.clear();
    assert(self.fps.size == 0);
}

fn lookup_spilled_fp(self: *Checker, fp: value.Fp128) disk_store.StoreError!?u32 {
    assert(self.disk_fp_id != null or self.disk_fp != null);
    assert(self.fps.groups.len == self.fps.group_mask + 1);
    if (self.disk_fp_id) |*dfpid| return dfpid.lookup_first_id(self.gpa, fp);
    return if (try self.disk_fp.?.contains(self.gpa, fp)) @as(u32, 0) else null;
}

pub fn put_fp(
    self: *Checker,
    fp: value.Fp128,
    id: u32,
    check_disk: bool,
) disk_store.StoreError!?u32 {
    assert(self.fps.groups.len == self.fps.group_mask + 1);
    assert(id < disk_seen_id);
    if (self.disk_fp_id != null or self.disk_fp != null) {
        if (self.fps.get(fp)) |eid| return eid;
        if (check_disk) {
            if (try lookup_spilled_fp(self, fp)) |eid| return eid;
        }
        const dup = try self.fps.put(self.gpa, fp, id);
        assert(dup == null);
    } else {
        if (try self.fps.put(self.gpa, fp, id)) |hit| return hit;
    }
    if (self.fp_spill_limit > 0 and self.fps.size >= self.fp_spill_limit) {
        try self.spill_hot_fps();
    }
    return null;
}

pub fn append_trace_rec(
    self: *Checker,
    parent: u32,
    ordinal: u32,
    act: i32,
) disk_store.StoreError!void {
    assert(self.total_distinct < disk_seen_id);
    if (self.trace_log) |*tl| {
        const sa: u16 = if (self.por_plan.active() and parent != no_parent)
            @intCast(act)
        else
            0;
        try tl.append(self.gpa, .{ .parent = parent, .ordinal = ordinal, .step_act = sa });
        self.total_distinct += 1;
        assert(tl.total_count == self.total_distinct);
        return;
    }
    self.parent.appendAssumeCapacity(parent);
    if (self.frontier != null and parent != no_parent) {
        self.step.appendAssumeCapacity(ordinal);
        if (self.por_plan.active()) self.step_act.appendAssumeCapacity(@intCast(act));
    }
    self.total_distinct += 1;
    assert(self.parent.items.len == self.total_distinct);
}

pub fn get_trace_rec(self: *const Checker, sid: u32) disk_store.StoreError!disk_store.TraceRec {
    assert(sid < self.count());
    assert(self.metadata_valid());
    if (self.trace_log) |*tl| return tl.get(sid);
    if (self.frontier != null and sid >= self.init_distinct) {
        const slot: usize = @intCast(sid - self.init_distinct);
        return .{
            .parent = self.parent.items[sid],
            .ordinal = self.step.items[slot],
            .step_act = if (self.por_plan.active()) self.step_act.items[slot] else 0,
        };
    }
    return .{ .parent = self.parent.items[sid], .ordinal = 0, .step_act = 0 };
}

pub fn row(self: *const Checker, id: u32) []const ValueId {
    assert(id < self.count());
    var values = self.states.items;
    var index = id;
    if (self.frontier) |*front| {
        assert(id < front.end);
        assert(id >= front.first);
        if (front.level > 1) {
            values = front.curr_rows.items;
            index -= if (self.disk_reader != null) self.disk_batch_first else front.first;
        }
    }
    const start = @as(usize, index) * self.n;
    assert(start + self.n <= values.len);
    return values[start .. start + self.n];
}

pub fn load_row(
    self: *Checker,
    id: u32,
    buf: *[packed_row.max_vars]ValueId,
) disk_store.StoreError![]const ValueId {
    assert(id < self.count());
    if (self.disk_rows) |dr| {
        assert(self.n <= packed_row.max_vars);
        try dr.read_row(self.gpa, &self.env.pool, id, buf[0..self.n]);
        return buf[0..self.n];
    }
    return self.row(id);
}

pub fn sync_stats(self: *Checker, lvl: u32) void {
    assert(self.metadata_valid());
    const total = self.count();
    assert(self.head <= total);
    const st = &self.env.ctx.stats;
    st.level = lvl;
    st.distinct = total;
    st.initial = @intCast(self.init_distinct);
    st.generated = @intCast(self.generated);
    st.queue = total - self.head;
    st.diameter = self.depth;
    st.worker = 0;
    st.sim_mode = false;
}

// ---------------------------------------------------------------- symmetry

pub fn perm_key(gpa: std.mem.Allocator, m: *const PermMap) error{OutOfMemory}![]u8 {
    assert(m.count() > 0);
    assert(m.count() < invalid);
    var pairs: std.ArrayList(u64) = .empty;
    defer pairs.deinit(gpa);
    try pairs.ensureTotalCapacity(gpa, m.count());
    var it = m.iterator();
    while (it.next()) |e| {
        const k = e.key_ptr.*;
        const v = e.value_ptr.*;
        assert(k != v);
        pairs.appendAssumeCapacity((@as(u64, k) << 32) | v);
    }
    assert(pairs.items.len == m.count());
    std.mem.sort(u64, pairs.items, {}, std.sort.asc(u64));
    const bytes = try gpa.alloc(u8, pairs.items.len * 8);
    for (pairs.items, 0..) |pair, i| {
        std.mem.writeInt(u64, bytes[i * 8 ..][0..8], pair, .little);
    }
    return bytes;
}

pub fn compose_perm(
    gpa: std.mem.Allocator,
    p: *const PermMap,
    g: *const PermMap,
) error{OutOfMemory}!PermMap {
    assert(p.count() > 0);
    assert(g.count() > 0);
    var out: PermMap = .empty;
    errdefer out.deinit(gpa);
    var it_p = p.iterator();
    while (it_p.next()) |e| {
        const a = e.key_ptr.*;
        const b = e.value_ptr.*;
        const t = g.get(b) orelse b;
        if (a != t) try out.put(gpa, a, t);
    }
    var it_g = g.iterator();
    while (it_g.next()) |e| {
        const a = e.key_ptr.*;
        const b = e.value_ptr.*;
        if (!p.contains(a) and a != b) try out.put(gpa, a, b);
    }
    return out;
}

pub fn load_perm(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    f: ValueId,
) (value.Error || error{ InvalidSymmetryValue, InvalidSymmetryPair })!PermMap {
    assert(f != none);
    if (!env.pool.is_fcn_like(f)) return error.InvalidSymmetryValue;
    var m: PermMap = .empty;
    errdefer m.deinit(gpa);
    var j: u32 = 0;
    while (j < env.pool.fcn_len(f)) : (j += 1) {
        const from = try env.pool.fcn_dom_at(f, j);
        const to = env.pool.fcn_val_at(f, j);
        if (env.pool.tag(from) != .model_v or env.pool.tag(to) != .model_v) {
            return error.InvalidSymmetryPair;
        }
        const a = env.pool.str_of(from);
        const b = env.pool.str_of(to);
        if (a != b) try m.put(gpa, a, b);
    }
    assert(m.count() <= env.pool.fcn_len(f));
    return m;
}

pub fn add_unique_perm(
    self: *Checker,
    seen: *std.StringHashMapUnmanaged(void),
    m0: PermMap,
) error{OutOfMemory}!void {
    var m = m0;
    assert(self.bsgs == null);
    if (m.count() == 0) {
        m.deinit(self.gpa);
        return;
    }
    assert(m.count() > 0);
    errdefer m.deinit(self.gpa);
    const key = try perm_key(self.gpa, &m);
    errdefer self.gpa.free(key);
    const gop = try seen.getOrPut(self.gpa, key);
    if (gop.found_existing) {
        self.gpa.free(key);
        m.deinit(self.gpa);
        return;
    }
    errdefer {
        const removed = seen.remove(key);
        assert(removed);
    }
    try self.perms.append(self.gpa, m);
}

pub fn has_symmetry(self: *const Checker) bool {
    assert(self.perms.items.len <= sym_group_max);
    assert(self.direct_sym.block_count <= max_sym_blocks);
    return self.perms.items.len > 0 or self.direct_sym.active() or self.bsgs != null;
}

pub fn push_sym_nodes_rev(
    stack: *[32]SymSetNode,
    sp: *usize,
    nodes: []const ast.NodeId,
    env_id: u32,
) bool {
    assert(sp.* <= stack.len);
    assert(nodes.len <= std.math.maxInt(u32));
    if (sp.* + nodes.len > stack.len) return false;
    var idx = nodes.len;
    while (idx > 0) {
        idx -= 1;
        stack[sp.*] = .{ .node = nodes[idx], .env = env_id };
        sp.* += 1;
    }
    return true;
}

pub fn extract_direct_perm_sets(
    env: *ModelEnv,
    root: Pred,
    out: *[max_sym_blocks]SymSetNode,
) value.Error!?usize {
    assert(root.node != invalid);
    assert(root.env < env.cells.items.len);
    var stack: [32]SymSetNode = undefined;
    var sp: usize = 1;
    stack[0] = .{ .node = root.node, .env = root.env };
    var count_sets: usize = 0;
    var hops: u32 = 0;
    while (sp > 0 and hops < 64) : (hops += 1) {
        sp -= 1;
        const cur = stack[sp];
        const e = env.node(cur.node);
        if (e == .label) {
            if (!push_sym_nodes_rev(&stack, &sp, &.{e.label.body}, cur.env)) return null;
            continue;
        }
        if (e == .if_expr) {
            const cond_r = env.eval_value(
                .{ .name = root.name, .node = e.if_expr.cond, .env = cur.env },
                null,
                null,
            );
            const cond = (try eval_cold.or_oom(cond_r)) orelse return null;
            if (env.pool.tag(cond) != .bool_v) return null;
            const br = if (env.pool.bool_of(cond)) e.if_expr.then_br else e.if_expr.else_br;
            if (!push_sym_nodes_rev(&stack, &sp, &.{br}, cur.env)) return null;
            continue;
        }
        if (e == .op and e.op.kind == .set_enum and e.op.args.len == 0) continue;
        if (e == .op and e.op.kind == .cup) {
            if (!push_sym_nodes_rev(&stack, &sp, env.node_ids(e.op.args), cur.env)) return null;
            continue;
        }
        if (e == .op and e.op.kind == .big_union) {
            const inner = env.node(env.node_ids(e.op.args)[0]);
            if (inner != .op or inner.op.kind != .set_enum) return null;
            if (!push_sym_nodes_rev(&stack, &sp, env.node_ids(inner.op.args), cur.env)) {
                return null;
            }
            continue;
        }
        if (e == .apply) {
            const args = env.node_ids(e.apply.args);
            const res_r = env.resolve_ref(e.apply.op_name, e.apply.module_alias, cur.env, args);
            const res = (try eval_cold.or_oom(res_r)) orelse return null;
            if (res.kind == .builtin and stdlib.table[res.builtin].info.id == .permutations) {
                if (args.len != 1 or count_sets >= out.len) return null;
                out[count_sets] = .{ .node = args[0], .env = cur.env };
                count_sets += 1;
                continue;
            }
        }
        if (e == .ident or e == .apply) {
            const maybe = env.expand_goal(cur.node, cur.env) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return null,
            };
            const exp = maybe orelse return null;
            if (!push_sym_nodes_rev(&stack, &sp, &.{exp.node}, exp.env)) return null;
            continue;
        }
        return null;
    }
    return if (sp == 0 and count_sets > 0) count_sets else null;
}

pub fn try_load_direct_sym_ast(self: *Checker, p: Pred) value.Error!bool {
    assert(p.node != invalid);
    assert(!self.direct_sym.active());
    const env = self.env;
    const err_len = env.pool.err_msg.items.len;
    defer env.pool.restore_err_len(err_len);
    var set_nodes: [max_sym_blocks]SymSetNode = undefined;
    const n_sets = (try extract_direct_perm_sets(env, p, &set_nodes)) orelse return false;
    var total_order: u64 = 1;
    var total_elems: usize = 0;
    var seen_strs: std.AutoHashMapUnmanaged(intern.StrId, void) = .empty;
    defer seen_strs.deinit(self.gpa);
    var ok = false;
    defer if (!ok) self.direct_sym.reset();
    var block_buf: [max_sym_elems]intern.StrId = undefined;
    for (set_nodes[0..n_sets]) |sn| {
        const pred: Pred = .{ .name = p.name, .node = sn.node, .env = sn.env };
        const sv = env.eval_value(pred, null, null) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return false,
        };
        if (!env.pool.is_set(sv)) return false;
        const c = env.pool.elems(sv) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return false,
        };
        const cnt = env.pool.elem_count(c);
        if (cnt == 0) continue;
        if (cnt > max_sym_elems or total_elems + cnt > max_sym_elems) return false;
        const first_v = env.pool.elem_at(c, 0);
        for (0..cnt) |k| {
            const elem = env.pool.elem_at(c, @intCast(k));
            if (env.pool.tag(elem) != .model_v) return false;
            if (k > 0) {
                _ = env.pool.value_cmp(first_v, elem) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => return false,
                };
            }
            const sid = env.pool.str_of(elem);
            const gop = try seen_strs.getOrPut(self.gpa, sid);
            if (gop.found_existing) return false;
            block_buf[k] = sid;
        }
        if (cnt <= 1) continue;
        std.mem.sort(intern.StrId, block_buf[0..cnt], {}, std.sort.asc(intern.StrId));
        try self.direct_sym.add_block(self.gpa, block_buf[0..cnt]);
        total_elems += cnt;
        total_order = total_order *| sat_factorial(cnt);
    }
    if (total_order <= direct_sym_threshold or !self.direct_sym.active()) return false;
    ok = true;
    return true;
}
